"""Command-line entry point: python -m drone_routing building_2.csv"""

import argparse
import json
import os
import sys
import time

from drone_routing.clustering import cluster_subproblem, kmeans_clusters, valid_service_nodes
from drone_routing.data import BUILDINGS, build_graph, load_building
from drone_routing.model import (
    extract_tours,
    format_path,
    relative_gap,
    resolve_solver,
    solve_model,
)
from drone_routing.plot import plot_solution


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m drone_routing",
        description="Minimum-time drone inspection tours of a 3D building (MILP + K-means).",
    )
    parser.add_argument(
        "building",
        nargs="?",
        default="building_2.csv",
        help="building CSV file in data/ (building_1.csv or building_2.csv)",
    )
    parser.add_argument(
        "--mode",
        choices=("clustered", "global", "both"),
        default="both",
        help="clustered = K-means decomposition; global = one MIP; both = run both",
    )
    parser.add_argument(
        "--solver",
        choices=("auto", "highs", "gurobi", "cbc"),
        default="auto",
        help="MILP solver to use (default: auto)",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=None,
        help="override number of clusters/trips (default: 1 for building_1, 4 for building_2)",
    )
    parser.add_argument(
        "--cluster-time-limit",
        type=float,
        default=None,
        help="time limit in seconds for each cluster MIP "
        "(default: 6000 for building_1, 1500 for building_2)",
    )
    parser.add_argument(
        "--global-time-limit",
        type=float,
        default=1800.0,
        help="time limit in seconds for the global MIP (default: 1800s = 30 min)",
    )
    parser.add_argument(
        "--cluster-mip-gap",
        type=float,
        default=0.02,
        help="relative MIP gap for each cluster MIP (default: 0.02 = 2%%)",
    )
    parser.add_argument(
        "--global-mip-gap",
        type=float,
        default=0.05,
        help="relative MIP gap for the global MIP (default: 0.05 = 5%%)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=max(1, min(8, os.cpu_count() or 1)),
        help="solver threads",
    )
    parser.add_argument("--no-plot", action="store_true", help="skip plotting")
    parser.add_argument(
        "--plot-path",
        default=None,
        help="where to save the 3D plot (default: results/<building>_plot.png)",
    )
    parser.add_argument(
        "--output-json", default=None, help="write a JSON summary to this path"
    )
    return parser.parse_args(argv)


def _fmt(value):
    return f"{value:.2f}" if value is not None else "n/a"


def _pct(value):
    return f"{100 * value:.2f}%" if value is not None else "n/a"


def _outcome(result):
    if result["objective"] is None:
        return f"no feasible solution (status {result['status'].name})"
    return (
        f"UB={result['objective']:.2f} LB={_fmt(result['bound'])} "
        f"gap={_pct(result['gap'])} time={result['elapsed']:.1f}s"
    )


def run_clustered(graph, base, clusters, *, time_limit, mip_gap, solver_label, solve_kwargs):
    """Solve one single-trip MILP per K-means cluster."""
    print(
        f"\nRunning clustered MIP with {solver_label} "
        f"(time limit {time_limit:.0f}s, gap {100 * mip_gap:.1f}% per cluster)..."
    )
    started = time.time()
    results = []
    paths = []

    for cluster_idx, cluster_nodes in enumerate(clusters, start=1):
        S, N, A, skipped = cluster_subproblem(graph, base, cluster_nodes)
        if skipped:
            print(f"  Removed {len(skipped)} unreachable nodes: {skipped}")
        if not S:
            print(f"Cluster {cluster_idx}: no service nodes, skipping")
            continue

        result = solve_model(
            f"DroneTourPlanning_Cluster_{cluster_idx}", S, N, A, [base], [1], graph,
            time_limit=time_limit, mip_gap=mip_gap, verbose=0, **solve_kwargs,
        )
        result["cluster"] = cluster_idx
        results.append(result)

        for tour in extract_tours(result, base):
            paths.append(tour)
            print(f"  Trip {len(paths)}: {format_path(tour, base)}")
        print(f"Cluster {cluster_idx}: {_outcome(result)}")

    complete = (
        len(results) == len(clusters)
        and len(results) > 0
        and all(r["objective"] is not None for r in results)
    )
    objective = bound = gap = None
    if complete:
        objective = sum(r["objective"] for r in results)
        if all(r["bound"] is not None for r in results):
            bound = sum(r["bound"] for r in results)
            gap = relative_gap(objective, bound)

    return {
        "results": results,
        "paths": paths,
        "complete": complete,
        "objective": objective,
        "bound": bound,
        "gap": gap,
        "elapsed": time.time() - started,
    }


def run_global(
    graph, base, valid_nodes, num_trips, start_trips, *, time_limit, mip_gap,
    solver_label, solve_kwargs,
):
    """Solve one MILP over all valid nodes with up to num_trips trips."""
    H = list(range(1, num_trips + 1))
    S = list(valid_nodes)
    N_set = {base} | set(S)
    N = list(N_set)
    A = [(u, v) for u, v in graph.edges if u in N_set and v in N_set]

    print(
        f"\nRunning global MIP with {solver_label} (up to {num_trips} trips, "
        f"time limit {time_limit:.0f}s, warm_start={'YES' if start_trips else 'NO'})..."
    )
    result = solve_model(
        "DroneTourPlanning_Global", S, N, A, [base], H, graph,
        time_limit=time_limit, mip_gap=mip_gap, verbose=1, start_trips=start_trips,
        **solve_kwargs,
    )
    result["paths"] = extract_tours(result, base)

    print(f"Global MIP: {_outcome(result)}")
    for idx, tour in enumerate(result["paths"], start=1):
        print(f"  Trip {idx}: {format_path(tour, base)}")
    return result


def kmeans_loss(cluster_objective, global_result):
    """Extra cost of the clustered solution over the global one.

    Exact if the global MILP was solved to optimality, otherwise a
    worst-case bound computed against the global lower bound.
    """
    if cluster_objective is None or global_result is None:
        return None, None, None
    g_objective = global_result["objective"]
    g_bound = global_result["bound"]
    g_gap = global_result["gap"]
    if g_objective is not None and g_gap is not None and g_gap <= 1e-6:
        loss = (cluster_objective - g_objective) / g_objective if g_objective > 0 else None
        return loss, relative_gap(cluster_objective, g_objective), "exact"
    if g_bound is not None and g_bound > 0:
        loss = (cluster_objective - g_bound) / g_bound
        return loss, relative_gap(cluster_objective, g_bound), "worst_case_upper_bound"
    return None, None, None


def milp_summary(result, base):
    return {
        "status": result["status"].name,
        "objective": result["objective"],
        "bound": result["bound"],
        "solver_gap": result["gap"],
        "elapsed": result["elapsed"],
        "nodes": len(result["S"]),
        "trips": [format_path(tour, base) for tour in extract_tours(result, base)],
    }


def clustered_summary(clustered, base):
    return {
        "complete": clustered["complete"],
        "objective": clustered["objective"],
        "bound": clustered["bound"],
        "solver_gap": clustered["gap"],
        "elapsed": clustered["elapsed"],
        "clusters": [
            {"cluster": r["cluster"], **milp_summary(r, base)} for r in clustered["results"]
        ],
    }


def gap_summary(clustered, global_result):
    """Objectives, bounds and gaps of the two approaches, side by side."""
    clustered = clustered or {}
    loss, loss_gap_vs_bound, loss_type = kmeans_loss(clustered.get("objective"), global_result)
    global_result = global_result or {}
    return {
        "cluster_objective": clustered.get("objective"),
        "cluster_bound": clustered.get("bound"),
        "cluster_solver_gap": clustered.get("gap"),
        "global_objective": global_result.get("objective"),
        "global_bound": global_result.get("bound"),
        "global_solver_gap": global_result.get("gap"),
        "kmeans_loss_vs_lb": loss,
        "kmeans_mip_gap_vs_lb": loss_gap_vs_bound,
        "kmeans_loss_type": loss_type,
    }


def print_summary(summary):
    gap = summary["gap"]
    print("\n===== SUMMARY =====")

    if summary["cluster"]:
        if summary["cluster"]["complete"]:
            print(
                f"K-means clusters: UB={gap['cluster_objective']:.2f} "
                f"LB={_fmt(gap['cluster_bound'])} gap={_pct(gap['cluster_solver_gap'])}"
            )
        else:
            print("K-means clusters: incomplete solution")

    if summary["global"]:
        label = f"Global (H <= {summary['global_max_trips']})"
        if gap["global_objective"] is not None:
            print(
                f"{label}: UB={gap['global_objective']:.2f} "
                f"LB={_fmt(gap['global_bound'])} gap={_pct(gap['global_solver_gap'])}"
            )
        else:
            print(f"{label}: no feasible solution (LB={_fmt(gap['global_bound'])})")

    if gap["kmeans_loss_vs_lb"] is not None:
        loss = _pct(gap["kmeans_loss_vs_lb"])
        if gap["kmeans_loss_type"] == "exact":
            print(f"K-means extra cost vs global optimum: {loss}")
        else:
            print(
                f"K-means worst-case extra cost vs global LB: <= {loss} "
                f"(MIP gap: {_pct(gap['kmeans_mip_gap_vs_lb'])})"
            )
            print(
                "  (the global MIP did not close its gap, so this is an upper bound on the loss)"
            )


def save_json(summary, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as output_file:
        json.dump(summary, output_file, indent=2)
    print(f"JSON summary saved to {path}")


def main(argv=None):
    args = parse_args(argv)

    solver_name, solver_label = resolve_solver(args.solver)
    building_name = os.path.basename(args.building)
    if building_name not in BUILDINGS:
        print("Wrong filename, available files: [ building_1.csv | building_2.csv ]")
        sys.exit(1)
    cfg = BUILDINGS[building_name]
    k_wanted = cfg.default_k if args.k is None else max(1, args.k)
    cluster_time_limit = args.cluster_time_limit
    if cluster_time_limit is None:
        cluster_time_limit = cfg.cluster_time_limit

    print(f"Processing {building_name} | Solver: {solver_label} | Threads: {args.threads}")

    building, active_base = load_building(building_name, cfg)
    G = build_graph(building)
    valid_nodes = valid_service_nodes(G, building, active_base)
    clusters = kmeans_clusters(building, valid_nodes, k_wanted)
    if len(clusters) != k_wanted:
        print(f"NOTE: {len(clusters)} clusters instead of {k_wanted} (empty clusters dropped)")

    solve_kwargs = {
        "battery_capacity": cfg.battery_capacity,
        "solver_name": solver_name,
        "threads": args.threads,
    }
    clustered = global_result = start_trips = None
    if args.mode in ("clustered", "both"):
        clustered = run_clustered(
            G, active_base, clusters,
            time_limit=cluster_time_limit, mip_gap=args.cluster_mip_gap,
            solver_label=solver_label, solve_kwargs=solve_kwargs,
        )
        if clustered["complete"]:
            start_trips = sorted(clustered["paths"], key=len, reverse=True)
    if args.mode in ("global", "both"):
        global_result = run_global(
            G, active_base, valid_nodes, k_wanted, start_trips,
            time_limit=args.global_time_limit, mip_gap=args.global_mip_gap,
            solver_label=solver_label, solve_kwargs=solve_kwargs,
        )

    summary = {
        "building": building_name,
        "solver": solver_label,
        "mode": args.mode,
        "global_max_trips": k_wanted,
        "time_limits": {"cluster": cluster_time_limit, "global": args.global_time_limit},
        "cluster": clustered_summary(clustered, active_base) if clustered else None,
        "global": milp_summary(global_result, active_base) if global_result else None,
        "gap": gap_summary(clustered, global_result),
    }
    print_summary(summary)
    if args.output_json:
        save_json(summary, args.output_json)

    if not args.no_plot:
        plot_paths = clustered["paths"] if clustered else []
        if not plot_paths and global_result:
            plot_paths = global_result["paths"]
        if plot_paths:
            default_path = os.path.join("results", building_name.replace(".csv", "_plot.png"))
            plot_solution(plot_paths, active_base, building, G, args.plot_path or default_path)
        else:
            print("No solution available to plot")

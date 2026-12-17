import argparse
import json
import math
import os
import sys
import time

# check dependencies
required_packages = {
    "pandas": "pandas",
    "numpy": "numpy",
    "matplotlib": "matplotlib",
    "networkx": "networkx",
    "mip": "mip",
    "scipy": "scipy",
}

missing_packages = []
for package_name, import_name in required_packages.items():
    try:
        __import__(import_name)
    except ImportError:
        missing_packages.append(package_name)

if missing_packages:
    print("=" * 60)
    print("ERROR: Missing Python packages")
    print("\nThe following packages must be installed:")
    for pkg in missing_packages:
        print(f"- {pkg}")
    print("\nTo install them, run:")
    print(f"\tpip install {' '.join(missing_packages)}")
    print("=" * 60)
    sys.exit(1)

import matplotlib.pyplot as plt
import mip
import networkx as nx
import numpy as np
import pandas as pd
from scipy.cluster.vq import kmeans2

script_dir = os.path.dirname(os.path.abspath(__file__))

parser = argparse.ArgumentParser(description="Drone route optimization")
parser.add_argument(
    "building",
    nargs="?",
    default="building_2.csv",
    help="building CSV file (building_1.csv or building_2.csv)",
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
    help="time limit in seconds for each cluster MIP (default: MAX_SECONDS)",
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
    "--output-json", default=None, help="write a JSON summary to this path"
)
args = parser.parse_args()


def resolve_solver(choice):
    try:
        import highsbox  # noqa: F401
    except ImportError:
        pass

    has_highs = hasattr(mip, "HIGHS")
    has_gurobi = hasattr(mip, "GRB")

    if choice == "highs":
        if not has_highs:
            print("ERROR: mip.HIGHS non disponibile in questo ambiente.")
            sys.exit(1)
        return mip.HIGHS, "HiGHS"
    if choice == "gurobi":
        if not has_gurobi:
            print("ERROR: mip.GRB non disponibile in questo ambiente.")
            sys.exit(1)
        return mip.GRB, "Gurobi"
    if choice == "cbc":
        return mip.CBC, "CBC"

    # auto
    if has_highs:
        return mip.HIGHS, "HiGHS"
    print("NOTE: mip.HIGHS non trovato, uso CBC (piu lento).")
    return mip.CBC, "CBC"


SOLVER_NAME, SOLVER_LABEL = resolve_solver(args.solver)
BUILDING_NAME = os.path.basename(args.building)

if BUILDING_NAME not in ["building_1.csv", "building_2.csv"]:
    print("Wrong filename, available files: [ building_1.csv | building_2.csv ]")
    sys.exit(1)

print(f"Processing {BUILDING_NAME} | Solver: {SOLVER_LABEL} | Threads: {args.threads}")

ASCENDING_SPEED = 1.0
DESCENDING_SPEED = 2.0
HORIZONTAL_SPEED = 1.5

ASCENDING_ENERGY = 50
DESCENDING_ENERGY = 5
HORIZONTAL_ENERGY = 10

X_BASE_RANGE = range(-8, 6) if "building_1.csv" == BUILDING_NAME else range(-10, 11)
Y_BASE_RANGE = range(-17, -14) if "building_1.csv" == BUILDING_NAME else range(-31, -29)
Z_BASE = 0

MAX_SECONDS = 6000 if "building_1.csv" == BUILDING_NAME else 1500
BATTERY_CAPACITY = 3600 if "building_1.csv" == BUILDING_NAME else 21600
Y_ENTRY_POINT = -12.5 if "building_1.csv" == BUILDING_NAME else -20.0

file_path = os.path.join(script_dir, "../data", BUILDING_NAME)
nodes = pd.read_csv(file_path)

nodes["is_base"] = False
nodes["is_entry_point"] = nodes["y"] <= Y_ENTRY_POINT

bases = [
    {"x": x, "y": y, "z": Z_BASE, "is_base": True, "is_entry_point": False}
    for x in X_BASE_RANGE
    for y in Y_BASE_RANGE
]
bases_df = pd.DataFrame(bases)

centroid_x = nodes["x"].mean()
centroid_y = nodes["y"].mean()
bases_df["dist_centroid"] = np.hypot(
    bases_df["x"] - centroid_x, bases_df["y"] - centroid_y
)
nearest_idx = bases_df["dist_centroid"].idxmin()
selected_base = bases_df.loc[[nearest_idx]].drop(columns=["dist_centroid"])

building = pd.concat([nodes, selected_base], ignore_index=True)
building.index += 1
active_base = building.index[building["is_base"]].item()

nodes_pairs = (
    building.rename_axis("source_node")
    .reset_index()
    .merge(building.rename_axis("target_node").reset_index(), how="cross")
)
nodes_pairs = nodes_pairs[nodes_pairs["source_node"] != nodes_pairs["target_node"]]

first_point_cols = ["x_x", "y_x", "z_x"]
second_point_cols = ["x_y", "y_y", "z_y"]
diff_cols = ["dx", "dy", "dz"]


def process_connections(dataframe):
    dataframe[diff_cols] = (
        dataframe[second_point_cols].values - dataframe[first_point_cols].values
    )
    dataframe["euclidean_distance"] = np.sqrt((dataframe[diff_cols] ** 2).sum(axis=1))

    condition_near = dataframe["euclidean_distance"] <= 4.0
    condition_tunnel = (
        ((dataframe["dx"].abs() <= 0.5) & (dataframe["dy"].abs() <= 0.5))
        | ((dataframe["dy"].abs() <= 0.5) & (dataframe["dz"].abs() <= 0.5))
        | ((dataframe["dx"].abs() <= 0.5) & (dataframe["dz"].abs() <= 0.5))
    )
    condition_tunnel_and_not_far = (
        dataframe["euclidean_distance"] <= 11.0
    ) & condition_tunnel

    condition_base_to_entry_point = (
        (dataframe["is_base_x"]) & (dataframe["is_entry_point_y"])
    ) | ((dataframe["is_base_y"]) & (dataframe["is_entry_point_x"]))
    condition_involves_base = dataframe["is_base_x"] | dataframe["is_base_y"]

    dataframe["are_connected"] = (
        (condition_near & ~condition_involves_base)
        | (condition_tunnel_and_not_far & ~condition_involves_base)
        | condition_base_to_entry_point
    )
    return dataframe


nodes_pairs = process_connections(nodes_pairs)
nodes_pairs["d_horizontal"] = np.sqrt(nodes_pairs["dx"] ** 2 + nodes_pairs["dy"] ** 2)
nodes_pairs["d_vertical"] = nodes_pairs["dz"]
nodes_pairs.drop(
    columns=["dx", "dy", "dz", "x_x", "y_x", "z_x", "x_y", "y_y", "z_y"], inplace=True
)
nodes_pairs = nodes_pairs[nodes_pairs["are_connected"] == True]
nodes_pairs.drop(columns=["are_connected"], inplace=True)

d_horizontal = nodes_pairs["d_horizontal"]
d_vertical = nodes_pairs["d_vertical"]
rows_horizontal = d_vertical == 0
rows_ascending = (d_horizontal == 0) & (d_vertical > 0)
rows_descending = (d_horizontal == 0) & (d_vertical < 0)
rows_oblique_ascending = (d_horizontal != 0) & (d_vertical > 0)
rows_oblique_descending = (d_horizontal != 0) & (d_vertical < 0)

nodes_pairs.loc[rows_horizontal, "time_travel"] = (
    nodes_pairs.loc[rows_horizontal, "d_horizontal"] / HORIZONTAL_SPEED
)
nodes_pairs.loc[rows_ascending, "time_travel"] = (
    nodes_pairs.loc[rows_ascending, "d_vertical"] / ASCENDING_SPEED
)
nodes_pairs.loc[rows_descending, "time_travel"] = (
    -nodes_pairs.loc[rows_descending, "d_vertical"] / DESCENDING_SPEED
)
nodes_pairs.loc[rows_oblique_ascending, "time_travel"] = np.maximum(
    nodes_pairs.loc[rows_oblique_ascending, "d_horizontal"] / HORIZONTAL_SPEED,
    nodes_pairs.loc[rows_oblique_ascending, "d_vertical"] / ASCENDING_SPEED,
)
nodes_pairs.loc[rows_oblique_descending, "time_travel"] = np.maximum(
    nodes_pairs.loc[rows_oblique_descending, "d_horizontal"] / HORIZONTAL_SPEED,
    -nodes_pairs.loc[rows_oblique_descending, "d_vertical"] / DESCENDING_SPEED,
)

nodes_pairs.loc[rows_horizontal, "energy_consumption"] = (
    nodes_pairs.loc[rows_horizontal, "d_horizontal"] * HORIZONTAL_ENERGY
)
nodes_pairs.loc[rows_ascending, "energy_consumption"] = (
    nodes_pairs.loc[rows_ascending, "d_vertical"] * ASCENDING_ENERGY
)
nodes_pairs.loc[rows_descending, "energy_consumption"] = (
    -nodes_pairs.loc[rows_descending, "d_vertical"] * DESCENDING_ENERGY
)
nodes_pairs.loc[rows_oblique_ascending, "energy_consumption"] = (
    nodes_pairs.loc[rows_oblique_ascending, "d_horizontal"] * HORIZONTAL_ENERGY
    + nodes_pairs.loc[rows_oblique_ascending, "d_vertical"] * ASCENDING_ENERGY
)
nodes_pairs.loc[rows_oblique_descending, "energy_consumption"] = (
    nodes_pairs.loc[rows_oblique_descending, "d_horizontal"] * HORIZONTAL_ENERGY
    + -nodes_pairs.loc[rows_oblique_descending, "d_vertical"] * DESCENDING_ENERGY
)

nodes_pairs["time_travel"] = nodes_pairs["time_travel"].round(2)
nodes_pairs["energy_consumption"] = nodes_pairs["energy_consumption"].round(2)
nodes_pairs.drop(
    columns=["d_horizontal", "d_vertical", "euclidean_distance"], inplace=True
)

G = nx.from_pandas_edgelist(
    nodes_pairs,
    source="source_node",
    target="target_node",
    edge_attr=["time_travel", "energy_consumption"],
    create_using=nx.DiGraph(),
)

if args.k is not None:
    K_WANTED = max(1, args.k)
else:
    K_WANTED = 1 if "building_1" in BUILDING_NAME else 4
MAX_CLUSTER_SIZE = 99999

service_nodes = building[building["is_base"] == False].index.tolist()
reachable_from_base = nx.single_source_dijkstra_path_length(
    G, active_base, weight="energy_consumption"
)
reachable_to_base = nx.single_source_dijkstra_path_length(
    G.reverse(), active_base, weight="energy_consumption"
)
valid_nodes = [
    n for n in service_nodes if n in reachable_from_base and n in reachable_to_base
]

np.random.seed(90)
coords_array = building.loc[valid_nodes, ["x", "y", "z"]].to_numpy()
_, labels = kmeans2(coords_array, K_WANTED, minit="points", iter=30)

trips = [[] for _ in range(K_WANTED)]
for idx, label in enumerate(labels):
    trips[label].append(valid_nodes[idx])

final_trips = []
for t in trips:
    if len(t) > MAX_CLUSTER_SIZE:
        final_trips.append(t[: len(t) // 2])
        final_trips.append(t[len(t) // 2 :])
    elif t:
        final_trips.append(t)

trips = final_trips
if len(trips) != K_WANTED:
    print(f"NOTE: split large clusters -> running {len(trips)} clusters instead of {K_WANTED}")


def _finite_or_none(value):
    try:
        if value is None:
            return None
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def relative_gap(upper, lower):
    if upper is None or lower is None or upper <= 0:
        return None
    return (upper - lower) / upper


def extract_tours(result, base):
    model = result["model"]
    if not model.num_solutions:
        return []

    x_vars = result["x_vars"]
    tours = []
    for h in result["H"]:
        next_node = {}
        for i, j in result["A"]:
            var = x_vars.get((i, j, h))
            if var is not None and var.x is not None and var.x >= 0.99:
                next_node.setdefault(i, []).append(j)

        if not next_node.get(base):
            continue

        stack = [base]
        path = []
        while stack:
            node = stack[-1]
            if next_node.get(node):
                stack.append(next_node[node].pop())
            else:
                path.append(stack.pop())
        path = path[::-1]

        if len(path) >= 2 and path[0] == base and path[-1] == base:
            tours.append(path)

    return tours


def format_path(path, base):
    parts = ["0"]
    for node in path[1:]:
        parts.append("-0" if node == base else f"-{node}")
    return "".join(parts)


def solve_model(
    name,
    S,
    N,
    A,
    B,
    H,
    graph,
    time_limit,
    mip_gap,
    threads=1,
    verbose=0,
    start_trips=None,
):
    A_set = set(A)
    N_set = set(N)
    base = B[0]

    t = {
        (u, v): data["time_travel"]
        for u, v, data in graph.edges(data=True)
        if (u, v) in A_set
    }
    e = {
        (u, v): data["energy_consumption"]
        for u, v, data in graph.edges(data=True)
        if (u, v) in A_set
    }
    C = BATTERY_CAPACITY

    m = mip.Model(name, solver_name=SOLVER_NAME)
    m.threads = max(1, int(threads))
    m.verbose = verbose
    m.max_mip_gap = mip_gap

    x = {
        (i, j, h): m.add_var(var_type=mip.BINARY, name=f"x_{i}_{j}_{h}")
        for i, j in A
        for h in H
    }
    b = {i: m.add_var(var_type=mip.BINARY, name=f"b_{i}") for i in B}
    f = {
        (i, j, h): m.add_var(lb=0, ub=len(N), name=f"f_{i}_{j}_{h}")
        for i, j in A
        for h in H
    }

    m.objective = mip.minimize(
        mip.xsum(t[i, j] * x[i, j, h] for i, j in A for h in H)
    )

    # (1) Only one base is selected
    m += mip.xsum(b[i] for i in B) == 1

    # (2) Each service node is visited at least once
    for i in S:
        m += mip.xsum(x[j, i, h] for j in N for h in H if (j, i) in A_set) >= 1

    # (3) Flow conservation for x
    for i in N:
        for h in H:
            m += mip.xsum(x[j, i, h] for j in N if (j, i) in A_set) == mip.xsum(
                x[i, j, h] for j in N if (i, j) in A_set
            )

    # (4) At most one departure from the base per trip h (allows <= |H| trips)
    for h in H:
        m += mip.xsum(x[base, j, h] for j in N if (base, j) in A_set) <= b[base]

    # (5) Energy constraint per trip
    for h in H:
        m += mip.xsum(e[i, j] * x[i, j, h] for (i, j) in A) <= C

    # (6) SCF Subtour Elimination
    for i, j in A:
        for h in H:
            m += f[i, j, h] <= len(N) * x[i, j, h]

    S_set = set(S)
    for i in S:
        for h in H:
            inflow = mip.xsum(f[j, i, h] for j in N if (j, i) in A_set)
            outflow = mip.xsum(f[i, j, h] for j in N if (i, j) in A_set)
            visits = mip.xsum(x[j, i, h] for j in N if (j, i) in A_set)
            m += inflow - outflow == visits

    for i in N_set - S_set - set(B):
        for h in H:
            inflow = mip.xsum(f[j, i, h] for j in N if (j, i) in A_set)
            outflow = mip.xsum(f[i, j, h] for j in N if (i, j) in A_set)
            m += inflow - outflow == 0

    # (7) Symmetry Breaking
    for h in range(len(H) - 1):
        m += mip.xsum(x[i, j, H[h]] for (i, j) in A) >= mip.xsum(
            x[i, j, H[h + 1]] for (i, j) in A
        )

    # Complete binary warm start
    if start_trips:
        active_arcs = set()
        for idx, trip in enumerate(start_trips):
            if idx >= len(H):
                break
            h = H[idx]
            for u, v in zip(trip, trip[1:]):
                if (u, v, h) in x:
                    active_arcs.add((u, v, h))
        start_list = [(b[base], 1.0)]
        for key, var in x.items():
            start_list.append((var, 1.0 if key in active_arcs else 0.0))
        m.start = start_list

    started = time.time()
    status = m.optimize(max_seconds=time_limit)
    elapsed = time.time() - started

    upper = _finite_or_none(m.objective_value) if m.num_solutions else None
    lower = _finite_or_none(m.objective_bound)

    return {
        "name": name,
        "S": S,
        "N": N,
        "A": A,
        "H": H,
        "status": status,
        "objective": upper,
        "bound": lower,
        "gap": relative_gap(upper, lower),
        "elapsed": elapsed,
        "model": m,
        "x_vars": x,
        "b_vars": b,
    }


def plot_solution(all_paths, active_base, building, graph):
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection="3d")

    pos_3d = {
        node: (
            building.loc[node, "x"],
            building.loc[node, "y"],
            building.loc[node, "z"],
        )
        for node in graph.nodes()
    }

    if len(all_paths) <= 10:
        cmap = plt.colormaps["tab10"]
    elif len(all_paths) <= 20:
        cmap = plt.colormaps["tab20"]
    else:
        cmap = plt.colormaps["hsv"]

    s_nodes = [n for n in graph.nodes() if n != active_base]
    xs = [pos_3d[n][0] for n in s_nodes]
    ys = [pos_3d[n][1] for n in s_nodes]
    zs = [pos_3d[n][2] for n in s_nodes]
    base_x, base_y, base_z = pos_3d[active_base]

    ax.scatter(
        xs, ys, zs, c="skyblue", s=20, edgecolors="black", alpha=0.8,
        depthshade=True, label="Service Nodes",
    )
    ax.scatter(
        base_x, base_y, base_z, c="magenta", s=180, marker="^",
        edgecolors="black", depthshade=False, label="Base", zorder=5,
    )

    for node in graph.nodes():
        label = "0" if node == active_base else str(node)
        ax.text(pos_3d[node][0], pos_3d[node][1], pos_3d[node][2], label, size=8, zorder=1)

    for idx, path in enumerate(all_paths):
        if len(path) < 2:
            continue
        color = cmap(idx / len(all_paths)) if len(all_paths) > 20 else cmap(idx)
        p_x = [pos_3d[node][0] for node in path]
        p_y = [pos_3d[node][1] for node in path]
        p_z = [pos_3d[node][2] for node in path]
        ax.plot(p_x, p_y, p_z, color=color, linewidth=2, label=f"Trip {idx + 1}")

    ax.set_title("3D Graph")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    if xs and ys and zs:
        ax.set_box_aspect((max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)))
    ax.legend(loc="center left", bbox_to_anchor=(1.07, 0.5), title="Legend")

    plt.tight_layout()
    os.makedirs("docs", exist_ok=True)
    save_path = f"docs/{BUILDING_NAME.replace('.csv', '')}_plot.png"
    plt.savefig(save_path, bbox_inches="tight", dpi=300)
    print(f"Plot saved to {save_path}")
    plt.show()


cluster_results = []
cluster_paths = []
cluster_objective = None
cluster_bound = None
cluster_gap = None
cluster_elapsed = 0.0
cluster_complete = False
cluster_time_limit = (
    args.cluster_time_limit if args.cluster_time_limit is not None else MAX_SECONDS
)

if args.mode in ("clustered", "both"):
    print(
        f"\nRunning clustered MIP with {SOLVER_LABEL} "
        f"(time limit {cluster_time_limit:.0f}s, gap {100 * args.cluster_mip_gap:.1f}% per cluster)..."
    )
    cluster_started = time.time()

    for cluster_idx, t_nodes in enumerate(trips, start=1):
        S = []
        skipped = []
        for node in t_nodes:
            if node == active_base:
                skipped.append(node)
                continue
            try:
                nx.shortest_path(G, active_base, node, weight="energy_consumption")
                nx.shortest_path(G, node, active_base, weight="energy_consumption")
                S.append(node)
            except nx.NetworkXNoPath:
                skipped.append(node)
        if skipped:
            print(f"  Removed {len(skipped)} unreachable nodes: {skipped}")

        if not S:
            print(f"Cluster {cluster_idx}: no service nodes, skipping")
            continue

        intermediate_nodes = set()
        for node in S:
            intermediate_nodes.update(
                nx.shortest_path(G, active_base, node, weight="energy_consumption")
            )
            intermediate_nodes.update(
                nx.shortest_path(G, node, active_base, weight="energy_consumption")
            )

        N_set = {active_base} | set(S) | intermediate_nodes
        N = list(N_set)
        A = [(u, v) for u, v in G.edges if u in N_set and v in N_set]
        B = [active_base]

        G_sub = nx.DiGraph()
        G_sub.add_edges_from(A)
        unreachable_in_sub = [
            n
            for n in S
            if not nx.has_path(G_sub, active_base, n)
            or not nx.has_path(G_sub, n, active_base)
        ]
        if unreachable_in_sub:
            S = [n for n in S if n not in unreachable_in_sub]
            N_set = {active_base} | set(S) | intermediate_nodes
            N = list(N_set)
            A = [(u, v) for u, v in G.edges if u in N_set and v in N_set]

        result = solve_model(
            f"DroneTourPlanning_Cluster_{cluster_idx}",
            S,
            N,
            A,
            B,
            [1],
            G,
            time_limit=cluster_time_limit,
            mip_gap=args.cluster_mip_gap,
            threads=args.threads,
            verbose=0,
        )
        result["cluster"] = cluster_idx
        cluster_results.append(result)

        tours = extract_tours(result, active_base)
        for tour in tours:
            cluster_paths.append(tour)
            print(f"  Trip {len(cluster_paths)}: {format_path(tour, active_base)}")

        if result["objective"] is None:
            print(
                f"Cluster {cluster_idx}: no feasible solution "
                f"(status {result['status'].name})"
            )
        else:
            lb_txt = f"{result['bound']:.2f}" if result["bound"] is not None else "n/a"
            gap_txt = f"{100 * result['gap']:.2f}%" if result["gap"] is not None else "n/a"
            print(
                f"Cluster {cluster_idx}: UB={result['objective']:.2f} "
                f"LB={lb_txt} gap={gap_txt} time={result['elapsed']:.1f}s"
            )

    cluster_elapsed = time.time() - cluster_started
    cluster_complete = (
        len(cluster_results) == len(trips)
        and len(cluster_results) > 0
        and all(r["objective"] is not None for r in cluster_results)
    )
    if cluster_complete:
        cluster_objective = sum(r["objective"] for r in cluster_results)
        if all(r["bound"] is not None for r in cluster_results):
            cluster_bound = sum(r["bound"] for r in cluster_results)
            cluster_gap = relative_gap(cluster_objective, cluster_bound)


global_result = None
global_paths = []
global_objective = None
global_bound = None
global_gap = None
global_elapsed = 0.0
num_global_trips = max(K_WANTED, len(trips))

if args.mode in ("global", "both"):
    H = list(range(1, num_global_trips + 1))
    S = list(valid_nodes)
    N_set = {active_base} | set(S)
    N = list(N_set)
    A = [(u, v) for u, v in G.edges if u in N_set and v in N_set]
    B = [active_base]

    start_trips = (
        sorted(cluster_paths, key=len, reverse=True)
        if (cluster_complete and cluster_paths)
        else None
    )

    print(
        f"\nRunning global MIP with {SOLVER_LABEL} (up to {num_global_trips} trips, "
        f"time limit {args.global_time_limit:.0f}s, warm_start={'YES' if start_trips else 'NO'})..."
    )
    global_result = solve_model(
        "DroneTourPlanning_Global",
        S,
        N,
        A,
        B,
        H,
        G,
        time_limit=args.global_time_limit,
        mip_gap=args.global_mip_gap,
        threads=args.threads,
        verbose=1,
        start_trips=start_trips,
    )
    global_elapsed = global_result["elapsed"]
    global_objective = global_result["objective"]
    global_bound = global_result["bound"]
    global_gap = global_result["gap"]
    global_paths = extract_tours(global_result, active_base)

    if global_objective is None:
        print(f"Global MIP: no feasible solution (status {global_result['status'].name})")
    else:
        lb_txt = f"{global_bound:.2f}" if global_bound is not None else "n/a"
        gap_txt = f"{100 * global_gap:.2f}%" if global_gap is not None else "n/a"
        print(
            f"Global MIP: UB={global_objective:.2f} LB={lb_txt} "
            f"gap={gap_txt} time={global_elapsed:.1f}s"
        )
        for idx, tour in enumerate(global_paths, start=1):
            print(f"  Trip {idx}: {format_path(tour, active_base)}")

kmeans_loss = None
kmeans_gap_vs_bound = None
kmeans_loss_type = None
if cluster_objective is not None and global_result is not None:
    if (
        global_objective is not None
        and global_gap is not None
        and global_gap <= 1e-6
    ):
        kmeans_loss = (
            (cluster_objective - global_objective) / global_objective
            if global_objective > 0
            else None
        )
        kmeans_gap_vs_bound = relative_gap(cluster_objective, global_objective)
        kmeans_loss_type = "exact"
    elif global_bound is not None and global_bound > 0:
        kmeans_loss = (cluster_objective - global_bound) / global_bound
        kmeans_gap_vs_bound = relative_gap(cluster_objective, global_bound)
        kmeans_loss_type = "worst_case_upper_bound"

print("\n===== SUMMARY =====")
if args.mode in ("clustered", "both"):
    if cluster_complete:
        lb_txt = f"{cluster_bound:.2f}" if cluster_bound is not None else "n/a"
        gap_txt = f"{100 * cluster_gap:.2f}%" if cluster_gap is not None else "n/a"
        print(f"K-means clusters: UB={cluster_objective:.2f} LB={lb_txt} gap={gap_txt}")
    else:
        print("K-means clusters: incomplete solution")

if args.mode in ("global", "both"):
    if global_objective is not None:
        lb_txt = f"{global_bound:.2f}" if global_bound is not None else "n/a"
        gap_txt = f"{100 * global_gap:.2f}%" if global_gap is not None else "n/a"
        print(f"Global (H <= {num_global_trips}): UB={global_objective:.2f} LB={lb_txt} gap={gap_txt}")
    else:
        lb_txt = f"{global_bound:.2f}" if global_bound is not None else "n/a"
        print(f"Global (H <= {num_global_trips}): no feasible solution (LB={lb_txt})")

if kmeans_loss is not None:
    if kmeans_loss_type == "exact":
        print(f"K-means extra cost vs global optimum: {100 * kmeans_loss:.2f}%")
    else:
        print(
            f"K-means worst-case extra cost vs global LB: <= {100 * kmeans_loss:.2f}% "
            f"(MIP gap: {100 * kmeans_gap_vs_bound:.2f}%)"
        )
        print(
            "  (il global non ha chiuso al 0%: questo e' il CASO PEGGIORE / limite massimo alla perdita)"
        )

summary = {
    "building": BUILDING_NAME,
    "solver": SOLVER_LABEL,
    "mode": args.mode,
    "global_max_trips": num_global_trips,
    "time_limits": {
        "cluster": cluster_time_limit,
        "global": args.global_time_limit,
    },
    "cluster": None,
    "global": None,
    "gap": {
        "cluster_objective": cluster_objective,
        "cluster_bound": cluster_bound,
        "cluster_solver_gap": cluster_gap,
        "global_objective": global_objective,
        "global_bound": global_bound,
        "global_solver_gap": global_gap,
        "kmeans_loss_vs_lb": kmeans_loss,
        "kmeans_mip_gap_vs_lb": kmeans_gap_vs_bound,
        "kmeans_loss_type": kmeans_loss_type,
    },
}

if args.mode in ("clustered", "both"):
    summary["cluster"] = {
        "complete": cluster_complete,
        "objective": cluster_objective,
        "bound": cluster_bound,
        "solver_gap": cluster_gap,
        "elapsed": cluster_elapsed,
        "clusters": [
            {
                "cluster": r["cluster"],
                "status": r["status"].name,
                "objective": r["objective"],
                "bound": r["bound"],
                "solver_gap": r["gap"],
                "elapsed": r["elapsed"],
                "nodes": len(r["S"]),
                "trips": [
                    format_path(tour, active_base)
                    for tour in extract_tours(r, active_base)
                ],
            }
            for r in cluster_results
        ],
    }

if global_result is not None:
    summary["global"] = {
        "status": global_result["status"].name,
        "objective": global_objective,
        "bound": global_bound,
        "solver_gap": global_gap,
        "elapsed": global_elapsed,
        "nodes": len(global_result["S"]),
        "trips": [format_path(tour, active_base) for tour in global_paths],
    }

if args.output_json:
    output_dir = os.path.dirname(os.path.abspath(args.output_json))
    os.makedirs(output_dir, exist_ok=True)
    with open(args.output_json, "w") as output_file:
        json.dump(summary, output_file, indent=2)
    print(f"JSON summary saved to {args.output_json}")

plot_paths = cluster_paths if cluster_paths else global_paths
if not args.no_plot:
    if plot_paths:
        plot_solution(plot_paths, active_base, building, G)
    else:
        print("No solution available to plot")
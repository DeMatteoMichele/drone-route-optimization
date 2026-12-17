"""Check the tours stored in a JSON summary against the flight graph.

    python -m drone_routing.verify results/building_2_gap.json

For every stored solution, checks that each tour starts and ends at the
base and only uses arcs of the graph, that no trip exceeds the battery,
that the tours cover every inspection point and that their total flight
time equals the stored objective.
"""

import argparse
import json
import sys

from drone_routing.clustering import valid_service_nodes
from drone_routing.data import BUILDINGS, build_graph, load_building


def parse_tour(text, base):
    """Inverse of model.format_path: the base is written as 0."""
    return [base if node == "0" else int(node) for node in text.split("-")]


def check_tours(name, tours, objective, graph, base, battery, required):
    errors = []
    total_time = 0.0
    covered = set()
    for k, tour in enumerate(tours, start=1):
        if tour[0] != base or tour[-1] != base:
            errors.append(f"{name}, trip {k}: does not start and end at the base")
        arcs = list(zip(tour, tour[1:]))
        missing = [arc for arc in arcs if not graph.has_edge(*arc)]
        if missing:
            errors.append(f"{name}, trip {k}: arcs not in the graph: {missing[:5]}")
            continue
        energy = sum(graph.edges[arc]["energy_consumption"] for arc in arcs)
        if energy > battery + 1e-6:
            errors.append(f"{name}, trip {k}: energy {energy:.2f} > battery {battery}")
        total_time += sum(graph.edges[arc]["time_travel"] for arc in arcs)
        covered.update(tour)

    uncovered = required - covered
    if uncovered:
        errors.append(f"{name}: {len(uncovered)} inspection points not covered")
    if objective is not None and abs(total_time - objective) > 0.01:
        errors.append(f"{name}: flight time {total_time:.2f} != stored objective {objective:.2f}")

    status = "OK" if not errors else "FAILED"
    print(
        f"{name}: {len(tours)} trip{'s' if len(tours) != 1 else ''}, "
        f"{len(required & covered)}/{len(required)} points covered, "
        f"flight time {total_time:.2f} -> {status}"
    )
    return errors


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m drone_routing.verify", description=__doc__)
    parser.add_argument("summary", help="JSON summary written with --output-json")
    args = parser.parse_args(argv)

    with open(args.summary) as f:
        summary = json.load(f)

    building_name = summary["building"]
    cfg = BUILDINGS[building_name]
    building, base = load_building(building_name, cfg)
    graph = build_graph(building)
    required = set(valid_service_nodes(graph, building, base))

    errors = []
    checked = 0
    if summary.get("cluster") and summary["cluster"].get("complete"):
        tours = [
            parse_tour(t, base) for c in summary["cluster"]["clusters"] for t in c["trips"]
        ]
        errors += check_tours(
            "clustered", tours, summary["cluster"]["objective"], graph, base,
            cfg.battery_capacity, required,
        )
        checked += 1
    if summary.get("global") and summary["global"].get("trips"):
        tours = [parse_tour(t, base) for t in summary["global"]["trips"]]
        errors += check_tours(
            "global", tours, summary["global"]["objective"], graph, base,
            cfg.battery_capacity, required,
        )
        checked += 1

    if not checked:
        errors.append("no complete solution to check")
    for error in errors:
        print(f"ERROR: {error}")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()

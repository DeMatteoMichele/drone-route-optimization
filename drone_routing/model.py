"""MILP model: minimum-time tours from the base under a battery limit per trip."""

import math
import sys
import time

import mip


def resolve_solver(choice):
    """Return the python-mip solver name and a label for the requested solver."""
    try:
        import highsbox  # noqa: F401  (ships the HiGHS library used by python-mip)
    except ImportError:
        pass

    has_highs = hasattr(mip, "HIGHS")
    has_gurobi = hasattr(mip, "GRB")

    if choice == "highs":
        if not has_highs:
            print("ERROR: HiGHS is not available (pip install highsbox).")
            sys.exit(1)
        return mip.HIGHS, "HiGHS"
    if choice == "gurobi":
        if not has_gurobi:
            print("ERROR: Gurobi is not available in this environment.")
            sys.exit(1)
        return mip.GRB, "Gurobi"
    if choice == "cbc":
        return mip.CBC, "CBC"

    # auto
    if has_highs:
        return mip.HIGHS, "HiGHS"
    print("NOTE: HiGHS not found, falling back to CBC (slower).")
    return mip.CBC, "CBC"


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


def solve_model(
    name,
    S,
    N,
    A,
    B,
    H,
    graph,
    *,
    battery_capacity,
    solver_name,
    time_limit,
    mip_gap,
    threads=1,
    verbose=0,
    start_trips=None,
):
    """Build and solve the MILP.

    S: service nodes to inspect; N: all nodes (base, service and transit);
    A: arcs; B: candidate bases (one in practice); H: trips.
    start_trips, if given, is a list of tours used as a warm start.
    """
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
    C = battery_capacity

    m = mip.Model(name, solver_name=solver_name)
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

    m.objective = mip.minimize(mip.xsum(t[i, j] * x[i, j, h] for i, j in A for h in H))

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

    # (6) Single-commodity flow (SCF) subtour elimination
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

    # (7) Symmetry breaking: trip h uses at least as many arcs as trip h + 1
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


def extract_tours(result, base):
    """Closed tours from the base, one per trip with a solution."""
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

        # Hierholzer: an Eulerian circuit through the arcs of trip h.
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
    """Tour as text, with the base shown as 0: 0-14-11-8-0."""
    parts = ["0"]
    for node in path[1:]:
        parts.append("-0" if node == base else f"-{node}")
    return "".join(parts)

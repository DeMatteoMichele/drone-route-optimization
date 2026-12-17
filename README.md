# Drone Route Optimization

Minimum-time inspection tours for a drone around a 3D building, solved as a mixed-integer linear program (MILP). On a 696-point building, a K-means decomposition finds in 3 minutes the tours that a 2-hour global solve cannot improve.

![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![Solver: HiGHS](https://img.shields.io/badge/solver-HiGHS-orange)
[![License: GPL v3](https://img.shields.io/badge/license-GPLv3-blue)](LICENSE)

<p align="center">
  <img src="docs/images/building_2_tours.png" width="640" alt="Four inspection tours around building 2, one colour per trip">
</p>

## Highlights

- **MILP with a battery limit per trip** and single-commodity flow (SCF) subtour elimination. The global model of the larger building has 37,377 variables.
- **K-means decomposition**: one cluster of inspection points per trip, each solved as a small single-trip MILP.
- **Same result as a 2-hour global solve, in 3 minutes**: the clustered approach takes 178 s, and the global MILP, started from its solution, finds nothing better in 7,200 s.
- **Checked results**: a verification command recomputes the stored tours on the flight graph (coverage, battery, flight time).

## The problem

A drone has to inspect every point of a 3D grid around a building and minimise the total flight time. Every trip starts and ends at a charging base on the ground, and no trip can use more energy than the battery holds. The drone recharges at the base between trips. Climbing is slow and expensive, descending is cheap, and the drone can only fly between nearby or axis-aligned points.

| | Building 1 | Building 2 |
|---|---:|---:|
| Inspection points | 64 | 696 |
| Trips (clusters) | 1 | 4 |
| Battery capacity | 3,600 | 21,600 |

The complete problem and model are in [docs/formulation.pdf](docs/formulation.pdf).

## Approach

```mermaid
flowchart LR
    A[Inspection points] --> B[Flight graph<br/>time and energy per arc]
    B --> C[Reachability<br/>Dijkstra from and to the base]
    C --> D[K-means<br/>one cluster per trip]
    D --> E[One MILP per cluster]
    E --> F[Tours and JSON summary]
    C --> G[Global MILP<br/>all points, K trips]
    E -. warm start .-> G
```

1. **Flight graph.** Arcs connect close or axis-aligned points, and the base connects to the entry points of the building. Each arc gets a flight time and an energy cost from its horizontal and vertical components.
2. **Reachability.** Points that cannot be reached from the base, or cannot fly back to it, are dropped.
3. **Clustering.** K-means splits the points into one cluster per trip.
4. **One MILP per cluster.** Each cluster is a single-trip MILP. The minimum-energy paths between the base and the cluster add transit nodes, which the drone may cross without inspecting them.
5. **Global MILP.** For comparison, the same model with K trips covers the whole building at once.

### Model

With binary variables $x_{ij}^h$ (trip $h$ flies along arc $(i,j)$) and flow variables $f_{ij}^h$:

$$
\begin{aligned}
\min\ & \sum_{h \in H} \sum_{(i,j) \in A} t_{ij}\, x_{ij}^h \\
\text{s.t.}\ & \sum_{h \in H} \sum_{j} x_{ji}^h \ge 1 && \forall i \in S && \text{every point inspected} \\
& \sum_{j} x_{ji}^h = \sum_{j} x_{ij}^h && \forall i \in N,\ h \in H && \text{flow balance} \\
& \sum_{(i,j) \in A} e_{ij}\, x_{ij}^h \le C && \forall h \in H && \text{battery} \\
& f_{ij}^h \le |N|\, x_{ij}^h && \forall (i,j) \in A,\ h \in H && \text{SCF} \\
& \sum_{j} f_{ji}^h - \sum_{j} f_{ij}^h = \sum_{j} x_{ji}^h && \forall i \in S,\ h \in H && \text{SCF}
\end{aligned}
$$

The model also allows at most one departure from the base per trip, conserves flow at transit nodes and breaks the symmetry between trips. Each inspected point absorbs one unit of flow per visit and only the base can supply it, so every trip stays connected to the base.

## Results

Building 2 with HiGHS and K = 4 trips; the global model runs for at most two hours:

| Approach | Wall time | Total flight time | Lower bound | Solver gap |
|---|---:|---:|---:|---:|
| K-means + one MILP per cluster | **178 s** | **2,407.46** | 2,068.92 | 14.1 % |
| Global MILP, warm-started from the clustered tours | 7,200 s (time limit) | 2,407.46 | 1,719.32 | 28.6 % |

The global MILP cannot improve the clustered tours in two hours, and its lower bound stays far from them. The clustered bound is the sum of the cluster bounds, so it only holds for the clustered problem.

The run is stored in [results/building_2_gap.json](results/building_2_gap.json) and comes from an earlier version of the code. `python -m drone_routing.verify` checks that its tours are valid for the current model: coverage, battery and flight time.

## Getting started

Tested with Python 3.12.

```bash
git clone https://github.com/DeMatteoMichele/drone-route-optimization.git
cd drone-route-optimization
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Building 1: one trip, about 10 s
python -m drone_routing building_1.csv --mode clustered

# Check the stored building 2 tours
python -m drone_routing.verify results/building_2_gap.json
```

The run prints the tours and a summary, and saves a 3D plot to `results/`.

### Options

| Option | Description |
|---|---|
| `building` | `building_1.csv` or `building_2.csv` (default), read from `data/` |
| `--mode` | `clustered`, `global` or `both` (default) |
| `--solver` | `highs`, `gurobi` or `cbc`; by default HiGHS, with CBC as a fallback |
| `--k` | number of clusters, that is of trips |
| `--cluster-time-limit`, `--global-time-limit` | time limit of each cluster MILP and of the global MILP, in seconds |
| `--cluster-mip-gap`, `--global-mip-gap` | relative gap at which the solver stops |
| `--threads` | solver threads |
| `--no-plot`, `--plot-path` | skip the plot, or choose where to save it |
| `--output-json` | write the JSON summary to this path |

## Repository structure

```text
drone_routing/          Python package
├── cli.py              command line, run summary and JSON output
├── data.py             building parameters, charging base, flight graph
├── clustering.py       reachability, K-means, per-cluster subproblem
├── model.py            MILP model and solver selection
├── plot.py             3D plot of the tours
└── verify.py           checks stored tours against the flight graph
data/                   inspection points of the two buildings
docs/                   formulation (LaTeX and PDF) and README images
results/                stored run on building 2
```

## Team

Course project for Foundations of Operations Research at Politecnico di Milano (2026), by Michele De Matteo, Andrea Compagnoni and Davis Crippa.

## License

The code is released under the [GNU General Public License v3](LICENSE). The problem statement and the building data in `data/` were provided by the course and are not covered by the license.

"""Building data: inspection points, charging base and flight graph."""

import os
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

# Drone dynamics: speed and energy per unit of distance for each kind of move.
ASCENDING_SPEED = 1.0
DESCENDING_SPEED = 2.0
HORIZONTAL_SPEED = 1.5

ASCENDING_ENERGY = 50
DESCENDING_ENERGY = 5
HORIZONTAL_ENERGY = 10

Z_BASE = 0


@dataclass(frozen=True)
class BuildingConfig:
    """Instance parameters of one building."""

    x_base_range: range  # candidate x coordinates of the charging base
    y_base_range: range  # candidate y coordinates of the charging base
    y_entry_point: float  # points with y <= this value connect to the base
    battery_capacity: float  # energy available for one trip
    default_k: int  # default number of clusters (one trip each)
    cluster_time_limit: float  # default time limit of each cluster MILP, in seconds


BUILDINGS = {
    "building_1.csv": BuildingConfig(
        x_base_range=range(-8, 6),
        y_base_range=range(-17, -14),
        y_entry_point=-12.5,
        battery_capacity=3600,
        default_k=1,
        cluster_time_limit=6000,
    ),
    "building_2.csv": BuildingConfig(
        x_base_range=range(-10, 11),
        y_base_range=range(-31, -29),
        y_entry_point=-20.0,
        battery_capacity=21600,
        default_k=4,
        cluster_time_limit=1500,
    ),
}


def load_building(building_name, cfg):
    """Read the inspection points and add the charging base.

    The base is the candidate point closest (in the xy plane) to the
    centroid of the building. Returns the table of all points, indexed
    from 1, and the index of the base.
    """
    nodes = pd.read_csv(os.path.join(DATA_DIR, building_name))
    nodes["is_base"] = False
    nodes["is_entry_point"] = nodes["y"] <= cfg.y_entry_point

    bases = pd.DataFrame(
        [
            {"x": x, "y": y, "z": Z_BASE, "is_base": True, "is_entry_point": False}
            for x in cfg.x_base_range
            for y in cfg.y_base_range
        ]
    )
    dist_centroid = np.hypot(
        bases["x"] - nodes["x"].mean(), bases["y"] - nodes["y"].mean()
    )
    selected_base = bases.loc[[dist_centroid.idxmin()]]

    building = pd.concat([nodes, selected_base], ignore_index=True)
    building.index += 1
    active_base = building.index[building["is_base"]].item()
    return building, active_base


def _connect(pairs):
    """Mark which ordered pairs of points the drone can fly between."""
    first_point_cols = ["x_x", "y_x", "z_x"]
    second_point_cols = ["x_y", "y_y", "z_y"]
    diff_cols = ["dx", "dy", "dz"]

    pairs[diff_cols] = pairs[second_point_cols].values - pairs[first_point_cols].values
    pairs["euclidean_distance"] = np.sqrt((pairs[diff_cols] ** 2).sum(axis=1))

    # Close points, or points aligned along one axis up to 11 apart ("tunnels").
    condition_near = pairs["euclidean_distance"] <= 4.0
    condition_tunnel = (
        ((pairs["dx"].abs() <= 0.5) & (pairs["dy"].abs() <= 0.5))
        | ((pairs["dy"].abs() <= 0.5) & (pairs["dz"].abs() <= 0.5))
        | ((pairs["dx"].abs() <= 0.5) & (pairs["dz"].abs() <= 0.5))
    )
    condition_tunnel_and_not_far = (pairs["euclidean_distance"] <= 11.0) & condition_tunnel

    # The base only connects to the entry points of the building.
    condition_base_to_entry_point = (pairs["is_base_x"] & pairs["is_entry_point_y"]) | (
        pairs["is_base_y"] & pairs["is_entry_point_x"]
    )
    condition_involves_base = pairs["is_base_x"] | pairs["is_base_y"]

    pairs["are_connected"] = (
        (condition_near & ~condition_involves_base)
        | (condition_tunnel_and_not_far & ~condition_involves_base)
        | condition_base_to_entry_point
    )
    return pairs


def _add_costs(pairs):
    """Flight time and energy of each arc.

    Oblique moves take the slower of their horizontal and vertical
    components and consume the energy of both.
    """
    d_horizontal = pairs["d_horizontal"]
    d_vertical = pairs["d_vertical"]
    rows_horizontal = d_vertical == 0
    rows_ascending = (d_horizontal == 0) & (d_vertical > 0)
    rows_descending = (d_horizontal == 0) & (d_vertical < 0)
    rows_oblique_ascending = (d_horizontal != 0) & (d_vertical > 0)
    rows_oblique_descending = (d_horizontal != 0) & (d_vertical < 0)

    pairs.loc[rows_horizontal, "time_travel"] = (
        pairs.loc[rows_horizontal, "d_horizontal"] / HORIZONTAL_SPEED
    )
    pairs.loc[rows_ascending, "time_travel"] = (
        pairs.loc[rows_ascending, "d_vertical"] / ASCENDING_SPEED
    )
    pairs.loc[rows_descending, "time_travel"] = (
        -pairs.loc[rows_descending, "d_vertical"] / DESCENDING_SPEED
    )
    pairs.loc[rows_oblique_ascending, "time_travel"] = np.maximum(
        pairs.loc[rows_oblique_ascending, "d_horizontal"] / HORIZONTAL_SPEED,
        pairs.loc[rows_oblique_ascending, "d_vertical"] / ASCENDING_SPEED,
    )
    pairs.loc[rows_oblique_descending, "time_travel"] = np.maximum(
        pairs.loc[rows_oblique_descending, "d_horizontal"] / HORIZONTAL_SPEED,
        -pairs.loc[rows_oblique_descending, "d_vertical"] / DESCENDING_SPEED,
    )

    pairs.loc[rows_horizontal, "energy_consumption"] = (
        pairs.loc[rows_horizontal, "d_horizontal"] * HORIZONTAL_ENERGY
    )
    pairs.loc[rows_ascending, "energy_consumption"] = (
        pairs.loc[rows_ascending, "d_vertical"] * ASCENDING_ENERGY
    )
    pairs.loc[rows_descending, "energy_consumption"] = (
        -pairs.loc[rows_descending, "d_vertical"] * DESCENDING_ENERGY
    )
    pairs.loc[rows_oblique_ascending, "energy_consumption"] = (
        pairs.loc[rows_oblique_ascending, "d_horizontal"] * HORIZONTAL_ENERGY
        + pairs.loc[rows_oblique_ascending, "d_vertical"] * ASCENDING_ENERGY
    )
    pairs.loc[rows_oblique_descending, "energy_consumption"] = (
        pairs.loc[rows_oblique_descending, "d_horizontal"] * HORIZONTAL_ENERGY
        + -pairs.loc[rows_oblique_descending, "d_vertical"] * DESCENDING_ENERGY
    )

    pairs["time_travel"] = pairs["time_travel"].round(2)
    pairs["energy_consumption"] = pairs["energy_consumption"].round(2)
    return pairs


def build_graph(building):
    """Directed flight graph with `time_travel` and `energy_consumption` on each arc."""
    pairs = (
        building.rename_axis("source_node")
        .reset_index()
        .merge(building.rename_axis("target_node").reset_index(), how="cross")
    )
    pairs = pairs[pairs["source_node"] != pairs["target_node"]]

    pairs = _connect(pairs)
    pairs["d_horizontal"] = np.sqrt(pairs["dx"] ** 2 + pairs["dy"] ** 2)
    pairs["d_vertical"] = pairs["dz"]
    pairs.drop(
        columns=["dx", "dy", "dz", "x_x", "y_x", "z_x", "x_y", "y_y", "z_y"], inplace=True
    )
    pairs = pairs[pairs["are_connected"]]
    pairs.drop(columns=["are_connected"], inplace=True)

    pairs = _add_costs(pairs)
    pairs.drop(columns=["d_horizontal", "d_vertical", "euclidean_distance"], inplace=True)

    return nx.from_pandas_edgelist(
        pairs,
        source="source_node",
        target="target_node",
        edge_attr=["time_travel", "energy_consumption"],
        create_using=nx.DiGraph(),
    )

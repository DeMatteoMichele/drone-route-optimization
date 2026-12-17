"""3D plot of the inspection points, the base and the tours."""

import os

import matplotlib.pyplot as plt


def plot_solution(all_paths, active_base, building, graph, save_path):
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
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight", dpi=300)
    print(f"Plot saved to {save_path}")
    plt.show()

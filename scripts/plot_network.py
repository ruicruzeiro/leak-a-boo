"""Figure: Area A of L-Town with the step-testing zones, closed pipes, sensors and inlets.

Usage (from the repo root):  python scripts/plot_network.py  ->  figures/area_a_zones.pdf/.png
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.network import area_a_junctions, area_a_model, partition_zones, pressure_sensors  # noqa: E402

ZONE_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]  # validated categorical order
INK, MUTED = "#1f1f1e", "#6b6a64"


def main():
    os.chdir(ROOT)
    cfg = yaml.safe_load(open("config.yaml"))
    inp = cfg["paths"]["inp"]
    wn = area_a_model(inp)
    junctions = set(area_a_junctions(wn))
    sensors = [s for s in pressure_sensors(inp) if s in wn.node_name_list]
    zones, boundary = partition_zones(wn, k=cfg["network"]["n_zones"],
                                      seed=cfg["network"]["partition_seed"])
    zone_of = {n: z for z, zn in enumerate(zones) for n in zn}
    closed = {p: i + 1 for i, b in enumerate(boundary[:-1]) for p in b}  # pipe -> closure step
    xy = {n: wn.get_node(n).coordinates for n in wn.node_name_list}

    plt.rcParams.update({"font.family": "serif", "font.size": 8})
    fig, ax = plt.subplots(figsize=(3.5, 3.6))  # IEEE single column

    # pipes coloured by zone (pipes between zones in light gray)
    for pname in wn.pipe_name_list:
        p = wn.get_link(pname)
        a, b = p.start_node_name, p.end_node_name
        if pname in closed:
            continue
        za, zb = zone_of.get(a), zone_of.get(b)
        c = ZONE_COLORS[za] if za is not None and za == zb else "#c3c2b7"
        ax.plot([xy[a][0], xy[b][0]], [xy[a][1], xy[b][1]], color=c, lw=0.9,
                solid_capstyle="round", zorder=1)

    # closed pipes (valves) as black ticks at the pipe midpoint
    for pname in closed:
        p = wn.get_link(pname)
        (x1, y1), (x2, y2) = xy[p.start_node_name], xy[p.end_node_name]
        ax.plot([x1, x2], [y1, y2], color=INK, lw=0.9, zorder=2)
        ax.plot((x1 + x2) / 2, (y1 + y2) / 2, marker="o", ms=3.2, mfc="white",
                mec=INK, mew=0.9, zorder=4)

    # sensors and inlets
    sx = np.array([xy[s] for s in sensors])
    ax.scatter(sx[:, 0], sx[:, 1], marker="^", s=14, c=INK, edgecolors="white",
               linewidths=0.5, zorder=5)
    for inlet in ["n300", "n111"]:
        ax.scatter(*xy[inlet], marker="s", s=30, c="white", edgecolors=INK, linewidths=1.1, zorder=6)

    # direct zone labels, one per connected part of each zone, placed on the node closest
    # to the part's centroid (identity is never colour-alone)
    import networkx as nx
    G = nx.Graph([(wn.get_link(p).start_node_name, wn.get_link(p).end_node_name)
                  for p in wn.pipe_name_list if p not in closed])
    for z, zn in enumerate(zones):
        for part in nx.connected_components(G.subgraph(zn)):
            if len(part) < 15:
                continue
            pts = np.array([xy[n] for n in part])
            c = pts.mean(axis=0)
            cx, cy = pts[np.argmin(((pts - c) ** 2).sum(1))]
            ax.text(cx, cy, f"Z{z + 1}", ha="center", va="center", fontsize=7, fontweight="bold",
                    color=INK, zorder=7,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=ZONE_COLORS[z], lw=1.0))

    handles = [Line2D([], [], color=ZONE_COLORS[z], lw=2,
                      label=f"Zone {z + 1} ({len(zones[z])} nodes)") for z in range(len(zones))]
    handles += [
        Line2D([], [], ls="", marker="o", ms=4, mfc="white", mec=INK, label="Closed pipe"),
        Line2D([], [], ls="", marker="^", ms=5, color=INK, label="Pressure sensor"),
        Line2D([], [], ls="", marker="s", ms=5, mfc="white", mec=INK, label="Inlet (PRV)"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2,
              frameon=False, fontsize=6.5, handlelength=1.5, columnspacing=1.0)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout(pad=0.2)
    os.makedirs("figures", exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"figures/area_a_zones.{ext}", dpi=300, bbox_inches="tight")
    print("Saved figures/area_a_zones.pdf/.png")


if __name__ == "__main__":
    main()

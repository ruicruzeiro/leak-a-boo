"""Step-testing baseline, metrics and figure (Sections III-G and III-H)."""
from __future__ import annotations

import numpy as np

from .network import DMA, Zones


def step_test(q, q_nom, zones: Zones, tau: float) -> np.ndarray:
    """Zone with the largest flow drop in excess of the leak-free drop, if above
    ``tau``, otherwise the inlet zone. Every junction of that zone gets the same score."""
    if zones.K == 1:
        return np.zeros((len(q), len(zones.zone)))
    excess = (q[:, :-1] - q[:, 1:]) - (q_nom[:-1] - q_nom[1:])
    zone = np.where(excess.max(1) > tau, excess.argmax(1), zones.K - 1)
    return (np.asarray(zones.zone)[None] == zone[:, None]).astype(float)


def fit_tau(q, q_nom, zones: Zones, true_zone) -> float:
    """Threshold with the best zone accuracy on the validation set."""
    if zones.K == 1:
        return 0.0
    excess = ((q[:, :-1] - q[:, 1:]) - (q_nom[:-1] - q_nom[1:])).max(1)
    zone = np.asarray(zones.zone)
    accuracy = lambda t: (zone[step_test(q, q_nom, zones, t).argmax(1)] == true_zone).mean()
    return float(max(np.quantile(excess, np.linspace(0, 1, 101)), key=accuracy))


def metrics(scores, true, dma: DMA, zones: Zones) -> dict:
    """Junctions are inspected in decreasing order of score. Ties are inspected in
    random order, so the expected length is used."""
    L = dma.node_length()
    s_true = scores[np.arange(len(true)), true][:, None]
    above, tied = scores > s_true, scores == s_true
    inspect = (above * L).sum(1) + L[true] + ((tied * L).sum(1) - L[true]) / 2
    rank = above.sum(1) + 1 + (tied.sum(1) - 1) / 2
    zone = np.asarray(zones.zone)
    zone_pred = zone[scores.argmax(1)]
    pct = 100 * inspect / L.sum()
    return {"inspect_median_pct": float(np.median(pct)),
            "inspect_p90_pct": float(np.percentile(pct, 90)),
            "top10": float((rank <= 10).mean()),
            "zone_acc": float((zone_pred == zone[true]).mean()),
            "n": int(len(true))}


def table(results: dict) -> str:
    cols = ["inspect_median_pct", "inspect_p90_pct", "top10", "zone_acc", "n"]
    head = ["Test set", "K", "Method", "Inspection median (%)", "Inspection p90 (%)",
            "Top-10", "Zone accuracy", "Campaigns"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for (test, K, method), r in results.items():
        vals = [f"{r[c]:.3g}" for c in cols]
        lines.append(f"| {test} | {K} | {method} | " + " | ".join(vals) + " |")
    return "\n".join(lines)


def figure(dma: DMA, zones: Zones, path):
    """Map of the DMA with the step-testing zones, in the style of Fig. 1 of the paper."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import networkx as nx
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.family": "serif", "font.size": 8})
    colors = ["#3b6fd6", "#e2623b", "#3fa874", "#e8a62b", "#e07fa9", "#8c6bd1", "#6b6b6b"]
    xy, zone = np.array(dma.coords), np.asarray(zones.zone)
    closed = {l for c in zones.closures for l in c}
    fig, ax = plt.subplots(figsize=(3.5, 3.2))
    for (i, j), name in zip(dma.edges, dma.edge_links):
        ax.plot(*xy[[i, j]].T, lw=0.9, color=colors[min(zone[i], zone[j])], zorder=1)
        if name in closed:
            ax.scatter(*xy[[i, j]].mean(0), s=10, fc="white", ec="k", lw=0.7, zorder=3)
    ax.scatter(*xy[dma.sensor_idx].T, marker="^", s=7, color="k", zorder=4)
    ax.scatter(*xy[dma.inlet_idx].T, marker="s", s=40, fc="white", ec="k", lw=1.0, zorder=4)
    # one label per connected part of each zone, at the junction nearest to its centre
    g = dma.graph()
    for k in range(zones.K):
        for part in nx.connected_components(g.subgraph(np.where(zone == k)[0])):
            part = list(part)
            if len(part) < 10:
                continue
            c = xy[part].mean(0)
            at = xy[part][np.argmin(((xy[part] - c) ** 2).sum(1))]
            ax.text(*at, f"Z{k + 1}", ha="center", va="center", fontsize=6, fontweight="bold",
                    zorder=5, bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="0.3", lw=0.6))
    handles = [Line2D([], [], color=colors[k], lw=1.5,
                      label=f"Zone {k + 1} ({(zone == k).sum()} nodes)") for k in range(zones.K)]
    handles += [Line2D([], [], ls="", marker="o", mfc="white", mec="k", label="Closed pipe"),
                Line2D([], [], ls="", marker="^", color="k", label="Pressure sensor"),
                Line2D([], [], ls="", marker="s", mfc="white", mec="k", label="Inlet (PRV)")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2,
              frameon=False, fontsize=7, handlelength=1.8, columnspacing=1.2)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(str(path).replace(".pdf", ".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

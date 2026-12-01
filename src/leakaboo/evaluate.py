"""Baselines, metrics and figure (Sections III-G and III-H)."""
from __future__ import annotations

import numpy as np

from .network import DMA, Zones


# ------------------------------------------------------------------ step testing
def _zone_scores(q, q_nom, c, tau):
    """(B, c + 1): excess flow drop at each of the first ``c`` closures, and ``tau`` for
    the zone that was not isolated."""
    excess = (q[:, :c] - q[:, 1:c + 1]) - (q_nom[:c] - q_nom[1:c + 1])
    return np.c_[excess, np.full(len(q), tau)]


def step_test(q, q_nom, zones: Zones, c: int, tau: float) -> np.ndarray:
    """Score of each junction after ``c`` closures. The isolated zones are ranked by their
    flow drop in excess of the leak-free drop; the zone that is still supplied is placed
    as if its excess were ``tau``. Every junction of a zone gets the score of its zone."""
    zone = np.asarray(zones.truncate(c).zone)
    if c == 0:
        return np.zeros((len(q), len(zone)))
    return _zone_scores(q, q_nom, c, tau)[:, zone]


def fit_tau(q, q_nom, zones: Zones, c: int, true_node) -> float:
    """Threshold with the best zone accuracy on the validation set."""
    if c == 0:
        return 0.0
    zone = np.asarray(zones.truncate(c).zone)[true_node]
    excess = _zone_scores(q, q_nom, c, 0.0)[:, :c]
    accuracy = lambda t: (_zone_scores(q, q_nom, c, t).argmax(1) == zone).mean()
    return float(max(np.quantile(excess, np.linspace(0, 1, 201)), key=accuracy))


# ------------------------------------------------------------------ correlation
def correlation(rp, rq, sig_p, sig_q, nominal, active, c, p_scale, q_scale) -> np.ndarray:
    """Model-based baseline: Pearson correlation between the measured residuals and the
    residuals simulated with a leak at each junction, over the sensors still supplied and
    the inlet flow at the first ``c + 1`` steps. Pressures and flows are scaled as for the
    GNN. ``sig_p`` (N, K, M) and ``sig_q`` (N, K) are the simulated leak signatures."""
    s = slice(0, c + 1)
    m = active[s]
    x = np.c_[rp[:, s][:, m] / p_scale, rq[:, s] / q_scale]
    y = np.c_[(sig_p - nominal["p"])[:, s][:, m] / p_scale, (sig_q - nominal["q"])[:, s] / q_scale]
    std = lambda a: (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-12)
    return std(x) @ std(y).T / x.shape[1]


# ------------------------------------------------------------------ metrics
def metrics(scores, true, dma: DMA, zones: Zones, dist) -> dict:
    """Junctions are inspected in decreasing order of score, ties in random order, so
    expected values are used. ``zones`` is always the full partition, whatever the number
    of closures, so the zone accuracy means the same in every case."""
    L = dma.node_length()
    s_true = scores[np.arange(len(true)), true][:, None]
    above, tied = scores > s_true, scores == s_true
    inspect = (above * L).sum(1) + L[true] + ((tied * L).sum(1) - L[true]) / 2
    rank = above.sum(1) + 1 + (tied.sum(1) - 1) / 2
    top = scores == scores.max(1, keepdims=True)
    zone = np.asarray(zones.zone)
    n_top = top.sum(1)
    zone_acc = (top & (zone[None] == zone[true][:, None])).sum(1) / n_top
    distance = (top * dist[true]).sum(1) / n_top
    pct = 100 * inspect / L.sum()
    return {"inspect_median_pct": float(np.median(pct)),
            "inspect_p90_pct": float(np.percentile(pct, 90)),
            "top10": float((rank <= 10).mean()),
            "zone_acc": float(zone_acc.mean()),
            "distance_median_m": float(np.median(distance)),
            "n": int(len(true))}


COLS = ["inspect_median_pct", "inspect_p90_pct", "top10", "zone_acc", "distance_median_m", "n"]
HEAD = ["Inspection median (%)", "Inspection p90 (%)", "Top-10", "Zone accuracy",
        "Distance median (m)", "Campaigns"]


def table(results: dict, key_names=("Test set", "K", "Closures", "Method")) -> str:
    """``results`` maps a key tuple to a list of metric dicts, one per repetition.
    With several repetitions, the mean and standard deviation are given."""
    head = list(key_names) + HEAD + ["Repetitions"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for key, runs in results.items():
        vals = []
        for c in COLS:
            v = np.array([r[c] for r in runs], float)
            vals.append(f"{v.mean():.3g}" + (f" ± {v.std(ddof=1):.2g}" if len(v) > 1 and c != "n" else ""))
        lines.append("| " + " | ".join(map(str, key)) + " | " + " | ".join(vals) + f" | {len(runs)} |")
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
        ax.plot(*xy[[i, j]].T, lw=0.9, color=colors[min(zone[i], zone[j]) % len(colors)], zorder=1)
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
    handles = [Line2D([], [], color=colors[k % len(colors)], lw=1.5,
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

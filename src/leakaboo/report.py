"""Results tables and the network figure."""
from __future__ import annotations

import json
import re
from collections import defaultdict

import numpy as np

from .config import out_dir

COLS = [("inspect_pct_median", "Inspect. median (%)"), ("inspect_pct_p90", "Inspect. p90 (%)"),
        ("top1", "Top-1"), ("top10", "Top-10"), ("zone_acc", "Zone acc."),
        ("dist_top1_m_median", "Dist. top-1 (m)")]


def _fmt(vals):
    vals = np.asarray(vals, float)
    if len(vals) == 1:
        return f"{vals[0]:.3g}"
    return f"{vals.mean():.3g} ± {vals.std():.2g}"


def _table(rows: dict[str, list[dict]], group="all") -> str:
    head = "| Method | " + " | ".join(c[1] for c in COLS) + " |"
    sep = "|---" * (len(COLS) + 1) + "|"
    lines = [head, sep]
    for name, results in rows.items():
        cells = [_fmt([r[group][k] for r in results if group in r]) for k, _ in COLS]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def report(cfg: dict) -> str:
    runs = out_dir(cfg, "runs")
    by = defaultdict(lambda: defaultdict(list))
    for f in sorted(runs.glob("*/metrics.json")):
        m = re.match(r"(gnn|mlp|baselines)_(node|campaign)_K(\d+)(?:_s(\d+))?", f.parent.name)
        if not m:
            continue
        kind, split, K = m.group(1), m.group(2), int(m.group(3))
        d = json.loads(f.read_text())
        if kind == "baselines":
            for name, res in d.items():
                if not name.startswith("_"):
                    by[(split, K)][name].append(res)
        else:
            by[(split, K)][kind.upper()].append(d["test"])
    out = ["# Results", ""]
    for (split, K) in sorted(by):
        out += [f"## {split} split, K = {K}", "", _table(by[(split, K)]), ""]
        for g in ("small", "medium", "large"):
            out += [f"### {g} leaks", "", _table(by[(split, K)], g), ""]
    rob = out_dir(cfg, "robustness")
    for f in sorted(rob.glob("*/*.json")):
        d = json.loads(f.read_text())
        rows = defaultdict(list)
        for name, res in d.items():
            rows[re.sub(r"_s\d+$", "", name).upper() if name.startswith(("gnn", "mlp")) else name].append(res)
        out += [f"## Robustness: {f.parent.name} ({f.stem})", "", _table(rows), ""]
    text = "\n".join(out)
    (out_dir(cfg) / "results.md").write_text(text)
    return text


def figure(cfg: dict, K: int | None = None) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .dataset import load_prepared
    dma, sts = load_prepared(cfg)
    K = K or cfg["zones"]["K_main"]
    st = sts[K]
    xy = dma.coords
    fig, ax = plt.subplots(figsize=(7, 7))
    cmap = plt.get_cmap("tab10")
    closed = {l for c in st.closures for l in c}
    for (i, j), name in zip(dma.edges, dma.edge_links):
        same = st.zone[i] == st.zone[j]
        ax.plot(*xy[[i, j]].T, color=cmap(st.zone[i]) if same else "0.6", lw=0.8, zorder=1)
        if name in closed:
            ax.scatter(*xy[[i, j]].mean(0), s=28, facecolors="none", edgecolors="k", lw=1, zorder=3)
    for k in range(st.K):
        m = st.zone == k
        ax.scatter(*xy[m].T, s=4, color=cmap(k), label=f"Zone {k + 1}", zorder=2)
    ax.scatter(*xy[dma.sensor_idx].T, marker="^", s=40, color="k", label="Sensor", zorder=4)
    inl = [dma.nodes.index(s) for s in dma.inlet_nodes]
    ax.scatter(*xy[inl].T, marker="s", s=50, color="r", label="Inlet", zorder=4)
    ax.scatter([], [], s=28, facecolors="none", edgecolors="k", label="Closed pipe")
    ax.set_aspect("equal")
    ax.axis("off")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8, frameon=False)
    d = out_dir(cfg, "figures")
    path = d / f"dma_zones_K{K}.pdf"
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    return str(path)

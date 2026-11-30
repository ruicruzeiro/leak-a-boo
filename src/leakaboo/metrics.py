"""Evaluation metrics (Section III-H)."""
from __future__ import annotations

import numpy as np

from .network import DMA
from .zones import StepTest


def per_campaign(scores: np.ndarray, true: np.ndarray, dma: DMA, st: StepTest,
                 dist: np.ndarray) -> dict:
    """``scores`` (B, N): higher means more likely. Ties are handled as a random
    order inside the tied group (expected values)."""
    B = len(true)
    s_true = scores[np.arange(B), true][:, None]
    greater = scores > s_true
    tied = scores == s_true
    n_greater = greater.sum(1)
    n_tied_others = tied.sum(1) - 1
    rank = n_greater + 1 + n_tied_others / 2.0                  # expected rank
    L = dma.node_length[None, :]
    len_true = dma.node_length[true]
    insp = (greater * L).sum(1) + len_true + ((tied * L).sum(1) - len_true) / 2.0
    total = dma.node_length.sum()
    top1 = scores.argmax(1)
    # zone of the most likely node (for tied top groups, the zone of most of them)
    best = scores == scores.max(1, keepdims=True)
    zone_votes = np.stack([(best & (st.zone[None] == k)).sum(1) for k in range(st.K)], 1)
    zone_pred = zone_votes.argmax(1)
    out = {
        "rank": rank,
        "inspect_m": insp,
        "inspect_pct": 100 * insp / total,
        "zone_ok": zone_pred == st.zone[true],
        "dist_top1_m": dist[top1, true],
    }
    return out


def summarize(pc: dict, leak_q0: np.ndarray | None = None,
              size_edges: np.ndarray | None = None) -> dict:
    def block(mask):
        r = pc["rank"][mask]
        return {
            "n": int(mask.sum()),
            "inspect_pct_median": float(np.median(pc["inspect_pct"][mask])),
            "inspect_pct_p90": float(np.percentile(pc["inspect_pct"][mask], 90)),
            "inspect_pct_mean": float(pc["inspect_pct"][mask].mean()),
            "top1": float((r <= 1).mean()),
            "top5": float((r <= 5).mean()),
            "top10": float((r <= 10).mean()),
            "zone_acc": float(pc["zone_ok"][mask].mean()),
            "dist_top1_m_median": float(np.median(pc["dist_top1_m"][mask])),
        }
    allm = np.ones(len(pc["rank"]), bool)
    res = {"all": block(allm)}
    if leak_q0 is not None and size_edges is not None:
        for name, lo, hi in (("small", -np.inf, size_edges[0]),
                             ("medium", size_edges[0], size_edges[1]),
                             ("large", size_edges[1], np.inf)):
            m = (leak_q0 >= lo) & (leak_q0 < hi)
            if m.any():
                res[name] = block(m)
    return res

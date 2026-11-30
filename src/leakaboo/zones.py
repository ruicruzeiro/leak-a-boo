"""Automatic definition of the step-testing zones (Section III-C)."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import networkx as nx
import numpy as np

from .network import DMA

log = logging.getLogger(__name__)


@dataclass
class StepTest:
    K: int
    zone: np.ndarray                 # zone index (0..K-1) of each node; K-1 is never isolated
    closures: list[list[str]]        # links closed at each closure (K-1 lists)
    isolated_at: np.ndarray          # step t at which each node is isolated (K if never)

    def sensor_active(self, sensor_idx: np.ndarray) -> np.ndarray:
        """(K, M) boolean, True when the sensor is still supplied at step t."""
        t = np.arange(self.K)[:, None]
        return t < self.isolated_at[sensor_idx][None, :]

    def to_json(self) -> dict:
        return {"K": self.K, "zone": self.zone.tolist(), "closures": self.closures,
                "isolated_at": self.isolated_at.tolist()}

    @classmethod
    def from_json(cls, d) -> "StepTest":
        return cls(K=d["K"], zone=np.asarray(d["zone"]), closures=d["closures"],
                   isolated_at=np.asarray(d["isolated_at"]))


def _feasible(g: nx.Graph, active: set, zone: set, inlets: set) -> bool:
    """True if, after removing ``zone``, every remaining node can still reach an inlet."""
    rest = active - zone
    if not rest:
        return False
    sub = g.subgraph(rest)
    return all(c & inlets for c in map(set, nx.connected_components(sub)))


def build_zones(dma: DMA, K: int, seed: int = 42, resolution: float = 1.0,
                max_overshoot: float = 1.3) -> StepTest:
    n = dma.n
    if K == 1:
        return StepTest(K=1, zone=np.zeros(n, int), closures=[],
                        isolated_at=np.ones(n, int))
    g = dma.graph()
    inlets = {dma.nodes.index(s) for s in dma.inlet_nodes}
    groups = [set(c) for c in nx.community.louvain_communities(
        g, weight=None, seed=seed, resolution=resolution)]
    dist = nx.multi_source_dijkstra_path_length(g, inlets, weight="length")
    gdist = [np.mean([dist.get(i, np.inf) for i in grp]) for grp in groups]
    group_of = np.empty(n, int)
    for gi, grp in enumerate(groups):
        group_of[list(grp)] = gi
    reserved = {group_of[i] for i in inlets}
    remaining = set(range(len(groups))) - reserved
    active = set(range(n))
    zones: list[set] = []

    def neighbours(zone_nodes):
        out = set()
        for i in zone_nodes:
            for j in g.neighbors(i):
                if j in active and j not in zone_nodes:
                    out.add(group_of[j])
        return out

    for z in range(K - 1):
        target = len(active) / (K - z)
        order = sorted(remaining, key=lambda gi: -gdist[gi])
        start = next((gi for gi in order if _feasible(g, active, groups[gi], inlets)), None)
        if start is None:
            log.warning("Could only build %d of %d zones", z, K - 1)
            break
        zone = set(groups[start])
        remaining.discard(start)
        while len(zone) < target:
            # 1) farthest neighbouring group, 2) farthest group anywhere in the DMA
            # (the zone then has disconnected parts, which step testing allows)
            adjacent = sorted(neighbours(zone) & remaining, key=lambda gi: -gdist[gi])
            anywhere = sorted(remaining - set(adjacent), key=lambda gi: -gdist[gi])
            added = False
            for gi in adjacent + anywhere:
                if len(zone) + len(groups[gi]) > max_overshoot * target:
                    continue
                if _feasible(g, active, zone | groups[gi], inlets):
                    zone |= groups[gi]
                    remaining.discard(gi)
                    added = True
                    break
            if not added:
                break
        zones.append(zone)
        active -= zone
    zones.append(active)          # last zone, with the inlets, never isolated
    K_eff = len(zones)
    zone_of = np.empty(n, int)
    for zi, zn in enumerate(zones):
        zone_of[list(zn)] = zi
    closures = []
    for k in range(K_eff - 1):
        links = sorted(name for (a, b), name in zip(dma.edges, dma.edge_links)
                       if (zone_of[a] == k and zone_of[b] > k) or
                          (zone_of[b] == k and zone_of[a] > k))
        closures.append(links)
    isolated_at = np.where(zone_of < K_eff - 1, zone_of + 1, K_eff)
    if K_eff != K:
        log.warning("Requested K=%d but built K=%d", K, K_eff)
    return StepTest(K=K_eff, zone=zone_of, closures=closures, isolated_at=isolated_at)


def zone_table(dma: DMA, st: StepTest, start_h: float, duration_min: float) -> list[dict]:
    dt = duration_min / max(st.K - 1, 1)
    rows = []
    sensor_zone = st.zone[dma.sensor_idx]
    for k in range(st.K):
        iso = None
        if k < st.K - 1:
            minutes = start_h * 60 + (k + 1) * dt
            iso = f"{int(minutes // 60):02d}:{int(minutes % 60):02d}"
        rows.append({"zone": k + 1, "nodes": int((st.zone == k).sum()),
                     "sensors": int((sensor_zone == k).sum()),
                     "pipes_closed": len(st.closures[k]) if k < st.K - 1 else None,
                     "isolated_at": iso})
    return rows

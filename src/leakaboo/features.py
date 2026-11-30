"""Inputs of the models (Section III-F): residuals, node and pipe attributes."""
from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .network import DMA
from .zones import StepTest


def distance_matrix(dma: DMA) -> np.ndarray:
    """All-pairs shortest-path distance along the pipes (m)."""
    g = dma.graph()
    rows, cols, w = [], [], []
    for i, j, d in g.edges(data=True):
        rows += [i, j]
        cols += [j, i]
        w += [d["length"], d["length"]]
    mat = csr_matrix((w, (rows, cols)), shape=(dma.n, dma.n))
    return dijkstra(mat, directed=False)


@dataclass
class Residuals:
    p: np.ndarray        # (B, K, M) pressure residuals, zero where the sensor is isolated
    q: np.ndarray        # (B, K) inlet flow residuals
    active: np.ndarray   # (K, M) sensor still supplied


def residuals(data: dict, K: int, nominal: dict, st: StepTest, dma: DMA,
              clean: bool = False) -> Residuals:
    p = data[f"p_clean_K{K}" if clean else f"p_K{K}"]
    q = data[f"q_clean_K{K}" if clean else f"q_K{K}"]
    active = st.sensor_active(dma.sensor_idx)
    rp = np.where(active[None], p - nominal["p"][None], 0.0)
    rq = q - nominal["q"][None]
    return Residuals(p=rp, q=rq, active=active)


class FeatureBuilder:
    """Builds node and edge features for one value of K. Scales are fitted on the
    training campaigns and stored with the model."""

    def __init__(self, dma: DMA, st: StepTest, dist: np.ndarray):
        self.dma, self.st, self.K = dma, st, st.K
        inlet_idx = [dma.nodes.index(s) for s in dma.inlet_nodes]
        d_sensor = dist[:, dma.sensor_idx].min(1)
        d_inlet = dist[:, inlet_idx].min(1)
        elev = dma.elevation
        sensor = np.zeros(dma.n)
        sensor[dma.sensor_idx] = 1
        onehot = np.eye(self.K)[np.minimum(st.isolated_at, self.K) - 1]
        z = lambda a: (a - a.mean()) / (a.std() + 1e-9)
        self.static = np.column_stack([z(elev), sensor, z(d_sensor), z(d_inlet), onehot]).astype(np.float32)
        # edges in both directions
        e = np.array(dma.edges, int)
        self.edge_index = np.concatenate([e, e[:, ::-1]]).T.copy()
        ea = np.column_stack([z(np.log(dma.edge_length + 1.0)), z(dma.edge_diameter),
                              dma.edge_is_valve.astype(float)])
        self.edge_attr = np.concatenate([ea, ea]).astype(np.float32)
        self.p_scale = 1.0
        self.q_scale = 1.0

    def fit(self, r: Residuals):
        act = np.broadcast_to(r.active[None], r.p.shape)
        self.p_scale = float(r.p[act].std() + 1e-9)
        self.q_scale = float(r.q.std() + 1e-9)
        return self

    @property
    def n_features(self) -> int:
        return self.static.shape[1] + 3 * self.K

    def node_features(self, r: Residuals) -> np.ndarray:
        """(B, N, F) float32."""
        B, K, M = r.p.shape
        N = self.dma.n
        dyn = np.zeros((B, N, 3 * K), np.float32)
        dyn[:, self.dma.sensor_idx, :K] = (r.p / self.p_scale).transpose(0, 2, 1)
        dyn[:, self.dma.sensor_idx, K:2 * K] = r.active.T[None].astype(np.float32)
        dyn[:, :, 2 * K:] = (r.q / self.q_scale)[:, None, :]
        stat = np.broadcast_to(self.static[None], (B, N, self.static.shape[1]))
        return np.concatenate([stat, dyn], axis=2)

    def flat_features(self, r: Residuals) -> np.ndarray:
        """(B, K*M + K) for the MLP, isolated sensors are zero."""
        B = r.p.shape[0]
        return np.concatenate([(r.p / self.p_scale).reshape(B, -1), r.q / self.q_scale],
                              axis=1).astype(np.float32)

    def state(self) -> dict:
        return {"p_scale": self.p_scale, "q_scale": self.q_scale}

    def load_state(self, s: dict):
        self.p_scale, self.q_scale = s["p_scale"], s["q_scale"]
        return self

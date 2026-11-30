"""Inputs, GNN, MLP and training (Section III-F)."""
from __future__ import annotations

import logging

import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from torch import nn

from .network import DMA, Zones

log = logging.getLogger(__name__)


def distances(dma: DMA) -> np.ndarray:
    """Shortest-path distance along the pipes between every pair of junctions (m)."""
    i, j = np.array(dma.edges).T
    w = np.array(dma.length)
    mat = csr_matrix((np.r_[w, w], (np.r_[i, j], np.r_[j, i])), shape=(dma.n, dma.n))
    return dijkstra(mat, directed=False)


def residuals(data, K, nominal, zones: Zones, dma: DMA):
    """Measurements minus the leak-free nominal model, zero at isolated sensors."""
    active = zones.sensor_active(dma)
    rp = np.where(active, data[f"p_K{K}"] - nominal["p"], 0.0)
    rq = data[f"q_K{K}"] - nominal["q"]
    return rp, rq


class Features:
    """Node features (B, N, F) for the GNN and flat features for the MLP."""

    def __init__(self, dma: DMA, zones: Zones, dist: np.ndarray):
        z = lambda a: (a - a.mean()) / (a.std() + 1e-9)
        self.dma, self.K = dma, zones.K
        self.active = zones.sensor_active(dma)
        sensor = np.zeros(dma.n)
        sensor[dma.sensor_idx] = 1
        self.static = np.column_stack([
            z(np.array(dma.elevation)), sensor,
            z(dist[:, dma.sensor_idx].min(1)), z(dist[:, dma.inlet_idx].min(1)),
            np.eye(self.K)[zones.isolated_at() - 1]]).astype(np.float32)
        e = np.array(dma.edges)
        self.edge_index = torch.as_tensor(np.r_[e, e[:, ::-1]].T.copy())
        ea = np.column_stack([z(np.log(dma.length)), z(np.array(dma.diameter))])
        self.edge_attr = torch.as_tensor(np.r_[ea, ea], dtype=torch.float32)
        self.p_scale = self.q_scale = 1.0

    def fit(self, rp, rq):
        self.p_scale = float(rp[:, self.active].std())
        self.q_scale = float(rq.std())

    def nodes(self, rp, rq):
        B, K, N = len(rp), self.K, self.dma.n
        dyn = np.zeros((B, N, 3 * K), np.float32)
        dyn[:, self.dma.sensor_idx, :K] = rp.transpose(0, 2, 1) / self.p_scale
        dyn[:, self.dma.sensor_idx, K:2 * K] = self.active.T
        dyn[:, :, 2 * K:] = rq[:, None, :] / self.q_scale
        stat = np.broadcast_to(self.static, (B, N, self.static.shape[1]))
        return torch.as_tensor(np.concatenate([stat, dyn], 2))

    def flat(self, rp, rq):
        return torch.as_tensor(np.c_[rp.reshape(len(rp), -1) / self.p_scale, rq / self.q_scale],
                               dtype=torch.float32)


class GINE(nn.Module):
    """x_i' = MLP((1 + eps) x_i + sum_j ReLU(x_j + W e_ij))."""

    def __init__(self, h, edge_dim):
        super().__init__()
        self.edge = nn.Linear(edge_dim, h)
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, h))

    def forward(self, x, ei, ea):
        msg = torch.relu(x[:, ei[0]] + self.edge(ea))
        return self.mlp((1 + self.eps) * x + torch.zeros_like(x).index_add_(1, ei[1], msg))


class GNN(nn.Module):
    """GINE layers with residual connections and a virtual node linked to every junction."""

    def __init__(self, in_dim, edge_dim, hidden=64, layers=6, dropout=0.1):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.convs = nn.ModuleList(GINE(hidden, edge_dim) for _ in range(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.vn = nn.ModuleList(nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU())
                                for _ in range(layers))
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x, ei, ea):
        h = self.inp(x)
        vn = torch.zeros_like(h[:, :1])
        for conv, norm, vmlp in zip(self.convs, self.norms, self.vn):
            h = h + vn
            h = h + self.drop(torch.relu(norm(conv(h, ei, ea))))
            vn = vn + vmlp(h.mean(1, keepdim=True))
        return self.out(h).squeeze(-1)


def make_model(kind, feats: Features, cfg):
    m = cfg["model"]
    if kind == "gnn":
        return GNN(feats.static.shape[1] + 3 * feats.K, feats.edge_attr.shape[1],
                   m["hidden"], m["layers"], m["dropout"])
    n_in = feats.K * len(feats.dma.sensors) + feats.K
    return nn.Sequential(nn.Linear(n_in, 256), nn.ReLU(), nn.Dropout(m["dropout"]),
                         nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, feats.dma.n))


def predict(model, kind, feats: Features, rp, rq, bs=128) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(rp), bs):
            b = slice(s, s + bs)
            if kind == "gnn":
                out.append(model(feats.nodes(rp[b], rq[b]), feats.edge_index, feats.edge_attr))
            else:
                out.append(model(feats.flat(rp[b], rq[b])))
    return torch.cat(out).numpy()


def train(kind, feats: Features, train_set, val_set, cfg, max_epochs=None):
    """train_set and val_set are (rp, rq, leak_node). Early stopping on the validation loss."""
    tc = cfg["training"]
    torch.manual_seed(tc["seed"])
    rng = np.random.default_rng(tc["seed"])
    rp, rq, y = train_set
    feats.fit(rp, rq)
    model = make_model(kind, feats, cfg)
    opt = torch.optim.Adam(model.parameters(), lr=tc["lr"])
    best, best_state, wait = np.inf, None, 0
    for epoch in range(max_epochs or tc["epochs"]):
        model.train()
        for b in np.array_split(rng.permutation(len(y)), max(len(y) // tc["batch_size"], 1)):
            if kind == "gnn":
                logits = model(feats.nodes(rp[b], rq[b]), feats.edge_index, feats.edge_attr)
            else:
                logits = model(feats.flat(rp[b], rq[b]))
            loss = F.cross_entropy(logits, torch.as_tensor(y[b]))
            opt.zero_grad()
            loss.backward()
            opt.step()
        val = F.cross_entropy(torch.as_tensor(predict(model, kind, feats, *val_set[:2])),
                              torch.as_tensor(val_set[2])).item()
        log.info("%s epoch %d: train loss %.3f, val loss %.3f", kind, epoch, loss.item(), val)
        if val < best - 1e-4:
            best, wait = val, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        elif (wait := wait + 1) >= tc["patience"]:
            break
    model.load_state_dict(best_state)
    return model

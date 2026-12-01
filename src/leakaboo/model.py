"""Inputs, GNN and training (Section III-F)."""
from __future__ import annotations

import logging

import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from torch import nn

from .network import DMA, Zones
from .simulate import observe

log = logging.getLogger(__name__)

# Learned methods. The ablation is trained only in the first repetition.
METHODS = {
    "GNN": dict(arch="gnn"),
    "GNN, flow only": dict(arch="gnn", use_pressure=False),
}
ABLATIONS = ["GNN, flow only"]


def slug(method: str) -> str:
    return method.lower().replace(",", "").replace(" ", "_")


def distances(dma: DMA) -> np.ndarray:
    """Shortest-path distance along the pipes between every pair of junctions (m)."""
    i, j = np.array(dma.edges).T
    w = np.array(dma.length)
    mat = csr_matrix((np.r_[w, w], (np.r_[i, j], np.r_[j, i])), shape=(dma.n, dma.n))
    return dijkstra(mat, directed=False)


def residuals(data, K, nominal, zones: Zones, dma: DMA, cfg, **noise):
    """Noisy measurements minus the leak-free nominal model, zero at isolated sensors.
    ``noise`` can override ``sigma_reading`` and ``sigma_offset`` ."""
    active = zones.sensor_active(dma)
    p, q = observe(data, K, cfg, active, **noise)
    return np.where(active, p - nominal["p"], 0.0), q - nominal["q"]


class Features:
    """Node features (B, N, F) for the GNN.

    ``c`` is the number of closures carried out: the steps after it are set to zero and
    flagged as not observed, and the zones that were not isolated by then are encoded
    as never isolated. A single model is thus used after any number of closures."""

    def __init__(self, dma: DMA, zones: Zones, dist: np.ndarray, use_pressure=True):
        z = lambda a: (a - a.mean()) / (a.std() + 1e-9)
        self.dma, self.K, self.use_pressure = dma, zones.K, use_pressure
        self.active = zones.sensor_active(dma)
        self.iso = zones.isolated_at()
        sensor = np.zeros(dma.n)
        sensor[dma.sensor_idx] = 1
        self.base = np.column_stack([
            z(np.array(dma.elevation)), sensor,
            z(dist[:, dma.sensor_idx].min(1)), z(dist[:, dma.inlet_idx].min(1))])
        e = np.array(dma.edges)
        self.edge_index = torch.as_tensor(np.r_[e, e[:, ::-1]].T.copy())
        ea = np.column_stack([z(np.log(dma.length)), z(np.array(dma.diameter))])
        self.edge_attr = torch.as_tensor(np.r_[ea, ea], dtype=torch.float32)
        self.dim = self.base.shape[1] + self.K + 4 * self.K
        self.p_scale = self.q_scale = 1.0

    def static(self, c):
        iso = np.where(self.iso <= c, self.iso, self.K)
        return np.c_[self.base, np.eye(self.K)[iso - 1]].astype(np.float32)

    def fit(self, rp, rq):
        self.p_scale = float(rp[:, self.active].std())
        self.q_scale = float(rq.std())

    def nodes(self, rp, rq, c):
        B, K, N = len(rp), self.K, self.dma.n
        obs = (np.arange(K) <= c).astype(np.float32)
        dyn = np.zeros((B, N, 4 * K), np.float32)
        if self.use_pressure:
            dyn[:, self.dma.sensor_idx, :K] = (rp * obs[None, :, None]).transpose(0, 2, 1) / self.p_scale
            dyn[:, self.dma.sensor_idx, K:2 * K] = (self.active * obs[:, None]).T
        dyn[:, :, 2 * K:3 * K] = (rq * obs)[:, None, :] / self.q_scale
        dyn[:, :, 3 * K:] = obs
        stat = np.broadcast_to(self.static(c), (B, N, self.dim - 4 * K))
        return torch.as_tensor(np.concatenate([stat, dyn], 2))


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

    def __init__(self, in_dim, edge_dim, hidden=64, layers=6, dropout=0.1, virtual=True):
        super().__init__()
        self.virtual = virtual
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
            if self.virtual:
                h = h + vn
            h = h + self.drop(torch.relu(norm(conv(h, ei, ea))))
            if self.virtual:
                vn = vn + vmlp(h.mean(1, keepdim=True))
        return self.out(h).squeeze(-1)


def make_features(method, dma, zones, dist):
    return Features(dma, zones, dist, METHODS[method].get("use_pressure", True))


def make_model(method, feats: Features, cfg):
    m, spec = cfg["model"], METHODS[method]
    return GNN(feats.dim, feats.edge_attr.shape[1], m["hidden"], m["layers"], m["dropout"],
               spec.get("virtual", True))


def predict(model, feats: Features, rp, rq, c, bs=128) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(rp), bs):
            b = slice(s, s + bs)
            out.append(model(feats.nodes(rp[b], rq[b], c), feats.edge_index, feats.edge_attr))
    return torch.cat(out).numpy()


def train(method, feats: Features, train_set, val_set, cfg, seed, max_epochs=None,
          train_nodes=None):
    """train_set and val_set are (rp, rq, leak_node). Each batch uses a random number of
    closures, so the model can be used after any of them. Early stopping on the
    validation loss, averaged over all numbers of closures. During training the softmax
    covers only the training junctions, so the others are never pushed down as negatives."""
    tc = cfg["training"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    rp, rq, y = train_set
    feats.fit(rp, rq)
    mask = torch.zeros(feats.dma.n)
    if train_nodes is not None:
        mask = torch.full((feats.dma.n,), float("-inf"))
        mask[torch.as_tensor(train_nodes)] = 0.0
    model = make_model(method, feats, cfg)
    opt = torch.optim.Adam(model.parameters(), lr=tc["lr"])
    best, best_state, wait = np.inf, None, 0
    for epoch in range(max_epochs or tc["epochs"]):
        model.train()
        losses = []
        for b in np.array_split(rng.permutation(len(y)), max(len(y) // tc["batch_size"], 1)):
            c = int(rng.integers(feats.K))
            logits = model(feats.nodes(rp[b], rq[b], c), feats.edge_index, feats.edge_attr) + mask
            loss = F.cross_entropy(logits, torch.as_tensor(y[b]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        val = np.mean([F.cross_entropy(torch.as_tensor(predict(model, feats, *val_set[:2], c)),
                                       torch.as_tensor(val_set[2])).item()
                       for c in range(feats.K)])
        log.info("%s epoch %d: train loss %.3f, val loss %.3f", method, epoch, np.mean(losses), val)
        if val < best - 1e-4:
            best, wait = val, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        elif (wait := wait + 1) >= tc["patience"]:
            break
    model.load_state_dict(best_state)
    return model

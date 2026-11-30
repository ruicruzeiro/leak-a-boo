"""GNN (GINE layers with a virtual node) and MLP, in plain PyTorch.

The graph is the same for every campaign, so a batch of B campaigns is stored as
node features of shape (B, N, F) and message passing is done with index_add_."""
from __future__ import annotations

import torch
from torch import nn


def mlp(sizes, dropout=0.0, last_act=False):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2 or last_act:
            layers += [nn.ReLU(), nn.Dropout(dropout)]
    return nn.Sequential(*layers)


class GINELayer(nn.Module):
    """x_i' = MLP((1 + eps) x_i + sum_j ReLU(x_j + W e_ij))  (Hu et al., 2020)."""

    def __init__(self, hidden: int, edge_dim: int, dropout: float):
        super().__init__()
        self.edge = nn.Linear(edge_dim, hidden)
        self.eps = nn.Parameter(torch.zeros(1))
        self.net = mlp([hidden, hidden, hidden], dropout)

    def forward(self, x, edge_index, edge_attr):
        # x: (B, N, H); edge_index: (2, E); edge_attr: (E, D)
        src, dst = edge_index
        msg = torch.relu(x[:, src, :] + self.edge(edge_attr)[None])
        agg = torch.zeros_like(x).index_add_(1, dst, msg)
        return self.net((1 + self.eps) * x + agg)


class LeakGNN(nn.Module):
    def __init__(self, in_dim: int, edge_dim: int, hidden=64, layers=6, dropout=0.1,
                 virtual_node=True):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.convs = nn.ModuleList([GINELayer(hidden, edge_dim, dropout) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.virtual_node = virtual_node
        if virtual_node:
            self.vn_mlps = nn.ModuleList([mlp([hidden, hidden, hidden], dropout)
                                          for _ in range(layers)])
        self.out = nn.Linear(hidden, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr):
        h = self.inp(x)
        vn = torch.zeros(h.shape[0], 1, h.shape[2], device=h.device)
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            if self.virtual_node:
                h = h + vn
            h = h + self.dropout(torch.relu(norm(conv(h, edge_index, edge_attr))))
            if self.virtual_node:
                vn = vn + self.vn_mlps[i](h.mean(1, keepdim=True))
        return self.out(h).squeeze(-1)       # (B, N) scores


class LeakMLP(nn.Module):
    def __init__(self, in_dim: int, n_nodes: int, hidden=256, layers=2, dropout=0.1):
        super().__init__()
        self.net = mlp([in_dim] + [hidden] * layers + [n_nodes], dropout)

    def forward(self, x):
        return self.net(x)

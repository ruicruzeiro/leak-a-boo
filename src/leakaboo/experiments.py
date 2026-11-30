"""Training, baselines and evaluation (Sections III-F to III-I)."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import baselines as BL
from .dataset import load_campaigns, load_prepared, load_split
from .config import out_dir
from .features import FeatureBuilder, Residuals, distance_matrix, residuals
from .metrics import per_campaign, summarize
from .models import LeakGNN, LeakMLP

log = logging.getLogger(__name__)


# ---------------------------------------------------------------- context
class Context:
    def __init__(self, cfg: dict, K: int):
        self.cfg, self.K = cfg, K
        self.dma, sts = load_prepared(cfg)
        self.st = sts[K]
        net = out_dir(cfg, "network")
        self.nominal = dict(np.load(net / f"nominal_K{K}.npz"))
        sig_file = net / f"signatures_K{K}.npz"
        self.signatures = dict(np.load(sig_file)) if sig_file.exists() else None
        self.dist = _dist(cfg)
        self.fb = FeatureBuilder(self.dma, self.st, self.dist)
        main = load_campaigns(cfg, "main")
        self.size_edges = np.quantile(main["leak_q0"], [1 / 3, 2 / 3])
        self._data = {"main": main}

    def data(self, scenario="main"):
        if scenario not in self._data:
            self._data[scenario] = load_campaigns(self.cfg, scenario)
        return self._data[scenario]

    def res(self, scenario="main", idx=None) -> Residuals:
        r = residuals(self.data(scenario), self.K, self.nominal, self.st, self.dma)
        if idx is not None:
            r = Residuals(p=r.p[idx], q=r.q[idx], active=r.active)
        return r

    def target(self, scenario="main", idx=None):
        t = self.data(scenario)["leak_node"]
        return t if idx is None else t[idx]

    def leak_q0(self, scenario="main", idx=None):
        t = self.data(scenario)["leak_q0"]
        return t if idx is None else t[idx]

    def evaluate(self, scores, scenario="main", idx=None) -> dict:
        pc = per_campaign(scores, self.target(scenario, idx), self.dma, self.st, self.dist)
        return summarize(pc, self.leak_q0(scenario, idx), self.size_edges)


_DIST_CACHE = {}


def _dist(cfg):
    key = cfg["paths"]["out_dir"]
    if key not in _DIST_CACHE:
        f = out_dir(cfg, "network") / "distances.npy"
        if f.exists():
            _DIST_CACHE[key] = np.load(f)
        else:
            dma, _ = load_prepared(cfg)
            d = distance_matrix(dma)
            np.save(f, d)
            _DIST_CACHE[key] = d
    return _DIST_CACHE[key]


def scenario_idx(ctx: Context, split: str, scenario: str):
    """Campaigns of a scenario used to test a model trained on ``split``. For the
    node split, only leaks at test junctions are kept."""
    if scenario == "main":
        return load_split(ctx.cfg, split, "test")
    if split == "node":
        node_set = np.load(out_dir(ctx.cfg, "data", "main") / "splits.npz")["node_set_of_junction"]
        return np.where(node_set[ctx.target(scenario)] == 2)[0]
    return np.arange(len(ctx.target(scenario)))


def _device(cfg):
    d = cfg["training"]["device"]
    if d != "auto":
        return torch.device(d)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------- models
def _build(model_type, ctx: Context, cfg):
    if model_type == "gnn":
        m = cfg["model"]
        return LeakGNN(ctx.fb.n_features, ctx.fb.edge_attr.shape[1], m["hidden"], m["layers"],
                       m["dropout"], m["virtual_node"])
    m = cfg["mlp"]
    return LeakMLP(ctx.K * ctx.dma.m + ctx.K, ctx.dma.n, m["hidden"], m["layers"], m["dropout"])


def _scores(model, model_type, ctx: Context, r: Residuals, device, bs=128) -> np.ndarray:
    model.eval()
    out = []
    ei = torch.as_tensor(ctx.fb.edge_index, device=device)
    ea = torch.as_tensor(ctx.fb.edge_attr, device=device)
    with torch.no_grad():
        for s in range(0, r.p.shape[0], bs):
            rb = Residuals(p=r.p[s:s + bs], q=r.q[s:s + bs], active=r.active)
            if model_type == "gnn":
                x = torch.as_tensor(ctx.fb.node_features(rb), device=device)
                out.append(model(x, ei, ea).cpu().numpy())
            else:
                x = torch.as_tensor(ctx.fb.flat_features(rb), device=device)
                out.append(model(x).cpu().numpy())
    return np.concatenate(out)


def run_dir(cfg, model_type, split, K, seed=None) -> Path:
    name = f"{model_type}_{split}_K{K}" + (f"_s{seed}" if seed is not None else "")
    return out_dir(cfg, "runs", name)


def train(cfg: dict, model_type: str, K: int, split: str, seed: int, max_epochs=None) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    ctx = Context(cfg, K)
    tr_idx, va_idx, te_idx = (load_split(cfg, split, p) for p in ("train", "val", "test"))
    r_tr, r_va = ctx.res(idx=tr_idx), ctx.res(idx=va_idx)
    ctx.fb.fit(r_tr)
    y_tr, y_va = ctx.target(idx=tr_idx), ctx.target(idx=va_idx)
    device = _device(cfg)
    model = _build(model_type, ctx, cfg).to(device)
    tc = cfg["training"]
    opt = torch.optim.Adam(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    ei = torch.as_tensor(ctx.fb.edge_index, device=device)
    ea = torch.as_tensor(ctx.fb.edge_attr, device=device)
    rng = np.random.default_rng(seed)
    best, best_state, wait, history = np.inf, None, 0, []
    epochs = max_epochs or tc["epochs"]
    for epoch in range(epochs):
        model.train()
        t0 = time.time()
        perm = rng.permutation(len(tr_idx))
        tot = 0.0
        for s in range(0, len(perm), tc["batch_size"]):
            b = perm[s:s + tc["batch_size"]]
            rb = Residuals(p=r_tr.p[b], q=r_tr.q[b], active=r_tr.active)
            y = torch.as_tensor(y_tr[b], device=device)
            if model_type == "gnn":
                x = torch.as_tensor(ctx.fb.node_features(rb), device=device)
                logits = model(x, ei, ea)
            else:
                logits = model(torch.as_tensor(ctx.fb.flat_features(rb), device=device))
            loss = F.cross_entropy(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        sc = _scores(model, model_type, ctx, r_va, device)
        val_loss = float(F.cross_entropy(torch.as_tensor(sc), torch.as_tensor(y_va)))
        history.append({"epoch": epoch, "train_loss": tot / len(perm), "val_loss": val_loss,
                        "seconds": time.time() - t0})
        log.info("%s %s K=%d seed=%d epoch %d train %.3f val %.3f (%.0fs)", model_type, split,
                 K, seed, epoch, tot / len(perm), val_loss, time.time() - t0)
        if val_loss < best - 1e-4:
            best, wait = val_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= tc["patience"]:
                break
    model.load_state_dict(best_state)
    d = run_dir(cfg, model_type, split, K, seed)
    torch.save(best_state, d / "model.pt")
    (d / "features.json").write_text(json.dumps(ctx.fb.state()))
    (d / "history.json").write_text(json.dumps(history))
    sc = _scores(model, model_type, ctx, ctx.res(idx=te_idx), device)
    metrics = {"model": model_type, "split": split, "K": K, "seed": seed,
               "test": ctx.evaluate(sc, idx=te_idx)}
    (d / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def load_trained(cfg, model_type, split, K, seed):
    ctx = Context(cfg, K)
    d = run_dir(cfg, model_type, split, K, seed)
    ctx.fb.load_state(json.loads((d / "features.json").read_text()))
    model = _build(model_type, ctx, cfg)
    model.load_state_dict(torch.load(d / "model.pt", map_location="cpu"))
    return ctx, model


# ---------------------------------------------------------------- baselines
def baseline_scores(ctx: Context, split: str, scenario: str, idx) -> dict:
    cfg = ctx.cfg
    va_idx = load_split(cfg, split, "val")
    q_va = ctx.data("main")[f"q_K{ctx.K}"][va_idx]
    tau = BL.fit_tau(q_va, ctx.nominal["q"], ctx.st, ctx.st.zone[ctx.target(idx=va_idx)])
    r = ctx.res(scenario, idx)
    q = ctx.data(scenario)[f"q_K{ctx.K}"][idx]
    out = {"step_test": BL.step_test(q, ctx.nominal["q"], ctx.st, tau),
           "pressure_drop": BL.pressure_drop(r, ctx.dma, ctx.dist)}
    if ctx.signatures is not None:
        nz = cfg["noise"]
        w_p = 1.0 / np.hypot(nz["sigma_pressure"], nz["sigma_offset"])
        w_q = 1.0 / max(nz["flow_rel"] * float(np.mean(ctx.nominal["q"])), 1e-6)
        out["correlation"] = BL.correlation(r, ctx.signatures["p"], ctx.signatures["q"],
                                            ctx.nominal, w_p, w_q)
    return out, tau


def run_baselines(cfg: dict, K: int, split: str) -> dict:
    ctx = Context(cfg, K)
    te_idx = load_split(cfg, split, "test")
    scores, tau = baseline_scores(ctx, split, "main", te_idx)
    results = {name: ctx.evaluate(s, idx=te_idx) for name, s in scores.items()}
    results["_tau"] = tau
    d = run_dir(cfg, "baselines", split, K)
    (d / "metrics.json").write_text(json.dumps(results, indent=2))
    return results


# ---------------------------------------------------------------- robustness
def evaluate_scenario(cfg: dict, scenario: str, K: int, split: str, seeds) -> dict:
    ctx = Context(cfg, K)
    idx = scenario_idx(ctx, split, scenario)
    out = {}
    scores, _ = baseline_scores(ctx, split, scenario, idx)
    for name, s in scores.items():
        out[name] = ctx.evaluate(s, scenario, idx)
    device = _device(cfg)
    for mt in ("gnn", "mlp"):
        for seed in seeds:
            d = run_dir(cfg, mt, split, K, seed)
            if not (d / "model.pt").exists():
                continue
            c2, model = load_trained(cfg, mt, split, K, seed)
            ctx.fb.load_state(c2.fb.state())
            sc = _scores(model.to(device), mt, ctx, ctx.res(scenario, idx), device)
            out[f"{mt}_s{seed}"] = ctx.evaluate(sc, scenario, idx)
    d = out_dir(cfg, "robustness", scenario)
    (d / f"{split}_K{K}.json").write_text(json.dumps(out, indent=2))
    return out

"""Command line: python -m leakaboo {prepare,generate,train,evaluate} [--config FILE]"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
import wntr
import yaml

from . import evaluate as E
from . import model as M
from .network import DMA, Zones, build_dma, build_zones, extract_dma
from .simulate import Simulator, generate

ROOT = Path(__file__).resolve().parents[2]
log = logging.getLogger("leakaboo")


class Run:
    """Paths and objects shared by the commands."""

    def __init__(self, config):
        with open(config or ROOT / "config" / "default.yaml") as f:
            self.cfg = yaml.safe_load(f)
        self.out = ROOT / self.cfg["out_dir"]
        for d in ("network", "data", "models"):
            (self.out / d).mkdir(parents=True, exist_ok=True)
        self.K_values = self.cfg["step_test"]["K_values"]

    def path(self, *p):
        return self.out.joinpath(*p)

    def load(self):
        self.dma = DMA.load(self.path("network", "dma.json"))
        self.zones = {K: Zones(**json.loads(self.path("network", f"zones_K{K}.json").read_text()))
                      for K in self.K_values}
        self.nominal = {K: dict(np.load(self.path("network", f"nominal_K{K}.npz")))
                        for K in self.K_values}
        self.split = dict(np.load(self.path("network", "split.npz")))
        self.dist = M.distances(self.dma)


def _load_dma_model(cfg, inp):
    """The DMA only, with the demand patterns cut to the first day. The real L-Town
    model has one-year patterns that make every simulation about 100 times slower."""
    wn = wntr.network.WaterNetworkModel(str(ROOT / inp))
    step = wn.options.time.pattern_timestep
    start = cfg["step_test"]["start_h"] * 3600
    n = int((start + cfg["step_test"]["duration_min"] * 60) // step) + 2
    for name in wn.pattern_name_list:
        pat = wn.get_pattern(name)
        if len(pat.multipliers) > n:
            pat.multipliers = pat.multipliers[:n]
    net = cfg["network"]
    return extract_dma(wn, net.get("inlet_links", "auto"), net.get("outlet_links", []), start)


def prepare(r: Run):
    cfg = r.cfg
    wn, removed = _load_dma_model(cfg, cfg["network"]["inp_file"])
    wntr.network.write_inpfile(wn, str(r.path("network", "dma.inp")), version=2.2)
    real = cfg["network"].get("real_inp_file")
    if real:
        wr, _ = _load_dma_model(cfg, real)
        wntr.network.write_inpfile(wr, str(r.path("network", "dma_real.inp")), version=2.2)
    dma = build_dma(wn, cfg["network"]["sensors"], cfg["network"].get("inlet_links", "auto"))
    dma.save(r.path("network", "dma.json"))
    zones = {K: build_zones(dma, K, cfg["step_test"]["louvain_seed"]) for K in r.K_values}
    sim = Simulator(r.path("network", "dma.inp"), dma, zones, cfg)
    for K, z in zones.items():
        r.path("network", f"zones_K{K}.json").write_text(json.dumps(z.__dict__))
        p, q, _ = sim.run(K)
        np.savez(r.path("network", f"nominal_K{K}.npz"), p=p, q=q)
    # node split: junctions are divided, campaigns follow their leak junction
    rng = np.random.default_rng(cfg["dataset"]["seed"])
    perm = rng.permutation(dma.n)
    a, b = np.cumsum(np.round(np.array(cfg["dataset"]["split"][:2]) * dma.n)).astype(int)
    np.savez(r.path("network", "split.npz"), train=perm[:a], val=perm[a:b], test=perm[b:])
    K = max(r.K_values)
    E.figure(dma, zones[K], r.path("network", f"zones_K{K}.pdf"))
    zone = np.array(zones[K].zone)
    print(f"DMA: {dma.n} junctions, {len(dma.edges)} pipes, {sum(dma.length) / 1000:.1f} km, "
          f"{len(dma.sensors)} sensors, inlets {dma.inlet_links}, {len(removed)} links removed")
    for k in range(K):
        print(f"Zone {k + 1}: {(zone == k).sum()} junctions, "
              f"{(zone[dma.sensor_idx] == k).sum()} sensors, "
              f"{len(zones[K].closures[k]) if k < K - 1 else '-'} pipes closed")
    print(f"Leak-free inlet flow (L/s) at each step, K={K}: {np.round(q, 2)}")


def gen(r: Run):
    r.load()
    cfg = r.cfg
    d = generate(r.path("network", "dma.inp"), r.dma, r.zones, cfg,
                 cfg["dataset"]["n_campaigns"], cfg["dataset"]["seed"])
    np.savez_compressed(r.path("data", "main.npz"), **d)
    if r.path("network", "dma_real.inp").exists():
        d = generate(r.path("network", "dma_real.inp"), r.dma, r.zones, cfg,
                     cfg["dataset"]["n_real"], cfg["dataset"]["seed"] + 1, r.split["test"])
        np.savez_compressed(r.path("data", "real.npz"), **d)


def _subset(r: Run, data, K, part):
    """Residuals and targets of the campaigns whose leak junction is in ``part``."""
    idx = np.isin(data["leak_node"], r.split[part]) if part else slice(None)
    rp, rq = M.residuals(data, K, r.nominal[K], r.zones[K], r.dma)
    return rp[idx], rq[idx], data["leak_node"][idx], idx


def train(r: Run, epochs=None):
    r.load()
    data = dict(np.load(r.path("data", "main.npz")))
    for K in r.K_values:
        tr, va = _subset(r, data, K, "train")[:3], _subset(r, data, K, "val")[:3]
        for kind in ("gnn", "mlp"):
            feats = M.Features(r.dma, r.zones[K], r.dist)
            model = M.train(kind, feats, tr, va, r.cfg, epochs)
            torch.save({"state": model.state_dict(), "p_scale": feats.p_scale,
                        "q_scale": feats.q_scale}, r.path("models", f"{kind}_K{K}.pt"))


def evaluate(r: Run):
    r.load()
    main = dict(np.load(r.path("data", "main.npz")))
    sets = {"simulated": (main, "test")}
    if r.path("data", "real.npz").exists():
        sets["real network"] = (dict(np.load(r.path("data", "real.npz"))), None)
    results = {}
    for K in r.K_values:
        z = r.zones[K]
        _, _, yv, iv = _subset(r, main, K, "val")
        tau = E.fit_tau(main[f"q_K{K}"][iv], r.nominal[K]["q"], z, np.array(z.zone)[yv])
        for name, (data, part) in sets.items():
            rp, rq, y, idx = _subset(r, data, K, part)
            scores = {"Step testing": E.step_test(data[f"q_K{K}"][idx], r.nominal[K]["q"], z, tau)}
            for kind in ("mlp", "gnn"):
                ck = torch.load(r.path("models", f"{kind}_K{K}.pt"))
                feats = M.Features(r.dma, z, r.dist)
                feats.p_scale, feats.q_scale = ck["p_scale"], ck["q_scale"]
                model = M.make_model(kind, feats, r.cfg)
                model.load_state_dict(ck["state"])
                scores[kind.upper()] = M.predict(model, kind, feats, rp, rq)
            for method, s in scores.items():
                results[(name, K, method)] = E.metrics(s, y, r.dma, z)
    text = E.table(results)
    r.path("results.md").write_text(text + "\n")
    r.path("results.json").write_text(json.dumps({" | ".join(map(str, k)): v
                                                  for k, v in results.items()}, indent=2))
    print(text)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="leakaboo")
    ap.add_argument("command", choices=["prepare", "generate", "train", "evaluate", "all"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--epochs", type=int, default=None, help="override for quick tests")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("wntr").setLevel(logging.ERROR)
    r = Run(a.config)
    steps = ["prepare", "generate", "train", "evaluate"] if a.command == "all" else [a.command]
    for s in steps:
        {"prepare": prepare, "generate": gen, "evaluate": evaluate,
         "train": lambda r: train(r, a.epochs)}[s](r)


if __name__ == "__main__":
    main()

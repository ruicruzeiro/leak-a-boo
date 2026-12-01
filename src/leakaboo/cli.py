"""Command line: python -m leakaboo {prepare,generate,train,evaluate,stats,all}"""
from __future__ import annotations

import argparse
import json
import logging
import math
import warnings
from pathlib import Path

import numpy as np
import torch
import wntr
import yaml

from . import evaluate as E
from . import model as M
from .network import DMA, Zones, build_dma, build_zones, extract_dma
from .simulate import Simulator, generate, signatures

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
        self.reps = self.cfg["training"].get("repetitions", 1)

    def path(self, *p):
        return self.out.joinpath(*p)

    def load(self):
        self.dma = DMA.load(self.path("network", "dma.json"))
        self.zones = {K: Zones(**json.loads(self.path("network", f"zones_K{K}.json").read_text()))
                      for K in self.K_values}
        self.nominal = {K: dict(np.load(self.path("network", f"nominal_K{K}.npz")))
                        for K in self.K_values}
        self.sig = {K: dict(np.load(self.path("network", f"signatures_K{K}.npz")))
                    for K in self.K_values}
        sp = dict(np.load(self.path("network", "split.npz")))
        self.split = [{k: sp[f"{k}{r}"] for k in ("train", "val", "test")} for r in range(self.reps)]
        self.dist = M.distances(self.dma)


def _load_dma_model(cfg, inp, day=0):
    """The DMA only, with the demand patterns cut to one night. The real L-Town model has
    one-year patterns that make every simulation about 100 times slower; ``day`` is the
    day of those patterns that is used (0 = first day). Shorter patterns, which repeat,
    are left as they are."""
    wn = wntr.network.WaterNetworkModel(str(ROOT / inp))
    step = wn.options.time.pattern_timestep
    start = cfg["step_test"]["start_h"] * 3600
    n = int((start + cfg["step_test"]["duration_min"] * 60) // step) + 2
    i0 = int(day * 86400 // step)
    for name in wn.pattern_name_list:
        pat = wn.get_pattern(name)
        if len(pat.multipliers) >= i0 + n:
            pat.multipliers = pat.multipliers[i0:i0 + n]
    net = cfg["network"]
    return extract_dma(wn, net.get("inlet_links", "auto"), net.get("outlet_links", []), start)


def prepare(r: Run):
    cfg = r.cfg
    st = cfg["step_test"]
    wn, removed = _load_dma_model(cfg, cfg["network"]["inp_file"])
    wntr.network.write_inpfile(wn, str(r.path("network", "dma.inp")), version=2.2)
    real = cfg["network"].get("real_inp_file")
    if real:
        wr, _ = _load_dma_model(cfg, real, cfg["network"].get("real_day", 0))
        wntr.network.write_inpfile(wr, str(r.path("network", "dma_real.inp")), version=2.2)
    dma = build_dma(wn, cfg["network"]["sensors"], cfg["network"].get("inlet_links", "auto"))
    dma.save(r.path("network", "dma.json"))
    zones = {K: build_zones(dma, K, st["louvain_seed"], st.get("max_cut")) for K in r.K_values}
    sim = Simulator(r.path("network", "dma.inp"), dma, zones, cfg)
    C_ref = math.sqrt(cfg["leaks"]["C_min"] * cfg["leaks"]["C_max"])
    for K, z in zones.items():
        r.path("network", f"zones_K{K}.json").write_text(json.dumps(z.__dict__))
        p, q, _ = sim.run(K)
        np.savez(r.path("network", f"nominal_K{K}.npz"), p=p, q=q)
        sp, sq = signatures(r.path("network", "dma.inp"), dma, zones, cfg, K, C_ref)
        np.savez(r.path("network", f"signatures_K{K}.npz"), p=sp, q=sq, C=C_ref)
    # node splits, one per repetition: junctions are divided, campaigns follow their leak junction
    splits = {}
    for rep in range(r.reps):
        perm = np.random.default_rng(cfg["dataset"]["seed"] + rep).permutation(dma.n)
        a, b = np.cumsum(np.round(np.array(cfg["dataset"]["split"][:2]) * dma.n)).astype(int)
        splits.update({f"train{rep}": perm[:a], f"val{rep}": perm[a:b], f"test{rep}": perm[b:]})
    np.savez(r.path("network", "split.npz"), **splits)
    K = max(r.K_values)
    E.figure(dma, zones[K], r.path("network", f"zones_K{K}.pdf"))
    zone = np.array(zones[K].zone)
    dt = st["duration_min"] / K
    print(f"DMA: {dma.n} junctions, {len(dma.edges)} pipes, {sum(dma.length) / 1000:.1f} km, "
          f"{len(dma.sensors)} sensors, inlets {dma.inlet_links}, {len(removed)} links removed")
    for k in range(K):
        print(f"Zone {k + 1}: {(zone == k).sum()} junctions, "
              f"{(zone[dma.sensor_idx] == k).sum()} sensors, "
              + (f"{len(zones[K].closures[k])} pipes closed at "
                 f"{int(st['start_h'] + (k + 1) * dt / 60):02d}:{int((k + 1) * dt % 60):02d}"
                 if k < K - 1 else "never isolated"))
    print(f"Background leakage coefficient: {sim.kappa:.3g} m3/s per m of pipe per m^0.5")
    print(f"Leak-free inlet flow (L/s) at each step, K={K}: {np.round(q, 2)}")


def gen(r: Run):
    r.load()
    cfg = r.cfg
    d = generate(r.path("network", "dma.inp"), r.dma, r.zones, cfg,
                 cfg["dataset"]["n_campaigns"], cfg["dataset"]["seed"])
    np.savez_compressed(r.path("data", "main.npz"), **d)
    if r.path("network", "dma_real.inp").exists():
        # leaks at every junction, so every repetition has campaigns at its test junctions
        d = generate(r.path("network", "dma_real.inp"), r.dma, r.zones, cfg,
                     cfg["dataset"]["n_real"], cfg["dataset"]["seed"] + 1)
        np.savez_compressed(r.path("data", "real.npz"), **d)


def _subset(r: Run, data, K, nodes, **noise):
    """Residuals and targets of the campaigns whose leak junction is in ``nodes``."""
    idx = np.isin(data["leak_node"], nodes)
    rp, rq = M.residuals(data, K, r.nominal[K], r.zones[K], r.dma, r.cfg, **noise)
    return rp[idx], rq[idx], data["leak_node"][idx], idx


def _model_path(r: Run, method, K, rep, tag=""):
    return r.path("models", f"{M.slug(method)}{tag}_K{K}_r{rep}.pt")


def _fit(r: Run, method, K, rep, data, path, epochs=None, **noise):
    sp = r.split[rep]
    tr, va = _subset(r, data, K, sp["train"], **noise)[:3], _subset(r, data, K, sp["val"], **noise)[:3]
    feats = M.make_features(method, r.dma, r.zones[K], r.dist)
    model = M.train(method, feats, tr, va, r.cfg, r.cfg["training"]["seed"] + rep, epochs, train_nodes=sp["train"])
    torch.save({"state": model.state_dict(), "p_scale": feats.p_scale,
                "q_scale": feats.q_scale}, path)


def _load_model(r: Run, method, K, path):
    ck = torch.load(path)
    feats = M.make_features(method, r.dma, r.zones[K], r.dist)
    feats.p_scale, feats.q_scale = ck["p_scale"], ck["q_scale"]
    model = M.make_model(method, feats, r.cfg)
    model.load_state_dict(ck["state"])
    return model, feats


def _methods(r: Run, rep):
    ablations = r.cfg["training"].get("ablations", True) and rep == 0
    return [m for m in M.METHODS if m not in M.ABLATIONS or ablations]


def train(r: Run, epochs=None):
    """Existing models are kept, so an interrupted run can be resumed."""
    r.load()
    data = dict(np.load(r.path("data", "main.npz")))
    for K in r.K_values:
        for rep in range(r.reps):
            for method in _methods(r, rep):
                path = _model_path(r, method, K, rep)
                if path.exists():
                    log.info("%s exists, skipped (delete it to train again)", path.name)
                    continue
                _fit(r, method, K, rep, data, path, epochs)


def _score_all(r: Run, K, rep, data, nodes, main, models, **noise):
    """Scores of every method after each number of closures: {c: {method: scores}}.
    ``data`` holds the test campaigns; ``main`` the simulated campaigns, whose validation
    junctions give the step-testing threshold and training junctions the scales."""
    z, nom, sig = r.zones[K], r.nominal[K], r.sig[K]
    sp = r.split[rep]
    rp, rq, y, _ = _subset(r, data, K, nodes, **noise)
    _, rq_val, yv, _ = _subset(r, main, K, sp["val"], **noise)
    q_val, q = rq_val + nom["q"], rq + nom["q"]
    tr_p, tr_q = _subset(r, main, K, sp["train"], **noise)[:2]
    ps, qs = float(tr_p[:, z.sensor_active(r.dma)].std()), float(tr_q.std())
    out = {}
    for c in range(K):
        tau = E.fit_tau(q_val, nom["q"], z, c, yv)
        s = {"Step testing": E.step_test(q, nom["q"], z, c, tau),
             "Correlation": E.correlation(rp, rq, sig["p"], sig["q"], nom,
                                          z.sensor_active(r.dma), c, ps, qs)}
        for method, (model, feats) in models.items():
            s[method] = M.predict(model, feats, rp, rq, c)
        out[c] = s
    return out, y


def evaluate(r: Run):
    r.load()
    main = dict(np.load(r.path("data", "main.npz")))
    sets = {"simulated": main}
    if r.path("data", "real.npz").exists():
        sets["real network"] = dict(np.load(r.path("data", "real.npz")))
    C_ref = math.sqrt(r.cfg["leaks"]["C_min"] * r.cfg["leaks"]["C_max"])   # median leak size
    results = {}
    for K in r.K_values:
        for rep in range(r.reps):
            models = {m: _load_model(r, m, K, _model_path(r, m, K, rep)) for m in _methods(r, rep)
                      if _model_path(r, m, K, rep).exists()}
            for name, data in sets.items():
                test = r.split[rep]["test"]
                scores, y = _score_all(r, K, rep, data, test, main, models)
                small = data["C"][np.isin(data["leak_node"], test)] < C_ref
                for c, s in scores.items():
                    for method, sc in s.items():
                        for size, m in (("all", slice(None)), ("small", small), ("large", ~small)):
                            results.setdefault((name, size, K, c, method), []).append(
                                E.metrics(sc[m], y[m], r.dma, r.zones[K], r.dist))
    _write(r, "results", results)


def _write(r: Run, name, results, keys=("Test set", "Leaks", "K", "Closures", "Method")):
    text = E.table(results, keys)
    r.path(f"{name}.md").write_text(text + "\n")
    r.path(f"{name}.json").write_text(json.dumps({" | ".join(map(str, k)): v
                                                  for k, v in results.items()}, indent=2))
    print(text)


def stats(r: Run):
    """Figures quoted in Sections III-E and III-F."""
    r.load()
    for name in ("main", "real"):
        if not r.path("data", f"{name}.npz").exists():
            continue
        d = dict(np.load(r.path("data", f"{name}.npz")))
        print(f"\n{name}: {len(d['leak_node'])} campaigns, {int(d['failed'])} failed")
        for K in r.K_values:
            z, nom = r.zones[K], r.nominal[K]
            ql = d["q_leak"]
            _, q = M.residuals(d, K, nom, z, r.dma, r.cfg)
            q = q + nom["q"]
            free = d[f"q_K{K}"][:, 0] - ql
            print(f"K={K}: leak-free inflow at step 1 {nom['q'][0]:.2f} L/s (nominal), "
                  f"{free.mean():.2f} ± {free.std():.2f} L/s over campaigns")
            print(f"  leak flow {ql.min():.2f} to {ql.max():.2f} L/s, median {np.median(ql):.2f}; "
                  f"{100 * (ql / d[f'q_K{K}'][:, 0]).min():.0f}% to "
                  f"{100 * (ql / d[f'q_K{K}'][:, 0]).max():.0f}% of the inflow")
            zone = np.asarray(z.zone)[d["leak_node"]]
            for k in range(K - 1):
                ex = (q[:, k] - q[:, k + 1]) - (nom["q"][k] - nom["q"][k + 1])
                print(f"  closure {k + 1}: excess drop without the leak in the zone "
                      f"{ex[zone != k].mean():+.3f} ± {ex[zone != k].std():.3f} L/s, "
                      f"with it {ex[zone == k].mean():.3f} ± {ex[zone == k].std():.3f} L/s")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="leakaboo")
    ap.add_argument("command", choices=["prepare", "generate", "train", "evaluate", "stats", "all"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--epochs", type=int, default=None, help="override for quick tests")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("wntr").setLevel(logging.ERROR)
    # the pump curve of L-Town is left unused once the pump is removed
    warnings.filterwarnings("ignore", message="Not all curves were used")
    r = Run(a.config)
    steps = ["prepare", "generate", "train", "evaluate"] if a.command == "all" else [a.command]
    for s in steps:
        {"prepare": prepare, "generate": gen, "evaluate": evaluate, "stats": stats,
         "train": lambda r: train(r, a.epochs)}[s](r)


if __name__ == "__main__":
    main()

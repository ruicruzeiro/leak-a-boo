"""Preparing the DMA, generating the simulated campaigns and splitting them
(Sections III-B to III-E)."""
from __future__ import annotations

import json
import logging
import math
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import wntr

from . import network as N
from . import zones as Z
from .config import deep_update, out_dir, resolve
from .simulation import CampaignSimulator, add_noise, draw_params

log = logging.getLogger(__name__)


# ---------------------------------------------------------------- prepare
def prepare(cfg: dict) -> dict:
    """Extract the DMA, build the zones for every K and save everything needed later."""
    ncfg = cfg["network"]
    net_dir = out_dir(cfg, "network")
    wn = N.load_network(resolve(cfg, ncfg["inp_file"]))
    wn, removed = N.extract_dma(wn, ncfg["remove_links"])
    wntr.network.write_inpfile(wn, str(net_dir / "dma.inp"), version=2.2)
    dma = N.build_dma(wn, ncfg["sensors"], ncfg["inlet_links"], ncfg["valve_length_m"], removed)
    (net_dir / "dma.json").write_text(json.dumps(dma.to_json()))
    if ncfg.get("true_inp_file"):
        wt = N.load_network(resolve(cfg, ncfg["true_inp_file"]))
        wt, _ = N.extract_dma(wt, removed)
        wntr.network.write_inpfile(wt, str(net_dir / "dma_true.inp"), version=2.2)
    zc = cfg["zones"]
    tables = {}
    for K in zc["K_values"]:
        st = Z.build_zones(dma, K, zc["louvain_seed"], zc["louvain_resolution"], zc["max_overshoot"])
        (net_dir / f"steptest_K{K}.json").write_text(json.dumps(st.to_json()))
        tables[K] = Z.zone_table(dma, st, cfg["simulation"]["start_clocktime_h"],
                                 cfg["simulation"]["duration_min"])
    info = {"summary": N.summary(dma), "zones": tables}
    (net_dir / "summary.json").write_text(json.dumps(info, indent=2))
    return info


def load_prepared(cfg: dict):
    net_dir = out_dir(cfg, "network")
    dma = N.DMA.from_json(json.loads((net_dir / "dma.json").read_text()))
    sts = {K: Z.StepTest.from_json(json.loads((net_dir / f"steptest_K{K}.json").read_text()))
           for K in cfg["zones"]["K_values"]}
    return dma, sts


# ---------------------------------------------------------------- workers
_SIM: CampaignSimulator | None = None
_CTX: dict = {}


def _init_worker(inp_file, cfg, dma_json, st_json):
    global _SIM, _CTX
    import logging as _l
    _l.getLogger("wntr").setLevel(_l.ERROR)
    dma = N.DMA.from_json(dma_json)
    sts = {int(K): Z.StepTest.from_json(v) for K, v in st_json.items()}
    _SIM = CampaignSimulator(inp_file, dma, sts, cfg)
    _CTX = {"cfg": cfg, "kmax": max(sts)}


def _run_campaign(args):
    index, seed, scenario = args
    cfg = _CTX["cfg"]
    dma = _SIM.dma
    params = draw_params(index, seed, dma.n, dma.m, _CTX["kmax"], len(_SIM.pipes), cfg)
    out = {"leak_node": params.leak_node, "C": params.C, "z_global": params.z_global}
    for K in sorted(_SIM.steptests):
        p, q, lq = _SIM.run(K, params, scenario)
        pn, qn = add_noise(p, q, params, scenario["noise"])
        out[K] = (p, q, pn, qn)
        out["leak_q0"] = lq
    return out


def _run_signature(args):
    v, K, C = args
    p, q, _ = _SIM.run(K, None, leak=True, leak_node=v, C=C)
    return v, p, q


def _pool(cfg, inp_file, dma, sts):
    workers = cfg["dataset"]["workers"] or os.cpu_count()
    init = (str(inp_file), cfg, dma.to_json(), {K: st.to_json() for K, st in sts.items()})
    return Pool(workers, initializer=_init_worker, initargs=init), workers


# ---------------------------------------------------------------- generate
def nominal_and_signatures(cfg: dict):
    """Leak-free nominal measurements (for the residuals) and the leak signatures
    of every junction (for the correlation baseline)."""
    dma, sts = load_prepared(cfg)
    net_dir = out_dir(cfg, "network")
    inp = net_dir / "dma.inp"
    _init_worker(str(inp), cfg, dma.to_json(), {K: st.to_json() for K, st in sts.items()})
    for K in cfg["zones"]["K_values"]:
        p, q, _ = _SIM.run(K, None, leak=False)
        np.savez(net_dir / f"nominal_K{K}.npz", p=p, q=q)
    C_med = math.sqrt(cfg["leaks"]["C_min"] * cfg["leaks"]["C_max"])
    pool, _ = _pool(cfg, inp, dma, sts)
    with pool:
        for K in cfg["zones"]["K_values"]:
            P = np.zeros((dma.n, K, dma.m))
            Q = np.zeros((dma.n, K))
            for v, p, q in pool.imap_unordered(_run_signature, [(v, K, C_med) for v in range(dma.n)],
                                               chunksize=8):
                P[v], Q[v] = p, q
            np.savez(net_dir / f"signatures_K{K}.npz", p=P, q=Q, C=C_med)
            log.info("Signatures for K=%d done", K)


def generate(cfg: dict, scenario_name: str | None = None, n: int | None = None):
    """Simulate the campaigns of the main dataset or of a robustness scenario."""
    dma, sts = load_prepared(cfg)
    net_dir = out_dir(cfg, "network")
    if scenario_name:
        scen_over = cfg["robustness"]["scenarios"][scenario_name]
        scen = deep_update(cfg, scen_over)
        n = n or cfg["robustness"]["n_campaigns"]
        seed = cfg["robustness"]["seed"]
    else:
        scen, scenario_name = cfg, "main"
        n = n or cfg["dataset"]["n_campaigns"]
        seed = cfg["dataset"]["seed"]
    inp = net_dir / "dma.inp"
    if scen["network"].get("true_inp_file"):
        if not (net_dir / "dma_true.inp").exists():
            wt = N.load_network(resolve(cfg, scen["network"]["true_inp_file"]))
            wt, _ = N.extract_dma(wt, dma.removed_links)
            wntr.network.write_inpfile(wt, str(net_dir / "dma_true.inp"), version=2.2)
        inp = net_dir / "dma_true.inp"
    data_dir = out_dir(cfg, "data", scenario_name)
    chunk_dir = out_dir(cfg, "data", scenario_name, "chunks")
    cs = cfg["dataset"]["chunk_size"]
    todo = [s for s in range(0, n, cs) if not (chunk_dir / f"chunk_{s:06d}.npz").exists()]
    if todo:
        pool, workers = _pool(cfg, inp, dma, sts)
        log.info("Simulating %d campaigns (%s) with %d workers", n, scenario_name, workers)
        with pool:
            for s in todo:
                idx = range(s, min(s + cs, n))
                res = pool.map(_run_campaign, [(i, seed, scen) for i in idx], chunksize=4)
                arrays = {"index": np.array(list(idx)),
                          "leak_node": np.array([r["leak_node"] for r in res]),
                          "C": np.array([r["C"] for r in res]),
                          "leak_q0": np.array([r["leak_q0"] for r in res]),
                          "z_global": np.array([r["z_global"] for r in res])}
                for K in sts:
                    for j, key in enumerate(("p_clean", "q_clean", "p", "q")):
                        arrays[f"{key}_K{K}"] = np.stack([r[K][j] for r in res])
                np.savez_compressed(chunk_dir / f"chunk_{s:06d}.npz", **arrays)
                log.info("%s: %d/%d campaigns", scenario_name, min(s + cs, n), n)
    # merge
    files = sorted(chunk_dir.glob("chunk_*.npz"))
    parts = [dict(np.load(f)) for f in files]
    merged = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    keep = merged["index"] < n
    merged = {k: v[keep] for k, v in merged.items()}
    np.savez_compressed(data_dir / "campaigns.npz", **merged)
    (data_dir / "scenario.json").write_text(json.dumps(
        {"name": scenario_name, "n": int(keep.sum()), "seed": seed,
         "overrides": cfg["robustness"]["scenarios"].get(scenario_name, {})}, indent=2))
    return merged


# ---------------------------------------------------------------- splits
def make_splits(cfg: dict):
    dma, _ = load_prepared(cfg)
    data = np.load(out_dir(cfg, "data", "main") / "campaigns.npz")
    leak = data["leak_node"]
    fr = cfg["dataset"]["split_fractions"]
    rng = np.random.default_rng(cfg["dataset"]["split_seed"])
    out = {}
    # node split: junctions are divided, campaigns follow their leak node
    perm = rng.permutation(dma.n)
    a, b = int(fr[0] * dma.n), int((fr[0] + fr[1]) * dma.n)
    node_set = np.zeros(dma.n, int)
    node_set[perm[a:b]], node_set[perm[b:]] = 1, 2
    which = node_set[leak]
    for name, s in zip(("train", "val", "test"), range(3)):
        out[f"node_{name}"] = np.where(which == s)[0]
    out["node_set_of_junction"] = node_set
    # campaign split
    perm = rng.permutation(len(leak))
    a, b = int(fr[0] * len(leak)), int((fr[0] + fr[1]) * len(leak))
    out["campaign_train"], out["campaign_val"], out["campaign_test"] = \
        np.sort(perm[:a]), np.sort(perm[a:b]), np.sort(perm[b:])
    np.savez(out_dir(cfg, "data", "main") / "splits.npz", **out)
    return out


def load_campaigns(cfg: dict, scenario: str = "main"):
    return dict(np.load(out_dir(cfg, "data", scenario) / "campaigns.npz"))


def load_split(cfg: dict, split: str, part: str) -> np.ndarray:
    return np.load(out_dir(cfg, "data", "main") / "splits.npz")[f"{split}_{part}"]

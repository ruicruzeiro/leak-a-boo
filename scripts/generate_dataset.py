"""Generate a dataset of simulated step-testing campaigns on Area A of L-Town.

Each campaign has one leak at a random junction with a random emitter coefficient,
lognormal demand noise and Gaussian sensor noise. Both the clean and the noisy
measurements are saved, so noise levels can be changed later without re-simulating.

Usage (from the repo root):
    python scripts/generate_dataset.py [--config config.yaml] [--n 200]

Output (in paths.out_dir):
    campaigns.npz  arrays indexed by campaign (see README section in save_dataset)
    meta.json      junctions, sensors, zones, closed pipes and the config used
"""
import argparse
import json
import os
import shutil
import sys
import time
from multiprocessing import Pool

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.campaign import simulate_campaign  # noqa: E402
from src.network import (area_a_junctions, area_a_model,  # noqa: E402
                         partition_zones, pressure_sensors)

# per-worker state (built once in each process by _init_worker)
_W = {}


def _init_worker(inp, boundary, sensors, cfg, tmp_dir):
    _W["wn"] = area_a_model(inp)
    _W["boundary"] = boundary
    _W["sensors"] = sensors
    _W["cfg"] = cfg
    _W["prefix"] = os.path.join(tmp_dir, f"w{os.getpid()}")


def sample_coef(rng, lc):
    lo, hi = float(lc["coef_min"]), float(lc["coef_max"])
    if lc["coef_sampling"] == "loguniform":
        return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    return float(rng.uniform(lo, hi))


def _run_one(job):
    """Simulate campaign i at leak_node. Returns None if EPANET fails."""
    i, leak_node, seed = job
    cfg = _W["cfg"]
    rng = np.random.default_rng([seed, i])  # reproducible regardless of worker order
    coef = sample_coef(rng, cfg["leak"])
    c = cfg["campaign"]
    try:
        q, p, q_leak = simulate_campaign(
            _W["wn"], _W["boundary"], _W["sensors"], leak_node, coef,
            demand_sigma=c["demand_sigma"], rng=rng, file_prefix=_W["prefix"],
            step=c["step_minutes"] * 60, start=c["start_hour"] * 3600,
            required_pressure=c["required_pressure"])
    except Exception as e:  # noqa: BLE001
        return i, None, repr(e)

    # sensor noise (measurement layer, applied on top of the clean simulation)
    sn = cfg["sensor_noise"]
    q_noisy = q * (1 + rng.normal(0, sn["flow_rel_sigma"], q.shape))
    p_noisy = np.clip(p + rng.normal(0, sn["pressure_sigma"], p.shape), 0, None)
    return i, dict(q=q, p=p, q_noisy=q_noisy, p_noisy=p_noisy,
                   q_leak=q_leak, coef=coef), None


def make_split(leak_idx, n_nodes, fractions, by, rng):
    """0 = train, 1 = val, 2 = test."""
    f = np.cumsum(fractions) / np.sum(fractions)
    if by == "node":  # test/val leak locations never appear in training
        perm = rng.permutation(n_nodes)
        node_split = np.zeros(n_nodes, dtype=np.int8)
        node_split[perm[int(f[0] * n_nodes):int(f[1] * n_nodes)]] = 1
        node_split[perm[int(f[1] * n_nodes):]] = 2
        return node_split[leak_idx]
    n = len(leak_idx)
    perm = rng.permutation(n)
    split = np.zeros(n, dtype=np.int8)
    split[perm[int(f[0] * n):int(f[1] * n)]] = 1
    split[perm[int(f[1] * n):]] = 2
    return split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "config.yaml"))
    ap.add_argument("--n", type=int, help="override dataset.n_campaigns (quick tests)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    os.chdir(ROOT)

    seed = cfg["seed"]
    dc = cfg["dataset"]
    n = args.n or dc["n_campaigns"]
    inp = cfg["paths"]["inp"]
    out_dir = cfg["paths"]["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    tmp_dir = os.path.join(out_dir, "_epanet_tmp")
    os.makedirs(tmp_dir, exist_ok=True)

    # network, sensors and zones (fixed for the whole dataset)
    wn = area_a_model(inp)
    junctions = area_a_junctions(wn)
    sensors = [s for s in pressure_sensors(inp) if s in wn.node_name_list]
    zones, boundary = partition_zones(wn, k=cfg["network"]["n_zones"],
                                      seed=cfg["network"]["partition_seed"])
    zone_of = {nd: z for z, zn in enumerate(zones) for nd in zn}
    print(f"Area A: {len(junctions)} junctions, {len(sensors)} sensors, "
          f"zones {[len(z) for z in zones]}, closures {[len(b) for b in boundary[:-1]]}")

    # leak locations: uniform over Area A junctions
    rng = np.random.default_rng(seed)
    leak_idx = rng.integers(0, len(junctions), n)
    jobs = [(i, junctions[leak_idx[i]], seed) for i in range(n)]

    n_steps = len(boundary)
    q = np.full((n, n_steps), np.nan)
    p = np.full((n, n_steps, len(sensors)), np.nan)
    q_noisy, p_noisy, q_leak = q.copy(), p.copy(), q.copy()
    coef = np.full(n, np.nan)
    ok = np.zeros(n, dtype=bool)

    t0 = time.time()
    with Pool(dc["n_workers"], initializer=_init_worker,
              initargs=(inp, boundary, sensors, cfg, tmp_dir)) as pool:
        for k, (i, r, err) in enumerate(pool.imap_unordered(_run_one, jobs, chunksize=16), 1):
            if r is None:
                print(f"  campaign {i} failed: {err}")
            else:
                q[i], p[i], q_noisy[i], p_noisy[i] = r["q"], r["p"], r["q_noisy"], r["p_noisy"]
                q_leak[i], coef[i], ok[i] = r["q_leak"], r["coef"], True
            if k % 500 == 0 or k == n:
                el = time.time() - t0
                print(f"  {k}/{n} campaigns  ({el:.0f} s, ETA {el / k * (n - k):.0f} s)")
    shutil.rmtree(tmp_dir, ignore_errors=True)

    # drop failed campaigns, then split
    keep = np.where(ok)[0]
    split = make_split(leak_idx[keep], len(junctions), dc["split"], dc["split_by"],
                       np.random.default_rng(seed + 1))

    out = os.path.join(out_dir, dc["out_file"])
    np.savez_compressed(
        out,
        q=q[keep], p=p[keep],                     # clean inlet flow (L/s) and pressures (m)
        q_noisy=q_noisy[keep], p_noisy=p_noisy[keep],  # with sensor noise (model inputs)
        leak_idx=leak_idx[keep],                  # index into meta["junctions"]
        leak_zone=np.array([zone_of[junctions[j]] for j in leak_idx[keep]]),
        leak_coef=coef[keep], q_leak=q_leak[keep],     # leak outflow per step (L/s)
        split=split)                              # 0 train, 1 val, 2 test
    meta = dict(junctions=junctions, sensors=sensors,
                zones=[sorted(z) for z in zones], boundary=boundary,
                n_failed=int(n - len(keep)), config=cfg)
    json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=1)

    print(f"Saved {len(keep)} campaigns ({n - len(keep)} failed) to {out}  "
          f"[train/val/test = {np.bincount(split, minlength=3).tolist()}]  "
          f"in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

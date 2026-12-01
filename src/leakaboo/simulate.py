"""Simulation of the step-testing campaigns with WNTR and EPANET 2.2 (Sections III-D and III-E)."""
from __future__ import annotations

import logging
import math
import os
import tempfile
import warnings
from multiprocessing import Pool

import numpy as np
import wntr
from wntr.network.controls import Control, ControlAction

from .network import DMA, Zones

log = logging.getLogger(__name__)
READING = 60   # s, one pressure and flow reading per minute


def lognormal(rng, sigma, size=None):
    """Lognormal factors with mean 1, so the expected demand is not changed."""
    return np.exp(sigma * rng.standard_normal(size) - sigma ** 2 / 2)


class Simulator:
    """Holds one network model and changes it in place for each campaign.

    Every pattern is resampled to one value per minute from the start of the test, and
    every demand gets its own copy, so demand can change from one step to the next.
    Background leakage is an emitter at every DMA junction, proportional to half the
    length of the pipes connected to it, sized to a fraction of the night consumption."""

    def __init__(self, inp_file, dma: DMA, zones: dict[int, Zones], cfg: dict):
        self.dma, self.zones, self.cfg = dma, zones, cfg
        self.wn = wn = wntr.network.WaterNetworkModel(str(inp_file))
        h, t = wn.options.hydraulic, wn.options.time
        h.demand_model = "PDD"
        h.required_pressure = cfg["simulation"]["required_pressure"]
        h.minimum_pressure = 0.0
        h.emitter_exponent = cfg["simulation"]["emitter_exponent"]
        h.trials = cfg["simulation"]["trials"]
        h.unbalanced = "STOP"          # L-TOWN.inp has "Unbalanced Continue 10", which hides non-convergence
        h.unbalanced_value = None
        wn.options.quality.parameter = "NONE"
        st = cfg["step_test"]
        start = int(st["start_h"] * 3600)
        self.duration = int(st["duration_min"] * 60)
        self.n = n = self.duration // READING
        clock = int(t.pattern_start) + start + READING * np.arange(n)
        for name in wn.pattern_name_list:
            pat = wn.get_pattern(name)
            m = np.asarray(pat.multipliers, float)
            pat.multipliers = m[(clock // int(t.pattern_timestep)) % len(m)]
        t.pattern_timestep = READING
        t.pattern_start = 0
        t.start_clocktime = start
        t.hydraulic_timestep = t.report_timestep = READING
        default = h.pattern if h.pattern in wn.pattern_name_list else None
        self.junctions = wn.junction_name_list
        pats, base, jidx = [], [], []
        for k, j in enumerate(self.junctions):
            for i, d in enumerate(wn.get_node(j).demand_timeseries_list):
                src = d.pattern_name or default
                base.append(np.asarray(wn.get_pattern(src).multipliers, float) if src
                            else np.ones(n))
                wn.add_pattern(f"D_{k}_{i}", base[-1].copy())
                d.pattern_name = f"D_{k}_{i}"
                pats.append(wn.get_pattern(f"D_{k}_{i}"))
                jidx.append(k)
        self.pats, self.base, self.jidx = pats, np.array(base), np.array(jidx, int)
        self.prefix = os.path.join(tempfile.mkdtemp(prefix="leakaboo_"), "sim")
        # background leakage coefficient per metre of pipe
        self.L = np.asarray(dma.node_length())
        self.kappa = 0.0
        frac = cfg["simulation"].get("background", {}).get("fraction", 0.0)
        if frac > 0:
            res = self._run(1)
            p = np.maximum(res.node["pressure"].loc[0, dma.nodes].to_numpy(), 0.0)
            q = self._inflow(res)[0] / 1000
            self.kappa = frac * q / (self.L * np.sqrt(p)).sum()
        warnings.filterwarnings("ignore", message="Not all curves were used")

    def _inflow(self, res):
        flow = res.link["flowrate"][self.dma.inlet_links].to_numpy()
        return (flow * np.asarray(self.dma.inlet_sign)).sum(1) * 1000

    def _run(self, K, leak_node=None, C=0.0, static=None, step=None, bg=None):
        """Runs one campaign and returns the WNTR results, one reading per minute."""
        wn, dma = self.wn, self.dma
        dt = self.duration // K
        f = np.ones((len(self.junctions), self.n))
        if static is not None:
            f *= np.asarray(static)[:, None]
        if step is not None:
            f *= np.asarray(step)[:, np.minimum(np.arange(self.n) * READING // dt, K - 1)]
        for pat, b, k in zip(self.pats, self.base, self.jidx):
            pat.multipliers = b * f[k]
        emit = self.kappa * self.L * (np.ones(dma.n) if bg is None else np.asarray(bg))
        if leak_node is not None:
            emit[leak_node] += C
        for name, c in zip(dma.nodes, emit):
            wn.get_node(name).emitter_coefficient = float(c) if c > 0 else None
        wn.options.time.duration = self.n * READING - READING
        names = []
        closures = self.zones[K].closures if K in self.zones else []   # K = 1: no closures
        for k, links in enumerate(closures, start=1):
            for ln in links:
                act = ControlAction(wn.get_link(ln), "status", wntr.network.LinkStatus.Closed)
                names.append(f"close_{ln}")
                wn.add_control(names[-1], Control._time_control(wn, k * dt, "SIM_TIME", False, act))
        h = wn.options.hydraulic
        sim = lambda: wntr.sim.EpanetSimulator(wn).run_sim(
            file_prefix=self.prefix, version=2.2, convergence_error=True)
        try:
            try:
                return sim()
            except Exception:                    # noqa: BLE001, not converged: retry with damping
                h.damplimit = 0.1
                return sim()
        finally:
            h.damplimit = 0.0
            for n in names:
                wn.remove_control(n)

    def run(self, K, leak_node=None, C=0.0, static=None, step=None, bg=None):
        """Sensor pressures (K, M) in m and inlet flow (K,) in L/s, each the average of the
        one-minute readings of a step, and the leak flow at the start of the test.
        ``leak_node`` is an index into ``dma.nodes``; ``static`` (J,) and ``step`` (J, K)
        multiply the demand of each junction of the model; ``bg`` (N,) multiplies the
        background leakage of each DMA junction. Without noise."""
        res = self._run(K, leak_node, C, static, step, bg)
        dt = self.duration // K
        blocks = np.arange(self.n) * READING // dt
        p = np.maximum(res.node["pressure"][self.dma.sensors].to_numpy()[:self.n], 0.0)
        p = np.stack([p[blocks == k].mean(0) for k in range(K)])
        p = np.where(self.zones[K].sensor_active(self.dma), p, 0.0)
        qr = self._inflow(res)[:self.n]
        q = np.array([qr[blocks == k].mean() for k in range(K)])
        q_leak = 0.0
        if leak_node is not None:
            p0 = max(res.node["pressure"].loc[0, self.dma.nodes[leak_node]], 0.0)
            q_leak = C * p0 ** self.wn.options.hydraulic.emitter_exponent * 1000
        return p, q, q_leak


def observe(data, K, cfg, active, sigma_reading=None, sigma_offset=None):
    """Adds the measurement noise to the stored noise-free values (Section III-E).
    The noise of a step is that of the average of its one-minute readings; the offset of
    each sensor is the same at every step of a campaign. ``active`` is (K, M)."""
    nz = cfg["noise"]
    sr = nz["sigma_pressure_reading"] if sigma_reading is None else sigma_reading
    so = nz["sigma_offset"] if sigma_offset is None else sigma_offset
    readings = cfg["step_test"]["duration_min"] * 60 // K // READING
    p = data[f"p_K{K}"] + sr / math.sqrt(readings) * data["zp"][:, :K] \
        + so * data["zo"][:, None, :]
    p = np.where(active, np.maximum(p, 0.0), 0.0)
    q = data[f"q_K{K}"] * (1 + nz["flow_rel"] * data["zq"][:, :K])
    return p, q


# ------------------------------------------------------------------ campaigns
_SIM = None


def _init(inp_file, dma, zones, cfg):
    global _SIM
    logging.getLogger("wntr").setLevel(logging.ERROR)
    _SIM = Simulator(inp_file, dma, zones, cfg)


def _campaign(args):
    """One campaign, simulated for every K with the same random values."""
    i, seed, leak_nodes = args
    cfg, dma, sim = _SIM.cfg, _SIM.dma, _SIM
    rng = np.random.default_rng([seed, i])
    w = sim.L[leak_nodes] / sim.L[leak_nodes].sum()   # proportional to pipe length
    v = int(rng.choice(leak_nodes, p=w))
    C = math.exp(rng.uniform(math.log(cfg["leaks"]["C_min"]), math.log(cfg["leaks"]["C_max"])))
    u, b = cfg["uncertainty"], cfg["simulation"].get("background", {})
    J, kmax, M = len(sim.junctions), max(sim.zones), len(dma.sensors)
    static = lognormal(rng, u["sigma_global"]) * lognormal(rng, u["sigma_node"], J)
    step = lognormal(rng, u["sigma_step_global"], kmax)[None, :] \
        * lognormal(rng, u["sigma_step_node"], (J, kmax))
    bg = lognormal(rng, b.get("sigma_global", 0.0)) * lognormal(rng, b.get("sigma_node", 0.0), dma.n)
    out = {"campaign": i, "leak_node": v, "C": C,
           "zp": rng.standard_normal((kmax, M)), "zq": rng.standard_normal(kmax),
           "zo": rng.standard_normal(M)}
    try:
        for K in sorted(sim.zones):
            p, q, out["q_leak"] = sim.run(K, v, C, static, step[:, :K], bg)
            out[f"p_K{K}"], out[f"q_K{K}"] = p, q
    except Exception as e:                       # noqa: BLE001, a failed run is reported
        log.warning("campaign %d failed: %s", i, e)
        return None
    return out


def generate(inp_file, dma, zones, cfg, n, seed, leak_nodes=None) -> dict:
    """Noise-free results of ``n`` campaigns and the random draws of their noise."""
    leak_nodes = np.arange(dma.n) if leak_nodes is None else np.asarray(leak_nodes)
    workers = cfg["dataset"]["workers"] or os.cpu_count()
    results, failed = [], 0
    with Pool(workers, initializer=_init, initargs=(str(inp_file), dma, zones, cfg)) as pool:
        for r in pool.imap(_campaign, [(i, seed, leak_nodes) for i in range(n)], chunksize=8):
            if r is None:
                failed += 1
            else:
                results.append(r)
            if (len(results) + failed) % 500 == 0:
                log.info("%d/%d campaigns", len(results) + failed, n)
    log.info("%d campaigns simulated, %d failed", len(results), failed)
    out = {k: np.array([r[k] for r in results]) for k in results[0]}
    out["failed"] = np.array(failed)
    return out


def _signature(args):
    K, v, C = args
    p, q, _ = _SIM.run(K, v, C)
    return p, q


def signatures(inp_file, dma, zones, cfg, K, C) -> tuple[np.ndarray, np.ndarray]:
    """Noise-free pressures (N, K, M) and inlet flows (N, K) with a leak of size ``C`` at
    each junction in turn and nominal demands, for the correlation baseline (Section III-G)."""
    workers = cfg["dataset"]["workers"] or os.cpu_count()
    with Pool(workers, initializer=_init, initargs=(str(inp_file), dma, zones, cfg)) as pool:
        out = pool.map(_signature, [(K, v, C) for v in range(dma.n)], chunksize=8)
    return np.array([o[0] for o in out]), np.array([o[1] for o in out])

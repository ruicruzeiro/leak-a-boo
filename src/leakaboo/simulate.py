"""Simulation of the step-testing campaigns with WNTR and EPANET 2.2 (Sections III-D and III-E)."""
from __future__ import annotations

import logging
import math
import os
import tempfile
from multiprocessing import Pool

import numpy as np
import wntr
from wntr.network.controls import Control, ControlAction

from .network import DMA, Zones

log = logging.getLogger(__name__)


class Simulator:
    """Holds one network model and changes it in place for each campaign."""

    def __init__(self, inp_file, dma: DMA, zones: dict[int, Zones], cfg: dict):
        self.dma, self.zones, self.cfg = dma, zones, cfg
        self.wn = wn = wntr.network.WaterNetworkModel(str(inp_file))
        h, t = wn.options.hydraulic, wn.options.time
        h.demand_model = "PDD"
        h.required_pressure = cfg["simulation"]["required_pressure"]
        h.minimum_pressure = 0.0
        h.emitter_exponent = cfg["simulation"]["emitter_exponent"]
        h.trials = cfg["simulation"]["trials"]
        wn.options.quality.parameter = "NONE"
        st = cfg["step_test"]
        t.start_clocktime = t.pattern_start = int(st["start_h"] * 3600)
        self.duration = st["duration_min"] * 60
        self.base = {j: [d.base_value for d in wn.get_node(j).demand_timeseries_list]
                     for j in wn.junction_name_list}
        self.prefix = os.path.join(tempfile.mkdtemp(prefix="leakaboo_"), "sim")

    def run(self, K, leak_node=None, C=0.0, demand_factors=None):
        """Returns sensor pressures (K, M) in m, inlet flow (K,) in L/s and the leak flow at t=0."""
        wn, dma = self.wn, self.dma
        dt = self.duration // (K - 1) if K > 1 else 3600
        times = [t * dt for t in range(K)]
        wn.options.time.duration = times[-1]
        wn.options.time.hydraulic_timestep = wn.options.time.report_timestep = dt
        if demand_factors is not None:
            for j, f in demand_factors.items():
                for d, b in zip(wn.get_node(j).demand_timeseries_list, self.base[j]):
                    d.base_value = b * f
        leak = dma.nodes[leak_node] if leak_node is not None else None
        if leak:
            wn.get_node(leak).emitter_coefficient = C
        names = []
        for k, links in enumerate(self.zones[K].closures, start=1):
            for ln in links:
                act = ControlAction(wn.get_link(ln), "status", wntr.network.LinkStatus.Closed)
                names.append(f"close_{ln}")
                wn.add_control(names[-1], Control._time_control(wn, times[k], "SIM_TIME", False, act))
        try:
            res = wntr.sim.EpanetSimulator(wn).run_sim(file_prefix=self.prefix, version=2.2)
        finally:                                   # restore the model
            for n in names:
                wn.remove_control(n)
            if leak:
                wn.get_node(leak).emitter_coefficient = None
            if demand_factors is not None:
                for j in demand_factors:
                    for d, b in zip(wn.get_node(j).demand_timeseries_list, self.base[j]):
                        d.base_value = b
        p = res.node["pressure"].loc[times, dma.sensors].to_numpy()
        p = np.where(self.zones[K].sensor_active(dma), np.maximum(p, 0.0), 0.0)
        flow = res.link["flowrate"].loc[times, dma.inlet_links].to_numpy()
        q = (flow * np.asarray(dma.inlet_sign)).sum(1) * 1000
        q_leak = 0.0
        if leak:
            p0 = max(res.node["pressure"].loc[0, leak], 0.0)
            q_leak = C * p0 ** wn.options.hydraulic.emitter_exponent * 1000
        return p, q, q_leak


# ------------------------------------------------------------------ campaigns
_SIM = None


def _init(inp_file, dma, zones, cfg):
    global _SIM
    logging.getLogger("wntr").setLevel(logging.ERROR)
    _SIM = Simulator(inp_file, dma, zones, cfg)


def _campaign(args):
    """One campaign, simulated for every K with the same random values."""
    i, seed, leak_nodes = args
    cfg, dma = _SIM.cfg, _SIM.dma
    rng = np.random.default_rng([seed, i])
    v = int(rng.choice(leak_nodes))
    C = math.exp(rng.uniform(math.log(cfg["leaks"]["C_min"]), math.log(cfg["leaks"]["C_max"])))
    u = cfg["uncertainty"]
    g = math.exp(u["sigma_global"] * rng.standard_normal())
    node_f = np.exp(u["sigma_node"] * rng.standard_normal(len(_SIM.base)))
    factors = {j: g * f for j, f in zip(_SIM.base, node_f)}
    kmax = max(_SIM.zones)
    zp = rng.standard_normal((kmax, len(dma.sensors)))
    zq = rng.standard_normal(kmax)
    out = {"leak_node": v, "C": C}
    for K in sorted(_SIM.zones):
        p, q, q_leak = _SIM.run(K, v, C, factors)
        out["q_leak"] = q_leak
        out[f"p_clean_K{K}"], out[f"q_clean_K{K}"] = p, q
        out[f"p_K{K}"] = np.maximum(p + cfg["noise"]["sigma_pressure"] * zp[:K], 0.0)
        out[f"q_K{K}"] = q * (1 + cfg["noise"]["flow_rel"] * zq[:K])
    return out


def generate(inp_file, dma, zones, cfg, n, seed, leak_nodes=None) -> dict:
    leak_nodes = list(range(dma.n)) if leak_nodes is None else list(leak_nodes)
    workers = cfg["dataset"]["workers"] or os.cpu_count()
    with Pool(workers, initializer=_init, initargs=(str(inp_file), dma, zones, cfg)) as pool:
        results = []
        for r in pool.imap(_campaign, [(i, seed, leak_nodes) for i in range(n)], chunksize=8):
            results.append(r)
            if len(results) % 500 == 0:
                log.info("%d/%d campaigns", len(results), n)
    return {k: np.array([r[k] for r in results]) for k in results[0]}

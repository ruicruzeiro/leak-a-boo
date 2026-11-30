"""Simulation of one step-testing campaign with WNTR and EPANET 2.2 (Section III-D)."""
from __future__ import annotations

import logging
import math
import os
import tempfile
from dataclasses import dataclass

import numpy as np
import wntr
from wntr.network.controls import Control, ControlAction

from .network import DMA
from .zones import StepTest

log = logging.getLogger(__name__)


@dataclass
class CampaignParams:
    """All random values of one campaign, drawn from standard distributions so
    that the same campaign can be reused with different noise or uncertainty levels."""
    index: int
    leak_node: int
    C: float
    z_global: float
    z_node: np.ndarray        # (N,)
    z_step: np.ndarray        # (Kmax,)
    z_offset: np.ndarray      # (M,)
    z_pressure: np.ndarray    # (Kmax, M)
    z_flow: np.ndarray        # (Kmax,)
    z_rough: np.ndarray       # (n_pipes,)
    u_diam: np.ndarray        # (n_pipes,)


def draw_params(index: int, seed: int, n: int, m: int, kmax: int, n_pipes: int,
                cfg: dict) -> CampaignParams:
    rng = np.random.default_rng([seed, index])
    lo, hi = math.log(cfg["leaks"]["C_min"]), math.log(cfg["leaks"]["C_max"])
    return CampaignParams(
        index=index,
        leak_node=int(rng.integers(n)),
        C=float(math.exp(rng.uniform(lo, hi))),
        z_global=float(rng.standard_normal()),
        z_node=rng.standard_normal(n),
        z_step=rng.standard_normal(kmax),
        z_offset=rng.standard_normal(m),
        z_pressure=rng.standard_normal((kmax, m)),
        z_flow=rng.standard_normal(kmax),
        z_rough=rng.standard_normal(n_pipes),
        u_diam=rng.uniform(size=n_pipes),
    )


class CampaignSimulator:
    """Keeps one network model in memory and changes it in place for each run."""

    def __init__(self, inp_file, dma: DMA, steptests: dict[int, StepTest], cfg: dict,
                 workdir: str | None = None):
        self.cfg = cfg
        self.dma = dma
        self.steptests = steptests
        self.wn = wntr.network.WaterNetworkModel(str(inp_file))
        self.workdir = workdir or tempfile.mkdtemp(prefix="leakaboo_")
        self.prefix = os.path.join(self.workdir, f"sim_{os.getpid()}")
        sim = cfg["simulation"]
        o = self.wn.options
        o.hydraulic.demand_model = "PDD"
        o.hydraulic.required_pressure = sim["required_pressure"]
        o.hydraulic.minimum_pressure = sim["minimum_pressure"]
        o.hydraulic.pressure_exponent = sim["pressure_exponent"]
        o.quality.parameter = "NONE"
        o.hydraulic.trials = sim.get("trials", 300)
        self.t0 = sim["start_clocktime_h"] * 3600
        o.time.start_clocktime = self.t0
        o.time.pattern_start = sim["day"] * 86400 + self.t0
        o.time.report_start = 0
        self.duration = sim["duration_min"] * 60
        self._prepare_patterns(list(steptests))
        self.node_index = {n: i for i, n in enumerate(dma.nodes)}
        self.base = {}
        for name, j in self.wn.junctions():
            self.base[name] = [d.base_value for d in j.demand_timeseries_list]
        self.pipes = list(self.wn.pipe_name_list)
        self.pipe_rough = np.array([self.wn.get_link(p).roughness for p in self.pipes])
        self.pipe_diam = np.array([self.wn.get_link(p).diameter for p in self.pipes])
        self.beta_train = cfg["simulation"]["emitter_exponent"]
        self.p_ref = self._nominal_node_pressures()

    def _nominal_node_pressures(self) -> np.ndarray:
        """Leak-free pressure at every DMA junction at the start of the campaign."""
        o = self.wn.options.time
        o.duration, o.hydraulic_timestep, o.report_timestep = 0, 3600, 3600
        res = wntr.sim.EpanetSimulator(self.wn).run_sim(
            file_prefix=self.prefix, version=self.cfg["simulation"]["epanet_version"])
        return np.maximum(res.node["pressure"].loc[0, self.dma.nodes].to_numpy(float), 1.0)

    # ------------------------------------------------------------------ setup
    def _dt(self, K: int) -> float:
        return self.duration / (K - 1) if K > 1 else 0.0

    def _prepare_patterns(self, K_values):
        """Give every demand a named pattern with a time step that divides the
        interval between closures, so each step can get its own demand factor."""
        o = self.wn.options
        step = int(o.time.pattern_timestep)
        g = step
        for K in K_values:
            if K > 1:
                g = math.gcd(g, int(self._dt(K)))
        g = math.gcd(g, int(o.time.pattern_start)) or step
        default = o.hydraulic.pattern
        if "__const__" not in self.wn.pattern_name_list:
            self.wn.add_pattern("__const__", [1.0])
        for _, j in self.wn.junctions():
            for d in j.demand_timeseries_list:
                if not d.pattern_name or d.pattern is None:
                    pname = default if default in self.wn.pattern_name_list else "__const__"
                    d.pattern_name = pname
        if g < step:
            rep = step // g
            for pname in self.wn.pattern_name_list:
                pat = self.wn.get_pattern(pname)
                pat.multipliers = np.repeat(np.asarray(pat.multipliers, float), rep)
            o.time.pattern_timestep = g
            log.info("Patterns resampled from %ds to %ds", step, g)
        const = self.wn.get_pattern("__const__")
        n_entries = int(round(86400 * (self.cfg["simulation"]["day"] + 1) / g)) + 1
        const.multipliers = np.ones(max(n_entries, 1))
        self.used_patterns = sorted({d.pattern_name for _, j in self.wn.junctions()
                                     for d in j.demand_timeseries_list})
        self.pattern_orig = {p: np.array(self.wn.get_pattern(p).multipliers, float)
                             for p in self.used_patterns}

    # ------------------------------------------------------------------ one run
    def run(self, K: int, params: CampaignParams | None = None, scenario: dict | None = None,
            leak: bool = True, leak_node: int | None = None, C: float | None = None):
        """Simulate a campaign. With ``params=None`` the nominal model is used
        (no uncertainty, no model error). Returns clean pressures (K, M), inlet
        flow (K,) in L/s, and the leak flow at t=0 in L/s."""
        cfg = scenario or self.cfg
        st = self.steptests[K]
        dt = self._dt(K)
        times = [int(round(t * dt)) for t in range(K)]
        wn, o = self.wn, self.wn.options
        o.time.duration = times[-1]
        o.time.hydraulic_timestep = int(dt) if K > 1 else 3600
        o.time.report_timestep = int(dt) if K > 1 else 3600
        o.hydraulic.emitter_exponent = cfg["simulation"]["emitter_exponent"]
        u = cfg["uncertainty"]

        # demands
        if params is not None:
            g = math.exp(u["sigma_global"] * params.z_global)
            for name, bases in self.base.items():
                i = self.node_index.get(name)
                f = g * (math.exp(u["sigma_node"] * params.z_node[i]) if i is not None else 1.0)
                for d, b in zip(wn.get_node(name).demand_timeseries_list, bases):
                    d.base_value = b * f
            step_f = np.exp(u["sigma_step"] * params.z_step[:K])
            pstep = o.time.pattern_timestep
            for pname in self.used_patterns:
                mult = self.pattern_orig[pname].copy()
                for t, f in zip(times, step_f):
                    idx = int((o.time.pattern_start + t) // pstep) % len(mult)
                    mult[idx] *= f
                wn.get_pattern(pname).multipliers = mult
            me = cfg["model_error"]
            if me["roughness_sigma"] > 0 or me["diameter_reduction_max"] > 0:
                rough = self.pipe_rough * np.exp(me["roughness_sigma"] * params.z_rough)
                diam = self.pipe_diam * (1 - me["diameter_reduction_max"] * params.u_diam)
                for p, r, dm in zip(self.pipes, rough, diam):
                    lk = wn.get_link(p)
                    lk.roughness, lk.diameter = float(r), float(dm)

        # leak
        node = leak_node if leak_node is not None else (params.leak_node if params else None)
        coef = C if C is not None else (params.C if params else None)
        leak_name = self.dma.nodes[node] if (leak and node is not None) else None
        if leak_name:
            beta = cfg["simulation"]["emitter_exponent"]
            if beta != self.beta_train:
                # keep the same leak flow at the nominal pressure of the leak node
                coef = coef * self.p_ref[node] ** (self.beta_train - beta)
            wn.get_node(leak_name).emitter_coefficient = coef

        # closures
        ctrl_names = []
        for k, links in enumerate(st.closures, start=1):
            for ln in links:
                act = ControlAction(wn.get_link(ln), "status", wntr.network.LinkStatus.Closed)
                c = Control._time_control(wn, times[k], "SIM_TIME", False, act)
                name = f"__close_{ln}"
                wn.add_control(name, c)
                ctrl_names.append(name)

        try:
            res = wntr.sim.EpanetSimulator(wn).run_sim(
                file_prefix=self.prefix, version=self.cfg["simulation"]["epanet_version"])
        finally:
            for name in ctrl_names:
                wn.remove_control(name)
            if leak_name:
                wn.get_node(leak_name).emitter_coefficient = None
            if params is not None:
                self._restore()

        pres = res.node["pressure"].loc[times, self.dma.sensors].to_numpy(float)
        flows = res.link["flowrate"].loc[times, self.dma.inlet_links].to_numpy(float)
        q = (flows * np.asarray(self.dma.inlet_link_sign)[None, :]).sum(1) * 1000.0
        active = st.sensor_active(self.dma.sensor_idx)
        pres = np.where(active, np.maximum(pres, 0.0), 0.0)
        leak_q0 = 0.0
        if leak_name:
            p0 = max(float(res.node["pressure"].loc[times[0], leak_name]), 0.0)
            leak_q0 = coef * p0 ** o.hydraulic.emitter_exponent * 1000.0
        return pres, q, leak_q0

    def _restore(self):
        wn = self.wn
        for name, bases in self.base.items():
            for d, b in zip(wn.get_node(name).demand_timeseries_list, bases):
                d.base_value = b
        for pname, mult in self.pattern_orig.items():
            wn.get_pattern(pname).multipliers = mult.copy()
        for p, r, dm in zip(self.pipes, self.pipe_rough, self.pipe_diam):
            lk = wn.get_link(p)
            lk.roughness, lk.diameter = float(r), float(dm)


def add_noise(p: np.ndarray, q: np.ndarray, params: CampaignParams, noise_cfg: dict):
    K = p.shape[0]
    pn = p + noise_cfg["sigma_offset"] * params.z_offset[None, :] \
           + noise_cfg["sigma_pressure"] * params.z_pressure[:K]
    qn = q * (1 + noise_cfg["flow_rel"] * params.z_flow[:K])
    return np.maximum(pn, 0.0), qn

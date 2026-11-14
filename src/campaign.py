"""Simulate one night-time step-testing campaign with a single leak on Area A of L-Town."""
import copy
import numpy as np
import wntr
from wntr.network.controls import Control, SimTimeCondition, ControlAction

STEP = 15 * 60          # 15 minutes between valve closures
START = 4 * 3600        # campaign starts at 04:00 (daily minimum of L-Town demand)


def simulate_campaign(wn_base, boundary, sensors, leak_node, leak_coef,
                      demand_sigma=0.1, rng=None, file_prefix="tmp",
                      step=STEP, start=START, required_pressure=20.0):
    """Run one campaign and return inlet flow and sensor pressures for each step.

    Step 0 is the baseline (all valves open); at step i (1..len(boundary)-1) the pipes in
    boundary[i-1] are closed, cumulatively, isolating zone i-1.

    leak_node / leak_coef : junction with the leak and its emitter coefficient (Q = C * p^0.5)
    demand_sigma          : std of the lognormal noise applied to each nodal base demand

    Returns (q, p, q_leak): inlet flow (L/s, shape n_steps), sensor pressures (m, shape
    n_steps x n_sensors) and leak outflow (L/s, shape n_steps). Pressures are noise-free;
    negative values (EPANET artefacts in isolated zones) are set to 0.
    """
    rng = rng or np.random.default_rng()
    wn = copy.deepcopy(wn_base)
    n_steps = len(boundary)  # baseline + (k-1) closures

    # demand uncertainty: independent multiplicative noise on each node
    for j in wn.junction_name_list:
        for ts in wn.get_node(j).demand_timeseries_list:
            ts.base_value *= rng.lognormal(0.0, demand_sigma)

    # leak as an emitter
    if leak_node is not None:
        wn.get_node(leak_node).emitter_coefficient = leak_coef

    # cumulative valve closures at t = i * STEP
    for i, pipes in enumerate(boundary[:-1], start=1):
        for p in pipes:
            act = ControlAction(wn.get_link(p), "status", wntr.network.LinkStatus.Closed)
            wn.add_control(f"close_{p}", Control(SimTimeCondition(wn, "=", i * step), act))

    o = wn.options
    o.time.duration = (n_steps - 1) * step
    o.time.hydraulic_timestep = step
    o.time.report_timestep = step
    o.time.pattern_start = start
    o.time.quality_timestep = 0
    o.hydraulic.demand_model = "PDD"
    o.hydraulic.required_pressure = required_pressure
    o.hydraulic.minimum_pressure = 0.0

    res = wntr.sim.EpanetSimulator(wn).run_sim(file_prefix=file_prefix)
    q = res.link["flowrate"][["PRV-1", "PRV-2"]].sum(axis=1).values * 1000  # L/s
    pressure = res.node["pressure"].clip(lower=0.0)  # isolated zones: no supply -> 0 m
    p = pressure[sensors].values                                                # m
    if leak_node is None:
        q_leak = np.zeros(n_steps)
    else:
        q_leak = leak_coef * np.sqrt(pressure[leak_node].values) * 1000          # L/s
    return q, p, q_leak

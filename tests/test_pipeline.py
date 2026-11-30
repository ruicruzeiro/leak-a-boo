"""Tests on a small synthetic network with the same structure as L-Town:
two reservoirs feeding the DMA through PRVs, a second area behind a third PRV
and a third area behind a pump and a tank."""
import math

import numpy as np
import pytest
import wntr

from leakaboo import network as N
from leakaboo import zones as Z
from leakaboo.config import load_config
from leakaboo.features import distance_matrix
from leakaboo.metrics import per_campaign
from leakaboo.simulation import CampaignSimulator, add_noise, draw_params


def grid(wn, prefix, nx_, ny_, x0, y0, elev=20.0):
    for i in range(nx_):
        for j in range(ny_):
            wn.add_junction(f"{prefix}{i}_{j}", base_demand=2e-4, demand_pattern="P",
                            elevation=elev + (i + j) % 3, coordinates=(x0 + 100 * i, y0 + 100 * j))
    k = 0
    for i in range(nx_):
        for j in range(ny_):
            for di, dj in ((1, 0), (0, 1)):
                if i + di < nx_ and j + dj < ny_:
                    wn.add_pipe(f"{prefix}p{k}", f"{prefix}{i}_{j}", f"{prefix}{i + di}_{j + dj}",
                                length=100, diameter=0.15, roughness=120)
                    k += 1


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    wn = wntr.network.WaterNetworkModel()
    wn.add_pattern("P", [1.0] * 4 + [0.4] * 2 + [1.2] * 18)
    grid(wn, "a", 10, 10, 0, 0)
    grid(wn, "b", 3, 3, 1200, 0)
    grid(wn, "c", 3, 3, 0, 1200)
    for r, (node, xy) in {"R1": ("a0_0", (-300, 0)), "R2": ("a9_9", (1200, 1200))}.items():
        wn.add_reservoir(r, base_head=90, coordinates=xy)
        wn.add_junction(f"u{r}", elevation=20, coordinates=(xy[0] + 50, xy[1]))
        wn.add_pipe(f"pr{r}", r, f"u{r}", length=50, diameter=0.3, roughness=120)
        wn.add_valve(f"PRV{r}", f"u{r}", node, diameter=0.3, valve_type="PRV", initial_setting=55)
    wn.add_valve("PRVB", "a9_0", "b0_0", diameter=0.15, valve_type="PRV", initial_setting=40)
    wn.add_tank("T1", elevation=60, init_level=5, min_level=0, max_level=10, diameter=10,
                coordinates=(0, 1100))
    wn.add_curve("pc", "HEAD", [(0.01, 40.0)])
    wn.add_pump("PUMP", "a0_9", "T1", pump_type="HEAD", pump_parameter="pc")
    wn.add_pipe("tc", "T1", "c0_0", length=100, diameter=0.15, roughness=120)
    path = tmp_path_factory.mktemp("net") / "synthetic.inp"
    wntr.network.write_inpfile(wn, str(path), version=2.2)
    cfg = load_config(overrides={"simulation": {"day": 0}})
    wn2 = N.load_network(path)
    wn2, removed = N.extract_dma(wn2, "auto")
    area = tmp_path_factory.mktemp("net") / "dma.inp"
    wntr.network.write_inpfile(wn2, str(area), version=2.2)
    sensors = [f"a{i}_{j}" for i in (1, 4, 7) for j in (2, 5, 8)]
    dma = N.build_dma(wn2, sensors, "auto", 1.0, removed)
    sts = {K: Z.build_zones(dma, K, 1, resolution=3.0) for K in (1, 3, 5)}
    return cfg, dma, sts, area, removed


def test_extraction(setup):
    cfg, dma, sts, area, removed = setup
    assert set(removed) >= {"PUMP", "PRVB"}
    assert dma.n == 100
    assert sorted(dma.inlet_links) == ["PRVR1", "PRVR2"]
    assert dma.m == 9


def test_zones(setup):
    cfg, dma, sts, *_ = setup
    for K, st in sts.items():
        assert st.K == K
        assert len(st.closures) == K - 1
        # the last zone holds the inlets
        for s in dma.inlet_nodes:
            assert st.zone[dma.nodes.index(s)] == K - 1
        # every closure leaves the rest connected to an inlet
        g = dma.graph()
        inlets = {dma.nodes.index(s) for s in dma.inlet_nodes}
        active = set(range(dma.n))
        for k in range(K - 1):
            active -= set(np.where(st.zone == k)[0])
            sub = g.subgraph(active)
            import networkx as nx
            assert all(set(c) & inlets for c in nx.connected_components(sub))


def test_simulation_mass_balance(setup):
    cfg, dma, sts, area, _ = setup
    sim = CampaignSimulator(area, dma, sts, cfg)
    p0, q0, _ = sim.run(5, None, leak=False)
    assert q0[0] > q0[-1] > 0                       # flow drops as zones are isolated
    v = int(np.where(sts[5].zone == 0)[0][0])        # leak in the first zone
    p, q, lq = sim.run(5, None, leak=True, leak_node=v, C=3e-4)
    assert lq > 0
    assert math.isclose(q[0] - q0[0], lq, rel_tol=0.02)   # leak appears at the inlet
    assert abs(q[1] - q0[1]) < 0.02 * lq                  # and disappears after closure 1
    assert (p[0] <= p0[0] + 1e-6).all()
    # the model is restored after each run
    p2, q2, _ = sim.run(5, None, leak=False)
    assert np.allclose(p2, p0) and np.allclose(q2, q0)


def test_campaign_reproducible(setup):
    cfg, dma, sts, area, _ = setup
    sim = CampaignSimulator(area, dma, sts, cfg)
    a = draw_params(3, 1, dma.n, dma.m, 5, len(sim.pipes), cfg)
    b = draw_params(3, 1, dma.n, dma.m, 5, len(sim.pipes), cfg)
    r1, r2 = sim.run(3, a), sim.run(3, b)
    assert np.allclose(r1[0], r2[0]) and np.allclose(r1[1], r2[1])
    pn, qn = add_noise(r1[0], r1[1], a, cfg["noise"])
    assert (pn >= 0).all() and pn.shape == r1[0].shape


def test_metrics(setup):
    cfg, dma, sts, *_ = setup
    st = sts[5]
    dist = distance_matrix(dma)
    true = np.array([0, 10])
    scores = np.zeros((2, dma.n))
    scores[0, 0] = 1.0                                 # perfect
    pc = per_campaign(scores, true, dma, st, dist)
    assert pc["rank"][0] == 1
    assert math.isclose(pc["inspect_m"][0], dma.node_length[0])
    # all tied: expected inspection is half the network plus half the true node
    exp = (dma.node_length.sum() - dma.node_length[10]) / 2 + dma.node_length[10]
    assert math.isclose(pc["inspect_m"][1], exp)

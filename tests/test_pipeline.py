"""Tests on a small synthetic network with the same structure as L-Town:
two reservoirs feeding the DMA through PRVs, a second area behind a third PRV
and a third area behind a pump and a tank."""
import math

import networkx as nx
import numpy as np
import pytest
import wntr
import yaml

from leakaboo.cli import ROOT
from leakaboo.evaluate import metrics
from leakaboo.network import build_dma, build_zones, extract_dma
from leakaboo.simulate import Simulator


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
    folder = tmp_path_factory.mktemp("net")
    wntr.network.write_inpfile(wn, str(folder / "full.inp"), version=2.2)
    wn, removed = extract_dma(wn)
    area = folder / "dma.inp"
    wntr.network.write_inpfile(wn, str(area), version=2.2)
    sensors = [f"a{i}_{j}" for i in (1, 4, 7) for j in (2, 5, 8)]
    dma = build_dma(wn, sensors)
    zones = {K: build_zones(dma, K, 1) for K in (1, 3)}
    cfg = yaml.safe_load(open(ROOT / "config" / "default.yaml"))
    return cfg, dma, zones, area, removed


def test_extraction(setup):
    cfg, dma, zones, area, removed = setup
    assert {"PUMP", "PRVB"} <= set(removed)
    assert dma.n == 100 and len(dma.sensors) == 9
    assert sorted(dma.inlet_links) == ["PRVR1", "PRVR2"]


def test_zones(setup):
    cfg, dma, zones, *_ = setup
    g, inlets = dma.graph(), set(dma.inlet_idx)
    for K, z in zones.items():
        zone = np.array(z.zone)
        assert z.K == K and len(z.closures) == K - 1
        assert (zone[dma.inlet_idx] == K - 1).all()     # the last zone holds the inlets
        active = set(range(dma.n))
        for k in range(K - 1):                         # the rest stays connected to an inlet
            active -= set(np.where(zone == k)[0])
            assert all(set(c) & inlets for c in nx.connected_components(g.subgraph(active)))


def test_simulation(setup):
    cfg, dma, zones, area, _ = setup
    sim = Simulator(area, dma, zones, cfg)
    p0, q0, _ = sim.run(3)
    assert q0[0] > q0[-1] > 0                          # flow drops as zones are isolated
    v = int(np.where(np.array(zones[3].zone) == 0)[0][0])
    p, q, q_leak = sim.run(3, v, 3e-4)
    assert q_leak > 0
    assert math.isclose(q[0] - q0[0], q_leak, rel_tol=0.02)   # the leak appears at the inlet
    assert abs(q[1] - q0[1]) < 0.02 * q_leak                  # and disappears after closure 1
    p2, q2, _ = sim.run(3)                                    # the model is restored
    assert np.allclose(p2, p0) and np.allclose(q2, q0)


def test_metrics(setup):
    cfg, dma, zones, *_ = setup
    L = dma.node_length()
    scores = np.zeros((2, dma.n))
    scores[0, 0] = 1.0                                         # perfect
    m = metrics(scores[:1], np.array([0]), dma, zones[3])
    assert math.isclose(m["inspect_median_pct"], 100 * L[0] / L.sum())
    m = metrics(scores[1:], np.array([10]), dma, zones[3])   # all tied
    exp = (L.sum() - L[10]) / 2 + L[10]
    assert math.isclose(m["inspect_median_pct"], 100 * exp / L.sum())


def test_explicit_inlets(setup, tmp_path):
    """Listing the inlets and outlets gives the same DMA and flows as the automatic rule."""
    cfg, dma, zones, area, _ = setup
    full = wntr.network.WaterNetworkModel(str(area).replace("dma.inp", "full.inp"))
    wn, _ = extract_dma(full, ["PRVR1", "PRVR2"], ["PRVB", "PUMP"], at_time=4 * 3600)
    path = tmp_path / "explicit.inp"
    wntr.network.write_inpfile(wn, str(path), version=2.2)
    d2 = build_dma(wn, dma.sensors, ["PRVR1", "PRVR2"])
    assert d2.nodes == dma.nodes and d2.inlet_links == ["PRVR1", "PRVR2"]
    z2 = {3: build_zones(d2, 3, 1)}
    q1 = Simulator(area, dma, zones, cfg).run(3)[1]
    q2 = Simulator(path, d2, z2, cfg).run(3)[1]
    assert np.allclose(q1, q2, rtol=1e-3)

"""The DMA (Section III-B) and the step-testing zones (Section III-C)."""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass

import networkx as nx
import numpy as np
import wntr


# ------------------------------------------------------------------ DMA
def _graph(wn) -> nx.MultiGraph:
    g = nx.MultiGraph()
    g.add_nodes_from(wn.node_name_list)
    for name, l in wn.links():
        g.add_edge(l.start_node_name, l.end_node_name, key=name)
    return g


def extract_dma(wn, inlet_links="auto", outlet_links=(), at_time=0):
    """Cut the DMA out of the network model. With ``inlet_links="auto"`` the DMA is
    the part fed by the reservoirs (works for L-Town). Otherwise it is the part
    between the given inlet and outlet links, which works for any EPANET model."""
    if inlet_links == "auto":
        return _extract_auto(wn)
    return _extract_between(wn, list(inlet_links), list(outlet_links), at_time)


def _extract_between(wn, inlets, outlets, at_time):
    """Keep what lies between the inlet and outlet links. The upstream end of each
    inlet is fed by a new reservoir with the head it has in the full network at
    ``at_time`` (seconds after the start of the patterns)."""
    sources = set(wn.reservoir_name_list) | set(wn.tank_name_list)
    ends = lambda names: {n for x in names for n in
                          (wn.get_link(x).start_node_name, wn.get_link(x).end_node_name)}
    g = _graph(wn)
    for name in inlets + outlets:
        l = wn.get_link(name)
        g.remove_edge(l.start_node_name, l.end_node_name, key=name)
    dma = set().union(*[c for c in map(set, nx.connected_components(g))
                        if c & ends(inlets) and not c & sources])
    if not dma:
        raise ValueError("No DMA found. The inlet and outlet links must close its boundary.")
    upstream = ends(inlets) - dma
    t = wn.options.time
    t.duration = int(at_time)
    t.hydraulic_timestep = t.report_timestep = max(int(at_time), 60)
    prefix = os.path.join(tempfile.mkdtemp(), "full")
    head = wntr.sim.EpanetSimulator(wn).run_sim(file_prefix=prefix).node["head"].iloc[-1]
    keep = dma | upstream
    drop_links = set(outlets) | {n for n, l in wn.links()
                                 if l.start_node_name not in keep or l.end_node_name not in keep}
    for c in list(wn.control_name_list):
        wn.remove_control(c)
    for n in drop_links:
        wn.remove_link(n, force=True)
    for n in [n for n in wn.node_name_list if n not in keep]:
        wn.remove_node(n, force=True)
    rough = {"H-W": 140.0, "D-W": 1e-4, "C-M": 0.011}[wn.options.hydraulic.headloss]
    for u in upstream & set(wn.junction_name_list):
        for d in wn.get_node(u).demand_timeseries_list:
            d.base_value = 0.0
        wn.add_reservoir(f"R_{u}", base_head=float(head[u]),
                         coordinates=wn.get_node(u).coordinates)
        wn.add_pipe(f"P_{u}", f"R_{u}", u, length=1.0, diameter=1.0, roughness=rough)
    return wn, sorted(drop_links)


def _extract_auto(wn):
    """Keep the part of the network fed by the reservoirs. Pumps, tanks and any
    valve that is the only way into a part without a reservoir (Area B's PRV)
    are removed, so in L-Town only Area A is left."""
    res = set(wn.reservoir_name_list)
    has_res = lambda comp: bool(comp & res)
    g = _graph(wn)
    remove = set(wn.pump_name_list) | {l for t in wn.tank_name_list for l in wn.get_links_for_node(t)}
    for name in remove:
        l = wn.get_link(name)
        g.remove_edge(l.start_node_name, l.end_node_name, key=name)
    for name in wn.valve_name_list:
        l = wn.get_link(name)
        g.remove_edge(l.start_node_name, l.end_node_name, key=name)
        comps = [set(c) for c in nx.connected_components(g)
                 if l.start_node_name in c or l.end_node_name in c]
        if any(has_res(c) for c in comps) and not all(has_res(c) for c in comps):
            remove.add(name)
        else:
            g.add_edge(l.start_node_name, l.end_node_name, key=name)
    keep = set().union(*[c for c in map(set, nx.connected_components(g)) if has_res(c)])
    drop_links = remove | {n for n, l in wn.links()
                           if l.start_node_name not in keep or l.end_node_name not in keep}
    for c in list(wn.control_name_list):
        wn.remove_control(c)
    for n in drop_links:
        wn.remove_link(n, force=True)
    for n in [n for n in wn.node_name_list if n not in keep]:
        wn.remove_node(n, force=True)
    return wn, sorted(drop_links)


@dataclass
class DMA:
    nodes: list            # candidate leak junctions
    sensors: list
    sensor_idx: list
    inlet_links: list      # PRV-1 and PRV-2 in L-Town
    inlet_sign: list       # +1 if positive flow enters the DMA
    inlet_idx: list        # junctions right after the inlets
    edges: list            # (i, j) node indices
    edge_links: list
    length: list           # m
    diameter: list         # m
    elevation: list
    coords: list

    @property
    def n(self):
        return len(self.nodes)

    def graph(self) -> nx.Graph:
        g = nx.Graph()
        g.add_nodes_from(range(self.n))
        for (i, j), le in zip(self.edges, self.length):
            if not g.has_edge(i, j) or le < g[i][j]["length"]:
                g.add_edge(i, j, length=le)
        return g

    def node_length(self) -> np.ndarray:
        """Half the length of the pipes connected to each junction."""
        out = np.zeros(self.n)
        for (i, j), le in zip(self.edges, self.length):
            out[i] += le / 2
            out[j] += le / 2
        return out

    def save(self, path):
        with open(path, "w") as f:
            json.dump(asdict(self), f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(**json.load(f))


def build_dma(wn, sensors, inlet_links="auto") -> DMA:
    res = set(wn.reservoir_name_list) | set(wn.tank_name_list)
    g = _graph(wn)
    if inlet_links == "auto":
        # the supply side is what stays connected to a reservoir without crossing a valve
        for v in wn.valve_name_list:
            l = wn.get_link(v)
            g.remove_edge(l.start_node_name, l.end_node_name, key=v)
        supply = set().union(*[c for c in map(set, nx.connected_components(g))
                               if c & res and len(c) < wn.num_nodes / 2])
        inlets = [v for v in wn.valve_name_list if (wn.get_link(v).start_node_name in supply)
                  != (wn.get_link(v).end_node_name in supply)]
    else:
        inlets = list(inlet_links)
        for v in inlets:
            l = wn.get_link(v)
            g.remove_edge(l.start_node_name, l.end_node_name, key=v)
        supply = set().union(*[c for c in map(set, nx.connected_components(g)) if c & res])
    nodes = [n for n in wn.junction_name_list if n not in supply]
    idx = {n: i for i, n in enumerate(nodes)}
    edges, names, length, diam = [], [], [], []
    for name, l in wn.links():
        if l.start_node_name in idx and l.end_node_name in idx:
            edges.append((idx[l.start_node_name], idx[l.end_node_name]))
            names.append(name)
            is_pipe = name in wn.pipe_name_list
            length.append(float(l.length) if is_pipe else 1.0)
            diam.append(float(l.diameter))
    sign = [1 if wn.get_link(v).start_node_name in supply else -1 for v in inlets]
    inlet_nodes = [wn.get_link(v).end_node_name if s == 1 else wn.get_link(v).start_node_name
                   for v, s in zip(inlets, sign)]
    sensors = [s for s in sensors if s in idx]
    return DMA(nodes=nodes, sensors=sensors, sensor_idx=[idx[s] for s in sensors],
               inlet_links=inlets, inlet_sign=sign, inlet_idx=[idx[n] for n in inlet_nodes],
               edges=edges, edge_links=names, length=length, diameter=diam,
               elevation=[float(wn.get_node(n).elevation) for n in nodes],
               coords=[list(wn.get_node(n).coordinates) for n in nodes])


# ------------------------------------------------------------------ zones
@dataclass
class Zones:
    K: int
    zone: list        # zone of each node, 0..K-1, the last one is never isolated
    closures: list    # pipes closed at each of the K-1 closures

    def isolated_at(self) -> np.ndarray:
        """Step at which each node is isolated (K if never)."""
        z = np.asarray(self.zone)
        return np.where(z < self.K - 1, z + 1, self.K)

    def sensor_active(self, dma: DMA) -> np.ndarray:
        """(K, M) True while the sensor is still supplied."""
        return np.arange(self.K)[:, None] < self.isolated_at()[dma.sensor_idx][None, :]

    def truncate(self, c: int) -> "Zones":
        """The campaign stopped after its first ``c`` closures: the zones that were not
        isolated are merged into a single last zone, which is never isolated."""
        z = np.minimum(np.asarray(self.zone), c)
        return Zones(c + 1, z.tolist(), self.closures[:c])


def build_zones(dma: DMA, K: int, seed: int = 42, max_cut: int | None = None) -> Zones:
    """Louvain communities joined into K zones, from the farthest from the inlets
    towards them. A group is added only if every remaining node can still reach an inlet
    and, if ``max_cut`` is given, if the zone can be isolated by closing at most
    ``max_cut`` pipes."""
    if K == 1:
        return Zones(1, [0] * dma.n, [])
    g = dma.graph()
    inlets = set(dma.inlet_idx)
    groups = [set(c) for c in nx.community.louvain_communities(g, seed=seed)]
    dist = nx.multi_source_dijkstra_path_length(g, inlets, weight="length")
    far = [np.mean([dist[i] for i in c]) for c in groups]
    group_of = {i: k for k, c in enumerate(groups) for i in c}
    free = sorted((i for i, c in enumerate(groups) if not c & inlets), key=lambda i: -far[i])
    active = set(range(dma.n))
    edges = np.array(dma.edges)

    def cut(zone):
        """Pipes between the zone and the nodes that are still supplied (parallel pipes count)."""
        a, b = np.isin(edges[:, 0], list(zone)), np.isin(edges[:, 1], list(zone))
        rest = np.isin(edges, list(active - zone))
        return int(((a & rest[:, 1]) | (b & rest[:, 0])).sum())

    def ok(zone):
        if max_cut is not None and cut(zone) > max_cut:
            return False
        rest = g.subgraph(active - zone)
        return all(set(c) & inlets for c in nx.connected_components(rest))

    zones = []
    for z in range(K - 1):
        target = len(active) / (K - z)
        zone = set()
        while len(zone) < target:
            # farthest group next to the zone, otherwise the farthest anywhere
            near = {group_of[j] for i in zone for j in g.neighbors(i)}
            cands = [gi for gi in free if gi in near] + [gi for gi in free if gi not in near]
            gi = next((gi for gi in cands if len(zone) + len(groups[gi]) <= 1.3 * target
                       and ok(zone | groups[gi])), None)
            if gi is None:
                break
            zone |= groups[gi]
            free.remove(gi)
        if not zone:
            raise ValueError(f"Zone {z + 1} of {K} cannot be built"
                             + (f" with at most {max_cut} closed pipes" if max_cut else ""))
        zones.append(zone)
        active -= zone
    zones.append(active)
    zone_of = np.empty(dma.n, int)
    for k, zn in enumerate(zones):
        zone_of[list(zn)] = k
    closures = [[name for (a, b), name in zip(dma.edges, dma.edge_links)
                 if min(zone_of[a], zone_of[b]) == k and max(zone_of[a], zone_of[b]) > k]
                for k in range(K - 1)]
    return Zones(K, zone_of.tolist(), closures)

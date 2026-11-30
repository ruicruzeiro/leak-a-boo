"""Loading the network, isolating the DMA and building its graph."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
import wntr

log = logging.getLogger(__name__)


def load_network(path) -> wntr.network.WaterNetworkModel:
    return wntr.network.WaterNetworkModel(str(path))


def _multigraph(wn) -> nx.MultiGraph:
    g = nx.MultiGraph()
    g.add_nodes_from(wn.node_name_list)
    for name, link in wn.links():
        g.add_edge(link.start_node_name, link.end_node_name, key=name)
    return g


def _has_reservoir(nodes, reservoirs) -> bool:
    return any(n in reservoirs for n in nodes)


def find_links_to_remove(wn) -> list[str]:
    """Pumps, links attached to tanks, and valves that are the only way into a part
    of the network without a reservoir (for example the PRV that feeds Area B)."""
    reservoirs = set(wn.reservoir_name_list)
    remove = set(wn.pump_name_list)
    for t in wn.tank_name_list:
        remove.update(wn.get_links_for_node(t))
    g = _multigraph(wn)
    for name in remove:
        link = wn.get_link(name)
        if g.has_edge(link.start_node_name, link.end_node_name, key=name):
            g.remove_edge(link.start_node_name, link.end_node_name, key=name)
    g.remove_nodes_from(wn.tank_name_list)
    changed = True
    while changed:
        changed = False
        for name in wn.valve_name_list:
            if name in remove:
                continue
            link = wn.get_link(name)
            u, v = link.start_node_name, link.end_node_name
            if not g.has_edge(u, v, key=name):
                continue
            g.remove_edge(u, v, key=name)
            comps = [c for c in nx.connected_components(g) if u in c or v in c]
            if any(not _has_reservoir(c, reservoirs) for c in comps) and \
                    any(_has_reservoir(c, reservoirs) for c in comps):
                remove.add(name)
                changed = True
            else:
                g.add_edge(u, v, key=name)
    return sorted(remove)


def extract_dma(wn, remove_links="auto") -> tuple[wntr.network.WaterNetworkModel, list[str]]:
    """Remove the given links and keep only the part connected to the reservoirs.
    The model is modified in place and returned with the list of removed links."""
    if remove_links == "auto":
        remove_links = find_links_to_remove(wn)
    reservoirs = set(wn.reservoir_name_list)
    g = _multigraph(wn)
    for name in remove_links:
        link = wn.get_link(name)
        g.remove_edge(link.start_node_name, link.end_node_name, key=name)
    keep = set()
    for comp in nx.connected_components(g):
        if _has_reservoir(comp, reservoirs):
            keep |= comp
    drop_nodes = [n for n in wn.node_name_list if n not in keep]
    drop_links = sorted(set(remove_links) | {
        name for name, l in wn.links()
        if l.start_node_name not in keep or l.end_node_name not in keep})
    gone = set(drop_nodes) | set(drop_links)
    for cname in list(wn.control_name_list):
        ctrl = wn.get_control(cname)
        if any(getattr(o, "name", None) in gone for o in ctrl.requires()):
            wn.remove_control(cname)
    for name in drop_links:
        wn.remove_link(name, force=True)
    for name in drop_nodes:
        wn.remove_node(name, force=True)
    log.info("DMA extracted: removed %d links and %d nodes", len(drop_links), len(drop_nodes))
    return wn, list(remove_links)


def find_inlets(wn, inlet_links="auto") -> tuple[list[str], set[str]]:
    """Return the inlet links and the set of nodes on the supply side of them
    (reservoirs and any junction between a reservoir and its valve)."""
    reservoirs = set(wn.reservoir_name_list)
    g = _multigraph(wn)
    if inlet_links == "auto":
        g_nv = g.copy()
        for v in wn.valve_name_list:
            l = wn.get_link(v)
            g_nv.remove_edge(l.start_node_name, l.end_node_name, key=v)
        supply = set()
        for comp in nx.connected_components(g_nv):
            if _has_reservoir(comp, reservoirs) and len(comp) < 0.5 * wn.num_nodes:
                supply |= comp
        inlet_links = [v for v in wn.valve_name_list
                       if (wn.get_link(v).start_node_name in supply) !=
                          (wn.get_link(v).end_node_name in supply)]
        if not inlet_links:  # no valves next to the reservoirs
            supply = set(reservoirs)
            inlet_links = sorted({l for r in reservoirs for l in wn.get_links_for_node(r)})
    else:
        g_cut = g.copy()
        for name in inlet_links:
            l = wn.get_link(name)
            g_cut.remove_edge(l.start_node_name, l.end_node_name, key=name)
        supply = set()
        for comp in nx.connected_components(g_cut):
            if _has_reservoir(comp, reservoirs):
                supply |= comp
    return sorted(inlet_links), supply


@dataclass
class DMA:
    """Everything the rest of the code needs to know about the DMA."""
    nodes: list[str]                      # candidate leak junctions, in graph order
    sensors: list[str]                    # sensor junctions inside the DMA
    sensor_idx: np.ndarray                # index of each sensor in ``nodes``
    inlet_links: list[str]
    inlet_link_sign: list[int]            # +1 if flow start->end enters the DMA
    inlet_nodes: list[str]                # DMA junctions downstream of the inlets
    edges: list[tuple[int, int]]          # undirected, node indices
    edge_links: list[str]
    edge_length: np.ndarray               # m
    edge_diameter: np.ndarray             # m
    edge_is_valve: np.ndarray
    elevation: np.ndarray                 # m
    coords: np.ndarray                    # for plotting only
    node_length: np.ndarray = field(default=None)   # half the length of adjacent pipes
    removed_links: list[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.nodes)

    @property
    def m(self) -> int:
        return len(self.sensors)

    def graph(self) -> nx.Graph:
        g = nx.Graph()
        g.add_nodes_from(range(self.n))
        for (i, j), name, length in zip(self.edges, self.edge_links, self.edge_length):
            if g.has_edge(i, j):   # parallel pipes, keep the shorter for distances
                if length < g[i][j]["length"]:
                    g[i][j].update(length=length, link=name)
                continue
            g.add_edge(i, j, length=float(length), link=name)
        return g

    def to_json(self) -> dict:
        d = self.__dict__.copy()
        for k, v in d.items():
            if isinstance(v, np.ndarray):
                d[k] = v.tolist()
        d["edges"] = [list(e) for e in self.edges]
        return d

    @classmethod
    def from_json(cls, d: dict) -> "DMA":
        d = dict(d)
        for k in ("sensor_idx", "edge_length", "edge_diameter", "edge_is_valve",
                  "elevation", "coords", "node_length"):
            d[k] = np.asarray(d[k])
        d["edges"] = [tuple(e) for e in d["edges"]]
        return cls(**d)


def build_dma(wn, sensors, inlet_links="auto", valve_length_m=1.0, removed_links=()) -> DMA:
    inlet_links, supply = find_inlets(wn, inlet_links)
    nodes = [n for n in wn.junction_name_list if n not in supply]
    index = {n: i for i, n in enumerate(nodes)}
    edges, names, lengths, diams, is_valve = [], [], [], [], []
    for name, link in wn.links():
        u, v = link.start_node_name, link.end_node_name
        if u in index and v in index:
            edges.append((index[u], index[v]))
            names.append(name)
            valve = name in wn.valve_name_list
            is_valve.append(valve)
            lengths.append(valve_length_m if valve else link.length)
            diams.append(link.diameter)
    signs, inlet_nodes = [], []
    for name in inlet_links:
        l = wn.get_link(name)
        if l.start_node_name in supply:
            signs.append(1)
            inlet_nodes.append(l.end_node_name)
        else:
            signs.append(-1)
            inlet_nodes.append(l.start_node_name)
    sensors_in = [s for s in sensors if s in index]
    missing = [s for s in sensors if s not in index]
    if missing:
        log.info("%d sensors are outside the DMA and are ignored", len(missing))
    lengths = np.asarray(lengths, float)
    node_length = np.zeros(len(nodes))
    for (i, j), le, valve in zip(edges, lengths, is_valve):
        if not valve:
            node_length[i] += le / 2
            node_length[j] += le / 2
    coords = np.array([wn.get_node(n).coordinates or (0.0, 0.0) for n in nodes], float)
    return DMA(
        nodes=nodes,
        sensors=sensors_in,
        sensor_idx=np.array([index[s] for s in sensors_in], int),
        inlet_links=inlet_links,
        inlet_link_sign=signs,
        inlet_nodes=sorted(set(inlet_nodes)),
        edges=edges,
        edge_links=names,
        edge_length=lengths,
        edge_diameter=np.asarray(diams, float),
        edge_is_valve=np.asarray(is_valve, bool),
        elevation=np.array([wn.get_node(n).elevation for n in nodes], float),
        coords=coords,
        node_length=node_length,
        removed_links=list(removed_links),
    )


def summary(dma: DMA) -> dict:
    pipes = ~dma.edge_is_valve
    return {
        "junctions": dma.n,
        "pipes": int(pipes.sum()),
        "valves_inside": int(dma.edge_is_valve.sum()),
        "total_length_km": float(dma.edge_length[pipes].sum() / 1000),
        "diameter_mm": [float(dma.edge_diameter[pipes].min() * 1000),
                        float(dma.edge_diameter[pipes].max() * 1000)],
        "elevation_m": [float(dma.elevation.min()), float(dma.elevation.max())],
        "sensors": dma.m,
        "inlet_links": dma.inlet_links,
        "removed_links": dma.removed_links,
    }

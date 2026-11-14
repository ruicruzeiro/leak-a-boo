"""Load L-Town and extract Area A as a standalone DMA for step testing."""
import networkx as nx
import numpy as np
import wntr

INP = "data/L-TOWN.inp"
INLET_LINKS = ["PRV-1", "PRV-2"]  # R1 -> n303 -> n300 and R2 -> n336 -> n111


def pressure_sensors(inp=INP):
    """Pressure sensor node IDs, read from the comments in the .inp file."""
    return [l.split()[0] for l in open(inp) if "PRESSURE SENSOR" in l]


def area_a_model(inp=INP):
    """Return a WaterNetworkModel containing only Area A, its two reservoirs and inlet PRVs.

    Area B (fed through PRV-3) and Area C (fed through PUMP_1 and tank T1) are removed,
    so the inlet flow measured at PRV-1 + PRV-2 is the Area A consumption plus leakage.
    """
    wn = wntr.network.WaterNetworkModel(inp)
    G = nx.Graph(wn.to_graph().to_undirected())
    for name in ["PUMP_1", "PRV-1", "PRV-2", "PRV-3"]:
        lk = wn.get_link(name)
        G.remove_edge(lk.start_node_name, lk.end_node_name)
    G.remove_node("T1")
    area_a = max(nx.connected_components(G), key=len)
    keep = area_a | {"R1", "R2", "n303", "n336"}

    # remove links touching removed nodes, then the nodes
    for lname in list(wn.link_name_list):
        lk = wn.get_link(lname)
        if lk.start_node_name not in keep or lk.end_node_name not in keep:
            wn.remove_link(lname, force=True)
    for c in list(wn.control_name_list):
        wn.remove_control(c)
    for nname in list(wn.node_name_list):
        if nname not in keep:
            wn.remove_node(nname, force=True)
    return wn


def area_a_junctions(wn):
    """Junctions of Area A (excluding the two short inlet nodes upstream of the PRVs)."""
    return [j for j in wn.junction_name_list if j not in ("n303", "n336")]


def partition_zones(wn, k=5, seed=0):
    """Split Area A into k contiguous zones with few boundary pipes (Louvain + merging).

    Returns (zones, boundary) where zones is a list of node sets ordered from farthest
    to nearest the inlets, and boundary[i] is the list of pipes closed to isolate zone i
    from the zones still supplied at that step. The last zone contains the inlets and is
    never isolated, so a campaign has k-1 closure steps.
    """
    junctions = area_a_junctions(wn)
    G = nx.Graph()
    for pname in wn.pipe_name_list:
        p = wn.get_link(pname)
        if p.start_node_name in junctions and p.end_node_name in junctions:
            G.add_edge(p.start_node_name, p.end_node_name, name=pname)

    # fine-grained, contiguous groups of nodes
    groups = [set(c) for c in nx.community.louvain_communities(G, resolution=1.0, seed=seed)]
    inlets = {"n300", "n111"}
    dist = nx.multi_source_dijkstra_path_length(G, inlets)
    gdist = [np.mean([dist[n] for n in g]) for g in groups]

    def still_fed(remaining):
        """True if every remaining node is still connected to an inlet."""
        H = G.subgraph(set().union(*remaining))
        return all(any(i in c for i in inlets) for c in nx.connected_components(H))

    # peel groups farthest-first; a group can be peeled only if what remains stays fed.
    # Groups are accumulated into a zone until it reaches the target size.
    target = len(G) / k
    remaining = list(range(len(groups)))
    comms = []
    while len(comms) < k - 1:
        zone = set()
        while len(zone) < target:
            cands = [i for i in remaining
                     if not (groups[i] & inlets)
                     and still_fed([groups[j] for j in remaining if j != i])]
            if not cands:
                break
            # prefer groups adjacent to the current zone, then the farthest from the inlets
            adj = [i for i in cands if any(v in zone for u in groups[i] for v in G[u])]
            pick = max(adj or cands, key=lambda i: gdist[i])
            zone |= groups[pick]
            remaining.remove(pick)
        comms.append(zone)
    comms.append(set().union(*[groups[j] for j in remaining]))  # zone with the inlets

    # boundary of zone i = pipes between zone i and zones not yet isolated (i+1..k-1)
    boundary = []
    for i, c in enumerate(comms):
        rest = set().union(*comms[i + 1:]) if i + 1 < len(comms) else set()
        b = [G[u][v]["name"] for u in c for v in G[u] if v in rest]
        boundary.append(sorted(set(b)))
    return comms, boundary

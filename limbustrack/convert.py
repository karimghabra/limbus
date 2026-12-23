"""From the tracker's network to a VesselGraph, without claiming more than the tracker read.

  directions  the flow readings along an edge are averaged; a curve fitted on synthetic recordings turns how much they
              agree into the probability that the direction is right. From `flow_sure` on the edge is directed.
  nodes       how sure the network was of a meeting place, through a second such curve, is the probability that the
              vessels join there; which type it is follows from the flow in its three arms.
  crossovers  places where one line was followed through another, and pairs of lines in line across a vessel.
"""
import numpy as np

from .confidence import confidence
from .graph import Arm, Crossover, Edge, Node, OpenEnd, VesselGraph, arm_flow, break_cycles, decide_node, type_probabilities
from .settings import NET_UM_PER_PX, Settings
from .trees import load_rules

NEAR_NODE = 8.0           # px: the junction output is looked up this far around a node, as when its curve was fitted


def _why_open(track, which):
    e = track.start if which == 0 else track.end
    if e.get("why") == "cut":
        return "cut"
    return {"edge": "left the view", "open": "not followed", "maxlen": "not followed"}.get(e["kind"], "faded")


def _edge_confidence(pieces, of_track):
    values = [np.asarray(of_track[i])[lo:hi + 1] for i, lo, hi in pieces if i in of_track]
    values = np.concatenate([v for v in values if len(v)] or [np.zeros(0)])
    return float(values.mean()) if len(values) else None


def to_graph(network, tracks, flow, settings=None, fps=None, canvas=None, frame_offset=None, provenance=None):
    """network: assemble.Network; tracks: the tracks it was made from; flow: flow.FlowGrid"""
    settings = settings or Settings()
    s, scale, rules = settings.graph, settings.um_per_px, load_rules()
    sure_of = confidence(tracks)
    um = lambda px: None if scale is None else float(px) * scale

    # ---- edges, named in the order the lines were assembled
    keys, edges = {}, []                                            # key of a place -> [(edge, "a" or "b")]
    for k, e in enumerate(network.edges):
        along, readings, speed = flow.along(e["path"])
        mean, known = float(np.mean(along)), readings > 0
        p = max(0.5, float(rules["flow"](abs(mean)))) if known.any() else 0.5
        diameter = np.concatenate([np.asarray(network.tracks[i].diameter, float)[lo:hi + 1] for i, lo, hi in e["pieces"]] or [np.zeros(1)])
        edge = Edge(f"e{k}", "", "", e["path"], e["radius"], um(np.median(diameter) / NET_UM_PER_PX), None, "undecided",
                    p if mean >= 0 else 1 - p, int(round(float(readings.sum()) / 9)),       # (a reading counts in the 9 cells around it)
                    None, _edge_confidence(e["pieces"], sure_of), e["vessel"])
        edge.length_um = um(edge.length_px())
        if known.any() and fps:
            edge.speed_um_s = um(float(np.median(speed[known])) * fps)
        if p >= s.flow_sure and e["a"] != e["b"]:
            edge.direction = "a_to_b"
        edges.append(edge)
        at_a, at_b = (edge, "a"), (edge, "b")
        if mean < 0 and edge.direction == "a_to_b":                 # stored along the flow
            edge.turn_round()
            at_a, at_b = at_b, at_a
        keys.setdefault(e["a"], []).append(at_a)
        keys.setdefault(e["b"], []).append(at_b)

    # ---- where the ends meet, and where they are open
    meeting, open_ends = [], []
    for key, ends in keys.items():
        x, y = (float(v) for v in network.places[key])
        if len(ends) >= 3:
            meeting.append((f"n{len(meeting)}", x, y, ends))
            for e, end in ends:
                setattr(e, end, meeting[-1][0])
        else:
            for e, end in ends:
                why = _why_open(network.tracks[key[1]], key[2]) if key[0] == "e" and len(ends) == 1 else "not followed"
                open_ends.append(OpenEnd(f"o{len(open_ends)}", x, y, e.id, end, why))
                setattr(e, end, open_ends[-1].id)
    undone = break_cycles(edges)
    P = np.vstack([np.asarray(t.points)[:len(t.junction)] for t in tracks]) if tracks else np.zeros((0, 2))
    junction = np.concatenate([np.asarray(t.junction, float) for t in tracks]) if tracks else np.zeros(0)
    nodes = []
    for id, x, y, ends in meeting:
        near = np.hypot(P[:, 0] - x, P[:, 1] - y) <= NEAR_NODE
        p_junction = float(rules["junction"](junction[near].max() if near.any() else 0.0))
        arms = [Arm(e.id, end, arm_flow(e, end), float(e.p_a_to_b if end == "b" else 1 - e.p_a_to_b)) for e, end in ends]
        nodes.append(decide_node(Node(id, "undecided", x, y, arms, type_probabilities([a.p_in for a in arms], p_junction)), s.node_sure))

    # ---- crossovers: on the edge of each of the two tracks that passes nearest
    of_track = {}
    for e, source in zip(edges, network.edges):
        for i, _, _ in source["pieces"]:
            of_track.setdefault(i, []).append(e)
    crossovers, lost = [], 0
    for x in network.crossings:
        found = []
        for i in (x["a"], x["b"]):
            best = None
            for e in of_track.get(i, ()):
                d = np.hypot(*(e.path - x["at"]).T)
                k = int(d.argmin())
                if best is None or d[k] < best[0]:
                    best = (d[k], e, k)
            found.append(best)
        if None in found or max(f[0] for f in found) > 12.0 or (found[0][1] is found[1][1] and abs(found[0][2] - found[1][2]) < 8):
            lost += 1                                               # one of the two lines did not stay
            continue
        (_, e1, k1), (_, e2, k2) = found
        way = lambda e, k: e.path[min(k + 4, len(e.path) - 1)] - e.path[max(k - 4, 0)]
        u, v = way(e1, k1), way(e2, k2)
        angle = np.degrees(np.arccos(np.clip(abs(u @ v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9), 0, 1)))
        crossovers.append(Crossover(f"x{len(crossovers)}", float(x["at"][0]), float(x["at"][1]), e1.id, float(e1.arc()[k1]), e2.id,
                                    float(e2.arc()[k2]), float(angle), how=x["how"]))
    notes = dict(provenance or {}, directions_undone_by_cycles=len(undone), crossings_without_both_lines=lost)
    return VesselGraph(edges, nodes, crossovers, open_ends, scale, fps, canvas or {}, frame_offset or (0, 0), notes)

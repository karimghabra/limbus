"""A traced network against the known one of a synthetic recording.

`score(graph, truth, image)` compares two VesselGraphs whose first frame is the same, inside the part of the picture
that was averaged and that the truth covers. Lengths are weighted, not counted, so a long vessel weighs more than a short one.

  found        share of the true vessel length that a traced line follows: within 3 px plus a quarter of the vessel's
               diameter, and within 35 degrees of its direction
  real         share of the traced length that follows a true vessel of any width
  in one line  for true vessels of 100 px or more: the share of its length that the longest single traced vessel covers
  flow         of the traced length with a direction, the share in which it is the true one
  places       true bifurcations and merges against traced nodes, and true crossovers against traced ones: pairs within
               10 px, nearest first, one to one
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

WIDTHS_UM = ((10, 20), (20, 40), (40, 80), (80, 1000))
NEAR, WIDTH_SHARE, ANGLE, PLACE = 3.0, 0.25, 35.0, 10.0


def _points(graph, shift, inside):
    """every px of every edge: position, unit direction, diameter px, edge number"""
    P, U, D, K = [], [], [], []
    for k, e in enumerate(graph.edges):
        t = np.gradient(e.path, axis=0)
        P.append(e.path + shift)
        U.append(t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-9))
        D.append(2 * e.radius_px)
        K.append(np.full(len(e.path), k))
    if not P:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0), np.zeros(0, int)
    P, U, D, K = np.vstack(P), np.vstack(U), np.concatenate(D), np.concatenate(K)
    ok = inside(P)
    return P[ok], U[ok], D[ok], K[ok]


def _follows(P, U, Q, V, reach_p=None, reach_q=None):
    """for every point of P the nearest point of Q that runs the same way within reach (given per point of P or of Q), or -1"""
    out = np.full(len(P), -1)
    if not len(P) or not len(Q):
        return out
    tree, most = cKDTree(Q), float(reach_p.max() if reach_p is not None else reach_q.max())
    for i, near in enumerate(tree.query_ball_point(P, most)):
        if not near:
            continue
        near = np.asarray(near)
        d = np.hypot(*(Q[near] - P[i]).T)
        ok = (d <= (reach_p[i] if reach_p is not None else reach_q[near])) & (np.abs(V[near] @ U[i]) >= np.cos(np.radians(ANGLE)))
        if ok.any():
            out[i] = near[ok][d[ok].argmin()]
    return out


def _pairs(A, B, reach=PLACE):
    """[(i, j)] nearest first, each place once"""
    if not len(A) or not len(B):
        return []
    d = np.linalg.norm(np.asarray(A)[:, None] - np.asarray(B)[None], axis=2)
    out, a, b = [], set(), set()
    for i, j in zip(*np.unravel_index(np.argsort(d, axis=None), d.shape)):
        if d[i, j] > reach:
            break
        if i not in a and j not in b:
            out.append((int(i), int(j)))
            a.add(i)
            b.add(j)
    return out


@dataclass
class Score:
    """lengths in px; counts of places. Scores of several recordings add up: sum(scores, Score())"""
    found: dict = field(default_factory=lambda: {w: [0.0, 0.0] for w in WIDTHS_UM})        # width class -> [found, all]
    in_one: dict = field(default_factory=lambda: {w: [0.0, 0.0] for w in WIDTHS_UM})       # ... -> [covered by one line, all]
    real: list = field(default_factory=lambda: [0.0, 0.0])
    flow: list = field(default_factory=lambda: [0.0, 0.0, 0.0])                            # [right, directed, all that could be judged]
    nodes: list = field(default_factory=lambda: [0, 0, 0])                                 # [matched, traced, true]
    types: list = field(default_factory=lambda: [0, 0, 0])                                 # [type and place right, place right, typed]
    crossovers: list = field(default_factory=lambda: [0, 0, 0])                            # [matched, traced, true]
    node_pairs: list = field(default_factory=list, repr=False)                             # of one recording: (traced, true) ids
    missed: np.ndarray = field(default=None, repr=False)                                   # ... true vessel points not followed (traced canvas)
    wrong: np.ndarray = field(default=None, repr=False)                                    # ... traced points that follow no vessel

    def __add__(self, o):
        add = lambda a, b: [x + y for x, y in zip(a, b)]
        s = Score({w: add(self.found[w], o.found[w]) for w in self.found}, {w: add(self.in_one[w], o.in_one[w]) for w in self.in_one})
        for name in ("real", "flow", "nodes", "types", "crossovers"):
            setattr(s, name, add(getattr(self, name), getattr(o, name)))
        return s

    def recall(self, least=20, most=1e9):
        rows = [v for (lo, hi), v in self.found.items() if lo >= least and lo < most]
        return _share(sum(r[0] for r in rows), sum(r[1] for r in rows))

    def table(self):
        """[(what, value 0..1 or None, how much it comes from)]"""
        name = lambda w: f"{w[0]}-{w[1]} um" if w[1] < 1000 else f"over {w[0]} um"
        rows = [(f"found, {name(w)}", _share(*v), f"{v[1]:.0f} px of vessel") for w, v in self.found.items()]
        rows += [(f"in one line, {name(w)}", _share(*v), f"{v[1]:.0f} px of vessel") for w, v in self.in_one.items()]
        rows.append(("real", _share(*self.real), f"{self.real[1]:.0f} px traced"))
        rows.append(("flow direction given", _share(self.flow[1], self.flow[2]), f"{self.flow[2]:.0f} px traced"))
        rows.append(("flow direction right, where given", _share(self.flow[0], self.flow[1]), f"{self.flow[1]:.0f} px"))
        rows.append(("true nodes found", _share(self.nodes[0], self.nodes[2]), f"{self.nodes[2]} true nodes"))
        rows.append(("traced nodes that are real", _share(self.nodes[0], self.nodes[1]), f"{self.nodes[1]} traced nodes"))
        rows.append(("typed nodes with the right type, at a true node", _share(self.types[0], self.types[2]), f"{self.types[2]} typed nodes"))
        rows.append(("true crossovers found", _share(self.crossovers[0], self.crossovers[2]), f"{self.crossovers[2]} true crossovers"))
        rows.append(("traced crossovers that are real", _share(self.crossovers[0], self.crossovers[1]), f"{self.crossovers[1]} traced crossovers"))
        return rows

    def __str__(self):
        return "\n".join(f"{what:50s} {'-' if v is None else format(v, '.3f'):>6s}   ({of})" for what, v, of in self.table())


def _share(part, whole):
    return None if not whole else float(part) / float(whole)


def score(graph, truth, image=None, margin=12):
    """graph: what was traced; truth: the known network on the first frame; image: the MemoryImage it was traced on (only
    what was averaged is scored, less `margin` px along its border)"""
    from scipy import ndimage
    um = truth.um_per_px
    shift = np.subtract(graph.frame_offset, truth.frame_offset)            # truth position -> canvas position
    known = np.zeros((graph.canvas["height"], graph.canvas["width"]), bool)
    x, y = (int(round(v)) for v in shift)
    known[max(y, 0):max(y + truth.canvas["height"], 0), max(x, 0):max(x + truth.canvas["width"], 0)] = True
    if image is not None:
        known &= np.asarray(image.seen, bool)
    seen = ndimage.binary_erosion(known, iterations=margin, border_value=0)

    def inside(P):
        i, j = np.round(np.asarray(P)[:, 1]).astype(int), np.round(np.asarray(P)[:, 0]).astype(int)
        ok = (i >= 0) & (j >= 0) & (i < seen.shape[0]) & (j < seen.shape[1])
        ok[ok] = seen[i[ok], j[ok]]
        return ok

    s = Score()
    P, U, _, K = _points(graph, (0, 0), inside)
    Q, V, D, E = _points(truth, shift, inside)
    reach = NEAR + WIDTH_SHARE * D
    hit = _follows(Q, V, P, U, reach_p=reach)                              # the traced point that follows each true one
    on = _follows(P, U, Q, V, reach_q=reach)                               # ... and the true one each traced point follows
    vessel = np.array([e.vessel if e.vessel is not None else -k - 1 for k, e in enumerate(graph.edges)] or [0])
    truth_vessel = np.array([e.vessel if e.vessel is not None else -k - 1 for k, e in enumerate(truth.edges)] or [0])
    width = np.array([np.median(2 * e.radius_px) * um for e in truth.edges] or [0.0])
    for w in WIDTHS_UM:
        k = (width[E] >= w[0]) & (width[E] < w[1]) if len(E) else np.zeros(0, bool)
        s.found[w] = [float((hit[k] >= 0).sum()), float(k.sum())]
        for v in np.unique(truth_vessel[E[k]]) if k.any() else ():
            mine = k & (truth_vessel[E] == v)
            if mine.sum() >= 100:
                followers = vessel[K[hit[mine & (hit >= 0)]]]
                s.in_one[w][0] += float(np.unique(followers, return_counts=True)[1].max()) if len(followers) else 0.0
                s.in_one[w][1] += float(mine.sum())
    s.real = [float((on >= 0).sum()), float(len(P))]
    s.missed, s.wrong = Q[(hit < 0) & (width[E] >= 10)] if len(E) else Q, P[on < 0]
    judged = on >= 0
    if judged.any():
        directed = np.array([e.direction == "a_to_b" for e in graph.edges])[K[judged]]
        agree = np.sum(U[judged] * V[on[judged]], axis=1) > 0
        s.flow = [float((directed & agree).sum()), float(directed.sum()), float(judged.sum())]

    def places(items, shift=(0, 0)):
        kept = [i for i in items if inside(np.array([[i.x, i.y]]) + shift)[0]]
        return kept, np.array([[i.x, i.y] for i in kept], float).reshape(-1, 2) + shift

    wide = {e.id for e, w in zip(truth.edges, width) if w >= 10}
    mine, A = places(graph.nodes)
    true, B = places([n for n in truth.nodes if all(a.edge in wide for a in n.arms)], shift)
    pairs = _pairs(A, B)
    s.node_pairs = [(mine[i].id, true[j].id) for i, j in pairs]
    s.nodes = [len(pairs), len(mine), len(true)]
    typed = [(i, j) for i, j in pairs if mine[i].kind != "undecided"]
    s.types = [sum(mine[i].kind == true[j].kind for i, j in typed), len(typed), sum(n.kind != "undecided" for n in mine)]
    mine, A = places(graph.crossovers)
    true, B = places([x for x in truth.crossovers if x.edge_1 in wide and x.edge_2 in wide], shift)
    s.crossovers = [len(_pairs(A, B)), len(mine), len(true)]
    return s

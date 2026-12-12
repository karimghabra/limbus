"""The vessel network as an acyclic directed graph in the image plane. docs/graph-schema.md describes every field.

Edges are stretches of vessel and point along the blood flow where its direction is known. Nodes are bifurcations (one
vessel in, two out) and merges (two in, one out). Where two vessels only pass over one another nothing joins them: that
is a crossover, a record on two edges. What cannot be told is stored as undecided, with its probabilities.
"""
import copy
import json
from dataclasses import asdict, dataclass, field, fields

import numpy as np

FORMAT, VERSION = "limbustrack.graph", 1
TYPES = ("bifurcation", "merge")
NODE_KINDS = TYPES + ("undecided",)
NODE_OUTCOMES = TYPES + ("not_a_junction", "crossover", "other")
PATTERN = dict(bifurcation=("in", "out", "out"), merge=("in", "in", "out"))
END_REASONS = ("faded", "left the view", "not followed", "cut")


@dataclass
class Edge:
    id: str
    a: str                              # id of the node or open end it starts at ...
    b: str                              # ... and ends at
    path: np.ndarray                    # (n, 2) canvas px, from a to b, about one point per px
    radius_px: np.ndarray               # (n,)
    diameter_um: float = None           # median width of the blood column
    length_um: float = None
    direction: str = "undecided"        # or "a_to_b"
    p_a_to_b: float = 0.5
    flow_readings: int = 0
    speed_um_s: float = None
    confidence: float = None            # probability that the line is right
    vessel: int = None                  # edges with the same number are one vessel running on

    def __post_init__(self):
        self.path = np.asarray(self.path, float).reshape(-1, 2)
        self.radius_px = np.asarray(self.radius_px, float)

    def arc(self):
        """arc length in px at every point of the path"""
        return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(self.path, axis=0), axis=1))]

    def length_px(self):
        return float(self.arc()[-1])

    def at(self, s):
        """the point at arc length s"""
        arc = self.arc()
        return np.array([np.interp(s, arc, self.path[:, 0]), np.interp(s, arc, self.path[:, 1])])

    def turn_round(self):
        """the same edge with its ends exchanged (whoever names its ends or arc lengths must follow)"""
        self.a, self.b, self.path, self.radius_px = self.b, self.a, self.path[::-1].copy(), self.radius_px[::-1].copy()
        self.p_a_to_b = 1.0 - self.p_a_to_b


@dataclass
class Arm:
    edge: str
    end: str                            # "a" or "b": which end of the edge meets the node
    flow: str = "undecided"             # "in", "out", relative to the node
    p_in: float = 0.5


@dataclass
class Node:
    id: str
    kind: str
    x: float
    y: float
    arms: list
    p: dict                             # outcome -> probability
    confidence: float = None
    why: str = ""

    def __post_init__(self):
        self.arms = [a if isinstance(a, Arm) else Arm(**a) for a in self.arms]
        if self.confidence is None:
            self.confidence = self.p.get(self.kind, max(self.p.values()))


@dataclass
class Crossover:
    id: str
    x: float
    y: float
    edge_1: str
    s_1: float
    edge_2: str
    s_2: float
    angle_deg: float = None
    confidence: float = None
    over: str = None
    how: str = ""


@dataclass
class OpenEnd:
    id: str
    x: float
    y: float
    edge: str
    end: str
    why: str = "faded"


@dataclass
class VesselGraph:
    edges: list = field(default_factory=list)
    nodes: list = field(default_factory=list)
    crossovers: list = field(default_factory=list)
    open_ends: list = field(default_factory=list)
    um_per_px: float = None
    fps: float = None
    canvas: dict = field(default_factory=lambda: dict(width=0, height=0))
    frame_offset: tuple = (0, 0)
    provenance: dict = field(default_factory=dict)

    # ---------------------------------------------------------------- looking things up
    def edge(self, id):
        return next(e for e in self.edges if e.id == id)

    def node(self, id):
        return next(n for n in self.nodes if n.id == id)

    def copy(self):
        return copy.deepcopy(self)

    def count(self):
        kinds = [n.kind for n in self.nodes]
        return dict(edges=len(self.edges), vessels=len({e.vessel for e in self.edges}), bifurcations=kinds.count("bifurcation"),
                    merges=kinds.count("merge"), undecided_nodes=kinds.count("undecided"), crossovers=len(self.crossovers),
                    open_ends=len(self.open_ends), directed_edges=sum(e.direction == "a_to_b" for e in self.edges))

    def length_mm(self):
        return None if self.um_per_px is None else sum(e.length_px() for e in self.edges) * self.um_per_px / 1000.0

    # ---------------------------------------------------------------- the rules
    def check(self):
        """a list of what breaks the rules of the schema, in words; an empty list: a valid graph"""
        out = []
        E, places = {e.id: e for e in self.edges}, {}
        for what, items in (("edge", self.edges), ("node", self.nodes), ("crossover", self.crossovers), ("open end", self.open_ends)):
            ids = [i.id for i in items]
            out += [f"{what} {i} appears more than once" for i in {i for i in ids if ids.count(i) > 1}] if len(set(ids)) < len(ids) else []
        for n in self.nodes:
            for a in n.arms:
                places.setdefault((a.edge, a.end), []).append((n.id, n.x, n.y))
        for o in self.open_ends:
            places.setdefault((o.edge, o.end), []).append((o.id, o.x, o.y))
            if o.why not in END_REASONS:
                out.append(f"open end {o.id}: unknown reason {o.why!r}")
        for (edge, end), where in places.items():                                          # rule 1
            if edge not in E or end not in ("a", "b"):
                out.append(f"{where[0][0]} names end {end} of {edge}, which does not exist")
        for e in self.edges:
            if len(e.path) < 2 or len(e.radius_px) != len(e.path):
                out.append(f"edge {e.id}: its path needs two points or more, and one radius for each")
                continue
            if e.direction not in ("a_to_b", "undecided") or not 0 <= e.p_a_to_b <= 1:
                out.append(f"edge {e.id}: direction {e.direction!r} with probability {e.p_a_to_b}")
            if e.direction == "a_to_b" and e.p_a_to_b < 0.5:
                out.append(f"edge {e.id}: it points against its own probability")
            for end, name, p in (("a", e.a, e.path[0]), ("b", e.b, e.path[-1])):
                where = places.get((e.id, end), [])
                if [w[0] for w in where] != [name]:
                    out.append(f"edge {e.id}: its end {end} is at {name}, but is named by {[w[0] for w in where]}")
                elif np.hypot(where[0][1] - p[0], where[0][2] - p[1]) > 0.01:
                    out.append(f"edge {e.id}: its path does not end at {name}")
        for n in self.nodes:                                                               # rules 2 and 5
            if n.kind not in NODE_KINDS:
                out.append(f"node {n.id}: unknown kind {n.kind!r}")
            if set(n.p) - set(NODE_OUTCOMES) or abs(sum(n.p.values()) - 1) > 1e-6:
                out.append(f"node {n.id}: its probabilities {n.p} do not sum to 1 over the known outcomes")
            for a in n.arms:
                e = E.get(a.edge)
                if e is not None and a.flow != arm_flow(e, a.end):
                    out.append(f"node {n.id}: arm {a.edge} says {a.flow!r}, its edge says {arm_flow(e, a.end)!r}")
            if n.kind in TYPES:
                if tuple(sorted(a.flow for a in n.arms)) != PATTERN[n.kind]:
                    out.append(f"node {n.id}: a {n.kind} with arms {[a.flow for a in n.arms]}")
                if n.p.get(n.kind, 0) < 0.5:
                    out.append(f"node {n.id}: called a {n.kind} at probability {n.p.get(n.kind, 0):.2f}")
        cycle = find_cycle(self.edges)                                                     # rule 3
        if cycle:
            out.append(f"the directed edges {cycle} run in a circle")
        for x in self.crossovers:                                                          # rule 4
            for edge, s in ((x.edge_1, x.s_1), (x.edge_2, x.s_2)):
                if edge not in E:
                    out.append(f"crossover {x.id} names {edge}, which does not exist")
                elif not -0.5 <= s <= E[edge].length_px() + 0.5:
                    out.append(f"crossover {x.id}: {s:.1f} px is beyond the end of {edge}")
        return out

    # ---------------------------------------------------------------- on disk
    def to_dict(self):
        def plain(v, digits=2):
            if isinstance(v, np.ndarray):
                return np.round(v, digits).tolist()
            if isinstance(v, (float, np.floating)):
                return round(float(v), 6)
            if isinstance(v, np.integer):
                return int(v)
            if isinstance(v, dict):
                return {k: plain(w) for k, w in v.items()}
            return [plain(w) for w in v] if isinstance(v, (list, tuple)) else v

        row = lambda item: {f.name: plain(getattr(item, f.name)) for f in fields(item) if f.name != "arms"}
        return dict(format=FORMAT, version=VERSION, um_per_px=self.um_per_px, fps=self.fps, canvas=plain(self.canvas),
                    frame_offset=plain(list(self.frame_offset)), edges=[row(e) for e in self.edges],
                    nodes=[dict(row(n), arms=[plain(asdict(a)) for a in n.arms]) for n in self.nodes],
                    crossovers=[row(x) for x in self.crossovers], open_ends=[row(o) for o in self.open_ends], provenance=plain(self.provenance))

    @classmethod
    def from_dict(cls, d):
        if d.get("format") != FORMAT:
            raise ValueError("this is not a vessel graph (limbustrack/docs/graph-schema.md)")
        if d.get("version") != VERSION:
            raise ValueError(f"a vessel graph of version {d.get('version')}; this program reads version {VERSION}")
        g = cls([Edge(**e) for e in d["edges"]], [Node(**n) for n in d["nodes"]], [Crossover(**x) for x in d["crossovers"]],
                [OpenEnd(**o) for o in d["open_ends"]], d["um_per_px"], d.get("fps"), d["canvas"], tuple(d["frame_offset"]), d.get("provenance", {}))
        for n in g.nodes:                                                                  # (rounding on disk)
            total = sum(n.p.values())
            n.p = {k: v / total for k, v in n.p.items()} if total else n.p
        return g

    def save(self, path):
        text = json.dumps(self.to_dict(), separators=(",", ":"), allow_nan=False)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


# -------------------------------------------------------------------- directions and types
def arm_flow(edge, end):
    """which way the blood runs at this end of an edge, seen from the place it meets: "in", "out" or "undecided\""""
    if edge.direction != "a_to_b":
        return "undecided"
    return "out" if end == "a" else "in"


def find_cycle(edges):
    """ids of directed edges that run in a circle, or []"""
    out, colour = {}, {}
    for e in edges:
        if e.direction == "a_to_b":
            if e.a == e.b:
                return [e.id]
            out.setdefault(e.a, []).append((e.b, e.id))
    for start in out:
        if start in colour:
            continue
        colour[start], trail = 1, [(start, None, iter(out.get(start, ())))]
        while trail:
            at, _, more = trail[-1]
            step = next(more, None)
            if step is None:
                colour[at] = 2
                trail.pop()
            elif colour.get(step[0]) == 1:
                k = next(i for i, t in enumerate(trail) if t[0] == step[0])
                return [t[1] for t in trail[k + 1:]] + [step[1]]
            elif step[0] not in colour:
                colour[step[0]] = 1
                trail.append((step[0], step[1], iter(out.get(step[0], ()))))
    return []


def break_cycles(edges):
    """blood does not run in a circle: while directed edges do, the least certain of them goes back to undecided.
    Returns the ids of the edges changed"""
    by_id, changed = {e.id: e for e in edges}, []
    while True:
        cycle = find_cycle(edges)
        if not cycle:
            return changed
        worst = min((by_id[i] for i in cycle), key=lambda e: e.p_a_to_b)
        worst.direction = "undecided"
        changed.append(worst.id)


def type_probabilities(p_in, p_junction):
    """a place where vessels meet: p_in, for every arm the probability that its blood runs towards the place;
    p_junction, the probability that the vessels really join there. With three arms, blood can only run one in and two
    out, or two in and one out: what is left after `not_a_junction` is shared between the two by the arms' readings"""
    if len(p_in) != 3:
        return dict(bifurcation=0.0, merge=0.0, not_a_junction=1.0 - p_junction, other=p_junction)
    q = np.clip(np.asarray(p_in, float), 0.001, 0.999)
    others = lambda k: [i for i in range(3) if i != k]
    split = sum(q[k] * np.prod([1 - q[i] for i in others(k)]) for k in range(3))
    merge = sum((1 - q[k]) * np.prod([q[i] for i in others(k)]) for k in range(3))
    b = float(split / (split + merge))
    return dict(bifurcation=p_junction * b, merge=p_junction * (1 - b), not_a_junction=1.0 - p_junction)


def decide_node(node, sure=0.5):
    """kind, confidence and `why` from the node's probabilities and its arms' directions"""
    flows = [a.flow for a in node.arms]
    best = max(TYPES, key=lambda k: node.p.get(k, 0.0))
    node.kind, node.why = "undecided", ""
    if len(flows) != 3:
        node.why = f"{len(flows)} vessels meet here"
    elif "undecided" in flows:
        node.why = "the flow direction is not known in every arm"
    elif len(set(flows)) == 1:
        node.why = f"the flow readings run {'towards' if flows[0] == 'in' else 'away from'} it in every arm"
    elif node.p.get(best, 0.0) < sure or tuple(sorted(flows)) != PATTERN[best]:
        node.why = "it is not sure that the vessels join here"
    else:
        node.kind = best
    node.confidence = node.p[node.kind] if node.kind in TYPES else max(node.p.values())
    return node


# -------------------------------------------------------------------- refining
class RefinerNotAvailable(NotImplementedError):
    """no step that refines a whole network is installed"""


@dataclass
class MemoryImage:
    """The averaged picture a network was traced on, on the graph's canvas."""
    darkness: np.ndarray                # optical density against the fitted background
    motion: np.ndarray                  # how much each pixel flickers (red cells passing), in robust standard deviations
    seen: np.ndarray                    # bool: where enough frames were averaged
    um_per_px: float = None


_refiners = {}


def register_refiner(name, function):
    """make function(graph, image) -> VesselGraph available to refine()"""
    _refiners[name] = function


def refine(graph, image, name=None):
    """move a whole network to fit the picture better. No such step comes with the package yet: this is where it goes"""
    if not _refiners:
        raise RefinerNotAvailable("limbustrack does not contain a step that refines a whole network yet. A package that has one "
                                  "makes it available with limbustrack.register_refiner(name, function)")
    if name is None:
        name = next(reversed(_refiners))
    if name not in _refiners:
        raise RefinerNotAvailable(f"no refiner called {name!r}; there is {', '.join(_refiners)}")
    result = _refiners[name](graph.copy(), image)
    broken = result.check()
    if broken:
        raise ValueError(f"the refiner {name!r} returned a graph that breaks the rules: " + "; ".join(broken[:5]))
    return result

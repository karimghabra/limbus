"""A small drawn eye with a known network, its video, and stand-ins for the trained networks that read the answers off
the known network. With them the whole tracker runs in seconds, on a processor, without the weights files."""
import numpy as np
import torch

from limbustrack.graph import Arm, Crossover, Edge, Node, OpenEnd, VesselGraph, arm_flow
from limbustrack.network import BINS, Answer
from limbustrack.runner import Tracker
from limbustrack.settings import NET_UM_PER_PX, REACH, Settings

W, H = 260, 200
# Pruning is off: its rules were fitted on lines traced by the trained networks, and the many short lines that the stand-ins
# give in this small picture look doubtful to them. test_pruning.py tests that stage.
SETTINGS = Settings().change(stabiliser=dict(margin=(24, 24)), prune=dict(on=False))


def _line(*corners):
    P = [np.asarray(corners[0], float)]
    for q in corners[1:]:
        n = int(np.hypot(*(np.asarray(q, float) - P[-1])))
        P += list(P[-1] + (np.asarray(q, float) - P[-1]) * np.linspace(0, 1, n + 1)[1:, None])
    return np.array(P)


def known_network():
    """one vessel splits in two, two others join, and the first passes over a fourth. Blood runs from left to right and
    from top to bottom"""
    split, join = (90, 60), (180, 150)
    paths = dict(in1=(_line((10, 60), split), 4), up=(_line(split, (160, 30), (250, 30)), 3), down=(_line(split, (150, 90), (250, 90)), 3),
                 left=(_line((10, 150), join), 4), top=(_line((200, 10), (200, 70), join), 3), out=(_line(join, (250, 180)), 4))
    edges = [Edge(k, "", "", P, np.full(len(P), float(r)), 2 * r * NET_UM_PER_PX, None, "a_to_b", 1.0, 0, 300.0, 1.0, i) for i, (k, (P, r)) in enumerate(paths.items())]
    E = {e.id: e for e in edges}

    def node(id, kind, at, ends):
        for e, end in ends:
            setattr(E[e], end, id)
        return Node(id, kind, *map(float, at), [Arm(e, end, arm_flow(E[e], end), float(end == "b")) for e, end in ends], {kind: 1.0})

    nodes = [node("n0", "bifurcation", split, [("in1", "b"), ("up", "a"), ("down", "a")]), node("n1", "merge", join, [("left", "b"), ("top", "b"), ("out", "a")])]
    open_ends = []
    for e in edges:
        for end, k in (("a", 0), ("b", -1)):
            if not getattr(e, end):
                open_ends.append(OpenEnd(f"o{len(open_ends)}", *map(float, e.path[k]), e.id, end, "left the view"))
                setattr(e, end, open_ends[-1].id)
    crossovers = []
    for other in ("up", "down"):
        d = np.linalg.norm(E[other].path[:, None] - E["top"].path[None], axis=2)
        i, j = np.unravel_index(d.argmin(), d.shape)
        crossovers.append(Crossover(f"x{len(crossovers)}", *map(float, E["top"].path[j]), other, float(E[other].arc()[i]), "top", float(E["top"].arc()[j]), 90.0, 1.0))
    return VesselGraph(edges, nodes, crossovers, open_ends, NET_UM_PER_PX, 59.0, dict(width=W, height=H), (0, 0), dict(source="phantom"))


def video(truth, count=60, seed=0, moves=2.0, shift=None):
    """(frames, (count, 2) shift of each): the eye wanders at random, or by the (count, 2) `shift` given in pixels"""
    from scipy import ndimage
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:H + 40, 0:W + 40] - 20.0
    od = np.zeros(x.shape)
    for e in truth.edges:
        for (px, py), r in zip(e.path[::2], e.radius_px[::2]):
            i, j = int(round(py)) + 20, int(round(px)) + 20
            s = (slice(max(i - 8, 0), i + 9), slice(max(j - 8, 0), j + 9))
            od[s] = np.maximum(od[s], 0.35 * np.sqrt(np.clip(1 - ((x[s] - px) ** 2 + (y[s] - py) ** 2) / r ** 2, 0, 1)))
    od = ndimage.gaussian_filter(od, 1.0) + 0.02 * ndimage.gaussian_filter(rng.normal(size=od.shape), 3.0) * 6
    if shift is None:
        shift = np.cumsum(rng.normal(0, 0.4, (count, 2)), axis=0)
        shift = np.clip(shift - shift[0], -moves * 4, moves * 4)
    frames = []
    for dx, dy in shift:
        moved = ndimage.shift(od, (dy, dx), order=1, mode="nearest")[20:20 + H, 20:20 + W]
        frames.append(np.clip(1500 * np.exp(-moved) + rng.normal(0, 25, (H, W)), 1, 4095).astype(np.uint16))
    return frames, shift


class Blank(torch.nn.Module):
    """a network that is never asked"""


class Reader:
    """answers questions about places on the canvas from the known network, as a perfectly trained network would"""

    def __init__(self, truth, view, margin):
        self.truth, self.view, self.offset = truth, view, np.array([margin[1], margin[0]], float)
        self.meets = {(e.id, end): getattr(e, end) for e in truth.edges for end in ("a", "b")}
        self.tangent = {e.id: np.gradient(e.path, axis=0) for e in truth.edges}
        self.questions = 0

    def _exits(self, edge, k, at, reach):
        """(point, edge, index) where the vessel under `at`, and those joined to it there, leave the circle"""
        found, todo, seen = [], [(edge, k, 1), (edge, k, -1)], set()
        while todo:
            e, i, way = todo.pop()
            if (e.id, way, i in (0, len(e.path) - 1)) in seen:
                continue
            seen.add((e.id, way, i in (0, len(e.path) - 1)))
            while 0 <= i < len(e.path) and np.hypot(*(e.path[i] - at)) < reach:
                i += way
            if 0 <= i < len(e.path):
                found.append((e.path[i], e, i))
                continue
            place = self.meets[(e.id, "b" if way > 0 else "a")]
            for o in self.truth.edges:
                if o is not e and o.a == place:
                    todo.append((o, 0, 1))
                if o is not e and o.b == place:
                    todo.append((o, len(o.path) - 1, -1))
        return found

    def ask(self, x, y, heading, zoom, with_frames=None):
        self.questions += len(x)
        return [self._one(np.array([a, b], float), float(h), float(z)) for a, b, h, z in zip(x, y, heading, zoom)]

    def collect(self, asked):
        return asked

    def _one(self, at, h, z):
        q = Answer()
        q.prob, q.diameters, q.drawn_exits = np.full(BINS, 0.02, np.float32), np.full(BINS, 20.0), np.zeros(BINS, np.float32)
        q.on = q.junction = q.crossing = q.drawn = 0.02
        q.diameter, q.offset, q.junction_at, q.along, q.speed, q.zoom, q._exits = 20.0, np.zeros(2), np.zeros(2), 0.0, 0.0, z, None
        p, best = at - self.offset, None
        for e in self.truth.edges:
            d = np.hypot(*(e.path - p).T)
            k = int(d.argmin())
            if d[k] <= 4.5:
                t = self.tangent[e.id][k] / np.linalg.norm(self.tangent[e.id][k])
                along = float(t @ [np.cos(h), np.sin(h)])
                if best is None or d[k] - 3 * abs(along) < best[0]:
                    best = (d[k] - 3 * abs(along), e, k, along)
        if best is None:
            return q
        _, e, k, along = best
        q.on, q.diameter, q.offset, q.along, q.speed = 0.98, 2 * e.radius_px[k] * NET_UM_PER_PX, e.path[k] - p, 4.0 * np.sign(along) * abs(along) ** 0.2, 1.5
        for point, o, i in self._exits(e, k, e.path[k], REACH / z):
            v = point - p
            b = (np.arctan2(v[1], v[0]) - h) / (2 * np.pi) * BINS
            away = (np.arange(BINS) - b + BINS / 2) % BINS - BINS / 2
            bump = 0.96 * np.exp(-0.5 * (away / 1.6) ** 2)
            q.diameters = np.where(bump > q.prob, 2 * o.radius_px[i] * NET_UM_PER_PX, q.diameters)
            q.prob = np.maximum(q.prob, bump).astype(np.float32)
            X, Y = (int(round(c)) for c in point + self.offset)
            if self.view.drawn[1][min(max(Y, 0), self.view.H - 1), min(max(X, 0), self.view.W - 1)]:
                q.drawn_exits = np.maximum(q.drawn_exits, (bump > 0.3) * 0.95).astype(np.float32)
        for n in self.truth.nodes:
            d = np.array([n.x, n.y]) - p
            if np.hypot(*d) < 8 and any(a.edge == e.id for a in n.arms):
                q.junction, q.junction_at = 0.95, d
        return q


def tracker(truth, settings=SETTINGS, **more):
    """a Tracker whose networks are the known network"""
    t = Tracker(H, W, 59.0, NET_UM_PER_PX, settings, "cpu", (Blank(), Blank()), **more)
    view, tracer, margin = t.loop.view, t.loop.tracer, settings.stabiliser.margin
    reader = Reader(truth, view, margin)
    view.ask, view.collect, t.reader = reader.ask, reader.collect, reader

    def find_seeds(darkness, motion, seen, box):
        n = 0
        for e in truth.edges:
            for k in range(45, len(e.path) - 10, 60):
                at = e.path[k] + reader.offset
                square = (e.id, k)
                if box[0] <= at[0] <= box[2] and box[1] <= at[1] <= box[3] and square not in tracer.tried and view.inside(at, 4):
                    tracer.tried[square] = True
                    d = e.path[k + 1] - e.path[k]
                    tracer.push_seed(dict(at=at, heading=float(np.arctan2(d[1], d[0])), diameter=2 * e.radius_px[k] * NET_UM_PER_PX, heat=0.9))
                    n += 1
        return n

    tracer.find_seeds = find_seeds
    return t

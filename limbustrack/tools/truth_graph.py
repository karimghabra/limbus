"""The exact network of a synthetic recording as a VesselGraph, so that a traced one can be scored against it.

    python limbustrack/tools/truth_graph.py BURST_truth OUT.json [--frame 0] [--box x0,y0,x1,y1]

BURST_truth is the truth folder the synthetic recordings are written with (truth.pkl, frames.npz). The graph's canvas is
the frame given by --frame (or the box of it). Only vessels the frame can show are in it. truth.pkl is a pickle: open
only files you made yourself.
"""
import argparse
import pathlib
import pickle

import numpy as np

from limbusmap import graphx, resolve
from limbustrack.graph import Arm, Crossover, Edge, Node, OpenEnd, VesselGraph, arm_flow

SHORTEST = 8.0          # px: shorter visible stretches are left out


def truth_graph(folder, frame=0, box=None):
    folder = pathlib.Path(folder)
    with open(folder / "truth.pkl", "rb") as f:
        T = pickle.load(f)
    affine = np.load(folder / "frames.npz")["affine"][frame]
    um = float(T["um"])
    x0, y0, x1, y1 = box or (0, 0, T["W"], T["H"])
    pieces, at = [], {}
    for e in T["edges"]:
        P = np.asarray(e["px"], float) @ affine[:, :2].T + affine[:, 2] - (x0, y0)
        ok = np.asarray(e["visible"], bool) & (P[:, 0] >= 0) & (P[:, 1] >= 0) & (P[:, 0] <= x1 - x0 - 1) & (P[:, 1] <= y1 - y0 - 1)
        change = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
        for lo, hi in change.reshape(-1, 2):
            if hi - lo < 2 or graphx.length(P[lo:hi]) < SHORTEST:
                continue
            path, r = graphx.resample(P[lo:hi], np.asarray(e["d_um"], float)[lo:hi] / (2 * um))
            a, b = ("n", e["u"]) if lo == 0 else ("e", len(pieces), 0), ("n", e["v"]) if hi == len(P) else ("e", len(pieces), 1)
            at.setdefault(a, path[0])
            at.setdefault(b, path[-1])
            pieces.append(dict(a=a, b=b, path=path, r=r, kind="edge", src=len(pieces), vessel=int(e["vessel"]), speed=float(np.mean(e["u_rbc_mm_s"])) * 1000))
    ends = {}
    for i, p in enumerate(pieces):
        for end in ("a", "b"):
            ends.setdefault(p[end], []).append((i, end))
    for key, who in ends.items():                                    # two vessels that flow towards or away from one another: a third, not
        if len(who) == 2 and who[0][1] == who[1][1]:                 # seen in this frame, takes or gives the blood; they are not one vessel
            for i, end in who:
                pieces[i][end] = ("e", i, int(end == "b"))
                at[pieces[i][end]] = at[key]
    R, _ = resolve.assemble(dict(jumps=[], clusters=[], trunk_pairs=[], tcontact={}), pieces, at, [])
    edges, meet = [], {}
    for k, x in enumerate(R["export"]):
        path = np.vstack([R["nodes"][x["u"]], np.asarray(x["xy"], float), R["nodes"][x["vv"]]])
        path, r = graphx.resample(path, np.r_[x["r"][0], x["r"], x["r"][-1]])
        longest = max(x["src"], key=lambda s: len(pieces[s]["path"]))
        Q = pieces[longest]["path"]                                  # every piece runs along the flow
        first, last = (int(np.hypot(*(path - q).T).argmin()) for q in (Q[len(Q) // 4], Q[3 * len(Q) // 4]))
        a, b = R["keys"][x["u"]], R["keys"][x["vv"]]
        if last < first:
            path, r, a, b = path[::-1], r[::-1], b, a
        edge = Edge(f"e{k}", "", "", path, r, 2 * um * float(np.median(r)), None, "a_to_b", 1.0, 0, pieces[longest]["speed"], 1.0, pieces[longest]["vessel"])
        edge.length_um = edge.length_px() * um
        edges.append(edge)
        meet.setdefault(a, []).append((edge, "a"))
        meet.setdefault(b, []).append((edge, "b"))
    nodes, open_ends = [], []
    for key, who in meet.items():
        x, y = (float(v) for v in at[key])
        if len(who) >= 3:
            arms = [Arm(e.id, end, arm_flow(e, end), 1.0 if end == "b" else 0.0) for e, end in who]
            towards = sum(a.flow == "in" for a in arms)              # (an arm the frame does not show is not counted)
            kind = {1: "bifurcation", 2: "merge"}.get(towards) if len(who) == 3 else None
            nodes.append(Node(f"n{len(nodes)}", kind or "undecided", x, y, arms, {kind or "other": 1.0},
                              why="" if kind else f"{len(who)} vessels meet here, {towards} of them flowing in"))
        for e, end in who:
            if len(who) >= 3:
                setattr(e, end, nodes[-1].id)
            else:
                edge_of_view = min(x, y, x1 - x0 - 1 - x, y1 - y0 - 1 - y) < 3
                open_ends.append(OpenEnd(f"o{len(open_ends)}", x, y, e.id, end, "left the view" if edge_of_view else "faded"))
                setattr(e, end, open_ends[-1].id)
    crossovers = []
    for i, e in enumerate(edges):
        for f in edges[i + 1:]:
            if (e.path.min(0) > f.path.max(0)).any() or (f.path.min(0) > e.path.max(0)).any():
                continue
            for q in resolve._seg_intersections(e.path, f.path):
                if any(np.hypot(n.x - q[0], n.y - q[1]) < 6 and {a.edge for a in n.arms} >= {e.id, f.id} for n in nodes):
                    continue                                         # they join here
                (ke, kf) = (int(np.hypot(*(g.path - q).T).argmin()) for g in (e, f))
                way = lambda g, k: g.path[min(k + 4, len(g.path) - 1)] - g.path[max(k - 4, 0)]
                u, v = way(e, ke), way(f, kf)
                angle = float(np.degrees(np.arccos(np.clip(abs(u @ v) / (np.linalg.norm(u) * np.linalg.norm(v)), 0, 1))))
                crossovers.append(Crossover(f"x{len(crossovers)}", float(q[0]), float(q[1]), e.id, float(e.arc()[ke]), f.id, float(f.arc()[kf]), angle, 1.0, None, "truth"))
    return VesselGraph(edges, nodes, crossovers, open_ends, um, float(T["fps"]), dict(width=int(x1 - x0), height=int(y1 - y0)), (0, 0),
                       dict(source=f"truth of a synthetic recording, seed {T['seed']}", frame=frame))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folder")
    ap.add_argument("out")
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--box", type=lambda s: tuple(int(v) for v in s.split(",")))
    a = ap.parse_args()
    g = truth_graph(a.folder, a.frame, a.box)
    print(g.count(), "\n".join(g.check()))
    g.save(a.out)

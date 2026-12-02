"""Jumps: an arm that no arm of its own cluster continues, continued by an arm of another cluster (or by a free end)
across a stretch where its own image evidence is missing: under or over a wide vessel, along a stretch two vessels
share, or over a short gap where the vessel fades.

A candidate is a pair of unpaired arms that face each other (each lies within a cone of the other's line) within reach.
It is scored like a pair inside a cluster (direction, sideways offset, width, contrast, sharpness, flow direction) with
a price per px of gap, and for the part of the bridge that crosses open tissue (outside every vessel's footprint) the
image must show a line of the bridge's direction and width (the lifted evidence): what is not shown is charged.
Candidates are taken best first; an arm jumps at most once.

Ported from the junction/continuity stage prototype (jumps.py), unchanged apart from package imports."""
import numpy as np
from scipy import ndimage as ndi
from . import evid as EV
from . import resolve as RS
from . import graphx as GX


def free_arms(S):
    """Unpaired arms of every cluster, and the arms at free ends inside the field (a cluster of one arm each)."""
    out = []
    for c in S["clusters"]:
        for i in c["free"]: out.append((c, i, c["arms"][i]))
    deg, fd, p = S["deg"], S["fd"], S["p"]; S.setdefault("end_clusters", [])
    if not S["end_clusters"]:
        for a in S["arms"]:
            if deg[a["node"]] != 1: continue
            if GX.sample(fd, S["G"]["nodes"][a["node"]][None])[0] <= 8.0: continue      # the vessel leaves the field
            c = dict(nodes=[a["node"]], internal=[], arms=[a], centre=S["G"]["nodes"][a["node"]], id=len(S["clusters"]) + len(S["end_clusters"]), pairs=[], free=[0], margin=0.0, scores={}, end=True)
            S["end_clusters"].append(c)
    for c in S["end_clusters"]: out.append((c, 0, c["arms"][0]))
    return out


def find(S, fp=None):
    p = S["p"]; FA = free_arms(S); Lf = S.get("lifted")
    if Lf is None: Lf = S["lifted"] = EV.Lifted(S["ev"]["odl"], S["valid"])
    if fp is None: fp = RS.footprint_of(S)
    else: S['fp_jump'] = fp
    cand = []
    for x in range(len(FA)):
        cx, ix, a = FA[x]
        for y in range(x + 1, len(FA)):
            cy, iy, b = FA[y]
            if cx is cy or a["edge"] == b["edge"]: continue
            g = EV.link_geometry(a, b)
            reach = min(p["jump_reach"], p["jump_k"] * max(a["rm"], b["rm"], _trunk_r(cx), _trunk_r(cy)) + 16.0)
            if g["gap"] > reach or g["gap"] < 1.0: continue
            if g["off_a"] > p["jump_cone"] or g["off_b"] > p["jump_cone"] or g["ahead"] <= 0: continue
            z, f = RS.pair_score(a, b, S, remote=True)
            bp = EV.bridge(a["p0"], -a["t0"], b["p0"], b["t0"])
            tg = np.gradient(bp, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-9
            inside = GX.sample(fp.astype(np.float32), bp, order=0) > 0.5
            rz = Lf.ridge_best(bp, tg, 0.5 * (a["rm"] + b["rm"]), slack=1.5)
            open_ = ~inside
            unsupported = float((open_ & (rz < p.get("jump_z", 1.5))).sum())
            z -= p.get("w_open", 0.25) * max(unsupported - p.get("open_free", 3.0), 0.0)
            f.update(open=float(open_.sum()), unsupported=unsupported, ridge=float(np.median(rz[open_])) if open_.any() else np.nan, z=float(z))
            if z > p["jump_min"]: cand.append((z, x, y, bp, f))
    cand.sort(key=lambda t: -t[0]); used = set(); S["jumps"] = []
    for z, x, y, bp, f in cand:
        if x in used or y in used: continue
        used.update((x, y)); (cx, ix, a), (cy, iy, b) = FA[x], FA[y]
        a["jumped"] = b["jumped"] = True
        S["jumps"].append(dict(a=a["id"], b=b["id"], ca=cx["id"], cb=cy["id"], path=bp, ra=a["rm"], rb=b["rm"], z=float(z), f=f, keys=(("a", a["id"]), ("a", b["id"]))))
    return S["jumps"]


def _trunk_r(c):
    """the widest paired vessel of a cluster (what an arm of it may have to jump)"""
    if c.get("pairs"): return max(max(c["arms"][i]["rm"], c["arms"][j]["rm"]) for i, j, _, _ in c["pairs"])
    return max((a["rm"] for a in c["arms"]), default=0.0)

"""Vessels of a network as ordered paths. A vessel is a chain of edges that share a vessel id (resolve.trunks): the
edges are walked end to end through the nodes that join them. Returns list of dict(id, path (n, 2), r (n,), edges
[(edge index, reversed?)], breaks [index where a new edge starts]).

Ported from the junction/continuity stage prototype (vessels.py), unchanged apart from package imports."""
import numpy as np
from . import graphx as GX


def vessel_paths(R):
    nodes = np.asarray(R["nodes"], float)[:, :2]; ex = R["export"]; voe = R.get("vessel_of_edge") or list(range(len(ex)))
    full = []
    for e in ex:
        r = np.atleast_1d(np.asarray(e["r"], float)); xy = np.asarray(e["xy"], float)[:, :2]
        if len(r) != len(xy): r = np.full(len(xy), float(np.median(r)))
        p = np.vstack([nodes[e["u"]], xy, nodes[e["vv"]]]); rr = np.r_[r[0], r, r[-1]]; q, rq = GX.resample(p, rr); full.append((q, rq))
    by = {}
    for k, v in enumerate(voe): by.setdefault(v, []).append(k)
    out = []
    for vid, ks in by.items():
        # walk the chain: start at an edge end whose node touches no other edge of this vessel
        inc = {}
        for k in ks:
            inc.setdefault(ex[k]["u"], []).append(k); inc.setdefault(ex[k]["vv"], []).append(k)
        left = set(ks)
        while left:
            start = None
            for k in sorted(left):
                for nd in (ex[k]["u"], ex[k]["vv"]):
                    if sum(1 for x in inc[nd] if x in left) == 1: start = (k, nd); break
                if start: break
            if start is None: start = (sorted(left)[0], ex[sorted(left)[0]]["u"])
            k, nd = start; path, r, chain, breaks = [], [], [], []
            while True:
                left.discard(k); fwd = ex[k]["u"] == nd; q, rq = full[k]
                if not fwd: q, rq = q[::-1], rq[::-1]
                breaks.append(sum(len(x) for x in path)); path.append(q if not path else q[1:]); r.append(rq if not r else rq[1:]); chain.append((k, not fwd))
                nd = ex[k]["vv"] if fwd else ex[k]["u"]
                nxt = [x for x in inc[nd] if x in left]
                if not nxt: break
                k = nxt[0]
            out.append(dict(id=vid, path=np.vstack(path), r=np.concatenate(r), edges=chain, breaks=breaks))
    return out

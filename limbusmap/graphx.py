"""Working graph of a fitted network, its arms (edge ends at nodes) and what each arm looks like away from the node.

    graph_of(F)                 export format -> nodes (N, 2), edges [dict(u, v, path (n, 2) at 1 px, r (n,))]
    arms_of(G)                  every edge end: dict(node, edge, end, path outward from the node, r)
    arm_features(G, arms, img)  direction, radius, amplitude, width, motion level on a stretch beyond the node's reach

Ported from the junction/continuity stage prototype (graphx.py), unchanged."""
import numpy as np
from scipy import ndimage as ndi


def resample(path, r=None, step=1.0):
    path = np.asarray(path, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    if s[-1] < step:
        q = path[[0, -1]]
        return (q, None if r is None else np.asarray(r, float)[[0, -1]])
    n = max(2, int(round(s[-1] / step)) + 1); t = np.linspace(0, s[-1], n)
    q = np.column_stack([np.interp(t, s, path[:, 0]), np.interp(t, s, path[:, 1])])
    return q, (None if r is None else np.interp(t, s, np.asarray(r, float)))


def graph_of(F):
    nodes = np.asarray(F["nodes"], float)[:, :2].copy(); edges = []
    for k, e in enumerate(F["export"]):
        xy = np.asarray(e["xy"], float)[:, :2]; r = np.atleast_1d(np.asarray(e["r"], float))
        if len(r) != len(xy): r = np.full(len(xy), float(np.median(r)))
        p = np.vstack([nodes[e["u"]], xy, nodes[e["vv"]]]); rr = np.r_[r[0], r, r[-1]]
        q, rq = resample(p, rr)
        edges.append(dict(u=int(e["u"]), v=int(e["vv"]), path=q, r=rq, k=k, v_flow=float(e.get("v", np.nan))))
    return dict(nodes=nodes, edges=edges)


def degrees(G):
    d = np.zeros(len(G["nodes"]), int)
    for e in G["edges"]: d[e["u"]] += 1; d[e["v"]] += 1
    return d


def length(path):
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def arms_of(G):
    """One arm per edge end. path runs outward from the node; 'other' is the node at the far end."""
    arms = []
    for i, e in enumerate(G["edges"]):
        arms.append(dict(node=e["u"], other=e["v"], edge=i, end=0, path=e["path"], r=e["r"]))
        arms.append(dict(node=e["v"], other=e["u"], edge=i, end=1, path=e["path"][::-1], r=e["r"][::-1]))
    for a, arm in enumerate(arms): arm["id"] = a
    return arms


def sample(img, pts, order=1):
    return ndi.map_coordinates(img, [pts[:, 1], pts[:, 0]], order=order, mode="nearest")


def profile(img, pts, tang, half, step=0.5):
    """Cross-sections of img at pts (n, 2) across the unit tangents tang: (n, m) on offsets xs."""
    nrm = np.column_stack([-tang[:, 1], tang[:, 0]]); xs = np.arange(-half, half + 1e-9, step)
    X = pts[:, None, 0] + xs[None] * nrm[:, None, 0]; Y = pts[:, None, 1] + xs[None] * nrm[:, None, 1]
    return ndi.map_coordinates(img, [Y, X], order=1, mode="nearest"), xs


def arm_features(G, arms, odl, vz, fd=None, reach=None, margin=1.5):
    """For every arm: where it is clean (beyond the reach of the other vessels at its node) a stretch of it is
    described: anchor point p0, unit direction t (outward), radius r, peak OD above the tissue level a, full width at
    half maximum w, motion level vz, and the length available. reach[node] overrides the standoff."""
    deg = degrees(G); by_node = {}
    for a in arms: by_node.setdefault(a["node"], []).append(a)
    # a first radius per arm: median of the fitted radius over 4..16 px from the node
    for a in arms:
        n = len(a["path"]); lo, hi = min(4, n - 1), min(max(16, 5), n)
        a["r0"] = float(np.median(a["r"][lo:hi])) if hi > lo else float(a["r"][-1])
    for a in arms:
        n = len(a["path"]); L = n - 1
        # the arm is clean from where its path has left the other vessels of its node: outside every other arm's
        # ribbon (centreline distance above that arm's radius) by a margin. Along the path this can be much farther
        # than the other vessel's radius when the arm leaves it at a shallow angle.
        so = 0.0
        if deg[a["node"]] >= 3:
            K = min(n, int(0.6 * L) + 1); clear = np.full(K, np.inf)
            for b in by_node[a["node"]]:
                if b is a: continue
                M = min(len(b["path"]), 80); D = np.linalg.norm(a["path"][:K, None] - b["path"][None, :M], axis=2)
                clear = np.minimum(clear, (D - np.maximum(b["r"][None, :M], 1.0)).min(1))
            out = np.flatnonzero(clear > margin)
            so = float(out[0]) if len(out) else float(K - 1)
            so = max(so, 2.0)
        if reach is not None and a["node"] in reach: so = max(so, reach[a["node"]])
        so = float(min(so, 0.6 * L)); i0 = int(round(so))
        Lw = int(np.clip(3 * a["r0"] + 10, 12, 30)); i1 = min(n, i0 + Lw + 1)
        if i1 - i0 < 4: i0 = max(0, i1 - 4)
        P = a["path"][i0:i1]; a["i0"], a["i1"] = i0, i1; a["stretch"] = P; a["len"] = float(L); a["short"] = bool(L < so + 8)
        if len(P) >= 3:
            c = P.mean(0); u, s, vt = np.linalg.svd(P - c); t = vt[0]
            if t @ (P[-1] - P[0]) < 0: t = -t
            a["straight"] = float(s[1] / (s[0] + 1e-9)) if len(s) > 1 else 0.0
        else:
            t = P[-1] - P[0]; t = t / (np.linalg.norm(t) + 1e-9); a["straight"] = 0.0
        a["t"] = t; a["p0"] = P[0].copy(); a["pm"] = P.mean(0)
        # tangent at the start of the stretch (first 6 px): where the vessel is heading as it enters the node
        k = min(len(P) - 1, 6); t0 = P[k] - P[0]; a["t0"] = t0 / (np.linalg.norm(t0) + 1e-9)
        a["r"] = a["r"]; a["rm"] = float(np.median(a["r"][i0:i1]))
        tang = np.gradient(P, axis=0); tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-9
        half = float(np.clip(3 * a["rm"] + 5, 8, 40))
        pr, xs = profile(odl, P, tang, half); pm = np.median(pr, 0)
        j0 = len(xs) // 2; w3 = max(1, int(round(min(1.5, a["rm"]) / 0.5)))
        peak = float(pm[j0 - w3:j0 + w3 + 1].max()); base = float(min(np.percentile(pm[:j0], 15), np.percentile(pm[j0:], 15)))
        amp = peak - base; hm = base + 0.5 * amp
        lft = j0
        while lft > 0 and pm[lft] > hm: lft -= 1
        rgt = j0
        while rgt < len(xs) - 1 and pm[rgt] > hm: rgt += 1
        a["a"] = float(sample(odl, P).mean()); a["amp"] = float(amp); a["w"] = float((rgt - lft) * 0.5); a["base"] = base
        a["vz"] = float(np.median(sample(vz, P)))
        a["fd"] = float(sample(fd, P[-1:])[0]) if fd is not None else np.inf
    return arms

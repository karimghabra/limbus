"""Junctions, crossings and continuous vessels from a fitted network.

The fitted network is the medial axis of the vessel footprint, so it is planar: wherever two vessels overlap in the
image it has a node, and every vessel is cut there. This stage reads the planar graph as the projection of vessels
that may pass over one another:

    arms        every edge end at a junction node, described where it is clean (beyond the reach of the other vessels
                at the node): position, direction, width, contrast, edge sharpness (depth), motion level, flow
    clusters    junction nodes joined by edges shorter than the vessels there are wide: one place in the image
    hypotheses  for each cluster every way of pairing its arms into through-going vessels; a pairing is scored by how
                well each pair continues in the lifted space (position, direction, width, contrast, sharpness, motion)
    jumps       an arm (or free end) that no arm of its own cluster continues may be continued by an arm of another
                cluster across a gap: across a wide vessel, or along a stretch that two vessels share
    typing      arms that nothing continues stay attached (a branching) or, where the evidence says so, pass
    rebuild     paired arms become one vessel through the cluster on a smooth bridge; crossings are recorded as points
                where two vessels pass, not as nodes

Most crossings reach this stage as two three-arm nodes a little apart on the wider vessel, which read node by node are
two bifurcations joined by a short segment: that breaks both vessels and their speeds and adds branches that are not
there. offset_crossings reads such a pair as one place, and the limits for taking two pairs at a place are set so that
true closely spaced bifurcations stay junctions (see P and offset_crossings).

Ported from the junction/continuity stage prototype (resolve.py); the crossing limits and the side and flow checks were
added since."""
import numpy as np, itertools
from scipy import ndimage as ndi
from . import graphx as GX
from . import evid as EV

P = dict(
    cl_len=0.0, cl_k=0.0,           # cluster: junction nodes joined by an edge no longer than max(cl_len, cl_k * widest radius at its ends); 0: every node on its own (nodes closer than 1.5 radii were merged by the fit)
    max_arms=8,                     # largest cluster solved exhaustively
    # log-odds that two arms are one vessel: b0 - sum of penalties. The weights are set by WEIGHTS for the coordinates in use.
    b0=2.63, w_bend=0.54, bend0=30.0, w_lat=0.58, w_w=0.99, w_peak=1.01, w_flank=0.71, w_vz=0.6,
    w_flow=0.68, w_flow_ok=0.97, w_xc=0.0,   # motion: flow direction that contradicts / agrees (both confident); cells seen to arrive across the gap (off: no signal on twins)
    pair_min=0.0,                   # a pair is taken only above this
    # crossings: a place of four arms (one node, or two three-arm nodes on one short edge) is read as two vessels passing
    # when the better pairing of its arms is above split_hi and the other pair above split_lo (off_lo for two nodes);
    # limits set on synthetic patients v301-v303 (train_V2), with true bifurcations kept
    split_hi=0.5, split_lo=-2.5,
    offset=True, off_len=20.0, off_k=5.0, off_max=50.0,   # two three-arm nodes joined by an edge no longer than min(max(off_len, off_k * widest radius), off_max) are read as one four-arm place
    off_lo=-1.5,
    off_k2=10.0, off_max2=90.0,     # ... or up to min(max(off_len, off_k2 * widest radius), off_max2) when both pairs are above split_hi (shallow crossings); 0: off
    x_side=True,                    # the weaker pair (the vessel that crosses) must have one arm on each side of the other vessel
    x_lat_gap=0.1,                  # in these two-pair hypotheses a pair's sideways offset is measured against (radius + 2 + x_lat_gap * gap)
    x_flow_veto=True,               # no pair taken on these limits whose two arms both carry cells towards the place, or both away (both confident)
    use=("geom", "width", "depth", "motion"),   # which lifted coordinates the pairing may read
    # jumps between clusters
    jump=True, jump_reach=60.0, jump_k=6.0, jump_cone=35.0, w_gap=0.03, jump_min=0.5,
    jump_z=1.5, w_open=0.25, open_free=3.0,   # open tissue under a jump: the line strength it must show, the price per px that does not, px that are free
    # third arms
    t_pass=False, t_r=0.45, t_turn=20.0,
    um=3.26,
)


# logistic fits of 'same true vessel' against 'unrelated' over all arm pairs inside clusters of the seven twins (calib.py)
WEIGHTS = {
    ("geom",): dict(b0=1.72, w_bend=0.68, w_lat=0.86, w_w=0.0, w_peak=0.0, w_flank=0.0, w_vz=0.0, w_flow=0.0, w_flow_ok=0.0),
    ("geom", "width"): dict(b0=2.18, w_bend=0.65, w_lat=0.71, w_w=1.64, w_peak=0.0, w_flank=0.0, w_vz=0.0, w_flow=0.0, w_flow_ok=0.0),
    ("geom", "width", "depth"): dict(b0=2.92, w_bend=0.58, w_lat=0.59, w_w=0.98, w_peak=1.22, w_flank=1.05, w_vz=0.0, w_flow=0.0, w_flow_ok=0.0),
    ("geom", "width", "depth", "motion"): dict(b0=2.63, w_bend=0.54, w_lat=0.58, w_w=0.99, w_peak=1.01, w_flank=0.71, w_vz=0.6, w_flow=0.68, w_flow_ok=0.97),
}


import os as _os, json as _json
_wf = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "weights.json")
if _os.path.exists(_wf): WEIGHTS = {tuple(k.split("+")): v for k, v in _json.load(open(_wf)).items()}


# ------------------------------------------------------------------ preparation
def prepare(F, od, vz, valid, ev=None, Hv=None, p=None):
    from . import consol
    p_in = p; p = dict(P, **(p or {}))
    use = tuple(k for k in ("geom", "width", "depth", "motion") if k in p["use"] and (k != "motion" or Hv is not None))
    if use in WEIGHTS and not p.get("own_weights"): p.update({k: v for k, v in WEIGHTS[use].items() if k not in (p_in or {})})
    p["use"] = use
    valid = np.asarray(valid, bool)
    if ev is None: ev = consol.evidence(od, vz, valid)
    G = GX.graph_of(F); arms = GX.arms_of(G); fd = consol.field_distance(valid)
    GX.arm_features(G, arms, ev["odl"], np.asarray(vz, np.float32), fd)
    for a in arms:
        a["flank"], a["peak"], a["fwhm"] = EV.flank(ev["odl"], a["stretch"], a["rm"])
        if not np.isfinite(a["flank"]): a["flank"] = 2.0
        if not np.isfinite(a["fwhm"]) or a["fwhm"] <= 0: a["fwhm"] = 2 * a["rm"]
    S = dict(G=G, arms=arms, ev=ev, fd=fd, valid=valid, od=od, vz=vz, deg=GX.degrees(G), p=p, Hv=Hv, F=F)
    S["by_node"] = {}
    for a in arms: S["by_node"].setdefault(a["node"], []).append(a)
    S["motion"] = EV.Motion(Hv) if Hv is not None else None
    if Hv is not None: edge_flow(S)
    return S


def edge_flow(S):
    """Signed speed along every edge (px/frame, along its path) and how sure the direction is."""
    M = S["motion"]
    for e in S["G"]["edges"]:
        if len(e["path"]) < 14: e["flow"] = (np.nan, 0.0, 0.0); continue
        e["flow"] = M.speed(e["path"])
    for a in S["arms"]:
        v, sc, dc = S["G"]["edges"][a["edge"]]["flow"]
        a["v_out"] = (v if a["end"] == 0 else -v) if np.isfinite(v) else np.nan      # along the arm, away from its node
        a["v_conf"] = dc; a["v_score"] = sc


# ------------------------------------------------------------------ clusters
def clusters(S):
    """Junction nodes joined by short edges are one place. Returns list of dict(nodes, internal (edge ids), arms
    (external arm dicts), centre)."""
    G, deg, p = S["G"], S["deg"], S["p"]; N = len(G["nodes"])
    rnode = np.zeros(N)
    for a in S["arms"]: rnode[a["node"]] = max(rnode[a["node"]], a["r0"])
    par = list(range(N))
    def find(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    cand = []
    for i, e in enumerate(G["edges"]):
        if e["u"] == e["v"] or deg[e["u"]] < 3 or deg[e["v"]] < 3: continue
        L = GX.length(e["path"]); lim = max(p["cl_len"], p["cl_k"] * max(rnode[e["u"]], rnode[e["v"]]))
        if L <= lim: cand.append((L, i))
    internal = set()
    for L, i in sorted(cand):
        e = G["edges"][i]; a, b = find(e["u"]), find(e["v"])
        if a == b: internal.add(i); continue
        # size of the merged cluster in external arms
        na = sum(deg[n] for n in range(N) if find(n) == a and deg[n] >= 3); nb = sum(deg[n] for n in range(N) if find(n) == b and deg[n] >= 3)
        ia = sum(1 for k in internal if find(G["edges"][k]["u"]) in (a, b))
        if na + nb - 2 * (ia + 1) > p["max_arms"]: continue
        par[a] = b; internal.add(i)
    groups = {}
    for n in range(N):
        if deg[n] >= 3: groups.setdefault(find(n), []).append(n)
    out = []
    for g in groups.values():
        gs = set(g); inner = [i for i in internal if G["edges"][i]["u"] in gs and G["edges"][i]["v"] in gs]
        # every edge between two nodes of the cluster that is not longer than the limit is inside it; self loops stay arms
        ext = [a for n in g for a in S["by_node"][n] if a["edge"] not in inner]
        out.append(dict(nodes=g, internal=inner, arms=ext, centre=G["nodes"][g].mean(0), id=len(out)))
    return out


# ------------------------------------------------------------------ pair score
def pair_features(a, b, S, remote=False, lat_gap=0.0):
    g = EV.link_geometry(a, b); rbar = 0.5 * (a["rm"] + b["rm"])
    f = dict(g, bend=g["off_a"] + g["off_b"] if g["gap"] > 3 else g["turn"], latn=g["lateral"] / (rbar + 2.0 + lat_gap * g["gap"]),
             dw=abs(np.log(max(a["fwhm"], .5) / max(b["fwhm"], .5))), dpeak=abs(np.log(max(a["peak"], 1e-3) / max(b["peak"], 1e-3))),
             dflank=abs(np.log(max(a["flank"], .25) / max(b["flank"], .25))), dvz=min(abs(a["vz"] - b["vz"]) / 4.0, 3.0), rbar=rbar)
    # flow: one vessel carries its cells in on one arm and out on the other
    f["flow"] = 0.0
    if "v_out" in a and np.isfinite(a.get("v_out", np.nan)) and np.isfinite(b.get("v_out", np.nan)) and a["v_conf"] > 0.05 and b["v_conf"] > 0.05:
        f["flow"] = -1.0 if np.sign(a["v_out"]) == np.sign(b["v_out"]) else 1.0
        f["dspeed"] = abs(np.log((abs(a["v_out"]) + 0.3) / (abs(b["v_out"]) + 0.3)))
    return f


def pair_score(a, b, S, remote=False, xc=None, lat_gap=0.0):
    p = S["p"]; f = pair_features(a, b, S, remote, lat_gap); use = p["use"]
    z = p["b0"]
    if "geom" in use: z -= p["w_bend"] * (max(f["bend"], f["turn"]) / p["bend0"]) ** 2 + p["w_lat"] * min(f["latn"], 4.0)
    if "width" in use: z -= p["w_w"] * f["dw"]
    if "depth" in use: z -= p["w_peak"] * f["dpeak"] + p["w_flank"] * f["dflank"]
    if "motion" in use:
        z -= p["w_vz"] * f["dvz"]
        if f["flow"] < 0: z -= p["w_flow"]
        elif f["flow"] > 0: z += p["w_flow_ok"]
        if xc is not None and p["w_xc"]: z += p["w_xc"] * (xc - 0.15)
    if remote: z -= p["w_gap"] * f["gap"]
    f["z"] = float(z)
    return float(z), f


def cross_gap(a, b, S, n=24):
    """Correlation of the red-cell signal across the gap between two arms, at the best common speed (0 without video)."""
    M = S["motion"]
    if M is None: return None
    Pa = a["path"][a["i0"]:a["i0"] + n][::-1]; Pb = b["path"][b["i0"]:b["i0"] + n]
    if len(Pa) < 8 or len(Pb) < 8: return None
    c, v, _ = M.across(Pa, Pb, float(np.linalg.norm(a["p0"] - b["p0"])))
    return float(c)


# ------------------------------------------------------------------ hypotheses
def matchings(n):
    """Every way of pairing some of n items (each item in at most one pair)."""
    def rec(items):
        if not items: yield []; return
        first, rest = items[0], items[1:]
        yield from rec(rest)                                   # first stays unpaired
        for k, other in enumerate(rest):
            for m in rec(rest[:k] + rest[k + 1:]): yield [(first, other)] + m
    yield from rec(list(range(n)))


def solve_cluster(c, S):
    """The pairing of the cluster's arms with the largest total log-odds. Returns pairs [(i, j, score, features)] in
    indices of c['arms'], the score table, and how far the best hypothesis is ahead of the second."""
    arms = c["arms"]; n = len(arms); p = S["p"]
    sc = {}
    for i in range(n):
        for j in range(i + 1, n):
            if arms[i]["edge"] == arms[j]["edge"]: continue      # the two ends of one loop edge
            xc = cross_gap(arms[i], arms[j], S) if ("motion" in p["use"] and S["motion"] is not None and p["w_xc"]) else None
            z, f = pair_score(arms[i], arms[j], S, xc=xc); f["xc"] = xc; sc[(i, j)] = (z, f)
    best = None; second = -np.inf
    for m in matchings(n):
        if any(pr not in sc or sc[pr][0] <= p["pair_min"] for pr in m): continue
        tot = sum(sc[pr][0] - p["pair_min"] for pr in m)
        if best is None or tot > best[0]: second = best[0] if best else second; best = (tot, m)
        elif tot > second: second = tot
    chosen = list(best[1]) if best else []
    # a node of four arms: when one pair runs straight on, the other two arms are more likely one vessel passing it than
    # two branches at the same place, so the second pair is taken on weaker evidence (split_hi / split_lo). The arms of
    # a thin vessel crossing a wide one meet the wide one's edges well apart, which the lateral term would otherwise
    # price as a step (x_lat_gap); two branches leaving on one side of a vessel are not a vessel crossing it (x_side)
    if n == 4 and len(chosen) < 2:
        cand = None; s4 = {pr: pair_score(arms[pr[0]], arms[pr[1]], S, lat_gap=p["x_lat_gap"]) for pr in sc} if p["x_lat_gap"] else sc
        for (i, j), (k, l) in (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))):
            if (i, j) not in s4 or (k, l) not in s4: continue
            hi, lo = max(s4[(i, j)][0], s4[(k, l)][0]), min(s4[(i, j)][0], s4[(k, l)][0])
            if p["x_side"]:
                (s1, s2), (w1, w2) = ((i, j), (k, l)) if s4[(i, j)][0] >= s4[(k, l)][0] else ((k, l), (i, j))
                run = np.vstack([arms[s1]["path"][:arms[s1]["i1"]][::-1], arms[s2]["path"][1:arms[s2]["i1"]]])
                if side_of(arms[w1]["p0"], run) * side_of(arms[w2]["p0"], run) > 0: continue
            if p["x_flow_veto"] and min(s4[(i, j)][1]["flow"], s4[(k, l)][1]["flow"]) < 0: continue
            if hi >= p["split_hi"] and lo >= p["split_lo"] and (cand is None or hi + lo > cand[0]): cand = (hi + lo, [(i, j), (k, l)])
        if cand:
            chosen = cand[1]; sc = dict(sc); sc.update({pr: s4[pr] for pr in chosen})
    pairs = [(i, j, sc[(i, j)][0], sc[(i, j)][1]) for i, j in chosen]
    return pairs, sc, float((best[0] if best else 0.0) - (second if np.isfinite(second) else 0.0))


# ------------------------------------------------------------------ the whole stage
def resolve(F, od, vz, valid, ev=None, Hv=None, p=None, fp=None, lifted=None):
    """lifted: the evid.Lifted of ev["odl"] and valid when it is at hand already (S["lifted"] of an earlier run on the
    same field)"""
    S = prepare(F, od, vz, valid, ev, Hv, p); p = S["p"]
    if lifted is not None: S["lifted"] = lifted
    C = clusters(S); S["clusters"] = C
    for c in C:
        c["pairs"], c["scores"], c["margin"] = solve_cluster(c, S)
        used = {i for pr in c["pairs"] for i in pr[:2]}
        c["free"] = [i for i in range(len(c["arms"])) if i not in used]
    if p["offset"]: offset_crossings(S)
    S["jumps"] = []; S["end_clusters"] = []
    if p["jump"]:
        from . import jumps
        jumps.find(S, fp)
    type_arms(S)
    return rebuild(S)


def side_of(pt, path, tol=1.5):
    """Which side of the polyline `path` the point lies on: +1 / -1, or 0 when it is within tol px of the line through
    the nearest point (or the path is too short to have a direction)."""
    d = np.linalg.norm(path - pt, axis=1); k = int(d.argmin()); k0, k1 = max(k - 3, 0), min(k + 3, len(path) - 1)
    t = path[k1] - path[k0]; n = float(np.linalg.norm(t))
    if n < 1e-6: return 0.0
    s = float((t[0] * (pt[1] - path[k][1]) - t[1] * (pt[0] - path[k][0])) / n)
    return 0.0 if abs(s) < tol else float(np.sign(s))


def offset_crossings(S):
    """A crossing that the fit left as two three-arm nodes. Where a thin vessel crosses a wide one at an angle, or two
    vessels cross at a shallow angle, the medial axis has two branch points a little apart on the shared stretch, and
    the fit joins them into one node only if they are closer than 1.5 radii. Two three-arm nodes joined by one short
    edge are therefore read together as one place with four arms: the two ways of pairing an arm of one node with an
    arm of the other are scored like the pairs of a four-arm node (split_hi for the better pair, off_lo for the other).
    If one passes, the two nodes and the edge between them become a crossing. The shallower the crossing, the farther
    apart its branch points (a thin vessel at 20-30 degrees over a wide one: 40-75 px), so a longer shared stretch is
    accepted when both pairs are clear (off_k2, off_max2). Two close bifurcations on one vessel also make two three-arm
    nodes on a short edge: their branches leave on one side of it or with flows that contradict, which x_side and
    x_flow_veto refuse."""
    G, deg, p = S["G"], S["deg"], S["p"]; of = {c["nodes"][0]: c for c in S["clusters"] if len(c["nodes"]) == 1}
    rnode = {n: max(a["r0"] for a in c["arms"]) for n, c in of.items()}
    hi_min, lo_min = p["split_hi"], p["off_lo"]
    cand = []
    for i, e in enumerate(G["edges"]):
        A, B = e["u"], e["v"]
        if A == B or deg[A] != 3 or deg[B] != 3 or A not in of or B not in of: continue
        L = GX.length(e["path"]); rr = max(rnode[A], rnode[B])
        far = L > min(max(p["off_len"], p["off_k"] * rr), p["off_max"])
        # a shallower crossing leaves its two branch points farther apart: up to off_max2 when both pairs are clear
        if far and (not p["off_max2"] or L > min(max(p["off_len"], p["off_k2"] * rr), p["off_max2"])): continue
        ea = [a for a in of[A]["arms"] if a["edge"] != i]; eb = [b for b in of[B]["arms"] if b["edge"] != i]
        if len(ea) != 2 or len(eb) != 2: continue
        best = None
        for (x, y), (v, w) in (((0, 0), (1, 1)), ((0, 1), (1, 0))):
            z1, f1 = pair_score(ea[x], eb[y], S, lat_gap=p["x_lat_gap"]); z2, f2 = pair_score(ea[v], eb[w], S, lat_gap=p["x_lat_gap"]); hi, lo = max(z1, z2), min(z1, z2)
            if p["x_side"]:
                # the vessel that crosses (the weaker pair) enters on one side of the shared stretch and leaves on the other
                wa, wb = (ea[v], eb[w]) if z1 >= z2 else (ea[x], eb[y])
                if side_of(wa["p0"], e["path"]) * side_of(wb["p0"], e["path"]) > 0: continue
            if p["x_flow_veto"] and min(f1["flow"], f2["flow"]) < 0: continue
            if hi >= hi_min and lo >= (max(lo_min, hi_min) if far else lo_min) and (best is None or hi + lo > best[0]): best = (hi + lo, [(ea[x], eb[y], z1, f1), (ea[v], eb[w], z2, f2)])
        if best: cand.append((best[0], i, A, B, best[1]))
    used = set(); n_new = 0
    for tot, i, A, B, prs in sorted(cand, key=lambda t: -t[0]):
        if A in used or B in used: continue
        used.update((A, B)); arms = [prs[0][0], prs[0][1], prs[1][0], prs[1][1]]
        c = dict(nodes=[A, B], internal=[i], arms=arms, centre=G["nodes"][[A, B]].mean(0), id=max(x["id"] for x in S["clusters"]) + 1 + n_new,
                 pairs=[(0, 1, prs[0][2], prs[0][3]), (2, 3, prs[1][2], prs[1][3])], free=[], scores={(0, 1): (prs[0][2], prs[0][3]), (2, 3): (prs[1][2], prs[1][3])}, margin=0.0, offset=True)
        S["clusters"] = [x for x in S["clusters"] if x["nodes"][0] not in (A, B) or len(x["nodes"]) > 1] + [c]; n_new += 1
    S["n_offset"] = n_new


def type_arms(S):
    """Arms that nothing continues stay attached to the vessel that passes (a branching). A thin arm that ends on a
    much wider vessel which runs straight on is flagged as a T-contact: the image does not say whether it is a branch
    or passes over or under (its far side is not seen), so it is kept as a junction and marked. With t_pass such arms
    are detached instead (a t-crossing)."""
    p = S["p"]; S["tcontact"] = {}
    for c in S["clusters"]:
        c["passing"] = []
        if not c["pairs"]: continue
        for i in c["free"]:
            a = c["arms"][i]
            if a.get("jumped"): continue
            best = max(c["pairs"], key=lambda pr: pr[2]); t1, t2 = c["arms"][best[0]], c["arms"][best[1]]
            if a["rm"] <= p["t_r"] * max(t1["rm"], t2["rm"]) and best[3]["turn"] <= p["t_turn"]:
                if p["t_pass"]: c["passing"].append(i)
                elif len(c["arms"]) == 3: S["tcontact"][c["nodes"][0]] = a["id"]


# ------------------------------------------------------------------ rebuild
def _seg_intersections(A, B):
    """Intersection points of two polylines (n, 2), (m, 2)."""
    out = []
    a0, a1 = A[:-1], A[1:]; da = a1 - a0
    for k in range(len(B) - 1):
        b0, db = B[k], B[k + 1] - B[k]
        den = da[:, 0] * db[1] - da[:, 1] * db[0]
        with np.errstate(all="ignore"):
            t = ((b0[0] - a0[:, 0]) * db[1] - (b0[1] - a0[:, 1]) * db[0]) / den
            u = ((b0[0] - a0[:, 0]) * da[:, 1] - (b0[1] - a0[:, 1]) * da[:, 0]) / den
        ok = np.isfinite(t) & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
        for i in np.flatnonzero(ok): out.append(a0[i] + t[i] * da[i])
    return out


def footprint_of(S):
    """The vessel footprint as far as this stage needs it: within a radius of any centreline."""
    if "fp_jump" in S: return S["fp_jump"]
    import cv2
    fp = np.zeros(S["valid"].shape, np.uint8)
    for e in S["G"]["edges"]:
        for q, r in zip(e["path"][::2], e["r"][::2]):
            cv2.circle(fp, (int(round(q[0])), int(round(q[1]))), int(np.ceil(r)) + 1, 1, -1)
    S["fp_jump"] = fp.astype(bool); return S["fp_jump"]


def graph_path(S, c, a, b):
    """The fitted network's own path from arm a's anchor to arm b's anchor through the cluster (through its nodes and
    internal edges), and the radius along it."""
    G = S["G"]
    pa = a["path"][:a["i0"] + 1][::-1]; ra = a["r"][:a["i0"] + 1][::-1]; pb = b["path"][:b["i0"] + 1]; rb = b["r"][:b["i0"] + 1]
    mid = []; rmid = []
    if a["node"] != b["node"]:
        import heapq
        adj = {}
        for k in c["internal"]:
            e = G["edges"][k]; L = GX.length(e["path"]); adj.setdefault(e["u"], []).append((e["v"], k, 0, L)); adj.setdefault(e["v"], []).append((e["u"], k, 1, L))
        dist = {a["node"]: 0.0}; prev = {}; pq = [(0.0, a["node"])]
        while pq:
            d, n = heapq.heappop(pq)
            if n == b["node"]: break
            if d > dist.get(n, np.inf): continue
            for m_, k, rev, L in adj.get(n, []):
                if d + L < dist.get(m_, np.inf): dist[m_] = d + L; prev[m_] = (n, k, rev); heapq.heappush(pq, (d + L, m_))
        if b["node"] not in prev: return None, None
        n = b["node"]; segs = []
        while n != a["node"]:
            pn, k, rev = prev[n]; e = G["edges"][k]; segs.append((e["path"][::-1], e["r"][::-1]) if rev else (e["path"], e["r"])); n = pn
        for pth, rr in segs[::-1]: mid.append(pth[1:]); rmid.append(rr[1:])
    path = np.vstack([pa] + mid + [pb[1:]]) if (mid or len(pb) > 1) else pa
    r = np.concatenate([ra] + rmid + [rb[1:]]) if (rmid or len(rb) > 1) else ra
    return path, r


def pair_path(S, c, a, b, crossing=False):
    """Centreline of the vessel that arms a and b make, through the cluster. The medial axis through the cluster is a
    fair path for a vessel that simply runs on; for a vessel crossing another it detours through the other's axis. The
    straight (cubic) chord between the two anchors is taken instead when it is clearly shorter and lies inside the
    footprint."""
    from . import consol
    orig, ro = graph_path(S, c, a, b) if c is not None else (None, None)
    herm = EV.bridge(a["p0"], -a["t0"], b["p0"], b["t0"]); fp = footprint_of(S)
    inside = float((GX.sample(fp.astype(np.float32), herm, order=0) > 0.5).mean())
    Lh = GX.length(herm); gap = float(np.linalg.norm(a["p0"] - b["p0"]))
    if orig is None or len(orig) < 3:
        return herm, np.linspace(a["rm"], b["rm"], len(herm)), "chord"
    Lo = GX.length(orig)
    if inside >= (0.9 if crossing else 0.95) and Lh <= (1.3 if crossing else 1.25) * gap + 2 and (crossing or Lo > 1.12 * Lh + 1.5):
        return herm, np.linspace(a["rm"], b["rm"], len(herm)), "chord"
    q, rq = GX.resample(orig, ro); sm = consol.smooth_path(q, 2.5)
    if len(sm) != len(rq): rq = np.interp(np.linspace(0, 1, len(sm)), np.linspace(0, 1, len(rq)), rq)
    return sm, np.linspace(a["rm"], b["rm"], len(sm)), "axis"


def rebuild(S):
    """Node surgery on the fitted network; nothing else moves.

    - A node all of whose arms pair up (two pairs or more) is split: each pair runs on through it as one vessel, and
      the place is recorded as a crossing. Where the straight chord between the two anchors is clearly the shorter way
      and lies inside the footprint (a thin vessel through a wide one), the pair takes the chord.
    - An arm that jumps is cut at its anchor and joined to its partner's anchor by the jump's bridge.
    - An arm typed as passing is detached from the node and ends there (its far side is not seen).
    - A node that keeps three arms or more stays a junction where it was; a pair at it records that its two edges are
      one vessel (the trunk) and the other arms are its branches."""
    G, arms, p = S["G"], S["arms"], S["p"]
    pieces = []; pos = {}; crossings = []; trunk_pairs = []
    jumped = {}
    for jb in S["jumps"]: jumped[jb["a"]] = jb; jumped[jb["b"]] = jb
    end_key = {}                 # arm id -> (key, cut at anchor?)
    chords = []; dropped = set()
    for c in S["clusters"]:
        A = c["arms"]; passing = set(c.get("passing", []))
        gone = {i for i in range(len(A)) if A[i]["id"] in jumped or i in passing}
        remaining = [i for i in range(len(A)) if i not in gone]
        paired = {i for pr in c["pairs"] for i in pr[:2]}
        split = len(c["pairs"]) >= 2 and all(i in paired for i in remaining)
        n = c["nodes"][0]; multi = len(c["nodes"]) > 1
        if multi and not split: raise RuntimeError("a cluster of several nodes exists only as a crossing")
        for i in gone:
            a = A[i]
            if a["id"] in jumped: end_key[a["id"]] = (("a", a["id"]), True)
            else:
                end_key[a["id"]] = (("t", a["id"]), False); pos[("t", a["id"])] = G["nodes"][a["node"]]
                crossings.append(dict(p=G["nodes"][a["node"]].copy(), kind="t-crossing", z=0.0, jump=False, arms=((a["id"],), None)))
        if split:
            paths = []; dropped.update(c["internal"])
            for k, (i, j, z, f) in enumerate(c["pairs"]):
                a, b = A[i], A[j]; path, rr, how = pair_path(S, c, a, b, crossing=True)
                if how == "chord" or multi:
                    end_key[a["id"]] = (("a", a["id"]), True); end_key[b["id"]] = (("a", b["id"]), True)
                    chords.append(dict(ka=("a", a["id"]), kb=("a", b["id"]), path=path, r=rr, kind="bridge"))
                else:
                    key = ("x", n, k); pos[key] = G["nodes"][n]; end_key[a["id"]] = (key, False); end_key[b["id"]] = (key, False)
                paths.append((path, z, (a["id"], b["id"])))
            for x in range(len(paths)):
                for y in range(x + 1, len(paths)):
                    pts = _seg_intersections(paths[x][0], paths[y][0])
                    pt = np.mean(pts, 0) if pts else np.asarray(c["centre"], float)
                    if np.linalg.norm(pt - c["centre"]) > 15 + 0.5 * (GX.length(G["edges"][c["internal"][0]]["path"]) if multi else 0): pt = np.asarray(c["centre"], float)
                    crossings.append(dict(p=np.asarray(pt, float), kind="crossing", z=float(min(paths[x][1], paths[y][1])), jump=False, arms=(paths[x][2], paths[y][2])))
        else:
            for (i, j, z, f) in c["pairs"]:
                if i in gone or j in gone: continue
                if len(remaining) > 2: trunk_pairs.append((A[i]["edge"], A[j]["edge"], ("n", A[i]["node"]), z))
    for e_i, e in enumerate(G["edges"]):
        if e_i in dropped: continue
        a0, a1 = arms[2 * e_i], arms[2 * e_i + 1]                   # the arm at u, the arm at v
        ka, cut_a = end_key.get(a0["id"], (("n", e["u"]), False)); kb, cut_b = end_key.get(a1["id"], (("n", e["v"]), False))
        lo = a0["i0"] if cut_a else 0; hi = len(e["path"]) - 1 - (a1["i0"] if cut_b else 0)
        if hi < lo: lo = hi = (lo + hi) // 2
        if cut_a: pos[ka] = e["path"][lo]
        if cut_b: pos[kb] = e["path"][hi]
        if hi > lo: pieces.append(dict(a=ka, b=kb, path=e["path"][lo:hi + 1], r=e["r"][lo:hi + 1], kind="edge", src=e_i))
        else: pieces.append(dict(a=ka, b=kb, path=np.vstack([e["path"][lo], e["path"][hi]]), r=e["r"][[lo, hi]], kind="edge", src=e_i))
    for n in range(len(G["nodes"])): pos.setdefault(("n", n), G["nodes"][n])
    for b in chords: pieces.append(dict(a=b["ka"], b=b["kb"], path=b["path"], r=b["r"], kind="bridge", src=None))
    seen = set()
    for jb in S["jumps"]:
        if id(jb) in seen: continue
        seen.add(id(jb)); path = jb["path"]
        # the vessels a jump passes: every other edge it intersects is a crossing; the trunk edges at its two ends count once
        hits = []
        for q in pieces:
            if q["kind"] != "edge" or len(q["path"]) < 2: continue
            if q["src"] in (arms[jb["a"]]["edge"], arms[jb["b"]]["edge"]): continue
            if np.linalg.norm(q["path"][::3][:, None] - path[None, ::2], axis=2).min() > 5: continue
            hits += _seg_intersections(path, q["path"])
        kept = []
        for pt in hits:
            if all(np.linalg.norm(pt - h) > 8 for h in kept): kept.append(pt)
        for pt in kept: crossings.append(dict(p=np.asarray(pt, float), kind="crossing", z=float(jb["z"]), jump=True, arms=((jb["a"], jb["b"]), None)))
        if not kept and jb["f"].get("open", 0) < 0.5 * len(path):
            crossings.append(dict(p=path[len(path) // 2], kind="contact", z=float(jb["z"]), jump=True, arms=((jb["a"], jb["b"]), None)))
        pieces.append(dict(a=("a", jb["a"]), b=("a", jb["b"]), path=path, r=np.linspace(jb["ra"], jb["rb"], len(path)), kind="jump", src=None))
    for q in pieces:
        pos.setdefault(q["a"], q["path"][0]); pos.setdefault(q["b"], q["path"][-1])
    S["pieces"] = pieces; S["pos"] = pos; S["trunk_pairs"] = trunk_pairs
    return assemble(S, pieces, pos, crossings)


def assemble(S, pieces, pos, crossings):
    """Pieces joined at keys of degree 2 into edges; export in the previous format with vessel ids."""
    deg = {}
    for q in pieces: deg[q["a"]] = deg.get(q["a"], 0) + 1; deg[q["b"]] = deg.get(q["b"], 0) + 1
    inc = {}
    for i, q in enumerate(pieces): inc.setdefault(q["a"], []).append(i); inc.setdefault(q["b"], []).append(i)
    used = set(); edges = []
    def walk(i, key):
        """continue from piece i through `key` while the key has degree 2; returns list of (piece, forward)"""
        chain = []
        while deg[key] == 2:
            nxt = [k for k in inc[key] if k != i]
            if not nxt or nxt[0] in used: break
            i = nxt[0]; used.add(i); q = pieces[i]; fwd = q["a"] == key; chain.append((i, fwd)); key = q["b"] if fwd else q["a"]
            if (q["a"] == q["b"]): break
        return chain, key
    for i, q in enumerate(pieces):
        if i in used: continue
        used.add(i)
        back, ka = walk(i, q["a"]); fwd, kb = walk(i, q["b"])
        chain = [(k, not f) for k, f in back[::-1]] + [(i, True)] + fwd
        path, r, kinds, src = [], [], [], []
        for k, f in chain:
            qq = pieces[k]; sl = slice(None) if f else slice(None, None, -1)
            pp, rr = qq["path"][sl], qq["r"][sl]
            if path: pp, rr = pp[1:], rr[1:]
            path.append(pp); r.append(rr); kinds.append(qq["kind"]); src.append(qq["src"])
        path = np.vstack(path); r = np.concatenate(r)
        path, r = GX.resample(path, r)
        edges.append(dict(a=ka, b=kb, path=path, r=r, kinds=kinds, src=[s for s in src if s is not None]))
    keys = sorted({e["a"] for e in edges} | {e["b"] for e in edges}, key=str); ix = {k: i for i, k in enumerate(keys)}
    nodes = np.array([pos[k] for k in keys], float).reshape(-1, 2)
    ndeg = np.zeros(len(keys), int)
    for e in edges: ndeg[ix[e["a"]]] += 1; ndeg[ix[e["b"]]] += 1
    ex = []
    for e in edges:
        xy = e["path"]; inner = xy[1:-1] if len(xy) > 2 else (0.5 * (xy[0] + xy[-1]))[None]
        rin = e["r"][1:-1] if len(xy) > 2 else np.array([e["r"].mean()])
        ex.append(dict(xy=inner.astype(np.float32), r=rin.astype(np.float32), u=ix[e["a"]], vv=ix[e["b"]], v=float("nan"), z=np.zeros(len(inner), np.float32),
                       kappa=np.zeros(len(inner), np.float32), c=0.0, layer=0.0, sigma=0.0, src=e["src"], kinds=e["kinds"]))
    R = dict(export=ex, nodes=nodes, keys=keys, crossings=crossings, node_degree=ndeg,
             junctions=[dict(p=nodes[i], key=keys[i], degree=int(ndeg[i]), kind="t-contact" if (keys[i][0] == "n" and keys[i][1] in S.get("tcontact", {})) else "junction") for i in range(len(keys)) if ndeg[i] >= 3])
    R["vessel_of_edge"] = trunks(R, S)
    R["jumps"] = [dict(path=j["path"], z=j["z"], f=j["f"]) for j in S["jumps"]]
    R["log"] = dict(clusters=len(S["clusters"]), resolved=sum(1 for c in S["clusters"] if c["pairs"]), pairs=sum(len(c["pairs"]) for c in S["clusters"]),
                    jumps=len(S["jumps"]), offset_crossings=S.get("n_offset", 0), crossings=sum(x["kind"] == "crossing" for x in crossings), contacts=sum(x["kind"] == "contact" for x in crossings),
                    t_crossings=sum(x["kind"] == "t-crossing" for x in crossings), junctions=len(R["junctions"]), t_contacts=sum(j["kind"] == "t-contact" for j in R["junctions"]), edges=len(ex), vessels=len(set(R["vessel_of_edge"])))
    return R, S


def trunks(R, S):
    """Vessel ids over the rebuilt edges. At a junction that was kept, a pair of its arms is one vessel running on (the
    trunk) and the other arms are branches: the two rebuilt edges that hold the pair's original edges share an id."""
    n = len(R["export"]); par = list(range(n))
    def find(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    of = {}
    for k, e in enumerate(R["export"]):
        for s_ in e["src"]: of[s_] = k
    for ea, eb, key, z in S.get("trunk_pairs", []):
        if ea in of and eb in of: par[find(of[ea])] = find(of[eb])
    ids = {}; return [ids.setdefault(find(i), len(ids)) for i in range(n)]

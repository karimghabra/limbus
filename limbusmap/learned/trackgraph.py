"""From the learned tracker's tracks to a network in the continuity stage's format (resolve.assemble).

    build(TR, ...)      tracks -> pieces between nodes -> resolve.assemble -> R (export, nodes, junctions, crossings,
                        vessel_of_edge). Before that:
                          - a free end inside another vessel's ribbon becomes a junction on it
                          - two tracks that end on one vessel at one place from opposite sides, in line with each
                            other, are one vessel crossing it (optional)
                          - at every junction the two arms that run on most straight at like width are one vessel

Ported from the vessel tracker prototype (vtgraph.py): build() unchanged apart from package imports; its optional
doubled-strand removal (off by default there) and the scorer's state are left out.
"""
import numpy as np
from .. import graphx as GX, resolve as RS

G0 = dict(contact=True, contact_reach=2.0, pair_cross=True, pair_cross_angle=35.0, pair_cross_gap=4.0, pair_cross_lat=0.2, trunk_turn=50.0, d_cut=0.0, min_dangle=10.0,
          min_own=12.0, min_link=12.0, straight_in=True, jn_snap=True, jn_vote=0.5)      # px of a track's own length outside the vessels it hangs on: a branch or an arrival; a link between two vessels


def _dir(P, r0=0.0, n=12.0):
    """unit direction of a path leaving its first point, measured between r0 + 2 and r0 + 2 + n px of arc"""
    P = np.asarray(P, float)
    if len(P) < 2: return np.array([1.0, 0.0]), 0
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    a = int(np.searchsorted(s, min(r0 + 2.0, 0.5 * s[-1]))); b = int(np.searchsorted(s, min(r0 + 2.0 + n, s[-1])))
    a = min(a, len(P) - 2); b = max(min(b, len(P) - 1), a + 1); v = P[b] - P[a]
    return v / (np.linalg.norm(v) + 1e-9), a


def build(TR, g=None):
    g = dict(G0, **(g or {})); tracks = TR.tracks
    alive = lambda t: not t.get("dead")
    T = {t["id"]: dict(t, pts=[np.asarray(q, float) for q in t["pts"]], r=list(t["r"]), d=list(t["d"])) for t in tracks if alive(t) and len(t["pts"]) >= 2}
    # thin cut: whole vessels (a seed's two tracks, or a branch) whose median predicted lumen is below the cutoff
    if g["d_cut"] > 0:
        for tid in list(T):
            t = T[tid]; tw = t["start"].get("track") if t["start"]["kind"] == "twin" else None
            dd = list(t["d"]) + (list(T[tw]["d"]) if tw in T else [])
            if np.median(dd) < g["d_cut"]: t["cut"] = True
        for tid in [k for k, t in T.items() if t.get("cut")]: del T[tid]
    def end_ok(t, key):
        e = t[key]; return e is not None and (e.get("track") is None or e["track"] in T)
    for t in T.values():                                           # what an end pointed at is gone: it is free
        if t["end"] is None or not end_ok(t, "end"): t["end"] = dict(kind="free")
        if t["start"]["kind"] in ("branch", "twin", "joined") and not end_ok(t, "start"): t["start"] = dict(kind="open")
    # one vessel traced twice side by side: where a track runs along a stronger one closer than the sum of their radii,
    # nearly parallel, for 20 px or more, with no bright gap in the mean image between the two (the consolidation
    # lane's own rule for a doubled strand), that stretch of the weaker track goes; what is left of it before the
    # stretch ends on the stronger track and what is left after it starts there
    # a free end inside another vessel's ribbon is a junction on it
    if g["contact"]:
        for t in T.values():
            if t["end"]["kind"] != "free": continue
            e = t["pts"][-1]; h = t["head"][min(len(t["head"]) - 1, len(t["pts"]) - 1)]; u = np.array([np.cos(h), np.sin(h)]); best = None
            for d, oid, i in TR.hash.near(e, 16.0):
                o = T.get(oid)
                if o is None or oid == t["id"] or i >= len(o["pts"]): continue
                ex = t["excl"].get(oid)
                if ex is not None and ex[0] <= i <= ex[1]: continue
                if t["start"]["kind"] == "twin" and t["start"]["track"] == oid and i <= 6: continue
                ro = o["r"][min(i, len(o["r"]) - 1)]
                if d > ro + g["contact_reach"]: continue
                v = o["pts"][i] - e; perp = abs(v[0] * u[1] - v[1] * u[0]); ahead = v @ u
                sc = perp + (0 if ahead > -1 else 5)
                if best is None or sc < best[0]: best = (sc, oid, i)
            if best is not None:
                t["pts"].append(T[best[1]]["pts"][best[2]].copy()); t["r"].append(t["r"][-1]); t["d"].append(t["d"][-1]); t["end"] = dict(kind="junction", track=best[1], index=best[2], how="contact")
    # vessels as tracked: a seed's two tracks and tracks joined end to end are one unit. A unit that hangs on other
    # vessels (as a branch, or by ending on them) with too little of its own length outside their ribbons is one of
    # them traced twice, a stub, or a scrap between two vessels: it goes
    from scipy.spatial import cKDTree
    def outside(t, oid):
        """arc length of t beyond the ribbon of track oid (+1 px), and its largest distance from that centreline"""
        o = T.get(oid)
        if o is None or len(t["pts"]) < 2: return 0.0, 0.0
        P = np.asarray(t["pts"]); O = np.asarray(o["pts"]); ro = np.asarray((list(o["r"]) + [o["r"][-1]] * len(O))[:len(O)])
        d, i = cKDTree(O).query(P); out = d > ro[i] + 1.0; seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        return float(seg[out[1:] & out[:-1]].sum()), float(d.max())
    changed = True
    while changed:
        changed = False; par = {tid: tid for tid in T}
        def find(i):
            while par[i] != i: par[i] = par[par[i]]; i = par[i]
            return i
        for t in T.values():
            for a_ in (t["start"], t["end"]):
                if a_["kind"] in ("twin", "join", "joined") and a_.get("track") in T: par[find(t["id"])] = find(a_["track"])
        units = {}
        for tid in T: units.setdefault(find(tid), []).append(tid)
        parent_of = {}                                           # unit -> units hanging on it
        for t in T.values():
            for a_ in (t["start"], t["end"]):
                if a_["kind"] in ("branch", "junction") and a_["track"] in T: parent_of.setdefault(find(a_["track"]), set()).add(find(t["id"]))
        for u, members in units.items():
            if parent_of.get(u, set()) - {u}: continue                                         # something hangs on it
            hang = [(T[m], a_) for m in members for a_ in (T[m]["start"], T[m]["end"]) if a_["kind"] in ("branch", "junction") and a_["track"] in T and find(a_["track"]) != u]
            if not hang: continue
            targets = {a_["track"] for _, a_ in hang}; own = 0.0; far = 0.0
            for m in members:
                P = np.asarray(T[m]["pts"]); seg = np.linalg.norm(np.diff(P, axis=0), axis=1); out = np.ones(len(P), bool); dmax = 0.0
                for oid in targets:
                    o = T[oid]; O = np.asarray(o["pts"]); ro = np.asarray((list(o["r"]) + [o["r"][-1]] * len(O))[:len(O)]); d, i = cKDTree(O).query(P); out &= d > ro[i] + 1.0; dmax = max(dmax, float((d - ro[i]).max()))
                own += float(seg[out[1:] & out[:-1]].sum()); far = max(far, dmax)
            free_ends = sum(a_["kind"] in ("free", "edge", "maxlen", "open") for m in members for a_ in (T[m]["start"], T[m]["end"]))
            if len(hang) >= 2 and not free_ends:
                ok = own >= g["min_link"] and (len({find(x) for x in targets}) > 1 or far >= 4.0)       # a link between two vessels; back onto the same vessel: a loop that leaves it
            else: ok = own >= g["min_own"]
            if ok: continue
            for m in members: del T[m]
            changed = True
        for t in T.values():
            if not end_ok(t, "end"): t["end"] = dict(kind="free")
            if t["start"]["kind"] in ("branch", "twin", "joined") and not end_ok(t, "start"): t["start"] = dict(kind="open")
    # a track that ends on a vessel has usually turned into it over its last steps: the junction is where its own
    # direction before it entered the ribbon meets the centreline
    if g["straight_in"]:
        from scipy.spatial import cKDTree
        for t in T.values():
            e_ = t["end"]
            if e_["kind"] != "junction" or e_["track"] not in T or e_["track"] == t["id"]: continue
            o = T[e_["track"]]; O = np.asarray(o["pts"]); ro_all = np.asarray((list(o["r"]) + [o["r"][-1]] * len(O))[:len(O)]); P = np.asarray(t["pts"])
            d, i = cKDTree(O).query(P); out = np.flatnonzero(d > ro_all[i] + 1.0)
            if not len(out) or out[-1] >= len(P) - 1: continue
            e = int(out[-1])
            if np.linalg.norm(np.diff(P[e:], axis=0), axis=1).sum() > 2.0 * float(ro_all[min(int(e_["index"]), len(O) - 1)]) + 8.0: continue      # it ran inside the ribbon for long: left as tracked
            e = int(out[-1]); s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:e + 1], axis=0), axis=1))]; a = int(np.searchsorted(s_, max(s_[-1] - 8.0, 0.0))); a = min(a, e - 1)
            if a < 0: continue
            u = P[e] - P[a]; nu = np.linalg.norm(u)
            if nu < 1e-6: continue
            u = u / nu; j = int(e_["index"]); ro = float(ro_all[min(j, len(O) - 1)]); best = None
            for k in range(max(j - 20, 0), min(j + 21, len(O))):
                v = O[k] - P[e]; fwd = float(v @ u); perp = abs(float(v[0] * u[1] - v[1] * u[0]))
                if 0 < fwd <= 2 * ro + 8 and perp <= 2.0 and (best is None or perp < best[0]): best = (perp, k)
            if best is None: continue
            k = best[1]; n_keep = e + 1
            t["pts"] = [np.asarray(q, float) for q in P[:n_keep]] + [O[k].copy()]
            for key in ("r", "d"): t[key] = (list(t[key]) + [t[key][-1]] * (n_keep + 1))[:n_keep] + [t[key][min(n_keep - 1, len(t[key]) - 1)]]
            t["end"] = dict(e_, index=k, straightened=True)
    # where the network itself puts the junction: the positions predicted by the junction head at the steps of both
    # tracks near the place, when it was sure; the attachment moves to the nearest point of the vessel
    def votes(t, lo, hi, near, reach=14.0):
        out = []
        for i in range(max(lo, 0), min(hi, len(t["pts"]), len(t.get("jn", [])))):
            if t["jn"][i] >= g["jn_vote"] and np.hypot(*(np.asarray(t["jp"][i]) - near)) <= reach: out.append((np.asarray(t["jp"][i], float), float(t["jn"][i])))
        return out
    def evidence_at(t, which, o, j):
        """junction head near an attachment: (votes, largest probability seen by either track near the place)"""
        n = len(t["pts"]); here = np.asarray(o["pts"][min(j, len(o["pts"]) - 1)], float)
        vt_ = votes(t, 0, 10, here) if which == "start" else votes(t, n - 10, n, here); vo = votes(o, j - 8, j + 9, here)
        jt = [t["jn"][i] for i in (range(0, min(8, len(t["jn"]))) if which == "start" else range(max(len(t["jn"]) - 8, 0), len(t["jn"])))]
        jo = [o["jn"][i] for i in range(max(j - 6, 0), min(j + 7, len(o.get("jn", []))))]
        return vt_ + vo, float(max(jt + [0.0])), float(max(jo + [0.0]))
    for t in T.values():
        for which in ("start", "end"):
            a = t[which] if which == "end" else t["start"]
            if a["kind"] not in ("junction", "branch") or a["track"] not in T or a["track"] == t["id"]: continue
            o = T[a["track"]]; j = int(a["index"]); V, pj_t, pj_o = evidence_at(t, which, o, j); a["jn_child"] = pj_t; a["jn_parent"] = pj_o; a["jn_votes"] = len(V)
            if not g["jn_snap"]: continue
            # votes of the junction head along the vessel (within 25 px of arc) and at the child's end, kept when they lie
            # on the child's own line into the vessel
            O = np.asarray(o["pts"]); so = np.r_[0, np.cumsum(np.linalg.norm(np.diff(O, axis=0), axis=1))]; j = min(j, len(O) - 1)
            lo = int(np.searchsorted(so, so[j] - 25.0)); hi = int(np.searchsorted(so, so[j] + 25.0)); ro = float(o["r"][min(j, len(o["r"]) - 1)])
            Pc = np.asarray(t["pts"]) if which == "start" else np.asarray(t["pts"])[::-1]; dch, k0 = _dir(Pc, ro); q0 = Pc[k0]; n = len(t["pts"])
            cand = [np.asarray(o["jp"][i], float) for i in range(lo, min(hi, len(o.get("jn", [])))) if o["jn"][i] >= g["jn_vote"]]
            cand += [np.asarray(t["jp"][i], float) for i in (range(0, min(10, len(t["jn"]))) if which == "start" else range(max(len(t["jn"]) - 10, 0), len(t["jn"]))) if t["jn"][i] >= g["jn_vote"]]
            keep = []
            for c in cand:
                v = c - q0; along = float(v @ dch); perp = abs(float(v[0] * dch[1] - v[1] * dch[0]))
                if along < 3.0 and perp <= 4.0 + 0.15 * abs(along): keep.append(c)
            if len(keep) < 2: continue
            c = np.median(np.array(keep), axis=0); k = lo + int(np.linalg.norm(O[lo:hi + 1] - c, axis=1).argmin())
            if np.linalg.norm(O[k] - c) > 6.0: continue
            a["index"] = k; a["snapped"] = True
            if which == "end": t["pts"][-1] = O[k].copy()
            else: t["pts"][0] = O[k].copy()
    # attachments: (track o, index) <- (child, which end)
    att = {}
    for t in T.values():
        if t["start"]["kind"] == "branch": att.setdefault(t["start"]["track"], []).append(dict(i=int(t["start"]["index"]), child=t["id"], end="start"))
        if t["end"]["kind"] == "junction": att.setdefault(t["end"]["track"], []).append(dict(i=int(t["end"]["index"]), child=t["id"], end="end"))
    def child_path(a):
        c = T[a["child"]]; P = np.asarray(c["pts"]); return P if a["end"] == "start" else P[::-1]
    crossings = []; xkey = {}
    # two tracks that end on a vessel at one place from opposite sides, in line with each other, are one vessel
    # crossing it (whichever tracks of that vessel they were attached to)
    if g["pair_cross"]:
        A = [dict(q, o=oid) for oid, lst in att.items() for q in lst]
        for q in A:
            o = T[q["o"]]; i = min(q["i"], len(o["pts"]) - 1); q["pos"] = np.asarray(o["pts"][i], float); q["ro"] = float(o["r"][min(i, len(o["r"]) - 1)])
            q["P"] = child_path(q); q["rc"] = float(np.median(T[q["child"]]["r"]))
        cand = []
        for x in range(len(A)):
            for y in range(x + 1, len(A)):
                a, b = A[x], A[y]
                if a["child"] == b["child"] or a["child"] == b["o"] or b["child"] == a["o"]: continue
                ro = max(a["ro"], b["ro"])
                if np.linalg.norm(a["pos"] - b["pos"]) > max(ro, 2.0) + g["pair_cross_gap"]: continue
                da, ka = _dir(a["P"], ro); db, kb = _dir(b["P"], ro); ang = np.degrees(np.arccos(np.clip(-(da @ db), -1, 1)))
                if ang > g["pair_cross_angle"]: continue
                v = b["P"][kb] - a["P"][ka]; gap = float(np.linalg.norm(v)); lat = abs(v[0] * da[1] - v[1] * da[0])
                if v @ da > 0: continue                                                    # b must lie behind a's stretch (through the vessel), not ahead of it
                if lat > max(3.0, 0.8 * (a["rc"] + b["rc"]), g["pair_cross_lat"] * gap) or max(a["rc"], b["rc"]) / max(min(a["rc"], b["rc"]), 0.5) > 2.5: continue
                cand.append((ang + 5.0 * lat, x, y))
        used = set()
        for _, x, y in sorted(cand):
            if x in used or y in used: continue
            used.update((x, y)); a, b = A[x], A[y]; mid = 0.5 * (a["pos"] + b["pos"]); key = ("x", len(crossings))
            for q in (a, b): xkey[(q["child"], q["end"])] = (key, mid)
            crossings.append(dict(p=mid.copy(), kind="crossing", z=0.0, jump=False, tracks=(a["child"], a["o"]), how="paired", ia=None, ib=a["i"]))
        gone = {(A[k]["child"], A[k]["end"]) for k in used}
        att = {oid: [q for q in lst if (q["child"], q["end"]) not in gone] for oid, lst in att.items()}
    # nodes on each track
    node_of = {}; pos = {}; split = {}
    for oid, lst in att.items():
        o = T[oid]; n = len(o["pts"]); idxs = []
        for a in sorted(lst, key=lambda q: q["i"]):
            i = int(np.clip(a["i"], 1, max(n - 2, 1)))
            if a["i"] >= n - 2 and o["end"]["kind"] in ("free", "edge", "maxlen"): i = n - 1
            if idxs and i - idxs[-1] <= 2: i = idxs[-1]
            else: idxs.append(i)
            node_of[(a["child"], a["end"])] = ("n", oid, i); pos[("n", oid, i)] = o["pts"][i]
        split[oid] = idxs
    # keys of track ends
    def start_key(t):
        k = (t["id"], "start")
        if k in xkey: pos[xkey[k][0]] = xkey[k][1]; return xkey[k][0]
        if k in node_of: return node_of[k]
        s = t["start"]
        if s["kind"] == "twin": key = ("s", min(t["id"], s["track"])); pos[key] = t["pts"][0]; return key
        if s["kind"] == "joined": key = ("j", t["id"], "start"); pos[key] = t["pts"][0]; return key
        key = ("e", t["id"], 0); pos[key] = t["pts"][0]; return key
    def end_key(t):
        k = (t["id"], "end")
        if k in xkey: pos[xkey[k][0]] = xkey[k][1]; return xkey[k][0]
        if k in node_of: return node_of[k]
        e = t["end"]; n = len(t["pts"])
        if split.get(t["id"]) and split[t["id"]][-1] == n - 1: return ("n", t["id"], n - 1)
        if e["kind"] == "join": key = ("j", e["track"], e["which"]); pos.setdefault(key, t["pts"][-1]); return key
        if e["kind"] == "joined": key = ("j", t["id"], "end"); pos[key] = t["pts"][-1]; return key
        key = ("e", t["id"], 1); pos[key] = t["pts"][-1]; return key
    pieces = []
    for t in T.values():
        P = np.asarray(t["pts"]); r = np.asarray(t["r"], float); n = len(P)
        if len(r) < n: r = np.r_[r, np.full(n - len(r), r[-1] if len(r) else 1.0)]
        ks, ke = start_key(t), end_key(t)
        if ks[0] == "x": P = np.vstack([pos[ks], P[1:]])
        if ke[0] == "x": P = np.vstack([P[:-1], pos[ke]])
        cuts = [i for i in split.get(t["id"], []) if 0 < i < n - 1]; b = [0] + cuts + [n - 1]; keys = [ks] + [("n", t["id"], i) for i in cuts] + [ke]
        for a in range(len(b) - 1):
            lo, hi = b[a], b[a + 1]
            if hi <= lo: continue
            pieces.append(dict(a=keys[a], b=keys[a + 1], path=P[lo:hi + 1], r=r[lo:hi + 1], kind="edge", src=len(pieces), track=t["id"], lo=lo, hi=hi))
    # dangling pieces too short to be a vessel go (a tip beyond a junction, a stub)
    deg = {}
    for q in pieces: deg[q["a"]] = deg.get(q["a"], 0) + 1; deg[q["b"]] = deg.get(q["b"], 0) + 1
    keep = []
    for q in pieces:
        free = (deg[q["a"]] == 1) + (deg[q["b"]] == 1)
        if free == 1 and GX.length(q["path"]) < g["min_dangle"] and (deg[q["a"]] >= 3 or deg[q["b"]] >= 3): continue
        keep.append(q)
    pieces = keep
    for k, q in enumerate(pieces): q["src"] = k
    # the vessel that runs on at each junction
    inc = {}
    for q in pieces: inc.setdefault(q["a"], []).append((q, 0)); inc.setdefault(q["b"], []).append((q, 1))
    trunk_pairs = []; node_pairs = {}
    for key, lst in inc.items():
        if len(lst) < 3: continue
        arms = []; rmax = max(float(np.median(q["r"][:8] if e == 0 else q["r"][-8:])) for q, e in lst)
        for q, e in lst:
            Pq = q["path"] if e == 0 else q["path"][::-1]; rq = q["r"] if e == 0 else q["r"][::-1]; d, k0 = _dir(Pq, rmax)
            arms.append(dict(q=q, d=d, r=float(np.median(rq[k0:k0 + 12])) if len(rq) > k0 else float(rq[-1]), track=q["track"]))
        left = list(range(len(arms)))
        while len(left) >= 2:
            best = None
            for x in left:
                for y in left:
                    if y <= x: continue
                    turn = np.degrees(np.arccos(np.clip(-(arms[x]["d"] @ arms[y]["d"]), -1, 1)))
                    if turn > g["trunk_turn"]: continue
                    c = (turn / 35.0) ** 2 + abs(np.log(max(arms[x]["r"], .5) / max(arms[y]["r"], .5))) / 0.6 - 0.5 * (arms[x]["track"] == arms[y]["track"])
                    if best is None or c < best[0]: best = (c, x, y)
            if best is None: break
            _, x, y = best; trunk_pairs.append((arms[x]["q"]["src"], arms[y]["q"]["src"], key, -best[0])); node_pairs.setdefault(key, []).append((arms[x]["q"]["src"], arms[y]["q"]["src"]))
            left = [k for k in left if k not in (x, y)]
            if len(left) < 2 or len(lst) < 4: break
    # crossings found while tracking
    for x in TR.crossings:
        if x["a"] in T and x["b"] in T: crossings.append(dict(p=np.asarray(x["p"], float), kind="crossing", z=0.0, jump=False, tracks=(x["a"], x["b"]), how="tracked", ia=x["ia"], ib=x["ib"]))
    S = dict(jumps=[], clusters=[], trunk_pairs=trunk_pairs, tcontact={})
    for q in pieces: q["src"] = q["src"]
    R, _ = RS.assemble(S, pieces, pos, crossings)
    R["tracks"] = T; R["pieces"] = pieces
    ix = {k: i for i, k in enumerate(R["keys"])}
    for j in R["junctions"]: j["key0"] = j["key"]; j["key"] = ("n", ix[j["key0"]])
    # predicted lumen diameter along every export edge (um)
    R["d_pred"] = []
    for e in R["export"]:
        dd = np.concatenate([np.asarray(T[pieces[s]["track"]]["d"], float)[pieces[s]["lo"]:pieces[s]["hi"] + 1] for s in e["src"]]) if e["src"] else np.zeros(1)
        R["d_pred"].append(float(np.median(dd)))
    return R

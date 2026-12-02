"""Depth from gaze parallax, and the fixations' networks merged into one.

depth     A vessel that two fixations see is drawn in each (1 - z / Re) closer to that fixation's axis point, so the
          two disagree about it by (distance between the axis points) x z / Re. For every fitted vessel of a field
          and every other field that covers part of it, the vessel's path is carried into the other field for a range
          of depths, and the other field's vessel-scale structure is read along it; the depth where the path lies on
          a vessel there is the vessel's depth (relative to the layer the registration locked on). A path that runs
          along the line joining the two axis points does not move across itself with depth and gets no estimate
          from that pair.

merge     Every map pixel belongs to the field in which it lies deepest inside the fitted area. Each field's vessels
          are carried into the map (with their own depth, when measured) and cut to the field's own pixels; where a
          cut end meets a cut end of the neighbouring field (close by, running the opposite way) the two pieces are
          one vessel.

Usage: mosaic_merge.py OUT [--no-depth]        (reads OUT/reg.pkl and fields.pkl; writes depth.pkl, merged.pkl, merge.json)

Ported from the virtual-exam large-area map prototype (mosaic_merge.py), unchanged apart from package imports and
owner_map rendering each field over its own bounding box."""
import sys, os, json, pickle, argparse, time, math
import numpy as np, cv2
from scipy.spatial import cKDTree

from . import mosaic as M
from .mosaic import UM

ZS = np.arange(-200.0, 241.0, 10.0)       # depths tried, relative to the layer the registration locked on (the vessels lie 80-360 µm deep)
Q_MIN, Q_GAP = 0.8, 0.3                   # a depth is accepted when the profiles correlate this well at the best shift, and this much better than at any shift 60 µm or more away
D_CLASSES = (0.0, 20.0, 40.0, 1e9)        # a vessel without a depth of its own takes the median depth of the measured vessels of its diameter class


def accepted(d):
    return bool(d and np.isfinite(d.get("z", np.nan)) and d.get("q", 0) >= Q_MIN and d.get("q", 0) - d.get("q2", 1) >= Q_GAP)


def class_depths(fields, depth):
    """median measured depth per diameter class, over every field"""
    zz = [[] for _ in D_CLASSES[:-1]]
    for F in fields:
        for v in F.get("V", []):
            d = depth.get(F["name"], {}).get(v["id"])
            if accepted(d):
                k = int(np.searchsorted(D_CLASSES, float(v.get("d_um", 0.0)), side="right")) - 1; zz[min(max(k, 0), len(zz) - 1)].append(d["z"])
    allz = [z for l in zz for z in l]; fall = float(np.median(allz)) if allz else 0.0
    return [float(np.median(l)) if len(l) >= 5 else fall for l in zz], [len(l) for l in zz]


def sample(img, p):
    return cv2.remap(img, p[..., 0].astype(np.float32), p[..., 1].astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def vessel_depths(fields, poses, Re, log=print):
    """Per field, per vessel id: dict(z relative depth µm or nan, q quality (0..1), n points used, pairs).

    For a pair of fields, depth moves the vessel's image in the other field along a known direction (about the line
    joining the two axis points). The other field's structure is read along the vessel's path displaced as depth z
    would displace it, for a range of z: a profile c_B(z). The vessel's own field read the same way gives the
    vessel's own profile c_A(z), which peaks at 0 by construction and has the vessel's width. The depth is the shift of
    c_B against c_A (normalised correlation of the +-120 µm core of c_A slid along c_B), so wide vessels are located
    by their whole profile, not by a flat top. q is the correlation at the best shift."""
    out = {}; half = 12; lags = np.arange(-int(round(-ZS[0] / 10)), int(round(ZS[-1] / 10)) + 1); ext = np.arange((lags[0] - half) * 10.0, (lags[-1] + half) * 10.0 + 1, 10.0); i_zero = int(np.argmin(np.abs(ext)))
    for A in fields:
        res = {}
        for v in A.get("V", []):
            P = np.asarray(v["path"], float)[::2]
            if len(P) < 12: res[v["id"]] = dict(z=float("nan"), q=0.0, n=0, pairs=0); continue
            m0 = M.canvas_to_map(A, P, poses[A["name"]], 0.0, Re); ncc = np.zeros(len(lags)); nall = 0; pairs = 0; wsum = 0.0; amp = 0.0; sens = 0.0; base = 0.0
            tang = np.gradient(P, axis=0); tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
            for B in fields:
                if B is A: continue
                pb0 = M.map_to_canvas(B, m0, poses[B["name"]], 0.0, Re); hb, wb = B["shape"]
                ins = (pb0[:, 0] >= 40) & (pb0[:, 0] < wb - 40) & (pb0[:, 1] >= 40) & (pb0[:, 1] < hb - 40)
                ins[ins] = B["valid"][pb0[ins, 1].astype(int), pb0[ins, 0].astype(int)]
                if ins.sum() < 12: continue
                Ps = P[ins]
                pz = M.map_to_canvas(B, M.canvas_to_map(A, Ps, poses[A["name"]], 100.0, Re), poses[B["name"]], 100.0, Re) - pb0[ins]
                nrm = np.column_stack([-tang[ins, 1], tang[ins, 0]]); across = np.abs((pz * nrm).sum(1)) / 100.0
                use = across >= 0.006                                              # points whose image moves across the path by 2.5 px or more over the depth range
                if use.sum() < 12: continue
                Ps = Ps[use]; pb00 = pb0[ins][use]; Rab = M.rot(poses[A["name"]][2] - poses[B["name"]][2])
                cB = np.empty(len(ext)); cA = np.empty(len(ext))
                for i, z in enumerate(ext):
                    pb = M.map_to_canvas(B, M.canvas_to_map(A, Ps, poses[A["name"]], z, Re), poses[B["name"]], z, Re)
                    cB[i] = float(sample(B["band"], pb[None])[0].mean()); cA[i] = float(sample(A["band"], (Ps + (pb - pb00) @ Rab.T)[None])[0].mean())
                t = cA[i_zero - half:i_zero + half + 1]; t = t - t.mean(); tn = float(np.sqrt((t ** 2).sum()))
                if tn < 1e-9: continue
                c = np.empty(len(lags))
                for j, lg in enumerate(lags):
                    w_ = cB[i_zero + lg - half:i_zero + lg + half + 1]; w_ = w_ - w_.mean(); c[j] = float((t * w_).sum() / (tn * np.sqrt((w_ ** 2).sum()) + 1e-12))
                w = float(use.sum() * np.median(across[use]) / 0.02); ncc += w * c; nall += int(use.sum()); pairs += 1; wsum += w
                # how strong the other field's structure is at its best place, against the vessel's own
                kb = i_zero + int(lags[int(np.argmax(c))]); amp += w * float((cB[kb] - np.median(cB)) / max(cA[i_zero] - np.median(cA), 1e-9)); sens += w * float(np.median(across[use]))
                base += w * float(np.linalg.norm(poses[A["name"]][:2] - poses[B["name"]][:2])) / 1000.0
            if pairs == 0: res[v["id"]] = dict(z=float("nan"), q=0.0, n=0, pairs=0); continue
            ncc /= wsum; i = int(np.argmax(ncc)); z = float(lags[i] * 10.0); q = float(ncc[i])
            if 0 < i < len(lags) - 1:
                a, b, c2 = ncc[i - 1], ncc[i], ncc[i + 1]; den = a - 2 * b + c2
                if den < -1e-9: z += 10.0 * 0.5 * (a - c2) / den
            else: q = 0.0                                                         # a best shift at the end of the range is not a match
            # the next best shift at least 60 µm away: a second vessel that would do as well makes the match ambiguous
            far = np.abs(lags - lags[i]) >= 6; q2 = float(ncc[far].max()) if far.any() else -1.0
            res[v["id"]] = dict(z=z, q=q, q2=q2, amp=amp / wsum, sens=sens / wsum, baseline_mm=base / wsum, n=nall, pairs=pairs, curve=ncc.astype(np.float32))
        out[A["name"]] = res
        zz = np.array([r["z"] for r in res.values() if accepted(r)]); log(f"depth {A['name']}: {len(res)} vessels, {sum(r['pairs'] > 0 for r in res.values())} seen by another field, {len(zz)} with a depth, median {np.median(zz) if len(zz) else float('nan'):+.0f} um")
    return out


def settle_depths(F, dz, zc, joined=False):
    """One depth per vessel of a field. Measured depths stand, except one that differs by more than 80 µm from the
    median of two or more measured vessels it branches from or into (a wrong match: vessels that join lie at one
    depth there). A vessel without a measured depth takes the median of the measured vessels it joins, or, with
    none, the median of its diameter class. Returns {vessel id: (depth, source)}."""
    R = F.get("R"); V = F.get("V", []); out = {}
    cls = lambda v: min(max(int(np.searchsorted(D_CLASSES, float(v.get("d_um", 0.0)), side="right")) - 1, 0), len(zc) - 1)
    meas = {v["id"]: float(dz[v["id"]]["z"]) for v in V if accepted(dz.get(v["id"]))}
    nb = {v["id"]: set() for v in V}
    if R is not None and R.get("vessel_of_edge") is not None:
        jn = {j["key"][1] for j in R["junctions"] if j.get("key") and j["key"][0] == "n"}; at = {}
        for k, e in enumerate(R["export"]):
            for nd in (e["u"], e["vv"]):
                if nd in jn: at.setdefault(nd, set()).add(R["vessel_of_edge"][k])
        for vs in at.values():
            for a_ in vs:
                if a_ in nb: nb[a_] |= {b_ for b_ in vs if b_ != a_ and b_ in nb}
    for v in V:
        i = v["id"]; around = [meas[j] for j in nb[i] if j in meas] if joined else []
        if i in meas:
            if len(around) >= 2 and abs(meas[i] - float(np.median(around))) > 80.0: out[i] = (float(np.median(around)), "joined vessels (own measurement set aside)")
            else: out[i] = (meas[i], "measured")
        elif around: out[i] = (float(np.median(around)), "joined vessels")
        else: out[i] = (zc[cls(v)], "class")
    return out


def owner_map(fields, poses, Re, pad=30):
    """The map grid, each pixel's owner (index of the field in which it lies deepest inside the fitted area, -1 none),
    and the number of fields that cover it."""
    cs = []
    for F in fields:
        h, w = F["shape"]; cs.append(M.canvas_to_map(F, np.array([[0, 0], [w, 0], [0, h], [w, h], [w / 2, 0], [w / 2, h], [0, h / 2], [w, h / 2]], float), poses[F["name"]], 0.0, Re))
    cs = np.vstack(cs); origin = np.floor(cs.min(0)) - pad; size = np.ceil(cs.max(0)) + pad - origin; shape = (int(size[1]), int(size[0]))
    best = np.zeros(shape, np.float32); owner = np.full(shape, -1, np.int16); cover = np.zeros(shape, np.uint8)
    for k, F in enumerate(fields):
        D = cv2.distanceTransform(np.pad(F["valid"], 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
        # rendered over the field's own bounding box only (the whole map grid per field runs to GBs on a large session)
        h, w = F["shape"]; t = np.linspace(0, 1, 9)
        e = np.vstack([np.c_[t * w, np.zeros(9)], np.c_[t * w, np.full(9, h)], np.c_[np.zeros(9), t * h], np.c_[np.full(9, w), t * h]])
        m = M.canvas_to_map(F, e, poses[F["name"]], 0.0, Re) - origin
        x0, y0 = np.maximum(np.floor(m.min(0)).astype(int) - 2, 0); x1, y1 = np.minimum(np.ceil(m.max(0)).astype(int) + 3, (shape[1], shape[0]))
        if x1 <= x0 or y1 <= y0: continue
        o = origin + np.array([x0, y0], float); sub = (y1 - y0, x1 - x0)
        d = M.render_to_map(F, D, poses[F["name"]], o, sub, 1.0, Re=Re); v = M.render_to_map(F, F["valid"].astype(np.float32), poses[F["name"]], o, sub, 1.0, Re=Re) > 0.99
        d = np.where(v, d, 0); cover[y0:y1, x0:x1] += v; bs = best[y0:y1, x0:x1]; os_ = owner[y0:y1, x0:x1]; mk = d > bs; os_[mk] = k; bs[mk] = d[mk]
    return origin, shape, owner, cover


def runs(mask, min_len=3):
    idx = np.flatnonzero(mask)
    if not len(idx): return []
    br = np.flatnonzero(np.diff(idx) > 1); st = np.r_[idx[0], idx[br + 1]]; en = np.r_[idx[br], idx[-1]]
    return [(int(a), int(b) + 1) for a, b in zip(st, en) if b + 1 - a >= min_len]


def merge(fields, poses, depth, Re, use_depth=True, joined=False, log=print):
    origin, shape, owner, cover = owner_map(fields, poses, Re); Hm, Wm = shape
    zc, nc = class_depths(fields, depth) if (use_depth and depth) else ([0.0] * (len(D_CLASSES) - 1), [0] * (len(D_CLASSES) - 1))
    pieces = []; ends = []            # ends: (piece, which end 0/1, position, outward direction, radius, is a cut end)
    zused = {}
    for k, F in enumerate(fields):
        dz = depth.get(F["name"], {}) if (use_depth and depth) else {}
        sd = settle_depths(F, dz, zc, joined) if use_depth else {}
        for v in F.get("V", []):
            z, src = sd.get(v["id"], (0.0, "none")); has = src == "measured"; zused[(F["name"], v["id"])] = z
            P = M.canvas_to_map(F, np.asarray(v["path"], float), poses[F["name"]], z, Re) - origin; r = np.asarray(v["r"], float)
            ix, iy = np.round(P[:, 0]).astype(int), np.round(P[:, 1]).astype(int); inb = (ix >= 0) & (ix < Wm) & (iy >= 0) & (iy < Hm)
            own = np.zeros(len(P), bool); own[inb] = owner[iy[inb], ix[inb]] == k
            for a, b in runs(own):
                pid = len(pieces)
                pieces.append(dict(id=pid, field=F["name"], k=k, vid=v["id"], a=a, b=b, P=P[a:b], r=r[a:b], d_um=float(v.get("d_um", np.nan)), d_from=v.get("d_from", ""), v=float(v.get("v", np.nan)),
                                   reportable=bool(v.get("reportable", False)), z=z, has_z=bool(has), z_source=src, whole=(a == 0 and b == len(P)), path_len=len(P)))
                for which, (i0, cut) in enumerate(((a, a > 0), (b - 1, b < len(P)))):
                    j = min(max(i0 + (4 if which == 0 else -4), a), b - 1); t = P[i0] - P[j]; n = np.linalg.norm(t)
                    ends.append(dict(piece=pid, which=which, p=P[i0], t=t / n if n > 0 else np.zeros(2), r=float(r[i0]), cut=bool(cut), k=k))
    # stitches. A cut end is where a vessel of field a leaves a's pixels for field b's. Field b's own fit of the same
    # vessel passes close by (b fitted the overlap too), though b's path is cut where it crosses the same boundary,
    # which is a few pixels away when the two fits or the registration differ. So: the nearest point of any of b's
    # vessels to the cut end, running the same way; b's piece of that vessel that begins nearest that point; the two
    # ends are joined. Nearest first, each end used once.
    by_vessel = {}
    for p in pieces: by_vessel.setdefault((p["k"], p["vid"]), []).append(p)
    full = {}; trees = {}
    for k, F in enumerate(fields):
        pts, vid, idx = [], [], []
        for v in F.get("V", []):
            P = M.canvas_to_map(F, np.asarray(v["path"], float), poses[F["name"]], zused[(F["name"], v["id"])], Re) - origin; full[(k, v["id"])] = P
            pts.append(P); vid.append(np.full(len(P), v["id"])); idx.append(np.arange(len(P)))
        if pts: trees[k] = (cKDTree(np.vstack(pts)), np.concatenate(vid), np.concatenate(idx), np.vstack(pts))
    end_of = {(e["piece"], e["which"]): e for e in ends}; cut = [e for e in ends if e["cut"]]; cand = []; why = dict(no_field=0, no_vessel=0, no_piece=0)
    for e in cut:
        b = -1
        for step in (2.0, 4.0, 7.0):
            q = e["p"] + step * e["t"]; ix, iy = int(round(q[0])), int(round(q[1]))
            if 0 <= ix < Wm and 0 <= iy < Hm and owner[iy, ix] >= 0 and owner[iy, ix] != e["k"]: b = int(owner[iy, ix]); break
        if b < 0 or b not in trees: why["no_field"] += 1; continue
        tr, tv, ti, tp = trees[b]; tol = 5.0 + 0.5 * e["r"]; near = np.array(tr.query_ball_point(e["p"], tol), int)
        if not len(near): why["no_vessel"] += 1; continue
        best = None
        for vb in np.unique(tv[near]):
            sel = near[tv[near] == vb]; j = sel[int(np.argmin(np.linalg.norm(tp[sel] - e["p"], axis=1)))]; ib = int(ti[j]); Pb = full[(b, int(vb))]
            tb = Pb[min(ib + 4, len(Pb) - 1)] - Pb[max(ib - 4, 0)]; nb = np.linalg.norm(tb)
            if nb == 0 or abs(float(e["t"] @ tb) / nb) < 0.6: continue
            for pc in by_vessel.get((b, int(vb)), []):
                for which, iend in ((0, pc["a"]), (1, pc["b"] - 1)):
                    if not end_of[(pc["id"], which)]["cut"] or abs(iend - ib) > 14: continue
                    # b's piece must lie on the far side: it runs away from the cut end in a's outward direction
                    away = float((pc["P"][min(6, len(pc["P"]) - 1)] - pc["P"][0] if which == 0 else pc["P"][-min(7, len(pc["P"]))] - pc["P"][-1]) @ e["t"])
                    if away <= 0: continue
                    dist = float(np.linalg.norm(tp[j] - e["p"])) + 0.2 * abs(iend - ib)
                    if best is None or dist < best[0]: best = (dist, pc["id"], which)
        if best is None: why["no_piece"] += 1; continue
        cand.append((best[0], e["piece"], e["which"], best[1], best[2]))
    cand.sort(); link = {}
    for dist, p1, w1, p2, w2 in cand:
        if (p1, w1) in link or (p2, w2) in link or p1 == p2: continue
        link[(p1, w1)] = (p2, w2, dist); link[(p2, w2)] = (p1, w1, dist)
    # merged vessels: within a field, the pieces of one fitted vessel that follow each other without leaving the field
    # are separate pieces already; a merged vessel is a chain of pieces joined by stitches
    parent = list(range(len(pieces)))
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for (p, w), (q, w2, _) in link.items(): parent[find(p)] = find(q)
    comp = {}
    for p in range(len(pieces)): comp.setdefault(find(p), []).append(p)
    vessels = []
    for root, members in comp.items():
        # order the chain: start at a piece with a free end
        mem = set(members); start = None
        for p in members:
            free = [w for w in (0, 1) if (p, w) not in link]
            if free: start = (p, free[0]); break
        if start is None: start = (members[0], 0)
        chain = []; p, w = start; seen = set()
        while p not in seen:
            seen.add(p); chain.append((p, w == 0))                      # forward when we entered at end 0
            nxt = link.get((p, 1 - w))
            if nxt is None: break
            p, w = nxt[0], nxt[1]
        P = np.vstack([pieces[p]["P"] if fwd else pieces[p]["P"][::-1] for p, fwd in chain]); r = np.concatenate([pieces[p]["r"] if fwd else pieces[p]["r"][::-1] for p, fwd in chain])
        Ls = np.array([len(pieces[p]["P"]) for p, _ in chain], float); dd = np.array([pieces[p]["d_um"] for p, _ in chain])
        vid = len(vessels)
        for p, _ in chain: pieces[p]["mv"] = vid
        for p in mem - {q for q, _ in chain}: pieces[p]["mv"] = vid
        vessels.append(dict(id=vid, pieces=[p for p, _ in chain], forward=[bool(f) for _, f in chain], P=P, r=r, fields=sorted({pieces[p]["field"] for p, _ in chain}),
                            d_um=float(np.nansum(dd * Ls) / max(Ls[np.isfinite(dd)].sum(), 1e-9)) if np.isfinite(dd).any() else float("nan"), length_px=float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()),
                            z=float(np.sum([pieces[p]["z"] * len(pieces[p]["P"]) for p, _ in chain]) / Ls.sum()), has_z=bool(any(pieces[p]["has_z"] for p, _ in chain)), stitches=len(chain) - 1))
    # nodes of each field that lie in its own pixels (with the depth of the nearest vessel of that field)
    nodes = []
    for k, F in enumerate(fields):
        if "R" not in F: continue
        allp = np.vstack([np.asarray(v["path"], float) for v in F["V"]]) if F["V"] else np.zeros((0, 2)); allz = np.concatenate([np.full(len(v["path"]), zused[(F["name"], v["id"])]) for v in F["V"]]) if F["V"] else np.zeros(0)
        tr = cKDTree(allp) if len(allp) else None
        for kind, lst in (("junction", [j for j in F["R"]["junctions"]]), ("crossing", [x for x in F["R"].get("crossings", []) if x["kind"] in ("crossing", "contact")])):
            for j in lst:
                p = np.asarray(j["p"], float); z = float(allz[tr.query(p)[1]]) if tr is not None else 0.0
                m = M.canvas_to_map(F, p[None], poses[F["name"]], z, Re)[0] - origin; ix, iy = int(round(m[0])), int(round(m[1]))
                if 0 <= ix < Wm and 0 <= iy < Hm and owner[iy, ix] == k: nodes.append(dict(p=m, kind=j["kind"] if kind == "junction" else "crossing", field=F["name"], degree=j.get("degree")))
    ncut = len(cut); nst = len(link) // 2
    info = dict(origin=[float(v) for v in origin], shape=list(shape), pieces=len(pieces), vessels=len(vessels), cut_ends=ncut, stitches=nst, cut_ends_unmatched=ncut - 2 * nst,
                stitch_dist_px=[float(v) for v in np.percentile([d for (_, _, d) in link.values()], [50, 90])] if link else None,
                with_depth=int(sum(p["has_z"] for p in pieces)), depth_source={k_: int(sum(p["z_source"] == k_ for p in pieces)) for k_ in sorted({p["z_source"] for p in pieces})}, length_mm=float(sum(v["length_px"] for v in vessels) * UM / 1000),
                area_mm2=float((owner >= 0).sum() * (UM / 1000) ** 2), area_seen_twice_mm2=float((cover >= 2).sum() * (UM / 1000) ** 2), unmatched_why=why,
                class_depth_um=zc, class_depth_n=nc)
    log(f"merge: {len(pieces)} pieces, {ncut} cut ends, {nst} stitches ({ncut - 2 * nst} cut ends without a partner), {len(vessels)} vessels, {info['length_mm']:.0f} mm, map {info['area_mm2']:.1f} mm2")
    return dict(origin=origin, shape=shape, owner=owner, cover=cover, pieces=pieces, vessels=vessels, nodes=nodes, link=link, ends=ends, info=info, use_depth=use_depth)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--no-depth", action="store_true"); a = ap.parse_args(); t0 = time.time()
    R = pickle.load(open(a.out + "/reg.pkl", "rb")); fields = pickle.load(open(a.out + "/fields.pkl", "rb"))
    dp = a.out + "/depth.pkl"
    depth = pickle.load(open(dp, "rb")) if (os.path.exists(dp) and os.path.getmtime(dp) > os.path.getmtime(a.out + "/reg.pkl")) else None       # only for this registration
    if depth is None or set(depth) != {F["name"] for F in fields}: depth = vessel_depths(fields, R["poses"], R["Re"]); pickle.dump(depth, open(dp, "wb"))
    print(f"depth {time.time() - t0:.0f} s", flush=True)
    out = {}
    for tag, use, jn in (("flat", False, False), ("depth", True, False), ("joined", True, True)):
        Mg = merge(fields, R["poses"], depth, R["Re"], use_depth=use, joined=jn); pickle.dump(Mg, open(f"{a.out}/merged_{tag}.pkl", "wb")); out[tag] = Mg["info"]
    json.dump(out, open(a.out + "/merge.json", "w"), indent=1); print(f"merge done {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

"""The fixations' networks merged into one.

Every map pixel belongs to the field with fitted vessels in which it lies deepest inside the fitted area (a field
without any, its fit failed, never ran or kept no vessel, owns no pixels: it has no vessels to carry there). Each
field's vessels are carried into the map and cut to the field's own pixels; where a cut end meets a cut end of the
neighbouring field (close by, running the opposite way) the two pieces are one vessel.

Ported from the virtual-exam large-area map prototype (mosaic_merge.py), with the parallax-depth path left out
(every vessel is placed at the layer the registration locked on) and owner_map rendering each field over its own
bounding box."""
import numpy as np, cv2
from scipy.spatial import cKDTree

from . import mosaic as M
from .mosaic import UM


def owner_map(fields, poses, Re, pad=30):
    """The map grid, each pixel's owner (index of the field with fitted vessels in which it lies deepest inside the
    fitted area, -1 none), and the number of fields (with vessels or not) that cover it."""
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
        cover[y0:y1, x0:x1] += v
        if not F.get("V"): continue
        d = np.where(v, d, 0); bs = best[y0:y1, x0:x1]; os_ = owner[y0:y1, x0:x1]; mk = d > bs; os_[mk] = k; bs[mk] = d[mk]
    return origin, shape, owner, cover


def runs(mask, min_len=3):
    idx = np.flatnonzero(mask)
    if not len(idx): return []
    br = np.flatnonzero(np.diff(idx) > 1); st = np.r_[idx[0], idx[br + 1]]; en = np.r_[idx[br], idx[-1]]
    return [(int(a), int(b) + 1) for a, b in zip(st, en) if b + 1 - a >= min_len]


def merge(fields, poses, Re, log=print):
    origin, shape, owner, cover = owner_map(fields, poses, Re); Hm, Wm = shape
    pieces = []; ends = []            # ends: (piece, which end 0/1, position, outward direction, radius, is a cut end)
    for k, F in enumerate(fields):
        for v in F.get("V", []):
            P = M.canvas_to_map(F, np.asarray(v["path"], float), poses[F["name"]], 0.0, Re) - origin; r = np.asarray(v["r"], float)
            ix, iy = np.round(P[:, 0]).astype(int), np.round(P[:, 1]).astype(int); inb = (ix >= 0) & (ix < Wm) & (iy >= 0) & (iy < Hm)
            own = np.zeros(len(P), bool); own[inb] = owner[iy[inb], ix[inb]] == k
            for a, b in runs(own):
                pid = len(pieces)
                pieces.append(dict(id=pid, field=F["name"], k=k, vid=v["id"], a=a, b=b, P=P[a:b], r=r[a:b], d_um=float(v.get("d_um", np.nan)), d_from=v.get("d_from", ""), v=float(v.get("v", np.nan)),
                                   reportable=bool(v.get("reportable", False)), whole=(a == 0 and b == len(P)), path_len=len(P)))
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
            P = M.canvas_to_map(F, np.asarray(v["path"], float), poses[F["name"]], 0.0, Re) - origin; full[(k, v["id"])] = P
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
                            stitches=len(chain) - 1))
    # nodes of each field that lie in its own pixels
    nodes = []
    for k, F in enumerate(fields):
        if "R" not in F: continue
        for kind, lst in (("junction", [j for j in F["R"]["junctions"]]), ("crossing", [x for x in F["R"].get("crossings", []) if x["kind"] in ("crossing", "contact")])):
            for j in lst:
                p = np.asarray(j["p"], float)
                m = M.canvas_to_map(F, p[None], poses[F["name"]], 0.0, Re)[0] - origin; ix, iy = int(round(m[0])), int(round(m[1]))
                if 0 <= ix < Wm and 0 <= iy < Hm and owner[iy, ix] == k: nodes.append(dict(p=m, kind=j["kind"] if kind == "junction" else "crossing", field=F["name"], degree=j.get("degree")))
    ncut = len(cut); nst = len(link) // 2
    info = dict(origin=[float(v) for v in origin], shape=list(shape), pieces=len(pieces), vessels=len(vessels), cut_ends=ncut, stitches=nst, cut_ends_unmatched=ncut - 2 * nst,
                stitch_dist_px=[float(v) for v in np.percentile([d for (_, _, d) in link.values()], [50, 90])] if link else None,
                length_mm=float(sum(v["length_px"] for v in vessels) * UM / 1000),
                area_mm2=float((owner >= 0).sum() * (UM / 1000) ** 2), area_seen_twice_mm2=float((cover >= 2).sum() * (UM / 1000) ** 2), unmatched_why=why)
    log(f"merge: {len(pieces)} pieces, {ncut} cut ends, {nst} stitches ({ncut - 2 * nst} cut ends without a partner), {len(vessels)} vessels, {info['length_mm']:.0f} mm, map {info['area_mm2']:.1f} mm2")
    return dict(origin=origin, shape=shape, owner=owner, cover=cover, pieces=pieces, vessels=vessels, nodes=nodes, link=link, ends=ends, info=info)


"""The bursts of one session placed in one map, all at once.

The geometry is that of mosaic.py: each burst is a view of the globe with the camera's axis through one tissue point,
and a burst's pose is three numbers (that tissue point, the image rotation). On real recordings nothing tells where a
burst was aimed, so the placement starts from the images alone:

    pairs     every pair of bursts is searched over every shift and a few rotations (masked correlation of the
              vessel-scale structure at quarter scale, all shifts at once by FFT); the best placement is checked at
              full resolution by matching blocks of one in the other (mosaic.tie_blocks): a pair counts as overlapping
              when enough blocks agree
    islands   bursts linked by overlapping pairs form an island; a burst that overlaps nothing is an island of its own
              (reported: it needs a neighbour recorded to join the map)
    start     in each island, the burst with the most links is the root; the others start from the pair placements
              along the tree of the strongest links
    joint     the blocks of every overlapping pair, all poses solved at once (mosaic.solve_poses: parallax-aware,
              soft-L1), twice: the second time with blocks matched again from the solved poses

The map of an island is in tissue coordinates (um / UM) of the layer the registration locks on, with the root at its
origin.

The full-field outputs of a burst (burst.py) give a field with its vessels; a quick field (quick.py) has only the
mean image. Both register the same way."""
import os, json, pickle, math, itertools, time
import numpy as np, cv2
from . import mosaic as M
from .mosaic import UM

RE_UM = M.RE_UM
COARSE_SCALE = 0.25
ANGLES = np.arange(-4.0, 4.01, 1.0)          # image rotation between two bursts tried, degrees (torsion, head tilt)
MIN_OVERLAP_SHARE = 0.08                     # a pair is tried at full resolution when the coarse placement overlaps this share of the smaller field
MIN_TIES = 8                                 # a pair overlaps when this many blocks agree at full resolution ...
MIN_TIE_SHARE = 0.25                         # ... and they are this share of the blocks tried (a wrong placement matches a few by chance)


# ------------------------------------------------------------------------------------------------- fields
def field_from_burst(d, name):
    """A burst's full-field output (burst.py folder d) as a field for the map."""
    m = np.load(os.path.join(d, "field", "maps.npz")); mj = json.load(open(os.path.join(d, "merge.json"))); plan = json.load(open(os.path.join(d, "plan.json")))
    fj = json.load(open(os.path.join(d, "fit.json"))) if os.path.exists(os.path.join(d, "fit.json")) else {}
    H, W = plan["shape"]; oy, ox = mj["origin"]; valid = m["valid"].astype(bool)
    F = dict(name=name, kind="full", dir=d, od=m["mean_od"].astype(np.float32), valid=valid, mean8=m["mean8"], shape=valid.shape, origin=(ox, oy),
             axis=np.array([W / 2 - ox, H / 2 - oy], float), raw_size=(W, H), fit=fj, merge=mj)
    if fj.get("ok"):
        F["V"] = pickle.load(open(os.path.join(d, "fit", "vessels.pkl"), "rb")); F["R"] = pickle.load(open(os.path.join(d, "fit", "resolved.pkl"), "rb"))
    return prepare(F)


def field_from_quick(path, name):
    """A quick field (quick.py npz) as a field for the map."""
    z = np.load(path); valid = z["valid"].astype(bool); H, W = valid.shape
    F = dict(name=name, kind="quick", dir=os.path.dirname(path), od=z["od"].astype(np.float32), valid=valid, mean8=z["mean8"], shape=valid.shape, origin=(0, 0),
             axis=np.array([W / 2, H / 2], float), raw_size=(W, H), fit={}, merge={})
    return prepare(F)


def prepare(F):
    F["band"] = M.band(F["od"], F["valid"])
    F["band_c"] = M.band(F["od"], F["valid"], 4.0, 16.0)          # coarser structure for the quarter-scale search
    F["band_thin"], F["thin_ok"] = M.thin_band(F)
    F["pose0"] = np.zeros(3)
    return F


# ------------------------------------------------------------------------------------------------- pairs
def _render_centered(F, img, phi, half, scale):
    """img of field F on a map grid of (2 half + 1) px a side at `scale`, the field's axis point at the centre."""
    shape = (2 * half[1] + 1, 2 * half[0] + 1); origin = np.array([-half[0], -half[1]], float) / scale
    return M.render_to_map(F, img, np.array([0.0, 0.0, phi]), origin, shape, scale)


def _masked_ncc_full(a, ma, b, mb, min_px):
    """normalised correlation of b moved by every circular shift d against a, counting only pixels where both have
    data; returns cc (same shape; entry [dy, dx] with wrap-around) and the overlap counts"""
    F = np.fft.rfft2; I = lambda x: np.fft.irfft2(x, a.shape)
    A, MA, B, MB = F(a * ma), F(ma), F(b * mb), F(mb); AA, BB = F(a * a * ma), F(b * b * mb)
    xc = lambda X, Y: I(X * np.conj(Y))                          # sum_p x(p) y(p - d)
    n = xc(MA, MB); sa = xc(A, MB); sb = xc(MA, B); sab = xc(A, B); saa = xc(AA, MB); sbb = xc(MA, BB)
    n = np.maximum(n, 1e-9); va = saa - sa * sa / n; vb = sbb - sb * sb / n
    cc = (sab - sa * sb / n) / np.sqrt(np.maximum(va * vb, 1e-18)); cc[n < min_px] = -1.0
    return cc, n


def coarse_pair(A, B, scale=COARSE_SCALE, angles=ANGLES):
    """Pose of B with A at the origin (0, 0, 0), from every shift and the given rotations. Returns pose, dict(cc,
    margin (best minus the best placement 40 px or more away), overlap share)."""
    ha = np.array(A["shape"][::-1]); hb = np.array(B["shape"][::-1])
    half = np.ceil((ha + hb) * scale * 0.5 + 8).astype(int)            # every placement with any overlap fits without wrap-around
    a = _render_centered(A, A["band_c"], 0.0, half, scale); ma = (_render_centered(A, A["valid"].astype(np.float32), 0.0, half, scale) > 0.99).astype(np.float64)
    a = np.where(ma > 0, a, 0).astype(np.float64)
    small = min(A["valid"].sum(), B["valid"].sum()) * scale * scale; min_px = max(400.0, MIN_OVERLAP_SHARE * small)
    best = None
    for ang in angles:
        phi = math.radians(ang)
        b = _render_centered(B, B["band_c"], phi, half, scale); mb = (_render_centered(B, B["valid"].astype(np.float32), phi, half, scale) > 0.99).astype(np.float64)
        b = np.where(mb > 0, b, 0).astype(np.float64)
        cc, n = _masked_ncc_full(a, ma, b, mb, min_px)
        iy, ix = np.unravel_index(int(np.argmax(cc)), cc.shape); c = float(cc[iy, ix])
        if best is None or c > best[0]:
            r = cc.copy(); yy, xx = np.ogrid[:cc.shape[0], :cc.shape[1]]
            dy = np.minimum(np.abs(yy - iy), cc.shape[0] - np.abs(yy - iy)); dx = np.minimum(np.abs(xx - ix), cc.shape[1] - np.abs(xx - ix))
            r[(dy ** 2 + dx ** 2) < (40 * scale) ** 2] = -1.0
            sy = iy if iy <= cc.shape[0] // 2 else iy - cc.shape[0]; sx = ix if ix <= cc.shape[1] // 2 else ix - cc.shape[1]
            best = (c, sx, sy, ang, c - float(r.max()), float(n[iy, ix]) / max(small, 1.0))
    c, sx, sy, ang, margin, share = best
    # b moved by (sx, sy) map px at `scale` lands on a: B's axis point sits at that map offset
    pose = np.array([sx / scale * UM, sy / scale * UM, math.radians(ang)])
    return pose, dict(cc=c, margin=margin, overlap_share=share, angle_deg=float(ang), shift_px=[sx / scale, sy / scale])


def overlap_px(A, B, pa, pb, Re=RE_UM):
    """pixels of field A's canvas that field B also covers, with the given poses"""
    h, w = A["shape"]; jj, ii = np.meshgrid(np.arange(0, w, 8, dtype=np.float64), np.arange(0, h, 8, dtype=np.float64))
    p = M.map_to_canvas(B, M.canvas_to_map(A, np.stack([jj, ii], -1), pa, 0.0, Re), pb, 0.0, Re); hb, wb = B["shape"]
    ins = (p[..., 0] >= 0) & (p[..., 0] < wb - 1) & (p[..., 1] >= 0) & (p[..., 1] < hb - 1)
    ok = np.zeros(ins.shape, bool); ok[ins] = B["valid"][p[..., 1][ins].astype(int), p[..., 0][ins].astype(int)]
    return int((ok & A["valid"][::8, ::8][:ok.shape[0], :ok.shape[1]]).sum() * 64)


def _tries(A, B, pa, pb, Re, grid, half, search):
    """how many blocks tie_blocks would try (to read the share that matched)"""
    h, w = A["shape"]; n = 0
    jj, ii = np.meshgrid(np.arange(half + search, w - half - search, grid), np.arange(half + search, h - half - search, grid))
    p = np.stack([jj.ravel(), ii.ravel()], -1).astype(float)
    if not len(p): return 0
    q = M.map_to_canvas(B, M.canvas_to_map(A, p, pa, 0.0, Re), pb, 0.0, Re); hb, wb = B["shape"]
    ins = (q[:, 0] >= half + search) & (q[:, 0] < wb - half - search) & (q[:, 1] >= half + search) & (q[:, 1] < hb - half - search)
    okA = A["valid"][p[:, 1].astype(int), p[:, 0].astype(int)]
    okB = np.zeros(len(q), bool); okB[ins] = B["valid"][q[ins, 1].astype(int), q[ins, 0].astype(int)]
    return int((okA & okB).sum())


def pair_ties(A, B, pa, pb, Re=RE_UM, fine=False):
    kw = dict(grid=40, half=24, search=16) if fine else dict(grid=56, half=28, search=34)
    t = M.tie_blocks(A, B, pa, pb, Re=Re, **kw)
    t["tried"] = _tries(A, B, pa, pb, Re, **kw)
    return t


# ------------------------------------------------------------------------------------------------- the session
def _key(A, B):
    return f"{A['name']}|{B['name']}|{A['kind']}|{B['kind']}|{A['shape'][0]}x{A['shape'][1]}|{B['shape'][0]}x{B['shape'][1]}"


def register(fields, Re=RE_UM, log=print, cache=None):
    """cache: a dict of earlier pair results (by burst names, kinds and field sizes), read and added to: in quick
    mode only the pairs with the new burst are searched again"""
    names = [F["name"] for F in fields]; FF = {F["name"]: F for F in fields}; t0 = time.time()
    pairs = {}
    for a, b in itertools.combinations(names, 2):
        k = _key(FF[a], FF[b])
        if cache is not None and k in cache:
            rec = dict(cache[k]); rec["rel"] = np.asarray(rec["rel"], float); pairs[(a, b)] = rec
            log(f"  pair {a} | {b}: {'overlap' if rec['ok'] else 'no overlap'} ({rec['ties']} blocks; from the earlier search)"); continue
        pose, c = coarse_pair(FF[a], FF[b]); z = np.zeros(3)
        rec = dict(coarse=c, rel=pose, ok=False, ties=0)
        if c["overlap_share"] >= MIN_OVERLAP_SHARE and c["cc"] > 0.1:
            t = pair_ties(FF[a], FF[b], z, pose, Re); rec.update(ties=int(len(t["cc"])), tried=int(t["tried"]))
            rec["ok"] = bool(len(t["cc"]) >= MIN_TIES and len(t["cc"]) >= MIN_TIE_SHARE * max(t["tried"], 1))
            if rec["ok"]: rec["t"] = t
        pairs[(a, b)] = rec
        if cache is not None: cache[k] = {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in rec.items() if kk != "t"}
        log(f"  pair {a} | {b}: coarse cc {c['cc']:.2f} (margin {c['margin']:.2f}), overlap {100 * c['overlap_share']:.0f}%, "
            f"{rec['ties']}/{rec.get('tried', 0)} blocks agree -> {'overlap' if rec['ok'] else 'no overlap'}")
    # islands: connected components of the accepted pairs
    parent = {n: n for n in names}
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for (a, b), r in pairs.items():
        if r["ok"]: parent[find(a)] = find(b)
    groups = {}
    for n in names: groups.setdefault(find(n), []).append(n)
    islands = sorted(groups.values(), key=lambda g: (-len(g), g[0]))
    out = dict(names=names, Re=Re, pairs={f"{a}|{b}": {k: v for k, v in r.items() if k not in ("t", "rel")} | dict(rel=[float(x) for x in r["rel"]]) for (a, b), r in pairs.items()},
               islands=[], poses={})
    for isl in islands:
        res = solve_island([FF[n] for n in isl], {k: v for k, v in pairs.items() if k[0] in isl and k[1] in isl}, Re, log)
        out["islands"].append(res["info"]); out["poses"].update(res["poses"])
    out["t_s"] = time.time() - t0
    return out


def compose(pa, rel):
    """pose of B in the map from A's pose and B's pose relative to A (curvature left out: a start for the solve)"""
    return np.r_[pa[:2] + M.rot(-pa[2]) @ rel[:2], pa[2] + rel[2]]


def invert(rel):
    """A's pose relative to B from B's pose relative to A"""
    return np.r_[-(M.rot(rel[2]) @ rel[:2]), -rel[2]]


def solve_island(fields, pairs, Re, log=print):
    names = [F["name"] for F in fields]; FF = {F["name"]: F for F in fields}
    if len(names) == 1:
        return dict(poses={names[0]: np.zeros(3)}, info=dict(fields=names, root=names[0], pairs=0, ties=0, median_residual_px=None))
    links = {n: 0 for n in names}; ok = {k: r for k, r in pairs.items() if r["ok"]}
    for (a, b), r in ok.items(): links[a] += r["ties"]; links[b] += r["ties"]
    root = max(names, key=lambda n: links[n])
    # the tree of the strongest links (Prim), start poses composed along it
    poses = {root: np.zeros(3)}; left = set(names) - {root}
    while left:
        cand = []
        for (a, b), r in ok.items():
            if (a in poses) != (b in poses): cand.append((r["ties"], a, b, r))
        if not cand: break
        _, a, b, r = max(cand, key=lambda x: x[0]); rel = np.asarray(r["rel"], float)
        if a in poses: poses[b] = compose(poses[a], rel); left.discard(b)
        else: poses[a] = compose(poses[b], invert(rel)); left.discard(a)
    start = {n: p.copy() for n, p in poses.items()}; ties, res = {}, {}
    for rnd in range(2):
        tr = {}
        for a, b in itertools.combinations(names, 2):
            if overlap_px(FF[a], FF[b], poses[a], poses[b], Re) < 20000: continue
            t = pair_ties(FF[a], FF[b], poses[a], poses[b], Re, fine=rnd == 1)
            if len(t["cc"]) >= 6: tr[(a, b)] = t
        if not tr: break
        ties = tr; poses, res = M.solve_poses(fields, ties, poses, root, Re, prior=start)
        rr = np.concatenate([np.linalg.norm(r, axis=1) for r in res.values()])
        log(f"  island of {len(names)}: round {rnd}: {len(ties)} pairs, {len(rr)} blocks, median residual {np.median(rr):.2f} px, p90 {np.percentile(rr, 90):.2f} px")
    info = dict(fields=names, root=root, pairs=len(ties), ties=int(sum(len(t["cc"]) for t in ties.values())), median_residual_px=float(np.median(rr)) if ties else None,
                p90_residual_px=float(np.percentile(rr, 90)) if ties else None,
                pair_residual_px={f"{a}|{b}": float(np.median(np.linalg.norm(r, axis=1))) for (a, b), r in res.items()} if ties else {})
    return dict(poses=poses, info=info)

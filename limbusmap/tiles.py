"""Patches (tile x chunk, each in its own anchor frame) -> one field.

Every patch's frame is the sensor at its anchor fixation's reference frame r. One reference frame g is chosen (the
r most fitted frames hang on). The whole raw frame r is registered to the raw frame g (coarse phase correlation,
checked by the correlation of the two frames where they overlap, then ECC for the small rotation), or, where the eye
is too far from g, to a frame already placed; a patch whose frame cannot be placed is left out. That places the patch;
the field is then built up patch by patch, and a patch is merged only when its mean image matches the patches already
merged where they overlap (which also sets it on them, within 24 px); a local phase correlation of the patch's mean against frame g then removes what
is left (the tissue is not rigid over the whole field). Maps are warped once (cubic) and blended with feathered
weights times the number of frames; the frame stacks (residual video, stabilised frames) are moved by whole pixels
(no resampling of single frames). The residual video takes each pixel of each frame from the patch in which it lies
deepest; the display frames are blended with the feather weights.

A pixel is in the field when the merged residual video has data there in >= 60 % of the fitted frames (and >= 40):
limbus_fit's rule, applied to the merged count.
Writes DIR/field/: maps.npz (mean_od, residual_var_z, valid, count, mean8, quiet), hvp.npy (H, W, N float16; sample t =
raw frame span[0] + t, zeros where no data), stab8.npy (uint8 display frames, 0 = no data), merge.json.
Usage: merge.py DIR [--display | --no-display]   (DIR holds plan.json, raw.npy and patches/; --display: only the display
frames again; --no-display: no display frames, for a run that neither plays the burst back nor keeps its steps)

Ported from the whole-field playback prototype (merge.py); file-cache release through sysutil.py."""
import sys, os, json, time, glob, numpy as np, cv2

REG_CC = 0.3            # two raw frames are taken as registered from this correlation of their vessel-scale structure up
VERIFY_CC, VERIFY_PX = 0.45, 24       # a patch is merged when its mean matches the patches already merged this well, within this shift
MIN_COVER, FEATHER, EDGE = 0.6, 48.0, 2          # EDGE: the outer ring of a patch is not used (its frames end there)


from .sysutil import release, madvise_dontneed


def band(a, s0=1.5, s1=6.0):
    L = np.log(np.maximum(np.asarray(a, np.float32), 1.0)); return cv2.GaussianBlur(L, (0, 0), s0) - cv2.GaussianBlur(L, (0, 0), s1)


def coarse(a):
    """vessel-scale structure of a raw frame at half size (robust to blur and noise): what two frames are compared on"""
    L = np.log(np.maximum(np.asarray(a, np.float32), 1.0)); return cv2.resize(cv2.GaussianBlur(L, (0, 0), 3.0) - cv2.GaussianBlur(L, (0, 0), 12.0), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)


def overlap_cc(ca, cb, M):
    """correlation of frame a (moved by M, full-size px) with frame b where a covers b, and the share of b it covers"""
    h, w = cb.shape; Mh = M.astype(np.float32).copy(); Mh[:, 2] *= 0.5
    wa = cv2.warpAffine(ca, Mh, (w, h), flags=cv2.INTER_LINEAR); ok = cv2.erode(cv2.warpAffine(np.ones_like(ca), Mh, (w, h), flags=cv2.INTER_NEAREST), np.ones((9, 9), np.uint8)) > 0.5
    if ok.mean() < 0.08: return float("nan"), float(ok.mean())
    return float(np.corrcoef(wa[ok], cb[ok])[0, 1]), float(ok.mean())


def reg_pair(fa, fb, coarse_only=False):
    """Euclidean M (2x3): a point x of raw frame a lies at M [x, 1] in raw frame b. fa, fb: dict(c=coarse(frame),
    f=band(frame)). Coarse phase correlation for the shift (the eye may have moved by hundreds of pixels), checked by
    the correlation of the two frames where they overlap; then ECC on the fine detail for the small rotation.
    Returns M, ok, info."""
    q = lambda c: cv2.resize(c, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA); qa, qb = q(fa["c"]), q(fb["c"])
    (dx, dy), resp = cv2.phaseCorrelate(qa, qb, cv2.createHanningWindow(qa.shape[::-1], cv2.CV_32F)); dx *= 4; dy *= 4
    M = np.array([[1, 0, dx], [0, 1, dy]], np.float64); cc, share = overlap_cc(fa["c"], fb["c"], M); info = dict(resp=float(resp), cc=cc, share=share, ecc=float("nan"))
    if not np.isfinite(cc) or cc < REG_CC: return M, False, info
    if coarse_only: return M, True, info
    try:
        s = 0.5; ta = cv2.resize(fa["f"], None, fx=s, fy=s, interpolation=cv2.INTER_AREA); tb = cv2.resize(fb["f"], None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        W0 = np.array([[1, 0, dx * s], [0, 1, dy * s]], np.float32)       # ECC: template(x) ~ input(W x); template = a, input = b
        ecc, W1 = cv2.findTransformECC(ta, tb, W0, cv2.MOTION_EUCLIDEAN, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-6), None, 5)
        M2 = W1.astype(np.float64); M2[:, 2] /= s; c2, sh2 = overlap_cc(fa["c"], fb["c"], M2)
        if np.hypot(M2[0, 2] - dx, M2[1, 2] - dy) < 12 and abs(np.degrees(np.arctan2(M2[1, 0], M2[0, 0]))) < 3 and np.isfinite(c2) and c2 >= cc - 0.02: M = M2; info.update(cc=c2, share=sh2, ecc=float(ecc))
    except cv2.error: pass
    return M, True, info


def compose(A, B):
    """x -> A(B(x)) for 2x3 maps"""
    return np.hstack([A[:, :2] @ B[:, :2], (A[:, :2] @ B[:, 2] + A[:, 2])[:, None]])


def seen_enough(count, nsel):
    """limbus_fit's rule for a pixel of the field: the residual video has data there in >= 60 % of the nsel fitted frames,
    and in >= 40 of them or 80 %."""
    return (nsel > 0) & (count >= MIN_COVER * nsel) & (count >= np.minimum(40, 0.8 * nsel))


def close_field(valid, okm, count):
    """Gaps in the field up to 8 px wide whose pixels have data in 40 frames or more are closed (the eye carries a strip
    of tissue out of one tile's frame while the next tile's frame has not reached it); okm: where the background fit holds."""
    from scipy import ndimage as ndi
    return valid | (ndi.binary_closing(valid, np.ones((9, 9), bool)) & okm & (count >= 40))


def variance_z(V, valid, quiet):
    """The residual variance V in noise units: its log, less the median over the quiet pixels of the field, over their
    robust spread (all pixels of the field when fewer than 100 are quiet); 0 outside the field."""
    lv = np.log(V + 1e-12); q = valid & quiet
    if q.sum() < 100: q = valid
    if not valid.any(): return np.zeros(V.shape, np.float32)
    med = np.median(lv[q]); mad = 1.4826 * np.median(np.abs(lv[q] - med)) + 1e-9
    return np.where(valid, (lv - med) / mad, 0).astype(np.float32)


def main():
    d = sys.argv[1]; t0 = time.time(); plan = json.load(open(d + "/plan.json")); s0, s1 = plan["span"]; N = s1 - s0
    raw = np.load(d + "/raw.npy", mmap_mode="r"); H, W = raw.shape[1:]
    P = []
    for ci, (c0, c1) in enumerate(plan["chunks"]):
        for ti, tile in enumerate(plan["tiles"]):
            pd = f"{d}/patches/c{ci}_t{ti:02d}"
            if not os.path.exists(pd + "/meta.json"): continue
            m = json.load(open(pd + "/meta.json"))
            if not m.get("ok"): continue
            P.append(dict(dir=pd, ci=ci, ti=ti, tile=tile, f0=c0 - s0, meta=m, r=c0 - s0 + m["ref_raw"][m["anchor"]], nsel=len(m["sel"])))
    log = dict(patches=len(P), patches_planned=len(plan["chunks"]) * len(plan["tiles"]))
    if not P: json.dump(dict(log, ok=False, why="no patch came through the preprocessing"), open(d + "/merge.json", "w")); print("merge: no patches"); return
    # which reference frames show the same tissue? Every pair is tried at the coarse level (shift by phase correlation,
    # accepted when the two frames then correlate where they overlap). The frames fall into groups; the group that
    # carries the most fitted frames is kept, the frame g that most of them are directly linked to and lie closest to is the reference,
    # and every other frame of the group is registered to g, or to a frame already placed when it does not reach g.
    wr = {}
    for p in P: wr[p["r"]] = wr.get(p["r"], 0) + p["nsel"]
    rs = sorted(wr); fr = {}
    def feat(r):
        if r not in fr: fr[r] = dict(c=coarse(raw[r]))
        if "f" not in fr[r]: fr[r]["f"] = None
        return fr[r]
    def fine(r):
        if feat(r)["f"] is None: fr[r]["f"] = band(raw[r])
        return fr[r]
    link = {r: set() for r in rs}; far = {}
    for i, r in enumerate(rs):
        for q in rs[i + 1:]:
            M, ok, _ = reg_pair(feat(r), feat(q), coarse_only=True)
            if ok: link[r].add(q); link[q].add(r); far[(r, q)] = far[(q, r)] = float(np.hypot(M[0, 2], M[1, 2]))
    comp = {}; groups = []
    for r in rs:
        if r in comp: continue
        grp = [r]; comp[r] = len(groups); stack = [r]
        while stack:
            for q in link[stack.pop()]:
                if q not in comp: comp[q] = len(groups); grp.append(q); stack.append(q)
        groups.append(grp)
    grp = max(groups, key=lambda gr: sum(wr[r] for r in gr)); deg = {r: wr[r] + sum(wr[q] for q in link[r]) for r in grp}
    # among the frames linked to (nearly) the most fitted frames: the one the others lie closest to (least resampling)
    g = min((r for r in grp if deg[r] >= 0.9 * max(deg.values())), key=lambda r: sum(wr[q] * far[(r, q)] for q in link[r]) / max(sum(wr[q] for q in link[r]), 1))
    bg = fine(g)["f"]; reg = {g: (np.array([[1, 0, 0], [0, 1, 0]], np.float64), dict(resp=1.0, cc=1.0, share=1.0, ecc=1.0, via=int(g)))}
    front = [g]
    while front:
        nxt = []
        for q in front:
            for r in sorted(link[q], key=lambda r: abs(r - q)):
                if r in reg: continue
                M, ok, info = reg_pair(fine(r), fine(q))
                if ok: reg[r] = (compose(reg[q][0], M), dict(info, via=int(q))); nxt.append(r)
        front = nxt
    log["groups"] = [dict(frames=len(gr), fitted=int(sum(wr[r] for r in gr))) for gr in sorted(groups, key=lambda gr: -sum(wr[r] for r in gr))]
    lost = [p for p in P if p["r"] not in reg]; P = [p for p in P if p["r"] in reg]
    log.update(patches=len(P), not_placed=[dict(ci=p["ci"], ti=p["ti"], nsel=p["nsel"]) for p in lost])
    if not P: json.dump(dict(log, ok=False, why="no patch could be placed"), open(d + "/merge.json", "w")); print("merge: nothing placed"); return
    # place the patches: patch (u, v) -> sensor at r (u + x0, v + y0) -> frame g
    for p in P:
        y0, x0, h, w = p["tile"]; M, ri = reg[p["r"]]; A = M.copy(); A[:, 2] += M[:, :2] @ np.array([x0, y0], float)
        z = np.load(p["dir"] + "/maps.npz"); p["z"] = {k: z[k] for k in z.files}; ms = p["z"]["mean_stab"]
        # local refinement against frame g inside the patch's footprint
        c = A @ np.array([w / 2, h / 2, 1.0]); cx, cy = int(round(c[0] - w / 2)), int(round(c[1] - h / 2))
        Ar = A.copy(); Ar[:, 2] -= (cx, cy)
        bp = cv2.warpAffine(band(np.where(ms > 0, ms, np.median(ms[ms > 0]) if (ms > 0).any() else 1.0)), Ar.astype(np.float32), (w, h), flags=cv2.INTER_LINEAR)
        ref = np.zeros((h, w), np.float32); ya, yb, xa, xb = max(cy, 0), min(cy + h, H), max(cx, 0), min(cx + w, W); loc = (0.0, 0.0, 0.0)
        if yb - ya > 64 and xb - xa > 64:
            ref[ya - cy:yb - cy, xa - cx:xb - cx] = bg[ya:yb, xa:xb]; msk = np.zeros((h, w), np.float32); msk[ya - cy:yb - cy, xa - cx:xb - cx] = 1
            win = cv2.createHanningWindow((w, h), cv2.CV_32F) * msk
            (dx, dy), r2 = cv2.phaseCorrelate(bp * msk, ref, win)
            if np.hypot(dx, dy) < 6 and r2 > 0.03: A[:, 2] += (dx, dy); loc = (float(dx), float(dy), float(r2))
        p["A"] = A; p["reg"] = dict(r=int(p["r"]), resp=ri["resp"], cc=ri["cc"], ecc=ri["ecc"], via=ri["via"], rot_deg=float(np.degrees(np.arctan2(M[1, 0], M[0, 0]))), shift=[float(M[0, 2]), float(M[1, 2])], local=loc)
    # Does every patch really show what its neighbours show? Two raw frames at different focus correlate weakly even when
    # they are registered, and a weak match can be a wrong one. So the field is built up patch by patch, starting from
    # the one with the most fitted frames on the reference frame: a patch is taken in when the vessel-scale structure
    # of its mean image matches what is already there (correlation >= VERIFY_CC where they overlap, after a shift of at
    # most VERIFY_PX found in the same step, which also sets the patch on its neighbours); a patch that does not match,
    # or that touches nothing that was taken in, is left out.
    cor = np.vstack([(p["A"] @ np.array([[0, 0, 1], [p["tile"][3], 0, 1], [0, p["tile"][2], 1], [p["tile"][3], p["tile"][2], 1]], float).T).T for p in P])
    vx, vy = np.floor(cor.min(0)).astype(int) - VERIFY_PX - 2; Wv, Hv_ = (np.ceil(cor.max(0)).astype(int) - (vx, vy) + VERIFY_PX + 3)
    def vband(p):
        ms = p["z"]["mean_stab"]; m = (ms > 0).astype(np.float32); L = np.log(np.maximum(ms, 1.0)) * m
        nb = lambda sg: cv2.GaussianBlur(L, (0, 0), sg) / np.maximum(cv2.GaussianBlur(m, (0, 0), sg), 1e-3)
        A = p["A"].copy(); A[:, 2] -= (vx, vy); wa = lambda a: cv2.warpAffine(np.asarray(a, np.float32), A.astype(np.float32), (int(Wv), int(Hv_)), flags=cv2.INTER_LINEAR, borderValue=0)
        return wa(nb(3.0) - nb(12.0)), wa(cv2.erode(m.astype(np.uint8), np.ones((13, 13), np.uint8))) > 0.999
    mb = np.zeros((Hv_, Wv), np.float32); mw = np.zeros((Hv_, Wv), np.float32); first = max((p for p in P if p["r"] == g), key=lambda p: p["nsel"])
    for p in P: p["vb"], p["vm"] = vband(p); p["ver"] = None
    def take(p, dx=0, dy=0):
        b_, m_ = (np.roll(p["vb"], (dy, dx), (0, 1)), np.roll(p["vm"], (dy, dx), (0, 1))) if (dx or dy) else (p["vb"], p["vm"])
        mb[m_] += b_[m_]; mw[m_] += 1; p["A"][:, 2] += (dx, dy)
    take(first); first["ver"] = dict(cc=1.0, shift=[0, 0], px=0); left = [p for p in P if p is not first]; rejected = []
    def match(p, shifts):
        best = (-2.0, 0, 0, 0); ys, xs = np.where(p["vm"]); y0, y1, x0, x1 = ys.min() - VERIFY_PX, ys.max() + VERIFY_PX + 1, xs.min() - VERIFY_PX, xs.max() + VERIFY_PX + 1
        y0, x0 = max(y0, VERIFY_PX), max(x0, VERIFY_PX); y1, x1 = min(y1, Hv_ - VERIFY_PX), min(x1, Wv - VERIFY_PX)
        ref = np.where(mw[y0:y1, x0:x1] > 0, mb[y0:y1, x0:x1] / np.maximum(mw[y0:y1, x0:x1], 1), 0); rm = mw[y0:y1, x0:x1] > 0
        for dx, dy in shifts:
            cm = p["vm"][y0 - dy:y1 - dy, x0 - dx:x1 - dx] & rm; n = int(cm.sum())
            if n < 6000: continue
            c = float(np.corrcoef(p["vb"][y0 - dy:y1 - dy, x0 - dx:x1 - dx][cm], ref[cm])[0, 1])
            if c > best[0]: best = (c, dx, dy, n)
        return best
    while left:
        cand = [(int((p["vm"] & (mw > 0)).sum()), i) for i, p in enumerate(left)]; n, i = max(cand)
        if n < 6000: break                                         # nothing left that touches the field
        p = left.pop(i); c, dx, dy, npx = match(p, [(a_, b_) for a_ in range(-VERIFY_PX, VERIFY_PX + 1, 4) for b_ in range(-VERIFY_PX, VERIFY_PX + 1, 4)])
        if c > -2: c, dx, dy, npx = max(match(p, [(dx + a_, dy + b_) for a_ in range(-3, 4) for b_ in range(-3, 4) if abs(dx + a_) <= VERIFY_PX and abs(dy + b_) <= VERIFY_PX]), (c, dx, dy, npx))
        p["ver"] = dict(cc=c, shift=[int(dx), int(dy)], px=int(npx))
        if c >= VERIFY_CC and max(abs(dx), abs(dy)) < VERIFY_PX: take(p, dx, dy)          # a best match at the edge of the search is not a match
        else: rejected.append(p)
    rejected += left; kept = [p for p in P if p["ver"] is not None and p not in rejected]
    log.update(patches=len(kept), not_matching=[dict(ci=p["ci"], ti=p["ti"], nsel=p["nsel"], cc=(p["ver"] or {}).get("cc"), touches=p["ver"] is not None) for p in rejected])
    P = kept
    for p in P: del p["vb"], p["vm"]
    del mb, mw
    # canvas
    cor = np.vstack([(p["A"] @ np.array([[0, 0, 1], [p["tile"][3], 0, 1], [0, p["tile"][2], 1], [p["tile"][3], p["tile"][2], 1]], float).T).T for p in P])
    ox, oy = np.floor(cor.min(0)).astype(int); Wc, Hc = (np.ceil(cor.max(0)).astype(int) - (ox, oy) + 1); Wc += Wc % 2; Hc += Hc % 2
    acc = {k: np.zeros((Hc, Wc), np.float64) for k in ("od", "den", "sumsq", "cnt", "ok", "quiet", "stab", "wst")}
    for p in P:
        y0, x0, h, w = p["tile"]; A = p["A"].copy(); A[:, 2] -= (ox, oy); p["Ac"] = A; z = p["z"]; cnt = z["count"].astype(np.float32)
        vv, uu = np.mgrid[0:h, 0:w]; wgt = np.clip((np.minimum(np.minimum(uu, w - 1 - uu), np.minimum(vv, h - 1 - vv)) - EDGE) / FEATHER, 0, 1.0).astype(np.float32); p["wgt"] = wgt
        wa = lambda a, fl=cv2.INTER_LINEAR: cv2.warpAffine(np.asarray(a, np.float32), A.astype(np.float32), (int(Wc), int(Hc)), flags=fl, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        has = ((cnt > 0) & (wgt > 0)).astype(np.float32); od = z["sum_od"] / np.maximum(cnt, 1)
        wc = wa(wgt * cnt); wh = wa(has) > 0.999                         # only where the cubic warp has data all round
        wc = np.where(wh, wc, 0)
        acc["od"] += wc * wa(od, cv2.INTER_CUBIC); acc["den"] += wc
        ww = np.where(wh, wa(wgt), 0); acc["sumsq"] += ww * wa(z["sumsq"]); acc["cnt"] += ww * wa(cnt)
        acc["ok"] += wc * wa(z["fit_ok"].astype(np.float32)); acc["quiet"] += wc * wa(z["quiet"].astype(np.float32))
        acc["stab"] += wc * wa(z["mean_stab"], cv2.INTER_CUBIC); acc["wst"] += wc
        # whole-pixel placement of the stacks: the patch centre is exact, the rotation is left out
        c = A @ np.array([w / 2, h / 2, 1.0]); p["ix"], p["iy"] = int(round(c[0] - w / 2)), int(round(c[1] - h / 2))
        p["rot_err_px"] = float(np.hypot(*((A[:, :2] - np.eye(2)) @ np.array([w / 2, h / 2]))))
    den = np.maximum(acc["den"], 1e-9); mean_od = (acc["od"] / den).astype(np.float32); V = acc["sumsq"] / np.maximum(acc["cnt"], 1e-9)
    okm = (acc["ok"] / den >= 0.5) & (acc["den"] > 0); quiet = (acc["quiet"] / den >= 0.5) & (acc["den"] > 0)
    mean_stab = acc["stab"] / np.maximum(acc["wst"], 1e-9)
    # one illumination map for the whole field (the display frames are the stabilised frames over it)
    il = np.maximum(cv2.GaussianBlur(mean_stab.astype(np.float32), (0, 0), 48) / np.maximum(cv2.GaussianBlur((mean_stab > 0).astype(np.float32), (0, 0), 48), 1e-3), 1.0)
    # frame stacks
    os.makedirs(d + "/field", exist_ok=True)
    only_display = "--display" in sys.argv                   # only the display frames again (same placement): the maps and the residual video stay
    display = only_display or "--no-display" not in sys.argv  # --no-display: no display frames (nothing reads them without a playback or the steps)
    hv = None if only_display else np.lib.format.open_memmap(d + "/field/hv.npy", mode="w+", dtype=np.float16, shape=(N, int(Hc), int(Wc)))
    st = np.lib.format.open_memmap(d + "/field/stab8.npy", mode="w+", dtype=np.uint8, shape=(N, int(Hc), int(Wc))) if display else None
    nch = len(plan["chunks"]); union = np.zeros((nch, Hc, Wc), np.int32); chunk_of = np.searchsorted([c1 - s0 for c0, c1 in plan["chunks"]], np.arange(N), side="right"); fitted = np.zeros(N, bool); shown = np.zeros(N, np.float32)
    for p in P:
        m = p["meta"]; p["hvm"] = None if only_display else np.load(p["dir"] + "/hv.npy", mmap_mode="r"); p["stm"] = np.load(p["dir"] + "/stab.npy", mmap_mode="r") if display else None
        gt = np.asarray(m["gated"]) + p["f0"]; sel = np.asarray(m["sel"], int)
        p["t_stab"] = {int(t): j for j, t in enumerate(gt)}; p["t_hv"] = {int(gt[j]): k for k, j in enumerate(sel)}
        y0, x0, h, w = p["tile"]; ya, yb, xa, xb = max(p["iy"], 0), min(p["iy"] + h, Hc), max(p["ix"], 0), min(p["ix"] + w, Wc)
        p["dst"] = (slice(ya, yb), slice(xa, xb)); p["src"] = (slice(ya - p["iy"], yb - p["iy"]), slice(xa - p["ix"], xb - p["ix"]))
        # a patch whose rotation moves its corners by more than a pixel is resampled frame by frame instead
        p["Aw"] = (p["Ac"] - np.array([[0, 0, p["ix"]], [0, 0, p["iy"]]])).astype(np.float32) if p["rot_err_px"] > 1.0 else None
        if p["Aw"] is not None: p["wgt"] = cv2.warpAffine(p["wgt"], p["Aw"], (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    def frame(p, a):
        if p["Aw"] is None: return a
        h, w = a.shape; a = np.asarray(a, np.float32); ok = cv2.warpAffine((a != 0).astype(np.float32), p["Aw"], (w, h), flags=cv2.INTER_LINEAR, borderValue=0) > 0.999
        return np.where(ok, cv2.warpAffine(a, p["Aw"], (w, h), flags=cv2.INTER_LINEAR, borderValue=0), 0)
    nt = {ci: sum(1 for p in P if p["ci"] == ci) for ci in set(p["ci"] for p in P)}
    for p in P: p["msw"] = np.asarray(frame(p, p["z"]["mean_stab"]), np.float32) if display else None      # the patch's mean in the frames' geometry: the level every frame is shown at
    K3 = np.ones((3, 3), np.uint8)       # the stabilised frames carry a pixel blended with the empty outside at their data edge: two pixels are taken off for display
    for t in range(N):
        bh = np.zeros((Hc, Wc), np.float32); fh = np.zeros((Hc, Wc), np.float16); nh = ns = 0; nci = 1
        if display: num = np.zeros((Hc, Wc), np.float32); den = np.zeros((Hc, Wc), np.float32)
        for p in P:
            ds, sr = p["dst"], p["src"]
            if t in p["t_hv"] and not only_display:
                a = frame(p, p["hvm"][p["t_hv"][t]])[sr]; wg = np.where(a != 0, p["wgt"][sr], 0); mk = wg > bh[ds]
                fh[ds][mk] = a[mk]; bh[ds][mk] = wg[mk]; nh += 1
            if t in p["t_stab"] and not display: ns += 1; nci = nt[p["ci"]]
            elif t in p["t_stab"]:
                # display: the tiles are blended with their feather weights, so that no seam shows (the residual
                # video above is not blended: each pixel comes from one tile, its noise untouched)
                a = frame(p, p["stm"][p["t_stab"][t]])[sr]; wg = np.where(cv2.erode((a > 0).astype(np.uint8), K3, iterations=2) > 0, p["wgt"][sr], 0)
                ok = wg > 0
                if ok.any():                                       # exposure and gain drift over a burst, and each tile drops its own frames: every tile frame is shown at the level of its tile's mean
                    lv = float(np.median(a[ok][::5])); a = a * (float(np.median(p["msw"][sr][ok][::5])) / lv if lv > 0 else 1.0)
                num[ds] += wg * a; den[ds] += wg; ns += 1; nci = nt[p["ci"]]
        if display:
            st[t] = np.where(den > 0, np.clip((num / np.maximum(den, 1e-6) / il - 0.5) / 0.65, 0, 1) * 254 + 1, 0).astype(np.uint8)
            if t % 32 == 31: release(st)
        if only_display: continue
        hv[t] = fh
        if t % 32 == 31: release(hv)
        if nh: union[min(chunk_of[t], nch - 1)] += fh != 0; fitted[t] = True
        shown[t] = ns / nci
    if display: st.flush()
    if only_display: print("merge: display frames written again", d, f"{time.time() - t0:.0f} s", flush=True); return
    hv.flush(); nfit = int(fitted.sum())
    # the residual video again with each pixel's time series in one piece (H, W, T): reading it along a vessel then
    # touches only the vessel's pixels instead of every frame's page
    hp = np.lib.format.open_memmap(d + "/field/hvp.npy", mode="w+", dtype=np.float16, shape=(int(Hc), int(Wc), N))
    for y in range(0, int(Hc), 64): hp[y:y + 64] = np.asarray(hv[:, y:y + 64]).transpose(1, 2, 0); release(hp); madvise_dontneed(hv)       # 4: MADV_DONTNEED
    hp.flush(); del hp, hv; os.remove(d + "/field/hv.npy")
    # the field: limbus_fit's rule (data in >= 60 % of the fitted frames, and >= 40 of them or 80 %) per chunk, against
    # the fitted frames of the tile the pixel lies deepest in (each tile drops its own blurred frames); a pixel is in
    # when one chunk passes. Gaps up to 8 px wide that have 40 frames or more are closed (the eye carries a strip of
    # tissue out of one tile's frame while the next tile's frame has not reached it).
    valid = np.zeros((Hc, Wc), bool)
    for ci in range(nch):
        nloc = np.zeros((Hc, Wc), np.float32); bw = np.zeros((Hc, Wc), np.float32)
        for p in P:
            if p["ci"] != ci: continue
            ds, sr = p["dst"], p["src"]; mk = p["wgt"][sr] > bw[ds]; nloc[ds][mk] = p["nsel"]; bw[ds][mk] = p["wgt"][sr][mk]
        valid |= seen_enough(union[ci], nloc)
    union = union.sum(0); valid = close_field(valid & okm, okm, union)
    Vz = variance_z(V, valid, quiet)
    mean8 = np.where(mean_stab > 0, np.clip((mean_stab / il - 0.5) / 0.65, 0, 1) * 254 + 1, 0).astype(np.uint8)
    # seams: what is left between two patches where they overlap (blocks of about 96 px, each block's shift by
    # normalised cross-correlation within +-4 px; blocks with a clear peak only)
    seam = []
    for i, a in enumerate(P):
        for b in P[i + 1:]:
            ya, yb = max(a["dst"][0].start, b["dst"][0].start), min(a["dst"][0].stop, b["dst"][0].stop); xa, xb = max(a["dst"][1].start, b["dst"][1].start), min(a["dst"][1].stop, b["dst"][1].stop)
            if yb - ya < 56 or xb - xa < 56: continue
            def cut(p):
                M = (p["Ac"] - np.array([[0, 0, xa], [0, 0, ya]])).astype(np.float32); ms = p["z"]["mean_stab"]
                ok = cv2.warpAffine((ms > 0).astype(np.float32), M, (xb - xa, yb - ya), flags=cv2.INTER_LINEAR) > 0.999
                return cv2.warpAffine(band(np.maximum(ms, 1.0)), M, (xb - xa, yb - ya), flags=cv2.INTER_LINEAR), ok
            (ia, oa), (ib, ob) = cut(a), cut(b); ok = oa & ob
            for by in range(0, yb - ya - 55, 96):
                for bx in range(0, xb - xa - 55, 96):
                    sl = (slice(by, min(by + 96, yb - ya)), slice(bx, min(bx + 96, xb - xa)))
                    if ok[sl].mean() < 0.98 or ia[sl].std() < 1e-4: continue
                    r = cv2.matchTemplate(ia[sl], np.ascontiguousarray(ib[sl][4:-4, 4:-4]), cv2.TM_CCOEFF_NORMED); _, mx, _, (px, py) = cv2.minMaxLoc(r)
                    if mx < 0.6 or px in (0, 8) or py in (0, 8): continue
                    sub = lambda m1, c, p1: 0.5 * (m1 - p1) / (m1 - 2 * c + p1 - 1e-12)
                    seam.append(float(np.hypot(px - 4 + sub(r[py, px - 1], mx, r[py, px + 1]), py - 4 + sub(r[py - 1, px], mx, r[py + 1, px]))))
    np.savez_compressed(d + "/field/maps.npz", mean_od=np.where(valid, mean_od, 0).astype(np.float32), residual_var_z=Vz, valid=valid, count=union.astype(np.uint16), mean8=mean8, quiet=quiet,
                        covered=acc["den"] > 0)
    log.update(ok=bool(valid.any()), ref=int(g + s0), canvas=[int(Hc), int(Wc)], origin=[int(oy), int(ox)], frames=N, frames_fitted=nfit, frames_shown=int((shown >= 0.5).sum()), shown=[float(v) for v in shown],
               valid_px=int(valid.sum()), valid_share_of_sensor=float(valid.sum() / (H * W)), seam_px=dict(n=len(seam), median=float(np.median(seam)) if seam else None, p90=float(np.percentile(seam, 90)) if seam else None),
               patches_detail=[dict(ci=p["ci"], ti=p["ti"], A=p["Ac"].tolist(), nsel=p["nsel"], verify=p["ver"], n_gated=p["meta"]["n_gated"], fixations=p["meta"]["fix_lengths"], rot_err_px=p["rot_err_px"], **p["reg"]) for p in P], t_s=time.time() - t0)
    json.dump(log, open(d + "/merge.json", "w"), indent=1)
    print("merge", d, {k: log[k] for k in ("patches", "patches_planned", "canvas", "frames", "frames_fitted", "frames_shown", "valid_share_of_sensor", "seam_px")}, f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()

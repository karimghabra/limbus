"""Large-area map from the fixations of one exam: geometry, loading, registration.

Each fixation is a view of the globe with the camera's axis through one tissue point. With the surface unrolled
around that point (arc lengths; the twin's own convention), a tissue point at offset u from the axis point and depth z
below the surface is imaged at

    X = u (Re - z) sin(|u| / Re) / |u|            (µm in the image plane, Re the globe's radius)

so a field is not a rigid copy of the map: it is compressed towards its ends (sin), and structures at depth z are
drawn (1 - z / Re) closer to the axis. Two fields whose axis points are B apart therefore disagree about a structure
at depth z by B z / Re along the line joining them: parallax. A field's pose is three numbers: the tissue point under
the axis (cx, cy) and the image rotation phi.

    canvas_to_map(F, p, pose, z)   canvas pixels of field F -> map pixels (tissue µm / UM), for structures at depth z
    map_to_canvas(F, m, pose, z)   the inverse

The map is in tissue coordinates up to the unknown depth of the layer the registration locks on (see mosaic_run.py).

Ported from the virtual-exam large-area map prototype (mosaic.py), unchanged."""
import os, json, pickle, math
import numpy as np, cv2
from scipy.optimize import least_squares

UM = 3.26
RE_UM = 12500.0          # the globe's radius assumed by the mapping (the twin's own value; see the sensitivity run)


def rot(phi):
    c, s = math.cos(phi), math.sin(phi)
    return np.array([[c, -s], [s, c]])


def canvas_to_map(F, p, pose, z=0.0, Re=RE_UM, axis=None):
    cx, cy, phi = pose; ax = F["axis"] if axis is None else axis
    X = (np.asarray(p, float) - ax) @ rot(-phi).T * UM
    n = np.linalg.norm(X, axis=-1); z = np.broadcast_to(np.asarray(z, float), n.shape)
    th = np.arcsin(np.clip(n / (Re - z), 0, 0.999)); k = np.where(n > 1e-9, Re * th / np.maximum(n, 1e-9), Re / (Re - z))
    return (np.array([cx, cy]) + X * k[..., None]) / UM


def map_to_canvas(F, m, pose, z=0.0, Re=RE_UM, axis=None):
    cx, cy, phi = pose; ax = F["axis"] if axis is None else axis
    u = np.asarray(m, float) * UM - np.array([cx, cy]); r = np.linalg.norm(u, axis=-1); z = np.broadcast_to(np.asarray(z, float), r.shape)
    k = np.where(r > 1e-9, (Re - z) * np.sin(r / Re) / np.maximum(r, 1e-9), (Re - z) / Re)
    return (u * k[..., None]) @ rot(phi).T / UM + ax


def band(od, valid, s0=2.0, s1=10.0):
    """vessel-scale structure of a mean optical-density image, with the no-data area left out of the blurs"""
    m = valid.astype(np.float32); a = np.where(valid, od, 0).astype(np.float32)
    nb = lambda sg: cv2.GaussianBlur(a, (0, 0), sg) / np.maximum(cv2.GaussianBlur(m, (0, 0), sg), 1e-3)
    return np.where(valid, nb(s0) - nb(s1), 0).astype(np.float32)


def thin_band(F, wide_um=30.0, grow_px=4.0):
    """The field's vessel-scale structure with the wide vessels (fitted diameter wide_um and up) taken out, and the
    mask of what is left. Ties between fields are matched on this: the wide vessels lie deep, the fine network
    shallow, and a pair of fields whose overlap happens to hold a trunk would otherwise lock on the trunk's depth
    while the next pair locks on the fine network's (their parallax differs), leaving the pairs at odds."""
    wide = np.zeros(F["shape"], np.uint8)
    for v in F.get("V", []):
        if not (float(v.get("d_um", 0.0)) >= wide_um): continue
        P = np.round(np.asarray(v["path"], float)).astype(np.int32); r = float(np.median(v["r"])) + grow_px
        cv2.polylines(wide, [P.reshape(-1, 1, 2)], False, 1, int(round(2 * r)) + 1)
    ok = F["valid"] & (wide == 0)
    return np.where(ok, F["band"], 0).astype(np.float32), ok


def pose_matrix(cam, k, W, H):
    r = float(cam["rotation_rad"][k]); c = np.array([W / 2, H / 2])
    return r, c + np.array([cam["dx_px"][k], cam["dy_px"][k]])


def load_field(pipe_b, bursts, name, entry=None, with_truth=True):
    """One fixation's fitted field. name: exam_01 ...; entry: its record in exam.json."""
    d = f"{pipe_b}/{name}"; m = np.load(d + "/field/maps.npz"); mj = json.load(open(d + "/merge.json")); fj = json.load(open(d + "/fit.json"))
    man = json.load(open(f"{bursts}/burst_{name}/manifest.json"))["acquisition_requested"]; W, H = man["width"], man["height"]
    oy, ox = mj["origin"]; valid = m["valid"].astype(bool)
    F = dict(name=name, dir=d, od=m["mean_od"], valid=valid, mean8=m["mean8"], band=band(m["mean_od"], valid), shape=valid.shape, origin=(ox, oy), ref=int(mj["ref"]),
             axis=np.array([W / 2 - ox, H / 2 - oy], float), raw_size=(W, H), fit=fj, merge=mj, entry=entry)
    if fj.get("ok"):
        F["V"] = pickle.load(open(d + "/fit/vessels.pkl", "rb")); F["R"] = pickle.load(open(d + "/fit/resolved.pkl", "rb"))
    F["band_thin"], F["thin_ok"] = thin_band(F)
    if entry is not None:
        F["pose0"] = np.array([entry["target_um"][0], entry["target_um"][1], 0.0])          # what the operator knows: the target
    if with_truth:
        tdir = f"{bursts}/burst_{name}_truth"; cam = np.load(tdir + "/camera.npz"); st = json.load(open(f"{bursts}/burst_{name}/settings.json"))
        phi, ax = pose_matrix(cam, F["ref"], W, H); fov = st["fov_um"]
        F["true_axis"] = ax - np.array([ox, oy], float)
        F["true_pose"] = np.array([0.5 * (fov[0] + fov[1]), 0.5 * (fov[2] + fov[3]), phi])     # tissue µm in the patient's own coordinates
        F["truth_dir"] = tdir; F["cam"] = {k: cam[k] for k in ("dx_px", "dy_px", "rotation_rad", "focus_um", "blink_closure", "saccade_frames", "microsaccade_frames", "blink_start_frames")}
    return F


# ------------------------------------------------------------------------------------------ pairwise: coarse
def render_to_map(F, img, pose, origin, shape, scale=1.0, z=0.0, Re=RE_UM, interp=cv2.INTER_LINEAR, border=0.0):
    """img (field canvas) resampled onto a map grid: map pixel (i, j) is the map point origin + (j, i) / scale."""
    h, w = shape; jj, ii = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    m = np.stack([origin[0] + jj / scale, origin[1] + ii / scale], -1)
    p = map_to_canvas(F, m, pose, z, Re).astype(np.float32)
    return cv2.remap(np.asarray(img, np.float32), p[..., 0], p[..., 1], interp, borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def masked_ncc(a, ma, b, mb, max_shift, min_px):
    """Normalised correlation of b against a for every shift of b within +-max_shift (pixels), counting only pixels
    where both have data. Returns the correlation surface (2 max_shift + 1 square; entry [dy + S, dx + S]: b moved by
    (dx, dy)) and the overlap counts."""
    S = int(max_shift); h, w = a.shape; fh, fw = cv2.getOptimalDFTSize(h + 2 * S), cv2.getOptimalDFTSize(w + 2 * S)
    Fa = lambda x: np.fft.rfft2(x, (fh, fw)); A, MA = a * ma, ma.astype(np.float64); Bm, MB = b * mb, mb.astype(np.float64)
    def xc(x, y):        # sum over pixels of x(p) y(p - d): correlation of x with y shifted by d
        c = np.fft.irfft2(Fa(x) * np.conj(Fa(y)), (fh, fw))
        c = np.roll(np.roll(c, S, 0), S, 1)[:2 * S + 1, :2 * S + 1]
        return c
    n = xc(MA, MB); sa = xc(A, MB); sb = xc(MA, Bm); sab = xc(A, Bm); saa = xc(A * A, MB); sbb = xc(MA, Bm * Bm)
    n = np.maximum(n, 1e-9); va = saa - sa * sa / n; vb = sbb - sb * sb / n
    cc = (sab - sa * sb / n) / np.sqrt(np.maximum(va * vb, 1e-18)); cc[n < min_px] = -1.0
    return cc, n


def coarse_place(F, placed, poses, origin, shape, scale=0.25, max_shift_px=220, angles=np.arange(-3.5, 3.51, 0.5), Re=RE_UM):
    """Pose of field F against the fields already placed: its target as the start, then the image rotation and the
    shift of its axis point that best match the placed fields' vessel-scale structure (masked correlation at
    quarter scale). Returns pose, dict(cc, shift_px, angle_deg)."""
    ref = np.zeros(shape, np.float32); rm = np.zeros(shape, np.float32)
    for G in placed:
        r = render_to_map(G, G["band"], poses[G["name"]], origin, shape, scale, Re=Re); m = render_to_map(G, G["valid"].astype(np.float32), poses[G["name"]], origin, shape, scale, Re=Re) > 0.99
        ref += np.where(m, r, 0); rm += m
    ref = np.where(rm > 0, ref / np.maximum(rm, 1), 0); rmask = rm > 0
    best = (-2.0, 0, 0, 0.0); S = int(round(max_shift_px * scale))
    for ang in angles:
        pose = F["pose0"] + np.array([0, 0, math.radians(ang)])
        b = render_to_map(F, F["band"], pose, origin, shape, scale, Re=Re); mb = render_to_map(F, F["valid"].astype(np.float32), pose, origin, shape, scale, Re=Re) > 0.99
        cc, n = masked_ncc(ref, rmask, b, mb, S, min_px=1500)
        iy, ix = np.unravel_index(int(np.argmax(cc)), cc.shape)
        if cc[iy, ix] > best[0]: best = (float(cc[iy, ix]), ix - S, iy - S, float(ang))
    c, dx, dy, ang = best
    pose = F["pose0"] + np.array([dx / scale * UM, dy / scale * UM, math.radians(ang)])
    return pose, dict(cc=c, shift_px=[dx / scale, dy / scale], angle_deg=ang)


# ------------------------------------------------------------------------------------------ pairwise: tie blocks
def tie_blocks(A, B, pa, pb, grid=56, half=28, search=30, min_cc=0.45, Re=RE_UM, min_texture=None, thin=True):
    """Blocks of field A matched in field B. B's structure is resampled into A's canvas with the current poses (for
    structures at the surface); each block of A (2 half + 1 px) is then searched within +-search px. Returns arrays:
    pa (n, 2) canvas points of A, pb (n, 2) the matching canvas points of B, cc (n,), d (n, 2) the shift found."""
    h, w = A["shape"]; jj, ii = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    pA = np.stack([jj, ii], -1); toB = map_to_canvas(B, canvas_to_map(A, pA, pa, 0.0, Re), pb, 0.0, Re).astype(np.float32)
    bandA, bandB = (A["band_thin"], B["band_thin"]) if thin else (A["band"], B["band"])
    bInA = cv2.remap(bandB, toB[..., 0], toB[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mInA = cv2.remap(B["valid"].astype(np.float32), toB[..., 0], toB[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0.99
    both = cv2.erode((mInA & A["valid"]).astype(np.uint8), np.ones((2 * half + 1, 2 * half + 1), np.uint8)) > 0
    inner = cv2.erode(mInA.astype(np.uint8), np.ones((2 * (half + search) + 1,) * 2, np.uint8)) > 0
    tex = np.sqrt(np.maximum(cv2.blur(bandA ** 2, (2 * half + 1, 2 * half + 1)), 0))
    thr = float(np.percentile(tex[A["valid"]], 25)) if min_texture is None else min_texture
    share = cv2.blur(A["thin_ok"].astype(np.float32), (2 * half + 1, 2 * half + 1)) if thin else None       # blocks mostly on a wide vessel are not used
    out = dict(pa=[], pb=[], cc=[], d=[], sharp=[])
    for y in range(half + search, h - half - search, grid):
        for x in range(half + search, w - half - search, grid):
            if not (both[y, x] and inner[y, x]) or tex[y, x] < thr or (thin and share[y, x] < 0.6): continue
            t = bandA[y - half:y + half + 1, x - half:x + half + 1]
            win = bInA[y - half - search:y + half + search + 1, x - half - search:x + half + search + 1]
            r = cv2.matchTemplate(win, t, cv2.TM_CCOEFF_NORMED); _, mx, _, loc = cv2.minMaxLoc(r)
            if mx < min_cc or not (0 < loc[0] < 2 * search and 0 < loc[1] < 2 * search): continue
            # sub-pixel peak (parabola through the neighbours), and how much the peak stands above the rest
            cxp, cyp = loc; fx = r[cyp, cxp - 1:cxp + 2]; fy = r[cyp - 1:cyp + 2, cxp]
            sx = 0.5 * (fx[0] - fx[2]) / max(fx[0] - 2 * fx[1] + fx[2], -1e9) if (fx[0] - 2 * fx[1] + fx[2]) < -1e-6 else 0.0
            sy = 0.5 * (fy[0] - fy[2]) / (fy[0] - 2 * fy[1] + fy[2]) if (fy[0] - 2 * fy[1] + fy[2]) < -1e-6 else 0.0
            r2 = r.copy(); cv2.circle(r2, (cxp, cyp), 6, -1.0, -1); second = float(r2.max())
            d = np.array([cxp + sx - search, cyp + sy - search])
            q = np.array([x, y], float) + d                                # where the block's structure lies in B-in-A
            pbq = map_to_canvas(B, canvas_to_map(A, q[None], pa, 0.0, Re), pb, 0.0, Re)[0]
            out["pa"].append((x, y)); out["pb"].append(pbq); out["cc"].append(mx); out["d"].append(d); out["sharp"].append(mx - second)
    return {k: np.array(v, float).reshape(-1, 2) if k in ("pa", "pb", "d") else np.array(v, float) for k, v in out.items()}


# ------------------------------------------------------------------------------------------ the joint solve
def solve_poses(fields, ties, poses0, fixed, Re=RE_UM, f_scale=2.0, only=None, sigma_z=80.0, sigma_px=1.0, prior=None, prior_um=150.0, prior_deg=1.5):
    """All poses at once: every tie (a point of field a and the matching point of field b) should land on one map
    point, up to the parallax of its unknown depth. Parallax moves a tie along the line joining the two fields' axis
    points by (their distance) x depth / Re, so the residual across that line is held to sigma_px and the residual
    along it to sigma_px and the parallax of sigma_z (µm) of depth together (the tie's depth, with a Gaussian prior,
    solved out). All pairs then refer to one depth, instead of each pair settling on the layer that dominates its own
    overlap. sigma_z = 0: plain residuals. Soft-L1 loss. The pose of `fixed` is held. only: pairs to use (the chain
    baseline uses consecutive pairs). prior: poses each field is weakly held to (the coarse placement, to prior_um
    and prior_deg): with hundreds of ties it does not matter, with a handful per pair it keeps a field whose ties
    leave one direction open from sliding away. Returns poses, per-tie residuals (px)."""
    names = [F["name"] for F in fields]; idx = {n: i for i, n in enumerate(names)}; FF = {F["name"]: F for F in fields}
    free = [n for n in names if n != fixed]; col = {n: 3 * i for i, n in enumerate(free)}
    x0 = np.concatenate([poses0[n] for n in free]) if free else np.zeros(0)
    use = [(a, b) for (a, b) in ties if (only is None or (a, b) in only or (b, a) in only) and len(ties[(a, b)]["pa"])]
    sc = np.array([1000.0, 1000.0, 0.01])                             # µm, µm, rad: scales of the three numbers

    def get(x, n):
        return poses0[fixed] if n == fixed else x[col[n]:col[n] + 3]

    def res(x):
        out = []
        for a, b in use:
            t = ties[(a, b)]; pa, pb = get(x, a), get(x, b)
            r = canvas_to_map(FF[a], t["pa"], pa, 0.0, Re) - canvas_to_map(FF[b], t["pb"], pb, 0.0, Re)
            if sigma_z > 0:
                base = np.asarray(pa[:2], float) - np.asarray(pb[:2], float); B = float(np.linalg.norm(base)); u = base / max(B, 1e-9)
                al = r @ u; ac = r @ np.array([-u[1], u[0]]); s_al = math.hypot(sigma_px, B / Re * sigma_z / UM)
                r = np.column_stack([al / s_al, ac / sigma_px])
            out.append(r.ravel())
        if prior is not None:
            for n in free: out.append((x[col[n]:col[n] + 3] - np.asarray(prior[n], float)) / np.array([prior_um, prior_um, math.radians(prior_deg)]))
        return np.concatenate(out) if out else np.zeros(0)
    if len(x0):
        sol = least_squares(res, x0, loss="soft_l1", f_scale=f_scale, x_scale=np.tile(sc, len(free)), max_nfev=200); x = sol.x
    else: x = x0
    poses = {n: np.array(get(x, n), float) for n in names}
    r = {}
    for a, b in use:
        t = ties[(a, b)]; r[(a, b)] = canvas_to_map(FF[a], t["pa"], poses[a], 0.0, Re) - canvas_to_map(FF[b], t["pb"], poses[b], 0.0, Re)
    return poses, r


def similarity(P, Q):
    """Least-squares similarity Q ~ s R P + t (2-D). Returns s, R (2x2), t."""
    P = np.asarray(P, float); Q = np.asarray(Q, float); mp, mq = P.mean(0), Q.mean(0); A = P - mp; B = Q - mq
    U, S, Vt = np.linalg.svd(A.T @ B); d = np.sign(np.linalg.det(U @ Vt)); D = np.diag([1.0, d]); Rm = (U @ D @ Vt).T
    s = float((S * np.diag(D)).sum() / (A ** 2).sum()); t = mq - s * Rm @ mp
    return s, Rm, t


def registration_error(fields, poses, z_ref=170.0, Re=RE_UM, Re_true=12500.0, rigid=False):
    """Estimated map positions of a grid of canvas points of every field against their true tissue positions (for
    structures at depth z_ref, the true poses, the true axis point), after one similarity (or rigid) transform of the
    whole map. Returns dict(scale, rms_um, p90_um, max_um, per_field_um, G)."""
    est, tru, who = [], [], []
    for F in fields:
        h, w = F["shape"]; gx, gy = np.meshgrid(np.linspace(40, w - 40, 12), np.linspace(40, h - 40, 5)); p = np.column_stack([gx.ravel(), gy.ravel()])
        p = p[F["valid"][p[:, 1].astype(int), p[:, 0].astype(int)]]
        est.append(canvas_to_map(F, p, poses[F["name"]], 0.0, Re)); tru.append(canvas_to_map(F, p, F["true_pose"], z_ref, Re_true, axis=F["true_axis"])); who += [F["name"]] * len(p)
    est, tru = np.vstack(est), np.vstack(tru); s, Rm, t = similarity(est, tru)
    if rigid: s = 1.0; t = tru.mean(0) - Rm @ est.mean(0)
    e = np.linalg.norm((s * est @ Rm.T + t) - tru, axis=1) * UM; who = np.array(who)
    return dict(scale=s, rot_deg=math.degrees(math.atan2(Rm[1, 0], Rm[0, 0])), rms_um=float(np.sqrt((e ** 2).mean())), p90_um=float(np.percentile(e, 90)), max_um=float(e.max()),
                per_field_um={n: float(np.sqrt((e[who == n] ** 2).mean())) for n in dict.fromkeys(who)}, G=(s, Rm, t))

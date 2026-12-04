"""Consolidated vessel network from the mean optical density and the residual-variance map of one stabilised window.

The network is not assembled from detected pieces. It is the medial axis of one region, the vessel footprint: every
pixel either belongs to a vessel or does not, so a vessel has one centreline whatever its width, a loop exists only
where the footprint has a hole, and a free end exists only where the footprint has a tip. Stubs and loops are then
priced: a hole or a tip stays only when the evidence pays for it.

    evidence   line strength (multi-scale ridge filter, noise units) of the mean OD and of the residual variance; static
               OD evidence counts only where there is motion; bright gaps between vessels
    footprint  solid part (mean OD above the tissue level and above a share of the darkest OD nearby) plus ridge lines;
               gaps cut out; holes that are small or not visibly brighter than their surroundings filled
    graph      skeleton of the footprint -> nodes and pixel chains; spurs no longer than the footprint is wide removed;
               free ends inside the field extended to the vessel or field boundary ahead; close junctions merged
    pricing    greedy descent on a description length: every edge, every free end inside the field and every small
               loop has a price that the evidence along the edge must pay
    geometry   each edge: smoothed chain moved onto the symmetry axis of its cross-section; radius from a blurred
               cylinder fit of the cross-section with the blur measured on the wide vessels of the same image

Every stage can hand what it made to a recorder (fit(..., rec=callable): rec(stage, **arrays)), which is how
`--keep-steps` saves the intermediate fields and graphs (steps.py); without one nothing changes.

Ported from the consolidated vessel-network fit prototype (consol.py), unchanged apart from package imports and the
recorder hook."""
import numpy as np, cv2
from scipy import ndimage as ndi
from skimage.morphology import skeletonize, remove_small_objects
from skimage.filters import apply_hysteresis_threshold
from skimage.graph import MCP_Geometric
from . import skelgraph as SG

P = dict(
    sig_od=(1.0, 1.5, 2.2, 3.2), sig_var=(1.5, 2.2, 3.2),
    z_hi=5.0, z_lo=2.5,             # hysteresis on the combined line strength (noise units)
    od_hi=0.10, od_lo=0.06,         # hysteresis on the mean OD: solid lumen of wide vessels
    half=0.6, half_r=8,             # ... kept where the OD is above this share of the largest OD within half_r px (the walls)
    rail_margin=3.0,                # line evidence this close to a solid vessel and parallel to its wall is the wall
    inner=False, inner_halfwidth=6.5, inner_len=12,   # a sharp line inside a wide solid region with OD contrast on both sides is its own vessel
    gap_abs=0.012, gap_rel=0.2,     # a bright gap: OD lower than on both sides by gap_abs and by gap_rel of the lower side
    gap_min_len=6,                  # ... along at least this many px
    min_px=20,                      # smallest footprint component
    hole_area=30,                   # a hole smaller than this is never a loop
    hole_rel=0.6,                   # ... and a larger one must be brighter inside: OD at most hole_rel of the OD around it
    spur_k=1.3, spur_c=4.0,         # a terminal branch shorter than spur_k * (footprint radius at its root) + spur_c is a spur
    gate=(0.5, 2.0),                # static OD evidence counts only where the smoothed variance z rises through this range
    e0=3.0,                         # evidence per px (noise units) a centreline must show to break even
    edge_price=30.0,                # description-length price of an edge,
    end_price=80.0,                 # of a free end inside the field,
    loop_price=60.0,                # and of a small loop: charged in full to an edge that closes a loop of perimeter
    loop_full=100.0, loop_free=250.0,   # <= loop_full px, not at all from loop_free px on (a capillary mesh is not an eyelet)
    w_strong=9.0,                   # an edge whose median evidence is above this is never removed for its price
    end_min_len=25.0,               # the least length of a branch with a free end, beyond the root radius
    bridge_reach=40.0, bridge_z=1.2,  # free-end extension: farthest reach (px), least mean evidence along the gap
    edge_margin=8.0,                # a free end within this of the field boundary is the vessel leaving the field
    var_support=1.0,                # reported per edge: share of its length with residual-variance z above this
    merge_len=7.0, merge_k=1.5,     # two junctions closer than max(merge_len, merge_k * footprint radius) are one
    smooth=3.0,                     # centreline smoothing (px, Gaussian along the chain)
    axis_iters=2, axis_smooth=4.0, axis_cap=2.0, axis_taper=6.0, axis_taper_k=1.0,   # centreline onto the symmetry axis of the cross-section: passes, smoothing along the vessel, largest move (px)
    um=3.26, psf=0.9, psf_mean=1.4, blur_min_r=3.5, blur_pct=70,   # optics; blur of the stabilised mean when it cannot be measured; least radius to measure it
)


# ------------------------------------------------------------------ evidence
def fill_invalid(a, valid):
    """a with every invalid pixel replaced by the nearest valid one (so the field boundary is not an edge)."""
    if valid.all(): return a.astype(np.float32)
    idx = ndi.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return a[tuple(idx)].astype(np.float32)


def ridge_strength(E, sigma):
    """Bright-ridge strength of E at scale sigma: minus the most negative Hessian eigenvalue (0 if none)."""
    k = int(4 * sigma + 0.5) * 2 + 1
    g = cv2.GaussianBlur(E, (k, k), sigma, borderType=cv2.BORDER_REFLECT)
    gy, gx = np.gradient(g)
    gyy, gyx = np.gradient(gy); gxy, gxx = np.gradient(gx)
    tr = 0.5 * (gxx + gyy); df = np.sqrt((0.5 * (gxx - gyy)) ** 2 + gxy ** 2)
    lmin = tr - df                                   # most negative eigenvalue
    th = 0.5 * np.arctan2(2 * gxy, gxx - gyy)        # direction of the eigenvector of lmax; ridge runs along it
    return np.clip(-lmin, 0, None) * sigma ** 2, th


def robust_z(R, where):
    v = R[where]
    med = np.median(v); mad = 1.4826 * np.median(np.abs(v - med)) + 1e-12
    return (R - med) / mad


def line_z(E, valid, sigmas, null=None):
    """Max over scales of the ridge strength in noise units, the scale that gave it, and the ridge direction there."""
    Ef = fill_invalid(E, valid)
    best = np.full(E.shape, -np.inf, np.float32); bs = np.zeros(E.shape, np.float32); bth = np.zeros(E.shape, np.float32)
    w = valid if null is None else null
    for s in sigmas:
        R, th = ridge_strength(Ef, s)
        z = robust_z(R, w).astype(np.float32)
        m = z > best
        best[m] = z[m]; bs[m] = s; bth[m] = th[m]
    return best, bs, bth


def evidence(od, vz, valid, p=P):
    od = np.asarray(od, np.float32); vz = np.asarray(vz, np.float32); valid = np.asarray(valid, bool)
    zo, so, tho = line_z(od, valid, p["sig_od"])
    zv, sv, thv = line_z(vz, valid, p["sig_var"])
    ods = cv2.GaussianBlur(fill_invalid(od, valid), (0, 0), 1.0)
    floor = local_floor(ods, valid)
    odl = ods - floor
    # motion gate: a static dark line (pigment, scleral texture) is not a perfused vessel. If the window shows no
    # motion at all (defocus), the gate is left open and the fit says so.
    vzs = cv2.GaussianBlur(fill_invalid(vz, valid), (0, 0), 1.5)
    motion = float(np.percentile(vz[valid], 99)) if valid.any() else 0.0
    g0, g1 = p["gate"]
    # inside a dark region the motion may sit anywhere across it (on wide vessels the variance is largest near the
    # walls): a pixel at depth d inside the region reads the largest smoothed variance within d + 2 px
    dark = valid & (odl >= p["od_lo"]); depth = ndi.distance_transform_edt(dark); vzr = vzs.copy()
    for R in (2, 3, 4, 6, 8, 11, 14, 18, 24, 32):
        sel = dark & (depth + 2 >= R)
        if not sel.any(): break
        dil = cv2.dilate(vzs, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * R + 1, 2 * R + 1)))
        vzr[sel] = np.maximum(vzr[sel], dil[sel])
    gate = np.clip((vzr - g0) / (g1 - g0), 0, 1) if motion >= 6.0 else np.ones_like(vzs)
    gate = gate * gate * (3 - 2 * gate)
    zog = np.clip(zo, 0, None) * gate
    zc = np.sqrt(zog ** 2 + np.clip(zv, 0, None) ** 2)
    bgpix = valid & (odl < p["od_lo"])
    s_od = 1.4826 * np.median(np.abs(odl[bgpix] - np.median(odl[bgpix]))) + 1e-6 if bgpix.sum() > 50 else 0.01
    zs = np.clip(odl / s_od, 0, None)
    w = np.clip(np.hypot(np.maximum(np.clip(zo, 0, None), zs) * gate, np.clip(zv, 0, None)), 0, 12.0).astype(np.float32)
    return dict(zo=zo, zv=zv, zc=zc, so=so, sv=sv, tho=tho, thv=thv, ods=ods, odl=odl, floor=floor, gate=gate, w=w, s_od=float(s_od),
                motion_z99=motion, gap=gap_map(odl, valid, p))


def local_floor(ods, valid, q=30, win=25, ds=4):
    """What the tissue between vessels reads: a low percentile of the OD over a window much wider than any vessel
    (on a 4x reduced image), smoothed. Invalid pixels do not vote."""
    H, W = ods.shape
    a = np.where(valid, ods, np.nan)
    hh, ww = (H // ds) * ds, (W // ds) * ds
    import warnings
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        small = np.nanmedian(a[:hh, :ww].reshape(hh // ds, ds, ww // ds, ds).transpose(0, 2, 1, 3).reshape(hh // ds, ww // ds, -1), axis=2)
    ok = np.isfinite(small)
    if not ok.any(): return np.zeros_like(ods)
    small = fill_invalid(np.where(ok, small, 0), ok)
    f = ndi.percentile_filter(small, q, size=win, mode="nearest")
    f = cv2.GaussianBlur(f.astype(np.float32), (0, 0), win / 4.0)
    return cv2.resize(f, (W, H), interpolation=cv2.INTER_LINEAR)


def gap_map(odl, valid, p=P):
    """Pixels of a bright gap between two vessels: the OD is lower than on both sides, across the direction of
    strongest upward curvature, by a margin in absolute terms and relative to the lower side. Only elongated gaps
    count (a dip along one vessel is not a gap between two)."""
    H, W = odl.shape; yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    gap = np.zeros(odl.shape, bool)
    for s_ in (1.0, 1.8):
        g = cv2.GaussianBlur(odl, (0, 0), s_)
        gy, gx = np.gradient(g); gyy, _ = np.gradient(gy); gxy, gxx = np.gradient(gx)
        th = 0.5 * np.arctan2(2 * gxy, gxx - gyy)          # direction of the larger (most positive) curvature
        lmax = 0.5 * (gxx + gyy) + np.sqrt((0.5 * (gxx - gyy)) ** 2 + gxy ** 2)
        nx, ny = np.cos(th).astype(np.float32), np.sin(th).astype(np.float32)
        for d in (1.5, 2.5, 3.5, 5.0, 7.0):
            a = cv2.remap(odl, xx + d * nx, yy + d * ny, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            b = cv2.remap(odl, xx - d * nx, yy - d * ny, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            lo = np.minimum(a, b); depth = lo - odl
            gap |= (lmax > 0) & (depth >= p["gap_abs"]) & (depth >= p["gap_rel"] * np.maximum(lo, 1e-6))
    gap &= valid
    lab, n = ndi.label(gap, structure=np.ones((3, 3), bool))
    if n:
        sl = ndi.find_objects(lab)
        ext = np.array([max(s[0].stop - s[0].start, s[1].stop - s[1].start) for s in sl])
        gap = np.isin(lab, np.flatnonzero(ext >= p["gap_min_len"]) + 1)
    return gap


# ------------------------------------------------------------------ footprint
def footprint(ev, vz, valid, p=P, log=None, rec=None):
    """Solid part: the mean OD above a floor and above a share of the largest OD nearby, which puts the boundary on
    the vessel wall whatever the vessel's darkness. Line part: ridge lines of the combined line strength, one pixel
    wide; a ridge line that runs along the wall of a solid vessel is that wall (residual variance peaks on the walls
    of wide vessels) and is dropped, one that runs into it is a branch and is kept."""
    odl = ev["odl"]
    blob = apply_hysteresis_threshold(np.where(valid, odl, 0), p["od_lo"], p["od_hi"])
    k = 2 * int(p["half_r"]) + 1
    near_max = cv2.dilate(odl, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    solid = blob & (odl >= p["half"] * near_max) & ~ev["gap"] & valid
    solid = ndi.binary_opening(solid, structure=ndi.generate_binary_structure(2, 1)) | (solid & ndi.binary_dilation(ndi.binary_erosion(solid), iterations=2))
    if p.get("inner"):
        inner = inner_lines(ev, solid, valid, p)
        moat = ndi.binary_dilation(inner, structure=np.ones((3, 3), bool), iterations=2) & ~ndi.binary_dilation(inner, structure=np.ones((3, 3), bool))
        solid = (solid & ~moat) | ndi.binary_dilation(inner, structure=np.ones((3, 3), bool))
        if log is not None: log["inner_px"] = int(inner.sum())
    line = apply_hysteresis_threshold(np.where(valid, ev["zc"], 0), p["z_lo"], p["z_hi"]) & ~ev["gap"] & valid
    line = remove_small_objects(line, max_size=p["min_px"])
    lsk = skeletonize(line | solid) & ~solid
    # walls: skeleton pixels next to the solid part that run along its boundary
    ds, idx = ndi.distance_transform_edt(~solid, return_indices=True)
    yy, xx = np.nonzero(lsk & (ds <= p["rail_margin"]))
    if len(yy):
        ny, nx = idx[0][yy, xx] - yy, idx[1][yy, xx] - xx            # towards the nearest solid pixel
        nn = np.hypot(ny, nx) + 1e-9
        th = np.where(ev["zo"] >= ev["zv"], ev["tho"], ev["thv"])[yy, xx]   # ridge direction
        along = np.abs(np.cos(th) * nx / nn + np.sin(th) * ny / nn)  # 1: the ridge runs into the solid part
        rail = along < 0.6
        lsk[yy[rail], xx[rail]] = False
    lsk = remove_small_objects(lsk, max_size=3, connectivity=2)
    fp = (solid | ndi.binary_dilation(lsk, structure=np.ones((3, 3), bool))) & valid & ~(ev["gap"] & ~solid & (ds > 1.5))
    fp = remove_small_objects(fp, max_size=p["min_px"])
    fp0 = fp
    fp, nfill, nkeep = fill_holes(fp, ev, valid, p)
    if rec is not None: rec("footprint", blob=blob, solid=solid, line=line, lines=lsk, cut=fp0, footprint=fp, holes_filled=nfill, holes_kept=nkeep)
    if log is not None: log.update(holes_filled=nfill, holes_kept=nkeep, footprint_frac=float(fp[valid].mean()), solid_frac=float(solid[valid].mean()))
    return fp


def inner_lines(ev, solid, valid, p=P):
    """Ridge lines of the mean OD inside wide solid regions that stand out on both sides: at 2-3 px to either side
    the OD is lower by the gap margins. A wall is lower on one side only, and the rounded top of a wide vessel does not
    fall that fast, so neither qualifies; a sharp vessel lying over a soft wide one does."""
    odl = ev["odl"]; H, W = odl.shape
    D = ndi.distance_transform_edt(solid)
    k = 2 * int(np.ceil(p["inner_halfwidth"])) + 1
    wide = cv2.dilate(D.astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))) >= p["inner_halfwidth"]
    g = cv2.GaussianBlur(odl, (0, 0), 1.2)
    gy, gx = np.gradient(g); gyy, _ = np.gradient(gy); gxy, gxx = np.gradient(gx)
    th = 0.5 * np.arctan2(2 * gxy, gxx - gyy)                  # along the ridge
    nx, ny = (-np.sin(th)).astype(np.float32), np.cos(th).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    t2 = np.full(odl.shape, -np.inf, np.float32)
    for d in (2.0, 3.0):
        a = cv2.remap(odl, xx + d * nx, yy + d * ny, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        b = cv2.remap(odl, xx - d * nx, yy - d * ny, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        t2 = np.maximum(t2, odl - np.maximum(a, b))
    cand = solid & wide & (D >= 2.0) & (t2 >= p["gap_abs"]) & (t2 >= p["gap_rel"] * odl) & (ev["zo"] >= p["z_hi"]) & valid
    sk = skeletonize(cand)
    lab, n = ndi.label(sk, structure=np.ones((3, 3), bool))
    if n:
        cnt = ndi.sum(sk, lab, np.arange(1, n + 1))
        sk = np.isin(lab, np.flatnonzero(cnt >= p["inner_len"]) + 1)
    return sk


def fill_holes(fp, ev, valid, p=P):
    """A hole of the footprint is a loop of the network. It stays only if it is large enough and visibly brighter than
    the vessels around it: the OD of its brightest part is at most hole_rel of the OD on the footprint next to it.
    Holes touching the field boundary are not holes."""
    lab, n = ndi.label(~fp & valid, structure=ndi.generate_binary_structure(2, 1))
    if n == 0: return fp, 0, 0
    frame = np.zeros_like(fp); frame[0] = frame[-1] = True; frame[:, 0] = frame[:, -1] = True
    touch = set(np.unique(lab[(ndi.binary_dilation(~valid, iterations=2) | frame) & (lab > 0)]).tolist())
    out = fp.copy(); nfill = nkeep = 0
    odl = ev["odl"]
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if i in touch: continue
        sl2 = (slice(max(sl[0].start - 4, 0), sl[0].stop + 4), slice(max(sl[1].start - 4, 0), sl[1].stop + 4))
        h = lab[sl2] == i; area = int(h.sum())
        ring = ndi.binary_dilation(h, iterations=3) & fp[sl2]
        keep = False
        if area >= p["hole_area"] and ring.any():
            inner = np.percentile(odl[sl2][h], 20); around = np.median(odl[sl2][ring])
            keep = inner <= p["hole_rel"] * around and around - inner >= p["gap_abs"]
        if keep: nkeep += 1
        else:
            out[sl2][h] = True; nfill += 1
    return out, nfill, nkeep


# ------------------------------------------------------------------ graph
def field_distance(valid):
    return ndi.distance_transform_edt(np.pad(valid, 1, constant_values=False))[1:-1, 1:-1]


def sample(img, path, order=1):
    return ndi.map_coordinates(img, [path[:, 1], path[:, 0]], order=order, mode="nearest")


def prune_spurs(nodes, edges, D, fd, p=P, gone=None):
    """Remove terminal branches that are no longer than the footprint is wide at their root (skeleton spurs), again and
    again until none is left. Branches ending at the field boundary are kept. gone: a list that gets the path of every
    spur removed."""
    removed = 0; lengths = {}; at = {}
    def length(e):                                                    # the same path, the same length: kept between passes
        k = (e["path"].shape, e["path"].tobytes())
        if k not in lengths: lengths[k] = SG.length(e["path"])
        return lengths[k]
    def read(img, name, n):                                           # a map at a node's position, kept between passes
        k = (name, np.asarray(nodes[n]["xy"], float).tobytes())
        if k not in at: at[k] = float(sample(img, nodes[n]["xy"][None])[0])
        return at[k]
    while True:
        deg = SG.degrees(nodes, edges); drop = None
        cand = []
        for i, e in enumerate(edges):
            du, dv = deg[e["u"]], deg[e["v"]]
            if e["u"] == e["v"]: continue
            if (du == 1) == (dv == 1): continue                       # both free (isolated piece) or none
            tip, root = (e["u"], e["v"]) if du == 1 else (e["v"], e["u"])
            L = length(e)
            rr = read(D, "D", root)
            if read(fd, "fd", tip) <= p["edge_margin"] and L > rr + 2: continue
            if L < p["spur_k"] * rr + p["spur_c"]: cand.append((L, i))
        if not cand: break
        # shortest first, one per pass around each root so that a real fork is not eaten from both sides
        cand.sort(); drop = cand[0][1]
        if gone is not None: gone.append(np.array(edges[drop]["path"], float))
        edges = [e for k, e in enumerate(edges) if k != drop]; removed += 1
        nodes, edges = SG.merge_deg2(nodes, edges)
    return nodes, edges, removed


def graph_of(fp, valid, p=P, rec=None):
    sk = skeletonize(fp)
    nodes, edges = SG.trace(sk)
    if rec is not None: rec("skeleton", skeleton=sk, nodes=nodes, edges=edges)
    D = ndi.distance_transform_edt(fp)
    fd = field_distance(valid)
    gone = [] if rec is not None else None
    nodes, edges, nsp = prune_spurs(nodes, edges, D, fd, p, gone)
    if rec is not None: rec("pruned", nodes=nodes, edges=edges, removed=gone)
    return nodes, edges, D, fd, nsp


def rasterise(edges, shape):
    m = np.zeros(shape, np.uint8)
    for e in edges:
        cv2.polylines(m, [np.round(e["path"]).astype(np.int32).reshape(-1, 1, 2)], False, 1, 1)
    return m.astype(bool)


def own_mask(e, shape, pad):
    """ndi.binary_dilation(rasterise([e], shape), iterations=2), made on the edge's bounding box grown by pad px (and
    clipped to the field) instead of the whole field; returns a function (ya, yb, xa, xb) -> that window of it, for
    windows within pad - 2 px of the edge's box. The edge's path lies inside the field, so nothing of it is clipped."""
    pts = np.round(e["path"]).astype(np.int32)
    x0, y0 = np.maximum(pts.min(0) - pad, 0); x1, y1 = np.minimum(pts.max(0) + pad + 1, (shape[1], shape[0]))
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.polylines(m, [(pts - (x0, y0)).astype(np.int32).reshape(-1, 1, 2)], False, 1, 1)
    m = ndi.binary_dilation(m.astype(bool), iterations=2)
    return lambda ya, yb, xa, xb: m[ya - y0:yb - y0, xa - x0:xb - x0]


def extend_free_ends(nodes, edges, fp, ev, valid, D, fd, p=P):
    """Each free end inside the field looks ahead for the vessel it belongs to: the cheapest path through the line
    evidence to another part of the footprint, or to the field boundary, inside a forward cone. Its own branch is not a target, the path must
    be nearly straight, and the evidence along the gap must hold up (a gap of a few px, within the blur, always
    connects). Accepted paths are added to the footprint."""
    deg = SG.degrees(nodes, edges)
    evd = ev["w"]
    cost = (1.0 / (0.25 + evd)).astype(np.float64)
    cost[~valid] = 1e3
    add = np.zeros_like(fp); nb = 0
    R = int(p["bridge_reach"])
    H, W = fp.shape
    for e in edges:
        if e["u"] == e["v"]: continue
        own_box = None
        for tip, sgn in ((e["u"], 1), (e["v"], -1)):
            if deg[tip] != 1: continue
            xy = nodes[tip]["xy"]
            if sample(fd, xy[None])[0] <= p["edge_margin"]: continue
            path = e["path"] if sgn == 1 else e["path"][::-1]           # starts at the tip
            k = min(len(path) - 1, 12)
            if k < 2: continue
            head = path[0] - path[k]; head = head / (np.linalg.norm(head) + 1e-9)
            x0, y0 = int(round(xy[0])), int(round(xy[1]))
            ya, yb, xa, xb = max(0, y0 - R), min(H, y0 + R + 1), max(0, x0 - R), min(W, x0 + R + 1)
            yy, xx = np.mgrid[ya:yb, xa:xb]
            dx, dy = xx - xy[0], yy - xy[1]; dist = np.hypot(dx, dy)
            ahead = (dx * head[0] + dy * head[1]) >= 0.6 * dist        # within about 53 degrees of the heading
            c = cost[ya:yb, xa:xb].copy()
            c[(~ahead) & (dist > 2.5)] = 1e3
            # the tip's own blob: footprint connected to the branch within its width
            if own_box is None: own_box = own_mask(e, fp.shape, R + 3)
            ownw = own_box(ya, yb, xa, xb)
            own = ownw | (ndi.binary_dilation(ownw, iterations=int(np.ceil(sample(D, path[:1])[0])) + 2) & (dist < sample(D, path[:1])[0] + 3))
            tgt = fp[ya:yb, xa:xb] & ~own & ahead & (dist <= R)
            # the field boundary is a legitimate end too: a vessel that fades a few px short of it has left the field
            tgt |= (fd[ya:yb, xa:xb] <= 1.5) & valid[ya:yb, xa:xb] & ahead & (dist <= R)
            if not tgt.any(): continue
            mcp = MCP_Geometric(c, fully_connected=True)
            cum, _ = mcp.find_costs([(y0 - ya, x0 - xa)])
            cand = np.where(tgt, cum, np.inf)
            j = np.unravel_index(np.argmin(cand), cand.shape)
            if not np.isfinite(cand[j]): continue
            tb = np.array(mcp.traceback(j))
            plen = float(np.linalg.norm(np.diff(tb, axis=0), axis=1).sum()); straight = float(np.linalg.norm(tb[-1] - tb[0]))
            if plen > 1.35 * straight + 2: continue
            inside = fp[tb[:, 0] + ya, tb[:, 1] + xa]
            gap = evd[tb[:, 0] + ya, tb[:, 1] + xa][~inside]
            deficit = float(np.clip(p["e0"] - gap, 0, None).sum())
            if len(gap) <= 4 or (gap.mean() >= p["bridge_z"] and np.percentile(gap, 20) >= 0.3 * p["bridge_z"] and deficit < p["end_price"]):
                add[tb[:, 0] + ya, tb[:, 1] + xa] = True; nb += 1
    return add, nb


def loop_perimeters(nodes, edges, limit=np.inf, only=None):
    """For every edge: the perimeter of the smallest loop it closes (its own length plus the shortest other way
    between its two ends), or inf if it closes none. A loop longer than `limit` is reported as inf too: the search
    for the other way stops there. only: indices of the edges to do (the others are None)."""
    import networkx as nx
    L = [SG.length(e["path"]) for e in edges]
    G = nx.MultiGraph()
    for i, e in enumerate(edges): G.add_edge(e["u"], e["v"], key=i, w=L[i])
    out = [None] * len(edges)
    for i in (range(len(edges)) if only is None else only):
        e = edges[i]
        if e["u"] == e["v"]: out[i] = L[i]; continue
        cut = limit - L[i] + 1e-6 if np.isfinite(limit) else None
        if cut is not None and cut < 0: out[i] = np.inf; continue
        G.remove_edge(e["u"], e["v"], key=i)
        try: alt = nx.single_source_dijkstra(G, e["u"], target=e["v"], cutoff=cut, weight="w")[0]
        except (nx.NetworkXNoPath, nx.NodeNotFound): alt = np.inf
        G.add_edge(e["u"], e["v"], key=i, w=L[i]); out[i] = L[i] + alt
    return out


class LoopPerimeters:
    """loop_perimeters(nodes, edges, limit) over a network that changes a little at a time (consolidate removes one
    edge, then joins the edges at nodes left with two). An edge's answer is kept while its path is the same and no
    edge that came or went since passes within `limit` of its first end: the search for the other way round never
    leaves that disc (a path is at least as long as the straight line), and Dijkstra's distance is the least sum over
    the paths it reaches, whatever order it visits them in, so the kept answer is the one a new search would give."""

    def __init__(self, limit):
        self.limit = float(limit); self.known = {}; self.paths = {}

    def __call__(self, nodes, edges):
        from collections import Counter
        keys = [(e["path"].shape, e["path"].tobytes()) for e in edges]; cur = dict(zip(keys, (e["path"] for e in edges))); n = Counter(keys)
        changed = [self.paths[k][0] for k in self.paths if self.paths[k][1] != n[k]] + [cur[k] for k in cur if k not in self.paths]   # an edge whose twin went counts
        if changed and self.known:
            from scipy.spatial import cKDTree
            kept = [k for k in self.known if k in cur]
            if kept:
                d, _ = cKDTree(np.vstack(changed)).query(np.array([cur[k][0] for k in kept], float), distance_upper_bound=self.limit + 2.0)
                self.known = {k: self.known[k] for k, dk in zip(kept, d) if not np.isfinite(dk)}
            else: self.known = {}
        todo = [i for i, k in enumerate(keys) if k not in self.known]
        per = loop_perimeters(nodes, edges, self.limit, only=todo)
        for i in todo: self.known[keys[i]] = per[i]
        self.paths = {k: (cur[k], n[k]) for k in cur}
        return [self.known[k] for k in keys]


def consolidate(nodes, edges, ev, D, fd, p=P, log=None):
    """Greedy descent on the description length of the network
        E = - sum over centreline px of (evidence - e0) + edge_price * edges + end_price * free ends in the field
            + loop_price * small loops.
    One move: remove an edge. It is taken when it lowers E: the edge's evidence above break-even is less than the
    prices its removal saves (itself, its free ends, the loop it closes). A branch with a free end must also be longer
    than end_min_len beyond the footprint radius at its root. The most favourable removal goes first; the search
    repeats because a removal changes the degrees of its neighbours."""
    removed = []; terms = {}; perimeters = LoopPerimeters(p["loop_free"])

    def edge_terms(e):                                  # what an edge's own pixels say: the same until its path changes
        k = (e["path"].shape, e["path"].tobytes())
        if k not in terms:
            wp = sample(ev["w"], resample(e["path"], 1.0))
            terms[k] = (float((wp - p["e0"]).sum()), float(np.median(wp)) >= p["w_strong"], SG.length(e["path"]))
        return terms[k]
    while True:
        # a loop of loop_free px or more costs nothing: the search for the other way round stops there
        deg = SG.degrees(nodes, edges); per = perimeters(nodes, edges)
        best = None
        for i, e in enumerate(edges):
            S, strong, Le = edge_terms(e)
            free = [n for n in {e["u"], e["v"]} if deg[n] == 1 and sample(fd, nodes[n]["xy"][None])[0] > p["edge_margin"]]
            # a small loop is charged in full, a mesh of ordinary size not at all
            loop = float(np.clip((p["loop_free"] - per[i]) / (p["loop_free"] - p["loop_full"]), 0, 1))
            saved = p["edge_price"] + p["end_price"] * len(free) + p["loop_price"] * loop
            dE = 1.0 if strong else S - saved
            if free:
                root = [n for n in (e["u"], e["v"]) if n not in free]
                rr = float(sample(D, nodes[root[0]]["xy"][None])[0]) if root else 0.0
                if Le - rr < p["end_min_len"] * len(free): dE = min(dE, -1e-3 - 1.0 / (1.0 + max(S, 0)))
            if dE < 0 and (best is None or dE < best[0]): best = (dE, i, S, len(free), loop)
        if best is None: break
        removed.append(dict(path=edges[best[1]]["path"], S=best[2], free=best[3], loop=best[4]))
        edges = [e for k, e in enumerate(edges) if k != best[1]]
        nodes, edges = SG.merge_deg2(nodes, edges)
    if log is not None:
        log["removed_by_price"] = len(removed); log["removed_loop_edges"] = int(sum(r["loop"] > 0 for r in removed))
        log["removed_free_end_branches"] = int(sum(r["free"] > 0 for r in removed))
    return nodes, edges, removed


def merge_junctions(nodes, edges, D, p=P):
    """Two junctions closer along the network than the vessel is wide are one junction (a branch on each side of a
    wide vessel, or a crossing): the short edge between them is contracted to its midpoint."""
    n_merged = 0; nodes = list(nodes)
    while True:
        deg = SG.degrees(nodes, edges); pick = None
        for i, e in enumerate(edges):
            if e["u"] == e["v"] or deg[e["u"]] < 3 or deg[e["v"]] < 3: continue
            L = SG.length(e["path"])
            lim = max(p["merge_len"], p["merge_k"] * float(sample(D, e["path"][[0, -1]]).min()))
            if L <= lim and (pick is None or L < pick[0]): pick = (L, i)
        if pick is None: break
        e = edges[pick[1]]; a, b = e["u"], e["v"]
        mid = resample(e["path"], 1.0); mid = mid[len(mid) // 2]
        nodes[a] = dict(nodes[a], xy=np.asarray(mid, float))
        new = []
        for k, f in enumerate(edges):
            if k == pick[1]: continue
            f = dict(f); path = f["path"]
            if f["u"] in (a, b): path = np.vstack([mid, path[1:] if len(path) > 2 else path[-1:]]); f["u"] = a
            if f["v"] in (a, b): path = np.vstack([path[:-1] if len(path) > 2 else path[:1], mid]); f["v"] = a
            f["path"] = path; new.append(f)
        edges = new; n_merged += 1
        # the contraction can leave two edges between the same pair that are the same few pixels: drop exact repeats
    used = sorted({e["u"] for e in edges} | {e["v"] for e in edges}); remap = {n: i for i, n in enumerate(used)}
    nodes = [nodes[n] for n in used]
    edges = [dict(e, u=remap[e["u"]], v=remap[e["v"]]) for e in edges]
    return nodes, edges, n_merged


# ------------------------------------------------------------------ geometry
def smooth_path(path, s):
    q = resample(path, 1.0)
    if len(q) < 5 or s <= 0: return q
    k = min(len(q) - 1, int(3 * s))
    pad = np.vstack([2 * q[0] - q[k:0:-1], q, 2 * q[-1] - q[-2:-k - 2:-1]])     # odd reflection: the ends stay put
    sm = np.column_stack([ndi.gaussian_filter1d(pad[:, 0], s), ndi.gaussian_filter1d(pad[:, 1], s)])[k:k + len(q)]
    sm[0], sm[-1] = q[0], q[-1]
    return sm


def resample(path, step=1.0):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    if s[-1] < step: return path[[0, -1]].astype(float)
    n = max(2, int(round(s[-1] / step)) + 1)
    q = np.linspace(0, s[-1], n)
    return np.column_stack([np.interp(q, s, path[:, 0]), np.interp(q, s, path[:, 1])])


def normals(q):
    t = np.gradient(q, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
    return np.column_stack([-t[:, 1], t[:, 0]])


_PROF = {}


def cyl_profiles(psf, rs, xs):
    """Chord of a cylinder of radius r (unit centre depth) blurred by the PSF, on offsets xs: (len(rs), len(xs))."""
    key = (psf, tuple(rs), tuple(xs))
    if key not in _PROF:
        fine = np.arange(xs[0] - 6, xs[-1] + 6 + 1e-9, 0.1)
        out = []
        for r in rs:
            c = np.sqrt(np.clip(1 - (fine / r) ** 2, 0, None))
            c = ndi.gaussian_filter1d(c, psf / 0.1, mode="constant")
            out.append(np.interp(xs, fine, c))
        _PROF[key] = np.array(out)
    return _PROF[key]


def _profile_lsq(W, Wp, tot, xs, Tt):
    """The weighted least-squares fit of every profile n (rows of Wp, weights W) by a * template + b + c * x, for every
    template of Tt (R, O, X): the weighted residual sum of squares (inf where a <= 0) and a, both (R, O, N).

    The arithmetic is that of one fit at a time (normal equations G = einsum("nx,xi,xj->nij", W, A, A) + 1e-8 I with
    A = [template, 1, x], B = Wp @ A, np.linalg.solve), to the last bit: many of these systems are nearly singular (a
    wide template is nearly a constant over the window), and there which candidate wins is decided by rounding. What
    makes it fast: the weights are 0 or 1 (pixels of other vessels, a window), so G depends on a profile only through
    its row of weights, of which a path has few distinct ones; G is summed once per distinct row and template, in the
    order einsum sums (along x, one term after the other); B and the solves are done for all templates in one call."""
    R, O, X = Tt.shape; N = W.shape[0]; K = R * O; Tf = Tt.reshape(K, X)
    rows, inv = np.unique(W, axis=0, return_inverse=True); inv = inv.reshape(-1); U = len(rows)
    ones = np.ones(X); G = np.empty((K, U, 3, 3))
    # the entries of the template column: (w * t) * a_j for every distinct row and template, C-ordered (X, U, K) and
    # summed along x term by term (a reduction over the outer axis of a C-ordered array adds one x after the other,
    # as einsum does); the products are those of einsum because w is 0 or 1
    wt = np.multiply(np.ascontiguousarray(rows.T)[:, :, None], np.ascontiguousarray(Tf.T)[:, None, :], order="C")
    G[:, :, 0, 1] = G[:, :, 1, 0] = np.add.reduce(wt, axis=0).T
    G[:, :, 0, 0] = np.add.reduce(np.multiply(wt, np.ascontiguousarray(Tf.T)[:, None, :], order="C"), axis=0).T
    G[:, :, 0, 2] = G[:, :, 2, 0] = np.add.reduce(np.multiply(wt, xs[:, None, None], order="C"), axis=0).T
    # the background block: sums of whole numbers (w, w x, w x^2 with integer x), exact in any order
    G[:, :, 1, 1] = rows.sum(1)[None]; G[:, :, 1, 2] = G[:, :, 2, 1] = (rows @ xs)[None]; G[:, :, 2, 2] = (rows @ (xs * xs))[None]
    G[:, :, [0, 1, 2], [0, 1, 2]] += 1e-8
    A = np.stack([Tf, np.broadcast_to(ones, (K, X)), np.broadcast_to(xs, (K, X))], axis=2)    # (K, X, 3)
    Rk = np.empty((K, N)); Ck = np.empty((K, N))
    step = max(1, int(2e5 // max(N, 1)))                              # templates per batch: about 15 MB of systems
    for k0 in range(0, K, step):
        k1 = min(K, k0 + step); B = np.matmul(Wp[None], A[k0:k1])                             # (k, N, 3)
        coef = np.linalg.solve(G[k0:k1][:, inv], B[..., None])[..., 0]
        res = tot - (coef * B).sum(-1)
        Rk[k0:k1] = np.where(coef[..., 0] > 0, res, np.inf); Ck[k0:k1] = coef[..., 0]
    return Rk.reshape(R, O, N), Ck.reshape(R, O, N)


def profile_fit(od, q, r0, other, p=P, win=7, blur=None):
    """Centre offset and radius along the path q from the cross-section of the mean OD. At each sample the profile
    (averaged over `win` px along the vessel) is fitted by a cylinder chord blurred by the PSF plus a linear background,
    over a grid of radii and centre offsets; every candidate is judged on the same pixels. `other` marks pixels that
    belong to another vessel's footprint: they get no weight, so a neighbour does not pull the fit.
    Returns offsets (px along the normal), radii (px), amplitude, residual."""
    n = normals(q); rmed = float(np.median(r0))
    half = int(min(60, max(8, np.ceil(2.5 * np.percentile(r0, 90) + 6))))
    xs = np.arange(-half, half + 1.0)
    X = q[:, None, 0] + xs[None] * n[:, None, 0]; Y = q[:, None, 1] + xs[None] * n[:, None, 1]
    prof = ndi.map_coordinates(od, [Y, X], order=1, mode="nearest")
    prof = ndi.uniform_filter1d(prof, win, axis=0, mode="nearest")
    W = 1.0 - mask_at(other, Y, X)
    W = W * (np.abs(xs)[None] <= 2.5 * np.maximum(r0, 2.0)[:, None] + 6.0)
    rs = np.unique(np.round(np.geomspace(0.5, max(0.9 * half, 4.0), 30), 2))      # the same grid whatever the footprint
    xs_w = np.arange(-half - 8, half + 9.0)
    T = cyl_profiles(p["psf"] if blur is None else blur, rs, xs_w)
    omax = float(np.clip(0.8 * rmed, 1.5, 4.0)); offs = np.linspace(-omax, omax, 9)
    N = len(q); best = np.full(N, np.inf); br = np.full(N, rmed); bo = np.zeros(N); ba = np.zeros(N)
    Wp = W * prof; tot = (W * prof * prof).sum(1)
    step = offs[1] - offs[0]
    R_all, C_all = _profile_lsq(W, Wp, tot, xs, np.stack([np.interp(xs[None] - offs[:, None], xs_w, T[ir]) for ir in range(len(rs))]))
    # every radius at once: its best offset, and the offset between grid steps (vertex of the parabola through the best
    # offset and its two neighbours) ...
    take = lambda a, i: np.take_along_axis(a, i[:, None], 1)[:, 0]
    j = np.argmin(R_all, 1); rmin = take(R_all, j)                                    # (radii, N)
    jm = np.clip(j, 1, len(offs) - 2); a_, b_, c_ = take(R_all, jm - 1), take(R_all, jm), take(R_all, jm + 1)
    with np.errstate(all="ignore"):
        den = a_ - 2 * b_ + c_; ok_ = np.isfinite(den) & (den > 1e-12) & (j == jm)
        sub = np.where(ok_, 0.5 * (a_ - c_) / np.where(ok_, den, 1.0), 0.0)
    # ... then the first radius with the smallest residual: what a pass over the radii in order keeps when it takes
    # only a strictly smaller residual (a NaN is never taken)
    key = np.where(np.isnan(rmin), np.inf, rmin); w = np.argmin(key, 0); cols = np.arange(N); m = key[w, cols] < np.inf
    best[m] = rmin[w, cols][m]; br[m] = rs[w][m]; bo[m] = (offs[j[w, cols]] + np.clip(sub[w, cols], -0.5, 0.5) * step)[m]
    ba[m] = C_all[w, j[w, cols], cols][m]
    return bo, br, ba, best


def symmetry_offsets(od, q, r0, other, max_shift=3.0):
    """Sideways offset of the vessel's axis at every sample of q: the point about which the cross-section of the mean
    OD (above a linear baseline, smoothed 2 px along the vessel) is most nearly its own mirror image, i.e. the c that
    maximises sum over t of w(c + t) w(c - t). Pixels of other vessels count as zero on both sides. Returns offsets
    (px along the normal) and the profile's amplitude (the weight of each offset)."""
    n = normals(q); N = len(q); rmed = float(np.median(r0))
    Wd = float(np.clip(rmed + 4.0, 5.0, 16.0)); t = np.arange(-Wd - max_shift, Wd + max_shift + 1e-9, 0.25)
    X = q[:, None, 0] + t[None] * n[:, None, 0]; Y = q[:, None, 1] + t[None] * n[:, None, 1]
    prof = ndi.map_coordinates(od, [Y, X], order=1, mode="nearest")
    prof = ndi.gaussian_filter1d(prof, 2.0, axis=0, mode="nearest")
    k = 8; lo = np.median(prof[:, :k], 1); hi = np.median(prof[:, -k:], 1)
    w = np.clip(prof - (lo[:, None] + (hi - lo)[:, None] * ((t - t[0]) / (t[-1] - t[0]))[None]), 0, None)
    w = w * (1.0 - mask_at(other, Y, X))
    i0 = len(t) // 2; cs = np.arange(-int(max_shift / 0.25), int(max_shift / 0.25) + 1); taus = np.arange(0, int(round((rmed + 2.0) / 0.25)) + 1)
    taus = taus[(i0 + cs.max() + taus < len(t)) & (i0 + cs.min() - taus >= 0)]
    S = np.stack([(w[:, i0 + c + taus] * w[:, i0 + c - taus]).sum(1) for c in cs], 1)
    j = S.argmax(1); jj = np.clip(j, 1, len(cs) - 2); rows = np.arange(N)
    a_, b_, c_ = S[rows, jj - 1], S[rows, jj], S[rows, jj + 1]; den = a_ - 2 * b_ + c_
    sub = np.where(np.abs(den) > 1e-12, 0.5 * (a_ - c_) / np.where(np.abs(den) > 1e-12, den, 1.0), 0.0)
    return (cs[jj] + np.clip(sub, -1, 1)) * 0.25, w.max(1)


def refine_axis(od, q, r0, other, rmed, p=P):
    """Move the path q onto the symmetry axis of the vessel's cross-section, twice; the ends (nodes) stay put."""
    for _ in range(p["axis_iters"]):
        if len(q) < 9: break
        o, amp = symmetry_offsets(od, q, r0, other)
        w = amp + 1e-6; so = p["axis_smooth"]
        osm = ndi.gaussian_filter1d(o * w, so, mode="nearest") / ndi.gaussian_filter1d(w, so, mode="nearest")
        osm = np.clip(osm, -p["axis_cap"], p["axis_cap"])
        taper = np.minimum(1.0, np.minimum(np.arange(len(q)), np.arange(len(q))[::-1]) / max(p["axis_taper"], p["axis_taper_k"] * rmed))
        q2 = smooth_path(q + (osm * taper)[:, None] * normals(q), 1.0)
        if len(q2) != len(q): r0 = np.interp(np.linspace(0, 1, len(q2)), np.linspace(0, 1, len(q)), r0)
        q = q2
    return q, r0


class OtherVessels:
    """The footprint pixels of every piece but piece k (own: owner_map), as a mask that is only read where it is
    sampled. A full-field mask per piece costs a field's worth of memory and time each time it is made: pieces x field
    bytes, 3.7 GB on a 2.8-megapixel field with 1340 pieces."""
    def __init__(self, own, k): self.own, self.k = own, k

    def window(self, y0, y1, x0, x1):
        o = self.own[y0:y1, x0:x1]; return ((o >= 0) & (o != self.k)).astype(np.float32)


def mask_at(mask, Y, X):
    """ndi.map_coordinates(mask, [Y, X], order=0, mode="constant", cval=0) for a bool array or OtherVessels, read on
    the samples' bounding box (2 px of margin; where the box meets the field's edge it is the field's edge, so every
    sample reads what it reads on the whole field)."""
    H, W = mask.own.shape if isinstance(mask, OtherVessels) else mask.shape
    y0 = max(int(np.floor(Y.min())) - 2, 0); y1 = min(int(np.ceil(Y.max())) + 3, H)
    x0 = max(int(np.floor(X.min())) - 2, 0); x1 = min(int(np.ceil(X.max())) + 3, W)
    if y1 <= y0 or x1 <= x0: return np.zeros(Y.shape, np.float32)
    win = mask.window(y0, y1, x0, x1) if isinstance(mask, OtherVessels) else mask[y0:y1, x0:x1].astype(np.float32)
    return ndi.map_coordinates(win, [Y - y0, X - x0], order=0, mode="constant", cval=0.0)


def owner_map(edges, fp):
    """For every footprint pixel the index of the nearest centreline (edge), -1 outside the footprint."""
    lab = np.zeros(fp.shape, np.int32)
    for k, e in enumerate(edges):
        cv2.polylines(lab, [np.round(e["path"]).astype(np.int32).reshape(-1, 1, 2)], False, k + 1, 1)
    idx = ndi.distance_transform_edt(lab == 0, return_distances=False, return_indices=True)
    own = lab[tuple(idx)] - 1
    own[~fp] = -1
    return own


BLURS = (0.9, 1.2, 1.6, 2.1, 2.8, 3.7, 5.0)


def fit_geometry(nodes, edges, od, D, fp, valid, p=P, log=None):
    """Centreline and radius of every edge. The chain is smoothed (more for wide vessels), moved onto the centre of
    the profile fit where that fit is confident, smoothed again; the radius is the median-filtered profile radius.
    The blur of the profile model is measured, not assumed: every edge wide enough to separate width from blur
    (fitted radius >= blur_min_r with the default blur) is fitted with each blur of BLURS and keeps the best; the
    median of those is taken as the blur of the vessels too thin to measure it on."""
    own = owner_map(edges, fp); pre = []
    for k, e in enumerate(edges):
        rmed = float(np.median(sample(D, resample(e["path"], 2.0))))
        q = smooth_path(e["path"], max(p["smooth"], 0.8 * rmed)); other = OtherVessels(own, k)
        rfp = np.maximum(sample(D, q), 0.7)
        if p["axis_iters"]: q, rfp = refine_axis(od, q, rfp, other, rmed, p)
        pre.append((rmed, q, rfp, other))
    fits = {}; chosen = {}; first = {}
    for k, (rmed, q, rfp, other) in enumerate(pre):               # first pass: the default blur, to find the resolvable edges
        if len(q) >= 7: first[k] = profile_fit(od, q, rfp, other, p, blur=p["psf_mean"])
    for k, f in first.items():
        rmed, q, rfp, other = pre[k]
        if len(q) >= 20 and float(np.median(f[1])) >= p["blur_min_r"]:
            best = None
            for b in BLURS:
                g = profile_fit(od, q, rfp, other, p, blur=b); tot = float(np.where(np.isfinite(g[3]), g[3], 0).sum())
                if best is None or tot < best[0]: best = (tot, b, g)
            fits[k] = best[2]; chosen[k] = best[1]
    blur0 = float(np.percentile(list(chosen.values()), p["blur_pct"])) if len(chosen) >= 3 else p["psf_mean"]
    blur0 = max(blur0, p["psf"])
    if log is not None: log.update(blur_sharp=blur0, blur_edges=len(chosen))
    for k, f in first.items():
        if k not in fits:
            rmed, q, rfp, other = pre[k]
            fits[k] = f if abs(blur0 - p["psf_mean"]) < 0.05 else profile_fit(od, q, rfp, other, p, blur=blur0)
    out = []
    for k, e in enumerate(edges):
        rmed, q, rfp, other = pre[k]; blur = chosen.get(k, blur0)
        if len(q) >= 7:
            o, r, a, res = fits[k]
            good = np.isfinite(res) & (a > 0.01)
            if p["axis_iters"]:
                q2 = q                                        # already on the symmetry axis
            else:                                             # the cylinder fit's own centre offset
                lim = float(np.clip(0.8 * rmed, 1.5, 4.0))
                o = np.where(good, np.clip(o, -lim, lim), 0.0)
                w = np.where(good, a, 0) + 1e-6
                so = max(4.0, rmed)
                osm = ndi.gaussian_filter1d(o * w, so, mode="nearest") / ndi.gaussian_filter1d(w, so, mode="nearest")
                taper = np.minimum(1.0, np.minimum(np.arange(len(q)), np.arange(len(q))[::-1]) / max(6.0, rmed))   # nodes stay put
                q2 = q + (osm * taper)[:, None] * normals(q)
                q2 = smooth_path(q2, 1.5)
            r = np.where(good, r, rfp)
            r = ndi.median_filter(r, size=min(len(r), 15), mode="nearest")
            r = ndi.gaussian_filter1d(r, 3.0, mode="nearest")
            amp = ndi.gaussian_filter1d(np.where(good, a, 0.0), 3.0, mode="nearest")
        else:
            q2 = q; r = rfp; amp = np.zeros(len(q))
        if len(r) != len(q2):
            x0, x1 = np.linspace(0, 1, len(r)), np.linspace(0, 1, len(q2))
            r = np.interp(x1, x0, r); amp = np.interp(x1, x0, amp)
        out.append(dict(e, xy=q2, r=r, amp=amp, blur=blur))
    return out


# ------------------------------------------------------------------ the whole fit
def fit(od, vz, valid, p=None, debug=False, rec=None, ev=None):
    """rec: None, or a callable rec(stage, **data) handed what each stage made (evidence, footprint, skeleton, pruned,
    extended, merged, priced, geometry), for a record of the steps. ev: evidence(od, vz, valid, p) when it is at hand
    already (it is not changed here)"""
    p = dict(P, **(p or {}))
    log = {}
    valid = np.asarray(valid, bool)
    kw = {} if rec is None else dict(rec=rec)
    if ev is None: ev = evidence(od, vz, valid, p)
    log["motion_z99"] = ev["motion_z99"]
    if rec is not None: rec("evidence", ev=ev, valid=valid, p=p)
    fp = footprint(ev, vz, valid, p, log, **kw)
    nodes, edges, D, fd, nsp = graph_of(fp, valid, p, **kw)
    log["spurs_1"] = nsp; log["free_ends_before"] = int(sum(SG.degrees(nodes, edges) == 1))
    add, nb = extend_free_ends(nodes, edges, fp, ev, valid, D, fd, p)
    log["bridges"] = nb
    if nb:
        fp2 = fp | ndi.binary_dilation(add, iterations=1) & valid
        fp2, _, _ = fill_holes(fp2, ev, valid, p)
        nodes, edges, D2, fd, nsp2 = graph_of(fp2, valid, p, **kw)
        log["spurs_2"] = nsp2
    else:
        fp2 = fp
    if rec is not None: rec("extended", bridges=add, footprint=fp2, nodes=nodes, edges=edges, count=nb)
    log["edges_before_pricing"] = len(edges)
    Dg = ndi.distance_transform_edt(fp2)
    nodes, edges, nm = merge_junctions(nodes, edges, Dg, p)
    if rec is not None: rec("merged", nodes=nodes, edges=edges, count=nm)
    nodes, edges, removed = consolidate(nodes, edges, ev, Dg, fd, p, log)
    nodes, edges, nm2 = merge_junctions(nodes, edges, Dg, p); log["junctions_merged"] = nm + nm2
    nodes, edges = SG.merge_deg2(nodes, edges)
    if rec is not None: rec("priced", nodes=nodes, edges=edges, removed=removed, merged_after=nm2, log=dict(log))
    D = Dg
    ge = fit_geometry(nodes, edges, np.asarray(od, np.float32), D, fp2, valid, p, log)
    if rec is not None: rec("geometry", edges=ge, nodes=nodes, blur=log.get("blur_sharp"), blur_edges=log.get("blur_edges"))
    F = to_export(nodes, ge, vz, ev, fd, p)
    F["log"] = log
    if debug: F["debug"] = dict(ev=ev, fp=fp, fp2=fp2, D=D, removed=removed)
    return F


def to_export(nodes, ge, vz, ev, fd, p=P):
    """The previous pipeline's network format, so that its scoring reads it: export = list of edges (u, vv node
    indices, xy interior points, r radius per point in px, v speed px/frame), nodes (n, 2), conf per edge."""
    N = np.array([n["xy"] for n in nodes], float).reshape(-1, 2)
    deg = np.zeros(len(N), int)
    for e in ge: deg[e["u"]] += 1; deg[e["v"]] += 1
    ex, conf = [], []
    for e in ge:
        xy = np.asarray(e["xy"], float); r = np.asarray(e["r"], float)
        if len(xy) > 2:
            inner, rin = xy[1:-1], r[1:-1]
        else:
            inner, rin = xy[:0], r[:0]
        if len(inner) == 0:
            inner = (0.5 * (xy[0] + xy[-1]))[None]; rin = np.array([r.mean()])
        L = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())
        zc = sample(ev["w"], xy); vv = sample(vz, xy)
        ex.append(dict(xy=inner.astype(np.float32), r=rin.astype(np.float32), u=int(e["u"]), vv=int(e["v"]), v=float("nan"),
                       z=np.zeros(len(inner), np.float32), kappa=np.zeros(len(inner), np.float32), c=float(np.median(e["amp"])), layer=0.0, sigma=float(e.get("blur", 0.0))))
        conf.append(dict(length=L, evidence=float(zc.mean()), residual_support=float((vv >= p["var_support"]).mean()), var_z=float(np.median(vv)),
                         open_end=bool((deg[e["u"]] == 1 and sample(fd, N[e["u"]][None])[0] > p["edge_margin"]) or
                                       (deg[e["v"]] == 1 and sample(fd, N[e["v"]][None])[0] > p["edge_margin"])),
                         dir_conf=float("nan"), v_lag=float("nan"), sigma_pos=float("nan"), sigma_r=float("nan"), evidence_flow=float("nan"), flow_support=float("nan")))
        # node positions: where the smoothed centreline actually ends
    return dict(export=ex, nodes=N, conf=conf)

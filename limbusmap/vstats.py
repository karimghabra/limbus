"""Vessel statistics of one recording from a pipeline output folder.

    python vstats.py FOLDER [--out DIR] [--name NAME] [--no-figures] [--field DIR]

FOLDER holds fit/vessels.pkl, fit/resolved.pkl, field/maps.npz, field/hvp.npy and fit.json (the output of
play/fit_field.py). Written to DIR (default FOLDER/stats):

    vessels.csv      one row per vessel, every parameter (columns described in COLUMNS)
    network.json     the per-network parameters, the Murray's-law table, the pulse analysis, the settings used
    junctions.csv    one row per junction: kind, arm diameters, Murray ratio, flow in / out
    profiles.npz     along-vessel diameter and speed profiles, speed time series
    dashboard.png    one page (unless --no-figures; drawn by vfig.py)

Everything is also available from Python: analyse(...) takes the arrays and returns the same tables, so windows and
synthetic recordings go through the same code.

Units: lengths um or mm, speeds um/s, flow pL/s (1 pL/s = 0.06 nL/min), shear rate 1/s, curvature rad/mm.

Ported from the vessel statistics prototype (vstats.py), unchanged apart from package imports."""
import sys, os, json, pickle, csv, argparse, warnings, numpy as np
warnings.filterwarnings("ignore")
from scipy import ndimage as ndi
from . import vgeom as G
from . import vspeed as VSP

UM = 3.26                 # um per pixel (ruler imaged through the camera)
SIGMA_UM = 24.0           # smoothing scale of the centreline for curvature and tortuosity (Gaussian sigma along the path)
TRIM_UM = 16.0            # cut from each end of a vessel before tortuosity (the medial axis bends into the junction)
NEAR_LIMIT = 7.0          # px per frame: on the twins 9 of 11 aliased speeds were reported above this
CONF, VMIN, VMAX, MINLEN = 0.05, 0.3, 9.5, 14      # the pipeline's rule for a reportable speed (px/frame, px)
RESOLVED_UM = 20.0        # from here up the pipeline's diameter is the fitted width; below it is from contrast
MEASURED_UM = 30.0        # from here up the fitted width is treated as a measurement (see the twin check in the report)
DC_UM = 7.65              # red-cell diameter in the profile factor below
MIN_TORT_UM = 150.0       # a vessel shorter than this has no tortuosity value (three smoothing lengths after the trim)
BLOCK_S = 1.0             # time blocks for the speed's spread and bootstrap
STRETCH_PX = 60           # stretches for the along-vessel speed profile

COLUMNS = dict(
    recording="name of the recording", vessel="vessel id of the pipeline (one id through crossings and along the trunk)",
    pieces="number of fitted pieces chained into this vessel", x_px="x of the vessel's midpoint, field pixels", y_px="y of the midpoint",
    length_mm="arc length of the smoothed centreline, end to end", chord_mm="straight distance between its ends",
    touches_border="an end lies within 6 px of the edge of the fitted field (the vessel continues outside)",
    d_um="diameter: median fitted width (source width) or the contrast-equivalent diameter (source contrast)",
    d_source="width | contrast", d_class="measured (>= 30 um) | provisional (20-30 um, width) | unresolved (< 20 um, from contrast)",
    d_profile_um="median of the along-vessel width profile, ends and joins left out (um); the pipeline's d_um is taken per piece",
    d_iqr_um="interquartile range of the width profile along the vessel", d_cv_along="its robust coefficient of variation (1.4826 MAD / median)",
    d_taper_um_per_mm="slope of the width profile along the vessel in the direction of flow where known, else along the path",
    speed_um_s="red-cell speed along the centreline, magnitude, whole recording (correlation-function estimator)",
    speed_px_frame="the same, signed along the stored path, px per frame", speed_score="peak correlation", speed_conf="peak minus the best peak of the opposite direction",
    speed_reportable="confidence > 0.05, 0.3 <= |v| <= 9.5 px/frame, at least 14 px long", speed_near_limit="|v| above 7 px/frame: may be the alias of a faster vessel; read as a lower bound",
    speed_se_um_s="bootstrap standard error over 1 s blocks", speed_lo_um_s="2.5 % of the bootstrap", speed_hi_um_s="97.5 %",
    speed_sd_time_um_s="standard deviation of the speed of consecutive 1 s blocks", speed_cv_time="that over the mean of the blocks",
    speed_sd_along_um_s="standard deviation between 60 px stretches of the vessel", speed_blocks="number of 1 s blocks used",
    speed_pipeline_um_s="the pipeline's own speed (lag search; locks to n +- 0.2 px/frame)", speed_pipeline_reportable="the pipeline's flag",
    heading_deg="direction of flow, degrees counter-clockwise from +x of the field (image y points down), from upstream end to downstream end",
    flow_pl_s="volumetric flow pi/4 d^2 v / f(d), f the profile factor (1.42 at 20 um, 1.54 at 50 um), where the diameter is a width and the speed reportable", flow_class="as d_class when flow is given",
    shear_rate_s="wall shear rate 8 (v / f(d)) / d (1/s), same condition",
    tort_dm="distance metric: arc / chord", tort_soam_rad_mm="sum of angles: total absolute turning / length", tort_k2_mm2="mean squared curvature",
    tort_icm="inflection count metric: (inflections + 1) x arc / chord", inflections="number of inflections", turn_rad="total absolute turning angle",
    tort_length_mm="length the tortuosity was computed on (after the trim)",
    generation="junction hops from the widest vessel of its connected network (0 = that vessel)", role="diverging | converging | mixed | unknown: from the flow directions at its junctions",
    line_contrast="median line contrast of the mean optical density along the path (second derivative across, scale-normalised)",
    d_learned_um="learned annotators only: the diameter head's lumen diameter (um), given where d_um is under 30 um (beside it, not in its place: d_um, d_class and the flows keep the fitted value); calibrated on synthetic vessels",
    d_learned_raw_um="learned annotators only: the same for every vessel, also where the fitted width (d_um from 30 um) is kept",
    d_learned_col_um="learned annotators only: the diameter head's red-cell-column diameter (um), every vessel")


# ------------------------------------------------------------------ helpers
def profile_factor(d_um):
    """Axial (centreline) red-cell speed over mean blood speed, as a function of diameter: the function of Koutsiaris
    used by the slit-lamp literature (as printed in Brennan et al. 2021 Sci Rep 11:7660): 1 for d <= 0.6 Dc, else
    1.58 (1 - exp(-sqrt(2 d / Dc))), Dc = 7.65 um. 1.27 at 10 um, 1.42 at 20 um, 1.54 at 50 um, 1.57 at 100 um."""
    d = np.asarray(d_um, float); return np.where(d <= 0.6 * DC_UM, 1.0, 1.58 * (1 - np.exp(-np.sqrt(2 * np.maximum(d, 1e-9) / DC_UM))))


def _interior(n, breaks, r, pad_min=8.0):
    """samples of a vessel path away from its ends and from the joins between its pieces"""
    keep = np.ones(n, bool); pad = int(max(pad_min, 1.5 * float(np.median(r))))
    for b in list(breaks) + [n - 1]:
        keep[max(0, b - pad):min(n, b + pad + 1)] = False
    if keep.sum() < max(6, n // 5): keep[:] = False; keep[n // 3:max(n // 3 + 1, 2 * n // 3)] = True
    return keep


def _line_contrast(od, valid):
    """thin.Line of the mean optical density: scale-normalised second derivative across a path, largest over 5
    scales, median along the path. Returns a function of the path (nan when the pipeline's module is not importable)."""
    try:
        from . import thin as TH
        line = TH.Line(od, valid); return lambda P: float(line.of(np.asarray(P, float)))
    except Exception:
        return lambda P: float("nan")


def kymograph(Hv, P, half=1.0):
    return VSP.kymograph(Hv, P, half)


def _raster(shape, V, radius=True):
    import cv2
    m = np.zeros(shape, np.uint8)
    for v in V:
        P = np.round(v["path"]).astype(np.int32); r = v["r_draw"]
        if radius:
            for i in range(len(P) - 1): cv2.line(m, tuple(P[i]), tuple(P[i + 1]), 1, int(max(1, round(2 * 0.5 * (r[i] + r[i + 1])))))
        else: cv2.polylines(m, [P.reshape(-1, 1, 2)], False, 1, 1)
    return m > 0


# ------------------------------------------------------------------ per vessel
def vessel_rows(V, R, od, valid, Hv, fps, um=UM, name="", sigma_um=SIGMA_UM, speed=True, keep_prod=False):
    """One dict per vessel. V: fit/vessels.pkl (or vessels.vessel_paths(R) with d_um set); Hv (T, H, W) or None."""
    H, W = valid.shape; edge_dist = ndi.distance_transform_edt(valid); rows = []; prods = {}; line = _line_contrast(od, valid) if od is not None else (lambda P: float('nan'))
    for v in V:
        P = np.asarray(v["path"], float); r = np.asarray(v["r"], float); n = len(P); vid = int(v["id"])
        d_um = float(v.get("d_um", np.nan)); src = v.get("d_from") or ("width" if d_um > RESOLVED_UM else "contrast")
        if not np.isfinite(d_um): d_um = 2 * um * float(np.median(r)); src = "width" if d_um >= RESOLVED_UM else "contrast"
        cls = "unresolved" if src != "width" else ("measured" if d_um >= MEASURED_UM else "provisional")
        keep = _interior(n, v.get("breaks", [0]), r); prof = 2 * um * r
        dp = float(np.median(prof[keep])); q1, q3 = np.percentile(prof[keep], [25, 75]); mad = float(np.median(np.abs(prof[keep] - dp)))
        s_mm = np.arange(n) * um * 1e-3; taper = float(np.polyfit(s_mm[keep], prof[keep], 1)[0]) if keep.sum() >= 20 else np.nan
        ends = np.array([edge_dist[int(np.clip(round(p[1]), 0, H - 1)), int(np.clip(round(p[0]), 0, W - 1))] for p in (P[0], P[-1])])
        row = dict(recording=name, vessel=vid, pieces=len(v.get("edges", [0])), x_px=float(P[n // 2, 0]), y_px=float(P[n // 2, 1]), touches_border=bool((ends <= 6).any()),
                   d_um=d_um, d_source=src, d_class=cls, d_profile_um=dp, d_iqr_um=float(q3 - q1), d_cv_along=1.4826 * mad / max(dp, 1e-9), d_taper_um_per_mm=taper,
                   line_contrast=line(P))
        if "d_learned_um" in v:                                  # a learned annotator's extra diameters (annotate.py)
            row.update(d_learned_um=float(v["d_learned_um"]), d_learned_raw_um=float(v.get("d_learned_raw_um", np.nan)), d_learned_col_um=float(v.get("d_learned_col_um", np.nan)))
        t0 = G.tortuosity(P, um, sigma_um, 0.0); row.update(length_mm=t0["length_mm"], chord_mm=t0["chord_mm"])
        if t0["length_mm"] * 1e3 >= MIN_TORT_UM + 2 * TRIM_UM:
            t = G.tortuosity(P, um, sigma_um, TRIM_UM)
            row.update(tort_dm=t["dm"], tort_soam_rad_mm=t["soam"], tort_k2_mm2=t["k2"], tort_icm=t["icm"], inflections=t["n_infl"], turn_rad=t["turn_rad"], tort_length_mm=t["length_mm"])
        else: row.update(tort_dm=np.nan, tort_soam_rad_mm=np.nan, tort_k2_mm2=np.nan, tort_icm=np.nan, inflections=np.nan, turn_rad=np.nan, tort_length_mm=np.nan)
        # speed
        vp = float(v.get("v", np.nan)); row.update(speed_pipeline_um_s=abs(vp) * um * fps if np.isfinite(vp) else np.nan, speed_pipeline_reportable=bool(v.get("reportable", False)))
        sp = dict(speed_um_s=np.nan, speed_px_frame=np.nan, speed_score=0.0, speed_conf=0.0, speed_reportable=False, speed_near_limit=False, speed_se_um_s=np.nan, speed_lo_um_s=np.nan,
                  speed_hi_um_s=np.nan, speed_sd_time_um_s=np.nan, speed_cv_time=np.nan, speed_sd_along_um_s=np.nan, speed_blocks=0)
        if speed and Hv is not None and n >= MINLEN:
            K = kymograph(Hv, P); vv, sc, conf, prod = VSP.speed(K, VMAX + 0.5); k = um * fps
            rep = bool(np.isfinite(vv) and conf > CONF and VMIN <= abs(vv) <= VMAX)
            sp.update(speed_um_s=abs(vv) * k, speed_px_frame=vv, speed_score=sc, speed_conf=conf, speed_reportable=rep, speed_near_limit=bool(abs(vv) > NEAR_LIMIT))
            if rep:
                lo, hi = (max(VMIN, 0.4 * abs(vv)), min(VMAX + 0.5, 2.5 * abs(vv) + 0.5)); ar = (lo, hi) if vv > 0 else (-hi, -lo); blk = int(round(BLOCK_S * fps))
                se, b_lo, b_hi, nb = VSP.bootstrap(prod, blk, VMAX + 0.5, around=ar)
                vb, sb, live = VSP.per_block(prod, blk, VMAX + 0.5, around=ar); okb = np.isfinite(vb) & (live > 0.5)
                sp.update(speed_se_um_s=se * k, speed_lo_um_s=min(abs(b_lo), abs(b_hi)) * k if np.isfinite(b_lo) else np.nan, speed_hi_um_s=max(abs(b_lo), abs(b_hi)) * k if np.isfinite(b_lo) else np.nan, speed_blocks=int(okb.sum()))
                if okb.sum() >= 3: sp.update(speed_sd_time_um_s=float(np.std(np.abs(vb[okb]), ddof=1)) * k, speed_cv_time=float(np.std(np.abs(vb[okb]), ddof=1) / max(np.mean(np.abs(vb[okb])), 1e-9)))
                if n >= 2 * STRETCH_PX:
                    ns = n // STRETCH_PX; cuts = np.linspace(0, n, ns + 1).astype(int); vs_ = []
                    for a, b in zip(cuts[:-1], cuts[1:]):
                        e = VSP.estimate(VSP.total(VSP.products(K[:, a:b], VMAX + 0.5)), VMAX + 0.5, around=ar); vs_.append(abs(e[0]))
                    v["speed_along"] = (0.5 * (cuts[:-1] + cuts[1:]), np.array(vs_) * k)
                    if np.isfinite(vs_).sum() >= 2: sp.update(speed_sd_along_um_s=float(np.nanstd(vs_, ddof=1)) * k)
                if keep_prod: prods[vid] = (prod, ar)
        row.update(sp)
        # direction, flow, shear
        if row["speed_reportable"]:
            a, b = (P[0], P[-1]) if row["speed_px_frame"] > 0 else (P[-1], P[0]); row["heading_deg"] = float(np.degrees(np.arctan2(-(b[1] - a[1]), b[0] - a[0])))
            if np.isfinite(taper) and row["speed_px_frame"] < 0: row["d_taper_um_per_mm"] = -taper
        else: row["heading_deg"] = np.nan
        if row["speed_reportable"] and src == "width":
            vm = row["speed_um_s"] / float(profile_factor(d_um)); row.update(flow_pl_s=np.pi / 4 * d_um ** 2 * vm * 1e-3, shear_rate_s=8 * vm / d_um, flow_class=cls)
        else: row.update(flow_pl_s=np.nan, shear_rate_s=np.nan, flow_class="")
        rows.append(row)
    return rows, prods


# ------------------------------------------------------------------ junctions, roles, generations, Murray
def edge_speeds(R, Hv, min_len=30):
    """Speed of every fitted piece on its own (signed along u -> vv, px/frame), where it is reportable by the same
    rule as a vessel's: {edge: v}. Independent of how pieces were chained into vessels."""
    nodes = np.asarray(R["nodes"], float)[:, :2]; out = {}
    for k, e in enumerate(R["export"]):
        P = G.resample(np.vstack([nodes[e["u"]], np.asarray(e["xy"], float)[:, :2], nodes[e["vv"]]]))
        if len(P) < min_len: continue
        v, sc, conf, _ = VSP.speed(kymograph(Hv, P), VMAX + 0.5)
        if np.isfinite(v) and conf > CONF and VMIN <= abs(v) <= VMAX: out[k] = float(v)
    return out


def junction_table(V, R, rows, um=UM, name="", own=None, fps=None):
    """Per junction of the network: arm diameters, Murray ratio, and the flow directions and flows of its arms: once
    from the speed of the vessel each arm belongs to, and (own = edge_speeds) once from each arm's own speed."""
    ex = R["export"]; nodes = np.asarray(R["nodes"], float)[:, :2]; keys = list(R.get("keys", range(len(nodes)))); byv = {r["vessel"]: r for r in rows}
    edge_v, edge_fwd = {}, {}                      # edge -> vessel, and whether the stored path of the vessel runs u -> vv on it
    for v in V:
        for k, rev in v.get("edges", []): edge_v[k] = v["id"]; edge_fwd[k] = not rev
    def arm_d(k):
        r = np.atleast_1d(np.asarray(ex[k]["r"], float)); n = len(r)
        if n < 6: return 2 * um * float(np.median(r))
        pad = int(min(max(8, 1.5 * np.median(r)), n // 3)); return 2 * um * float(np.median(r[pad:n - pad]))
    inc = {}
    for k, e in enumerate(ex):
        if e["u"] == e["vv"]: continue
        inc.setdefault(e["u"], []).append((k, "u")); inc.setdefault(e["vv"], []).append((k, "vv"))
    out = []
    for j in R.get("junctions", []):
        try: nd = keys.index(j["key"])
        except ValueError: continue
        arms = inc.get(nd, []); row = dict(recording=name, node=int(nd), x_px=float(nodes[nd][0]), y_px=float(nodes[nd][1]), kind=j["kind"], degree=len(arms))
        ds, flows, into, vess = [], [], [], []
        for k, end in arms:
            vid = edge_v.get(k); vr = byv.get(vid); d = arm_d(k); ds.append(d); vess.append(vid)
            if vr is None or not vr["speed_reportable"]: into.append(None); flows.append(np.nan); continue
            along_uv = (vr["speed_px_frame"] > 0) == edge_fwd[k]                # flow runs u -> vv on this edge
            into.append(bool(along_uv == (end == "vv")))                         # towards this node
            flows.append(np.pi / 4 * d ** 2 * vr["speed_um_s"] / float(profile_factor(d)) * 1e-3 if d >= RESOLVED_UM else np.nan)
        row.update(arm_d_um=[round(x, 2) for x in ds], arm_vessel=vess, arm_in=into, arm_flow_pl_s=[None if not np.isfinite(x) else round(float(x), 2) for x in flows])
        if own is not None and len(arms) == 3 and all(k in own for k, _ in arms):
            oin = [bool((own[k] > 0) == (end == "vv")) for k, end in arms]; nin = sum(oin); row["own_pattern"] = {1: "diverging", 2: "converging"}.get(nin, "inconsistent")
            if nin in (1, 2) and min(ds) >= RESOLVED_UM:
                q = [np.pi / 4 * d ** 2 * abs(own[k]) * um * fps / float(profile_factor(d)) * 1e-3 for (k, _), d in zip(arms, ds)]
                qi = sum(f for f, i_ in zip(q, oin) if i_); qo = sum(f for f, i_ in zip(q, oin) if not i_); row["own_q_imbalance"] = float((qi - qo) / (0.5 * (qi + qo)))
                par = [i for i, x in enumerate(oin) if x == (nin == 1)][0]; row["own_parent_is_widest"] = bool(par == int(np.argmax(ds)))
        if len(arms) == 3:
            o = np.argsort(ds)[::-1]; d0, d1, d2 = (ds[i] for i in o); row.update(d_parent_um=d0, d_daughters_um=[d1, d2], all_resolved=bool(d2 >= RESOLVED_UM), all_measured=bool(d2 >= MEASURED_UM))
            row["murray_ratio"] = float((d1 ** 3 + d2 ** 3) / d0 ** 3); row["area_ratio"] = float((d1 ** 2 + d2 ** 2) / d0 ** 2); row["asymmetry"] = float(d2 / d1)
            row["exponent"] = _junction_exponent(d0, d1, d2)
            if all(x is not None for x in into):
                nin = sum(into); row["flow_pattern"] = {1: "diverging", 2: "converging"}.get(nin, "inconsistent")
                if nin in (1, 2) and all(np.isfinite(flows)):
                    qi = sum(f for f, i_ in zip(flows, into) if i_); qo = sum(f for f, i_ in zip(flows, into) if not i_); row.update(q_in_pl_s=float(qi), q_out_pl_s=float(qo), q_imbalance=float((qi - qo) / (0.5 * (qi + qo))))
                    par = [i for i, x in enumerate(into) if x == (nin == 1)][0]; row["parent_by_flow_is_widest"] = bool(par == o[0])
            else: row["flow_pattern"] = "unknown"
        out.append(row)
    return out


def _junction_exponent(d0, d1, d2):
    """x with d0^x = d1^x + d2^x (nan when the parent is not wider than both daughters, or x is outside 0.5-10)"""
    if not (d0 > d1 >= d2 > 0): return float("nan")
    f = lambda x: (d1 / d0) ** x + (d2 / d0) ** x - 1.0
    lo, hi = 0.5, 10.0
    if f(lo) < 0 or f(hi) > 0: return float("nan")
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0: lo = mid
        else: hi = mid
    return float(0.5 * (lo + hi))


def roles_and_generations(rows, J):
    byv = {r["vessel"]: r for r in rows}; pat = {}; adj = {}
    for j in J:
        vs = [x for x in j["arm_vessel"] if x is not None]
        for a in vs:
            for b in vs:
                if a != b: adj.setdefault(a, set()).add(b)
        if j.get("flow_pattern") in ("diverging", "converging") and j["kind"] == "junction":
            for a in set(vs): pat.setdefault(a, set()).add(j["flow_pattern"])
    for r in rows:
        p = pat.get(r["vessel"], set()); r["role"] = "unknown" if not p else ("mixed" if len(p) > 1 else next(iter(p)))
    # generation: hops from the widest vessel of each connected network
    seen = set();
    for r in rows: r["generation"] = np.nan
    order = sorted(rows, key=lambda r: -(r["d_um"] if r["d_source"] == "width" else 0.0))
    for root in order:
        if root["vessel"] in seen or root["vessel"] not in adj: continue
        root["generation"] = 0; seen.add(root["vessel"]); front = [root["vessel"]]; g = 0
        while front:
            g += 1; nxt = []
            for a in front:
                for b in adj.get(a, ()):
                    if b not in seen and b in byv: seen.add(b); byv[b]["generation"] = g; nxt.append(b)
            front = nxt
    return rows


# ------------------------------------------------------------------ network
def network_stats(V, R, rows, J, valid, um=UM, field=None):
    """Per-network parameters inside `field` (default: the fitted field)."""
    field = valid if field is None else field; H, W = field.shape; area = float(field.sum()) * (um * 1e-3) ** 2
    ins = lambda p: bool(field[int(np.clip(round(p[1]), 0, H - 1)), int(np.clip(round(p[0]), 0, W - 1))])
    byv = {r["vessel"]: r for r in rows}; L = 0.0; Lcls = dict(measured=0.0, provisional=0.0, unresolved=0.0)
    for v in V:
        P = np.asarray(v["path"], float); m = field[np.clip(np.round(P[:, 1]).astype(int), 0, H - 1), np.clip(np.round(P[:, 0]).astype(int), 0, W - 1)]
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1); l = float((seg * (m[:-1] & m[1:])).sum()) * um * 1e-3; L += l; Lcls[byv[v["id"]]["d_class"]] += l
        r = np.asarray(v["r"], float); d = byv[v["id"]]["d_um"]
        v["r_draw"] = r if byv[v["id"]]["d_source"] == "width" else np.full(len(r), 0.5 * d / um)
    rib = _raster((H, W), V, True) & field; skel = _raster((H, W), V, False) & field
    Dk, Dk_se, Sk, _ = G.box_dimension(skel, field=field); Da, Da_se, _, _ = G.box_dimension(rib, field=field)
    nj = [j for j in J if ins((j["x_px"], j["y_px"]))]; kinds = lambda k: sum(1 for j in nj if j["kind"] == k)
    X = [x for x in R.get("crossings", []) if x["kind"] in ("crossing", "contact") and ins(x["p"])]
    ex = R["export"]; nodes_used = set();
    for e in ex: nodes_used.add(e["u"]); nodes_used.add(e["vv"])
    comp = _components(len(R["nodes"]), [(e["u"], e["vv"]) for e in ex]); ncomp = len({comp[n] for n in nodes_used})
    deg = np.zeros(len(R["nodes"]), int)
    for e in ex: deg[e["u"]] += 1; deg[e["vv"]] += 1
    gens = np.array([r["generation"] for r in rows], float)
    out = dict(field_mm2=area, vessels=len(V), length_mm=L, length_density_mm_mm2=L / area, length_density_by_class={k: x / area for k, x in Lcls.items()},
               area_fraction=float(rib.sum() / max(field.sum(), 1)), junctions=kinds("junction"), t_contacts=kinds("t-contact"), crossings=len(X),
               junction_density_mm2=kinds("junction") / area, t_contact_density_mm2=kinds("t-contact") / area, crossing_density_mm2=len(X) / area,
               branch_point_density_mm2=(kinds("junction") + kinds("t-contact")) / area, free_ends=int((deg == 1).sum()), loops=int(len(ex) - len(nodes_used) + ncomp), components=int(ncomp),
               fractal_dim_centreline=Dk, fractal_dim_centreline_se=Dk_se, fractal_dim_area=Da, fractal_dim_area_se=Da_se, box_sizes_px=[int(x) for x in Sk],
               generation_max=float(np.nanmax(gens)) if np.isfinite(gens).any() else None, generation_median=float(np.nanmedian(gens)) if np.isfinite(gens).any() else None,
               mean_vessel_length_mm=float(np.mean([r["length_mm"] for r in rows])) if rows else None)
    return out


def _components(n, pairs):
    par = list(range(n))
    def find(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    for a, b in pairs: par[find(a)] = find(b)
    return [find(i) for i in range(n)]


def murray_summary(J):
    out = {}
    for key, cond in (("resolved", "all_resolved"), ("measured", "all_measured")):
        for kind in ("junction", "any"):
            S = [j for j in J if j.get(cond) and j.get("degree") == 3 and (kind == "any" or j["kind"] == "junction")]
            m = np.array([j["murray_ratio"] for j in S]); x = np.array([j["exponent"] for j in S]); a = np.array([j["area_ratio"] for j in S])
            out[f"{key}_{kind}"] = dict(n=len(S), murray_ratio_median=float(np.median(m)) if len(S) else None, murray_ratio_iqr=[float(q) for q in np.percentile(m, [25, 75])] if len(S) else None,
                                        exponent_median=float(np.nanmedian(x)) if np.isfinite(x).any() else None, exponent_n=int(np.isfinite(x).sum()), area_ratio_median=float(np.median(a)) if len(S) else None)
    pats = [j.get("flow_pattern") for j in J if j.get("degree") == 3 and j["kind"] == "junction"]
    out["flow_patterns"] = {k: pats.count(k) for k in ("diverging", "converging", "inconsistent", "unknown")}
    imb = np.array([j["q_imbalance"] for j in J if j.get("q_imbalance") is not None and j["kind"] == "junction"], float)
    out["flow_balance"] = dict(n=int(len(imb)), median_abs_imbalance=float(np.median(np.abs(imb))) if len(imb) else None, median_imbalance=float(np.median(imb)) if len(imb) else None)
    op = [j["own_pattern"] for j in J if "own_pattern" in j and j["kind"] == "junction"]; oi = np.array([j["own_q_imbalance"] for j in J if "own_q_imbalance" in j and j["kind"] == "junction"], float)
    ow = [j["own_parent_is_widest"] for j in J if "own_parent_is_widest" in j and j["kind"] == "junction"]
    out["own_speeds"] = dict(junctions=len(op), patterns={k: op.count(k) for k in ("diverging", "converging", "inconsistent")}, flow_balance_n=int(len(oi)), median_abs_imbalance=float(np.median(np.abs(oi))) if len(oi) else None,
                             median_imbalance=float(np.median(oi)) if len(oi) else None, parent_is_widest=float(np.mean(ow)) if ow else None)
    pw = [j["parent_by_flow_is_widest"] for j in J if "parent_by_flow_is_widest" in j and j["kind"] == "junction"]
    out["parent_by_flow_is_widest"] = dict(n=len(pw), share=float(np.mean(pw)) if pw else None)
    return out


# ------------------------------------------------------------------ speed against diameter
def speed_diameter_fit(rows):
    """log-log regression of speed on diameter over vessels with a reportable speed: v = a d^b; for every diameter
    source, and for the width-measured ones alone. Returns exponent, its standard error, a (um/s at 1 um), n, r."""
    out = {}
    for key, sel in (("all", lambda r: True), ("width", lambda r: r["d_source"] == "width"), ("measured", lambda r: r["d_class"] == "measured")):
        S = [r for r in rows if r["speed_reportable"] and sel(r)]
        if len(S) < 6: out[key] = dict(n=len(S)); continue
        x = np.log([r["d_um"] for r in S]); y = np.log([r["speed_um_s"] for r in S]); A = np.vstack([x, np.ones_like(x)]).T
        coef, *_ = np.linalg.lstsq(A, y, rcond=None); res = y - A @ coef; se = float(np.sqrt((res ** 2).sum() / (len(x) - 2) / ((x - x.mean()) ** 2).sum()))
        out[key] = dict(n=len(S), exponent=float(coef[0]), exponent_se=se, a=float(np.exp(coef[1])), r=float(np.corrcoef(x, y)[0, 1]))
    return out


# ------------------------------------------------------------------ pulse
def pulse(prods, rows, fps, win_s=0.25, step_s=None, band=(0.7, 2.5), n_surr=300, seed=0):
    """Is the speed modulated at a common frequency? Two estimates from the per-frame-pair correlation sums:

      per vessel   sliding-window speed v_k(t) (window win_s), restricted to 0.4-2.5 x the vessel's speed
      network      one relative modulation m(t) for all vessels: the m that maximises the sum over vessels of
                   S_k,t(v_k (1 + m)), S the windowed correlation curve of vessel k

    The spectrum of m(t) (Hann window, linear detrend) is searched for its largest peak inside `band` (Hz). Its
    significance: the same statistic after each vessel's S_k,t is shifted in time by a random amount (circular), which
    keeps each vessel's own fluctuation and breaks what is common. Returns dict with the series and the spectrum."""
    byv = {r["vessel"]: r for r in rows}; ids = [k for k in prods if byv[k]["speed_reportable"]]
    if not ids: return dict(ok=False, why="no vessel with a reportable speed")
    win = max(4, int(round(win_s * fps))); step = max(1, win // 3 if step_s is None else int(round(step_s * fps)))
    ms = np.linspace(-0.6, 1.0, 81); curves = []; per = {}; tc = None
    for k in ids:
        prod, ar = prods[k]; v0 = byv[k]["speed_px_frame"]; n = min(len(p["num"]) for p in prod.values()); starts = np.arange(0, max(n - win, 0) + 1, step)
        cs = {lag: tuple(np.concatenate([np.zeros((1, x.shape[1])), np.cumsum(x[:n], 0, dtype=np.float64)]) for x in (p["num"], p["ea"], p["eb"])) for lag, p in prod.items()}
        vq = v0 * (1 + ms); C = np.zeros((len(starts), len(ms))); vt = np.full(len(starts), np.nan)
        for i, s in enumerate(starts):
            e = min(s + win, n); sums = {lag: (prod[lag]["D"], c[0][e] - c[0][s], c[1][e] - c[1][s], c[2][e] - c[2][s], prod[lag]["ok"]) for lag, c in cs.items()}
            if all(x[2].max() <= 0 for x in sums.values()): continue
            S, cnt = VSP._curve(sums, vq); C[i] = np.where(cnt > 0, S, 0.0); vt[i] = vq[int(np.argmax(C[i]))] if C[i].max() > 0 else np.nan
        curves.append(C); per[k] = vt; tc = (starts + 0.5 * win) / fps
    n = min(len(c) for c in curves); curves = [c[:n] for c in curves]; tc = tc[:n]; dt = step / fps
    w = np.array([max(byv[k]["speed_score"], 0.0) for k in ids])
    def modulation(shifts=None, only=None):
        tot = np.zeros((n, len(ms)))
        for i, c in enumerate(curves):
            if only is not None and i not in only: continue
            tot += (np.roll(c, shifts[i], 0) if shifts is not None else c)
        j = np.argmax(tot, 1); m = ms[j].astype(float)
        for t in range(n):                                           # parabolic refinement
            if 0 < j[t] < len(ms) - 1:
                a, b, c_ = tot[t, j[t] - 1], tot[t, j[t]], tot[t, j[t] + 1]; den = a - 2 * b + c_
                if den < 0: m[t] += 0.5 * (a - c_) / den * (ms[1] - ms[0])
        return m
    def spectrum(m):
        x = m - np.polyval(np.polyfit(np.arange(len(m)), m, 1), np.arange(len(m))); x = x * np.hanning(len(x)); nf = 1 << int(np.ceil(np.log2(4 * len(x))))
        return np.fft.rfftfreq(nf, dt), np.abs(np.fft.rfft(x, nf)) ** 2 / (np.hanning(len(m)) ** 2).sum()
    m = modulation(); f, Pm = spectrum(m); inb = (f >= band[0]) & (f <= band[1]); k = int(np.argmax(np.where(inb, Pm, 0))); peak = float(Pm[k]); f0 = float(f[k])
    rng = np.random.default_rng(seed); null = np.array([spectrum(modulation(rng.integers(n // 8, n - n // 8, len(curves))))[1][inb].max() for _ in range(n_surr)])
    amp = float(2 * np.sqrt(peak * (np.hanning(n) ** 2).sum()) / np.hanning(n).sum())      # amplitude of a sinusoid giving this peak
    # two disjoint halves of the vessels (alternate vessels by length): do they carry the same modulation inside the band?
    order = np.argsort([-byv[k]["length_mm"] for k in ids]); h1, h2 = set(order[0::2].tolist()), set(order[1::2].tolist()); split = dict(r=None, p=None)
    if len(h1) >= 3 and len(h2) >= 3:
        def bandpass(x):
            x = x - np.polyval(np.polyfit(np.arange(len(x)), x, 1), np.arange(len(x))); X = np.fft.rfft(x); ff = np.fft.rfftfreq(len(x), dt); X[(ff < band[0]) | (ff > band[1])] = 0; return np.fft.irfft(X, len(x))
        b1, b2 = bandpass(modulation(only=h1)), bandpass(modulation(only=h2)); r0 = float(np.corrcoef(b1, b2)[0, 1]); lag0 = int(np.ceil(1.0 / dt))
        nullr = np.array([np.corrcoef(b1, np.roll(b2, sft))[0, 1] for sft in range(lag0, n - lag0)]) if n > 2 * lag0 + 10 else np.zeros(0)
        split = dict(r=r0, p=float((1 + (nullr >= r0).sum()) / (1 + len(nullr))) if len(nullr) else None, vessels=[len(h1), len(h2)])
    return dict(ok=True, vessels=len(ids), win_s=win / fps, step_s=dt, duration_s=float(tc[-1] - tc[0]), t=tc, m=m, f=f, P=Pm, per_vessel=per, band=list(band),
                peak_hz=f0, peak_bpm=60 * f0, peak_power=peak, p_value=float((1 + (null >= peak).sum()) / (1 + n_surr)), null_p95=float(np.percentile(null, 95)),
                amplitude=amp, split_half=split, m_sd=float(np.std(m)), resolution_hz=float(1.0 / max(tc[-1] - tc[0], 1e-9)))


# ------------------------------------------------------------------ everything for one recording
def analyse(V, R, od, valid, Hv, fps, um=UM, name="", sigma_um=SIGMA_UM, speed=True, do_pulse=True):
    rows, prods = vessel_rows(V, R, od, valid, Hv, fps, um, name, sigma_um, speed, keep_prod=do_pulse)
    own = edge_speeds(R, Hv) if (speed and Hv is not None) else None
    J = junction_table(V, R, rows, um, name, own=own, fps=fps); rows = roles_and_generations(rows, J)
    net = network_stats(V, R, rows, J, valid, um); net["murray"] = murray_summary(J); net["speed_vs_diameter"] = speed_diameter_fit(rows)
    rep = [r for r in rows if r["speed_reportable"]]; Ltot = sum(r["length_mm"] for r in rows)
    net["speed"] = dict(reportable=len(rep), length_share=float(sum(r["length_mm"] for r in rep) / max(Ltot, 1e-9)), median_um_s=float(np.median([r["speed_um_s"] for r in rep])) if rep else None,
                        aliasing_limit_um_s=VMAX * um * fps, near_limit=int(sum(r["speed_near_limit"] for r in rep)))
    net["diameter_classes"] = {c: int(sum(r["d_class"] == c for r in rows)) for c in ("measured", "provisional", "unresolved")}
    net["settings"] = dict(um_per_px=um, fps=fps, sigma_um=sigma_um, trim_um=TRIM_UM, min_tort_um=MIN_TORT_UM, profile_factor="1.58 (1 - exp(-sqrt(2 d / 7.65 um)))", resolved_um=RESOLVED_UM, measured_um=MEASURED_UM,
                           speed_rule=dict(conf=CONF, vmin=VMIN, vmax=VMAX, min_len=MINLEN), block_s=BLOCK_S, stretch_px=STRETCH_PX)
    pl = pulse(prods, rows, fps) if (do_pulse and prods) else dict(ok=False, why="no speeds")
    return dict(rows=rows, junctions=J, network=net, pulse=pl, prods=prods)


def load_folder(folder, field=None):
    """field: the folder holding field/ when it is not FOLDER (a learned annotator's results, annotators.py)"""
    field = field or folder
    V = pickle.load(open(folder + "/fit/vessels.pkl", "rb")); R = pickle.load(open(folder + "/fit/resolved.pkl", "rb")); m = np.load(field + "/field/maps.npz")
    fj = json.load(open(folder + "/fit.json")); hv = field + "/field/hvp.npy"
    Hv = np.load(hv, mmap_mode="r").transpose(2, 0, 1) if os.path.exists(hv) else None            # (T, H, W) view of the pixel-major file
    return dict(V=V, R=R, od=m["mean_od"], valid=m["valid"].astype(bool), mean8=m["mean8"] if "mean8" in m.files else None, Hv=Hv, fps=float(fj["fps"]), name=fj.get("name", os.path.basename(folder.rstrip("/"))))


def write(A, V, out):
    os.makedirs(out, exist_ok=True); rows = A["rows"]; cols = [c for c in COLUMNS if c in rows[0]] + [c for c in rows[0] if c not in COLUMNS]
    def fmt(x):
        if isinstance(x, (bool, np.bool_)): return "true" if x else "false"
        if isinstance(x, (float, np.floating)): return "" if not np.isfinite(x) else f"{x:.6g}"
        return x
    with open(out + "/vessels.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols); [w.writerow([fmt(r.get(c, "")) for c in cols]) for r in rows]
    jc = ["recording", "node", "x_px", "y_px", "kind", "degree", "arm_d_um", "arm_vessel", "arm_in", "arm_flow_pl_s", "d_parent_um", "d_daughters_um", "all_resolved", "all_measured", "murray_ratio", "area_ratio",
          "asymmetry", "exponent", "flow_pattern", "q_in_pl_s", "q_out_pl_s", "q_imbalance", "parent_by_flow_is_widest", "own_pattern", "own_q_imbalance", "own_parent_is_widest"]
    with open(out + "/junctions.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(jc); [w.writerow([fmt(j.get(c, "")) if not isinstance(j.get(c, ""), list) else json.dumps(j[c]) for c in jc]) for j in A["junctions"]]
    pl = {k: v for k, v in A["pulse"].items() if k not in ("t", "m", "f", "P", "per_vessel")}
    json.dump(dict(network=A["network"], pulse=pl, columns=COLUMNS), open(out + "/network.json", "w"), indent=1, default=lambda x: None if isinstance(x, float) and not np.isfinite(x) else float(x))
    prof = {}
    for v in V:
        prof[f"d_{v['id']}"] = (2 * UM * np.asarray(v["r"], float)).astype(np.float32)
        if "speed_along" in v: prof[f"vs_{v['id']}"] = np.vstack(v["speed_along"]).astype(np.float32)
    if A["pulse"].get("ok"):
        p = A["pulse"]; prof.update(pulse_t=p["t"], pulse_m=p["m"], pulse_f=p["f"], pulse_P=p["P"])
        for k, s in p["per_vessel"].items(): prof[f"vt_{k}"] = s.astype(np.float32)
    np.savez_compressed(out + "/profiles.npz", **prof)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("folder"); ap.add_argument("--out"); ap.add_argument("--name"); ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--figures-only", action="store_true", help="draw the dashboard again from the saved tables")
    ap.add_argument("--field", help="folder holding field/ (maps and residual video), when it is not FOLDER")
    a = ap.parse_args(); S = load_folder(a.folder, a.field); out = a.out or a.folder + "/stats"; name = a.name or S["name"]
    if a.figures_only:
        A = pickle.load(open(out + "/stats.pkl", "rb")); prof = np.load(out + "/profiles.npz")
        for v in S["V"]:
            if f"vs_{v['id']}" in prof.files: v["speed_along"] = tuple(prof[f"vs_{v['id']}"])
        from . import vfig; vfig.dashboard(S, A, out + "/dashboard.png", name); return
    A = analyse(S["V"], S["R"], S["od"], S["valid"], S["Hv"], S["fps"], name=name); write(A, S["V"], out)
    pickle.dump(dict(rows=A["rows"], junctions=A["junctions"], network=A["network"], pulse=A["pulse"]), open(out + "/stats.pkl", "wb"))
    n = A["network"]; print(f"{name}: {n['vessels']} vessels, {n['length_density_mm_mm2']:.2f} mm/mm2, area fraction {n['area_fraction']:.3f}, D {n['fractal_dim_centreline']:.2f}; "
                            f"{n['speed']['reportable']} speeds, median {n['speed']['median_um_s'] or float('nan'):.0f} um/s; pulse {A['pulse'].get('peak_hz')} Hz p {A['pulse'].get('p_value')}", flush=True)
    if not a.no_figures:
        from . import vfig; vfig.dashboard(S, A, out + "/dashboard.png", name)


if __name__ == "__main__":
    main()

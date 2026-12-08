"""What one burst's processing computes, kept step by step for a look (`--keep-steps`): every intermediate field and
graph of the preprocessing and of the fit, as images and vector layers in BURST_OUT/steps/, and steps.json saying
what each step is, in plain words, with its key parameters and numbers.

    pre        python -m limbusmap.steps DIR BURST_DIR (burst.py runs it after the merge, while the raw frames, the
               patches and the stabilised frames still exist): raw frame, stabilised frame, the gating and fixation
               timeline, mean optical density, residual variance
    fit        fitfield.py hands a Recorder to the fit (consol.fit, thin.cut): evidence maps, footprint, skeleton,
               traced graph, spur pruning, free-end extension, junction merging, pricing, geometry, continuity, the
               thin cut, speed and direction
    network    fit/network.json (always written by fitfield.py, with or without the steps): the burst's vessels and
               meeting points in a form a viewer reads without the pipeline's pickles

Every image and layer is in the pixels of the burst's field (field/maps.npz; the timeline is a chart), so steps can be
laid over one another. Images: JPEG for fields, PNG with transparency for masks (drawn over the stabilised mean,
mean.jpg). Vector layers (v_*.json): {"paths": [{color, width, label, lines: [[x0, y0, x1, y1, ...], ...]}],
"marks": [{shape: dot | ring | square, color, size, label, xy: [x0, y0, ...]}], "arrows": [{color, size, label,
xy: [x, y, ux, uy, ...]}]}; widths and sizes are screen pixels.
A step that could not be made says why (`missing`)."""
import os, sys, json, glob
import numpy as np, cv2

UM = 3.26
VERSION = 1
MISSING_PRE = ("not kept: this burst was processed without its steps, or its raw frames and stabilised frames were "
               "already deleted; process it again with its steps to see it")
MISSING_FIT = "not kept: this burst was fitted without its steps; process it again with its steps to see it"

# id -> (group, title, what it is in one line). The order is the order of the processing.
CATALOGUE = [
    ("raw", "Preprocessing", "Raw frame", "One frame as the camera recorded it, placed where the field's reference frame lies: the eye has moved since."),
    ("stabilised", "Preprocessing", "Stabilised frame", "The same frame after stabilisation: warped (cubic) onto its fixation's reference and that onto the field, so the tissue stays still."),
    ("timeline", "Preprocessing", "Gating and fixations", "Which frames were used: sharpness of every frame, the in-focus span, the eye's movement, and per chunk the frames kept by the glint and blur gate, grouped into fixations."),
    ("mean_od", "Preprocessing", "Mean optical density", "Average over the kept frames of -log(brightness / background): vessels full of red cells absorb, so they read high."),
    ("residual_var", "Preprocessing", "Residual variance (motion)", "How much each pixel flickers after its 9-frame running mean is taken off: red cells moving through a vessel make it flicker, static tissue does not."),
    ("evidence_od", "Evidence", "Line strength: optical density", "Multi-scale ridge filter on the mean optical density, in noise units: how clearly each pixel lies on a dark line."),
    ("evidence_motion", "Evidence", "Line strength: motion", "The same ridge filter on the residual-variance map: lines along which red cells move."),
    ("evidence_combined", "Evidence", "Combined line strength", "Both line strengths together (the density one only where there is motion); the second layer is the evidence per pixel that the network is priced with."),
    ("motion_gate", "Evidence", "Motion gate", "Where the density evidence may count: 1 where there is motion nearby, 0 where a dark line never shows moving cells (pigment, scleral texture)."),
    ("bright_gaps", "Evidence", "Bright gaps", "Narrow bright stripes between two dark vessels: cut out of the footprint so that neighbouring vessels stay apart."),
    ("fp_solid", "Footprint", "Footprint: solid part", "The lumen of wider vessels: density above the tissue level and above a share of the darkest density nearby, which puts its edge on the vessel wall."),
    ("fp_line", "Footprint", "Footprint: line part", "Thin vessels: ridge lines of the combined line strength (hysteresis), one pixel wide; lines that run along the wall of a solid vessel are that wall and are dropped."),
    ("fp_final", "Footprint", "Footprint", "Solid and line parts together, bright gaps cut out, small holes and holes no brighter than their surroundings filled: every pixel is vessel or not."),
    ("skeleton", "Graph", "Skeleton (medial axis)", "The footprint thinned to its centre line: one line per vessel, whatever its width."),
    ("traced", "Graph", "Traced graph", "The skeleton as a graph: nodes at ends (orange) and branch points (white), edges along the pixel chains."),
    ("pruned", "Graph", "After spur pruning", "Short side branches no longer than the vessel is wide at their root are thinning artefacts: removed (red)."),
    ("extended", "Graph", "After free-end extension", "A free end inside the field looks ahead for the vessel it belongs to: the cheapest straight path through the line evidence to another vessel or the field edge is added (green)."),
    ("merged", "Graph", "After junction merging", "Two junctions closer than the vessel is wide are one junction (a branch on each side of a wide vessel): merged."),
    ("priced", "Graph", "After pricing", "Every edge, free end and small loop has a price that the evidence along it must pay (description length); what does not pay is removed (red)."),
    ("geometry", "Geometry", "Centrelines and radii", "Each edge smoothed and moved onto the symmetry axis of its cross-section; its radius from a blurred-cylinder fit of the cross-section (walls drawn either side)."),
    ("continuity", "Continuity", "Continuity at nodes", "At every node the arms are paired into vessels that run on (white connectors): a junction, a crossing (vessels pass over one another, yellow) or a T-contact (one vessel ends on another, ring); one colour per vessel."),
    ("thin", "Continuity", "After the thin cut", "Vessels under 10 µm, judged by their line contrast, are cut (red) and the continuity stage runs again on what is left."),
    ("speed", "Flow", "Speed and direction", "Red-cell speed along every vessel (colour; grey: no reportable speed) and the direction of flow (arrows)."),
]
IDS = [c[0] for c in CATALOGUE]
# a learned annotator (annotators.py): the preprocessing and the consolidated fit (its seeds) up to the centrelines are
# the non-learning ones; then its own steps
SHARED = IDS[:IDS.index("geometry") + 1]
LEARNED_CATALOGUE = [
    ("seeds", "Learned annotator", "Seeds", "Where the learned tracker starts: a point every 10 px along every piece of the consolidated fit, widest pieces first. The tracker itself decides whether a seed lies on a vessel."),
    ("tracker", "Learned annotator", "Tracked network", "The learned tracker grown from the seeds: at each step a network reads the image around the tracker and says which way its vessel goes on, whether a branch leaves and whether another vessel crosses; it walks through crossings (yellow rings) and starts new tracks on branches. One colour per vessel; junctions white."),
    ("heat_junctions", "Learned annotator", "Junction heat map (provisional)", "A second network reads the whole field at once and marks where vessels join. Junctions of the network it confirms (white rings) and peaks it adds on the network (purple): a second, provisional list beside the tracker's junctions, not checked against hand marks on recordings."),
    ("heat_crossings", "Learned annotator", "Crossing heat map (not used)", "The same network's map of where one vessel passes over another, shown for inspection only: on synthetic fields with exact truth it found 4 % of the crossings, and on recordings it lights up dark stretches of single vessels, so it makes no list. Crossings come from the tracker (yellow rings)."),
    ("learned_diameter", "Learned annotator", "Learned diameter", "A third network reads a patch around points of every vessel and the measurements the fit makes there, and gives the lumen diameter. Shown beside the fitted value for vessels the fit measures under 30 µm, where the fitted width is the blur's; from 30 µm up the fitted width is kept. Colour: learned over fitted diameter."),
]
LEARNED_IDS = [c[0] for c in LEARNED_CATALOGUE]

GRAPH, END, BRANCH, REMOVED, ADDED = "#38c8ff", "#ffa030", "#ffffff", "#ff3b30", "#3ddc84"
JUNCTION, TCONTACT, CROSSING, CONTACT = "#ffffff", "#ffffff", "#ffeb00", "#ffb000"


# ------------------------------------------------------------------------------------------------ image writers
def _fin(a, valid=None):
    a = np.asarray(a, np.float32); ok = np.isfinite(a)
    return ok if valid is None else ok & np.asarray(valid, bool)


def to8(a, valid=None, lo=None, hi=None, pct=(0.5, 99.5)):
    """a scaled into 1..255 (0: no data) between lo and hi (default: percentiles over the valid pixels)"""
    a = np.asarray(a, np.float32); ok = _fin(a, valid)
    if not ok.any(): return np.zeros(a.shape, np.uint8)
    if lo is None or hi is None:
        plo, phi = np.percentile(a[ok][::max(1, ok.sum() // 400000)], pct)
        lo = plo if lo is None else lo; hi = phi if hi is None else hi
    g = np.clip((np.nan_to_num(a, nan=lo) - lo) / max(hi - lo, 1e-9), 0, 1) * 254 + 1
    return np.where(ok, g, 0).astype(np.uint8)


def gray(path, a, valid=None, lo=None, hi=None):
    g = to8(a, valid, lo, hi); out = np.where(g > 0, g, 40).astype(np.uint8)
    cv2.imwrite(path, out, [cv2.IMWRITE_JPEG_QUALITY, 90]); return [float(lo) if lo is not None else None, float(hi) if hi is not None else None]


CMAPS = dict(inferno=cv2.COLORMAP_INFERNO, magma=cv2.COLORMAP_MAGMA, viridis=cv2.COLORMAP_VIRIDIS, plasma=cv2.COLORMAP_PLASMA)


def heat(path, a, valid, lo, hi, cmap="inferno"):
    g = to8(a, valid, lo, hi); out = cv2.applyColorMap(g, CMAPS[cmap]); out[g == 0] = (40, 40, 40)
    cv2.imwrite(path, out, [cv2.IMWRITE_JPEG_QUALITY, 90])


def mask(path, m, color, grow=0):
    """a mask as a PNG with transparency: the colour where it is set, nothing elsewhere"""
    m = np.asarray(m, bool)
    if grow: m = cv2.dilate(m.astype(np.uint8), np.ones((2 * grow + 1, 2 * grow + 1), np.uint8)) > 0
    c = color.lstrip("#"); r, g, b = (int(c[i:i + 2], 16) for i in (0, 2, 4))
    out = np.zeros(m.shape + (4,), np.uint8); out[m] = (b, g, r, 255)
    cv2.imwrite(path, out, [cv2.IMWRITE_PNG_COMPRESSION, 6])


# ------------------------------------------------------------------------------------------------ vector layers
def _flat(P, step=1):
    P = np.asarray(P, float)[:, :2]
    if step > 1 and len(P) > 2 * step: P = np.vstack([P[::step], P[-1:]])
    return [round(float(v), 1) for v in P.ravel()]


class Vec:
    def __init__(self): self.paths, self.marks, self.arrows = [], [], []

    def lines(self, polylines, color, width=1.5, label=None, step=1):
        L = [_flat(P, step) for P in polylines if len(P) >= 2]
        if L: self.paths.append(dict(color=color, width=width, label=label, lines=L))
        return self

    def points(self, xy, shape, color, size=4, label=None):
        xy = np.asarray(xy, float).reshape(-1, 2)
        if len(xy): self.marks.append(dict(shape=shape, color=color, size=size, label=label, xy=_flat(xy)))
        return self

    def arrow(self, xyuv, color, size=9, label=None):
        a = np.asarray(xyuv, float).reshape(-1, 4)
        if len(a): self.arrows.append(dict(color=color, size=size, label=label, xy=[round(float(v), 2) for v in a.ravel()]))
        return self

    def save(self, path):
        with open(path, "w") as f: json.dump(dict(paths=self.paths, marks=self.marks, arrows=self.arrows), f, separators=(",", ":"))


def graph_vec(nodes, edges, color=GRAPH, label="graph"):
    """edges as lines, ends (orange squares) and branch points (white dots)"""
    from . import skelgraph as SG
    v = Vec().lines([e["path"] for e in edges], color, 1.5, label)
    if len(nodes):
        deg = SG.degrees(nodes, edges); N = np.array([n["xy"] for n in nodes], float).reshape(-1, 2)
        v.points(N[deg == 1], "square", END, 3, "free end").points(N[deg >= 3], "dot", BRANCH, 3, "branch point")
    return v


def hue(k):
    """a colour per vessel: hues a golden angle apart, so neighbouring numbers look different (12 shades)"""
    import colorsys
    r, g, b = colorsys.hsv_to_rgb(((k % 12) * 0.618034) % 1.0, 0.75, 1.0)
    return "#%02x%02x%02x" % (int(255 * r), int(255 * g), int(255 * b))


def network_vec(R, label_prefix=""):
    """a rebuilt network (resolve / thin): one colour per vessel id, junctions, T-contacts and crossings"""
    from . import vessels as VS
    v = Vec(); by = {}
    for p in (VS.vessel_paths(R) if R.get("export") else []): by.setdefault(p["id"] % 12, []).append(p["path"])
    for k, L in sorted(by.items()): v.lines(L, hue(k), 2.0, None)
    J = R.get("junctions", []); X = R.get("crossings", [])
    v.points([j["p"] for j in J if j["kind"] != "t-contact"], "dot", JUNCTION, 4, "junction")
    v.points([j["p"] for j in J if j["kind"] == "t-contact"], "ring", TCONTACT, 5, "T-contact")
    v.points([x["p"] for x in X if x["kind"] == "crossing"], "ring", CROSSING, 7, "crossing")
    v.points([x["p"] for x in X if x["kind"] == "contact"], "ring", CONTACT, 7, "contact (shared stretch)")
    return v


# ------------------------------------------------------------------------------------------------ the parts
def _sdir(d): p = os.path.join(d, "steps"); os.makedirs(p, exist_ok=True); return p


def _part(d, name, entries, annotator=None):
    with open(os.path.join(_sdir(d), name + ".json"), "w") as f: json.dump(entries, f, indent=1, default=_num)
    write_manifest(d, annotator)


def _num(x):
    if isinstance(x, (np.integer,)): return int(x)
    if isinstance(x, (np.floating, float)): return float(x) if np.isfinite(x) else None
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, (set, tuple)): return list(x)
    return str(x)


def entry(sid, images=(), vectors=(), params=None, stats=None, background=False, space="field", network=None, missing=None):
    group, title, explain = {c[0]: c[1:] for c in CATALOGUE + LEARNED_CATALOGUE}[sid]
    e = dict(id=sid, group=group, title=title, explain=explain, params=params or {}, stats=stats or {}, images=list(images),
             vectors=list(vectors), background=background, space=space)
    if network: e["network"] = network
    if missing: e["missing"] = missing
    return e


def manifest_name(annotator=None):
    """steps.json for the non-learning annotator, steps-<annotator>.json for a learned one"""
    return "steps.json" if annotator in (None, "analytic") else f"steps-{annotator}.json"


def write_manifest(d, annotator=None):
    """steps.json from the parts written so far (pre.json, fit.json), in the order of the processing; for a learned
    annotator steps-<annotator>.json: the preprocessing and the consolidated fit up to its centrelines, then the
    annotator's own steps (fit-<annotator>.json)"""
    if annotator in (None, "analytic"):
        for a in learned_parts(d): write_manifest(d, a)                # their shared steps follow the non-learning fit
    sd = _sdir(d); parts = {}
    learned = annotator not in (None, "analytic")
    for name in ("pre", "fit") + ((f"fit-{annotator}",) if learned else ()):
        try:
            P = json.load(open(os.path.join(sd, name + ".json")))
            if learned and name == "fit": P = {k: v for k, v in P.items() if k in SHARED}
            if learned and name == f"fit-{annotator}": parts["_stopped"] = P.pop("_stopped", None); parts["_learned"] = True
            parts.update(P)
        except (OSError, ValueError): pass
    if learned and not parts.pop("_learned", False): return None
    canvas = None
    try:
        with np.load(os.path.join(d, "field", "maps.npz")) as m: canvas = list(m["valid"].shape)
    except Exception: pass
    stopped = parts.pop("_stopped", None); steps = []
    for sid in (SHARED + LEARNED_IDS + ["speed"] if learned else IDS):
        if sid in parts: steps.append(parts[sid])
        else:
            pre = sid in ("raw", "stabilised", "timeline", "mean_od", "residual_var")
            steps.append(entry(sid, missing=MISSING_PRE if pre else f"not kept: the fit was stopped ({stopped})" if stopped else MISSING_FIT))
    name = os.path.basename(os.path.normpath(d))
    out = dict(version=VERSION, burst=name, canvas=canvas, um_per_px=UM, background="mean.jpg" if os.path.exists(os.path.join(sd, "mean.jpg")) else None, steps=steps)
    if learned: out["annotator"] = annotator
    fn = manifest_name(annotator); tmp = os.path.join(sd, fn + ".tmp")
    with open(tmp, "w") as f: json.dump(out, f, indent=1, default=_num)
    os.replace(tmp, os.path.join(sd, fn))
    return out


def learned_parts(d):
    """the learned annotators whose steps a burst folder keeps"""
    from .annotators import LEARNED
    sd = os.path.join(d, "steps")
    return [m for m in LEARNED if os.path.exists(os.path.join(sd, f"fit-{m}.json"))]


def write_mean(d, maps=None):
    """the stabilised mean (mean8 of the field), the background the masks and graphs are drawn on"""
    sd = _sdir(d); p = os.path.join(sd, "mean.jpg")
    if os.path.exists(p): return
    m = maps if maps is not None else np.load(os.path.join(d, "field", "maps.npz"))
    g = np.asarray(m["mean8"]); cv2.imwrite(p, np.where(g > 0, g, 40).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 90])


# ------------------------------------------------------------------------------------------------ preprocessing
def _frames(burst_dir):
    return sorted(f for f in os.listdir(burst_dir) if f.lower().endswith((".tif", ".tiff")))


def _read(path):
    from PIL import Image
    with Image.open(path) as im: return np.asarray(im)


def write_pre(d, burst_dir):
    """raw frame, stabilised frame, gating and fixation timeline, mean optical density, residual variance"""
    sd = _sdir(d); E = {}
    plan = json.load(open(os.path.join(d, "plan.json"))); mj = json.load(open(os.path.join(d, "merge.json")))
    s0, s1 = plan["span"]; fps = float(plan.get("fps") or 0)
    if not mj.get("ok"):
        _part(d, "pre", {}); return
    maps = np.load(os.path.join(d, "field", "maps.npz")); valid = maps["valid"].astype(bool); H, W = valid.shape
    write_mean(d, maps)
    g = int(mj["ref"]); oy, ox = mj["origin"]
    z = np.load(os.path.join(d, "scan.npz")); traj = np.cumsum(z["step"].astype(np.float64), 0)
    # the frame shown: one of the frames on display whose eye position is far from the reference frame's (90th
    # percentile of the distance), so that raw and stabilised differ visibly
    shown = np.asarray(mj.get("shown") or [], float); cand = np.flatnonzero(shown >= 0.5) + s0 if len(shown) else np.arange(s0, s1)
    if not len(cand): cand = np.array([g])
    dist = np.linalg.norm(traj[cand] - traj[g], axis=1); t = int(cand[np.argsort(dist)[int(0.9 * (len(cand) - 1))]])
    # raw: the frame as recorded, its sensor pixels where the reference frame's lie in the field
    fs = _frames(burst_dir) if burst_dir and os.path.isdir(burst_dir) else []
    if t < len(fs):
        a = _read(os.path.join(burst_dir, fs[t])).astype(np.float32); canvas = np.full((H, W), np.nan, np.float32)
        ya, yb, xa, xb = max(-oy, 0), min(a.shape[0] - oy, H), max(-ox, 0), min(a.shape[1] - ox, W)
        if yb > ya and xb > xa: canvas[ya:yb, xa:xb] = a[ya + oy:yb + oy, xa + ox:xb + ox]
        gray(os.path.join(sd, "raw.jpg"), canvas)
        E["raw"] = entry("raw", images=[dict(file="raw.jpg", label=f"raw frame {t}")],
                         params={"frame": t, "reference frame": g, "eye offset from the reference (px)": round(float(dist.max() if t == g else np.linalg.norm(traj[t] - traj[g])), 1),
                                 "frame rate (fps)": round(fps, 1), "sensor": f"{a.shape[1]} x {a.shape[0]} px"})
    else: E["raw"] = entry("raw", missing="the burst's frames were not found")
    stp = os.path.join(d, "field", "stab8.npy")
    if os.path.exists(stp):
        st = np.load(stp, mmap_mode="r"); f8 = np.asarray(st[t - s0]) if 0 <= t - s0 < len(st) else None
        if f8 is not None and f8.any():
            cv2.imwrite(os.path.join(sd, "stabilised.jpg"), np.where(f8 > 0, f8, 40).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 90])
            E["stabilised"] = entry("stabilised", images=[dict(file="stabilised.jpg", label=f"stabilised frame {t}")],
                                    params={"frame": t, "resampling": "cubic", "frames on display": int((shown >= 0.5).sum()), "patches merged": mj.get("patches"),
                                            "seam residual (median px)": (mj.get("seam_px") or {}).get("median")})
        else: E["stabilised"] = entry("stabilised", missing=f"frame {t} has no stabilised data")
        del st
    else: E["stabilised"] = entry("stabilised", missing=MISSING_PRE)
    E["timeline"] = _timeline(d, sd, plan, mj, z, traj, t, g)
    # mean optical density and residual variance
    od = maps["mean_od"]; hi = float(np.percentile(od[valid], 99.5)) if valid.any() else 1.0
    heat(os.path.join(sd, "mean_od.jpg"), od, valid, 0.0, hi, "magma")
    E["mean_od"] = entry("mean_od", images=[dict(file="mean_od.jpg", label="mean optical density", legend=f"0 to {hi:.3f} (magma)")],
                         params={"frames fitted": mj.get("frames_fitted"), "gamma": 0.8, "field": f"{W} x {H} px",
                                 "field area (mm²)": round(float(valid.sum()) * (UM / 1000) ** 2, 2)})
    vz = maps["residual_var_z"]
    heat(os.path.join(sd, "residual_var.jpg"), vz, valid, -2.0, 10.0, "inferno")
    E["residual_var"] = entry("residual_var", images=[dict(file="residual_var.jpg", label="residual variance", legend="-2 to 10 noise units (inferno)")],
                              params={"running mean (frames)": 9, "blur before squaring (px)": 1.0, "units": "log variance in noise units of the quiet tissue",
                                      "frames": mj.get("frames_fitted")}, stats={"pixels above 3": f"{100 * float((vz[valid] > 3).mean()):.1f} %" if valid.any() else None})
    _part(d, "pre", E)


def _timeline(d, sd, plan, mj, z, traj, t, g):
    """the chart of which frames were used"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import plan as PL
    s0, s1 = plan["span"]; T = int(z["n"]); fps = float(plan.get("fps") or 0) or 1.0
    rel = PL.focus(z); th = 0.75 * np.percentile(rel, 95); x = np.arange(T)
    # per chunk, the patch with the most fitted frames: its gated frames and fixations
    rows = []; pd_ = os.path.join(d, "patches")
    for ci, (c0, c1) in enumerate(plan["chunks"]):
        best = None
        for m in glob.glob(os.path.join(pd_, f"c{ci}_t*", "meta.json")):
            try: mm = json.load(open(m))
            except (OSError, ValueError): continue
            if mm.get("ok") and (best is None or len(mm.get("sel", [])) > len(best.get("sel", []))): best = mm
        if best: rows.append((ci, c0, c1, best))
    fig, ax = plt.subplots(3, 1, figsize=(16, 6.4), dpi=100, sharex=True, gridspec_kw=dict(height_ratios=[1.3, 1, 1]))
    ax[0].plot(x / fps, rel, lw=0.8, color="#1b64be"); ax[0].axhline(th, color="#b3261e", lw=1, ls="--", label="sharp from here")
    ax[0].axvspan(s0 / fps, s1 / fps, color="#3ddc84", alpha=0.18, label="in-focus span used")
    ax[0].axvline(t / fps, color="#444", lw=1, ls=":", label=f"frame shown ({t})"); ax[0].axvline(g / fps, color="#b35000", lw=1, ls=":", label=f"reference frame ({g})")
    ax[0].set_ylabel("sharpness"); ax[0].legend(loc="upper right", fontsize=8, ncol=4, framealpha=0.85)
    med = np.median(traj[s0:s1], 0)
    ax[1].plot(x / fps, traj[:, 0] - med[0], lw=0.8, label="x"); ax[1].plot(x / fps, traj[:, 1] - med[1], lw=0.8, label="y")
    ax[1].axvspan(s0 / fps, s1 / fps, color="#3ddc84", alpha=0.12); ax[1].set_ylabel("eye position (px)"); ax[1].legend(loc="upper right", fontsize=8)
    if rows:
        for ci, c0, c1, m in rows:
            gt = c0 + np.asarray(m["gated"], int); fx = np.asarray(m["fix"], int); sel = set(int(v) for v in m["sel"])
            ax[2].broken_barh([(c0 / fps, (c1 - c0) / fps)], (ci - 0.4, 0.8), color="#dddddd")
            for j, (f, n) in enumerate(zip(gt, fx)):
                c = plt.cm.tab10(n % 10); ax[2].broken_barh([(f / fps, 1 / fps)], (ci - 0.4, 0.8), color=c, alpha=1.0 if j in sel else 0.35)
        ax[2].set_yticks([r[0] for r in rows]); ax[2].set_yticklabels([f"chunk {r[0] + 1}" for r in rows])
        ax[2].set_title("frames kept by the gate, coloured by fixation (pale: in a fixation too short to fit; grey: gated out)", fontsize=9, loc="left")
    else:
        ax[2].text(0.5, 0.5, "the per-chunk gating is not kept (the patches were deleted)", ha="center", va="center", transform=ax[2].transAxes, color="#666")
        ax[2].set_yticks([])
    ax[2].set_xlabel("time (s)")
    for a in ax: a.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(os.path.join(sd, "timeline.png")); plt.close(fig)
    fix = [len(r[3].get("fix_lengths", [])) for r in rows]
    return entry("timeline", images=[dict(file="timeline.png", label="timeline")], space="chart",
                 params={"sharp threshold": "0.75 x the burst's 95th percentile", "longest span (s)": 20, "chunk (frames)": 400, "shortest fixation fitted (frames)": 10},
                 stats={"frames recorded": T, "span (frames)": f"{s0}-{s1} ({(s1 - s0) / fps:.1f} s)", "in focus": f"{100 * plan.get('sharp_share', 0):.0f} % of the span",
                        "frames fitted": mj.get("frames_fitted"), "fixations per chunk": fix or None,
                        "eye range (px)": [round(v) for v in plan.get("eye_range_px", [])] or None})


# ------------------------------------------------------------------------------------------------ the fit
def pick(p, *keys): return {k: p[k] for k in keys if k in p}


class Recorder:
    """Handed to consol.fit and thin.cut as rec(stage, **data): writes each stage's images and layers at once (nothing
    large is kept), and fit.json with the entries at the end (save())."""

    def __init__(self, d, annotator=None):
        self.d = d; self.sd = _sdir(d); self.E = {}; self.seen = {}; self.p = {}; self.valid = None
        self.annotator = None if annotator in (None, "analytic") else annotator
        try: write_mean(d)
        except Exception: pass

    def __call__(self, stage, **k):
        n = self.seen.get(stage, 0) + 1; self.seen[stage] = n
        try: getattr(self, "_" + stage)(n, **k)
        except Exception as e:                                   # a step that cannot be drawn must not stop the fit
            sid = {"evidence": "evidence_od", "footprint": "fp_final"}.get(stage, stage)
            if sid in IDS: self.E[sid] = entry(sid, missing=f"could not be drawn ({type(e).__name__}: {e})")

    def f(self, name): return os.path.join(self.sd, name)

    def _evidence(self, n, ev, valid, p):
        self.p = dict(p); self.valid = valid = np.asarray(valid, bool)
        heat(self.f("evidence_od.jpg"), ev["zo"], valid, 0.0, 15.0)
        self.E["evidence_od"] = entry("evidence_od", images=[dict(file="evidence_od.jpg", label="OD line strength", legend="0 to 15 noise units (inferno)")],
                                      params=dict(pick(p, "sig_od"), units="noise units (robust z over the field)"))
        heat(self.f("evidence_motion.jpg"), ev["zv"], valid, 0.0, 15.0)
        self.E["evidence_motion"] = entry("evidence_motion", images=[dict(file="evidence_motion.jpg", label="motion line strength", legend="0 to 15 noise units (inferno)")],
                                          params=pick(p, "sig_var"))
        heat(self.f("evidence_combined.jpg"), ev["zc"], valid, 0.0, 15.0); heat(self.f("evidence_weight.jpg"), ev["w"], valid, 0.0, 12.0)
        self.E["evidence_combined"] = entry("evidence_combined", images=[dict(file="evidence_combined.jpg", label="combined line strength", legend="0 to 15 (inferno)"),
                                                                        dict(file="evidence_weight.jpg", label="evidence for pricing", legend="0 to 12 (inferno)")],
                                            params=pick(p, "z_lo", "z_hi", "e0"), stats={"pixels above z_hi": f"{100 * float((ev['zc'][valid] > p['z_hi']).mean()):.1f} %" if valid.any() else None})
        heat(self.f("motion_gate.jpg"), ev["gate"], valid, 0.0, 1.0, "viridis")
        open_ = ev["motion_z99"] < 6.0
        self.E["motion_gate"] = entry("motion_gate", images=[dict(file="motion_gate.jpg", label="motion gate", legend="0 (yellow-green 1) viridis")],
                                      params=dict(pick(p, "gate"), **{"motion level (99th pct, z)": round(float(ev["motion_z99"]), 1)}),
                                      stats={"gate": "left open: the field shows no motion (defocus?)" if open_ else f"open on {100 * float((ev['gate'][valid] > 0.5).mean()):.0f} % of the field" if valid.any() else None})
        mask(self.f("bright_gaps.png"), ev["gap"], "#ff5bd0")
        self.E["bright_gaps"] = entry("bright_gaps", images=[dict(file="bright_gaps.png", label="bright gaps")], background=True,
                                      params=pick(p, "gap_abs", "gap_rel", "gap_min_len"), stats={"gap pixels": int(ev["gap"].sum())})

    def _footprint(self, n, blob, solid, line, lines, cut, footprint, holes_filled, holes_kept):
        p = self.p; v = self.valid if self.valid is not None else np.ones(solid.shape, bool)
        mask(self.f("fp_solid.png"), solid, "#38c8ff")
        self.E["fp_solid"] = entry("fp_solid", images=[dict(file="fp_solid.png", label="solid part")], background=True,
                                   params=pick(p, "od_lo", "od_hi", "half", "half_r"), stats={"share of the field": f"{100 * float(solid[v].mean()):.1f} %"})
        mask(self.f("fp_line_ridge.png"), line, "#c070ff"); mask(self.f("fp_line.png"), lines, "#ffeb00", grow=1)
        self.E["fp_line"] = entry("fp_line", images=[dict(file="fp_line_ridge.png", label="above the hysteresis"), dict(file="fp_line.png", label="ridge lines kept")],
                                  background=True, params=pick(p, "z_lo", "z_hi", "rail_margin", "min_px"), stats={"line pixels kept": int(lines.sum())})
        mask(self.f("fp_final.png"), cut, "#38c8ff"); mask(self.f("fp_holes.png"), footprint & ~cut, "#ffa030")
        self.E["fp_final"] = entry("fp_final", images=[dict(file="fp_final.png", label="footprint"), dict(file="fp_holes.png", label="holes filled")], background=True,
                                   params=pick(p, "hole_area", "hole_rel", "min_px"),
                                   stats={"holes filled": holes_filled, "holes kept (loops)": holes_kept, "share of the field": f"{100 * float(footprint[v].mean()):.1f} %"})

    def _skeleton(self, n, skeleton, nodes, edges):
        if n > 1: return                                        # the skeleton again after the extension: shown there
        mask(self.f("skeleton.png"), skeleton, "#ffffff")
        self.E["skeleton"] = entry("skeleton", images=[dict(file="skeleton.png", label="skeleton")], background=True, stats={"skeleton pixels": int(skeleton.sum())})
        graph_vec(nodes, edges).save(self.f("v_traced.json"))
        self.E["traced"] = entry("traced", vectors=[dict(file="v_traced.json", label="traced graph")], background=True,
                                 stats={"edges": len(edges), "nodes": len(nodes)})

    def _pruned(self, n, nodes, edges, removed):
        if n > 1: return
        p = self.p; v = graph_vec(nodes, edges); v.lines(removed, REMOVED, 2.0, "spur removed"); v.save(self.f("v_pruned.json"))
        self.E["pruned"] = entry("pruned", vectors=[dict(file="v_pruned.json", label="graph and spurs")], background=True,
                                 params=pick(p, "spur_k", "spur_c", "edge_margin"), stats={"spurs removed": len(removed), "edges left": len(edges)})

    def _extended(self, n, bridges, footprint, nodes, edges, count=None):
        p = self.p; nb = count
        mask(self.f("extended.png"), bridges, ADDED, grow=1)
        graph_vec(nodes, edges).save(self.f("v_extended.json"))
        self.E["extended"] = entry("extended", images=[dict(file="extended.png", label="paths added")], vectors=[dict(file="v_extended.json", label="graph")],
                                   background=True, params=pick(p, "bridge_reach", "bridge_z", "edge_margin", "e0", "end_price"),
                                   stats={"free ends extended": nb, "edges": len(edges)})

    def _merged(self, n, nodes, edges, count=None):
        graph_vec(nodes, edges).save(self.f("v_merged.json"))
        self.E["merged"] = entry("merged", vectors=[dict(file="v_merged.json", label="graph")], background=True,
                                 params=pick(self.p, "merge_len", "merge_k"), stats={"junctions merged": count, "edges": len(edges)})

    def _priced(self, n, nodes, edges, removed, merged_after=0, log=None):
        v = graph_vec(nodes, edges); v.lines([r["path"] for r in removed], REMOVED, 2.0, "removed by its price"); v.save(self.f("v_priced.json"))
        log = log or {}
        self.E["priced"] = entry("priced", vectors=[dict(file="v_priced.json", label="graph and removed edges")], background=True,
                                 params=pick(self.p, "e0", "edge_price", "end_price", "loop_price", "loop_full", "loop_free", "w_strong", "end_min_len"),
                                 stats={"edges removed": len(removed), "of them closing a loop": log.get("removed_loop_edges"),
                                        "with a free end": log.get("removed_free_end_branches"), "junctions merged afterwards": merged_after, "edges left": len(edges)})

    def _geometry(self, n, edges, nodes, blur=None, blur_edges=None):
        from . import consol
        C, Wl = [], []
        for e in edges:
            q = np.asarray(e["xy"], float); r = np.asarray(e["r"], float)
            if len(q) < 2: continue
            C.append(q)
            if len(q) >= 3 and len(r) == len(q):
                nrm = consol.normals(q); Wl += [q + nrm * r[:, None], q - nrm * r[:, None]]
        Vec().lines(Wl, "#ffa030", 1.0, "walls (radius either side)").lines(C, GRAPH, 1.5, "centreline").save(self.f("v_geometry.json"))
        rr = np.concatenate([np.asarray(e["r"], float) for e in edges]) if edges else np.zeros(0)
        self.E["geometry"] = entry("geometry", vectors=[dict(file="v_geometry.json", label="centrelines and walls")], background=True,
                                   params=dict(pick(self.p, "smooth", "axis_iters", "axis_cap", "psf", "blur_min_r"), **{"blur measured (px)": round(float(blur), 2) if blur else None}),
                                   stats={"edges": len(edges), "blur measured on (edges)": blur_edges, "median diameter (µm)": round(float(2 * UM * np.median(rr)), 1) if len(rr) else None})

    def _continuity(self, n, R, S, d_piece=None):
        from . import resolve as RS
        v = network_vec(R); pairs = []
        G = S["G"]; N = np.asarray(G["nodes"], float)
        for c in S.get("clusters", []):
            for pr in c.get("pairs", []):
                a, b = c["arms"][pr[0]], c["arms"][pr[1]]
                pa = a["path"][min(int(a.get("i0", 0)), len(a["path"]) - 1)]; pb = b["path"][min(int(b.get("i0", 0)), len(b["path"]) - 1)]
                pairs.append(np.array([pa, N[a["node"]], N[b["node"]], pb], float))
        v.lines(pairs, "#ffffff", 1.0, "arms paired through a node")
        v.save(self.f("v_continuity.json")); lg = R.get("log", {})
        self.E["continuity"] = entry("continuity", vectors=[dict(file="v_continuity.json", label="vessels, pairs and meeting points")], background=True,
                                     params=dict(pick(RS.P, "max_arms", "offset", "off_len", "jump", "jump_reach", "jump_cone"), coordinates="+".join(RS.P.get("use", ()))),
                                     stats={k: lg.get(k) for k in ("clusters", "pairs", "junctions", "t_contacts", "crossings", "contacts", "jumps", "vessels")})

    def _thin(self, n, R, dropped, passes, cutoff_um):
        from . import thin
        v = network_vec(R); v.lines([x["path"] for x in dropped], REMOVED, 2.0, f"cut: under {cutoff_um:.0f} µm"); v.save(self.f("v_thin.json"))
        lg = R.get("log", {})
        self.E["thin"] = entry("thin", vectors=[dict(file="v_thin.json", label="vessels and the pieces cut")], background=True,
                               params={"cutoff (µm)": cutoff_um, "judged by": "line contrast below 20 µm, fitted width from 20 µm", "contrast calibration": thin.CAL},
                               stats={"pieces cut": len(dropped), "length cut (mm)": round(sum(len(x["path"]) for x in dropped) * UM / 1000, 2), "passes": passes,
                                      "vessels": lg.get("vessels"), "junctions": lg.get("junctions"), "crossings": lg.get("crossings"), "T-contacts": lg.get("t_contacts")})

    def speed(self, V, fps, rule):
        rep = [v for v in V if v.get("reportable")]
        sp = [abs(v["v"]) * UM * fps for v in rep]
        self.E["speed"] = entry("speed", network="speed", background=True, params=dict(rule, **{"frame rate (fps)": round(float(fps), 1)}),
                                stats={"vessels": len(V), "with a reportable speed": len(rep), "median speed (µm/s)": round(float(np.median(sp))) if sp else None,
                                       "speeds": "the per-vessel statistics' corrected estimator where they exist (stats/vessels.csv), else the fit's lag search"})

    def f_learned(self, name): return self.f(f"{self.annotator}_{name}")

    def learned(self, mode, R, D, q, paths, seeds, tracker_params, heat_thresholds):
        """the steps of a learned annotator (annotate.py): seeds, the tracked network, the two heat maps with their
        provisional lists, the learned diameter. q: the three dense maps (centreline, junction, crossing heat); D:
        diameter.vessel_diameters; seeds: the tracker's seeds; tracker_params: its settings (tracker.P0); heat_thresholds:
        the junction heat that confirms and the peak heat that adds a junction (dense.TC, dense.TA)"""
        from . import vessels as VS, annotators as AN
        try: valid = np.load(os.path.join(self.d, "field", "maps.npz"))["valid"].astype(bool)
        except Exception: valid = np.ones(np.shape(q[0]), bool)
        files = {k: os.path.basename(p) for k, p in paths.items()}; TP = tracker_params
        v = Vec().points([s_["p"] for s_ in seeds], "dot", ADDED, 2, "seed"); v.save(self.f_learned("v_seeds.json"))
        self.E["seeds"] = entry("seeds", vectors=[dict(file=f"{self.annotator}_v_seeds.json", label="seeds")], background=True,
                                params={"every (px)": TP.get("seed_every")}, stats={"seeds": len(seeds)})
        T = R.get("tracks", {})
        v = network_vec(R); v.save(self.f_learned("v_tracker.json"))
        self.E["tracker"] = entry("tracker", vectors=[dict(file=f"{self.annotator}_v_tracker.json", label="tracked vessels, junctions and crossings")], background=True,
                                  params={"model": files["tracker"], "way on (probability)": TP.get("tau_go"), "cone (degrees)": TP.get("cone"), "zoomed out for vessels wider than (µm)": TP.get("d_ref")},
                                  stats={"tracks": len(T), "vessels": len(set(R.get("vessel_of_edge", []))), "junctions": len(R.get("junctions", [])), "crossings": len(R.get("crossings", []))})
        J = R.get("junctions", []); P = R.get("provisional", {})
        heat(self.f_learned("heat_junctions.jpg"), q[1], valid, 0.0, 1.0, "magma")
        v = network_vec(R); v.points([j["p"] for j in J if j.get("heat_confirmed")], "ring", JUNCTION, 8, "junction confirmed by the heat map")
        v.points([x["p"] for x in P.get("junctions", [])], "dot", "#c058ff", 5, "heat-map junction added (provisional)"); v.save(self.f_learned("v_heat_junctions.json"))
        self.E["heat_junctions"] = entry("heat_junctions", images=[dict(file=f"{self.annotator}_heat_junctions.jpg", label="junction heat", legend="0 (dark) to 1 (bright)")],
                                         vectors=[dict(file=f"{self.annotator}_v_heat_junctions.json", label="network, confirmed and added junctions")],
                                         params={"model": files["dense"], "confirms at": heat_thresholds[0], "adds a peak from": heat_thresholds[1]}, stats={"network junctions": len(J), "confirmed": P.get("confirmed"), "added (provisional)": len(P.get("junctions", []))})
        heat(self.f_learned("heat_crossings.jpg"), q[2], valid, 0.0, 1.0, "magma")
        network_vec(R).save(self.f_learned("v_heat_crossings.json"))
        self.E["heat_crossings"] = entry("heat_crossings", images=[dict(file=f"{self.annotator}_heat_crossings.jpg", label="crossing heat", legend="0 (dark) to 1 (bright)")],
                                         vectors=[dict(file=f"{self.annotator}_v_heat_crossings.json", label="the tracker's network and crossings")],
                                         params={"model": files["dense"]}, stats={"network crossings": len(R.get("crossings", []))})
        v = Vec(); ratios = []
        for p_ in (VS.vessel_paths(R) if R.get("export") else []):
            dl = D["lumen"].get(p_["id"]); df = R["vessel_d_um"].get(p_["id"], np.nan)
            if dl is None or not np.isfinite(df): continue
            if df >= AN.LEARNED_D_MAX_UM: v.lines([p_["path"]], "#808080", 1.5, f"fitted {AN.LEARNED_D_MAX_UM:.0f} µm and more: fitted width kept"); continue
            rt = dl / max(df, 1e-6); ratios.append(rt)
            col = "#2f7de1" if rt < 0.8 else "#ff8c1a" if rt > 1.25 else "#3ddc84"
            v.lines([p_["path"]], col, 2.5, "learned under 0.8 of fitted" if rt < 0.8 else "learned over 1.25 of fitted" if rt > 1.25 else "learned within 0.8-1.25 of fitted")
        v.save(self.f_learned("v_learned_diameter.json"))
        dls = [x for x in D["lumen"].values() if np.isfinite(x)]
        self.E["learned_diameter"] = entry("learned_diameter", vectors=[dict(file=f"{self.annotator}_v_learned_diameter.json", label="vessels by learned / fitted diameter")], background=True,
                                           params={"model": files["diameter"], "given below (µm, fitted)": AN.LEARNED_D_MAX_UM, "views averaged": D.get("views"), "query every (px)": D.get("step")},
                                           stats={"queries": D.get("queries"), "vessels with a learned diameter": len(ratios), "median learned / fitted": round(float(np.median(ratios)), 2) if ratios else None,
                                                  "median learned (µm), all vessels": round(float(np.median(dls)), 1) if dls else None})

    def save(self, why=None):
        """why: the fit was stopped, for what the stages it did not keep show instead"""
        if self.annotator:
            _part(self.d, f"fit-{self.annotator}", dict(self.E, _stopped=why) if why else self.E, annotator=self.annotator); return
        _part(self.d, "fit", dict(self.E, _stopped=why) if why else self.E)


# ------------------------------------------------------------------------------------------------ the network
def write_network(d, R, V, fps, canvas, annotator="analytic"):
    """fit/network.json: the burst's vessels (centreline, diameter, the fit's own speed signed along the centreline)
    and its meeting points, for viewers; the per-vessel statistics (stats/vessels.csv) join on the vessel id.
    A learned annotator's network adds each vessel's learned lumen diameter (d_learned_um: only where the fitted
    diameter is under 30 um) and the junction heat map's provisional junctions (provisional)."""
    nodes = [dict(x=round(float(j["p"][0]), 1), y=round(float(j["p"][1]), 1), kind=j["kind"]) for j in R.get("junctions", [])]
    nodes += [dict(x=round(float(x["p"][0]), 1), y=round(float(x["p"][1]), 1), kind=x["kind"]) for x in R.get("crossings", []) if x["kind"] in ("crossing", "contact")]
    ves = []
    for v in V:
        P = np.asarray(v["path"], float); r = np.asarray(v.get("r", []), float)
        ves.append(dict(id=int(v["id"]), xy=_flat(P), r_px=round(float(np.median(r)), 2) if len(r) else None, d_um=_num(float(v.get("d_um", np.nan))), d_from=v.get("d_from", ""),
                        v_px_frame=_num(float(v.get("v", np.nan))), conf=_num(float(v.get("conf", 0.0))), reportable=bool(v.get("reportable"))))
        if "d_learned_um" in v: ves[-1]["d_learned_um"] = _num(float(v["d_learned_um"]))
    out = dict(version=1, canvas=list(canvas), um_per_px=UM, fps=float(fps), vessels=ves, nodes=nodes, annotator=annotator)
    pv = R.get("provisional")
    if pv:
        out["provisional"] = dict(source=pv.get("source"), rule=pv.get("rule"),
                                  junctions=[dict(x=round(float(x["p"][0]), 1), y=round(float(x["p"][1]), 1), heat=round(float(x["heat"]), 3)) for x in pv.get("junctions", [])],
                                  confirmed=[dict(x=round(float(j["p"][0]), 1), y=round(float(j["p"][1]), 1)) for j in R.get("junctions", []) if j.get("heat_confirmed")])
    os.makedirs(os.path.join(d, "fit"), exist_ok=True)
    tmp = os.path.join(d, "fit", "network.json.tmp")
    with open(tmp, "w") as f: json.dump(out, f, separators=(",", ":"))
    os.replace(tmp, os.path.join(d, "fit", "network.json"))


def main():
    """python -m limbusmap.steps DIR BURST_DIR: the preprocessing steps of the burst folder DIR (limbusmap's output)"""
    d, burst = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else None)
    write_pre(d, burst); print("steps: preprocessing written", d, flush=True)


if __name__ == "__main__":
    main()

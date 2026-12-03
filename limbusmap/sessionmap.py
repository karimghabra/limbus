"""The map of a session: mosaic of the bursts' stabilised means, the merged network drawn on it, the per-vessel and
per-stretch tables, the coverage map and the statistics page.

    merge      mapmerge.merge: every map pixel belongs to the fitted burst in which it lies deepest inside the fitted area;
               each burst's vessels are cut to its own pixels and joined across the seams
    mosaic     each burst's stabilised mean (contrast-normalised) resampled into the map and blended with feathered
               weights
    network    vessel colour = red-cell speed (grey: no reportable speed), line width = diameter class; junctions
               white dots, T-contacts white rings, crossings yellow rings
    tables     vessels.csv (one row per merged vessel), stretches.csv (one row per burst's piece of a vessel: its own
               speed, direction and tortuosity), junctions.csv
    coverage   where tissue was seen (how many bursts), the gaps inside the mapped area, each burst's outline

A merged vessel takes its diameter and speed from the per-burst statistics (vstats.py) of the pieces it is made of,
length-weighted, speed over the pieces with a reportable speed. Length and tortuosity are measured again on the
merged path (vgeom, the statistics' settings). Port of the virtual-exam map statistics (map_stats.py) without the
comparison against a synthetic truth."""
import os, json, csv, math, functools
import numpy as np, cv2
from . import mosaic as M, mapmerge as MM, vgeom as G
from .mosaic import UM

SIGMA_UM, TRIM_UM, MIN_TORT_UM = 24.0, 16.0, 150.0
D_CLASSES = (("measured", 30.0), ("provisional", 20.0), ("unresolved", 0.0))


def d_class(d):
    if not np.isfinite(d): return "unknown"
    for c, lo in D_CLASSES:
        if d >= lo: return c
    return "unresolved"


def _num(r, k):
    try: return float(r[k])
    except (KeyError, ValueError, TypeError): return float("nan")


def _true(r, k):
    return str(r.get(k, "")).lower() == "true"


def stats_rows(F):
    """the burst's per-vessel statistics (vstats.py) by vessel id"""
    f = os.path.join(F.get("dir", ""), "stats", "vessels.csv")
    if F.get("kind") != "full" or not os.path.exists(f): return {}
    return {int(r["vessel"]): r for r in csv.DictReader(open(f))}


def map_heading(F, pose, heading_deg):
    """a field's flow heading (deg counter-clockwise from +x, image y down) as a heading on the map"""
    if not np.isfinite(heading_deg): return float("nan")
    t = math.radians(heading_deg); v = M.rot(-pose[2]) @ np.array([math.cos(t), -math.sin(t)])
    return float(math.degrees(math.atan2(-v[1], v[0])) % 360.0)


# ------------------------------------------------------------------------------------------------- merge + tables
def build(fields, poses, Re=M.RE_UM, log=print):
    """merged network of one island and its tables"""
    Mg = MM.merge(fields, poses, Re, log=log)
    FF = {F["name"]: F for F in fields}; rows_by = {F["name"]: stats_rows(F) for F in fields}
    stretches = []
    for p in Mg["pieces"]:
        r = rows_by[p["field"]].get(int(p["vid"]), {}); L = float(np.linalg.norm(np.diff(p["P"], axis=0), axis=1).sum()) * UM
        rep = _true(r, "speed_reportable"); sp = _num(r, "speed_um_s") if rep else float("nan")
        tort = G.tortuosity(p["P"], UM, SIGMA_UM, TRIM_UM) if L >= MIN_TORT_UM + 2 * TRIM_UM else {}
        d = _num(r, "d_um") if r else p["d_um"]
        stretches.append(dict(stretch=p["id"], vessel=p.get("mv", -1), burst=p["field"], burst_vessel=int(p["vid"]), x_um=float(p["P"][len(p["P"]) // 2, 0] * UM), y_um=float(p["P"][len(p["P"]) // 2, 1] * UM),
                              length_mm=L / 1000, d_um=d, d_class=d_class(d), speed_um_s=sp, speed_reportable=rep, speed_near_limit=_true(r, "speed_near_limit"),
                              speed_conf=_num(r, "speed_conf"), speed_se_um_s=_num(r, "speed_se_um_s"),
                              direction_deg=map_heading(FF[p["field"]], poses[p["field"]], _num(r, "heading_deg")) if rep else float("nan"),
                              tort_dm=tort.get("dm", float("nan")), tort_soam_rad_mm=tort.get("soam", float("nan")),
                              whole=bool(p["whole"]), touches_border=_true(r, "touches_border")))
    st_by_piece = {s["stretch"]: s for s in stretches}; rows = []
    for v in Mg["vessels"]:
        P = v["P"]; pcs = [st_by_piece[i] for i in v["pieces"]]; L = np.array([s["length_mm"] for s in pcs], float)
        d = np.array([s["d_um"] for s in pcs]); sp = np.array([s["speed_um_s"] for s in pcs])
        ok = np.isfinite(d); d_um = float((d[ok] * L[ok]).sum() / max(L[ok].sum(), 1e-12)) if ok.any() else v["d_um"]
        oks = np.isfinite(sp); speed = float((sp[oks] * L[oks]).sum() / max(L[oks].sum(), 1e-12)) if oks.any() else float("nan")
        length_um = v["length_px"] * UM; tort = G.tortuosity(P, UM, SIGMA_UM, TRIM_UM) if length_um >= MIN_TORT_UM + 2 * TRIM_UM else {}
        dirs = [s["direction_deg"] for s, o in zip(pcs, oks) if o and np.isfinite(s["direction_deg"])]
        near = any(s["speed_near_limit"] for s in pcs if np.isfinite(s["speed_um_s"]))
        rows.append(dict(vessel=v["id"], bursts=";".join(v["fields"]), pieces=len(pcs), stitches=v["stitches"], x_um=float(P[len(P) // 2, 0] * UM), y_um=float(P[len(P) // 2, 1] * UM),
                         length_mm=length_um / 1000, d_um=d_um, d_class=d_class(d_um), speed_um_s=speed, speed_length_share=float(L[oks].sum() / max(L.sum(), 1e-12)),
                         direction_deg=dirs[int(np.argmax([L[i] for i, (s, o) in enumerate(zip(pcs, oks)) if o and np.isfinite(s["direction_deg"])]))] if dirs else float("nan"),
                         tort_dm=tort.get("dm", float("nan")), tort_soam_rad_mm=tort.get("soam", float("nan")), tort_icm=tort.get("icm", float("nan")),
                         speed_provisional=bool((not oks.any()) or near), speed_near_limit=bool(near), diameter_provisional=d_class(d_um) != "measured",
                         across_seam=v["stitches"] > 0, touches_border=any(s["touches_border"] for s in pcs)))
    return dict(Mg=Mg, rows=rows, stretches=stretches)


VESSEL_COLUMNS = dict(
    vessel="merged vessel id (one id through crossings, along the trunk and across the seams between bursts)", bursts="bursts that contribute to it",
    pieces="stretches it is made of (one per burst's piece)", stitches="seams it was joined across", x_um="map x of its midpoint, um", y_um="map y of its midpoint (down), um",
    length_mm="length of the merged centreline", d_um="diameter, length-weighted over its stretches", d_class="measured (>= 30 um, fitted width) | provisional (20-30 um) | unresolved (< 20 um, from contrast)",
    speed_um_s="red-cell speed (corrected estimator), length-weighted over the stretches with a reportable speed", speed_length_share="share of its length with a reportable speed",
    direction_deg="flow direction on the map, degrees counter-clockwise from +x (map y points down), of its longest stretch with a reportable speed",
    tort_dm="tortuosity: arc / chord of the smoothed centreline (24 um), ends trimmed 16 um; empty under 0.18 mm", tort_soam_rad_mm="sum of angles: total absolute turning / length",
    tort_icm="inflection count metric", speed_provisional="no reportable speed, or a speed near the estimator's limit (read as a lower bound)",
    speed_near_limit="above 7 px/frame: may be the alias of a faster flow", diameter_provisional="diameter class is not 'measured'",
    across_seam="joined across a seam between bursts", touches_border="an end lies at the edge of a burst's field (the vessel continues outside what was seen)")


def write_csv(path, rows, cols=None):
    if not rows:
        open(path, "w").write(",".join(cols or []) + "\n"); return
    cols = cols or list(rows[0].keys())
    def fmt(x):
        if isinstance(x, (bool, np.bool_)): return "true" if x else "false"
        if isinstance(x, (float, np.floating)): return "" if not np.isfinite(x) else f"{x:.6g}"
        return x
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols); [w.writerow([fmt(r.get(c, "")) for c in cols]) for r in rows]


# ------------------------------------------------------------------------------------------------- images
def _field_box(F, pose, origin, shape, Re):
    """bounding box (x0, y0, x1, y1) of field F on the map grid"""
    h, w = F["shape"]; t = np.linspace(0, 1, 9)
    e = np.vstack([np.c_[t * (w - 1), np.zeros(9)], np.c_[t * (w - 1), np.full(9, h - 1)], np.c_[np.zeros(9), t * (h - 1)], np.c_[np.full(9, w - 1), t * (h - 1)]])
    m = M.canvas_to_map(F, e, pose, 0.0, Re) - origin
    x0, y0 = np.floor(m.min(0)).astype(int) - 2; x1, y1 = np.ceil(m.max(0)).astype(int) + 3
    return max(x0, 0), max(y0, 0), min(x1, shape[1]), min(y1, shape[0])


def _norm8(F):
    """the burst's stabilised mean, contrast-normalised over its field (exposure and gain differ between bursts)"""
    a = F["mean8"].astype(np.float32); v = F["valid"] & (a > 0)
    if not v.any(): return a
    lo, hi = np.percentile(a[v], [1, 99.5]); return np.clip((a - lo) / max(hi - lo, 1e-3) * 235 + 10, 0, 255)


def mosaic(fields, poses, origin, shape, Re=M.RE_UM, feather=48.0):
    """the bursts' means blended on the map grid (float 0-255, NaN where nothing was seen) and the coverage count"""
    acc = np.zeros(shape, np.float32); wsum = np.zeros(shape, np.float32); cover = np.zeros(shape, np.uint8)
    for F in fields:
        x0, y0, x1, y1 = _field_box(F, poses[F["name"]], origin, shape, Re)
        if x1 <= x0 or y1 <= y0: continue
        sub = (y1 - y0, x1 - x0); o = origin + np.array([x0, y0], float)
        img = M.render_to_map(F, _norm8(F), poses[F["name"]], o, sub, 1.0, Re=Re, interp=cv2.INTER_CUBIC)
        dist = cv2.distanceTransform(np.pad(F["valid"], 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
        wgt = M.render_to_map(F, np.minimum(dist, feather) / feather, poses[F["name"]], o, sub, 1.0, Re=Re)
        inside = M.render_to_map(F, F["valid"].astype(np.float32), poses[F["name"]], o, sub, 1.0, Re=Re) > 0.5
        wgt = np.where(inside, np.maximum(wgt, 1e-3), 0)
        acc[y0:y1, x0:x1] += img * wgt; wsum[y0:y1, x0:x1] += wgt; cover[y0:y1, x0:x1] += inside.astype(np.uint8)
    out = np.where(wsum > 0, acc / np.maximum(wsum, 1e-9), np.nan)
    return out, cover


@functools.lru_cache(maxsize=1)
def speed_cmap():
    """matplotlib's 'plasma' without its darkest eighth (slow vessels stay visible on the dark parts of the mosaic)"""
    import matplotlib
    from matplotlib.colors import ListedColormap
    return ListedColormap(matplotlib.colormaps["plasma"](np.linspace(0.14, 0.97, 256)), name="speed")


def speed_colour(v, vmax):
    """BGR colour of a speed: slow = violet, fast = yellow"""
    c = speed_cmap()(float(np.clip(v / max(vmax, 1e-9), 0, 1)))
    return (int(255 * c[2]), int(255 * c[1]), int(255 * c[0]))


def width_px(d_um):
    return 1 if not np.isfinite(d_um) or d_um < 20 else 2 if d_um < 30 else 3


def draw_network(img8, B, vmax, scale=1.0):
    """the merged network on a BGR image of the map (scale: image px per map px)"""
    out = img8.copy(); Mg = B["Mg"]; S = 16
    pts = lambda P: np.round(np.asarray(P, float) * scale * S).astype(np.int32).reshape(-1, 1, 2)
    order = sorted(zip(Mg["vessels"], B["rows"]), key=lambda vr: (np.isfinite(vr[1]["speed_um_s"]), vr[1]["d_um"] if np.isfinite(vr[1]["d_um"]) else 0))
    for v, r in order:
        w = max(1, int(round(width_px(r["d_um"]) * max(scale, 0.5))))
        col = speed_colour(r["speed_um_s"], vmax) if np.isfinite(r["speed_um_s"]) else (150, 150, 150)
        if w > 1: cv2.polylines(out, [pts(v["P"])], False, (20, 20, 20), w + 2, cv2.LINE_AA, 4)
        cv2.polylines(out, [pts(v["P"])], False, col, w, cv2.LINE_AA, 4)
    rr = max(3, int(round(5 * max(scale, 0.6))))
    for n in Mg["nodes"]:
        c = tuple(np.round(np.asarray(n["p"]) * scale * S).astype(int).tolist())
        if n["kind"] == "crossing": cv2.circle(out, c, (rr + 3) * S, (0, 235, 255), 2, cv2.LINE_AA, 4)
        elif n["kind"] == "t-contact": cv2.circle(out, c, rr * S, (255, 255, 255), 2, cv2.LINE_AA, 4)
        else:
            cv2.circle(out, c, rr * S, (20, 20, 20), -1, cv2.LINE_AA, 4); cv2.circle(out, c, (rr - 1) * S, (255, 255, 255), -1, cv2.LINE_AA, 4)
    return out


def legend_strip(width, vmax, title):
    """a white strip with the colour scale, the symbols and a 1 mm scale bar (BGR)"""
    H = 70; s = np.full((H, width, 3), 255, np.uint8); f = cv2.FONT_HERSHEY_SIMPLEX; ink = (25, 25, 25)
    cv2.putText(s, title, (12, 24), f, 0.6, ink, 1, cv2.LINE_AA)
    x = 12; y = 50
    cv2.putText(s, "speed", (x, y + 5), f, 0.45, ink, 1, cv2.LINE_AA); x += 55
    for i in range(160): cv2.line(s, (x + i, y - 6), (x + i, y + 6), speed_colour(vmax * i / 159, vmax), 1)
    cv2.putText(s, "0", (x - 4, y + 22), f, 0.4, ink, 1, cv2.LINE_AA); cv2.putText(s, f"{vmax:.0f} um/s", (x + 130, y + 22), f, 0.4, ink, 1, cv2.LINE_AA); x += 175
    cv2.line(s, (x, y), (x + 30, y), (150, 150, 150), 2); cv2.putText(s, "no reportable speed", (x + 36, y + 5), f, 0.45, ink, 1, cv2.LINE_AA); x += 200
    cv2.circle(s, (x, y), 5, (20, 20, 20), -1); cv2.circle(s, (x, y), 4, (255, 255, 255), -1); cv2.putText(s, "junction", (x + 10, y + 5), f, 0.45, ink, 1, cv2.LINE_AA); x += 90
    cv2.circle(s, (x, y), 5, (120, 120, 120), 2); cv2.putText(s, "T-contact", (x + 10, y + 5), f, 0.45, ink, 1, cv2.LINE_AA); x += 100
    cv2.circle(s, (x, y), 8, (0, 200, 230), 2); cv2.putText(s, "crossing", (x + 13, y + 5), f, 0.45, ink, 1, cv2.LINE_AA); x += 100
    for k, lab in ((1, "< 20 um"), (2, "20-30"), (3, ">= 30 um")):
        cv2.line(s, (x, y), (x + 24, y), (90, 90, 90), k); cv2.putText(s, lab, (x + 28, y + 5), f, 0.42, ink, 1, cv2.LINE_AA); x += 95
    L = int(round(1000 / UM)); xe = width - 20
    if xe - L > x + 10:
        cv2.line(s, (xe - L, y), (xe, y), ink, 3); cv2.putText(s, "1 mm", (xe - L // 2 - 18, y - 10), f, 0.45, ink, 1, cv2.LINE_AA)
    return s


def coverage_image(fields, poses, origin, shape, Re, newest=None, scale=0.25, title="Coverage"):
    """the coverage map (BGR): grey = not seen, blue shades = seen by 1 / 2 / 3+ bursts, red hatching = gaps inside
    the mapped area, each burst outlined and numbered in recording order (the newest in red)"""
    h, w = int(math.ceil(shape[0] * scale)), int(math.ceil(shape[1] * scale)); cover = np.zeros((h, w), np.uint8); masks = []
    for F in fields:
        m = M.render_to_map(F, F["valid"].astype(np.float32), poses[F["name"]], origin, (h, w), scale, Re=Re) > 0.5
        cover += m.astype(np.uint8); masks.append(m)
    img = np.full((h, w, 3), 236, np.uint8)
    for k, col in ((1, (240, 214, 170)), (2, (220, 160, 80)), (3, (160, 90, 30))):
        img[cover >= k] = col
    seen = cover > 0; gaps = np.zeros_like(seen)
    if seen.any():
        cs, _ = cv2.findContours(seen.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = np.zeros((h, w), np.uint8); cv2.fillPoly(hull, [cv2.convexHull(np.vstack(cs))], 1)
        gaps = (hull > 0) & ~seen
        yy, xx = np.mgrid[:h, :w]; hatch = ((xx + yy) % 8) < 3
        img[gaps & hatch] = (60, 60, 220); img[gaps & ~hatch] = (215, 215, 245)
    f = cv2.FONT_HERSHEY_SIMPLEX
    for i, (F, m) in enumerate(zip(fields, masks)):
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        col = (30, 30, 220) if F["name"] == newest else (40, 40, 40)
        cv2.drawContours(img, cs, -1, col, 3 if F["name"] == newest else 1, cv2.LINE_AA)
        if m.any():
            ys, xs = np.nonzero(m); c = (int(xs.mean()) - 8, int(ys.mean()) + 6)
            cv2.putText(img, str(i + 1), c, f, 0.6, (255, 255, 255), 3, cv2.LINE_AA); cv2.putText(img, str(i + 1), c, f, 0.6, col, 1, cv2.LINE_AA)
    pad = np.full((54, w, 3), 255, np.uint8); ink = (25, 25, 25)
    cv2.putText(pad, title, (8, 20), f, 0.55, ink, 1, cv2.LINE_AA)
    x = 8
    for col, lab in (((240, 214, 170), "1 burst"), ((220, 160, 80), "2"), ((160, 90, 30), "3+"), ((60, 60, 220), "gap"), ((236, 236, 236), "not seen")):
        cv2.rectangle(pad, (x, 32), (x + 14, 46), col, -1); cv2.rectangle(pad, (x, 32), (x + 14, 46), (120, 120, 120), 1); cv2.putText(pad, lab, (x + 18, 45), f, 0.42, ink, 1, cv2.LINE_AA); x += 30 + 9 * len(lab)
    L = int(round(1000 / UM * scale))
    if w - 12 - L > x: cv2.line(pad, (w - 12 - L, 40), (w - 12, 40), ink, 2); cv2.putText(pad, "1 mm", (w - 12 - L // 2 - 16, 30), f, 0.4, ink, 1, cv2.LINE_AA)
    a = float(seen.sum()) / scale ** 2 * (UM / 1000) ** 2; g = float(gaps.sum()) / scale ** 2 * (UM / 1000) ** 2; t2 = float((cover >= 2).sum()) / scale ** 2 * (UM / 1000) ** 2
    return np.vstack([pad, img]), dict(area_mm2=a, gap_mm2=g, seen_twice_mm2=t2)


# ------------------------------------------------------------------------------------------------- statistics page
def network_numbers(B, area_mm2):
    rows = B["rows"]; Mg = B["Mg"]
    if not rows: return dict(vessels=0, area_mm2=area_mm2)
    Lr = np.array([r["length_mm"] for r in rows]); sp = np.array([r["speed_um_s"] for r in rows]); dv = np.array([r["d_um"] for r in rows])
    J = [n for n in Mg["nodes"] if n["kind"] == "junction"]; T = [n for n in Mg["nodes"] if n["kind"] == "t-contact"]; X = [n for n in Mg["nodes"] if n["kind"] == "crossing"]
    skel = np.zeros(Mg["shape"], bool)
    for v in Mg["vessels"]:
        q = np.round(v["P"]).astype(int); ok = (q[:, 0] >= 0) & (q[:, 0] < skel.shape[1]) & (q[:, 1] >= 0) & (q[:, 1] < skel.shape[0]); skel[q[ok, 1], q[ok, 0]] = True
    try: Dk = float(G.box_dimension(skel, field=Mg["owner"] >= 0)[0])
    except Exception: Dk = float("nan")
    fin = np.isfinite(dv); o = np.argsort(dv[fin])
    return dict(area_mm2=area_mm2, vessels=len(rows), length_mm=float(Lr.sum()), length_density_mm_mm2=float(Lr.sum() / max(area_mm2, 1e-9)), junctions=len(J), t_contacts=len(T), crossings=len(X),
                branch_point_density_mm2=(len(J) + len(T)) / max(area_mm2, 1e-9), crossing_density_mm2=len(X) / max(area_mm2, 1e-9), fractal_dim_centreline=Dk,
                median_d_um=float(np.nanmedian(dv)) if fin.any() else None,
                length_weighted_median_d_um=float(dv[fin][o][np.searchsorted(np.cumsum(Lr[fin][o]), Lr[fin].sum() / 2)]) if fin.any() else None,
                speeds=int(np.isfinite(sp).sum()), speed_length_share=float(Lr[np.isfinite(sp)].sum() / max(Lr.sum(), 1e-12)),
                median_speed_um_s=float(np.nanmedian(sp)) if np.isfinite(sp).any() else None, stitched_vessels=int(sum(r["stitches"] > 0 for r in rows)),
                median_tort_dm=float(np.nanmedian([r["tort_dm"] for r in rows])) if np.isfinite([r["tort_dm"] for r in rows]).any() else None,
                by_class={c: dict(vessels=int(sum(r["d_class"] == c for r in rows)), length_mm=float(sum(r["length_mm"] for r in rows if r["d_class"] == c))) for c in ("measured", "provisional", "unresolved")})


def dashboard(B, net, path, title, cover_img=None):
    from .vfig import plt, INK, INK2, C1, C2, C4, CLASS_COL
    from matplotlib.collections import LineCollection
    import matplotlib
    Mg = B["Mg"]; rows = B["rows"]; Hm, Wm = Mg["shape"]
    mh = float(np.clip(7.6 * Hm / max(Wm, 1), 1.5, 6.5)); FH = 1.45 + mh + 0.55 + 2.7 + 0.45      # figure height (in) from the map's shape
    fy = lambda inch_from_top: 1.0 - inch_from_top / FH                                        # inches from the top -> figure fraction
    fig = plt.figure(figsize=(16, FH)); fig.text(0.02, fy(0.4), title, fontsize=15, fontweight="bold")
    sp = np.array([r["speed_um_s"] for r in rows]) if rows else np.zeros(0); dv = np.array([r["d_um"] for r in rows]) if rows else np.zeros(0)
    Lr = np.array([r["length_mm"] for r in rows]) if rows else np.zeros(0)
    f = lambda v, fmt: "-" if v is None or (isinstance(v, float) and not np.isfinite(v)) else fmt.format(v)
    heads = [("map area", f(net.get("area_mm2"), "{:.1f} mm²")), ("vessels", f(net.get("vessels"), "{}")), ("centreline", f(net.get("length_mm"), "{:.0f} mm")),
             ("length density", f(net.get("length_density_mm_mm2"), "{:.2f} mm/mm²")), ("branch points", f(net.get("branch_point_density_mm2"), "{:.1f} /mm²")),
             ("crossings", f(net.get("crossing_density_mm2"), "{:.1f} /mm²")), ("fractal dim.", f(net.get("fractal_dim_centreline"), "{:.2f}")),
             ("median speed", f(net.get("median_speed_um_s"), "{:.0f} µm/s")), ("speeds reported", f"{net.get('speeds', 0)} ({100 * net.get('speed_length_share', 0):.0f} % of length)"),
             ("across seams", f"{net.get('stitched_vessels', 0)} vessels")]
    hx = [0.02, 0.095, 0.155, 0.23, 0.33, 0.42, 0.50, 0.585, 0.68, 0.84]
    for i, (a, b) in enumerate(heads):
        fig.text(hx[i], fy(0.75), a, fontsize=8.5, color=INK2); fig.text(hx[i], fy(1.02), b, fontsize=11.5, fontweight="bold")

    def map_ax(rect, ttl):
        ax = fig.add_axes(rect); ax.set_title(ttl); s = max(1, int(max(Hm, Wm) / 1500))
        ax.imshow(np.where(Mg["owner"][::s, ::s] >= 0, 0.93, 1.0), cmap="gray", vmin=0, vmax=1, extent=(0, Wm, Hm, 0), interpolation="nearest")
        ax.set_xlim(0, Wm); ax.set_ylim(Hm, 0); ax.set_aspect("equal", anchor="N"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for s_ in ax.spines.values(): s_.set_visible(False)
        x1 = Wm - 60; ax.plot([x1 - 1000 / UM, x1], [Hm - 40, Hm - 40], color=INK, lw=2); ax.text(x1 - 500 / UM, Hm - 60, "1 mm", ha="center", va="bottom", fontsize=8)
        return ax
    J = [n for n in Mg["nodes"] if n["kind"] in ("junction", "t-contact")]; X = [n for n in Mg["nodes"] if n["kind"] == "crossing"]
    ax = map_ax([0.015, fy(1.45 + mh), 0.475, mh / FH], "Network: diameter class, branch points, crossings")
    for c in ("unresolved", "provisional", "measured"):
        sel = [(v, r) for v, r in zip(Mg["vessels"], rows) if r["d_class"] == c]
        if sel: ax.add_collection(LineCollection([v["P"][::3] for v, _ in sel], colors=CLASS_COL[c], linewidths=[float(np.clip(0.04 * r["d_um"], 0.5, 4.0)) for _, r in sel], capstyle="round"))
    if J: ax.scatter([n["p"][0] for n in J], [n["p"][1] for n in J], s=3, color=INK, zorder=5, linewidths=0)
    if X: ax.scatter([n["p"][0] for n in X], [n["p"][1] for n in X], s=9, marker="x", color=INK, zorder=5, linewidths=0.6)
    for c, lab in (("measured", "width, 30 µm and up"), ("provisional", "width, 20-30 µm"), ("unresolved", "from contrast, under 20 µm")): ax.plot([], [], color=CLASS_COL[c], lw=2.5, label=lab)
    ax.legend(loc="lower left", fontsize=7.5, ncol=3, frameon=True, facecolor="white", edgecolor="none", framealpha=0.85)
    ax = map_ax([0.485, fy(1.45 + mh), 0.475, mh / FH], "Red-cell speed (grey: no reportable speed)")
    vmax = float(np.nanpercentile(sp, 95)) if np.isfinite(sp).any() else 1.0
    grey = [v["P"][::3] for v, r in zip(Mg["vessels"], rows) if not np.isfinite(r["speed_um_s"])]
    if grey: ax.add_collection(LineCollection(grey, colors="#a8a8a8", linewidths=0.8))
    fs = [(v, r) for v, r in zip(Mg["vessels"], rows) if np.isfinite(r["speed_um_s"])]
    if fs:
        lc = LineCollection([v["P"][::3] for v, _ in fs], cmap=speed_cmap(), linewidths=[float(np.clip(0.04 * r["d_um"], 0.7, 4.0)) for _, r in fs])
        lc.set_array(np.array([r["speed_um_s"] for _, r in fs])); lc.set_clim(0, vmax); ax.add_collection(lc)
        cb = fig.colorbar(lc, cax=fig.add_axes([0.962, fy(1.45 + 0.8 * mh), 0.005, 0.6 * mh / FH])); cb.ax.tick_params(labelsize=6.5); cb.ax.set_title("µm/s", fontsize=7)
    y0, hh, ww = fy(FH - 0.75), 2.2 / FH, 0.15; xs = [0.04 + 0.192 * i for i in range(5)]
    ax = fig.add_axes([xs[0], y0, ww, hh]); ax.set_title("Diameter"); bins = np.arange(0, 121, 5)
    if len(dv): ax.hist([dv[[r["d_class"] == c for r in rows]] for c in ("unresolved", "provisional", "measured")], bins=bins, stacked=True, color=[CLASS_COL[c] for c in ("unresolved", "provisional", "measured")])
    ax.set_xlabel("diameter, µm"); ax.set_ylabel("vessels")
    ax = fig.add_axes([xs[1], y0, ww, hh]); ax.set_title("Red-cell speed")
    if np.isfinite(sp).any():
        ax.hist(sp[np.isfinite(sp)], bins=20, color=C1); ax.axvline(np.nanmedian(sp), color=INK, ls="--", lw=1)
        ax.text(0.97, 0.95, f"n = {np.isfinite(sp).sum()}\nmedian {np.nanmedian(sp):.0f}", transform=ax.transAxes, ha="right", va="top", fontsize=8, color=INK2)
    ax.set_xlabel("speed, µm/s"); ax.set_ylabel("vessels")
    ax = fig.add_axes([xs[2], y0, ww, hh]); ax.set_title("Speed against diameter"); m = np.isfinite(sp) & np.isfinite(dv)
    if m.any(): ax.scatter(dv[m], sp[m], s=6 + 30 * np.clip(Lr[m], 0, 2), color=C2, alpha=0.6, linewidths=0)
    ax.set_xlabel("diameter, µm"); ax.set_ylabel("speed, µm/s")
    ax = fig.add_axes([xs[3], y0, ww, hh]); ax.set_title("Tortuosity (arc / chord)"); td = np.array([r["tort_dm"] for r in rows]) if rows else np.zeros(0)
    if np.isfinite(td).any(): ax.hist(np.clip(td[np.isfinite(td)], 1, 2), bins=np.linspace(1, 2, 21), color=C4)
    ax.set_xlabel("arc / chord (vessels of 0.18 mm and longer)"); ax.set_ylabel("vessels")
    ax = fig.add_axes([xs[4], y0, ww + 0.02, hh]); ax.set_title("Coverage"); ax.axis("off")
    if cover_img is not None: ax.imshow(cover_img[..., ::-1], interpolation="antialiased")
    fig.text(0.02, 0.1 / FH, "Vessels of 10 µm and wider (the pipeline's cut). Diameters under 20 µm come from contrast and are not resolved; 20-30 µm are provisional. "
             "Speeds above 7 px/frame may be aliased (lower bounds). Point size: vessel length.", fontsize=7.5, color=INK2)
    fig.savefig(path, dpi=110); plt.close(fig)


# ------------------------------------------------------------------------------------------------- page
HTML = """<!doctype html><html><head><meta charset="utf-8"><title>{title}</title><meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{{margin:0;font:14px system-ui,Segoe UI,sans-serif;color:#1b1b1b;background:#f4f4f2}}
header{{padding:10px 16px;background:#fff;border-bottom:1px solid #ddd;display:flex;gap:18px;align-items:center;flex-wrap:wrap}}
h1{{font-size:17px;margin:0}} .k{{color:#666;font-size:12px}} .v{{font-weight:600}}
#view{{position:relative;height:72vh;overflow:hidden;background:#222;cursor:grab}} #view img{{position:absolute;left:0;top:0;transform-origin:0 0;image-rendering:auto;user-select:none}}
#net{{transition:opacity .15s}} main{{padding:12px 16px}} table{{border-collapse:collapse;font-size:13px}} td,th{{padding:3px 8px;border-bottom:1px solid #e3e3e3;text-align:left}}
.row{{display:flex;gap:16px;flex-wrap:wrap}} .row img{{max-width:100%;border:1px solid #ddd;background:#fff}} a{{color:#1b64be}}
</style></head><body>
<header><h1>{title}</h1>{heads}<label><input type="checkbox" id="tog" checked> network</label><span class="k">wheel: zoom, drag: pan, double-click: fit</span></header>
<div id="view"><img id="base" src="{plain}" alt="mosaic"><img id="net" src="{network}" alt="network"></div>
<main>
<img src="{legend}" alt="legend" style="max-width:100%">
<div class="row"><div><h3>Coverage</h3><img src="{coverage}" alt="coverage" style="max-width:640px"></div><div><h3>Summary</h3>{summary}</div></div>
<h3>Statistics</h3><img src="{dashboard}" alt="dashboard" style="max-width:100%">
<p>Tables: <a href="vessels.csv">vessels.csv</a> (one row per vessel), <a href="stretches.csv">stretches.csv</a> (one row per burst's stretch of a vessel),
<a href="columns.json">columns.json</a> (what each column means). Full-resolution images: <a href="{network}">network</a>, <a href="{plain}">mosaic</a>.</p>
</main>
<script>
const v=document.getElementById('view'),b=document.getElementById('base'),n=document.getElementById('net');let s=1,x=0,y=0,d=null;
function ap(){{for(const i of [b,n])i.style.transform=`translate(${{x}}px,${{y}}px) scale(${{s}})`}}
function fit(){{const w=b.naturalWidth||1,h=b.naturalHeight||1;s=Math.min(v.clientWidth/w,v.clientHeight/h);x=(v.clientWidth-w*s)/2;y=(v.clientHeight-h*s)/2;ap()}}
b.onload=fit;if(b.complete)fit();
v.addEventListener('wheel',e=>{{e.preventDefault();const r=v.getBoundingClientRect(),mx=e.clientX-r.left,my=e.clientY-r.top,f=e.deltaY<0?1.25:0.8;x=mx-(mx-x)*f;y=my-(my-y)*f;s*=f;ap()}},{{passive:false}});
v.onmousedown=e=>{{d=[e.clientX-x,e.clientY-y];v.style.cursor='grabbing'}};window.onmouseup=()=>{{d=null;v.style.cursor='grab'}};
window.onmousemove=e=>{{if(d){{x=e.clientX-d[0];y=e.clientY-d[1];ap()}}}};v.ondblclick=fit;
document.getElementById('tog').onchange=e=>{{n.style.opacity=e.target.checked?1:0}};
</script></body></html>"""


def write_island(fields, poses, B, out, title, Re=M.RE_UM, newest=None, log=print):
    """every output of one island into folder out"""
    os.makedirs(out, exist_ok=True); Mg = B["Mg"]; origin = np.asarray(Mg["origin"], float); shape = tuple(Mg["shape"])
    img, cover = mosaic(fields, poses, origin, shape, Re)
    base = np.where(np.isfinite(img), img, 40).astype(np.uint8); base = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    sp = np.array([r["speed_um_s"] for r in B["rows"]]) if B["rows"] else np.zeros(0)
    vmax = float(np.nanpercentile(sp, 95)) if np.isfinite(sp).any() else 1000.0; vmax = max(100.0, round(vmax / 100.0) * 100.0)
    net = draw_network(base, B, vmax)
    cv2.imwrite(os.path.join(out, "map_mosaic.jpg"), base, [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(os.path.join(out, "map_network.jpg"), net, [cv2.IMWRITE_JPEG_QUALITY, 92])
    leg = legend_strip(max(net.shape[1], 1300), vmax, title)
    canvas = np.full((net.shape[0] + leg.shape[0], max(net.shape[1], leg.shape[1]), 3), 255, np.uint8); canvas[:net.shape[0], :net.shape[1]] = net; canvas[net.shape[0]:, :leg.shape[1]] = leg
    cv2.imwrite(os.path.join(out, "map.png"), canvas)
    cv2.imwrite(os.path.join(out, "legend.png"), leg)
    cov, cinfo = coverage_image(fields, poses, origin, shape, Re, newest=newest, title="Coverage: " + ", ".join(f"{i + 1} = {F['name']}" for i, F in enumerate(fields))[:160])
    cv2.imwrite(os.path.join(out, "coverage.png"), cov)
    write_csv(os.path.join(out, "vessels.csv"), B["rows"], list(VESSEL_COLUMNS))
    write_csv(os.path.join(out, "stretches.csv"), B["stretches"])
    json.dump(dict(vessels=VESSEL_COLUMNS, stretches=dict(stretch="stretch id", vessel="merged vessel it belongs to", burst="burst it was fitted in", burst_vessel="vessel id within that burst's own fit (stats/vessels.csv of the burst)",
                                                         direction_deg="flow direction on the map, degrees counter-clockwise from +x (map y down)", whole="the burst's whole vessel (not cut at a seam)",
                                                         speed_conf="direction confidence of the speed estimate", speed_se_um_s="bootstrap standard error over 1 s blocks")),
              open(os.path.join(out, "columns.json"), "w"), indent=1)
    netn = network_numbers(B, Mg["info"]["area_mm2"]); netn.update(gap_mm2=cinfo["gap_mm2"], seen_twice_mm2=cinfo["seen_twice_mm2"], bursts=[F["name"] for F in fields])
    dashboard(B, netn, os.path.join(out, "dashboard.png"), title, cover_img=cov)
    f = lambda v, fmt: "-" if v is None or (isinstance(v, float) and not np.isfinite(v)) else fmt.format(v)
    heads = "".join(f'<div><div class="k">{k}</div><div class="v">{v}</div></div>' for k, v in (
        ("bursts", str(len(fields))), ("area", f(netn.get("area_mm2"), "{:.1f} mm²")), ("vessels", str(netn.get("vessels", 0))), ("centreline", f(netn.get("length_mm"), "{:.0f} mm")),
        ("median speed", f(netn.get("median_speed_um_s"), "{:.0f} µm/s")), ("gaps inside", f(netn.get("gap_mm2"), "{:.2f} mm²"))))
    summ = "<table>" + "".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in netn.items() if k not in ("by_class", "bursts")) + "</table>"
    open(os.path.join(out, "map.html"), "w", encoding="utf-8").write(HTML.format(title=title, heads=heads, plain="map_mosaic.jpg", network="map_network.jpg", legend="legend.png",
                                                                                   coverage="coverage.png", dashboard="dashboard.png", summary=summ))
    json.dump(netn, open(os.path.join(out, "network.json"), "w"), indent=1, default=float)
    write_geometry(os.path.join(out, "geometry.json"), fields, poses, B, origin, shape, Re)
    return netn


def write_geometry(path, fields, poses, B, origin, shape, Re=M.RE_UM):
    """the network's geometry in the pixels of map_mosaic.jpg / map_network.jpg, for a viewer that selects vessels by
    clicking on them: each vessel's and stretch's centreline (every 2nd point, 0.1 px), the meeting points, each burst's
    bounding box"""
    Mg = B["Mg"]; line = lambda P: np.round(np.asarray(P, float)[::2], 1).tolist() if len(P) > 2 else np.round(np.asarray(P, float), 1).tolist()
    pieces = {p["id"]: p for p in Mg["pieces"]}
    g = dict(shape=[int(shape[0]), int(shape[1])], um_per_px=UM,
             vessels={str(v["id"]): line(v["P"]) for v in Mg["vessels"]},
             stretches={str(s["stretch"]): line(pieces[s["stretch"]]["P"]) for s in B["stretches"] if s["stretch"] in pieces},
             nodes=[dict(p=np.round(np.asarray(n["p"], float), 1).tolist(), kind=n["kind"]) for n in Mg["nodes"]],
             bursts={F["name"]: [int(v) for v in _field_box(F, poses[F["name"]], origin, shape, Re)] for F in fields})
    json.dump(g, open(path, "w"), separators=(",", ":"))

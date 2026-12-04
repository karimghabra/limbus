"""Thin vessels: what a fitted piece (or a whole fitted vessel) shows of its own diameter, and the network without
the vessels below a cutoff.

    measures(S)            per piece of the fitted network, on its stretch clear of the nodes: fitted diameter, peak
                           OD above the tissue, full width at half maximum, OD integrated across the vessel, line
                           strength in noise units, motion level
    pooled(R, M)           the same per rebuilt vessel (length-weighted over its pieces)
    prune(F, drop)         the fitted network without the pieces in `drop`: nodes left with two arms are dissolved
                           (their two pieces become one), pieces left hanging between nothing are removed

Ported from the junction/continuity stage prototype (thin.py: the 10 um cut, calibrated in thin_calib.json), unchanged apart
from package imports and the recorder hook of cut() (steps.py)."""
import numpy as np
from scipy import ndimage as ndi
from . import graphx as GX

UM = 3.26


def contrast(odl, P, rm):
    """What the cross-section shows along the path P (1 px steps) of a vessel of fitted radius rm: peak OD above the
    tissue level on both sides (the contrast), full width at half maximum (um), and the OD integrated across the vessel.
    The profile is the median over the path; the peak is looked for within 1.5 px of the path."""
    tang = np.gradient(P, axis=0); tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-9
    half = float(np.clip(3 * rm + 5, 8, 40)); pr, xs = GX.profile(odl, P, tang, half); pm = np.median(pr, 0); j0 = len(xs) // 2
    peak_i = j0 - 3 + int(np.argmax(pm[j0 - 3:j0 + 4])); peak = float(pm[peak_i])
    base = float(min(np.percentile(pm[:j0], 15), np.percentile(pm[j0:], 15))); amp = max(peak - base, 1e-4); hm = base + 0.5 * amp
    # the vessel's own profile: out from the peak to where it stops falling (a neighbour) or reaches the tissue level
    lft = peak_i
    while lft > 0 and pm[lft - 1] < pm[lft] + 1e-4 and pm[lft] > base + 0.05 * amp: lft -= 1
    rgt = peak_i
    while rgt < len(xs) - 1 and pm[rgt + 1] < pm[rgt] + 1e-4 and pm[rgt] > base + 0.05 * amp: rgt += 1
    area = float(np.clip(pm[lft:rgt + 1] - base, 0, None).sum() * 0.5)
    a = peak_i
    while a > lft and pm[a] > hm: a -= 1
    b = peak_i
    while b < rgt and pm[b] > hm: b += 1
    return amp, float((b - a) * 0.5 * UM), area


class Line:
    """Line contrast: how dark a line of the path's direction is against its own two sides, in OD. The second
    derivative of the mean OD across the path at scale s, times s squared, is 0.35 of the peak OD of a line of that
    width whatever the tissue level or its slope; the largest over the scales is taken. Unlike the peak above a tissue
    level it does not read the clutter of neighbouring vessels as contrast."""
    def __init__(self, od, valid, sigmas=(1.0, 1.5, 2.2, 3.2, 4.5)):
        import cv2
        from . import consol
        f = consol.fill_invalid(np.asarray(od, np.float32), np.asarray(valid, bool)); self.H = []
        for s in sigmas:
            k = int(4 * s + 0.5) * 2 + 1; g = cv2.GaussianBlur(f, (k, k), s, borderType=cv2.BORDER_REFLECT)
            gy, gx = np.gradient(g); gyy, gyx = np.gradient(gy); gxy, gxx = np.gradient(gx)
            self.H.append(((gxx * s * s).astype(np.float32), (gxy * s * s).astype(np.float32), (gyy * s * s).astype(np.float32)))

    def along(self, P, slack=1.5, step=0.5):
        """per point of the path: the largest response over the scales and within slack px sideways"""
        tang = np.gradient(P, axis=0); tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-9
        nx, ny = -tang[:, 1], tang[:, 0]; best = np.full(len(P), -np.inf)
        for gxx, gxy, gyy in self.H:
            for o in np.arange(-slack, slack + 1e-9, step):
                c = [P[:, 1] + o * ny, P[:, 0] + o * nx]
                r = -(nx * nx * ndi.map_coordinates(gxx, c, order=1, mode="nearest") + 2 * nx * ny * ndi.map_coordinates(gxy, c, order=1, mode="nearest") + ny * ny * ndi.map_coordinates(gyy, c, order=1, mode="nearest"))
                best = np.maximum(best, r)
        return best

    def of(self, P):
        return float(np.median(self.along(P)))


def clear_stretch(S, k):
    """the part of piece k between the anchors of its two ends (clear of the other vessels at its nodes)"""
    e = S["G"]["edges"][k]; n = len(e["path"]); lo = int(S["arms"][2 * k]["i0"]); hi = n - 1 - int(S["arms"][2 * k + 1]["i0"])
    if hi - lo < 6: mid = n // 2; lo, hi = max(0, mid - 3), min(n - 1, mid + 3)
    return lo, hi


def measures(S):
    G, ev = S["G"], S["ev"]; odl = ev["odl"]; zo = ev["zo"]; w = ev["w"]; vz = np.asarray(S["vz"], np.float32); out = []
    conf = S["F"].get("conf") or [{}] * len(G["edges"])
    if "line" not in S: S["line"] = Line(S["od"], S["valid"])
    for k, e in enumerate(G["edges"]):
        lo, hi = clear_stretch(S, k); P = e["path"][lo:hi + 1]; rm = float(np.median(e["r"][lo:hi + 1]))
        amp, fwhm, area = contrast(odl, P, rm)
        out.append(dict(k=k, L=float(len(e["path"]) - 1), Lc=float(hi - lo), d_fit=2 * UM * rm, peak=amp, fwhm=fwhm, area=area, line=S["line"].of(P),
                        z=float(np.median(GX.sample(zo, P))), w=float(np.median(GX.sample(w, P))), vz=float(np.median(GX.sample(vz, P))),
                        cyl=float(S["F"]["export"][k].get("c", np.nan)), ev=float(conf[k].get("evidence", np.nan)) if k < len(conf) else np.nan))
    return out


def vessel_of_piece(R, n):
    """base piece -> rebuilt vessel id (-1: the piece is not part of the rebuilt network)"""
    v = np.full(n, -1, int)
    for k, e in enumerate(R["export"]):
        for s in e.get("src", []): v[s] = R["vessel_of_edge"][k]
    return v


def pooled(R, M, keys=("d_fit", "peak", "fwhm", "area", "z", "w", "line")):
    """every piece's measures replaced by the length-weighted median over the pieces of its rebuilt vessel"""
    vp = vessel_of_piece(R, len(M)); out = [dict(m) for m in M]
    for v in np.unique(vp[vp >= 0]):
        idx = np.flatnonzero(vp == v); wts = np.array([max(M[i]["Lc"], 1.0) for i in idx])
        for key in keys:
            x = np.array([M[i][key] for i in idx]); o = np.argsort(x); c = np.cumsum(wts[o]); val = float(x[o][np.searchsorted(c, 0.5 * c[-1])])
            for i in idx: out[i][key] = val
    return out, vp


# ------------------------------------------------------------------ equivalent diameter and the cut
import os as _os, json as _json
_cf = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "thin_calib.json")
CAL = _json.load(open(_cf)) if _os.path.exists(_cf) else dict(k=9.389e-05, b=1.87, resolved_um=20.0)


def d_equiv(m, cal=None):
    """The diameter a piece shows (um). From 20 um up the fitted width is the vessel's and is taken. Below that the
    width in the image is the blur's, whatever the vessel, and the fitted diameter says nothing; what is left of the
    diameter is the line contrast, which grows as its square: the diameter of the twin vessels that typically show this
    contrast is reported (never more than 20 um)."""
    cal = cal or CAL
    if m["d_fit"] >= cal["resolved_um"]: return float(m["d_fit"])
    return float(min((max(m["line"], 1e-6) / cal["k"]) ** (1.0 / cal["b"]), cal["resolved_um"]))


def wmedian(x, w):
    o = np.argsort(x); c = np.cumsum(np.asarray(w, float)[o]); return float(np.asarray(x, float)[o][np.searchsorted(c, 0.5 * c[-1])])


def prune(F, drop, stub=15.0, smooth=True):
    """The fitted network without the pieces in `drop`. A node left with two arms is dissolved: its two pieces become
    one, lightly smoothed where they join (the medial axis leans towards a branch that is no longer there). A piece left
    with two free ends and shorter than `stub` px is removed. Returns the network in the same format; F2['from'][k]
    lists the pieces of F that piece k of F2 is made of."""
    from . import consol
    nodes = np.asarray(F["nodes"], float)[:, :2]; ex = F["export"]; E = []
    for k, e in enumerate(ex):
        if k in drop: continue
        xy = np.asarray(e["xy"], float)[:, :2]; r = np.atleast_1d(np.asarray(e["r"], float))
        if len(r) != len(xy): r = np.full(len(xy), float(np.median(r)))
        E.append(dict(u=int(e["u"]), v=int(e["vv"]), xy=np.vstack([nodes[e["u"]], xy, nodes[e["vv"]]]), r=np.r_[r[0], r, r[-1]], src=[k], joins=[]))
    while True:
        inc = {}
        for i, e in enumerate(E): inc.setdefault(e["u"], []).append((i, 0)); inc.setdefault(e["v"], []).append((i, 1))
        hit = None
        for n, lst in inc.items():
            if len(lst) == 2 and lst[0][0] != lst[1][0]: hit = lst; break
        if hit is None: break
        (i, ei), (j, ej) = hit; a, b = E[i], E[j]
        if ei == 0: a = dict(a, u=a["v"], v=a["u"], xy=a["xy"][::-1], r=a["r"][::-1], src=a["src"][::-1], joins=[len(a["xy"]) - 1 - x for x in a["joins"]][::-1])
        if ej == 1: b = dict(b, u=b["v"], v=b["u"], xy=b["xy"][::-1], r=b["r"][::-1], src=b["src"][::-1], joins=[len(b["xy"]) - 1 - x for x in b["joins"]][::-1])
        na = len(a["xy"])
        new = dict(u=a["u"], v=b["v"], xy=np.vstack([a["xy"], b["xy"][1:]]), r=np.r_[a["r"], b["r"][1:]], src=a["src"] + b["src"], joins=a["joins"] + [na - 1] + [x + na - 1 for x in b["joins"]])
        E = [e for t, e in enumerate(E) if t not in (i, j)] + [new]
    deg = {}
    for e in E: deg[e["u"]] = deg.get(e["u"], 0) + 1; deg[e["v"]] = deg.get(e["v"], 0) + 1
    E = [e for e in E if not (deg[e["u"]] == 1 and deg[e["v"]] == 1 and e["u"] != e["v"] and GX.length(e["xy"]) < stub)]
    used = sorted({n for e in E for n in (e["u"], e["v"])}); ix = {n: i for i, n in enumerate(used)}
    ex2, conf2, src = [], [], []; conf = F.get("conf")
    for e in E:
        xy, r = e["xy"], e["r"]
        if smooth and e["joins"] and len(xy) > 8:
            sm = consol.smooth_path(xy, 3.0); wt = np.zeros(len(xy)); idx = np.arange(len(xy))
            if len(sm) == len(xy):
                for j in e["joins"]: wt = np.maximum(wt, np.exp(-0.5 * ((idx - j) / max(6.0, 2.0 * r[min(j, len(r) - 1)])) ** 2))
                wt[0] = wt[-1] = 0.0; xy = (1 - wt[:, None]) * xy + wt[:, None] * sm
        inner, rin = (xy[1:-1], r[1:-1]) if len(xy) > 2 else ((0.5 * (xy[0] + xy[-1]))[None], np.array([r.mean()]))
        k0 = max(e["src"], key=lambda k: len(ex[k]["xy"])); o = ex[k0]
        ex2.append(dict(o, xy=inner.astype(np.float32), r=rin.astype(np.float32), u=ix[e["u"]], vv=ix[e["v"]], z=np.zeros(len(inner), np.float32), kappa=np.zeros(len(inner), np.float32)))
        if conf is not None and len(conf) == len(ex): conf2.append(dict(conf[k0], length=float(GX.length(xy))))
        src.append(list(e["src"]))
    out = dict(F, export=ex2, nodes=nodes[used] if used else np.zeros((0, 2)))
    if conf is not None and len(conf) == len(ex): out["conf"] = conf2
    out["from"] = src
    return out


def cut(F, od, vz, valid, cutoff_um, Hv=None, p=None, by="piece", passes=4, cal=None, rec=None, ev=None):
    """Junctions, crossings and vessels of the fitted network without its thin vessels. The stage is run; every piece
    of the fitted network gets an equivalent diameter (d_equiv, on its stretch clear of the nodes); pieces below the
    cutoff are taken out, nodes left with two arms are dissolved, and the stage is run again on what is left, so that
    a junction or T-contact that only a thin vessel made is gone. Repeated until nothing more falls below the cutoff.
    by='vessel' gives every piece the length-weighted median over the rebuilt vessel it belongs to instead, so that a
    vessel stays or goes as a whole (on the twins this did no better: thin_sweep.py).
    Returns R, S of the last run, and info: the network that was resolved (F), dropped paths, passes. R['vessel_d_um']
    is the equivalent diameter of every vessel of the result (length-weighted median over its pieces) and
    R['vessel_d_from'] says where it comes from: 'width' (fitted, 20 um and more) or 'contrast' (below; 20.0 there
    means as dark as a 20 um vessel or darker, with a width the blur hides).
    rec: None, or a callable rec(stage, **data) handed the continuity stage of the network as fitted (first pass:
    'continuity') and the network after the cut ('thin').
    ev: consol.evidence(od, vz, valid) when it is at hand already; it and the lifted evidence are made once for all
    the passes (they depend on the field only)."""
    from . import resolve as RS, consol
    dropped = []; n_pass = 0; F0 = F; lifted = None
    if ev is None: ev = consol.evidence(od, vz, valid)
    while True:
        R, S = RS.resolve(F, od, vz, valid, ev=ev, Hv=Hv, p=p, lifted=lifted); M = measures(S); lifted = S.get("lifted"); de = np.array([d_equiv(m, cal) for m in M]); Lc = np.array([max(m["Lc"], 1.0) for m in M])
        if rec is not None and n_pass == 0: rec("continuity", R=R, S=S, d_piece=de)
        vp = vessel_of_piece(R, len(M)); pooled_d = de.copy()
        for v in np.unique(vp[vp >= 0]):
            idx = np.flatnonzero(vp == v); pooled_d[idx] = wmedian(de[idx], Lc[idx])
        dv = pooled_d if by == "vessel" else de
        drop = set(np.flatnonzero((dv < cutoff_um) & ((vp >= 0) | (by == "piece"))).tolist()) if cutoff_um > 0 else set()
        if drop and by == "vessel":
            # a stretch two vessels share at an offset crossing belongs to neither: it goes when both are gone
            inc = {}
            for k, e in enumerate(S["G"]["edges"]): inc.setdefault(e["u"], set()).add(k); inc.setdefault(e["v"], set()).add(k)
            for k in np.flatnonzero(vp < 0):
                e = S["G"]["edges"][k]; others = (inc[e["u"]] | inc[e["v"]]) - {int(k)}
                if others and others <= drop: drop.add(int(k))
        S["d_piece"] = de; S["d_vessel"] = pooled_d
        res = np.array([float(m["d_fit"] >= (cal or CAL)["resolved_um"]) for m in M]); S["resolved_vessel"] = res.copy()
        for v in np.unique(vp[vp >= 0]):
            idx = np.flatnonzero(vp == v); S["resolved_vessel"][idx] = wmedian(res[idx], Lc[idx])
        if not drop or n_pass >= passes: break
        dropped += [dict(path=S["G"]["edges"][k]["path"], d=float(dv[k]), line=float(M[k]["line"])) for k in sorted(drop)]
        F = prune(F, drop); n_pass += 1
        if not F["export"]: R, S = dict(export=[], nodes=np.zeros((0, 2)), junctions=[], crossings=[], vessel_of_edge=[], jumps=[], log={}), S; break
    dvessel, dfrom = {}, {}
    for k, e in enumerate(R["export"]):
        for s_ in e.get("src", []): dvessel[R["vessel_of_edge"][k]] = float(S["d_vessel"][s_]); dfrom[R["vessel_of_edge"][k]] = "width" if S["resolved_vessel"][s_] >= 0.5 else "contrast"
    R["vessel_d_um"] = dvessel; R["vessel_d_from"] = dfrom; R["cutoff_um"] = float(cutoff_um)
    if rec is not None: rec("thin", R=R, dropped=dropped, passes=n_pass, cutoff_um=float(cutoff_um))
    return R, S, dict(F=F, dropped=dropped, passes=n_pass, n_dropped=len(dropped), dropped_px=float(sum(len(x["path"]) for x in dropped)))

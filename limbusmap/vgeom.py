"""Geometry of one vessel centreline: smoothing at a stated scale, curvature, and the tortuosity indices.

All inputs are pixel polylines (x, y); all outputs are in physical units through `um` (micrometres per pixel).

    smooth(P, sigma_um, um)      the path low-pass filtered along its arc length (Gaussian, sigma in um), ends held
    curvature(P)                 signed curvature (1/px) at every sample of a 1 px polyline
    tortuosity(P, um, sigma_um)  dict of length, chord and the indices below

Indices (Hart et al. 1999 Int J Med Inform 53:239; Bullitt et al. 2003 IEEE TMI 22:1163; Grisan et al. 2008 IEEE TMI 27:310):
    dm        distance metric, arc length / chord (>= 1, dimensionless)
    soam      sum of angles metric: total absolute turning angle / arc length (rad/mm). In a plane this is the mean
              absolute curvature; the torsion term of the 3-D definition is zero.
    k2        integrated squared curvature / arc length (1/mm2): Hart's tau_5 form, the mean squared curvature
    icm       inflection count metric: (number of inflections + 1) x dm
    n_infl    inflections: sign changes of the curvature between runs whose turning angle exceeds INFL_RAD each

Ported from the vessel statistics prototype (vgeom.py), unchanged."""
import numpy as np
from scipy.ndimage import gaussian_filter1d

INFL_RAD = 0.10          # a run of one curvature sign counts when it turns the vessel by at least this (5.7 degrees)


def resample(P, step=1.0):
    P = np.asarray(P, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    if s[-1] < step: return P[[0, -1]].copy()
    n = max(2, int(round(s[-1] / step)) + 1); t = np.linspace(0, s[-1], n)
    return np.column_stack([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])])


def smooth(P, sigma_um, um):
    """Gaussian low-pass along arc length. The path is extended at both ends by its point reflection, so the end
    points stay where they are and the ends do not curl inwards."""
    P = resample(P, 1.0); sg = sigma_um / um
    if sg <= 0 or len(P) < 5: return P
    k = min(len(P) - 1, int(np.ceil(4 * sg)))
    ext = np.vstack([2 * P[0] - P[k:0:-1], P, 2 * P[-1] - P[-2:-k - 2:-1]])
    out = np.column_stack([gaussian_filter1d(ext[:, i], sg, mode="nearest") for i in (0, 1)])[k:k + len(P)]
    return resample(out, 1.0)


def curvature(P):
    """signed curvature (1/px) of a polyline sampled at ~1 px"""
    P = np.asarray(P, float)
    if len(P) < 3: return np.zeros(len(P))
    d1 = np.gradient(P, axis=0); d2 = np.gradient(d1, axis=0)
    return (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.maximum((d1 ** 2).sum(1), 1e-12) ** 1.5


def inflections(kappa, ds):
    """number of sign changes between runs of one curvature sign that each turn by at least INFL_RAD"""
    sg = np.sign(kappa); sg[sg == 0] = 1; cut = np.flatnonzero(np.diff(sg) != 0) + 1
    runs = np.split(np.arange(len(kappa)), cut); signs = []
    for r in runs:
        if abs(kappa[r].sum() * ds) >= INFL_RAD: signs.append(sg[r[0]])
    return int(sum(1 for a, b in zip(signs[:-1], signs[1:]) if a != b))


def tortuosity(P, um, sigma_um, trim_um=0.0):
    """Indices of one centreline at smoothing scale sigma_um. trim_um is cut from both ends after smoothing (the
    medial axis bends into a junction over about one parent radius)."""
    S = smooth(P, sigma_um, um); t = int(round(trim_um / um))
    if t > 0 and len(S) > 2 * t + 8: S = S[t:-t]
    seg = np.linalg.norm(np.diff(S, axis=0), axis=1); L = float(seg.sum()); C = float(np.linalg.norm(S[-1] - S[0]))
    out = dict(length_mm=L * um * 1e-3, chord_mm=C * um * 1e-3, dm=np.nan, soam=np.nan, k2=np.nan, icm=np.nan, n_infl=np.nan, turn_rad=np.nan)
    if len(S) < 8 or L <= 0: return out
    k = curvature(S); ds = L / (len(S) - 1); kmm = k / um * 1e3                       # 1/mm
    turn = float(np.abs(k).sum() * ds); n = inflections(k, ds)
    out.update(dm=L / max(C, 1e-9), soam=turn / (L * um * 1e-3), k2=float((kmm ** 2).mean()), n_infl=n, icm=(n + 1) * L / max(C, 1e-9), turn_rad=turn)
    return out


def box_dimension(mask, sizes=(2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128), field=None, min_cover=0.5, min_largest=48, min_sizes=8):
    """Box-counting dimension of a binary raster: slope of log N(s) against log(1/s), N the number of boxes of side s
    px holding a set pixel. With `field`, only boxes that lie fully inside the field are counted, and the grid is
    slid over 4 offsets per size (mean count). A box size whose boxes cover less than `min_cover` of the field is
    left out, and every larger one with it: its count would fall for lack of field, not of vessels. A field that
    cannot hold boxes of `min_largest` px, or leaves fewer than `min_sizes` sizes, has no dimension (nan).
    Returns (D, standard error of the slope, sizes used, counts)."""
    mask = np.asarray(mask, bool); H, W = mask.shape; field = np.ones_like(mask) if field is None else np.asarray(field, bool)
    Ns, Ss = [], []; area = max(float(field.sum()), 1.0)
    for s in sizes:
        cnt = []; cov = []
        for oy, ox in ((0, 0), (s // 2, 0), (0, s // 2), (s // 2, s // 2)):
            h, w = (H - oy) // s, (W - ox) // s
            if h < 2 or w < 2: continue
            m = mask[oy:oy + h * s, ox:ox + w * s].reshape(h, s, w, s).any((1, 3)); f = field[oy:oy + h * s, ox:ox + w * s].reshape(h, s, w, s).all((1, 3))
            if f.sum() >= 4: cnt.append((m & f).sum()); cov.append(f.sum() * s * s / area)
        if not cnt or np.mean(cnt) <= 0 or np.mean(cov) < min_cover: break
        Ns.append(np.mean(cnt)); Ss.append(s)
    if len(Ss) < min_sizes or Ss[-1] < min_largest: return np.nan, np.nan, Ss, Ns
    x = np.log(1.0 / np.array(Ss, float)); y = np.log(np.array(Ns, float)); A = np.vstack([x, np.ones_like(x)]).T
    coef, res, *_ = np.linalg.lstsq(A, y, rcond=None); r = y - A @ coef
    se = float(np.sqrt((r ** 2).sum() / max(len(x) - 2, 1) / ((x - x.mean()) ** 2).sum()))
    return float(coef[0]), se, Ss, Ns

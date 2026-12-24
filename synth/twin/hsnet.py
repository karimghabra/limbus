"""Spline helpers of the V4.1 networks: every edge is one smooth C2 cubic B-spline g(s) = (x, y, z, r)(s) in arc
length (µm, a 10 µm knot spacing), from its source node to its target node in a layered conjunctiva (layer 0 the
capillary plexus, 1 the conjunctival stroma, 2 the episclera, -1 communicating vessels between them).
"""
from __future__ import annotations
import math
import numpy as np
from scipy.interpolate import make_lsq_spline

LAYER_NAMES = {0: "capillary plexus", 1: "conjunctival stroma", 2: "episclera", -1: "communicating"}
KNOT_UM = 10.0
SAMPLE_UM = 2.0


def layer_of_depth(z):
    z = np.asarray(z, float)
    return np.where(z < 105.0, 0, np.where(z < 245.0, 1, 2))


class Features:
    """A smooth zero-mean unit-SD random function of s (random Fourier features, Gaussian spectrum of length ell)."""

    def __init__(self, rng, ell, n=24):
        self.k = rng.normal(0.0, 1.0 / ell, n)
        self.phi = rng.uniform(0, 2 * np.pi, n)
        self.a = math.sqrt(2.0 / n)

    def __call__(self, s):
        s = np.asarray(s, float)
        return self.a * np.cos(np.multiply.outer(s, self.k) + self.phi).sum(-1)


def resample(points, step):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    if s[-1] < 1e-6:
        return points[[0, -1]], np.array([0.0, 0.0])
    n = max(int(np.ceil(s[-1] / step)), 1)
    q = np.linspace(0, s[-1], n + 1)
    return np.column_stack([np.interp(q, s, points[:, j]) for j in range(points.shape[1])]), q


def smooth_pinned(points, sigma_um, step=2.0):
    """Gaussian smoothing of a polyline with both end points held (odd reflection about each end)."""
    p, s = resample(points, step)
    n = len(p)
    w = sigma_um / step
    if n < 5 or w < 0.5:
        return p
    pad = min(int(3 * w) + 1, n - 1)
    w = min(w, pad / 3.0)                            # a short edge: the kernel never reaches beyond the reflection
    head = 2 * p[0] - p[1:pad + 1][::-1]
    tail = 2 * p[-1] - p[-pad - 1:-1][::-1]
    q = np.vstack([head, p, tail])
    x = np.arange(-pad, pad + 1)
    k = np.exp(-0.5 * (x / w) ** 2); k /= k.sum()
    out = np.column_stack([np.convolve(q[:, j], k, mode="same") for j in range(q.shape[1])])[pad:pad + n]
    out[0], out[-1] = p[0], p[-1]
    return out


# ------------------------------------------------------------------------------------------------ the layers


# ------------------------------------------------------------------------------------------------ the splines


def fit_bspline(q, s, r):
    """Least-squares cubic B-spline of (x, y, z, d) against s (d the lumen diameter), knots every KNOT_UM, ends held."""
    L = s[-1]
    if len(s) < 9:                                   # a very short edge: resample it finely (it is nearly straight)
        ss = np.linspace(0, L, 9)
        q = np.column_stack([np.interp(ss, s, q[:, j]) for j in range(3)]); r = np.interp(ss, s, r); s = ss
    n_int = max(int(L / KNOT_UM) - 1, 0)
    inner = np.linspace(0, L, n_int + 2)[1:-1]
    t = np.r_[[0.0] * 4, inner, [L] * 4]
    Y = np.column_stack([q, r])
    w = np.ones(len(s)); w[0] = w[-1] = 1e4
    if len(s) < len(t) - 4 + 1:
        t = np.r_[[0.0] * 4, [L] * 4]
    try:
        spl = make_lsq_spline(s, Y, t, k=3, w=w)
    except Exception:
        t = np.r_[[0.0] * 4, [L] * 4]
        spl = make_lsq_spline(s, Y, t, k=3, w=w)
    return spl


def geometry(spl, step=SAMPLE_UM):
    """Samples of a spline edge with its exact derivatives: position, tangent, curvature (3-D and projected),
    radius, and the arc length."""
    L = spl.t[-1]
    n = max(int(np.ceil(L / step)), 2)
    s = np.linspace(0, L, n + 1)
    G, G1, G2 = spl(s), spl(s, 1), spl(s, 2)
    p, p1, p2 = G[:, :3], G1[:, :3], G2[:, :3]
    sp = np.linalg.norm(p1, axis=1)
    k3 = np.linalg.norm(np.cross(p1, p2), axis=1) / np.maximum(sp, 1e-9) ** 3
    sp2 = np.hypot(p1[:, 0], p1[:, 1])
    k2 = (p1[:, 0] * p2[:, 1] - p1[:, 1] * p2[:, 0]) / np.maximum(sp2, 1e-9) ** 3
    return dict(s=s, xyz=p, tangent=p1 / sp[:, None], kappa3=k3, kappa2=k2, r=0.5 * G[:, 3])


# ------------------------------------------------------------------------------------------------ the network

                                                                                       # patch: more 15-50 µm vessels


ARTERIAL = ("arteriole", "episcleral artery", "communicating artery", "arteriovenous anastomosis")
VENOUS = ("venule", "episcleral vein", "communicating vein")



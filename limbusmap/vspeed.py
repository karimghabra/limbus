"""Red-cell speed along a centreline from its kymograph, without the sub-pixel locking of the pipeline's lag search.

The pipeline's lag search (fit.lag_search) shifts each kymograph row by v x lag with linear interpolation and divides by
the energy of the interpolated row. Interpolating averages the noise of two neighbouring samples, so the denominator is
smallest, and the score largest, at fractional shifts: over lags 1, 2, 3 the inflation peaks at v = n +- 0.2 px/frame,
and two thirds of the pipeline's speeds sit exactly there.

Here the space-time correlation is taken at whole-pixel shifts only, per frame pair, and the correlation function (which
is smooth: its width is that of a red-cell cluster) is interpolated instead of the signal:

    c_lag(D) = sum_t sum_i K[t, i] K[t + lag, i + D] / sqrt(sum sum K[t, i]^2 . sum sum K[t + lag, i + D]^2),  D integer
    S(v)     = mean over lags of the cubic spline of c_lag at D = v lag
    v        = arg max S, refined by a parabola through the three grid points around the maximum

Because the sums are kept per frame pair, any time window, a bootstrap over time blocks, and a speed time series come
from the same arrays. Frames the pipeline gated out are zero rows of the kymograph and drop out of every sum.

Ported from the vessel statistics prototype (vspeed.py); the bootstrap's resamples are evaluated together."""
import numpy as np
from scipy.interpolate import CubicSpline

LAGS = (1, 2, 3)
MIN_OVERLAP = 8


def kymograph(Hv, xy, half=1.0):
    """K (T, n): the video Hv (T, H, W) read along a curve (xy at about 1 px), averaged across +-half px, each row with
    its mean removed. Bilinear, coordinates clamped to the frame: the pipeline's own reading (fit.kymograph)."""
    xy = np.asarray(xy, float); t = np.gradient(xy, axis=0); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    nrm = np.stack([-t[:, 1], t[:, 0]], 1); T, H, W = Hv.shape; acc = 0.0
    for o in (-half, 0.0, half):
        q = xy + o * nrm; x = np.clip(q[:, 0], 0, W - 1); y = np.clip(q[:, 1], 0, H - 1)
        x0 = np.minimum(np.floor(x).astype(int), W - 2); y0 = np.minimum(np.floor(y).astype(int), H - 2); fx = x - x0; fy = y - y0
        acc = acc + (Hv[:, y0, x0] * ((1 - fx) * (1 - fy)) + Hv[:, y0, x0 + 1] * (fx * (1 - fy)) + Hv[:, y0 + 1, x0] * ((1 - fx) * fy) + Hv[:, y0 + 1, x0 + 1] * (fx * fy))
    K = acc / 3
    return (K - K.mean(1, keepdims=True)).astype(np.float32)


def products(K, vmax=10.0, lags=LAGS):
    """Per lag: dict(D (integer shifts), num, ea, eb each (T - lag, len(D)) float32, ok (len(D),) enough overlap)."""
    K = np.asarray(K, np.float32); T, n = K.shape; K2 = K ** 2; cs = np.concatenate([np.zeros((T, 1), np.float32), np.cumsum(K2, 1, dtype=np.float64).astype(np.float32)], 1)
    live = K2.sum(1) > 0; out = {}
    for lag in lags:
        if T <= lag + 1: continue
        Dm = int(np.ceil(vmax * lag)) + 2; D = np.arange(-Dm, Dm + 1); A = K[:-lag]; B = K[lag:]; pair = (live[:-lag] & live[lag:]).astype(np.float32)[:, None]
        num = np.zeros((T - lag, len(D)), np.float32); ea = np.zeros_like(num); eb = np.zeros_like(num); ok = np.zeros(len(D), bool)
        for j, d in enumerate(D):
            lo, hi = max(0, -d), min(n, n - d)
            if hi - lo < MIN_OVERLAP: continue
            ok[j] = True
            num[:, j] = np.einsum("ti,ti->t", A[:, lo:hi], B[:, lo + d:hi + d])
            ea[:, j] = cs[:-lag, hi] - cs[:-lag, lo]; eb[:, j] = cs[lag:, hi + d] - cs[lag:, lo + d]
        out[lag] = dict(D=D, num=num * pair, ea=ea * pair, eb=eb * pair, ok=ok, pair=pair[:, 0] > 0)
    return out


def _curve(sums, vs):
    """S(v) on the grid vs from per-lag (num, ea, eb) sums over a set of frame pairs"""
    acc = np.zeros(len(vs)); cnt = np.zeros(len(vs))
    for lag, (D, num, ea, eb, ok) in sums.items():
        if ok.sum() < 4: continue
        c = np.where(ok, num / np.sqrt(np.maximum(ea * eb, 1e-30)), 0.0); Dk = D[ok]
        f = CubicSpline(Dk, c[ok]); q = vs * lag; good = (q >= Dk[0]) & (q <= Dk[-1])
        acc[good] += f(q[good]); cnt[good] += 1
    return np.where(cnt > 0, acc / np.maximum(cnt, 1), -1.0), cnt


def estimate(sums, vmax=10.0, step=0.05, around=None):
    """(v px/frame signed, peak score, direction confidence, S curve). `around` = (lo, hi) limits the search."""
    vs = np.arange(-vmax, vmax + 1e-9, step); S, cnt = _curve(sums, vs); m = cnt > 0
    if around is not None: m &= (vs >= around[0]) & (vs <= around[1])
    if not m.any(): return np.nan, 0.0, 0.0, S
    Sm = np.where(m, S, -np.inf); k = int(np.argmax(Sm)); v = vs[k]
    if 0 < k < len(vs) - 1 and m[k - 1] and m[k + 1]:
        a, b, c = S[k - 1], S[k], S[k + 1]; den = a - 2 * b + c
        if den < 0: v = vs[k] + 0.5 * (a - c) / den * step
    opp = S[(np.sign(vs) != np.sign(v)) & (np.abs(vs) > 0.3) & (cnt > 0)]
    return float(v), float(S[k]), float(S[k] - (opp.max() if len(opp) else 0.0)), S


def total(prod, sel=None):
    """sums over frame pairs (all, or the boolean / index selection `sel` of frame index t)"""
    out = {}
    for lag, p in prod.items():
        if sel is None: s = slice(None)
        else:
            s = np.asarray(sel); s = s[:len(p["num"])] if s.dtype == bool else s[s < len(p["num"])]
        out[lag] = (p["D"], p["num"][s].sum(0, dtype=np.float64), p["ea"][s].sum(0, dtype=np.float64), p["eb"][s].sum(0, dtype=np.float64), p["ok"])
    return out


def speed(K, vmax=10.0):
    prod = products(K, vmax); v, sc, conf, S = estimate(total(prod), vmax)
    return v, sc, conf, prod


def blocks(prod, block):
    """per lag, the sums of each time block of `block` frames: (D, num (nb, nD), ea, eb, ok)"""
    out = {}
    for lag, p in prod.items():
        n = len(p["num"]); nb = max(1, n // block); idx = np.minimum(np.arange(n) // block, nb - 1)
        f = lambda x: np.stack([x[idx == b].sum(0, dtype=np.float64) for b in range(nb)])
        out[lag] = (p["D"], f(p["num"]), f(p["ea"]), f(p["eb"]), p["ok"])
    return out


def _curves(sums_list, vs):
    """_curve for many sets of sums over the same lags and shifts at once (one spline through all of them per lag: the
    same numbers as one spline each)"""
    acc = np.zeros((len(sums_list), len(vs))); cnt = np.zeros(len(vs))
    for lag, (D, _, _, _, ok) in sums_list[0].items():
        if ok.sum() < 4: continue
        C = np.stack([np.where(ok, s[lag][1] / np.sqrt(np.maximum(s[lag][2] * s[lag][3], 1e-30)), 0.0) for s in sums_list]); Dk = D[ok]
        f = CubicSpline(Dk, C[:, ok].T); q = vs * lag; good = (q >= Dk[0]) & (q <= Dk[-1])
        acc[:, good] += f(q[good]).T; cnt[good] += 1
    return np.where(cnt > 0, acc / np.maximum(cnt, 1), -1.0), cnt


def _peak(S, cnt, vs, step, around=None):
    """estimate's speed from an S curve: (v, k) or (nan, -1)"""
    m = cnt > 0
    if around is not None: m &= (vs >= around[0]) & (vs <= around[1])
    if not m.any(): return np.nan
    Sm = np.where(m, S, -np.inf); k = int(np.argmax(Sm)); v = vs[k]
    if 0 < k < len(vs) - 1 and m[k - 1] and m[k + 1]:
        a, b, c = S[k - 1], S[k], S[k + 1]; den = a - 2 * b + c
        if den < 0: v = vs[k] + 0.5 * (a - c) / den * step
    return float(v)


def bootstrap(prod, block, vmax=10.0, n_boot=200, seed=0, around=None):
    """Speed over resampled time blocks: (standard error, 2.5 %, 97.5 %, number of blocks). The resamples' S curves
    are made together (_curves); each resample's speed is estimate's."""
    Bk = blocks(prod, block); nb = min(len(x[1]) for x in Bk.values()) if Bk else 0
    if nb < 4: return np.nan, np.nan, np.nan, nb
    rng = np.random.default_rng(seed); step = 0.05; vs = np.arange(-vmax, vmax + 1e-9, step); sums = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, nb, nb), minlength=nb).astype(float)
        sums.append({lag: (D, w @ num[:nb], w @ ea[:nb], w @ eb[:nb], ok) for lag, (D, num, ea, eb, ok) in Bk.items()})
    S, cnt = _curves(sums, vs)
    vv = np.array([_peak(Si, cnt, vs, step, around) for Si in S]); vv = vv[np.isfinite(vv)]
    if len(vv) < 10: return np.nan, np.nan, np.nan, nb
    return float(vv.std(ddof=1)), float(np.percentile(vv, 2.5)), float(np.percentile(vv, 97.5)), nb


def per_block(prod, block, vmax=10.0, around=None):
    """speed and score of each consecutive time block: (v (nb,), score (nb,), share of live frame pairs (nb,))"""
    Bk = blocks(prod, block); nb = min(len(x[1]) for x in Bk.values()) if Bk else 0; v = np.full(nb, np.nan); sc = np.zeros(nb); live = np.zeros(nb)
    p1 = prod[min(prod)]["pair"] if prod else np.zeros(0, bool)
    for b in range(nb):
        sums = {lag: (D, num[b], ea[b], eb[b], ok) for lag, (D, num, ea, eb, ok) in Bk.items()}
        if all(s[2].max() <= 0 for s in sums.values()): continue
        v[b], sc[b], _, _ = estimate(sums, vmax, around=around); live[b] = p1[b * block:(b + 1) * block].mean() if b < nb - 1 else p1[b * block:].mean()
    return v, sc, live


def series(prod, win, step, vmax=10.0, around=None):
    """Sliding-window speed: (centre frame (m,), v (m,), score (m,), live share (m,))."""
    n = min(len(p["num"]) for p in prod.values()); starts = np.arange(0, max(n - win, 0) + 1, step); cs = {}
    for lag, p in prod.items():
        cs[lag] = tuple(np.concatenate([np.zeros((1, x.shape[1])), np.cumsum(x[:n], 0, dtype=np.float64)]) for x in (p["num"], p["ea"], p["eb"]))
    p1 = prod[min(prod)]["pair"][:n]; cl = np.r_[0, np.cumsum(p1)]
    tc = np.zeros(len(starts)); v = np.full(len(starts), np.nan); sc = np.zeros(len(starts)); live = np.zeros(len(starts))
    for i, s in enumerate(starts):
        e = min(s + win, n); tc[i] = 0.5 * (s + e); live[i] = (cl[e] - cl[s]) / max(e - s, 1)
        if live[i] < 0.5: continue
        sums = {lag: (prod[lag]["D"], c[0][e] - c[0][s], c[1][e] - c[1][s], c[2][e] - c[2][s], prod[lag]["ok"]) for lag, c in cs.items()}
        v[i], sc[i], _, _ = estimate(sums, vmax, around=around)
    return tc, v, sc, live

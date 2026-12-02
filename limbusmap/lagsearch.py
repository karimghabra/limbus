"""Kymograph and lag search of the previous vessel pipeline (its fit.py, round 17), which the continuity stage reads
flow direction with (evid.Motion). Only these two functions are kept; the reported speeds come from vspeed.py."""
import numpy as np


def kymograph(Hv, xy, half=1.0):
    """K (T, n): the video read along a curve (xy at ~1 px), averaged across +-half px. Bilinear, coordinates clamped
    to the frame (as map_coordinates order 1, mode nearest); every frame read in one indexing step (round 17)."""
    xy = np.asarray(xy, float)
    t = np.gradient(xy, axis=0); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    nrm = np.stack([-t[:, 1], t[:, 0]], 1)
    T, H, W = Hv.shape; acc = 0.0
    for o in (-half, 0.0, half):
        q = xy + o * nrm
        x = np.clip(q[:, 0], 0, W - 1); y = np.clip(q[:, 1], 0, H - 1)
        x0 = np.minimum(np.floor(x).astype(int), W - 2); y0 = np.minimum(np.floor(y).astype(int), H - 2)
        fx = x - x0; fy = y - y0
        acc = acc + (Hv[:, y0, x0] * ((1 - fx) * (1 - fy)) + Hv[:, y0, x0 + 1] * (fx * (1 - fy))
                     + Hv[:, y0 + 1, x0] * ((1 - fx) * fy) + Hv[:, y0 + 1, x0 + 1] * (fx * fy))
    K = acc / 3
    return K - K.mean(1, keepdims=True)


def lag_search(K, vmax=16.0, step=0.1, lags=(1, 2, 3), min_overlap=8):
    """Normalised cross-correlation of each row with the rows 1..3 frames later shifted by v x lag, averaged over
    frames and lags (robust to the pulse, which changes v over the burst). Returns v, peak score, peak/median.
    Round 17: the sums over frames are taken once per lag as n x n products (C = A'B, G = B'B); every speed's
    interpolated correlation is then read from them. Same numbers as lag_search_ref, without the loops."""
    K = np.asarray(K, np.float64); T, n = K.shape
    vs = np.arange(-vmax, vmax + 1e-9, step); s = np.arange(n)
    num = np.zeros(len(vs)); den = np.zeros(len(vs))
    if n >= 2:
        for lag in lags:
            if T <= lag: continue
            A = K[:-lag]; B = K[lag:]
            C = A.T @ B; G = B.T @ B; a = (A ** 2).sum(0)
            q = s[None, :] + vs[:, None] * lag
            ok = (q >= 0) & (q <= n - 1)
            j = np.clip(np.floor(q).astype(int), 0, n - 2); f = np.clip(q - j, 0.0, 1.0)
            ii = np.broadcast_to(s, q.shape)
            nm = (((1 - f) * C[ii, j] + f * C[ii, j + 1]) * ok).sum(1)
            sb = (((1 - f) ** 2 * G[j, j] + 2 * f * (1 - f) * G[j, j + 1] + f ** 2 * G[j + 1, j + 1]) * ok).sum(1)
            sa = (a[None, :] * ok).sum(1); good = ok.sum(1) >= min_overlap
            num += np.where(good, nm, 0.0); den += np.where(good, np.sqrt(np.clip(sa * sb, 0, None)), 0.0)
    scores = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
    k = int(np.argmax(scores))
    others = scores[np.abs(vs - vs[k]) > 1.5]
    return float(vs[k]), float(scores[k]), float(scores[k] - np.median(others)), scores



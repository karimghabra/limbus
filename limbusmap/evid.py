"""Evidence for continuity that does not come from the footprint.

    Lifted      the mean OD (or any map) read in the lifted space (x, y, direction, scale): the ridge strength a line
                of a given direction and width would show at a point, in noise units. A thin vessel crossing a wide one
                keeps its own ridge in its own direction channel; a branch that ends on the wall does not.
    flank       how sharp an arm's edges are (the depth cue: deeper vessels are blurred)
    bridge      a smooth curve from one arm's anchor to another's (cubic Hermite), its turning and its length
    Motion      red-cell motion along a path: the kymograph's lag correlation, and the correlation ACROSS a gap (the
                same cells arrive on the other side later)

Ported from the junction/continuity stage prototype (evid.py); the lag search it reads flow with is in lagsearch.py."""
import numpy as np, cv2
from scipy import ndimage as ndi


class Lifted:
    def __init__(self, img, valid, sigmas=(1.0, 1.5, 2.2, 3.2, 4.5)):
        from . import consol
        self.sig = np.array(sigmas, float); self.H = []
        f = consol.fill_invalid(np.asarray(img, np.float32), valid)
        for s in sigmas:
            k = int(4 * s + 0.5) * 2 + 1
            g = cv2.GaussianBlur(f, (k, k), s, borderType=cv2.BORDER_REFLECT)
            gy, gx = np.gradient(g); gyy, gyx = np.gradient(gy); gxy, gxx = np.gradient(gx)
            # noise unit of a directional second derivative at this scale: robust spread of the Laplacian's two parts
            v = np.r_[gxx[valid], gyy[valid]]; mad = 1.4826 * np.median(np.abs(v - np.median(v))) + 1e-12
            self.H.append((gxx.astype(np.float32), gxy.astype(np.float32), gyy.astype(np.float32), float(mad)))

    def scale_for(self, r):
        """the filter scale that suits a vessel of radius r px"""
        return int(np.argmin(np.abs(self.sig - np.clip(0.75 * r + 0.4, self.sig[0], self.sig[-1]))))

    def ridge(self, pts, tang, r):
        """Ridge strength (noise units, positive for a dark-on-light line in an OD map) at pts for a line running along
        tang, at the scale of radius r."""
        k = self.scale_for(r); gxx, gxy, gyy, mad = self.H[k]
        pts = np.atleast_2d(pts); tang = np.atleast_2d(tang)
        nx, ny = -tang[:, 1], tang[:, 0]
        c = [pts[:, 1], pts[:, 0]]
        a = ndi.map_coordinates(gxx, c, order=1, mode="nearest"); b = ndi.map_coordinates(gxy, c, order=1, mode="nearest"); d = ndi.map_coordinates(gyy, c, order=1, mode="nearest")
        return -(nx * nx * a + 2 * nx * ny * b + ny * ny * d) / mad

    def ridge_best(self, pts, tang, r, slack=2.0, step=0.5):
        """The same, taking at every point the best response within +-slack px sideways (a bridge is a guess of where
        the hidden vessel runs)."""
        pts = np.atleast_2d(pts); tang = np.atleast_2d(tang); nrm = np.column_stack([-tang[:, 1], tang[:, 0]])
        best = np.full(len(pts), -np.inf)
        for o in np.arange(-slack, slack + 1e-9, step):
            best = np.maximum(best, self.ridge(pts + o * nrm, tang, r))
        return best


def flank(odl, P, r, step=0.25):
    """Edge sharpness of the vessel under the path P (median cross-section): the distance over which each flank rises
    from 25 % to 75 % of the peak above its own side's base, the smaller of the two flanks (the other may lean on a
    neighbour). Returns (flank px, peak, full width at half maximum)."""
    tang = np.gradient(P, axis=0); tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-9
    half = float(np.clip(3 * r + 6, 9, 45)); xs = np.arange(-half, half + 1e-9, step)
    nrm = np.column_stack([-tang[:, 1], tang[:, 0]])
    X = P[:, None, 0] + xs[None] * nrm[:, None, 0]; Y = P[:, None, 1] + xs[None] * nrm[:, None, 1]
    pm = np.median(ndi.map_coordinates(odl, [Y, X], order=1, mode="nearest"), 0)
    pm = ndi.gaussian_filter1d(pm, 0.5 / step)
    j0 = len(xs) // 2; w = max(1, int(round(min(1.5, r) / step))); jp = j0 - w + int(np.argmax(pm[j0 - w:j0 + w + 1])); peak = float(pm[jp])
    out = []; fw = 0.0
    for side in (-1, 1):
        seg = pm[jp::side]                                   # from the peak outwards
        # the base on this side: the first minimum after the half-way fall, or the end
        k = 1
        while k < len(seg) - 1 and not (seg[k] <= seg[k + 1] and seg[k] < 0.6 * peak): k += 1
        base = float(seg[k]); amp = peak - base
        if amp <= 1e-4: continue
        lv = lambda q: next((i for i in range(k + 1) if seg[i] <= base + q * amp), k)
        out.append((lv(0.25) - lv(0.75)) * step); fw += lv(0.5) * step
    if not out: return np.nan, peak, np.nan
    return float(min(out)), peak, float(fw)


def bridge(p0, t0, p1, t1, n=None):
    """Cubic Hermite curve leaving p0 along t0 and arriving at p1 along t1 (unit vectors, both in the direction of
    travel). Returns points at about 1 px, and the largest turning (deg) of the travel direction against the chord."""
    p0 = np.asarray(p0, float); p1 = np.asarray(p1, float); g = float(np.linalg.norm(p1 - p0))
    if n is None: n = max(3, int(round(g)) + 1)
    s = np.linspace(0, 1, n)[:, None]; m0 = np.asarray(t0, float) * g; m1 = np.asarray(t1, float) * g
    h00 = 2 * s ** 3 - 3 * s ** 2 + 1; h10 = s ** 3 - 2 * s ** 2 + s; h01 = -2 * s ** 3 + 3 * s ** 2; h11 = s ** 3 - s ** 2
    return h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1


def link_geometry(a, b):
    """Geometry of taking arm a and arm b as one vessel: travel in along a (towards its node), across the gap, out
    along b. gap: distance between the two anchors; turn: angle between the two travel directions; off_a / off_b: how
    far the chord leaves each arm's own line (deg); lateral: sideways offset of b's anchor from a's line (px)."""
    ta = -a["t"]; tb = b["t"]; c = b["p0"] - a["p0"]; g = float(np.linalg.norm(c)); cu = c / (g + 1e-9)
    ang = lambda u, v: float(np.degrees(np.arccos(np.clip(u @ v, -1, 1))))
    lat = float(abs(c[0] * ta[1] - c[1] * ta[0])); lat_b = float(abs(c[0] * tb[1] - c[1] * tb[0]))
    return dict(gap=g, turn=ang(ta, tb), off_a=ang(ta, cu) if g > 1e-6 else 0.0, off_b=ang(tb, cu) if g > 1e-6 else 0.0, lateral=max(lat, lat_b), ahead=float(c @ ta))


class Motion:
    """Red-cell motion along paths, from the 9-frame running-mean residual video Hv (T, H, W)."""
    def __init__(self, Hv, fix=None):
        self.Hv = Hv

    def kymo(self, P, half=1.0):
        from . import lagsearch as fitmod
        return fitmod.kymograph(self.Hv, P, half)

    def speed(self, P, vmax=12.0, half=1.0):
        """(signed speed along P px/frame, peak score, direction confidence) by the previous pipeline's lag search."""
        from . import lagsearch as fitmod
        if len(P) < 12: return np.nan, 0.0, 0.0
        K = self.kymo(P, half); vb, sc, _, scores = fitmod.lag_search(K, vmax=vmax)
        vs = np.arange(-vmax, vmax + 1e-9, 0.1); opp = scores[(np.sign(vs) != np.sign(vb)) & (np.abs(vs) > 0.3)]
        return float(vb), float(sc), float(sc - (opp.max() if len(opp) else 0.0))

    def across(self, Pa, Pb, gap, vmax=12.0, lags=(1, 2, 3, 4, 5, 6)):
        """Do the cells seen along Pa (ending at the gap) arrive along Pb (starting after the gap)? Pa and Pb are both
        in the direction of travel a -> b, `gap` px apart along the vessel. For every speed v and lag, the kymograph
        rows of a are correlated with the rows of b `lag` frames later at the positions the cells would have reached
        (s + v lag, across the gap). Returns (best |correlation| over v, v at the best, the best of the correlations
        WITHIN each piece at that speed) so that the cross-gap value can be read against what the pieces themselves show."""
        Ka = self.kymo(Pa); Kb = self.kymo(Pb); na, nb = Ka.shape[1], Kb.shape[1]
        if na < 6 or nb < 6: return 0.0, np.nan, 0.0
        Ka = Ka / (Ka.std() + 1e-9); Kb = Kb / (Kb.std() + 1e-9)
        # positions along the joint path: a occupies [0, na), b occupies [na + gap, na + gap + nb)
        sa = np.arange(na, dtype=float); sb = na + gap + np.arange(nb, dtype=float)
        vs = np.arange(-vmax, vmax + 1e-9, 0.25); vs = vs[np.abs(vs) >= 0.5]
        T = Ka.shape[0]; best = (0.0, np.nan)
        for v in vs:
            num = 0.0; den = 0.0
            for lag in lags:
                if T <= lag + 2: continue
                # cells at position s in a at time t are at s + v lag at time t + lag (v > 0: a -> b); v < 0: b -> a
                q = sa + v * lag if v > 0 else sb + v * lag
                src, dst, sd = (Ka, Kb, sb) if v > 0 else (Kb, Ka, sa)
                ok = (q >= sd[0]) & (q <= sd[-1])
                if ok.sum() < 3: continue
                A = src[:-lag][:, ok]; B = np.stack([np.interp(q[ok], sd, dst[t]) for t in range(lag, T)])
                num += float((A * B).sum()); den += float(np.sqrt((A ** 2).sum() * (B ** 2).sum()))
            if den > 0 and abs(num / den) > abs(best[0]): best = (num / den, float(v))
        return float(best[0]), best[1], 0.0

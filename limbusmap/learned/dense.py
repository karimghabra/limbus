"""The dense learned maps of a field (inference only): a small U-Net reads the two maps the fit reads (mean optical
density, residual-variance z) and gives three maps: the probability that a vessel centreline that counts (10 um or
more) runs through a pixel, a junction heat map and a crossing heat map.

    predict(model, od, vz, valid)    (3, H, W) float32 in [0, 1], averaged over the four mirrors; the field is read in
                                     overlapping tiles, so the memory needed does not grow with the field
    peaks(h, thr)                    local maxima of a heat map
    junction_lists(h, junctions, centrelines)
                                     the heat map beside a network's own junctions: which it confirms, which peaks it
                                     adds on the network (a second, provisional list)

Ported from the neural-refinement prototype (dense.py: UNet, inputs, predict, peaks; fuse.py: lists) and the
label-free retraining prototype (lfdense.py: predict_x, the tiled reading), unchanged apart from package imports and
the device (no half precision on the processor)."""
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as Fn

R_NODE = 10.0           # px: a heat peak this close to a junction of the network is that junction
TC, TA = 0.4, 0.6       # junction heat that confirms a junction of the network; a peak this high with none near is added
ON_NET = 4.0            # px: an added peak lies this close to a centreline of the network


def conv(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True), nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    """out = 1: centreline probability; out = 3: centreline, junction heat, crossing heat"""

    def __init__(self, w=32, out=1):
        super().__init__(); self.nout = out
        self.e1 = conv(3, w); self.e2 = conv(w, 2 * w); self.e3 = conv(2 * w, 4 * w); self.e4 = conv(4 * w, 8 * w)
        self.d3 = conv(12 * w, 4 * w); self.d2 = conv(6 * w, 2 * w); self.d1 = conv(3 * w, w); self.out = nn.Conv2d(w, out, 1)

    def forward(self, x):
        a = self.e1(x); b = self.e2(Fn.max_pool2d(a, 2)); c = self.e3(Fn.max_pool2d(b, 2)); d = self.e4(Fn.max_pool2d(c, 2))
        up = lambda t, ref: Fn.interpolate(t, size=ref.shape[-2:], mode="bilinear", align_corners=False)
        c = self.d3(torch.cat([up(d, c), c], 1)); b = self.d2(torch.cat([up(c, b), b], 1)); a = self.d1(torch.cat([up(b, a), a], 1))
        return self.out(a)


def load_model(path, device="cpu"):
    from .runtime import load
    ck = load(path, device); m = UNet(ck.get("w", 32), ck.get("out", 1)).to(device); m.load_state_dict(ck["model"]); m.eval()
    return m, ck


def od_scale(od, valid):
    """the field's own darkness: the 99th percentile of its mean optical density (recordings are darker per um of
    vessel than the twins, and their widest vessels darker still; the networks read the density relative to this)"""
    return max(float(np.percentile(od[valid], 99)) if valid.any() else 0.3, 0.12)


def inputs(od, vz, valid):
    """(3, H, W) float32: mean optical density over the field's darkness, residual-variance z over its 99th
    percentile, the fitted field"""
    valid = np.asarray(valid, bool); od = np.asarray(od, np.float32); vz = np.asarray(vz, np.float32)
    p99 = float(np.percentile(vz[valid], 99)) if valid.any() else 10.0
    return np.stack([np.clip(od / od_scale(od, valid), -0.5, 2.5), np.clip(vz / max(p99, 6.0), -0.5, 2.0), valid.astype(np.float32)]).astype(np.float32)


@torch.no_grad()
def predict(model, od, vz, valid, device="cpu", tile=768, lap=64):
    """(C, H, W) probabilities, averaged over the four mirrors. The tiles start on the network's coarsest grid and
    overlap by more than the network sees around a pixel (58 px), so the result is that of the whole field."""
    model.eval(); valid = np.asarray(valid, bool); x = inputs(od, vz, valid); H, W = x.shape[1:]
    xp = np.pad(x, ((0, 0), (0, (-H) % 8), (0, (-W) % 8))); Hp, Wp = xp.shape[1:]; q = np.zeros((model.nout, Hp, Wp), np.float32)
    for y0 in range(0, Hp, tile):
        for x0 in range(0, Wp, tile):
            y1, x1 = min(y0 + tile, Hp), min(x0 + tile, Wp); ya, xa, yb, xb = max(y0 - lap, 0), max(x0 - lap, 0), min(y1 + lap, Hp), min(x1 + lap, Wp)
            t = torch.from_numpy(np.ascontiguousarray(xp[:, ya:yb, xa:xb]))[None].to(device); acc = 0
            for fy, fx in ((False, False), (True, False), (False, True), (True, True)):
                dims = [d for d, fl in ((2, fy), (3, fx)) if fl]; tt = torch.flip(t, dims) if dims else t
                with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                    o = torch.sigmoid(model(tt).float())
                acc = acc + (torch.flip(o, dims) if dims else o)
            q[:, y0:y1, x0:x1] = (acc / 4)[0, :, y0 - ya:y1 - ya, x0 - xa:x1 - xa].cpu().numpy()
    return np.where(valid[None], q[:, :H, :W], 0).astype(np.float32)


def peaks(h, thr, r=5):
    """local maxima of a heat map above thr, at least r px apart: (n, 2) x, y and their heights"""
    mx = cv2.dilate(h, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))); ys, xs = np.nonzero((h >= mx - 1e-7) & (h >= thr))
    o = np.argsort(-h[ys, xs]); P = np.column_stack([xs[o], ys[o]]).astype(float); v = h[ys, xs][o]; keep = []
    for i, p in enumerate(P):
        if all(np.linalg.norm(p - P[k]) > r for k in keep): keep.append(i)
    return P[keep].reshape(-1, 2), v[keep]


def heat_at(h, P, r=6):
    """the largest heat within r px of each point"""
    P = np.asarray(P, float).reshape(-1, 2)
    if not len(P): return np.zeros(0)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)); hm = cv2.dilate(h, k); H, W = h.shape
    x = np.clip(np.round(P[:, 0]).astype(int), 0, W - 1); y = np.clip(np.round(P[:, 1]).astype(int), 0, H - 1); return hm[y, x]


def junction_lists(h, junctions, centrelines, tc=TC, ta=TA):
    """h: junction heat (H, W); junctions: the network's junctions (n, 2); centrelines: points of its centrelines
    (m, 2). Returns heat at every junction of the network (6 px), which of them it confirms (heat >= tc), and the
    peaks >= ta with no junction of the network within R_NODE px that lie within ON_NET px of a centreline (added)."""
    from scipy.spatial import cKDTree
    fj = np.asarray(junctions, float).reshape(-1, 2); hv = heat_at(h, fj)
    add, hadd = peaks(h, ta)
    if len(add) and len(fj):
        k = cKDTree(fj).query(add)[0] > R_NODE; add, hadd = add[k], hadd[k]
    net = np.asarray(centrelines, float).reshape(-1, 2)
    if len(add):
        k = (cKDTree(net).query(add)[0] <= ON_NET) if len(net) else np.zeros(len(add), bool); add, hadd = add[k], hadd[k]
    return dict(heat=hv, confirmed=hv >= tc, added=add, added_heat=hadd)

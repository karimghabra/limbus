"""The learned vessel tracker's network and the patches it reads (inference only).

Input: two patches centred on the tracker and turned so that its heading points along +u (to the right): a fine one
(48 x 48 at one pixel per sample) and a coarse one (48 x 48 at three pixels per sample), each with three channels:
mean optical density over the field's 99th percentile, residual-variance z over its 99th percentile, and the fitted
field (1 inside). Output, in the heading's frame:

    ring    NB logits: a connected vessel leaves the circle of radius 8 px around the tracker through this direction
    ringd   NB values: log lumen diameter (um) of the vessel leaving there
    misc    on a vessel (logit), log lumen diameter here, offset of the centreline (u, v; px / 4), a junction of this
            vessel inside the circle (logit) and its position (u, v; px / 8), another vessel crossing inside it (logit)

Ported from the vessel tracker prototype (vtmodel.py), unchanged apart from the checkpoint loader (runtime.load).
"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

NB = 64
SIZE = 48
COARSE = 3
L_RING = 8.0
CH = 3
Z_HALF = 0.7          # patches zoomed out beyond this are read from the half-resolution image
MISC = ("onv", "ld0", "offu", "offv", "jn", "ju", "jv", "xc")


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.SiLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.SiLU(inplace=True))


class Enc(nn.Module):
    def __init__(self, cin, w=(32, 64, 96, 128), out=48):
        super().__init__()
        self.b1 = block(cin, w[0]); self.b2 = block(w[0], w[1]); self.b3 = block(w[1], w[2]); self.b4 = block(w[2], w[3])
        self.red = nn.Sequential(nn.Conv2d(w[3], out, 1, bias=False), nn.BatchNorm2d(out), nn.SiLU(inplace=True))

    def forward(self, x):
        x = self.b1(x); x = self.b2(F.max_pool2d(x, 2)); x = self.b3(F.max_pool2d(x, 2)); x = self.b4(F.max_pool2d(x, 2))
        return self.red(x).flatten(1)                      # 6 x 6 x out, the layout kept


class Net(nn.Module):
    def __init__(self, ch=CH, hidden=512):
        super().__init__()
        self.fine = Enc(ch); self.coarse = Enc(ch)
        self.trunk = nn.Sequential(nn.Linear(2 * 36 * 48, hidden), nn.SiLU(inplace=True), nn.Dropout(0.1), nn.Linear(hidden, hidden), nn.SiLU(inplace=True))
        self.ring = nn.Linear(hidden, NB); self.ringd = nn.Linear(hidden, NB); self.misc = nn.Linear(hidden, len(MISC))

    def forward(self, fine, coarse):
        h = self.trunk(torch.cat([self.fine(fine), self.coarse(coarse)], 1))
        return self.ring(h), self.ringd(h), self.misc(h)


# ------------------------------------------------------------------ fields and patches
def normalise(od, vz, valid):
    """the three channels of a field, as float32 arrays"""
    valid = np.asarray(valid, bool); od = np.asarray(od, np.float32); vz = np.asarray(vz, np.float32)
    s_od = float(np.percentile(od[valid], 99)) if valid.any() else 1.0; s_vz = float(np.percentile(vz[valid], 99)) if valid.any() else 1.0
    a = np.where(valid, od / max(s_od, 1e-3), 0.0); b = np.where(valid, np.clip(vz, -5, None) / max(s_vz, 1e-3), 0.0)
    return np.stack([a, b, valid.astype(np.float32)]).astype(np.float32)


class Canvas:
    """Fields laid side by side on one image (and its 3 x 3 average), so that patches of many fields are read in one call."""
    def __init__(self, fields, device, pad=80):
        self.device = device; hs = [f.shape[1] for f in fields]; ws = [f.shape[2] for f in fields]
        ncol = int(np.ceil(np.sqrt(len(fields)))); cw = max(ws) + pad; ch = max(hs) + pad; nrow = int(np.ceil(len(fields) / ncol))
        H = nrow * ch + pad; W = ncol * cw + pad; H += (-H) % COARSE; W += (-W) % COARSE
        img = np.zeros((CH, H, W), np.float32); self.origin = np.zeros((len(fields), 2), np.float32)
        for i, f in enumerate(fields):
            oy = pad + (i // ncol) * ch; ox = pad + (i % ncol) * cw; img[:, oy:oy + f.shape[1], ox:ox + f.shape[2]] = f; self.origin[i] = (ox, oy)
        self.img = torch.from_numpy(img).to(device)[None]; self.imgc = F.avg_pool2d(self.img, COARSE)
        self.img2 = F.avg_pool2d(self.img, 2); self.imgc2 = F.avg_pool2d(self.img, 2 * COARSE)      # for patches zoomed out by more than 1 / Z_HALF
        self.H, self.W = H, W; self.origin_t = torch.from_numpy(self.origin).to(device)
        lin = (torch.arange(SIZE, device=device, dtype=torch.float32) - (SIZE - 1) / 2)
        self.V, self.U = torch.meshgrid(lin, lin, indexing="ij")

    def patches(self, fi, x, y, h, zoom=None, mirror=None):
        """fi (B,) field index, x, y field px, h heading (radians), zoom (B,) or None, mirror (B,) of +-1 or None.
        Returns fine, coarse: (B, CH, SIZE, SIZE)."""
        B = len(x); o = self.origin_t[fi]; X0 = (x + o[:, 0])[:, None, None]; Y0 = (y + o[:, 1])[:, None, None]
        c = torch.cos(h)[:, None, None]; s = torch.sin(h)[:, None, None]
        z = torch.ones(B, 1, 1, device=self.device) if zoom is None else zoom[:, None, None]
        m = torch.ones(B, 1, 1, device=self.device) if mirror is None else mirror[:, None, None]
        out = []; low = (z < Z_HALF).reshape(B, 1, 1, 1) if zoom is not None else None; any_low = bool(low.any()) if low is not None else False; all_low = bool(low.all()) if low is not None else False
        def sample(img, X, Y, pool):
            X = (X - (pool - 1) / 2) / pool; Y = (Y - (pool - 1) / 2) / pool; Hh, Ww = img.shape[-2:]
            g = torch.stack([2 * X / (Ww - 1) - 1, 2 * Y / (Hh - 1) - 1], -1).reshape(1, B * SIZE, SIZE, 2)
            return F.grid_sample(img, g, mode="bilinear", padding_mode="zeros", align_corners=True).reshape(CH, B, SIZE, SIZE).permute(1, 0, 2, 3)
        for sp, img, pool, img_lo in ((1.0, self.img, 1, self.img2), (float(COARSE), self.imgc, COARSE, self.imgc2)):
            U = self.U[None] * sp / z; V = self.V[None] * sp * m / z
            X = X0 + U * c - V * s; Y = Y0 + U * s + V * c
            if all_low: pch = sample(img_lo, X, Y, 2 * pool)
            else:
                pch = sample(img, X, Y, pool)
                if any_low: pch = torch.where(low, sample(img_lo, X, Y, 2 * pool), pch)
            out.append(pch)
        return out[0], out[1]


def load_model(path, device="cpu"):
    from .runtime import load
    ck = load(path, device); net = Net().to(device); net.load_state_dict(ck["model"]); net.eval()
    return net, ck


def peaks(prob, thr=0.3, min_sep=4):
    """Peaks of one ring of probabilities (NB,), circular: list of (angle in radians within (-pi, pi], probability, bin),
    strongest first. The angle is refined by a parabola through the peak and its neighbours."""
    n = len(prob); out = []
    for b in np.flatnonzero((prob >= thr) & (prob >= np.roll(prob, 1)) & (prob > np.roll(prob, -1))):
        l, c, r = prob[(b - 1) % n], prob[b], prob[(b + 1) % n]; den = l - 2 * c + r
        off = 0.5 * (l - r) / den if abs(den) > 1e-9 else 0.0
        a = (b + float(np.clip(off, -0.5, 0.5))) * 2 * np.pi / n
        out.append(((a + np.pi) % (2 * np.pi) - np.pi, float(c), int(b)))
    out.sort(key=lambda t: -t[1]); keep = []
    for a, p, b in out:
        if all(min(abs(b - k[2]), n - abs(b - k[2])) >= min_sep for k in keep): keep.append((a, p, b))
    return keep

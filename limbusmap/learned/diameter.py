"""The learned diameter of a network's pieces (inference only).

A query is a 128 x 128 px patch around a point of a piece, with seven channels:
    0 mean optical density (x4)            1 residual-variance z over the field's 99th percentile
    2 fitted field (1 where the field has data)
    3 every centreline of the network      4 the radius painted along every centreline (px / 8)
    5 the queried stretch of the piece (1 on it, 0.5 elsewhere along the piece)
    6 a second path (zero here: the network was also trained on pairs of paths, which are not asked)
and, beside the patch, the 25 numbers the analytic stage measures there (radius, width, contrast, motion level, line
contrast, equivalent diameter of the piece; the pair numbers are zero for a stretch). The network answers, among
other things, the log lumen diameter and the log red-cell-column diameter (um) of the vessel under the stretch.

    vessel_diameters(model, S, M, vessel_of_edge)    per vessel: the learned lumen and red-cell-column diameters (um)

Ported from the neural-refinement prototype (nrmodel.py: QueryNet, field_stack, make_patch, predict; nrsamples.py:
arm_feat, edge_queries and the stretch queries of extract), unchanged apart from package imports, the device, and only
the stretch queries being asked."""
import math, numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as Fn

PATCH = 128
NCH = 7
NFEAT = 25
EDGE_STEP = 24            # px between queries along a piece
EDGE_HALF = 12            # the stretch of a query: +- this many px along the piece
TTA = [(k * math.pi / 2, fl) for fl in (False, True) for k in range(4)]


# ------------------------------------------------------------------ network
class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False); self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False); self.b2 = nn.BatchNorm2d(cout)
        self.sk = None if (stride == 1 and cin == cout) else nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = Fn.relu(self.b1(self.c1(x)), inplace=True); y = self.b2(self.c2(y))
        return Fn.relu(y + (x if self.sk is None else self.sk(x)), inplace=True)


class QueryNet(nn.Module):
    def __init__(self, width=32, drop=0.2, use_img=True, use_feat=True):
        super().__init__()
        w = width; self.use_img, self.use_feat = use_img, use_feat
        self.ff = nn.Sequential(nn.Linear(NFEAT, 64), nn.ReLU(inplace=True), nn.Linear(64, 64), nn.ReLU(inplace=True))
        self.stem = nn.Sequential(nn.Conv2d(NCH, w, 3, 1, 1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True))
        self.body = nn.Sequential(Block(w, w, 1), Block(w, 2 * w, 2), Block(2 * w, 2 * w, 1), Block(2 * w, 4 * w, 2), Block(4 * w, 4 * w, 1),
                                  Block(4 * w, 6 * w, 2), Block(6 * w, 6 * w, 1), Block(6 * w, 8 * w, 2), Block(8 * w, 8 * w, 1))
        self.fc = nn.Sequential(nn.Linear(16 * w + 64, 256), nn.ReLU(inplace=True), nn.Dropout(drop))
        self.rel = nn.Linear(256, 3); self.trunk = nn.Linear(256, 1); self.sa = nn.Linear(256, 3); self.sb = nn.Linear(256, 3); self.d = nn.Linear(256, 4)

    def forward(self, x, ft):
        h = self.body(self.stem(x)); h = torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1); g = self.ff(ft.float())
        if not self.use_img: h = h * 0
        if not self.use_feat: g = g * 0
        h = self.fc(torch.cat([h, g.to(h.dtype)], 1))
        return dict(rel=self.rel(h), trunk=self.trunk(h).squeeze(1), sa=self.sa(h), sb=self.sb(h), d=self.d(h))


def load_model(path, device="cpu"):
    from .runtime import load
    ck = load(path, device); m = QueryNet(**ck.get("arch", {})).to(device); m.load_state_dict(ck["model"]); m.eval()
    return m, ck


# ------------------------------------------------------------------ patches
def field_stack(od, vz, valid, G):
    """The five field-wide channels of a field, as two contiguous arrays (H, W, 3) and (H, W, 2) float32 (the image
    channels and the network's), so that a patch is read without copying the field. G: the network's graph
    (graphx.graph_of)."""
    valid = np.asarray(valid, bool); od = np.asarray(od, np.float32); vz = np.asarray(vz, np.float32)
    p99 = float(np.percentile(vz[valid], 99)) if valid.any() else 10.0
    vzn = np.clip(vz / max(p99, 6.0), -0.5, 2.0)
    H, W = od.shape; line = np.zeros((H, W), np.float32); rad = np.zeros((H, W), np.float32)
    for e in G["edges"]:
        P = np.round(np.asarray(e["path"], float) * 16).astype(np.int32)
        cv2.polylines(line, [P.reshape(-1, 1, 2)], False, 1.0, 1, cv2.LINE_AA, 4)
        r = np.asarray(e["r"], float)
        for a in range(0, len(P) - 1, 8):
            b = min(a + 9, len(P)); cv2.polylines(rad, [P[a:b].reshape(-1, 1, 2)], False, float(np.clip(np.median(r[a:b]) / 8.0, 0.05, 4.0)), 1, cv2.LINE_8, 4)
    return (np.ascontiguousarray(np.dstack([np.clip(od * 4.0, -1.0, 4.0), vzn, valid.astype(np.float32)]), np.float32),
            np.ascontiguousarray(np.dstack([line, rad]), np.float32))


def affine(c, theta, flip):
    """2 x 3 matrix taking field (x, y) to patch (x, y): rotation theta and optional mirror about the place c, which
    lands at the patch centre"""
    ct, st = math.cos(theta), math.sin(theta); R = np.array([[ct, -st], [st, ct]])
    if flip: R = R @ np.array([[-1.0, 0.0], [0.0, 1.0]])
    t = np.array([PATCH / 2, PATCH / 2]) - R @ np.asarray(c, float)
    return np.hstack([R, t[:, None]]).astype(np.float64)


def draw_path(img, P, M, lo, hi=None):
    """path P (n, 2) in field px drawn into the patch: 0.5 everywhere, 1.0 on [lo:hi]"""
    Q = np.asarray(P, float) @ M[:, :2].T + M[:, 2]
    q = np.round(Q * 16).astype(np.int32).reshape(-1, 1, 2)
    if len(q) >= 2: cv2.polylines(img, [q], False, 0.5, 1, cv2.LINE_AA, 4)
    s = q[lo:(hi + 1 if hi is not None else None)]
    if len(s) >= 2: cv2.polylines(img, [s], False, 1.0, 1, cv2.LINE_AA, 4)
    elif len(s) == 1: cv2.circle(img, (int(s[0, 0, 0]), int(s[0, 0, 1])), 16, 1.0, -1, cv2.LINE_AA, 4)


def make_patch(stack, s, theta=0.0, flip=False):
    """(7, 128, 128) float32 for the query s on its field's stack"""
    M = affine(s["c"], theta, flip)
    a = cv2.warpAffine(stack[0], M, (PATCH, PATCH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    b = cv2.warpAffine(stack[1], M, (PATCH, PATCH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    qa = np.zeros((PATCH, PATCH), np.float32); qb = np.zeros((PATCH, PATCH), np.float32)
    draw_path(qa, s["a"][0], M, *s["a"][1:])
    return np.concatenate([a.transpose(2, 0, 1), b.transpose(2, 0, 1), qa[None], qb[None]], 0)


# ------------------------------------------------------------------ queries
def _lg(v, lo):
    v = float(v) if np.isfinite(v) else lo
    return float(np.log(max(v, lo)))


def arm_feat(rm, fwhm, peak, flank, vz, m):
    """seven numbers the analytic stage measures on a path: radius, width, contrast, edge sharpness, motion level, and
    the line contrast and equivalent diameter of the piece it belongs to"""
    from .. import thin as TH
    return [_lg(rm, 0.5), _lg(fwhm, 0.5), 0.5 * (_lg(peak, 1e-3) + 4.0), _lg(flank, 0.25), float(np.clip(np.nan_to_num(vz), -5, 40)) / 10.0,
            0.5 * (_lg(m["line"], 1e-4) + 5.0), _lg(TH.d_equiv(m) / 10.0, 0.1)]


def edge_queries(S):
    """points along every piece, clear of its nodes where the piece is long enough: (edge id, index, lo, hi)"""
    out = []
    for k, e in enumerate(S["G"]["edges"]):
        n = len(e["path"]); lo = int(S["arms"][2 * k]["i0"]); hi = n - 1 - int(S["arms"][2 * k + 1]["i0"])
        if hi - lo < 2 * EDGE_HALF: mid = n // 2; idx = [mid]
        else:
            m = max(1, int(round((hi - lo - 2 * EDGE_HALF) / EDGE_STEP)) + 1); idx = np.round(np.linspace(lo + EDGE_HALF, hi - EDGE_HALF, m)).astype(int).tolist()
        for j in idx: out.append((k, int(j), max(0, j - EDGE_HALF), min(n - 1, j + EDGE_HALF)))
    return out


def queries(S, M):
    """the stretch queries of a prepared network S (resolve.prepare) with its measures M (thin.measures)"""
    out = []
    for k, j, lo, hi in edge_queries(S):
        e = S["G"]["edges"][k]; P = np.asarray(e["path"], np.float32); m = M[k]; rm = float(np.median(e["r"][lo:hi + 1]))
        x = np.array([0.0] + [0.0] * 10 + arm_feat(rm, m["fwhm"], m["peak"], 1.0, m["vz"], m) + [0.0] * 7, np.float32)
        out.append(dict(c=P[j].copy(), a=(P, lo, hi), edge=int(k), x=x))
    return out


@torch.no_grad()
def predict(model, samples, stack, device="cpu", batch=128, tta=8):
    """log lumen and log red-cell-column diameter (n, 2) of every query, averaged over rotations and mirrors"""
    model.eval(); n = len(samples); acc = np.zeros((n, 2)); views = TTA[:max(1, min(tta, len(TTA)))]
    for i0 in range(0, n, batch):
        idx = range(i0, min(n, i0 + batch)); ft = torch.from_numpy(np.stack([samples[i]["x"] for i in idx])).to(device)
        for theta, flip in views:
            x = np.stack([make_patch(stack, samples[i], theta, flip) for i in idx])
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                o = model(torch.from_numpy(x).to(device), ft)
            acc[i0:i0 + len(idx)] += o["d"].float().cpu().numpy()[:, :2]
    return acc / len(views)


def vessel_diameters(model, S, M, vessel_of_edge, device="cpu", tta=8):
    """dict(lumen, column): vessel id -> learned diameter (um): the median over the queries of each piece, then the
    median over the pieces of the vessel weighted by their clear length; and per piece the same (piece_lumen)"""
    from .. import thin as TH
    smp = queries(S, M)
    if not smp: return dict(lumen={}, column={}, piece_lumen={}, queries=0)
    stack = field_stack(S["od"], S["vz"], S["valid"], S["G"]); D = predict(model, smp, stack, device, tta=tta)
    per = {}
    for s, d in zip(smp, D): per.setdefault(s["edge"], []).append(d)
    pl = {k: float(np.exp(np.median(np.asarray(v)[:, 0]))) for k, v in per.items()}; pc = {k: float(np.exp(np.median(np.asarray(v)[:, 1]))) for k, v in per.items()}
    lum, col = {}, {}; by = {}
    for k, v in enumerate(vessel_of_edge):
        if k in pl: by.setdefault(v, []).append(k)
    for v, ks in by.items():
        w = [max(M[k]["Lc"], 1.0) for k in ks]
        lum[v] = TH.wmedian([pl[k] for k in ks], w); col[v] = TH.wmedian([pc[k] for k in ks], w)
    return dict(lumen=lum, column=col, piece_lumen=pl, queries=len(smp), views=min(tta, len(TTA)), step=EDGE_STEP)

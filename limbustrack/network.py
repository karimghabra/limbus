"""The two networks, and how they are asked.

StepNet is asked at one place with a heading. It reads two square patches of the memory, turned so that the heading
points right: 48 x 48 samples one pixel apart, and 48 x 48 samples three pixels apart. Its answer (`Answers`) says in
which directions a vessel leaves a circle of 8 px around the place, how wide it is, where its centre is, and whether
it is already drawn.

SeedNet reads the whole canvas once and marks where vessel centrelines are likely; it only proposes places to start.

`View` holds one memory and the map of what is drawn so far on the device and cuts the patches from them.
"""
import math

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .tracing import median

BINS = 64                     # directions around the circle
SIZE = 48                     # samples along a side of a patch
COARSE = 3                    # pixels between samples of the wide patch
HALF = 0.7                    # patches zoomed out beyond this are read from the half-size picture
KEEP = 6                      # newest frames read one by one
CHANNELS = 5 + 3 * KEEP       # darkness, motion, seen, drawn centrelines, drawn ribbons; then K frames three ways
FRAME_CHANNELS = list(range(5, CHANNELS))
HEADS = ("on", "width", "off_u", "off_v", "junction", "junction_u", "junction_v", "crossing", "drawn", "along", "speed")
LEVELS = (1, 2, 3, 6)


def _conv2(i, o):
    layer = lambda a: [nn.Conv2d(a, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.SiLU(inplace=True)]
    return nn.Sequential(*layer(i), *layer(o))


class Encoder(nn.Module):
    """a patch to 6 x 6 places of 48 numbers; where things are in the patch is kept"""

    def __init__(self, channels, widths=(32, 64, 96, 128), out=48):
        super().__init__()
        w = widths
        self.b1, self.b2, self.b3, self.b4 = _conv2(channels, w[0]), _conv2(w[0], w[1]), _conv2(w[1], w[2]), _conv2(w[2], w[3])
        self.red = nn.Sequential(nn.Conv2d(w[3], out, 1, bias=False), nn.BatchNorm2d(out), nn.SiLU(inplace=True))

    def forward(self, x):
        x = self.b1(x)
        for block in (self.b2, self.b3, self.b4):
            x = block(F.max_pool2d(x, 2))
        return self.red(x).flatten(1)


class StepNet(nn.Module):
    """(fine patch, wide patch) -> logits that a vessel leaves in each direction, log diameter (um) there, logits that
    this vessel is drawn already, and the eleven outputs of HEADS"""

    def __init__(self, channels=CHANNELS, hidden=512):
        super().__init__()
        self.fine, self.coarse = Encoder(channels), Encoder(channels)
        self.trunk = nn.Sequential(nn.Linear(2 * 36 * 48, hidden), nn.SiLU(inplace=True), nn.Dropout(0.1),
                                   nn.Linear(hidden, hidden), nn.SiLU(inplace=True))
        self.ring, self.ringd, self.ringt = (nn.Linear(hidden, BINS) for _ in range(3))
        self.misc = nn.Linear(hidden, len(HEADS))

    def forward(self, fine, wide):
        h = self.trunk(torch.cat([self.fine(fine), self.coarse(wide)], 1))
        return self.ring(h), self.ringd(h), self.ringt(h), self.misc(h)


class SeedNet(nn.Module):
    """(darkness, motion, seen) at any size -> centreline logit, cos and sin of twice the direction, log diameter (um)"""

    def __init__(self, channels=3, w=(24, 48, 96, 128)):
        super().__init__()
        self.e1, self.e2, self.e3, self.e4 = _conv2(channels, w[0]), _conv2(w[0], w[1]), _conv2(w[1], w[2]), _conv2(w[2], w[3])
        self.d3, self.d2, self.d1 = _conv2(w[3] + w[2], w[2]), _conv2(w[2] + w[1], w[1]), _conv2(w[1] + w[0], w[0])
        self.out = nn.Conv2d(w[0], 4, 1)

    def forward(self, x):
        H, W = x.shape[-2:]
        x = F.pad(x, (0, (-W) % 8, 0, (-H) % 8))
        a = self.e1(x)
        b = self.e2(F.max_pool2d(a, 2))
        c = self.e3(F.max_pool2d(b, 2))
        d = self.e4(F.max_pool2d(c, 2))
        up = lambda t, ref: F.interpolate(t, size=ref.shape[-2:], mode="bilinear", align_corners=False)
        c = self.d3(torch.cat([up(d, c), c], 1))
        b = self.d2(torch.cat([up(c, b), b], 1))
        a = self.d1(torch.cat([up(b, a), a], 1))
        return self.out(a)[..., :H, :W]


# -------------------------------------------------------------------- seeds
TILE_AREA, TILE, TILE_MARGIN = 2.4e6, 768, 64       # a larger canvas is read in tiles, with the network's reach around them


@torch.no_grad()
def vessel_heat(net, darkness, motion, seen):
    """how likely a centreline runs through each pixel (0..1), its direction (radians, modulo pi) and diameter (um)"""
    top = lambda a, low=None: torch.quantile(a[seen][::7].float() if low is None else a[seen][::7].float().clamp(min=low), 0.99).clamp(min=1e-3)
    if seen.any():
        dark_scale, motion_scale = top(darkness), top(motion, -5)
    else:
        dark_scale = motion_scale = darkness.new_tensor(1.0)
    inside = seen.float()
    x = torch.stack([darkness.float() / dark_scale * inside, motion.float().clamp(min=-5) / motion_scale * inside, inside])[None]
    H, W = x.shape[-2:]
    with torch.autocast("cuda", dtype=torch.float16, enabled=x.is_cuda):
        o = None
        if H * W <= TILE_AREA:
            try:
                o = net(x).float()[0]
            except torch.cuda.OutOfMemoryError:              # not enough room on the card in one piece
                torch.cuda.empty_cache()
        if o is None:
            o = torch.empty((4, H, W), dtype=torch.float32, device=x.device)
            for y0 in range(0, H, TILE):
                for x0 in range(0, W, TILE):
                    ya, xa = max(y0 - TILE_MARGIN, 0), max(x0 - TILE_MARGIN, 0)
                    y1, x1 = min(y0 + TILE, H), min(x0 + TILE, W)
                    t = net(x[..., ya:min(y1 + TILE_MARGIN, H), xa:min(x1 + TILE_MARGIN, W)]).float()[0]
                    o[:, y0:y1, x0:x1] = t[:, y0 - ya:y1 - ya, x0 - xa:x1 - xa]
    heat = torch.sigmoid(o[0]).cpu().numpy() * seen.cpu().numpy()
    return heat, (0.5 * torch.atan2(o[2], o[1])).cpu().numpy(), torch.exp(o[3]).cpu().numpy()


def find_seeds(net, darkness, motion, seen, heat_min=0.5, every=10, drawn=None):
    """the strongest place of every square of `every` px, where the heat reaches heat_min and nothing is drawn:
    [dict(at, heading, diameter, heat)], widest vessel first"""
    heat, angle, diameter = vessel_heat(net, darkness, motion, seen)
    H, W = heat.shape
    if drawn is not None:
        heat = np.where(drawn, 0.0, heat)
    h, w = H // every, W // every
    squares = heat[:h * every, :w * every].reshape(h, every, w, every).transpose(0, 2, 1, 3).reshape(h, w, -1)
    best, top = squares.argmax(2), squares.max(2)
    out = []
    for i, j in zip(*np.nonzero(top >= heat_min)):
        y, x = i * every + best[i, j] // every, j * every + best[i, j] % every
        out.append(dict(at=np.array([float(x), float(y)]), heading=float(angle[y, x]), diameter=float(diameter[y, x]), heat=float(top[i, j])))
    out.sort(key=lambda s: -s["diameter"])
    return out


# -------------------------------------------------------------------- reading the circle of directions
def exits(prob, low, apart=4):
    """the peaks of a circle of probabilities: (angle within (-pi, pi], probability, bin), strongest first, peaks closer
    than `apart` bins to a stronger one left out"""
    n = len(prob)
    before = np.concatenate((prob[-1:], prob[:-1]))
    after = np.concatenate((prob[1:], prob[:1]))
    found = []
    for b in np.flatnonzero((prob >= low) & (prob >= before) & (prob > after)).tolist():
        l, c, r = float(before[b]), float(prob[b]), float(after[b])
        bend = l - 2 * c + r
        off = 0.5 * (l - r) / bend if abs(bend) > 1e-9 else 0.0
        a = (b + min(max(off, -0.5), 0.5)) * 2 * math.pi / n
        found.append(((a + math.pi) % (2 * math.pi) - math.pi, c, b))
    found.sort(key=lambda t: -t[1])
    keep = []
    for a, p, b in found:
        if all(min(abs(b - k[2]), n - abs(b - k[2])) >= apart for k in keep):
            keep.append((a, p, b))
    return keep


class Answer:
    """what the network said about one place; lengths in canvas px, diameters in um at the network's own scale"""
    __slots__ = ("prob", "diameters", "drawn_exits", "on", "diameter", "offset", "junction", "junction_at", "crossing",
                 "drawn", "along", "speed", "zoom", "_exits")

    def exits(self, low):
        if self._exits is None:
            self._exits = exits(self.prob, low)
        return self._exits


# -------------------------------------------------------------------- the memory and the drawn map on the device
def _pyramid(T):
    """T (1, C, H, W) -> {level: T averaged over level x level}; the size is cut to a multiple of 6 first"""
    H, W = T.shape[-2:]
    T = T[..., :H - H % 6, :W - W % 6]
    out = {1: T}
    for l in LEVELS[1:]:
        a = F.avg_pool2d(T.float(), l)
        out[l] = a.round().to(torch.uint8) if T.dtype == torch.uint8 else a.to(T.dtype)
    return out


class _Graphs:
    """The network's forward pass replayed from CUDA graphs recorded at fixed batch sizes (a batch is filled up to the
    next size): one launch per call in place of a hundred. An answer is valid until the next call of the same size."""

    def __init__(self, net, sizes):
        self.net, self.sizes, self.g, self.pool = net, sizes, {}, None

    def _record(self, n):
        blank = lambda: torch.zeros(n, CHANNELS, SIZE, SIZE, device="cuda")
        fine, wide = blank(), blank()
        here, side = torch.cuda.current_stream(), torch.cuda.Stream()
        side.wait_stream(here)
        half = lambda: torch.autocast("cuda", dtype=torch.float16)
        with torch.cuda.stream(side), torch.no_grad(), half():
            for _ in range(3):
                self.net(fine, wide)
        here.wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        if self.pool is None:
            self.pool = torch.cuda.graph_pool_handle()
        with torch.cuda.graph(graph, pool=self.pool), torch.no_grad(), half():
            out = self.net(fine, wide)
        self.g[n] = (graph, fine, wide, out)

    def __call__(self, fine, wide):
        n = fine.shape[0]
        size = next((s for s in self.sizes if s >= n), None)
        if size is None:
            with torch.autocast("cuda", dtype=torch.float16):
                return self.net(fine, wide)
        if size not in self.g:
            self._record(size)
        graph, f, w, out = self.g[size]
        f[:n].copy_(fine)
        w[:n].copy_(wide)
        if n < size:
            f[n:].zero_()
            w[n:].zero_()
        graph.replay()
        return tuple(o[:n] for o in out)


class View:
    """One memory and the map of what is drawn, as the network reads them."""

    def __init__(self, net, device="cpu", batch_rows=256, graphs=True):
        self.net, self.device = net, str(device)
        self.cuda = self.device.startswith("cuda")
        side = torch.arange(SIZE, device=device, dtype=torch.float32) - (SIZE - 1) / 2
        self.V, self.U = torch.meshgrid(side, side, indexing="ij")
        self.drawn = None                     # (2, H, W) uint8 on the host: centrelines, ribbons
        self._changed = None                  # the box drawn on since the last upload; "all": everything
        self.asked = self.calls = 0
        self._ring, self._ring_at = [[None, None] for _ in range(24)], 0
        sizes = tuple(b for b in (8, 16, 32, 48, 64, 96, 128, 192, 256) if b <= max(batch_rows, 128))
        self._run = _Graphs(net, sizes) if self.cuda and graphs else self._plain

    def _plain(self, fine, wide):
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.cuda):
            return self.net(fine, wide)

    def warm_up(self, channels, height, width):
        """ask once at every batch size on an empty memory, so that the first real questions do not wait for the device to
        prepare itself"""
        blank = torch.zeros(channels, height, width, device=self.device)
        self.set_memory(blank, torch.ones(height, width, dtype=torch.bool, device=self.device))
        for n in self._run.sizes if isinstance(self._run, _Graphs) else (8,):
            at = np.full(n, 0.5 * min(self.H, self.W))
            self.collect(self.ask(at, at, np.zeros(n), np.ones(n)))
        self.drawn, self._changed, self.asked, self.calls = None, None, 0, 0

    # ---------------------------------------------------------------- what it holds
    def set_memory(self, planes, seen):
        """planes (3 + 2 K, Hc, Wc) and seen (Hc, Wc) as Memory.planes returns them"""
        known = seen.cpu().numpy()
        H, W = known.shape
        self.H, self.W = H - H % 6, W - W % 6
        self.seen = known[:self.H, :self.W]
        self.darkness = planes[0]
        self.scale = [planes.new_tensor(1.0), planes.new_tensor(1.0)]
        if seen.any():
            self.scale = [torch.quantile(planes[0][seen][::7], 0.99).clamp(min=1e-3),
                          torch.quantile(planes[1][seen][::7].clamp(min=-5), 0.99).clamp(min=1e-3)]
        self.have = (planes[3:3 + KEEP].abs().reshape(KEEP, -1).amax(1) > 0).float()
        self.planes = {l: p.float() for l, p in _pyramid(planes[None].to(torch.float16)).items()}
        self.mask = {l: m.float() / 255.0 for l, m in _pyramid((seen.to(torch.uint8) * 255)[None, None]).items()}
        if self.drawn is None:
            self.drawn = np.zeros((2, self.H, self.W), np.uint8)
            self._changed = "all"

    def inside(self, p, margin=1):
        x, y = int(round(p[0])), int(round(p[1]))
        return margin <= x < self.W - margin and margin <= y < self.H - margin and bool(self.seen[y, x])

    # ---------------------------------------------------------------- the map of what is drawn
    def draw(self, points, radius):
        """a stretch of vessel on both planes: its centreline, and its ribbon as wide as the vessel"""
        if len(points) < 2:
            return
        points, radius = np.asarray(points, float), np.asarray(radius, float)
        q = np.round(points * 16).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(self.drawn[0], [q], False, 255, 1, cv2.LINE_AA, 4)
        n, i = len(q), 0
        while i < n - 1:
            j = min(i + 4, n - 1)
            cv2.polylines(self.drawn[1], [q[i:j + 1]], False, 255, int(max(1, round(2 * median(radius[i:j + 1].tolist())))), cv2.LINE_8, 4)
            i = j
        self._mark(points, float(radius.max()) + 3)

    def rub_out(self, points, radius):
        """take a stretch off both planes; returns the width of what was rubbed out"""
        points = np.asarray(points, float)
        q = np.round(points * 16).astype(np.int32).reshape(-1, 1, 2)
        width = int(2 * float(np.max(radius)) + 3)
        cv2.polylines(self.drawn[0], [q], False, 0, 3, cv2.LINE_8, 4)
        cv2.polylines(self.drawn[1], [q], False, 0, width, cv2.LINE_8, 4)
        self._mark(points, width / 2 + 3)
        return width

    def _mark(self, points, pad):
        if self._changed == "all":
            return
        (x0, y0), (x1, y1) = points.min(0) - pad, points.max(0) + pad
        b = self._changed
        self._changed = [x0, y0, x1, y1] if b is None else [min(b[0], x0), min(b[1], y0), max(b[2], x1), max(b[3], y1)]

    def _upload_drawn(self):
        b, self._changed = self._changed, None
        if b != "all":
            x0, y0 = max(0, int(b[0] // 6) * 6 - 6), max(0, int(b[1] // 6) * 6 - 6)
            x1, y1 = min(self.W, int(np.ceil(b[2] / 6)) * 6 + 6), min(self.H, int(np.ceil(b[3] / 6)) * 6 + 6)
            if x1 <= x0 or y1 <= y0:
                return
            if (x1 - x0) * (y1 - y0) < 0.2 * self.H * self.W:
                part = self._to_device(self.drawn[:, y0:y1, x0:x1])
                for l in LEVELS:
                    p = part if l == 1 else F.avg_pool2d(part.float()[None], l)[0].round().to(torch.uint8)
                    self.drawn_at[l][0, :, y0 // l:y1 // l, x0 // l:x1 // l] = p.float() / 255.0
                return
        whole = torch.from_numpy(self.drawn.copy()).to(self.device)
        self.drawn_at = {l: t.float() / 255.0 for l, t in _pyramid(whole[None]).items()}

    def _to_device(self, array):
        """a small array to the device without waiting for the work queued there (through a ring of pinned buffers)"""
        array = np.ascontiguousarray(array)
        if not self.cuda:
            return torch.as_tensor(array)
        slot = self._ring[self._ring_at]
        self._ring_at = (self._ring_at + 1) % len(self._ring)
        n = array.nbytes
        if slot[1] is not None:
            slot[1].synchronize()
        if slot[0] is None or slot[0].numel() < n:
            slot[0] = torch.empty(max(n, 1 << 16), dtype=torch.uint8, pin_memory=True)
        slot[0][:n].numpy()[:] = array.view(np.uint8).ravel()
        on_device = slot[0][:n].to(self.device, non_blocking=True)
        slot[1] = torch.cuda.Event()
        slot[1].record()
        kind = {"f": torch.float32, "i": torch.int64, "u": torch.uint8}[array.dtype.kind]
        return on_device.view(kind).reshape(array.shape)

    # ---------------------------------------------------------------- patches
    def patches(self, x, y, heading, zoom):
        """the fine and the wide patch at each place, (n, CHANNELS, SIZE, SIZE) each"""
        x, y, heading, zoom = (np.asarray(a, np.float32) for a in (x, y, heading, zoom))
        small = zoom < HALF
        X0, Y0, h, z = (a[:, None, None] for a in self._to_device(np.stack([x, y, heading, zoom])))
        groups = [(self._to_device(np.flatnonzero(sel).astype(np.int64)), int(sel.sum()), k) for k, sel in enumerate((~small, small))]
        c, s = torch.cos(h), torch.sin(h)
        dark, motion = self.scale
        have = self.have[None, :, None, None]
        out = []
        for spacing, levels in ((1.0, (1, 2)), (float(COARSE), (3, 6))):
            U, V = self.U[None] * spacing / z, self.V[None] * spacing / z
            X, Y = X0 + U * c - V * s, Y0 + U * s + V * c
            patch = torch.empty(len(x), CHANNELS, SIZE, SIZE, device=self.device)
            for rows, n, k in groups:
                if not n:
                    continue
                l = levels[k]
                H, W = self.planes[l].shape[-2:]
                gx, gy = (X[rows] - (l - 1) / 2) / l, (Y[rows] - (l - 1) / 2) / l
                grid = torch.stack([2 * gx / (W - 1) - 1, 2 * gy / (H - 1) - 1], -1).reshape(1, n * SIZE, SIZE, 2)
                read = lambda T: F.grid_sample(T, grid, mode="bilinear", padding_mode="zeros", align_corners=True)[0] \
                    .reshape(T.shape[1], n, SIZE, SIZE).transpose(0, 1)
                p, seen, drawn = read(self.planes[l]), read(self.mask[l]), read(self.drawn_at[l])
                frames, changes = p[:, 3:3 + KEEP], p[:, 3 + KEEP:3 + 2 * KEEP]
                clean = (p[:, 2:3] - frames) * have                  # each frame's own optical density
                patch[rows] = torch.cat([p[:, 0:1] / dark, p[:, 1:2].clamp(min=-5) / motion * seen, seen, drawn,
                                         frames / (2 * dark), clean / dark, changes * 4 / dark], 1)
            out.append(patch)
        return out[0], out[1]

    # ---------------------------------------------------------------- asking
    @torch.no_grad()
    def ask(self, x, y, heading, zoom, with_frames=None):
        """start the network on a batch of places; `collect` waits for the answers. with_frames: which places may read
        the newest frames one by one (the flow is read from them; the vessel's course is not)"""
        if self._changed is not None:
            self._upload_drawn()
        n = len(x)
        self.asked += n
        self.calls += 1
        heading, zoom = np.asarray(heading, np.float64), np.asarray(zoom, np.float32)
        fine, wide = self.patches(x, y, heading, zoom)
        may = np.zeros(n, bool) if with_frames is None else np.asarray(with_frames, bool)
        if not may.all():
            blank = np.ones((n, CHANNELS), np.float32)
            blank[np.ix_(np.flatnonzero(~may), FRAME_CHANNELS)] = 0
            blank = self._to_device(blank)[:, :, None, None]
            fine, wide = fine * blank, wide * blank
        ring, width, drawn, misc = self._run(fine, wide)
        answers = torch.cat([torch.sigmoid(ring.float()), width.float(), torch.sigmoid(drawn.float()), misc.float()], 1)
        ready = None
        if self.cuda:
            host = torch.empty(answers.shape, dtype=torch.float32, pin_memory=True)
            host.copy_(answers, non_blocking=True)
            ready = torch.cuda.Event()
            ready.record()
            answers = host
        return answers, ready, heading, zoom

    def collect(self, asked):
        answers, ready, h, zoom = asked
        if ready is not None:
            ready.synchronize()
        a = answers.numpy()
        z = zoom.astype(np.float64)
        diameters = np.exp(a[:, BINS:2 * BINS]) / zoom[:, None]
        m = a[:, 3 * BINS:].astype(np.float64)
        yes = 1.0 / (1.0 + np.exp(-m[:, [0, 4, 7, 8]]))
        c, s = np.cos(h), np.sin(h)
        ox, oy = (4 * m[:, 2] * c - 4 * m[:, 3] * s) / z, (4 * m[:, 2] * s + 4 * m[:, 3] * c) / z
        jx, jy = (8 * m[:, 5] * c - 8 * m[:, 6] * s) / z, (8 * m[:, 5] * s + 8 * m[:, 6] * c) / z
        here, speed = np.exp(m[:, 1]) / z, np.exp(np.clip(m[:, 10], -6, 4)) / z
        out = []
        for b in range(len(a)):
            q = Answer()
            q.prob, q.diameters, q.drawn_exits = a[b, :BINS], diameters[b], a[b, 2 * BINS:3 * BINS]
            q.on, q.junction, q.crossing, q.drawn = (float(v) for v in yes[b])
            q.diameter, q.speed, q.along, q.zoom = float(here[b]), float(speed[b]), float(m[b, 9]), float(zoom[b])
            q.offset, q.junction_at = np.array([ox[b], oy[b]]), np.array([jx[b], jy[b]])
            q._exits = None
            out.append(q)
        return out

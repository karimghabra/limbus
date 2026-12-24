"""Lumens that merge at a junction: the union of the vessels' cell columns, by position.

Every segment's red cells fill a straight-ended column along its centreline. Where segments meet, synth (and
twin.retrim) hid a stretch of each narrower vessel's end, measured along its own axis, so that the columns would not
add up into a dark blob. Two faults follow, both visible at bifurcations: the cut runs across the narrower vessel's
axis while the wider vessel's wall crosses it obliquely, so one side of the narrower lumen stops short of the wall
(a light gap at the join) and the other side overlaps it; and two columns meeting at an angle leave a wedge open on
the outside of the bend, so a branch reads as separate segments put end to end.

Here, at every node where two or more segments meet, the members are ranked by width as drawn (the widest first). A
member's cell is drawn only where it lies outside the solids of the members ranked above it, a solid being the
column (the cell core, flattened as drawn) plus a half-ellipsoid cap of the column's own half-width beyond its end
at the node. The caps are filled with cells at the member's mean density (cap_points), so the wedge outside a bend
is closed and the lumen runs on through the branch point; overlapping columns count once. Only where cells are drawn
changes: their number, motion and speed, and the truth's centrelines, do not.

The test is tabulated once per segment end on a grid of (distance from the node along the segment, position across
the column over its half-widths), and looked up per cell (hidden_np, and gpucam.TorchRenderer.positions_t)."""
import math
import numpy as np
from scipy.spatial import cKDTree

NA = 16                      # grid across the column, in each of its two directions


class Junctions:
    def __init__(self, rc, stretch=None, rng=None, cap_sets=6, reach_factor=6.0):
        g = rc.geo
        E = len(rc.length)
        self.k = np.ones(E) if stretch is None else np.asarray(stretch, float)
        k = self.k
        tangent = np.zeros_like(g.centre)
        for e in range(E):
            a, n = g.start[e], g.count[e]
            if n >= 2:
                tangent[a:a + n] = np.gradient(g.centre[a:a + n], axis=0)
            elif n == 1:
                tangent[a] = np.cross(g.normal[a], g.binormal[a])
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
        self.tangent = tangent
        half = rc.core[np.repeat(np.arange(E), g.count)] * g.width            # core radius per sample (round tube)
        self.Rn = half * np.repeat(k, g.count)                                 # half-width across, in the tissue plane
        self.Rb = half / np.repeat(k, g.count)                                 # half-depth
        wide = 2.0 * rc.radius * k
        # per segment end: table offset (-1: none), rows, row step (µm)
        self.off = np.full((E, 2), -1, np.int64)
        self.rows = np.zeros((E, 2), np.int64)
        self.ds = np.ones((E, 2))
        tables = []
        total = 0
        caps = []                                                            # (edge, node end, members above)
        self.n_nodes = 0
        for node, members in enumerate(rc.incident):
            members = [int(i) for i in members if rc.core[i] > 0 or rc.radius[i] > 0]
            if len(members) < 2:
                continue
            self.n_nodes += 1
            order = sorted(set(members), key=lambda i: (-wide[i], i))
            for rank, i in enumerate(order):
                above = order[:rank]
                for end in (0, 1):
                    if (rc.u[i] if end == 0 else rc.v[i]) != node:
                        continue
                    caps.append((i, end, above, node))
                    if not above or rc.core[i] <= 0 and rc.radius[i] <= 0:
                        continue
                    t = self._table(rc, i, end, above, node, reach_factor)
                    if t is None:
                        continue
                    tab, ds = t
                    self.off[i, end], self.rows[i, end], self.ds[i, end] = total, len(tab), ds
                    tables.append(tab.ravel())
                    total += tab.size
        self.table = np.concatenate(tables).astype(np.uint8) if tables else np.zeros(1, np.uint8)
        self.caps = caps
        self.cap_sets = []
        self.cap_edge = None
        if rng is not None:
            self.make_caps(rc, rng, cap_sets)

    # the solids of members `above` at `node`: inside any of them?
    def _near(self, rc, m, node, reach):
        g = rc.geo
        a, n = g.start[m], g.count[m]
        r = int(min(n, math.ceil(reach) + 2))
        if rc.u[m] == node:
            return np.arange(a, a + r), a
        return np.arange(a + n - r, a + n), a + n - 1

    def inside(self, rc, P, above, node, reach):
        out = np.zeros(len(P), bool)
        g = rc.geo
        for m in above:
            idx, end_i = self._near(rc, m, node, reach)
            tree = cKDTree(g.centre[idx])
            _, j = tree.query(P)
            q = idx[j]
            d = P - g.centre[q]
            along = (d * self.tangent[q]).sum(1)
            dn = (d * g.normal[q]).sum(1) / np.maximum(self.Rn[q], 1e-6)
            db = (d * g.binormal[q]).sum(1) / np.maximum(self.Rb[q], 1e-6)
            outward = -1.0 if rc.u[m] == node else 1.0                     # leaving the segment past its node end
            past = (q == end_i) & (along * outward > 0)
            ca = along / np.maximum(self.Rn[q], 1e-6)
            inn = np.where(past, ca ** 2 + dn ** 2 + db ** 2 <= 1.0, dn ** 2 + db ** 2 <= 1.0)
            # nearest sample but beyond the near stretch's far end: not this member's solid near the node
            far_i = idx[-1] if end_i == idx[0] else idx[0]
            inn &= ~((q == far_i) & (np.abs(along) > 1.0))
            out |= inn & (self.Rn[q] > 0)
        return out

    def _table(self, rc, i, end, above, node, reach_factor):
        g = rc.geo
        R_above = max(float(np.max(self.Rn[self._near(rc, m, node, 3)[0]])) for m in above)
        a, n = g.start[i], g.count[i]
        Ri = float(np.max(self.Rn[a:a + n])) if n else 0.0
        reach = min(float(rc.length[i]), reach_factor * R_above + 2.0 * Ri + 4.0)
        ds = max(1.0, Ri / 12.0)
        rows = int(math.ceil(reach / ds)) + 1
        s = np.arange(rows) * ds
        idx = a + np.clip(np.round(s).astype(int), 0, n - 1) if end == 0 else a + np.clip(np.round(rc.length[i] - s).astype(int), 0, n - 1)
        c = (np.arange(NA) + 0.5) / NA * 2.0 - 1.0
        an, bn = np.meshgrid(c, c, indexing="ij")                          # (NA, NA): across (normal), down (binormal)
        P = (g.centre[idx][:, None, None, :] + (an[None] * self.Rn[idx][:, None, None])[..., None] * g.normal[idx][:, None, None, :]
             + (bn[None] * self.Rb[idx][:, None, None])[..., None] * g.binormal[idx][:, None, None, :])
        hid = self.inside(rc, P.reshape(-1, 3), above, node, reach + R_above).reshape(rows, NA, NA)
        hid &= (an ** 2 + bn ** 2 <= 1.0 + 2.0 / NA)[None]
        last = np.flatnonzero(hid.reshape(rows, -1).any(1))
        if not len(last):
            return None
        return hid[:last[-1] + 1], ds

    def hidden_np(self, e, sd, an, bn, L):
        """Per cell: hidden inside a wider member's solid. e edge, sd the drawn distance from the start (µm),
        an, bn its position across the column over the half-widths (-1..1), L the segments' lengths."""
        hid = np.zeros(len(e), bool)
        ai = np.clip(((an + 1.0) * 0.5 * NA).astype(np.int64), 0, NA - 1)
        bi = np.clip(((bn + 1.0) * 0.5 * NA).astype(np.int64), 0, NA - 1)
        for end in (0, 1):
            off = self.off[e, end]
            dist = sd if end == 0 else L[e] - sd
            row = np.floor(dist / self.ds[e, end]).astype(np.int64)
            m = (off >= 0) & (row >= 0) & (row < self.rows[e, end])
            if m.any():
                hid[m] |= self.table[off[m] + (row[m] * NA + ai[m]) * NA + bi[m]] > 0
        return hid

    def make_caps(self, rc, rng, n_sets=6, scale=1.0):
        """Cells in each member's cap at a node, at the member's mean density (expected cells over the column's
        volume) times scale, outside the solids of the members ranked above it: n_sets independent draws (the
        cells pass through, so a sub-exposure takes the draw of its cell step). Returns nothing; sets cap_sets
        (list of (N, 3)) and cap_edge per point of each set."""
        g = rc.geo
        sets, edges = [[] for _ in range(n_sets)], [[] for _ in range(n_sets)]
        for i, end, above, node in self.caps:
            if rc.core[i] <= 0:
                continue
            a, n = g.start[i], g.count[i]
            q = a if end == 0 else a + n - 1
            Rn, Rb = float(self.Rn[q]), float(self.Rb[q])
            vol_col = math.pi * float(rc.core[i]) ** 2 * max(float(rc.length[i]), 1e-6)
            dens = float(rc.expected[i]) / vol_col * scale
            vol_cap = 2.0 / 3.0 * math.pi * Rn * Rb * Rn
            lam = dens * vol_cap
            if lam < 0.05:
                continue
            outward = -self.tangent[q] if end == 0 else self.tangent[q]
            for k in range(n_sets):
                m = rng.poisson(lam * 1.9)                                  # draw in the bounding half-box, keep the half-ellipsoid
                if m == 0:
                    continue
                u = rng.uniform(0, 1, m); x = rng.uniform(-1, 1, m); y = rng.uniform(-1, 1, m)
                ok = u ** 2 + x ** 2 + y ** 2 <= 1.0
                u, x, y = u[ok], x[ok], y[ok]
                P = g.centre[q] + (u * Rn)[:, None] * outward + (x * Rn)[:, None] * g.normal[q] + (y * Rb)[:, None] * g.binormal[q]
                if above:
                    P = P[~self.inside(rc, P, above, node, 3.0 * max(Rn, 1.0) + 8.0 * max(Rn, 1.0))]
                sets[k].append(P); edges[k].append(np.full(len(P), i))
        self.cap_sets = [np.concatenate(s).astype(np.float32) if s else np.zeros((0, 3), np.float32) for s in sets]
        self.cap_edge = [np.concatenate(s) if s else np.zeros(0, int) for s in edges]


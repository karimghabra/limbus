"""Render a hyperspline network with the synth renderer's physics (discrete red cells in each lumen, Beer-Lambert
absorption over the detected spectrum in depth slabs, depth-dependent blur, scleral texture, illumination flicker,
the focal plane, glints, the IMX249 sensor), as the camera records it: raw sensor frames in camera coordinates with
the eye's motion, layers sliding relative to each other, exposure smear and sensor noise, written in the recorder's
format (frame_NNNNNN.tif, manifest.json, frames.csv; read by notebooks/foundation.py unchanged). run() renders one
burst from a session's prebuilt inputs (synth.twin.engine.Session.prebuilt)."""
import time, math
import numpy as np
import cv2
from scipy.interpolate import BSpline
from .. import camera, cells as cellmod
from . import hsnet, rawcam


class Slip:
    """Per-layer slip fields d_l(x, y, t) (µm, in the tissue plane) relative to the episclera and sclera, which stay
    still: the conjunctival stroma slides as a sheet (a smooth random translation over time, modulated across the
    field), and the superficial plexus slides a little further on top of it. Zero mean over the burst, so the
    exported splines are the reference (time-mean) configuration. A point at depth z moves with
    w1(z) d1 + w0(z) d0: w1 = 1 above 230 µm falling to 0 at 260 µm, w0 = 1 above 100 µm falling to 0 at 120 µm,
    so vessels that cross layers (communicating vessels) stretch between them."""

    def __init__(self, rng, times, amp1_um, amp0_um, ell_t=0.6, ell_x=500.0):
        self.times = np.asarray(times, float)
        self.parts = []
        for amp in (amp1_um, amp0_um):
            ft = [hsnet.Features(rng, ell_t) for _ in range(2)]
            fx = [(rng.normal(0, 1 / ell_x, 12), rng.normal(0, 1 / ell_x, 12), rng.uniform(0, 2 * np.pi, 12)) for _ in range(2)]
            T = np.column_stack([f(self.times) for f in ft])
            mean = T.mean(0)
            rms = np.sqrt(((T - mean) ** 2).sum(1).mean())
            self.parts.append(dict(ft=ft, fx=fx, mean=mean, scale=amp / max(rms, 1e-9)))

    def _field(self, part, x, y, t):
        T = np.array([f(t) for f in part["ft"]]) - part["mean"]
        out = np.empty((len(x), 2))
        for c in range(2):
            kx, ky, ph = part["fx"][c]
            phi = math.sqrt(2 / 12) * np.cos(np.outer(x, kx) + np.outer(y, ky) + ph).sum(1)
            out[:, c] = T[c] * (1.0 + 0.35 * phi)
        return part["scale"] * out


class SmearRenderer(camera.Renderer):
    """synth's Renderer with the exposure split into enough sub-exposures that the eye's motion within one exposure is
    drawn as a continuous smear (at most SMEAR_STEP_PX between sub-exposures) rather than three ghost copies, and the
    scleral texture and glints smeared with it (synth warps them once, at mid-exposure). The texture averaged over the
    exposure is kept in last_texture, for the noise-free truth."""
    SMEAR_STEP_PX = 0.75
    MAX_SUB = 24
    # With SMEAR_LINE each sub-exposure stands for its whole stretch of the path: the sum of the sub-exposures is
    # blurred along the direction of motion over one sub-step (the pose moves in a straight line at constant speed
    # within an exposure, so this is the continuous smear exactly, up to the rotation's part). A saccade of 100 px in
    # one exposure is then a streak and not 24 copies 4 px apart, and fewer sub-exposures are needed (a parameter set's
    # render["smear"] = dict(step_px, max_sub, line) sets the three).
    SMEAR_LINE = False
    # Share of the globe's sagitta that counts as distance from the focal plane. 1: as synth (the surface curving away
    # from the camera goes out of focus with the twin's depth of field). Recorded strips of the full sensor width
    # (6.3 mm) are evenly sharp from end to end, which that depth of field (set from focus changes within small
    # crops) does not allow: a wide field is rendered with a small share. The geometry (projection, parallax) is
    # not touched. Set on the class before a renderer is made.
    SAG_FOCUS_SHARE = 1.0
    # Depth slabs (µm below the surface) replacing synth's nine, and the number of sagitta levels each slab is blurred
    # at. synth's slabs suit a network whose vessels keep to layers (hsnet); a vessel whose depth changes along it
    # (the physiological anatomy, vsnet) would jump in blur and veil where it crosses a slab edge, so that anatomy is
    # rendered with thin slabs (FINE_SLABS). With a small SAG_FOCUS_SHARE two sagitta levels are enough. Set on
    # the class before a renderer is made (video.run does it from the parameter set's "render" entry).
    SLABS = None
    SAG_LEVELS = 4
    # Scattering halo (share, sigma in µm), or None. Part of the light a vessel should have absorbed reaches its pixels
    # all the same, scattered in from a wide neighbourhood by the tissue around and above it: the point-spread
    # function is (1 - share) of the sharp one plus share of a Gaussian of this width. A vessel narrower than the halo
    # loses that share of its contrast, a wide one keeps its depth and gets a soft skirt at its edges (vesselscene's
    # halo_h, halo_px). No parameter set uses it: it brings the stabilised mean of a burst to the recordings' thin-vessel
    # contrast and edge widths but halves the fine detail of a single frame, which the recordings do not lack
    # (vsnet.V3's notes). Applied to the vessels' transmission of a frame. Set on the class before a renderer is made
    # (video.run does it from the parameter set's render["halo"]).
    HALO = None
    # The scleral texture goes out of focus with the vessels. Its amplitudes are fitted on in-focus frames, so it is
    # drawn as fitted with the focal plane at the patient's nominal depth and blurred by the defocus of that depth in
    # every other frame. Off, it is as sharp at any focus (the earlier sets, whose focus stays within the depth of
    # field; with a focal plane that leaves, sharp grain under blurred vessels is a cue no recording has). Set on the
    # class before a renderer is made (video.run does it from the parameter set's render["texture_defocus"]).
    TEXTURE_DEFOCUS = False
    # How the tissue above blurs the light from a depth: sigma = um_at_500 * (depth / 500 µm) ** power, added in
    # quadrature to the point spread and the defocus. None: synth's law (Optics.scatter_blur_um_at_500, power 1.5). A
    # steep power leaves the web in the stroma as sharp as before and blurs what lies below it (the episcleral trunks)
    # into the broad shadows the recordings show, which softens a crossing of two wide vessels at different depths.
    # Set on the class before a renderer is made (video.run does it from the parameter set's render["scatter"]).
    SCATTER = None
    FINE_SLABS = (0.0, 70.0, 85.0, 100.0, 115.0, 130.0, 145.0, 160.0, 175.0, 190.0, 205.0, 225.0, 250.0, 280.0, 320.0, 380.0, 460.0, 600.0, 1100.0)
    # Each cell shared between the two slabs whose middles bracket its depth (slab_split) instead of put whole into
    # the slab it lies in: blur and veil then change with depth continuously. With the hard cut a vessel whose depth
    # changes along it (a crossing's dip, the web's rise and fall) steps in darkness and blur at every slab edge it
    # passes, a line across the vessel each time. Set on the class before a renderer is made (video.run does it from
    # the parameter set's render["soft_slabs"]).
    SOFT_SLABS = False
    # Optical densities add where vessels overlap, and a blur spreads a vessel's darkness without taking any of it
    # away: each depth slab's optical density (-ln of its transmission) is blurred and the slabs' densities summed
    # down to each returning depth, instead of each slab's transmission blurred and the transmissions multiplied.
    # With the transmission blurred, a dark vessel blurred over its own width loses most of its density (the light
    # beside it fills its shadow in), so a vessel blurred more where it passes under another faded there and the
    # overlap was hardly darker than the front vessel. Set on the class before a renderer is made (video.run does it
    # from the parameter set's render["od_blur"]).
    OD_BLUR = False

    def __init__(self, scene, network, rng, motion, supersample=2):
        super().__init__(scene, network, rng, motion, supersample)
        if self.SLABS is not None:
            edges = np.asarray(self.SLABS, float)
            self.slab_edges = edges
            self.slab_depth = 0.5 * (edges[:-1] + edges[1:])
            self.returning = np.exp(-edges / scene.optics.scatter_veil_length_um)
        if self.SAG_LEVELS != 4:
            self.sag_levels = np.linspace(float(self.surface_depth.min()), float(self.surface_depth.max()), int(self.SAG_LEVELS))

    def _gaussian(t, sigma):
        """cv2.GaussianBlur, but a blur wider than a quarter of the image is made on a grid coarser by a power of two
        (area means, the rest of the blur there, bilinear back), as gpucam.gaussian does: with SOFT_SLABS the deepest
        cells share a little into a catch-all slab (the preview's 460-1100 µm, at 780 µm) whose scatter blur is
        thousands of fine pixels, and a kernel that wide took cv2 fifteen seconds a frame for nothing visible."""
        if sigma <= 0.3:
            return t
        h, w = t.shape
        if sigma <= 0.25 * max(h, w) or sigma < 24.0:
            return cv2.GaussianBlur(t, (0, 0), sigma)
        f = 2 ** int(math.floor(math.log2(sigma / 6.0)))
        small = cv2.resize(t, (max(1, -(-w // f)), max(1, -(-h // f))), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), math.sqrt(max(sigma * sigma - 0.25 * f * f, 1.0)) / f)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    def _blur_across_field(self, t, depth, focus):
        """synth's Renderer._blur_across_field with _gaussian for the blur."""
        levels = self.sag_levels
        if levels[-1] - levels[0] < 2.0:
            return self._gaussian(t, self.blur_sigma(depth + levels[0], focus))
        blurred = [self._gaussian(t, self.blur_sigma(depth + sag, focus, scatter_depth=depth)) for sag in levels]
        position = np.clip((self.surface_depth - levels[0]) / (levels[1] - levels[0]), 0, len(levels) - 1 - 1e-6)
        k = position.astype(int)
        wt = (position - k).astype(np.float32)
        out = np.zeros_like(t)
        for i in range(len(levels) - 1):
            sel = k == i
            out[sel] = (1 - wt[sel]) * blurred[i][sel] + wt[sel] * blurred[i + 1][sel]
        return out

    def blur_sigma(self, depth, focus, scatter_depth=None):
        if self.SCATTER is None:
            return super().blur_sigma(depth, focus, scatter_depth)
        o = self.scene.optics
        um500, power = self.SCATTER
        psf = o.psf_sigma_px * self.ss
        defocus = o.defocus_um_per_um * abs(depth - focus) / self.fine_um
        tissue = depth if scatter_depth is None else scatter_depth
        scatter = float(um500) * (max(tissue, 0.0) / 500.0) ** float(power) / self.fine_um
        return float(np.sqrt(psf ** 2 + defocus ** 2 + scatter ** 2))

    def path_length(self, frame_index, frac, pieces=8):
        """How far the image moves during an exposure (px, with the rotation's part at the corners), along the path."""
        h, w = self.shape
        p = [self.motion.at(frame_index + frac * i / pieces) for i in range(pieces + 1)]
        return sum(math.hypot(q[0] - r[0], q[1] - r[1]) + abs(q[2] - r[2]) * 0.5 * math.hypot(h, w) for q, r in zip(p[1:], p[:-1]))

    def smear_kernel(self, a, b, n_sub=1, scale=1.0):
        """The line the image moves along between the poses a and b (those at the ends of a sub-exposure; or of the
        whole exposure with n_sub), as a small convolution kernel (None when it is shorter than a pixel); scale: the
        grid's pixels per camera pixel."""
        if not self.SMEAR_LINE:
            return None
        vx, vy = (b[0] - a[0]) / n_sub * scale, (b[1] - a[1]) / n_sub * scale
        length = math.hypot(vx, vy)
        if length < 1.0:
            return None
        r = int(math.ceil(0.5 * length)) + 1
        K = np.zeros((2 * r + 1, 2 * r + 1), np.float32)
        for u in (np.arange(int(math.ceil(4 * length))) + 0.5) / math.ceil(4 * length) - 0.5:
            x, y = r + u * vx, r + u * vy
            x0, y0 = int(math.floor(x)), int(math.floor(y)); fx, fy = x - x0, y - y0
            K[y0, x0] += (1 - fx) * (1 - fy); K[y0, x0 + 1] += fx * (1 - fy); K[y0 + 1, x0] += (1 - fx) * fy; K[y0 + 1, x0 + 1] += fx * fy
        return K / K.sum()

    def tissue_maps(self, frame_time):
        texture, glint = super().tissue_maps(frame_time)
        if self.TEXTURE_DEFOCUS:
            o = self.scene.optics
            sigma = o.defocus_um_per_um * abs(self.motion.at(frame_time)[3] - o.focus_depth_um) / (self.fine_um * self.ss)
            if sigma > 0.5:
                texture = cv2.GaussianBlur(texture, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
        return texture, glint

    def halo(self, detected):
        """The frame's transmission (camera pixels, 1 where no vessel is) with the scattering halo."""
        if not self.HALO:
            return detected
        share, sigma_um = self.HALO
        wide = cv2.GaussianBlur(np.asarray(detected, np.float32), (0, 0), float(sigma_um) / self.scene.anatomy.um_per_px, borderType=cv2.BORDER_REFLECT)
        return (1.0 - share) * detected + share * wide

    def camera_depth(self, xyz):
        d = super().camera_depth(xyz)
        if self.SAG_FOCUS_SHARE == 1.0:
            return d
        z = np.asarray(xyz)[:, 2]
        return z + self.SAG_FOCUS_SHARE * (d - z)

    def expose(self, frame_index, cells_at):
        o = self.scene.optics
        period = 1.0 / o.fps
        frac = o.exposure_s / period
        h, w = self.shape
        smear = self.path_length(frame_index, frac)
        n_sub = int(np.clip(math.ceil(smear / self.SMEAR_STEP_PX), 3, self.MAX_SUB))
        total = np.zeros(self.fine, np.float32)
        texture = np.zeros(self.shape, np.float32)
        glint = np.zeros(self.shape, np.float32)
        for j in range(n_sub):
            t_rel = (j + 0.5) / n_sub * o.exposure_s
            got = cells_at(frame_index * period + t_rel)
            xyz, weights = got if isinstance(got, tuple) else (got, None)
            tr = self.transmission(xyz, frame_index + t_rel / period, weights)
            tx, gl = self.tissue_maps(frame_index + t_rel / period)
            # the stretch of the path this sub-exposure stands for (SMEAR_LINE): the image moves with the pose, and a
            # correlation with the line (symmetric about its middle) is the smear
            ends = self.motion.at(frame_index + frac * j / n_sub), self.motion.at(frame_index + frac * (j + 1) / n_sub)
            K = self.smear_kernel(*ends)
            if K is not None:
                tr = cv2.filter2D(tr, -1, self.smear_kernel(*ends, scale=self.ss), borderType=cv2.BORDER_REFLECT)
                tx = cv2.filter2D(tx, -1, K, borderType=cv2.BORDER_REFLECT); gl = cv2.filter2D(gl, -1, K, borderType=cv2.BORDER_REFLECT)
            total += tr; texture += tx; glint += gl
        total /= n_sub; texture /= n_sub; glint /= n_sub
        self.last_texture, self.last_n_sub = texture, n_sub
        detected = self.halo(cv2.resize(total, (w, h), interpolation=cv2.INTER_AREA))
        t = frame_index * period
        flicker = 1.0 + o.flicker_amplitude * np.sin(2 * np.pi * o.flicker_hz * t + self.flicker_phase) \
            + o.flicker_white * self.rng.standard_normal()
        return detected * texture * self.light * flicker, glint * flicker


def lumen_stretch(E):
    """Per edge, how much wider than deep its lumen is drawn: 1 / sqrt(aspect), aspect = depth / width of the lumen
    (edge meta "aspect"; 1 = round). The flow, the cell count and the speeds are those of the round tube of the same
    area, of diameter width * sqrt(aspect); the cells are spread wider by this factor in the tissue plane and
    closer by it in depth, so the image shows the full width with a chord of width * aspect. None when every lumen
    is round."""
    a = np.array([float(e["meta"].get("aspect", 1.0)) for e in E])
    return None if np.all(a > 0.999) else 1.0 / np.sqrt(np.clip(a, 0.05, 1.0))


class Lanes:
    """Red-cell aggregates that do not span a wide lumen.

    synth modulates the cell density along a segment with one axial field, so an aggregate or a plasma gap is a band
    across the whole lumen: right for a vessel a few cells wide, but a vein of 100 µm then shows rungs like bamboo,
    which no recording does. Here a lumen wider than `lane_um` is drawn in lanes side by side (by the cell's position
    across the lumen as the camera sees it), each showing the same axial pattern from a different place along the
    segment: aggregates are then patches about a lane wide, staggered across the vessel. With `depth` the lumen is
    divided through its depth as well (a flattened lumen by its own depth), so an aggregate is a patch in all three
    directions and a deep lumen shows several, one over the other, as fine grain. Only where a cell is drawn changes;
    the cells' motion, count and flux are untouched. A lane's pattern still moves with the flow."""

    def __init__(self, rc, E, rng, lane_um=14.0, reach_um=120.0, n_max=12, depth=False, nz_max=4, by_volume=False):
        # by_volume: a lane's offset is taken along the blood's volume (volume_table), not along the centreline. The
        # cells of a settled segment lie as densely as its lumen is wide (settle_cells; they speed up where it
        # narrows); an offset along the centreline draws them where the lumen has another width, so with a reach of
        # half the segment a tapering segment shows its mean density everywhere: too dark at its narrow end, too
        # light at its wide end, and a step in darkness at a junction where the calibre is blended (_blend_calibres).
        self.vol = volume_table(rc) if by_volume else None
        d_vis = np.array([2.0 * float(np.mean(e["geom"]["r"])) for e in E])
        self.n = np.clip(np.round(d_vis / lane_um), 1, n_max).astype(int)
        aspect = np.array([float(e["meta"].get("aspect", 1.0)) for e in E])
        self.nz = np.clip(np.round(d_vis * aspect / lane_um), 1, nz_max).astype(int) if depth else np.ones(len(E), int)
        self.offset = rng.uniform(0.0, 1.0, (len(E), n_max * (nz_max if depth else 1))) * np.minimum(reach_um, 0.5 * rc.length)[:, None]
        self.offset[:, 0] = 0.0
        self.offset[self.n * self.nz == 1] = 0.0

    def lane(self, e, rfrac, theta):
        across = 0.5 * (rfrac * np.cos(theta) + 1.0)
        # a cell near a lane's edge is drawn with either lane (a fixed choice per cell), so lanes blend into each other
        jitter = np.mod(rfrac * 977.0, 1.0) - 0.5
        lane = np.clip((across * self.n[e] + jitter).astype(int), 0, self.n[e] - 1)
        down = 0.5 * (rfrac * np.sin(theta) + 1.0)
        jz = np.mod(rfrac * 431.0, 1.0) - 0.5
        return lane + self.n[e] * np.clip((down * self.nz[e] + jz).astype(int), 0, self.nz[e] - 1)

    def drawn(self, rc):
        """Where along its segment every cell is drawn (µm), the centreline sample there, and whether it is shown
        (synth's Cells.visible, on the drawn place: the stretch hidden inside a wider vessel at a junction)."""
        e = rc.edge
        lane = self.lane(e, rc.rfrac, rc.theta)
        g = rc.geo
        if self.vol is not None:
            s, index = self.vol.shift(e, rc.s, self.offset[e, lane], rc.length[e])
        else:
            s = np.mod(rc.s + self.offset[e, lane], np.maximum(rc.length[e], 1e-9))
            index = g.start[e] + np.clip(np.round(s).astype(int), 0, g.count[e] - 1)
        # the hidden stretch ends softly: over half its length around its end the cells thin out (a fixed choice per
        # cell), so a vessel merges into the wider one, or dives to a deeper one, without a flat cut across it
        tu, tv, L = rc.trim_u[e], rc.trim_v[e], rc.length[e]
        u = np.mod(rc.rfrac * 613.0, 1.0)
        a = np.where(tu > 0, np.clip((s - 0.75 * tu) / (0.5 * tu + 1e-9), 0.0, 1.0), 1.0)
        b = np.where(tv > 0, np.clip((L - 0.75 * tv - s) / (0.5 * tv + 1e-9), 0.0, 1.0), 1.0)
        return s, index, (u < a) & (u < b)


def plug_cells(rc, E, rng, amplitude=0.25, length_per_width=0.4, length_um=(6.0, 14.0), band=2.5, wide=None):
    """Start the red cells of every segment in patches whose length follows the lumen.

    synth starts the cells of a segment as an evenly spaced sequence thinned by one axial density field of a fixed
    correlation length for every vessel. In the recordings the moving structure of single frames is as short as one
    cell in the thinnest vessels and grows with the lumen up to about its width (the autocorrelation along the vessel
    halves in 3 px under 20 µm of width, 4 to 5 px at 20-39 µm, 6 px above), and in vessels of 25-35 µm the patches
    and the gaps between them alternate: a string of beads. Here every segment's cells are placed anew, at random
    along the segment (counting noise as of independent cells) with a density exp(a g): g a unit Gaussian field of
    correlation length `length_per_width` times the lumen's width (kept within `length_um`) with its slow part
    removed (a second smoothing `band` times longer is subtracted), so that dense and sparse stretches alternate at
    about five correlation lengths; a = `amplitude`. The number of cells of each segment is kept; their motion is
    synth's. Lanes (below) then show the pattern from a different place in each lane of a wide lumen.
    wide: dict(amplitude, length_um_max, d_from_um, d_full_um) or None: wide vessels' patches stronger and longer,
    reaching these from d_from_um to d_full_um of width (the recordings' darkest vessels carry more coarse grain, 3 px
    to one width along the vessel, than red cells drawn as in thin ones give)."""
    from scipy import ndimage as ndi
    order = np.argsort(rc.edge, kind="stable")
    e_sorted = rc.edge[order]
    bounds = np.flatnonzero(np.r_[True, e_sorted[1:] != e_sorted[:-1], True])
    s_new = rc.s.copy()
    for a_, b_ in zip(bounds[:-1], bounds[1:]):
        e = int(e_sorted[a_])
        L = float(rc.length[e])
        n = b_ - a_
        if L < 4.0 or n < 2:
            continue
        w = 2.0 * float(np.mean(E[e]["geom"]["r"]))
        amp_e, hi_e = amplitude, length_um[1]
        if wide:
            f_ = float(np.clip((w - wide["d_from_um"]) / max(wide["d_full_um"] - wide["d_from_um"], 1e-9), 0.0, 1.0))
            amp_e = amplitude + f_ * (wide["amplitude"] - amplitude); hi_e = length_um[1] + f_ * (wide["length_um_max"] - length_um[1])
        ell = float(np.clip(length_per_width * w, length_um[0], hi_e))
        m = int(L) + 2
        pad = int(6 * band * ell) + 1
        raw = rng.standard_normal(m + 2 * pad)
        g = ndi.gaussian_filter1d(raw, ell, mode="wrap") - ndi.gaussian_filter1d(raw, band * ell, mode="wrap")
        g = g[pad:pad + m]
        g = g / max(float(g.std()), 1e-9)
        cdf = np.cumsum(np.exp(amp_e * g))
        u = rng.uniform(0.0, cdf[-1], n)
        s = np.searchsorted(cdf, u) + rng.uniform(0.0, 1.0, n)
        s_new[order[a_:b_]] = np.clip(s * (L / m), 0.0, L - 1e-6)
    rc.s = s_new


def soften_lumen(rc, q=0.2, d_from_um=12.0, d_full_um=20.0):
    """A red-cell column without a hard edge. synth spreads the cells evenly over the column's disc, whose shadow
    (the chord through a cylinder) ends in a vertical edge; in the recordings the edges of vessels from 20 µm are a
    tenth to a fifth softer than point spread, defocus and smear explain. Here the cell density falls towards the
    wall as (1 - rho^2)^q, rho the radial position over the column's radius: the shadow is (1 - x^2)^(q + 1/2),
    rounder at the edge, and the column is drawn wider by the factor that keeps the shadow's width at half depth
    (so a vessel's measured calibre stays its lumen's). q grows from 0 at d_from_um to its full value at d_full_um:
    single-file capillaries stay as they are. Sets rc.soft_q, rc.soft_k (per edge) for cell_positions and
    gpucam.TorchRenderer.positions_t; where a cell is drawn changes, its speed and count do not."""
    d = 2.0 * np.asarray(rc.radius, float)
    qe = q * np.clip((d - d_from_um) / max(d_full_um - d_from_um, 1e-9), 0.0, 1.0)
    rc.soft_q = qe
    rc.soft_k = math.sqrt(0.75) / np.sqrt(1.0 - 0.5 ** (1.0 / (qe + 0.5)))


def dip_offsets(E, xyz_of, share):
    """The depth offset that draws a crossing's dip (vsnet._clear_crossings) at `share` of its depth: per point of
    xyz_of(i) (the points of edge i, (n, 3) µm), -(1 - share) times the dip of edge i's nearest anatomy sample. The
    anatomy lays its depths a fifth as far apart as its widths (2.5 µm per unit against 13 µm), so the twin's depth
    axis is the light's depth as calibrated on the recordings' images, not the tissue's; a dip of the other lumen's
    full height (100-200 µm under a trunk) is a geometric clearance in tissue units, and in the twin's depth units it
    put the vessel into the scatter blur and veil of the episcleral layer, so it faded where it passed under the
    other. The truth keeps the dip in its geometry (depth_um) and gives the optical depth beside it. Returns a list
    of arrays (None for an edge that does not dip)."""
    from scipy.spatial import cKDTree
    out = []
    for i, e in enumerate(E):
        dz = e.get("dip_um") if isinstance(e, dict) else None
        if dz is None or not np.any(np.abs(dz) > 0.05):
            out.append(None); continue
        pts = np.asarray(xyz_of(i), float)
        _, j = cKDTree(np.asarray(e["q"])[:, :2]).query(pts[:, :2])
        out.append(-(1.0 - float(share)) * np.asarray(dz, float)[j])
    return out


def drawn_sections(rc, edges, smooth_um=8.0):
    """Turn the cross-sections of dipping vessels to the dip as drawn (rc.zoff added). synth's Geometry lays every section square to
    the centreline with its full dip; dip_offsets then draws a fifth of the dip but leaves the sections leaning by all of it, and
    where the dip turns, at its lowest point, the sections of the two sides ran into each other: a thin dark line straight across a
    wide vessel, fixed in the tissue (found on the finished V4 sets). smooth_um rounds the turn itself."""
    from scipy import ndimage as ndi
    g = rc.geo
    normal, binormal = np.array(g.normal, float), np.array(g.binormal, float)
    for i in edges:
        a, b = int(g.start[i]), int(g.start[i] + g.count[i])
        if b - a < 3:
            continue
        c = np.array(g.centre[a:b], float); c[:, 2] = ndi.gaussian_filter1d(c[:, 2] + rc.zoff[a:b], smooth_um / cellmod.SAMPLE_UM, mode="nearest")
        t = np.gradient(c, axis=0); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        ref = np.where(np.abs(t[:, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]))
        n = np.cross(t, ref); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        normal[a:b], binormal[a:b] = n, np.cross(t, n)
    g.normal, g.binormal = normal, binormal


def cell_speed(rc, v_edge):
    """synth's Cells.cell_speed, the same numbers at a third of the time (it is most of a step of the cells on a strip
    with tissue around it): what depends on the edge alone is gathered once, an integer bluntness is raised by
    multiplying."""
    c = getattr(rc, "_speed_cache", None)
    if c is None or c["n_edges"] != len(rc.radius):
        g = rc.geo
        c = rc._speed_cache = dict(n_edges=len(rc.radius), a=np.where(rc.radius > 0, rc.core / np.where(rc.radius > 0, rc.radius, 1.0), 0.0),
                                   inv_w2=1.0 / g.width ** 2, last=(g.start + g.count - 1))
    e = rc.edge
    K = rc.p.profile_bluntness
    rho = rc.rfrac * c["a"][e]
    if float(K) == int(K) and 1 <= int(K) <= 64:
        out, base, n = None, rho, int(K)
        while n:                                            # rho ** K by squaring
            if n & 1:
                out = base if out is None else out * base
            n >>= 1
            if n:
                base = base * base
        pw = out
    else:
        pw = rho ** K
    g = rc.geo
    idx = np.minimum(np.maximum(g.start[e] + np.rint(rc.s / cellmod.SAMPLE_UM).astype(np.int64), g.start[e]), c["last"][e])
    return (v_edge / rc.profile_mean)[e] * (1.0 - pw) * c["inv_w2"][idx]


def one_pulse(flow, swing=0.4, d_own_um=None, d_shared_um=24.0):
    """A copy of the flow solution in which every vessel swings with the heartbeat by the same share of its mean flow: the
    network's mean wave form, scaled to `swing` from lowest to highest over the mean (0.4 is a guess, no recording was measured
    for it; the spacing of the cells does not depend on it). The solution gives each vessel its own swing, as its walls store blood; the cells do not
    know of that store: they reach a junction at the feeding vessel's rate and leave it at their new vessel's speed, so where the two swing
    differently they pile up once a beat and travel on as a string of dark bands (found on the finished V4 sets: a quarter of the
    vessels of 24-90 um swing so far that their flow turns back every beat; worse the longer a recording runs). With one swing the spacing is kept. What it gives up: arteries swinging more than veins.
    d_own_um: vessels up to this diameter keep the swing of the solution, those from d_shared_um have the shared one, smoothly
    in between (sparse.thin_weight)."""
    import dataclasses
    from . import sparse
    q = np.asarray(flow.flow, float)
    wave = (flow.pulse * np.sign(q)[None, :]).sum(1) / max(float(np.abs(q).sum()), 1e-12)
    k = np.arange(1, len(wave) + 1)
    size = float(np.ptp(np.real(np.exp(2j * np.pi * np.linspace(0.0, 1.0, 400)[:, None] * k[None, :]) @ wave)))
    shared = (float(swing) / max(size, 1e-12)) * wave[:, None] * q[None, :]
    if d_own_um is not None:
        own = sparse.thin_weight(flow.diameter, float(d_own_um), float(d_shared_um))[None, :]
        shared = own * flow.pulse + (1.0 - own) * shared
    return dataclasses.replace(flow, pulse=shared)


def carry_through(rc, dt):
    """synth's Cells.step, with a cell that passes a junction covering the rest of the step at its new segment's
    speed. synth places it as far into the new segment as it overshot the old one; into a much slower segment that
    leaves a strip without cells at the entrance, as long as the fast segment's step (a light line across a vein
    where a fast vessel feeds a slow one). The overshoot is scaled by the ratio of the two speeds."""
    v_edge, q_now = rc._rbc_velocity(rc.t + 0.5 * dt)
    rc.s = rc.s + cell_speed(rc, v_edge) * dt
    rc._inject(dt, q_now, v_edge)
    speed = np.abs(v_edge)
    for _ in range(12):
        out = np.flatnonzero((rc.s >= rc.length[rc.edge]) | (rc.s < 0))
        if not len(out):
            break
        ids, e0 = rc.ids[out], rc.edge[out]
        over = np.where(rc.s[out] >= rc.length[e0], rc.s[out] - rc.length[e0], -rc.s[out])
        rc._transfer(out, q_now)
        order = np.argsort(rc.ids, kind="stable")
        pos = np.searchsorted(rc.ids[order], ids)
        ok = pos < len(order)
        where = order[np.minimum(pos, len(order) - 1)]
        ok &= rc.ids[where] == ids
        where, over, e0 = where[ok], over[ok], e0[ok]
        e1 = rc.edge[where]
        ratio = np.clip(speed[e1] / np.maximum(speed[e0], 1e-9), 0.0, 20.0)
        moved = e1 != e0
        at_start = np.isclose(rc.s[where], over)
        new_s = np.where(at_start, over * ratio, rc.length[e1] - over * ratio)
        rc.s[where[moved]] = new_s[moved]
    rc.t += dt


def retrim(rc, stretch):
    """The stretches hidden at junctions (synth's trim_u / trim_v), chosen again for lumens as drawn.

    synth hides the end of every vessel at a junction except the widest and the one most opposite to it, by half the
    widest vessel's diameter. Two things differ here: with flattened lumens the width as drawn is larger than the
    round tube's diameter (the stretch to hide is the cell column's half width as drawn); and where a tributary
    runs beside its vein before joining, "most opposite" can pick the tributary and hide the end of the vein
    itself. The vessel that continues the widest one is the widest of those leaving within 60 degrees of straight
    on (else the most opposite)."""
    g = rc.geo
    k = np.ones(len(rc.length)) if stretch is None else stretch
    wide = 2.0 * rc.radius * k                                # width as drawn (nominal)
    rc.trim_u[:] = 0.0; rc.trim_v[:] = 0.0

    def leaving(i, node):
        st, cnt = g.start[i], g.count[i]
        pts = g.centre[st:st + cnt]
        a_, b_ = (pts[0], pts[min(10, cnt - 1)]) if rc.u[i] == node else (pts[-1], pts[max(cnt - 11, 0)])
        v = b_ - a_
        return v / max(np.linalg.norm(v), 1e-9)

    for node, members in enumerate(rc.incident):
        if len(members) < 3:
            continue
        w = max(members, key=lambda i: wide[i])
        wd = leaving(w, node)
        others = [i for i in members if i != w]
        dots = {i: float(leaving(i, node) @ wd) for i in others}
        straight = [i for i in others if dots[i] < -0.5]
        cont = max(straight, key=lambda i: wide[i]) if straight else min(others, key=lambda i: dots[i])
        for i in others:
            if i == cont:
                continue
            # along the joining vessel's own axis the wide lumen reaches further the more obliquely it comes in
            sin = math.sqrt(max(1.0 - dots[i] ** 2, 0.0))
            hide = 0.9 * 0.5 * wide[w] / max(sin, 0.35)
            if rc.u[i] == node:
                rc.trim_u[i] = max(rc.trim_u[i], min(hide, 0.8 * rc.length[i]))
            if rc.v[i] == node:
                rc.trim_v[i] = max(rc.trim_v[i], min(hide, 0.8 * rc.length[i]))


class VolumeTable:
    """Where a cell lies in the order of its segment's blood volume: per centreline sample (1 µm apart, sample i at
    i µm, as cells.SAMPLE_UM) the lumen's area summed from the segment's start (as the square of the sample's width),
    scaled to the segment's length. Settled cells (settle_cells) lie evenly in this coordinate. shift(e, s, offset, L)
    moves cells at s by offset in it and returns their new place along the centreline (µm) and its sample."""

    def __init__(self, rc):
        g = rc.geo
        E = len(rc.length)
        self.start, self.count = np.asarray(g.start, np.int64), np.asarray(g.count, np.int64)
        self.cn = np.zeros(len(g.width))
        for e in range(E):
            a, n = int(self.start[e]), int(self.count[e])
            if n == 0:
                continue
            grid = np.arange(n, dtype=float) * cellmod.SAMPLE_UM
            w = np.asarray(g.width[a:a + n], float)
            G = np.r_[0.0, np.cumsum(0.5 * (w[1:] ** 2 + w[:-1] ** 2) * np.diff(grid))] if n > 1 else np.zeros(1)
            L = float(rc.length[e])
            self.cn[a:a + n] = G / G[-1] * L if n > 1 and G[-1] > 0 else np.minimum(grid, L)
        # one increasing key over all segments for the inverse: segment e's coordinates start at off[e]
        span = np.zeros(E)
        for e in range(E):
            if self.count[e]:
                span[e] = self.cn[self.start[e] + self.count[e] - 1]
        self.off = np.r_[0.0, np.cumsum(span + 10.0)][:E]
        owner = np.repeat(np.arange(E), self.count)
        order = np.concatenate([np.arange(self.start[e], self.start[e] + self.count[e]) for e in range(E) if self.count[e]]) if E else np.zeros(0, int)
        self.key = np.full(len(g.width), np.inf)
        self.key[order] = self.off[owner] + self.cn[order]
        self.sorted_idx = order                                   # samples in key order
        self.sorted_key = self.key[order]

    def shift(self, e, s, offset, L):
        a, n = self.start[e], self.count[e]
        i0 = a + np.clip(np.rint(s / cellmod.SAMPLE_UM).astype(np.int64), 0, np.maximum(n - 1, 0))
        v = np.mod(self.cn[i0] + offset, np.maximum(L, 1e-9))
        k = np.searchsorted(self.sorted_key, self.off[e] + v)
        j = self.sorted_idx[np.clip(k, 0, len(self.sorted_idx) - 1)]
        j = np.clip(j, a, a + np.maximum(n - 1, 0))
        return (j - a) * cellmod.SAMPLE_UM, j


def volume_table(rc):
    vt = getattr(rc, "_volume_table", None)
    if vt is None:
        vt = rc._volume_table = VolumeTable(rc)
    return vt


def settle_cells(rc):
    """Put the initial red cells of every segment where the steady flow would hold them: synth starts them evenly
    along the segment, but the cells speed up where the lumen narrows (as the square of the width), so the settled
    number per length goes as the lumen's area. A segment that widens along its length (a vein taking tributaries)
    would otherwise start too dark at its narrow end and too light at its wide end, and drift for seconds."""
    g = rc.geo
    order = np.argsort(rc.edge, kind="stable")
    e_sorted = rc.edge[order]
    bounds = np.flatnonzero(np.r_[True, e_sorted[1:] != e_sorted[:-1], True])
    s_new = rc.s.copy()
    for a, b in zip(bounds[:-1], bounds[1:]):
        e = int(e_sorted[a])
        w = g.width[g.start[e]:g.start[e] + g.count[e]]
        if len(w) < 3 or float(w.max() - w.min()) < 0.02:
            continue
        L = float(rc.length[e])
        grid = np.linspace(0.0, L, len(w))
        G = np.r_[0.0, np.cumsum(0.5 * (w[1:] ** 2 + w[:-1] ** 2) * np.diff(grid))]
        idx = order[a:b]
        s_new[idx] = np.interp(np.clip(rc.s[idx] / max(L, 1e-9), 0, 1) * G[-1], G, grid)
    rc.s = s_new


def reverse_spline(spl):
    L = spl.t[-1]
    return BSpline(L - spl.t[::-1], spl.c[::-1], spl.k)


class FineMotion(camera.Motion):
    """A path known several times per frame (acq.camera_path's "fine"): the pose within an exposure follows it, so
    that a saccade begins and ends inside a frame. dx, dy, rotation stay the poses when each exposure opens."""

    def __init__(self, dx, dy, rotation, focus, saccades, fine):
        super().__init__(dx, dy, rotation, focus, saccades)
        self.os = int(fine["oversample"])
        self.fx, self.fy, self.fr = (np.asarray(fine[k], float) for k in ("dx", "dy", "rotation"))
        self._i = np.arange(len(self.fx))

    def at(self, t_frames):
        u = t_frames * self.os
        return (float(np.interp(u, self._i, self.fx)), float(np.interp(u, self._i, self.fy)), float(np.interp(u, self._i, self.fr)),
                float(np.interp(t_frames, np.arange(len(self.focus)), self.focus)))


CULL_PX = 48.0               # cells further than this outside the frame are not drawn (they cannot reach it)


def run(out, seed, W, H, NF, prebuilt, slip_px=1.5, slip0_px=0.6, session=None, sensor_field=(720, 1152),
        progress=None, renderer=None, device=None):
    """Render a session of a network built elsewhere as the camera records it, written frame by frame as a
    recorder-format burst (OUT/BURST: frame_NNNNNN.tif, manifest.json, frames.csv); the truth is written by the
    caller (synth.oneeye.truth3d).

    The frames are raw sensor frames in camera coordinates, with the eye's motion (the session's camera path:
    fixational drift, microsaccades, saccades, roll, the fine path within each exposure), layer slip, the focal plane,
    exposure smear and sensor noise.

    prebuilt: a dict with scene, net, E, info, flow (nothing is generated or solved here), path (the camera path, as
    synth.twin.engine.session_path returns it), and optionally focus (µm per frame), texture (a function setting the
    renderer's tissue texture), exposure_scale (the light collected relative to the calibrated exposure), gain_db
    (written to the burst), burst (the burst's folder name), light_origin (row, column of the ROI in sensor_field),
    level_dn (the first frame's mean, DN) and sag_focus_share.
    session: None, or an integer naming one of several recordings of the same tissue: its own random streams.
    sensor_field: (rows, columns) of the camera field whose illumination fall-off the ROI is a window of.
    progress(k, NF) is called after every frame. renderer: the renderer class (default gpucam.TorchRenderer), on
    device (default: the graphics card when there is one, else the processor)."""
    t0 = time.time()
    path = prebuilt["path"]
    scene, net, E, info, flow = (prebuilt[k] for k in ("scene", "net", "E", "info", "flow"))
    o, an, ph = scene.optics, scene.anatomy, scene.physiology
    # how the parameter set wants its network rendered (thin depth slabs, settled cells): see SmearRenderer
    render = (prebuilt["info"].get("params") or {}).get("render") or {}
    um = an.um_per_px
    sk = [] if session is None else [int(session)]              # the session's own random streams
    # thin vessels (sparse.py): the static law (how many cells a thin vessel holds on average) and the wandering
    # speed of thin vessels, both through the flow solution, so the cells and the junctions' split follow
    sparse_flow = render.get("sparse_flow") or {}
    if render.get("one_pulse"):
        flow = one_pulse(flow, **(render["one_pulse"] if isinstance(render["one_pulse"], dict) else {}))
    if sparse_flow.get("speed") is not None:
        from . import sparse
        flow = sparse.modulated_flow(flow, np.random.default_rng([seed, 21] + sk), **(sparse_flow["speed"] or {}))
    rng = np.random.default_rng([seed, 1] + sk)
    m0 = camera.eye_motion(NF, scene, rng)
    if prebuilt.get("focus") is not None:
        m0 = camera.Motion(m0.dx, m0.dy, m0.rotation, np.asarray(prebuilt["focus"], float), m0.saccades)
    motion = camera.Motion(path["dx"], path["dy"], path["rotation"], m0.focus, path["saccades"])
    if path.get("fine") is not None:
        motion = FineMotion(path["dx"], path["dy"], path["rotation"], m0.focus, path["saccades"], path["fine"])
    period = 1.0 / o.fps
    times = np.arange(NF) * period + 0.5 * o.exposure_s
    slip = Slip(np.random.default_rng([seed, 5] + sk), times, slip_px * um, slip0_px * um)
    dt = period * float(render.get("cell_step_frames", 1.0 / 3.0))     # the cells' time step (a sub-exposure is always stepped to)
    rc = cellmod.Cells(net, flow, ph, rng)
    stretch = lumen_stretch(E)
    if stretch is not None or render.get("retrim"):
        retrim(rc, stretch)
    if render.get("junctions"):                      # merge the lumens at junctions by position instead (junctions.py)
        from . import junctions
        rc.junctions = junctions.Junctions(rc, stretch, rng=np.random.default_rng([seed, 16]))
        rc.junctions.dt = dt
        rc.trim_u[:] = 0.0; rc.trim_v[:] = 0.0
    lanes = Lanes(rc, E, np.random.default_rng([seed, 12]), **(render["lanes"] if isinstance(render["lanes"], dict) else {})) if render.get("lanes") else None
    if render.get("plugs"):
        plug_cells(rc, E, np.random.default_rng([seed, 15]), **(render["plugs"] if isinstance(render["plugs"], dict) else {}))
    if render.get("soft_edge"):
        soften_lumen(rc, **(render["soft_edge"] if isinstance(render["soft_edge"], dict) else {}))
    dip_share = render.get("dip_optics")
    if dip_share is not None and float(dip_share) < 1.0:   # a crossing's dip drawn at a share of its depth (dip_offsets)
        zoffs = dip_offsets(E, lambda i: rc.geo.centre[rc.geo.start[i]:rc.geo.start[i] + rc.geo.count[i]], float(dip_share))
        if any(z is not None for z in zoffs):
            rc.zoff = np.zeros(len(rc.geo.centre))
            for i, z in enumerate(zoffs):
                if z is not None:
                    rc.zoff[rc.geo.start[i]:rc.geo.start[i] + rc.geo.count[i]] = z
            if render.get("drawn_sections"):
                drawn_sections(rc, [i for i, z in enumerate(zoffs) if z is not None])
    step = (lambda dt_: carry_through(rc, dt_)) if render.get("carry_through") else rc.step
    if render.get("settle_cells"):
        settle_cells(rc)
    if sparse_flow.get("trains") is not None:            # cells enter thin vessels in trains (sparse.Trains)
        from . import sparse
        trains = sparse.Trains(rc, np.random.default_rng([seed, 22] + sk), **(sparse_flow["trains"] or {}))
        trains.arrange(rc)
        step = (lambda base: (lambda dt_: trains.step(rc, dt_, base)))(step)
    rc.t = -0.6
    for _ in range(int(round(0.6 / dt))):
        step(dt)
    rc.t = 0.0

    def cells_at(t):
        while rc.t < t - 1e-9:
            step(min(dt, t - rc.t))
        # the same positions, culling and slip on the renderer's device (gpucam.py)
        return R.prepare(R.positions_t(rc, stretch, lanes), t, slip, W, H, CULL_PX)

    SmearRenderer.SAG_FOCUS_SHARE = float(prebuilt.get("sag_focus_share", 1.0))
    SmearRenderer.SLABS = SmearRenderer.FINE_SLABS if render.get("slabs") == "fine" else render.get("slabs")
    SmearRenderer.SAG_LEVELS = int(render.get("sag_levels", 4))
    SmearRenderer.HALO = render.get("halo")
    SmearRenderer.TEXTURE_DEFOCUS = bool(render.get("texture_defocus", False))
    SmearRenderer.SOFT_SLABS = bool(render.get("soft_slabs", False))
    SmearRenderer.OD_BLUR = bool(render.get("od_blur", False))
    sc_ = render.get("scatter")
    SmearRenderer.SCATTER = (float(sc_["um_at_500"]), float(sc_["power"])) if sc_ else None
    sm_ = render.get("smear") or {}
    SmearRenderer.SMEAR_STEP_PX, SmearRenderer.MAX_SUB, SmearRenderer.SMEAR_LINE = float(sm_.get("step_px", 0.75)), int(sm_.get("max_sub", 24)), bool(sm_.get("line", False))
    from . import gpucam
    Rcls = renderer or gpucam.TorchRenderer
    gpucam.COARSE_FROM = float(render.get("coarse_blur_from") or "inf")
    R = Rcls(scene, net, rng, motion, device=device)
    scale = camera.background_scale(scene) * prebuilt.get("exposure_scale", 1.0)
    if prebuilt.get("texture") is not None:
        prebuilt["texture"](R)
    lids = rawcam.Lids(scene, path, np.random.default_rng([seed, 8] + sk))
    # the illumination falls off across the whole camera field (synth.camera.illumination is scaled to the measured
    # 5th-95th percentile ratio over the field it is given): take this ROI's window of a field the size of the real
    # recordings' analysed crop, not the whole fall-off squeezed into the ROI
    fh, fw = max(sensor_field[0], H), max(sensor_field[1], W)
    lrng = np.random.default_rng([seed, 9] + sk)
    full = camera.illumination((fh, fw), scene, lrng)
    oy, ox = int(lrng.integers(0, fh - H + 1)), int(lrng.integers(0, fw - W + 1))
    if prebuilt.get("light_origin") is not None:
        oy, ox = (int(v) for v in prebuilt["light_origin"])
    R.light = np.ascontiguousarray(full[oy:oy + H, ox:ox + W])
    burst = f"{out}/{prebuilt.get('burst') or f'burst_s{seed}'}"
    gain_db = prebuilt.get("gain_db", 20.4)
    writer = rawcam.BurstWriter(burst, scene, gain_db=gain_db, extra=dict(generator="hyperspline twin", seed=seed, um_per_px=um))
    level_dn = prebuilt.get("level_dn")
    for k in range(NF):
        irr, glint = R.expose(k, cells_at)
        if k == 0 and level_dn:
            # the recorder's exposure is set on the scene: every recording's mean is half the scale (2047-2066 DN in
            # seven recordings whose gains differ by 5 dB). The light collected is set so that the first frame's is too.
            scale = 4095.0 * (float(level_dn) / 4095.0) ** (1.0 / o.gamma) / max(float(np.mean(irr)), 1e-9)
        mask, lid = lids(k)
        if mask is not None:
            irr = irr * (1 - mask) + lid * mask * R.light
            glint = glint * (1 - mask)
        writer.add(R.sensor(irr, glint, scale))
        if progress is not None:
            progress(k + 1, NF)
    writer.close()
    print(f"seed {seed}: {NF} frames, {len(E)} edges, {time.time() - t0:.0f} s", flush=True)
    return R

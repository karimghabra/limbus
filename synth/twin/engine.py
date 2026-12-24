"""Patients and sessions of the V4.1 generator.

A patient (Patient) is one vsnet network (V4.1's anatomy, Murray's law for its calibres) with its flow solution and
scleral texture, generated once per seed over a field as large as the camera's full frame at the reference
magnification, and optionally cached on disk. A session (Session) looks at a window of that patient through a
slit-lamp magnification level (its own sampling, point-spread function and depth of field) and a camera ROI, with
the camera's exposure, gain and frame rate, while the eye moves by V4.1's measured acquisition (synth.twin.acq:
drift, tremor, microsaccades, small gaze shifts, roll, an unsteady focal plane). Session.prebuilt hands it to
synth.twin.video.run, which renders discrete red cells, layer slip and exposure smear into raw sensor frames
(synth.twin.rawcam). synth.oneeye draws the same through the slit lamp's true camera.
"""
import os, math, time, pickle, dataclasses
import numpy as np
import cv2

from .. import haemodynamics, camera          # noqa: E402
from .. import network as snet                                    # noqa: E402
from ..anatomy import Scene                                      # noqa: E402
from . import rawcam                                           # noqa: E402

REF_UM = 3.26            # µm per pixel of the recordings, the reference level
REF_FPS = 32.1926
REF_EXPOSURE_MS = 12.838
REF_GAIN_DB = 20.4       # the gain of the burst the sensor model was set from (conversion gain 1.344 DN/e)
REF_PSF = 0.9            # optical point spread (Gaussian sigma, px) at the reference level (G9)
REF_GAMMA = 0.8          # the camera's gamma in the burst the sensor model was set from; the later recordings
                         # were made with gamma 1.0 (their manifests), which a session sets with gamma=1.0
REF_SLOPE = 0.14         # defocus blur per µm off the focal plane at the reference level (G9)
SENSOR = (1200, 1920)    # rows, columns of the camera's full frame

# The magnification ladder. Each step has its own sampling (µm per pixel), optical point-spread function (Gaussian
# sigma in that step's pixels) and depth of field (defocus blur, µm of blur per µm off the focal plane).
# The 16x step is the recordings' set-up (3.26 µm/px, PSF 0.9 px, slope 0.14: G9). The other steps are ASSUMED from a
# Galilean magnification changer in front of a fixed objective: the sampling scales with the magnification, the
# object-side aperture grows with it (defocus slope proportional to magnification), and the resolved detail improves
# more slowly than the sampling (PSF 4.2, 2.9, 2.3, 2.0 µm at 10x, 16x, 25x, 40x), so the top step is partly empty
# magnification. Replace these numbers with the instrument's when they are measured.
LEVELS = [
    dict(name="10x", um_per_px=5.22, psf_sigma_px=0.80, defocus_um_per_um=0.0875),
    dict(name="16x (the recordings)", um_per_px=3.26, psf_sigma_px=0.90, defocus_um_per_um=0.14),
    dict(name="25x", um_per_px=2.09, psf_sigma_px=1.10, defocus_um_per_um=0.22),
    dict(name="40x", um_per_px=1.30, psf_sigma_px=1.50, defocus_um_per_um=0.35),
]
ROIS = {"320 x 320": (320, 320), "448 x 448": (448, 448), "640 x 480": (640, 480),
        "strip 1920 x 200": (1920, 200), "full frame 1920 x 1200": (1920, 1200)}

DEFAULT = dict(
    seed=1, params="V41", level=1, roi="448 x 448", centre_um=(0.0, 0.0), session=1,
    fps=REF_FPS, exposure_ms=REF_EXPOSURE_MS, gain_db=REF_GAIN_DB, seconds=4.0, focus_offset_um=0.0,
    # eye motion: each a strength (0 = off, 1 = as calibrated against the recordings)
    drift=1.0, tremor=0.0, microsaccades=1.0, saccades=1.0, head=1.0, blinks=1.0, focus_drift=1.0, slip=1.0,
    gamma=REF_GAMMA,         # the camera's gamma (written to the manifest; 1.0 for the strip mode of the later recordings)
    illumination=1.0,        # the lamp's brightness (1 = the burst the sensor model was set from)
    sag_focus_share=0.05,    # share of the globe's curvature that defocuses the field's edges (twin.SmearRenderer): small, because
                             # recorded strips of the full sensor width are evenly sharp from end to end (1.0: the whole curvature)
)


def level_of(spec):
    return LEVELS[int(spec["level"])]


def frames_of(spec):
    return max(2, int(round(float(spec["seconds"]) * float(spec["fps"]))))


class Patient:
    """One eye: the network, its flow and its scleral texture, over the full-frame field at the reference level."""
    FIELD = (1920, 1200)     # px at REF_UM
    MARGIN = 600.0           # µm of tissue beyond it on every side

    def __init__(self, seed, params="V41", cache_dir=None, log=print, field=None):
        # params: the name of a parameter set of vsnet (V41, V41S: the physiological anatomy), or a vsnet parameter dict
        # with a "name" (a varied patient, family.draw). cache_dir: where a built patient is kept (None: rebuilt every
        # time, minutes)
        pset = None
        if isinstance(params, dict):
            pset, params = params, str(params.get("name", "custom"))
        self.seed, self.params = int(seed), params
        from . import vsnet
        cur = pset or getattr(vsnet, params)
        # a parameter set may ask for more tissue around the field (a recording whose eye roams as the recordings do)
        mg = cur.get("patient_margin_um", self.MARGIN)
        self.MARGIN = tuple(float(v) for v in mg) if isinstance(mg, (tuple, list)) else float(mg)
        if field is not None and tuple(field) != tuple(self.FIELD):       # a larger eye (an exam over several fields)
            self.FIELD = (int(field[0]), int(field[1]))
        size = "" if self.FIELD == Patient.FIELD else f"_{self.FIELD[0]}x{self.FIELD[1]}"
        path = None
        if cache_dir is not None:
            os.makedirs(cache_dir, exist_ok=True)
            path = os.path.join(cache_dir, f"patient_{params}_s{self.seed}{size}.pkl")
        if path is not None and os.path.exists(path):
            d = pickle.load(open(path, "rb"))
        else:
            log(f"building patient {self.seed} ({params}): minutes" + (f"; it is then kept in {cache_dir}" if path else ""))
            t0 = time.time()
            scene, net, E, info = vsnet.generate(self.seed, *self.FIELD, margin_um=self.MARGIN, params=cur)
            flow = haemodynamics.solve(net, scene.physiology)
            d = dict(scene=scene, net=net, E=E, info=info, flow=flow)
            if path is not None:
                tmp = path + ".tmp"
                pickle.dump(d, open(tmp, "wb"), protocol=4)
                os.replace(tmp, path)
            log(f"patient {self.seed}: {len(E)} vessel segments, {time.time() - t0:.0f} s")
        self.scene, self.net, self.E, self.info, self.flow = (d[k] for k in ("scene", "net", "E", "info", "flow"))
        # how a parameter set is rendered and acquired is its current definition's, not what a kept patient was built under
        self.info = dict(self.info, params=dict(self.info.get("params") or {}, render=cur.get("render"), acquisition=cur.get("acquisition"),
                                                   level_dn=cur.get("level_dn")))
        self.domain = self.net.domain
        self.bbox = np.array([[e.points[:, 0].min(), e.points[:, 0].max(), e.points[:, 1].min(), e.points[:, 1].max()]
                              for e in self.net.edges])
        self._texture = None

    def texture(self):
        """The scleral texture (log units) over the whole domain at the reference sampling: it belongs to the tissue."""
        if self._texture is None:
            x0, x1, y0, y1 = self.domain
            shape = (int(math.ceil((y1 - y0) / REF_UM)) + 2, int(math.ceil((x1 - x0) / REF_UM)) + 2)
            self._texture = camera.texture_field(shape, self.scene, np.random.default_rng([self.seed, 11]))
        return self._texture

    def texture_patch(self, x0, y0, um, shape):
        """The texture over the rectangle of `shape` pixels of size um starting at (x0, y0) µm, at that sampling."""
        h, w = shape
        s = um / REF_UM
        # output pixel (i, j) centre -> canvas coordinates
        M = np.array([[s, 0.0, (x0 - self.domain[0]) / REF_UM + 0.5 * s - 0.5],
                      [0.0, s, (y0 - self.domain[2]) / REF_UM + 0.5 * s - 0.5]])
        flag = cv2.INTER_AREA if s > 1.5 else cv2.INTER_CUBIC
        if s > 1.5:                                   # a coarser level: average the canvas down first
            k = int(round(s))
            small = cv2.resize(self.texture(), None, fx=1.0 / k, fy=1.0 / k, interpolation=cv2.INTER_AREA)
            M2 = np.array([[s / k, 0.0, M[0, 2] / k], [0.0, s / k, M[1, 2] / k]])
            return cv2.warpAffine(small, M2, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
        return cv2.warpAffine(self.texture(), M, (w, h), flags=flag | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)


BLINKS_PER_MIN = 2.0     # blinks at strength 1 under the measured acquisition. The reference recordings hold no blink in 76 s
                         # (a patient holds the eye open for a capture): a rate above 2.4 a minute would have shown one with 95 %
                         # probability. 2 a minute is the most they allow, not a measurement (at rest an eye blinks about 14 times)


def measured_config(spec, reach_um=None):
    """acq.camera_path keywords for the session: the motion measured on the recordings (acq.MOTION_DEFAULT), each part
    times its strength, in this level's pixels; the path stays within reach_um of tissue around the field."""
    from . import acq
    c = acq.MOTION_DEFAULT
    cfg = dict(scale=REF_UM / level_of(spec)["um_per_px"], tremor_gain=float(spec["tremor"]),
               drift_px_s=c["drift_px_s"] * float(spec["drift"]), drift_wander_px_s=c["drift_wander_px_s"] * float(spec["drift"]),
               microsaccade_gain=float(spec["microsaccades"]), saccade_gain=float(spec["saccades"]), roll_deg=c["roll_deg"] * float(spec["head"]),
               blink_rate_per_min=BLINKS_PER_MIN * float(spec["blinks"]))
    if spec.get("first_blink_s") is not None and spec["blinks"] > 0:
        cfg["first_blink_s"] = float(spec["first_blink_s"])
    mo = dict(spec.get("motion") or {})
    if reach_um is not None and not isinstance(reach_um, (tuple, list)):
        reach_um = (float(reach_um),) * 3                          # (all round, x, y)
    if reach_um is not None:
        reach = max(reach_um[0] / REF_UM - 12.0, 20.0)             # the roll moves the corners a little further
        cfg.update(reach_px=reach, bound_px=min(c["bound_px"], 0.75 * reach))
    cfg.update(mo)
    return cfg


def session_path(spec, reach_um=None):
    """The camera path of the session in this level's full-sampling pixels (dict of arrays, rawcam.camera_path).
    acquisition "measured" in the settings: the path of acq.camera_path, held within reach_um around the field."""
    NF = frames_of(spec)
    seed, ses = int(spec["seed"]), int(spec["session"])
    if spec.get("acquisition") == "measured":
        from . import acq
        path = acq.camera_path(NF, float(spec["fps"]), np.random.default_rng([seed, 7, ses]), **measured_config(spec, reach_um))
        roll0 = float(spec.get("roll0_deg", 0.0))
        if roll0:
            path["rotation"] = path["rotation"] + math.radians(roll0)
        path["session"] = dict(session=ses, gaze_px=[0.0, 0.0], roll0_deg=roll0)
        return path
    raise ValueError("only the measured acquisition is drawn (spec acquisition='measured')")


def session_focus(spec, base_um):
    NF = frames_of(spec)
    base = base_um + float(spec["focus_offset_um"])
    if spec.get("focus_ramp_um"):                                   # a through-focus series (calibration): offsets from lo to hi
        return np.maximum(base + np.linspace(float(spec["focus_ramp_um"][0]), float(spec["focus_ramp_um"][1]), NF), 0.0)
    if spec["focus_drift"] <= 0:
        return np.full(NF, base)
    f = float(spec["focus_drift"])
    if spec.get("acquisition") == "measured":
        # the focal plane as measured on the recordings (acq.focus_path): it holds for seconds and leaves the vessels for
        # seconds; how often is the recording's own (focus_out: the share of holds out of focus; drawn when not given)
        from . import acq
        rng = np.random.default_rng([int(spec["seed"]), 6, int(spec["session"])])
        fd = {key: (tuple(x * f for x in v) if isinstance(v, tuple) else v * f) if key.endswith("_um") else v for key, v in acq.FOCUS_DEFAULT.items()}
        p_out = spec.get("focus_out")
        if p_out is None:
            p_out = acq.draw_focus_out(rng)
        fd.update(p_out=float(p_out)); fd.update(spec.get("focus") or {})
        return acq.focus_path(NF, float(spec["fps"]), base, rng, **fd)[0]
    raise ValueError("only the measured acquisition is drawn (spec acquisition='measured')")

class Session:
    """A window of a patient through one magnification level and ROI, with a camera and a moving eye.

    quality: 1 samples at the level's own pixels (2 or 4: half or quarter sampling, the same field in coarser pixels);
    a recording (prebuilt) is made at quality 1."""

    def __init__(self, patient, spec, quality=1):
        self.patient, self.spec, self.q = patient, dict(spec), int(quality)
        lv = level_of(spec)
        W0, H0 = ROIS[spec["roi"]] if isinstance(spec["roi"], str) else tuple(spec["roi"])
        q = self.q
        self.W0, self.H0 = W0, H0
        self.W, self.H = max(8, W0 // q), max(8, H0 // q)
        self.um = lv["um_per_px"] * W0 / self.W               # the same field on fewer pixels
        self.NF = frames_of(spec)
        self.fps = float(spec["fps"])
        exposure_s = min(float(spec["exposure_ms"]) * 1e-3, 0.98 / self.fps)
        gain_lin = 10 ** ((float(spec["gain_db"]) - REF_GAIN_DB) / 20.0)
        p0 = patient.scene
        # a patient's parameter set may carry its own optics at the reference level (point spread, defocus slope):
        # every level's numbers scale with them (G9: 0.9 px and 0.14, the ladder as written)
        k_psf = p0.optics.psf_sigma_px / REF_PSF
        k_slope = p0.optics.defocus_um_per_um / REF_SLOPE
        optics = dataclasses.replace(
            p0.optics, psf_sigma_px=max(k_psf * lv["psf_sigma_px"] * lv["um_per_px"] / self.um, 0.45), defocus_um_per_um=k_slope * lv["defocus_um_per_um"],
            fps=self.fps, exposure_s=exposure_s, gain_dn_per_e=p0.optics.gain_dn_per_e * gain_lin,
            gamma=float(spec.get("gamma", DEFAULT["gamma"])))
        self.scene = Scene(anatomy=dataclasses.replace(p0.anatomy, um_per_px=self.um), physiology=p0.physiology, optics=optics,
                           width_px=self.W, height_px=self.H, seed=patient.seed)
        self.exposure_scale = (exposure_s * 1e3 / REF_EXPOSURE_MS) * gain_lin * float(spec.get("illumination", 1.0))
        self.sag_focus_share = float(spec.get("sag_focus_share", DEFAULT["sag_focus_share"]))
        self.gain_db = float(spec["gain_db"])
        # the window of the patient's tissue
        x0d, x1d, y0d, y1d = patient.domain
        fw, fh = W0 * lv["um_per_px"], H0 * lv["um_per_px"]
        cx = 0.5 * (x0d + x1d) + float(spec["centre_um"][0])
        cy = 0.5 * (y0d + y1d) + float(spec["centre_um"][1])
        cx = float(np.clip(cx, x0d + fw / 2, x1d - fw / 2)) if fw < x1d - x0d else 0.5 * (x0d + x1d)
        cy = float(np.clip(cy, y0d + fh / 2, y1d - fh / 2)) if fh < y1d - y0d else 0.5 * (y0d + y1d)
        self.fov = (cx - fw / 2, cx + fw / 2, cy - fh / 2, cy + fh / 2)
        # the eye's motion, in this level's own pixels; the renderer at quality q sees it in its coarser pixels. A parameter
        # set can name its acquisition (the measured one keeps the path on the tissue around the field)
        if "acquisition" not in spec and (patient.info.get("params") or {}).get("acquisition"):
            spec = dict(spec, acquisition=patient.info["params"]["acquisition"])
            self.spec = dict(spec)
        if "level_dn" not in spec and (patient.info.get("params") or {}).get("level_dn"):      # the recording's mean level (video.run)
            spec = dict(spec, level_dn=patient.info["params"]["level_dn"])
            self.spec = dict(spec)
        around = max(min(self.fov[0] - x0d, x1d - self.fov[1], self.fov[2] - y0d, y1d - self.fov[3]), 0.0)
        around_xy = (max(min(self.fov[0] - x0d, x1d - self.fov[1]), 0.0), max(min(self.fov[2] - y0d, y1d - self.fov[3]), 0.0))
        self.path_full = session_path(spec, reach_um=(around,) + around_xy)
        self.path = dict(self.path_full, dx=self.path_full["dx"] / (self.um / lv["um_per_px"]), dy=self.path_full["dy"] / (self.um / lv["um_per_px"]))
        self.focus = session_focus(spec, p0.optics.focus_depth_um)
        reach = rawcam.reach_px(self.path_full, W0, H0) * lv["um_per_px"]
        self.reach_um = reach
        m = reach + 150.0
        b = patient.bbox
        ml = mr = mt = mb = m
        if spec.get("acquisition") == "measured":
            # a recording that drifts one way needs the tissue on that side only: the image moved by +dx shows tissue
            # further left, so each side's margin is the path's own extreme there (and the roll's reach at the corners)
            um_ = lv["um_per_px"]
            turn = float(np.abs(self.path_full["rotation"]).max()) * math.hypot(W0, H0) / 2 * um_ + 150.0
            dxs, dys = self.path_full["dx"] * um_, self.path_full["dy"] * um_
            if self.path_full.get("fine") is not None:
                dxs, dys = self.path_full["fine"]["dx"] * um_, self.path_full["fine"]["dy"] * um_
            ml, mr = max(float(dxs.max()), 0.0) + turn, max(float(-dxs.min()), 0.0) + turn
            mt, mb = max(float(dys.max()), 0.0) + turn, max(float(-dys.min()), 0.0) + turn
        keep = np.flatnonzero((b[:, 1] > self.fov[0] - ml) & (b[:, 0] < self.fov[1] + mr) & (b[:, 3] > self.fov[2] - mt) & (b[:, 2] < self.fov[3] + mb))
        self.edge_ids = keep
        net, flow = patient.net, patient.flow
        self.net = snet.Network(net.nodes, [net.edges[i] for i in keep], dict(net.boundary), net.domain, self.fov,
                                dict(net.vessel_names), dict(net.boundary_offset), dict(net.boundary_pressure))
        per_edge = {f.name: getattr(flow, f.name)[keep] for f in dataclasses.fields(flow)
                    if f.name in ("flow", "hd", "ht", "viscosity", "velocity", "rbc_velocity", "shear_rate", "length", "diameter")}
        self.flow = dataclasses.replace(flow, pulse=flow.pulse[:, keep], **per_edge)
        self.E = [patient.E[i] for i in keep]
        self.beyond_tissue = (self.fov[0] - reach < x0d or self.fov[1] + reach > x1d or self.fov[2] - reach < y0d or self.fov[3] + reach > y1d)

    # ------------------------------------------------------------------------------------------ shared pieces
    def set_texture(self, R):
        """Give a renderer the patient's texture over its canvas (the field plus the renderer's motion pad)."""
        h, w = R.shape
        pad = R.pad
        R.texture = np.ascontiguousarray(self.patient.texture_patch(self.fov[0] - pad * self.um, self.fov[2] - pad * self.um, self.um,
                                                                    (h + 2 * pad, w + 2 * pad)).astype(np.float32))

    def light_origin(self):
        """Row and column of the ROI in the sensor's frame (centred), in this session's pixels."""
        fh, fw = max(SENSOR[0] // self.q, self.H), max(SENSOR[1] // self.q, self.W)
        return (fh - self.H) // 2, (fw - self.W) // 2, fh, fw

    # ------------------------------------------------------------------------------------------ recording
    def prebuilt(self, burst_name):
        """What video.run needs to record this session at full quality (quality must be 1)."""
        assert self.q == 1, "a recording is made at the level's own sampling"
        return dict(scene=self.scene, net=self.net, E=self.E, info=self.patient.info, flow=self.flow, path=self.path_full,
                    focus=self.focus, texture=self.set_texture, exposure_scale=self.exposure_scale, gain_db=self.gain_db, level_dn=self.spec.get("level_dn"),
                    burst=burst_name, light_origin=self.light_origin()[:2], sag_focus_share=self.sag_focus_share)



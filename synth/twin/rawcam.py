"""What the camera records: the tissue's motion relative to a fixed camera over a session, the lids, and the
recorder's on-disk burst format.

camera_path draws the per-frame pose of the eye in camera pixels: fixational drift (synth's measured mean-reverting
walk, synth.camera.eye_motion), microsaccades, saccades, slow head translation and roll, and blinks (the eye rolls
up under the closing lid, Bell's phenomenon, and lands back with a small error). Lids gives what a blink covers:
the upper lid sweeps across the field with its dark margin and lashes, skin beyond. write_burst writes frames as the
LIMBUS recorder does (camera_recorder.TiffBurstWriter: frame_NNNNNN.tif, 12-bit DN right-aligned in uint16, the
frame's row as the TIFF description, manifest.json, frames.csv), so notebooks/foundation.py reads it unchanged.

Pose convention (synth.camera.Renderer.project): a point at reference pixel p (the camera's pixels with the eye at
zero pose) is seen in frame k at R(rotation_k) (p - c) + c + (dx_k, dy_k), c the frame centre."""
import json, math, os
from datetime import datetime, timedelta, timezone
import numpy as np
from .. import camera

CAMERA_DEFAULT = dict(
    step_px=3.3,                   # fixational walk (with the microsaccades: median step 3.7 px, p90 7.3; a real burst: 3.6, 7.2)
    hold_px=25.0,                  # the drift's reversion scale about the current fixation target (px)
    bound_px=60.0,                 # beyond this from the centre, saccades turn back towards it (corrective)
    microsaccade_rate_hz=1.3,      # [Cherici2012]; the real burst's step tail (11 of 135 steps > 8 px) needs ~1.5 Hz
    microsaccade_px=(10.0, 3.0),   # amplitude mean, SD (px); towards the fixation centre, as they correct the drift
    saccade_rate_hz=0.46,          # synth's measured rate; real burst: one 79-113 px saccade in 4.3 s
    saccade_px=(40.0, 130.0),
    head_px=54.0,                  # head translation on a chin rest: 176 µm SD over 5 s [Felder2016] (synth.gaze.Oculomotor)
    head_tau_s=2.0,                # its correlation time (synth.gaze, assumed); with the walk, the longest fixation of a
                                   # 140-frame burst moves median 52 px from its middle frame (a real burst: 57)
    roll_deg=0.3,                  # slow head roll, SD (deg)
    roll_tau_s=8.0,
    blink_rate_per_min=14.0,       # [Doughty2001], synth.gaze.Oculomotor
    blink_duration_s=0.3,          # closing, closed, reopening (synth.gaze)
    bell_px=100.0,                 # the eye's excursion under the closed lid (px, upwards in the lid's frame)
    landing_px=8.0,                # SD of where the eye lands after a blink, relative to before it
    lid_margin_um=600.0,           # dark lid margin and lashes (synth.gaze.Oculomotor.lid_margin_um)
    first_blink_s=None,            # time of the first blink (None: drawn; a burst of a few seconds often has none)
)


def _blink_closing(phase):
    """How far the lids are closed (0..1) at a phase 0..1 of a blink: fast closing, a short closed spell, slower
    reopening (synth.gaze.Patient._blinks)."""
    ph = np.asarray(phase, float)
    return np.where(ph < 0.4, np.minimum(ph / 0.25, 1.0), np.maximum(0.0, 1.0 - (ph - 0.4) / 0.6))


def reach_px(path, W, H):
    """Largest distance (px) the pose carries the tissue at the frame's corners."""
    return float(np.hypot(path["dx"], path["dy"]).max() + np.abs(path["rotation"]).max() * math.hypot(W, H) / 2)


class Lids:
    """The upper lid's cover of each frame during blinks: an edge at lid_angle sweeping down across the field
    with blink closure (shut: the whole field covered), a soft 25 µm edge, the dark margin and lashes, skin beyond
    (brightness and texture as synth.gaze._LidOccluder)."""

    def __init__(self, scene, path, rng):
        h, w = scene.height_px, scene.width_px
        self.um = scene.anatomy.um_per_px
        self.path = path
        a = path["lid_angle"]
        self.n = np.array([-math.sin(a), math.cos(a)])                    # down, into the field from the upper lid
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        s = (xx - w / 2) * self.n[0] + (yy - h / 2) * self.n[1]
        self.s = s
        self.span = (s.min(), s.max())
        self.margin_px = path["config"]["lid_margin_um"] / self.um
        pad = int(np.ceil(self.span[1] - self.span[0] + 2 * self.margin_px)) + 8
        self.skin = 1.12 * np.exp(0.6 * camera.texture_field((h + 2 * pad, w + 2 * pad), scene, rng))
        self.pad = pad
        self.share = np.zeros(len(path["blink"]))

    def __call__(self, k):
        c = float(self.path["blink"][k])
        if c <= 0:
            return None, None
        lo, hi = self.span
        edge = (lo - self.margin_px - 4) + c * (hi - lo + self.margin_px + 8)  # shut: beyond the far side
        depth = (edge - self.s) * self.um                                     # µm under the lid
        mask = np.clip(0.5 + depth / 50.0, 0, 1).astype(np.float32)
        dark = 1.0 - 0.75 * np.exp(-np.clip(depth, 0, None) / (0.35 * self.path["config"]["lid_margin_um"]))
        h, w = self.s.shape
        off = int(round(edge - lo))                                           # the skin moves with the lid
        oy, ox = int(round(self.pad - off * self.n[1])), int(round(self.pad - off * self.n[0]))
        oy, ox = int(np.clip(oy, 0, 2 * self.pad)), int(np.clip(ox, 0, 2 * self.pad))
        lid = (self.skin[oy:oy + h, ox:ox + w] * dark).astype(np.float32)
        self.share[k] = float(mask.mean())
        return mask, lid


class BurstWriter:
    """Writes frames one at a time as the LIMBUS recorder does (camera_recorder.TiffBurstWriter: frame_NNNNNN.tif with
    12-bit DN right-aligned in uint16 and the frame's row as the TIFF description; manifest.json and frames.csv on
    close), so that a long or large recording need not be held in memory."""

    def __init__(self, folder, scene, gain_db=20.4, start_utc=None, extra=None):
        os.makedirs(folder, exist_ok=True)
        for f in os.listdir(folder):
            if (f.startswith("frame_") and f.endswith(".tif")) or f in ("manifest.json", "frames.csv"):
                os.remove(os.path.join(folder, f))
        self.folder, self.scene, self.gain, self.extra = folder, scene, float(gain_db), extra
        self.start = start_utc or datetime(2026, 11, 26, 12, 0, 0, tzinfo=timezone.utc)
        self.rows = []
        self.shape = None

    def add(self, frame):
        import tifffile
        o = self.scene.optics
        k = len(self.rows)
        period = 1.0 / o.fps
        row = dict(camera_timestamp_ns=int(round(k * period * 1e9)), exposure_us=round(o.exposure_s * 1e6, 1), gain=self.gain,
                   camera_counter=k, index=k, host_time_utc=(self.start + timedelta(seconds=k * period)).isoformat(),
                   host_monotonic_s=round(1000.0 + k * period, 6))
        name = f"frame_{k:06d}.tif"
        tifffile.imwrite(os.path.join(self.folder, name), np.asarray(frame, np.uint16), photometric="minisblack", description=json.dumps(row))
        row["filename"] = name
        self.rows.append(row)
        self.shape = frame.shape

    def close(self):
        import csv
        o = self.scene.optics
        N = len(self.rows)
        H, W = self.shape if self.shape is not None else (self.scene.height_px, self.scene.width_px)
        period = 1.0 / o.fps
        if self.rows:
            with open(os.path.join(self.folder, "frames.csv"), "w", newline="", encoding="utf-8") as fh:
                wr = csv.DictWriter(fh, fieldnames=list(self.rows[0]))
                wr.writeheader(); wr.writerows(self.rows)
        state = {"exposure_us": round(o.exposure_s * 1e6, 1), "gain": self.gain, "black_level": 0.0, "gamma": o.gamma,
                 "resulting_fps": o.fps, "exposure_auto": "Off", "gain_auto": "Off"}
        manifest = {
            "camera": {"model": "synthetic (hyperspline twin)", "serial": f"seed-{self.scene.seed}", "vendor": "synthetic"},
            "acquisition_requested": {"pixel_format": "Mono12", "bit_depth": 12, "width": W, "height": H,
                                      "requested_fps": round(o.fps, 4), "auto_brightness_enabled": False,
                                      "per_frame_chunks": ["Timestamp", "ExposureTime", "Gain", "CounterValue"]},
            "software": {"application": "hyperspline twin (synthetic recording)"},
            "frame_bytes": int(W * H * 2),
            "camera_state_at_start": state, "camera_state_at_end": state,
            "capture": {"started_utc": self.start.isoformat(), "finished_utc": (self.start + timedelta(seconds=N * period)).isoformat(),
                        "frames_offered": N, "frames_written": N, "frames_dropped": 0, "span_s": round(max(N - 1, 0) * period, 6),
                        "effective_fps": round(o.fps, 3), "write_errors": []},
            "pixel_values": {"dtype": "uint16", "bit_depth": 12, "alignment": "right", "max_value": 4095,
                             "note": "sensor DN as read out, not rescaled to the 16-bit range"},
        }
        if self.extra:
            manifest["synthetic"] = self.extra
        with open(os.path.join(self.folder, "manifest.json"), "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=1)
        return self.folder



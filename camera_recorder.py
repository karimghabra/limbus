#!/usr/bin/env python3
"""
Camera Video Recorder
A simple GUI for previewing and recording video from industrial cameras.

Supports:
  - Basler cameras via pylon/pypylon (e.g. ace acA1300-200um)
  - UVC/V4L2 cameras (e.g. The Imaging Source DMK 33UX250)

Preview + one-click recording to .mp4 (H.264 via ffmpeg).
"""

import os
import re
import bisect
import csv
import sys
import glob
import json
import time
import queue
import shutil
import platform
import ctypes
import threading
import traceback
import subprocess
import collections
from datetime import datetime, timezone

import numpy as np
import cv2
from PyQt5 import QtCore, QtGui, QtWidgets

import foot_pedal

try:
    import tifffile
    HAVE_TIFFFILE = True
except ImportError:
    HAVE_TIFFFILE = False

import maptab  # noqa: E402  the patient session and the Map tab (limbusmap)
import analysistab  # noqa: E402  the Analysis tab, and the Review tab's vessel network (limbusmap)
from tutorial import practice  # noqa: E402  the tutorial's practice folder and stand-in camera
from tutorial.tour import Tour  # noqa: E402  the guided tutorial

# The pylon installer sets GENICAM_GENTL64_PATH so every process loads its
# GenTL producers, including one for CoaXPress frame grabbers. That DLL needs
# a newer MSVC C++ runtime than the one PyQt5 has already loaded by the time
# we get here (msvcp140 14.26), and it crashes with an access violation during
# camera enumeration, so the app never shows a window. pypylon brings its own
# USB/GigE transport layers and needs none of these, so ignore the variable in
# this process only — pylon Viewer and other tools still see it.
os.environ.pop("GENICAM_GENTL64_PATH", None)

try:
    from pypylon import pylon
    HAVE_PYLON = True
except ImportError:
    HAVE_PYLON = False

try:
    import gi
    gi.require_version("Aravis", "0.8")
    from gi.repository import Aravis
    HAVE_ARAVIS = True
except (ImportError, ValueError):
    HAVE_ARAVIS = False

def _pylon_version():
    """pylon runtime version, for the burst manifest."""
    if not HAVE_PYLON:
        return None
    try:
        return pylon.GetPylonVersionString()
    except Exception:
        return None


APP_DIR = os.path.dirname(os.path.abspath(__file__))


def _read_build_info():
    """The installer's build_info.json, written next to this file by
    installer/build_bundle.py (version, commit, packages); None in a checkout."""
    try:
        with open(os.path.join(APP_DIR, "build_info.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


BUILD_INFO = _read_build_info()
INSTALLED = BUILD_INFO is not None
APP_TITLE = ("Camera Video Recorder" if not INSTALLED
             else f"Camera Video Recorder — LIMBUS {BUILD_INFO.get('version', '')}")
ICON_PATH = os.path.join(APP_DIR, "assets", "limbus.ico")
# the taskbar groups the app's windows, and its pinned shortcut, by this:
# the same ID as the installer's shortcuts (installer/limbus.iss)
APP_USER_MODEL_ID = "LIMBUS.CameraRecorder"
# without a console (pythonw, as the Start-menu shortcut runs it) errors go here
LOG_PATH = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"),
                        "LIMBUS", "limbus.log")


def default_output_dir():
    """Where captures go until the user picks a folder: $LIMBUS_RECORDINGS if
    set; in a checkout, recordings/ beside this file; installed, Documents\\
    LIMBUS\\recordings — never the program folder, which an upgrade or an
    uninstall replaces."""
    if os.environ.get("LIMBUS_RECORDINGS"):
        return os.path.abspath(os.environ["LIMBUS_RECORDINGS"])
    if not INSTALLED:
        return os.path.join(APP_DIR, "recordings")
    docs = QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.DocumentsLocation)
    return os.path.normpath(os.path.join(docs or os.path.expanduser("~"), "LIMBUS", "recordings"))


DEFAULT_OUTPUT_DIR = default_output_dir()


def find_ffmpeg():
    """The ffmpeg to encode with: $LIMBUS_FFMPEG if set; installed, the static
    build the installer ships (imageio-ffmpeg's, which has H.264, 12-bit HEVC
    and FFV1) ahead of any on PATH; in a checkout, PATH first. None if there
    is neither."""
    if os.environ.get("LIMBUS_FFMPEG"):
        return os.environ["LIMBUS_FFMPEG"]

    def shipped():
        try:
            import imageio_ffmpeg
            return imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            return None

    def on_path():
        return shutil.which("ffmpeg")

    for find in ((shipped, on_path) if INSTALLED else (on_path, shipped)):
        path = find()
        if path:
            return path
    return None


FFMPEG = find_ffmpeg()
# ffmpeg is a console program: started from pythonw, which has no console to
# share, each run would otherwise open a console window over the app
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

PREVIEW_MAX_FPS = 30.0  # don't push preview frames to the GUI faster than this
PREVIEW_MAX_WIDTH = 1280  # downscale bigger frames before handing to the GUI
DEFAULT_FPS = 30.0


# Raw pixel data this machine can push through the H.264 encoder per second.
#
# Re-measure with benchmarks/bench_encoder.py after moving to new hardware —
# this number drives the default frame rate and the "can't keep up" warning,
# so a stale value silently caps recording.
#
# Raspberry Pi 5: 70 MB/s (1928x1208 8-bit at 30 fps, 12-bit at 14.5 fps).
# Intel i7-10810U (6C/12T), 1928x1208 12-bit, realistic noisy vessel imagery,
# 30 s sustained runs with "-threads 3": 402 MB/s at gain 0, 427 MB/s at
# 12 dB gain (86-92 fps). Set below the measured minimum for headroom, since
# a busy machine and hotter silicon both encode slower.
ENCODER_THROUGHPUT_MBS = 380.0


# Sensor readout timing, measured on the acA1920-40um: the frame period is
# a fixed overhead plus a cost per row, and rows are the only lever on frame
# rate (packing, binning and a narrower ROI were each measured to change
# nothing). {bits: (overhead_s, seconds_per_row)}.
#   12-bit: 1.003 ms + 25.05 us/row  -> 32 fps at 1200 rows, 399 at 60
#    8-bit: 0.777 ms + 19.39 us/row  -> 41 fps at 1200 rows, 515 at 60
# Used only to suggest a row count for a target rate; the camera is then
# asked what it can really do.
READOUT_MODEL = {12: (1.003e-3, 25.05e-6), 8: (0.777e-3, 19.39e-6)}


def rows_for_fps(target_fps, bit_depth=12):
    """Roughly how many rows fit inside the frame period of target_fps."""
    overhead, per_row = READOUT_MODEL[8 if bit_depth <= 8 else 12]
    rows = (1.0 / max(target_fps, 0.001) - overhead) / per_row
    return max(1, int(rows))


def encoder_limit_fps(width, height, bytes_per_px=1, throughput_mbs=None):
    """Frame rate above which recording starts dropping frames. Codecs differ
    widely — lossless FFV1 and 12-bit HEVC are far slower than H.264 — so the
    caller passes the throughput of the codec actually selected."""
    frame_mb = width * height * bytes_per_px / 1e6
    mbs = throughput_mbs or ENCODER_THROUGHPUT_MBS
    return mbs / frame_mb if frame_mb else 1e6


def default_fps_for(width, height, bytes_per_px=1):
    """Default frame rate: the usual 30 fps, unless the encoder can't
    sustain it at this resolution and bit depth."""
    return min(DEFAULT_FPS, encoder_limit_fps(width, height, bytes_per_px))


# Video codecs. H.264 is the compatible default but caps at 10 bits here —
# libx264 accepts a 12-bit request and silently writes 10 — so two 12-bit
# capable options are offered alongside it. "throughput_mbs" is the raw pixel
# rate each sustains on this machine (see benchmarks/bench_codecs.py).
VIDEO_CODECS = {
    "h264": {
        "label": "H.264",
        "ext": ".mp4",
        "args": ["-c:v", "libx264", "-preset", "ultrafast"],
        "formats": {"mono16": "yuv420p10le", "mono8": "yuv420p",
                    "color": "yuv420p"},
        "bits": 10,
        # 3 threads leaves cores for the grab loop and GUI, and is already
        # ~113 fps at 1928x1208 16-bit — far more than any rate this camera
        # can produce, so there is nothing to gain from taking more
        "threads": "3",
        "throughput_mbs": 380.0,
    },
    "hevc12": {
        "label": "HEVC 12-bit",
        "ext": ".mkv",
        # x265 manages its own thread pool and ignores -threads, so it runs
        # ~9 threads regardless; measured 209-212 MB/s either way
        "args": ["-c:v", "libx265", "-preset", "ultrafast",
                 "-x265-params", "log-level=none"],
        "formats": {"mono16": "gray12le", "mono8": "gray",
                    "color": "yuv420p12le"},
        "bits": 12,
        "threads": "0",
        "throughput_mbs": 190.0,
    },
    "ffv1": {
        "label": "FFV1 lossless",
        "ext": ".mkv",
        # FFV1 parallelises across slices, so slice count is what decides
        # whether it keeps up: measured 9.9 fps at 4 slices/3 threads versus
        # 22.1 at 12 slices/all threads. More slices than 12 got no faster.
        # slicecrc adds per-slice checksums, so corruption is detectable.
        "args": ["-c:v", "ffv1", "-level", "3", "-g", "1", "-slices", "12",
                 "-slicecrc", "1"],
        "formats": {"mono16": "gray16le", "mono8": "gray", "color": "bgr0"},
        "bits": 16,
        "lossless": True,
        "threads": "0",
        "throughput_mbs": 90.0,
    },
}

# Recording quality presets. "maxrate" caps the bitrate — noisy high-gain
# footage is incompressible, so capped presets trade visible quality for
# predictable file sizes. The 12-bit presets keep all of the camera's bits;
# H.264 keeps 10 of them.
QUALITY_PRESETS = (
    ("High quality (10-bit)", {"crf": 20, "maxrate": None}),
    ("Balanced (10-bit)", {"crf": 23, "maxrate": "60M"}),
    ("Compact files (10-bit)", {"crf": 26, "maxrate": "20M"}),
    ("12-bit HEVC", {"crf": 20, "maxrate": None, "codec": "hevc12"}),
    ("12-bit lossless (FFV1)", {"codec": "ffv1"}),
)


def codec_for(quality):
    return VIDEO_CODECS[(quality or {}).get("codec", "h264")]


def video_extension(quality):
    return codec_for(quality)["ext"]

MIN_FREE_BYTES = 500e6  # auto-stop recording below this much free disk

# TIFF burst capture. Frames buffer in memory while writer threads save them,
# so a brief disk stall costs RAM rather than frames. Two threads saturate an
# NVMe SSD at these frame sizes; more only adds contention with the grab loop.
BURST_QUEUE_BYTES = 480e6
BURST_WRITER_THREADS = 2
DEFAULT_BURST_FRAMES = 200

# How often the GUI re-reads live camera values (exposure, gain, temperature).
# Every frame would mean a register read over USB per frame; twice a second is
# enough to watch auto-exposure adapt without stealing grab bandwidth.
STATUS_POLL_SECS = 0.5

# How often to re-measure the frame rate ceiling while idle. It moves with
# exposure — including exposure auto-mode chooses on its own — so a value
# measured once at connect time goes stale. Measuring briefly perturbs the
# requested rate, so it is never done while recording or bursting.
CEILING_REMEASURE_SECS = 2.0

# Press-and-hold recording: releasing the Record button after at least this
# long ends the clip. A quicker tap latches instead, so the recording keeps
# running until the button is tapped again.
HOLD_TO_RECORD_SECS = 0.4

# /dev/video* devices with these in their driver name are Raspberry Pi
# internals (codecs, ISP blocks), not cameras
V4L2_IGNORE = ("bcm2835", "rpivid", "pispbe", "rp1-cfe", "hevc", "codec",
               "isp", "v4l2loopback")


# ----------------------------------------------------------------------------
# camera discovery
# ----------------------------------------------------------------------------

def list_cameras():
    """Return a list of camera descriptors: {'type', 'label', ...}."""
    cams = []
    if HAVE_PYLON:
        try:
            for d in pylon.TlFactory.GetInstance().EnumerateDevices():
                cams.append({
                    "type": "pylon",
                    "serial": d.GetSerialNumber(),
                    "label": f"{d.GetModelName()} (Basler)",
                })
        except Exception:
            pass
    if HAVE_ARAVIS:
        try:
            Aravis.update_device_list()
            for i in range(Aravis.get_n_devices()):
                vendor = Aravis.get_device_vendor(i) or ""
                # Basler cameras are handled by the pylon backend above
                if HAVE_PYLON and "basler" in vendor.lower():
                    continue
                cams.append({
                    "type": "aravis",
                    "id": Aravis.get_device_id(i),
                    "label": f"{Aravis.get_device_model(i)} (USB3 Vision)",
                })
        except Exception:
            pass
    for dev in sorted(glob.glob("/dev/video*"),
                      key=lambda p: int(re.sub(r"\D", "", p) or 0)):
        name = v4l2_device_name(dev)
        if not name or any(x in name.lower() for x in V4L2_IGNORE):
            continue
        if not v4l2_list_formats(dev):
            continue  # no capture formats -> not a usable camera
        cams.append({
            "type": "v4l2",
            "dev": dev,
            "label": f"{name} ({dev})",
        })
    return cams


def v4l2_device_name(dev):
    node = os.path.basename(dev)
    try:
        with open(f"/sys/class/video4linux/{node}/name") as f:
            return f.read().strip()
    except OSError:
        return None


def _v4l2_ctl(dev, *args):
    try:
        out = subprocess.run(
            ["v4l2-ctl", "-d", dev, *args],
            capture_output=True, text=True, timeout=10)
        return out.stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def v4l2_list_formats(dev):
    """Parse `v4l2-ctl --list-formats-ext` into
    {fourcc: {(w, h): [fps, ...]}}."""
    out = _v4l2_ctl(dev, "--list-formats-ext")
    formats = {}
    fourcc = size = None
    for line in out.splitlines():
        m = re.search(r"\[\d+\]: '(\S+)\s?'", line)
        if m:
            fourcc = m.group(1)
            formats[fourcc] = {}
            continue
        m = re.search(r"Size: \w+ (\d+)x(\d+)", line)
        if m and fourcc:
            size = (int(m.group(1)), int(m.group(2)))
            formats[fourcc][size] = []
            continue
        m = re.search(r"\(([\d.]+) fps\)", line)
        if m and fourcc and size:
            formats[fourcc][size].append(float(m.group(1)))
    return {f: s for f, s in formats.items() if s}


def v4l2_controls(dev):
    """Parse `v4l2-ctl -l` into {name: {'min':, 'max':, 'value':, ...}}."""
    controls = {}
    for line in _v4l2_ctl(dev, "-l").splitlines():
        m = re.match(r"\s*(\w+)\s+0x\w+\s+\((int|menu|bool)\)\s*:\s*(.*)",
                     line)
        if not m:
            continue
        name, ctype, rest = m.groups()
        info = {"type": ctype}
        for k, v in re.findall(r"(\w+)=(-?\d+)", rest):
            info[k] = int(v)
        controls[name] = info
    return controls


def _first_key(d, *names):
    for n in names:
        if n in d:
            return n
    return None


# ----------------------------------------------------------------------------
# video writer: pipes raw frames into ffmpeg, which encodes H.264 mp4
# ----------------------------------------------------------------------------

class VideoWriter:
    def __init__(self, path, width, height, fps, is_color, quality=None,
                 bit16=False):
        self.path = path
        self.width = width
        self.height = height
        self.fps = fps
        self.frames_written = 0
        self.frames_dropped = 0
        self.t_first = None
        self.t_last = None
        quality = quality or QUALITY_PRESETS[0][1]
        self.codec = codec_for(quality)
        if bit16:
            pix_fmt = "gray16le"
            out_fmt = self.codec["formats"]["mono16"]
        else:
            pix_fmt = "bgr24" if is_color else "gray"
            out_fmt = self.codec["formats"]["color" if is_color else "mono8"]
        frame_bytes = width * height * (3 if is_color else (2 if bit16 else 1))
        # NOTE: no "-movflags +faststart" — it rewrites the whole file when
        # encoding finishes, which takes minutes for GB-sized recordings on
        # an SD card (and a truncated rewrite corrupts the file)
        cmd = [
            FFMPEG or "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", pix_fmt,
            "-s", f"{width}x{height}", "-r", f"{fps:.3f}", "-i", "-",
            # H.264 is capped to leave CPU for the grab loop and GUI; the
            # slower 12-bit codecs need every core to stand a chance
            "-threads", self.codec.get("threads", "3"),
            *self.codec["args"],
        ]
        if "crf" in quality and not self.codec.get("lossless"):
            cmd += ["-crf", str(quality["crf"])]
        if quality.get("maxrate") and not self.codec.get("lossless"):
            cmd += ["-maxrate", quality["maxrate"], "-bufsize", "60M"]
        cmd += ["-pix_fmt", out_fmt, path]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                     stderr=subprocess.PIPE,
                                     creationflags=NO_WINDOW)
        # cap buffered frames by memory, not count (~240 MB)
        self.queue = queue.Queue(
            maxsize=max(30, int(240e6 // frame_bytes)))
        self.thread = threading.Thread(target=self._drain, daemon=True)
        self.thread.start()

    def _drain(self):
        while True:
            frame = self.queue.get()
            if frame is None:
                break
            try:
                self.proc.stdin.write(frame.tobytes())
                self.frames_written += 1
            except (BrokenPipeError, ValueError):
                break

    def write(self, frame):
        try:
            self.queue.put_nowait(frame)
        except queue.Full:
            self.frames_dropped += 1
            return
        now = time.monotonic()
        if self.t_first is None:
            self.t_first = now
        self.t_last = now

    def close(self):
        # draining buffered frames and finalizing a large file can take a
        # while — never kill ffmpeg early, that corrupts the recording
        self.queue.put(None)
        self.thread.join(timeout=600)
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=600)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        err = b""
        if self.proc.stderr:
            try:
                err = self.proc.stderr.read()
            except Exception:
                pass
        self._fix_frame_rate()
        return err.decode(errors="replace").strip()

    def _fix_frame_rate(self):
        """If frames arrived slower than the declared rate (encoder or
        exposure limited), re-stamp the file so it plays at true speed."""
        if self.frames_written < 8 or not self.t_first:
            return
        duration = self.t_last - self.t_first
        if duration <= 0.5:
            return
        actual = (self.frames_written - 1) / duration
        if abs(actual - self.fps) / self.fps <= 0.05:
            return
        tmp = self.path + ".tmp" + os.path.splitext(self.path)[1]
        # Rescale the timestamps rather than unwrapping the bitstream: this
        # works for any codec and container, where the old extract-to-raw-
        # H.264 trick would have mangled FFV1 or HEVC in Matroska.
        ratio = self.fps / actual
        try:
            subprocess.run([FFMPEG or "ffmpeg", "-hide_banner", "-loglevel", "error",
                            "-y", "-itsscale", f"{ratio:.6f}",
                            "-i", self.path, "-c", "copy", tmp],
                           check=True, timeout=600, creationflags=NO_WINDOW)
            os.replace(tmp, self.path)
        except Exception:
            pass  # keep the original file rather than fail the recording
        finally:
            try:
                os.remove(tmp)
            except OSError:
                pass


# ----------------------------------------------------------------------------
# TIFF burst writer: saves every frame losslessly, with the metadata needed
# to reproduce the capture
# ----------------------------------------------------------------------------

class TiffBurstWriter:
    """Saves a burst of frames as individual 16-bit TIFFs.

    Frames pass through a bounded queue drained by writer threads, so a slow
    disk costs dropped frames (counted, as in VideoWriter) rather than
    stalling the grab loop and distorting the timing of the whole burst.

    Written next to the images:
      manifest.json - camera, acquisition and software settings for the burst
      frames.csv    - one row per frame with its timestamps, exposure and
                      gain, so auto-mode adaptation can be reconstructed
                      frame by frame afterwards

    Unlike the video path, nothing here is lossy: all 12 bits survive.
    """

    def __init__(self, directory, static_meta, bit_depth=12,
                 n_threads=BURST_WRITER_THREADS):
        if not HAVE_TIFFFILE:
            raise RuntimeError(
                "TIFF bursts need the tifffile package (pip install tifffile).")
        self.dir = directory
        os.makedirs(directory, exist_ok=True)
        self.static = dict(static_meta)
        self.bit_depth = int(bit_depth or 16)
        # The pylon converter MSB-aligns high-bit-depth formats, i.e. puts the
        # camera's 12 bits at the top of a 16-bit word (values x16). Shift
        # them back so the TIFF holds true sensor DN — what analysis code and
        # ImageJ measurements expect. Only 16-bit frames are aligned this way:
        # Mono8 arrives as plain 8-bit and must never be shifted, or every
        # pixel becomes zero.
        self.shift = max(0, 16 - self.bit_depth) if self.bit_depth > 8 else 0
        self.dtype = None       # recorded from the frames actually written
        self.frames_written = 0
        self.frames_dropped = 0
        self.rows = []
        self.errors = []
        self.t_first = None
        self.t_last = None
        self.started_utc = datetime.now(timezone.utc)
        self._offered = 0
        self._lock = threading.Lock()
        frame_bytes = max(1, int(static_meta.get("frame_bytes", 4658048)))
        self.queue = queue.Queue(
            maxsize=max(8, int(BURST_QUEUE_BYTES // frame_bytes)))
        self.threads = [threading.Thread(target=self._drain, daemon=True)
                        for _ in range(max(1, n_threads))]
        for t in self.threads:
            t.start()

    def _drain(self):
        while True:
            item = self.queue.get()
            if item is None:
                return
            index, frame, row = item
            name = f"frame_{index:06d}.tif"
            try:
                if self.shift and frame.dtype == np.uint16:
                    frame = frame >> self.shift
                self.dtype = self.dtype or frame.dtype.name
                tifffile.imwrite(os.path.join(self.dir, name), frame,
                                 photometric="minisblack",
                                 description=json.dumps(row, default=str))
            except Exception as exc:
                with self._lock:
                    self.errors.append(f"{name}: {exc}")
                continue
            row["filename"] = name
            with self._lock:
                self.frames_written += 1
                self.rows.append(row)

    def write(self, frame, meta=None):
        """Queue one frame. Returns False if it had to be dropped."""
        now = time.monotonic()
        index = self._offered
        self._offered += 1
        row = dict(meta or {})
        row["index"] = index
        row["host_time_utc"] = datetime.now(timezone.utc).isoformat()
        row["host_monotonic_s"] = round(now, 6)
        try:
            self.queue.put_nowait((index, frame, row))
        except queue.Full:
            self.frames_dropped += 1
            return False
        if self.t_first is None:
            self.t_first = now
        self.t_last = now
        return True

    @property
    def frames_offered(self):
        return self._offered

    def close(self):
        """Finish writing, then save manifest.json and frames.csv."""
        for _ in self.threads:
            self.queue.put(None)
        for t in self.threads:
            t.join(timeout=600)
        span = (self.t_last - self.t_first) if self.t_first else 0.0
        effective = (self.frames_written - 1) / span if span > 0 else 0.0
        # keys starting with "_" are internal bookkeeping, not metadata
        manifest = {k: v for k, v in self.static.items()
                    if not k.startswith("_")}
        manifest["capture"] = {
            "started_utc": self.started_utc.isoformat(),
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "frames_offered": self._offered,
            "frames_written": self.frames_written,
            "frames_dropped": self.frames_dropped,
            "span_s": round(span, 6),
            "effective_fps": round(effective, 3),
            "write_errors": self.errors,
        }
        manifest["pixel_values"] = {
            "dtype": self.dtype or ("uint8" if self.bit_depth <= 8 else "uint16"),
            "bit_depth": self.bit_depth,
            "alignment": "right",
            "max_value": (1 << self.bit_depth) - 1,
            "note": "sensor DN as read out, not rescaled to the 16-bit range",
        }
        try:
            with open(os.path.join(self.dir, "manifest.json"), "w",
                      encoding="utf-8") as f:
                json.dump(manifest, f, indent=2, default=str)
        except OSError as exc:
            self.errors.append(f"manifest.json: {exc}")
        self._write_csv()
        return self.frames_written, self.frames_dropped

    def _write_csv(self):
        rows = sorted(self.rows, key=lambda r: r["index"])
        if not rows:
            return
        columns = []
        for row in rows:
            for key in row:
                if key not in columns:
                    columns.append(key)
        try:
            with open(os.path.join(self.dir, "frames.csv"), "w", newline="",
                      encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)
        except OSError as exc:
            self.errors.append(f"frames.csv: {exc}")


# ----------------------------------------------------------------------------
# Basler (pylon) backend
# ----------------------------------------------------------------------------

def _node(cam, *names):
    for n in names:
        if hasattr(cam, n):
            node = getattr(cam, n)
            try:
                if node.IsReadable() or node.IsWritable():
                    return node
            except Exception:
                continue
    return None


def clamp_to_node(node, value):
    try:
        return min(max(value, node.Min), node.Max)
    except Exception:
        return value


def pixel_format_bits(fmt):
    """Bits per pixel of a GenICam mono format name: 'Mono12p' -> 12."""
    m = re.search(r"(\d+)", fmt or "")
    return int(m.group(1)) if m else 8


class PylonCamera:
    """Basler camera via pypylon."""

    def __init__(self, serial=None, want12=False, pixel_format=None,
                 roi=None):
        self.serial = serial
        self.want12 = want12
        self.pixel_format = pixel_format   # explicit choice, else auto-pick
        self.roi = roi                     # (width, height), centered
        self.cam = None
        self.converter = None
        self.is_color = False
        self.bit16 = False
        self.bit_depth = 8
        self.chunks = []
        self.frame_meta = {}
        self.frames_incomplete = 0
        self.max_fps = None     # measured ceiling for the current ROI/format

    def _n(self, *names):
        return _node(self.cam, *names)

    def _set_auto_exposure_limit(self, fps):
        node = self._n("AutoExposureTimeUpperLimit",
                       "AutoExposureTimeUpperLimitAbs")
        if node is not None:
            node.Value = clamp_to_node(node, 0.95e6 / fps)

    def open(self):
        tlf = pylon.TlFactory.GetInstance()
        device = None
        for d in tlf.EnumerateDevices():
            if self.serial in (None, d.GetSerialNumber()):
                device = d
                break
        if device is None:
            raise RuntimeError("Basler camera not found.")
        cam = self.cam = pylon.InstantCamera(tlf.CreateDevice(device))
        cam.Open()
        cam.MaxNumBuffer.Value = 32

        # Start from factory defaults so leftover settings from other tools
        # (e.g. Pylon Viewer) don't surprise us.
        try:
            cam.UserSetSelector.Value = "Default"
            cam.UserSetLoad.Execute()
        except Exception:
            pass
        # The factory ROI is the sensor's *specified* imaging area (e.g.
        # 1920x1200 of a 1936x1216 sensor); the surplus rows and columns are
        # border/dark pixels. Remember it as "full frame" — note Width.Max is
        # relative to the current OffsetX, so it is not a safe stand-in.
        default_roi = (cam.Width.Value, cam.Height.Value)
        fmts = list(cam.PixelFormat.Symbolics)
        if self.pixel_format in fmts:
            cam.PixelFormat.Value = self.pixel_format
        else:
            order = ("Mono8", "BGR8", "RGB8", "BayerRG8", "BayerBG8",
                     "BayerGR8", "BayerGB8", "YCbCr422_8")
            if self.want12:
                # prefer unpacked high bit depth; packed (…p) formats need
                # extra unpacking work, and on this sensor they read out no
                # faster — 12-bit frame rate is limited by row readout time,
                # not by how many bytes cross the bus
                order = ("Mono16", "Mono12", "Mono10") + order
            for fmt in order:
                if fmt in fmts:
                    cam.PixelFormat.Value = fmt
                    break
        pixfmt = cam.PixelFormat.Value
        self.is_color = not pixfmt.startswith("Mono")
        self.bit16 = pixfmt in ("Mono16", "Mono12", "Mono12p", "Mono10",
                                "Mono10p")
        self.bit_depth = pixel_format_bits(pixfmt)

        # ROI after the pixel format: the allowed maxima can depend on it
        self._apply_roi(*(self.roi or default_roi))
        self.default_roi = default_roi

        exp = self._n("ExposureTime", "ExposureTimeAbs")
        if exp is not None:
            exp.Value = clamp_to_node(exp, 10000.0)  # 10 ms

        try:
            cam.AcquisitionFrameRateEnable.Value = True
        except Exception:
            pass
        fpsn = self._n("AcquisitionFrameRate", "AcquisitionFrameRateAbs")
        if fpsn is not None:
            fpsn.Value = clamp_to_node(fpsn, default_fps_for(
                cam.Width.Value, cam.Height.Value, 2 if self.bit16 else 1))

        # Auto brightness on by default: exposure (capped so it can't lower
        # the fps) plus gain once exposure maxes out.
        auto = False
        try:
            self._set_auto_exposure_limit(fpsn.Value if fpsn else DEFAULT_FPS)
            cam.ExposureAuto.Value = "Continuous"
            auto = True
        except Exception:
            pass
        try:
            cam.GainAuto.Value = "Continuous" if auto else "Off"
        except Exception:
            pass

        self.converter = pylon.ImageFormatConverter()
        if self.is_color:
            self.converter.OutputPixelFormat = pylon.PixelType_BGR8packed
        elif self.bit16:
            self.converter.OutputPixelFormat = pylon.PixelType_Mono16
        else:
            self.converter.OutputPixelFormat = pylon.PixelType_Mono8
        # MSB-aligned puts the camera's 12 bits in the top of each 16-bit
        # word, so the data spans the full 16-bit range that ffmpeg, ImageJ
        # and 16-bit PNG all expect.
        self.converter.OutputBitAlignment = pylon.OutputBitAlignment_MsbAligned

        self.max_fps = self.measure_max_fps()

        # Chunk data: the camera stamps each image with the settings it was
        # actually taken with. Vital while auto-exposure is adapting — polling
        # the nodes afterwards would report where auto has since moved to,
        # not the value that produced this frame.
        self.chunks = []
        try:
            cam.ChunkModeActive.Value = True
            for chunk in ("Timestamp", "ExposureTime", "Gain", "FrameID",
                          "CounterValue"):
                try:
                    cam.ChunkSelector.Value = chunk
                    cam.ChunkEnable.Value = True
                    self.chunks.append(chunk)
                except Exception:
                    continue      # not every model offers every chunk
        except Exception:
            self.chunks = []      # no chunk support: fall back to polling

        dev = cam.GetDeviceInfo()
        gain = self._n("Gain", "GainRaw")
        cam.StartGrabbing(pylon.GrabStrategy_OneByOne)
        info = {
            "model": dev.GetModelName(),
            "serial": dev.GetSerialNumber(),
            "width": cam.Width.Value,
            "height": cam.Height.Value,
            # the whole sensor, independent of the current offset
            "width_max": self._value("SensorWidth") or cam.Width.Max,
            "height_max": self._value("SensorHeight") or cam.Height.Max,
            "width_default": default_roi[0],
            "height_default": default_roi[1],
            "width_inc": max(getattr(cam.Width, "Inc", 1) or 1, 1),
            "height_inc": max(getattr(cam.Height, "Inc", 1) or 1, 1),
            "offset_x": self._value("OffsetX"),
            "offset_y": self._value("OffsetY"),
            "is_color": self.is_color,
            "bit16": self.bit16,
            "pixel_format": pixfmt,
            "pixel_formats": [f for f in fmts if f.startswith("Mono")] or fmts,
            "bit_depth": self.bit_depth,
            "chunks": list(self.chunks),
            "can12": any(f in fmts for f in ("Mono16", "Mono12", "Mono12p",
                                             "Mono10")),
            "exposure_us": exp.Value if exp else 0,
            "exposure_min": exp.Min if exp else 0,
            "exposure_max": exp.Max if exp else 0,
            "gain": gain.Value if gain else 0,
            "gain_min": gain.Min if gain else 0,
            "gain_max": gain.Max if gain else 0,
            "fps": fpsn.Value if fpsn else 0,
            "fps_max": fpsn.Max if fpsn else 0,
            "auto_exposure": auto,
            "firmware": self._device_info(dev, "GetDeviceVersion"),
            "vendor": self._device_info(dev, "GetVendorName"),
            "interface": self._device_info(dev, "GetDeviceClass"),
        }
        info.update(self.status())
        return info

    @staticmethod
    def _device_info(dev, getter):
        try:
            return getattr(dev, getter)()
        except Exception:
            return ""

    def _value(self, *names):
        node = self._n(*names)
        try:
            return node.Value if node is not None else None
        except Exception:
            return None

    @staticmethod
    def _snap(node, want):
        inc = max(getattr(node, "Inc", 1) or 1, 1)
        val = int(min(max(want, node.Min), node.Max))
        return val - ((val - node.Min) % inc)

    def _apply_roi(self, width, height, offset=None):
        """Set the ROI, snapped to the increments the camera allows.

        offset=None centres it, so cropping for speed keeps the same view
        centre; pass (x, y) to place the band over a chosen part of the
        sensor — which is the point of a short ROI, since it is the rows you
        read, not how many, that decide what you are looking at."""
        cam = self.cam
        try:
            # zero the offsets first, so a larger new size always fits
            for name in ("OffsetX", "OffsetY"):
                node = self._n(name)
                if node is not None:
                    node.Value = node.Min
            cam.Width.Value = self._snap(cam.Width, width)
            cam.Height.Value = self._snap(cam.Height, height)
            wants = (offset if offset is not None
                     else ((cam.Width.Max - cam.Width.Value) // 2,
                           (cam.Height.Max - cam.Height.Value) // 2))
            for name, want in (("OffsetX", wants[0]), ("OffsetY", wants[1])):
                node = self._n(name)
                if node is not None:
                    node.Value = self._snap(node, want)
        except Exception:
            pass

    def _set_offset(self, offset):
        """Move the ROI without resizing it."""
        try:
            for name, want in (("OffsetX", offset[0]), ("OffsetY", offset[1])):
                node = self._n(name)
                if node is not None and want is not None:
                    node.Value = self._snap(node, want)
        except Exception:
            pass

    def measure_max_fps(self):
        """The true frame rate ceiling for the current ROI, pixel format and
        exposure: briefly ask for an impossible rate and read back what the
        camera says it can actually deliver, then restore the setting.

        ResultingFrameRate alone can't answer this — it is capped by the rate
        currently requested — and SensorReadoutTime doesn't track the pixel
        format, so on this camera it reports the same value for Mono8 as for
        Mono12 even though Mono8 runs ~30% faster.
        """
        node = self._n("AcquisitionFrameRate", "AcquisitionFrameRateAbs")
        result = self._n("ResultingFrameRate", "ResultingFrameRateAbs")
        if node is None or result is None:
            return None
        try:
            keep = node.Value
            node.Value = node.Max
            ceiling = result.Value
            node.Value = keep
            return ceiling
        except Exception:
            return None

    def status(self):
        """Live camera values, re-read from the device. Called from the grab
        thread — pylon node access is not safe from the GUI thread."""
        out = {}
        for key, names in (
                ("exposure_us", ("ExposureTime", "ExposureTimeAbs")),
                ("gain", ("Gain", "GainRaw")),
                ("black_level", ("BlackLevel", "BlackLevelRaw")),
                ("gamma", ("Gamma",)),
                ("resulting_fps", ("ResultingFrameRate",
                                   "ResultingFrameRateAbs")),
                ("frame_rate", ("AcquisitionFrameRate",
                                "AcquisitionFrameRateAbs")),
                ("sensor_readout_us", ("SensorReadoutTime",)),
                ("exposure_auto", ("ExposureAuto",)),
                ("gain_auto", ("GainAuto",)),
                ("auto_target", ("AutoTargetBrightness", "AutoTargetValue")),
                ("auto_exposure_max_us", ("AutoExposureTimeUpperLimit",
                                          "AutoExposureTimeAbsUpperLimit")),
                ("auto_exposure_min_us", ("AutoExposureTimeLowerLimit",
                                          "AutoExposureTimeAbsLowerLimit")),
                ("auto_gain_max", ("AutoGainUpperLimit", "AutoGainRawUpperLimit")),
                ("offset_x", ("OffsetX",)),
                ("offset_y", ("OffsetY",)),
                ("payload_bytes", ("PayloadSize",)),
                ("link_throughput", ("DeviceLinkCurrentThroughput",)),
                ("link_speed_mode", ("BslUSBSpeedMode", "DeviceLinkSpeedMode")),
        ):
            val = self._value(*names)
            if val is not None:
                out[key] = val
        try:
            self.cam.DeviceTemperatureSelector.Value = "Coreboard"
        except Exception:
            pass
        temp = self._value("DeviceTemperature")
        if temp is not None:
            out["temperature_c"] = temp
        # ResultingFrameRate is capped by the rate currently requested, so it
        # cannot answer "how fast could this ROI go?". Readout time can:
        # exposure and readout overlap, so the slower of the two sets the pace.
        readout = out.get("sensor_readout_us")
        exposure = out.get("exposure_us")
        if readout:
            out["max_fps_estimate"] = 1e6 / max(readout, exposure or 0)
        if self.max_fps:
            out["max_fps"] = self.max_fps
        # NB: AcquisitionFrameRate.Max is a fixed node bound (1e6 on this
        # camera), not an achievable rate, so it is deliberately not reported
        # here — max_fps_estimate above is the meaningful ceiling.
        return out

    def read(self):
        try:
            res = self.cam.RetrieveResult(500, pylon.TimeoutHandling_Return)
        except pylon.RuntimeException as exc:
            raise RuntimeError(str(exc))
        if not res or not res.IsValid():
            return None
        if not res.GrabSucceeded():
            # an incomplete frame means the link couldn't keep up; count them
            # so a burst's metadata records that it happened
            self.frames_incomplete += 1
            res.Release()
            return None
        frame = np.ascontiguousarray(self.converter.Convert(res).GetArray())
        self.frame_meta = self._chunk_meta(res)
        res.Release()
        return frame

    def _chunk_meta(self, res):
        """Values the camera attached to this particular image."""
        meta = {}
        for attr, key in (("ChunkTimestamp", "camera_timestamp_ns"),
                          ("ChunkExposureTime", "exposure_us"),
                          ("ChunkGain", "gain"),
                          ("ChunkFrameID", "camera_frame_id"),
                          ("ChunkCounterValue", "camera_counter")):
            try:
                node = getattr(res, attr, None)
                if node is not None and node.IsReadable():
                    meta[key] = node.Value
            except Exception:
                continue
        return meta

    def set(self, key, value):
        cam = self.cam
        if key == "exposure_us":
            node = self._n("ExposureTime", "ExposureTimeAbs")
            node.Value = clamp_to_node(node, float(value))
        elif key == "gain":
            try:
                cam.GainAuto.Value = "Off"
            except Exception:
                pass
            node = self._n("Gain", "GainRaw")
            node.Value = clamp_to_node(node, value)
        elif key == "fps":
            node = self._n("AcquisitionFrameRate", "AcquisitionFrameRateAbs")
            node.Value = clamp_to_node(node, float(value))
            self._set_auto_exposure_limit(node.Value)
        elif key == "auto_exposure":
            mode = "Continuous" if value else "Off"
            cam.ExposureAuto.Value = mode
            try:
                cam.GainAuto.Value = mode
            except Exception:
                pass
        elif key == "roi":
            # size can only change while the stream is stopped
            width, height = value[0], value[1]
            offset = value[2] if len(value) > 2 else None
            grabbing = cam.IsGrabbing()
            if grabbing:
                cam.StopGrabbing()
            self._apply_roi(width, height, offset)
            self.max_fps = self.measure_max_fps()   # the ceiling moved
            if grabbing:
                cam.StartGrabbing(pylon.GrabStrategy_OneByOne)
        elif key == "roi_offset":
            grabbing = cam.IsGrabbing()
            if grabbing:
                cam.StopGrabbing()
            self._set_offset(value)
            if grabbing:
                cam.StartGrabbing(pylon.GrabStrategy_OneByOne)
        elif key == "black_level":
            node = self._n("BlackLevel", "BlackLevelRaw")
            if node is not None:
                node.Value = clamp_to_node(node, float(value))
        elif key == "gamma":
            node = self._n("Gamma")
            if node is not None:
                node.Value = clamp_to_node(node, float(value))
        elif key == "auto_target":
            node = self._n("AutoTargetBrightness", "AutoTargetValue")
            if node is not None:
                node.Value = clamp_to_node(node, float(value))
        elif key == "auto_exposure_max_us":
            node = self._n("AutoExposureTimeUpperLimit",
                           "AutoExposureTimeAbsUpperLimit")
            if node is not None:
                node.Value = clamp_to_node(node, float(value))
        elif key == "auto_gain_max":
            node = self._n("AutoGainUpperLimit", "AutoGainRawUpperLimit")
            if node is not None:
                node.Value = clamp_to_node(node, float(value))

    def resulting_fps(self):
        node = self._n("ResultingFrameRate", "ResultingFrameRateAbs")
        try:
            return node.Value if node else 0.0
        except Exception:
            return 0.0

    def close(self):
        if self.cam is not None:
            try:
                if self.cam.IsGrabbing():
                    self.cam.StopGrabbing()
                self.cam.Close()
            except Exception:
                pass


# ----------------------------------------------------------------------------
# UVC/V4L2 backend (The Imaging Source DMK etc.)
# ----------------------------------------------------------------------------

class V4L2Camera:
    """UVC camera via V4L2/OpenCV. Exposure unit on UVC is 100 µs."""

    PREFERRED_FOURCC = ("GREY", "YUYV", "UYVY", "MJPG")

    def __init__(self, dev, label=""):
        self.dev = dev
        self.label = label or dev
        self.cap = None
        self.is_color = True
        self.width = self.height = 0
        self.fps = DEFAULT_FPS
        self.fps_choices = []
        self.fourcc = None
        self.controls = {}
        self.exp_name = None
        self.auto_name = None
        self.gain_name = None

    def _set_ctrl(self, name, value):
        if name:
            _v4l2_ctl(self.dev, "--set-ctrl", f"{name}={int(value)}")

    def _open_capture(self):
        cap = cv2.VideoCapture(self.dev, cv2.CAP_V4L2)
        if not cap.isOpened():
            raise RuntimeError(
                f"Could not open {self.dev}.\n"
                "Is another program using the camera?")
        if self.fourcc:
            cap.set(cv2.CAP_PROP_FOURCC,
                    cv2.VideoWriter_fourcc(*self.fourcc.ljust(4)))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        if self.fourcc == "GREY":
            cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 4)
        return cap

    def _closest_fps(self, want):
        if not self.fps_choices:
            return want
        at_most = [f for f in self.fps_choices if f <= want + 0.01]
        return max(at_most) if at_most else min(self.fps_choices)

    def open(self):
        formats = v4l2_list_formats(self.dev)
        if not formats:
            raise RuntimeError(f"No video formats found on {self.dev}.")
        self.fourcc = _first_key(formats, *self.PREFERRED_FOURCC) \
            or next(iter(formats))
        sizes = formats[self.fourcc]
        self.width, self.height = max(sizes, key=lambda s: s[0] * s[1])
        self.fps_choices = sorted(sizes[(self.width, self.height)])
        self.fps = self._closest_fps(
            default_fps_for(self.width, self.height))

        self.controls = v4l2_controls(self.dev)
        self.exp_name = _first_key(self.controls, "exposure_time_absolute",
                                   "exposure_absolute")
        self.auto_name = _first_key(self.controls, "auto_exposure",
                                    "exposure_auto")
        self.gain_name = _first_key(self.controls, "gain")

        # auto exposure on by default (UVC: 3 = aperture priority, 1 = manual)
        auto = False
        if self.auto_name:
            self._set_ctrl(self.auto_name, 3)
            auto = True

        self.cap = self._open_capture()
        ok, frame = self.cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"Could not read a frame from {self.dev}.")
        frame = self._normalize(frame)
        self.height, self.width = frame.shape[:2]
        self.is_color = frame.ndim == 3

        exp = self.controls.get(self.exp_name, {})
        gain = self.controls.get(self.gain_name, {})
        return {
            "model": self.label.split(" (")[0],
            "serial": self.dev,
            "width": self.width,
            "height": self.height,
            "is_color": self.is_color,
            "bit16": False,
            "can12": False,
            # UVC exposure unit is 100 us
            "exposure_us": exp.get("value", 0) * 100,
            "exposure_min": exp.get("min", 1) * 100,
            "exposure_max": exp.get("max", 10000) * 100,
            "gain": gain.get("value", 0),
            "gain_min": gain.get("min", 0),
            "gain_max": gain.get("max", 0),
            "fps": self.fps,
            "fps_max": max(self.fps_choices) if self.fps_choices else 60,
            "auto_exposure": auto,
        }

    def _normalize(self, frame):
        frame = np.squeeze(frame)
        if frame.ndim == 1:  # raw buffer; try to reshape to the frame size
            if frame.size == self.width * self.height:
                frame = frame.reshape(self.height, self.width)
            else:
                raise RuntimeError("Unexpected frame layout from camera.")
        return np.ascontiguousarray(frame)

    def read(self):
        ok, frame = self.cap.read()
        if not ok or frame is None:
            time.sleep(0.05)
            return None
        return self._normalize(frame)

    def set(self, key, value):
        if key == "exposure_us":
            self._set_ctrl(self.auto_name, 1)  # manual
            self._set_ctrl(self.exp_name, max(1, round(float(value) / 100)))
        elif key == "gain":
            self._set_ctrl(self.gain_name, value)
        elif key == "auto_exposure":
            self._set_ctrl(self.auto_name, 3 if value else 1)
        elif key == "fps":
            new_fps = self._closest_fps(float(value))
            if abs(new_fps - self.fps) > 0.01:
                # V4L2 needs the stream restarted to change the frame rate
                self.fps = new_fps
                self.cap.release()
                self.cap = self._open_capture()

    def resulting_fps(self):
        return 0.0  # not reported by V4L2; the app shows measured fps instead

    def close(self):
        if self.cap is not None:
            self.cap.release()


# ----------------------------------------------------------------------------
# GenICam/USB3 Vision backend via Aravis (The Imaging Source DZK etc.)
# ----------------------------------------------------------------------------

class AravisCamera:
    """GenICam camera via Aravis. Exposure is in µs, gain in dB.

    Used for cameras the other backends can't drive — e.g. The Imaging
    Source polarization cameras (DZK/DYK), whose pixel formats the Linux
    UVC driver rejects. Raw frames are plain 8-bit mono (the polarizer
    mosaic sits on the sensor itself)."""

    N_BUFFERS = 24

    def __init__(self, device_id, label="", want12=False):
        self.device_id = device_id
        self.label = label or device_id
        self.want12 = want12
        self.bit16 = False
        self.cam = None
        self.dev = None
        self.stream = None
        self.is_color = False
        self.width = self.height = 0        # full sensor size
        self.is_polarized = False
        # For polarization sensors, "smooth" averages each 2x2 polarizer
        # block into one pixel: true light intensity, no mosaic pattern in
        # players. Raw keeps the full mosaic for polarization analysis.
        self.smooth = False

    def _set_feature(self, name, value):
        try:
            if self.dev.is_feature_available(name):
                self.dev.set_string_feature_value(name, value)
                return True
        except Exception:
            pass
        return False

    def _set_auto_exposure_limit(self, fps):
        # ExposureAutoUpperLimitAuto is a boolean on TIS cameras; turn it
        # off so our explicit limit is honored
        try:
            self.dev.set_boolean_feature_value(
                "ExposureAutoUpperLimitAuto", False)
        except Exception:
            try:
                self.dev.set_string_feature_value(
                    "ExposureAutoUpperLimitAuto", "Off")
            except Exception:
                pass
        try:
            self.dev.set_float_feature_value(
                "ExposureAutoUpperLimit", 0.95e6 / fps)
        except Exception:
            pass

    def open(self):
        Aravis.update_device_list()
        cam = self.cam = Aravis.Camera.new(self.device_id)
        self.dev = cam.get_device()

        # Queue USB transfers asynchronously. The synchronous default waits
        # on one transfer at a time, which caps a 5 MP camera at ~35 fps and
        # corrupts frames under load; async reaches the full 75 fps.
        try:
            self.dev.set_usb_mode(Aravis.UvUsbMode.ASYNC)
        except Exception:
            pass

        # Pick an unpacked pixel format (packed "…p" / "Packed" variants
        # would need bit-unpacking for no benefit here)
        fmts = cam.dup_available_pixel_formats_as_strings()
        def unpacked(f):
            return "Packed" not in f and f[-1:] != "p"
        can16 = [f for f in fmts if "16" in f and unpacked(f)]
        chosen = None
        if self.want12 and can16:
            chosen = can16[0]
        else:
            chosen = next((f for f in fmts if "8" in f and unpacked(f)), None)
        if chosen:
            cam.set_pixel_format_from_string(chosen)
        pixfmt = cam.get_pixel_format_as_string()
        self.bit16 = "16" in pixfmt
        self.is_color = not ("Mono" in pixfmt or "Gray" in pixfmt
                             or pixfmt in ("Y8", "GREY"))
        if self.is_color:
            raise RuntimeError(
                f"Unsupported pixel format {pixfmt} — this backend "
                "currently handles mono cameras only.")
        self.is_polarized = "Polarized" in pixfmt
        self.smooth = self.smooth and self.is_polarized

        _, _, self.width, self.height = cam.get_region()

        out_w, out_h = self.output_size()
        fps_min, fps_max = cam.get_frame_rate_bounds()
        fps = min(max(default_fps_for(out_w, out_h,
                                      2 if self.bit16 else 1),
                      fps_min), fps_max)
        try:
            cam.set_frame_rate(fps)
        except Exception:
            pass

        # Auto brightness on by default, capped so it can't lower the fps
        self._set_auto_exposure_limit(fps)
        auto = self._set_feature("ExposureAuto", "Continuous")
        self._set_feature("GainAuto", "Continuous" if auto else "Off")

        exp_min, exp_max = cam.get_exposure_time_bounds()
        gain_min, gain_max = cam.get_gain_bounds()

        self.stream = cam.create_stream(None, None)
        if self.stream is None:
            raise RuntimeError(
                "Could not open a stream to the camera.\n"
                "Is another program using it? Is it on a USB 3 port?")
        payload = cam.get_payload()
        for _ in range(self.N_BUFFERS):
            self.stream.push_buffer(Aravis.Buffer.new_allocate(payload))
        cam.start_acquisition()

        out_w, out_h = self.output_size()
        return {
            "model": cam.get_model_name(),
            "serial": cam.get_device_serial_number(),
            "width": out_w,
            "height": out_h,
            "is_color": False,
            "bit16": self.bit16,
            "pixel_format": pixfmt,
            "can12": bool(can16),
            "polarized": self.is_polarized,
            "smooth": self.smooth,
            "exposure_us": cam.get_exposure_time(),
            "exposure_min": exp_min,
            "exposure_max": exp_max,
            "gain": cam.get_gain(),
            "gain_min": gain_min,
            "gain_max": gain_max,
            "fps": cam.get_frame_rate(),
            "fps_max": fps_max,
            "auto_exposure": auto,
        }

    def output_size(self):
        if self.smooth:
            return self.width // 2, self.height // 2
        return self.width, self.height

    def read(self):
        buf = self.stream.timeout_pop_buffer(500000)  # µs
        if buf is None:
            return None
        try:
            if buf.get_status() != Aravis.BufferStatus.SUCCESS:
                return None
            # get_data() already returns a private copy of the buffer, so
            # the array stays valid after the buffer is requeued
            frame = np.frombuffer(
                buf.get_data(),
                dtype=np.uint16 if self.bit16 else np.uint8).reshape(
                    self.height, self.width)
        finally:
            self.stream.push_buffer(buf)
        if self.smooth:
            # INTER_AREA at exactly half size averages each 2x2 block —
            # i.e. the mean of the four polarizer angles
            frame = cv2.resize(frame,
                               (self.width // 2, self.height // 2),
                               interpolation=cv2.INTER_AREA)
        return frame

    def set(self, key, value):
        cam = self.cam
        if key == "exposure_us":
            self._set_feature("ExposureAuto", "Off")
            cam.set_exposure_time(float(value))
        elif key == "gain":
            self._set_feature("GainAuto", "Off")
            lo, hi = cam.get_gain_bounds()
            cam.set_gain(min(max(float(value), lo), hi))
        elif key == "fps":
            lo, hi = cam.get_frame_rate_bounds()
            cam.set_frame_rate(min(max(float(value), lo), hi))
            self._set_auto_exposure_limit(cam.get_frame_rate())
        elif key == "auto_exposure":
            mode = "Continuous" if value else "Off"
            self._set_feature("ExposureAuto", mode)
            self._set_feature("GainAuto", mode)
        elif key == "pol_smooth":
            self.smooth = bool(value) and self.is_polarized

    def resulting_fps(self):
        # the camera reports its nominal rate even when a long exposure
        # slows it down, so account for exposure ourselves
        try:
            fps = self.cam.get_frame_rate()
            exp_us = self.cam.get_exposure_time()
            if exp_us > 0:
                fps = min(fps, 1e6 / exp_us)
            return fps
        except Exception:
            return 0.0

    def close(self):
        # tear down in order — dropping the refs out of order can crash
        # in GObject cleanup at interpreter exit
        if self.cam is not None:
            try:
                self.cam.stop_acquisition()
            except Exception:
                pass
        self.stream = None
        self.dev = None
        self.cam = None
        import gc
        gc.collect()


def make_backend(desc):
    want12 = desc.get("want12", False)
    if practice.is_practice(desc):
        return desc["camera"]
    if desc["type"] == "pylon":
        if not HAVE_PYLON:
            raise RuntimeError("pypylon is not installed.")
        return PylonCamera(desc.get("serial"), want12,
                           desc.get("pixel_format"), desc.get("roi"))
    if desc["type"] == "aravis":
        if not HAVE_ARAVIS:
            raise RuntimeError("Aravis is not installed.")
        return AravisCamera(desc["id"], desc.get("label", ""), want12)
    return V4L2Camera(desc["dev"], desc.get("label", ""))


# ----------------------------------------------------------------------------
# focus overlay: how sharp each region of the live image is
# ----------------------------------------------------------------------------
#
# A local focus measure for the operator who adjusts the slit lamp while
# looking past the screen: the preview gets a coarse grid of colours, from
# blurred to sharp, and a bar for the whole frame. It is computed from the
# grabbed frames in a worker thread, a few times a second, and only reads
# them: what is recorded is never touched.
#
# The measure, for each grid cell: the RMS of a difference-of-Gaussians band
# (vessel-scale detail) with the band energy expected from sensor noise taken
# away, divided by the cell's mean brightness. So it is a contrast, the same
# for a dim and a bright view of the same tissue; plain noise, glare and dark
# areas carry no band contrast beyond their noise and read as blurred.
# Saturated glints, and a margin around them, are left out: their edges are
# the sharpest thing in any frame, in focus or not.
#
# The frame is binned 2x2 first (to ~6.5 um per pixel at 3.26 um/px): binning
# keeps sensor noise uncorrelated between pixels, which the noise estimate
# relies on, and keeps the full 12 bits (the 8-bit preview is too coarse to
# measure noise in dim areas).
SHARPNESS_BIN = 2
# Gaussian sigmas of the band, in binned pixels: about 1.4-3.6 camera pixels,
# or 5-12 um, the scale of capillaries. Defocus removes this band long before
# it softens the larger vessels.
SHARPNESS_BAND = (0.7, 1.8)
SHARPNESS_RATE_HZ = 10.0        # measurements per second, at most
SHARPNESS_SATURATED = 0.97      # of full scale: a glint
SHARPNESS_GLINT_MARGIN = 3      # binned pixels left out around a glint
SHARPNESS_DARK = 0.03           # of full scale: too dark to judge
# The noise energy taken away is overstated by this factor: estimated from
# one cell of one frame, it scatters by up to a third either way, and that
# scatter must not read as detail. In-focus tissue carries several times the
# noise energy in the band, so it loses only a few per cent.
SHARPNESS_NOISE_MARGIN = 1.5
# Absolute scale: band contrast at the blurred and at the sharp end of the
# colours, spaced logarithmically in between. Set from acA1920-40um bursts of
# the conjunctiva (12.8-24.9 ms, 18-20 dB): cells read 0-0.001 badly out of
# focus, 0.002-0.004 slightly so, and 0.006-0.016 in focus.
SHARPNESS_CONTRAST = (0.001, 0.012)
SHARPNESS_SMOOTH_S = 0.3        # time constant smoothing each cell's value
# Relative scale: each cell against the best value it has shown lately.
# That best fades with this time constant, so after a minute at a new spot
# the old one no longer counts.
SHARPNESS_PEAK_S = 20.0
SHARPNESS_GRIDS = (4, 6, 8, 12, 16)     # cells across, offered in the UI
SHARPNESS_DEFAULT_GRID = 8


def _filter_gain(fn):
    """How much a linear filter scales white noise (its kernel's L2 norm)."""
    d = np.zeros((41, 41), np.float32)
    d[20, 20] = 1.0
    return float(np.sqrt((fn(d) ** 2).sum()))


def _sharpness_band(img):
    s1, s2 = SHARPNESS_BAND
    return cv2.GaussianBlur(img, (0, 0), s1) - cv2.GaussianBlur(img, (0, 0), s2)


# Immerkaer's noise kernel: blind to brightness ramps and largely to edges,
# so its response in a cell is mostly noise
_NOISE_KERNEL = np.float32([[1, -2, 1], [-2, 4, -2], [1, -2, 1]])


def _sharpness_noise(img):
    return cv2.filter2D(img, -1, _NOISE_KERNEL, borderType=cv2.BORDER_REFLECT)


_BAND_GAIN = _filter_gain(_sharpness_band)
_NOISE_GAIN = _filter_gain(_sharpness_noise)


def sharpness_grid_shape(width, height, cols):
    """(rows, cols) of square-ish cells covering a width x height image."""
    cols = max(1, int(cols))
    rows = max(1, int(round(cols * height / max(width, 1))))
    return rows, cols


def measure_sharpness(frame, cols=SHARPNESS_DEFAULT_GRID):
    """Band contrast of each cell of a grid over the frame.

    frame: 2-D uint8 or uint16 (MSB-aligned, as the cameras deliver 12 bits),
    or a BGR colour image. Only read, never modified.
    Returns (contrast, valid), two (rows, cols) arrays: contrast is >= 0,
    valid is False where glare or darkness leaves too little to judge."""
    frame = np.asarray(frame)
    if frame.ndim == 3:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    full = float(np.iinfo(frame.dtype).max) if frame.dtype.kind in "ui" else 1.0
    f = SHARPNESS_BIN
    h, w = frame.shape[0] // f, frame.shape[1] // f
    if h < 8 or w < 8:
        rows, cols = sharpness_grid_shape(w, h, cols)
        return np.zeros((rows, cols)), np.zeros((rows, cols), bool)
    src = frame[:h * f, :w * f]
    # cv2's area resize at an integer factor is the mean of each bin
    img = cv2.resize(src, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    # (a bin holding any saturated pixel is a glint: 255 keeps one in four
    # from rounding away)
    glint = (src >= SHARPNESS_SATURATED * full).view(np.uint8) * np.uint8(255)
    glint = cv2.resize(glint, (w, h), interpolation=cv2.INTER_AREA) > 0
    if glint.any():
        k = 2 * SHARPNESS_GLINT_MARGIN + 1
        glint = cv2.dilate(glint.view(np.uint8), np.ones((k, k), np.uint8)) > 0
    rows, cols = sharpness_grid_shape(w, h, cols)
    ch, cw = h // rows, w // cols
    if ch < 2 or cw < 2:
        return np.zeros((rows, cols)), np.zeros((rows, cols), bool)
    H, W = ch * rows, cw * cols

    def cells(a):
        return (a[:H, :W].reshape(rows, ch, cols, cw)
                .transpose(0, 2, 1, 3).reshape(rows, cols, ch * cw))

    band = _sharpness_band(img)
    keep = cells(~glint)
    n = keep.sum(-1)
    m = np.maximum(n, 1)
    mean = (cells(img) * keep).sum(-1) / m
    energy = (cells(band * band) * keep).sum(-1) / m
    # noise from the median response (robust to the vessels in the cell),
    # on every other pixel: plenty for a median, at half the cost
    noise = np.median(np.abs(cells(_sharpness_noise(img)))[..., ::2], axis=-1)
    sigma = noise / (0.6745 * _NOISE_GAIN)
    detail = np.maximum(energy - SHARPNESS_NOISE_MARGIN * (sigma * _BAND_GAIN) ** 2, 0.0)
    contrast = np.sqrt(detail) / np.maximum(mean, 1e-6)
    valid = (n >= 0.5 * ch * cw) & (mean >= SHARPNESS_DARK * full)
    return np.where(valid, contrast, 0.0), valid


def absolute_sharpness(contrast):
    """Band contrast on the fixed scale: 0 blurred .. 1 sharp."""
    lo, hi = SHARPNESS_CONTRAST
    c = np.maximum(np.asarray(contrast, float), 1e-9)
    return np.clip(np.log(c / lo) / np.log(hi / lo), 0.0, 1.0)


def relative_sharpness(contrast, best):
    """Band contrast against the best seen lately: 1 at that best, 0 at a
    quarter of it. A cell that has never shown detail above the blurred end
    of the absolute scale stays at 0, so a featureless or noisy patch can't
    read as being at its best."""
    c = np.maximum(np.asarray(contrast, float), 1e-9)
    best = np.asarray(best, float)
    rel = np.clip(1.0 + 0.5 * np.log2(c / np.maximum(best, 1e-9)), 0.0, 1.0)
    return np.where(best >= SHARPNESS_CONTRAST[0], rel, 0.0)


class SharpnessTracker:
    """Smooths each cell's contrast over time, remembers the best each cell
    and the whole frame have shown lately, and turns them into scores."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.shape = None
        self.t = None
        self.value = None       # smoothed contrast per cell
        self.best = None        # best smoothed contrast per cell, fading
        self.overall_best = 0.0

    def update(self, contrast, valid, t, mode="absolute"):
        """Fold in one measurement taken at time t (seconds); returns the
        scores to show (see SharpnessResult)."""
        contrast = np.asarray(contrast, float)
        valid = np.asarray(valid, bool)
        if self.shape != contrast.shape:
            self.reset()
            self.shape = contrast.shape
            self.value = contrast.copy()
            self.best = np.where(valid, contrast, 0.0)
            self.valid_t = np.where(valid, t, -np.inf)
            dt = 0.0
        else:
            dt = max(t - self.t, 0.0)
            a = 1.0 - np.exp(-dt / SHARPNESS_SMOOTH_S)
            # a cell coming back from glare starts afresh, not from stale data
            fresh = valid & (t - self.valid_t > 2 * SHARPNESS_SMOOTH_S)
            self.value = np.where(fresh, contrast,
                                  np.where(valid, self.value + a * (contrast - self.value),
                                           self.value))
            self.valid_t = np.where(valid, t, self.valid_t)
        self.t = t
        fade = np.exp(-dt / SHARPNESS_PEAK_S)
        self.best = np.where(valid, np.maximum(self.value, self.best * fade), self.best * fade)
        overall = float(np.median(self.value[valid])) if valid.any() else 0.0
        self.overall_best = max(overall, self.overall_best * fade)
        if mode == "relative":
            cells = relative_sharpness(self.value, self.best)
            whole = float(relative_sharpness(overall, self.overall_best))
            whole_best = 1.0 if self.overall_best >= SHARPNESS_CONTRAST[0] else 0.0
        else:
            cells = absolute_sharpness(self.value)
            whole = float(absolute_sharpness(overall))
            whole_best = float(absolute_sharpness(self.overall_best))
        cells = np.where(valid, cells, np.nan)
        best_cell = None
        if valid.any():
            # the best-focused region: the most band contrast, whatever the mode
            idx = np.unravel_index(np.argmax(np.where(valid, self.value, -1.0)), valid.shape)
            best_cell = (int(idx[0]), int(idx[1]), float(cells[idx]))
        return SharpnessResult(cells, whole, whole_best, best_cell, mode, t)


class SharpnessResult:
    """What the overlay shows. cells: (rows, cols) scores 0 (blurred) .. 1
    (sharp), NaN where glare or darkness leaves nothing to judge. whole: the
    whole frame's score, whole_best: the best it has been lately (on the
    relative scale that best is 1 by definition). best_cell: (row, col,
    score) of the best-focused region, or None."""

    def __init__(self, cells, whole, whole_best, best_cell, mode, t):
        self.cells = cells
        self.whole = whole
        self.whole_best = whole_best
        self.best_cell = best_cell
        self.mode = mode
        self.t = t


def _lower_thread_priority():
    """Below the grab loop and the writers, if the OS lets us."""
    try:
        if sys.platform == "win32":
            k32 = ctypes.windll.kernel32
            k32.SetThreadPriority(k32.GetCurrentThread(), -1)   # BELOW_NORMAL
        elif hasattr(os, "setpriority") and hasattr(threading, "get_native_id"):
            os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)
    except Exception:
        pass


class SharpnessWorker:
    """Measures sharpness on frames the grab loop offers, in its own thread.

    offer() is called from the grab loop for every frame and never waits: at
    most SHARPNESS_RATE_HZ times a second it keeps a reference to the frame
    (no copy), replacing one not yet measured. The frame is only read.
    on_result(SharpnessResult) is called from the worker thread."""

    def __init__(self, on_result, cols=SHARPNESS_DEFAULT_GRID, mode="absolute"):
        self.on_result = on_result
        self.cols = cols
        self.mode = mode
        self.measured = 0
        self.error = None
        self.last_seconds = 0.0     # how long the last measurement took
        self._frame = None
        self._next_offer = 0.0
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._tracker = SharpnessTracker()
        self._thread = None

    def start(self):
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="sharpness", daemon=True)
            self._thread.start()

    def stop(self):
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            if self._thread.is_alive():
                return          # still measuring: start() will carry on with it
        self._thread = None
        self._frame = None
        self._tracker.reset()

    def offer(self, frame):
        now = time.monotonic()
        if now < self._next_offer:
            return
        self._next_offer = now + 1.0 / SHARPNESS_RATE_HZ
        self._frame = frame
        self._wake.set()

    def _run(self):
        _lower_thread_priority()
        cols = None
        while not self._stop.is_set():
            if not self._wake.wait(0.5):
                continue
            self._wake.clear()
            frame, self._frame = self._frame, None
            if frame is None or self._stop.is_set():
                continue
            if self.cols != cols:
                cols = self.cols
                self._tracker.reset()
            t0 = time.monotonic()
            try:
                contrast, valid = measure_sharpness(frame, cols)
                result = self._tracker.update(contrast, valid, t0, self.mode)
            except Exception as exc:        # never let it take anything down
                self.error = f"{type(exc).__name__}: {exc}"
                continue
            self.last_seconds = time.monotonic() - t0
            self.measured += 1
            self.on_result(result)


# ----------------------------------------------------------------------------
# camera thread: grabs frames continuously, feeds preview + recorder
# ----------------------------------------------------------------------------

class CameraThread(QtCore.QThread):
    frame_ready = QtCore.pyqtSignal(np.ndarray, int)     # preview image, frame number
    connected = QtCore.pyqtSignal(dict)
    error = QtCore.pyqtSignal(str)
    info = QtCore.pyqtSignal(str)
    status_ready = QtCore.pyqtSignal(dict)
    burst_finished = QtCore.pyqtSignal(dict)

    def __init__(self, descriptor, parent=None):
        super().__init__(parent)
        self.descriptor = descriptor
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._pending = {}          # settings requested by the GUI
        self.writer = None          # VideoWriter while recording, else None
        self.burst = None           # TiffBurstWriter while bursting
        self._burst_target = 0
        self._burst_stop = threading.Event()
        self.is_color = False
        self.width = 0
        self.height = 0
        self.measured_fps = 0.0
        self.resulting_fps = 0.0
        self.latest_frame = None
        self.latest_status = {}
        self.frame_index = 0        # frames grabbed so far, numbering them
        self.live = None            # stabilize.live.LiveClient while the view is stabilized
        self.sharpness = None       # SharpnessWorker while the focus overlay is on

    # ---- called from the GUI thread ----------------------------------------
    def apply(self, **settings):
        with self._lock:
            self._pending.update(settings)

    def start_recording(self, path, fps, quality=None):
        # size the video from the frames actually being produced (frame
        # size depends on the polarization view mode)
        frame = self.latest_frame
        if frame is None:
            raise RuntimeError("No image from the camera yet.")
        h, w = frame.shape[:2]
        writer = VideoWriter(path, w, h, fps, frame.ndim == 3, quality,
                             bit16=frame.dtype == np.uint16)
        with self._lock:
            self.writer = writer

    def detach_writer(self):
        """Take the writer out of the grab loop without closing it."""
        with self._lock:
            writer, self.writer = self.writer, None
        return writer

    def start_burst(self, directory, n_frames, static_meta, bit_depth):
        """Begin a TIFF burst of n_frames (0 = until stopped)."""
        frame = self.latest_frame
        if frame is None:
            raise RuntimeError("No image from the camera yet.")
        meta = dict(static_meta)
        meta["frame_bytes"] = int(frame.nbytes)
        writer = TiffBurstWriter(directory, meta, bit_depth)
        self._burst_stop.clear()
        with self._lock:
            self.burst = writer
            self._burst_target = int(n_frames)
        return writer

    def stop_burst(self):
        """Ask the grab loop to end the burst, so it can record the camera's
        closing state before the writer is closed."""
        if self.burst is None:
            return
        self._burst_stop.set()

    def _finish_burst(self):
        """Detach the burst and close it off the grab loop: draining hundreds
        of frames to disk must not stall grabbing."""
        with self._lock:
            writer, self.burst = self.burst, None
            target, self._burst_target = self._burst_target, 0
        if writer is None:
            return

        def work():
            written, dropped = writer.close()
            span = ((writer.t_last - writer.t_first)
                    if writer.t_first is not None else 0.0)
            self.burst_finished.emit({
                "directory": writer.dir,
                "written": written,
                "dropped": dropped,
                "target": target,
                "errors": writer.errors,
                "effective_fps": ((written - 1) / span) if span > 0 else 0.0,
            })

        threading.Thread(target=work, daemon=True).start()

    def stop_recording(self):
        writer = self.detach_writer()
        if writer:
            err = writer.close()
            if err:
                self.info.emit(f"ffmpeg: {err}")
            return writer.frames_written, writer.frames_dropped
        return 0, 0

    def shutdown(self):
        self._stop.set()
        self.wait(8000)

    def _apply_pending(self, backend):
        with self._lock:
            pending, self._pending = self._pending, {}
        for key, value in pending.items():
            try:
                backend.set(key, value)
            except Exception as exc:
                self.info.emit(f"Could not set {key}: {exc}")

    # ---- main loop ----------------------------------------------------------
    def run(self):
        backend = None
        try:
            backend = make_backend(self.descriptor)
            info = backend.open()
            self.width = info["width"]
            self.height = info["height"]
            self.is_color = info["is_color"]
            self.connected.emit(info)

            last_preview = 0.0
            last_status = 0.0
            last_ceiling = 0.0
            fps_count = 0
            fps_t0 = time.monotonic()

            while not self._stop.is_set():
                self._apply_pending(backend)
                frame = backend.read()
                if frame is None:
                    continue

                self.latest_frame = frame
                # the camera's own per-frame stamps (exposure, gain, timestamp)
                meta = dict(getattr(backend, "frame_meta", None) or {})
                with self._lock:
                    writer = self.writer
                    burst = self.burst
                if writer and frame.shape[0] == writer.height \
                        and frame.shape[1] == writer.width:
                    writer.write(frame)
                if burst is not None:
                    # Read the camera's own state here, in the grab thread, at
                    # the moment the burst starts and ends. The GUI's periodic
                    # poll can be half a second stale — which would record the
                    # settings of the wrong moment in the manifest.
                    if not burst.static.get("_start_captured"):
                        burst.static["camera_state_at_start"] = backend.status()
                        burst.static["_start_captured"] = True
                    burst.write(frame, meta)
                    if (0 < self._burst_target <= burst.frames_offered
                            or self._burst_stop.is_set()):
                        burst.static["camera_state_at_end"] = backend.status()
                        self._burst_stop.clear()
                        self._finish_burst()

                # the stabilized live view: offer() never waits, so a slow or
                # stopped stabilizer can't hold up grabbing or recording
                self.frame_index += 1
                live = self.live
                if live is not None:
                    live.offer(frame, self.frame_index)
                # the focus overlay: likewise never waits, and only reads
                sharpness = self.sharpness
                if sharpness is not None:
                    sharpness.offer(frame)

                now = time.monotonic()
                fps_count += 1
                if now - fps_t0 >= 1.0:
                    self.measured_fps = fps_count / (now - fps_t0)
                    fps_count = 0
                    fps_t0 = now
                    self.resulting_fps = backend.resulting_fps()
                if now - last_status >= STATUS_POLL_SECS:
                    last_status = now
                    # refresh the ceiling only when nothing is being captured:
                    # measuring it nudges the requested frame rate
                    if (self.writer is None and self.burst is None
                            and now - last_ceiling >= CEILING_REMEASURE_SECS
                            and hasattr(backend, "measure_max_fps")):
                        last_ceiling = now
                        backend.max_fps = backend.measure_max_fps()
                    self._emit_status(backend)

                if now - last_preview >= 1.0 / PREVIEW_MAX_FPS:
                    last_preview = now
                    pf = frame
                    if pf.dtype == np.uint16:
                        # the screen is 8-bit; keep the top 8 bits
                        pf = (pf >> 8).astype(np.uint8)
                    if pf.shape[1] > PREVIEW_MAX_WIDTH:
                        scale = PREVIEW_MAX_WIDTH / pf.shape[1]
                        pf = cv2.resize(
                            pf, (PREVIEW_MAX_WIDTH,
                                 int(pf.shape[0] * scale)),
                            interpolation=cv2.INTER_AREA)
                    self.frame_ready.emit(pf, self.frame_index)

        except Exception as exc:
            self.error.emit(f"Camera error:\n{exc}")
        finally:
            self._finish_burst()
            self.stop_recording()
            if backend is not None:
                backend.close()

    def _emit_status(self, backend):
        """Publish live camera values for the GUI. Read here, in the grab
        thread, because pylon node access from the GUI thread is not safe."""
        try:
            status = backend.status() if hasattr(backend, "status") else {}
        except Exception:
            return
        status["measured_fps"] = self.measured_fps
        status["frames_incomplete"] = getattr(backend, "frames_incomplete", 0)
        burst = self.burst
        if burst is not None:
            status["burst_offered"] = burst.frames_offered
            status["burst_written"] = burst.frames_written
            status["burst_dropped"] = burst.frames_dropped
            status["burst_target"] = self._burst_target
        self.latest_status = status
        self.status_ready.emit(status)


# ----------------------------------------------------------------------------
# Review: play back what was just captured, without leaving the app
# ----------------------------------------------------------------------------

def _num(value, fmt="{:.0f}", default="—"):
    try:
        return fmt.format(float(value))
    except (TypeError, ValueError):
        return default


class BurstSource:
    """A folder of TIFFs written by TiffBurstWriter, plus its metadata."""

    kind = "burst"

    def __init__(self, path):
        self.path = path
        self.name = os.path.basename(path.rstrip("\\/"))
        self.files = sorted(glob.glob(os.path.join(path, "frame_*.tif")))
        if not self.files:
            raise RuntimeError("No TIFF frames in this folder.")
        if not HAVE_TIFFFILE:
            raise RuntimeError("Reading TIFFs needs the tifffile package.")
        self.manifest = {}
        self.rows = []
        try:
            with open(os.path.join(path, "manifest.json"),
                      encoding="utf-8") as f:
                self.manifest = json.load(f)
        except (OSError, ValueError):
            pass
        try:
            with open(os.path.join(path, "frames.csv"), encoding="utf-8",
                      newline="") as f:
                self.rows = list(csv.DictReader(f))
        except (OSError, ValueError):
            pass
        values = self.manifest.get("pixel_values") or {}
        self.bit_depth = int(values.get("bit_depth") or 12)
        capture = self.manifest.get("capture") or {}
        self.fps = float(capture.get("effective_fps") or 0) or 30.0

    def __len__(self):
        return len(self.files)

    def frame(self, index):
        return tifffile.imread(self.files[index])

    def meta(self, index):
        if index >= len(self.rows):
            return []
        row = self.rows[index]
        out = [("Exposure", _num(row.get("exposure_us"), "{:.0f} µs")),
               ("Gain", _num(row.get("gain"), "{:.1f}"))]
        stamp = row.get("camera_timestamp_ns")
        if stamp:
            out.append(("Camera clock", f"{int(stamp) / 1e9:.4f} s"))
        host = row.get("host_time_utc") or ""
        if host:
            out.append(("Saved (UTC)", host[11:23]))
        return out

    def summary(self):
        cap = self.manifest.get("capture") or {}
        acq = self.manifest.get("acquisition_requested") or {}
        start = self.manifest.get("camera_state_at_start") or {}
        dropped = cap.get("frames_dropped", 0)
        return [
            ("Frames", f"{len(self)}"
                       + (f"  ({dropped} dropped)" if dropped else "")),
            ("Rate", _num(cap.get("effective_fps"), "{:.1f} fps")),
            ("Pixels", f"{acq.get('width', '?')}×{acq.get('height', '?')}"
                       f" · {acq.get('pixel_format', '?')}"),
            ("ROI top row", f"{acq.get('offset_y', '—')}"),
            ("Exposure", _num(start.get("exposure_us"), "{:.0f} µs")),
            ("Gain", _num(start.get("gain"), "{:.1f}")),
            ("Auto brightness",
             "on" if acq.get("auto_brightness_enabled") else "off"),
            ("Started", str(cap.get("started_utc", ""))[:19].replace("T", " ")),
        ]


class VideoSource:
    """A recorded video file, read back through OpenCV."""

    kind = "video"

    def __init__(self, path):
        self.path = path
        self.name = os.path.basename(path)
        self.cap = cv2.VideoCapture(path)
        ok, first = (self.cap.read() if self.cap.isOpened() else (False, None))
        if not ok or first is None:
            self.close()
            raise RuntimeError(
                "This file can't be decoded here.\n\n"
                "12-bit HEVC and lossless FFV1 recordings play in VLC or "
                "ImageJ, but OpenCV won't open them. H.264 .mp4 files and "
                "TIFF bursts play in this tab.")
        self.count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.bit_depth = 8
        self._pos = 0
        self._cached = self._gray(first)

    @staticmethod
    def _gray(frame):
        if frame is not None and frame.ndim == 3:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return frame

    def __len__(self):
        return self.count

    def frame(self, index):
        if index == self._pos and self._cached is not None:
            return self._cached
        # sequential reads are much faster than seeking every frame
        if index != self._pos + 1:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return self._cached
        self._pos = index
        self._cached = self._gray(frame)
        return self._cached

    def meta(self, index):
        return []

    def summary(self):
        return [
            ("Frames", f"{self.count}"),
            ("Rate", f"{self.fps:.1f} fps"),
            ("Pixels", f"{int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))}×"
                       f"{int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}"),
            ("Depth", "8-bit (as decoded)"),
        ]

    def close(self):
        try:
            self.cap.release()
        except Exception:
            pass


ANALYSIS_DIR = os.path.join(APP_DIR, "analysis")
# the analysis runs in interpreters of its own: give them this one's isolation
# from the user's site-packages (the installed app runs with -s)
CHILD_PY_FLAGS = ["-s"] if sys.flags.no_user_site else []
NO_DATA_RGB = (200, 60, 180)   # magenta: never mistaken for a dark vessel


def _analysis_modules():
    """The offline stabilization package (analysis/stabilize), or None.
    Imported lazily: the recorder itself never needs it."""
    if not os.path.isdir(os.path.join(ANALYSIS_DIR, "stabilize")):
        return None
    if ANALYSIS_DIR not in sys.path:
        sys.path.insert(0, ANALYSIS_DIR)
    try:
        from stabilize import fields, methods
        return methods, fields
    except Exception:
        return None


def open_in_file_manager(path):
    """Show a folder in Explorer / Finder / the desktop's file manager."""
    if sys.platform == "win32":
        os.startfile(path)  # noqa: S606 - opens Explorer
    elif sys.platform == "darwin":
        subprocess.Popen(["open", path])
    else:
        subprocess.Popen(["xdg-open", path])


def _segmentation_module():
    """The vessel segmentation runner and overlay reader
    (analysis/segmentation), or None. Imported lazily, like stabilize: it
    lists the segmenters without importing them, so their own packages are
    only ever loaded by the process that runs one."""
    if not os.path.isdir(os.path.join(ANALYSIS_DIR, "segmentation")):
        return None
    if ANALYSIS_DIR not in sys.path:
        sys.path.insert(0, ANALYSIS_DIR)
    try:
        import segmentation
        import segmentation.overlay  # noqa: F401  segmentation.overlay.read
        return segmentation
    except Exception:
        return None


def stabilization_base(burst_path):
    """Results live beside the recordings folder, never inside a burst:
    <recordings parent>/stabilization/<method>/<burst>/ — the same default
    the command line uses."""
    recordings = os.path.dirname(os.path.abspath(burst_path))
    return os.path.join(os.path.dirname(recordings), "stabilization")


class StabilizationResult:
    """One burst's stabilization result, for playback in the Review tab."""

    def __init__(self, folder, fields_module):
        self.folder = folder
        with open(os.path.join(folder, "metrics.json"), encoding="utf-8") as f:
            self.metrics = json.load(f)
        self.rows = {}
        try:
            with open(os.path.join(folder, "transforms.csv"), encoding="utf-8",
                      newline="") as f:
                for row in csv.DictReader(f):
                    self.rows[int(row["index"])] = row
        except (OSError, ValueError, KeyError):
            pass
        self.fields = None
        path = os.path.join(folder, "fields.npz")
        if os.path.exists(path) and fields_module is not None:
            self.fields = fields_module.FieldSet(path)
        self._mean = None

    @property
    def ok(self):
        return self.metrics.get("status") == "ok"

    def used(self, index):
        row = self.rows.get(index)
        return bool(row) and row.get("registered") == "1"

    def used_frames(self, count):
        """The indices (sorted) of the frames of a `count`-frame burst that
        this result used."""
        if getattr(self, "_used", None) is None or self._used[0] != count:
            self._used = (count, [i for i in range(count) if self.used(i)])
        return self._used[1]

    def why_unused(self, index):
        row = self.rows.get(index) or {}
        if row.get("gate_reason"):
            return f"rejected by quality gate ({row['gate_reason']})"
        if row.get("translation_registered") == "1":
            return "disagreed with the non-rigid template"
        return "could not be registered"

    def stabilize(self, index, frame):
        """(frame as stabilized in its own dtype, note, aligned). Frames the
        result didn't use are still aligned where a correction exists, and
        labelled; `aligned` is False when the frame is shown uncorrected."""
        if self.fields is not None:
            warped = self.fields.warp_frame(index, frame)
            if warped is None:
                return (frame, "not used: " + self.why_unused(index) + " (shown unaligned)",
                        False)
            if np.issubdtype(frame.dtype, np.integer):
                top = np.iinfo(frame.dtype).max
                warped = np.clip(np.rint(warped), 0, top).astype(frame.dtype)
        else:
            row = self.rows.get(index)
            if row is None:
                return frame, "no correction for this frame (shown unaligned)", False
            dx, dy = float(row["dx_px"]), float(row["dy_px"])
            m = np.float32([[1, 0, -dx], [0, 1, -dy]])
            warped = cv2.warpAffine(frame, m, (frame.shape[1], frame.shape[0]),
                                    flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        note = None if self.used(index) else "not used: " + self.why_unused(index)
        return warped, note, self.has_correction(index)

    def has_correction(self, index):
        """A translation result writes dx = dy = 0 for the frames it could
        not register, so only its registered rows carry a real correction."""
        if self.fields is not None:
            return self.fields.has(index)
        return self.used(index)

    def to_raw(self, index, pts):
        """Points (N, 2) of the stabilized frame -> where they appear in raw
        frame `index`, or None if this result has no correction for it.
        stabilized(x) = raw(x + d(x)), so stabilized point x is seen at raw
        x + d(x)."""
        if not self.has_correction(index):
            return None
        pts = np.asarray(pts, np.float64).reshape(-1, 2)
        if self.fields is not None:
            return pts + self.fields.at(index, pts)
        row = self.rows[index]
        return pts + (float(row["dx_px"]), float(row["dy_px"]))

    def mean_image(self):
        """mean_stabilized.tif as RGB, NaN (no valid data) in magenta."""
        if self._mean is None:
            mean = tifffile.imread(os.path.join(self.folder, "mean_stabilized.tif"))
            finite = np.isfinite(mean)
            lo, hi = (np.percentile(mean[finite], [1, 99]) if finite.any() else (0, 1))
            gray = np.clip((np.nan_to_num(mean, nan=lo) - lo) / max(hi - lo, 1e-6) * 255,
                           0, 255).astype(np.uint8)
            rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
            rgb[~finite] = NO_DATA_RGB
            self._mean = (np.ascontiguousarray(rgb), float(lo), float(hi),
                          float(1 - finite.mean()))
        return self._mean


def _vessel_rgb(key):
    """A colour per vessel (or per group of segments that make one vessel):
    hues a golden angle apart, so neighbouring numbers look different."""
    hue = int((key * 137.508) % 180)
    bgr = cv2.cvtColor(np.uint8([[[hue, 255, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[2]), int(bgr[1]), int(bgr[0])


# how each kind of junction is marked: (shape, RGB, legend text). A kind not
# listed here — a segmenter may name its own — gets a white diamond,
# labelled with the kind's own name.
JUNCTION_STYLE = {
    "bifurcation": ("dot", (90, 230, 120), "branch"),
    "junction": ("dot", (30, 150, 70), "junction (4+)"),
    "crossing": ("ring", (80, 200, 255), "crossing"),
    "crossing under": ("ring", (150, 120, 255), "crossing under"),
    "overlap": ("cross", (250, 235, 70), "overlap"),
    "unresolved": ("square", (255, 150, 40), "unresolved"),
    "endpoint": ("square", (190, 190, 190), "end"),
}
# tints for a segmenter's mask layers, in order, and how strongly they show
MASK_RGB = ((0, 210, 255), (255, 110, 200), (255, 220, 60))
MASK_ALPHA = 0.35


def junction_style(kind):
    return JUNCTION_STYLE.get(kind) or ("diamond", (235, 235, 235), kind)


def junction_marker(rgb, x, y, kind, r=5, mono=None):
    """Mark a junction of this kind at (x, y), outlined in black so it reads
    on bright sclera and dark vessel alike. mono: draw the marker's shape in
    this one value instead (for a coverage mask)."""
    shape, col, _ = junction_style(kind)
    line = cv2.LINE_AA
    passes = (((0, 0, 0), 1), (col, 0)) if mono is None else ((mono, 1), (mono, 0))
    for colour, grow in passes:
        k = 1 + 2 * grow
        if shape == "dot":
            cv2.circle(rgb, (x, y), r - 1 + grow, colour, -1, line)
        elif shape == "ring":
            cv2.circle(rgb, (x, y), r, colour, k, line)
        elif shape == "square":
            cv2.rectangle(rgb, (x - r, y - r), (x + r, y + r), colour, k, line)
        elif shape == "diamond":
            cv2.polylines(rgb, [np.int32([(x, y - r), (x + r, y), (x, y + r), (x - r, y)])],
                          True, colour, k, line)
        else:
            cv2.line(rgb, (x - r, y - r), (x + r, y + r), colour, k, line)
            cv2.line(rgb, (x - r, y + r), (x + r, y - r), colour, k, line)


class OverlayView:
    """A segmenter's overlay of one stabilization result (analysis/
    segmentation: overlay.json and its masks), drawn over playback in the
    Review tab. Which segmenter made it doesn't matter here: they all hand
    over the same file.

    Everything is in the stabilized frame's full-resolution pixels. To draw
    on another frame the caller passes a function that maps those points into
    it — the identity for stabilized frames, the frame's stabilization field
    for raw ones — so every point is mapped in one call. Masks are images, so
    they are drawn on the stabilized views only.

    A full-frame vesselmap overlay is ~1500 vessels and ~1200 junctions, so:
    lines of one colour are drawn in one call, and on the stabilized views,
    where the overlay is the same for every frame, it is drawn once into a
    cached layer that each frame is composited with.
    """

    def __init__(self, doc):
        self.doc = doc
        self.made = doc["made"]
        self.summary = doc.get("summary") or ""
        self.vessels = []
        parts = []                  # every point to be mapped, in one array
        n = 0

        def add(points):
            nonlocal n
            parts.append(points)
            n += len(points)
            return slice(n - len(points), n)

        for v in doc["vessels"]:
            C = v["points"]
            key = v["group"] if v.get("group") is not None else v["id"]
            item = {"id": v["id"], "rgb": _vessel_rgb(key), "centre": add(C), "walls": None,
                    "tag": add(C[len(C) // 2][None])}
            R = v["radius"]
            if R is not None:
                # the lumen's walls: the centreline moved out by the radius
                # measured at each point, along the local normal
                t = np.gradient(C, axis=0)
                t /= np.maximum(np.hypot(t[:, 0], t[:, 1]), 1e-9)[:, None]
                nrm = np.c_[-t[:, 1], t[:, 0]] * R[:, None]
                item["walls"] = (add(C + nrm), add(C - nrm))
            self.vessels.append(item)
        self.junctions = [(j["kind"], add(np.array([[j["x"], j["y"]]], float)))
                          for j in doc["junctions"]]
        self.points = np.vstack(parts) if parts else np.zeros((0, 2))
        # the lines, grouped by colour: one drawing call per colour
        self._centres, self._walls = {}, {}
        for v in self.vessels:
            self._centres.setdefault(v["rgb"], []).append(v["centre"])
            if v["walls"]:
                self._walls.setdefault(tuple(c // 2 + 64 for c in v["rgb"]), []).extend(v["walls"])
        self.mask_layers = list(doc["masks"])
        self._masks = None
        self._alpha = {}            # masks scaled to a view size, cached
        self._layer = self._layer_key = None

    def kinds(self):
        out = {}
        for kind, _ in self.junctions:
            out[kind] = out.get(kind, 0) + 1
        return out

    def masks(self):
        """[(name, bool image)], read on first use; unreadable ones are skipped."""
        if self._masks is None:
            self._masks = []
            for name, path in self.mask_layers:
                m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                if m is not None and m.shape == tuple(self.doc["shape"]):
                    self._masks.append((name, m > 0))
        return self._masks

    def _tint(self, rgb):
        h, w = rgb.shape[:2]
        if (w, h) not in self._alpha:
            self._alpha = {(w, h): [cv2.resize(m.astype(np.float32), (w, h),
                                               interpolation=cv2.INTER_AREA) * MASK_ALPHA
                                    for _, m in self.masks()]}
        for k, a in enumerate(self._alpha[(w, h)]):
            col = np.array(MASK_RGB[k % len(MASK_RGB)], np.float32)
            rgb[:] = (rgb * (1 - a[..., None]) + col * a[..., None]).astype(np.uint8)

    def draw(self, rgb, to_frame, scale, centrelines=True, walls=True, ids=True,
             junctions=True, masks=True, stabilized=True, still=False):
        """Draw onto `rgb`, an image shown at `scale` = (sx, sy) of the
        full-resolution frame. to_frame maps stabilized-frame points into that
        frame, or returns None if it can't; returns False then, True if drawn.
        stabilized: the frame is a stabilized one, so masks can be drawn.
        still: to_frame is the identity, so the drawing can be cached."""
        if masks and stabilized and self.mask_layers:
            self._tint(rgb)
        if not len(self.points):
            return True
        parts = (centrelines, walls, ids, junctions)
        if not still:
            P = to_frame(self.points)
            if P is None:
                return False
            self._paint((rgb,), P, scale, *parts)
            return True
        key = (rgb.shape, tuple(scale), parts)
        if self._layer_key != key:
            # drawn once on black, with a coverage mask drawn alongside: the
            # colours come out premultiplied by their anti-aliased coverage
            h, w = rgb.shape[:2]
            colour = np.zeros((h, w, 3), np.uint8)
            cover = np.zeros((h, w), np.uint8)
            self._paint((colour, cover), to_frame(self.points), scale, *parts)
            self._layer = (cv2.merge([255 - cover] * 3), colour)
            self._layer_key = key
        # frame * (1 - coverage) + premultiplied colour, in whole-image 8-bit
        # operations: a dense overlay covers over half the pixels
        uncovered, colour = self._layer
        cv2.multiply(rgb, uncovered, dst=rgb, scale=1 / 255)
        cv2.add(rgb, colour, dst=rgb)
        return True

    def _paint(self, targets, P, scale, centrelines, walls, ids, junctions):
        """Draw with OpenCV onto targets: (image,) or (colour image, coverage
        mask), the mask getting every shape in 255."""
        sx, sy = scale
        P = (P + 0.5) * (sx, sy) - 0.5
        fixed = np.rint(P * 16).astype(np.int32)        # 4 bits of subpixel
        line = cv2.LINE_AA
        mask = targets[1] if len(targets) > 1 else None
        if walls:
            for colour, slices in self._walls.items():
                lines = [fixed[s] for s in slices]
                cv2.polylines(targets[0], lines, False, colour, 1, line, 4)
                if mask is not None:
                    cv2.polylines(mask, lines, False, 255, 1, line, 4)
        if centrelines:
            for colour, slices in self._centres.items():
                lines = [fixed[s] for s in slices]
                cv2.polylines(targets[0], lines, False, colour, 1, line, 4)
                if mask is not None:
                    cv2.polylines(mask, lines, False, 255, 1, line, 4)
        if junctions:
            for kind, s in self.junctions:
                x, y = (int(round(c)) for c in P[s][0])
                junction_marker(targets[0], x, y, kind)
                if mask is not None:
                    junction_marker(mask, x, y, kind, mono=255)
        if ids:
            for v in self.vessels:
                x, y = (int(round(c)) for c in P[v["tag"]][0])
                for colour, k in (((0, 0, 0), 3), (v["rgb"], 1)):
                    cv2.putText(targets[0], str(v["id"]), (x + 4, y - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, colour, k, line)
                    if mask is not None:
                        cv2.putText(mask, str(v["id"]), (x + 4, y - 4),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, 255, k, line)


class ReviewTab(QtWidgets.QWidget):
    """Play back a capture immediately after taking it: scrub through the
    frames, and see the settings each one was taken with. TIFF bursts can be
    stabilized here too (analysis/stabilize), and played back stabilized."""

    def __init__(self, main, parent=None):
        super().__init__(parent)
        self.main = main
        self.source = None
        self.index = 0
        self.result = None          # StabilizationResult for the view
        self.vessels = None         # OverlayView: the chosen segmenter's, of that result
        # The vessels are found by limbusmap (the burst's network, steps kept
        # for the Analysis tab). The earlier segmenters (analysis/
        # segmentation) stay available behind one setting, off by default,
        # and are not even imported unless it is on.
        self.legacy = bool(app_settings().value("review/legacy_segmenters", False, type=bool))
        self.segmentation = _segmentation_module() if self.legacy else None
        self.network = None         # analysistab.BurstNetwork of the burst in view
        self._network_key = None    # (out dir, colour mode, parts) of what netview shows
        self.segmenters = {}        # id -> segmentation.Segmenter
        self.proc = None            # the running analysis job, if any
        self._run = None            # (burst path, method, job, title) it is working on
        self.analysis = _analysis_modules()
        self._build_ui()
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._advance)

    def _build_ui(self):
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(6)

        left = QtWidgets.QVBoxLayout()
        layout.addLayout(left, stretch=1)

        self.view = QtWidgets.QLabel("Nothing selected yet.")
        self.view.setAlignment(QtCore.Qt.AlignCenter)
        self.view.setMinimumSize(320, 240)
        self.view.setStyleSheet(
            "background-color: #202020; color: #aaaaaa; font-size: 15px;")
        self.view.setSizePolicy(QtWidgets.QSizePolicy.Expanding,
                                QtWidgets.QSizePolicy.Expanding)
        # the Vessel network view: limbusmap's stabilised mean with the
        # network, in the Map tab's zoom/pan viewer
        self.netview = analysistab.StepView()
        self.view_stack = QtWidgets.QStackedWidget()
        self.view_stack.addWidget(self.view)
        self.view_stack.addWidget(self.netview)
        left.addWidget(self.view_stack, stretch=1)

        transport = QtWidgets.QHBoxLayout()
        left.addLayout(transport)
        self.play_btn = QtWidgets.QPushButton("▶")
        self.play_btn.setFixedWidth(44)
        self.play_btn.clicked.connect(self._toggle_play)
        self.play_btn.setEnabled(False)
        transport.addWidget(self.play_btn)
        for text, step in (("⏮", -1000000), ("◀", -1), ("▶|", 1)):
            btn = QtWidgets.QPushButton(text)
            btn.setFixedWidth(36)
            btn.clicked.connect(lambda _, s=step: self._step(s))
            transport.addWidget(btn)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setEnabled(False)
        self.slider.valueChanged.connect(self._slider_moved)
        transport.addWidget(self.slider, stretch=1)
        self.counter = QtWidgets.QLabel("—")
        self.counter.setStyleSheet("font-family: monospace;")
        self.counter.setMinimumWidth(96)
        self.counter.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        transport.addWidget(self.counter)

        options = QtWidgets.QHBoxLayout()
        left.addLayout(options)
        options.addWidget(QtWidgets.QLabel("Play at"))
        self.play_fps = QtWidgets.QDoubleSpinBox()
        self.play_fps.setRange(0.1, 240.0)
        self.play_fps.setValue(15.0)
        self.play_fps.setDecimals(1)
        self.play_fps.setSuffix(" fps")
        self.play_fps.valueChanged.connect(self._retime)
        options.addWidget(self.play_fps)
        self.real_time = QtWidgets.QPushButton("Real time")
        self.real_time.setToolTip(
            "Play at the rate the frames were actually captured.")
        self.real_time.clicked.connect(self._use_real_time)
        options.addWidget(self.real_time)
        self.auto_contrast = QtWidgets.QCheckBox("Stretch contrast")
        self.auto_contrast.setToolTip(
            "Scale each frame between its own darkest and brightest pixel. "
            "Good for seeing faint detail — but it changes frame to frame, "
            "so don't judge brightness by it.")
        self.auto_contrast.toggled.connect(lambda _: self._render())
        options.addWidget(self.auto_contrast)
        options.addStretch(1)

        # sidebar: what there is to play, and what it was taken with. It
        # scrolls, like the Camera tab's panel: on a short window its groups
        # keep their size instead of being squeezed below it (squeezed, Qt
        # crashed laying out the Vessels legend)
        side = QtWidgets.QVBoxLayout()
        panel = QtWidgets.QWidget()
        panel.setLayout(side)
        panel.setFixedWidth(300)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        scroll.setFixedWidth(300 + scroll.style().pixelMetric(QtWidgets.QStyle.PM_ScrollBarExtent))
        layout.addWidget(scroll)

        buttons = QtWidgets.QHBoxLayout()
        side.addLayout(buttons)
        refresh = QtWidgets.QPushButton("⟳ Refresh")
        refresh.clicked.connect(lambda: self.refresh())
        buttons.addWidget(refresh)
        self.browse_btn = browse = QtWidgets.QPushButton("Open…")
        browse.clicked.connect(self._browse)
        buttons.addWidget(browse)

        self.listing = QtWidgets.QListWidget()
        self.listing.itemSelectionChanged.connect(self._selection_changed)
        side.addWidget(self.listing, stretch=1)

        stab_box = QtWidgets.QGroupBox("Stabilization")
        stab = QtWidgets.QFormLayout(stab_box)
        self.method_combo = QtWidgets.QComboBox()
        self.method_combo.setToolTip(
            "Translation: validated against synthetic ground truth.\n"
            "Non-rigid: also corrects rotation and magnification between "
            "fixations; experimental — not yet validated the same way.")
        if self.analysis:
            for key, info in self.analysis[0].METHODS.items():
                self.method_combo.addItem(info["label"], key)
        self.method_combo.currentIndexChanged.connect(lambda _: self._load_result())
        stab.addRow("Method", self.method_combo)
        self.view_combo = QtWidgets.QComboBox()
        for label, key in (("Raw", "raw"), ("Stabilized", "stabilized"),
                           ("Stabilized mean", "mean"), ("Vessel network", "network")):
            self.view_combo.addItem(label, key)
        self.view_combo.setToolTip(
            "Stabilized: the frames the stabilization used, each warped by its "
            "correction; the frames it left out are skipped.\n"
            "Stabilized mean: the average of the frames used; magenta marks "
            "regions too few frames saw.\n"
            "Vessel network: the vessels limbusmap found in the burst, on its own\n"
            "stabilised mean (wheel to zoom, drag to pan).\n"
            "S switches between Raw and Stabilized.")
        self.view_combo.currentIndexChanged.connect(lambda _: self._view_changed())
        stab.addRow("View", self.view_combo)
        self.stab_btn = QtWidgets.QPushButton("Stabilize")
        self.stab_btn.clicked.connect(self._stabilize_clicked)
        stab.addRow(self.stab_btn)
        self.stab_status = QtWidgets.QLabel("")
        self.stab_status.setWordWrap(True)
        stab.addRow(self.stab_status)
        side.addWidget(stab_box)

        vessel_box = QtWidgets.QGroupBox("Vessels")
        outer = QtWidgets.QVBoxLayout(vessel_box)
        outer.addWidget(self._network_panel())
        # the earlier segmenters, behind the setting below
        self.legacy_panel = QtWidgets.QWidget()
        vbox = QtWidgets.QVBoxLayout(self.legacy_panel)
        vbox.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self.legacy_panel)
        self.legacy_check = QtWidgets.QCheckBox("Use the earlier segmenters")
        self.legacy_check.setToolTip(
            "The vessel finders the app used before limbusmap (analysis/segmentation:\n"
            "the stabilization mask and vesselmap), drawn over playback of a\n"
            "stabilization result. Off: limbusmap finds the vessels.")
        self.legacy_check.setChecked(self.legacy)
        self.legacy_check.toggled.connect(self._legacy_toggled)
        outer.addWidget(self.legacy_check)
        seg_row = QtWidgets.QHBoxLayout()
        seg_row.addWidget(QtWidgets.QLabel("Segmenter"))
        self.segmenter_combo = QtWidgets.QComboBox()
        self.segmenter_combo.setToolTip(
            "Which segmentation finds the vessels: one file each in "
            "analysis/segmentation/plugins (see the README there). Each keeps "
            "its own result, so switching compares them. \u27f3 Refresh picks up "
            "a new or changed one.")
        self.segmenter_combo.currentIndexChanged.connect(lambda _: self._segmenter_changed())
        seg_row.addWidget(self.segmenter_combo, stretch=1)
        vbox.addLayout(seg_row)
        self.vessel_show = QtWidgets.QCheckBox("Show on playback  (V)")
        self.vessel_show.setChecked(True)
        self.vessel_show.setToolTip(
            "Draw the vessels found on the stabilized mean over every view. On "
            "raw frames they follow the eye through each frame's stabilization; "
            "frames without a correction show none.")
        vbox.addWidget(self.vessel_show)
        grid = QtWidgets.QGridLayout()
        grid.setContentsMargins(18, 0, 0, 0)
        self.vessel_parts = {}
        for n, (key, label, tip) in enumerate((
                ("centrelines", "Centrelines", "Each vessel's centreline."),
                ("walls", "Widths", "The lumen walls: the radius measured along "
                                    "the centreline, either side of it."),
                ("ids", "IDs", "Vessel numbers. They are NOT stable between "
                               "runs: re-finding vessels renumbers them."),
                ("junctions", "Junctions", "Where vessels meet, by kind."),
                ("masks", "Masks", "The segmenter's mask layers, tinted (on the "
                                   "stabilized views; a mask can't follow a raw "
                                   "frame's correction the way a line can)."))):
            box = QtWidgets.QCheckBox(label)
            # a full-frame map is ~1500 vessels: their numbers hide the image
            box.setChecked(key not in ("walls", "ids", "masks"))
            box.setToolTip(tip)
            box.toggled.connect(lambda _: self._render())
            grid.addWidget(box, n // 2, n % 2)
            self.vessel_parts[key] = box
        vbox.addLayout(grid)
        self.vessel_show.toggled.connect(self._vessel_show_toggled)
        # the legend: what this overlay contains, drawn with the very markers
        # and tints the overlay uses
        self.legend = QtWidgets.QGridLayout()
        self.legend.setContentsMargins(18, 0, 0, 0)
        self.legend.setHorizontalSpacing(4)
        vbox.addLayout(self.legend)
        self.vessel_btn = QtWidgets.QPushButton("Find vessels")
        self.vessel_btn.setToolTip(
            "Run the chosen segmenter on this result's stabilized mean, in a "
            "separate process.")
        self.vessel_btn.clicked.connect(self._vessels_clicked)
        self.vessel_files_btn = QtWidgets.QPushButton("Open folder")
        self.vessel_files_btn.setToolTip(
            "The segmenter's result folder: the overlay, and whatever else it "
            "wrote (vesselmap: map.json, the interactive map_digraph.html, ...).")
        self.vessel_files_btn.clicked.connect(self._open_vessel_folder)
        buttons = QtWidgets.QHBoxLayout()
        buttons.addWidget(self.vessel_btn, stretch=1)
        buttons.addWidget(self.vessel_files_btn)
        vbox.addLayout(buttons)
        self.vessel_status = QtWidgets.QLabel("")
        self.vessel_status.setWordWrap(True)
        vbox.addWidget(self.vessel_status)
        side.addWidget(vessel_box)
        self.vessel_box = vessel_box
        self._fill_segmenters()

        # progress of whichever analysis job is running
        self.job_log = QtWidgets.QPlainTextEdit()
        self.job_log.setReadOnly(True)
        self.job_log.setMaximumBlockCount(400)
        self.job_log.setFixedHeight(90)
        self.job_log.setStyleSheet("font-family: monospace; font-size: 10px;")
        self.job_log.setVisible(False)
        side.addWidget(self.job_log)

        # keys, while the Review tab has focus
        for key, slot in (("V", self._v_key),
                          ("S", self._toggle_stabilized)):
            sc = QtWidgets.QShortcut(QtGui.QKeySequence(key), self)
            sc.setContext(QtCore.Qt.WidgetWithChildrenShortcut)
            sc.activated.connect(slot)

        if not self.analysis:
            for w in (self.method_combo, self.stab_btn):
                w.setEnabled(False)
            for n in range(3):          # Raw and Vessel network still work
                self.view_combo.model().item(n).setEnabled(n == 0)
            self.legacy_panel.setEnabled(False)
            self.stab_status.setText(
                "Unavailable: the analysis/stabilize folder wasn't found "
                "beside the app.")
        self._legacy_shown()

        info_box = QtWidgets.QGroupBox("Capture")
        self.info_form = QtWidgets.QFormLayout(info_box)
        side.addWidget(info_box)

        frame_box = QtWidgets.QGroupBox("This frame")
        self.frame_form = QtWidgets.QFormLayout(frame_box)
        side.addWidget(frame_box)

    # ---- listing -----------------------------------------------------------
    def refresh(self, select=None):
        """Rescan the output folder, and the segmenters; optionally select a
        given capture."""
        self._fill_segmenters()
        folder = self.main.output_dir
        entries = []
        try:
            for name in os.listdir(folder):
                path = os.path.join(folder, name)
                if os.path.isdir(path) and glob.glob(
                        os.path.join(path, "frame_*.tif")):
                    entries.append(path)
                elif name.lower().endswith((".mp4", ".mkv", ".avi")):
                    entries.append(path)
        except OSError:
            pass
        entries.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        self.listing.blockSignals(True)
        self.listing.clear()
        for path in entries:
            label = os.path.basename(path)
            if os.path.isdir(path):
                label += f"   ({len(glob.glob(os.path.join(path, '*.tif')))} tif)"
            item = QtWidgets.QListWidgetItem(label)
            item.setData(QtCore.Qt.UserRole, path)
            self.listing.addItem(item)
        self.listing.blockSignals(False)
        if select:
            select = os.path.normcase(os.path.abspath(select))
            for row in range(self.listing.count()):
                item = self.listing.item(row)
                stored = os.path.normcase(os.path.abspath(
                    item.data(QtCore.Qt.UserRole)))
                if stored == select:
                    self.listing.setCurrentRow(row)
                    return
        if self.source is None and self.listing.count():
            self.listing.setCurrentRow(0)

    def _selection_changed(self):
        item = self.listing.currentItem()
        if item:
            self.load(item.data(QtCore.Qt.UserRole))

    def _browse(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Choose a folder of captures", self.main.output_dir)
        if path:
            self.main.output_dir = path
            self.refresh()

    # ---- loading and playback ---------------------------------------------
    def clear(self, text="Nothing selected yet."):
        """No capture in view, and the reason."""
        self._stop()
        if self.source is not None and hasattr(self.source, "close"):
            self.source.close()
        self.source = None
        self.view_stack.setCurrentWidget(self.view)
        self.view.setPixmap(QtGui.QPixmap())
        self.view.setText(text)
        self._fill(self.info_form, [])
        self._fill(self.frame_form, [])
        self.play_btn.setEnabled(False)
        self.slider.setEnabled(False)
        self.counter.setText("—")
        self._load_result()

    def load(self, path):
        self._stop()
        if self.source is not None and hasattr(self.source, "close"):
            self.source.close()
        try:
            self.source = (BurstSource(path) if os.path.isdir(path)
                           else VideoSource(path))
        except Exception as exc:
            self.clear(str(exc))
            return
        count = len(self.source)
        self.index = 0
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, count - 1))
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self.slider.setEnabled(count > 1)
        self.play_btn.setEnabled(count > 1)
        self._use_real_time()
        self._fill(self.info_form, self.source.summary())
        self._load_result()

    def _use_real_time(self):
        if self.source is not None:
            self.play_fps.setValue(
                min(max(self.source.fps, self.play_fps.minimum()),
                    self.play_fps.maximum()))

    def _retime(self, value):
        if self.timer.isActive():
            self.timer.start(max(4, int(1000.0 / max(value, 0.1))))

    def _toggle_play(self):
        if self.timer.isActive():
            self._stop()
        elif self.source is not None and self.view_combo.currentData() not in ("mean", "network"):
            self.play_btn.setText("⏸")
            self.timer.start(max(4, int(1000.0 / self.play_fps.value())))

    def _stop(self):
        self.timer.stop()
        self.play_btn.setText("▶")

    def _used_only(self):
        """The used frames when the Stabilized view is on (it shows only the
        frames the stabilization used), else None: every frame."""
        if (self.source is None or self.view_combo.currentData() != "stabilized"
                or not (self.result and self.result.ok)):
            return None
        return self.result.used_frames(len(self.source))

    def _go_to(self, index):
        self.index = index
        self.slider.blockSignals(True)
        self.slider.setValue(index)
        self.slider.blockSignals(False)

    def _advance(self):
        if self.source is None:
            self._stop()
            return
        used = self._used_only()
        if used is not None:
            if not used:
                self._stop()
                self._render()
                return
            k = bisect.bisect_right(used, self.index)
            self._go_to(used[k] if k < len(used) else used[0])     # loop
        elif self.index + 1 >= len(self.source):
            self._go_to(0)          # loop: a burst is usually seconds long
        else:
            self._go_to(self.index + 1)
        self._render()

    def _step(self, delta):
        if self.source is None:
            return
        self._stop()
        used = self._used_only()
        if used:
            # to the next (or previous) frame the stabilization used
            if delta > 0:
                k = bisect.bisect_right(used, self.index) + delta - 1
            else:
                k = bisect.bisect_left(used, self.index) + delta
            self.slider.setValue(used[max(0, min(len(used) - 1, k))])
            return
        self.slider.setValue(
            max(0, min(len(self.source) - 1, self.index + delta)))

    def _slider_moved(self, value):
        used = self._used_only()
        if used and not self.result.used(value):
            # onto a frame the stabilization left out (arrow keys, the wheel):
            # on to the next one it used, the way the slider moved
            k = bisect.bisect_left(used, value)
            if value > self.index:
                value = used[k] if k < len(used) else used[-1]
            else:
                value = used[k - 1] if k > 0 else used[0]
            self._go_to(value)
        self.index = value
        self._render()

    # ---- drawing -----------------------------------------------------------
    def _render(self):
        if self.source is None:
            return
        view = self.view_combo.currentData()
        if view == "network":
            self._render_network()
            return
        self.view_stack.setCurrentWidget(self.view)
        if view != "raw" and not (self.result and self.result.ok):
            self.view.setPixmap(QtGui.QPixmap())
            self.view.setText(
                "No stabilization result for this capture and method yet.\n"
                "Press Stabilize, or switch the view to Raw.")
            self._fill(self.frame_form, [])
            return
        if view == "mean":
            self._render_mean()
            return
        used = self._used_only()
        if used is not None:
            if not used:
                self.view.setPixmap(QtGui.QPixmap())
                self.view.setText("The stabilization used none of this capture's frames.\n"
                                  "Switch the view to Raw to see them.")
                self._fill(self.frame_form, [])
                return
            if not self.result.used(self.index):
                k = bisect.bisect_left(used, self.index)
                near = [used[j] for j in (k - 1, k) if 0 <= j < len(used)]
                self._go_to(min(near, key=lambda i: abs(i - self.index)))
        try:
            frame = self.source.frame(self.index)
        except Exception as exc:
            self.view.setText(f"Could not read frame {self.index}:\n{exc}")
            return
        if frame is None:
            return
        shown, note, aligned = frame, None, False
        if view == "stabilized":
            try:
                shown, note, aligned = self.result.stabilize(self.index, frame)
            except Exception as exc:
                shown, note = frame, f"could not stabilize: {exc}"
        image = self._to_8bit(shown)
        if note:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            scale = max(0.5, image.shape[1] / 1400)
            cv2.putText(image, note, (int(10 * scale), int(34 * scale)),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 190, 40),
                        max(1, int(2 * scale)), cv2.LINE_AA)
        # the vessels live in the stabilized frame: drawn as they are on an
        # aligned frame, and carried along this frame's correction on a raw one
        to_frame = None
        if view == "stabilized" and aligned:
            to_frame = lambda p: p
        elif view == "raw" and self.result is not None and self.result.ok:
            to_frame = lambda p, i=self.index: self.result.to_raw(i, p)
        vessels = self._show(image, to_frame, stabilized=view == "stabilized" and aligned)
        self.counter.setText(f"{self.index + 1} / {len(self.source)}")
        # The frame's real pixel range, in sensor DN. A black-looking frame
        # can be dim-but-valid or genuinely empty, and a bright one can be
        # clipped — neither is visible from the picture alone.
        meta = list(self.source.meta(self.index))
        lo, hi = int(frame.min()), int(frame.max())
        top = (1 << int(getattr(self.source, "bit_depth", 8))) - 1
        flag = ("  ⚠ all zero" if hi == 0
                else "  ⚠ saturated" if hi >= top else "")
        meta.append(("Pixel range", f"{lo}–{hi} of {top}{flag}"))
        if view == "stabilized":
            if used:
                note = note or (f"used: {bisect.bisect_left(used, self.index) + 1} of the "
                                f"{len(used)} frames it used")
            meta.append(("Stabilized", note or "used"))
        if vessels:
            meta.append(("Vessels", vessels))
        self._fill(self.frame_form, meta)

    def _vessels_on(self):
        return self.vessels is not None and self.vessel_show.isChecked()

    def _show(self, image, to_frame=None, stabilized=True):
        """Show an 8-bit frame fitted to the view, with the vessels over it
        when they are switched on; to_frame maps the vessels into this frame
        (None: it can't be done for this frame), and masks are drawn only on
        a stabilized frame. Returns what became of the vessels, for the frame
        panel, or None when they are off.

        The vessels are drawn after scaling to the view, not before: a 1 px
        line drawn on the full frame would be thinned away by the scaling."""
        drawn = None
        if self._vessels_on():
            h, w = image.shape[:2]
            size = self.view.size()
            s = min(size.width() / w, size.height() / h)
            if s > 0:
                dw, dh = max(1, round(w * s)), max(1, round(h * s))
                image = cv2.resize(image, (dw, dh), interpolation=(
                    cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR))
                if image.ndim == 2:
                    image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
                parts = {k: box.isChecked() for k, box in self.vessel_parts.items()}
                if to_frame is not None and self.vessels.draw(
                        image, to_frame, (dw / w, dh / h), stabilized=stabilized,
                        still=stabilized, **parts):
                    drawn = f"{len(self.vessels.vessels)} drawn"
                    if parts["masks"] and self.vessels.mask_layers and not stabilized:
                        drawn += " (masks: stabilized views only)"
                else:
                    drawn = "not drawn: no correction for this frame"
        height, width = image.shape[:2]
        if image.ndim == 3:
            qimg = QtGui.QImage(image.data, width, height, 3 * width,
                                QtGui.QImage.Format_RGB888)
        else:
            qimg = QtGui.QImage(image.data, width, height, width,
                                QtGui.QImage.Format_Grayscale8)
        pix = QtGui.QPixmap.fromImage(qimg.copy())
        self.view.setPixmap(pix.scaled(
            self.view.size(), QtCore.Qt.KeepAspectRatio,
            QtCore.Qt.SmoothTransformation))
        return drawn

    def _render_mean(self):
        try:
            rgb, lo, hi, missing = self.result.mean_image()
        except Exception as exc:
            self.view.setPixmap(QtGui.QPixmap())
            self.view.setText(f"Could not read the stabilized mean:\n{exc}")
            return
        vessels = self._show(rgb, lambda p: p)
        self.counter.setText("mean")
        frames = self.result.metrics.get("frames", {})
        self._fill(self.frame_form, [
            ("Showing", f"mean of {frames.get('registered', '?')} frames"),
            ("Display range", f"{lo:.0f}–{hi:.0f} DN (1st–99th pct)"),
            ("No data", f"{100 * missing:.1f}% (magenta)"),
        ] + ([("Vessels", vessels)] if vessels else []))

    # ---- stabilization -------------------------------------------------------
    def _burst_path(self):
        src = self.source
        return src.path if src is not None and getattr(src, "kind", "") == "burst" else None

    def _method(self):
        return self.method_combo.currentData()

    def _load_result(self):
        """Pick up the result for the selected burst and method, if any."""
        self.result = None
        self.vessels = None
        burst = self._burst_path()
        if self.analysis and burst and self._method():
            folder = os.path.join(stabilization_base(burst), self._method(),
                                  os.path.basename(os.path.normpath(burst)))
            if os.path.exists(os.path.join(folder, "metrics.json")):
                try:
                    self.result = StabilizationResult(folder, self.analysis[1])
                except Exception as exc:
                    self.result = None
                    self.job_log.setVisible(True)
                    self.job_log.appendPlainText(f"could not read result: {exc}")
        self._load_overlay()
        self._load_network()
        self._update_stab_status()
        self._render()

    # ---- vessels ---------------------------------------------------------------
    def _segmenter(self):
        return self.segmenters.get(self.segmenter_combo.currentData())

    def _fill_segmenters(self):
        """List the segmenters found now, keeping the one chosen if it's still there."""
        if not self.segmentation:
            return
        try:
            found = self.segmentation.list_segmenters()
        except Exception as exc:
            found = []
            self.vessel_status.setText(f"Could not list the segmenters: {exc}")
        chosen = self.segmenter_combo.currentData()
        self.segmenters = {s.id: s for s in found}
        self.segmenter_combo.blockSignals(True)
        self.segmenter_combo.clear()
        for n, seg in enumerate(found):
            self.segmenter_combo.addItem(seg.label, seg.id)
            self.segmenter_combo.setItemData(n, f"{seg.description}\n\n{seg.path}",
                                             QtCore.Qt.ToolTipRole)
        index = self.segmenter_combo.findData(chosen)
        self.segmenter_combo.setCurrentIndex(index if index >= 0 else 0)
        self.segmenter_combo.blockSignals(False)
        # re-read the overlay too: the segmenter's file may have changed, or
        # it may have been run again from the command line
        self._segmenter_changed()

    def _segmenter_changed(self):
        self._load_overlay()
        self._update_stab_status()
        self._render()

    def _load_overlay(self):
        """The chosen segmenter's overlay of the result in view, if it has one."""
        self.vessels = None
        seg = self._segmenter() if self.segmentation else None
        if seg is not None and self.result is not None and self.result.ok:
            folder = self.segmentation.result_dir(self.result.folder, seg.id)
            if os.path.exists(os.path.join(folder, "overlay.json")):
                try:
                    self.vessels = OverlayView(self.segmentation.overlay.read(folder))
                except Exception as exc:
                    self.job_log.setVisible(True)
                    self.job_log.appendPlainText(f"could not read the {seg.label} overlay: {exc}")
        self._rebuild_legend()

    def _rebuild_legend(self):
        """Junction kinds and mask layers of the overlay in view, as drawn."""
        while self.legend.count():
            old = self.legend.takeAt(0).widget()
            if old is not None:
                # off the panel now: deleteLater alone leaves it drawn until
                # the event loop gets round to it
                old.hide()
                old.setParent(None)
                old.deleteLater()
        entries = []
        if self.vessels is not None:
            for kind in sorted(self.vessels.kinds(), key=lambda k: (k not in JUNCTION_STYLE, k)):
                icon = np.full((14, 14, 3), 48, np.uint8)
                junction_marker(icon, 7, 7, kind)
                entries.append((icon, junction_style(kind)[2]))
            for k, (name, _) in enumerate(self.vessels.mask_layers):
                icon = np.full((14, 14, 3), 48, np.uint8)
                icon[2:12, 2:12] = MASK_RGB[k % len(MASK_RGB)]
                entries.append((icon, name))
        for n, (icon, text) in enumerate(entries):
            swatch = QtWidgets.QLabel()
            swatch.setPixmap(QtGui.QPixmap.fromImage(QtGui.QImage(
                icon.data, 14, 14, 42, QtGui.QImage.Format_RGB888).copy()))
            name = QtWidgets.QLabel(text)
            name.setStyleSheet("font-size: 10px;")
            self.legend.addWidget(swatch, n // 2, 2 * (n % 2))
            self.legend.addWidget(name, n // 2, 2 * (n % 2) + 1)
        self.legend.setColumnStretch(3, 1)
        has_masks = bool(self.vessels is not None and self.vessels.mask_layers)
        self.vessel_parts["masks"].setEnabled(has_masks and self.vessel_show.isChecked())

    # ---- vessels: limbusmap ---------------------------------------------------
    def _network_panel(self):
        """The burst's vessel network found by limbusmap: run, status, how
        it is drawn on the Vessel network view, and its steps."""
        w = QtWidgets.QWidget()
        self.net_panel = w
        lay = QtWidgets.QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Colour"))
        self.net_mode = QtWidgets.QComboBox()
        self.net_mode.addItem("by red-cell speed", "speed")
        self.net_mode.addItem("by diameter class", "diameter")
        self.net_mode.setToolTip("Speed: the corrected estimator of the burst's statistics; grey where\n"
                                 "no speed is reportable. Diameter class: 30 µm and up, 20-30 µm\n"
                                 "(fitted width), under 20 µm (from contrast). Line width: diameter class.")
        self.net_mode.currentIndexChanged.connect(lambda _: self._net_changed())
        row.addWidget(self.net_mode, stretch=1)
        lay.addLayout(row)
        grid = QtWidgets.QGridLayout()
        grid.setContentsMargins(18, 0, 0, 0)
        self.net_parts = {}
        for n, (key, label, tip) in enumerate((
                ("lines", "Vessels  (V)", "Each vessel's centreline: one colour along a vessel, through crossings."),
                ("nodes", "Meeting points", "Junctions (white dots), T-contacts (white rings: a vessel ends on\n"
                                            "another), crossings (yellow rings: vessels pass over one another)."),
                ("arrows", "Flow arrows", "The direction of flow, where the speed is reportable."))):
            box = QtWidgets.QCheckBox(label)
            box.setChecked(True)
            box.setToolTip(tip)
            box.toggled.connect(lambda _: self._net_changed())
            grid.addWidget(box, n, 0)
            self.net_parts[key] = box
        lay.addLayout(grid)
        self.net_legend = QtWidgets.QGridLayout()
        self.net_legend.setContentsMargins(18, 0, 0, 0)
        self.net_legend.setHorizontalSpacing(4)
        lay.addLayout(self.net_legend)
        buttons = QtWidgets.QHBoxLayout()
        self.net_btn = QtWidgets.QPushButton("Find vessels")
        self.net_btn.setToolTip(
            "Run limbusmap on this burst in a separate process: the in-focus span is\n"
            "stabilised, the vessel network fitted, vessels carried through crossings,\n"
            "and each one's diameter, speed and flow direction measured. Every step is\n"
            "kept for the Analysis tab. It runs at the lowest priority and pauses\n"
            "while the camera captures (about 3 min per second of in-focus burst).")
        self.net_btn.clicked.connect(self._net_clicked)
        buttons.addWidget(self.net_btn, stretch=1)
        self.net_steps_btn = QtWidgets.QPushButton("Steps…")
        self.net_steps_btn.setToolTip("Every field the processing computed for this burst, step by step\n(the Analysis tab)")
        self.net_steps_btn.clicked.connect(self._show_steps)
        buttons.addWidget(self.net_steps_btn)
        self.net_folder_btn = QtWidgets.QPushButton("Folder")
        self.net_folder_btn.setToolTip("limbusmap's folder for this burst: the network, the statistics, the steps")
        self.net_folder_btn.clicked.connect(self._open_net_folder)
        buttons.addWidget(self.net_folder_btn)
        lay.addLayout(buttons)
        self.net_status = QtWidgets.QLabel("")
        self.net_status.setWordWrap(True)
        lay.addWidget(self.net_status)
        self._net_job = None        # (folder, burst name) this tab asked limbusmap for
        return w

    def attach_map(self, map_tab):
        """limbusmap runs through the Map tab's queue: one analysis at a time"""
        map_tab.bursts_line.connect(self._bursts_line)
        map_tab.bursts_done.connect(self._bursts_done)
        map_tab.env_ready.connect(self._update_net_status)
        self._update_net_status()

    def _map_tab(self):
        return getattr(self.main, "map_tab", None)

    def _net_target(self):
        """(folder, name, limbusmap's output folder) of the burst in view, or None"""
        burst = self._burst_path()
        if not burst:
            return None
        burst = os.path.abspath(burst)
        return os.path.dirname(burst), maptab.short(burst), analysistab.burst_out(burst)

    def _load_network(self):
        self.network = None
        t = self._net_target()
        if t and os.path.isfile(os.path.join(t[2], "fit", "network.json")):
            try:
                self.network = analysistab.BurstNetwork(t[2])
            except Exception as exc:
                self.job_log.setVisible(True)
                self.job_log.appendPlainText(f"could not read the vessel network: {exc}")
        self._network_key = None
        self._rebuild_net_legend()
        self._update_net_status()

    def _net_changed(self):
        self._rebuild_net_legend()
        if self.view_combo.currentData() == "network":
            self._render_network()

    def _rebuild_net_legend(self):
        while self.net_legend.count():
            old = self.net_legend.takeAt(0).widget()
            if old is not None:
                old.hide()
                old.setParent(None)
                old.deleteLater()
        if self.network is None:
            return
        mode = self.net_mode.currentData()
        entries = [(c, "line", t) for c, _w, t in self.network.legend(mode)]
        entries += [(col, shape, label) for _k, (shape, col, _s, label) in analysistab.NODE_STYLE.items()]
        for n, (col, kind, text) in enumerate(entries):
            sw = QtWidgets.QLabel()
            sw.setPixmap(analysistab.swatch(col, kind))
            name = QtWidgets.QLabel(text)
            name.setStyleSheet("font-size: 10px;")
            self.net_legend.addWidget(sw, n, 0)
            self.net_legend.addWidget(name, n, 1)
        self.net_legend.setColumnStretch(1, 1)

    def _render_network(self):
        self.view_stack.setCurrentWidget(self.netview)
        self.counter.setText("network")
        t = self._net_target()
        if self.network is None:
            if self._network_key != "empty":
                self.netview.message(
                    "No vessel network for this capture yet.\n\nPress Find vessels (Vessels, on the right):\n"
                    "limbusmap finds the vessels in the burst." if t else
                    "The vessel network is found in TIFF bursts.")
                self._network_key = "empty"
            self._fill(self.frame_form, [])
            return
        mode = self.net_mode.currentData()
        parts = {k: b.isChecked() for k, b in self.net_parts.items()}
        key = (self.network.dir, mode, tuple(sorted(parts.items())))
        if key != self._network_key:
            same = isinstance(self._network_key, tuple) and self._network_key[0] == self.network.dir
            state = self.netview.state() if same else None
            self.netview.clear()
            bg = analysistab.background_pixmap(self.network.dir)
            if not bg.isNull():
                self.netview.add_layer("base", bg, z=0)
            analysistab.add_vectors(self.netview.scene(), self.network.layer(mode, **parts), z=5)
            self.netview.lock_extent()
            if state is not None:
                self.netview.set_state(state)
            else:
                self.netview._fitted = False
                self.netview.fit()
            self._network_key = key
        self._fill(self.frame_form, [("Showing", "limbusmap's stabilised mean")] + self.network.summary())

    def _net_clicked(self):
        mt = self._map_tab()
        t = self._net_target()
        if mt is None or t is None:
            return
        folder, name, out = t
        if mt.bursts_state(folder, name):
            mt.cancel_bursts(folder, name)
            return
        redo = os.path.isfile(os.path.join(out, "fit.json"))      # a finished run: from its frames again
        if redo and not analysistab.confirm_redo(self, name):
            return
        self._net_job = (folder, name)
        self.job_log.clear()
        self.job_log.setVisible(True)
        self.job_log.appendPlainText(f"finding vessels in {name} with limbusmap (every step kept)…")
        mt.request_bursts(folder, [name], redo=redo)
        self._update_net_status()

    def _bursts_line(self, ln):
        if self._net_job is not None:
            self.job_log.appendPlainText(ln)

    def _bursts_done(self, folder, names, code):
        mine = self._net_job is not None and os.path.normcase(self._net_job[0]) == os.path.normcase(folder) \
            and self._net_job[1] in names
        if mine:
            self.job_log.appendPlainText("finished" if code == 0 else "cancelled" if code == -1
                                         else f"exited with code {code}")
            self._net_job = None
        t = self._net_target()
        if t and os.path.normcase(t[0]) == os.path.normcase(folder) and t[1] in names:
            self._load_network()
            if mine and code == 0 and self.network is not None and not self.legacy:
                self.view_combo.setCurrentIndex(self.view_combo.findData("network"))
            self._render()
        self._update_net_status()

    def _update_net_status(self):
        if not hasattr(self, "net_btn"):
            return
        mt = self._map_tab()
        t = self._net_target()
        state = mt.bursts_state(t[0], t[1]) if (mt is not None and t) else None
        self.net_folder_btn.setEnabled(bool(t and os.path.isdir(t[2])))
        self.net_steps_btn.setEnabled(bool(t))
        if state:
            self.net_btn.setText("Cancel")
            self.net_btn.setEnabled(True)
            self.net_status.setText("Finding vessels… progress below." if state == "running" else
                                    "Waiting: another analysis is running (Map tab); this one starts after it.")
            return
        self.net_btn.setText("Re-run" if self.network is not None else "Find vessels")
        env = getattr(mt, "env", "missing") if mt is not None else "missing"
        ok_name = bool(t) and os.path.basename(self._burst_path().rstrip("\\/")).startswith("burst_")
        self.net_btn.setEnabled(bool(t) and ok_name and env is None)
        if not t:
            text = "Vessels are found in TIFF bursts."
        elif not ok_name:
            text = "limbusmap works on the recorder's burst_ folders."
        elif env == "checking":
            text = "Checking the vessel map's packages…"
        elif env is not None:
            what, fix = env if isinstance(env, tuple) else (str(env), "")
            text = f"limbusmap cannot run here: {what} Fix: {fix}"
        elif self.network is not None:
            n = self.network
            when = time.strftime("%Y-%m-%d %H:%M", time.localtime(
                os.path.getmtime(os.path.join(n.dir, "fit", "network.json"))))
            text = (f"{len(n.vessels)} vessels, {len(n.speeds)} with a speed. Found {when}; "
                    "shown on the Vessel network view.")
        else:
            fit = maptab.read_json(os.path.join(t[2], "fit.json"), {})
            text = (f"limbusmap found no network: {fit.get('why')}" if fit and not fit.get("ok") else
                    "Not found yet. Find vessels runs limbusmap on this burst.")
        self.net_status.setText(text)

    def _open_net_folder(self):
        t = self._net_target()
        if t and os.path.isdir(t[2]):
            open_in_file_manager(t[2])

    def _show_steps(self):
        t = self._net_target()
        tab = getattr(self.main, "analysis_tab", None)
        if t and tab is not None:
            self.main.tabs.setCurrentWidget(tab)
            tab.show_burst(self._burst_path())

    def _v_key(self):
        """V: the vessels on or off"""
        if self.legacy:
            self.vessel_show.toggle()
        else:
            self.net_parts["lines"].toggle()

    def _legacy_toggled(self, on):
        self.legacy = bool(on)
        app_settings().setValue("review/legacy_segmenters", self.legacy)
        if self.legacy:
            self.segmentation = _segmentation_module()
            self._fill_segmenters()
        else:
            self.segmentation = None
            self.segmenters = {}
            self.vessels = None
            self._rebuild_legend()
        self._legacy_shown()
        self._load_result()

    def _legacy_shown(self):
        self.legacy_panel.setVisible(self.legacy)
        self.net_panel.setVisible(not self.legacy)
        if self.legacy and not self.segmentation:
            self.legacy_panel.setEnabled(False)
            self.vessel_status.setText(
                "Unavailable: the analysis/segmentation folder wasn't found "
                "beside the app.")
        elif self.legacy and self.analysis:
            self.legacy_panel.setEnabled(True)

    def _running(self, job):
        """Whether `job` is running, and whether on the burst and method in view."""
        if self.proc is None or self._run[2] != job:
            return False, False
        return True, self._run[:2] == (self._burst_path(), self._method())

    def _update_stab_status(self):
        if not self.analysis:
            return
        self._update_vessel_status()
        burst = self._burst_path()
        running, mine = self._running("stabilize")
        if running:
            self.stab_btn.setText("Cancel")
            self.stab_btn.setEnabled(mine)
            if not mine:
                self.stab_status.setText(
                    f"Busy: stabilizing {os.path.basename(self._run[0])} "
                    f"({self._run[1]}).")
                return
            self.stab_status.setText("Stabilizing… progress below.")
            return
        self.stab_btn.setText("Stabilize")
        # one analysis job at a time: they share the CPU and the result folder
        self.stab_btn.setEnabled(bool(burst) and self.proc is None)
        if not burst:
            self.stab_status.setText("Stabilization works on TIFF bursts.")
            return
        methods = self.analysis[0]
        lines = []
        if methods.METHODS[self._method()]["experimental"]:
            lines.append("Experimental: not yet validated against ground truth.")
        rec = self.result.metrics if self.result else None
        if rec is None:
            lines.append("Not stabilized with this method yet.")
        elif rec.get("status") != "ok":
            lines.append(f"Skipped: {rec.get('skip_reason', 'unknown reason')}")
            self.stab_btn.setText("Re-run")
        else:
            frames = rec.get("frames", {})
            when = str(rec.get("processing", {}).get("finished_utc", ""))[:16].replace("T", " ")
            lines.append(
                f"Stability index {rec.get('stability_index', 0):.3f} · usable "
                f"{100 * rec.get('usable_fraction', 0):.0f}% "
                f"({frames.get('registered', '?')}/{frames.get('total', '?')})")
            rejected = sum((frames.get("rejected_by_gate") or {}).values())
            extra = frames.get("rejected_by_template")
            lines.append(f"Rejected: {rejected} by gate"
                         + (f", {extra} by template" if extra is not None else "")
                         + f" · {when} UTC")
            nr = rec.get("diagnostics", {}).get("nonrigid", {})
            if nr.get("fallback_reason"):
                lines.append(f"Translation fallback: {nr['fallback_reason']}.")
            self.stab_btn.setText("Re-run")
        if rec is not None:
            try:
                current = methods.is_current(burst, stabilization_base(burst), self._method())
            except Exception:
                current = False
            if not current:
                lines.append("⚠ Made with older code or settings — re-run to update.")
        self.stab_status.setText("\n".join(lines))

    def _update_vessel_status(self):
        if not self.segmentation:
            return
        burst = self._burst_path()
        seg = self._segmenter()
        job = f"vessels:{seg.id}" if seg else None
        running, mine = self._running(job)
        self.vessel_btn.setText("Cancel" if mine else "Re-run" if self.vessels else "Find vessels")
        self.segmenter_combo.setEnabled(not mine)
        self.vessel_files_btn.setEnabled(self._vessel_folder() is not None)
        if running:
            self.vessel_btn.setEnabled(mine)
            self.vessel_status.setText("Finding vessels… progress below.")
            return
        stabilized = self.result is not None and self.result.ok
        self.vessel_btn.setEnabled(stabilized and seg is not None and self.proc is None)
        if self.proc is not None:
            text = f"Busy: {self._run[3]}."
        elif seg is None:
            text = ("No segmenters found: add one to analysis/segmentation/plugins, "
                    "then press \u27f3 Refresh.")
        elif not burst:
            text = "Vessels are found on a stabilized TIFF burst."
        elif not stabilized:
            text = "Stabilize with this method first: vessels are found on its stabilized mean."
        elif self.vessels is None:
            text = f"Not found with {seg.label} on this result yet."
        else:
            text = (self.vessels.summary + "\nFound "
                    + time.strftime("%Y-%m-%d %H:%M", time.localtime(self.vessels.made)))
            for note in self.segmentation.overlay.staleness(
                    self.vessels.doc, self.result.folder, seg):
                text += f"\n\u26a0 {note[0].upper() + note[1:]} — re-run to update."
        self.vessel_status.setText(text)

    def _vessel_folder(self):
        seg = self._segmenter()
        if seg is None or self.result is None or not self.result.ok:
            return None
        folder = self.segmentation.result_dir(self.result.folder, seg.id)
        return folder if os.path.isdir(folder) else None

    def _open_vessel_folder(self):
        folder = self._vessel_folder()
        if folder:
            open_in_file_manager(folder)

    def _vessel_show_toggled(self, on):
        for box in self.vessel_parts.values():
            box.setEnabled(on)
        self._rebuild_legend()          # Masks stays off without mask layers
        self._render()

    def _toggle_stabilized(self):
        """S: flip between the raw and the stabilized frames."""
        target = "raw" if self.view_combo.currentData() == "stabilized" else "stabilized"
        self.view_combo.setCurrentIndex(self.view_combo.findData(target))

    def _view_changed(self):
        if self.view_combo.currentData() in ("mean", "network"):
            self._stop()
        self._render()

    def _stabilize_clicked(self):
        if self.proc is not None:
            self._cancel_job()
            return
        burst = self._burst_path()
        if not burst or not self.analysis:
            return
        method = self._method()
        args = ["-u", "-m", "stabilize", burst, "--method", method,
                "--out", stabilization_base(burst)]
        if self.result is not None:
            args.append("--force")      # the button reads Re-run
        self._start_job("stabilize", args, f"{method}: {os.path.basename(burst)}")

    def _vessels_clicked(self):
        if self.proc is not None:
            self._cancel_job()
            return
        burst = self._burst_path()
        seg = self._segmenter()
        if not burst or seg is None or not (self.result and self.result.ok):
            return
        name = os.path.basename(os.path.normpath(burst))
        args = ["-u", "-m", "segmentation", "run", seg.id, self.result.folder, "--burst", burst]
        self._start_job(f"vessels:{seg.id}", args,
                        f"finding vessels with {seg.label} in {name} ({self._method()})")

    def _start_job(self, job, args, title):
        """Run an analysis package (python -m ...) on the burst in view."""
        proc = QtCore.QProcess(self)
        proc.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        env = QtCore.QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONPATH", ANALYSIS_DIR)
        env.insert("PYTHONIOENCODING", "utf-8")
        env.insert("PYTHONUNBUFFERED", "1")
        proc.setProcessEnvironment(env)
        proc.setWorkingDirectory(ANALYSIS_DIR)
        proc.readyReadStandardOutput.connect(self._proc_output)
        proc.finished.connect(self._proc_finished)
        self.job_log.clear()
        self.job_log.setVisible(True)
        self.job_log.appendPlainText(title)
        # a separate process: the window stays responsive, and a crash in
        # the analysis can't take the recorder down with it
        self.proc = proc
        self._run = (self._burst_path(), self._method(), job, title)
        proc.start(sys.executable, CHILD_PY_FLAGS + args)
        self._update_stab_status()

    def _proc_output(self):
        if self.proc is None:
            return
        text = bytes(self.proc.readAllStandardOutput()).decode("utf-8", "replace")
        for line in text.splitlines():
            if line.strip():
                self.job_log.appendPlainText(line)

    def _proc_finished(self, code, _status):
        self._proc_output()
        burst, method = self._run[:2]
        self.job_log.appendPlainText("finished" if code == 0 else f"exited with code {code}")
        self.proc = None
        self._run = None
        if self._burst_path() == burst and self._method() == method:
            self._load_result()
        else:
            self._update_stab_status()

    def _cancel_job(self):
        if self.proc is None:
            return
        burst, method, job = self._run[:3]
        self.proc.finished.disconnect(self._proc_finished)
        pid = int(self.proc.processId() or 0)
        if sys.platform == "win32" and pid:
            # Kill the whole tree: a venv's python.exe is only a launcher that
            # runs the real interpreter as a child process, which outlives the
            # launcher for a moment and keeps its files open.
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                           capture_output=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.proc.kill()
        self.proc.waitForFinished(5000)
        self.proc = None
        self._run = None
        # a killed stabilization can't tidy up: remove its working maps
        # (hundreds of MB), retrying while the dying interpreter holds them open
        name = os.path.basename(os.path.normpath(burst))
        deadline = time.time() + 10
        for m in (("translation", method) if job == "stabilize" else ()):
            work = os.path.join(stabilization_base(burst), m, name, "_work")
            while os.path.exists(work):
                shutil.rmtree(work, ignore_errors=True)
                if not os.path.exists(work) or time.time() > deadline:
                    break
                time.sleep(0.2)
        self.job_log.appendPlainText("cancelled")
        self._load_result()

    def shutdown(self):
        """Called when the window closes: don't leave an analysis running."""
        if self.proc is not None:
            self._cancel_job()

    def _to_8bit(self, frame):
        if frame.dtype != np.uint16:
            return np.ascontiguousarray(frame)
        if self.auto_contrast.isChecked():
            lo, hi = int(frame.min()), int(frame.max())
            scale = 255.0 / max(hi - lo, 1)
            out = (frame.astype(np.float32) - lo) * scale
            return np.ascontiguousarray(out.clip(0, 255).astype(np.uint8))
        # TIFF bursts hold right-aligned sensor DN, so scale by the real
        # bit depth rather than assuming the top 8 bits are the picture
        shift = max(0, int(getattr(self.source, "bit_depth", 12)) - 8)
        return np.ascontiguousarray((frame >> shift).astype(np.uint8))

    @staticmethod
    def _fill(form, pairs):
        while form.rowCount():
            form.removeRow(0)
        for label, value in pairs:
            widget = QtWidgets.QLabel(str(value))
            widget.setStyleSheet("font-family: monospace;")
            form.addRow(label, widget)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._render()


# ----------------------------------------------------------------------------
# GUI
# ----------------------------------------------------------------------------

# ----------------------------------------------------------------------------
# focus overlay: drawing it, remembering its settings, the optional clicks
# ----------------------------------------------------------------------------

def app_settings():
    """Where the app remembers choices between sessions (an INI file in the
    user's settings folder: %APPDATA%\\LIMBUS\\recorder.ini on Windows)."""
    return QtCore.QSettings(QtCore.QSettings.IniFormat, QtCore.QSettings.UserScope,
                            "LIMBUS", "recorder")


# Blurred to sharp: plasma, from deep blue through magenta and orange to
# bright yellow. Its brightness rises steadily, and blue against yellow is
# the colour contrast peripheral vision keeps best.
SHARPNESS_RGB = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(-1, 1),
                                  cv2.COLORMAP_PLASMA)[:, 0, ::-1].copy()
SHARPNESS_MAX_AGE_S = 1.0     # an older measurement is not drawn
DEFAULT_OVERLAY_OPACITY = 40  # percent


def sharpness_color(score, alpha=255):
    r, g, b = SHARPNESS_RGB[int(round(np.clip(score, 0.0, 1.0) * 255))]
    return QtGui.QColor(int(r), int(g), int(b), int(alpha))


def sharpness_legend(width=90, height=14):
    """The colour scale, blurred (left) to sharp (right)."""
    img = np.ascontiguousarray(
        np.repeat(SHARPNESS_RGB[np.linspace(0, 255, width).astype(int)][None], height, 0))
    qimg = QtGui.QImage(img.data, width, height, 3 * width, QtGui.QImage.Format_RGB888)
    return QtGui.QPixmap.fromImage(qimg.copy())


def paint_sharpness(pix, result, opacity, shift=(0.0, 0.0)):
    """Draw a SharpnessResult over a preview pixmap, in place: each grid cell
    washed with its colour, a frame around the best-focused cell, and a bar
    at the right edge filled to the whole frame's sharpness, with a white
    line at the best cell's and a thin one at the best the frame has been
    lately. shift: how far (x, y, in pixmap pixels) the image in the pixmap
    has been moved; the grid moves with it, off the border that leaves."""
    w, h = pix.width(), pix.height()
    rows, cols = result.cells.shape
    p = QtGui.QPainter(pix)
    p.setPen(QtCore.Qt.NoPen)
    p.translate(int(round(shift[0])), int(round(shift[1])))
    alpha = 255 * opacity / 100.0
    xs = np.linspace(0, w, cols + 1).round().astype(int)
    ys = np.linspace(0, h, rows + 1).round().astype(int)
    for r in range(rows):
        for c in range(cols):
            s = result.cells[r, c]
            if np.isfinite(s):
                p.fillRect(xs[c], ys[r], xs[c + 1] - xs[c], ys[r + 1] - ys[r],
                           sharpness_color(s, alpha))
    if result.best_cell is not None:
        r, c, _ = result.best_cell
        t = max(3, w // 160)
        rect = QtCore.QRect(xs[c], ys[r], xs[c + 1] - xs[c], ys[r + 1] - ys[r])
        p.setBrush(QtCore.Qt.NoBrush)
        p.setPen(QtGui.QPen(QtGui.QColor(0, 0, 0, 200), t + 4))
        p.drawRect(rect.adjusted(t, t, -t, -t))
        p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255), t))
        p.drawRect(rect.adjusted(t, t, -t, -t))
    p.resetTransform()
    # the bar: opaque whatever the opacity, so it can be read at a glance
    bw = max(18, w // 20)
    x0 = w - bw
    p.setPen(QtCore.Qt.NoPen)
    p.fillRect(x0, 0, bw, h, QtGui.QColor(0, 0, 0, 170))
    fill = int(round(result.whole * h))
    if fill > 0:
        p.fillRect(x0, h - fill, bw, fill, sharpness_color(result.whole))
    lt = max(3, h // 100)
    if result.best_cell is not None:
        y = int(round(h - result.best_cell[2] * h))
        y = min(max(y, lt // 2), h - lt // 2)
        p.fillRect(x0, y - lt // 2, bw, lt, QtGui.QColor(255, 255, 255))
    if result.mode == "absolute" and result.whole_best > 0:
        y = int(round(h - result.whole_best * h))
        y = min(max(y, 1), h - 1)
        p.fillRect(x0, y - 1, bw, 2, QtGui.QColor(200, 200, 200))
    p.end()


class FocusClicker:
    """Clicks faster as the whole frame gets sharper: about 1.5 a second
    when blurred, 12 when sharp. QtMultimedia is loaded only when the clicks
    are switched on; without it (or a sound device) start() says why.
    score() gives the sharpness now, or None while there is none to hear."""

    def __init__(self, parent, score):
        self.parent = parent
        self.effect = None
        self.score = score
        self.timer = QtCore.QTimer(parent)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._tick)

    def start(self):
        if self.effect is None:
            try:
                from PyQt5 import QtMultimedia
                import tempfile
                import wave
                path = os.path.join(tempfile.gettempdir(), "limbus_focus_click.wav")
                rate = 22050
                t = np.arange(int(0.012 * rate)) / rate
                tone = np.sin(2 * np.pi * 2000 * t) * np.exp(-t / 0.003)
                with wave.open(path, "wb") as f:
                    f.setnchannels(1)
                    f.setsampwidth(2)
                    f.setframerate(rate)
                    f.writeframes((tone * 20000).astype("<i2").tobytes())
                effect = QtMultimedia.QSoundEffect(self.parent)
                effect.setSource(QtCore.QUrl.fromLocalFile(path))
                effect.setVolume(0.6)
                self.effect = effect
            except Exception as exc:
                return f"No sound: {exc}"
        self.timer.start(100)
        return None

    def stop(self):
        self.timer.stop()

    def _tick(self):
        score = self.score()
        if score is not None and self.effect is not None:
            self.effect.play()
        s = 0.0 if score is None else float(np.clip(score, 0.0, 1.0))
        self.timer.start(int(1000 / (1.5 * 8.0 ** s)))


class MainWindow(QtWidgets.QMainWindow):
    # from the live stabilizer's own thread, delivered in the GUI thread
    live_results = QtCore.pyqtSignal(list, dict)
    live_state = QtCore.pyqtSignal(str, str)
    # from the focus overlay's worker thread: a SharpnessResult
    sharpness_ready = QtCore.pyqtSignal(object)
    # a burst or video is on disk: {"path", "kind", "frames", "seconds"}
    capture_saved = QtCore.pyqtSignal(dict)

    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        # fit comfortably on whatever screen we have (leave room for
        # window decorations and taskbar)
        avail = QtWidgets.QApplication.primaryScreen().availableGeometry()
        self.resize(min(1100, int(avail.width() * 0.94)),
                    min(660, int(avail.height() * 0.88)))

        self.cam_thread = None
        self.recording = False
        self.record_started = None
        self._finishing = None
        self._press_action = None
        self._press_time = 0.0
        # default to the camera's higher bit depth for dynamic range;
        # cameras without one fall back to 8-bit automatically
        self.want12 = True
        self.pixel_format = None    # explicit choice once connected
        self.roi = None             # (width, height), None = full sensor
        self.bursting = False
        # which control started the running burst — "record" (the hold/tap
        # Record button, open-ended) or "panel" (fixed-length Capture burst)
        self._burst_origin = None
        # what the running Record-button capture is ("burst" or "video"),
        # fixed at start so changing the setting mid-capture can't confuse
        # which kind of capture a stop should end
        self._record_kind = None
        # Settings the user has chosen, re-applied after a reconnect: changing
        # the pixel format reloads the camera's factory defaults, which would
        # otherwise switch auto-brightness back on and forget the exposure
        # without saying so.
        self._desired = {}
        self.output_dir = DEFAULT_OUTPUT_DIR
        os.makedirs(self.output_dir, exist_ok=True)

        # A USB foot pedal records for as long as it is held down, like
        # holding the Record button, so both hands stay free
        self.pedal = foot_pedal.FootPedal(self)
        self.pedal.set_models(
            app_settings().value("pedal/models", "", type=str).split(","))
        self.pedal.pressed.connect(self._pedal_pressed)
        self.pedal.released.connect(self._pedal_released)
        self.pedal.present_changed.connect(
            lambda _: self._record_mode_changed())
        self._pedal_action = None

        self._build_ui()
        self._record_mode_changed()
        self._refresh_cameras(auto_connect=True)
        # once the window exists: Windows delivers the pedal's input to it
        QtCore.QTimer.singleShot(0, lambda: self.pedal.start(self))

        self.status_timer = QtCore.QTimer(self)
        self.status_timer.timeout.connect(self._update_status)
        self.status_timer.start(500)

    # ---- UI construction ----------------------------------------------------
    def _build_ui(self):
        self.tabs = QtWidgets.QTabWidget()
        central = QtWidgets.QWidget()
        self.tabs.addTab(central, "Camera")
        self.review = ReviewTab(self)
        self.tabs.addTab(self.review, "Review")
        self.map_tab = maptab.MapTab(self, installed=INSTALLED, child_flags=CHILD_PY_FLAGS)
        self.tabs.addTab(self.map_tab, "Map")
        self.review.attach_map(self.map_tab)
        self.analysis_tab = analysistab.AnalysisTab(self)
        self.tabs.addTab(self.analysis_tab, "Analysis")
        # the guided tutorial: its panel sits beside the tabs, and its button
        # in their top right corner
        self.tour = Tour(self, DEFAULT_OUTPUT_DIR, app_settings)
        self.setCentralWidget(self.tour.around(self.tabs))
        # keep group-box titles clear of their content with large fonts
        self.setStyleSheet(
            "QGroupBox { font-weight: bold; margin-top: 1.2em; }"
            "QGroupBox::title { subcontrol-origin: margin; left: 4px; }")
        layout = QtWidgets.QHBoxLayout(central)

        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        # preview area
        self.preview = QtWidgets.QLabel("Looking for cameras…")
        self.preview.setAlignment(QtCore.Qt.AlignCenter)
        self.preview.setMinimumSize(320, 240)
        self.preview.setStyleSheet(
            "background-color: #202020; color: #aaaaaa; font-size: 16px;")
        self.preview.setSizePolicy(QtWidgets.QSizePolicy.Expanding,
                                   QtWidgets.QSizePolicy.Expanding)
        layout.addWidget(self.preview, stretch=1)

        # right-hand control panel, scrollable so it never forces the
        # window taller than a small screen
        panel = QtWidgets.QWidget()
        side = QtWidgets.QVBoxLayout(panel)
        side.setContentsMargins(4, 0, 4, 0)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        layout.addWidget(scroll)
        self._panel = panel
        self._panel_scroll = scroll

        # camera picker
        cam_row = QtWidgets.QHBoxLayout()
        self.camera_combo = QtWidgets.QComboBox()
        # keep long camera names from forcing the panel wide (the dropdown
        # list still shows the full name)
        self.camera_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.camera_combo.setMinimumContentsLength(14)
        self.camera_combo.activated.connect(self._camera_chosen)
        self.refresh_btn = QtWidgets.QPushButton("⟳")
        self.refresh_btn.setToolTip("Look for cameras again")
        self.refresh_btn.clicked.connect(lambda: self._refresh_cameras())
        cam_row.addWidget(self.camera_combo, stretch=1)
        cam_row.addWidget(self.refresh_btn)
        side.addLayout(cam_row)

        self.camera_label = QtWidgets.QLabel("No camera")
        self.camera_label.setWordWrap(True)
        self.camera_label.setStyleSheet("font-weight: bold;")
        side.addWidget(self.camera_label)

        # record button
        self.record_btn = QtWidgets.QPushButton("●  Record")
        self.record_btn.setMinimumHeight(52)
        self.record_btn.setStyleSheet(
            "QPushButton {font-size: 18px; font-weight: bold;"
            " background-color: #c62828; color: white; border-radius: 8px;}"
            "QPushButton:disabled {background-color: #666666;}")
        self.record_btn.setToolTip(
            "Hold down to capture for as long as you hold.\n"
            "Or tap once to start, and tap again to stop.\n"
            "A USB foot pedal works too: hold it down to capture.")
        self.record_btn.pressed.connect(self._record_pressed)
        self.record_btn.released.connect(self._record_released)
        self.record_btn.setEnabled(False)
        side.addWidget(self.record_btn)

        self.record_hint = QtWidgets.QLabel("")
        self.record_hint.setAlignment(QtCore.Qt.AlignCenter)
        self.record_hint.setWordWrap(True)
        self.record_hint.setStyleSheet("color: #777777; font-size: 11px;")
        side.addWidget(self.record_hint)

        # What the Record button saves. TIFF bursts by default: lossless,
        # all 12 bits, with per-frame metadata. Video stays one step away.
        mode_row = QtWidgets.QHBoxLayout()
        mode_row.addWidget(QtWidgets.QLabel("Record saves"))
        self.record_mode = QtWidgets.QComboBox()
        self.record_mode.addItem("TIFF burst (lossless)", "burst")
        self.record_mode.addItem("Video file", "video")
        self.record_mode.setToolTip(
            "TIFF burst: every frame saved losslessly with all 12 bits, plus "
            "manifest.json and frames.csv.\n"
            "Video file: one compressed file, using the Quality setting.")
        self.record_mode.currentIndexChanged.connect(
            lambda _: self._record_mode_changed())
        mode_row.addWidget(self.record_mode, stretch=1)
        side.addLayout(mode_row)

        self.record_info = QtWidgets.QLabel(" ")
        self.record_info.setAlignment(QtCore.Qt.AlignCenter)
        self.record_info.setWordWrap(True)
        side.addWidget(self.record_info)

        self.snapshot_btn = QtWidgets.QPushButton("\U0001f4f7  Snapshot")
        self.snapshot_btn.setMinimumHeight(36)
        self.snapshot_btn.clicked.connect(self._snapshot)
        self.snapshot_btn.setEnabled(False)
        side.addWidget(self.snapshot_btn)

        # live stabilization: hold the preview steady against eye motion.
        # What is recorded is untouched: bursts and videos stay raw.
        stab_box = QtWidgets.QGroupBox("Stabilized view")
        stab_layout = QtWidgets.QVBoxLayout(stab_box)
        stab_row = QtWidgets.QHBoxLayout()
        self.live_check = QtWidgets.QCheckBox("Stabilize the live view")
        self.live_check.setToolTip(
            "Hold the preview steady against eye motion: every frame is\n"
            "registered on the vessels as it arrives (on the GPU) and shown\n"
            "shifted back into place. Recording and bursts are unaffected:\n"
            "they always save the raw frames. Needs an NVIDIA GPU with\n"
            "PyTorch (CUDA).")
        self.live_check.toggled.connect(self._live_toggled)
        self.relock_btn = QtWidgets.QPushButton("Re-lock")
        self.relock_btn.setToolTip(
            "Lock on afresh, centred on the view now: after moving to\n"
            "another area, say. (After losing the eye it re-locks by itself.)")
        self.relock_btn.clicked.connect(self._live_relock)
        self.relock_btn.setEnabled(False)
        stab_row.addWidget(self.live_check, stretch=1)
        stab_row.addWidget(self.relock_btn)
        stab_layout.addLayout(stab_row)
        self.live_status = QtWidgets.QLabel("Off")
        self.live_status.setWordWrap(True)
        self.live_status.setStyleSheet("color: #555555; font-size: 11px;")
        stab_layout.addWidget(self.live_status)
        side.addWidget(stab_box)
        self.live = None                            # stabilize.live.LiveClient, when on
        self._live_previews = collections.OrderedDict()   # frame number -> preview image
        self._live_offsets = collections.OrderedDict()    # frame number -> (dx, dy, registered)
        self._live_hold = None                      # the last registered offset
        self._live_locked = False
        self._live_times = collections.deque()      # when results arrived, for the rate
        self._live_status_at = 0.0
        self.live_results.connect(self._on_live_results)
        self.live_state.connect(self._on_live_state)
        if not os.path.isfile(os.path.join(ANALYSIS_DIR, "stabilize", "live.py")):
            self.live_check.setEnabled(False)
            self.live_status.setText("Unavailable: analysis/stabilize wasn't found beside the app.")

        # focus overlay: colours over the preview showing how sharp each
        # region is, readable out of the corner of the eye while adjusting
        # the slit lamp. Measured in a worker thread; recording is unaffected.
        self._build_focus_box(side)

        # settings
        settings = self.settings_box = QtWidgets.QGroupBox("Camera settings")
        form = QtWidgets.QFormLayout(settings)
        side.addWidget(settings)

        self.fps_spin = QtWidgets.QDoubleSpinBox()
        self.fps_spin.setRange(1.0, 1000.0)
        self.fps_spin.setValue(DEFAULT_FPS)
        self.fps_spin.setDecimals(1)
        self.fps_spin.setSuffix(" fps")
        self.fps_spin.valueChanged.connect(self._fps_changed)
        form.addRow("Frame rate", self.fps_spin)

        self.rate_warning = QtWidgets.QLabel("")
        self.rate_warning.setWordWrap(True)
        self.rate_warning.setStyleSheet("color: #b35000; font-size: 11px;")
        self.rate_warning.setVisible(False)
        form.addRow("", self.rate_warning)

        self.auto_exp = QtWidgets.QCheckBox("Auto brightness")
        self.auto_exp.toggled.connect(self._auto_exposure_toggled)
        form.addRow(self.auto_exp)

        # exposure in microseconds, the camera's own unit — millisecond steps
        # are far too coarse for short exposures at high frame rates
        self.exp_spin = QtWidgets.QDoubleSpinBox()
        self.exp_spin.setRange(1.0, 1e7)
        self.exp_spin.setValue(10000.0)
        self.exp_spin.setDecimals(0)
        self.exp_spin.setSingleStep(100.0)
        self.exp_spin.setSuffix(" µs")
        self.exp_spin.setKeyboardTracking(False)
        self.exp_spin.valueChanged.connect(self._exposure_changed)
        form.addRow("Exposure", self.exp_spin)

        self.exp_hint = QtWidgets.QLabel("")
        self.exp_hint.setStyleSheet("color: #777777; font-size: 11px;")
        form.addRow("", self.exp_hint)

        self.gain_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.gain_slider.setRange(0, 100)
        self.gain_label = QtWidgets.QLabel("0")
        gain_row = QtWidgets.QHBoxLayout()
        gain_row.addWidget(self.gain_slider)
        gain_row.addWidget(self.gain_label)
        self.gain_slider.valueChanged.connect(self._gain_changed)
        form.addRow("Gain", gain_row)

        self.depth_combo = QtWidgets.QComboBox()
        self.depth_combo.setToolTip(
            "Pixel format the camera sends.\n"
            "Mono8 — 256 grey levels, highest frame rate.\n"
            "Mono12 — 4096 levels, the full measurement range. TIFF bursts "
            "keep all 12 bits; H.264 video keeps only 10.\n"
            "Mono12p — the same 12 bits packed smaller on the bus; on this "
            "sensor it reads out no faster than Mono12.")
        self.depth_combo.activated.connect(self._depth_changed)
        form.addRow("Pixel format", self.depth_combo)
        self._depth_row_label = form.labelForField(self.depth_combo)

        # Region of interest. Readout time scales with the number of rows, so
        # a shorter ROI is the only way to raise the 12-bit frame rate.
        roi_row = QtWidgets.QHBoxLayout()
        self.roi_w = QtWidgets.QSpinBox()
        self.roi_h = QtWidgets.QSpinBox()
        for box in (self.roi_w, self.roi_h):
            box.setRange(1, 100000)
            box.setSingleStep(8)
            box.setKeyboardTracking(False)
            box.setMaximumWidth(80)
        roi_apply = QtWidgets.QPushButton("Set")
        roi_apply.clicked.connect(self._roi_apply)
        roi_full = QtWidgets.QPushButton("Full")
        roi_full.clicked.connect(self._roi_full)
        roi_row.addWidget(self.roi_w)
        roi_row.addWidget(QtWidgets.QLabel("×"))
        roi_row.addWidget(self.roi_h)
        roi_row.addWidget(roi_apply)
        roi_row.addWidget(roi_full)
        form.addRow("Resolution", roi_row)
        self._roi_buttons = (roi_apply, roi_full)

        # Which rows: a short ROI only shows what you point it at, so the
        # band has to be placeable, not just centred.
        pos_row = QtWidgets.QHBoxLayout()
        self.off_y = QtWidgets.QSpinBox()
        self.off_y.setRange(0, 100000)
        self.off_y.setSingleStep(2)
        self.off_y.setKeyboardTracking(False)
        self.off_y.setMaximumWidth(80)
        self.off_y.setToolTip(
            "First sensor row the ROI reads. Use it to place a short band "
            "over the vessel you care about.")
        self.off_y.valueChanged.connect(self._offset_changed)
        centre_btn = QtWidgets.QPushButton("Centre")
        centre_btn.clicked.connect(self._centre_roi)
        pos_row.addWidget(QtWidgets.QLabel("row"))
        pos_row.addWidget(self.off_y)
        pos_row.addWidget(centre_btn)
        pos_row.addStretch(1)
        form.addRow("Top of ROI", pos_row)

        self.speed_combo = QtWidgets.QComboBox()
        self.speed_combo.addItem("Full height", 0.0)
        for target in (40.0, 100.0, 200.0, 400.0):
            self.speed_combo.addItem(f"~{target:.0f} fps", target)
        self.speed_combo.setToolTip(
            "Sets the ROI height for a target frame rate. Readout costs "
            "~25 µs per row at 12-bit, so fewer rows is the only way to go "
            "faster — you trade vertical field of view for speed, and the "
            "exposure has to fit inside the frame period.")
        self.speed_combo.activated.connect(self._speed_preset)
        form.addRow("Speed preset", self.speed_combo)

        self.roi_hint = QtWidgets.QLabel("")
        self.roi_hint.setWordWrap(True)
        self.roi_hint.setStyleSheet("color: #777777; font-size: 11px;")
        form.addRow("", self.roi_hint)

        self.pol_combo = QtWidgets.QComboBox()
        self.pol_combo.addItems(["Smooth video", "Raw mosaic"])
        self.pol_combo.setToolTip(
            "Smooth video: averages the sensor's four polarizer pixels — "
            "clean, normal-looking footage.\nRaw mosaic: full-resolution "
            "polarization data for analysis (looks grainy/pixelated in "
            "video players).")
        self.pol_combo.activated.connect(self._pol_changed)
        form.addRow("Polarization", self.pol_combo)
        self._pol_row_label = form.labelForField(self.pol_combo)

        self.quality_combo = QtWidgets.QComboBox()
        for label, _ in QUALITY_PRESETS:
            self.quality_combo.addItem(label)
        self.quality_combo.setToolTip(
            "High quality: best image, biggest files (can reach ~1 GB/min "
            "on noisy scenes).\nBalanced / Compact: smaller files by "
            "limiting the bitrate, which can soften detail.\n"
            "12-bit HEVC: keeps all 12 bits (H.264 here can only carry 10), "
            "at a lower maximum frame rate.\n"
            "12-bit lossless (FFV1): mathematically identical to the sensor "
            "data, largest files of all.")
        self.quality_combo.currentIndexChanged.connect(
            lambda _: self._update_rate_warning())
        form.addRow("Quality", self.quality_combo)

        # ---- advanced camera controls, including the limits auto-mode
        # works within (recorded in burst metadata either way)
        # collapsed by default: these are rarely touched, and leaving them
        # expanded pushes the burst controls off the bottom of the panel
        adv = QtWidgets.QGroupBox("Advanced")
        adv.setCheckable(True)
        adv.setChecked(False)
        adv_outer = QtWidgets.QVBoxLayout(adv)
        adv_outer.setContentsMargins(0, 0, 0, 0)
        adv_inner = QtWidgets.QWidget()
        adv_inner.setVisible(False)
        adv_form = QtWidgets.QFormLayout(adv_inner)
        adv_outer.addWidget(adv_inner)
        adv.toggled.connect(adv_inner.setVisible)
        side.addWidget(adv)

        self.adv_spins = {}
        for key, label, suffix, decimals, tip in (
                ("black_level", "Black level", "", 1,
                 "Offset added to every pixel before digitising."),
                ("gamma", "Gamma", "", 2,
                 "Tonal curve applied in-camera. 1.0 = linear, which is what "
                 "quantitative measurement needs."),
                ("auto_target", "Auto target", "", 2,
                 "Brightness auto-exposure aims for."),
                ("auto_exposure_max_us", "Auto exp. max", " µs", 0,
                 "Longest exposure auto-exposure may choose. Keep below "
                 "1/frame rate or auto-exposure will slow the camera down."),
                ("auto_gain_max", "Auto gain max", "", 1,
                 "Most gain auto-brightness may apply. Lower means less "
                 "noise but darker images in poor light.")):
            spin = QtWidgets.QDoubleSpinBox()
            spin.setRange(0.0, 1e7)
            spin.setDecimals(decimals)
            spin.setSuffix(suffix)
            spin.setKeyboardTracking(False)
            spin.setToolTip(tip)
            spin.valueChanged.connect(
                lambda v, k=key: self._advanced_changed(k, v))
            adv_form.addRow(label, spin)
            self.adv_spins[key] = spin

        # ---- what the camera is actually doing right now ------------------
        live = QtWidgets.QGroupBox("Live values")
        live.setToolTip(
            "Read back from the camera twice a second — including while "
            "auto-exposure and auto-gain are adapting.")
        live_form = QtWidgets.QFormLayout(live)
        side.addWidget(live)
        self.live_labels = {}
        for key, label in (("exposure_us", "Exposure"),
                           ("gain", "Gain"),
                           ("black_level", "Black level"),
                           ("measured_fps", "Measured"),
                           # the measured ceiling, not ResultingFrameRate,
                           # which is capped by the rate currently requested
                           ("max_fps", "Camera max"),
                           ("sensor_readout_us", "Readout"),
                           ("temperature_c", "Sensor temp"),
                           ("frames_incomplete", "Incomplete")):
            value = QtWidgets.QLabel("—")
            value.setStyleSheet("font-family: monospace;")
            live_form.addRow(label, value)
            self.live_labels[key] = value

        # ---- TIFF burst ---------------------------------------------------
        burst_box = QtWidgets.QGroupBox("TIFF burst")
        burst_box.setToolTip(
            "Saves every frame as a lossless 16-bit TIFF holding all 12 bits, "
            "with manifest.json and frames.csv recording the settings each "
            "frame was taken with.")
        burst_form = QtWidgets.QFormLayout(burst_box)
        side.addWidget(burst_box)

        length_row = QtWidgets.QHBoxLayout()
        self.burst_frames = QtWidgets.QSpinBox()
        self.burst_frames.setRange(1, 1000000)
        self.burst_frames.setValue(DEFAULT_BURST_FRAMES)
        self.burst_frames.setKeyboardTracking(False)
        self.burst_frames.valueChanged.connect(
            lambda _: self._update_burst_hint())
        self.burst_unit = QtWidgets.QComboBox()
        self.burst_unit.addItems(["frames", "seconds"])
        self.burst_unit.setToolTip(
            "Capture a fixed number of frames, or for a fixed time — the "
            "frame count is worked out from the rate the camera is actually "
            "achieving.")
        self.burst_unit.currentIndexChanged.connect(self._burst_unit_changed)
        length_row.addWidget(self.burst_frames, stretch=1)
        length_row.addWidget(self.burst_unit)
        burst_form.addRow("Length", length_row)

        self.burst_btn = QtWidgets.QPushButton("⦿  Capture burst")
        self.burst_btn.setMinimumHeight(40)
        self.burst_btn.setStyleSheet(
            "QPushButton {font-size: 14px; font-weight: bold;}")
        self.burst_btn.clicked.connect(self._burst_clicked)
        self.burst_btn.setEnabled(False)
        burst_form.addRow(self.burst_btn)

        self.burst_info = QtWidgets.QLabel(" ")
        self.burst_info.setWordWrap(True)
        self.burst_info.setStyleSheet("font-size: 11px;")
        burst_form.addRow(self.burst_info)

        # output folder
        out_box = QtWidgets.QGroupBox("Save to")
        out_layout = QtWidgets.QHBoxLayout(out_box)
        self.out_edit = QtWidgets.QLineEdit(self.output_dir)
        self.out_edit.setReadOnly(True)
        self.browse_btn = browse = QtWidgets.QPushButton("…")
        browse.clicked.connect(self._choose_folder)
        open_btn = QtWidgets.QPushButton("Open")
        open_btn.clicked.connect(self._open_folder)
        out_layout.addWidget(self.out_edit)
        out_layout.addWidget(browse)
        out_layout.addWidget(open_btn)
        side.addWidget(out_box)
        side.addWidget(self.map_tab.session_box)

        side.addStretch(1)

        self.status = QtWidgets.QLabel(" ")
        self.status.setWordWrap(True)
        self.status.setStyleSheet("color: #555555;")
        side.addWidget(self.status)

        self._gain_scale = 1.0  # slider ticks -> gain units
        self._gain_min = 0.0

        # size the panel to what its content actually needs with the
        # system's real font metrics, then fix the scroll area to match
        width = min(420, max(240, panel.sizeHint().width()))
        scroll.setFixedWidth(width + 20)  # room for the scrollbar

    # ---- camera hookup ------------------------------------------------------
    def _refresh_cameras(self, auto_connect=True, prefer=None):
        """Look for cameras and connect the first, or the first of type
        `prefer`. While the tutorial stands in for a camera, its practice
        picture is in the list too, last."""
        self.cameras = list_cameras()
        if self.tour.practice.camera is not None:
            self.cameras.append(dict(practice.DESCRIPTOR, camera=self.tour.practice.camera))
        self.camera_combo.blockSignals(True)
        self.camera_combo.clear()
        for c in self.cameras:
            self.camera_combo.addItem(c["label"])
        self.camera_combo.blockSignals(False)
        if not self.cameras:
            if practice.is_practice(getattr(self, "_last_descriptor", None)):
                self._disconnect_camera()       # the practice picture is gone
            self.preview.setText(
                "No camera found.\n\nPlug in a camera and press ⟳.")
            self.camera_label.setText("No camera")
            return
        if auto_connect:
            index = next((i for i, c in enumerate(self.cameras) if c["type"] == prefer), 0)
            self.camera_combo.setCurrentIndex(index)
            self._connect_camera(self.cameras[index])

    def _camera_chosen(self, index):
        if 0 <= index < len(self.cameras):
            self._connect_camera(self.cameras[index])

    def _disconnect_camera(self):
        """Back to having no camera."""
        if self.recording:
            self._toggle_record()
        self.tour.practice.connecting(None)
        self._live_stop("Waiting for the camera…" if self.live_check.isChecked() else None)
        if self.cam_thread:
            self.cam_thread.shutdown()
            # a preview still on its way from the thread is not shown any more
            self.cam_thread.frame_ready.disconnect(self._show_frame)
        self.cam_thread = self._cam_info = self._last_descriptor = None
        self._sharp_result = None
        self.preview.setPixmap(QtGui.QPixmap())
        for button in (self.record_btn, self.snapshot_btn, self.burst_btn):
            button.setEnabled(False)

    def _connect_camera(self, descriptor):
        if self.recording:
            self._toggle_record()
        self.tour.practice.connecting(descriptor)
        # the frames may change size: the stabilizer starts again on the
        # new camera's first frames
        self._live_stop("Waiting for the camera…" if self.live_check.isChecked() else None)
        if self.cam_thread:
            self.cam_thread.shutdown()
        self.preview.setText(f"Connecting to {descriptor['label']}…")
        self.record_btn.setEnabled(False)
        self.snapshot_btn.setEnabled(False)
        self.burst_btn.setEnabled(False)
        descriptor = dict(descriptor, want12=self.want12,
                          pixel_format=self.pixel_format, roi=self.roi)
        self._last_descriptor = descriptor
        self.cam_thread = CameraThread(descriptor, self)
        self.cam_thread.frame_ready.connect(self._show_frame)
        self.cam_thread.connected.connect(self._on_connected)
        self.cam_thread.error.connect(self._on_error)
        self.cam_thread.info.connect(self._on_info)
        self.cam_thread.status_ready.connect(self._on_status)
        self.cam_thread.burst_finished.connect(self._on_burst_finished)
        self._sharp_result = None
        if self.focus_check.isChecked():
            self.cam_thread.sharpness = self._sharp_worker
        self.cam_thread.start()

    def _apply(self, **kw):
        if self.cam_thread:
            self.cam_thread.apply(**kw)

    def _on_connected(self, d):
        self._cam_info = d
        color = "color" if d["is_color"] else "mono"
        self.camera_label.setText(
            f"{d['model']}  ({d['serial']})\n"
            f"{d['width']}×{d['height']} {color} · "
            f"{d.get('pixel_format', '8-bit')}")
        self.record_btn.setEnabled(True)
        self.snapshot_btn.setEnabled(True)

        formats = d.get("pixel_formats") or []
        self.depth_combo.setVisible(bool(formats))
        self._depth_row_label.setVisible(bool(formats))
        self.depth_combo.blockSignals(True)
        self.depth_combo.clear()
        self.depth_combo.addItems(formats)
        current = d.get("pixel_format")
        if current in formats:
            self.depth_combo.setCurrentIndex(formats.index(current))
        self.depth_combo.blockSignals(False)
        self.pixel_format = current

        # ROI: show what the camera actually granted, which may be snapped to
        # the increments it allows rather than exactly what was asked for
        for box, value, maximum in ((self.roi_w, d["width"], d.get("width_max")),
                                    (self.roi_h, d["height"],
                                     d.get("height_max"))):
            box.blockSignals(True)
            if maximum:
                box.setMaximum(int(maximum))
            box.setValue(int(value))
            box.blockSignals(False)
        self.roi = (d["width"], d["height"])
        self._update_roi_hint()

        # advanced controls: range and current value come from the camera, and
        # controls it doesn't offer are hidden rather than left dead
        for key, spin in self.adv_spins.items():
            value = d.get(key)
            row_label = spin.parentWidget().layout().labelForField(spin) \
                if spin.parentWidget() else None
            available = value is not None
            spin.setVisible(available)
            if row_label is not None:
                row_label.setVisible(available)
            if available:
                spin.blockSignals(True)
                spin.setValue(float(value))
                spin.blockSignals(False)

        self.burst_btn.setEnabled(HAVE_TIFFFILE)
        if not HAVE_TIFFFILE:
            self.burst_info.setText(
                "TIFF bursts need the tifffile package.")
        self._restore_desired()
        self._update_burst_hint()

        polarized = d.get("polarized", False)
        self.pol_combo.setVisible(polarized)
        self._pol_row_label.setVisible(polarized)
        if polarized:
            self.pol_combo.blockSignals(True)
            self.pol_combo.setCurrentIndex(0 if d.get("smooth") else 1)
            self.pol_combo.blockSignals(False)

        for w in (self.fps_spin, self.exp_spin, self.gain_slider):
            w.blockSignals(True)
        if d["fps_max"]:
            self.fps_spin.setMaximum(d["fps_max"])
        if d["fps"]:
            self.fps_spin.setValue(d["fps"])
        if d["exposure_max"]:
            self.exp_spin.setRange(max(d["exposure_min"], 1.0),
                                   d["exposure_max"])
        self.exp_spin.setValue(d["exposure_us"])
        span = (d["gain_max"] - d["gain_min"]) or 1
        self._gain_scale = span / 100.0
        self._gain_min = d["gain_min"]
        self.gain_slider.setValue(
            int(round((d["gain"] - d["gain_min"]) / self._gain_scale)))
        self.gain_label.setText(f"{d['gain']:.0f}")
        gain_available = d["gain_max"] > d["gain_min"]
        self.gain_slider.setEnabled(gain_available)
        for w in (self.fps_spin, self.exp_spin, self.gain_slider):
            w.blockSignals(False)

        self.auto_exp.blockSignals(True)
        self.auto_exp.setChecked(d["auto_exposure"])
        self.auto_exp.blockSignals(False)
        self.exp_spin.setEnabled(not d["auto_exposure"])
        self._update_rate_warning()

    def _on_error(self, msg):
        self.preview.setText(msg)
        self.record_btn.setEnabled(False)
        self.snapshot_btn.setEnabled(False)
        if self.recording:
            self._toggle_record()
        retry = QtWidgets.QMessageBox(self)
        retry.setWindowTitle("Camera problem")
        retry.setText(msg)
        retry.setStandardButtons(
            QtWidgets.QMessageBox.Retry | QtWidgets.QMessageBox.Close)
        if retry.exec_() == QtWidgets.QMessageBox.Retry:
            self._refresh_cameras()

    def _on_info(self, msg):
        self.status.setText(msg)

    # ---- preview ------------------------------------------------------------
    def _show_frame(self, frame, index=0):
        """A preview image from the camera thread. Stabilized, it waits for
        its own frame's offset (a few tens of ms) rather than being shifted
        by an older frame's, which would add the motion in between."""
        if self.live_check.isChecked():
            if self.live is None:
                self._live_start()                  # frames are here now
            elif self._live_locked:
                self._live_previews[index] = frame
                if len(self._live_previews) > 16:
                    # half a second with no offset for it: don't freeze the
                    # view, show the newest at the last offset
                    newest = next(reversed(self._live_previews))
                    self._live_display(self._live_previews.pop(newest), None)
                    self._live_previews.clear()
                    return
                self._live_show_ready()
                return
        self._display(frame)

    def _display(self, frame, shift=(0.0, 0.0)):
        """Show a preview image. shift: how far (x, y, in its pixels) it has
        been moved from where the camera saw it."""
        if frame.ndim == 2:
            h, w = frame.shape
            qimg = QtGui.QImage(frame.data, w, h, w,
                                QtGui.QImage.Format_Grayscale8)
        else:
            h, w, _ = frame.shape
            qimg = QtGui.QImage(frame.data, w, h, 3 * w,
                                QtGui.QImage.Format_BGR888)
        pix = QtGui.QPixmap.fromImage(qimg.copy()).scaled(
            self.preview.size(), QtCore.Qt.KeepAspectRatio,
            QtCore.Qt.SmoothTransformation)
        self._preview_plain = pix
        sharp = self._current_sharpness()
        if sharp is not None:
            pix = pix.copy()
            k = pix.width() / w
            paint_sharpness(pix, sharp, self.focus_opacity.value(),
                            (shift[0] * k, shift[1] * k))
        self.preview.setPixmap(pix)

    # ---- stabilized live view -------------------------------------------------
    def _live_toggled(self, on):
        if on:
            self._live_start()
        else:
            self._live_stop("Off")

    def _live_start(self):
        """Start the stabilizer on the frames the camera produces now."""
        frame = self.cam_thread.latest_frame if self.cam_thread else None
        if frame is None:
            self.live_status.setText("Waiting for the camera…")
            return                                  # _show_frame starts it later
        try:
            if ANALYSIS_DIR not in sys.path:
                sys.path.insert(0, ANALYSIS_DIR)
            from stabilize import live
            client = live.LiveClient(frame.shape[:2], frame.dtype)
        except Exception as exc:
            self._live_fail(f"Could not start: {exc}")
            return
        # a stopped client's last messages must not reach its successor's view
        client.on_results = lambda rows, info: (
            self.live is client and self.live_results.emit(rows, info))
        client.on_state = lambda kind, text: (
            self.live is client and self.live_state.emit(kind, text))
        self._live_reset()
        self.live = client
        client.start()
        self.cam_thread.live = client
        self.live_status.setText("Starting the stabilizer on the GPU…")
        self.live_status.setToolTip("")

    def _live_reset(self):
        self._live_previews.clear()
        self._live_offsets.clear()
        self._live_times.clear()
        self._live_hold = None
        self._live_locked = False

    def _live_stop(self, text=None):
        client, self.live = self.live, None
        if self.cam_thread is not None:
            self.cam_thread.live = None
        if client is not None:
            # stopping waits for the worker to exit: not in the GUI thread
            threading.Thread(target=client.stop, daemon=True).start()
        self._live_reset()
        self.relock_btn.setEnabled(False)
        if text is not None:
            self.live_status.setText(text)

    def _live_fail(self, text, detail=""):
        self.live_check.blockSignals(True)
        self.live_check.setChecked(False)
        self.live_check.blockSignals(False)
        self._live_stop(text)
        self.live_status.setToolTip(detail or text)

    def _live_relock(self):
        if self.live is not None:
            self.live.relock()

    def _on_live_state(self, kind, text):
        if self.live is None:
            return
        if kind == "locking":
            self._live_locked = False
            self.relock_btn.setEnabled(True)
            self.live_status.setText("Locking on…" + (f"\n{text}" if text else ""))
        elif kind == "locked":
            self._live_locked = True
            self._live_status_at = 0.0
            self.live_status.setText("Locked" + (f": {text}" if text else ""))
        elif kind == "lost":
            self._live_locked = False
            self.live_status.setText("Lost the eye: locking on again…")
        elif kind == "reshape":
            self._live_stop()                        # the frames changed size or type
            self._live_start()
        elif kind in ("error", "stopped"):
            first = (text or kind).strip().splitlines()
            self._live_fail(first[-1] if kind == "error" and len(first) > 1 else first[0], text)

    def _on_live_results(self, rows, info):
        if self.live is None:
            return
        now = time.monotonic()
        for index, dx, dy, ok, conf in rows:
            self._live_offsets[index] = (dx, dy, ok)
            if ok:
                self._live_hold = (dx, dy)
            self._live_times.append(now)
        while len(self._live_offsets) > 1024:
            self._live_offsets.popitem(last=False)
        while self._live_times and now - self._live_times[0] > 1.0:
            self._live_times.popleft()
        if self._live_locked:
            self._live_show_ready()
            if now - self._live_status_at > 0.5:
                self._live_status_at = now
                cam = self.cam_thread.measured_fps if self.cam_thread else 0.0
                text = f"Locked · {len(self._live_times)} of {cam:.0f} fps stabilized"
                if self._live_hold is not None:
                    text += f"\nOffset {self._live_hold[0]:+.1f}, {self._live_hold[1]:+.1f} px"
                if self.live.skipped:
                    text += f" · {self.live.skipped} frames skipped (GPU busy)"
                self.live_status.setText(text)

    def _live_show_ready(self):
        """Show the newest preview whose offset has arrived; drop older ones."""
        for index in reversed(self._live_previews):
            if index in self._live_offsets:
                frame = self._live_previews[index]
                while self._live_previews:
                    if self._live_previews.popitem(last=False)[0] == index:
                        break
                self._live_display(frame, self._live_offsets[index])
                return

    def _live_display(self, frame, offset):
        """Show a preview shifted back into place. A frame that didn't
        register (a blink, a saccade) isn't shown: the last stabilized one
        stays, without the focus colours, which no longer describe it. Shifted by the last good offset instead, it would jump by as
        much as the eye moved. offset None: no offset came in time; the
        frame is shown at the last good one rather than freezing the view."""
        if offset is not None and offset[2]:
            dx, dy = offset[0], offset[1]
        elif offset is not None:
            if self._preview_plain is not None:
                self.preview.setPixmap(self._preview_plain)
            return
        elif self._live_hold is not None:
            dx, dy = self._live_hold
        else:
            self._display(frame)
            return
        # the preview may be downscaled from the frames the offsets refer to
        s = frame.shape[1] / self.live.shape[1] if self.live is not None else 1.0
        m = np.float32([[1, 0, -dx * s], [0, 1, -dy * s]])
        self._display(cv2.warpAffine(frame, m, (frame.shape[1], frame.shape[0]),
                                     flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                     borderValue=0), (-dx * s, -dy * s))

    # ---- focus overlay ----------------------------------------------------------
    def _build_focus_box(self, side):
        settings = app_settings()
        box = self.focus_box = QtWidgets.QGroupBox("Focus overlay")
        lay = QtWidgets.QVBoxLayout(box)
        self.focus_check = QtWidgets.QCheckBox("Show sharpness colours  (F)")
        self.focus_check.setToolTip(
            "Colour each region of the live image by how sharp it is, from\n"
            "blue (blurred) to yellow (sharp), with a frame around the\n"
            "sharpest region and a bar at the right edge for the whole frame.\n"
            "Glare and dark areas stay uncoloured. Press F to switch it on\n"
            "or off. Recording and bursts are unaffected.")
        self.focus_check.setChecked(settings.value("focus/on", True, type=bool))
        lay.addWidget(self.focus_check)

        legend = QtWidgets.QHBoxLayout()
        legend.addWidget(QtWidgets.QLabel("blurred"))
        bar = QtWidgets.QLabel()
        bar.setPixmap(sharpness_legend())
        legend.addWidget(bar)
        legend.addWidget(QtWidgets.QLabel("sharp"))
        legend.addStretch(1)
        lay.addLayout(legend)

        form = QtWidgets.QFormLayout()
        self.focus_mode = QtWidgets.QComboBox()
        self.focus_mode.addItem("Absolute", "absolute")
        self.focus_mode.addItem("Relative to recent best", "relative")
        self.focus_mode.setToolTip(
            "Absolute: a colour always means the same sharpness (a fixed\n"
            "scale, set from recordings of the conjunctiva).\n"
            "Relative: each region against the best it has shown in the\n"
            "last half minute or so; yellow means as sharp as it has been,\n"
            "so it shows whether an adjustment made things better or worse.")
        mode = settings.value("focus/mode", "absolute", type=str)
        self.focus_mode.setCurrentIndex(max(0, self.focus_mode.findData(mode)))
        form.addRow("Colours", self.focus_mode)

        self.focus_grid = QtWidgets.QComboBox()
        for n in SHARPNESS_GRIDS:
            self.focus_grid.addItem(f"{n} across", n)
        self.focus_grid.setToolTip("How many regions across the image: fewer\n"
                                   "and bigger is easier to see from the side.")
        grid = settings.value("focus/grid", SHARPNESS_DEFAULT_GRID, type=int)
        idx = self.focus_grid.findData(grid)
        self.focus_grid.setCurrentIndex(idx if idx >= 0 else
                                        self.focus_grid.findData(SHARPNESS_DEFAULT_GRID))
        form.addRow("Grid", self.focus_grid)

        self.focus_opacity = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.focus_opacity.setRange(10, 90)
        self.focus_opacity.setValue(settings.value("focus/opacity", DEFAULT_OVERLAY_OPACITY,
                                                   type=int))
        self.focus_opacity.setToolTip("How strongly the colours cover the image")
        form.addRow("Opacity", self.focus_opacity)
        lay.addLayout(form)

        self.focus_sound = QtWidgets.QCheckBox("Click faster when sharper")
        self.focus_sound.setToolTip(
            "A click that speeds up as the whole frame gets sharper (about\n"
            "1.5 a second blurred, 12 sharp), to follow focus by ear.")
        self.focus_sound.setChecked(settings.value("focus/sound", False, type=bool))
        lay.addWidget(self.focus_sound)
        self.focus_status = QtWidgets.QLabel("")
        self.focus_status.setWordWrap(True)
        self.focus_status.setStyleSheet("color: #555555; font-size: 11px;")
        self.focus_status.setVisible(False)
        lay.addWidget(self.focus_status)
        side.addWidget(box)

        self._sharp_result = None
        self._preview_plain = None      # the preview on screen, without the colours
        self._sharp_worker = SharpnessWorker(self.sharpness_ready.emit,
                                             self.focus_grid.currentData(),
                                             self.focus_mode.currentData())
        self._clicker = FocusClicker(
            self, lambda: getattr(self._current_sharpness(), "whole", None))
        self.sharpness_ready.connect(self._on_sharpness)
        self.focus_check.toggled.connect(self._focus_toggled)
        self.focus_mode.currentIndexChanged.connect(self._focus_settings_changed)
        self.focus_grid.currentIndexChanged.connect(self._focus_settings_changed)
        self.focus_opacity.valueChanged.connect(self._focus_settings_changed)
        self.focus_sound.toggled.connect(self._focus_sound_toggled)
        # F works from anywhere in the window, without looking; a text or
        # number field being typed in keeps its F
        self.focus_shortcut = QtWidgets.QShortcut(QtGui.QKeySequence("F"), self)
        self.focus_shortcut.setContext(QtCore.Qt.WindowShortcut)
        self.focus_shortcut.activated.connect(self.focus_check.toggle)
        self._focus_toggled(self.focus_check.isChecked(), save=False)
        if self.focus_sound.isChecked():
            self._focus_sound_toggled(True, save=False)

    def _focus_toggled(self, on, save=True):
        if save:
            app_settings().setValue("focus/on", bool(on))
        if on:
            self._sharp_worker.start()
        else:
            self._sharp_worker.stop()
            self._sharp_result = None
        if self.cam_thread is not None:
            self.cam_thread.sharpness = self._sharp_worker if on else None
        self.focus_sound.setEnabled(on)

    def _focus_settings_changed(self, *_):
        mode, grid = self.focus_mode.currentData(), self.focus_grid.currentData()
        s = app_settings()
        s.setValue("focus/mode", mode)
        s.setValue("focus/grid", int(grid))
        s.setValue("focus/opacity", self.focus_opacity.value())
        self._sharp_worker.mode = mode
        self._sharp_worker.cols = grid
        if self._sharp_result is not None and (
                self._sharp_result.mode != mode
                or self._sharp_result.cells.shape[1] != grid):
            self._sharp_result = None       # don't draw the old grid or scale

    def _focus_sound_toggled(self, on, save=True):
        if save:
            app_settings().setValue("focus/sound", bool(on))
        if not on:
            self._clicker.stop()
            self.focus_status.setVisible(False)
            return
        why = self._clicker.start()
        self.focus_status.setText(why or "")
        self.focus_status.setVisible(bool(why))

    def _on_sharpness(self, result):
        if not self.focus_check.isChecked():
            return
        if (result.mode != self.focus_mode.currentData()
                or result.cells.shape[1] != self.focus_grid.currentData()):
            return
        self._sharp_result = result

    def _current_sharpness(self):
        """The measurement to draw, or None when off or out of date (a
        stalled measurement must not keep showing an old picture)."""
        r = self._sharp_result
        if r is None or not self.focus_check.isChecked():
            return None
        if time.monotonic() - r.t > SHARPNESS_MAX_AGE_S:
            return None
        return r

    def best_sharpness(self):
        """The sharpest region's score on the absolute scale, whichever scale
        the colours use; None while nothing can be judged."""
        r = self._current_sharpness()
        if r is None or r.best_cell is None:
            return None
        if r.mode == "absolute":
            return r.best_cell[2]
        contrast, valid = measure_sharpness(self.cam_thread.latest_frame, r.cells.shape[1])
        return float(absolute_sharpness(contrast[valid].max())) if valid.any() else None

    # ---- recording ----------------------------------------------------------
    def _record_pressed(self):
        """Start recording the moment the button goes down, so a hold
        captures everything from the press onwards."""
        if self.recording:
            self._press_action = "stop"   # tapping while recording ends it
            return
        self._press_action = "started"
        self._press_time = time.monotonic()
        self._toggle_record()

    def _record_released(self):
        action, self._press_action = getattr(self, "_press_action", None), None
        if action == "stop":
            if self.recording:
                self._toggle_record()
            return
        if action == "started" and self.recording:
            held = time.monotonic() - self._press_time
            if held >= HOLD_TO_RECORD_SECS:
                self._toggle_record()   # a hold: the clip ends on release
            # a quick tap latches instead — recording runs until tapped again

    def _pedal_pressed(self):
        """The foot pedal went down: capture for exactly as long as it is
        held. Unlike the button, a short press doesn't latch — with your
        foot off the pedal, nothing should still be recording."""
        if self.tour.takes_pedal():
            return                        # the tutorial's press-and-hold exercise
        if not self.record_btn.isEnabled():
            return                        # no camera yet, or still saving
        if self.recording:
            # a capture the button latched on: the pedal ends it
            self.record_btn.setDown(True)
            self._pedal_action = None
            self._toggle_record()
            return
        if QtWidgets.QApplication.activeModalWidget() is not None:
            return                        # a dialog is asking something: its answer comes first
        self.record_btn.setDown(True)
        self._toggle_record()
        self._pedal_action = "started" if self.recording else None

    def _pedal_released(self):
        self.record_btn.setDown(False)
        action, self._pedal_action = self._pedal_action, None
        if action == "started" and self.recording:
            self._toggle_record()

    def _record_mode_changed(self):
        burst = self.record_mode.currentData() == "burst"
        hint = ("Hold to capture a TIFF burst · tap to start/stop" if burst
                else "Hold for a short clip · tap to start/stop")
        pedal = getattr(self, "pedal", None)
        if pedal is not None and pedal.present:
            hint += "\nor hold the foot pedal down"
        self.record_hint.setText(hint)
        # Quality only shapes video files; bursts are lossless either way
        self.quality_combo.setEnabled(not burst and not self.recording)
        if not self.recording:
            self._set_record_button(False)
        self._update_rate_warning()

    def _set_record_button(self, active):
        if active:
            self.record_btn.setText("■  Stop")
            self.record_btn.setStyleSheet(
                "QPushButton {font-size: 18px; font-weight: bold;"
                " background-color: #2e7d32; color: white;"
                " border-radius: 8px;}")
            return
        burst = self.record_mode.currentData() == "burst"
        self.record_btn.setText("●  Record burst" if burst else "●  Record video")
        self.record_btn.setStyleSheet(
            "QPushButton {font-size: 18px; font-weight: bold;"
            " background-color: #c62828; color: white;"
            " border-radius: 8px;}"
            "QPushButton:disabled {background-color: #666666;}")

    def _toggle_record(self):
        # a stop always ends the kind of capture that was started, even if
        # the setting has been changed since
        kind = self._record_kind if self.recording \
            else self.record_mode.currentData()
        if kind == "burst":
            self._toggle_record_burst()
            return
        if not self.recording:
            ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            quality = QUALITY_PRESETS[self.quality_combo.currentIndex()][1]
            path = os.path.join(self.output_dir,
                                f"recording_{ts}{video_extension(quality)}")
            fps = self.fps_spin.value()
            # trust the measured rate over the camera's nominal one, so the
            # video plays back at true speed even when exposure (or the
            # camera) limits the frame rate
            actual = self.cam_thread.measured_fps or self.cam_thread.resulting_fps
            if actual and actual < fps * 0.95:
                fps = actual
            free = shutil.disk_usage(self.output_dir).free
            if free < 2 * MIN_FREE_BYTES:
                QtWidgets.QMessageBox.warning(
                    self, "Disk almost full",
                    f"Only {free / 1e9:.1f} GB free — make space before "
                    "recording.")
                return
            try:
                self.cam_thread.start_recording(path, fps, quality)
            except Exception as exc:
                QtWidgets.QMessageBox.critical(
                    self, "Recording failed", str(exc))
                return
            self.recording = True
            self._record_kind = "video"
            self.record_started = time.monotonic()
            self.current_file = path
            self.quality_combo.setEnabled(False)
            self.pol_combo.setEnabled(False)
            self.depth_combo.setEnabled(False)
            self.record_mode.setEnabled(False)
            self._set_record_button(True)
            self.fps_spin.setEnabled(False)
            self.camera_combo.setEnabled(False)
        else:
            self.recording = False
            self._record_kind = None
            self.record_mode.setEnabled(True)
            self._set_record_button(False)
            self._finish_recording()

    def _toggle_record_burst(self):
        """The Record button as a TIFF burst: runs for as long as the button
        is held, or from one tap to the next. Open-ended, unlike the
        fixed-length Capture burst — the frame count is whatever the hold
        lasted."""
        if self.recording:
            # Ask the grab loop to finish, so it records the camera's closing
            # state before the writer closes. The button stays disabled until
            # the files are written, so a new burst can't start underneath.
            self.recording = False
            self.record_btn.setEnabled(False)
            self.record_btn.setText("Saving…")
            if self.cam_thread:
                self.cam_thread.stop_burst()
            return
        if not self.cam_thread or self.bursting:
            return
        free = shutil.disk_usage(self.output_dir).free
        if free < 2 * MIN_FREE_BYTES:
            QtWidgets.QMessageBox.warning(
                self, "Disk almost full",
                f"Only {free / 1e9:.1f} GB free — make space before capturing.")
            return
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        directory = os.path.join(self.output_dir, f"burst_{ts}")
        try:
            self.cam_thread.start_burst(
                directory, 0,           # 0 frames = until stopped
                self._static_metadata(), self._burst_bit_depth())
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Burst failed", str(exc))
            return
        self.recording = True
        self.bursting = True
        self._record_kind = "burst"
        self._burst_origin = "record"
        self.record_started = time.monotonic()
        self._set_record_button(True)
        self.record_info.setStyleSheet("")
        self.record_info.setText("Capturing…")
        # one burst at a time, and nothing that changes the frame size
        for widget in (self.burst_btn, self.record_mode, self.depth_combo,
                       self.camera_combo, *self._roi_buttons):
            widget.setEnabled(False)

    def _finish_recording(self):
        """Finalize the recording in the background — encoding the buffered
        frames and finalizing a large file can take a while, and killing
        ffmpeg early would corrupt it."""
        writer = self.cam_thread.detach_writer()
        if writer is None:
            return
        self.record_btn.setEnabled(False)
        self.record_info.setText("Finishing recording — please wait…")
        state = {"done": False, "writer": writer, "err": ""}
        self._finishing = state

        def work():
            state["err"] = writer.close() or ""
            state["done"] = True

        threading.Thread(target=work, daemon=True).start()
        timer = QtCore.QTimer(self)

        def poll():
            if not state["done"]:
                return
            timer.stop()
            timer.deleteLater()
            self._finishing = None
            self.record_btn.setEnabled(True)
            self.fps_spin.setEnabled(True)
            self.camera_combo.setEnabled(True)
            self.quality_combo.setEnabled(True)
            self.pol_combo.setEnabled(True)
            self.depth_combo.setEnabled(True)
            name = os.path.basename(writer.path)
            if writer.frames_written == 0:
                # too brief to catch a single frame — don't leave an
                # unplayable file behind
                try:
                    os.remove(writer.path)
                except OSError:
                    pass
                self.record_info.setText(
                    "Too short — no frames captured. Hold a little longer.")
                return
            self.review.refresh(select=writer.path)
            msg = f"Saved {name} ({writer.frames_written} frames)"
            if writer.frames_dropped:
                total = writer.frames_written + writer.frames_dropped
                span = (writer.t_last - writer.t_first) if writer.t_first else 0
                rate = writer.frames_written / span if span else 0
                msg += (f" — kept {100 * writer.frames_written / total:.0f}%,"
                        f" effectively {rate:.1f} fps")
                self.record_info.setStyleSheet("color: #b35000;")
            else:
                self.record_info.setStyleSheet("")
            self.record_info.setText(msg)
            if state["err"]:
                self.status.setText(f"ffmpeg: {state['err']}")
            self.capture_saved.emit({
                "path": writer.path, "kind": "video", "frames": writer.frames_written,
                "seconds": (writer.t_last - writer.t_first) if writer.t_first else 0.0})

        timer.timeout.connect(poll)
        timer.start(300)

    def _snapshot(self):
        frame = self.cam_thread.latest_frame if self.cam_thread else None
        if frame is None:
            return
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        path = os.path.join(self.output_dir, f"snapshot_{ts}.png")
        # a uint16 frame writes a true 16-bit PNG, keeping all 12 camera bits
        cv2.imwrite(path, frame)
        depth = "16-bit" if frame.dtype == np.uint16 else "8-bit"
        self.record_info.setText(
            f"Saved {os.path.basename(path)} ({depth})")

    # ---- settings callbacks -------------------------------------------------
    def _fps_changed(self, value):
        self._desired["fps"] = value
        self._apply(fps=value)
        self._update_rate_warning()
        self._update_burst_hint()

    def _exposure_changed(self, value):
        self._desired["exposure_us"] = value
        self._apply(exposure_us=value)

    def _advanced_changed(self, key, value):
        self._desired[key] = value
        self._apply(**{key: value})

    def _restore_desired(self):
        """Re-apply the user's settings after a reconnect, and show them in
        the controls — otherwise the panel would display factory defaults
        while the camera ran on something else."""
        if not self._desired:
            return
        # auto-brightness first: it governs whether a manual exposure sticks
        ordered = {}
        if "auto_exposure" in self._desired:
            ordered["auto_exposure"] = self._desired["auto_exposure"]
        ordered.update({k: v for k, v in self._desired.items()
                        if k != "auto_exposure"})
        self._apply(**ordered)

        auto = self._desired.get("auto_exposure")
        if auto is not None:
            self.auto_exp.blockSignals(True)
            self.auto_exp.setChecked(bool(auto))
            self.auto_exp.blockSignals(False)
            self.exp_spin.setEnabled(not auto)
        for widget, key in ((self.fps_spin, "fps"),
                            (self.exp_spin, "exposure_us")):
            if key in self._desired:
                widget.blockSignals(True)
                widget.setValue(self._desired[key])
                widget.blockSignals(False)
        if "gain" in self._desired and self._gain_scale:
            gain = self._desired["gain"]
            self.gain_slider.blockSignals(True)
            self.gain_slider.setValue(
                int(round((gain - self._gain_min) / self._gain_scale)))
            self.gain_slider.blockSignals(False)
            self.gain_label.setText(f"{gain:.0f}")
        for key, spin in self.adv_spins.items():
            if key in self._desired:
                spin.blockSignals(True)
                spin.setValue(float(self._desired[key]))
                spin.blockSignals(False)

    def _update_rate_warning(self):
        """Warn before recording if the chosen rate exceeds what the
        encoder can write, rather than letting frames vanish silently."""
        d = getattr(self, "_cam_info", None)
        # the encoder limit only applies to video files; bursts aren't encoded
        if not d or self.record_mode.currentData() == "burst":
            self.rate_warning.setVisible(False)
            return
        quality = QUALITY_PRESETS[self.quality_combo.currentIndex()][1]
        codec = codec_for(quality)
        limit = encoder_limit_fps(
            d["width"], d["height"],
            2 if d.get("bit16") else (3 if d["is_color"] else 1),
            codec["throughput_mbs"])
        want = self.fps_spin.value()
        if want > limit * 1.05:
            depth = "12-bit" if d.get("bit16") else "8-bit"
            self.rate_warning.setText(
                f"⚠ {codec['label']} recording can only keep about "
                f"{limit:.0f} fps at {depth} — above that, frames are "
                f"dropped. Preview, snapshots and TIFF bursts still run at "
                f"{want:.0f}.")
            self.rate_warning.setVisible(True)
        else:
            self.rate_warning.setVisible(False)

    def _depth_changed(self, idx):
        # the pixel format can't be switched mid-stream, so reconnect
        self.pixel_format = self.depth_combo.itemText(idx)
        self.want12 = pixel_format_bits(self.pixel_format) > 8
        desc = getattr(self, "_last_descriptor", None)
        if desc:
            self._connect_camera(desc)

    # ---- resolution ---------------------------------------------------------
    def _roi_apply(self):
        """Apply the requested ROI to the running camera."""
        if not self.cam_thread:
            return
        self.roi = (self.roi_w.value(), self.roi_h.value())
        self._apply(roi=self.roi)
        # the camera snaps to its own increments and the frame rate ceiling
        # moves with the row count, so re-read both rather than assuming
        QtCore.QTimer.singleShot(400, self._refresh_roi_from_camera)

    def _offset_changed(self, value):
        if self.cam_thread:
            self._apply(roi_offset=(None, value))

    def _centre_roi(self):
        d = getattr(self, "_cam_info", None) or {}
        full_h = d.get("height_max") or self.roi_h.value()
        self.off_y.setValue(max(0, (int(full_h) - self.roi_h.value()) // 2))

    def _speed_preset(self, index):
        """Pick an ROI height for a target frame rate, then let the camera
        tell us what that height really achieves."""
        target = self.speed_combo.itemData(index) or 0.0
        d = getattr(self, "_cam_info", None) or {}
        if not target:
            self._roi_full()
            return
        bits = pixel_format_bits(d.get("pixel_format", "Mono12"))
        rows = min(rows_for_fps(target, bits),
                   int(d.get("height_default") or d.get("height_max") or 1200))
        self.roi_h.setValue(rows)
        self._roi_apply()
        # Ask for the rate as well as the rows: this caps how long
        # auto-exposure may expose, which would otherwise hold the camera
        # far below the rate the new ROI allows.
        self.fps_spin.setValue(min(target, self.fps_spin.maximum()))

    def _roi_full(self):
        """Back to the sensor's specified imaging area — not Width.Max, which
        would pull in the border pixels outside the specified area."""
        d = getattr(self, "_cam_info", None) or {}
        self.roi_w.setValue(int(d.get("width_default")
                                or d.get("width_max") or self.roi_w.maximum()))
        self.roi_h.setValue(int(d.get("height_default")
                                or d.get("height_max") or self.roi_h.maximum()))
        self._roi_apply()

    def _refresh_roi_from_camera(self):
        frame = self.cam_thread.latest_frame if self.cam_thread else None
        if frame is None:
            return
        h, w = frame.shape[:2]
        for box, value in ((self.roi_w, w), (self.roi_h, h)):
            box.blockSignals(True)
            box.setValue(int(value))
            box.blockSignals(False)
        self.roi = (w, h)
        d = getattr(self, "_cam_info", None)
        if d:
            d["width"], d["height"] = w, h
        # the offset range depends on the ROI height, and the camera may have
        # centred it for us — show where the band actually sits
        status = (self.cam_thread.latest_status if self.cam_thread else {}) or {}
        full_h = int((d or {}).get("height_max") or h)
        self.off_y.blockSignals(True)
        self.off_y.setMaximum(max(0, full_h - h))
        if status.get("offset_y") is not None:
            self.off_y.setValue(int(status["offset_y"]))
        self.off_y.blockSignals(False)
        self._update_roi_hint()
        self._update_burst_hint()
        self._update_rate_warning()

    def _update_roi_hint(self):
        d = getattr(self, "_cam_info", None)
        if not d:
            return
        w, h = self.roi or (d["width"], d["height"])
        full_h = d.get("height_default") or d.get("height_max") or h
        status = (self.cam_thread.latest_status if self.cam_thread else {}) or {}
        limit = status.get("max_fps") or status.get("max_fps_estimate") or 0
        rows = f"{100 * h / full_h:.0f}% of full height" if full_h else ""
        self.roi_hint.setText(
            f"{w}×{h} · {rows} · up to {limit:.1f} fps here"
            if limit else f"{w}×{h} · {rows}")

    # ---- TIFF burst ---------------------------------------------------------
    def _burst_rate(self):
        """The rate a burst will really run at: what the camera is measurably
        delivering, falling back to the requested rate before it is known."""
        measured = self.cam_thread.measured_fps if self.cam_thread else 0.0
        return measured or self.fps_spin.value() or 1.0

    def _burst_target_frames(self):
        if self.burst_unit.currentText() == "seconds":
            return max(1, int(round(self.burst_frames.value()
                                    * self._burst_rate())))
        return self.burst_frames.value()

    def _burst_unit_changed(self, _index):
        # carry the length over rather than reinterpreting "200" as seconds
        rate = self._burst_rate()
        value = self.burst_frames.value()
        self.burst_frames.blockSignals(True)
        if self.burst_unit.currentText() == "seconds":
            self.burst_frames.setValue(max(1, int(round(value / rate))))
        else:
            self.burst_frames.setValue(max(1, int(round(value * rate))))
        self.burst_frames.blockSignals(False)
        self._update_burst_hint()

    def _update_burst_hint(self):
        d = getattr(self, "_cam_info", None)
        if not d:
            return
        frames = self._burst_target_frames()
        w, h = self.roi or (d["width"], d["height"])
        mb = w * h * 2 / 1e6
        rate = self._burst_rate()
        self.burst_info.setText(
            f"{frames} frames ≈ {frames * mb / 1000:.1f} GB, "
            f"{frames / rate:.1f} s at {rate:.1f} fps")

    def _burst_clicked(self):
        if self.bursting:
            if self._burst_origin == "panel":
                self.cam_thread.stop_burst()
            return
        if not self.cam_thread or self.recording:
            return
        free = shutil.disk_usage(self.output_dir).free
        d = getattr(self, "_cam_info", None) or {}
        w, h = self.roi or (d.get("width", 0), d.get("height", 0))
        target = self._burst_target_frames()
        needed = target * w * h * 2
        if needed > free - MIN_FREE_BYTES:
            QtWidgets.QMessageBox.warning(
                self, "Not enough space",
                f"That burst needs about {needed / 1e9:.1f} GB but only "
                f"{free / 1e9:.1f} GB is free.")
            return
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        directory = os.path.join(self.output_dir, f"burst_{ts}")
        try:
            self.cam_thread.start_burst(
                directory, target,
                self._static_metadata(), self._burst_bit_depth())
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Burst failed", str(exc))
            return
        self.bursting = True
        self._burst_origin = "panel"
        self.burst_btn.setText("■  Stop burst")
        # one burst at a time: the Record button would start a second one
        for widget in (self.burst_frames, self.burst_unit, self.depth_combo,
                       self.record_btn, self.record_mode, *self._roi_buttons):
            widget.setEnabled(False)
        self.burst_info.setText("Capturing…")

    def _burst_bit_depth(self):
        d = getattr(self, "_cam_info", None) or {}
        bits = pixel_format_bits(d.get("pixel_format", "Mono8"))
        # the converter hands us 16-bit words for anything above 8 bits
        return 16 if bits > 12 else (bits if bits > 8 else 8)

    def _on_burst_finished(self, result):
        origin, self._burst_origin = self._burst_origin, None
        self.bursting = False
        # restore whichever control started it, and release the other
        if origin == "record":
            self.recording = False
            self._record_kind = None
            self._set_record_button(False)
        self.burst_btn.setText("⦿  Capture burst")
        for widget in (self.burst_btn, self.burst_frames, self.burst_unit,
                       self.depth_combo, self.record_mode, self.camera_combo,
                       *self._roi_buttons):
            widget.setEnabled(True)
        self.record_btn.setEnabled(bool(getattr(self, "_cam_info", None)))

        info = self.record_info if origin == "record" else self.burst_info
        written = result.get("written", 0)
        dropped = result.get("dropped", 0)
        directory = result.get("directory", "")
        name = os.path.basename(directory)
        if written == 0:
            # released before a single frame arrived: don't leave an empty
            # folder behind to be mistaken for a capture — but only ever
            # remove a burst folder that really holds no frames
            if (directory and os.path.isdir(directory)
                    and os.path.basename(directory).startswith("burst_")
                    and not glob.glob(os.path.join(directory, "*.tif"))):
                shutil.rmtree(directory, ignore_errors=True)
            self.review.refresh()
            info.setStyleSheet("font-size: 11px;")
            info.setText("Too short — no frames captured. Hold a little longer.")
            return
        # have it ready to play before the message says it is saved
        self.review.refresh(select=directory)
        msg = (f"Saved {written} frames to {name} at "
               f"{result.get('effective_fps', 0):.1f} fps — see the Review tab")
        if dropped:
            msg += f" — {dropped} dropped (disk too slow)"
            info.setStyleSheet("color: #b35000; font-size: 11px;")
        else:
            info.setStyleSheet("font-size: 11px;")
        for err in result.get("errors", [])[:1]:
            msg += f"\nwrite error: {err}"
        info.setText(msg)
        fps = result.get("effective_fps", 0)
        self.capture_saved.emit({"path": directory, "kind": "burst", "frames": written,
                                 "seconds": written / fps if fps else 0.0})
        self.map_tab.burst_saved(directory)

    def _static_metadata(self):
        """Everything needed to reproduce this capture, saved into the
        burst's manifest.json."""
        d = dict(getattr(self, "_cam_info", None) or {})
        status = (self.cam_thread.latest_status if self.cam_thread else {}) or {}
        w, h = self.roi or (d.get("width"), d.get("height"))
        meta = {
            "camera": {
                "model": d.get("model"),
                "serial": d.get("serial"),
                "vendor": d.get("vendor"),
                "firmware": d.get("firmware"),
                "interface": d.get("interface"),
                "link_speed_mode": status.get("link_speed_mode"),
            },
            # What the GUI asked for. What the camera actually reports is
            # captured separately as camera_state_at_start/at_end, read from
            # the device itself — the two disagreeing is itself informative.
            "acquisition_requested": {
                "pixel_format": d.get("pixel_format"),
                "bit_depth": pixel_format_bits(d.get("pixel_format", "")),
                "width": w,
                "height": h,
                # live values: the ROI may have been moved since connecting
                "offset_x": status.get("offset_x", d.get("offset_x")),
                "offset_y": status.get("offset_y", d.get("offset_y")),
                "sensor_width": d.get("width_max"),
                "sensor_height": d.get("height_max"),
                "full_frame_width": d.get("width_default"),
                "full_frame_height": d.get("height_default"),
                "requested_fps": self.fps_spin.value(),
                "auto_brightness_enabled": self.auto_exp.isChecked(),
                "per_frame_chunks": d.get("chunks"),
            },
            "software": {
                "application": "LIMBUS camera recorder",
                "python": platform.python_version(),
                "numpy": np.__version__,
                "opencv": cv2.__version__,
                "tifffile": getattr(tifffile, "__version__", None)
                if HAVE_TIFFFILE else None,
                "pylon": _pylon_version(),
                "platform": platform.platform(),
                "hostname": platform.node(),
            },
        }
        if self.tour.practice.on:
            meta["practice"] = True         # made during the tutorial: no patient
        if not d.get("chunks"):
            meta["acquisition_requested"]["per_frame_note"] = (
                "camera provides no per-frame chunk data; frames.csv carries "
                "host timestamps only")
        return meta

    def _pol_changed(self, idx):
        smooth = idx == 0
        self._apply(pol_smooth=smooth)
        d = getattr(self, "_cam_info", None)
        if d and d.get("polarized"):
            # info dims were reported for the mode active at connect time
            base_w = d["width"] * (2 if d.get("smooth") else 1)
            base_h = d["height"] * (2 if d.get("smooth") else 1)
            w = base_w // 2 if smooth else base_w
            h = base_h // 2 if smooth else base_h
            self.camera_label.setText(
                f"{d['model']}  ({d['serial']})\n{w}×{h} mono")

    def _auto_exposure_toggled(self, on):
        self.exp_spin.setEnabled(not on)
        self._desired["auto_exposure"] = on
        self._apply(auto_exposure=on)
        if not on:
            self._desired["exposure_us"] = self.exp_spin.value()
            self._apply(exposure_us=self.exp_spin.value())

    def _on_status(self, status):
        """Show what the camera is doing right now — the values auto-exposure
        and auto-gain are currently choosing, not what was last requested."""
        auto_exp = str(status.get("exposure_auto", "Off")) != "Off"
        auto_gain = str(status.get("gain_auto", "Off")) != "Off"
        shown = {
            "exposure_us": (f"{status['exposure_us']:.0f} µs"
                            + (" (auto)" if auto_exp else "")
                            if status.get("exposure_us") is not None else None),
            "gain": (f"{status['gain']:.1f}" + (" (auto)" if auto_gain else "")
                     if status.get("gain") is not None else None),
            "black_level": (f"{status['black_level']:.1f}"
                            if status.get("black_level") is not None else None),
            "measured_fps": f"{status.get('measured_fps', 0):.1f} fps",
            "max_fps": (f"{status['max_fps']:.1f} fps"
                        if status.get("max_fps") else None),
            "sensor_readout_us": (f"{status['sensor_readout_us']:.0f} µs"
                                  if status.get("sensor_readout_us") else None),
            "temperature_c": (f"{status['temperature_c']:.1f} °C"
                              if status.get("temperature_c") is not None
                              else None),
            "frames_incomplete": str(status.get("frames_incomplete", 0)),
        }
        for key, label in self.live_labels.items():
            text = shown.get(key)
            label.setText(text if text else "—")
            # incomplete frames mean the link dropped data: never show that in
            # the same calm grey as a normal reading
            if key == "frames_incomplete":
                label.setStyleSheet(
                    "font-family: monospace; color: #b35000;"
                    if status.get("frames_incomplete") else
                    "font-family: monospace;")

        # the ceiling moves with ROI, pixel format and exposure, so refresh the
        # hint from every poll rather than freezing it at connect time
        self._update_roi_hint()

        # exposure longer than the frame period caps the frame rate
        exposure = status.get("exposure_us")
        want = self.fps_spin.value()
        if exposure and want and exposure > 1e6 / want:
            self.exp_hint.setText(
                f"⚠ {exposure:.0f} µs exposure limits the camera to "
                f"{1e6 / exposure:.1f} fps")
        else:
            self.exp_hint.setText("")

        if self.bursting and "burst_offered" in status:
            offered = status.get("burst_offered", 0)
            target = status.get("burst_target", 0)
            dropped = status.get("burst_dropped", 0)
            if target:
                text = f"Capturing {offered}/{target}…"
            else:
                # open-ended (Record button): show elapsed time too
                secs = time.monotonic() - (self.record_started or time.monotonic())
                text = f"● {secs:.1f} s · {offered} frames"
            if dropped:
                text += f"  ·  {dropped} dropped"
            info = self.record_info if self._burst_origin == "record" \
                else self.burst_info
            info.setText(text)

    def _gain_changed(self, ticks):
        gain = self._gain_min + ticks * self._gain_scale
        self.gain_label.setText(f"{gain:.0f}")
        self._desired["gain"] = gain
        self._apply(gain=gain)

    def _choose_folder(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Choose output folder", self.output_dir)
        if d:
            self.output_dir = d
            self.out_edit.setText(d)
            self.review.refresh()

    def _open_folder(self):
        open_in_file_manager(self.output_dir)

    # ---- status bar ---------------------------------------------------------
    def _update_status(self):
        if not self.cam_thread:
            return
        parts = [f"{self.cam_thread.measured_fps:.1f} fps"]
        if self.recording and self._record_kind == "burst":
            # burst progress is shown from the live status; only guard the disk
            if shutil.disk_usage(self.output_dir).free < MIN_FREE_BYTES:
                self._toggle_record()
                QtWidgets.QMessageBox.warning(
                    self, "Disk full",
                    "Burst stopped automatically — the disk is almost full.")
                return
        elif self.recording:
            free = shutil.disk_usage(self.output_dir).free
            if free < MIN_FREE_BYTES:
                self._toggle_record()
                QtWidgets.QMessageBox.warning(
                    self, "Disk full",
                    "Recording stopped automatically — the disk is "
                    "almost full.")
                return
            secs = int(time.monotonic() - self.record_started)
            writer = self.cam_thread.writer
            if writer:
                parts.append(f"REC {secs // 60:02d}:{secs % 60:02d}")
                parts.append(f"{writer.frames_written} frames")
                if writer.frames_dropped:
                    # say what is actually being written, not just that
                    # something went wrong
                    elapsed = max(time.monotonic() - self.record_started, 0.1)
                    parts.append(
                        f"dropping! saving {writer.frames_written / elapsed:.1f}"
                        f" of {self.fps_spin.value():.0f} fps")
                    self.record_info.setStyleSheet("color: #b35000;")
                else:
                    self.record_info.setStyleSheet("")
                try:
                    size = os.path.getsize(writer.path)
                    parts.append(f"{size / 1e6:.0f} MB")
                    parts.append(f"{free / 1e9:.1f} GB free")
                except OSError:
                    pass
            self.record_info.setText("  |  ".join(parts[1:]))
        self.status.setText("  |  ".join(parts))

        # warn if exposure limits the frame rate
        rf = self.cam_thread.resulting_fps
        want = self.fps_spin.value()
        if rf and not self.recording and rf < want * 0.95:
            self.status.setText(
                f"{self.cam_thread.measured_fps:.1f} fps — limited to "
                f"{rf:.1f} fps by exposure time")

    def _wait_for_burst(self):
        """Don't let closing outrun a burst. Its manifest.json and frames.csv
        are written as it finishes, on a background thread, and the app exits
        without waiting for those — closing mid-burst would keep the frames
        but lose the metadata that makes them reproducible."""
        dlg = QtWidgets.QProgressDialog(
            "Saving the burst and its metadata…", None, 0, 0, self)
        dlg.setWindowTitle("Saving burst")
        dlg.setWindowModality(QtCore.Qt.WindowModal)
        dlg.setCancelButton(None)
        dlg.setMinimumDuration(0)
        dlg.show()
        # the grab loop ends the burst on its next frame; if frames have
        # stopped arriving, close the writer ourselves instead of hanging
        nudge = time.monotonic() + 3.0
        deadline = time.monotonic() + 600.0
        while self.bursting and time.monotonic() < deadline:
            if nudge and time.monotonic() > nudge:
                nudge = None
                self.cam_thread._finish_burst()
            QtWidgets.QApplication.processEvents()
            time.sleep(0.05)
        dlg.close()

    def closeEvent(self, event):
        self.tour.shutdown()
        self.pedal.stop()
        if self.bursting and self.cam_thread:
            self.cam_thread.stop_burst()  # flushes what was captured so far
            self._wait_for_burst()
        if self.recording:
            self._toggle_record()  # starts background finalization
        fin = self._finishing
        if fin and not fin["done"]:
            dlg = QtWidgets.QProgressDialog(
                "Finishing the recording — this can take a while for "
                "large files.\nPlease don't unplug the camera or power.",
                None, 0, 0, self)
            dlg.setWindowTitle("Saving recording")
            dlg.setWindowModality(QtCore.Qt.WindowModal)
            dlg.setCancelButton(None)
            dlg.setMinimumDuration(0)
            dlg.show()
            while not fin["done"]:
                QtWidgets.QApplication.processEvents()
                time.sleep(0.05)
            dlg.close()
        client, self.live = self.live, None
        if client is not None:
            if self.cam_thread:
                self.cam_thread.live = None
            client.stop()
        if self.cam_thread:
            self.cam_thread.sharpness = None
            self.cam_thread.shutdown()
        self._sharp_worker.stop()
        self._clicker.stop()
        self.review.shutdown()
        self.map_tab.shutdown()
        event.accept()


def _log_without_console():
    """Started without a console (pythonw: the Start-menu shortcut), output
    and errors would vanish. Send them to LOG_PATH instead, and show an
    uncaught exception in a dialog rather than letting PyQt abort the app
    without a word."""
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    try:
        if os.path.getsize(LOG_PATH) > 5e6:
            os.replace(LOG_PATH, LOG_PATH + ".1")
    except OSError:
        pass
    log = open(LOG_PATH, "a", encoding="utf-8", buffering=1)
    sys.stdout = sys.stderr = log
    print(f"--- {datetime.now().isoformat(timespec='seconds')} {APP_TITLE} "
          f"(Python {platform.python_version()}, {sys.executable})")

    shown = set()
    dialog = {"open": False}

    def show(kind, value, tb):
        log.write("".join(traceback.format_exception(kind, value, tb)))
        # each error once (one raised by a timer would otherwise repeat
        # every tick), and never a dialog on top of another
        message = f"{kind.__name__}: {value}"
        if (QtWidgets.QApplication.instance() is None or message in shown
                or dialog["open"]):
            return
        shown.add(message)
        dialog["open"] = True
        try:
            QtWidgets.QMessageBox.critical(
                None, "Unexpected error", f"{message}\n\nThe details are in {LOG_PATH}")
        finally:
            dialog["open"] = False

    sys.excepthook = show


def main():
    if sys.stderr is None:
        _log_without_console()
    if sys.platform == "win32":
        # before any window: the taskbar then shows the app's own icon
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName("Camera Video Recorder")
    if os.path.isfile(ICON_PATH):
        app.setWindowIcon(QtGui.QIcon(ICON_PATH))
    if FFMPEG is None:
        hint = ("winget install Gyan.FFmpeg" if sys.platform == "win32"
                else "sudo apt install ffmpeg")
        message = f"ffmpeg is required but was not found. Install it with: {hint}"
        print(message)
        QtWidgets.QMessageBox.critical(None, APP_TITLE, message)
        sys.exit(1)
    win = MainWindow()
    avail = QtWidgets.QApplication.primaryScreen().availableGeometry()
    if avail.width() <= 1366 or avail.height() <= 800:
        win.showMaximized()   # small screen: use all of it
    else:
        win.show()
    rc = app.exec_()
    # skip Python finalization: GObject (Aravis) teardown at interpreter
    # exit can segfault after everything is already cleanly closed
    os._exit(rc)


if __name__ == "__main__":
    main()

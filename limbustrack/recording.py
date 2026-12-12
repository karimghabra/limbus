"""Reading a recording, frame by frame.

A recording is a folder of TIFF frames as the recorder writes it (frame_000000.tif ..., manifest.json), or a clip: one
.npz file with its frames, which may hold the truth of a synthetic recording too.
"""
import json
import pathlib

import numpy as np

from .settings import FPS


class Recording:
    """height, width, fps, um_per_px (None: not stored), name, truth (a VesselGraph, for a synthetic clip); len(), [k]
    and iteration give the frames as (height, width) arrays"""
    truth = None
    um_per_px = None

    def __init__(self, name, fps, count, height, width):
        self.name, self.fps, self.count, self.height, self.width = name, float(fps), count, height, width

    def __len__(self):
        return self.count

    def __iter__(self):
        return (self[k] for k in range(self.count))

    def __repr__(self):
        return f"<{self.name}: {self.count} frames of {self.width} x {self.height} px, {self.fps:g} per second>"


class TiffFolder(Recording):
    def __init__(self, folder, fps=None):
        import tifffile
        self._read = tifffile.imread
        folder = pathlib.Path(folder)
        self.files = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".tif", ".tiff") and not p.name.startswith("."))
        if not self.files:
            raise ValueError(f"no TIFF frames in {folder}")
        first = np.asarray(self._read(self.files[0]))
        if first.ndim != 2:
            raise ValueError(f"{self.files[0].name} has shape {first.shape}; frames must be single-channel pictures, one per file")
        super().__init__(folder.name, fps or self._frame_rate(folder) or FPS, len(self.files), *first.shape)

    @staticmethod
    def _frame_rate(folder):
        """the rate the camera really ran at, as the recorder wrote it down"""
        try:
            manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        for part, key in (("capture", "effective_fps"), ("camera_state_at_start", "resulting_fps"), ("acquisition_requested", "requested_fps")):
            rate = (manifest.get(part) or {}).get(key)
            if isinstance(rate, (int, float)) and rate > 0:
                return float(rate)
        return None

    def __getitem__(self, k):
        frame = np.asarray(self._read(self.files[k]))
        if frame.shape != (self.height, self.width):
            raise ValueError(f"{self.files[k].name} is {frame.shape}, the frames before it are {(self.height, self.width)}")
        return frame


class Clip(Recording):
    """frames stored as 8-bit JPEG pictures of the square root of the counts, whose noise is about even at every
    brightness (`save_clip`)"""

    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        about = json.loads(str(z["about"]))
        self._bytes, self._start, self._top = z["frames"], z["start"], about["top"]
        self.um_per_px, self.about = about.get("um_per_px"), about
        super().__init__(about["name"], about["fps"], len(self._start) - 1, about["height"], about["width"])
        if "truth" in z.files:
            from .graph import VesselGraph
            self.truth = VesselGraph.from_dict(json.loads(str(z["truth"])))

    def __getitem__(self, k):
        import cv2
        if not -self.count <= k < self.count:
            raise IndexError(k)
        k %= self.count
        code = cv2.imdecode(self._bytes[self._start[k]:self._start[k + 1]], cv2.IMREAD_GRAYSCALE)
        return (code.astype(np.float32) / 255.0) ** 2 * self._top


def save_clip(path, frames, fps, um_per_px=None, name="clip", truth=None, quality=92, **about):
    import cv2
    frames = [np.asarray(f, np.float32) for f in frames]
    top = float(max(f.max() for f in frames))
    parts = [cv2.imencode(".jpg", np.round(255 * np.sqrt(np.clip(f / top, 0, 1))).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, quality])[1].ravel() for f in frames]
    about = dict(about, name=name, fps=fps, um_per_px=um_per_px, top=top, height=frames[0].shape[0], width=frames[0].shape[1])
    extra = {} if truth is None else dict(truth=np.array(json.dumps(truth.to_dict())))
    np.savez_compressed(path, frames=np.concatenate(parts), start=np.r_[0, np.cumsum([len(p) for p in parts])], about=np.array(json.dumps(about)), **extra)


EXAMPLE = pathlib.Path(__file__).parent / "data" / "synthetic_clip.npz"


def open_recording(path, fps=None):
    """a recorder's folder of TIFF frames, or a clip (.npz); "example": the synthetic clip that comes with the package"""
    if str(path) == "example":
        return Clip(EXAMPLE)
    path = pathlib.Path(path)
    if path.is_dir():
        return TiffFolder(path, fps)
    if path.suffix == ".npz" and path.is_file():
        return Clip(path)
    raise FileNotFoundError(f"{path} is neither a folder of TIFF frames nor an .npz clip")

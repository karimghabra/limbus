"""Running the tracker over a recording.

    tracker = Tracker(height, width)
    for frame in frames:
        placement = tracker.push(frame)
    graph = tracker.finish()

This is the offline runner. Time is counted, not measured: a frame arrives every 1 / fps seconds and a call of the
network takes 1 / `batches_per_s`. The network therefore grows as it does live, and comes out the same on a fast, a
slow or a busy computer. (live.py runs the same loop against the wall clock.)
"""
import warnings

from . import __version__
from .assemble import connect
from .convert import to_graph
from .graph import MemoryImage
from .loop import Loop
from .settings import FPS, Settings
from .stabilise import Stabiliser


class CountedClock:
    """time that passes only when the loop works or waits"""

    def __init__(self, per_call):
        self.time, self.per_call, self.calls = 0.0, per_call, 0

    def now(self):
        return self.time

    def sleep(self, seconds):
        self.time += seconds

    def called(self):
        self.calls += 1
        self.time += self.per_call


class Tracker:
    """models: (StepNet, SeedNet), by default the trained ones (weights.load_models)"""

    def __init__(self, height, width, settings=None, fps=FPS, device="auto", models=None, on_update=None, graphs=True):
        from .weights import load_models, pick_device
        self.settings, self.fps = settings or Settings(), float(fps)
        self.device = pick_device(device)
        step_net, seed_net = models if models is not None else load_models(self.device)
        self.clock = CountedClock(1.0 / self.settings.loop.batches_per_s)
        self.stabiliser = Stabiliser(height, width, self.settings.stabiliser, self.device)
        self.loop = Loop(step_net, seed_net, height, width, self.clock, self.settings, self.device, graphs)
        self.loop.on_update = on_update
        self.frames, self.offered = 0, -1

    @property
    def placements(self):
        """one dict per frame pushed: where it lies on the canvas, whether it was kept and why not"""
        return self.stabiliser.log

    def push(self, frame):
        """the next frame, a (height, width) array of counts; the tracker works until it arrives. Returns its placement"""
        arrives = self.frames / self.fps
        while self.clock.now() < arrives:
            self.loop.step()
        placement = self.stabiliser.push(frame)
        self.frames += 1
        kept = self.stabiliser.memory.kept
        if self.loop.wants and kept > self.offered and kept >= 2:
            self._offer(last=False)
        return placement

    def _offer(self, last):
        self.offered = self.stabiliser.memory.kept
        self.loop.offer(self.stabiliser.memory.pack(self.frames - 1), last)

    def run_out(self):
        """no more frames: work through what is left"""
        if not self.frames:
            raise ValueError("no frame was pushed")
        while not self.loop.finished:
            if self.loop.wants:
                self._offer(last=True)
            self.loop.step()

    # ---------------------------------------------------------------- what came of it
    def finish(self):
        """work through what is left, and the network as a VesselGraph"""
        self.run_out()
        return self.graph()

    def graph(self, source=""):
        """the network as it is now"""
        return network_graph(self.loop, self.placements, self.settings, self.fps, source)

    def image(self):
        return memory_image(self.loop.memory, self.settings)


def network_graph(loop, placements, settings, fps, source=""):
    """the loop's tracks as a VesselGraph, with what is needed to judge it"""
    tracks, crossings, pruned = loop.network() if loop.started else ([], [], set())
    m = loop.memory
    why = {}
    for p in placements:
        if not p["kept"]:
            why[p["why"]] = why.get(p["why"], 0) + 1
    lost = why.get("no match", 0)
    if lost > 0.2 * max(len(placements), 1):
        warnings.warn(f"{lost} of {len(placements)} frames could not be placed on the picture. The tracker follows one field of "
                      "view; a recording in which the eye moves on to others gives the first one only", stacklevel=3)
    about = dict(tracker=f"limbustrack {__version__}", source=source, frames=len(placements), frames_averaged=m.kept, frames_left_out=why,
                 lines_pruned=len(pruned))
    return to_graph(connect(tracks, crossings, settings.graph), tracks, loop.flow, settings, fps,
                    dict(width=m.Wc, height=m.Hc), (m.Mx, m.My), about)


def memory_image(memory, settings):
    """the averaged picture the network was traced on"""
    darkness, motion, seen = (a.cpu().numpy() for a in memory.maps())
    return MemoryImage(darkness, motion, seen, settings.um_per_px)


def track(recording, settings=None, device="auto", on_update=None, progress=None, models=None):
    """the network of a whole recording, as (VesselGraph, MemoryImage). on_update(Update) is called about four times per
    second of video; progress(frames done, frames)"""
    settings = settings or Settings()
    if recording.um_per_px is not None:
        settings = settings.change(um_per_px=recording.um_per_px)
    tracker = Tracker(recording.height, recording.width, settings, recording.fps, device, models, on_update)
    for k, frame in enumerate(recording):
        tracker.push(frame)
        if progress is not None:
            progress(k + 1, len(recording))
    tracker.run_out()
    return tracker.graph(recording.name), tracker.image()

"""Running the tracker over a recording.

    tracker = Tracker(height, width)
    for frame in frames:
        placement = tracker.feed(frame)
    graph = tracker.finish()

This is the offline runner. Time is counted, not measured: a frame arrives every 1 / fps seconds and a call of the
network takes 1 / `batches_per_s`. The network therefore grows as it does live, and comes out the same on a fast, a
slow or a busy computer. (live.py runs the same loop against the wall clock, with the same calls.)
"""
import warnings

from . import __version__
from .assemble import connect
from .convert import to_graph
from .graph import MemoryImage
from .recording import open_recording
from .settings import FPS, Settings
from .update import to_frame
from .weights import FILES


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
    """models: the folder of the weights files (default: weights.models_folder()), or a pair (StepNet, SeedNet)"""

    def __init__(self, height, width, fps=FPS, um_per_px=None, settings=None, device="auto", models=None, on_update=None, graphs=True, name=""):
        from .loop import Loop
        from .stabilise import Stabiliser
        from .weights import load_models, pick_device
        self.settings, self.fps, self.name = settings or Settings(), float(fps), name
        if um_per_px:
            self.settings = self.settings.change(um_per_px=um_per_px)
        self.device = pick_device(device)
        self.weights = {} if isinstance(models, tuple) else dict(FILES)
        step_net, seed_net = models if isinstance(models, tuple) else load_models(self.device, models)
        self.clock = CountedClock(1.0 / self.settings.loop.batches_per_s)
        self.stabiliser = Stabiliser(height, width, self.settings.stabiliser, self.device)
        self.loop = Loop(step_net, seed_net, height, width, self.clock, self.settings, self.device, graphs)
        self.loop.on_update = self._updated
        self.on_update, self._latest = on_update, None
        self.frames, self.offered, self.ready = 0, -1, True

    def start(self):
        """(nothing is left to do: LiveTracker's start loads the networks in processes of its own)"""
        return self

    def close(self):
        pass

    def _updated(self, update):
        self._latest = update
        if self.on_update is not None:
            self.on_update(update)

    @property
    def placements(self):
        """one dict per frame fed: where it lies on the canvas, whether it was kept and why not"""
        return self.stabiliser.log

    def feed(self, frame):
        """the next frame, a (height, width) array of counts. The tracker works for as long as the next frame would take to
        arrive, counted in calls of the network; on a processor that is slower than the video"""
        if self.loop.ending:
            raise RuntimeError("this tracker has finished; start a new one for another recording")
        arrives = self.frames / self.fps
        while self.clock.now() < arrives:
            self.loop.step()
        self.stabiliser.push(frame)
        self.frames += 1
        kept = self.stabiliser.memory.kept
        if self.loop.wants and kept > self.offered and kept >= 2:
            self._offer(last=False)
        return True

    def _offer(self, last):
        self.offered = self.stabiliser.memory.kept
        self.loop.offer(self.stabiliser.memory.pack(self.frames - 1), last)

    def latest(self):
        """the newest Update (None: nothing yet). Its lines are canvas positions; `to_frame` puts them on a frame"""
        return self._latest

    def to_frame(self, points, frame=-1):
        """canvas positions as pixels of frame number `frame` (default: the newest). None when it could not be placed"""
        if not self.placements or not self.placements[frame]["placed"]:
            return None
        m = self.stabiliser.memory
        return to_frame(points, self.placements[frame], (m.H, m.W), (m.My, m.Mx))

    def network(self):
        """the network as it is now, as a VesselGraph"""
        tracks, crossings, pruned = self.loop.network() if self.loop.started else ([], [], set())
        m = self.loop.memory
        return to_network(tracks, crossings, self.loop.flow, len(pruned), self.placements, m.kept, self.settings, self.fps, self.name, "offline", (m.Wc, m.Hc), self.weights)

    def finish(self):
        """no more frames: work through what is left, and return the finished VesselGraph"""
        if not self.frames:
            raise ValueError("no frame was fed")
        while not self.loop.finished:
            if self.loop.wants:
                self._offer(last=True)
            self.loop.step()
        return self.network()

    @property
    def image(self):
        """the averaged picture the network is traced on"""
        return memory_image(self.loop.memory, self.settings)


def to_network(tracks, crossings, flow, pruned, placements, averaged, settings, fps, source, run, size, weights):
    """the loop's lines as a VesselGraph, with what is needed to judge it and to make it again"""
    why = {}
    for p in placements:
        if not p["kept"]:
            why[p["why"]] = why.get(p["why"], 0) + 1
    lost = why.get("no match", 0)
    if lost > 0.2 * max(len(placements), 1):
        warnings.warn(f"{lost} of {len(placements)} frames could not be placed on the picture. The tracker follows one field of "
                      "view; a recording in which the eye moves on to others gives the first one only", stacklevel=3)
    about = dict(tracker="limbustrack", version=__version__, weights=weights, run=run, pruning=settings.prune.on, source=source, frames=len(placements),
                 frames_averaged=averaged, frames_left_out=why, lines_pruned=pruned)
    My, Mx = settings.stabiliser.margin
    return to_graph(connect(tracks, crossings, settings.graph), tracks, flow, settings, fps, dict(width=size[0], height=size[1]), (Mx, My), about)


def memory_image(memory, settings):
    """the averaged picture the network was traced on"""
    darkness, motion, seen = (a.cpu().numpy() for a in memory.maps())
    return MemoryImage(darkness, motion, seen, settings.um_per_px)


def track(recording, settings=None, device="auto", on_update=None, progress=None, models=None):
    """the network of a whole recording (a folder, a clip, or an opened Recording), as (VesselGraph, MemoryImage).
    on_update(Update) is called about four times per second of video; progress(frames done, frames)"""
    if not hasattr(recording, "height"):
        recording = open_recording(recording)
    tracker = Tracker(recording.height, recording.width, recording.fps, recording.um_per_px, settings, device, models, on_update, name=recording.name)
    for k, frame in enumerate(recording):
        tracker.feed(frame)
        if progress is not None:
            progress(k + 1, len(recording))
    return tracker.finish(), tracker.image

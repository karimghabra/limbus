"""Tracing while the frames arrive.

    tracker = LiveTracker(height, width, fps).start()
    tracker.feed(frame)                  # for every frame, from any thread; never waits
    tracker.latest()                     # what is drawn right now, as an Update; cheap enough for every screen refresh
    tracker.network()                    # the network as it is now, as a VesselGraph; takes about a second
    graph = tracker.finish()             # no more frames: the finished VesselGraph

Two processes do the work, so that neither holds up the program that feeds them:

  camera    places every frame on the average and hands the average over when asked
  tracker   the loop of loop.py against the wall clock

The program that feeds them needs numpy, scipy and OpenCV only: torch is loaded in the two processes, and not here.
A graphics card is needed to keep up with a camera: on a processor the same loop runs, but far behind.
"""
import pickle
import queue
import threading
import time
import traceback

import numpy as np

from . import __version__
from .settings import FPS, Settings
from .update import to_frame

WAITING_FRAMES = 32                       # frames that may wait for the camera process before one is refused


class WallClock:
    def __init__(self, start):
        self.start, self.calls = start, 0

    def now(self):
        return time.time() - self.start

    def sleep(self, seconds):
        time.sleep(seconds)

    def called(self):
        self.calls += 1


def _layout(height, width, s):
    """name -> (type, shape) of what Memory.pack hands over, without loading torch"""
    size = (height + 2 * s.margin[0], width + 2 * s.margin[1])
    return dict(mean=("float32", size), count=("int16", size), flicker=("float16", size),
                last_frames=("float16", (s.keep_last, *size)), last_changes=("float16", (s.keep_last, *size)))


def _arrays(shared, layout):
    return {k: np.frombuffer(shared[k], dtype).reshape(shape) for k, (dtype, shape) in layout.items()}


def _prepare(share, device, threads):
    """use no more of the computer than was given"""
    import cv2
    import torch
    from .weights import pick_device
    torch.set_num_threads(threads)
    cv2.setNumThreads(threads)
    device = pick_device(device)
    if share and device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(share)
    return device


def _reported(work):
    """a process that fails says why before it ends"""
    def run(out, *rest):
        try:
            work(out, *rest)
        except Exception as e:
            traceback.print_exc()
            out.put(("failed", f"{work.__name__.strip('_')}: {type(e).__name__}: {e}"))
    return run


# -------------------------------------------------------------------- the camera process
def _camera(out, size, settings, device, share, threads, shared, slots, ctl):
    import torch
    device = _prepare(share, device, threads)
    from .stabilise import Stabiliser
    H, W = size
    layout = _layout(H, W, settings.stabiliser)
    average = {k: torch.from_numpy(a) for k, a in _arrays(shared, layout).items()}
    slots = np.frombuffer(slots, np.float32).reshape(-1, H, W)
    warm, rng = Stabiliser(H, W, settings.stabiliser, device), np.random.default_rng(0)
    for _ in range(12):
        warm.push(rng.integers(500, 1500, (H, W)).astype(np.float32))
    del warm
    stabiliser, k, offered = Stabiliser(H, W, settings.stabiliser, device), 0, -1
    out.put(("ready", "camera", device))

    def hand_over(last):
        packed = stabiliser.memory.pack(k - 1)
        for name, tensor in average.items():
            tensor.copy_(packed[name])
        ctl["about"].put((packed["last_index"], packed["next_place"], packed["kept"], packed["frame"], last))

    while not ctl["stop"].is_set():
        try:
            item = ctl["frames"].get(timeout=0.2)
        except queue.Empty:
            continue
        if item is None:
            break
        slot, due = item
        placement = stabiliser.push(slots[slot].copy())
        ctl["free"].put(slot)
        k += 1
        kept = stabiliser.memory.kept
        if ctl["wanted"].is_set() and kept > offered and kept >= 2:
            ctl["wanted"].clear()
            hand_over(False)
            offered = kept
        out.put(("placed", k - 1, placement, time.time() - due))
    while not ctl["stop"].is_set() and not ctl["wanted"].wait(0.2):
        pass
    if not ctl["stop"].is_set():
        ctl["wanted"].clear()
        hand_over(True)


# -------------------------------------------------------------------- the tracker process
def _tracker(out, size, settings, device, share, threads, shared, models, check, average_every, ctl):
    import torch
    device = _prepare(share, device, threads)
    from .loop import Loop
    from .runner import memory_image
    from .weights import load_models
    clock = WallClock(0.0)
    loop = Loop(*load_models(device, models, check), *size, clock, settings, device)
    loop.view.warm_up(3 + 2 * settings.stabiliser.keep_last, loop.memory.Hc, loop.memory.Wc)
    shared = {k: torch.from_numpy(a) for k, a in _arrays(shared, _layout(*size, settings.stabiliser)).items()}
    latest = []
    loop.on_update = latest.append
    out.put(("ready", "tracker", device))
    while not ctl["go"].wait(0.2):
        if ctl["stop"].is_set():
            return
    clock.start = ctl["start"].value
    ctl["wanted"].set()
    waiting, last_average = True, 0.0

    def network():
        """packed here and now: the loop goes on changing the lines"""
        tracks, crossings, pruned = loop.network() if loop.started else ([], [], set())
        return pickle.dumps(dict(tracks=tracks, crossings=crossings, pruned=len(pruned), flow=loop.flow, kept=loop.memory.kept, frame=loop.frame), 5)

    while not loop.finished and not ctl["stop"].is_set():
        if waiting:
            try:
                last_index, next_place, kept, frame, last = ctl["about"].get_nowait()
                loop.offer(dict(shared, last_index=last_index, next_place=next_place, kept=kept, frame=frame), last)
                waiting = False
            except queue.Empty:
                pass
        loop.step()
        if loop.wants and not waiting:                  # the average has been read: the camera may write the next one
            waiting = True
            ctl["wanted"].set()
        while latest:
            out.put(("update", latest.pop(0)))
            if average_every and clock.now() - last_average > average_every:
                last_average = clock.now()
                darkness, _, seen = (a[::2, ::2].cpu().numpy() for a in loop.memory.maps())
                out.put(("average", darkness, seen))
        if ctl["network_wanted"].is_set():
            ctl["network_wanted"].clear()
            out.put(("network", network()))
    if not ctl["stop"].is_set():
        out.put(("finished", network(), memory_image(loop.memory, settings), clock.now(), clock.calls))


# -------------------------------------------------------------------- the program's side
class LiveTracker:
    """device: auto, cpu or cuda. models: the folder of the weights files (default: weights.models_folder()).
    memory_shares: the share of the graphics card's memory the camera and the tracker process may use. threads: processor
    threads each of the two may use. average_every: seconds between pictures of the average for `listen`; None: none.
    check_weights=False: weights other than the published ones are taken, too.
    listen(item): called with everything the two processes report, in a thread of its own. When it raises,
    the tracker stops with that error."""

    def __init__(self, height, width, fps=FPS, um_per_px=None, settings=None, device="auto", models=None, memory_shares=(None, None), threads=2,
                 average_every=None, listen=None, name="live", check_weights=True):
        if height < 64 or width < 64:
            raise ValueError(f"frames of {width} x {height} px are too small")
        self.height, self.width, self.fps, self.name = int(height), int(width), float(fps), name
        self.settings = settings or Settings()
        if um_per_px:
            self.settings = self.settings.change(um_per_px=um_per_px)
        self._how = (device, models, memory_shares, threads, average_every, check_weights)
        self._listen, self._changed, self._lock = listen, threading.Condition(), threading.Lock()
        self.devices, self.error, self.image, self.report = {}, None, None, None
        self.refused = 0                                # frames that came before it was ready, or faster than they are placed
        self.placements, self._late, self._arrived, self._updates = [], [], [], []
        self._latest = self._network = self._finished = None
        self._processes, self._closed, self._ended = [], False, False

    # ---------------------------------------------------------------- starting
    def start(self, wait=True, timeout=180):
        """start the two processes and load the networks (some seconds). wait=False: return at once; frames are refused
        until `ready`"""
        import multiprocessing as mp
        from . import weights
        if self._processes:
            raise RuntimeError("already started")
        device, models, shares, threads, average_every, check = self._how
        if weights.missing(models):
            raise weights.WeightsMissing(weights.missing_text(models))
        context, size, s = mp.get_context("spawn"), (self.height, self.width), self.settings
        if mp.current_process().daemon:
            raise RuntimeError("LiveTracker starts processes of its own, which a daemonic process may not do: start yours with daemon=False")
        shared = {k: context.RawArray("b", int(np.prod(shape)) * np.dtype(dtype).itemsize) for k, (dtype, shape) in _layout(*size, s.stabiliser).items()}
        slots = context.RawArray("b", WAITING_FRAMES * self.height * self.width * 4)
        self._slots = np.frombuffer(slots, np.float32).reshape(-1, *size)
        self._ctl = ctl = {k: context.Event() for k in ("go", "wanted", "stop", "network_wanted")}
        ctl.update({k: context.Queue() for k in ("about", "frames", "free")}, start=context.Value("d", 0.0))
        for k in range(WAITING_FRAMES):
            ctl["free"].put(k)
        self._out = context.Queue()
        self._processes = [
            context.Process(target=_camera_process, args=(self._out, size, s, device, shares[0], threads, shared, slots, ctl), daemon=True, name="limbustrack camera"),
            context.Process(target=_tracker_process, args=(self._out, size, s, device, shares[1], threads, shared, models, check, average_every, ctl), daemon=True,
                            name="limbustrack tracker")]
        for p in self._processes:
            p.start()
        threading.Thread(target=self._receive, daemon=True, name="limbustrack listener").start()
        if wait:
            try:
                self._wait(lambda: self.ready, timeout, "loading the networks")
            except Exception:
                self.close()
                raise
        return self

    @property
    def ready(self):
        """frames are taken"""
        return len(self.devices) == 2 and not self.error and not self._closed

    def _receive(self):
        try:
            self._take_reports()
        except Exception as e:
            with self._changed:
                if self._closed:
                    return
                traceback.print_exc()
                if self._finished is None:
                    self.error = self.error or f"listener: {type(e).__name__}: {e}"
                    self._changed.notify_all()

    def _take_reports(self):
        while not self._closed:
            try:
                item = self._out.get(timeout=0.5)
            except queue.Empty:
                dead = [p for p in self._processes if p.exitcode not in (None, 0)]
                if dead and not self._closed and self._finished is None:
                    item = ("failed", f"the {dead[0].name} process ended (exit code {dead[0].exitcode})")
                else:
                    continue
            with self._changed:
                kind = item[0]
                if kind == "ready":
                    self.devices[item[1]] = item[2]
                elif kind == "placed":
                    self.placements.append(item[2])
                    self._late.append(item[3])
                elif kind == "update":
                    self._latest = u = item[1]
                    caught_up_to = u.caught_up_to
                    behind = None if caught_up_to is None else u.time - self._arrived[caught_up_to]
                    self._updates.append((u.time, behind, u.length_px(), len(u.lines)))
                elif kind == "network":
                    self._network = item[1]
                elif kind == "finished":
                    self._finished = item[1:]
                elif kind == "failed":
                    self.error = self.error or item[1]
                self._changed.notify_all()
            if self._listen is not None:
                self._listen(item)
            if item[0] == "failed":
                return

    def _wait(self, done, timeout, what):
        with self._changed:
            if not self._changed.wait_for(lambda: done() or self.error or self._closed, timeout):
                raise TimeoutError(f"{what} took longer than {timeout} s")
            if self.error:
                raise RuntimeError(f"the live tracker stopped: {self.error}")
            if not done():
                raise RuntimeError("the live tracker was closed")

    # ---------------------------------------------------------------- while it runs
    def feed(self, frame, when=None):
        """the next frame, a (height, width) array of counts; it is copied. Returns at once: True when the frame was taken,
        False when it was refused (not ready, stopped, or too many are waiting). when: time.time() of its arrival"""
        frame = np.asarray(frame)
        if frame.shape != (self.height, self.width):
            raise ValueError(f"a frame of shape {frame.shape}; this tracker was made for {(self.height, self.width)}")
        with self._lock:
            if not self.ready or self._ended:
                self.refused += 1
                return False
            try:
                slot = self._ctl["free"].get_nowait()
            except queue.Empty:
                self.refused += 1
                return False
            self._slots[slot] = frame
            when = time.time() if when is None else when
            if not self._arrived:
                self._ctl["start"].value = when
                self._ctl["go"].set()
            self._arrived.append(when - self._ctl["start"].value)
            self._ctl["frames"].put((slot, when))
            return True

    def latest(self):
        """the newest Update (None: nothing yet). Its lines are canvas positions; `to_frame` puts them on a frame"""
        return self._latest

    @property
    def behind_s(self):
        """seconds between the newest frame whose average is worked through and the newest update; None before the first
        network is complete"""
        return self._updates[-1][1] if self._updates else None

    def to_frame(self, points, frame=-1):
        """canvas positions as pixels of frame number `frame` (default: the newest one placed). None when that frame could
        not be placed, as in a blink"""
        if not self.placements or not self.placements[frame]["placed"]:
            return None
        return to_frame(points, self.placements[frame], (self.height, self.width), self.settings.stabiliser.margin)

    def network(self, timeout=60):
        """the network as it is now, as a VesselGraph. The tracing pauses for some tenths of a second to hand it over"""
        if self._finished is None:
            if not self._arrived:
                raise ValueError("no frame was fed")
            self._network = None
            self._ctl["network_wanted"].set()
            self._wait(lambda: self._network is not None or self._finished is not None, timeout, "handing the network over")
        return self._graph(self._finished[0] if self._finished is not None else self._network)

    def _graph(self, packed):
        from .runner import to_network
        from .weights import FILES
        N = pickle.loads(packed)
        s = self.settings.stabiliser
        return to_network(N["tracks"], N["crossings"], N["flow"], N["pruned"], self.placements[:], N["kept"], self.settings, self.fps, self.name, "live",
                          (self.width + 2 * s.margin[1], self.height + 2 * s.margin[0]), dict(FILES) if self._how[-1] else {})

    # ---------------------------------------------------------------- ending
    def finish(self, timeout=600):
        """no more frames: wait until the tracker has worked through what is left, and return the finished VesselGraph.
        `image` then holds the averaged picture and `report` how well it kept up"""
        if self._finished is None:
            with self._lock:
                if not self._arrived and not self.error:
                    self.close()
                    raise ValueError("no frame was fed")
                if not self._ended:
                    self._ended = True
                    self._ctl["frames"].put(None)
            self._wait(lambda: self._finished is not None, timeout, "finishing")
            _, self.image, done, calls = self._finished
            self.report = self._kept_up(done, calls)
            self.close()
        return self._graph(self._finished[0])

    def _kept_up(self, done, calls):
        behind = [b for _, b, _, _ in self._updates if b is not None]
        steps = np.diff([u[0] for u in self._updates])
        why = {}
        for p in self.placements:
            if not p["kept"]:
                why[p["why"]] = why.get(p["why"], 0) + 1
        return dict(frames=len(self.placements), frames_refused=self.refused, frames_left_out=why, video_s=self._arrived[-1] + 1 / self.fps, devices=self.devices,
                    updates_per_s=float(1 / np.median(steps)) if len(steps) else 0.0, behind_s_median=float(np.median(behind)) if behind else None,
                    behind_s_p90=float(np.quantile(behind, 0.9)) if behind else None,
                    first_network_s=next((u[0] for u in self._updates if u[1] is not None), None), finished_after_video_s=done - self._arrived[-1],
                    network_calls=calls, frame_placed_after_ms=float(1000 * np.median(self._late)), updates=self._updates)

    def close(self):
        """stop the two processes, whatever they are doing"""
        if self._closed:
            return
        if self._processes:
            self._ctl["stop"].set()
            for p in self._processes:
                p.join(5)
                if p.is_alive():
                    p.terminate()
        with self._changed:
            self._closed = True
            self._changed.notify_all()

    def __enter__(self):
        return self if self._processes else self.start()

    def __exit__(self, *_):
        self.close()


def _camera_process(*args):
    _reported(_camera)(*args)


def _tracker_process(*args):
    _reported(_tracker)(*args)

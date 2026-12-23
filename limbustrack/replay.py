"""A run of the tracker with everything kept that is needed to show how it came about: the notebook and the spec sheet's
animations are made from it.

    replay = record(open_recording("example"))
    replay.pictures[10]      the average after that many hand-overs
    replay.updates           the network as it grew
    replay.steps             every question a head asked: where, what it saw, what the network answered, which way it took
    replay.checks            every check of a drawn line, and what it found
    replay.tracks            every line before pruning, and replay.tracker for the rest

It changes nothing in the run: the network is the one `runner.track` gives.
"""
from dataclasses import dataclass, field

import numpy as np

from .confidence import alive
from .drawing import grey
from .network import KEEP
from .runner import Tracker

SEEN = dict(darkness=0, motion=1, drawn=4, newest=5 + KEEP - 1)     # the channels of a patch that are kept (the frames lie oldest first)
SIDE = {"fine": 1.0, "wide": 3.0}                          # px between the samples of the two patches, at zoom 1


@dataclass
class Picture:
    time: float                     # seconds
    frame: int                      # newest frame in the average
    frames: int                     # frames averaged
    grey: np.ndarray                # (Hc, Wc) 8-bit


@dataclass
class Step:
    time: float
    track: int
    index: int                      # number of the point it asked from
    at: np.ndarray                  # canvas px
    heading: float                  # radians
    zoom: float
    answer: object                  # network.Answer
    way: object                     # (turn in radians, probability, diameter) of the way taken, or None
    saw: np.ndarray = None          # (2, 4, 48, 48) float16: fine and wide patch, channels of SEEN


@dataclass
class Check:
    time: float
    track: int
    points: np.ndarray              # where the line was asked about
    offset: np.ndarray              # how far off the centreline it was there
    on: np.ndarray                  # on-vessel probability now
    bad: np.ndarray


@dataclass
class Replay:
    recording: object
    tracker: Tracker = None
    pictures: list = field(default_factory=list)
    updates: list = field(default_factory=list)
    steps: list = field(default_factory=list)
    checks: list = field(default_factory=list)
    taken_back: list = field(default_factory=list)         # (time, points)
    graph: object = None
    image: object = None
    tracks: list = None                                    # every line that stands at the end, before pruning
    crossings: list = None
    truth: object = None                                   # VesselGraph of a synthetic clip

    def picture_at(self, time):
        return next((p for p in reversed(self.pictures) if p.time <= time), self.pictures[0])

    def steps_of(self, track):
        return [s for s in self.steps if s.track == track]


def record(recording, frames=None, settings=None, device="auto", models=None, patches=4000, progress=None, tracker=None):
    """frames: only the first so many. patches: for how many steps the pictures the network saw are kept"""
    t = tracker or Tracker(recording.height, recording.width, recording.fps, recording.um_per_px, settings, device, models, name=recording.name)
    out, loop = Replay(recording, t, truth=recording.truth), t.loop
    clock = t.clock

    def stepped(track, at, heading, answer, way):
        saw = None
        if len(out.steps) < patches and hasattr(loop.view, "drawn_at"):
            two = loop.view.patches([at[0]], [at[1]], [heading], [answer.zoom])
            saw = np.stack([p[0, list(SEEN.values())].float().cpu().numpy() for p in two]).astype(np.float16)
        out.steps.append(Step(clock.now(), track.id, len(track.points) - 1, np.array(at, float), float(heading), float(answer.zoom), answer, way, saw))

    def checked(track, points, answers, bad):
        out.checks.append(Check(clock.now(), track, points, np.array([q.offset for q in answers]), np.array([q.on for q in answers]), np.array(bad)))

    refresh = loop._refresh

    def refreshed():
        seen = refresh()
        darkness, _, inside = (a.cpu().numpy() for a in loop.memory.maps())
        out.pictures.append(Picture(clock.now(), loop.frame, loop.memory.kept, grey(darkness, inside)))
        return seen

    loop.tracer.on_step, loop.on_check, loop._refresh, t.on_update = stepped, checked, refreshed, out.updates.append
    n = min(len(recording), frames or len(recording))
    for k in range(n):
        t.feed(recording[k])
        if progress is not None:
            progress(k + 1, n)
    out.graph = t.finish()
    out.image, out.taken_back = t.image, list(loop.taken_back)
    tracks, out.crossings = loop.tracer.result() if loop.started else ([], [])      # as Loop.network starts from them
    loop.flow.give(tracks)
    out.tracks = alive(tracks)
    loop.tracer.on_step = loop.on_check = t.on_update = None
    loop._refresh = refresh
    return out

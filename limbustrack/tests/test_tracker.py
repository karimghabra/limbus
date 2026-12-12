"""The whole tracker on a drawn video, with the known network answering in place of the trained ones."""
import copy

import numpy as np
import pytest

import limbustrack as lt
from limbustrack.network import exits
from limbustrack.stabilise import Stabiliser

import phantom


@pytest.fixture(scope="module")
def truth():
    return phantom.known_network()


@pytest.fixture(scope="module")
def video(truth):
    return phantom.video(truth)


@pytest.fixture(scope="module")
def run(truth, video):
    updates = []
    t = phantom.tracker(truth, on_update=updates.append)
    for frame in video[0]:
        t.feed(frame)
    return t, t.finish(), updates


def test_every_frame_is_placed_where_the_eye_was(video):
    frames, shift = video
    s = Stabiliser(phantom.H, phantom.W, phantom.SETTINGS.stabiliser)
    for f in frames[:30]:
        s.push(f)
    placed = np.array([[p["dx"], p["dy"]] for p in s.log])
    assert all(p["placed"] for p in s.log)
    assert np.abs(placed + shift[:30]).max() < 0.6                  # a frame that moved right is put back to the left
    s.push(np.random.default_rng(1).integers(900, 1100, (phantom.H, phantom.W)))
    assert s.log[-1]["why"] == "no match" and s.memory.kept < 31     # a blink is left out


def test_the_network_is_found_with_its_meeting_places(run, truth):
    t, graph, _ = run
    assert graph.check() == []
    s = lt.score(graph, truth, t.image)
    assert s.recall(10) > 0.95 and s.real[0] / s.real[1] > 0.97
    assert s.flow[0] >= 0.99 * s.flow[1] and s.flow[1] > 0.8 * s.flow[2]
    assert s.nodes[0] == 2 and s.types[0] == s.types[2] == 2         # one bifurcation and one merge, no other node typed
    assert s.crossovers == [2, 2, 2]                                  # and the crossings are no nodes


def test_the_same_video_gives_the_same_network(run, truth, video):
    t = phantom.tracker(truth)
    for frame in video[0]:
        t.feed(frame)
    assert t.finish().to_dict() == run[1].to_dict()


def test_updates_come_while_the_video_plays(run, video):
    t, _, updates = run
    seconds = len(video[0]) / 59.0
    during = [u for u in updates if u.time < seconds]
    assert during and all(b.time - a.time >= 0.249 for a, b in zip(updates, updates[1:]))
    assert updates[-1].length_px() > 400 and all(len(f) == len(P) for u in updates for P, f in zip(u.lines, u.fresh))


def test_a_stretch_the_picture_no_longer_shows_is_taken_back(run):
    tracer = copy.deepcopy(run[0].loop.tracer)
    tracer.on_cut = None
    t = max((t for t in tracer.tracks if not t.dead), key=lambda t: len(t.points))
    n, drawn = len(t.points), int(tracer.view.drawn[0].sum())
    tracer.retract(t, n // 2 - 4, n // 2 + 4)
    rest = tracer.tracks[-1]
    assert len(t.points) == n // 2 - 4 and len(rest.points) == n - (n // 2 + 5) and t.end["kind"] == "free"
    assert tracer.view.drawn[0].sum() < drawn


def test_no_network_without_enough_frames(truth, video):
    t = phantom.tracker(truth)
    for frame in video[0][:4]:
        t.feed(frame)
    g = t.finish()
    assert g.check() == [] and not g.edges and g.provenance["frames_averaged"] == 4


def test_a_recording_of_other_places_is_warned_about(truth, video):
    t = phantom.tracker(truth)
    rng = np.random.default_rng(0)
    for k, frame in enumerate(video[0][:30]):
        t.feed(frame if k < 15 else rng.integers(900, 1100, frame.shape))
    with pytest.warns(UserWarning, match="one field of view"):
        g = t.finish()
    assert g.provenance["frames_left_out"]["no match"] == 15


def test_exits_are_the_separate_peaks():
    prob = np.zeros(64)
    prob[[0, 1, 63, 32, 33, 20]] = 0.9, 0.5, 0.5, 0.6, 0.55, 0.1
    found = exits(prob, 0.2)
    assert [round(p, 2) for _, p, _ in found] == [0.9, 0.6]
    assert abs(found[0][0]) < 1e-9 and abs(abs(found[1][0]) - np.pi) < 0.1


def test_recording_a_run_changes_nothing_in_it(truth, video, run):
    from limbustrack.assemble import connect
    from limbustrack.convert import to_graph
    from limbustrack.pruning import lines_to_leave_out, without
    from limbustrack.recording import Recording
    from limbustrack.replay import record

    class InMemory(Recording):
        um_per_px = 3.26
        __getitem__ = lambda self, k: video[0][k]

    replay = record(InMemory("drawn", 59.0, len(video[0]), phantom.H, phantom.W), tracker=phantom.tracker(truth))
    assert replay.graph.to_dict() == run[1].to_dict()
    assert len(replay.pictures) > 3 and replay.steps and all(s.track >= 0 and len(s.at) == 2 for s in replay.steps)
    s = replay.tracker.settings                                    # the notebook builds the network again from what was kept
    tracks, crossings = without(replay.tracks, replay.crossings, lines_to_leave_out(replay.tracks, s.prune))
    again = to_graph(connect(tracks, crossings, s.graph), tracks, replay.tracker.loop.flow, s, replay.graph.fps, replay.graph.canvas, replay.graph.frame_offset)
    assert again.to_dict()["edges"] == run[1].to_dict()["edges"] and again.to_dict()["nodes"] == run[1].to_dict()["nodes"]

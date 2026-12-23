"""What a program relies on that offers this tracker among others: limbustrack.annotator, and the live tracker's calls."""
import subprocess
import sys
import time

import numpy as np
import pytest
import torch

import limbustrack as lt
from limbustrack import annotator, weights
from limbustrack.live import WAITING_FRAMES, LiveTracker, _layout
from limbustrack.memory import Memory
from limbustrack.network import SeedNet, StepNet

import phantom


@pytest.fixture(scope="module")
def untrained(tmp_path_factory):
    """a folder with weights files of the right names that no training has touched"""
    folder = tmp_path_factory.mktemp("models")
    torch.manual_seed(0)
    for name, net in zip(weights.FILES, (StepNet(), SeedNet())):
        torch.save(net.state_dict(), folder / name)
    return folder


def live(untrained, **more):
    return LiveTracker(phantom.H, phantom.W, 59.0, settings=phantom.SETTINGS, device="cpu", models=untrained, check_weights=False, threads=1, **more)


def test_it_says_in_words_why_it_cannot_run(tmp_path, untrained):
    assert len([w for w in annotator.requirements(tmp_path) if "are not in" in w]) == 2
    assert len([w for w in annotator.requirements(untrained) if "checksum differs" in w]) == 2
    about = annotator.describe(tmp_path)
    assert about["name"] == "limbustrack" and about["version"] == lt.__version__
    assert [len(w["sha256"]) for w in about["weights"]] == [64, 64] and not any(w["present"] for w in about["weights"])
    with pytest.raises(lt.WeightsMissing, match="LIMBUS_MODELS"):
        annotator.start(200, 260, 59.0, models=tmp_path)
    with pytest.raises(ValueError, match="sha256"):
        weights.load_models(folder=untrained)


def test_the_program_that_starts_it_loads_no_torch_and_no_window_toolkit():
    code = """import sys
for name in ("torch", "PyQt5", "PySide6", "tkinter", "marimo", "matplotlib"):
    sys.modules[name] = None
from limbustrack import annotator
from limbustrack.live import LiveTracker
import limbustrack.page, limbustrack.runner, limbustrack.convert, limbustrack.assemble, limbustrack.pruning
annotator.describe(); annotator.requirements(); LiveTracker(200, 260)"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_the_layout_known_without_torch_is_what_the_average_is_packed_into():
    s = phantom.SETTINGS.stabiliser
    packed = Memory(90, 70, s).pack(0)
    layout = _layout(90, 70, s)
    assert {k: (str(v.dtype).removeprefix("torch."), tuple(v.shape)) for k, v in packed.items() if isinstance(v, torch.Tensor)} == layout


def test_both_trackers_take_the_same_calls():
    for call in ("start", "feed", "latest", "network", "finish", "close", "to_frame"):
        assert callable(getattr(lt.Tracker, call)) and callable(getattr(LiveTracker, call))


def test_asking_for_the_network_on_the_way_does_not_change_it():
    truth = phantom.known_network()
    frames, _ = phantom.video(truth, 40)
    a, b = phantom.tracker(truth), phantom.tracker(truth)
    for k, frame in enumerate(frames):
        a.feed(frame), b.feed(frame)
        if k % 10 == 9:
            assert b.network().check() == []
    assert b.latest().lines and b.to_frame(b.latest().lines[0]).shape[1] == 2
    assert a.finish().to_dict() == b.finish().to_dict()
    with pytest.raises(RuntimeError, match="has finished"):
        a.feed(frames[0])


def test_live_from_start_to_finish(untrained):
    frames, shift = phantom.video(phantom.known_network(), 30)
    tracker = live(untrained)
    assert tracker.feed(frames[0]) is False and tracker.refused == 1          # not started: refused, not an error
    with tracker.start() as t:
        assert t.ready and t.devices == dict(camera="cpu", tracker="cpu")
        with pytest.raises(ValueError, match="shape"):
            t.feed(frames[0].T)
        for frame in frames:
            started = time.time()
            assert t.feed(frame)
            assert time.time() - started < 0.1                                  # it never waits for the tracker
            time.sleep(0.03)
        now = t.network()
        assert now.check() == [] and now.provenance["run"] == "live"
        graph = t.finish()
        assert graph.check() == [] and graph.provenance["frames"] == 30 and graph.provenance["weights"] == {}
        placed = np.array([[p["dx"], p["dy"]] for p in t.placements])
        assert np.abs(placed + shift).max() < 0.8
        assert t.image.darkness.shape == (phantom.H + 48, phantom.W + 48) and t.report["frames"] == 30
        assert t.feed(frames[0]) is False
    assert not any(p.is_alive() for p in t._processes)


def test_a_burst_of_frames_is_refused_rather_than_waited_for(untrained):
    frame = phantom.video(phantom.known_network(), 1)[0][0]
    with live(untrained) as t:
        taken = sum(t.feed(frame) for _ in range(WAITING_FRAMES + 200))
        assert WAITING_FRAMES <= taken < WAITING_FRAMES + 200 and t.refused == WAITING_FRAMES + 200 - taken


def test_a_process_that_dies_is_reported_and_not_waited_for(untrained):
    frame = phantom.video(phantom.known_network(), 1)[0][0]
    with live(untrained) as t:
        t.feed(frame)
        t._processes[1].terminate()
        with pytest.raises(RuntimeError, match="stopped"):
            t.finish(timeout=30)
        assert t.error and t.feed(frame) is False


@pytest.mark.parametrize("report", ["ready", "placed"])
def test_a_listener_that_fails_is_reported_and_not_waited_for(untrained, report):
    frame = phantom.video(phantom.known_network(), 1)[0][0]

    def listen(item):
        if item[0] == report:
            raise KeyError("the listener's own mistake")

    tracker = live(untrained, listen=listen)
    try:
        with pytest.raises(RuntimeError, match="the listener's own mistake"):
            tracker.start()
            tracker.feed(frame)
            tracker.finish(timeout=60)
        assert tracker.feed(frame) is False
    finally:
        tracker.close()
    assert not any(p.is_alive() for p in tracker._processes)


def test_nothing_fed_nothing_found(untrained):
    with live(untrained) as t:
        with pytest.raises(ValueError, match="no frame"):
            t.finish()

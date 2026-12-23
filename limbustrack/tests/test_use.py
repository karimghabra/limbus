"""Recordings, the bundled clip, the command line, drawing and scoring; and one run with the trained networks where their
weights are there."""
import json
import os

import numpy as np
import pytest
import tifffile

import limbustrack as lt
from limbustrack import weights
from limbustrack.__main__ import main
from limbustrack.recording import save_clip

import phantom


def test_a_recorders_folder(tmp_path):
    for k in range(3):
        tifffile.imwrite(tmp_path / f"frame_{k:06d}.tif", np.full((64, 80), k, np.uint16))
    (tmp_path / "manifest.json").write_text(json.dumps(dict(capture=dict(effective_fps=47.5))))
    r = lt.open_recording(tmp_path)
    assert (r.height, r.width, r.fps, len(r), r.um_per_px) == (64, 80, 47.5, 3, None) and [int(f[0, 0]) for f in r] == [0, 1, 2]
    (tmp_path / "manifest.json").write_text("not json")
    assert lt.open_recording(tmp_path).fps == 59.0
    with pytest.raises(FileNotFoundError):
        lt.open_recording(tmp_path / "nothing")
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no TIFF"):
        lt.open_recording(tmp_path / "empty")


def test_a_clip_keeps_the_frames_the_scale_and_the_truth(tmp_path):
    truth = phantom.known_network()
    frames, _ = phantom.video(truth, 3)
    save_clip(tmp_path / "c.npz", frames, 59.0, 3.26, "c", truth)
    r = lt.open_recording(tmp_path / "c.npz")
    assert r.um_per_px == 3.26 and r.truth.count() == truth.count() and len(r) == 3
    assert np.abs(np.log(r[1] / np.maximum(frames[1], 1))).mean() < 0.02


def test_the_bundled_clip():
    r = lt.open_recording("example")
    assert (r.width, r.height, len(r), r.fps) == (480, 352, 150, 59.0)
    assert r.truth.check() == [] and r.truth.count()["merges"] == 7 and r.truth.count()["bifurcations"] == 2
    assert "synthetic" in r.about["source"] and r[0].shape == (352, 480)


def test_scoring_says_what_is_missing_and_what_is_extra():
    truth = phantom.known_network()
    same = lt.score(truth, truth)
    assert same.recall(10) == 1 and same.real[0] == same.real[1] and same.types == [2, 2, 2]
    less = truth.copy()
    less.edges = [e for e in less.edges if e.id != "left"]
    less.nodes = less.nodes[:1]
    s = lt.score(less, truth)
    assert 0.6 < s.recall(10) < 0.9 and s.nodes == [1, 1, 2]
    both = same + s
    assert both.nodes == [3, 3, 4]
    turned = truth.copy()
    for e in turned.edges:
        e.turn_round()
    assert lt.score(turned, truth).flow[0] == 0


def test_every_way_of_colouring_draws():
    truth = phantom.known_network()
    for by in ("flow", "confidence", "width", "vessel"):
        assert lt.draw(truth, by=by, scale=2).size == (2 * phantom.W, 2 * phantom.H)


def test_command_line_without_weights(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LIMBUS_MODELS", str(tmp_path / "none"))
    with pytest.raises(SystemExit) as e:
        main(["track", "example", "--device", "cpu", "--out", str(tmp_path / "out")])
    assert e.value.code == 2 and "weights.md" in capsys.readouterr().err
    phantom.known_network().save(tmp_path / "g.json")
    assert main(["check", str(tmp_path / "g.json")]) == 0 and "valid" in capsys.readouterr().out
    assert main(["draw", str(tmp_path / "g.json"), str(tmp_path / "g.png")]) == 0 and (tmp_path / "g.png").stat().st_size > 1000
    broken = phantom.known_network()
    broken.open_ends.clear()
    broken.save(tmp_path / "b.json")
    assert main(["check", str(tmp_path / "b.json")]) == 1


@pytest.mark.skipif(bool(weights.missing()) or not os.environ.get("LIMBUSTRACK_SLOW"), reason="needs the weights files and LIMBUSTRACK_SLOW=1 (minutes on a processor)")
def test_the_trained_networks_on_the_bundled_clip():
    r = lt.open_recording("example")
    graph, image = lt.track(r)
    assert graph.check() == []
    s = lt.score(graph, r.truth, image)
    assert s.recall(10) > 0.88 and s.recall(20) > 0.92 and s.real[0] / s.real[1] > 0.92
    assert s.flow[0] / s.flow[1] > 0.93


def test_the_live_command_uses_the_scale_it_is_given(tmp_path, monkeypatch):
    """a clip that stores its own scale: --um-per-px goes before it"""
    from limbustrack import page
    truth = phantom.known_network()
    frames, _ = phantom.video(truth, 3)
    save_clip(tmp_path / "c.npz", frames, 59.0, 3.26, "c", truth)
    scales = []

    class Started(Exception):
        pass

    def tracker(height, width, fps, um_per_px, *more, **named):
        scales.append(um_per_px)
        raise Started
    monkeypatch.setattr(page, "LiveTracker", tracker)
    for asked in (["--um-per-px", "2.0"], []):
        with pytest.raises(Started):
            main(["live", str(tmp_path / "c.npz"), "--port", "0", "--out", str(tmp_path / "out"), *asked])
    assert scales == [2.0, 3.26]


def test_the_newest_frame_of_a_patch_is_the_newest():
    """Memory.planes gives the frames oldest first"""
    import torch
    from limbustrack.network import KEEP, View
    from limbustrack.replay import SEEN
    planes = torch.ones(3 + 2 * KEEP, 96, 96)
    for k in range(KEEP):
        planes[3 + k] = k + 1
    view = View(None)
    view.set_memory(planes, torch.ones(96, 96, dtype=torch.bool))
    view._upload_drawn()
    fine, _ = view.patches([48], [48], [0.0], [1.0])
    middle = fine[0, :, 24, 24]
    assert middle[SEEN["newest"]] == middle[5:5 + KEEP].max()

"""The annotation section of the foundation notebook (notebooks/foundation.py, §18-§30) runs headless on a short burst.

A small synthetic burst is written the way the recorder does: the vessel scene of test_foundation.py, with a texture of
red cells travelling through its vessels, seen through a jittering eye. The whole notebook runs on it, as the session
pipeline runs it (limbusmap/foundation_headless.py: the source edited, then app.run()), with its previews off and its
annotation on, in a process of its own. The test checks that

- every stage ran, with the whole field switched on: the window's network, its vessels and their numbers, and the
  whole field's network and statistics, without writing the pipeline's tables;
- the stages, called one by one with the pipeline's settings, give exactly the network of consol.fit on the window
  (the notebook shows the algorithm, it does not copy it);
- the pipeline's own way of running the notebook leaves the annotation out.

usage: python notebooks/tests/test_annotation.py   (from the repository root, in the notebooks' environment:
notebooks/requirements.txt). It also runs under pytest. About a minute.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
from test_foundation import SATURATION, SIZE, _vessels, fixational_path, write_burst  # noqa: E402

FRAMES = 90
CELL_SPEED = 2.0    # px per frame, along +x, of the red-cell texture inside the vessels


def render_flow(rng, frames=FRAMES):
    """Frames of a scene like test_foundation.make_scene's (uneven light, fine texture, a vessel network) in which the
    vessels carry a texture of red cells and plasma gaps moving at CELL_SPEED px per frame towards +x."""
    size = SIZE + 96
    illumination = cv2.resize(cv2.GaussianBlur(rng.random((size // 16, size // 16)).astype(np.float32), (0, 0), 2),
                              (size, size), interpolation=cv2.INTER_CUBIC)
    illumination = 0.8 + 0.4 * (illumination - illumination.min()) / (np.ptp(illumination) + 1e-6)
    texture = cv2.GaussianBlur(rng.standard_normal((size, size)).astype(np.float32), (0, 0), 1.5)
    texture /= texture.std()
    field = 1200                    # the vessels of a whole camera frame, cut to the scene (as make_scene)
    vessels = _vessels(rng, field, field)[(field - size) // 2:(field + size) // 2, (field - size) // 2:(field + size) // 2]
    tissue = 1800.0 * illumination * (1 + 0.02 * texture)
    width = size + int(np.ceil(CELL_SPEED * frames)) + 8
    cells = cv2.GaussianBlur(rng.standard_normal((size, width)).astype(np.float32), (0, 0), 1.6)
    cells = (cells > 0.15).astype(np.float32) - 0.5              # clusters of cells (+) and plasma gaps (-)
    margin = (size - SIZE) // 2
    positions = fixational_path(rng, frames, step=0.6)
    out = []
    for number, (dy, dx) in enumerate(positions):
        offset = int(round(CELL_SPEED * (frames - number)))      # the texture moves towards +x
        darkness = np.clip(vessels * (1 + 0.6 * cells[:, offset:offset + size]), 0, 0.95)
        view = np.float32([[1, 0, margin - dx], [0, 1, margin - dy]])
        frame = cv2.warpAffine((tissue * (1 - darkness)).astype(np.float32), view, (SIZE, SIZE),
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        frame = frame + rng.standard_normal(frame.shape).astype(np.float32) * np.sqrt(np.maximum(frame, 0) / 8)
        out.append(np.clip(np.rint(frame), 0, SATURATION).astype(np.uint16))
    return out


def drive(burst, work, summary):
    """Run the notebook on burst in folder work (this process) and write what the test checks to summary (json)."""
    sys.path.insert(0, str(ROOT))
    from limbusmap import consol, foundation_headless

    edits = [edit for edit in foundation_headless.EDITS if "SHOW_ANNOTATION" not in edit[0]]
    edits.append(('mo.ui.switch(value=False, label="annotate the whole field")', 'mo.ui.switch(value=True, label="annotate the whole field")'))
    os.environ["LIMBUS_BURST"] = str(burst)
    os.chdir(work)
    notebook = foundation_headless.load(edits=edits)
    _, defs = notebook.app.run()
    out = {"annotated": "window_network" in defs}
    if out["annotated"]:
        window_fit = defs["window_fit"]
        reference = consol.fit(defs["win_od"], defs["win_vz"], defs["win_valid"])
        out["same_as_fit"] = bool(
            len(window_fit["export"]) == len(reference["export"])
            and np.array_equal(window_fit["nodes"], reference["nodes"])
            and all(np.array_equal(a["xy"], b["xy"]) and np.array_equal(a["r"], b["r"])
                    for a, b in zip(window_fit["export"], reference["export"])))
        out["fitted_pieces"] = len(window_fit["export"])
        out["window_vessels"] = len(defs["window_rows"])
        out["field_vessels"] = len(defs["field_statistics"]["rows"])
        out["reportable"] = int(sum(row["speed_reportable"] for row in defs["field_statistics"]["rows"]))
        out["tables_written"] = Path("annotation").exists()
    # the pipeline's own configuration: the annotation is left out
    pipeline_defs = foundation_headless.load().app.run()[1]
    out["pipeline_annotates"] = "window_network" in pipeline_defs or "field_od" in pipeline_defs
    out["pipeline_preprocessed"] = "final_background_fits" in pipeline_defs
    Path(summary).write_text(json.dumps(out), encoding="utf-8")


def test_annotation_runs_headless():
    rng = np.random.default_rng(5)
    with tempfile.TemporaryDirectory() as work:
        burst = Path(work) / "burst_flow"
        write_burst(burst, render_flow(rng))
        summary = Path(work) / "summary.json"
        environment = dict(os.environ, MPLBACKEND="Agg", PYTHONPATH=str(ROOT))
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            environment.setdefault(name, "2")
        done = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--drive", str(burst), work, str(summary)],
                              cwd=work, env=environment, capture_output=True, text=True)
        log = done.stdout + done.stderr
        assert done.returncode == 0, f"the notebook failed:\n{log[-6000:]}"
        out = json.loads(summary.read_text(encoding="utf-8"))

    assert out["annotated"], f"the annotation did not run:\n{log[-4000:]}"
    assert out["same_as_fit"], "the stages one by one do not give consol.fit's network"
    assert out["fitted_pieces"] > 0 and out["window_vessels"] > 0 and out["field_vessels"] > 0, out
    assert out["reportable"] > 0, f"no vessel has a reportable speed although the cells move: {out}"
    assert not out["tables_written"], "the annotation wrote the pipeline's tables"
    for text in ("Footprint:", "spurs removed", "bridges accepted", "Removed by price", "Nodes looked at", "Cut at 10 µm"):
        assert text in log, f"the notebook did not print {text!r}"
    assert out["pipeline_preprocessed"] and not out["pipeline_annotates"], \
        "foundation_headless.load() must run the preprocessing and leave the annotation out"
    print(f"annotation of the synthetic burst: {out}")


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--drive":
        drive(*sys.argv[2:])
        sys.exit(0)
    try:
        test_annotation_runs_headless()
        print("PASS test_annotation_runs_headless")
    except Exception as error:
        print(f"FAIL test_annotation_runs_headless: {error}")
        sys.exit(1)

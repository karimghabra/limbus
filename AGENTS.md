# Project agent memory

This file is the project's committed home for project-intrinsic agent knowledge: build, test, release, architecture, and sharp-edge notes that should travel with the code.

- Pixel scale: the recordings do not store the magnification; a millimetre ruler imaged through the camera gives
  3.26 µm/px (docs/synthetic_conjunctiva_anatomy.md §1.3). Analyses default to pixels unless told the scale.
- Synthetic data with exact ground truth: `synth/` (`synth.simulate`, `synth.write_burst`, `notebooks/synthetic.py`).
  Every anatomical or physiological constant lives in `synth/anatomy.py` with its source in
  docs/synthetic_conjunctiva_anatomy.md; `synth.check` must keep passing (`python -m pytest synth/tests`).
- Whole eye: `synth.eye.Eye(seed)` grows and solves every level of detail as one network (~2-3 min, 0.4 GB); pickle
  it for repeated renders, and use `Eye(seed, fine_region=...)` for a small sector in tests. Views, the browser page
  (`synth.eyeview`), seeded patients at the slit lamp (`synth.gaze`) and mapping (`synth.mapping`) all build on it.
- Session vessel map: `python -m limbusmap SESSION_DIR` (limbusmap/README.md) runs each burst step by step in
  subprocesses under memory caps (`limbusmap/burst.py`) and imports `notebooks/foundation.py` headless with three
  textual edits (`limbusmap/foundation_headless.py`): renaming `SHOW_PREVIEWS`, `SHOW_ANNOTATION` or `workers` there
  breaks it. marimo builds cells from `inspect` source, so edited notebook source only takes effect through the line
  cache (as `foundation_headless.load` does); `marimo export script` turns `mo.stop` into a crash.
  `python -m pytest limbusmap/tests` (the synthetic-session test takes ~10 min once, then reuses `_work/`).
- Recorder Map tab and patient sessions: `maptab.py` runs limbusmap only as a subprocess (lowest priority, suspended
  while the camera captures) and shows only files limbusmap writes; a number the GUI needs goes into limbusmap's
  outputs (e.g. `geometry.json`, `quick/quick.json`). Tests: `tests/test_map_tab.py`; `e2e/app_scenarios.py --only map`.
- Analysis tab and Review vessels (`analysistab.py`): they show only what `--keep-steps` writes (`limbusmap/steps.py`,
  fed by the `rec=` hook in `consol.fit`/`thin.cut`) and `fit/network.json`; a new step goes into `steps.CATALOGUE`
  and its recorder, never recomputed in the GUI. The old segmenters run only with `review/legacy_segmenters` on.
  Fast fixture: `limbusmap/tests/steps_fixture.py`; tests `tests/test_analysis_tab.py`, `--only analysis`.
- `notebooks/foundation.py` §18-§30 explain and run limbusmap's annotation by calling it (`limbusmap/field.py` builds the
  fit's inputs from the notebook); notebooks embedding it pass `defs={"SHOW_ANNOTATION": False}`.
  `python notebooks/tests/test_annotation.py` (~2 min) and `test_foundation.py` cover it.
- Live tracker: `limbustrack/` (README there; `docs/graph-schema.md` is the network format, `docs/specification.md` the
  measured figures with their test sets). Weights are outside git (`docs/weights.md`); `pytest limbustrack/tests` needs
  none, `LIMBUSTRACK_SLOW=1` adds the trained networks. The counted-clock `Tracker` must stay repeatable: listeners
  (`on_update`, `replay.record`) may not change a run. After changing the tracker or `tools/spec_sheet.html`, rebuild
  `docs/spec-sheet.html` with `python -m limbustrack.tools.spec_sheet`.
- Notebooks are marimo files; `marimo check notebooks/<name>.py` catches names defined in two cells.

## Maintaining this file

Keep this file for knowledge useful to almost every future agent session in this project.
Do not repeat what the codebase already shows; point to the authoritative file or command instead.
Prefer rewriting or pruning existing entries over appending new ones.
When updating this file, preserve this bar for all agents and keep entries concise.

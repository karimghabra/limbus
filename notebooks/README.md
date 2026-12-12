# Analysis notebooks

| Notebook | |
|---|---|
| `foundation.py` | **The preprocessing and the annotation**: one burst, from its TIFF frames to the cleaned, stabilized pictures, saved to one file; then the vessel annotation of the session pipeline (`limbusmap`) on them, stage by stage, with a slider for each stage's main settings, down to the vessel network and its numbers per vessel |
| `flow.py` | **Flow without annotation**: why subtracting each pixel's temporal mean makes flow visible, the perfusion map, the centrelines of the perfused vessels, the red-cell velocity along each from kymographs, cross-checked by 2D cross-correlation, and a comparison of the backgrounds that can be removed |
| `archive_vessel_annotation.py` | The vessel annotation that used to follow the preprocessing (sections 17–25), kept unchanged for reference; the annotation now in use is `foundation.py`'s §18–§30 |
| `synthetic.py` | **The synthetic conjunctiva**: an anatomical 3D vessel network, its blood flow, red cells and the camera; a synthetic burst with exact ground truth, compared statistic by statistic with a real one (`synth/`, `docs/synthetic_conjunctiva_anatomy.md`) |
| `vessel_tracker.py` | **How the live vessel tracker works** (`limbustrack/`): one run opened up, from a raw frame over stabilising, one step of the tracer, checks, pruning and flow to the graph and its score against a known truth, each with a control. It runs on the synthetic clip that comes with the package (half a minute on a graphics card, about two minutes on a processor) or on a recording (`LIMBUSTRACK_RECORDING=FOLDER`); it needs the tracker's weights ([limbustrack/docs/weights.md](../limbustrack/docs/weights.md)) |

They are [marimo](https://marimo.io) notebooks: plain Python files that diff like code, run as scripts
or apps, and are edited in the browser. To use them from another computer, live, see [LIVE.md](LIVE.md).

## The foundation: preprocessing

Sections 0–17, one per step, each opening with what the step does, its settings and what it hands on:

| § | | |
|---|---|---|
| 0–9 | setup, loading, frame gating, motion, fixations, alignment, dust and glare, stabilization, mean frames | |
| 10–13 | **the background**: fit and optical density, quiet pixels, the refit on the quiet pixels, the shading from frame to frame | the newer version, see below |
| 14–16 | the smear of the temporal burst, its background, the two vessel pictures combined | |
| 17 | **the result**, saved to `preprocessed/<burst folder>.npz` | 16 arrays |

§17 saves what vessel annotation needs to `preprocessed/<burst folder>.npz` in the working directory: per fixation the still picture (`densities`, filled where there is no data, so mask it with `usable_pixels`), the cleaned smear, the two combined (`combined_sums`, which needs `usable_pixels` as well as its `NaN`) and the usable, background and quiet masks, with the maps between the fixations, and the kept frames, the fixations, their reference frames and every kept frame's shift, from which the alignment can be redone; the notebook's §17 text lists the keys.

## The foundation: annotation

Sections 18–30, after the preprocessing and clearly separated from it, run the vessel annotation that the session
map uses (`python -m limbusmap`, [limbusmap/README.md](../limbusmap/README.md)) on the notebook's own burst, and explain
it: per stage what it does and why, its output pictures, and sliders for its main settings, each starting at the
pipeline's value. Every cell calls the `limbusmap` functions; nothing of the algorithm is copied into the notebook.

| § | | `limbusmap` |
|---|---|---|
| 18 | the fit's inputs: mean optical density, residual video and its variance, the field | `field.from_notebook` (the patch and merge steps' own functions, the whole frame as one tile) |
| 19 | a window of the field, where stages 20–28 run in seconds | `field.window`, `field.busiest_window` |
| 20–25 | evidence, footprint, medial axis and spurs, free-end extension, junction merging and description-length pricing, geometry | the stages of `consol.fit`, one by one |
| 26 | continuity: junction, crossing or T-contact at every node, vessels carried through crossings | `resolve.resolve` |
| 27 | the cut of vessels under 10 µm (equivalent diameter from line contrast) | `thin.cut` |
| 28 | red-cell speed and flow direction per vessel, kymograph and lag search of a chosen vessel | `fitfield.vessels`, `vstats.vessel_rows` |
| 29 | the window's network and a table of its vessels | |
| 30 | the whole field through the pipeline's entry points (off by default) | `consol.fit`, `thin.cut`, `fitfield.vessels`, `vstats.analyse` |

`SHOW_ANNOTATION = False` leaves §18–§30 out. The session pipeline runs the notebook for its preprocessing that way
(`limbusmap/foundation_headless.py`), and `flow.py` and the archive embed it that way
(`app.embed(defs={"SHOW_ANNOTATION": False})`). With the settings of `notebooks/pyproject.toml` a slider marks the cells
that read it stale; run them to see the effect. On the 720 × 1152 crop of burst `2026-09-16_15-50-52` the annotation
adds under a minute to a *Run all* for the window's stages; the whole field, off by default, adds about 4 minutes
when switched on in §30. Its memory is set by the fit's inputs (§18), see [Memory and time](#memory-and-time).

### Where it comes from

The notebook was put together from two recovered analysis notebooks, which are not in this repository:
the notebook of 2026-10-26 with sections 0–25, and the preprocessing notebook of 2026-10-30, a later
copy of its sections 0–13. Sections 0–9 are the same in both, line for line. In sections 10–13 the
later notebook fits the background differently, and those four sections are taken from it, text and
code; sections 14–16 are the 2026-10-26 notebook's:

| § | Cells taken from the 2026-10-30 notebook | What changed |
|---|---|---|
| 10 | the section text, the `fit_background` cell, the per-fixation fit cell and its text | every background that is used is a thin plate (`thin_plate_background`, the surface of least bending through the background pixels, `BACKGROUND_WAVELENGTH = 30` px) instead of a local mean, which breaks into a mosaic where background pixels are sparse; the local mean (`BACKGROUND_SIGMA`) still builds the vessel mask |
| 11 | the section text and cell | the slow movement, each pixel's running mean over `SLOW_WINDOW = 9` frames, is removed before the fluctuation is measured (`fast_changes`), so slowly drifting patches between the vessels are no longer taken for flow |
| 12 | the section text and cell | the refit on the quiet pixels is a thin plate as well, and a quiet pixel that stands out as a vessel (`VESSEL_GUARD = 3` times the noise) is kept out of the background |
| 13 | the section text, the cell and the preview cell | `slow_movement` and `fast_frame`; the preview compares the per-frame background with and without the slow movement |

§15 calls `fit_background` with `wavelength=None`, which keeps the smear's background the 64 px local
mean of the 2026-10-26 notebook; with §10's newer `fit_background` it would otherwise have become a
30 px thin plate.

The computations are the notebooks' own. The texts no longer point to notebooks and files that are not
here, the Google Colab set-up is gone (marimo runs locally), and `frame_density` and `burst_density`
keep only the path the notebook uses (frames already stabilized). As a marimo notebook, a name may be
defined by one cell only, so:

- Loop variables, figures and other names that several cells assign are private to each cell, with a
  leading underscore (`_number`, `_figure`, `_axes`, …).
- §12 refits §10's `background_fits`, `density_fixations`, `density_offsets` and `density_means` in
  place (the two measurements never sit in memory together) and returns them as
  `final_background_fits`, `final_density_fixations`, `final_density_offsets` and
  `final_density_means`; the later cells read those names, so marimo knows what depends on §12.
- §1 loads the burst named by the environment variable `LIMBUS_BURST`, when it is set; otherwise the
  first `burst_*` folder in the working directory or one of its parents.

`marimo export ipynb notebooks/foundation.py -o foundation.ipynb` writes the same cells, in the same
order, as a Jupyter notebook.

## Flow: where blood moves, and how fast

`flow.py` runs `foundation.py` inside it (`app.embed()`, with the preprocessing's figures and previews left out)
and works on one fixation's stabilized density frames. It needs no vessel annotation. From §2 on it removes,
after a 1.5 px blur of every frame (`SPATIAL_BLUR`), each pixel's temporal mean over the whole fixation and then
its rolling mean over `DRIFT_WINDOW` frames; §7 scores that choice against other backgrounds:

| § | |
|---|---|
| 1 | Subtracting the temporal mean, measured: signal, noise and clutter of the moving and static pixels before and after, and the temporal standard-deviation map. It removes the static clutter the moving signal competes with and leaves the signal-to-noise ratio of a pixel where it was; signal-to-noise gains come from pooling pixels and frames |
| 2 | The perfusion map: the temporal variance of the video with its rolling mean removed, levelled for shot noise and thresholded into perfused regions |
| 3 | Centrelines: the skeleton of the perfused regions, cut at junctions into segments |
| 4 | Kymographs along every segment and the red-cell velocity from the slope of their streaks (a multi-lag slope search, the Radon transform without its noise term), with block-of-time uncertainties |
| 5 | A cross-check by ensemble 2D cross-correlation of the frames around each segment |
| 6 | The velocity map, the per-segment table, and what the frame rate and exposure allow |
| 7 | Which background: the rolling mean against the whole-fixation mean, a rolling median, a rolling bright-side percentile, an exponential moving average and a sliding-window SVD clutter filter, each as the normalised (divided) residual, ranked on fine-vessel centreline, fine segments, false detections on static pixels and confirmed velocities (`COMPARE_BACKGROUNDS = False` skips it) |
| 8 | Videos, figures and tables saved to `flow_outputs/<burst folder>/` in the working directory |

Velocities are in px/frame and px/s; set `UM_PER_PX` (5.86 µm divided by the optical magnification) for mm/s.
The previews it shows in the notebook are kept under 2.5 MB each; the full side-by-side video is saved as WebM.

## The archive: vessel annotation

`archive_vessel_annotation.py` holds sections 17–25 of the combined notebook, unchanged, and the notes
that led into them: the orientation field, the hyperspline, tracing, the field as one system with its
junctions, continuations, refinement, coarse to fine, flow, and the vessel graph. A different vessel
annotation algorithm is planned, so they are kept for reference rather than developed.

Its first cells run `foundation.py` inside it (`app.embed()`) and pass on the 10 names that sections
17–25 read from it; nothing else was added. *Run all* in the archive therefore runs the preprocessing first. In
its marimo form, §23's own `blur_valid` (a blur over the pixels with data, unlike §11's) is called
`fine_blur_valid`, and §24's haze after the joint levels is `joint_haze`.

## Running them

```bash
notebooks/live.sh install                     # the environment, in notebooks/.venv (see LIVE.md)
source notebooks/.venv/bin/activate
export LIMBUS_BURST="/mnt/d/Conjunctiva Code/limbus/recordings/burst_2026-09-16_15-50-52"
cd ~/limbus-work                              # the notebooks write previews/, vessel_pictures/, preprocessed/, neural_cache/, flow_outputs/ here
marimo edit /path/to/limbus/notebooks         # the folder: a list of the notebooks, in the browser
marimo export html /path/to/limbus/notebooks/foundation.py -o foundation.html   # run it all, keep the outputs
```

`notebooks/pyproject.toml` sets marimo up for notebooks this heavy: opening one runs nothing, and a
changed cell marks the cells after it stale instead of running them.

`python notebooks/tests/test_foundation.py`, in the same environment, runs `foundation.py`'s preprocessing end to
end on small synthetic bursts in about 15 seconds, as the session pipeline runs it (`limbusmap/foundation_headless.py`).
It checks that a glint in view does not get frames dropped, that
blurred frames still are, that the saved shifts match the motion the burst was made with, and that a burst
whose fixations are all short finishes instead of failing.

`python notebooks/tests/test_annotation.py` runs the whole notebook, annotation included, on a short synthetic burst
whose vessels carry moving red cells, in about two minutes. It checks that every stage runs (the whole field switched
on) without writing the pipeline's tables, that some vessels get a speed, that the stages called one by one give exactly `consol.fit`'s
network, and that the pipeline's way of running the notebook leaves the annotation out.

### Memory and time

Measured on the lab PC with 6 threads, burst `2026-09-16_15-50-52` (140 frames of 1920 × 1200):

- The preprocessing (§0–§17, `SHOW_ANNOTATION = False`) on the whole frame runs in about 2½ minutes.
- On a 720 × 1152 crop of the same burst (all 140 frames), the preprocessing runs in 42 seconds at a peak
  of 2.7 GB and saves a 17 MB result.
- The annotation (§18–§29, on by default) adds under a minute on the crop, most of it the window's geometry (§25,
  10–30 s). Its memory is the fit's inputs (§18), built on the whole frame whatever the window: a `float32` stack
  of the fitted frames, and briefly a second one for their running mean, then the `float16` residual video, which
  stays. On the whole frame that is about 1.3 GB per `float32` stack, so roughly 2.6 GB on top of the
  preprocessing at its peak and 0.65 GB kept (estimated from the array sizes, not measured; on the crop about a
  third of that). The whole field of §30, off by default, adds about 4 minutes on the crop.
- `flow.py` on the crop, preprocessing included and without §7 (`COMPARE_BACKGROUNDS = False`), runs in about
  1¾ minutes at a peak of 4.5 GB (the preprocessing about 30 s of it, without its figures). Its own memory is
  mostly two `float32` copies of the fixation's frames, 0.8 GB on the crop; on the whole frame they take about
  3.4 GB on top of the preprocessing.
- §7, on by default, adds roughly two minutes on the crop and raises the peak to about 5.3 GB (measured when §7
  also scored a subtracted form of each background, since removed). Each candidate background is one more
  full-size copy of the frames, and the sliding SVD briefly holds two (`flat` and `out`, which becomes its
  residual), so about 3.4 GB on top of the two copies above on the whole frame.
- The archive's sections 17–25 need much more: on the crop the archive, preprocessing included, runs
  in 2¼ minutes at a peak of 4.6 GB; on the whole frame it needs roughly 8–11 GB.

`notebooks/live.sh` gives the notebook server at most 12 GB (`LIMBUS_LIVE_MEMORY_MAX`) and 6 CPUs
(`LIMBUS_LIVE_THREADS`), shared by every notebook open on it, so that a large run cannot starve the
other work on the PC.

## The synthetic conjunctiva

`synthetic.py` builds a synthetic burst from anatomy and physiology with the `synth` package and writes it in the
recorder's own format, so `foundation.py` and the flow analysis run on it unchanged, with a `truth/` folder of the
exact answer beside the frames. Its sections: the parameters and their sources (§1), the 3D network (§2), blood flow
with conservation at every junction (§3), the anatomy check against cited ranges (§4), red cells (§5), the camera
and real and synthetic clips side by side (§6), the target statistics of a real and a synthetic burst through one
estimator (§7), the ground truth (§8), a flow analysis of the synthetic burst against the truth (§9), and the
whole anterior eye with its overview, a view at one pose and its 3D network (§10).

```bash
export LIMBUS_BURST="/mnt/d/Conjunctiva Code/limbus/recordings/burst_2026-09-16_15-50-52"   # the real burst to compare with
SYNTH_SEED=1 SYNTH_FRAMES=120 marimo export html /path/to/limbus/notebooks/synthetic.py -o synthetic.html
```

It writes to `synthetic_outputs/` in the working directory. At the default 768 × 512 px and 120 frames it runs in
about 4 minutes on 6 threads at a peak of about 3 GB, and the burst with its truth takes about 500 MB on disk
(`truth/cells.npz`, every red cell the camera draws in every frame, is most of it). The specification is
`docs/synthetic_conjunctiva_anatomy.md` and the validation `docs/synthetic_conjunctiva_validation.md`.


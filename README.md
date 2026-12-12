# Camera Video Recorder

A simple app for recording video from lab cameras. Supports:

- **Basler** cameras (via the pylon driver) — e.g. ace acA1920-40um,
  acA1300-200um
- **The Imaging Source polarization cameras** (via Aravis/USB3 Vision) —
  e.g. DZK 33UX250
- **The Imaging Source** standard mono/color cameras and other UVC
  cameras (via the standard Linux driver) — e.g. DMK 33UX250

## Installing it on a Windows laptop

Download **LIMBUS-Setup-<version>.exe** from the repository's
[Releases](https://github.com/karimghabra/limbus/releases) and run it. It
needs no administrator rights and brings everything the app uses (its own
Python, ffmpeg, the analysis packages), so nothing else needs installing;
for a Basler camera, install Basler's **pylon** too (its USB driver). Then
start **LIMBUS** from the Start menu. **LIMBUS Self-Test** checks the
installation end to end. Installed, recordings go to `Documents\LIMBUS`.
Without an NVIDIA GPU, stabilization runs on the CPU and the live
stabilization is unavailable. How the installer is built and tested:
[installer/README.md](installer/README.md).

## How to start it

From a checkout of this repository, double-click **Camera Recorder** on the
Desktop, or run:

```bash
./run.sh
```

## First time? The tutorial

The first time the app opens it offers a guided tutorial. **? Tutorial**, at
the top right of the window, opens it again at any time. It goes one step at
a time, and the app checks each one: the camera, the brightness, the focus,
the foot pedal, a patient session, a first burst, then the Map, Review and
Analysis tabs. A step can be skipped or repeated, and the tutorial goes on
later from where it was closed.

- **Recordings stay apart from patients'.** While the tutorial is open,
  recordings go to a practice folder beside the recordings folder
  (`practice\recordings`; installed: `Documents\LIMBUS\practice`), and each
  burst's `manifest.json` says `"practice": true`. A patient session that was
  open comes back when the tutorial is closed, and a map still being built
  from practice bursts is cancelled. A recording that is running when it is
  opened or closed is not touched.
- **No camera needed.** A drawn practice picture can stand in for one. It
  reacts to the exposure controls and has a focus slider.
- **No pedal needed.** A button can be held in its place.

The steps are listed in `tutorial/steps.py`; adding one there is all a new
step needs.

## How to use it

1. The live camera image appears automatically when the app opens. If more
   than one camera is plugged in, pick one from the dropdown at the top
   right. Press **⟳** to re-scan after plugging in a camera.
2. The big red **● Record** button works two ways:
   - **Hold it down** to record a short clip — recording runs for exactly
     as long as you hold, and stops the moment you let go.
   - **Tap it once** to start a longer recording that keeps running
     hands-free, then tap again (**■ Stop**) to finish.

   Anything held for less than half a second counts as a tap, so a clip
   is always at least that long. Videos are saved as `.mp4` files in the
   `recordings` folder, named by date and time.

   **Foot pedal (Windows):** a USB foot pedal (PCsensor FootSwitch and
   similar) records for exactly as long as you hold it down, leaving both
   hands free. It works even when another window has the focus. Out of
   the box these pedals type the letter "b". LIMBUS recognizes the pedal
   by its USB ID, not by that letter, so the keyboard's own "b" never
   records and the pedal's "b" never lands in LIMBUS's fields. In other
   programs the pedal still types its letter; if that matters, program it
   to send an unused key such as F13 with the pedal maker's tool. Pressing
   the pedal during a tapped-on recording stops it. While a dialog is open
   the pedal does not start a recording. Known pedals are
   listed in `foot_pedal.py` (`PEDAL_IDS`). Another model can be added in
   the tutorial's foot pedal step (**My pedal is not found**): press the
   pedal, then the keyboard's space bar, so that LIMBUS can tell them
   apart. The same step removes it again.
3. **📷 Snapshot** saves a single still image (`.png`).
   **Stabilize the live view** (under it) holds the picture steady against
   eye motion while you aim and focus: every frame is registered on the
   vessels as it arrives and shown shifted back into place. It locks on
   within about 5 s, re-locks by itself after losing the eye (blinks don't count),
   and **Re-lock** starts afresh, centred on the view now. The status line
   shows how many frames per second are stabilized and the current offset.
   What is recorded is untouched: bursts and videos are always raw. Needs an
   NVIDIA GPU with PyTorch (see *Analysis on another computer*); it keeps
   up with every frame from full frame (32 fps) to a 60-row strip (400 fps)
   on an RTX 3080. See `analysis/stabilize/METHODS.md` §15.
4. **Focus overlay** colours the live image by how sharp each region is,
   in large blocks meant to be read out of the corner of the eye while your
   hands are on the slit lamp: deep blue is blurred, bright yellow sharp.
   The sharpest region gets a white frame, and the bar at the right edge
   fills with the whole frame's sharpness (white line: the best region;
   thin grey line, on the absolute scale: the best the whole frame has been
   lately). Glare and
   areas too dark to judge stay uncoloured. It is on by default; **F**
   switches it off and on from anywhere in the window. *Colours* is either
   **Absolute** (a fixed scale, so a colour always means the same
   sharpness) or **Relative to recent best** (each region against the best
   it has shown in the last half minute or so: yellow means as sharp as it
   has been, which shows whether an adjustment helped). *Grid* sets how many
   regions across, *Opacity* how strongly they cover the image, and **Click
   faster when sharper** (off by default) follows the whole frame's
   sharpness by ear; it falls silent when no frames arrive. The settings are
   remembered between sessions. With the stabilized live view locked, the
   colours move with the image and are left off a frame that did not
   register.
   Sharpness is the contrast of capillary-scale detail (about 5–12 µm at
   3.26 µm/px) with sensor noise taken out, so it doesn't change with
   brightness. It is measured about ten times a second in a separate thread
   that only reads the frames; what is recorded is unaffected.
5. **⦿ Capture burst** saves a fixed number of frames as individual
   lossless TIFFs — see *TIFF bursts* below. This is the mode to use for
   measurement: unlike video, it keeps all 12 bits.
6. Camera settings (right-hand panel):
   - **Frame rate** — frames per second of preview and recording.
   - **Auto brightness** — let the camera pick exposure and gain
     automatically (on by default). Turn it off for manual control. Either
     way, the *Live values* panel shows what the camera is currently
     using, and bursts record it frame by frame.
   - **Pixel format** — `Mono8` (256 grey levels, fastest), `Mono12`
     (4096 levels, the full measurement range) or `Mono12p` (the same 12
     bits packed smaller on the bus; on the acA1920-40um it reads out no
     faster than `Mono12`). Changing this reconnects the camera, which
     takes a few seconds; the camera reloads its factory defaults, but the
     app re-applies your exposure, gain, frame rate and advanced settings
     afterwards.
   - **Resolution** — the region of interest. **Set** applies the typed
     size, **Full** returns to the sensor's specified imaging area. The
     hint underneath shows the highest frame rate possible at that ROI,
     measured from the camera rather than assumed.
   - **Top of ROI** — which sensor row the region starts at, so a short,
     fast band can be placed over the vessel you care about instead of
     sitting in the middle of the sensor. **Centre** re-centres it.
   - **Speed preset** — picks an ROI height for a target frame rate and
     asks the camera for that rate, which also caps how long
     auto-exposure may expose. Frame rate costs vertical field of view:
     see *Measured performance* below.
   - **Exposure** — how long each frame gathers light, in microseconds.
     Longer means brighter, but caps the frame rate: a warning appears
     when the exposure is what's limiting the rate.
   - **Gain** — electronic brightness boost (higher = brighter but noisier).
   - **Advanced** — black level, gamma, and the limits auto-brightness
     works within (target brightness, longest exposure and highest gain it
     may choose). Controls the camera doesn't offer are hidden.
   - **Live values** — exposure, gain, black level, measured and maximum
     frame rate, readout time, sensor temperature and the count of
     incomplete frames, re-read from the camera twice a second. Values
     marked *(auto)* are being chosen by the camera, and you can watch
     them adapt.
7. **Save to** — change or open the folder where recordings are stored.

## TIFF bursts

Set the **Length** — either a number of frames or a number of seconds
(the frame count is then worked out from the rate the camera is actually
achieving) — press **⦿ Capture burst**, and every frame is saved as a
16-bit TIFF in a new `burst_<date>_<time>` folder. Pixel values are true
sensor DN (0–4095 for 12-bit), *not* rescaled to fill the 16-bit range, so
measurements match what the sensor reported.

Each burst folder holds:

- `frame_000000.tif`, … — one lossless image per frame. Each file also
  carries its own metadata in the TIFF description tag.
- `manifest.json` — camera model, serial, firmware and link speed; the
  requested pixel format, ROI and frame rate; the camera's own reported
  state read at the *start* and at the *end* of the burst; how many frames
  were written and dropped and the effective frame rate; and the software
  versions used.
- `frames.csv` — one row per frame: index, host timestamp, the camera's
  own timestamp, and the **exposure and gain that frame was actually taken
  with**. These come from the camera's chunk data, attached to each image
  by the camera itself, so auto-exposure adaptation can be reconstructed
  frame by frame afterwards rather than inferred.

If the disk can't keep up, frames are dropped rather than silently
delaying the burst, and the count is reported both on screen and in
`manifest.json`.

## Patient sessions and the Map tab

To map a patient's vessels from several fixations, start a **Patient
session** on the Camera tab (**New…**, named with a patient code): the
bursts go into a folder of their own inside the recordings folder until you
press **End** (**Continue…** picks an earlier session's folder). With no
session set, captures go to the recordings folder as before.

With **Quick map after each burst** (on by default), every burst of the
session is placed on the map so far as soon as it is saved (`python -m
limbusmap SESSION --quick BURST`, a minute or two). It runs in a process of
its own at the lowest priority and is paused while the camera captures, so
recording is never slowed down. The Camera tab then says in words whether the
burst overlaps the earlier ones, is an island of its own (record a field
between it and the map before the patient leaves), or could not be used and
why, and shows the coverage so far; the Map tab shows the coverage map and
the rough mosaic with the new burst outlined in red.

The **Map** tab works on the current session, or on any folder of bursts
(**Choose session folder…**). Its **Build** panel runs the full map
(`python -m limbusmap SESSION`, about 16 min per 20 s burst; tick *with each
burst's annotated playback* on the first build to get the playbacks), with
its log, progress and **Cancel**; a cancelled build continues where it
stopped next time. A quick map after a burst does not wait for a running
build or Find vessels: it is paused for it and then continues. The output goes
to `SESSION/limbusmap/`, and **map.html**, **Dashboard** and **Output folder** open it outside the app. The viewer
shows the map at full resolution: wheel to zoom, drag to pan, double-click to
fit, with the network and the coverage as layers. Click a vessel (or pick it
in the sortable **Vessels** table, which follows the map and vice versa) to
see its length, diameter and class, red-cell speed, flow direction,
tortuosity, provisional flags and its stretches along it. **Statistics** shows
the numbers of the whole map or of one burst, with the distributions of speed,
diameter, tortuosity and flow direction; **Bursts** lists each burst with why
it was not used, if it was not, and plays its playback in the app or in the
system player.

The map needs the analysis packages: the installed app brings them; in a
checkout, `venv\Scripts\python -m pip install -r requirements-limbusmap.txt`
(the Map tab shows the exact command when they are missing). Details of the
map itself: [`limbusmap/README.md`](limbusmap/README.md).

## Review tab

Every capture can be played back without leaving the app. The **Review**
tab lists what is in the output folder, newest first, and selects each new
burst or recording as soon as it finishes.

- **Scrub and step** through the frames, or play them at any rate;
  **Real time** plays at the rate they were actually captured.
- **This frame** shows the exposure, gain and camera timestamp recorded
  for the frame on screen — the values that frame was taken with, so you
  can see auto-exposure adapting as it plays.
- **Capture** summarises the burst: frames, effective rate, frames
  dropped, pixel format, ROI and where the band sat on the sensor.
- **Stretch contrast** scales each frame between its own darkest and
  brightest pixel, which makes faint detail visible. It changes frame to
  frame, so don't judge brightness by it.

TIFF bursts and H.264 `.mp4` files play here. Lossless FFV1 usually plays
too; 12-bit HEVC may not, since it depends on the codecs OpenCV was built
with — those files open in VLC or ImageJ, and the tab says so rather than
failing silently.

### Stabilizing a burst

The **Stabilization** panel runs the offline stabilization in
`analysis/stabilize` on the selected TIFF burst:

- **Method** — *Translation (validated)* shifts each frame, and has been
  checked against synthetic bursts with known motion (0.06–0.12 px RMS
  error). *Non-rigid (experimental)* also corrects rotation and
  magnification between fixations, which translation leaves as doubled
  vessels toward the corners of wide frames; it is not yet validated the
  same way.
- **Stabilize** runs it in a separate process, so the window stays
  responsive; progress appears underneath, and **Cancel** stops it. On the
  CPU a burst takes from under a minute (short strips) to several minutes
  (long bursts); with an NVIDIA GPU (see *Analysis on another computer*) it
  takes seconds — 5 s for a 140-frame full-frame burst, 17 s for 1105
  frames — and the log's first line says which was used.
- **View** — *Raw* (every frame), *Stabilized* (only the frames the
  result used, each warped by its correction: playback, stepping and the
  slider skip the frames it left out) or *Stabilized mean* (the
  average of the frames used; **magenta** marks regions too few frames
  saw, never black, which would look like a vessel).
- The status line gives the **stability index** (how well vessel masks
  agree across frames after stabilization), the usable fraction and
  rejected frames, and warns when a result was made by older code or
  settings.

Results go to a `stabilization/<method>/<burst>/` folder **beside** the
recordings folder — raw bursts are never written to. See
[`analysis/stabilize/METHODS.md`](analysis/stabilize/METHODS.md) for how
every step works and how it was validated.

### Vessels (limbusmap)

The **Vessels** panel finds the vessel network of the selected TIFF burst
with limbusmap, the same per-burst processing as the session map (see
[Vessel map of a patient](#vessel-map-of-a-patient-limbusmap)): the in-focus
span is stabilised, the vessels are fitted, carried through crossings and
cut below 10 µm by contrast, and each vessel's diameter, red-cell speed and
flow direction are measured.

- **Find vessels** runs it in a separate process through the Map tab's
  queue (one analysis at a time), at the lowest priority and paused while
  the camera captures; **Cancel** stops it, **Re-run** starts again from the
  frames after asking (a burst that had an annotated playback gets a new
  one). It needs the analysis environment of the Map tab
  (`requirements-limbusmap.txt`) and works on the recorder's `burst_`
  folders. Results go to `limbusmap/bursts/<burst>/` beside the burst.
- The **Vessel network** view shows the network on limbusmap's stabilised
  mean, zoomable (wheel, drag, double-click to fit): vessels coloured by
  red-cell speed or by diameter class (line width is the diameter class),
  junctions, T-contacts and crossings, and flow arrows where the speed is
  reportable. Each part switches on and off; **V** toggles the vessels.
- **Steps…** opens the burst in the Analysis tab.

The earlier segmenters (`analysis/segmentation` and its plugins, including
the older `vesselmap`) are still there, off by default: **Use the earlier
segmenters** under the panel (setting `review/legacy_segmenters`) brings
back their overlay on the stabilization views, as before.

## Analysis tab

The **Analysis** tab shows every field limbusmap computes for a burst, one
step after another: the raw and stabilised frames, the gating and fixations
timeline, the mean optical density, the residual-variance (moving red cells)
map, each evidence map (line strength on the mean and on the motion map,
the two combined, the motion gate, bright gaps), the footprint (solid part,
line part, after the gap cut and hole filling), the skeleton, the traced
graph, and the graph after spur pruning, free-end extension, junction
merging and pricing (removed edges shown), the geometry (centrelines and
radii), the continuity at nodes (pairs, junctions, crossings, T-contacts),
the network after the thin cut (dropped pieces shown) and the speed and
direction of each vessel.

- Pick a burst (or a session's map) under **Recording**; page with
  **Previous**/**Next**, the step list, or PgUp/PgDn. Each step has a
  one-line explanation, its key parameters and its numbers.
- The view keeps its zoom and position from step to step, so one place can
  be followed through the processing. Each layer of a step switches on and off;
  **Final network** draws the finished network over any step.
- The steps are kept when limbusmap runs with `--keep-steps` (Find vessels
  always does; the Map tab's full build does when **keep every step for the
  Analysis tab** is ticked; it is off by default). A burst processed without them shows
  **Process with steps**, which runs it again with them.

## Analysis on another computer

Stabilization needs no camera, driver or GUI — only Python 3.10+ and three
packages:

```bash
git clone https://github.com/karimghabra/limbus.git
cd limbus
python -m venv venv
venv/Scripts/pip install -r requirements-analysis.txt      # Windows
# ./venv/bin/pip install -r requirements-analysis.txt     # macOS / Linux
```

**Reference bursts.** Five raw bursts (1.2 GB download, 1.7 GB extracted)
are published as assets of the GitHub release `reference-data-v1`, so
algorithms can be compared on identical input. Fetch and verify them
(SHA-256 of every file) with:

```bash
python tools/fetch_reference_data.py
```

They land in `reference_data/`; [`reference_data/README.md`](reference_data/README.md)
describes what each burst exercises.

**GPU (optional).** With an NVIDIA GPU, install the CUDA build of PyTorch
and stabilization runs its per-frame image work there, 7–19× faster on the
reference bursts, with the same results to the method's own resolution
(METHODS.md §14):

```bash
venv/Scripts/pip install torch --index-url https://download.pytorch.org/whl/cu128
```

It is used automatically when found; `--device cpu` (or the environment
variable `STABILIZE_DEVICE=cpu`) keeps everything on the CPU.

**Command line.** From the `analysis` folder:

```bash
cd analysis
python -m stabilize ../reference_data                                   # every burst, translation
python -m stabilize ../reference_data/burst_2026-09-16_15-50-52 --method nonrigid
```

Results go to `stabilization/<method>/<burst>/` beside the input folder
(or `--out DIR`), with `summary.html` ranking every burst. Re-running skips
results that are already current — same code version and parameters.
`--device auto|cuda|cpu` chooses where the image work runs (default `auto`:
the GPU when there is one).

**Tests.** From the repository root:

```bash
python analysis/tests/test_synthetic.py       # translation vs known motion (CPU and GPU)
python analysis/tests/test_nonrigid_smoke.py  # non-rigid sanity checks (CPU and GPU)
python analysis/tests/test_gpu.py             # GPU backend vs the CPU path
python analysis/tests/test_segmentation.py    # the segmenter contract behind the vessel overlay
python analysis/tests/test_live.py            # live stabilization vs known motion (GPU)
```

## Vessel map of a patient (limbusmap)

`python -m limbusmap SESSION_DIR` turns one session's bursts (several
fixations over an area) into one map of the vasculature: each burst is
stabilised and its vessel network fitted (junctions, crossings, diameter,
red-cell speed and direction), the bursts are registered jointly, and the
networks are merged. It writes a zoomable `map.html`, the map image, per-vessel
tables, a coverage map and a statistics page. Between recordings,
`python -m limbusmap SESSION_DIR --quick --show` places the newest burst on
the map so far in a minute or two. The recorder runs both from its Map tab
(see [Patient sessions and the Map tab](#patient-sessions-and-the-map-tab)). Install with
`pip install -r requirements-limbusmap.txt`; how to record a session for a map
is printed by `python -m limbusmap --protocol`. Details:
[`limbusmap/README.md`](limbusmap/README.md).

## Repository layout

| Path | Contents |
|---|---|
| `camera_recorder.py`, `run.bat`, `run.sh` | the recorder app and its launchers |
| `foot_pedal.py` | the recorder's USB foot pedal: which pedals it knows and how it tells one from the keyboard |
| `tutorial/` | the recorder's guided tutorial: its steps (`steps.py`), the practice folder and stand-in camera, and the foot pedal step |
| `maptab.py` | the recorder's patient sessions and Map tab (runs and shows limbusmap) |
| `analysistab.py` | the recorder's Analysis tab (every step of a burst's processing) and the vessel network drawn on the Review tab |
| `analysis/stabilize/` | offline stabilization package, with `METHODS.md` |
| `analysis/segmentation/` | the earlier vessel overlay's segmenters (`plugins/`), their runner and the overlay format (off by default) |
| `analysis/limbusflow/` | red-cell velocimetry used by vesselmap's flow step |
| `limbusmap/` | one vessel map from a session's bursts (`python -m limbusmap`), with its own README and recording protocol |
| `vesselmap/` | the spline-network vessel map (`python -m vesselmap`), with its own README |
| `synth/` | the synthetic conjunctiva: an anatomical 3D vessel network, its blood flow and red cells, and the camera, with exact ground truth (`synth/README.md`) |
| `docs/` | specifications: `synthetic_conjunctiva_anatomy.md` (every source of the synthetic conjunctiva) and `synthetic_conjunctiva_validation.md` |
| `analysis/tests/` | synthetic ground-truth and smoke tests |
| `notebooks/` | the analysis notebooks, with their own README (`notebooks/README.md`) |
| `benchmarks/` | camera, encoder and disk benchmarks, and GUI tests of the app |
| `tests/` | tests of the recorder that need no camera: the focus overlay's sharpness measure, that recording with it on is bit-exact, the patient session and Map tab, the tutorial, and the Analysis tab and Review vessels (`python -m pytest tests`) |
| `tools/` | building and fetching the reference-data release |
| `installer/`, `assets/` | the Windows installer (`installer/README.md`) and the app icon |
| `e2e/` | end-to-end tests of the installed app (`app_scenarios.py`, also the Self-Test) and of the installer (`run_e2e.py`) |
| `.github/workflows/` | CI: builds, tests and releases the installer |
| `reference_data/` | manifest and description of the reference bursts (data fetched, not committed) |

## Troubleshooting

- **"No camera found"** — check the USB cable and close any other camera
  program (Pylon Viewer, tcam-capture — only one program can use a camera
  at a time), then press ⟳ or Retry.
- Frame rate lower than requested — the exposure time is too long for that
  frame rate. Shorten the exposure or lower the frame rate.
- If the encoder can't keep up, the app reports dropped frames; either way
  the saved video is re-stamped so it always plays at true speed.
- **Quality / codec.** The first three presets are H.264 `.mp4`, playable
  anywhere, but **H.264 here carries only 10 of the camera's 12 bits** —
  libx264 in this build has no 12-bit support and silently downgrades a
  12-bit request. *High quality* preserves full detail but noisy scenes
  make large files (up to ~1 GB/min); *Balanced* and *Compact* cap the
  bitrate for predictable sizes at some cost in fine detail. Two presets
  keep all 12 bits, both `.mkv`:
  - **12-bit HEVC** — visually lossy but true 12-bit, and fast enough to
    keep up with this camera at any rate it can produce.
  - **12-bit lossless (FFV1)** — mathematically identical to the sensor
    data, but the slowest and by far the largest (~2.5 MB per frame).
- Less image noise = smaller files and cleaner video: more light on the
  subject lets auto-brightness use less gain.
- **For measurement, prefer TIFF bursts** over any video format: they are
  lossless, keep all 12 bits, and carry per-frame metadata.
- The DZK 33UX250 is a *polarization* camera: every 2×2 pixel block holds
  four polarizer angles (0°/45°/90°/135°). Recordings store this raw
  mosaic, so polarization analysis can be done later on the saved files.

## Technical notes

### Measured performance (i7-10810U, 6 cores / 12 threads, NVMe SSD)

With the Basler acA1920-40um. Re-measure with the scripts in
`benchmarks/` after any hardware change — `ENCODER_THROUGHPUT_MBS` and the
per-codec `throughput_mbs` values in `camera_recorder.py` come from them,
and drive the default frame rates and "can't keep up" warnings.

| Stage | Sustained rate (1928×1208, 12-bit) |
|---|---|
| Camera, Mono12 (full frame) | **32.0 fps** — the hard limit |
| Camera, Mono12 at 1928×958 ROI | **40.0 fps** |
| Camera, Mono8 (full frame) | 41.3 fps |
| H.264 10-bit encode | 86–113 fps (400–530 MB/s) |
| HEVC 12-bit encode | 45 fps (210 MB/s) |
| FFV1 lossless encode | 22 fps (103 MB/s) |
| TIFF to disk | 407 fps (1895 MB/s) |

The 12-bit frame rate is limited by **sensor readout**, roughly 25 µs per
row, not by the bus, the encoder or the disk: `Mono12p` packing and
raising `DeviceLinkThroughputLimit` both change nothing. Shorter ROIs are
therefore the only way to go faster — the app shows the achievable rate
for the current ROI, measured from the camera, under the Resolution row.

Encoder figures come from realistic noisy vessel imagery; a flat or
blank test pattern encodes far faster (149 fps versus 86) and would
overstate every one of them.

- Python + PyQt5 GUI; frames are piped to `ffmpeg` for H.264 encoding.
  Basler cameras are driven with
  [pypylon](https://github.com/basler/pypylon); The Imaging Source 33U
  cameras are UVC-compliant, so they use the standard Linux V4L2 driver
  (OpenCV capture + `v4l2-ctl` for exposure/gain control) — no extra SDK
  needed.
- The virtual environment lives in `venv/`. To recreate it:

```bash
python3 -m venv --system-site-packages venv && ./venv/bin/pip install -r requirements.txt
```

  On Windows: `python -m venv venv` then
  `venv\Scripts\pip install -r requirements.txt`, and install the Basler
  pylon runtime for the camera's USB driver.

- On startup the app resets the camera to factory defaults, then applies
  full resolution, 8-bit pixel format, 10 ms exposure, 30 fps.

# limbusmap: one map of a patient's vasculature from a recording session

`python -m limbusmap SESSION_DIR` turns the bursts of one session (several fixations over an area, each a
`burst_<date>_<time>` folder written by the recorder) into one map of the conjunctival vessels:

1. **each burst**: the in-focus span (up to 20 s) is chosen; the repository's preprocessing
   (`notebooks/foundation.py`: blurred and glint frames gated out, every fixation held still with cubic resampling)
   runs on overlapping tiles, which are merged into one field; the vessel network is fitted on the whole field
   (consolidated footprint and medial axis), vessels are carried through crossings and every meeting point is typed
   (junction, crossing, T-contact), vessels under 10 µm are cut, and each vessel gets its diameter, red-cell speed
   and flow direction (the corrected correlation estimator) and its statistics;
2. **the session**: every pair of bursts is searched for overlap, and all bursts that overlap are placed at once
   (joint registration on the globe's geometry, not a chain of pairs); bursts that overlap nothing form islands of
   their own and are reported; the networks are merged across the seams into one network;
3. **outputs** (in `OUT/map/`):

| file | what it is |
|---|---|
| `map.html` | the zoomable map (wheel to zoom, drag to pan; the network can be switched off), coverage, statistics, links to the tables |
| `map.png` | the map at full resolution: mosaic of the bursts' stabilised means, network drawn on it (colour = red-cell speed, grey = no reportable speed, line width = diameter class; junctions white dots, T-contacts white rings, crossings yellow rings), legend and 1 mm scale bar |
| `map_mosaic.jpg`, `map_network.jpg` | the mosaic alone and with the network, full resolution |
| `coverage.png` | where tissue was seen (by how many bursts), the gaps inside the mapped area (red hatching), each burst outlined and numbered in recording order |
| `vessels.csv` | one row per vessel of the merged network: length, diameter and diameter class, speed, flow direction, tortuosity, and flags (`speed_provisional`, `diameter_provisional`, `across_seam`, `touches_border`); `columns.json` says what every column means |
| `stretches.csv` | one row per burst's stretch of a vessel, with that stretch's own speed, direction and tortuosity |
| `dashboard.png`, `network.json` | the statistics of the whole map |
| `geometry.json` | every vessel's and stretch's centreline in the pixels of `map_mosaic.jpg`, the meeting points and each burst's box (for viewers that select vessels by clicking, such as the recorder's Map tab) |

The fit of step 1 is shown and explained stage by stage, with pictures and a slider for each stage's settings, in
§18–§30 of `notebooks/foundation.py`, on the notebook's own burst (the whole frame as one tile).

Per burst, `OUT/bursts/<burst>/` keeps the field, the fit (`fit/`), the burst's own statistics (`stats/`) and
`log.txt`; `OUT/session.json` records every step's runtime and memory, the registration and the islands. A run that
is interrupted continues where it stopped (finished steps are not repeated). The large intermediates (raw frames,
tiles, the residual video: several GB per 20 s burst) are deleted once a burst is through, unless `--keep`.
`--video` also writes each burst's annotated playback; give it on the first run (a burst processed without it has
no stabilised frames left to play back, and is skipped with a warning until it is processed again).
`fit/network.json` holds the burst's network for viewers (every vessel's centreline, radius, diameter, speed and
reportability, and the meeting points by kind) in the field's pixels.

`--keep-steps` also keeps every step of the processing in `bursts/<burst>/steps/`, about 8 MB per burst: the raw and
stabilised frames, the gating timeline, the mean optical density and residual-variance maps, the evidence maps, the
footprint parts, and each stage of the graph (skeleton, traced, pruned, extended, merged, priced, geometry,
continuity, thin cut, speed) as vector layers. `steps/steps.json` lists them in order, each with a one-line
explanation, its key parameters and its numbers; `limbusmap/steps.py` writes them, and the recorder's Analysis tab
shows them. Give it on the first run: the preprocessing steps need the stabilised frames, which are deleted once a
burst is through. `--no-map` processes the bursts only (no map, no `session.json`; the recorder's Find vessels uses
it), and `--redo` deletes the named bursts' earlier outputs first (a burst that had a playback gets a new one).

Pixel scale: 3.26 µm per pixel (the ruler measurement in `docs/synthetic_conjunctiva_anatomy.md` §1.3).

## In the lab, between recordings: `--quick`

```
python -m limbusmap SESSION_DIR --quick --show
```

takes the newest burst of the session (or `--quick BURST_NAME`), averages its sharp frames on one reference frame and
places it on the map so far: 22 s for a 5 s strip, 75 s for a 20 s strip, 2.6 min for a 43 s strip on this machine
(most of it reading the frames). It prints which
earlier bursts it overlaps and writes `OUT/quick/map/coverage.png` (the new burst outlined in red) and
`OUT/quick/map/mosaic.jpg`, and `OUT/quick/quick.json` (the result: `status` placed / first / island / unusable, a
`message` in words, the overlapping bursts, why a burst could not be used); `--show` opens the coverage map. A burst that overlaps nothing is reported as an island:
record a field between it and the map before the patient leaves. Bursts with no quick look yet get one on the first
`--quick` run. The full run later reuses the frame scan.

## Vessel annotators: `--annotator`

The network above comes from the non-learning pipeline, which always runs and stays the default. Two learned
annotators can annotate each burst as well, side by side (`limbusmap/annotators.py`; inference only, nothing trains):

| name | tracker | junction heat map | diameter head |
|---|---|---|---|
| `learned-initial` (Initial learned models) | `tracker_m3.pt` | `dense_net.pt` | `query_net.pt` |
| `learned-lifelike` (Learned, retrained on life-like synthetic vessels) | `tracker_m5_lifelike.pt` | `dense_lf.pt` | `query_sup.pt` |

`--annotator learned-lifelike` (or `all`; may be repeated) runs the step `python -m limbusmap.annotate` after the
burst's own statistics. The learned tracker grows the network from the consolidated fit's seeds and walks through
crossings (`limbusmap/learned/tracker.py`); its network gets the same equivalent diameter, speed and statistics as the
non-learning one. Two extras, kept as separate, labelled fields: the diameter head's learned lumen diameter
(`d_learned_um`, given only for vessels fitted under 30 µm, where the fitted width is the blur's; `d_learned_raw_um`
and `d_learned_col_um` in `stats/vessels.csv` give it for every vessel) and the junction heat map's provisional
junctions (`provisional` in `fit/network.json`: junctions of the network it confirms, and peaks it adds). The crossing
heat map is drawn as a step for inspection only. Results go to `bursts/<burst>/annotators/<name>/` with the same files
as the burst's own (`fit.json`, `fit/network.json`, `stats/`), and with `--keep-steps` the steps to
`steps/steps-<name>.json`, sharing the preprocessing steps. The map is always built from the non-learning networks.

They need torch (`pip install -r requirements-learned.txt`) and the six weights files in `models/` of the repository,
or in the folder named by `--models` or `LIMBUS_MODELS`; the weights are not in git (`models/README.md` says where they
come from). Without them limbusmap and the recorder run as before, and an annotator asked for is reported as not run,
with the reason. `--device auto` (default) uses the graphics card when it has 1.5 GB free, else the processor (also
`LIMBUS_DEVICE`). Each learned annotator adds, on a 20 s strip of 2026-11-27, about 2.5 min on the graphics card and
4-5 min on the processor (4 threads), at about 2 GB; the tracker takes 2-3 min of it either way (it asks one question
at a time), and the networks found on the two are the same within a vessel or two.

## Running it

Run from the repository root. Thread budget: `--threads 6` (default); memory stays under about 6 GB (each step
runs in its own process with a memory cap and a time limit; a step that is stopped is reported, and the session
carries on without that burst).

**This WSL machine** (the environment in `.venv`):

```bash
.venv/bin/python -m limbusmap "/mnt/d/Conjunctiva Code/limbus/recordings/patient_01" -o _work/patient_01
.venv/bin/python -m limbusmap "/mnt/d/Conjunctiva Code/limbus/recordings/patient_01" -o _work/patient_01 --quick --show
```

**The lab PC (Windows)**, once:

```bat
cd limbus
python -m venv venv
venv\Scripts\pip install -r requirements-limbusmap.txt
```

then, per session:

```bat
venv\Scripts\python -m limbusmap "%USERPROFILE%\Documents\LIMBUS\recordings\patient_01" --quick --show
venv\Scripts\python -m limbusmap "%USERPROFILE%\Documents\LIMBUS\recordings\patient_01"
```

The recorder writes every burst into its recordings folder; put one patient's bursts in a folder of their own (or
pick them with `--bursts NAME ...`): the recorder's *Patient session* does that, and runs the quick look after each
burst and the full map from its Map tab (README.md, "Patient sessions and the Map tab"). The output goes to `SESSION_DIR\limbusmap` unless `-o` says otherwise. On
Windows the per-step memory cap is enforced by the watchdog only (no address-space limit).

Time on this machine (6 threads), measured on the recordings of 2026-11-27 (1920 x 632 px strips at 59 fps): 6 min
for a 5 s burst, 16 min for a 17-20 s span; the map of three bursts takes 15 s. Peak memory 2 GB per process, about
4 GB in all (two tiles are preprocessed at a time). Full frames have about twice the pixels of a strip: expect about
twice the time.

## Tests

```bash
.venv/bin/python -m pytest limbusmap/tests
```

`test_session_synthetic.py` runs two overlapping bursts of the synthetic eye through the whole chain and checks the
registration and the recovered vessels against the truth; `test_register.py` checks the joint registration on fields
cut from one image with known offsets; `test_steps.py` checks `--keep-steps` on a small synthetic field through the
real fit (seconds); `test_annotators.py` checks the annotators' choice, missing weights and output structure, and runs
the learned step on that field where torch and the weights are present (else it is skipped).

<!-- protocol -->
## Recording a session for a map (one page)

Every rule comes from a measured failure or success on the recordings of 2026-09 to 2026-11 or on the synthetic
eight-fixation exam.

**Set-up (once per patient)**

- [ ] Chin and forehead rest; one fixation target per field. The fields are placed by turning the gaze, so the
      targets set the raster: on a 12.5 mm globe, 1 mm of conjunctiva is about 4.6° of gaze.
- [ ] Camera: the 632-row strip at 59 fps (16 ms, about 20 dB) as on 2026-11-27, or full frame (1 920 x 1 200) at
      about 32 fps (12.8 ms, 20 dB). Speeds are reportable up to about 1.8 mm/s at 59 fps and 1.0 mm/s at 32 fps.
      Keep one mode for the whole session.
- [ ] One folder per patient for the bursts (or note the burst names).

**The raster**

- [ ] Plan a grid of targets with **30-50 % overlap between neighbours**: for the strip (6.3 x 2.1 mm) steps of
      about 3.2-4.4 mm (14-20°) along the long side and 1.0-1.4 mm (5-6.5°) across; for full frames (6.3 x 3.9 mm)
      3.2-4.4 mm by 2.0-2.7 mm. The exam that registered to 6.4 µm used 40 % and 32 %. Overlap along the long side
      is the more valuable (each vessel seen twice).
- [ ] **Order**: serpentine (row by row, reversing direction), starting from a landmark you can find again (for
      example the limbus at 3 or 9 o'clock). The registration is joint, so the order does not change the result,
      but neighbours recorded one after the other keep the gaze steps small.

**Per field**

- [ ] 1. Gaze on the target; the vessels of interest in the central half of the frame, away from the lid margin,
      lashes and glare (lid and lash footage makes the fit slow and memory-hungry).
- [ ] 2. **Refocus for every field** on the fine superficial vessels (single red cells visible in capillaries on
      the live frame), not on the deep trunks. Do not refocus during the burst.
- [ ] 3. **Blink first**, then record **10 s or more in focus** (20 s is used when available; 4 s, about 100 sharp
      frames, is the minimum that worked). A blink during the burst costs its frames only, but the eye often lands
      elsewhere afterwards: if the patient blinks in the first half, record the field again.
- [ ] 4. **Check before moving on**: `python -m limbusmap SESSION --quick --show`. The new burst should overlap at
      least one earlier field (it must not be reported as an island), and the coverage map shows the gaps.

**Before the patient leaves**

- [ ] Run `--quick` on the last field and look at the coverage map: re-record islands and gaps (red hatching) in
      the area you want mapped.
- [ ] Optional: one field recorded twice (blink, re-fixate, same target) gives a repeatability check.

**After the session**: `python -m limbusmap SESSION` (about 16 min per 20 s strip), then open `OUT/map/map.html`.
<!-- /protocol -->

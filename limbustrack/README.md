# limbustrack: the vessel network of the conjunctiva, traced while the video plays

`limbustrack` reads slit-lamp video of the conjunctiva. It holds the picture still although the eye moves, averages the
frames, and follows every vessel step by step on the growing average, so that the network is drawn while the video plays.
The result is a graph: vessels as edges that point along the blood flow, and the places where a vessel splits or two
join as nodes.

- **How it works, step by step, with controls:** `marimo edit notebooks/vessel_tracker.py`
- **What it can do, in pictures and numbers:** [docs/spec-sheet.html](docs/spec-sheet.html) (open it in a browser) and
  [docs/specification.md](docs/specification.md)
- **What a saved network holds:** [docs/graph-schema.md](docs/graph-schema.md)

## Install

```bash
pip install .                  # from the top of the checkout; add [notebook] for the notebook
```

Then put the two weights files in place: [docs/weights.md](docs/weights.md). The processor build of torch is enough for
recordings on the disk. Keeping up with a camera takes an NVIDIA graphics card.

## Use

```bash
limbustrack track example                    # the synthetic clip that comes with the package, scored against its truth
limbustrack track recordings/burst_...       # a recorder's folder of TIFF frames -> network.json, network.png
limbustrack live recordings/burst_...        # the same at its own speed, shown in the browser
limbustrack draw network.json picture.png --colour confidence
limbustrack check network.json               # does the file keep the rules of the schema?
```

`limbustrack live` prints the address of its page. The page is served on this computer only (127.0.0.1) and only to
requests that carry the token in that address, a new one for every run: whoever has the address can watch the frames.

```python
import limbustrack as lt

graph, image = lt.track("recordings/burst_...")       # VesselGraph, MemoryImage (the averaged picture)
graph.save("network.json")
lt.draw(graph, image, by="confidence").save("network.png")

for node in graph.nodes:
    print(node.kind, node.x, node.y, node.confidence)  # bifurcation, merge or undecided
```

Frame by frame, two trackers take the same calls:

| | `Tracker(height, width, fps)` | `LiveTracker(height, width, fps).start()` |
|---|---|---|
| for | recordings on the disk | a camera |
| runs in | your process | two processes of its own |
| `feed(frame)` | works until the next frame would be due | returns at once; `False` when the frame was refused |
| time | counted: one call of the network is 1/70 s | the clock on the wall |
| same network every time | yes, on the same computer | no: it depends on how busy the computer is |

Both have `latest()` (what to draw now, an `Update`), `to_frame(points)` (its positions on the newest frame),
`network()` (the network as it is now, a `VesselGraph`), `finish()` (no more frames; the finished network) and `close()`.

`LiveTracker` takes frames of any camera as (height, width) arrays of counts. No camera driver comes with it. The
program that feeds it never loads torch: the two processes do.

### As one of several annotators

`limbustrack.annotator` is the whole interface for a program that offers a choice of annotators and knows nothing else
about this one:

```python
from limbustrack import annotator

annotator.NAME, annotator.LABEL, annotator.VERSION
annotator.requirements()                    # [] when it can run here, else the reasons in words
annotator.describe()                        # the same names, and the weights with their sha256, as plain data
run = annotator.start(height, width, fps)   # a started LiveTracker; live=False: a Tracker
graph, image = annotator.annotate(folder)   # a recording that is on the disk
```

It uses no window toolkit. Start it from a process that is not daemonic, because it starts two of its own, and behind
`if __name__ == "__main__":` as Python's `multiprocessing` asks for. `start(..., wait=False)` returns before the networks
are loaded (some seconds); until `run.ready`, frames are refused and counted. If a process fails, or a function given as
`listen` raises, `feed` goes on returning `False`, `run.error` says why, and `network()` and `finish()` raise.

## The parts

| file | what it does |
|---|---|
| `stabilise.py`, `memory.py` | place each frame; the running average, the flicker map and the newest frames |
| `network.py` | the two trained networks, and cutting the patches they look at |
| `tracing.py` | one head following one vessel: steps, stops, crossings, branches |
| `loop.py` | many heads at once on a changing picture: seeds, checks, taking back |
| `confidence.py`, `pruning.py` | how sure each stretch is; which lines to leave out |
| `flow.py` | direction of the blood from many readings |
| `assemble.py`, `convert.py`, `graph.py` | lines -> network -> `VesselGraph` |
| `runner.py`, `live.py`, `page.py` | the two trackers; the browser page |
| `drawing.py`, `scoring.py`, `recording.py`, `weights.py`, `settings.py` | pictures, scores, files, weights, every setting |

`assemble.py` uses `limbusmap`'s code for meeting places, which is why `pip install .` installs both.

### Two steps after the tracing

- **Pruning** decides which lines are not worth keeping. `Settings().change(prune=dict(on=False))` keeps them all.
- **Refining** would move the whole finished network at once to fit the picture better. `lt.refine(graph, image)` is the
  place for it, and **there is no such step yet**: the call says so (`RefinerNotAvailable`) until one is added with
  `register_refiner`.

## Test

```bash
pip install .[test] && pytest limbustrack/tests          # under a minute, on a processor, without the weights
LIMBUSTRACK_SLOW=1 pytest limbustrack/tests              # also the trained networks on the bundled clip
```

The tests draw a small eye with a known network and let that network answer in place of the trained ones. The bundled
clip (`data/synthetic_clip.npz`) is synthetic too. No patient picture is shown anywhere in this package; the spec
sheet's timing trace comes from a recording of an eye, and holds times and lengths only.

After a change to the tracker or to `tools/spec_sheet.html`, build the spec sheet again (it needs the weights):
`python -m limbustrack.tools.spec_sheet`. Its accuracy and speed figures are typed in, the same as in `docs/specification.md`.

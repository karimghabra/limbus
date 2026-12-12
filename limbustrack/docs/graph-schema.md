# The vessel graph: one form for the tracker and every later step

`limbustrack.graph.VesselGraph` in memory, one JSON file on disk (`VesselGraph.save`, `VesselGraph.load`). Version 1.

The network is an **acyclic directed graph in the image plane**. An edge is a stretch of vessel; where the red cells'
direction is known the edge points along the blood flow. The picture is a projection: two vessels that pass over one
another meet in the image and nowhere else, so **not every place where lines meet is a node**.

| place in the picture | stored as | rule |
|---|---|---|
| **bifurcation** | node | one edge flows in, two flow out |
| **merge** | node | two edges flow in, one flows out |
| **crossover** | a record on two edges | both edges run on through it; it cuts neither, and is never a node |
| **open end** | open end | the line stops here: it faded, or it left the view |
| a meeting place that cannot be told | node of kind `undecided` | its probabilities are stored; no type is invented |

## File

```json
{
  "format": "limbustrack.graph", "version": 1,
  "um_per_px": 3.26, "fps": 59.0,
  "canvas": {"width": 2240, "height": 952}, "frame_offset": [160, 160],
  "edges": [
    {"id": "e0", "a": "n0", "b": "o3",
     "path": [[812.4, 310.2], [813.3, 310.9]], "radius_px": [3.1, 3.1],
     "diameter_um": 20.2, "length_um": 412.0,
     "direction": "a_to_b", "p_a_to_b": 0.97, "flow_readings": 118,
     "speed_um_s": 410.0, "confidence": 0.94, "vessel": 7}
  ],
  "nodes": [
    {"id": "n0", "kind": "bifurcation", "x": 812.4, "y": 310.2, "confidence": 0.71,
     "arms": [{"edge": "e4", "end": "b", "flow": "in",  "p_in": 0.98},
              {"edge": "e0", "end": "a", "flow": "out", "p_in": 0.03},
              {"edge": "e9", "end": "a", "flow": "out", "p_in": 0.12}],
     "p": {"bifurcation": 0.71, "merge": 0.01, "not_a_junction": 0.28}, "why": ""}
  ],
  "crossovers": [
    {"id": "x0", "x": 902.0, "y": 400.5, "edge_1": "e0", "s_1": 44.0, "edge_2": "e7", "s_2": 12.5,
     "angle_deg": 71.0, "confidence": null, "over": null, "how": "walked through"}
  ],
  "open_ends": [{"id": "o3", "x": 940.1, "y": 455.0, "edge": "e0", "end": "b", "why": "faded"}],
  "provenance": {"tracker": "limbustrack", "version": "0.1.0", "weights": {"limbustrack_step_v1.pt": "8b1608c7..."},
                 "run": "offline", "pruning": true, "source": "burst_...", "frames": 885, "frames_averaged": 427}
}
```

**Coordinates** are canvas pixels, x to the right, y down, pixel centres at whole numbers. The canvas is the stabilised
picture: the first kept frame lies on it at `frame_offset`. `um_per_px` converts lengths; `null` when it is not known,
and then every field in um is `null` too.

**Edge.** `path` runs from end `a` to end `b`, about one point per pixel, and includes both end positions.
`radius_px` has one value per point. `direction` is `"a_to_b"` or `"undecided"`: **an edge with a known direction is
always stored with its path along the flow**, so there is no `"b_to_a"`. `p_a_to_b` is the probability that the blood
runs from `a` to `b` (0.5: nothing known). For an undecided edge the order of `a` and `b` carries no meaning, and
`p_a_to_b` may be on either side of 0.5. `confidence` is the probability that the line is right (on a vessel, along it,
not a second trace of one). `vessel`: edges with the same number are one vessel running on through junctions; a label,
not structure.

**Node.** `arms` lists every edge end that meets there, with the flow relative to the node. `p` holds the probabilities
of the two types and of `not_a_junction` (the two vessels only cross or touch, or the call is false); they sum to 1.
Where more than three arms meet, neither type fits: both are 0 and `"other"` holds the rest. A step that can tell more
may add `"crossover"`: the part of `not_a_junction` that is a crossover. `confidence` is `p[kind]`, and for an undecided
node the largest of `p`. `why` says why an undecided node is undecided.

**Crossover.** `s_1` and `s_2` are arc lengths in pixels along the two edges from their end `a`. The same edge may be
named twice (a vessel that crosses itself). `confidence` is `null` when the step that wrote the record has no measured
one. `over` is the id of the edge on top, `null` when not known.

**Open end.** `why`: `faded` (the vessel could not be followed further), `left the view`, `not followed` (the start of a
line that nothing was joined to), `cut` (what it was attached to was taken away).

## Rules every writer keeps (`VesselGraph.check()` tests them)

1. Every edge end is at exactly one node or one open end, and that node or open end names the edge back.
2. A `bifurcation` has three arms, one `in` and two `out`; a `merge` has three arms, two `in` and one `out`. Every arm's
   direction is decided. Anything else that meets is `undecided`.
3. The decided edges contain no directed cycle. When readings would close one, the least certain edge of the cycle goes
   back to `undecided`; its probability is kept.
4. A crossover names edges, never nodes, and does not cut them.
5. `p` sums to 1 at every node, and `kind` is only a type when that type's probability is at least 0.5.

## Refining a graph

`limbustrack.refine(graph, image)` is the one place for a step that moves a whole network to fit the picture better.
**No such step is in the package yet: calling it without one raises `RefinerNotAvailable`.** The contract:

- `graph`: a `VesselGraph`. `image`: a `limbustrack.MemoryImage` on the same canvas: `darkness` (optical density of the
  averaged picture), `motion` (how much each pixel flickers, where red cells pass), `seen` (bool), `um_per_px`.
- It returns a new `VesselGraph` that passes `check()`. It may move paths and radii, change `p`, kinds and directions,
  split and join edges, and turn a node into a crossover or back.
- It keeps the ids of what it keeps, so that two versions can be compared, and adds its name to `provenance`.
- A refiner registers itself with `limbustrack.register_refiner(name, function)`.

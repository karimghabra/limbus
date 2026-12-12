"""Every setting of the tracker, with its unit and what it does. The defaults are the ones the measured accuracy
belongs to (docs/specification.md); with others those numbers no longer apply.

Lengths are image pixels unless a name ends in `_um`. Probabilities are between 0 and 1.
"""
from dataclasses import dataclass, field, replace

UM_PER_PX = 3.26          # a millimetre ruler imaged through the camera; a recording does not store its scale
FPS = 59.0
NET_UM_PER_PX = 3.26      # the scale the networks were trained at: their diameters are in um at this scale
REACH = 8.0               # px: radius of the circle on which the step network marks where a vessel leaves


@dataclass(frozen=True)
class StabiliserSettings:
    margin: tuple = (160, 160)      # canvas added above/below and left/right of the first frame
    keep_last: int = 6              # newest frames kept one by one, for reading the flow
    band: tuple = (1.5, 6.0)        # two frames are matched on the detail between these two blur widths
    fine: tuple = (0.8, 2.0)        # the same, for measuring how sharp a frame is
    tiles: tuple = (2, 6)           # the frame is matched again in this many parts, which gives its rotation
    tile_max: float = 4.0           # a part that disagrees with the whole frame by more is ignored
    tile_match: float = 0.25        # a part is used when it matches at least this well
    match_min: float = 0.30         # a frame is placed when its correlation with the picture so far reaches this
    sharp_min: float = 0.80         # a placed frame is kept when it is at least this sharp, against the best so far
    move_max: float = 8.0           # ... and the eye moved less than this since the frame before
    move_soft: float = 1.5          # beyond this movement a kept frame counts for less in the average
    move_flow: float = 4.0          # beyond this movement a frame helps the average but not the flow
    enough: int = 40                # a pixel seen in this many frames (or in half of them) is part of the picture
    min_count: int = 3              # ... and never with fewer than this
    forget: float = 30.0            # frames over which the slowly moving average forgets
    highpass: float = 12.0          # blur width taken out of each frame's difference from that average
    close: int = 31                 # background: widest dark structure bridged, in quarter-size pixels
    background_cut: float = 2.0     # background: pixels darker than this many standard deviations are vessel
    background_blur: float = 6.0    # background: smoothing, in quarter-size pixels


@dataclass(frozen=True)
class TracerSettings:
    # one step along a vessel
    go: float = 0.5                 # the way ahead is sure from this probability on
    low: float = 0.2                # below this there is no way ahead
    unsure_steps: int = 2           # unsure steps that may be bridged before the head stops
    cone: float = 60.0              # degrees: the way ahead lies within this angle of the heading
    back: float = 125.0             # degrees: exits beyond this angle are the way back
    step_k: float = 0.5             # step length as a share of the vessel's radius ...
    step_min: float = 1.5           # ... but at least this
    step_max: float = 3.0           # ... and at most this
    recentre: float = 0.5           # share of the predicted offset from the centreline corrected per step
    on_vessel: float = 0.5          # the head is on a vessel from this probability on
    max_steps: int = 4000
    # the patch is zoomed out for wide vessels
    zoom_ref_um: float = 60.0       # a wider vessel is shown this wide
    zoom_min: float = 0.4
    # starting
    seed_heat: float = 0.5          # a place is tried when the seed network's map reaches this
    seed_go: float = 0.5            # ... and the tracer sees a way on or back this sure
    seed_every: int = 10            # at most one seed per square of this size
    seed_apart: float = 35.0        # a new seed waits while another head is closer than this
    seed_jobs: int = 128            # seeds traced at the same time
    heads: int = 256                # heads at work at the same time
    defer_max: int = 16             # waiting seeds looked through per round
    start_kept: int = 8             # tracing starts when this many frames are averaged
    min_length: float = 20.0        # a vessel shorter than this, attached to nothing, is dropped
    # branches
    branch_go: float = 0.5          # a side exit is tried from this probability on ...
    branch_seen: int = 2            # ... when it was seen from this many steps
    branch_apart: float = 30.0      # degrees between a side exit and the way ahead
    branch_lag: int = 9             # steps the head must be past the place
    branch_min: float = 12.0        # a branch must reach this far beyond the vessel it leaves
    # meeting a vessel that is already drawn
    along: float = 25.0             # degrees: arriving flatter than this is running along it
    core: float = 1.5               # its centreline is reached within this, or within core_k of its radius
    core_k: float = 0.35
    ribbon: float = 2.5             # inside it and parallel to it: within this, or within ribbon_k of its radius
    ribbon_k: float = 0.7
    cross_go: float = 0.4           # walking through it: the way ahead must stay this sure ...
    cross_cone: float = 45.0        # ... within this angle of the way in ...
    cross_margin: float = 2.0       # ... until this far outside it
    join_arc: float = 30.0          # two heads on one vessel are joined when their ends are this close along it
    traced_dup: float = 0.6         # 'this vessel is already drawn here and ahead' is believed from here on ...
    dup_steps: int = 2              # ... for this many steps
    traced_exit: float = 0.6        # an exit this surely drawn already is no branch
    retries: int = 30               # times a loose end may be tried again


@dataclass(frozen=True)
class LoopSettings:
    refresh_s: float = 0.3          # the tracer takes a new average at most this often
    snapshot_s: float = 0.25        # an update is reported at most this often
    tile: int = 64                  # the canvas is seeded in squares of this size ...
    again: float = 2.0              # ... and checked or seeded again when this many times as many frames are averaged
    cap: int = 400                  # ... up to this many frames
    seed_period_s: float = 0.9      # seeding at most this often
    check_every: int = 3            # a drawn line is checked at every this many points
    check_rows: int = 48            # checks that may ride along in one call of the network
    batch_rows: int = 256           # places asked about in one call
    check_gone: float = 0.25        # a checked point below this on-vessel probability is bad; two in a row are taken back
    check_move: float = 2.0         # one check moves the line by at most this
    prune_every_s: float = 3.0
    fresh_s: float = 2.0            # how long a line counts as new in an update
    batches_per_s: float = 70.0     # offline: calls of the network per second of video (about what an RTX 3080 does live)


@dataclass(frozen=True)
class PruneSettings:
    on: bool = True                 # leave out lines that are not worth keeping (pruning.py); False: every line stays
    per_line: float = 5.0           # a line must outweigh this many pixels of right length ...
    per_junction: float = 5.0       # ... and this many more for every vessel it is attached to
    spare_um: float = 80.0          # a line read this wide comes back where its vessel would be left bare; 0: never
    spare_share: float = 0.5        # ... when at least this share of its length has nothing that stays beside it
    spare_min_px: float = 8.0       # ... and it is at least this long


@dataclass(frozen=True)
class GraphSettings:
    contact_reach: float = 2.0      # a loose end this close to another vessel's wall is attached to it
    pair_angle: float = 35.0        # degrees: two ends on opposite sides of a vessel and this much in line are one vessel crossing it
    pair_gap: float = 4.0           # ... when they arrive this close to each other
    pair_lateral: float = 0.2       # ... and offset sideways by no more than this share of the gap
    run_on_turn: float = 50.0       # degrees: at a meeting place two arms turning less than this may be one vessel running on
    min_own: float = 12.0           # length a line must have outside the vessels it hangs on
    min_dangle: float = 10.0        # loose tips shorter than this are dropped
    junction_vote: float = 0.5      # the junction output moves an attachment when it is this sure
    junction_min: float = 0.7       # an attachment is a meeting place only when that output reaches this near it
    flow_sure: float = 0.8          # an edge gets a direction when the calibrated probability reaches this
    node_sure: float = 0.5          # a node gets a type when its probability reaches this


@dataclass(frozen=True)
class Settings:
    stabiliser: StabiliserSettings = field(default_factory=StabiliserSettings)
    tracer: TracerSettings = field(default_factory=TracerSettings)
    loop: LoopSettings = field(default_factory=LoopSettings)
    prune: PruneSettings = field(default_factory=PruneSettings)
    graph: GraphSettings = field(default_factory=GraphSettings)
    um_per_px: float = UM_PER_PX

    def change(self, **parts):
        """a copy with some settings changed: settings.change(tracer=dict(heads=64), um_per_px=2.1)"""
        return replace(self, **{k: replace(getattr(self, k), **v) if isinstance(v, dict) else v for k, v in parts.items()})

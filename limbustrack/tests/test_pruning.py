"""The pruning stage: what it takes away, what it puts back, and that it can be switched off."""
import numpy as np

from limbustrack.pruning import lines_to_leave_out, unworthy, wide_left_bare, without
from limbustrack.settings import PruneSettings
from limbustrack.tracing import Track


def line(id, p, q, width_um=20.0, start=None, end=None):
    n = int(np.hypot(*np.subtract(q, p)) / 2) + 1
    P = np.linspace(p, q, n)
    h = float(np.arctan2(q[1] - p[1], q[0] - p[0]))
    t = Track(id, P[0], h, start or dict(kind="open"))
    t.points, t.heading = list(P), [h] * n
    t.diameter, t.radius = [width_um] * n, [max(width_um / 6.52, 0.75)] * n
    t.end = end or dict(kind="free")
    t.even()
    return t


def test_a_line_stays_when_its_right_length_outweighs_the_wrong():
    tracks = [line(0, (0, 0), (100, 0)), line(1, (50, 0), (50, 20), start=dict(kind="branch", track=0, index=25)), line(2, (0, 60), (40, 60))]
    assert unworthy(tracks, {0: 0.9, 1: 0.7, 2: 0.55}) == {1, 2}      # 0.4 * 20 < 5 + 5;  0.1 * 40 < 5
    assert unworthy(tracks, {0: 0.9, 1: 0.8, 2: 0.7}) == set()
    assert unworthy(tracks, {0: 0.1, 1: 0.9, 2: 0.9}) == set()        # something worth keeping hangs on line 0
    assert unworthy(tracks, {0: 0.1, 1: 0.1, 2: 0.9}) == {0, 1}       # once that has gone, line 0 goes too
    assert unworthy(tracks, {0: 0.1, 1: 0.1, 2: 0.9}, keep={1}) == set()


def test_no_wide_vessel_is_left_bare():
    tracks = [line(0, (0, 0), (60, 0), 100.0), line(1, (10, 4), (40, 4), 100.0),      # two traces of one wide vessel
              line(2, (100, 0), (160, 0), 100.0), line(3, (110, 5), (150, 5), 100.0),  # the same, with one that stays
              line(4, (0, 80), (60, 80), 60.0), line(5, (0, 120), (6, 120), 100.0)]    # not wide; too short
    gone = {0, 1, 3, 4, 5}
    assert wide_left_bare(tracks, gone) == {0}
    assert wide_left_bare(tracks, gone, PruneSettings(spare_um=0)) == set()
    assert wide_left_bare(tracks, gone, PruneSettings(spare_um=50)) == {0, 4}


def test_what_hung_on_a_pruned_line_has_a_loose_end():
    a, b = line(0, (0, 0), (100, 0)), line(1, (50, 0), (50, 40), start=dict(kind="branch", track=0, index=25))
    kept, crossings = without([a, b], [dict(a=0, ia=3, b=1, ib=4)], {0})
    assert [t.id for t in kept] == [1] and kept[0].start == dict(kind="open", why="cut") and crossings == []
    assert b.start["kind"] == "branch"                                # (the tracker's own line is not touched)


def test_the_stage_can_be_switched_off():
    tracks = [line(0, (0, 0), (8, 0))]
    assert lines_to_leave_out(tracks) == {0}
    assert lines_to_leave_out(tracks, keep={0}) == set()
    assert lines_to_leave_out(tracks, PruneSettings(on=False)) == set()

"""Following vessels, many at once.

A **head** sits on a vessel with a heading. It asks the network what is around it, takes a short step along the way
ahead, corrects itself towards the centreline, draws the step, and asks again. It stops where the vessel can no longer
be followed, at the edge of the picture, or at a vessel that is already drawn. Every head is a generator: it yields the
place it wants to ask about and is sent the answer, so that one call of the network serves all heads.

What a head does at a vessel that is already drawn:
  - it runs along it: it has met another head's line. At that line's loose end the two become one vessel; elsewhere the
    head ends there, attached to it;
  - it meets it at an angle: it is walked on through it. If the network still shows a way ahead on the other side, the
    two vessels cross, and the head goes on; if not, it ends there, attached to it.

A `Track` is what one head has drawn. How it begins and ends is a dict with `kind`:
  start  open (nothing there), twin (the other head of the same seed), branch (left `track` at `index`), joined
  end    free (could not be followed further), edge (of the picture), junction (attached to `track` at `index`),
         join (it ran into the end `which` of `track`), joined (a track ran into this end), maxlen
"""
import heapq
import math

import cv2
import numpy as np

from .settings import NET_UM_PER_PX, REACH, TracerSettings


def median(values):
    """the median of a short list, without numpy's overhead"""
    v = sorted(values)
    n = len(v)
    return float(v[n // 2]) if n % 2 else 0.5 * (float(v[n // 2 - 1]) + float(v[n // 2]))


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def unit(angle):
    return np.array([np.cos(angle), np.sin(angle)])


def cross2(a, b):
    return a[0] * b[1] - a[1] * b[0]


class Stopped(Exception):
    """thrown into a head that has to stop now"""


class Grid:
    """the points of all tracks in squares, for 'what is drawn near here'"""

    def __init__(self, cell=14.0):
        self.cell, self.squares = cell, {}

    def add(self, p, track, index):
        x, y = float(p[0]), float(p[1])
        self.squares.setdefault((int(x // self.cell), int(y // self.cell)), []).append((x, y, track, index))

    def add_track(self, track, first=0):
        """the points of a track from index `first` on, with the middles of its steps"""
        P = track.points
        for i in range(max(first, 0), len(P)):
            if i > 0:
                self.add(0.5 * (P[i] + P[i - 1]), track.id, i)
            self.add(P[i], track.id, i)

    def near(self, p, reach):
        """[(distance, track id, index)] of what lies within reach"""
        px, py, c = float(p[0]), float(p[1]), self.cell
        cx, cy, k = int(px // c), int(py // c), int(math.ceil(reach / c))
        out = []
        for ix in range(cx - k, cx + k + 1):
            for iy in range(cy - k, cy + k + 1):
                for x, y, track, i in self.squares.get((ix, iy), ()):
                    d2 = (x - px) ** 2 + (y - py) ** 2
                    if d2 <= reach * reach:
                        out.append((math.sqrt(d2), track, i))
        return out

    def drop(self, track, points, first):
        """the points of a track from index `first` on go; `points`: its points before any change, from index 0"""
        c, squares = self.cell, set()
        for i in range(max(first - 1, 0), len(points)):
            for q in ((points[i],) if i == 0 else (points[i], 0.5 * (points[i] + points[i - 1]))):
                squares.add((int(q[0] // c), int(q[1] // c)))
        for s in squares:
            if s in self.squares:
                self.squares[s] = [e for e in self.squares[s] if not (e[2] == track and e[3] >= first)]


# the readings kept for every point of a track, and what stands in for one that was never read
READINGS = dict(radius=1.0, diameter=6.5, ahead=0.0, junction=0.0, junction_at=None, along=0.0, speed=0.0, crossing=0.0,
                on=0.0, rechecked=-1.0, checks=0)
NOT_CARRIED = ("junction", "junction_at", "crossing", "rechecked", "checks")   # a new point does not take these over from the one before


class Track:
    """What one head has drawn. One entry per point in `points` (canvas px), `heading` (radians) and:
    radius (px), diameter (um at the network's scale), ahead (how sure the way ahead was), on (on-vessel probability when
    traced), rechecked and checks (the last check's on-vessel probability, -1: never; and how many checks), junction and
    junction_at (a meeting place near here, and where), crossing, along (red cells run with the heading: log-odds) and
    speed (px per frame), sides (side exits seen from here)."""

    def __init__(self, id, at, heading, start):
        self.id = id
        self.points, self.heading, self.sides = [np.asarray(at, float)], [heading], []
        for name in READINGS:
            setattr(self, name, [])
        self.start, self.end = start, None
        self.ignore = {}               # track id -> (first, last) index that does not count as 'already drawn' for this one
        self.crossed = []              # indices where it went through another track
        self.dead = False              # taken away
        self.active = False            # a head is drawing it now
        self.stop = False              # ... and is told to stop
        self.on_probation = False      # too short to stay yet
        self.needs = None              # the length that ends the probation
        self.twin_pending = self.no_twin = self.jumping = False
        self.committed = None          # points already in the grid when a head takes it up again
        self.used_sides = set()
        self.retries = 0
        self.zoom = 1.0

    def length(self):
        P = np.asarray(self.points)
        return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()) if len(P) > 1 else 0.0

    def tangent(self, i, h=3):
        a, b = max(i - h, 0), min(i + h, len(self.points) - 1)
        if a == b:
            return unit(self.heading[0])
        v = self.points[b] - self.points[a]
        return v / (np.linalg.norm(v) + 1e-9)

    def radius_at(self, i, default=1.5):
        return self.radius[min(i, len(self.radius) - 1)] if self.radius else default

    def radii(self, first=0):
        n, r = len(self.points), self.radius
        out = list(r[first:n])
        return np.asarray(out + [r[-1] if r else 1.0] * (n - first - len(out)), float)

    def even(self, n=None):
        """every reading filled up to n entries; without n, made exactly as long as the points"""
        cut = n is None
        n = len(self.points) if cut else n
        for name, default in READINGS.items():
            v = getattr(self, name)
            while len(v) < n:
                v.append(v[-1] if v and name not in NOT_CARRIED else np.zeros(2) if name == "junction_at" else default)
            if cut:
                del v[n:]
        if cut:
            self.sides = (self.sides + [[] for _ in range(n)])[:n]
            self.heading = self.heading[:n]

    def keep_first(self, n):
        """only the first n points stay"""
        self.points, self.heading = self.points[:n], self.heading[:n]

    def copy(self):
        t = Track(self.id, self.points[0], self.heading[0], dict(self.start))
        t.points = [np.asarray(p, float).copy() for p in self.points]
        t.heading, t.sides = list(self.heading), [list(s) for s in self.sides]
        for name in READINGS:
            setattr(t, name, list(getattr(self, name)))
        t.end = dict(self.end) if self.end else dict(kind="free")
        t.ignore, t.crossed, t.dead = dict(self.ignore), list(self.crossed), self.dead
        t.even()
        return t


class Tracer:
    """All tracks and all heads. `view` is a network.View; `seed_net` a network.SeedNet."""

    def __init__(self, view, seed_net, settings=None):
        self.view, self.seed_net, self.s = view, seed_net, settings or TracerSettings()
        self.tracks, self.grid = [], Grid()
        self.crossings = []            # dict(at, a, ia, b, ib): track a went through track b
        self.jobs = []                 # the heads at work: dict(gen, asks, track, kind, round)
        self.queue, self.seeds, self._n = [], [], 0     # what waits: branches and loose ends; seeds (widest first)
        self.round, self.context = 0, None              # work is counted in rounds, one per new average
        self.tried = {}
        self.on_cut = None             # called when a stretch is taken back
        self.on_step = None            # called at every step (for showing how it works): (track, place, heading, answer, way)
        self.counts = dict(seeds=0, branches=0, joins=0, headon=0, drawn_ends=0, resumed=0, retracted=0)

    # ================================================================ reading an answer
    def zoom_for(self, diameter):
        return float(np.clip(self.s.zoom_ref_um / max(diameter, 1.0), self.s.zoom_min, 1.0))

    def ways(self, q):
        return [(wrap(a), p, float(q.diameters[b])) for a, p, b in q.exits(self.s.low)]

    def way_on(self, q, cone=None, towards=0.0, least=None):
        """the way ahead: the exit nearest to `towards` (an angle from the heading) within the cone, as (angle,
        probability, diameter), or None. A sure exit goes before an unsure one."""
        s = self.s
        cone = np.radians(s.cone if cone is None else cone)
        off = lambda w: abs(wrap(w[0] - towards))
        c = [w for w in self.ways(q) if off(w) <= cone and w[1] >= (s.low if least is None else least)]
        return min([w for w in c if w[1] >= s.go] or c, key=off) if c else None

    def side_exits(self, q, way):
        """exits that are neither the way ahead nor the way back, and are not drawn yet"""
        s = self.s
        ahead = way[0] if way else 0.0
        all_ = [(wrap(a), p, float(q.diameters[b]), float(q.drawn_exits[b])) for a, p, b in q.exits(s.low)]
        back = [w for w in all_ if abs(w[0]) >= np.radians(s.back)]
        side = [w for w in all_ if w[1] >= 0.35 and abs(w[0]) < np.radians(s.back) and abs(wrap(w[0] - ahead)) >= np.radians(s.branch_apart)]
        if len(back) > 1:                              # only the exit nearest straight back is the way back
            way_back = max(back, key=lambda w: abs(w[0]))
            side += [w for w in back if w is not way_back and w[1] >= 0.35]
        return [w for w in side if w[3] < s.traced_exit]

    # ================================================================ tracks and the drawn map
    def new_track(self, at, heading, start):
        t = Track(len(self.tracks), at, heading, start)
        self.tracks.append(t)
        return t

    def draw(self, t, first=0):
        if len(t.points) - first >= 2:
            self.view.draw(t.points[first:], t.radii(first))

    def rub_out(self, points, radii, own=None):
        """a stretch off the drawn map; what else lies there is drawn again"""
        if len(points) < 2:
            return
        width = self.view.rub_out(points, radii)
        ids = set() if own is None else {own}
        for p in np.asarray(points, float)[::2]:
            for _, i, _ in self.grid.near(p, width / 2 + 6.0):
                ids.add(i)
        for i in ids:
            if not self.tracks[i].dead:
                self.draw(self.tracks[i])

    def take_away(self, t):
        t.dead = True
        self.rub_out(t.points, t.radii())

    def drawn_at(self, p, t=None, reach=None, heading=None, skip_own=12):
        """the nearest point of a drawn vessel that p has reached: (distance, track id, index), or None. Reached: within
        `reach`; without it, at the core of the vessel, or inside its ribbon when the heading (a unit vector) runs along it.
        The head's own newest points and what t ignores do not count."""
        s, best = self.s, None
        for d, i, k in self.grid.near(p, 14.0 if reach is None else reach):
            o = self.tracks[i]
            if o.dead or k >= len(o.points):
                continue
            if t is not None:
                if i == t.id and k >= len(t.points) - skip_own:
                    continue
                no = t.ignore.get(i)
                if no is not None and no[0] <= k <= no[1]:
                    continue
            if reach is None:
                r = o.radius_at(k)
                if d > max(s.core, s.core_k * r):
                    if heading is None or d > max(s.ribbon, s.ribbon_k * r) or abs(float(heading @ o.tangent(k))) < np.cos(np.radians(s.along)):
                        continue
            if best is None or d < best[0]:
                best = (d, i, k)
        return best

    def attach_or_join(self, t, o, k, how):
        """t ends on track o at its point k, running along it: joined to it at o's loose end (or to its head, which then
        stops), attached to it elsewhere"""
        n = len(o.points)
        at_head = o.end is None and o.active and k >= n - 6
        at_end = k >= n - 4 and o.end is not None and o.end["kind"] == "free" and not o.active
        at_start = k <= 3 and o.start["kind"] == "open" and not o.twin_pending
        if at_end or at_head or at_start:
            which = "end" if at_end or at_head else "start"
            t.points[-1] = np.asarray(o.points[n - 1 if which == "end" else 0], float).copy()
            t.end = dict(kind="join", track=o.id, which=which)
            self.counts["joins"] += 1
            if which == "end":
                o.end = dict(kind="joined", track=t.id)
                o.stop = o.stop or bool(at_head)
            else:
                o.start = dict(kind="joined", track=t.id)
        elif not (o is not t and self._join_head_on(t, o, k)):
            t.end = dict(kind="junction", track=o.id, index=k, how=how)

    def _join_head_on(self, t, o, k):
        """t has run along o from beyond o's loose end, or from behind its open start, and that end is close: one vessel
        was traced from both sides. t's points beside o are taken back and the two are joined."""
        s, n = self.s, len(o.points)
        if n < 2 or len(t.points) < 3:
            return False
        facing = float(unit(t.heading[-1]) @ o.tangent(k))
        O = np.asarray(o.points, float)
        arc = lambda P: float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()) if len(P) > 1 else 0.0
        if facing < -0.5:
            e = o.end
            loose = (e is None and o.active) or (e is not None and (e["kind"] == "free" or (e["kind"] == "junction" and e.get("track") == t.id)))
            if not loose or arc(O[k:]) > s.join_arc:
                return False
            target, which = O[-1], "end"
        elif facing > 0.5:
            if o.start["kind"] != "open" or arc(O[:k + 1]) > s.join_arc:
                return False
            target, which = O[0], "start"
        else:
            return False
        P = np.asarray(t.points, float)
        first = max(1, len(P) - 1 - int(s.join_arc / s.step_min) - 4)
        d = np.linalg.norm(P[first:] - target, axis=1)
        if d.min() > max(4.0, 2.0 * (o.radius[-1 if which == "end" else 0] if o.radius else 1.5)):
            return False
        self._cut_tail(t, first + int(d.argmin()))
        t.points[-1] = np.asarray(target, float).copy()
        t.end = dict(kind="join", track=o.id, which=which, how="headon")
        self.counts["joins"] += 1
        self.counts["headon"] += 1
        if which == "end":
            o.end = dict(kind="joined", track=t.id)
            o.stop = o.stop or o.active
        else:
            o.start = dict(kind="joined", track=t.id)
            o.no_twin = o.no_twin or o.twin_pending
        return True

    def _cut_tail(self, t, k):
        """the points of t after index k go"""
        if k >= len(t.points) - 1:
            return
        before, tail, radii = list(t.points), np.asarray(t.points[k:], float), t.radii()[k:]
        t.keep_first(k + 1)
        self._ungrid_tail(t.id, before, k + 1)
        t.crossed = [i for i in t.crossed if i <= k]
        self.crossings = [x for x in self.crossings if not (x["a"] == t.id and x["ia"] > k)]
        self.rub_out(tail, radii, own=t.id)

    def _ungrid_tail(self, id, points, first):
        c, squares = self.grid.cell, set()
        for i in range(first, len(points)):
            for q in (points[i], 0.5 * (points[i] + points[i - 1])):
                squares.add((int(q[0] // c), int(q[1] // c)))
        for s in squares:
            if s in self.grid.squares:
                self.grid.squares[s] = [e for e in self.grid.squares[s] if not (e[2] == id and e[3] >= first)]

    # ================================================================ one head
    def _ask(self, at, heading, zoom):
        """ask; when the vessel turns out clearly wider or narrower than the zoom suits, ask again at the right one"""
        q = yield at, heading, zoom
        if q.on >= 0.3:
            better = self.zoom_for(q.diameter)
            if abs(np.log(better / zoom)) > np.log(1.35):
                q = yield at, heading, better
        return q

    def _grow(self, t, job):
        """draw track t from its last point until it ends"""
        s = self.s
        at, h = t.points[-1].copy(), t.heading[-1]
        committed, t.committed = t.committed or 0, None
        sure_to, unsure, drawn_for = max(committed - 1, 0), 0, 0
        t.active, job["track"], stopped = True, t, False
        try:
            q = yield from self._ask(at, h, t.zoom)
            zoom = q.zoom
            for _ in range(s.max_steps):
                r, i = max(0.5 * q.diameter / NET_UM_PER_PX, 0.75), len(t.points) - 1
                while len(t.radius) <= i:
                    for name, v in (("radius", r), ("diameter", q.diameter), ("ahead", 0.0), ("junction", q.junction), ("junction_at", at + q.junction_at),
                                    ("along", q.along), ("speed", q.speed), ("crossing", q.crossing), ("on", q.on), ("rechecked", -1.0), ("checks", 0)):
                        getattr(t, name).append(v)
                way = self.way_on(q)
                while len(t.sides) <= i:
                    t.sides.append([])
                t.sides[i] = [(h + a, p, d, q.junction, REACH / q.zoom) for a, p, d, _ in self.side_exits(q, way)]
                if self.on_step is not None:
                    self.on_step(t, at, h, q, way)
                if len(t.points) > 4:                  # this vessel is already drawn here and ahead
                    drawn_for = drawn_for + 1 if q.drawn >= s.traced_dup else 0
                    if drawn_for >= s.dup_steps:
                        hit = self._other_near(t, at, max(6.0, 1.5 * r))
                        if hit is not None:
                            o = self.tracks[hit[1]]
                            t.points.append(np.asarray(o.points[hit[2]], float).copy())
                            t.heading.append(h)
                            self.attach_or_join(t, o, hit[2], "drawn")
                            self.counts["drawn_ends"] += 1
                            sure_to = len(t.points) - 1
                            break
                if way is None or q.on < s.on_vessel * 0.5:
                    t.end = dict(kind="free")
                    break
                t.ahead[i] = way[1]
                if way[1] >= s.go and q.on >= s.on_vessel:
                    unsure, sure_to = 0, i
                else:
                    unsure += 1
                    if unsure > s.unsure_steps:
                        t.end = dict(kind="free")
                        break
                step = float(np.clip(s.step_k * r, s.step_min, s.step_max / q.zoom))
                heading = h + float(way[0])
                u = unit(heading)
                sideways = q.offset - (q.offset @ u) * u
                new = at + step * u + s.recentre * sideways * min(1.0, step / 3.0)
                if not self.view.inside(new):
                    t.end = dict(kind="edge")
                    break
                hit = self.drawn_at(new, t, heading=u) or self.drawn_at(0.5 * (new + at), t, heading=u)
                if hit is not None:
                    n = len(t.points)
                    beyond = yield from self._arrive(t, heading, hit)
                    sure_to = len(t.points) - 1
                    if beyond is None:
                        break
                    at, h, q = beyond
                    zoom, unsure, drawn_for = q.zoom, 0, 0
                    t.even(len(t.points) - 1)
                    self.draw(t, max(n - 1, 0))
                    self.grid.add_track(t, committed)
                    committed = len(t.points)
                    continue
                t.points.append(new)
                t.heading.append(heading)
                at, h = new, heading
                self.draw(t, len(t.points) - 2)
                if len(t.points) - committed >= 4:
                    self.grid.add_track(t, committed)
                    committed = len(t.points)
                if len(t.points) % 8 == 0:
                    if t.on_probation and t.length() >= (s.min_length if t.needs is None else t.needs):
                        t.on_probation = False
                    if not t.on_probation:
                        self._queue_branches(t, len(t.points) - 1 - s.branch_lag)
                zoom = float(np.exp(0.6 * np.log(zoom) + 0.4 * np.log(self.zoom_for(q.diameter))))     # follows the width, slowly
                q = yield at, h, zoom
            else:
                t.end = dict(kind="maxlen")
        except Stopped:
            stopped = True
        if not stopped:
            if t.end["kind"] == "free" and sure_to < len(t.points) - 1:        # back to the last sure point
                k, before = sure_to + 1, list(t.points)
                tail = np.asarray(t.points[max(k - 1, 0):], float)
                t.keep_first(k)
                t.even()
                self._ungrid_tail(t.id, before, k)
                committed = min(committed, k)
                self.rub_out(tail, [float(np.max(t.radii()[-3:]))], own=t.id)
            if t.end["kind"] == "free" and not t.jumping and len(t.points) >= 3:
                o, k = self._inside_of(t)
                if o is not None and abs(float(unit(t.heading[-1]) @ o.tangent(k))) < np.cos(np.radians(s.along)):
                    t.even()
                    n, h = len(t.points), t.heading[-1]
                    beyond = yield from self._jump(t, np.asarray(t.points[-1], float), h, o, k)
                    if beyond is not None:
                        t.even()
                        self.draw(t, max(n - 1, 0))
                        self.grid.add_track(t, committed)
                        t.end, t.jumping, t.committed, t.heading[-1] = None, True, len(t.points), beyond[1]
                        yield from self._grow(t, job)
                        t.jumping = False
                        return
        t.even()
        self.grid.add_track(t, committed)
        t.active, job["track"] = False, None
        if t.end is None:
            t.end = dict(kind="free")

    def _other_near(self, t, at, reach):
        """the nearest drawn point of another track, or of t itself far back: (distance, track id, index) or None"""
        best = None
        for d, i, k in self.grid.near(at, reach):
            o = self.tracks[i]
            if o.dead or k >= len(o.points) or (i == t.id and k >= len(t.points) - 12):
                continue
            no = t.ignore.get(i)
            if no is not None and no[0] <= k <= no[1]:
                continue
            if best is None or d < best[0]:
                best = (d, i, k)
        return best

    def _inside_of(self, t):
        """(track, index) of a vessel whose ribbon the loose end of t lies in, or (None, None)"""
        near = []
        for d, i, k in self.grid.near(t.points[-1], 16.0):
            o = self.tracks[i]
            if i == t.id or o.dead or k >= len(o.points):
                continue
            no = t.ignore.get(i)
            if not (no and no[0] <= k <= no[1]) and d <= o.radius_at(k) + 1.5:
                near.append((d, i, k))
        if not near:
            return None, None
        _, i, k = min(near)
        return self.tracks[i], k

    def _arrive(self, t, heading, hit):
        """t has reached vessel o. None when it ends there; (place, heading, answer) beyond o when it crosses it"""
        s = self.s
        _, oid, k = hit
        o = self.tracks[oid]
        r = o.radius_at(k)
        angle = np.degrees(np.arccos(min(abs(float(unit(heading) @ o.tangent(k))), 1.0)))
        t.points.append(np.asarray(o.points[k], float).copy())
        t.heading.append(heading)
        if angle < s.along:
            self.attach_or_join(t, o, k, "along")
            return None
        # at an angle: walked on in its own direction until it is out of o's ribbon; nothing is drawn until then
        meeting = np.asarray(o.points[k], float).copy()
        at, h, walked, through = meeting.copy(), heading, [], False
        zoom = self.zoom_for(median(t.diameter[-8:])) if t.diameter else 1.0
        q = yield at, h, zoom
        for _ in range(int((r / max(np.sin(np.radians(angle)), 0.35) + s.cross_margin + 8) / s.step_min) + 2):
            way = self.way_on(q, cone=s.cross_cone, towards=wrap(heading - h), least=s.cross_go)
            if way is None:
                break
            h = h + way[0]
            at = at + float(np.clip(s.step_k * max(0.5 * q.diameter / NET_UM_PER_PX, 0.75), s.step_min, s.step_max)) * unit(h)
            if not self.view.inside(at):
                break
            walked.append((at.copy(), h, q.along, q.speed))
            away = min((np.hypot(*(at - o.points[i])) for i in range(max(k - 12, 0), min(k + 13, len(o.points)))), default=np.inf)
            q = yield at, h, zoom
            if away > max(r, 1.5) + s.cross_margin:
                through = self.way_on(q, cone=s.cross_cone, towards=wrap(heading - h), least=s.go) is not None and q.on >= s.on_vessel
                break
            other = self.drawn_at(at, t)
            if other is not None and other[1] != oid:
                break
        k = min(k, len(o.points) - 1)                  # (another head may have cut o back meanwhile)
        if not through:
            beyond = yield from self._jump(t, meeting, heading, o, k)
            if beyond is None:
                t.end = dict(kind="junction", track=oid, index=k, how="across")
            return beyond
        here = len(t.points) - 1
        t.even(here)
        for p, a, along, speed in walked:
            t.points.append(p), t.heading.append(a), t.along.append(along), t.speed.append(speed), t.ahead.append(0.5)
        self.crossings.append(dict(at=meeting, a=t.id, ia=here, b=oid, ib=k, how="walked through"))
        t.crossed.append(here)
        return walked[-1][0], walked[-1][1], q

    def _jump(self, t, at, heading, o, k):
        """t could not be walked through o: is there a vessel in line with it just beyond? The straight line from `at` is
        followed out of o's ribbon and the network is asked there. Taken when it is on a vessel with a way ahead, about
        as wide as t, on t's line, and not drawn yet. Returns (place, heading, answer) or None."""
        s, u, k0 = self.s, unit(heading), max(k - 20, 0)
        O = np.asarray(o.points[k0:k + 21], float)
        if len(O) < 2:
            return None
        R = np.asarray((list(o.radius) + [o.radius[-1] if o.radius else 1.5] * len(o.points))[k0:k0 + len(O)], float)

        def clear(p):
            d = np.linalg.norm(O - p, axis=1)
            i = int(d.argmin())
            return float(d[i] - max(R[i], 1.5))

        out, inside = None, clear(at) <= 1.0
        for a in np.arange(1.5, 3.0 * float(R.max()) + 14.0, 1.5):
            if clear(at + a * u) <= 1.0:
                inside = True
            elif inside:
                out = a
                break
        if out is None or self._hangs_opposite(t, o, k, at, u, out):
            return None
        width = median(t.diameter[-10:]) if t.diameter else None
        zoom = self.zoom_for(width) if width else 1.0
        for extra in (1.5, 4.0, 7.0):
            p = at + (out + extra) * u
            if not self.view.inside(p, 2):
                break
            q = yield p, heading, zoom
            if q.on < s.on_vessel or np.hypot(*q.offset) > 4.0:
                continue
            p = p + q.offset
            q = yield p, heading, zoom
            if self.way_on(q, cone=s.cross_cone, least=s.go) is None or q.on < s.on_vessel or clear(p) <= 0.5:
                continue
            if (width and not 1 / 2.5 <= q.diameter / width <= 2.5) or q.drawn >= s.traced_dup:
                continue
            v = p - at
            n = float(np.linalg.norm(v))
            if abs(float(cross2(v, u))) > 2.0 + 0.15 * n:
                continue
            if o.dead or k0 + len(O) > len(o.points):              # taken back while the network answered
                return None
            here, m = len(t.points) - 1, max(1, int(np.ceil(n / 2.5)))
            t.even(here)
            for i in range(1, m + 1):
                t.points.append(at + v * i / m), t.heading.append(heading), t.ahead.append(0.5)
            ko = k0 + int(np.linalg.norm(O - (at + 0.5 * v), axis=1).argmin())
            self.crossings.append(dict(at=np.asarray(o.points[ko], float).copy(), a=t.id, ia=here, b=o.id, ib=ko, how="seen beyond"))
            t.crossed.append(here)
            return p, heading, q
        return None

    def _hangs_opposite(self, t, o, k, at, u, out):
        """a drawn vessel is already attached to o on the far side, in line with t: the two are paired when the graph is
        built, so t stays attached too"""
        for _, i, _ in self.grid.near(at + (out + 4.0) * u, 24.0):
            x = self.tracks[i]
            if x.dead or x.id in (t.id, o.id) or len(x.points) < 3:
                continue
            for which, e in (("start", x.start), ("end", x.end or {})):
                if e.get("kind") in ("branch", "junction") and e.get("track") == o.id and abs(int(e["index"]) - k) <= 16:
                    v = np.asarray(x.points[:8] if which == "start" else x.points[-8:], float) - at
                    ahead, side = v @ u, np.abs(v[:, 0] * u[1] - v[:, 1] * u[0])
                    if ((ahead > 0) & (side <= 4.0 + 0.2 * np.abs(ahead))).any():
                        return True
        return False

    # ================================================================ what starts a head
    def _seed_taken(self, at):
        if not self.view.inside(at, 2) or self.drawn_at(at, reach=3.0) is not None:
            return True
        near = ((d, self.tracks[i], k) for d, i, k in self.grid.near(at, 14.0))
        return any(d <= max(2.5, o.radius_at(k) + 1.0) for d, o, k in near if o.radius and not o.dead)

    def _seed(self, job, it):
        """a vessel from a seed: one head each way"""
        s, at, h = self.s, np.asarray(it["at"], float), it["heading"]
        if self._seed_taken(at):
            return
        q = yield from self._ask(at, h, self.zoom_for(it["diameter"]))
        if q.on < s.on_vessel:
            return
        at = at + q.offset * (np.hypot(*q.offset) < 6 / q.zoom)
        found = q.exits(s.low)
        if found:
            h = h + max(found, key=lambda w: w[1])[0]               # along the strongest way out
        q = yield from self._ask(at, h, q.zoom)
        ways = self.ways(q)
        on = [w[1] for w in ways if abs(w[0]) < np.radians(60) or abs(w[0]) > np.radians(120)]
        if q.on < s.on_vessel or not on or max(on) < s.seed_go or q.drawn >= s.traced_dup or self._seed_taken(at):
            return
        self.counts["seeds"] += 1
        a = self.new_track(at, h, dict(kind="open"))
        a.zoom, a.twin_pending, a.on_probation = q.zoom, True, True
        yield from self._grow(a, job)
        if a.no_twin:                                               # another head came in from behind: no second one needed
            a.no_twin = a.twin_pending = a.on_probation = False
            self._queue_branches(a)
            return
        b = self.new_track(at, h + np.pi, dict(kind="twin", track=a.id))
        b.ignore[a.id], b.zoom, a.twin_pending = (0, 6), q.zoom, False
        if a.length() < s.min_length:
            b.on_probation = True
        else:
            a.on_probation = False
            self._queue_branches(a)
        if a.start["kind"] == "open":
            a.start = dict(kind="twin", track=b.id)
        yield from self._grow(b, job)
        if a.length() + b.length() < s.min_length and all(x.end is not None and x.end["kind"] in ("free", "edge") for x in (a, b)):
            self.take_away(a)
            self.take_away(b)
            return
        for x in (a, b):
            x.on_probation = False
            self._queue_branches(x)

    def _branch(self, job, it):
        """a side exit of a vessel"""
        s, o, k = self.s, self.tracks[it["parent"]], it["index"]
        if o.dead or k >= len(o.points):
            return
        at, h = np.asarray(it["at"], float), it["heading"]
        if not self.view.inside(at, 2):
            return
        r = o.radius_at(k)

        def taken():
            for d, i, j in self.grid.near(at, 14.0):
                x = self.tracks[i]
                if not (x.dead or j >= len(x.points) or (i == o.id and abs(j - k) <= 14)) and d <= max(3.0, 0.8 * x.radius_at(j)):
                    return True
            return False

        if taken():
            return
        q = yield from self._ask(at, h, self.zoom_for(it["diameter"]))
        way = self.way_on(q, least=s.go)
        if way is None or q.on < s.on_vessel or taken() or q.drawn >= s.traced_dup:
            return
        away = min(np.hypot(*(at - o.points[i])) for i in range(max(k - 8, 0), min(k + 9, len(o.points))))
        if away <= r + 1.0 and abs(float(unit(h + way[0]) @ o.tangent(k))) > np.cos(np.radians(s.along)):
            return                                                  # the vessel itself, seen again
        k = self._leaves_at(o, at, h + way[0], k)
        b = self.new_track(o.points[k], h, dict(kind="branch", track=o.id, index=k))
        b.points.append(at)
        b.heading.append(h)
        b.ignore[o.id], b.zoom = (k - 16, k + 16), q.zoom
        if o.start["kind"] == "twin" and k <= 16:
            b.ignore[o.start["track"]] = (0, 16 - k)
        b.on_probation, b.needs = True, s.branch_min + max(r, 0.0) + 2.0
        yield from self._grow(b, job)
        if b.end["kind"] in ("free", "edge") and b.length() - max(r, 0.0) < s.branch_min:
            self.take_away(b)
            return
        self.counts["branches"] += 1
        b.on_probation = False
        self._queue_branches(b)

    @staticmethod
    def _leaves_at(o, at, heading, k):
        """the index of o where a branch through `at` with this heading leaves it"""
        u, best, least = unit(heading), k, np.inf
        for i in range(max(k - 12, 0), min(k + 13, len(o.points))):
            v = o.points[i] - at
            side = abs(cross2(v, u))
            if -(v @ u) > 0 and side < least:
                best, least = i, side
        return best

    def _resume(self, job, it):
        """a loose end tried again"""
        t = self.tracks[it["track"]]
        if t.dead or t.active or t.end is None or t.end["kind"] not in ("free", "edge") or len(t.points) < 3:
            return
        n = len(t.points)
        t.end, t.committed = None, n
        yield from self._grow(t, job)
        self.counts["resumed"] += len(t.points) > n + 1
        self._queue_branches(t)

    def _queue_branches(self, t, upto=None):
        """side exits seen from several steps become branches to try; a place near the head waits until the head is past"""
        s, seen = self.s, []
        upto = len(t.points) if upto is None else upto
        for i, exits_ in enumerate(t.sides[:len(t.points)]):
            for k, (a, p, d, junction, reach) in enumerate(exits_):
                seen.append((i, a, p, d, t.points[i] + reach * unit(a), (i, k)))
        for i, a, p, d, at, key in sorted(seen, key=lambda o: -o[2]):
            if key in t.used_sides or i > upto:
                continue
            span = 6.0 + 0.25 * np.hypot(*(at - t.points[i]))
            same = [o for o in seen if o[5] not in t.used_sides and abs(o[0] - i) <= 8 and np.hypot(*(o[4] - at)) <= span]
            t.used_sides.update(o[5] for o in same)
            if len({o[0] for o in same}) >= s.branch_seen and p >= s.branch_go:
                self.push(d, dict(kind="branch", parent=t.id, index=i, at=at, heading=a, diameter=d))

    # ================================================================ all heads together
    def push(self, width, item):
        """work to do, widest vessel first"""
        item.setdefault("round", self.round if self.context is None else self.context)
        self._n += 1
        heapq.heappush(self.queue, (-width, self._n, item))

    def push_seed(self, seed):
        self._n += 1
        heapq.heappush(self.seeds, (-float(seed["diameter"]), self._n, dict(seed, kind="seed", round=self.round)))

    def push_resume(self, t, width=None):
        self.push(width if width is not None else median(t.diameter) if t.diameter else 6.5, dict(kind="resume", track=t.id))

    def _start(self, item):
        job = dict(track=None, kind=item["kind"], round=item.get("round", self.round))
        gen = dict(seed=self._seed, branch=self._branch, resume=self._resume)[item["kind"]](job, item)
        try:
            job["asks"] = next(gen)
        except StopIteration:
            return None
        job["gen"] = gen
        self.jobs.append(job)
        return job

    def fill(self):
        """give idle heads work: seeds away from the heads at work, then branches and loose ends"""
        s, waiting = self.s, []
        seeding = sum(j["kind"] == "seed" for j in self.jobs)
        heads = np.array([j["asks"][0] for j in self.jobs], float).reshape(-1, 2)
        while seeding < s.seed_jobs and len(self.jobs) < s.heads and self.seeds and len(waiting) < s.defer_max:
            item = heapq.heappop(self.seeds)
            at = np.asarray(item[2]["at"], float)
            if self._seed_taken(at):
                continue
            if len(heads) and float(np.hypot(*(heads - at).T).min()) < s.seed_apart:
                waiting.append(item)
                continue
            job = self._start(item[2])
            if job is not None:
                heads = np.vstack([heads, np.asarray(job["asks"][0], float)[None]])
                seeding += 1
        for item in waiting:
            heapq.heappush(self.seeds, item)
        while len(self.jobs) < s.heads and self.queue:
            self._start(heapq.heappop(self.queue)[2])

    def advance(self, jobs, answers):
        """hand each job its answer; jobs that are through go"""
        done = set()
        for job, q in zip(jobs, answers):
            self.context = job["round"]
            try:
                t = job["track"]
                if t is not None and t.stop:
                    t.stop = False
                    job["asks"] = job["gen"].throw(Stopped())
                else:
                    job["asks"] = job["gen"].send(q)
            except (StopIteration, Stopped):
                done.add(id(job))
        self.context = None
        if done:
            self.jobs = [j for j in self.jobs if id(j) not in done]

    def find_seeds(self, darkness, motion, seen, box):
        """seeds from the memory as it is now, inside a box (x0, y0, x1, y1) and away from what is drawn"""
        s, (H, W) = self.s, self.view.drawn.shape[1:]
        e = s.seed_every
        x0, y0 = max(0, int(box[0]) // e * e), max(0, int(box[1]) // e * e)
        x1, y1 = min(W, int(box[2])), min(H, int(box[3]))
        drawn = cv2.dilate(self.view.drawn[1][y0:y1, x0:x1], np.ones((5, 5), np.uint8)) > 0
        cut = (slice(y0, y1), slice(x0, x1))
        n = 0
        from .network import find_seeds                # (drawing and judging finished lines needs no torch)
        for seed in find_seeds(self.seed_net, darkness[cut], motion[cut], seen[cut], s.seed_heat, e, drawn):
            seed["at"] = np.asarray(seed["at"], float) + (x0, y0)
            square = (int(seed["at"][0] // e), int(seed["at"][1] // e))
            if square not in self.tried:
                self.tried[square] = True
                self.push_seed(seed)
                n += 1
        return n

    # ================================================================ taking a stretch back
    def retract(self, t, a, b, why=""):
        """points a..b of t go: the memory no longer shows a vessel there. What lies before the stretch stays track t with
        a loose end, what lies after it becomes a new track; whatever was attached to the stretch is let go and tried
        again. A track being drawn right now is left alone. Returns whether the stretch was taken back."""
        if t.dead or t.active:
            return False
        t.even()
        n = len(t.points)
        a, b = max(int(a), 0), min(int(b), n - 1)
        if b < a:
            return False
        P, R, tail = np.asarray(t.points, float), t.radii(), None
        keep_head, keep_tail = a >= 2, n - 1 - b >= 2
        if keep_tail:
            tail = self.new_track(P[b + 1], t.heading[b + 1], dict(kind="open", why=why))
            tail.points = [p.copy() for p in P[b + 1:]]
            for name in (*READINGS, "heading", "sides"):
                setattr(tail, name, list(getattr(t, name)[b + 1:]))
            tail.end, tail.zoom, tail.ignore = t.end, t.zoom, dict(t.ignore)
            tail.crossed = [i - b - 1 for i in t.crossed if i > b]
            tail.used_sides = {(i - b - 1, k) for i, k in t.used_sides if i > b}

        def now_at(i):
            if i < a and keep_head:
                return t.id, i
            if i > b and keep_tail:
                return tail.id, i - b - 1
            return None

        freed = []
        for o in self.tracks:
            if o.dead or o is tail or o is t:
                continue
            for key in ("start", "end"):
                e = getattr(o, key)
                if not e or e.get("track") != t.id:
                    continue
                gone = False
                if e["kind"] in ("branch", "junction"):
                    to = now_at(int(e["index"]))
                    gone = to is None
                    if to:
                        e["track"], e["index"] = to
                elif e["kind"] == "twin" or (e["kind"] == "join" and e.get("which") == "start"):
                    gone = not keep_head
                elif e["kind"] in ("joined", "join"):
                    gone = not keep_tail
                    if keep_tail:
                        e["track"] = tail.id
                if gone:
                    setattr(o, key, dict(kind="open") if key == "start" else dict(kind="free"))
                    if key == "end":
                        freed.append(o)
            no = o.ignore.get(t.id)
            if no is not None and keep_tail and no[1] > b:
                o.ignore[tail.id] = (max(no[0] - b - 1, 0), no[1] - b - 1)
        kept = []
        for x in self.crossings:
            for key, index in (("a", "ia"), ("b", "ib")):
                if x is not None and x[key] == t.id:
                    to = now_at(int(x[index]))
                    if to is None:
                        x = None
                    else:
                        x[key], x[index] = to
            if x is not None:
                kept.append(x)
        self.crossings = kept
        for _, _, it in self.queue:
            if it.get("kind") == "branch" and it.get("parent") == t.id:
                to = now_at(int(it["index"]))
                if to is None:
                    it["index"] = 10 ** 9
                else:
                    it["parent"], it["index"] = to
        self.grid.drop(t.id, P, a if keep_head else 0)
        if keep_head:
            for name in (*READINGS, "heading", "sides", "points"):
                setattr(t, name, getattr(t, name)[:a])
            t.crossed = [i for i in t.crossed if i < a]
            t.used_sides = {(i, k) for i, k in t.used_sides if i < a}
            t.end, t.retries = dict(kind="free", why=why), 0
            freed.append(t)
        else:
            t.dead = True
        if keep_tail:
            self.grid.add_track(tail)
        self.rub_out(P[max(a - 1, 0):b + 2], R[max(a - 1, 0):b + 2])
        if not keep_head:
            self.rub_out(P[:max(a, 2)], R[:max(a, 2)])
        for o in freed:
            if not o.dead and not o.active and len(o.points) >= 3:
                self.push_resume(o)
        self.counts["retracted"] += 1
        if self.on_cut is not None:
            self.on_cut(t.id, a, b, tail.id if tail else None, keep_head)
        return True

    # ================================================================ the end
    def result(self):
        """a copy of the tracks, with indices that point beyond a track that was cut back brought to its end"""
        tracks = [t.copy() for t in self.tracks]
        for t in tracks:
            for e in (t.start, t.end):
                if "index" in e and e.get("track") is not None:
                    e["index"] = int(min(e["index"], len(tracks[e["track"]].points) - 1))
        return tracks, [dict(x) for x in self.crossings]

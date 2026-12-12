"""The tracker at work: one vessel network kept for the whole recording, and changed only where the picture has changed.

The stabiliser hands over a new average several times a second (`offer`). For every part of the picture the loop knows
how many frames were averaged there when it was last looked at. Where that number has doubled:

  seeds     the part is searched again for vessels that are not drawn yet, and loose ends there are tried again;
  checks    lines drawn there are checked: the network is asked again at every third point. The line is moved onto the
            centreline the network sees now (by 2 px at most), its width is renewed, and a stretch where two checks in a
            row see no vessel is taken back.

Checks ride along in the same calls of the network as the tracing. Two groups of heads take turns, so that one group's
answers are being computed while the other group is moved.

`step()` does one round and returns what it did. The loop never looks at the wall clock itself: `clock` says what time
it is, so the same code runs live and, with a clock that counts network calls, gives the same network every time.
"""
import collections
import heapq

import numpy as np
import torch
import torch.nn.functional as F

from .confidence import alive
from .flow import FlowGrid
from .memory import Memory
from .network import View
from .pruning import lines_to_leave_out, without
from .settings import NET_UM_PER_PX, Settings
from .tracing import Tracer

SQUARE = 8                # px: the number of frames averaged is looked up in squares of this size


class _Side:
    """per point of a track: frames averaged there when it was last traced or checked, and when it last changed"""
    __slots__ = ("frames", "changed", "version")

    def __init__(self):
        self.frames, self.changed, self.version = np.zeros(0, np.float32), np.zeros(0), 0


class Loop:
    def __init__(self, step_net, seed_net, height, width, clock, settings=None, device="cpu", graphs=True):
        self.settings = settings or Settings()
        self.s, self.clock, self.device = self.settings.loop, clock, device
        self.memory = Memory(height, width, self.settings.stabiliser, device)
        self.view = View(step_net, device, self.s.batch_rows, graphs)
        self.tracer = Tracer(self.view, seed_net, self.settings.tracer)
        self.tracer.on_cut = self._cut
        self.flow = FlowGrid(self.memory.Hc, self.memory.Wc)
        self.offered = None                    # an average waiting to be taken over
        self.last_offer = False                # it is the recording's last
        self.wants = True                      # the loop can use a new average
        self.started = self.finished = False
        self.ending = False                    # the last average has been taken over
        self.sides, self.checks, self.checking = {}, collections.deque(), set()
        self.seeded, self.seeded_when = {}, {}
        self.asked = [None, None]              # what the two groups of heads are waiting for
        self.group = 0
        self.rounds = [dict(frame=-1)]         # per round of work: the newest frame in its average
        self.frame = -1
        self.last_refresh = self.last_seeding = self.last_update = self.last_prune = -1e9
        self.taken_back = []                   # (when, points)
        self.hidden = set()                    # lines that do not earn their place right now
        self.on_update = None                  # called with an Update now and then
        self.on_check = None                   # called with (track id, positions checked, answers, which are bad)
        self.counts = collections.Counter()

    # ---------------------------------------------------------------- from the stabiliser
    def offer(self, packed, last=False):
        """a new average (Memory.pack). Only when `wants` is set"""
        self.offered, self.last_offer, self.wants = packed, last, False

    def _refresh(self):
        self.frame = self.memory.unpack(self.offered)
        self.offered = None
        self.ending = self.last_offer
        self.wants = not self.ending
        planes, seen = self.memory.planes()
        self.view.set_memory(planes, seen)
        count = F.avg_pool2d(self.memory.count[None, None], SQUARE, ceil_mode=True)
        self.frames_at = count[0, 0].cpu().numpy()
        self.last_refresh = self.clock.now()
        return seen

    # ---------------------------------------------------------------- per point of a track
    def _averaged(self, points):
        """frames averaged at each point"""
        P = np.asarray(points, float).reshape(-1, 2)
        i, j = np.floor(P[:, 1] / SQUARE).astype(int), np.floor(P[:, 0] / SQUARE).astype(int)
        ok = (i >= 0) & (j >= 0) & (i < self.frames_at.shape[0]) & (j < self.frames_at.shape[1])
        out = np.zeros(len(P), np.float32)
        out[ok] = self.frames_at[i[ok], j[ok]]
        return out

    def _side(self, t):
        """the track's per-point state, brought to its present length"""
        side = self.sides.setdefault(t.id, _Side())
        n, m = len(t.points), len(side.frames)
        if m > n:
            side.frames, side.changed = side.frames[:n], side.changed[:n]
        elif m < n:
            side.frames = np.r_[side.frames, self._averaged(t.points[m:])].astype(np.float32)
            side.changed = np.r_[side.changed, np.full(n - m, self.clock.now())]
        return side

    def _cut(self, track, a, b, tail, keep_head):
        """the tracer has taken points a..b of a track back; what follows them is the track `tail` now"""
        side = self.sides.get(track)
        if side is None:
            return
        side.version += 1
        frames, changed = side.frames, side.changed
        if tail is not None:
            new = self.sides[tail] = _Side()
            new.frames, new.changed = frames[b + 1:].copy(), changed[b + 1:].copy()
        if keep_head:
            side.frames, side.changed = frames[:a].copy(), changed[:a].copy()
        else:
            self.sides.pop(track)

    # ---------------------------------------------------------------- a new round of work
    def _schedule(self, seen):
        """what the new average calls for"""
        s, tr, now = self.s, self.tracer, self.clock.now()
        tr.round += 1
        self.rounds.append(dict(frame=self.frame))
        inside = seen.float()
        pool = lambda a: F.avg_pool2d(a[None, None], s.tile, ceil_mode=True)
        share = pool(inside)
        frames = (pool(self.memory.count * inside) / share.clamp(min=1e-6))[0, 0].cpu().numpy()
        share = share[0, 0].cpu().numpy()
        due = np.zeros(frames.shape, bool)
        for i, j in zip(*np.nonzero((share > 0.05) & (frames >= self.settings.tracer.start_kept))):
            was, f = self.seeded.get((i, j)), frames[i, j]
            due[i, j] = (was is None or (was < s.cap and f >= s.again * was) or (self.ending and f > 1.05 * was)
                         or (f >= 1.25 * was and now - self.seeded_when.get((i, j), 0) >= 10.0))
        if due.any() and (self.ending or now - self.last_seeding >= s.seed_period_s):
            self.last_seeding = now
            for i, j in zip(*np.nonzero(due)):
                self.seeded[(i, j)], self.seeded_when[(i, j)] = float(frames[i, j]), now
            self._seed(due, seen)
            self._retry(due)
        self._schedule_checks()

    def _seed(self, due, seen):
        s, tr, view = self.s, self.tracer, self.view
        every = self.settings.tracer.seed_every
        ys, xs = np.nonzero(due)
        for i, j in zip(ys, xs):
            for a in range(j * s.tile // every, ((j + 1) * s.tile + every - 1) // every):
                for b in range(i * s.tile // every, ((i + 1) * s.tile + every - 1) // every):
                    tr.tried.pop((a, b), None)

        def waits_there(seed):
            i, j = int(seed["at"][1] // s.tile), int(seed["at"][0] // s.tile)
            return due[min(max(i, 0), due.shape[0] - 1), min(max(j, 0), due.shape[1] - 1)]

        tr.seeds = [it for it in tr.seeds if not waits_there(it[2])]        # the new search replaces what waits there
        heapq.heapify(tr.seeds)
        darkness, motion, _ = self.memory.maps()
        where = torch.zeros_like(seen)
        region = np.kron(due, np.ones((s.tile, s.tile), bool))[:view.H, :view.W]
        where[:view.H, :view.W] = seen[:view.H, :view.W] & torch.as_tensor(region, device=seen.device)
        box = (xs.min() * s.tile - 32, ys.min() * s.tile - 32, (xs.max() + 1) * s.tile + 32, (ys.max() + 1) * s.tile + 32)
        self.counts["seeded"] += tr.find_seeds(darkness, motion, where, box)

    def _retry(self, due):
        """loose ends in the parts that were seeded"""
        for t in self.tracer.tracks:
            if t.dead or t.active or t.end is None or t.end["kind"] not in ("free", "edge") or len(t.points) < 3 or t.retries >= self.settings.tracer.retries:
                continue
            i, j = int(t.points[-1][1] // self.s.tile), int(t.points[-1][0] // self.s.tile)
            if 0 <= i < due.shape[0] and 0 <= j < due.shape[1] and due[i, j]:
                t.retries += 1
                self.tracer.push_resume(t)

    def _schedule_checks(self):
        s = self.s
        for t in self.tracer.tracks:
            if t.dead or len(t.points) < 4 or t.id in self.checking:
                continue
            side = self._side(t)
            if not self.ending and side.frames.min() >= s.cap:
                continue
            now = self._averaged(t.points)
            due = (now >= s.again * side.frames) & (side.frames < s.cap)
            if self.ending:
                due |= now > 1.05 * side.frames
            if t.active:
                due[max(len(due) - 14, 0):] = False
            if not due.any():
                continue
            idx = np.flatnonzero(due)
            ask = idx[idx % s.check_every == 0]
            if len(ask) < 2:
                ask = np.unique(np.r_[idx[0], idx[-1]])
            if idx[-1] not in ask and idx[-1] - ask[-1] >= 2:
                ask = np.r_[ask, idx[-1]]
            self.checks.append(dict(track=t.id, ask=ask.astype(int), span=(int(idx[0]), int(idx[-1])), round=self.tracer.round, version=side.version))
            self.checking.add(t.id)

    # ---------------------------------------------------------------- the answers of a check
    def _apply_check(self, check, answers):
        s, tr = self.s, self.tracer
        t = tr.tracks[check["track"]]
        self.checking.discard(t.id)
        self.counts["checked"] += len(answers)
        if t.dead:
            return
        side = self._side(t)
        if side.version != check["version"]:                       # cut meanwhile
            return
        n = len(t.points)
        ok = check["ask"] < (n - 14 if t.active else n)
        if not ok.any():
            return
        idx, answers = check["ask"][ok], [q for q, k in zip(answers, ok) if k]
        t.even()
        on, off = np.array([q.on for q in answers]), np.array([q.offset for q in answers])
        bad = (on < s.check_gone) | (np.hypot(off[:, 0], off[:, 1]) > np.maximum(3.0, 1.5 * t.radii()[idx]))
        self.counts["bad_checks"] += int(bad.sum())
        if self.on_check is not None:
            self.on_check(t.id, np.asarray(t.points, float)[idx].copy(), answers, bad)
        for k, i in enumerate(idx):
            q = answers[k]
            t.junction[i], t.crossing[i], t.junction_at[i] = q.junction, q.crossing, t.points[i] + q.junction_at
            t.rechecked[i], t.checks[i] = float(on[k]), int(t.checks[i]) + 1
        if not bad.all():
            self._move(t, side, idx[~bad], off[~bad], np.array([q.diameter for q in answers])[~bad], check["span"])
        for a, b in reversed(self._gone_stretches(idx, bad, n)):
            points = np.asarray(t.points, float)[a:b + 1].copy()
            if tr.retract(t, a, b, why="check"):
                self.taken_back.append((self.clock.now(), points))
                self.counts["taken_back_points"] += b - a + 1
            if t.dead:
                break

    def _move(self, t, side, idx, off, diameter, span):
        """the line onto the centreline seen now, between the checked points idx"""
        tr = self.tracer
        if len(idx) >= 3:                                          # a median of three along the track
            before, after = np.vstack([off[:1], off[:-1]]), np.vstack([off[1:], off[-1:]])
            off = np.median(np.stack([before, off, after]), axis=0)
        where = idx
        if len(idx) >= 2:
            where = np.arange(max(span[0], idx[0]), min(span[1], len(t.points) - 1, idx[-1]) + 1)
        dx, dy = np.interp(where, idx, off[:, 0]), np.interp(where, idx, off[:, 1])
        size = np.hypot(dx, dy)
        less = np.minimum(1.0, self.s.check_move / np.maximum(size, 1e-9))
        move = size > 0.3
        if move.any():
            before, radii = np.asarray(t.points, float).copy(), t.radii()
            for k in np.flatnonzero(move):
                t.points[where[k]] = t.points[where[k]] + np.array([dx[k] * less[k], dy[k] * less[k]])
            side.changed[where[move]] = self.clock.now()
            tr.grid.drop(t.id, before, 0)
            tr.grid.add_track(t)
            a, b = max(where[0] - 1, 0), where[-1] + 2
            tr.rub_out(before[a:b], radii[a:b], own=t.id)
            self.counts["moved_points"] += int(move.sum())
        new = np.interp(where, idx, diameter)
        for k, i in enumerate(where):
            t.diameter[i] = 0.5 * t.diameter[i] + 0.5 * float(new[k])
            t.radius[i] = max(0.5 * t.diameter[i] / NET_UM_PER_PX, 0.75)
        side.frames[where] = self._averaged(np.asarray(t.points, float)[where])

    @staticmethod
    def _gone_stretches(idx, bad, n):
        """(first, last) point of every stretch where two or more checks in a row were bad"""
        out, k, last = [], 0, len(idx) - 1
        while k <= last:
            if not bad[k]:
                k += 1
                continue
            e = k
            while e < last and bad[e + 1]:
                e += 1
            if e > k:
                a = 0 if k == 0 and idx[0] <= 3 else (idx[k - 1] + idx[k]) // 2 + 1 if k > 0 else idx[k]
                b = n - 1 if e == last and idx[-1] >= n - 4 else (idx[e] + idx[e + 1]) // 2 - 1 if e < last else idx[e]
                out.append((a, b))
            k = e + 1
        return out

    # ---------------------------------------------------------------- one round
    def step(self):
        """"waiting" (for a first average), "idle" (caught up), "asked" (a call of the network is under way) or "done\""""
        if self.finished:
            return "done"
        if not self.started:
            if self.offered is None:
                self.clock.sleep(0.002)
                return "waiting"
            seen = self._refresh()
            if self.memory.kept < self.settings.tracer.start_kept:
                self.finished = self.ending                        # never enough frames: no network
                self.clock.sleep(0.002)
                return "done" if self.finished else "waiting"
            self.started = True
            self._schedule(seen)
        elif self.offered is not None and not self.ending and (self.clock.now() - self.last_refresh >= self.s.refresh_s or self.last_offer):
            self._schedule(self._refresh())
        g, tr = self.group, self.tracer
        if self.asked[g] is not None:
            self._collect(g)
        tr.fill()
        for j in tr.jobs:
            j.setdefault("group", g)
        mine = [j for j in tr.jobs if j["group"] == g]
        self.group = 1 - g
        if not tr.jobs and self.asked == [None, None] and not self.checks:
            if self.ending:
                self.finished = True
                return "done"
            self._update()
            self.clock.sleep(0.003)
            return "idle"
        checks = self._take_checks(mine)
        if mine or checks:
            self._ask(g, mine, checks)
            self.clock.called()
        self._update()
        return "asked"

    def _take_checks(self, mine):
        """checks that fit beside the heads' questions and their flow readings in this call"""
        s, tr, out = self.s, self.tracer, []
        room = min(s.check_rows if mine else s.batch_rows, s.batch_rows - 2 * len(mine))
        while self.checks and room > 0:
            check = self.checks[0]
            if tr.tracks[check["track"]].dead:
                self.checks.popleft()
                self.checking.discard(check["track"])
                continue
            now, rest = check["ask"][:room], check["ask"][room:]
            out.append(dict(check, ask=now))
            room -= len(now)
            if len(rest):
                check["ask"] = rest
                break
            self.checks.popleft()
        return out

    def _ask(self, g, mine, checks):
        tr = self.tracer
        heads = [(j["asks"][0][0], j["asks"][0][1], j["asks"][1], j["asks"][2]) for j in mine]
        rows = heads + heads                                       # every place twice: for the course, and for the flow
        for check in checks:
            t = tr.tracks[check["track"]]
            for i in check["ask"]:
                i = int(min(i, len(t.points) - 1))
                u = t.tangent(i)
                d = t.diameter[min(i, len(t.diameter) - 1)] if t.diameter else 6.5
                rows.append((float(t.points[i][0]), float(t.points[i][1]), float(np.arctan2(u[1], u[0])), tr.zoom_for(d)))
        x, y, h, z = (list(c) for c in zip(*rows))
        flow = np.zeros(len(rows), bool)
        flow[len(mine):2 * len(mine)] = True
        self.asked[g] = (self.view.ask(x, y, h, z, flow), mine, heads, checks)

    def _collect(self, g):
        asked, jobs, heads, checks = self.asked[g]
        self.asked[g] = None
        answers = self.view.collect(asked)
        n = len(jobs)
        if n:
            x, y, h, _ = zip(*heads)
            q = answers[n:2 * n]
            self.flow.add(np.array(x), np.array(y), np.array(h), np.array([a.along for a in q]), np.array([a.speed for a in q]))
        self.tracer.advance(jobs, answers[:n])
        k = 2 * n
        for check in checks:
            m = len(check["ask"])
            self._apply_check(check, answers[k:k + m])
            k += m

    # ---------------------------------------------------------------- what others see
    def caught_up_to(self):
        """the newest frame whose average has been worked through completely, or None"""
        rounds = [j["round"] for j in self.tracer.jobs] + [it[2].get("round", 0) for it in self.tracer.queue + self.tracer.seeds] + [c["round"] for c in self.checks]
        rounds += [c["round"] for a in self.asked if a is not None for c in a[3]]
        done = min(rounds) - 1 if rounds else self.tracer.round
        return self.rounds[done]["frame"] if done > 0 else None

    def _update(self):
        """done whether or not anybody listens: looking also notes how many frames new points were traced on, and a network
        must not depend on being watched"""
        now = self.clock.now()
        if now - self.last_update < self.s.snapshot_s:
            return
        self.last_update = now
        update = self.look(now)
        if self.on_update is not None:
            self.on_update(update)

    def look(self, now=None):
        """the network as it is at this moment (update.Update)"""
        from .update import Update
        now = self.clock.now() if now is None else now
        tr = self.tracer
        if now - self.last_prune >= self.s.prune_every_s:
            self.last_prune = now
            self.hidden = lines_to_leave_out(tr.tracks, self.settings.prune, keep={t.id for t in tr.tracks if t.active})
        lines, fresh, ids = [], [], []
        for t in alive(tr.tracks):
            if t.id in self.hidden:
                continue
            lines.append(np.asarray(t.points, np.float32))
            fresh.append(self._side(t).changed >= now - self.s.fresh_s)
            ids.append(t.id)
        gone = [P.astype(np.float32) for when, P in self.taken_back if when >= now - self.s.fresh_s and len(P) >= 2]
        return Update(time=now, frame=self.frame, caught_up_to=self.caught_up_to(), lines=lines, ids=ids, fresh=fresh, taken_back=gone,
                      heads=[(float(j["asks"][0][0]), float(j["asks"][0][1])) for j in tr.jobs])

    def network(self):
        """(tracks, crossings, pruned ids) of the finished network: flow given, lines that do not earn their place left out"""
        tracks, crossings = self.tracer.result()
        self.flow.give(tracks)
        tracks = alive(tracks)
        gone = lines_to_leave_out(tracks, self.settings.prune)
        kept, crossings = without(tracks, crossings, gone)
        return kept, crossings, gone

"""Pruning: which of the traced lines are not worth keeping. One stage, which `PruneSettings.on` switches.

`lines_to_leave_out(tracks, settings.prune, keep)` gives the ids of the tracks to leave out; `keep` holds ids that may not
go, because a head is drawing them. The loop asks it every few seconds for what it shows, and once more at the end for the
finished network; nothing else in the package knows how it decides.

**The rule.** From the confidence along a whole line, its length, and how it is attached, fitted rules give the
probability p that the line as a whole is right. A line of length L that nothing else hangs on stays only while

    (2 p - 1) L  >  5 px + 5 px for every vessel it is attached to

that is, while the length that is probably right outweighs the length that is probably wrong by more than a small cost.
Removing a line can leave another one with nothing attached, so this is repeated until nothing changes.

**No wide vessel is left bare.** A wide vessel is often traced as several short lines, each of which looks doubtful. Of
the lines that would go, those read as 80 um or wider come back, longest first, where nothing that stays lies beside
more than half of their length. Of several traces of one stretch, one comes back.
"""
import numpy as np
from scipy.spatial import cKDTree

from .confidence import alive, confidence, group_median, group_quantile, path_length
from .settings import NET_UM_PER_PX, PruneSettings
from .trees import load_rules

PARTNERS = ("twin", "join", "joined")        # the same vessel goes on in that track
ATTACHED = ("branch", "junction")            # it begins or ends on that track


# -------------------------------------------------------------------- how likely a whole line is right
def _links(tracks):
    """what hangs on each track; which tracks are the same vessel as it; and the vessel each belongs to"""
    ids = {t.id for t in tracks}
    hanging, same = {i: set() for i in ids}, {i: set() for i in ids}
    for t in tracks:
        for e in (t.start or {}, t.end or {}):
            o = e.get("track")
            if o not in ids or o == t.id:
                continue
            if e["kind"] in ATTACHED:
                hanging[o].add(t.id)
            elif e["kind"] in PARTNERS:
                same[t.id].add(o)
                same[o].add(t.id)
    vessel, n = {}, 0
    for i in ids:
        if i in vessel:
            continue
        todo, vessel[i] = [i], n
        while todo:
            for k in same[todo.pop()]:
                if k not in vessel:
                    vessel[k] = n
                    todo.append(k)
        n += 1
    return hanging, same, vessel


def _ends(t):
    """(how many ends are attached to another vessel, how many are loose)"""
    s, e = t.start or {}, t.end or {}
    attached = (s.get("kind") == "branch") + (e.get("kind") == "junction")
    partner = (s.get("kind") in ("twin", "joined") and s.get("track") is not None) + (e.get("kind") in ("join", "joined") and e.get("track") is not None)
    return attached, 2 - attached - partner


def _beside(P, R, T, owner, length, same):
    """for every point: does it lie outside every other vessel's ribbon; and does it lie inside a longer track's ribbon,
    running the same way. The tracks of one vessel do not count against each other."""
    n_id = int(owner.max()) + 1
    partner = np.array(sorted({a * n_id + b for a in same for b in same[a]}), np.int64)
    outside, doubled = np.ones(len(P), bool), np.zeros(len(P), bool)
    bands = []                                                  # points of like radius are searched together, only as far as needed
    for lo, hi in zip((0.0, 2.5, 4.0, 6.0, 9.0, 14.0), (2.5, 4.0, 6.0, 9.0, 14.0, np.inf)):
        k = np.flatnonzero((R >= lo) & (R < hi))
        if len(k):
            bands.append((k, cKDTree(P[k]), float(R[k].max())))
    for kq, tree_q, rq in bands:
        for kp, tree_p, rp in bands:
            pairs = tree_p.sparse_distance_matrix(tree_q, rp + rq + 1.0, output_type="ndarray")
            if not len(pairs):
                continue
            i, q = kp[pairs["i"]].astype(np.int64), kq[pairs["j"]].astype(np.int64)
            ok = owner[q] != owner[i]
            if len(partner):
                ok &= ~np.isin(owner[i] * n_id + owner[q], partner)
            i, q = i[ok], q[ok]
            d = np.linalg.norm(P[q] - P[i], axis=1)
            outside[i[d <= R[q] + 1.0]] = False
            parallel = np.abs(np.sum(T[q] * T[i], axis=1)) >= 0.8
            doubled[i[(d <= np.maximum(R[i], R[q]) + 1.0) & parallel & (length[owner[q]] > length[owner[i]])]] = True
    return outside, doubled


def line_probability(tracks, confidence_of):
    """track id -> the probability that the track as a whole is right"""
    tracks = alive(tracks)
    if not tracks:
        return {}
    hanging, same, vessel = _links(tracks)
    P, R, T, owner = [], [], [], []
    for t in tracks:
        p = np.asarray(t.points, float)
        P.append(p)
        R.append(t.radii())
        T.append(_tangents(p))
        owner.append(np.full(len(p), t.id))
    n = np.array([len(p) for p in P], np.int64)
    length = np.zeros(max(t.id for t in tracks) + 1)
    for t, p in zip(tracks, P):
        length[t.id] = path_length(p)
    vessel_length = {}
    for t in tracks:
        vessel_length[vessel[t.id]] = vessel_length.get(vessel[t.id], 0.0) + length[t.id]
    P, R, T, owner = np.vstack(P), np.concatenate(R), np.vstack(T), np.concatenate(owner).astype(np.int64)
    outside, doubled = _beside(P, R, T, owner, length, same)
    step = np.r_[np.linalg.norm(np.diff(P, axis=0), axis=1), 0.0]
    within = np.r_[owner[1:] == owner[:-1], False]
    own_length = np.bincount(owner, weights=step * (within & outside & np.r_[outside[1:], False]), minlength=len(length))
    doubled_share = np.bincount(owner, weights=doubled.astype(float), minlength=len(length))
    radius = group_median(R, n)
    read = [t.diameter[:k] or [6.5] for t, k in zip(tracks, n)]             # (a track being drawn has points not read yet)
    diameter = group_median(np.concatenate(read), np.array([len(d) for d in read], np.int64))
    conf = [np.asarray(confidence_of[t.id], float) for t in tracks]
    low = group_quantile(np.concatenate(conf), np.array([len(c) for c in conf], np.int64), 0.2)
    X = []
    for k, t in enumerate(tracks):
        L, (attached, loose) = length[t.id], _ends(t)
        X.append([np.log1p(L), float(np.log((L + 1.0) / max(float(radius[k]), 0.75))), float(conf[k].mean()), float(conf[k].min()),
                  float(low[k]), float(doubled_share[t.id] / max(n[k], 1)), np.log1p(own_length[t.id]), float(attached), float(loose),
                  np.log1p(len(hanging[t.id])), np.log1p(vessel_length[vessel[t.id]]), float(np.log(max(diameter[k], 1.0)))])
    p = load_rules()["line"].probability(np.asarray(X, np.float32))
    return dict(zip([t.id for t in tracks], p.tolist()))


def unworthy(tracks, p, settings=None, keep=(), rounds=50):
    """the ids of the lines that do not earn their place, by the rule alone"""
    s = settings or PruneSettings()
    T = {t.id: t for t in alive(tracks)}
    length = {i: path_length(np.asarray(t.points, float)) for i, t in T.items()}
    hanging, _, _ = _links(list(T.values()))
    gone = set()

    def worth(i):
        t = T[i]
        attached = sum(1 for e in (t.start or {}, t.end or {}) if e.get("kind") in ATTACHED and e.get("track") not in gone)
        return (2.0 * p.get(i, 1.0) - 1.0) * length[i] - s.per_line - s.per_junction * attached

    def in_the_middle(i):
        """the same vessel runs on at both ends"""
        t = T[i]
        return sum(1 for e in (t.start or {}, t.end or {}) if e.get("kind") in PARTNERS and e.get("track") in T and e["track"] not in gone) >= 2

    for _ in range(rounds):
        worst = [i for i in T if i not in gone and i not in keep and not hanging[i] - gone and not in_the_middle(i) and worth(i) < 0]
        if not worst:
            break
        gone.update(worst)
    return gone


def wide_left_bare(tracks, gone, settings=None):
    """of the lines in `gone`, those to keep after all so that no wide vessel is left without a line"""
    s = settings or PruneSettings()
    if s.spare_um <= 0 or not gone:
        return set()
    P, width = {}, {}
    for t in alive(tracks):
        P[t.id] = np.asarray(t.points, float)
        width[t.id] = float(np.median(t.diameter)) if len(t.diameter) else 0.0
    back = [(path_length(P[i]), i) for i in P if i in gone and width[i] >= s.spare_um]
    back = sorted((c for c in back if c[0] >= s.spare_min_px), key=lambda c: -c[0])
    if not back:
        return set()

    def dense(i):
        """a point about every px, the direction there, and the radius"""
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[i], axis=0), axis=1))]
        at = np.linspace(0, arc[-1], max(2, int(np.ceil(arc[-1])) + 1))
        Q = P[i][:1] if arc[-1] < 1e-6 else np.stack([np.interp(at, arc, P[i][:, k]) for k in (0, 1)], 1)
        return Q, _tangents(Q), np.full(len(Q), max(1.0, 0.5 * width[i] / NET_UM_PER_PX))

    def beside(Q, T, r, other):
        """for each point: a point of `other` lies within the wider one's ribbon across and 2.5 px along, running the same way"""
        X, TX, rx, tree = other
        near = tree.query_ball_point(Q, float(max(r.max(), rx.max())) + 3)
        n = np.array([len(a) for a in near], int)
        out = np.zeros(len(Q), bool)
        if not n.sum():
            return out
        i, q = np.repeat(np.arange(len(Q)), n), np.concatenate([np.asarray(a, int) for a in near if len(a)])
        v, u = X[q] - Q[i], TX[q]
        ok = ((np.abs((v * u).sum(1)) <= 2.5) & (np.abs(v[:, 0] * u[:, 1] - v[:, 1] * u[:, 0]) <= np.maximum(r[i], rx[q]) * 0.9 + 1)
              & (np.abs((u * T[i]).sum(1)) >= 0.8))
        np.logical_or.at(out, i, ok)
        return out

    others = [dense(i) for i in P if i not in gone and width[i] >= 0.5 * s.spare_um]
    if others:
        Q, T, r = (np.concatenate([o[k] for o in others]) for k in range(3))
        others = [(Q, T, r, cKDTree(Q))]
    spared = set()
    for _, i in back:
        Q, T, r = dense(i)
        covered = np.zeros(len(Q), bool)
        for other in others:
            covered |= beside(Q, T, r, other)
            if covered.mean() > 1 - s.spare_share:
                break
        else:
            spared.add(i)
            others.append((Q, T, r, cKDTree(Q)))
    return spared


def _tangents(P):
    """unit direction at every point"""
    d = np.gradient(P, axis=0) if len(P) >= 2 else np.zeros_like(P)
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)


# -------------------------------------------------------------------- the stage
def lines_to_leave_out(tracks, settings=None, keep=()):
    s = settings or PruneSettings()
    if not s.on:
        return set()
    gone = unworthy(tracks, line_probability(tracks, confidence(tracks)), s, keep)
    return gone - wide_left_bare(tracks, gone, s)


def without(tracks, crossings, gone):
    """(tracks, crossings) with the tracks in `gone` left out; what was attached to them has a loose end"""
    kept = []
    for t in alive(tracks):
        if t.id in gone:
            continue
        t = t.copy()
        if t.start.get("track") in gone:
            t.start = dict(kind="open", why="cut")
        if t.end.get("track") in gone:
            t.end = dict(kind="free", why="cut")
        kept.append(t)
    ids = {t.id for t in kept}
    return kept, [dict(x) for x in crossings if x["a"] in ids and x["b"] in ids]

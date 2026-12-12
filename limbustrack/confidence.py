"""How sure we can be of each piece of line, and which lines do not earn their place.

**Confidence.** Every track is cut into stretches of about 20 px. From what the tracer read along a stretch (how sure the
way ahead was, the on-vessel output then and at later checks, the width, the length of the track, ...) fitted rules give
the probability that the stretch is right: on a vessel, along it, and not a second trace of one.

**Pruning.** From the confidence along a whole track, its length, and how it is attached, a second set of rules gives the
probability p that the track as a whole is right. A track of length L that nothing else hangs on stays only while

    (2 p - 1) L  >  5 px + 5 px for every vessel it is attached to

that is, while the length that is probably right outweighs the length that is probably wrong by more than a small cost.
Removing a track can leave another one with nothing attached, so this is repeated until nothing changes.
"""
import numpy as np
from scipy.spatial import cKDTree

from .network import NET_UM_PER_PX
from .settings import PruneSettings
from .trees import load_rules

STRETCH = 20.0
KEPT = 1000.0             # the rules expect 'frames averaged when traced'; the live tracker they were fitted with always said 1000
PARTNERS = ("twin", "join", "joined")
ATTACHED = ("branch", "junction")


def path_length(P):
    return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()) if len(P) > 1 else 0.0


def alive(tracks):
    return [t for t in tracks if not t.dead and len(t.points) >= 2]


# -------------------------------------------------------------------- medians and quantiles of many groups at once
def _sorted_groups(v, count):
    return v[np.lexsort((v, np.repeat(np.arange(len(count)), count)))]


def group_median(v, count):
    """the median of each run of `count[i]` entries of v"""
    v, start = np.asarray(v, np.float64), np.r_[0, np.cumsum(count)[:-1]]
    s, half = _sorted_groups(v, count), count // 2
    return np.where(count % 2 == 1, s[start + half], (s[start + np.maximum(half - 1, 0)] + s[start + half]) / 2.0)


def group_quantile(v, count, q):
    """numpy.quantile (linear) of each run of `count[i]` entries of v"""
    v, start = np.asarray(v, np.float64), np.r_[0, np.cumsum(count)[:-1]]
    s, at = _sorted_groups(v, count), (count - 1) * np.float64(q)
    low, last = np.floor(at), at >= count - 1
    i = np.where(last, count - 1, low).astype(np.int64)
    a, b = s[start + i], s[start + np.where(last, count - 1, low + 1).astype(np.int64)]
    g = at - np.where(last, -1.0, low)
    return np.where(g >= 0.5, b - (b - a) * (1 - g), a + (b - a) * g)


# -------------------------------------------------------------------- confidence
def stretch_readings(tracks):
    """(for every point: its track's id and the row of its stretch), and one row of readings per stretch, in the order
    the rules expect"""
    tracks = alive(tracks)
    if not tracks:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros((0, 13), np.float32)
    n = [len(t.points) for t in tracks]
    P = np.vstack([np.asarray(t.points, np.float64) for t in tracks])
    owner, first = np.repeat(np.arange(len(tracks)), n), np.r_[0, np.cumsum(n)[:-1]]

    def column(name, missing):
        out = []
        for t, k in zip(tracks, n):
            v = np.asarray(getattr(t, name), float)[:k]
            out.append(np.full(k, missing, float) if not len(v) else np.r_[v, np.full(k - len(v), v[-1])])
        return np.concatenate(out)

    ahead, on, rechecked = column("ahead", 0.0), column("on", np.nan), column("rechecked", -1.0)
    checks, diameter, junction = column("checks", 0), column("diameter", 6.5), column("junction", 0.0)
    crossing, along = column("crossing", 0.0), column("along", 0.0)
    step = np.r_[0.0, np.linalg.norm(np.diff(P, axis=0), axis=1)]
    step[first] = 0.0
    arc = np.cumsum(step)
    arc -= np.repeat(arc[first], n)
    length = np.repeat(np.add.reduceat(step, first), n)
    pieces = np.maximum(1, np.round(length / STRETCH))
    piece = np.minimum((arc / np.maximum(length, 1e-9) * pieces).astype(np.int64), (pieces - 1).astype(np.int64))
    key = owner * 100000 + piece
    new = np.r_[True, key[1:] != key[:-1]]
    row, start = np.cumsum(new) - 1, np.flatnonzero(new)
    count = np.diff(np.r_[start, len(P)])

    total = lambda v: np.add.reduceat(v, start)
    mean = lambda v: total(v) / count
    on_known = np.isfinite(on)
    known = total(on_known.astype(float))
    on_mean = np.where(known > 0, total(np.where(on_known, on, 0.0)) / np.maximum(known, 1), np.nan)
    on_min = np.minimum.reduceat(np.where(on_known, on, np.inf), start)
    read = ahead > 0
    n_read = total(read.astype(float))
    ahead_mean = np.where(n_read > 0, total(np.where(read, ahead, 0.0)) / np.maximum(n_read, 1), mean(ahead))
    checked = rechecked >= 0
    n_checked = total(checked.astype(float))
    check_mean = np.where(n_checked > 0, total(np.where(checked, rechecked, 0.0)) / np.maximum(n_checked, 1), np.nan)
    loose = np.array([float((t.end or {}).get("kind") in ("free", "edge", "maxlen", None)) for t in tracks])[owner[start]]
    X = np.stack([ahead_mean, np.where(np.isfinite(on_min), on_min, np.nan), on_mean, check_mean, n_checked / count, mean(checks),
                  np.full(len(start), np.log1p(KEPT)), np.log(np.maximum(group_median(diameter, count), 1.0)), np.log1p(length[start]),
                  loose, np.maximum.reduceat(junction, start), np.maximum.reduceat(crossing, start), mean(along)], 1).astype(np.float32)
    return np.array([t.id for t in tracks])[owner], row, X


def confidence(tracks):
    """track id -> the probability, at each of its points, that the line is right there"""
    ids, row, X = stretch_readings(tracks)
    if not len(X):
        return {}
    p = load_rules()["confidence"].probability(X).astype(np.float32)[row]
    cut = np.flatnonzero(np.diff(ids) != 0) + 1
    return {int(ids[a]): p[a:b] for a, b in zip(np.r_[0, cut], np.r_[cut, len(ids)])}


# -------------------------------------------------------------------- whole tracks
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
        tangent = np.gradient(p, axis=0)
        P.append(p)
        R.append(t.radii())
        T.append(tangent / np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9))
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


def lines_to_prune(tracks, p, settings=None, keep=(), rounds=50):
    """the ids of the tracks that do not earn their place. keep: ids that may not go (a head is drawing them)"""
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

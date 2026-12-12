"""How sure we can be of each piece of line.

Every track is cut into stretches of about 20 px. From what the tracer read along a stretch (how sure the way ahead was,
the on-vessel output then and at later checks, the width, the length of the track, ...) fitted rules give the probability
that the stretch is right: on a vessel, along it, and not a second trace of one.
"""
import numpy as np

from .settings import NET_UM_PER_PX
from .trees import load_rules

STRETCH = 20.0
KEPT = 1000.0             # the rules expect 'frames averaged when traced'; the live tracker they were fitted with always said 1000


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

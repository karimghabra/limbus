"""From traced lines to a network: where lines are attached to one another, which of those places are meeting places of
vessels, and which vessel runs on through them.

`connect(tracks, crossings)` returns a `Network`. The steps, in order:

 1. a loose end inside another vessel's ribbon is attached to it;
 2. a line that hangs on others and hardly leaves their ribbons is one of them traced twice, or a scrap: it goes;
 3. a line that ends on a vessel usually bends into it over its last steps: the meeting place is moved to where its own
    direction, before it entered the ribbon, meets the centreline;
 4. the meeting place moves to where the network's junction output put it, when several steps agree;
 5. an attachment the junction output does not support is none: the end becomes a loose end;
 6. two lines that end on one vessel from opposite sides, in line with each other, are one vessel crossing it;
 7. the lines are cut at the meeting places, joined end to end, and at every place the arms that run on most straight are
    taken as one vessel.
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from limbusmap import graphx, resolve

from .settings import GraphSettings
from .tracing import Grid, cross2, unit

LINKED = ("twin", "join", "joined")        # the same vessel goes on in that track
ATTACHED = ("branch", "junction")          # it begins or ends on that track


@dataclass
class Network:
    """What `connect` found, still in terms of tracks.

    edges      dict(a, b: keys of the places at its ends; path, radius; pieces: [(track id, first, last point)]; vessel)
    places     key -> (x, y)
    crossings  dict(at, a, b: track ids, how)
    tracks     id -> track, as they were after step 6
    """
    edges: list
    places: dict
    crossings: list
    tracks: dict
    table: dict                             # the same network as limbusmap's later steps read it


def leaving_direction(P, radius=0.0, over=12.0):
    """(unit direction of a path leaving its first point, the index it is measured from), outside a ribbon of `radius`"""
    P = np.asarray(P, float)
    if len(P) < 2:
        return np.array([1.0, 0.0]), 0
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    a = int(np.searchsorted(s, min(radius + 2.0, 0.5 * s[-1])))
    b = int(np.searchsorted(s, min(radius + 2.0 + over, s[-1])))
    a = min(a, len(P) - 2)
    b = max(min(b, len(P) - 1), a + 1)
    v = P[b] - P[a]
    return v / (np.linalg.norm(v) + 1e-9), a


def _radii(t):
    n = len(t.points)
    return np.asarray((list(t.radius) + [t.radius[-1]] * n)[:n])


def _ends(t):
    return t.start, t.end


def _forget_the_gone(T):
    """an end that points at a track that is no longer there is loose"""
    for t in T.values():
        if t.end is None or (t.end.get("track") is not None and t.end["track"] not in T):
            t.end = dict(kind="free", why=(t.end or {}).get("why", ""))
        if t.start["kind"] in ("branch",) + LINKED and t.start.get("track") is not None and t.start["track"] not in T:
            t.start = dict(kind="open", why=t.start.get("why", ""))


# -------------------------------------------------------------------- 1
def _attach_contacts(T, s):
    grid = Grid(cell=6.0)
    for t in T.values():
        grid.add_track(t)
    for t in T.values():
        if t.end["kind"] != "free":
            continue
        e, u, best = t.points[-1], unit(t.heading[min(len(t.heading), len(t.points)) - 1]), None
        for d, i, k in grid.near(e, 16.0):
            o = T.get(i)
            if o is None or i == t.id or k >= len(o.points):
                continue
            no = t.ignore.get(i)
            if (no is not None and no[0] <= k <= no[1]) or (t.start["kind"] == "twin" and t.start["track"] == i and k <= 6):
                continue
            if d > o.radius_at(k) + s.contact_reach:
                continue
            v = o.points[k] - e
            score = abs(cross2(v, u)) + (0 if v @ u > -1 else 5)
            if best is None or score < best[0]:
                best = (score, i, k)
        if best is not None:
            _, i, k = best
            t.points.append(T[i].points[k].copy())
            t.radius.append(t.radius[-1])
            t.diameter.append(t.diameter[-1])
            t.end = dict(kind="junction", track=i, index=k, how="contact")


# -------------------------------------------------------------------- 2
def _drop_scraps(T, s):
    def groups():
        """vessels as traced: tracks that are one another's continuation"""
        parent = {i: i for i in T}

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for t in T.values():
            for e in _ends(t):
                if e["kind"] in LINKED and e.get("track") in T:
                    parent[find(t.id)] = find(e["track"])
        members = {}
        for i in T:
            members.setdefault(find(i), []).append(i)
        return find, members

    changed = True
    while changed:
        changed = False
        find, members = groups()
        hanging_on = {}
        for t in T.values():
            for e in _ends(t):
                if e["kind"] in ATTACHED and e["track"] in T:
                    hanging_on.setdefault(find(e["track"]), set()).add(find(t.id))
        for g, ids in members.items():
            if hanging_on.get(g, set()) - {g}:
                continue
            held = [e for i in ids for e in _ends(T[i]) if e["kind"] in ATTACHED and e["track"] in T and find(e["track"]) != g]
            if not held:
                continue
            others, own, far = {e["track"] for e in held}, 0.0, 0.0
            for i in ids:
                P = np.asarray(T[i].points)
                step, outside, reach = np.linalg.norm(np.diff(P, axis=0), axis=1), np.ones(len(P), bool), 0.0
                for o in others:
                    r = _radii(T[o])
                    d, k = cKDTree(np.asarray(T[o].points)).query(P)
                    outside &= d > r[k] + 1.0
                    reach = max(reach, float((d - r[k]).max()))
                own += float(step[outside[1:] & outside[:-1]].sum())
                far = max(far, reach)
            loose = sum(e["kind"] in ("free", "edge", "maxlen", "open") for i in ids for e in _ends(T[i]))
            enough = own >= s.min_own
            if len(held) >= 2 and not loose:                        # a link between two vessels, or a loop that leaves one
                enough = enough and (len({find(o) for o in others}) > 1 or far >= 4.0)
            if not enough:
                for i in ids:
                    del T[i]
                changed = True
        _forget_the_gone(T)


# -------------------------------------------------------------------- 3
def _straighten_ends(T):
    for t in T.values():
        e = t.end
        if e["kind"] != "junction" or e["track"] not in T or e["track"] == t.id:
            continue
        o = T[e["track"]]
        O, r, P = np.asarray(o.points), _radii(o), np.asarray(t.points)
        here = min(int(e["index"]), len(O) - 1)
        d, i = cKDTree(O).query(P)
        outside = np.flatnonzero(d > r[i] + 1.0)
        if not len(outside) or outside[-1] >= len(P) - 1:
            continue
        last = int(outside[-1])
        if np.linalg.norm(np.diff(P[last:], axis=0), axis=1).sum() > 2.0 * float(r[here]) + 8.0:
            continue                                                # it ran inside the ribbon for long: left as traced
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:last + 1], axis=0), axis=1))]
        a = min(int(np.searchsorted(arc, max(arc[-1] - 8.0, 0.0))), last - 1)
        if a < 0:
            continue
        u = P[last] - P[a]
        n = np.linalg.norm(u)
        if n < 1e-6:
            continue
        u, best = u / n, None
        for k in range(max(int(e["index"]) - 20, 0), min(int(e["index"]) + 21, len(O))):
            v = O[k] - P[last]
            ahead, side = float(v @ u), abs(float(cross2(v, u)))
            if 0 < ahead <= 2 * float(r[here]) + 8 and side <= 2.0 and (best is None or side < best[0]):
                best = (side, k)
        if best is None:
            continue
        keep, k = last + 1, best[1]
        t.points = [np.asarray(q, float) for q in P[:keep]] + [O[k].copy()]
        for name in ("radius", "diameter"):
            v = getattr(t, name)
            setattr(t, name, (list(v) + [v[-1]] * (keep + 1))[:keep] + [v[min(keep - 1, len(v) - 1)]])
        t.end = dict(e, index=k)


# -------------------------------------------------------------------- 4 and 5
def _weigh_attachments(T, s):
    """how far the junction output supports each attachment (`junction` on the end), and its place moved to where that
    output says it is"""
    for t in T.values():
        for which, a in (("start", t.start), ("end", t.end)):
            if a["kind"] not in ATTACHED or a["track"] not in T or a["track"] == t.id:
                continue
            o, j = T[a["track"]], int(a["index"])
            n = len(t.junction)
            near_end = range(0, min(8, n)) if which == "start" else range(max(n - 8, 0), n)
            child = max([t.junction[i] for i in near_end] + [0.0])
            parent = max([o.junction[i] for i in range(max(j - 6, 0), min(j + 7, len(o.junction)))] + [0.0])
            a["junction"] = float(max(child, parent))
            O = np.asarray(o.points)
            arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(O, axis=0), axis=1))]
            j = min(j, len(O) - 1)
            lo, hi = int(np.searchsorted(arc, arc[j] - 25.0)), int(np.searchsorted(arc, arc[j] + 25.0))
            P = np.asarray(t.points) if which == "start" else np.asarray(t.points)[::-1]
            way, k0 = leaving_direction(P, float(o.radius_at(j)))
            near_end = range(0, min(10, n)) if which == "start" else range(max(n - 10, 0), n)
            votes = [o.junction_at[i] for i in range(lo, min(hi, len(o.junction))) if o.junction[i] >= s.junction_vote]
            votes += [t.junction_at[i] for i in near_end if t.junction[i] >= s.junction_vote]
            agree = []                                              # votes on the line's own way into the vessel
            for q in votes:
                v = np.asarray(q, float) - P[k0]
                along = float(v @ way)
                if along < 3.0 and abs(float(cross2(v, way))) <= 4.0 + 0.15 * abs(along):
                    agree.append(np.asarray(q, float))
            if len(agree) < 2:
                continue
            q = np.median(np.array(agree), axis=0)
            k = lo + int(np.linalg.norm(O[lo:hi + 1] - q, axis=1).argmin())
            if np.linalg.norm(O[k] - q) > 6.0:
                continue
            a["index"] = k
            t.points[-1 if which == "end" else 0] = O[k].copy()


def _release_weak(T, s):
    for t in T.values():
        for which, a in (("start", t.start), ("end", t.end)):
            kind = "branch" if which == "start" else "junction"
            if a["kind"] == kind and a["track"] in T and a["track"] != t.id and a.get("junction", 0.0) < s.junction_min:
                setattr(t, which, dict(kind="open" if which == "start" else "free", why="weak", was=a))


# -------------------------------------------------------------------- 6
def _pair_across(T, s):
    """(attachments left: track -> [dict(index, child, end)], crossings, (child, end) -> (key, place) of the pairs)"""
    attached = {}
    for t in T.values():
        if t.start["kind"] == "branch":
            attached.setdefault(t.start["track"], []).append(dict(index=int(t.start["index"]), child=t.id, end="start"))
        if t.end["kind"] == "junction":
            attached.setdefault(t.end["track"], []).append(dict(index=int(t.end["index"]), child=t.id, end="end"))
    A = [dict(q, on=i) for i, qs in attached.items() for q in qs]
    for q in A:
        o, t = T[q["on"]], T[q["child"]]
        i = min(q["index"], len(o.points) - 1)
        q["at"], q["r"], q["r_child"] = np.asarray(o.points[i], float), float(o.radius_at(i)), float(np.median(t.radius))
        q["path"] = np.asarray(t.points) if q["end"] == "start" else np.asarray(t.points)[::-1]
    found = []
    for x in range(len(A)):
        for y in range(x + 1, len(A)):
            a, b = A[x], A[y]
            if a["child"] in (b["child"], b["on"]) or b["child"] == a["on"]:
                continue
            r = max(a["r"], b["r"])
            if np.linalg.norm(a["at"] - b["at"]) > max(r, 2.0) + s.pair_gap:
                continue
            (da, ka), (db, kb) = leaving_direction(a["path"], r), leaving_direction(b["path"], r)
            angle = np.degrees(np.arccos(np.clip(-(da @ db), -1, 1)))
            if angle > s.pair_angle:
                continue
            v = b["path"][kb] - a["path"][ka]
            side, ra, rb = abs(cross2(v, da)), a["r_child"], b["r_child"]
            if v @ da > 0 or side > max(3.0, 0.8 * (ra + rb), s.pair_lateral * float(np.linalg.norm(v))) or max(ra, rb) / max(min(ra, rb), 0.5) > 2.5:
                continue
            found.append((angle + 5.0 * side, x, y))
    used, crossings, pairs = set(), [], {}
    for _, x, y in sorted(found):
        if x in used or y in used:
            continue
        used.update((x, y))
        a, b = A[x], A[y]
        middle, key = 0.5 * (a["at"] + b["at"]), ("x", len(crossings))
        for q in (a, b):
            pairs[(q["child"], q["end"])] = (key, middle)
        crossings.append(dict(at=middle.copy(), a=a["child"], b=a["on"], how="paired"))
    gone = {(A[k]["child"], A[k]["end"]) for k in used}
    return {i: [q for q in qs if (q["child"], q["end"]) not in gone] for i, qs in attached.items()}, crossings, pairs


# -------------------------------------------------------------------- 7
def _cut_into_pieces(T, attached, pairs, s):
    at, key_of, cuts = {}, {}, {}
    for i, qs in attached.items():
        o, n, where = T[i], len(T[i].points), []
        for q in sorted(qs, key=lambda q: q["index"]):
            k = int(np.clip(q["index"], 1, max(n - 2, 1)))
            if q["index"] >= n - 2 and o.end["kind"] in ("free", "edge", "maxlen"):
                k = n - 1
            if where and k - where[-1] <= 2:
                k = where[-1]
            else:
                where.append(k)
            key_of[(q["child"], q["end"])] = ("n", i, k)
            at[("n", i, k)] = o.points[k]
        cuts[i] = where

    def key_at(t, which):
        e, p, n = getattr(t, which), t.points[0 if which == "start" else -1], len(t.points)
        if (t.id, which) in pairs:
            key, place = pairs[(t.id, which)]
            at[key] = place
            return key
        if (t.id, which) in key_of:
            return key_of[(t.id, which)]
        if which == "start":
            key = ("s", min(t.id, e["track"])) if e["kind"] == "twin" else ("j", t.id, "start") if e["kind"] == "joined" else ("e", t.id, 0)
        else:
            if cuts.get(t.id) and cuts[t.id][-1] == n - 1:
                return "n", t.id, n - 1
            if e["kind"] == "join":
                key = ("j", e["track"], e["which"])
                at.setdefault(key, p)
                return key
            key = ("j", t.id, "end") if e["kind"] == "joined" else ("e", t.id, 1)
        at[key] = p
        return key

    pieces = []
    for t in T.values():
        P, r, n = np.asarray(t.points), _radii(t), len(t.points)
        first, last = key_at(t, "start"), key_at(t, "end")
        if first[0] == "x":
            P = np.vstack([at[first], P[1:]])
        if last[0] == "x":
            P = np.vstack([P[:-1], at[last]])
        inner = [i for i in cuts.get(t.id, []) if 0 < i < n - 1]
        where, keys = [0] + inner + [n - 1], [first] + [("n", t.id, i) for i in inner] + [last]
        for k in range(len(where) - 1):
            lo, hi = where[k], where[k + 1]
            if hi > lo:
                pieces.append(dict(a=keys[k], b=keys[k + 1], path=P[lo:hi + 1], r=r[lo:hi + 1], kind="edge", track=t.id, lo=lo, hi=hi))
    count = {}
    for q in pieces:
        for k in (q["a"], q["b"]):
            count[k] = count.get(k, 0) + 1
    stub = lambda q: ((count[q["a"]] == 1) + (count[q["b"]] == 1) == 1 and graphx.length(q["path"]) < s.min_dangle
                      and max(count[q["a"]], count[q["b"]]) >= 3)
    pieces = [q for q in pieces if not stub(q)]
    for k, q in enumerate(pieces):
        q["src"] = k
    return pieces, at


def _running_on(pieces, s):
    """(piece, piece, key, how well) of the arms that are one vessel running on through a meeting place"""
    meeting, out = {}, []
    for q in pieces:
        meeting.setdefault(q["a"], []).append((q, 0))
        meeting.setdefault(q["b"], []).append((q, 1))
    for key, ends in meeting.items():
        if len(ends) < 3:
            continue
        widest = max(float(np.median(q["r"][:8] if e == 0 else q["r"][-8:])) for q, e in ends)
        arms = []
        for q, e in ends:
            P, r = (q["path"], q["r"]) if e == 0 else (q["path"][::-1], q["r"][::-1])
            way, k = leaving_direction(P, widest)
            arms.append((q, way, float(np.median(r[k:k + 12])) if len(r) > k else float(r[-1])))
        left = list(range(len(arms)))
        while len(left) >= 2:
            best = None
            for n, x in enumerate(left):
                for y in left[n + 1:]:
                    (qx, dx, rx), (qy, dy, ry) = arms[x], arms[y]
                    turn = np.degrees(np.arccos(np.clip(-(dx @ dy), -1, 1)))
                    if turn > s.run_on_turn:
                        continue
                    cost = (turn / 35.0) ** 2 + abs(np.log(max(rx, .5) / max(ry, .5))) / 0.6 - 0.5 * (qx["track"] == qy["track"])
                    if best is None or cost < best[0]:
                        best = (cost, x, y)
            if best is None:
                break
            cost, x, y = best
            out.append((arms[x][0]["src"], arms[y][0]["src"], key, -cost))
            left = [k for k in left if k not in (x, y)]
            if len(left) < 2 or len(ends) < 4:
                break
    return out


def connect(tracks, crossings, settings=None):
    """tracks and crossings as Loop.network returns them -> Network"""
    s = settings or GraphSettings()
    T = {t.id: t.copy() for t in tracks if not t.dead and len(t.points) >= 2}
    _forget_the_gone(T)
    _attach_contacts(T, s)
    _drop_scraps(T, s)
    _straighten_ends(T)
    _weigh_attachments(T, s)
    _release_weak(T, s)
    attached, found, pairs = _pair_across(T, s)
    pieces, at = _cut_into_pieces(T, attached, pairs, s)
    found += [dict(at=np.asarray(x["at"], float), a=x["a"], b=x["b"], how=x["how"]) for x in crossings if x["a"] in T and x["b"] in T]
    state = dict(jumps=[], clusters=[], trunk_pairs=_running_on(pieces, s), tcontact={})
    table = [dict(p=x["at"], kind="crossing", z=0.0, jump=False, tracks=(x["a"], x["b"]), how=x["how"]) for x in found]
    R, _ = resolve.assemble(state, pieces, at, table)
    nodes, edges = R["nodes"], []
    for e, vessel in zip(R["export"], R["vessel_of_edge"]):
        path = np.vstack([nodes[e["u"]], np.asarray(e["xy"], float), nodes[e["vv"]]])
        r = np.asarray(e["r"], float)
        path, r = graphx.resample(path, np.r_[r[0], r, r[-1]])
        edges.append(dict(a=R["keys"][e["u"]], b=R["keys"][e["vv"]], path=path, radius=r, vessel=int(vessel),
                          pieces=[(pieces[k]["track"], pieces[k]["lo"], pieces[k]["hi"]) for k in e["src"]]))
    return Network(edges, {k: np.asarray(p, float) for k, p in zip(R["keys"], nodes)}, found, T, R)

"""Widths, flows and angles at the junctions: Murray's law with a stated exponent per vessel type, checked and (fit_widths) met.

The rule, at every bifurcation and every merge of three arms that are arterioles, venules, episcleral vessels or arcades between them:
    W_parent^g = W_1^g + W_2^g    (the parent is the arm that carries the whole flow: upstream at a bifurcation, downstream at a merge)
g is drawn per patient for arteries and for veins from ONE range, 2.6-3.4 (vsnet.V41 "exponents"). Measured on our own recordings: 3.1 (95 % 2.5-4.0)
over 44 clear junctions of two eyes, no proven difference between bifurcations and merges or by width; every measured place 2.5 (2.3-2.9), by a
reading that came out 0.4-0.5 low on synthetic eyes [tracker report, section 33.1]. Murray's 3 [Murray1926a]; flow grew as D^3.01 in
[MayrovitzRoy1983], as D^2.62 in one person's conjunctiva [Shahidi2010]. Human retina 2.59 arteries and 1.95 veins [Luo2017]: the first V4.1 used
those, and its veins read too low against the recordings.
Real junctions scatter about it (`scatter`, SD of log(W_parent / law), drawn per junction; V41 0.10: the recordings' parents scatter by 11 %, reading
error included). On the finished network the scatter is wider than the draw, for the solved flow moves the parents.
No vessel is narrowed by more than `least` (1.2 in V41): with more, and a strong pull of the widths towards the flow split, little-used vessels got
thinner in every pass until they ran dry of red cells and vanished from the picture.
Outside the rule: the capillary mesh (any junction whose parent is a capillary, or that is fed or drained by two capillaries) and arteriovenous
anastomoses. In living human capillaries the parent looks narrower than a daughter at 53 % of the junctions and very few follow the law
[Neriyanuri2023]: a capillary's width is about a red cell's whatever it carries. Their flows balance like everyone's.
Where a width is read: a vessel that continues through a junction has one width at the node itself (the lumen tapers over about three widths to
each side, vsnet._blend_calibres), so the law is read beyond that taper, as on a picture: the median width from 3 to 8 widths off the node, at
most 0.55 of the segment.

[Luo2017] doi:10.1167/iovs.17-21653  [Neriyanuri2023] doi:10.1371/journal.pone.0292962  [Murray1926a], [MayrovitzRoy1983], [Shahidi2010]: in
docs/synthetic_conjunctiva_anatomy.md"""
import math
import numpy as np

SCATTER = 0.06
CLASSES = ((0, 20), (20, 50), (50, 120), (120, 999))


def vessel_type(kind, anastomosis):
    return "AVA" if anastomosis else "cap" if kind == "capillary" else "A" if "arter" in kind else "V"


def arm(s, d, q, at_start):
    """Width (median beyond the taper) and direction (unit, leaving the node, over 1 to 3 widths) of an arm at one of its ends."""
    s, d, q = np.asarray(s, float), np.asarray(d, float), np.asarray(q, float)[:, :2]
    if not at_start:
        s, d, q = s[-1] - s[::-1], d[::-1], q[::-1]
    L = s[-1]; w = float(np.median(d)); a, b = min(3.0 * w, 0.45 * L), min(8.0 * w, 0.55 * L); m = (s >= a) & (s <= b)
    W = float(np.median(d[m])) if m.any() else float(np.interp(0.5 * L, s, d))
    p = [np.array([np.interp(min(x, 0.5 * L), s, q[:, i]) for i in (0, 1)]) for x in (1.0 * w, 3.0 * w)]
    t = p[1] - p[0] if np.hypot(*(p[1] - p[0])) > 1e-6 else p[1] - q[0]
    return W, t / max(float(np.hypot(*t)), 1e-9)


def best_angles(share, r1=None, r2=None):
    """Angles (degrees) of the larger and the smaller daughter from the parent's course that cost least for a flow share of the smaller one
    (minimum of pumping power and blood volume, cube-law widths) [Murray1926b, Zamir1978]."""
    q = float(np.clip(share, 1e-3, 0.5)); a, b = (1 - q) ** (1 / 3), q ** (1 / 3)
    f = lambda x, y: math.degrees(math.acos(float(np.clip((1 + x ** 4 - y ** 4) / (2 * x ** 2), -1, 1))))
    return f(a, b), f(b, a)


def junctions(edges, flow, gammas):
    """One record per node of three or more arms. edges: dicts with u, v, s, d, q, kind, meta["anastomosis"]; flow: signed flow per edge (u to v
    positive); gammas: {"A": .., "V": ..}. mismatch: |flow in - flow out| over the flow through."""
    at = {}
    for i, e in enumerate(edges):
        at.setdefault(e["u"], []).append((i, True, float(flow[i]) < 0)); at.setdefault(e["v"], []).append((i, False, float(flow[i]) >= 0))
    out = []
    for n in sorted(at):
        a = at[n]
        if len(a) < 3:
            continue
        Q = np.array([abs(float(flow[i])) for i, _, _ in a]); into = np.array([x[2] for x in a])
        r = dict(node=int(n), degree=len(a), mismatch=float(abs(Q[into].sum() - Q[~into].sum()) / max(Q[into].sum(), Q[~into].sum(), 1e-30)), rule=False)
        out.append(r)
        if len(a) != 3 or into.sum() not in (1, 2):
            continue
        bif = into.sum() == 1; p = int(np.flatnonzero(into if bif else ~into)[0]); c = [j for j in range(3) if j != p]
        A = [arm(edges[a[j][0]]["s"], edges[a[j][0]]["d"], edges[a[j][0]]["q"], a[j][1]) for j in range(3)]
        c.sort(key=lambda j: -A[j][0]); T = [vessel_type(edges[a[j][0]]["kind"], edges[a[j][0]]["meta"]["anastomosis"]) for j in (p, *c)]
        E_ = [a[j][0] for j in (p, *c)]; W = [A[j][0] for j in (p, *c)]; q = [float(Q[j]) for j in (p, *c)]
        g = float(gammas["A" if T[0] == "A" or (T[0] == "cap" and "A" in T) else "V"])
        law = (W[1] ** g + W[2] ** g) ** (1 / g); ang = [math.degrees(math.acos(float(np.clip(-A[p][1] @ A[j][1], -1, 1)))) for j in c]
        between = math.degrees(math.acos(float(np.clip(A[c[0]][1] @ A[c[1]][1], -1, 1))))
        r.update(type="bifurcation" if bif else "merge", kinds="+".join(T), edges=[int(x) for x in E_], width_um=[round(x, 2) for x in W], exponent=round(g, 3),
                 parent_over_law=round(W[0] / law, 4), flow_share=round(min(q[1:]) / max(sum(q[1:]), 1e-30), 4), flow_share_thinner=round(q[2] / max(sum(q[1:]), 1e-30), 4),
                 width_share=round(W[2] ** g / (W[1] ** g + W[2] ** g), 4), angles_deg=[round(x, 1) for x in ang], angle_between_deg=round(between, 1),
                 rule=bool(T[0] in "AV" and "AVA" not in T and sum(t == "cap" for t in T[1:]) < 2 and len({t for t in T if t != "cap"}) == 1))
    return out


def fit_widths(edges, flow, gammas, seed, pairs=(), scatter=SCATTER, floor_um=12.0, sd_change=(0.15, 0.08), sd_along=0.06, sd_flow=1.0, most=1.5, least=None, rounds=20):
    """The smallest change of widths that puts every junction of the rule on the law within its natural scatter (seed: a list; each junction has its own draw) and leans its split of widths
    towards its split of flow: log factors (E, 2) for the two ends of every edge (0 for capillaries and arteriovenous anastomoses).
    Least squares over: parent against law (a draw of SD `scatter` kept at each junction, met to 0.02); g log(W1/W2) against log(Q1/Q2), weak
    (sd_flow, flows below a fiftieth of the other arm's counted as a fiftieth); the change itself (SD 0.15 up to 20 um, 0.08 from 50 um); one
    end against the other (sd_along); and, at a junction outside the rule, a vessel that continues through it keeps its taper. No width goes
    below floor_um, widens by more than `most` or narrows by more than `least` (as `most` if not given)."""
    E = len(edges); ty = [vessel_type(e["kind"], e["meta"]["anastomosis"]) for e in edges]; free = np.array([t in "AV" and t != "AVA" for t in ty]); col = -np.ones((E, 2), int); col[free] = np.arange(2 * free.sum()).reshape(-1, 2)
    d = np.array([float(np.median(e["d"])) for e in edges]); sd = np.interp(d, (20.0, 50.0), sd_change); R = [r for r in junctions(edges, flow, gammas) if r.get("rule")]; nodes = set()
    J = []
    for r in R:                                          # (arm = (edge, end), log width), parent first
        a = [(i, 0 if edges[i]["u"] == r["node"] else 1) for i in r["edges"]]; nodes.add(r["node"]); q = [abs(float(flow[i])) for i in r["edges"]]
        J.append((a, np.log(r["width_um"]), r["exponent"], float(np.clip(np.random.default_rng([*seed, r["node"]]).normal(0.0, scatter), -2 * scatter, 2 * scatter)), math.log(max(q[1], q[2] / 50.0, 1e-30) / max(q[2], q[1] / 50.0, 1e-30))))
    keep = [((ka, ea), (kb, eb)) for ka, ea, kb, eb in pairs if (edges[ka]["u"] if ea == 0 else edges[ka]["v"]) not in nodes]
    n = 2 * int(free.sum()); x = np.zeros(n); lo, hi = np.full(n, -math.log(least or most)), np.full(n, math.log(most))
    for e in np.flatnonzero(free): lo[col[e]] = np.minimum(np.maximum(lo[col[e]], math.log(floor_um / d[e])), 0.0)
    val = lambda a: x[col[a]] if col[a] >= 0 else 0.0
    for _ in range(rounds):
        rows, cols, v, b = [], [], [], []; k = 0
        def put(terms, res, w):
            nonlocal k
            for a, c in terms:
                if col[a] >= 0: rows.append(k); cols.append(col[a]); v.append(c * w)
            b.append(-res * w); k += 1
        for a, lw, g, eps, lq in J:
            w = [lw[i] + val(a[i]) for i in range(3)]; m = np.exp(g * (np.array(w[1:]) - max(w[1:]))); law = max(w[1:]) + math.log(m.sum()) / g; sh = m / m.sum()
            put([(a[0], 1.0), (a[1], -sh[0]), (a[2], -sh[1])], w[0] - law - eps, 1 / 0.02); put([(a[1], g), (a[2], -g)], g * (w[1] - w[2]) - lq, 1 / sd_flow)
        for a, c in keep: put([(a, 1.0), (c, -1.0)], val(a) - val(c), 1 / 0.03)
        for e in np.flatnonzero(free):
            for s in (0, 1): put([((e, s), 1.0)], x[col[e, s]], 1 / sd[e])
            put([((e, 0), 1.0), ((e, 1), -1.0)], x[col[e, 0]] - x[col[e, 1]], 1 / sd_along)
        from scipy.sparse import csr_matrix
        from scipy.sparse.linalg import spsolve
        A = csr_matrix((v, (rows, cols)), shape=(k, n)); step = spsolve((A.T @ A).tocsc(), A.T @ np.array(b)); new = np.clip(x + step, lo, hi); done = np.abs(new - x).max() < 1e-4; x = new
        if done: break
    out = np.zeros((E, 2)); out[free] = x.reshape(-1, 2); return out


def tapers(pairs, rec, edges):
    """The pairs of ends (edge, end, edge, end) that share one width at their node, by the flow: at a junction of the rule whose parent is not in the
    given pair (two thin daughters of one vessel name meeting a wide parent), the parent and the daughter that best continues its course take its place."""
    at = {(edges[ka]["u"] if ea == 0 else edges[ka]["v"]): (ka, ea, kb, eb) for ka, ea, kb, eb in pairs}
    for r in rec:
        if r["rule"]:
            p, *c = r["edges"]; have = at.get(r["node"])
            if have is None or p not in (have[0], have[2]):
                best = c[int(np.argmin(r["angles_deg"]))]; end = lambda k: 0 if edges[k]["u"] == r["node"] else 1; at[r["node"]] = (p, end(p), best, end(best))
    return list(at.values())


def scale_profile(s, r, x):
    """Radius profile r over arc length s with log factor x[0] at its start and x[1] at its end: each held over the first and last three tenths."""
    t = np.clip((np.asarray(s) / max(float(s[-1]), 1e-9) - 0.3) / 0.4, 0.0, 1.0); t = t * t * (3 - 2 * t)
    return r * np.exp(x[0] * (1 - t) + x[1] * t)


def _cuts(p, segs):
    """How often polyline p crosses the segments segs (N, 4)."""
    if len(segs) == 0: return 0
    a, b = p[:-1], p[1:]; c, d = segs[:, :2], segs[:, 2:]; cr = lambda u, w: u[..., 0] * w[..., 1] - u[..., 1] * w[..., 0]
    ab, cd = (b - a)[:, None], (d - c)[None]; ac = c[None] - a[:, None]; den = cr(ab, cd); den = np.where(np.abs(den) < 1e-12, np.nan, den)
    t, u = cr(ac, cd) / den, cr(ac, ab) / den; return int(np.nansum((t > 0) & (t < 1) & (u > 0) & (u < 1)))


def sharpest(s, q, w, upto=None):
    """The sharpest bend of a course: the most its direction turns (radians) within one width or 30 um, whichever is longer."""
    s, q = np.asarray(s, float), np.asarray(q, float); h = max(float(w), 30.0); m = (s[1:] + s[:-1]) / 2; t = np.diff(q[:, :2], axis=0); an = np.unwrap(np.arctan2(t[:, 1], t[:, 0]))
    a = m - h / 2; ok = (a >= m[0]) & (m + h / 2 <= m[-1]) & (a <= (m[-1] if upto is None else upto))
    return float(np.abs(np.interp(m[ok] + h / 2, m, an) - np.interp(a[ok], m, an)).max()) if ok.any() else 0.0


def turn_branches(edges, flow, gammas, spread_deg=30.0, most_deg=45.0, through_deg=150.0, bend=0.6, skip=()):
    """The side branch of every junction of the rule (bifurcation or merge) turned towards the least-cost angle of its flow split. An angle
    `dev` degrees off it becomes spread_deg tanh(dev / spread_deg) off: real angles scatter by 18 degrees and follow the split weakly [Luo2017],
    so near ones stay as they are and only odd ones move. What runs straight through the junction (two arms over through_deg apart) keeps its
    course: the daughter outside that line is turned, at a fork without one the thinner daughter; where both daughters lie on it (a T fed or
    drained from the side) nothing is. The far end stays, and the turn goes only as far as it crosses no other vessel and bends the branch by
    no more than `bend` radians within 30 um or a width (or than it bent before).
    Edits edges[i]["q"] in place; returns the turns [(edge, at_start, degrees)]. skip: edges left."""
    th = lambda q: q[:: max(1, int(round(4.0 / max(float(np.median(np.hypot(*np.diff(q[:, :2], axis=0).T))), 1e-6))))]
    done = []; P = {i: th(e["q"][:, :2]) for i, e in enumerate(edges)}; box = {i: (p.min(0), p.max(0)) for i, p in P.items()}; cr = lambda a, b: a[0] * b[1] - a[1] * b[0]
    for r in junctions(edges, flow, gammas):
        if not r.get("rule"): continue
        ar = [arm(edges[k]["s"], edges[k]["d"], edges[k]["q"], edges[k]["u"] == r["node"]) for k in r["edges"]]          # parent, wider, thinner daughter
        apart = {(a, b): math.degrees(math.acos(float(np.clip(ar[a][1] @ ar[b][1], -1, 1)))) for a, b in ((0, 1), (0, 2), (1, 2))}; line = max(apart, key=apart.get)
        if apart[line] >= through_deg and line == (1, 2): continue
        j, o = (1, 2) if apart[line] >= through_deg and line == (0, 2) else (2, 1)                                     # the daughter that turns, the one that stays
        i = r["edges"][j]; e = edges[i]
        if i in skip: continue
        st = e["u"] == r["node"]; (w2, t2), t1 = ar[j], ar[o][1]
        cur = math.degrees(math.atan2(cr(t1, t2), float(t1 @ t2))); want = sum(best_angles(min(r["flow_share_thinner"], 1 - r["flow_share_thinner"]))); dev = abs(cur) - want
        turn = float(np.clip(want + spread_deg * math.tanh(dev / spread_deg) - abs(cur), -most_deg, most_deg)) * (1.0 if cur >= 0 else -1.0)
        if abs(turn) < 3.0: continue
        q = e["q"] if st else e["q"][::-1]; s = np.asarray(e["s"]) if st else e["s"][-1] - np.asarray(e["s"])[::-1]; L = float(s[-1]); lb = min(0.7 * L, 12.0 * w2 + 200.0)
        w = np.clip(s / lb, 0, 1); w = 1 - w * w * (3 - 2 * w); rel = q[:, :2] - q[0, :2]; limit = max(bend, sharpest(s, q, w2, lb))
        n_ = max(2, int(np.searchsorted(s, lb)) + 1); far = s[:n_] > 1.5 * max(r["width_um"])
        for part in (1.0, 0.8, 0.6, 0.4, 0.2):
            if abs(part * turn) < 3.0: break
            a = math.radians(part * turn) * w; new = q.copy(); new[:, 0] = q[0, 0] + np.cos(a) * rel[:, 0] - np.sin(a) * rel[:, 1]; new[:, 1] = q[0, 1] + np.sin(a) * rel[:, 0] + np.cos(a) * rel[:, 1]
            if sharpest(np.r_[0.0, np.cumsum(np.hypot(*np.diff(new[:, :2], axis=0).T))], new, w2, 1.3 * lb) > limit: continue
            if far.sum() > 8:
                old_p, new_p = th(q[:n_][far]), th(new[:n_][far]); l0, h0 = np.minimum(old_p.min(0)[:2], new_p.min(0)[:2]), np.maximum(old_p.max(0)[:2], new_p.max(0)[:2])
                S = [np.column_stack([P[k][:-1], P[k][1:]]) for k in P if k != i and (box[k][0] <= h0).all() and (box[k][1] >= l0).all()]; S = np.concatenate(S) if S else np.zeros((0, 4))
                if _cuts(new_p[:, :2], S) > _cuts(old_p[:, :2], S): continue
            e["q"] = new if st else new[::-1].copy(); P[i] = th(e["q"][:, :2]); box[i] = (P[i].min(0), P[i].max(0)); done.append((i, st, part * turn)); break
    return done

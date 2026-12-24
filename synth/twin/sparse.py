"""Thin vessels: a static law from vessel walls, and irregular sparse flow.

The twin draws a vessel only from its red cells, so a vessel's static (time-averaged) optical density is set by how
many cells it holds per unit length, and its moving part by how they are arranged and how they move. Before this
module every vessel held the cells its tube haematocrit implies (Pries's Fahraeus law on the flow solution), and the
cells entered thin vessels at junctions one after another at even intervals (the junction's largest-remainder quota
sends every k-th arriving cell into a branch taking 1/k of the flux) and moved in lock-step at their segment's
steady speed.

static_od_flow   the static law: below a reference calibre d_ref a vessel's static optical density grows with its
                 calibre as its wall thickness does, not as the chord d: a vessel keeps a share
                 s(d) = min(1, [w(d)/w(d_ref)] / [d/d_ref]) of its discharge and tube haematocrit (both, so the red
                 cells' speed, velocity * H_D / H_T, is unchanged). WALL_FITS holds w(d) = w0 + a d^b fitted to
                 published single-wall thickness against lumen diameter (capillaries to small arteries and veins of
                 several beds and species). In every fit the wall thickens more slowly than the
                 lumen (b < 1, or a floor w0 on the venous side), so s(d) = 1 below d_ref and the law leaves every
                 vessel as it was: a static darkness that followed the wall would make thin vessels relatively
                 darker, not fainter. The option is kept so that another wall relation can be tried; the twin's
                 time-averaged darkness of its thinnest vessels already falls faster than their calibre (tube
                 haematocrit 0.13 below 12 µm against 0.23 at 20-25 µm).
ModulatedFlow    the speed of a thin vessel wanders: a log-normal factor with a spectrum peaked near 0.1 Hz (capillary
                 flow "quite variable", fluctuating around 0.1 Hz, with prolonged stalls [Kleinfeld1998]; spatial and
                 temporal heterogeneity of capillary velocity and lineal density [Ellis1994]; red-cell velocity changes
                 by up to a factor of 4 within a capillary [Bedggood2012]), and stalls: at any instant 0.45 % of
                 capillaries stalled, mean stall 15 s [Erdener2019]. Applied through the flow's flow_at, so the
                 cells' speed, the junctions' red-cell split (a slowed branch takes fewer cells) and the truth's
                 per-frame flow scale all follow it.
Trains           cells enter a thin vessel in trains: the cells routed into it at a junction (or entering at the
                 field's edge) wait at its entrance until a train is complete and then enter one behind the other,
                 closer than on average (the trains fill a share `duty` of the vessel, smaller the thinner it is), so
                 the vessel carries dark trains separated by plasma gaps whose lengths follow from the flux. Partitioning at capillary junctions
                 makes red-cell flow clog and unclog in bursts [Ebrahimi2024]; single-file cells travel in clusters
                 with plasma gaps between them. The red-cell flux is kept exactly (cells are only delayed, at most
                 `max_wait_s`). train_cells arranges every gated segment's starting cells the same way.

Compared with the reference recordings (plasma gaps, dark runs, the moving signal of the thinnest width class, and
the contrast and skeleton density of thin vessels), one recording held out.

[Klitzman1979] Klitzman B, Duling BR. Microvascular hematocrit and red cell flow in resting and contracted striated
    muscle. Am J Physiol 1979;237:H481-90.
[Pries1990] Pries AR, Secomb TW, Gaehtgens P, Gross JF. Blood flow in microvascular networks: experiments and
    simulation. Circ Res 1990;67:826-34.
[Ding2026] Ding Y, Dierickx D, Metha A, Bedggood P. Flicker-evoked changes in red blood cell flow and distribution in
    human retinal capillaries. Invest Ophthalmol Vis Sci 2026;67(13):2. doi:10.1167/iovs.67.13.2.
[Kleinfeld1998] Kleinfeld D, Mitra PP, Helmchen F, Denk W. Fluctuations and stimulus-induced changes in blood flow
    observed in individual capillaries in layers 2 through 4 of rat neocortex. PNAS 1998;95:15741-6.
    doi:10.1073/pnas.95.26.15741.
[Ellis1994] Ellis CG, Wrigley SM, Groom AC. Heterogeneity of red blood cell perfusion in capillary networks supplied
    by a single arteriole in resting skeletal muscle. Circ Res 1994;75:357-68. doi:10.1161/01.res.75.2.357.
[Bedggood2012] Bedggood P, Metha A. Direct visualization and characterization of erythrocyte flow in human retinal
    capillaries. Biomed Opt Express 2012;3:3264-77. doi:10.1364/BOE.3.003264.
[Erdener2019] Erdener SE, Tang J, Sajjadi A, et al. Spatio-temporal dynamics of cerebral capillary segments with
    stalling red blood cells. J Cereb Blood Flow Metab 2019;39:886-900. doi:10.1177/0271678X17743877.
[Ebrahimi2024] Ebrahimi S, Bedggood P, Ding Y, Metha A, Bagchi P. A high-fidelity computational model for predicting
    blood cell trafficking and 3D capillary hemodynamics in retinal microvascular networks. Invest Ophthalmol Vis Sci
    2024;65(13):37. doi:10.1167/iovs.65.13.37.
"""
import dataclasses
import math

import numpy as np

from ..haemodynamics import Flow


# single-wall thickness (µm) against lumen diameter (µm), w0 + a d^b, least squares on log w over the measurements in
# (90 % bootstrap interval of b in the comments)
WALL_FITS = dict(arterial=(0.0, 0.1793, 0.893),      # capillaries + arterioles and small arteries, n = 36; b 0.74-1.06
                 venous=(0.582, 0.0030, 1.361),      # capillaries + venules and veins, n = 19; b 0.52-2.94 (floor-dominated)
                 pooled=(0.0, 0.1991, 0.782))        # all 47; b 0.62-1.08


def thin_weight(d_um, d_full_um, d_none_um):
    """1 for vessels up to d_full_um, 0 from d_none_um, smooth in between."""
    t = np.clip((np.asarray(d_um, float) - d_full_um) / max(d_none_um - d_full_um, 1e-9), 0.0, 1.0)
    return 1.0 - t * t * (3.0 - 2.0 * t)


SPEED_DEFAULT = dict(cv=0.3, peak_hz=0.1, d_full_um=16.0, d_none_um=30.0, stalled_share=0.0045, stall_s=15.0,
                     stall_cv=0.8, stall_floor=0.0, stall_ramp_s=0.4, stall_d_um=16.0, horizon_s=3600.0, n_waves=16)


class SpeedField:
    """Every edge's speed factor over time (1 for wide vessels): exp(sigma g(t) - sigma^2 / 2) times a stall factor,
    blended in by thin_weight. g is a stationary Gaussian process (a sum of n_waves cosines with random phases and
    frequencies drawn log-normally about peak_hz, so it can be read at any time); sigma gives the factor a
    coefficient of variation cv. Stalls (vessels up to stall_d_um): Poisson onsets at the rate that keeps
    stalled_share of the vessels stalled at any instant, durations log-normal with mean stall_s, the factor easing to
    stall_floor over stall_ramp_s at each end."""

    def __init__(self, diameter, rng, **kw):
        p = dict(SPEED_DEFAULT, **kw)
        self.p = p
        d = np.asarray(diameter, float)
        self.w = thin_weight(d, p["d_full_um"], p["d_none_um"])
        self.edges = np.flatnonzero(self.w > 1e-3)
        n = len(self.edges)
        K = int(p["n_waves"])
        self.sigma = math.sqrt(math.log(1.0 + float(p["cv"]) ** 2))
        self.freq = float(p["peak_hz"]) * np.exp(rng.normal(0.0, 0.6, (n, K)))
        self.phase = rng.uniform(0.0, 2 * np.pi, (n, K))
        self.amp = math.sqrt(2.0 / K)
        # stalls: per edge a sorted list of (start, end) over the horizon (and a little before 0)
        self.stalls = [np.zeros((0, 2)) for _ in range(n)]
        if p["stalled_share"] > 0 and p["stall_s"] > 0:
            rate = float(p["stalled_share"]) / float(p["stall_s"])                # onsets per second per vessel
            mu = math.log(float(p["stall_s"])) - 0.5 * math.log(1.0 + float(p["stall_cv"]) ** 2)
            sd = math.sqrt(math.log(1.0 + float(p["stall_cv"]) ** 2))
            t0, t1 = -200.0, float(p["horizon_s"])
            for i, e in enumerate(self.edges):
                if d[e] > p["stall_d_um"]:
                    continue
                m = rng.poisson(rate * (t1 - t0))
                if m:
                    st = np.sort(rng.uniform(t0, t1, m))
                    self.stalls[i] = np.column_stack([st, st + np.exp(rng.normal(mu, sd, m))])
        self.has_stall = np.array([len(s) > 0 for s in self.stalls], bool)

    def stall_factor(self, t):
        out = np.ones(len(self.edges))
        f, r = float(self.p["stall_floor"]), max(float(self.p["stall_ramp_s"]), 1e-6)
        for i in np.flatnonzero(self.has_stall):
            S = self.stalls[i]
            k = np.flatnonzero((S[:, 0] - r <= t) & (S[:, 1] + r >= t))
            for j in k:
                a, b = S[j]
                # cosine ease into the stall over r before its start, out of it over r after its end
                x = 1.0 if a <= t <= b else max(0.0, 1.0 - min(abs(t - a), abs(t - b)) / r)
                x = 0.5 - 0.5 * math.cos(math.pi * x)
                out[i] = min(out[i], 1.0 - (1.0 - f) * x)
        return out

    def factor(self, t):
        """(E',) speed factor of self.edges at time t (s), weights not applied."""
        g = self.amp * np.cos(2 * np.pi * self.freq * float(t) + self.phase).sum(1)
        return np.exp(self.sigma * g - 0.5 * self.sigma ** 2) * self.stall_factor(t)

    def at(self, t, E):
        """(E,) factor for every edge at time t."""
        out = np.ones(E)
        out[self.edges] = 1.0 + self.w[self.edges] * (self.factor(t) - 1.0)
        return out


@dataclasses.dataclass
class ModulatedFlow(Flow):
    """synth's Flow with every edge's flow at time t multiplied by a SpeedField factor (the cardiac pulse kept)."""

    def flow_at(self, t):
        return Flow.flow_at(self, t) * self.speed.at(t, len(self.flow))


def modulated_flow(flow, rng, **kw):
    mf = ModulatedFlow(**{f.name: getattr(flow, f.name) for f in dataclasses.fields(Flow)})
    if hasattr(flow, "static_share"):
        mf.static_share = flow.static_share
    mf.speed = SpeedField(flow.diameter, rng, **kw)
    return mf


TRAIN_DEFAULT = dict(train_um=20.0, train_cv=0.6, duty_min=0.5, d_full_um=10.0, d_none_um=24.0, max_wait_s=1.5, d_all_um=None, d_even_um=24.0)


class Trains:
    """Cells enter thin vessels in trains (module notes). A vessel's trains fill a share duty(d) of its length:
    duty_min up to d_full_um, rising smoothly to 1 at d_none_um (thin_weight); inside a train the cells lie at the
    vessel's tube haematocrit over duty, so the vessel's mean is kept. Gated: edges with duty under 0.95. A train holds
    round(gamma) cells for a length of train_um (CV train_cv); the cells enter one behind the other at the train's
    spacing V_rbc / (H_T / duty A), at the vessel's speed. step(rc, dt, stepper) replaces stepper(dt)
    (twin.carry_through or Cells.step).
    d_all_um, d_even_um: a gradual end of the trains. Without d_all_um every cell of a gated vessel joins a train, so vessels
    change from clumped to even at once where duty passes 0.95 (21.3 µm at the defaults). With it a cell joins with the chance
    thin_weight(d, d_all_um, d_even_um): always up to d_all_um, never from d_even_um, the others enter as they arrive."""

    def __init__(self, rc, rng, **kw):
        p = dict(TRAIN_DEFAULT, **kw)
        self.p = p
        self.rng = rng
        d = 2.0 * np.asarray(rc.radius, float)
        ht = np.asarray(rc.flow.ht, float)
        area = np.pi * d ** 2 / 4.0
        self.duty = float(p["duty_min"]) + (1.0 - float(p["duty_min"])) * (1.0 - thin_weight(d, p["d_full_um"], p["d_none_um"]))
        self.spacing = rc.p.rbc_volume_um3 * self.duty / (np.maximum(ht, 1e-6) * np.maximum(area, 1e-6))   # µm between cells in a train
        self.join = np.ones(len(d)) if p["d_all_um"] is None else thin_weight(d, float(p["d_all_um"]), float(p["d_even_um"]))
        self.gated = ((self.duty < 0.95) if p["d_all_um"] is None else (self.join > 0.02)) & (ht > 1e-4) & (rc.length > 2.0 * float(p["train_um"]))
        self.queue = {}            # (edge, node) -> dict(cells=[(id, rfrac, theta)], since=t, n=target)
        self.pending = []          # (release time, id, edge, node, rfrac, theta)
        self.held = 0

    def _target(self, e):
        mean = float(self.p["train_um"]) / self.spacing[e]
        cv = float(self.p["train_cv"])
        k = 1.0 / cv ** 2
        return max(1, int(round(self.rng.gamma(k, mean / k))))

    def arrange(self, rc):
        """Start every gated segment's cells in trains (the same count, at random along it)."""
        order = np.argsort(rc.edge, kind="stable")
        es = rc.edge[order]
        bounds = np.flatnonzero(np.r_[True, es[1:] != es[:-1], True])
        s_new = rc.s.copy()
        for a, b in zip(bounds[:-1], bounds[1:]):
            e = int(es[a])
            if not self.gated[e]:
                continue
            who = order[a:b]
            if self.join[e] < 1.0:                       # the cells that stay out of trains keep their places
                who = who[self.rng.random(len(who)) < self.join[e]]
            n, L, sp = len(who), float(rc.length[e]), float(self.spacing[e])
            pos = []
            while len(pos) < n:
                m = min(self._target(e), n - len(pos))
                start = self.rng.uniform(0.0, max(L - m * sp, 1e-6))
                pos.extend(start + sp * np.arange(m))
            s_new[who] = np.clip(np.sort(pos)[:n], 0.0, L - 1e-6)
        rc.s = s_new

    def step(self, rc, dt, stepper):
        t_new = rc.t + dt
        g0 = self.gated[rc.edge]                         # only the cells in gated edges are followed through the step
        ids0, e0 = rc.ids[g0], rc.edge[g0]
        order = np.argsort(ids0, kind="stable")
        ids0, e0 = ids0[order], e0[order]
        stepper(dt)
        # cells that entered a gated edge during the step: not in a gated edge before, or in another one
        arrived = self.gated[rc.edge]
        cand = np.flatnonzero(arrived)
        if len(cand) and len(ids0):
            pos = np.minimum(np.searchsorted(ids0, rc.ids[cand]), len(ids0) - 1)
            same = (ids0[pos] == rc.ids[cand]) & (e0[pos] == rc.edge[cand])
            arrived[cand[same]] = False
        if self.p["d_all_um"] is not None:               # near the limit only some of them join a train
            cand = np.flatnonzero(arrived)
            arrived[cand[self.rng.random(len(cand)) >= self.join[rc.edge[cand]]]] = False
        v_edge, _ = rc._rbc_velocity(t_new)
        if arrived.any():
            idx = np.flatnonzero(arrived)
            for i in idx:
                e = int(rc.edge[i])
                node = int(rc.u[e]) if v_edge[e] >= 0 else int(rc.v[e])
                q = self.queue.get((e, node))
                if q is None:
                    q = self.queue[(e, node)] = dict(cells=[], since=t_new, n=self._target(e))
                if not q["cells"]:
                    q["since"] = t_new
                q["cells"].append((int(rc.ids[i]), float(rc.rfrac[i]), float(rc.theta[i])))
            keep = ~arrived
            rc.edge, rc.s, rc.rfrac, rc.theta, rc.ids = rc.edge[keep], rc.s[keep], rc.rfrac[keep], rc.theta[keep], rc.ids[keep]
        # complete trains (or ones waiting too long) leave the entrance one cell behind the other
        for (e, node), q in self.queue.items():
            if q["cells"] and (len(q["cells"]) >= q["n"] or t_new - q["since"] > float(self.p["max_wait_s"])):
                gap_t = self.spacing[e] / max(abs(float(v_edge[e])), 1.0)
                m = min(len(q["cells"]), q["n"])
                for j, (cid, rf, th) in enumerate(q["cells"][:m]):
                    self.pending.append((t_new + j * gap_t, cid, e, node, rf, th))
                q["cells"] = q["cells"][m:]
                q["since"] = t_new
                q["n"] = self._target(e)
        if self.pending:
            due = [c for c in self.pending if c[0] <= t_new]
            if due:
                self.pending = [c for c in self.pending if c[0] > t_new]
                e = np.array([c[2] for c in due], np.int64)
                node = np.array([c[3] for c in due], np.int64)
                travelled = np.abs(v_edge[e]) * (t_new - np.array([c[0] for c in due]))
                L = rc.length[e]
                s = np.where(node == rc.u[e], np.minimum(travelled, L - 1e-6), np.maximum(L - travelled, 1e-6))
                rc.edge = np.r_[rc.edge, e]; rc.s = np.r_[rc.s, s]
                rc.rfrac = np.r_[rc.rfrac, [c[4] for c in due]]; rc.theta = np.r_[rc.theta, [c[5] for c in due]]
                rc.ids = np.r_[rc.ids, np.array([c[1] for c in due], rc.ids.dtype)]
        self.held = sum(len(q["cells"]) for q in self.queue.values()) + len(self.pending)

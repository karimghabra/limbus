"""The learned vessel tracker's procedure: a network grown along the vessels from seeds of the consolidated fit.

    Field      one field on the GPU; query(x, y, heading) runs the network there
    Tracker    grows tracks from seeds, widest first:
                 step       the peak of the ring nearest the heading is the way on; the tracker moves a fraction of the
                            radius towards it and is pulled back on the centreline by the predicted offset
                 stop       no way on above tau_go for more than gap_steps steps (the track is cut back to its last
                            sure point), the edge of the field, or a traced vessel
                 arrival    a track that reaches the centreline of a traced vessel either runs along it (it ends there:
                            joined end to end at a free end, a junction otherwise) or meets it at an angle. Then it is
                            walked on, on probation, in its own direction: if the network still shows a way on once it
                            is out of the other vessel's ribbon the two cross and tracking goes on; if not it ends
                            there in a junction
                 branches   peaks of the ring away from the heading and from the way back, seen at two steps or more
                            at one place, start a tracker on the branch (queued by predicted diameter)
    The result is a list of tracks with how each begins and ends, the crossings, and a log of the seeds and branches.

Ported from the vessel tracker prototype (vttrack.py), unchanged apart from package imports and the default device.
"""
import numpy as np, torch, heapq, time
from . import tracknet as VM

UM = 3.26
P0 = dict(
    tau_go=0.5, tau_low=0.2, gap_steps=2,        # way on: sure above tau_go; up to gap_steps unsure steps (above tau_low) are bridged
    cone=60.0,                                   # the way on lies within this angle of the heading (degrees; Wolterink 2019: 60)
    back=125.0,                                  # peaks beyond this angle are the way back
    step_k=0.5, step_min=1.5, step_max=3.0,      # step = step_k x radius, within these limits (px)
    recentre=0.5,                                # share of the predicted centreline offset applied per step
    turn_k=0.0, turn_min=20.0,                   # limit on the turn per step (0: none)
    tau_on=0.5,                                  # on a vessel at all
    tau_seed=0.5,                                # a seed needs a way on or back this sure
    tau_branch=0.5, branch_obs=2, branch_sep=30.0, branch_jn=0.0,   # a branch: peak this sure, seen at this many steps, this far (degrees) from the way on
    tau_x=0.4, x_cone=45.0, x_margin=2.0, x_jump=True,        # probation through a traced vessel: way on within x_cone of the entry heading, until x_margin px outside its ribbon
    merge_angle=25.0,                            # running along a traced vessel
    core=1.5, core_k=0.35,                       # reached a traced vessel: within max(core, core_k x its radius) of its centreline
    rib=2.5, rib_k=0.7,                          # ... or inside its ribbon and running along it
    min_branch=12.0, min_len=20.0,               # px: branches and whole vessels shorter than this are dropped
    max_steps=4000, seed_every=10.0, d_min=0.0,
    adaptive=True, d_ref=60.0, z_min=0.4,        # the patch is zoomed out for wide vessels: a vessel wider than d_ref um is shown d_ref wide (zoom not below z_min)
)


class Field:
    def __init__(self, net, od, vz, valid, device="cpu"):
        self.net = net; self.device = device; self.valid = np.asarray(valid, bool); self.H, self.W = self.valid.shape; self.od = np.asarray(od, np.float32)
        self.C = VM.Canvas([VM.normalise(od, vz, valid)], device, pad=96); self.n = 0
        self.th = np.arange(VM.NB) * 2 * np.pi / VM.NB

    @torch.no_grad()
    def query_many(self, x, y, h, z=None):
        """rows of dict(prob (NB,), d (NB,) um, onv, d0 um, off (2,) field px, jn, jp (2,) field px, xc, z) for the states.
        z: zoom of each patch (1: one sample per pixel; 0.5: twice the field of view); what the network returns in
        patch units is given back in field pixels and true um"""
        B = len(x); self.n += B; dev = self.device
        t = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=dev)
        z = np.ones(B, np.float32) if z is None else np.asarray(z, np.float32)
        fine, coarse = self.C.patches(torch.zeros(B, dtype=torch.long, device=dev), t(x), t(y), t(h), t(z))
        ring, ringd, misc = self.net(fine, coarse)
        pr = torch.sigmoid(ring.float()).cpu().numpy(); rd = np.exp(ringd.float().cpu().numpy()); m = misc.float().cpu().numpy(); out = []
        for b in range(B):
            c, s = np.cos(h[b]), np.sin(h[b]); rot = lambda u, v: np.array([u * c - v * s, u * s + v * c]); zb = float(z[b])
            sg = lambda v: 1.0 / (1.0 + np.exp(-v))
            out.append(dict(prob=pr[b], d=rd[b] / zb, onv=float(sg(m[b, 0])), d0=float(np.exp(m[b, 1])) / zb, off=rot(4 * m[b, 2], 4 * m[b, 3]) / zb, jn=float(sg(m[b, 4])), jp=rot(8 * m[b, 5], 8 * m[b, 6]) / zb, xc=float(sg(m[b, 7])), z=zb))
        return out

    def query(self, p, h, z=1.0):
        return self.query_many([p[0]], [p[1]], [h], [z])[0]

    def inside(self, p, margin=1):
        x, y = int(round(p[0])), int(round(p[1]))
        return margin <= x < self.W - margin and margin <= y < self.H - margin and bool(self.valid[y, x])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Hash:
    """points of the traced centrelines on a grid, for 'what has been traced near here'"""
    def __init__(self, cell=6.0):
        self.cell = cell; self.g = {}

    def add(self, p, tid, i):
        self.g.setdefault((int(p[0] // self.cell), int(p[1] // self.cell)), []).append((p[0], p[1], tid, i))

    def near(self, p, R):
        cx, cy = int(p[0] // self.cell), int(p[1] // self.cell); k = int(np.ceil(R / self.cell)); out = []
        for ix in range(cx - k, cx + k + 1):
            for iy in range(cy - k, cy + k + 1):
                for (x, y, tid, i) in self.g.get((ix, iy), ()):
                    d = np.hypot(x - p[0], y - p[1])
                    if d <= R: out.append((d, tid, i))
        return out


class Tracker:
    def __init__(self, field, p=None):
        self.F = field; self.p = dict(P0, **(p or {})); self.tracks = []; self.hash = Hash(); self.crossings = []; self.log = []; self.clock = 0
        self.queue = []; self.qn = 0

    def zoom_for(self, d_um):
        """the zoom at which a vessel of this lumen diameter is shown about d_ref wide"""
        return float(np.clip(self.p["d_ref"] / max(d_um, 1.0), self.p["z_min"], 1.0)) if self.p["adaptive"] else 1.0

    def ask(self, pos, h, z):
        """query at zoom z; if the diameter read there calls for a clearly different zoom, ask again at that zoom"""
        Q = self.F.query(pos, h, z)
        if self.p["adaptive"] and Q["onv"] >= 0.3:
            z2 = self.zoom_for(Q["d0"])
            if abs(np.log(z2 / z)) > np.log(1.35): Q = self.F.query(pos, h, z2)
        return Q

    # ------------------------------------------------------------------ reading a query
    def ways(self, Q, rel_to=0.0):
        """peaks of the ring as (relative angle, probability, diameter um), strongest first"""
        return [(wrap(a - rel_to), pr, float(Q["d"][b])) for a, pr, b in VM.peaks(Q["prob"], self.p["tau_low"])]

    def way_on(self, Q, cone=None, towards=0.0, tau=None):
        """the way on: the peak nearest `towards` (relative to the heading) inside the cone and above tau, or None"""
        cone = np.radians(self.p["cone"] if cone is None else cone); tau = self.p["tau_low"] if tau is None else tau
        c = [w for w in self.ways(Q) if abs(wrap(w[0] - towards)) <= cone and w[1] >= tau]
        if not c: return None
        sure = [w for w in c if w[1] >= self.p["tau_go"]]
        return min(sure or c, key=lambda w: abs(wrap(w[0] - towards)))

    # ------------------------------------------------------------------ tracks
    def new_track(self, p, h, start):
        t = dict(id=len(self.tracks), pts=[np.asarray(p, float)], r=[], d=[], prob=[], jn=[], jp=[], head=[h], clock=[self.clock], side=[], start=start, end=None, excl={}, x=[])
        self.tracks.append(t); return t

    def traced(self, p, t=None, R=None, skip_own=12, u=None):
        """nearest traced centreline point within reach of p: (distance, track, index) or None. Reach: R, or the core of
        each traced vessel; with a heading u also its ribbon (rib_k x its radius) where the heading runs along it: a
        tracker inside a traced vessel and parallel to it is tracing that vessel a second time. The tracker's own
        recent points and the excluded ranges of t do not count."""
        best = None; pp = self.p; cm = np.cos(np.radians(pp["merge_angle"]))
        for d, tid, i in self.hash.near(p, 14.0 if R is None else R):
            o = self.tracks[tid]
            if o.get("dead") or i >= len(o["pts"]): continue           # (points of a tail that was cut back stay in the grid)
            if t is not None:
                if tid == t["id"] and i >= len(t["pts"]) - skip_own: continue
                ex = t["excl"].get(tid)
                if ex is not None and ex[0] <= i <= ex[1]: continue
            if R is None:
                ro = o["r"][min(i, len(o["r"]) - 1)] if o["r"] else 1.5
                if d > max(pp["core"], pp["core_k"] * ro):
                    if u is None or d > max(pp["rib"], pp["rib_k"] * ro) or abs(float(u @ self.tangent(o, i))) < cm: continue
            if best is None or d < best[0]: best = (d, tid, i)
        return best

    def commit(self, t, i0):
        """points of t from index i0 on go into the hash, with the midpoints of the steps"""
        for i in range(max(i0, 0), len(t["pts"])):
            if i > 0: self.hash.add(0.5 * (t["pts"][i] + t["pts"][i - 1]), t["id"], i)
            self.hash.add(t["pts"][i], t["id"], i)

    def tangent(self, o, i, h=3):
        a, b = max(i - h, 0), min(i + h, len(o["pts"]) - 1)
        if a == b: return np.array([np.cos(o["head"][0]), np.sin(o["head"][0])])
        v = o["pts"][b] - o["pts"][a]; return v / (np.linalg.norm(v) + 1e-9)

    def length(self, t):
        P = np.asarray(t["pts"]); return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()) if len(P) > 1 else 0.0

    # ------------------------------------------------------------------ growing one track
    def grow(self, t):
        p = self.p; F = self.F; pos = t["pts"][-1].copy(); h = t["head"][-1]; unsure = 0; committed = t.pop("_committed", 0); last_sure = max(committed - 1, 0)
        z = t.get("z0", 1.0); Q = self.ask(pos, h, z); z = Q["z"]
        for it in range(p["max_steps"]):
            self.clock += 1
            r = max(0.5 * Q["d0"] / UM, 0.75); i = len(t["pts"]) - 1
            while len(t["r"]) <= i: t["r"].append(r); t["d"].append(Q["d0"]); t["prob"].append(0.0); t["jn"].append(Q["jn"]); t["jp"].append(pos + Q["jp"])
            w = self.way_on(Q)
            # branches seen from here
            wo = w[0] if w else 0.0
            sides = [s for s in self.ways(Q) if s[1] >= 0.35 and abs(s[0]) < np.radians(p["back"]) and abs(wrap(s[0] - wo)) >= np.radians(p["branch_sep"])]
            back = [s for s in self.ways(Q) if abs(s[0]) >= np.radians(p["back"])]
            if len(back) > 1:                       # only the peak nearest straight back is the way back
                b0 = max(back, key=lambda s: abs(s[0])); sides += [s for s in back if s is not b0 and s[1] >= 0.35]
            while len(t["side"]) <= i: t["side"].append([])
            t["side"][i] = [(h + s[0], s[1], s[2], Q["jn"], VM.L_RING / Q["z"]) for s in sides]
            if w is None or Q["onv"] < p["tau_on"] * 0.5:
                t["end"] = dict(kind="free"); break
            t["prob"][i] = w[1]
            if w[1] >= p["tau_go"] and Q["onv"] >= p["tau_on"]: unsure = 0; last_sure = i
            else:
                unsure += 1
                if unsure > p["gap_steps"]: t["end"] = dict(kind="free"); break
            step = float(np.clip(p["step_k"] * r, p["step_min"], p["step_max"] / Q["z"]))
            # momentum: the heading turns no faster than a centreline whose radius of curvature is turn_k vessel radii
            turn = max(np.radians(p["turn_min"]), step / (p["turn_k"] * r)) if p["turn_k"] > 0 else np.pi
            hn = h + float(np.clip(w[0], -turn, turn))
            u = np.array([np.cos(hn), np.sin(hn)]); new = pos + step * u
            # recentre: the part of the predicted offset that is across the new heading
            off = Q["off"]; across = off - (off @ u) * u; new = new + p["recentre"] * across * min(1.0, step / 3.0)
            if not F.inside(new): t["end"] = dict(kind="edge"); break
            hit = self.traced(new, t, u=u) or self.traced(0.5 * (new + pos), t, u=u)
            if hit is not None:
                res = self.arrive(t, pos, new, hn, hit)
                if res is None: break                                  # ended on the traced vessel
                new, hn, Qn = res                                      # crossed it: tracking goes on beyond
                pos, h, Q = new, hn, Qn; z = Q["z"]; unsure = 0; last_sure = len(t["pts"]) - 1
                self.commit(t, committed); committed = len(t["pts"]); continue
            t["pts"].append(new); t["head"].append(hn); t["clock"].append(self.clock); pos, h = new, hn
            if len(t["pts"]) - committed >= 4: self.commit(t, committed); committed = len(t["pts"])
            if p["adaptive"]: z = float(np.exp(0.6 * np.log(z) + 0.4 * np.log(self.zoom_for(Q["d0"]))))          # the zoom follows the diameter read, slowly
            Q = F.query(pos, h, z)
        else: t["end"] = dict(kind="maxlen")
        if t["end"]["kind"] == "free" and last_sure < len(t["pts"]) - 1:        # cut back to the last sure point
            k = last_sure + 1; t["pts"] = t["pts"][:k]; t["head"] = t["head"][:k]; t["clock"] = t["clock"][:k]
        if t["end"]["kind"] == "free" and p["x_jump"] and not t.get("_jumping") and len(t["pts"]) >= 3:
            # stopped inside the ribbon of a traced vessel without reaching its centreline: the same question
            e = t["pts"][-1]; near = [(d, tid, i) for d, tid, i in self.hash.near(e, 16.0) if tid != t["id"] and not self.tracks[tid].get("dead") and i < len(self.tracks[tid]["pts"])
                                      and not (t["excl"].get(tid) and t["excl"][tid][0] <= i <= t["excl"][tid][1]) and d <= (self.tracks[tid]["r"][min(i, len(self.tracks[tid]["r"]) - 1)] if self.tracks[tid]["r"] else 1.5) + 1.5]
            if near:
                d, tid, i = min(near); o = self.tracks[tid]; hh = t["head"][-1]
                if abs(float(np.array([np.cos(hh), np.sin(hh)]) @ self.tangent(o, i))) < np.cos(np.radians(p["merge_angle"])):
                    n0 = len(t["pts"])
                    for key in ("r", "d", "prob", "jn", "jp"):
                        while len(t[key]) < n0: t[key].append(t[key][-1] if (t[key] and key not in ("jn", "jp")) else dict(r=1.0, d=6.5, prob=0.0, jn=0.0, jp=np.zeros(2))[key])
                        t[key] = t[key][:n0]
                    res = self.jump(t, np.asarray(e, float), hh, o, i)
                    if res is not None:
                        t["side"] = (t["side"] + [[] for _ in range(len(t["pts"]))])[:len(t["pts"])]; self.commit(t, committed); t["end"] = None; t["_jumping"] = True; t["_committed"] = len(t["pts"])
                        t["head"][-1] = res[1]; out = self.grow(t); t.pop("_jumping", None); return out
        n = len(t["pts"])
        for key in ("r", "d", "prob", "jn", "jp"):
            while len(t[key]) < n: t[key].append(t[key][-1] if (t[key] and key not in ("jn", "jp")) else dict(r=1.0, d=6.5, prob=0.0, jn=0.0, jp=np.zeros(2))[key])
            t[key] = t[key][:n]
        t["side"] = (t["side"] + [[] for _ in range(n)])[:n]
        self.commit(t, committed)
        return t

    def arrive(self, t, pos, new, h, hit):
        """The tracker t stepping from pos to new (heading h) has reached the centreline of track o at index j.
        Returns None when t ends there (t['end'] is set), or (position, heading, query) beyond o when it crosses."""
        p = self.p; F = self.F; d, oid, j = hit; o = self.tracks[oid]; to = self.tangent(o, j); u = np.array([np.cos(h), np.sin(h)])
        ro = o["r"][min(j, len(o["r"]) - 1)] if o["r"] else 1.5
        cosang = abs(float(u @ to)); ang = np.degrees(np.arccos(min(cosang, 1.0)))
        t["pts"].append(np.asarray(o["pts"][j], float).copy()); t["head"].append(h); t["clock"].append(self.clock)
        if ang < p["merge_angle"]:
            at_end = (j >= len(o["pts"]) - 4 and o["end"] is not None and o["end"]["kind"] == "free") or (j <= 3 and o["start"]["kind"] == "open")
            if at_end:
                which = "end" if j >= len(o["pts"]) - 4 and o["end"] is not None and o["end"]["kind"] == "free" else "start"
                jj = len(o["pts"]) - 1 if which == "end" else 0; t["pts"][-1] = np.asarray(o["pts"][jj], float).copy()
                t["end"] = dict(kind="join", track=oid, which=which)
                if which == "end": o["end"] = dict(kind="joined", track=t["id"])
                else: o["start"] = dict(kind="joined", track=t["id"])
            else: t["end"] = dict(kind="junction", track=oid, index=j, how="along")
            return None
        # meets it at an angle: on probation in its own direction until out of the ribbon
        h_e = h; q = np.asarray(o["pts"][j], float).copy(); hq = h; tent = []; lim = int((ro / max(np.sin(np.radians(ang)), 0.35) + p["x_margin"] + 8) / p["step_min"]) + 2
        zt = self.zoom_for(float(np.median(t["d"][-8:]))) if t["d"] else 1.0; Q = F.query(q, hq, zt); ok = False
        for it in range(lim):
            self.clock += 1
            w = self.way_on(Q, cone=p["x_cone"], towards=wrap(h_e - hq), tau=p["tau_x"])
            if w is None: break
            r = max(0.5 * Q["d0"] / UM, 0.75); hq = hq + w[0]; step = float(np.clip(p["step_k"] * r, p["step_min"], p["step_max"]))
            q = q + step * np.array([np.cos(hq), np.sin(hq)])
            if not F.inside(q): break
            tent.append((q.copy(), hq, self.clock))
            # distance to the other vessel's centreline
            dd = min((np.hypot(*(q - o["pts"][k])) for k in range(max(j - 12, 0), min(j + 13, len(o["pts"])))), default=np.inf)
            Q = F.query(q, hq, zt)
            if dd > max(ro, 1.5) + p["x_margin"]:
                w2 = self.way_on(Q, cone=p["x_cone"], towards=wrap(h_e - hq), tau=p["tau_go"])
                ok = w2 is not None and Q["onv"] >= p["tau_on"]; break
            other = self.traced(q, t)
            if other is not None and other[1] != oid: break
        if not ok:
            res = self.jump(t, np.asarray(o["pts"][j], float), h_e, o, j) if p["x_jump"] else None
            if res is not None: return res
            t["end"] = dict(kind="junction", track=oid, index=j, how="across"); return None
        i_x = len(t["pts"]) - 1
        for q_, h_, c_ in tent: t["pts"].append(q_); t["head"].append(h_); t["clock"].append(c_)
        while len(t["r"]) < len(t["pts"]) - 1: t["r"].append(t["r"][-1] if t["r"] else 1.0); t["d"].append(t["d"][-1] if t["d"] else 6.5); t["prob"].append(0.5); t["jn"].append(0.0); t["jp"].append(np.zeros(2))
        self.crossings.append(dict(p=np.asarray(o["pts"][j], float).copy(), a=t["id"], ia=i_x, b=oid, ib=j, clock=self.clock))
        t["x"].append(i_x)
        return tent[-1][0], tent[-1][1], Q

    def jump(self, t, s0, h, o, j):
        """Momentum through a traced vessel the tracker could not be walked through: is there a vessel in line with the
        tracker just beyond the other vessel's ribbon? The ray from s0 along h is followed out of the ribbon of track o
        (near its index j); the network is asked there. Accepted when it is on a vessel with a way on along h, of like
        diameter, on the tracker's line, and no traced vessel already hangs on o at that side (two tracks ending on o
        from opposite sides are paired when the network is assembled). The bridge is added to t and the crossing
        recorded. Returns (position, heading, query) or None."""
        p = self.p; F = self.F; u = np.array([np.cos(h), np.sin(h)]); O = np.asarray(o["pts"][max(j - 20, 0):j + 21], float); j0 = max(j - 20, 0)
        if len(O) < 2: return None
        ro = np.asarray((list(o["r"]) + [o["r"][-1] if o["r"] else 1.5] * len(o["pts"]))[j0:j0 + len(O)], float)
        def clear(q):
            d = np.linalg.norm(O - q, axis=1); k = int(d.argmin()); return float(d[k] - max(ro[k], 1.5))
        # out of the ribbon along the ray
        exit_ = None; inside = clear(s0) <= 1.0
        for a in np.arange(1.5, 3.0 * float(ro.max()) + 14.0, 1.5):
            c = clear(s0 + a * u)
            if c <= 1.0: inside = True
            elif inside: exit_ = a; break
        if exit_ is None: return None
        # a traced vessel already hangs on o on that side, in line: leave both as ends on o (they are paired later)
        for x in self.tracks:
            if x.get("dead") or x["id"] in (t["id"], o["id"]) or len(x["pts"]) < 3: continue
            for which, a_ in (("start", x["start"]), ("end", x["end"] or {})):
                if a_.get("kind") in ("branch", "junction") and a_.get("track") == o["id"] and abs(int(a_["index"]) - j) <= 16:
                    P = np.asarray(x["pts"][:8] if which == "start" else x["pts"][-8:], float); v = P - s0; al = v @ u; lat = np.abs(v[:, 0] * u[1] - v[:, 1] * u[0])
                    if ((al > 0) & (lat <= 4.0 + 0.2 * np.abs(al))).any(): return None
        dv = float(np.median(t["d"][-10:])) if t["d"] else None; zt = self.zoom_for(dv) if dv else 1.0
        for delta in (1.5, 4.0, 7.0):
            q = s0 + (exit_ + delta) * u
            if not F.inside(q, 2): break
            Q = F.query(q, h, zt); self.clock += 1
            if Q["onv"] < p["tau_on"] or np.hypot(*Q["off"]) > 4.0: continue
            q = q + Q["off"]; Q = F.query(q, h, zt); w = self.way_on(Q, cone=p["x_cone"], tau=p["tau_go"])
            if w is None or Q["onv"] < p["tau_on"] or clear(q) <= 0.5: continue
            if dv and not (1 / 2.5 <= Q["d0"] / dv <= 2.5): continue
            v = q - s0; n = float(np.linalg.norm(v)); lat = abs(float(v[0] * u[1] - v[1] * u[0]))
            if lat > 2.0 + 0.15 * n: continue
            i_x = len(t["pts"]) - 1; m = max(1, int(np.ceil(n / 2.5)))
            for k in range(1, m + 1): t["pts"].append(s0 + v * k / m); t["head"].append(h); t["clock"].append(self.clock)
            while len(t["r"]) < len(t["pts"]) - 1: t["r"].append(t["r"][-1] if t["r"] else 1.0); t["d"].append(t["d"][-1] if t["d"] else 6.5); t["prob"].append(0.5); t["jn"].append(0.0); t["jp"].append(np.zeros(2))
            d = np.linalg.norm(O - (s0 + 0.5 * v), axis=1); jb = j0 + int(d.argmin())
            self.crossings.append(dict(p=np.asarray(o["pts"][jb], float).copy(), a=t["id"], ia=i_x, b=o["id"], ib=jb, clock=self.clock, jumped=True)); t["x"].append(i_x)
            return q, h, Q
        return None

    # ------------------------------------------------------------------ branches
    def branches(self, t):
        """Peaks to the side seen along t, grouped by where their ring points fall: one candidate per group."""
        p = self.p; obs = []
        for i, lst in enumerate(t["side"]):
            for (a, pr, d, jn, L) in lst: obs.append((i, a, pr, d, t["pts"][i] + L * np.array([np.cos(a), np.sin(a)]), jn))
        used = [False] * len(obs); out = []
        for s in sorted(range(len(obs)), key=lambda k: -obs[k][2]):
            if used[s]: continue
            grp = [k for k in range(len(obs)) if not used[k] and abs(obs[k][0] - obs[s][0]) <= 8 and np.hypot(*(obs[k][4] - obs[s][4])) <= 6.0 + 0.25 * np.hypot(*(obs[s][4] - t["pts"][obs[s][0]]))]
            for k in grp: used[k] = True
            if len({obs[k][0] for k in grp}) >= p["branch_obs"] and obs[s][2] >= p["tau_branch"] and max(obs[k][5] for k in grp) >= p["branch_jn"]:
                i, a, pr, d, q, _ = obs[s]; out.append(dict(parent=t["id"], index=i, q=q, h=a, prob=pr, d=d, n=len(grp)))
        return out

    def push(self, prio, item):
        self.qn += 1; heapq.heappush(self.queue, (-prio, self.qn, item))

    def attach_point(self, o, q, h, k):
        """index of the point of track o where a branch starting at q with heading h meets it"""
        u = np.array([np.cos(h), np.sin(h)]); best = k; bd = np.inf
        for i in range(max(k - 12, 0), min(k + 13, len(o["pts"]))):
            v = o["pts"][i] - q; s = -(v @ u); perp = abs(v[0] * u[1] - v[1] * u[0])
            if s > 0 and perp < bd: bd = perp; best = i
        return best

    # ------------------------------------------------------------------ the whole field
    def run(self, seeds, verbose=False):
        """seeds: list of dict(p, h, d) (position, heading, diameter estimate in um)."""
        p = self.p; t0 = time.time()
        for s in seeds: self.push(float(s["d"]), dict(kind="seed", **s))
        n_seed = n_branch = 0
        while self.queue:
            _, _, it = heapq.heappop(self.queue)
            if it["kind"] == "seed":
                pos = np.asarray(it["p"], float)
                if not self.F.inside(pos, 2) or self.traced(pos, None, R=3.0) is not None: continue
                near = self.hash.near(pos, 14.0)
                if any(d <= max(2.5, self.tracks[tid]["r"][min(i, len(self.tracks[tid]["r"]) - 1)] + 1.0) for d, tid, i in near if self.tracks[tid]["r"] and not self.tracks[tid].get("dead")): continue
                Q = self.ask(pos, it["h"], self.zoom_for(it["d"]))
                if Q["onv"] < p["tau_on"]: continue
                pos = pos + Q["off"] * (np.hypot(*Q["off"]) < 6 / Q["z"]); Q = self.ask(pos, it["h"], Q["z"])
                ws = self.ways(Q); fw = [w for w in ws if abs(w[0]) < np.radians(60)]; bw = [w for w in ws if abs(w[0]) > np.radians(120)]
                if Q["onv"] < p["tau_on"] or not ((fw and max(w[1] for w in fw) >= p["tau_seed"]) or (bw and max(w[1] for w in bw) >= p["tau_seed"])): continue
                if p["d_min"] and Q["d0"] < p["d_min"]: continue
                n_seed += 1; self.clock += 1
                a = self.new_track(pos, it["h"], dict(kind="open", seed=True)); a["z0"] = Q["z"]; self.log.append(dict(clock=self.clock, what="seed", p=pos.copy())); self.grow(a)
                b = self.new_track(pos, it["h"] + np.pi, dict(kind="twin", track=a["id"])); b["excl"][a["id"]] = (0, 6); b["z0"] = Q["z"]; self.grow(b)
                a["start"] = dict(kind="twin", track=b["id"])
                if self.length(a) + self.length(b) < p["min_len"] and all(x["end"]["kind"] in ("free", "edge") for x in (a, b)):
                    a["dead"] = b["dead"] = True; continue
                for x in (a, b):
                    for c in self.branches(x): self.push(c["d"], dict(kind="branch", **c))
            else:
                o = self.tracks[it["parent"]]
                if o.get("dead"): continue
                q = np.asarray(it["q"], float)
                if not self.F.inside(q, 2): continue
                ro = o["r"][min(it["index"], len(o["r"]) - 1)]
                # a traced vessel already leaves here (it joined or was spawned): nothing to do
                busy = False
                for d, tid, i in self.hash.near(q, 14.0):
                    x = self.tracks[tid]
                    if x.get("dead") or i >= len(x["pts"]) or (tid == o["id"] and abs(i - it["index"]) <= 14): continue
                    if d <= max(3.0, 0.8 * x["r"][min(i, len(x["r"]) - 1)]): busy = True; break
                if busy: continue
                Q = self.ask(q, it["h"], self.zoom_for(it["d"])); w = self.way_on(Q, tau=p["tau_go"])
                if w is None or Q["onv"] < p["tau_on"]: continue
                # a 'branch' that runs along its parent inside the parent's ribbon is the parent seen again
                hb = it["h"] + w[0]; ub = np.array([np.cos(hb), np.sin(hb)]); dpar = min(np.hypot(*(q - o["pts"][i])) for i in range(max(it["index"] - 8, 0), min(it["index"] + 9, len(o["pts"]))))
                if dpar <= ro + 1.0 and abs(float(ub @ self.tangent(o, it["index"]))) > np.cos(np.radians(p["merge_angle"])): continue
                k = self.attach_point(o, q, it["h"] + w[0], it["index"]); self.clock += 1
                b = self.new_track(o["pts"][k], it["h"], dict(kind="branch", track=o["id"], index=k, prob=it["prob"]))
                b["pts"].append(q); b["head"].append(it["h"]); b["clock"].append(self.clock); b["excl"][o["id"]] = (k - 16, k + 16); b["z0"] = Q["z"]
                # the twin of the parent near its start is the same vessel as the parent there
                tw = o["start"].get("track") if o["start"]["kind"] == "twin" else None
                if tw is not None and k <= 16: b["excl"][tw] = (0, 16 - k)
                self.log.append(dict(clock=self.clock, what="branch", p=np.asarray(o["pts"][k]).copy(), q=q.copy())); self.grow(b)
                beyond = self.length(b) - max(ro, 0.0)
                if b["end"]["kind"] in ("free", "edge") and beyond < p["min_branch"]: b["dead"] = True; continue
                n_branch += 1
                for c in self.branches(b): self.push(c["d"], dict(kind="branch", **c))
        self.stats = dict(seeds=n_seed, branches=n_branch, tracks=sum(not t.get("dead") for t in self.tracks), queries=self.F.n, seconds=time.time() - t0, crossings=len(self.crossings))
        if verbose: print(self.stats, flush=True)
        return self


def seeds_from_fit(Fit, every=10.0):
    """Seeds from the consolidated fit: points along every fitted piece, with its direction and width; wide and
    well-evidenced pieces first (the tracker itself decides whether a seed lies on a vessel)."""
    from .. import graphx as GX
    G = GX.graph_of(Fit); conf = Fit.get("conf") or [{}] * len(G["edges"]); out = []
    for k, e in enumerate(G["edges"]):
        P = e["path"]; n = len(P)
        if n < 5: continue
        ev = float(conf[k].get("evidence", 1.0)) if k < len(conf) else 1.0
        idx = np.arange(n // 2 % int(every), n, int(every)) if n > every else np.array([n // 2])
        for i in idx:
            a, b = max(i - 3, 0), min(i + 3, n - 1); v = P[b] - P[a]
            out.append(dict(p=P[i].copy(), h=float(np.arctan2(v[1], v[0])), d=float(2 * e["r"][i] * UM + 0.01 * min(ev, 50.0)), edge=k))
    return out

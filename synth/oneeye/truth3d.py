"""Exact truth of a one-eye recording, for every frame, and a converter to the V4.1 truth files the tracker reads.

Written by synth.oneeye.record into BURST_truth3d/:

  truth3d.npz   per centreline sample (every 2 µm, edges oriented along their mean flow, u -> v):
                  edge (N,), s_um, xyz_patch (N, 3) (V4.1's flat tissue: x, y along it, z depth), xyz_eye (N, 3)
                  (the globe: eye coordinates), d_um (lumen width), u_rbc_mm_s (mean red-cell speed, positive
                  along the edge), tangent_eye (N, 3)
                per edge: kind, layer, vessel, u, v, q_pl_s (mean flow, >= 0 after orienting), start (E + 1,)
                per node: xyz_patch, xyz_eye, degree, type (boundary / continuation / diverging / converging / mixed)
                per frame (mid-exposure and the exposure's ends): G (T, 3, 3) eye -> lab, h (T, 3) the eye's centre,
                  flow_scale (T, E) every edge's flow over its mean (the pulse; sign: + along the edge)
                the camera: C, a, r, d, Zf, Z0, telecentric, um_per_px, W, H
  crossings.json  crossings in frame 0's image: the two edges, which is in front (nearer the camera along its
                  axis), where (px), the axial gap; junctions (nodes of degree >= 3) with their edges and type

Truth3D(dir).frame(k) projects every sample through frame k's pose: pixel, axial distance, defocus, in-frame flag
and the red-cell velocity in pixels per frame (signed, along the image). write_legacy(dir, out) writes truth.pkl,
camera.npz and clean.npz in the V4.1 layout (see its docstring for what is approximate).
"""
from __future__ import annotations

import json
import math
import os
import pickle

import numpy as np

from ..lamp import Pose


def _orient(spl, q):
    from ..twin.video import reverse_spline
    return (reverse_spline(spl), True) if q < 0 else (spl, False)


def write(oe, rig, ses, R, keep, out):
    from .. import haemodynamics
    from ..twin import hsnet
    flow, E, net = ses.flow, ses.E, ses.net
    rows = dict(edge=[], s=[], xyz=[], d=[], u=[], tan=[])
    per_edge = dict(kind=[], layer=[], vessel=[], u=[], v=[], q=[], eye_edge=[])
    for i, (e, se) in enumerate(zip(E, net.edges)):
        q = float(flow.flow[i])
        spl, rev = _orient(e["spline"], q)
        g = hsnet.geometry(spl, step=hsnet.SAMPLE_UM)
        d = 2 * g["r"]
        aspect = float(e["meta"].get("aspect", 1.0))
        hd = float(flow.hd[i])
        ht_s = haemodynamics.tube_haematocrit(d * math.sqrt(aspect), hd)
        Q = abs(q)
        u_mean = Q / (np.pi * (0.5 * d) ** 2 * aspect)
        u_rbc = np.where(ht_s > 1e-6, u_mean * hd / np.maximum(ht_s, 1e-6), u_mean)
        n = len(g["s"])
        rows["edge"].append(np.full(n, i)); rows["s"].append(g["s"]); rows["xyz"].append(g["xyz"]); rows["d"].append(d)
        rows["u"].append(u_rbc); rows["tan"].append(g["tangent"])
        u, v = (se.v, se.u) if rev else (se.u, se.v)
        per_edge["kind"].append(se.kind); per_edge["layer"].append(int(e["layer"])); per_edge["vessel"].append(int(se.vessel))
        per_edge["u"].append(int(u)); per_edge["v"].append(int(v)); per_edge["q"].append(Q); per_edge["eye_edge"].append(int(keep[i]))
    xyz = np.vstack(rows["xyz"])
    xyz_eye = rig.frame.to_eye(xyz)
    # the tangent on the globe: difference of neighbouring samples' eye points
    tan_p = np.vstack(rows["tan"])
    xe2 = rig.frame.to_eye(xyz + 0.5 * tan_p)
    xe1 = rig.frame.to_eye(xyz - 0.5 * tan_p)
    tan_e = xe2 - xe1
    tan_e /= np.maximum(np.linalg.norm(tan_e, axis=1, keepdims=True), 1e-12)
    counts = [len(x) for x in rows["s"]]
    start = np.r_[0, np.cumsum(counts)]
    # nodes
    nodes = np.asarray(net.nodes, float)
    deg = np.zeros(len(nodes), int); n_in = np.zeros(len(nodes), int)
    for u, v in zip(per_edge["u"], per_edge["v"]):
        deg[u] += 1; deg[v] += 1; n_in[v] += 1
    ntype = np.array(["boundary" if n_ in net.boundary else "continuation" if deg[n_] == 2 else
                      "diverging" if n_in[n_] == 1 and deg[n_] >= 3 else "converging" if deg[n_] - n_in[n_] == 1 and deg[n_] >= 3 else
                      ("mixed" if deg[n_] >= 3 else "end") for n_ in range(len(nodes))])
    # frames: the pose at mid-exposure and at the exposure's ends
    o = ses.scene.optics
    NF = ses.NF
    frac = o.exposure_s * o.fps
    G = np.zeros((NF, 3, 3)); Hc = np.zeros((NF, 3)); G0 = np.zeros((NF, 3, 3)); G1 = np.zeros((NF, 3, 3)); H0 = np.zeros((NF, 3)); H1 = np.zeros((NF, 3))
    for k in range(NF):
        for (Ga, Ha), t in (((G, Hc), k + 0.5 * frac), ((G0, H0), k), ((G1, H1), k + frac)):
            p = R.pose(t)
            Ga[k], Ha[k] = p.G, p.h
    q_mean = np.asarray(flow.flow, float)
    period = 1.0 / o.fps
    fs = np.ones((NF, len(E)), np.float32)
    for k in range(NF):
        tmid = (k + 0.5 * frac) * period
        fs[k] = np.clip(np.where(np.abs(q_mean) > 1e-12, flow.flow_at(tmid) / np.where(np.abs(q_mean) > 1e-12, q_mean, 1.0), 0.0), -4, 4)
    p0 = R.pose(0.5 * frac)
    np.savez_compressed(f"{out}/truth3d.npz",
        edge=np.concatenate(rows["edge"]).astype(np.int32), s_um=np.concatenate(rows["s"]).astype(np.float32),
        xyz_patch=xyz.astype(np.float32), xyz_eye=xyz_eye, d_um=np.concatenate(rows["d"]).astype(np.float32),
        u_rbc_mm_s=np.concatenate(rows["u"]).astype(np.float32), tangent_eye=tan_e.astype(np.float32), start=start,
        kind=np.array(per_edge["kind"]), layer=np.array(per_edge["layer"]), vessel=np.array(per_edge["vessel"]),
        u=np.array(per_edge["u"]), v=np.array(per_edge["v"]), q_pl_s=np.array(per_edge["q"]), patient_edge=np.array(per_edge["eye_edge"]),
        node_xyz_patch=nodes, node_xyz_eye=rig.frame.to_eye(nodes), node_degree=deg, node_type=ntype,
        G=G, h=Hc, G_open=G0, h_open=H0, G_close=G1, h_close=H1, flow_scale=fs,
        C=p0.C, a=p0.a, r=p0.r, d=p0.d, Zf=p0.Zf, Z0=p0.Z0, telecentric=p0.telecentric, um_per_px=rig.um, W=rig.W, H=rig.H,
        fps=o.fps, exposure_s=o.exposure_s, patch_c=rig.frame.c, patch_e1=rig.frame.e1, patch_e2=rig.frame.e2,
        patch_centre=np.array(rig.frame.centre_xy), R=rig.frame.R)
    T = Truth3D(out)
    json.dump(dict(crossings=T.crossings(0), junctions=T.junctions(0)), open(f"{out}/crossings.json", "w"), indent=1, default=float)
    if getattr(R, "clean0", None) is not None:
        np.save(f"{out}/clean0.npy", R.clean0.astype(np.float32))


class Truth3D:
    def __init__(self, d):
        self.dir = d
        z = np.load(f"{d}/truth3d.npz", allow_pickle=False)
        self.z = {k: z[k] for k in z.files}
        self.um, self.W, self.H = float(self.z["um_per_px"]), int(self.z["W"]), int(self.z["H"])
        self.tele = bool(self.z["telecentric"])

    def pose(self, k, when="mid"):
        z = self.z
        Gk, hk = {"mid": (z["G"], z["h"]), "open": (z["G_open"], z["h_open"]), "close": (z["G_close"], z["h_close"])}[when]
        return Pose(G=Gk[k], h=hk[k], C=z["C"], a=z["a"], r=z["r"], d=z["d"], Zf=float(z["Zf"]), Z0=float(z["Z0"]), telecentric=self.tele)

    def project_eye(self, p_eye, k, when="mid"):
        p = self.pose(k, when)
        M, m = p.M()
        cam = p_eye @ M.T + m
        X, Y, Z = cam[:, 0], cam[:, 1], cam[:, 2]
        if not self.tele:
            X, Y = X * p.Z0 / Z, Y * p.Z0 / Z
        return np.stack([X / self.um + self.W / 2.0, Y / self.um + self.H / 2.0], 1), Z, Z - p.Zf

    def frame(self, k):
        """Every sample in frame k: px (N, 2), axial Z and defocus (µm), in_frame, signed red-cell velocity in px per
        frame along the image (N, 2) (the pulse included), and the per-sample edge, width and depth."""
        z = self.z
        px, Z, D = self.project_eye(z["xyz_eye"], k)
        px2, _, _ = self.project_eye(z["xyz_eye"] + z["tangent_eye"], k)
        step = px2 - px                                    # image px per µm along the vessel
        u = z["u_rbc_mm_s"] * z["flow_scale"][k][z["edge"]]                  # mm/s = µm/ms, signed by the pulse
        vel = step * (u * 1000.0 / float(z["fps"]))[:, None]               # px per frame
        inside = (px[:, 0] >= 0) & (px[:, 0] < self.W) & (px[:, 1] >= 0) & (px[:, 1] < self.H)
        facing = (z["xyz_eye"] @ (self.pose(k).G.T @ -z["a"])) > 0          # the half of the globe towards the camera
        return dict(px=px, Z=Z, defocus=D, in_frame=inside & facing, vel_px_per_frame=vel, edge=z["edge"], d_um=z["d_um"],
                    depth_um=z["xyz_patch"][:, 2], u_rbc_mm_s=u)

    def junctions(self, k):
        z = self.z
        out = []
        pxn, Zn, _ = self.project_eye(z["node_xyz_eye"], k)
        for n_ in np.flatnonzero(z["node_degree"] >= 3):
            edges = [int(i) for i in np.flatnonzero((z["u"] == n_) | (z["v"] == n_))]
            if 0 <= pxn[n_, 0] < self.W and 0 <= pxn[n_, 1] < self.H:
                out.append(dict(node=int(n_), type=str(z["node_type"][n_]), edges=edges, px=[float(pxn[n_, 0]), float(pxn[n_, 1])],
                                depth_um=float(z["node_xyz_patch"][n_, 2])))
        return out

    def crossings(self, k, gap_px=1.0, step=3):
        """Places in frame k where two edges that share no node overlap in the image: one row per crossing cluster
        with the front edge (smaller axial distance there), the back one, the pixel and the axial gap."""
        from scipy.spatial import cKDTree
        f = self.frame(k)
        z = self.z
        sel = np.flatnonzero(f["in_frame"])[::step]
        px, e, dpx = f["px"][sel], f["edge"][sel], 0.5 * f["d_um"][sel] / self.um
        tree = cKDTree(px)
        pairs = tree.query_pairs(r=float(2 * dpx.max() + gap_px), output_type="ndarray")
        if len(pairs) == 0:
            return []
        i, j = pairs[:, 0], pairs[:, 1]
        ok = (e[i] != e[j]) & (np.linalg.norm(px[i] - px[j], axis=1) <= dpx[i] + dpx[j] + gap_px)
        i, j = i[ok], j[ok]
        # edges sharing a node continue each other: not a crossing
        share = np.array([len({z["u"][a], z["v"][a]} & {z["u"][b], z["v"][b]}) > 0 for a, b in zip(e[i], e[j])], bool) if len(i) else np.zeros(0, bool)
        i, j = i[~share], j[~share]
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        f2 = self.project_eye(z["xyz_eye"][sel] + z["tangent_eye"][sel], k)[0]
        step_img = f2 - px
        step_img /= np.maximum(np.linalg.norm(step_img, axis=1, keepdims=True), 1e-9)
        rows = []
        keys = np.minimum(e[i], e[j]) * 100000 + np.maximum(e[i], e[j])
        for key in np.unique(keys):
            m = keys == key
            ii, jj = i[m], j[m]
            P = 0.5 * (px[ii] + px[jj])
            # overlap points of one pair of edges, joined when within 6 px: each group is one place where they meet
            n = len(P)
            pr = cKDTree(P).query_pairs(6.0, output_type="ndarray")
            G = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(n, n)) if len(pr) else coo_matrix((n, n))
            ncomp, lab = connected_components(G, directed=False)
            for c in range(ncomp):
                q = np.flatnonzero(lab == c)
                a_, b_ = ii[q], jj[q]
                Za, Zb = f["Z"][sel[a_]], f["Z"][sel[b_]]
                ea, eb = int(e[a_[0]]), int(e[b_[0]])
                front, back = (ea, eb) if np.median(Za) < np.median(Zb) else (eb, ea)
                cosang = abs(float(np.median(np.einsum("ij,ij->i", step_img[a_], step_img[b_]))))
                angle = math.degrees(math.acos(min(1.0, cosang)))
                extent = float(np.ptp(P[q], axis=0).max()) if len(q) > 1 else 0.0
                width = float(max(dpx[a_].max(), dpx[b_].max()) * 2)
                kind = "crossing" if angle >= 20.0 and extent <= 3.0 * width + 6.0 else "alongside"
                rows.append(dict(kind=kind, front=front, back=back, px=P[q].mean(0).tolist(), angle_deg=round(angle, 1), extent_px=round(extent, 1),
                                 axial_gap_um=float(np.median(np.abs(Za - Zb))), front_kind=str(z["kind"][front]), back_kind=str(z["kind"][back])))
        return rows


def affine_fit(src, dst):
    """Least-squares similarity (rotation, shift; no scale) dst ~ R (src - c) + c + t about c = frame centre."""
    a, b = src.mean(0), dst.mean(0)
    A, B = src - a, dst - b
    th = math.atan2(float((A[:, 0] * B[:, 1] - A[:, 1] * B[:, 0]).sum()), float((A * B).sum()))
    return th, a, b


def _overlap_labels(T, f0, edges, z, d):
    """The per-sample labels the tracker's data preparation reads beside px: overlap_above (another
    vessel lies in front of this sample in frame 0's image: its footprints overlap and its axial distance is smaller),
    overlap_below (this sample lies in front of another vessel), and od_own (the vessel's own optical density at the
    sample: frame 0's noise-free optical density there, where nothing overlaps; under or over another vessel the
    median of the edge's free samples). Edges that share a node do not count as overlapping within one calibre plus
    10 px of that node (a junction is not a crossing)."""
    from scipy.spatial import cKDTree
    px, Z, inf = f0["px"], f0["Z"], f0["in_frame"]
    e_of = z["edge"]
    r_px = 0.5 * z["d_um"] / T.um
    idx = np.flatnonzero(inf)
    above = np.zeros(len(px), bool)
    below = np.zeros(len(px), bool)
    nodes_of = {i: (int(z["u"][i]), int(z["v"][i])) for i in range(len(z["start"]) - 1)}
    pxn, _, _ = T.project_eye(z["node_xyz_eye"], 0)
    if len(idx):
        tr = cKDTree(px[idx])
        rmax = float(r_px[idx].max())
        for a_, nb in zip(idx, tr.query_ball_point(px[idx], r_px[idx] + rmax)):
            nb = idx[np.asarray(nb, int)]
            nb = nb[e_of[nb] != e_of[a_]]
            if not len(nb):
                continue
            dist = np.linalg.norm(px[nb] - px[a_], axis=1)
            nb = nb[dist <= r_px[a_] + r_px[nb]]
            if not len(nb):
                continue
            ea = int(e_of[a_])
            keep = np.ones(len(nb), bool)
            for k_, b_ in enumerate(nb):
                shared = set(nodes_of[ea]) & set(nodes_of[int(e_of[b_])])
                for n_ in shared:
                    if np.linalg.norm(px[a_] - pxn[n_]) < 2 * (r_px[a_] + r_px[b_]) + 10.0:
                        keep[k_] = False
            nb = nb[keep]
            if len(nb):
                above[a_] = bool((Z[nb] < Z[a_]).any())
                below[a_] = bool((Z[nb] > Z[a_]).any())
    od = None
    if os.path.exists(f"{d}/clean0.npy"):
        cl = np.load(f"{d}/clean0.npy")
        od = -np.log(np.clip(cl / float(np.median(cl)), 1e-3, None))
    H, W = (od.shape if od is not None else (T.H, T.W))
    for e in edges:
        a, b = z["start"][e["i"]], z["start"][e["i"] + 1]
        e["overlap_above"], e["overlap_below"] = above[a:b], below[a:b]
        if od is None:
            e["od_own"] = np.full(b - a, 0.1)
            continue
        ix = np.clip(np.round(e["px"][:, 0]).astype(int), 0, W - 1)
        iy = np.clip(np.round(e["px"][:, 1]).astype(int), 0, H - 1)
        v = od[iy, ix].astype(float)
        free = ~(above[a:b] | below[a:b]) & e["inside"]
        fill = float(np.median(v[free])) if free.any() else float(np.median(v))
        v = np.where(free, v, fill)
        v[~e["inside"]] = 0.0
        e["od_own"] = v
        e["visible"] = e["inside"] & (v >= 0.01)


def write_legacy(d, out=None, every=1):
    """V4.1's truth layout from the exact truth: truth.pkl (edges and nodes with px in the reference = frame 0's exact
    image), camera.npz (each frame's best similarity to frame 0, in the convention of V4.1's camera.npz: reference px p
    is seen at R(rotation) (p - c) + c + (dx, dy)) and clean.npz (od_clean of frame 0's noise-free vessel image).
    Approximate: the per-frame map is a similarity, so the parallax of depth and the change of foreshortening within
    the recording are left out; camera.npz carries their size per frame (resid_rms_px, resid_max_px, and by depth).
    Only every `every`-th frame with at least 50 shared samples is fitted (camera.npz's `measured`); the others take
    dx, dy and rotation interpolated linearly in time between fitted frames (the nearest fitted frame beyond the
    ends) and NaN residuals. od_own (from frame 0's noise-free image), overlap_above/below and visible are computed
    by _overlap_labels; V4.1's blur labels are not."""
    out = out or d
    T = Truth3D(d)
    z = T.z
    f0 = T.frame(0)
    W, H = T.W, T.H
    c = np.array([W / 2.0, H / 2.0])
    NF = len(z["G"])
    dx = np.zeros(NF); dy = np.zeros(NF); rot = np.zeros(NF); measured = np.zeros(NF, bool)
    rms, mx, deep, shallow = (np.full(NF, np.nan) for _ in range(4))
    sel0 = f0["in_frame"]
    dep = z["xyz_patch"][:, 2]
    for k in range(0, NF, every):
        fk = T.frame(k)
        s = sel0 & fk["in_frame"]
        if s.sum() < 50:
            continue
        P, Q = f0["px"][s], fk["px"][s]
        th = affine_fit(P, Q)[0]
        Rm = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        pred = (P - c) @ Rm.T + c
        t = (Q - pred).mean(0)
        res = np.linalg.norm(pred + t - Q, axis=1)
        dx[k], dy[k], rot[k] = t[0], t[1], th
        measured[k] = True
        rms[k], mx[k] = float(np.sqrt((res ** 2).mean())), float(res.max())
        deep[k] = float(np.median(res[dep[s] > 250])) if (dep[s] > 250).any() else np.nan
        shallow[k] = float(np.median(res[dep[s] < 120])) if (dep[s] < 120).any() else np.nan
    if measured.any():
        kk, km = np.flatnonzero(~measured), np.flatnonzero(measured)
        for arr in (dx, dy, rot):
            arr[kk] = np.interp(kk, km, arr[km])
    np.savez(f"{out}/camera.npz", dx_px=dx, dy_px=dy, rotation_rad=rot, measured=measured, resid_rms_px=rms, resid_max_px=mx,
             resid_median_deep_px=deep, resid_median_shallow_px=shallow,
             convention="reference pixel p (frame 0's exact image) is seen in frame k at about R(rotation_k) (p - c) + c + (dx_k, dy_k), "
                        "c = (W/2, H/2); the exact per-frame image is truth3d.Truth3D.frame(k); resid_* give the similarity's error per frame; "
                        "frames not measured are interpolated in time (resid_* NaN)")
    edges = []
    for i in range(len(z["start"]) - 1):
        a, b = z["start"][i], z["start"][i + 1]
        px = f0["px"][a:b]
        inside = f0["in_frame"][a:b]
        edges.append(dict(i=i, u=int(z["u"][i]), v=int(z["v"][i]), kind=str(z["kind"][i]), layer=int(z["layer"][i]), vessel=int(z["vessel"][i]),
                          s=z["s_um"][a:b], xyz=z["xyz_patch"][a:b], xyz_eye=z["xyz_eye"][a:b], px=px, d_um=z["d_um"][a:b],
                          u_rbc_mm_s=z["u_rbc_mm_s"][a:b], depth=z["xyz_patch"][a:b, 2], defocus_um=f0["defocus"][a:b], inside=inside,
                          visible=inside, Q_pl_s=float(z["q_pl_s"][i]), patient_edge=int(z["patient_edge"][i])))
    _overlap_labels(T, f0, edges, z, d)
    pxn, _, _ = T.project_eye(z["node_xyz_eye"], 0)
    nodes = [dict(i=int(n_), xyz=z["node_xyz_patch"][n_], xyz_eye=z["node_xyz_eye"][n_], px=pxn[n_], degree=int(z["node_degree"][n_]),
                  type=str(z["node_type"][n_])) for n_ in range(len(z["node_degree"]))]
    xing = json.load(open(f"{d}/crossings.json"))
    truth = dict(W=W, H=H, NF=NF, um=T.um, fps=float(z["fps"]), raw_camera=True, camera=dict(dx_px=dx, dy_px=dy, rotation_rad=rot),
                 edges=edges, nodes=nodes, junctions=xing["junctions"], crossings=xing["crossings"],
                 convention="px: frame 0's exact image through the true camera (truth3d); later frames: camera.npz's similarity, "
                            "or truth3d.Truth3D.frame(k) for the exact image")
    pickle.dump(truth, open(f"{out}/truth.pkl", "wb"), protocol=4)
    if os.path.exists(f"{d}/clean0.npy"):
        cl = np.load(f"{d}/clean0.npy")
        bg = float(np.median(cl))
        np.savez_compressed(f"{out}/clean.npz", od_clean=-np.log(np.clip(cl / bg, 1e-3, None)).astype(np.float32), clean=cl,
                            note="frame 0's noise-free vessel transmission (no texture, no light fall-off)")
    return dict(resid_rms_px_median=float(np.median(rms[rms > 0])) if (rms > 0).any() else 0.0,
                resid_max_px=float(mx[measured].max()) if measured.any() else float("nan"),
                resid_deep_median_px=_nanmedian(deep), resid_shallow_median_px=_nanmedian(shallow))


def _nanmedian(a):
    a = np.asarray(a, float)
    return float(np.median(a[np.isfinite(a)])) if np.isfinite(a).any() else float("nan")

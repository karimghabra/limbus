"""Truth of the synthetic eye's bursts (the hyperspline twin's virtual exam) for the session test: each burst's true
pose, the true vessels in tissue coordinates, and the scoring rules of the virtual-exam map score (mosaic_score.py):
a true sample (every 2 um along a true vessel of 10 um and wider with at least 1 % own contrast) is found when a
fitted point lies within 3 px + a quarter of its diameter; a fitted point is right when it lies that close to a
sample that counts, ignored when it lies only on truth that does not count."""
import os, json, pickle
import numpy as np
from scipy.spatial import cKDTree
from limbusmap import mosaic as M
from limbusmap.mosaic import UM

CUTOFF, RE_TRUE = 10.0, 12500.0


def add_truth(F, burst_dir):
    """F (a field of register.py) gets its true pose and axis point (as mosaic.load_field)"""
    tdir = burst_dir + "_truth"; cam = np.load(os.path.join(tdir, "camera.npz")); st = json.load(open(os.path.join(burst_dir, "settings.json")))
    W, H = F["raw_size"]; k = int(F["merge"]["ref"]); ox, oy = F["origin"]; fov = st["fov_um"]
    F["true_axis"] = np.array([W / 2 + cam["dx_px"][k], H / 2 + cam["dy_px"][k]]) - np.array([ox, oy], float)
    F["true_pose"] = np.array([0.5 * (fov[0] + fov[1]), 0.5 * (fov[2] + fov[3]), float(cam["rotation_rad"][k])])
    F["truth_dir"] = tdir
    return F


def global_truth(burst_dirs):
    E = {}
    for b in burst_dirs:
        n = os.path.basename(b); td = b + "_truth"; T = pickle.load(open(os.path.join(td, "truth.pkl"), "rb")); pe = np.load(os.path.join(td, "patient_edges.npy"))
        for e in T["edges"]:
            pid = int(pe[e["i"]]); g = E.get(pid)
            if g is None:
                g = E[pid] = dict(pid=pid, xyz=np.asarray(e["xyz"], np.float64), d_um=np.asarray(e["d_um"], np.float32), od={}, d_med=float(np.median(e["d_um"])))
            g["od"][n] = np.asarray(e["od_own"], np.float32)
    for g in E.values(): g["od_max"] = np.max(np.stack(list(g["od"].values())), 0)
    return E


def samples(E, to_px, inside):
    xy, d, cnt = [], [], []
    for e in E.values():
        p = to_px(e["xyz"]); ins = inside(p)
        if not ins.any(): continue
        j = np.flatnonzero(ins); xy.append(p[j]); d.append(e["d_um"][j]); cnt.append((e["od_max"][j] >= 0.01) & (e["d_med"] >= CUTOFF))
    return dict(xy=np.vstack(xy), d=np.concatenate(d), counts=np.concatenate(cnt))


def vessel_score(P, S):
    tol = 3.0 + 0.25 * S["d"] / UM; c = S["counts"]
    ft = cKDTree(P); dist, _ = ft.query(S["xy"][c]); found = dist <= tol[c]
    dd, ii = cKDTree(S["xy"][c]).query(P); hit = dd <= tol[c][ii]
    ign = np.zeros(len(P), bool)
    if (~c).any(): dd, ii = cKDTree(S["xy"][~c]).query(P); ign = ~hit & (dd <= tol[~c][ii])
    fp = ~hit & ~ign
    return dict(recall=float(found.mean()), precision=float(hit.sum() / max(hit.sum() + fp.sum(), 1)), centreline_um=float(np.median(dist[found]) * UM))


def fit_gauge(P_map, E, G0, rounds=5, reach=8.0):
    """the one similarity transform of the whole map onto the true vessels (tissue px = s R map + t)"""
    T = np.vstack([e["xyz"][(e["od_max"] >= 0.01), :2] for e in E.values() if e["d_med"] >= CUTOFF]) / UM; tree = cKDTree(T)
    s, Rm, t = G0; P = P_map[::3]
    for _ in range(rounds):
        q = s * P @ Rm.T + t; d, i = tree.query(q); ok = d <= reach
        if ok.sum() < 100: break
        s, Rm, t = M.similarity(P[ok], T[i[ok]])
    return s, Rm, t


def map_score(fields, poses, Mg, E, Re=M.RE_UM):
    """registration error against the true poses (best depth), and the merged network against the true vessels"""
    zs = np.arange(0, 401, 10.0); errs = [M.registration_error(fields, poses, z, Re) for z in zs]; e = min(errs, key=lambda x: x["rms_um"])
    origin = np.asarray(Mg["origin"], float); owner = Mg["owner"]; Hm, Wm = owner.shape
    P = np.vstack([p["P"] for p in Mg["pieces"]])
    s, Rm, t = fit_gauge(P + origin, E, e["G"])
    to_px = lambda xyz: ((xyz[:, :2] / UM - t) @ Rm) / s - origin

    def inside(p):
        ix, iy = np.round(p[:, 0]).astype(int), np.round(p[:, 1]).astype(int); ok = (ix >= 0) & (ix < Wm) & (iy >= 0) & (iy < Hm); ok[ok] = owner[iy[ok], ix[ok]] >= 0; return ok
    vs = vessel_score(P, samples(E, to_px, inside))
    return dict(registration_rms_um=e["rms_um"], registration_p90_um=e["p90_um"], **vs)

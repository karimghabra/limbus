"""A small burst output folder as limbusmap writes it with --keep-steps, made in seconds: a synthetic field (three
vessels, one crossing another, on noise) through the real fit with the step recorder (consol.fit, thin.cut, the network
file), and the preprocessing steps from stand-in scan, plan, merge, patch and frame files. Used by test_steps.py and by
the recorder's Analysis-tab tests (tests/test_analysis_tab.py)."""
import os, json, csv
import numpy as np

H, W, T, FPS = 200, 320, 40, 30.0


def _segment_distance(xx, yy, a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); d = b - a
    t = np.clip(((xx - a[0]) * d[0] + (yy - a[1]) * d[1]) / max(d @ d, 1e-9), 0, 1)
    return np.hypot(xx - (a[0] + t * d[0]), yy - (a[1] + t * d[1]))


def field(seed=3):
    """mean optical density, residual-variance z and the valid mask of a field with three vessels"""
    from scipy import ndimage as ndi
    rng = np.random.default_rng(seed); yy, xx = np.mgrid[0:H, 0:W].astype(float)
    od = np.zeros((H, W)); vz = rng.normal(0.0, 1.0, (H, W))
    for a, b, r, depth in (((0, 60), (W - 1, 120), 6.0, 0.22), ((200, 0), (215, H - 1), 3.0, 0.16), ((60, 75), (130, H - 1), 2.5, 0.14)):
        dist = _segment_distance(xx, yy, a, b)
        od += depth * np.sqrt(np.clip(1 - (dist / r) ** 2, 0, None)); vz += 7.0 * np.exp(-0.5 * (dist / max(r * 0.7, 1.0)) ** 2)
    od = ndi.gaussian_filter(od, 1.0) + rng.normal(0.0, 0.004, (H, W))
    return od.astype(np.float32), vz.astype(np.float32), np.ones((H, W), bool)


def fitted(d):
    """the fit of the field with every step recorded into d/steps, and fit/network.json (as fitfield.py does)"""
    from limbusmap import consol, thin, steps as ST, vessels as VS
    od, vz, valid = field()
    os.makedirs(os.path.join(d, "field"), exist_ok=True)
    mean8 = np.clip(200 - 600 * od, 1, 255).astype(np.uint8)
    np.savez_compressed(os.path.join(d, "field", "maps.npz"), mean_od=od, residual_var_z=vz, valid=valid, mean8=mean8, count=np.full((H, W), T, np.uint16))
    rec = ST.Recorder(d)
    F = consol.fit(od, vz, valid, rec=rec)
    R, S, info = thin.cut(F, od, vz, valid, 10.0, rec=rec)
    V = VS.vessel_paths(R) if R["export"] else []
    for k, v in enumerate(V):                                   # stand-in speeds: every other vessel reportable
        v["v"], v["score"], v["conf"] = (2.0 if k % 3 else -3.0), 0.5, (0.4 if k % 2 == 0 else 0.0)
        v["reportable"] = k % 2 == 0
        v["d_um"] = float(R.get("vessel_d_um", {}).get(v["id"], np.nan)); v["d_from"] = R.get("vessel_d_from", {}).get(v["id"], "")
    ST.write_network(d, R, V, FPS, valid.shape)
    rec.speed(V, FPS, {"direction confidence above": 0.05})
    rec.save()
    json.dump(dict(name=os.path.basename(d), ok=True, vessels=len(V), steps=True), open(os.path.join(d, "fit.json"), "w"))
    return F, R, V


def stats(d, V):
    """stats/vessels.csv with the columns the viewers read"""
    os.makedirs(os.path.join(d, "stats"), exist_ok=True)
    with open(os.path.join(d, "stats", "vessels.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["recording", "vessel", "d_um", "speed_um_s", "speed_px_frame", "speed_reportable"])
        for v in V:
            sp = abs(v["v"]) * 3.26 * FPS
            w.writerow([os.path.basename(d), v["id"], f"{v['d_um']:.2f}", f"{sp:.1f}" if v["reportable"] else "", f"{v['v']:.3f}", "true" if v["reportable"] else "false"])


def raw_inputs(d, burst_dir):
    """what the preprocessing leaves behind (scan, plan, merge, one patch, the stabilised frames) and the burst's frames"""
    from PIL import Image
    rng = np.random.default_rng(1); os.makedirs(burst_dir, exist_ok=True)
    od, _, _ = field()
    for i in range(T):                                          # the sensor: the field shifted a little per frame
        a = np.clip(3000 * np.exp(-np.roll(od, (i % 5, i % 7), (0, 1))) + rng.normal(0, 20, od.shape), 0, 4095).astype(np.uint16)
        Image.fromarray(a[:H - 10, :W - 12]).save(os.path.join(burst_dir, f"frame_{i:06d}.tif"))
    step = np.zeros((T, 2), np.float32); step[1:, 0] = 0.5
    np.savez_compressed(os.path.join(d, "scan.npz"), fine=rng.uniform(0.5, 1.0, (T, 1, 2)).astype(np.float32), coarse=np.ones((T, 1, 2), np.float32),
                        step=step, resp=np.ones(T, np.float32), mean=np.full(T, 2000, np.float32), sat=np.zeros(T, np.float32), n=T, fps=FPS, shape=np.array([H - 10, W - 12]))
    json.dump(dict(ok=True, frames=T, fps=FPS, span=[2, T], ref=20, chunks=[[2, T]], tiles=[[0, 0, H - 10, W - 12]], sharp_share=0.9, eye_range_px=[3.0, 4.0]),
              open(os.path.join(d, "plan.json"), "w"))
    json.dump(dict(ok=True, ref=20, origin=[-4, -5], canvas=[H, W], shown=[1.0] * (T - 2), frames=T - 2, frames_fitted=T - 4, patches=1, seam_px=dict(median=0.4)),
              open(os.path.join(d, "merge.json"), "w"))
    st = np.lib.format.open_memmap(os.path.join(d, "field", "stab8.npy"), mode="w+", dtype=np.uint8, shape=(T - 2, H, W))
    st[:] = np.clip(200 - 600 * od, 1, 255).astype(np.uint8)[None]; del st
    p = os.path.join(d, "patches", "c0_t00"); os.makedirs(p, exist_ok=True)
    gated = [i for i in range(T - 2) if i not in (10, 11, 12)]
    json.dump(dict(ok=True, gated=gated, fix=[0 if i < 10 else 1 for i in gated], sel=list(range(len(gated))), fix_lengths=[10, len(gated) - 10]), open(os.path.join(p, "meta.json"), "w"))


def burst_output(d, burst_dir, pre=True):
    """the whole folder: fit with steps, statistics and (pre) the preprocessing steps"""
    os.makedirs(d, exist_ok=True)
    F, R, V = fitted(d)
    stats(d, V)
    if pre:
        from limbusmap import steps as ST
        raw_inputs(d, burst_dir)
        ST.write_pre(d, burst_dir)
    return F, R, V


def learned_output(d, F, R, V, mode="learned-lifelike"):
    """a learned annotator's results beside the folder's own (annotate.py's files and steps), made without torch or
    weights: the fixture's network stands in for the tracker's, with stand-in learned diameters, heat maps and one
    provisional heat-map junction"""
    import pickle, copy
    from limbusmap import annotators as AN, steps as ST
    od_dir = AN.out_dir(d, mode); os.makedirs(os.path.join(od_dir, "fit"), exist_ok=True)
    R = copy.deepcopy(R); V = copy.deepcopy(V)
    for v in V:
        v["d_learned_raw_um"] = 0.9 * v["d_um"] if np.isfinite(v["d_um"]) else 12.0; v["d_learned_col_um"] = 0.8 * v["d_learned_raw_um"]
        v["d_learned_um"] = v["d_learned_raw_um"] if np.isfinite(v["d_um"]) and v["d_um"] < AN.LEARNED_D_MAX_UM else float("nan")
    for j in R["junctions"]: j["heat"], j["heat_confirmed"] = 0.7, True
    R["provisional"] = dict(source="dense_lf.pt", rule="stand-in", junctions=[dict(p=np.array([100.0, 80.0]), heat=0.8)],
                            confirmed=len(R["junctions"]), network_junctions=len(R["junctions"]))
    pickle.dump(R, open(os.path.join(od_dir, "fit", "resolved.pkl"), "wb")); pickle.dump(V, open(os.path.join(od_dir, "fit", "vessels.pkl"), "wb"))
    ST.write_network(od_dir, R, V, FPS, (H, W), annotator=mode)
    yy, xx = np.mgrid[0:H, 0:W]; q = np.stack([np.zeros((H, W)), np.exp(-((xx - 100) ** 2 + (yy - 80) ** 2) / 20.0), np.exp(-((xx - 207) ** 2 + (yy - 100) ** 2) / 20.0)]).astype(np.float32)
    D = dict(lumen={v["id"]: v["d_learned_raw_um"] for v in V}, column={}, queries=len(V), views=2, step=24)
    rec = ST.Recorder(d, annotator=mode)
    seeds = [dict(p=np.asarray(v["path"][len(v["path"]) // 2], float)) for v in V]
    paths = {k: os.path.join("models", f) for k, f in AN.MODES[mode]["models"].items()}
    rec.learned(mode, R, D, q, paths, seeds, dict(seed_every=10.0, tau_go=0.5, cone=60.0, d_ref=60.0), (0.4, 0.6))
    rec.speed(V, FPS, {"direction confidence above": 0.05})
    rec.save()
    json.dump(dict(name=os.path.basename(d), ok=True, annotator=mode, fps=FPS, vessels=len(V), steps=True), open(os.path.join(od_dir, "fit.json"), "w"))
    stats(od_dir, V)
    return R, V

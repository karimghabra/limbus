"""From the per-frame scan of a burst: the span to use, the reference frame, the tiles and the chunks.

Sharpness of a frame: the fine band (1.5-3 px) of the log frame against each block's own best (its 90th percentile
over the burst), median over the blocks with the most vessel-scale structure. A frame is sharp when it reaches 0.75 of
the burst's 95th percentile. The span is the stretch of at most 20 s with the most sharp frames, trimmed to its first
and last sharp frame. The reference frame is the sharpest of the sharp frames near the span's median eye position.
Tiles overlap by at least 96 px; chunks have at most 400 frames (memory).
Usage: plan.py SCAN.npz OUT.json

Ported from the whole-field playback prototype (plan.py), unchanged."""
import sys, json, numpy as np

SPAN_S, CHUNK, TH, TW, OV, MIN_FRAMES = 20.0, 400, 380, 576, 96, 40


def axis(n, tmax, ov):
    if n <= tmax: return [0], n
    k = int(np.ceil((n - ov) / (tmax - ov))); t = int(np.ceil((n + (k - 1) * ov) / k)); t += t % 2
    return [int(round(o)) for o in np.linspace(0, n - t, k)], t


def focus(z):
    fine, coarse = z["fine"].astype(np.float64), z["coarse"].astype(np.float64)
    cm = np.median(coarse, 0); info = cm >= np.percentile(cm, 50)
    return np.median((fine / np.maximum(np.percentile(fine, 90, 0), 1e-12))[:, info], 1)


def plan(z):
    T = int(z["n"]); fps = float(z["fps"]); H, W = (int(v) for v in z["shape"]); p = dict(frames=T, fps=fps, shape=[H, W], ok=False)
    if T < MIN_FRAMES: p["why"] = f"{T} frames: too short"; return p
    if float(z["mean"].max()) < 1.0: p["why"] = "blank frames (every pixel 0)"; return p
    rel = focus(z); sharp = rel >= 0.75 * np.percentile(rel, 95); traj = np.cumsum(z["step"].astype(np.float64), 0)
    N = min(T, int(round(SPAN_S * fps)), 3 * CHUNK); cs = np.r_[0, np.cumsum(sharp)]
    s = int(np.argmax(cs[N:] - cs[:-N])) if T > N else 0; e = s + N
    ii = np.flatnonzero(sharp[s:e])
    if len(ii) < 20: p["why"] = f"{len(ii)} sharp frames in the best {N}: too few"; return p
    s, e = s + int(ii[0]), s + int(ii[-1]) + 1
    if e - s < 30: p["why"] = "sharp span too short"; return p
    sh = np.flatnonzero(sharp[s:e]) + s; med = np.median(traj[sh], 0); d = np.linalg.norm(traj[sh] - med, axis=1)
    near = sh[d <= max(3.0, np.percentile(d, 10))]; g = int(near[np.argmax(rel[near])])
    nch = int(np.ceil((e - s) / CHUNK)); cb = np.round(np.linspace(s, e, nch + 1)).astype(int)
    ys, th = axis(H, TH, OV); xs, tw = axis(W, TW, OV)
    q = np.percentile(traj[sh] - med, [5, 95], 0)
    p.update(ok=True, span=[s, e], span_s=(e - s) / fps, ref=g, chunks=[[int(a), int(b)] for a, b in zip(cb[:-1], cb[1:])], tiles=[[y, x, th, tw] for y in ys for x in xs],
             sharp_share=float(sharp[s:e].mean()), sharp_share_burst=float(sharp.mean()), focus_rel=[float(v) for v in np.percentile(rel[s:e], [10, 50, 90])],
             eye_range_px=[float(q[1, 0] - q[0, 0]), float(q[1, 1] - q[0, 1])], step_px=float(np.median(np.linalg.norm(z["step"][s:e], axis=1))), sat=float(z["sat"][s:e].mean()))
    return p


if __name__ == "__main__":
    z = np.load(sys.argv[1]); p = plan(z); json.dump(p, open(sys.argv[2], "w"), indent=1)
    print(sys.argv[1].split("/")[-1][:-4], {k: (round(v, 2) if isinstance(v, float) else v) for k, v in p.items() if k not in ("tiles",)}, len(p.get("tiles", [])), "tiles")

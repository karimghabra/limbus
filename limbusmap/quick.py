"""A quick look at one burst, for use between recordings: its sharp frames held still on one reference frame and
averaged, nothing more. That mean image is enough to place the burst on the map of the session so far (register.py);
the vessel fit is left for the full run.

    frames   the burst's scan and plan (the same files the full run reuses): the in-focus span and its reference frame
    still    up to 120 sharp frames near the reference's eye position, each registered to the reference frame
             (phase correlation of the vessel-scale structure at half scale, kept when the frames then correlate)
    mean     optical density of the mean against a 30 px background; the field is where at least 60 % of the used
             frames have data

Writes <name>.npz (od, valid, mean8, info) into the given folder."""
import os, sys, json, time
import numpy as np, cv2

MAX_FRAMES, MIN_FRAMES, MIN_CC = 120, 8, 0.3


def _read(p):
    from PIL import Image
    with Image.open(p) as im: return np.asarray(im).astype(np.float32)


def _struct(a, s=0.5):
    """vessel-scale structure of a raw frame at scale s (band-pass of the log frame)"""
    L = np.log(np.maximum(a, 1.0)); L = cv2.resize(L, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return (cv2.GaussianBlur(L, (0, 0), 1.0) - cv2.GaussianBlur(L, (0, 0), 6.0)).astype(np.float32)


def quick_field(burst_dir, scan_npz, plan, out_npz):
    from . import plan as PL
    t0 = time.time(); fs = sorted(f for f in os.listdir(burst_dir) if f.lower().endswith((".tif", ".tiff")))
    rel = PL.focus(np.load(scan_npz)); sharp = rel >= 0.75 * np.percentile(rel, 95)
    s0, s1 = plan["span"]; ref = int(plan["ref"])
    # frames near the reference in time order of closeness (the eye drifts: near in time is near in position)
    cand = [i for i in sorted(range(s0, s1), key=lambda i: abs(i - ref)) if sharp[i]][:3 * MAX_FRAMES]
    R = _read(os.path.join(burst_dir, fs[ref])); H, W = R.shape; sr = _struct(R); win = cv2.createHanningWindow(sr.shape[::-1], cv2.CV_32F)
    acc = np.zeros((H, W), np.float64); cnt = np.zeros((H, W), np.float32); used = 0
    for i in cand:
        if used >= MAX_FRAMES: break
        a = R if i == ref else _read(os.path.join(burst_dir, fs[i]))
        if a.max() <= 0: continue
        if i != ref:
            sa = _struct(a); (dx, dy), _ = cv2.phaseCorrelate(sr, sa, win); dx, dy = 2 * dx, 2 * dy
            M = np.float32([[1, 0, -dx], [0, 1, -dy]])
            b = cv2.warpAffine(sa, np.float32([[1, 0, -dx / 2], [0, 1, -dy / 2]]), sa.shape[::-1], flags=cv2.INTER_LINEAR, borderValue=0)
            m = cv2.warpAffine(np.ones_like(sa), np.float32([[1, 0, -dx / 2], [0, 1, -dy / 2]]), sa.shape[::-1], flags=cv2.INTER_NEAREST, borderValue=0) > 0
            if m.sum() < 0.3 * m.size or np.corrcoef(sr[m], b[m])[0, 1] < MIN_CC: continue
            a = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_CUBIC, borderValue=0)
            mk = cv2.warpAffine(np.ones((H, W), np.float32), M, (W, H), flags=cv2.INTER_NEAREST, borderValue=0) > 0
        else: mk = np.ones((H, W), bool)
        mk &= a > 0; acc[mk] += a[mk]; cnt[mk] += 1; used += 1
    if used < MIN_FRAMES:
        return dict(ok=False, why=f"only {used} frames could be held still on the reference frame", frames=used, t_s=time.time() - t0)
    valid = cnt >= 0.6 * used; mean = np.where(valid, acc / np.maximum(cnt, 1), 0).astype(np.float32)
    sat = mean >= 0.97 * (65535.0 if mean.max() > 4096 else 4095.0); valid &= ~sat
    valid = cv2.erode(valid.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    m = valid.astype(np.float32); f = np.where(valid, mean, 0)
    bg = cv2.GaussianBlur(f, (0, 0), 30.0) / np.maximum(cv2.GaussianBlur(m, (0, 0), 30.0), 1e-3)
    od = np.where(valid, np.log(np.maximum(bg, 1.0)) - np.log(np.maximum(mean, 1.0)), 0).astype(np.float32)
    lo, hi = np.percentile(mean[valid], [1, 99.5]) if valid.any() else (0, 1)
    mean8 = np.where(valid, np.clip((mean - lo) / max(hi - lo, 1e-3) * 255, 0, 255), 0).astype(np.uint8)
    info = dict(ok=True, frames=used, ref=ref, span=[s0, s1], t_s=round(time.time() - t0, 1), valid_share=float(valid.mean()))
    np.savez_compressed(out_npz, od=od, valid=valid, mean8=mean8, info=json.dumps(info))
    return info

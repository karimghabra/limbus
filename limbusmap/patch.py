"""One patch = one tile of the sensor over one chunk of raw frames, through the unchanged preprocessing:
crop -> foundation.py (headless; every fixation warped into the anchor fixation's reference frame, cubic) ->
the frames the fit reads (fixations of >= 10 frames) -> density / gamma, 9-frame running-mean residual.

Same code path as limbus_fit.select_frames / load_foundation / prep.py, with two differences that the whole-field
merge needs: (1) the field of a patch is not cut to pixels seen in 60 % of its frames (the eye moves the tile's
window over the tissue; a pixel a tile sees for 30 % of the frames is seen by its neighbour for the rest, and
the 60 % rule is applied to the merged count); (2) a fixation whose average does not match the anchor's average
after foundation's alignment (correlation of the vessel-scale structure under 0.5, or under 6000 px in common) is left out:
foundation keeps every fixation, and a tile the eye has left by more than its own size has nothing to align on;
(3) nothing of size (T, H, W) is kept in memory twice.

Writes OUT/: maps.npz (sum_od, count, sumsq, mean_stab, fit_ok, quiet, density), hv.npy (float16, fitted frames),
stab.npy (uint16 DN, every gated frame, 0 = no data), meta.json.
Usage: patch.py RAW.npy Y0,X0,H,W F0,F1 FPS OUT [...]   (RAW.npy: the span's raw frames, (N, H, W) uint16; more
  patches may follow, five arguments each: they run one after the other in the same process)
Ported from the whole-field playback prototype (fnd_patch.py); the notebook is the repository's own
(foundation_headless.py)."""
import os, sys, json, time, gc, shutil, traceback
import numpy as np, cv2
from .sysutil import peak_gb

MIN_FIX, GAMMA, SLOW = 10, 0.8, 9
MIN_CC, MIN_OVERLAP = 0.5, 6000           # a fixation counts as aligned to the anchor from this correlation up, measured on at least this many pixels


def write_burst(raw, crop, f0, f1, fps, dst):
    from PIL import Image
    os.makedirs(dst, exist_ok=True); y0, x0, h, w = crop
    for i in range(f0, f1): Image.fromarray(np.ascontiguousarray(raw[i, y0:y0 + h, x0:x0 + w])).save(os.path.join(dst, f"frame_{i - f0:06d}.tif"))
    json.dump(dict(capture=dict(effective_fps=fps), acquisition_requested=dict(width=w, height=h, requested_fps=fps)), open(os.path.join(dst, "manifest.json"), "w"))


def running_mean_by_fix(X, fix, w, rows=64):
    """r12.running_mean_by_fix, in blocks of rows (the same numbers, a fraction of the memory)."""
    out = np.empty_like(X)
    for n in np.unique(fix):
        idx = np.where(fix == n)[0]; c = len(idx)
        for r in range(0, X.shape[1], rows):
            cs = np.concatenate([np.zeros((1,) + X[0, r:r + rows].shape, np.float64), np.cumsum(X[idx, r:r + rows], 0, dtype=np.float64)])
            for j in range(c):
                a = max(0, min(j - w // 2, c - w)); b = min(a + w, c); a = max(a, 0)
                out[idx[j], r:r + rows] = (cs[b] - cs[a]) / (b - a)
    return out


def on_anchor(d):
    """Is every fixation really on the anchor? foundation keeps a fixation whatever its alignment came to; a tile that
    the eye has left by more than its own size has nothing to align on. Each fixation's average, in the anchor's frame,
    is compared with the anchor's average where both have data (vessel-scale structure, correlation: 0.84-0.95 for
    aligned fixations, 0.03-0.11 for those foundation's own misfit flags, on the 11-27 recordings).
    d: the notebook's definitions (anchor, fixations, anchor_to_reference, aligned_fixation_averages).
    Returns the maps from the anchor's frame to each fixation's, the correlations, and which fixations are on the anchor."""
    anchor = int(d["anchor"]); fixations = d["fixations"]
    A = [np.asarray(d["anchor_to_reference"](fx), np.float64) for fx in fixations]

    def det(a):                                                 # vessel-scale structure (3-12 px), no-data left out of the blurs
        a = np.asarray(a, np.float32); m = (a > 0).astype(np.float32); L = np.log(np.maximum(a, 1.0)) * m
        nb = lambda sg: cv2.GaussianBlur(L, (0, 0), sg) / np.maximum(cv2.GaussianBlur(m, (0, 0), sg), 1e-3)
        return nb(3.0) - nb(12.0)
    aa = np.asarray(fixations[anchor]["average"], np.float32); da = det(aa); fix_cc = []
    for n in range(len(fixations)):
        if n == anchor: fix_cc.append(1.0); continue
        b = np.asarray(d["aligned_fixation_averages"][n], np.float32); mk = cv2.erode(((aa > 0) & (b > 0)).astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
        fix_cc.append(float(np.corrcoef(da[mk], det(b)[mk])[0, 1]) if mk.sum() >= MIN_OVERLAP else float("nan"))
    return A, fix_cc, [bool(np.isfinite(c) and c >= MIN_CC) for c in fix_cc]


def to_anchor_frames(d, A, on_anchor, stab=None):
    """Every gated frame's temporal density (the notebook's temporal_frame) in the anchor's frame, (T, H, W) float32 with
    NaN where there is no data; a fixation that is not on the anchor has no data. stab, if given, receives the
    stabilised frames in the anchor's frame (uint16 DN, 0 = no data). Returns the stack, each frame's fixation and its
    number in the recording."""
    anchor = int(d["anchor"]); fixations = d["fixations"]; H, W = d["frame_shape"]

    def to_anchor(img, n):                                       # as foundation_run.py (round 21: cubic; missing data warped separately)
        if n == anchor: return np.asarray(img, np.float32)
        a = np.asarray(img, np.float32); bad = ~np.isfinite(a)
        o = cv2.warpPerspective(np.where(bad, 0, a), A[n], (W, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        wgt = cv2.warpPerspective((~bad).astype(np.float32), A[n], (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        o[wgt < 0.999] = np.nan
        return o
    T = sum(len(fx["frames"]) for fx in fixations)
    temporal = np.full((T, H, W), np.nan, np.float32); fix = np.zeros(T, int); gated = np.zeros(T, int); k = 0
    gi = np.asarray(d["gated_indices"])
    for n, fx in enumerate(fixations):
        sf = d["stabilized_fixations"][n]
        for i in range(len(fx["frames"])):
            if on_anchor[n]:
                if stab is not None:
                    s = np.asarray(sf[i], np.float32); s[s <= 0] = np.nan
                    stab[k] = np.clip(np.nan_to_num(to_anchor(s, n), nan=0.0), 0, 65535).astype(np.uint16)
                temporal[k] = to_anchor(d["temporal_frame"](n, i), n)
            elif stab is not None: stab[k] = 0                  # a fixation that is not on the anchor: no data
            fix[k] = n; gated[k] = int(gi[fx["frames"][i]]); k += 1
    return temporal, fix, gated


def fitted_frames(fix, on_anchor):
    """The frames the fit reads: limbus_fit.select_frames (fixations of MIN_FIX frames or more that are on the anchor;
    no cap: the chunk is the cap)."""
    return np.sort(np.concatenate([np.where(fix == n)[0] for n in np.unique(fix) if (fix == n).sum() >= MIN_FIX and on_anchor[n]] + [np.zeros(0, int)])).astype(int)


def residual(Dn, fix):
    """The fitted frames' temporal densities Dn (T, H, W) float32, NaN = no data, become the residual video in place:
    density / gamma, minus each pixel's mean, sign turned so vessels are positive (r12.pre_from_foundation, mode
    "fnd"), minus its running mean over SLOW frames within each fixation (r12.residual, limbus_fit.load_foundation),
    0 where there is no data. Returns the residual (Dn itself), each pixel's mean, its count of frames with data and
    the sum over frames of the squared residual after a 1 px blur (as limbus_fit.evidence_maps)."""
    H, W = Dn.shape[1:]; fin = np.isfinite(Dn); cnt = fin.sum(0)
    Dn /= GAMMA
    with np.errstate(all="ignore"): m = np.nan_to_num(np.nanmean(Dn, 0))
    np.copyto(Dn, m[None], where=~fin); Dn -= m[None]; Dn *= -1                          # H = -(D - m)
    Dn -= running_mean_by_fix(Dn, fix, SLOW); Dn[~fin] = 0
    sumsq = np.zeros((H, W), np.float64)
    for h_ in Dn: sumsq += cv2.GaussianBlur(h_, (0, 0), 1.0) ** 2
    return Dn, m, cnt, sumsq


NEEDS = ("anchor", "fixations", "anchor_to_reference", "aligned_fixation_averages", "frame_shape", "stabilized_fixations",
         "temporal_frame", "gated_indices", "final_background_fits", "quiet_pixels", "raw_burst")     # what is read from the notebook


def one(nb, rawp, crop, f0, f1, fps, out):
    """One patch through the notebook module nb (foundation_headless.load); writes OUT/ (see the module's docstring)."""
    out = os.path.abspath(out); os.makedirs(out, exist_ok=True); t0 = time.time(); meta = dict(crop=list(crop), f0=f0, f1=f1, fps=fps, ok=False)
    burst = os.path.join(out, "burst_crop"); work = os.path.join(out, "work"); cwd = os.getcwd()
    try:
        raw = np.load(rawp, mmap_mode="r"); write_burst(raw, crop, f0, f1, fps, burst); del raw
        os.environ["LIMBUS_BURST"] = burst; os.makedirs(work, exist_ok=True); os.chdir(work)
        meta["notebook"] = "notebooks/foundation.py"
        _, d = nb.app.run(); os.chdir(cwd); meta["t_foundation_s"] = time.time() - t0
        anchor = int(d["anchor"]); fixations = d["fixations"]; H, W = d["frame_shape"]
        A, fix_cc, on_anchor_ = on_anchor(d)
        if os.environ.get("FND_DEBUG"): np.savez_compressed(os.path.join(out, "averages.npz"), anchor=np.asarray(fixations[anchor]["average"], np.float32), aligned=np.asarray(d["aligned_fixation_averages"], np.float32), fix_cc=np.array(fix_cc))
        T = sum(len(fx["frames"]) for fx in fixations)
        stab = np.lib.format.open_memmap(os.path.join(out, "stab.npy"), mode="w+", dtype=np.uint16, shape=(T, H, W))
        temporal, fix, gated = to_anchor_frames(d, A, on_anchor_, stab)
        gi = np.asarray(d["gated_indices"])
        fit_a = d["final_background_fits"][anchor]; fit_ok = np.asarray(fit_a["ok"], bool); density = np.asarray(fit_a["OD"], np.float32)
        quiet = np.asarray(d["quiet_pixels"][anchor], bool)
        meta.update(n_raw=int(len(d["raw_burst"])), n_gated=int(T), anchor=anchor, fix_lengths=[int(len(fx["frames"])) for fx in fixations],
                    ref_raw=[int(gi[fx["reference"]]) for fx in fixations], to_anchor=[a.tolist() for a in A], fix_cc=[None if not np.isfinite(c) else round(c, 3) for c in fix_cc], on_anchor=on_anchor_,
                    misfit=[float(fx.get("misfit", np.nan)) if np.isfinite(fx.get("misfit", np.nan)) else None for fx in fixations])
        del d, fit_a; gc.collect(); stab.flush()
        cov = {n: float(np.mean([np.isfinite(temporal[i])[fit_ok].mean() for i in np.where(fix == n)[0][::4]])) for n in np.unique(fix)} if fit_ok.any() else {}
        sel = fitted_frames(fix, on_anchor_)
        meta.update(gated=gated.tolist(), fix=fix.tolist(), sel=sel.tolist(), cover={int(k_): v for k_, v in cov.items()})
        if len(sel) >= MIN_FIX:
            Dn = temporal[sel]; del temporal
            Hv, m, cnt, sumsq = residual(Dn, fix[sel]); del Dn
            np.save(os.path.join(out, "hv.npy"), Hv.astype(np.float16)); del Hv
            ms = np.zeros((H, W), np.float64); mc = np.zeros((H, W), np.int32)
            for j in sel: s = stab[j]; ms += s; mc += s > 0
            np.savez_compressed(os.path.join(out, "maps.npz"), sum_od=(m * cnt).astype(np.float32), count=cnt.astype(np.uint16), sumsq=sumsq.astype(np.float32),
                                mean_stab=(ms / np.maximum(mc, 1)).astype(np.float32), fit_ok=fit_ok, quiet=quiet, density=density)
            meta["ok"] = True
        else: meta["error"] = f"no fixation of {MIN_FIX} frames or more among {T} gated frames"
        del stab
    except Exception as e:
        meta["error"] = f"{type(e).__name__}: {e}"; meta["trace"] = traceback.format_exc()[-3000:]
    os.chdir(cwd); gc.collect()
    shutil.rmtree(burst, ignore_errors=True); shutil.rmtree(work, ignore_errors=True)
    meta["t_s"] = time.time() - t0; meta["peak_gb"] = peak_gb()
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"))
    print("patch", os.path.basename(out), "ok" if meta["ok"] else "FAILED " + meta.get("error", ""), {k: (round(v, 1) if isinstance(v, float) else v) for k, v in meta.items() if k in ("n_raw", "n_gated", "fix_lengths", "fix_cc", "t_s", "peak_gb")}, len(meta.get("sel", [])), "fitted", flush=True)


def main():
    """patch.py RAW Y0,X0,H,W F0,F1 FPS OUT [RAW Y0,X0,H,W F0,F1 FPS OUT ...]: the patches one after the other in this
    process (the notebook is read and its packages imported once); a patch whose meta.json exists is skipped."""
    a = sys.argv[1:]
    if not a or len(a) % 5: raise SystemExit(__doc__)
    from . import foundation_headless
    nb = foundation_headless.load(needs=NEEDS)
    for k in range(0, len(a), 5):
        rawp, crop, fr, fps, out = a[k:k + 5]
        if os.path.exists(os.path.join(out, "meta.json")): continue
        f0, f1 = (int(v) for v in fr.split(","))
        one(nb, rawp, tuple(int(v) for v in crop.split(",")), f0, f1, float(fps), out)


if __name__ == "__main__":
    main()

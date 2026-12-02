"""Annotated playback of one burst: the stabilised frames of the whole field with every vessel in its own colour
(neighbouring vessels never share one), junctions (white dots), T-contacts (white rings), crossings (yellow rings)
and, on every vessel with a reportable flow direction, arrowheads that travel along it at the measured speed (so an
arrowhead that keeps pace with the cells says the speed is right, one that runs against them says it is wrong).

A frame is shown when three quarters of the tiles kept it (the preprocessing drops blurred frames tile by tile; half
of the tiles when that leaves under half of the frames); where
a shown frame has no data (a tile dropped it, the eye has carried that tissue out of the sensor, a dust spot) the
picture keeps what was last seen there, and the mean image before anything was seen. Places inside the field that no
frame has data for (the preprocessing leaves out glare) are flat light grey.
Every shown frame is played, at 30 frames per second or the recording's rate if lower (every 2nd frame when that would run over 25 s); the header gives the time in
the recording, so dropped frames show as jumps. H.264, rate-capped to stay under 20 MB.
Usage: playback.py DIR NAME [OUTDIR]

Ported from the whole-field playback prototype (playback.py); ffmpeg from imageio-ffmpeg."""
import sys, os, json, glob, pickle, subprocess, time, numpy as np, cv2

UM, MAXW, HEAD, MAX_MB = 3.26, 1920, 58, 19.0
PAL = ["#4aa3ff", "#ff9f40", "#5fd35f", "#ff6b6b", "#c39bff", "#ff9bd6", "#3fe0f0", "#e6e64a", "#d9a38f", "#7fe0a0", "#b0b0ff", "#ffc078", "#00d0a0", "#ff70ff", "#a0d0ff", "#d0ff70"]
PAL = [tuple(int(h[i:i + 2], 16) for i in (5, 3, 1)) for h in PAL]
def _ffmpeg():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def colours(V, R):
    """greedy colouring: vessels that meet at a node or lie within 6 px of each other anywhere get different colours"""
    from scipy.spatial import cKDTree
    if not V: return []
    pts = np.vstack([v["path"][::3] for v in V]); lab = np.concatenate([np.full(len(v["path"][::3]), k) for k, v in enumerate(V)]); tree = cKDTree(pts)
    nb = [set() for _ in V]
    for i, j in tree.query_pairs(6.0, output_type="ndarray"):
        a, b = int(lab[i]), int(lab[j])
        if a != b: nb[a].add(b); nb[b].add(a)
    col = [-1] * len(V); order = sorted(range(len(V)), key=lambda k: -len(V[k]["path"]))
    for n, k in enumerate(order):
        used = {col[j] for j in nb[k] if col[j] >= 0}; c = n % len(PAL)
        for o in range(len(PAL)):
            if (c + o) % len(PAL) not in used: c = (c + o) % len(PAL); break
        col[k] = c
    return col


def text(img, s, org, scale=0.52, col=(235, 235, 235), th=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)
    return org[0] + cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, th)[0][0]


def main():
    d, name = sys.argv[1:3]; outdir = sys.argv[3] if len(sys.argv) > 3 else d; os.makedirs(outdir, exist_ok=True); t0 = time.time()
    plan = json.load(open(d + "/plan.json")); mj = json.load(open(d + "/merge.json")); fj = json.load(open(d + "/fit.json")); fps = plan["fps"]; s0, s1 = plan["span"]
    m = np.load(d + "/field/maps.npz"); valid = m["valid"].astype(bool); mean8 = m["mean8"]; st = np.load(d + "/field/stab8.npy", mmap_mode="r"); N = st.shape[0]
    fit_ok = bool(fj.get("ok"))
    from scipy import ndimage as ndi
    hole = ndi.binary_fill_holes(mean8 > 0) & (mean8 == 0)           # inside the field, never any data
    R = pickle.load(open(d + "/fit/resolved.pkl", "rb")) if fit_ok else dict(junctions=[], crossings=[]); V = pickle.load(open(d + "/fit/vessels.pkl", "rb")) if fit_ok else []
    # crop to the field, scale to at most MAXW
    box = valid if valid.any() else (mean8 > 0); ys, xs = np.where(box); pad = 12
    y0, y1, x0, x1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, box.shape[0]), max(xs.min() - pad, 0), min(xs.max() + pad + 1, box.shape[1])
    sc = min(1.0, MAXW / (x1 - x0)); Wo = int(round((x1 - x0) * sc)) // 2 * 2; Ho = int(round((y1 - y0) * sc)) // 2 * 2
    Wv = max(Wo, 960); padx = (Wv - Wo) // 2                                                  # narrow fields: room for the header
    P = lambda p: (np.asarray(p, float) - (x0, y0) + 0.5) * sc
    # static overlay
    ov = np.zeros((Ho, Wo, 3), np.uint8); al = np.zeros((Ho, Wo), np.uint8); col = colours(V, R)
    for v, c in sorted(zip(V, col), key=lambda vc: -len(vc[0]["path"])):
        pts = np.round(P(v["path"]) * 16).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(ov, [pts], False, PAL[c], 2, cv2.LINE_AA, 4); cv2.polylines(al, [pts], False, 165, 2, cv2.LINE_AA, 4)
    X = [x for x in R["crossings"] if x["kind"] in ("crossing", "contact")]; I = lambda p: tuple(np.round(P(p) * 16).astype(int).tolist())
    for x in X:
        cv2.circle(ov, I(x["p"]), 9 * 16, (0, 235, 255), 2, cv2.LINE_AA, 4); cv2.circle(al, I(x["p"]), 9 * 16, 255, 2, cv2.LINE_AA, 4)
    for j in R["junctions"]:
        if j["kind"] == "t-contact":
            cv2.circle(ov, I(j["p"]), 5 * 16, (255, 255, 255), 2, cv2.LINE_AA, 4); cv2.circle(al, I(j["p"]), 5 * 16, 255, 2, cv2.LINE_AA, 4)
        else:
            cv2.circle(ov, I(j["p"]), 5 * 16, (20, 20, 20), -1, cv2.LINE_AA, 4); cv2.circle(ov, I(j["p"]), 4 * 16 - 8, (255, 255, 255), -1, cv2.LINE_AA, 4); cv2.circle(al, I(j["p"]), 5 * 16, 255, -1, cv2.LINE_AA, 4)
    A = (al.astype(np.float32) / 255)[..., None]; ovp = ov.astype(np.float32) * A; inv = 1 - A
    # arrows: positions travel v px per raw frame along the path
    flows = []
    for v in V:
        if not v.get("reportable"): continue
        p = P(v["path"]); seg = np.linalg.norm(np.diff(p, axis=0), axis=1); s = np.r_[0, np.cumsum(seg)]
        if s[-1] < 30: continue
        n = max(1, int(s[-1] // 70)); flows.append(dict(p=p, s=s, L=s[-1], n=n, v=v["v"] * s[-1] / max(len(v["path"]) - 1, 1)))
    def arrows(img, t):
        for f in flows:
            sp = f["L"] / f["n"]; pos = (np.arange(f["n"]) * sp + sp / 2 + f["v"] * t) % f["L"]
            for q in pos:
                if q < 6 or q > f["L"] - 6: continue
                k = min(int(np.searchsorted(f["s"], q)), len(f["p"]) - 1); a = f["p"][max(k - 2, 0)]; b = f["p"][min(k + 2, len(f["p"]) - 1)]; tg = b - a; nrm = np.linalg.norm(tg)
                if nrm < 1e-6: continue
                tg = tg / nrm * np.sign(f["v"]); c = f["p"][k]; nr = np.array([-tg[1], tg[0]])
                tri = np.round(np.array([c + 6.5 * tg, c - 4.5 * tg + 4.5 * nr, c - 4.5 * tg - 4.5 * nr]) * 16).astype(np.int32)
                cv2.fillPoly(img, [tri], (255, 255, 255), cv2.LINE_AA, 4); cv2.polylines(img, [tri], True, (15, 15, 15), 1, cv2.LINE_AA, 4)
    # frames to show and the rate
    shown = np.asarray(mj.get("shown", [1.0] * N)); shown_all = shown; idx = np.flatnonzero(shown >= 0.75)
    if len(idx) < max(40, 0.5 * (shown >= 0.5).sum()): idx = np.flatnonzero(shown >= 0.5)       # few frames that nearly all tiles kept: those that half of them kept
    if len(idx) < 2: idx = np.flatnonzero(shown > 0) if (shown > 0).sum() >= 2 else np.arange(N)
    step = 1
    while len(idx[::step]) / min(30.0, fps / step) > 25.0: step += 1       # long spans: every 2nd (3rd) frame, so that the rate cap leaves more bits per frame
    idx = idx[::step]; rate = min(30.0, fps / step); dur = len(idx) / rate; speed = rate * step / fps
    nt = sum(j["kind"] == "t-contact" for j in R["junctions"]); nj = len(R["junctions"]) - nt; nrep = sum(bool(v.get("reportable")) for v in V)
    head = np.full((HEAD, Wv, 3), 24, np.uint8); fs_ = 0.52 if Wv >= 1500 else 0.42
    text(head, f"burst {name}   {fps:.1f} fps   frames {s0}-{s1 - 1} of {plan['frames']} ({(s1 - s0) / fps:.1f} s)   field {x1 - x0 - 2 * pad} x {y1 - y0 - 2 * pad} px ({(x1 - x0 - 2 * pad) * UM / 1000:.1f} x {(y1 - y0 - 2 * pad) * UM / 1000:.1f} mm)"
         + ("" if fit_ok else "   NO NETWORK: " + str(fj.get("why", ""))[:60]), (10, 22), fs_)
    x = text(head, f"{len(V)} vessels, each its own colour     ", (10, 46), fs_)
    cv2.circle(head, (x + 6, 41), 5, (255, 255, 255), -1, cv2.LINE_AA); x = text(head, f"{nj} junctions     ", (x + 18, 46), fs_)
    cv2.circle(head, (x + 6, 41), 5, (255, 255, 255), 2, cv2.LINE_AA); x = text(head, f"{nt} T-contacts     ", (x + 18, 46), fs_)
    cv2.circle(head, (x + 9, 41), 8, (0, 235, 255), 2, cv2.LINE_AA); x = text(head, f"{len(X)} crossings     ", (x + 24, 46), fs_)
    tri = np.array([[x + 14, 41], [x + 2, 36], [x + 2, 46]], np.int32); cv2.fillPoly(head, [tri], (255, 255, 255), cv2.LINE_AA)
    x = text(head, f"flow direction on {nrep} vessels (arrowheads travel at the measured speed)", (x + 22, 46), fs_)
    if hole.mean() > 0.002 and x + 330 < Wv: cv2.rectangle(head, (x + 22, 35), (x + 36, 47), (205, 205, 205), -1); text(head, "no data in any frame (glare)", (x + 44, 46), fs_)
    out = f"{outdir}/{name}.mp4"; budget = MAX_MB * 8e6 / max(dur, 1.0); rate_k = int(min(budget, 12e6) / 1000)
    def encode(rk):
        pr = subprocess.Popen([_ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{Wv}x{Ho + HEAD}", "-r", f"{rate:.3f}", "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "20",
                               "-maxrate", f"{rk}k", "-bufsize", f"{2 * rk}k", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
        last = mean8[y0:y1, x0:x1].copy(); key = None; prev = 0          # where a frame has no data the picture stays: the last one seen, the mean image before that
        last[hole[y0:y1, x0:x1]] = 205                                   # no data in any frame, inside the field (glare is left out by the preprocessing): flat light grey
        for n, t in enumerate(idx):
            for tt in range(prev, int(t) + 1):                           # frames skipped by the playback still update the picture
                if tt == t or shown_all[tt] >= 0.75: f = np.asarray(st[tt, y0:y1, x0:x1]); has = f > 0; last[has] = f[has]
            prev = int(t) + 1; g = last.copy()
            if sc < 1: g = cv2.resize(g, (Wo, Ho), interpolation=cv2.INTER_AREA)
            elif g.shape != (Ho, Wo): g = g[:Ho, :Wo]
            b = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR).astype(np.float32); b = (b * inv + ovp).astype(np.uint8); arrows(b, float(t))
            h = head.copy(); tx = f"t = {t / fps:6.2f} s   frame {s0 + t}   playback {speed:.2f}x" if speed < 0.99 else f"t = {t / fps:6.2f} s   frame {s0 + t}   real time"
            w_ = cv2.getTextSize(tx, cv2.FONT_HERSHEY_SIMPLEX, fs_, 1)[0][0]; text(h, tx, (Wv - w_ - 10, 22), fs_, (120, 220, 255))
            fr = np.full((Ho + HEAD, Wv, 3), 24, np.uint8); fr[:HEAD] = h; fr[HEAD:, padx:padx + Wo] = b
            pr.stdin.write(fr.tobytes())
            if n == len(idx) // 2: key = fr
        pr.stdin.close(); pr.wait(); return key
    key = encode(rate_k); mb = os.path.getsize(out) / 1e6; tries = 1
    while mb > 19.8 and tries < 4: rate_k = int(rate_k * 19.0 / mb * 0.95); key = encode(rate_k); mb = os.path.getsize(out) / 1e6; tries += 1
    cv2.imwrite(f"{outdir}/{name}_key.jpg", key, [cv2.IMWRITE_JPEG_QUALITY, 88])
    res = dict(name=name, mp4=out, mb=mb, frames_shown=int(len(idx)), frames_span=N, step=step, rate=rate, duration_s=dur, speed=speed, size=[Wv, Ho + HEAD], scale=sc, crop=[int(y0), int(x0), int(y1), int(x1)], kbit=rate_k, t_s=time.time() - t0)
    json.dump(res, open(d + "/video.json", "w"), indent=1); print("video", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in res.items()}, flush=True)


if __name__ == "__main__":
    main()

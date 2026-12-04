"""Per-frame scan of a raw burst, read once: sharpness on a grid of blocks, global eye shift, brightness, saturation.

  fine, coarse  (T, gy, gx)  mean square of two band-passes of the log frame (1.5-3 px and 6-12 px) per 120 px block
  step          (T, 2)       (dx, dy) shift of the frame against the previous one (phase correlation at 1/4 scale), px
  resp          (T,)         its peak response
  mean, sat     (T,)         mean DN, share of saturated pixels
  thumb         (n, h, w)    1/8-scale frames spread through the burst (for a look)
Usage: scan.py BURST_DIR OUT.npz [FRAMES.npy]   (FRAMES.npy: every frame also kept on local disk, for cache_raw.py,
                                                 when the recording reads slowly)

Ported from the whole-field playback prototype (scan.py); the frames are now read and measured on SCAN_THREADS threads
(default 3), with the same arithmetic per frame."""
import sys, os, json, time, numpy as np, cv2
from concurrent.futures import ThreadPoolExecutor
from PIL import Image

B = 120
SLOW_READ_S = 0.025      # s per frame (median of the first frames): slower than this (a network share, a Windows drive
                         # seen from WSL at ~70 ms), the frames are worth a copy on local disk; a local disk reads a
                         # 2.4 MB frame in 2-10 ms


def read(p):
    with Image.open(p) as im: return np.asarray(im)


def timed_read(p):
    t = time.perf_counter(); a = read(p); return a, time.perf_counter() - t


def blocks(a):
    H, W = a.shape; gy, gx = max(H // B, 1), max(W // B, 1); bh, bw = H // gy, W // gx
    return a[:gy * bh, :gx * bw].reshape(gy, bh, gx, bw).mean((1, 3))


def measure(a):
    """One frame's numbers (the same arithmetic as ever, one frame at a time): fine and coarse band power per block,
    the quarter-size band-pass that the shift is measured on, mean, saturation."""
    a = a.astype(np.float32); full = 65535.0 if a.max() > 4096 else 4095.0
    L = np.log(np.maximum(a, 1.0))
    g15 = cv2.GaussianBlur(L, (0, 0), 1.5); g3 = cv2.GaussianBlur(L, (0, 0), 3.0); g6 = cv2.GaussianBlur(L, (0, 0), 6.0); g12 = cv2.GaussianBlur(L, (0, 0), 12.0)
    s = cv2.resize(g3 - g12, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    return blocks((g15 - g3) ** 2), blocks((g6 - g12) ** 2), s, float(a.mean()), float((a >= 0.98 * full).mean())


def main():
    """scan.py BURST_DIR OUT.npz [FRAMES.npy]: with FRAMES.npy, every frame read is also written there ((T, H, W) uint16,
    local disk), so that the span's frames need not be read from the recording again (cache_raw.py); not when the
    first frames read in less than SLOW_READ_S each, as from a local disk (then nothing is written)."""
    burst, out = sys.argv[1:3]; keep = sys.argv[3] if len(sys.argv) > 3 else None; t0 = time.time()
    fs = sorted(f for f in os.listdir(burst) if f.lower().endswith((".tif", ".tiff"))); T = len(fs)
    fine, coarse, step, resp, mean, sat, thumb = [], [], [], [], [], [], []
    prev = None; ti = set(np.unique(np.linspace(0, T - 1, min(T, 12)).astype(int)).tolist()); win = None
    nt = max(1, int(os.environ.get("SCAN_THREADS", "3"))); cv2.setNumThreads(1)
    fh = None; shape = None
    # frames are read and measured a batch at a time on nt threads (reading the next while measuring the last); the
    # shift between consecutive frames is then taken in order
    with ThreadPoolExecutor(nt) as ex:
        batch = 4 * nt; pending = ex.map(timed_read, [os.path.join(burst, f) for f in fs[:batch]])
        for b0 in range(0, T, batch):
            frames, dt = zip(*pending); frames = list(frames)
            if b0 == 0 and keep and np.median(dt) < SLOW_READ_S: keep = None      # read fast: the raw step reads the recording again
            if b0 + batch < T: pending = ex.map(timed_read, [os.path.join(burst, f) for f in fs[b0 + batch:b0 + 2 * batch]])
            if keep and fh is None:
                shape = frames[0].shape; fh = open(keep + ".part", "wb")
                np.lib.format.write_array_header_1_0(fh, dict(descr=np.lib.format.dtype_to_descr(np.dtype(np.uint16)), fortran_order=False, shape=(T,) + shape))
            for i, (fb, cb, s, m_, sa) in enumerate(ex.map(measure, frames), start=b0):
                fine.append(fb); coarse.append(cb)
                if win is None: win = cv2.createHanningWindow(s.shape[::-1], cv2.CV_32F)
                if prev is None: step.append((0.0, 0.0)); resp.append(1.0)
                else:
                    (dx, dy), r = cv2.phaseCorrelate(prev, s, win); step.append((4 * dx, 4 * dy)); resp.append(r)
                prev = s; mean.append(m_); sat.append(sa)
                if i in ti: thumb.append(cv2.resize(frames[i - b0].astype(np.float32), None, fx=0.125, fy=0.125, interpolation=cv2.INTER_AREA).astype(np.float32))
            if fh is not None:
                for a in frames: fh.write(np.ascontiguousarray(a, np.uint16).tobytes())
    a = frames[-1]
    if fh is not None: fh.close(); os.replace(keep + ".part", keep)
    man = json.load(open(os.path.join(burst, "manifest.json"))) if os.path.exists(os.path.join(burst, "manifest.json")) else {}
    fps = (man.get("capture") or {}).get("effective_fps") or (man.get("camera_state_at_start") or {}).get("resulting_fps") or 0.0
    np.savez_compressed(out, fine=np.array(fine, np.float32), coarse=np.array(coarse, np.float32), step=np.array(step, np.float32), resp=np.array(resp, np.float32),
                        mean=np.array(mean, np.float32), sat=np.array(sat, np.float32), thumb=np.array(thumb), thumb_idx=np.array(sorted(ti)), fps=float(fps), shape=np.array(a.shape), n=T)
    print(os.path.basename(burst), T, "frames", a.shape, f"{fps:.1f} fps", f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()

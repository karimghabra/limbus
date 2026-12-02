"""Per-frame scan of a raw burst, read once: sharpness on a grid of blocks, global eye shift, brightness, saturation.

  fine, coarse  (T, gy, gx)  mean square of two band-passes of the log frame (1.5-3 px and 6-12 px) per 120 px block
  step          (T, 2)       (dx, dy) shift of the frame against the previous one (phase correlation at 1/4 scale), px
  resp          (T,)         its peak response
  mean, sat     (T,)         mean DN, share of saturated pixels
  thumb         (n, h, w)    1/8-scale frames spread through the burst (for a look)
Usage: scan.py BURST_DIR OUT.npz

Ported from the whole-field playback prototype (scan.py), unchanged."""
import sys, os, json, time, numpy as np, cv2
from PIL import Image

B = 120
cv2.setNumThreads(2)


def read(p):
    with Image.open(p) as im: return np.asarray(im)


def blocks(a):
    H, W = a.shape; gy, gx = max(H // B, 1), max(W // B, 1); bh, bw = H // gy, W // gx
    return a[:gy * bh, :gx * bw].reshape(gy, bh, gx, bw).mean((1, 3))


def main():
    burst, out = sys.argv[1:3]; t0 = time.time()
    fs = sorted(f for f in os.listdir(burst) if f.lower().endswith((".tif", ".tiff"))); T = len(fs)
    fine, coarse, step, resp, mean, sat, thumb = [], [], [], [], [], [], []
    prev = None; ti = set(np.unique(np.linspace(0, T - 1, min(T, 12)).astype(int)).tolist()); win = None
    for i, f in enumerate(fs):
        a = read(os.path.join(burst, f)).astype(np.float32); full = 65535.0 if a.max() > 4096 else 4095.0
        L = np.log(np.maximum(a, 1.0))
        g15 = cv2.GaussianBlur(L, (0, 0), 1.5); g3 = cv2.GaussianBlur(L, (0, 0), 3.0); g6 = cv2.GaussianBlur(L, (0, 0), 6.0); g12 = cv2.GaussianBlur(L, (0, 0), 12.0)
        fine.append(blocks((g15 - g3) ** 2)); coarse.append(blocks((g6 - g12) ** 2))
        s = cv2.resize(g3 - g12, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        if win is None: win = cv2.createHanningWindow(s.shape[::-1], cv2.CV_32F)
        if prev is None: step.append((0.0, 0.0)); resp.append(1.0)
        else:
            (dx, dy), r = cv2.phaseCorrelate(prev, s, win); step.append((4 * dx, 4 * dy)); resp.append(r)
        prev = s; mean.append(float(a.mean())); sat.append(float((a >= 0.98 * full).mean()))
        if i in ti: thumb.append(cv2.resize(a, None, fx=0.125, fy=0.125, interpolation=cv2.INTER_AREA).astype(np.float32))
    man = json.load(open(os.path.join(burst, "manifest.json"))) if os.path.exists(os.path.join(burst, "manifest.json")) else {}
    fps = (man.get("capture") or {}).get("effective_fps") or (man.get("camera_state_at_start") or {}).get("resulting_fps") or 0.0
    np.savez_compressed(out, fine=np.array(fine, np.float32), coarse=np.array(coarse, np.float32), step=np.array(step, np.float32), resp=np.array(resp, np.float32),
                        mean=np.array(mean, np.float32), sat=np.array(sat, np.float32), thumb=np.array(thumb), thumb_idx=np.array(sorted(ti)), fps=float(fps), shape=np.array(a.shape), n=T)
    print(os.path.basename(burst), T, "frames", a.shape, f"{fps:.1f} fps", f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()

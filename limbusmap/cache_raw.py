"""The raw frames [F0, F1) of a burst as one array on local disk: (N, H, W) uint16, written frame by frame (nothing
of the burst is held in memory). Usage: cache_raw.py BURST F0 F1 OUT.npy [FRAMES.npy]
FRAMES.npy: every frame of the burst as the scan kept it (scan.py); the span is then copied from there instead of
being read from the recording a second time.

Ported from the whole-field playback prototype (cache_raw.py)."""
import sys, os, numpy as np, time
from PIL import Image


def main():
    burst, f0, f1, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; t0 = time.time()
    kept = sys.argv[5] if len(sys.argv) > 5 and os.path.exists(sys.argv[5]) else None
    fs = sorted(f for f in os.listdir(burst) if f.lower().endswith((".tif", ".tiff")))[f0:f1]
    allf = np.load(kept, mmap_mode="r") if kept else None
    if allf is not None and allf.shape[0] < f1: allf = None                 # not the whole burst: read the recording
    if allf is not None: shape = allf.shape[1:]
    else:
        with Image.open(os.path.join(burst, fs[0])) as im: shape = np.asarray(im).shape
    with open(out + ".part", "wb") as fh:
        np.lib.format.write_array_header_1_0(fh, dict(descr=np.lib.format.dtype_to_descr(np.dtype(np.uint16)), fortran_order=False, shape=(len(fs),) + tuple(shape)))
        if allf is not None:
            for i in range(f0, f1, 64): fh.write(np.ascontiguousarray(allf[i:min(i + 64, f1)], np.uint16).tobytes())
        else:
            for f in fs:
                with Image.open(os.path.join(burst, f)) as im: fh.write(np.ascontiguousarray(np.asarray(im), np.uint16).tobytes())
    del allf
    os.replace(out + ".part", out); print("raw", (len(fs),) + tuple(shape), "from the scan's copy" if kept else "from the recording", f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()

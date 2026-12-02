"""The raw frames [F0, F1) of a burst as one array on local disk: (N, H, W) uint16, written frame by frame (nothing
of the burst is held in memory). Usage: cache_raw.py BURST F0 F1 OUT.npy

Ported from the whole-field playback prototype (cache_raw.py), unchanged."""
import sys, os, numpy as np, time
from PIL import Image


def main():
    burst, f0, f1, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; t0 = time.time()
    fs = sorted(f for f in os.listdir(burst) if f.lower().endswith((".tif", ".tiff")))[f0:f1]
    with Image.open(os.path.join(burst, fs[0])) as im: a = np.asarray(im)
    with open(out + ".part", "wb") as fh:
        np.lib.format.write_array_header_1_0(fh, dict(descr=np.lib.format.dtype_to_descr(np.dtype(np.uint16)), fortran_order=False, shape=(len(fs),) + a.shape))
        for f in fs:
            with Image.open(os.path.join(burst, f)) as im: fh.write(np.ascontiguousarray(np.asarray(im), np.uint16).tobytes())
    os.replace(out + ".part", out); print("raw", (len(fs),) + a.shape, f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()

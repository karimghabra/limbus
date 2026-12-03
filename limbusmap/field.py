"""The fit's inputs from one run of the preprocessing notebook (notebooks/foundation.py), without tiles: what the patch
step and the merge step make of a burst when the whole frame is one tile and the burst one chunk.

    from_notebook(d)     d: the notebook's definitions (its names after a run, as a dict). Returns the mean optical
                         density, the residual-variance map in noise units, the field (the pixels the fit may use), the
                         residual video, and what the field was built from.

The arithmetic is the pipeline's own: patch.on_anchor, patch.to_anchor_frames, patch.fitted_frames and patch.residual
for the frames, tiles.seen_enough, tiles.close_field and tiles.variance_z for the field. The notebook's annotation
section reads its input from here, so it fits what the session pipeline would fit on the same frames."""
import numpy as np
from scipy import ndimage as ndi
from . import patch, tiles

KEYS = ("anchor", "fixations", "anchor_to_reference", "aligned_fixation_averages", "frame_shape", "stabilized_fixations",
        "temporal_frame", "gated_indices", "final_background_fits", "quiet_pixels")


def from_notebook(d):
    """dict(od, vz, valid, Hv, ...) from the notebook's definitions d (the names in KEYS).

    od      (H, W) float32   mean optical density over the fitted frames (density / gamma), 0 outside the field
    vz      (H, W) float32   residual variance in noise units (tiles.variance_z), 0 outside the field
    valid   (H, W) bool      the field: data in enough fitted frames (tiles.seen_enough), the background fit holds,
                             narrow gaps closed, the outer ring of the frame left out (as for a tile)
    Hv      (T, H, W) float16  residual video of the fitted frames (9-frame running mean removed), 0 = no data
    fix     (T,) int         each fitted frame's fixation;  gated (T,) its number in the recording
    count   (H, W) int       fitted frames with data at each pixel
    quiet, fit_ok            the anchor fixation's quiet pixels and where its background fit holds
    on_anchor, fix_cc        which fixations lie on the anchor, and the correlation that says so
    ok, why                  False and the reason when no fixation is long enough to fit
    """
    missing = [k for k in KEYS if k not in d]
    if missing: raise KeyError(f"the notebook's definitions lack {', '.join(missing)}")
    anchor = int(d["anchor"]); H, W = d["frame_shape"]
    A, fix_cc, on_anchor = patch.on_anchor(d)
    temporal, fix, gated = patch.to_anchor_frames(d, A, on_anchor)
    sel = patch.fitted_frames(fix, on_anchor)
    fit = d["final_background_fits"][anchor]; fit_ok = np.asarray(fit["ok"], bool); quiet = np.asarray(d["quiet_pixels"][anchor], bool)
    out = dict(ok=False, fix_cc=fix_cc, on_anchor=on_anchor, quiet=quiet, fit_ok=fit_ok, frames=len(fix), fps=None)
    if len(sel) < patch.MIN_FIX:
        out["why"] = f"no fixation of {patch.MIN_FIX} frames or more on the anchor among {len(fix)} kept frames"
        return out
    Dn = temporal if len(sel) == len(temporal) else temporal[sel]; del temporal
    Hv, m, cnt, sumsq = patch.residual(Dn, fix[sel]); del Dn
    Hv = Hv.astype(np.float16)                                   # as the pipeline stores it (hvp.npy)
    inner = np.zeros((H, W), bool); e = tiles.EDGE + 1; inner[e:H - e, e:W - e] = True     # a tile's outer ring is not used
    okm = fit_ok & inner
    valid = tiles.close_field(tiles.seen_enough(cnt, len(sel)) & inner & okm, okm, cnt)
    V = sumsq / np.maximum(cnt, 1)
    out.update(ok=bool(valid.any()), why=None if valid.any() else "no pixel has data in enough fitted frames",
               od=np.where(valid, m, 0).astype(np.float32), vz=tiles.variance_z(V, valid, quiet), valid=valid, Hv=Hv,
               fix=fix[sel], gated=gated[sel], count=cnt, density=np.asarray(fit["OD"], np.float32))
    return out


def window(f, y0, x0, h, w):
    """The fit's inputs cut to a window of the field (views, no copies)."""
    sl = (slice(y0, y0 + h), slice(x0, x0 + w))
    return dict(od=f["od"][sl], vz=f["vz"][sl], valid=f["valid"][sl], Hv=f["Hv"][(slice(None),) + sl], origin=(y0, x0))


def busiest_window(f, size):
    """(y0, x0) of the size x size window of the field with the most line evidence: a fair default place to watch the
    stages work. Read on the residual variance (perfused vessels) where the field is."""
    H, W = f["valid"].shape; h, w = min(size, H), min(size, W)
    score = np.where(f["valid"], np.clip(f["vz"], 0, 8), 0).astype(np.float32)
    box = ndi.uniform_filter(score, (h, w), mode="constant") * ndi.uniform_filter(f["valid"].astype(np.float32), (h, w), mode="constant")
    cy, cx = np.unravel_index(np.argmax(box[h // 2:H - (h - 1) // 2, w // 2:W - (w - 1) // 2]), (H - h + 1, W - w + 1))
    return int(cy), int(cx)

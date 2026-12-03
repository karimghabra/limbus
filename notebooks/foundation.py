import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Preprocessing: the burst, held still and cleaned

    This notebook takes one burst of the limbus camera from its TIFF frames to the pictures that vessel annotation starts from. It drops the blurred frames, follows the eye's motion, holds the vessels still, removes dust and glare, fits the background and measures every pixel's optical density against it, separates what changes over time from what does not, and combines the still picture with the picture of what moves. §17 saves the result to one file, so that an annotation notebook can start from it without running this one.

    There is one section per step. Each starts with what the step does, the settings it uses and the names it hands on; each fixation's frames are kept as a stack of their own (`raw_fixations`, `stabilized_fixations`, …), static check figures stand in for most of the videos, and the remaining previews are small.

    After §17 a second part, **the annotation** (§18–§30), runs the vessel annotation of the session map (the `limbusmap` package) on this burst and explains it stage by stage, with sliders for each stage's settings, down to the vessel network and its numbers per vessel. `SHOW_ANNOTATION = False` (§18) leaves it out. The vessel annotation that used to follow §16 is kept in [`archive_vessel_annotation.py`](archive_vessel_annotation.py).

    ### The pipeline at a glance

    | § | Step | Main outputs |
    |---|---|---|
    | 0 | Setup | imports, settings, `create_animation()` |
    | 1 | Load the burst | `raw_burst`, `fps`, `target_folder` |
    | 2 | Drop the blurred frames | `gated_frames`, `gated_indices`, `frame_times` |
    | 3 | Measure the motion between frames | `step_sizes`, `frame_positions` |
    | 4 | Split the burst into fixations | `fixation_members`, **`raw_fixations`** |
    | 5 | Align the frames of each fixation | `fixations` |
    | 6 | Align the fixations to each other | `anchor`, `aligned_fixation_averages` |
    | 7 | Remove dust and glare | `sensor_map`, `glare_pixels`, `clean_frame()` |
    | 8 | Stabilize every frame | **`stabilized_fixations`**, `stabilized_frames` |
    | 9 | The mean frame of each fixation | `fixation_means` |
    | 10 | Fit the background, measure the density | `background_fits`, `density_fixations`, `density_means` |
    | 11 | Find the quiet pixels | `fluctuation_ratio`, `quiet_pixels`, `changing_pixels` |
    | 12 | Refit the background on the quiet pixels | `final_background_fits`, **`final_density_fixations`** |
    | 13 | Follow the shading from frame to frame | `frame_shadings`, `temporal_frame()` |
    | 14 | The smear of the temporal burst | `burst_smears` |
    | 15 | Clean the smear's background | `smear_fits`, `cleaned_smears` |
    | 16 | Combine the two vessel pictures | **`combined_sums`** |
    | 17 | Save the result | `preprocessed/<burst>.npz` |

    Ingestion and stabilization proper are §1–§8. §9–§16 turn the stabilized stacks into the pictures that vessel annotation reads.

    ### The background comes first

    The background is fitted right after stabilization, before any temporal mean is subtracted. Flicker multiplies a whole frame by one factor, which is a constant in log space, and centring each frame's density on its background pixels removes it (§10 shows the check). So there is no flicker step, and the temporal mean is subtracted in density instead (§11, §13).

    ### Conventions

    - **Fixation**: a run of frames between two saccades, in which the eye only jitters. Per-fixation outputs are lists indexed by the fixation's number `n`.
    - **Reference frame**: the one frame of a fixation that its other frames are aligned to. Every per-fixation stack and picture lies in its own fixation's reference frame.
    - **Anchor**: the fixation with the most frames (`anchor`). Its reference frame is the common frame of the whole burst; `stabilized_frames` and the previews use it.
    - **Frame numbers** are positions in `gated_frames`, not in `raw_burst`. `gated_indices[i]` is frame `i`'s number in the recording.
    - **Shifts** are `(dy, dx)` in pixels, rows first. **Maps** such as `fixations[n]["to_anchor"]` act on `(x, y)`, as OpenCV's do.
    - **No data** is `0` in the integer stacks and `NaN` in the float ones.
    - **DN** (digital number) is the camera's raw unit. **Optical density** is $B - \ln I$: how far a pixel's log brightness lies below the fitted background $B$. It is about 0 on background and positive in vessels.
    - **Quiet pixel**: a pixel whose brightness changes over time no more than the camera noise does, i.e. background.

    Nothing runs when the notebook is opened: press *Run all*, or run the cells from top to bottom. On a whole 1920 × 1200 burst of 140 frames the preprocessing takes about 2½ minutes on 6 threads; the annotation's window (§18–§29, on by default) adds under a minute and roughly 2.6 GB at its peak for the fit's inputs, built on the whole frame (§18); the annotation of the whole field, off by default, adds about 3 minutes per megapixel of field when switched on (§30).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 0 · Setup

    Imports, the notebook's few settings, and `create_animation`, which plays any `(frames, rows, columns)` stack as a looping preview.

    | Setting | Default | What it does |
    |---|---|---|
    | `SHOW_PREVIEWS` | `True` | `False` skips every animated preview; the check figures are still drawn |
    | `PREVIEW_FORMAT` | `"webp"` | `"webp"` (small), `"gif"` (plays everywhere, ~15× larger) or `"mp4"` (needs ffmpeg) |
    | `PREVIEW_WIDTH` | `480` | pixels across a preview |
    | `PREVIEW_MAX_MB` | `2.5` | the largest file a preview may be; a larger one is rendered again, narrower, until it fits |
    | `PREVIEW_MAX_FRAMES` | `150` | a longer stack is previewed by every second, third, … frame, at the recording's speed |
    | `PREVIEW_DIR` | `previews` | where the previews are cached, in the working directory |
    | `workers` | half the cores | threads for the per-frame work |

    Everything the notebook writes (`previews/`, `vessel_pictures/`, `preprocessed/`) goes to the working directory it was started in.

    `create_animation` changes what you see, never the data. It stretches the stack's full range to 8 bits, shrinks the frames to `width` pixels across, and caches the file in `previews/` under a hash of the frames, so each stack is rendered only once. A preview is embedded in the notebook's output, and marimo refuses an output much over 10 MB, so a stack longer than `PREVIEW_MAX_FRAMES` is previewed by every second (third, …) frame, and a preview whose file is larger than `PREVIEW_MAX_MB` is rendered again at the width that should bring it under that size; noisy stacks, such as §13's side-by-side comparison, need this. Previews are animated WebP, about 15× smaller than the same frames as a GIF, which keeps this notebook light. If your viewer won't play them, set `PREVIEW_FORMAT = "gif"`.
    """)
    return


@app.cell(hide_code=True)
def _():
    import base64
    import functools
    import hashlib
    import json
    import os
    import subprocess
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    import cv2
    import matplotlib.pyplot as plt
    import numpy as np
    import scipy.fft
    from IPython.display import HTML, Image as IPImage, Video, display
    from PIL import Image
    from scipy.ndimage import distance_transform_edt, percentile_filter
    from skimage.filters import apply_hysteresis_threshold, frangi, laplace
    from skimage.transform import downscale_local_mean

    print(f"Working in {Path.cwd()}")

    SHOW_PREVIEWS = True            # False skips every animated preview; the check figures are still drawn
    PREVIEW_FORMAT = "webp"         # "webp" (small), "gif" (plays everywhere, ~15x larger) or "mp4" (needs ffmpeg)
    PREVIEW_WIDTH = 480             # pixels; previews are rendered this wide
    PREVIEW_MAX_MB = 2.5            # a preview file larger than this is rendered again, narrower: it is embedded in the output
    PREVIEW_MAX_FRAMES = 150        # a longer stack is previewed by every second, third, ... frame
    PREVIEW_DIR = Path("previews")  # where the previews are cached, under a hash of their content
    workers = max(1, (os.cpu_count() or 2) // 2)  # threads for the per-frame work: half the cores

    # plots: recessive axes and grid, and one fixed order of colors for categories (fixation 0, 1, ...)
    SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
    INK, INK_SECONDARY, INK_MUTED = "#0b0b0b", "#52514e", "#898781"
    plt.rcParams.update({
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c3c2b7",
        "axes.grid": True, "grid.color": "#e1e0d9", "grid.linewidth": 0.6,
        "axes.titlesize": 10, "axes.titlecolor": INK, "axes.labelcolor": INK_SECONDARY,
        "xtick.color": INK_MUTED, "ytick.color": INK_MUTED, "legend.frameon": False,
    })


    def fixation_color(number):
        """The color of fixation `number` in the plots: the categories in their fixed order, gray beyond them."""
        return SERIES[number] if number < len(SERIES) else INK_MUTED


    def create_animation(frames, name, fps=30.0, width=PREVIEW_WIDTH, embed_html5=True):
        """Save a grayscale (frames, rows, columns) stack as a cached looping preview and display it."""
        frames = np.asarray(frames)
        if frames.ndim != 3 or len(frames) == 0:
            raise ValueError("frames must be a non-empty NumPy array with shape (N, H, W)")
        if fps <= 0:
            raise ValueError("fps must be greater than zero")
        ext = "." + PREVIEW_FORMAT.lower()
        if ext not in {".webp", ".gif", ".mp4"}:
            raise ValueError("PREVIEW_FORMAT must be 'webp', 'gif' or 'mp4'")
        if len(frames) > PREVIEW_MAX_FRAMES:
            # every stride-th frame, played at the same speed as the recording
            stride = -(-len(frames) // PREVIEW_MAX_FRAMES)
            frames, fps = frames[::stride], fps / stride
            print(f"Showing one frame in {stride}: at most PREVIEW_MAX_FRAMES = {PREVIEW_MAX_FRAMES} frames")

        def render(width):
            """Render the preview `width` pixels wide (once; it is cached) and return its path."""
            # at most `width` pixels wide, with even dimensions as H.264 requires
            width = max(2, 2 * round(min(width, frames.shape[2]) / 2))
            height = max(2, 2 * round(width * frames.shape[1] / frames.shape[2] / 2))

            # SHA-1 is only a cache key here; it hashes the stack several times faster than SHA-256
            digest = hashlib.sha1(usedforsecurity=False)
            digest.update(memoryview(np.ascontiguousarray(frames)))
            digest.update(f"{frames.shape}:{frames.dtype}:{fps}:{ext}:{width}x{height}".encode("utf-8"))
            PREVIEW_DIR.mkdir(exist_ok=True)
            path = PREVIEW_DIR / f"{name}_{digest.hexdigest()[:16]}{ext}"

            if path.exists():
                print(f"Found cached preview: {path}")
                return path
            print(f"Rendering {len(frames)} frames at {fps:.2f} FPS...")
            # frames are scaled to 8 bits over the stack's full range and handed straight to the encoder
            low, high = float(frames.min()), float(frames.max())
            scale = 255.0 / max(high - low, 1e-8)
            preview = np.empty((len(frames), height, width), dtype=np.uint8)
            for index, frame in enumerate(frames):
                small = cv2.resize(frame.astype(np.float32), (width, height), interpolation=cv2.INTER_AREA)
                preview[index] = np.clip((small - low) * scale + 0.5, 0, 255)
            if ext == ".mp4":
                subprocess.run(
                    ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "gray",
                     "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
                     "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", str(path)],
                    input=preview.tobytes(), check=True,
                )
            else:
                images = [Image.fromarray(frame) for frame in preview]
                options = {"quality": 80, "method": 4} if ext == ".webp" else {}
                images[0].save(path, save_all=True, append_images=images[1:], duration=int(1000 / fps), loop=0, **options)
            print(f"Saved preview to {path} ({path.stat().st_size / 1e6:.1f} MB)")
            return path

        # the file is embedded in the output (as base64, a third larger), so it is kept under PREVIEW_MAX_MB: the
        # size goes about with the number of pixels, so each retry narrows it by the square root of the excess
        shown_width = max(2, 2 * round(min(width, frames.shape[2]) / 2))  # a narrowed preview is still shown this wide
        path = render(width)
        for _attempt in range(4):
            size = path.stat().st_size
            if size <= PREVIEW_MAX_MB * 1e6 or width <= 64:
                break
            width = max(64, int(width * (PREVIEW_MAX_MB * 1e6 / size) ** 0.5))
            print(f"{size / 1e6:.1f} MB is more than PREVIEW_MAX_MB = {PREVIEW_MAX_MB} MB; rendering it again {width} px wide")
            path = render(width)

        if ext == ".mp4":
            display(Video(str(path), embed=embed_html5, width=640))
        elif ext == ".webp":
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            display(HTML(f'<img src="data:image/webp;base64,{encoded}" width="{shown_width}">'))
        else:
            display(IPImage(filename=str(path)))

    return (
        INK_MUTED,
        INK_SECONDARY,
        Image,
        PREVIEW_WIDTH,
        Path,
        SERIES,
        SHOW_PREVIEWS,
        ThreadPoolExecutor,
        apply_hysteresis_threshold,
        create_animation,
        cv2,
        distance_transform_edt,
        downscale_local_mean,
        fixation_color,
        frangi,
        functools,
        json,
        laplace,
        np,
        os,
        percentile_filter,
        plt,
        scipy,
        workers,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1 · Load the burst

    The burst is the first `burst_*` folder found in the working directory or one of its parent folders. Its TIFF frames are read in name order into one array and left untouched: these are the camera's own 12-bit values. The frame rate comes from the recorder's `manifest.json`. It gives the frame times and plays the previews at the speed of the recording. To load a particular burst instead, set the environment variable `LIMBUS_BURST` to its folder before starting the notebook.

    | Output | Shape · type | Content |
    |---|---|---|
    | `raw_burst` | `(frames, rows, columns)` · `uint16` | every recorded frame, as recorded |
    | `fps` | `float` | frames per second of the recording |
    | `target_folder` | `Path` | the burst's folder |
    """)
    return


@app.cell(hide_code=True)
def _(Image, Path, json, np, os):
    project_dir = Path.cwd()
    burst_choice = os.environ.get("LIMBUS_BURST")  # a burst folder to load, instead of the first one found
    search_roots = () if burst_choice else (project_dir, *project_dir.parents)
    burst_folders = [Path(burst_choice)] if burst_choice else []
    for search_root in search_roots:
        burst_folders = sorted(path for path in search_root.glob("burst_*") if path.is_dir())
        if burst_folders:
            project_dir = search_root
            break
    if not burst_folders:
        raise FileNotFoundError(
            f"No burst_* directory found in {Path.cwd()} or its parent directories. "
            "Set LIMBUS_BURST to a burst folder, or use a local Python kernel with the burst folder in the workspace."
        )

    target_folder = burst_folders[0]
    tiff_files = sorted(target_folder.glob("*.tif*"))
    if not tiff_files:
        raise FileNotFoundError(f"No TIFF files found in {target_folder}")

    print(f"Loading {len(tiff_files)} TIFF frames from {target_folder}...")
    with Image.open(tiff_files[0]) as _image:
        first_frame = np.asarray(_image)
        raw_burst = np.empty((len(tiff_files), *first_frame.shape), dtype=first_frame.dtype)
        raw_burst[0] = first_frame

    for _index, file_path in enumerate(tiff_files[1:], start=1):
        with Image.open(file_path) as _image:
            raw_burst[_index] = np.asarray(_image)

    print(f"Loaded burst with shape {raw_burst.shape} and dtype {raw_burst.dtype}.")

    manifest_path = target_folder / "manifest.json"
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as manifest_file:
            manifest_data = json.load(manifest_file)
        capture_data = manifest_data.get("capture", {})
        requested_data = manifest_data.get("acquisition_requested", {})
        fps = capture_data.get("effective_fps", requested_data.get("requested_fps", 15.0))
        print(f"Using {fps:.3f} FPS from the capture manifest.")
    else:
        fps = 15.0
        print(f"manifest.json not found in {target_folder}; using {fps:.1f} FPS.")
    return fps, raw_burst, target_folder


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The raw burst. Watch for the jitter, and for the one large jump: a saccade.
    """)
    return


@app.cell
def _(SHOW_PREVIEWS, create_animation, fps, raw_burst):
    if SHOW_PREVIEWS:
        create_animation(raw_burst, "raw_burst", fps=fps)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2 · Drop the blurred frames

    Some frames are blurred, for example when the eye moves during the exposure. They are dropped before anything is aligned or averaged. Each frame gets two scores:

    - **Sharpness**: the variance of the frame's Laplacian. It is high when edges are crisp.
    - **Vesselness**: the mean Frangi response to dark ridges. It is high when vessels stand out.

    Both are computed on a reduced copy of the frame (the mean of every 4 × 4 block), divided by its mean brightness so that exposure changes do not move them. The reduction matters: at full resolution both scores measure sensor noise and do not respond to blur. A frame is kept when **both** scores reach 80% of the burst's median.

    **Glare is left out of the scores.** The Frangi filter scales its response to the strongest curvature in the frame, so a clipped glint would make every vessel of that frame look faint, and a long recording would lose every frame in which a glint is in view. Each frame's glare is found by the same test that §7 uses (`glare_in`: clipped, or standing out above the bright tissue around it, grown by `GLARE_GROW`). On the reduced copy it is filled with the median of the rest before filtering, and both scores and the brightness they are divided by are taken over the rest of the frame only. A frame without glare is scored exactly as before.

    | Output | Shape · type | Content |
    |---|---|---|
    | `gated_frames` | `(kept, rows, columns)` · `uint16` | the kept frames, in their recorded order |
    | `gated_indices` | `(kept,)` · `int` | each kept frame's number in `raw_burst` |
    | `frame_times` | `(kept,)` · `float` | when each kept frame was recorded, in seconds from the first frame; the gaps are longer where frames were dropped |
    | `sharpness`, `vesselness` | `(kept,)` · `float` | the kept frames' scores |
    | `all_sharpness`, `all_vesselness` | `(frames,)` · `float` | every recorded frame's scores |
    | `all_glare_shares` | `(frames,)` · `float` | the share of each recorded frame's reduced copy left out of its scores as glare |
    | `thresholds` | `(2,)` | the two cut-offs |

    From here on, a frame number is a position in `gated_frames`.
    """)
    return


@app.cell
def _(cv2, np, percentile_filter):
    # The glare test, shared by the frame gate (§2) and the removal of glare (§7, where these settings are explained)
    SATURATION_LEVEL = 0.95  # fraction of the burst's largest value; from here up a pixel counts as clipped
    GLARE_EXCESS = 0.08      # a pixel this much brighter than the bright tissue around it is glare as well
    GLARE_GROW = 12          # pixels by which glare is grown, to take in its halo
    BRIGHT_SCALE = 8         # the bright level of the tissue is read from frames reduced by this factor...
    BRIGHT_WINDOW = 11       # ...over a window of this many reduced pixels each way


    def disc_kernel(radius):
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


    def bright_level(frame):
        """Return a smooth picture of how bright the tissue between the vessels is around each pixel."""
        height, width = frame.shape
        reduced = cv2.resize(frame, (width // BRIGHT_SCALE, height // BRIGHT_SCALE), interpolation=cv2.INTER_AREA)
        # the 95th percentile sits on the open tissue: vessels are darker, and glare fills too little of the window
        level = cv2.GaussianBlur(percentile_filter(reduced, 95, size=BRIGHT_WINDOW, mode="nearest"), (0, 0), 1.5)
        return cv2.resize(level, (width, height), interpolation=cv2.INTER_CUBIC)


    def glare_in(frame, clipped_level):
        """Return where a frame is clipped or stands out above the tissue around it, as a boolean image (not grown)."""
        frame = frame.astype(np.float32)
        stands_out = cv2.GaussianBlur(frame, (0, 0), 1) > (1 + GLARE_EXCESS) * bright_level(frame)
        return (frame >= clipped_level) | stands_out

    return GLARE_GROW, SATURATION_LEVEL, disc_kernel, glare_in


@app.cell
def _(
    GLARE_GROW,
    INK_MUTED,
    INK_SECONDARY,
    SATURATION_LEVEL,
    SERIES,
    ThreadPoolExecutor,
    cv2,
    disc_kernel,
    downscale_local_mean,
    fps,
    frangi,
    glare_in,
    laplace,
    np,
    plt,
    raw_burst,
    workers,
):
    GATE_DOWNSAMPLE = 4       # frames are scored on the means of blocks this many pixels on a side
    GATE_SIGMAS = (1, 2, 3)   # reduced pixels; the scales of the Frangi filter
    SHARPNESS_CUTOFF = 0.8    # a frame is kept when both of its scores reach this fraction of the burst's median
    VESSELNESS_CUTOFF = 0.8


    gate_clipped_level = SATURATION_LEVEL * raw_burst.max()


    def score_frame(frame, downsample=GATE_DOWNSAMPLE, sigmas=GATE_SIGMAS):
        """Return the Laplacian-variance sharpness and mean Frangi vesselness of one frame without its glare,
        and the share of the reduced frame left out as glare."""
        # on downsample x downsample block means: at full resolution both scores measure sensor noise and do not
        # respond to blur. sigmas are in downsampled pixels.
        small = downscale_local_mean(frame, (downsample, downsample))
        # glare, reduced like the frame and grown as in §7: frangi scales its response to the frame's strongest
        # curvature, so a clipped glint left in would make the whole frame's vessels look faint
        glare = downscale_local_mean(glare_in(frame, gate_clipped_level), (downsample, downsample)) > 0
        if glare.any():
            glare = cv2.dilate(glare.astype(np.uint8), disc_kernel(-(-GLARE_GROW // downsample))) > 0
        clear = ~glare
        if not clear.any():
            return 0.0, 0.0, 1.0  # nothing but glare: no tissue to score
        if glare.any():
            small = np.where(glare, np.median(small[clear]), small)
        small = small / small[clear].mean()  # divide out brightness so exposure changes don't move the scores
        vesselness = frangi(small, sigmas=sigmas, black_ridges=True)
        return laplace(small)[clear].var(), vesselness[clear].mean(), glare.mean()


    print(f"Scoring {len(raw_burst)} frames for sharpness and vesselness, without their glare, on {workers} threads...")
    with ThreadPoolExecutor(max_workers=workers) as _pool:
        all_sharpness, all_vesselness, all_glare_shares = np.array(list(_pool.map(score_frame, raw_burst))).T

    thresholds = (SHARPNESS_CUTOFF * np.median(all_sharpness), VESSELNESS_CUTOFF * np.median(all_vesselness))
    _keep = (all_sharpness >= thresholds[0]) & (all_vesselness >= thresholds[1])
    gated_indices = np.flatnonzero(_keep)
    gated_frames = raw_burst[gated_indices]
    sharpness, vesselness = all_sharpness[gated_indices], all_vesselness[gated_indices]
    frame_times = gated_indices / fps  # seconds from the first frame of the burst; dropped frames leave gaps

    print(f"Recorded frames: {len(raw_burst)} | kept: {len(gated_frames)} | dropped: {np.flatnonzero(~_keep).tolist()}")
    print(f"Sharpness threshold: {thresholds[0]:.3e} | Vesselness threshold: {thresholds[1]:.3e}")
    print(f"Glare left out of the scores: {np.mean(all_glare_shares > 0) * 100:.0f}% of the frames have some, "
          f"{np.median(all_glare_shares) * 100:.2f}% of a frame in the median, {all_glare_shares.max() * 100:.2f}% at most")

    # every recorded frame's two scores against their cut-offs; the dropped frames are marked
    recorded = np.arange(len(raw_burst))
    _figure, _axes = plt.subplots(1, 2, figsize=(14, 3.2))
    for _axis, scores, threshold, _name in zip(_axes, (all_sharpness, all_vesselness), thresholds, ("sharpness", "vesselness")):
        _axis.plot(recorded, scores, color=INK_SECONDARY, linewidth=1.5, label="score")
        _axis.axhline(threshold, color=INK_MUTED, linestyle="--", linewidth=1, label="cut-off")
        _axis.plot(recorded[~_keep], scores[~_keep], "o", color=SERIES[1], markersize=7, label="dropped")
        _axis.set_title(f"{_name} of every recorded frame")
        _axis.set_xlabel("recorded frame")
    _axes[0].legend()
    _figure.tight_layout()
    plt.show()
    return all_glare_shares, frame_times, gated_frames, gated_indices, sharpness, vesselness


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3 · Measure the motion between frames

    Motion is measured by **phase correlation**. Shifting an image by $\mathbf{s}$ leaves the magnitude of its Fourier transform alone and multiplies it by a phase ramp $e^{-i\,\mathbf{k}\cdot\mathbf{s}}$ (the Fourier shift theorem). The normalized cross-power spectrum of two frames is therefore that ramp alone,

    $$
    R(\mathbf{k}) \;=\; \frac{F_\text{moving}(\mathbf{k})\,F^*_\text{reference}(\mathbf{k})}{\bigl|F_\text{moving}(\mathbf{k})\,F^*_\text{reference}(\mathbf{k})\bigr|} \;=\; e^{-i\,\mathbf{k}\cdot\mathbf{s}},
    $$

    and its inverse transform is a single peak at $\mathbf{s}$.

    1. `frame_spectrum` removes the frame's mean, tapers its edges with a Hann window and takes the FFT.
    2. `phase_shift` forms $R$ and low-passes it with a Gaussian of `PEAK_SIGMA` pixels. This drops the noise-dominated frequencies and gives the peak a Gaussian shape. It then transforms back.
    3. A three-point fit along each axis places the peak to a fraction of a pixel.

    `phase_shift` returns the shift `(dy, dx)` and a **coherence** between 0 and 1: the height of the peak relative to that of a perfect match. Here the shift is measured between every frame and the one before it, and adding the steps up traces the eye's path.

    | Output | Shape | Content |
    |---|---|---|
    | `step_shifts` | `(kept, 2)` | `(dy, dx)` of each frame from the one before it (row 0 is zero) |
    | `step_sizes` | `(kept,)` | their lengths, in pixels |
    | `frame_positions` | `(kept, 2)` | the running sum of the steps: where the eye was |
    | `frame_spectrum()`, `phase_shift()` | | the two functions; §5 and §6 use them again |
    """)
    return


@app.cell
def _(ThreadPoolExecutor, functools, gated_frames, np, scipy, workers):
    PEAK_SIGMA = 1.5  # pixels; width given to the correlation peak by low-passing the phase ramp

    num_frames, frame_height, frame_width = gated_frames.shape
    frame_shape = (frame_height, frame_width)


    @functools.lru_cache(maxsize=None)
    def correlation_filters(shape):
        """Return the Hann window, the low-pass for the phase ramp and its peak height for images of one shape."""
        window = np.outer(np.hanning(shape[0]), np.hanning(shape[1])).astype(np.float32)
        frequency_y = scipy.fft.fftfreq(shape[0])[:, None]
        frequency_x = scipy.fft.rfftfreq(shape[1])[None, :]
        lowpass = np.exp(-2 * np.pi**2 * PEAK_SIGMA**2 * (frequency_y**2 + frequency_x**2)).astype(np.float32)
        return window, lowpass, scipy.fft.irfft2(lowpass, s=shape)[0, 0]


    # compute the fast fourier transform of all frames
    # (a spectrum takes ~0.05 s, so each is recomputed where it is used instead of holding 1.2 GB of them)
    def frame_spectrum(frame):
        """Return the half-plane FFT of a mean-subtracted, Hann-windowed frame."""
        frame = frame.astype(np.float32)
        return scipy.fft.rfft2((frame - frame.mean()) * correlation_filters(frame.shape)[0])


    # use fourier shift theorem and normalized cross power spectrum to
    # compute the phase ramp, and use the inverse fourier transform to compute the subpixel shift between frames
    def phase_shift(reference_spectrum, moving_spectrum, shape=None):
        """Return the (dy, dx) shift of the moving image from the reference, and the peak coherence (0 to 1)."""
        shape = shape or frame_shape  # the images are full frames unless a tile shape is given
        _, lowpass, peak_scale = correlation_filters(shape)
        cross_power = moving_spectrum * np.conj(reference_spectrum)
        cross_power /= np.abs(cross_power) + 1e-12  # unit magnitude leaves only the phase ramp of the shift
        # Low-passing the ramp drops the noise-dominated frequencies and turns the correlation
        # peak into a Gaussian, which a 3-point fit along each axis then locates below a pixel.
        correlation = scipy.fft.irfft2(cross_power * lowpass, s=shape)
        peak = np.unravel_index(np.argmax(correlation), shape)

        shift = np.zeros(2)
        for axis, size in enumerate(shape):
            line = correlation[:, peak[1]] if axis == 0 else correlation[peak[0], :]
            samples = line.take([peak[axis] - 1, peak[axis], peak[axis] + 1], mode="wrap")
            below, centre, above = np.log(np.maximum(samples, 1e-12))
            curvature = below - 2 * centre + above
            offset = 0.5 * (below - above) / curvature if curvature < 0 else 0.0
            position = peak[axis] + float(np.clip(offset, -0.5, 0.5))
            shift[axis] = position - size if position > size / 2 else position
        return shift, float(correlation[peak] / peak_scale)


    def step_shift(index):
        return phase_shift(frame_spectrum(gated_frames[index - 1]), frame_spectrum(gated_frames[index]))


    with ThreadPoolExecutor(max_workers=workers) as _pool:
        steps = list(_pool.map(step_shift, range(1, num_frames)))
    step_shifts = np.array([(0.0, 0.0), *(shift for shift, _ in steps)])  # row i: shift of frame i from frame i - 1
    step_sizes = np.hypot(step_shifts[:, 0], step_shifts[:, 1])
    frame_positions = np.cumsum(step_shifts, axis=0)
    return (
        frame_height,
        frame_positions,
        frame_shape,
        frame_spectrum,
        frame_width,
        num_frames,
        phase_shift,
        step_shifts,
        step_sizes,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4 · Split the burst into fixations

    Ordinary steps are a few pixels long. A step longer than `GREAT_SHIFT_FACTOR` (10) times the median step, and longer than `GREAT_SHIFT_FLOOR` (20) pixels, is a saccade. The frame sequence is cut at every saccade, and each piece is one fixation.

    | Output | Shape · type | Content |
    |---|---|---|
    | `fixation_members` | list of `(frames,)` · `int` | the frame numbers of each fixation; they are consecutive |
    | `raw_fixations` | list of `(frames, rows, columns)` · `uint16` | each fixation's frames as recorded: not aligned, not cleaned |

    `raw_fixations[n]` is a view into `gated_frames`, not a copy. Copy it before changing it in place.
    """)
    return


@app.cell(hide_code=True)
def _(
    INK_MUTED,
    fixation_color,
    frame_positions,
    gated_frames,
    np,
    num_frames,
    plt,
    step_sizes,
):
    GREAT_SHIFT_FACTOR = 10.0  # a frame-to-frame shift this many times the burst's median shift is "great"...
    GREAT_SHIFT_FLOOR = 20.0   # ...as long as it is also at least this many pixels

    # when subpixel shifts are great, break the frame sequence into multiple fixations
    great_shift = max(GREAT_SHIFT_FACTOR * np.median(step_sizes[1:]), GREAT_SHIFT_FLOOR)
    fixation_members = np.split(np.arange(num_frames), np.flatnonzero(step_sizes > great_shift))
    print(f"Frame-to-frame shift: median {np.median(step_sizes[1:]):.2f} px, largest {step_sizes.max():.2f} px | "
          f"great-shift limit {great_shift:.1f} px -> {len(fixation_members)} fixation(s)")

    raw_fixations = [gated_frames[_members[0]:_members[-1] + 1] for _members in fixation_members]  # views, not copies
    print("raw_fixations: " + ", ".join(f"{frames.shape}" for frames in raw_fixations))

    # the eye's steps against the saccade limit, and its path, both colored by fixation
    _figure, _axes = plt.subplots(1, 2, figsize=(14, 4), gridspec_kw={"width_ratios": (1.6, 1)})
    for _number, _members in enumerate(fixation_members):
        stepped = _members[_members > 0]  # frame 0 has no step
        _axes[0].plot(stepped, step_sizes[stepped], "o-", color=fixation_color(_number), markersize=4, linewidth=1,
                     label=f"fixation {_number}")
        _axes[1].plot(frame_positions[_members, 1], frame_positions[_members, 0], "o-", color=fixation_color(_number),
                     markersize=4, linewidth=1, label=f"fixation {_number}")
    _axes[0].axhline(great_shift, color=INK_MUTED, linestyle="--", linewidth=1, label="saccade limit")
    _axes[0].set_yscale("log")
    _axes[0].set_xlabel("frame")
    _axes[0].set_ylabel("step from the frame before (px)")
    _axes[0].set_title("frame-to-frame steps")
    _axes[0].legend()
    _axes[1].invert_yaxis()  # rows grow downwards, as in the frames
    _axes[1].set_aspect("equal", adjustable="datalim")
    _axes[1].set_xlabel("x (px)")
    _axes[1].set_ylabel("y (px)")
    _axes[1].set_title("path of the eye")
    _figure.tight_layout()
    plt.show()
    return fixation_members, raw_fixations


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5 · Align the frames of each fixation

    Within a fixation the eye only jitters, so a shift is enough to line the frames up. For each fixation:

    1. **Choose the reference frame.** It is the frame with the best quality, where quality is sharpness plus vesselness, each standardized over the gated burst. If no frame of the fixation beats the burst's average, the frame closest to the fixation's median position is used instead.
    2. **Measure each frame's shift from the reference** by phase correlation directly against the reference frame. Adding up the steps of §3 would also add up their errors.
    3. **Average the aligned frames.** Each frame is shifted back onto the reference with cubic interpolation. A frame counts only where it really has data, so the border of the average is made from fewer frames.

    **Output:** `fixations`, one dictionary per fixation. §6 adds three more keys.

    | Key | Content |
    |---|---|
    | `frames` | its frame numbers (positions in `gated_frames`) |
    | `times` | when each of its frames was recorded, in seconds |
    | `reference` | the frame number of its reference frame |
    | `shifts` | `(dy, dx)` of each frame from the reference |
    | `coherence` | how well each frame matched the reference, from 0 to 1 |
    | `average` | the mean of the aligned frames (`float32`) |
    | `coverage` | how many frames were averaged at each pixel |
    """)
    return


@app.cell
def _(
    ThreadPoolExecutor,
    cv2,
    fixation_members,
    frame_height,
    frame_positions,
    frame_shape,
    frame_spectrum,
    frame_times,
    frame_width,
    gated_frames,
    np,
    phase_shift,
    sharpness,
    vesselness,
    workers,
):
    # choose the reference frame according to the highest sharpness and vesselness score, or the median frame if all scores are low
    # (both scores are standardized over the gated burst and summed; "low" means no frame of the fixation beats
    # the burst average, and the median frame is then the one closest to the fixation's median position)
    def standardize(scores):
        return (scores - scores.mean()) / (scores.std() + 1e-12)


    def covered_area(dy, dx, margin=0):
        """Return the (rows, columns) of the reference frame that a frame shifted by (dy, dx) really covers."""
        rows = slice(max(0, int(np.ceil(margin - dy))),
                     min(frame_height, int(np.floor(frame_height - 1 - margin - dy)) + 1))
        columns = slice(max(0, int(np.ceil(margin - dx))),
                        min(frame_width, int(np.floor(frame_width - 1 - margin - dx)) + 1))
        return rows, columns


    frame_quality = standardize(sharpness) + standardize(vesselness)

    fixations = []
    for _members in fixation_members:
        _reference = _members[np.argmax(frame_quality[_members])]
        if frame_quality[_reference] <= 0:
            distances = np.linalg.norm(frame_positions[_members] - np.median(frame_positions[_members], axis=0), axis=1)
            _reference = _members[np.argmin(distances)]

        # each fixation is a set of frames that are aligned to a single reference frame, and the fixations are then aligned to each other
        reference_spectrum = frame_spectrum(gated_frames[_reference])
        with ThreadPoolExecutor(max_workers=workers) as _pool:
            matches = list(_pool.map(
                lambda index: phase_shift(reference_spectrum, frame_spectrum(gated_frames[index])), _members
            ))
        shifts = np.array([shift for shift, _ in matches])

        # compute the average of each fixation, once fixation frames are aligned to their reference
        _total = np.zeros(frame_shape, dtype=np.float32)
        coverage = np.zeros(frame_shape, dtype=np.uint16)
        for _index, (_dy, _dx) in zip(_members, shifts):
            _aligned = cv2.warpAffine(
                gated_frames[_index].astype(np.float32), np.float32([[1, 0, -_dx], [0, 1, -_dy]]),
                (frame_width, frame_height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE,
            )
            # Only the pixels that the shifted frame really covers count towards the average.
            _area = covered_area(_dy, _dx)
            _total[_area] += _aligned[_area]
            coverage[_area] += 1

        fixations.append({
            "frames": _members,  # indices into gated_frames
            "times": frame_times[_members],  # seconds; when each frame was recorded (gaps where frames were dropped)
            "reference": _reference,
            "shifts": shifts,  # (dy, dx) of each frame from the reference
            "coherence": np.array([coherence for _, coherence in matches]),
            "average": _total / np.maximum(coverage, 1),
            "coverage": coverage,  # number of frames averaged at each pixel
        })
        print(f"Fixation {len(fixations) - 1}: frames {_members[0]}-{_members[-1]} ({len(_members)} frames), "
              f"reference {_reference}, largest shift from reference {np.linalg.norm(shifts, axis=1).max():.1f} px")
    return covered_area, fixations


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6 · Align the fixations to each other

    After a saccade the view changes by more than a shift, so a translation alone does not line two fixations up. The fixation with the most frames is the **anchor**, and every other fixation's average is mapped onto the anchor's average:

    1. Phase correlation gives a starting translation.
    2. **ECC** (enhanced correlation coefficient, `cv2.findTransformECC`) refines it into an affine map. ECC sees only the fine detail of the averages: the structure smaller than about `DETAIL_SIGMA` pixels. Between fixations the thick out-of-focus vessels shift against the sharp ones and would otherwise pull the fit away from them.
    3. The fit is judged by its **local misfit**: the averages are compared tile by tile, and the misfit is the median shift still left between them. If the affine map leaves more than `MISFIT_TOLERANCE` pixels, a homography (8 parameters) is tried as well. A fit is kept only if it lowers the misfit.

    | Output | Content |
    |---|---|
    | `anchor` | the anchor fixation's number |
    | `aligned_fixation_averages` | `(fixations, rows, columns)`: every fixation's average, resampled into the anchor's frame |
    | `fixations[n]["to_anchor"]` | the map from a point `(x, y)` in the anchor's frame to the same point in fixation `n`'s reference frame: 2 × 3 for a translation or an affine map, 3 × 3 for a homography |
    | `fixations[n]["model"]` | `"translation"`, `"affine"` or `"homography"`, whichever was kept |
    | `fixations[n]["misfit"]` | its median local misfit, in pixels |
    """)
    return


@app.cell
def _(
    cv2,
    fixations,
    frame_height,
    frame_shape,
    frame_spectrum,
    frame_width,
    np,
    phase_shift,
):
    DETAIL_SIGMA = 2.0      # pixels; ECC fits the structure finer than this, i.e. the in-focus vessels
    MISFIT_TILE = 256       # pixels; side of the tiles on which the leftover local shift is measured
    MISFIT_TOLERANCE = 0.5  # pixels; a median leftover shift above this makes the affine insufficient

    # then try to identify an affine transformation that aligns average fixation frames to each other
    # (every average is mapped onto the fixation with the most frames: phase correlation gives the starting
    # translation and ECC refines it. ECC is given only the fine detail, because between fixations the thick
    # out-of-focus vessels shift against the sharp ones and would otherwise pull the fit away from them.)
    ECC_CRITERIA = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6)
    anchor = int(np.argmax([len(_fixation["frames"]) for _fixation in fixations]))
    anchor_average = fixations[anchor]["average"]
    anchor_spectrum = frame_spectrum(anchor_average)


    def fine_detail(image):
        """Keep the structure finer than DETAIL_SIGMA, which is what the frame alignment locks onto."""
        return image - cv2.GaussianBlur(image, (0, 0), DETAIL_SIGMA)


    def warp_to_anchor(average, transform):
        """Resample an average into the anchor's frame; return it with its median local misfit in pixels."""
        warp = cv2.warpAffine if len(transform) == 2 else cv2.warpPerspective
        size = (frame_width, frame_height)
        warped = warp(average, transform, size, flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
        inside = warp(
            np.ones(frame_shape, dtype=np.uint8), transform, size, flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP
        ) > 0
        # The misfit is the shift still left between the two images, measured on half-overlapping tiles.
        residuals = []
        for top in range(0, frame_height - MISFIT_TILE + 1, MISFIT_TILE // 2):
            for left in range(0, frame_width - MISFIT_TILE + 1, MISFIT_TILE // 2):
                tile = (slice(top, top + MISFIT_TILE), slice(left, left + MISFIT_TILE))
                if inside[tile].all():
                    shift, _ = phase_shift(
                        frame_spectrum(anchor_average[tile]), frame_spectrum(warped[tile]), (MISFIT_TILE, MISFIT_TILE)
                    )
                    residuals.append(np.hypot(shift[0], shift[1]))
        return warped, float(np.median(residuals)) if residuals else np.inf


    anchor_detail = fine_detail(anchor_average)
    aligned_fixation_averages = np.empty((len(fixations), *frame_shape), dtype=np.float32)
    for _number, _fixation in enumerate(fixations):
        _average = _fixation["average"]
        (_dy, _dx), _ = phase_shift(anchor_spectrum, frame_spectrum(_average))
        transform, _model = np.float32([[1, 0, _dx], [0, 1, _dy]]), "translation"  # maps anchor (x, y) to this average's (x, y)
        _aligned, misfit = warp_to_anchor(_average, transform)
        if _number != anchor:
            average_detail = fine_detail(_average)
            _tried = [f"translation {misfit:.2f} px"]
            # if the affine map is insufficient, we can use an enhanced cross correlation to find a warping transform
            # (ECC is already what fits the affine, so the richer warp it is asked for is its 8-parameter homography;
            # each fit is kept only if it lowers the misfit)
            for candidate_model, motion in (("affine", cv2.MOTION_AFFINE), ("homography", cv2.MOTION_HOMOGRAPHY)):
                if candidate_model == "homography" and misfit <= MISFIT_TOLERANCE:
                    break
                start = transform if motion == cv2.MOTION_AFFINE else np.vstack([transform, [0, 0, 1]]).astype(np.float32)
                try:
                    _, _candidate = cv2.findTransformECC(
                        anchor_detail, average_detail, start.copy(), motion, ECC_CRITERIA, None, 5
                    )
                except cv2.error:
                    _tried.append(f"{candidate_model} did not converge")
                    continue
                candidate_aligned, candidate_misfit = warp_to_anchor(_average, _candidate)
                _tried.append(f"{candidate_model} {candidate_misfit:.2f} px")
                if candidate_misfit < misfit:
                    transform, _model, _aligned, misfit = _candidate, candidate_model, candidate_aligned, candidate_misfit
            _verdict = "within" if misfit <= MISFIT_TOLERANCE else "still above"
            print(f"Fixation {_number} -> fixation {anchor}: local misfit {' -> '.join(_tried)}; "
                  f"kept the {_model}, {_verdict} the {MISFIT_TOLERANCE} px tolerance")
        aligned_fixation_averages[_number] = _aligned
        _fixation.update({"to_anchor": transform, "model": _model, "misfit": misfit})
    return aligned_fixation_averages, anchor


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Blinking between the aligned averages checks the alignment by eye: whatever jumps between the images is not aligned.
    """)
    return


@app.cell
def _(SHOW_PREVIEWS, aligned_fixation_averages, create_animation):
    if SHOW_PREVIEWS:
        create_animation(aligned_fixation_averages, "fixation_averages", fps=2, width=960)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7 · Remove dust and glare

    Two things in the frames are not tissue. Both are dealt with before the frames are stabilized, so that every later step works on clean frames.

    - **Dust on the sensor** sits on the same sensor pixels in every frame, while the tissue moves under it. It dims the light by a fixed fraction, so it can be divided out.
    - **Glare** is light reflected off the wet surface. Where it clips, the pixel holds no tissue signal at all, so glare cannot be corrected. It is left out instead: those pixels count as *no data* in that frame.

    **Glare first.** In each frame a pixel is glare when

    - it is clipped, at `SATURATION_LEVEL` of the burst's largest value or above, or
    - it is more than `GLARE_EXCESS` brighter than the bright tissue around it. That level (`bright_level`) is the 95th percentile of the brightness in a window around the pixel. Vessels are darker than it and open tissue just reaches it, so only glare stands clear of it.

    Glare is then grown by `GLARE_GROW` pixels to take in its halo. A pixel that is too bright in nearly every frame is not glare but a stuck sensor pixel, and is kept apart. The test itself (`glare_in`) and its settings are defined in §2, whose frame gate leaves glare out of its scores in the same way.
    """)
    return


@app.cell
def _(
    GLARE_GROW,
    SATURATION_LEVEL,
    ThreadPoolExecutor,
    cv2,
    disc_kernel,
    frame_height,
    frame_shape,
    frame_width,
    gated_frames,
    glare_in,
    np,
    num_frames,
    workers,
):
    # SATURATION_LEVEL, GLARE_EXCESS, GLARE_GROW, BRIGHT_SCALE and BRIGHT_WINDOW are set with glare_in(), in §2
    STUCK_FRACTION = 0.9     # a pixel that is too bright in this fraction of the frames is stuck, not glare

    clipped_level = SATURATION_LEVEL * gated_frames.max()


    def too_bright(index):
        """Return the pixels of a frame that are clipped or stand out above the tissue, as flat indices."""
        return np.flatnonzero(glare_in(gated_frames[index], clipped_level))


    with ThreadPoolExecutor(max_workers=workers) as _pool:
        bright_pixels = list(_pool.map(too_bright, range(num_frames)))

    # a pixel that is too bright in nearly every frame is the sensor's doing (a hot pixel), not glare
    times_bright = np.bincount(np.concatenate(bright_pixels), minlength=frame_height * frame_width)
    stuck_pixels = (times_bright >= STUCK_FRACTION * num_frames).reshape(frame_shape)

    glare_pixels = []  # per frame: the pixels left out as glare, as flat indices into the frame
    for bright in bright_pixels:
        glare = np.zeros(frame_shape, dtype=np.uint8)
        glare.flat[bright] = 1
        glare[stuck_pixels] = 0
        glare_pixels.append(np.flatnonzero(cv2.dilate(glare, disc_kernel(GLARE_GROW))))

    bright_counts = [len(bright) - stuck_pixels.sum() for bright in bright_pixels]
    glare_counts = [len(glare) for glare in glare_pixels]
    print(f"Glare: {np.median(bright_counts):.0f} pixels per frame are clipped or stand out above the tissue "
          f"({min(bright_counts)} to {max(bright_counts)}); grown by {GLARE_GROW} px, "
          f"{np.median(glare_counts):.0f} pixels per frame are left out "
          f"({np.median(glare_counts) / (frame_height * frame_width) * 100:.2f}% of a frame)")
    print(f"Stuck pixels (too bright in at least {STUCK_FRACTION:.0%} of the frames): {stuck_pixels.sum()}"
          + "".join(f" at (x {x}, y {y})" for y, x in np.argwhere(stuck_pixels)[:5]))
    return glare_pixels, stuck_pixels


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Then the sensor.** If a frame showed nothing but tissue, it would equal the tissue picture, moved to where that frame saw it and scaled by the frame's brightness. So each frame is divided by exactly that, and the ratios are averaged pixel by pixel *on the sensor*. The tissue cancels, because it lies somewhere else on the sensor in every frame. What is left is each sensor pixel's own response: 1 for a sound pixel, less under dust.

    The tissue picture is the average of a fixation's frames, each shifted onto the reference frame as in §5, with the glare left out. Dust leaves a dark trail on that picture, so the calculation runs twice; the second round also leaves out the sensor pixels that the first found flawed.

    - Where the response is off by more than `DUST_DEPTH`, the spot is grown by `DUST_GROW` pixels and the frames are divided by the response there. Everywhere else the frames stay exactly as recorded.
    - A pixel that passes less than `DARKEST_GAIN` of the light cannot be restored. It is left out in every frame, like the stuck pixels.

    | Output | Content |
    |---|---|
    | `sensor_map` | `(rows, columns)`: the response of every sensor pixel, exactly 1 where the sensor is sound |
    | `unusable_pixels` | `(rows, columns)`, boolean: the sensor pixels that hold no data in any frame |
    | `glare_pixels` | per frame: the pixels left out as glare, as flat indices into the frame |
    | `stuck_pixels` | `(rows, columns)`, boolean: the stuck sensor pixels |
    | `clean_frame(i)` | gated frame `i` with the sensor map divided out, and 0 where it holds no data. Cleaned frames are computed when asked for instead of being stored as one more stack. |
    | `tissue`, `frame_factors` | each fixation's tissue picture (`NaN` where no frame saw the tissue clear) and each frame's brightness factor |
    | `viewing_tissue` | the tissue pictures with those `NaN` spots smoothed over, for the previews only |

    From here on, **0 in a frame means no data**.
    """)
    return


@app.cell
def _(
    cv2,
    disc_kernel,
    fixations,
    frame_height,
    frame_shape,
    frame_width,
    gated_frames,
    glare_pixels,
    np,
    num_frames,
    stuck_pixels,
):
    DUST_DEPTH = 0.03    # a sensor pixel whose response is off by more than this is flawed
    DUST_GROW = 4        # pixels by which the flawed spots are grown, to take in their soft edges
    DARKEST_GAIN = 0.25  # a pixel that passes less light than this cannot be restored and is left out instead
    MIN_VIEWS = 0.25     # a pixel's response is trusted when this fraction of the frames could measure it


    def glare_mask(index):
        """Return where a frame is left out as glare, as a boolean image."""
        mask = np.zeros(frame_shape, dtype=bool)
        mask.flat[glare_pixels[index]] = True
        return mask


    def moved_to_reference(image, dy, dx):
        """Move a frame's image to where it lies in its fixation's reference frame (0 where the frame has nothing)."""
        return cv2.warpAffine(image, np.float32([[1, 0, -dx], [0, 1, -dy]]), (frame_width, frame_height))


    def seen_from_frame(picture, dy, dx):
        """Move a picture in a fixation's reference frame to where a frame shifted by (dy, dx) saw it (NaN beyond it)."""
        return cv2.warpAffine(
            picture, np.float32([[1, 0, dx], [0, 1, dy]]), (frame_width, frame_height), borderValue=np.nan
        )


    def tissue_pictures(left_out):
        """Average each fixation's frames on the tissue, without glare and without the sensor pixels in `left_out`."""
        pictures = []
        for fixation in fixations:
            total = np.zeros(frame_shape, dtype=np.float32)
            weight = np.zeros(frame_shape, dtype=np.float32)
            for index, (dy, dx) in zip(fixation["frames"], fixation["shifts"]):
                good = ~(left_out | glare_mask(index))
                total += moved_to_reference(np.where(good, gated_frames[index], 0).astype(np.float32), dy, dx)
                weight += moved_to_reference(good.astype(np.float32), dy, dx)
            pictures.append(np.where(weight >= 1, total / np.maximum(weight, 1), np.nan).astype(np.float32))
        return pictures


    def sensor_response(pictures):
        """Return each sensor pixel's mean of frame / expected tissue, and every frame's brightness factor."""
        total = np.zeros(frame_shape, dtype=np.float32)
        views = np.zeros(frame_shape, dtype=np.float32)
        factors = np.ones(num_frames)
        sample = (slice(None, None, 4), slice(None, None, 4))  # every 4th pixel is plenty to fit one number per frame
        for fixation, picture in zip(fixations, pictures):
            for index, (dy, dx) in zip(fixation["frames"], fixation["shifts"]):
                expected = seen_from_frame(picture, dy, dx)  # the tissue as this frame saw it; NaN where unknown
                frame = gated_frames[index].astype(np.float32)
                usable = np.isfinite(expected) & ~glare_mask(index)
                expected[~usable] = 1
                fit = usable[sample]
                factors[index] = (np.dot(frame[sample][fit], expected[sample][fit])
                                  / np.dot(expected[sample][fit], expected[sample][fit]))
                total += np.where(usable, frame / (factors[index] * expected), 0)
                views += usable
        response = np.where(views >= MIN_VIEWS * num_frames, total / np.maximum(views, 1), 1)
        return response.astype(np.float32), factors


    # The tissue picture is needed to find the flawed sensor pixels, and the flawed pixels should stay out of the
    # tissue picture, because dust leaves a dark trail on it. Two rounds settle this: the second leaves out what
    # the first found.
    flawed = stuck_pixels.copy()
    for _ in range(2):
        tissue = tissue_pictures(left_out=flawed)
        _response, frame_factors = sensor_response(tissue)
        flawed = cv2.dilate((np.abs(_response - 1) > DUST_DEPTH).astype(np.uint8), disc_kernel(DUST_GROW)) > 0
        flawed |= stuck_pixels

    sensor_map = np.where(flawed, _response, 1).astype(np.float32)  # 1 wherever the sensor is fine
    unusable_pixels = stuck_pixels | (sensor_map < DARKEST_GAIN)   # sensor pixels that hold no data in any frame
    # for the previews: the tissue pictures, with the few spots that no frame saw clear smoothed over from around them
    viewing_tissue = [
        cv2.inpaint(np.nan_to_num(picture), np.isnan(picture).astype(np.uint8), 5, cv2.INPAINT_TELEA) for picture in tissue
    ]


    def clean_frame(index):
        """Return a gated frame with the sensor's flaws divided out, and 0 where it holds no data."""
        frame = np.rint(gated_frames[index] / sensor_map).astype(gated_frames.dtype)
        frame[unusable_pixels] = 0
        frame.flat[glare_pixels[index]] = 0
        return frame


    off = (np.abs(sensor_map - 1) > DUST_DEPTH).astype(np.uint8)
    spots, _, spot_stats, spot_centres = cv2.connectedComponentsWithStats(off)
    print(f"Sensor map: {spots - 1} spots where the response is off by more than {DUST_DEPTH:.0%}; "
          f"{(sensor_map != 1).sum()} pixels are corrected and {unusable_pixels.sum()} left out as unusable")
    for spot in np.argsort(-spot_stats[1:, cv2.CC_STAT_AREA])[:8] + 1:
        _left, _top, _width, height, _area = spot_stats[spot]
        _inside = sensor_map[_top:_top + height, _left:_left + _width]
        extreme = _inside.flat[np.argmax(np.abs(_inside - 1))]
        print(f"  (x {spot_centres[spot][0]:.0f}, y {spot_centres[spot][1]:.0f}): {_area} px, "
              f"response {extreme:.2f} at its {'darkest' if extreme < 1 else 'brightest'}")
    return clean_frame, frame_factors, sensor_map, viewing_tissue


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A check of the cleaning, without a video:

    - **Top left:** the sensor map, on a scale that makes even the faint dust spots visible.
    - **Top right:** in how many frames each pixel was left out as glare.
    - **Bottom:** a close-up of the darkest dust spot in the anchor's reference frame, as recorded and cleaned. Black pixels in the cleaned close-up are no data.
    """)
    return


@app.cell
def _(
    anchor,
    clean_frame,
    fixations,
    frame_height,
    frame_shape,
    frame_width,
    gated_frames,
    glare_pixels,
    np,
    plt,
    sensor_map,
):
    CLOSEUP = 240  # pixels; side of the close-up, shown at full resolution

    times_glare = np.bincount(np.concatenate(glare_pixels), minlength=frame_height * frame_width).reshape(frame_shape)
    dust_row, dust_column = np.unravel_index(np.argmin(sensor_map), frame_shape)
    _top = int(np.clip(dust_row - CLOSEUP // 2, 0, frame_height - CLOSEUP))
    _left = int(np.clip(dust_column - CLOSEUP // 2, 0, frame_width - CLOSEUP))
    _window = (slice(_top, _top + CLOSEUP), slice(_left, _left + CLOSEUP))
    _shown = fixations[anchor]["reference"]
    as_recorded, _cleaned = gated_frames[_shown][_window], clean_frame(_shown)[_window]
    _low, _high = np.percentile(as_recorded, [0.5, 99.5])

    _figure, _axes = plt.subplots(2, 2, figsize=(14, 9.5))
    _panels = (
        (sensor_map, "sensor map: the response of every sensor pixel (white: 1, sound; black: 0.85 or less)",
         dict(vmin=0.85, vmax=1.0)),
        (times_glare, f"frames in which each pixel was left out as glare (white: {times_glare.max()})",
         dict(vmin=0, vmax=max(1, times_glare.max()))),
        (as_recorded, f"darkest dust spot (x {dust_column}, y {dust_row}) in frame {_shown}, as recorded",
         dict(vmin=_low, vmax=_high)),
        (_cleaned, "the same frame, cleaned", dict(vmin=_low, vmax=_high)),
    )
    for _axis, (_image, _title, scale) in zip(_axes.ravel(), _panels):
        _axis.imshow(_image, cmap="gray", **scale)
        _axis.set_title(_title)
        _axis.axis("off")
    _figure.tight_layout()
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8 · Stabilize every frame

    Each frame now carries two pieces of motion: its own shift within its fixation (§5) and its fixation's map onto the anchor (§6). They are combined into one transform, so every cleaned frame is resampled **once**, with cubic interpolation. Where a frame has no data the value is 0: outside the frame, and where §7 left pixels out. The cubic resampling blends a pixel without data into the 2 pixels around it, so those are left out as well.

    The stabilized frames come in two layouts:

    | Output | Shape · type | Content |
    |---|---|---|
    | `stabilized_fixations` | list of `(frames, rows, columns)` · `uint16` | **one stack per fixation, aligned to its own reference frame**: §5's shifts only, without §6's map. A fixation can be worked on without relying on the alignment between fixations. §9–§16 all work on these. |
    | `stabilized_frames` | `(kept, rows, columns)` · `uint16` | every frame in the **anchor's** frame, laid out like `gated_frames`: the burst as a whole |
    | `stabilized_left_out` | per frame of `stabilized_frames` | the pixels inside the frame without data, as flat indices; the preview uses it |

    The anchor's entry in `stabilized_fixations` is a view of `stabilized_frames`, not a second copy. Copy it before changing it in place.
    """)
    return


@app.cell
def _(
    anchor,
    clean_frame,
    cv2,
    fixations,
    frame_height,
    frame_shape,
    frame_width,
    gated_frames,
    np,
    num_frames,
):
    def anchor_to_reference(fixation):
        """Return the 3x3 map from anchor (x, y) to the same point's (x, y) in this fixation's reference frame."""
        to_reference = np.eye(3)
        to_reference[:len(fixation["to_anchor"])] = fixation["to_anchor"]
        return to_reference


    def warp_frame(index, to_frame):
        """Resample a cleaned frame through a 3x3 map from output (x, y) to that frame's (x, y).

        Returns the resampled frame, and where inside that frame there is no data (the frame is 0 there)."""
        frame = clean_frame(index)
        size = (frame_width, frame_height)
        warped = cv2.warpPerspective(frame, to_frame, size, flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
        # the cubic resampling blends a pixel without data (0) into the 2 pixels around it, so those are left out too
        empty = cv2.warpPerspective(
            (frame == 0).astype(np.uint8), to_frame, size, flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP
        )
        left_out = cv2.dilate(empty, np.ones((5, 5), np.uint8)) > 0
        warped[left_out] = 0
        return warped, left_out


    # a frame's own shift and its fixation's map onto the anchor are combined into one transform, so each frame
    # is resampled only once. Pixels a frame does not cover stay 0.
    stabilized_frames = np.zeros_like(gated_frames)
    stabilized_fixations = []
    stabilized_left_out = [None] * num_frames  # per frame of stabilized_frames: the pixels inside the frame without data
    for _number, _fixation in enumerate(fixations):
        _members = _fixation["frames"]
        _to_reference = anchor_to_reference(_fixation)
        if _number == anchor:
            # The anchor's own reference is the common frame, so its entry is a view of stabilized_frames
            # rather than a second copy; copy it before changing it in place.
            own_frames = stabilized_frames[_members[0]:_members[-1] + 1]
        else:
            own_frames = np.zeros((len(_members), *frame_shape), dtype=gated_frames.dtype)
        for _position, (_index, (_dy, _dx)) in enumerate(zip(_members, _fixation["shifts"])):
            to_frame = np.array([[1, 0, _dx], [0, 1, _dy], [0, 0, 1.0]])  # this fixation's reference (x, y) -> this frame
            stabilized_frames[_index], _left_out = warp_frame(_index, to_frame @ _to_reference)
            stabilized_left_out[_index] = np.flatnonzero(_left_out)
            if _number != anchor:
                own_frames[_position], _ = warp_frame(_index, to_frame)
        stabilized_fixations.append(own_frames)

    print(f"stabilized_frames: {stabilized_frames.shape} | "
          f"stabilized_fixations: {[frames.shape for frames in stabilized_fixations]}")
    return (
        anchor_to_reference,
        stabilized_fixations,
        stabilized_frames,
        stabilized_left_out,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Did it work?** The plain mean of the anchor's raw frames against the mean of its stabilized frames. Without stabilization the jitter smears every vessel; with it, the fine vessels come out sharp. The bottom row shows the middle of the field at full resolution.
    """)
    return


@app.cell
def _(
    anchor,
    frame_height,
    frame_shape,
    frame_width,
    np,
    plt,
    raw_fixations,
    stabilized_fixations,
):
    # the plain mean of the anchor's raw frames against the mean of its stabilized frames (over the frames with data)
    raw_mean = raw_fixations[anchor].mean(axis=0, dtype=np.float64)
    _total = np.zeros(frame_shape, dtype=np.float64)
    _count = np.zeros(frame_shape, dtype=np.uint16)
    for _frame in stabilized_fixations[anchor]:
        _total += _frame
        _count += _frame > 0
    stabilized_mean = np.where(_count > 0, _total / np.maximum(_count, 1), np.nan)

    _middle = (slice(frame_height // 2 - 160, frame_height // 2 + 160), slice(frame_width // 2 - 240, frame_width // 2 + 240))
    _low, _high = np.nanpercentile(stabilized_mean[::4, ::4], [0.5, 99.5])
    _figure, _axes = plt.subplots(2, 2, figsize=(14, 9.5))
    for _column, (_image, _name) in enumerate(((raw_mean, "mean of the raw frames"),
                                            (stabilized_mean, "mean of the stabilized frames"))):
        for _row, part in enumerate((np.s_[:, :], _middle)):
            _axes[_row, _column].imshow(_image[part], cmap="gray", vmin=_low, vmax=_high)
            _axes[_row, _column].set_title(f"fixation {anchor}: {_name}" + (", middle at full resolution" if _row else ""))
            _axes[_row, _column].axis("off")
    _figure.tight_layout()
    plt.show()
    del raw_mean, _total, _count, stabilized_mean
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The stabilized burst, in the anchor's frame. The vessels should stay in place while the edge of each frame moves around them. For viewing only, a pixel that §7 left out shows what the other frames saw at that spot of tissue; in `stabilized_frames` it is 0.
    """)
    return


@app.cell
def _(
    PREVIEW_WIDTH,
    SHOW_PREVIEWS,
    anchor,
    anchor_to_reference,
    create_animation,
    cv2,
    fixations,
    fps,
    frame_factors,
    frame_height,
    frame_width,
    np,
    num_frames,
    stabilized_frames,
    stabilized_left_out,
    viewing_tissue,
):
    # for viewing only, a pixel that was left out shows what the other frames saw at that spot of tissue
    if SHOW_PREVIEWS:
        view_height = round(PREVIEW_WIDTH * frame_height / frame_width)
        _preview_frames = np.empty((num_frames, view_height, PREVIEW_WIDTH), dtype=np.uint16)
        for _number, _fixation in enumerate(fixations):
            _picture = viewing_tissue[_number]
            if _number != anchor:  # this fixation's tissue picture, mapped into the anchor's frame
                _picture = cv2.warpPerspective(
                    _picture, anchor_to_reference(_fixation), (frame_width, frame_height),
                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                )
            for _index in _fixation["frames"]:
                _shown = stabilized_frames[_index].astype(np.float32)
                _left_out = stabilized_left_out[_index]
                _shown.flat[_left_out] = frame_factors[_index] * _picture.flat[_left_out]
                _preview_frames[_index] = cv2.resize(_shown, (PREVIEW_WIDTH, view_height), interpolation=cv2.INTER_AREA)
        create_animation(_preview_frames, "stabilized_burst", fps=fps)
        del _preview_frames
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9 · The mean frame of each fixation

    After stabilization a pixel shows the same spot of tissue in every frame of a fixation, so its mean over time is the static picture: the anatomy. §10 fits the background on it. Nothing is subtracted here. The temporal mean is taken out later, in density, once the background is gone (§11, §13).

    A frame counts only where it has data. That leaves out a margin of `EDGE_MARGIN` pixels inside its border, where the resampling mixed in the empty outside, and the pixels that §7 marked as no data.

    | Output | Shape · type | Content |
    |---|---|---|
    | `fixation_means` | list of `(rows, columns)` · `float32` | each fixation's mean frame in DN, `NaN` where no frame has data |
    | `frame_area(n, i)` | | the rows and columns of fixation `n`'s reference frame that its frame `i` covers, inside the margin |
    """)
    return


@app.cell
def _(covered_area, fixations, frame_shape, np, stabilized_fixations):
    EDGE_MARGIN = 2  # pixels dropped inside each frame's border, where the cubic resampling mixed in the empty outside


    def frame_area(number, position):
        """Return the (rows, columns) of fixation `number`'s reference frame that its frame `position` really covers,
        EDGE_MARGIN pixels inside the frame's border."""
        dy, dx = fixations[number]["shifts"][position]
        return covered_area(dy, dx, EDGE_MARGIN)


    fixation_means = []  # per fixation: (rows, cols) mean over the frames that cover each pixel, NaN where none does
    for _number, frames in enumerate(stabilized_fixations):
        _total = np.zeros(frame_shape, dtype=np.float32)
        _count = np.zeros(frame_shape, dtype=np.uint16)
        for _position, _frame in enumerate(frames):
            _area = frame_area(_number, _position)
            _total[_area] += _frame[_area]
            _count[_area] += _frame[_area] > 0  # 0 marks the pixels left out as glare or as unusable
        fixation_means.append(np.where(_count > 0, _total / np.maximum(_count, 1), np.nan).astype(np.float32))
        print(f"Fixation {_number}: mean of {len(frames)} frames, "
              f"{_count.sum() / _count.size / len(frames) * 100:.1f}% of pixels have data")
    return fixation_means, frame_area


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 10 · Fit the background and measure the density

    The illumination is uneven: on this burst the background is about twice as bright in some places as in others, and the vessels sit on top of it. This step fits the background and measures every pixel against it.

    It works on the logarithm of the image. There, a vessel that absorbs a fixed fraction of the light lowers the value by a fixed amount, whatever the brightness behind it:

    - $L = \ln I$ is the log image;
    - $B$ is the fitted background in the same units: what $L$ would be without the vessels;
    - $D = B - L$ is the **optical density**: about 0 on background and positive in vessels. Where vessels overlap, their densities add.

    **Why the background comes before any temporal mean.** Flicker multiplies a whole frame $t$ by a factor $f_t$ close to 1. In log space that factor is a constant, so it shifts every pixel's density by the same amount:

    $$
    D_t \;=\; B - \ln\!\left(f_t\, I_t\right) \;=\; \left(B - \ln I_t\right) - \ln f_t .
    $$

    Each frame is centred on 0 over the background pixels: its **offset**, its median density there, is subtracted. The shift $-\ln f_t$ is part of that offset, so the flicker leaves with it and needs no step of its own. A camera gamma does not change this, since $(f_t I)^{\gamma} = f_t^{\gamma} I^{\gamma}$ is still one factor per frame. The check at the end of this section measures it.

    `fit_background` works in four stages:

    1. **First guess.** An upper envelope of $L$: a grey closing fills in every dark structure that a disc of `radius` pixels cannot fit inside, so the vessels disappear. A pixel counts as background when its density against this envelope is below the median plus `cutoff` robust standard deviations.
    2. **Refit**, `iterations` times. A mask of everything that stands out against the local noise is built from the current density and widened by `dilation` pixels. $B$ is refitted as a local mean of $L$ over the pixels outside the mask, with wider windows bridging the wide vessels.
    3. **Density refit.** Every pixel whose density is above `od_threshold` times the noise joins the mask, and $B$ is refitted.
    4. **Glare refit.** Pixels far brighter than the background (density below minus `glare_threshold` times the noise) are dropped, and $B$ is refitted.

    **The final fits are thin plates, not local means.** The refits that only build the mask use the local mean (`masked_mean`, `sigma` wide), which is cheap. But a local mean over 20% of the pixels is a mosaic: wherever the background pixels sit more than a window apart, it degenerates to the nearest pixel's value and shows cell edges. Every refit that produces a background that is used (the last of the `iterations`, the density refit, the glare refit, and §12's quiet refit) is instead a **thin plate** (`thin_plate_background`): the surface through the background pixels with the least bending energy, $\sum_{bg} (B - L)^2 + \lambda \sum |\nabla^2 B|^2$, solved on a grid `THIN_PLATE_BLOCK` pixels coarse. $\lambda$ is set by `wavelength`: the fit follows the background down to about that wavelength and bridges anything narrower, with no edges. On this burst, scored on background tiles held out of the fit, a 30 px thin plate interpolates 16 px tiles with an error of 0.0048 against the local mean's 0.0060, and 48 px tiles with 0.0075 against 0.0105 (in optical density; the noise of the mean is 0.0016). Simply widening the local mean makes both worse: the background has real structure at 15 to 40 px.

    The functions below implement it; their docstrings give the details. `burst_density` measures every frame of a stack against one fitted background, and `saturated_pixels` finds the pixels that saturate in any recorded frame, which `fit_background` leaves out.
    """)
    return


@app.cell
def _(
    ThreadPoolExecutor,
    apply_hysteresis_threshold,
    cv2,
    distance_transform_edt,
    downscale_local_mean,
    np,
    scipy,
):
    # background estimation in log space: a first guess of the background from
    # an upper envelope, and the first guess of which pixels are background
    #
    #   L   = ln I, the log image
    #   B0  = upper envelope of L: L with every dark line narrower than the
    #         closing disc filled in
    #   OD0 = B0 - L, the first optical density: ~0 on background, positive in
    #         vessels (overlapping vessels add)
    #
    # then the refit (fit_background): a vessel mask from the contrast-to-noise
    # map takes the vessels out, and B is fitted on the background pixels alone.
    # frame_density applies a fitted B to single frames.


    def log_image(image, valid=None, saturation=4095):
        '''
        natural log of the image. empty (<= 0), saturated (>= saturation) and
        invalid pixels are not data; they take the log of the nearest good pixel

        input: 2d image, optional mask of valid pixels, saturation level (4095
        for 12-bit camera data)

        output: L = ln I as float32, boolean mask of the good pixels
        '''
        image = np.asarray(image, dtype=np.float64)
        ok = np.isfinite(image) & (image > 0) & (image < saturation)
        if valid is not None:
            ok &= valid
        if not ok.any():
            raise ValueError('no usable pixels')

        L = np.log(np.where(ok, image, 1))
        if not ok.all():
            # indices of the nearest good pixel, for every pixel
            nearest = distance_transform_edt(~ok, return_distances=False, return_indices=True)
            L = L[tuple(nearest)]

        return L.astype(np.float32), ok


    def upper_envelope(L, radius=60, block=4, smooth=None):
        '''
        first guess of the background: grey closing (max filter, then min filter
        over a disc) fills every dark structure the disc can't fit inside, so
        vessels disappear and the background around them remains. the result sits
        slightly above the true background (the max filter latches onto noise
        peaks), and below L only on bright details smaller than the block grid
        and smoothing

        for speed the closing runs on a grid `block` times smaller, then is
        smoothed and resized back

        input: log image, disc radius in full-size pixels (by the usual definition
        of closing, dark structures up to about 2 x radius wide get filled), block
        size, smoothing sigma in grid pixels (defaults to radius / block / 2, as
        in the report)

        output: B0, same shape as L
        '''
        rows, cols = L.shape

        # pad to a multiple of the block by reflection so block averages stay honest
        pad_rows, pad_cols = (-rows) % block, (-cols) % block
        padded = np.pad(L, ((0, pad_rows), (0, pad_cols)), mode='reflect')
        small = downscale_local_mean(padded, (block, block)).astype(np.float32)

        grid_radius = max(1, round(radius / block))
        disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grid_radius + 1,) * 2)
        closed = cv2.morphologyEx(small, cv2.MORPH_CLOSE, disc, borderType=cv2.BORDER_REFLECT)

        if smooth is None:
            smooth = grid_radius / 2
        closed = cv2.GaussianBlur(closed, (0, 0), smooth, borderType=cv2.BORDER_REFLECT)

        full = cv2.resize(closed, (padded.shape[1], padded.shape[0]),
                          interpolation=cv2.INTER_LINEAR)
        return full[:rows, :cols]


    def robust_sd(x):
        '''
        standard deviation estimated from the median absolute deviation, so a
        minority of extreme values (vessels) barely affect it
        '''
        return 1.4826 * np.median(np.abs(x - np.median(x)))


    def first_background(image, valid=None, radius=60, block=4, cutoff=2, saturation=4095):
        '''
        the report's first guess of the background and of which pixels are
        background

        a pixel counts as background when its (lightly blurred) optical density is
        below median + cutoff x robust sd: most pixels are background, so the
        median is typical background and vessels are the outliers above it

        input: 2d image, optional valid mask, envelope settings (see
        upper_envelope), cutoff in robust standard deviations, saturation level

        output: dict with L (log image), ok (usable pixels), B0 (first background,
        log units), OD0 (B0 - L) and bg (first background pixels)
        '''
        L, ok = log_image(image, valid, saturation)
        B0 = upper_envelope(L, radius, block)
        OD0 = B0 - L

        S = cv2.GaussianBlur(OD0, (0, 0), 1)
        values = S[ok]
        bg = ok & (S < np.median(values) + cutoff * robust_sd(values))

        return {'L': L, 'ok': ok, 'B0': B0, 'OD0': OD0, 'bg': bg}


    # background fitting, the rest of the report's step 1. the background is
    # refitted on background pixels only, after a vessel mask built from the
    # contrast-to-noise map (the report's step 2) has removed the vessels


    def blur(x, sigma):
        '''
        gaussian blur with reflected borders. wide blurs are smooth, so above
        8 px they run on a smaller grid and are resized back, which is much faster
        and visually identical
        '''
        x = np.asarray(x, dtype=np.float32)
        if sigma <= 8:
            return cv2.GaussianBlur(x, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)

        factor = int(sigma // 4)
        rows, cols = x.shape
        small = cv2.resize(x, (max(1, cols // factor), max(1, rows // factor)),
                           interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), sigma / factor, borderType=cv2.BORDER_REFLECT)
        return cv2.resize(small, (cols, rows), interpolation=cv2.INTER_LINEAR)


    def masked_mean(x, weight, sigma, octaves=4, falloff=0.03):
        '''
        local mean of x over the pixels where weight is 1 ("normalized
        convolution"). wider windows, each counting falloff times less than the
        one before, fill holes the narrow one can't reach, so wide vessels are
        bridged from the background around them

        input: 2d image, boolean / 0-1 weight, base sigma in pixels

        output: local mean, same shape
        '''
        weight = np.asarray(weight, dtype=np.float32)
        x = np.asarray(x, dtype=np.float32)
        numerator = np.zeros_like(x)
        denominator = np.zeros_like(x)
        for k in range(octaves):
            numerator += falloff ** k * blur(x * weight, sigma * 2 ** k)
            denominator += falloff ** k * blur(weight, sigma * 2 ** k)

        # with no background anywhere near, fall back to the global background mean
        overall = x[weight > 0].mean() if (weight > 0).any() else x.mean()
        eps = falloff ** octaves
        return (numerator + eps * overall) / (denominator + eps)


    THIN_PLATE_BLOCK = 4  # pixels; the thin plate is solved on a grid this many pixels coarse


    def grid_laplacian(x):
        """5-point Laplacian on a grid, with reflecting borders (a border pixel's missing neighbour is itself)."""
        out = -4.0 * x
        out[1:] += x[:-1]
        out[:-1] += x[1:]
        out[:, 1:] += x[:, :-1]
        out[:, :-1] += x[:, 1:]
        out[0] += x[0]
        out[-1] += x[-1]
        out[:, 0] += x[:, 0]
        out[:, -1] += x[:, -1]
        return out


    def thin_plate_background(x, weight, wavelength=30.0, block=THIN_PLATE_BLOCK, tolerance=1e-6, max_iterations=500):
        '''
        the smoothest surface through the pixels where weight is 1: the thin
        plate that minimizes sum_bg (B - x)^2 + lambda sum |laplacian B|^2. it
        bridges holes of any width without the edges a local mean shows where
        the background pixels are sparse

        the fit runs on a grid `block` pixels coarse (block means of x over the
        weighted pixels, weighted by their share of the block) and is brought
        back to full size with cubic interpolation. lambda comes from
        `wavelength`: the surface follows the data down to about that
        wavelength (half power at wavelength = 2 pi lambda^(1/4) grid pixels)

        the normal equations (W + lambda L^T L) B = W x are solved by conjugate
        gradients, preconditioned by the same operator with uniform weights,
        which a cosine transform diagonalizes. a few hundred cheap iterations
        reach the direct solution to about 1e-4 of the density noise

        input: 2d image, boolean / 0-1 weight, wavelength in full-size pixels,
        block size, relative tolerance, iteration cap

        output: the fitted surface, same shape as x, float32
        '''
        x = np.asarray(x, dtype=np.float32)
        rows, cols = x.shape
        pad_rows, pad_cols = (-rows) % block, (-cols) % block
        padded = np.pad(x, ((0, pad_rows), (0, pad_cols)), mode='reflect')
        w = np.pad(np.asarray(weight, dtype=np.float32), ((0, pad_rows), (0, pad_cols)), mode='constant')
        w_small = downscale_local_mean(w, (block, block)).astype(np.float64)
        y = downscale_local_mean(padded * w, (block, block)) / np.maximum(w_small, 1e-9)
        y = np.where(w_small > 0, y, 0.0).astype(np.float64)
        m, n = y.shape
        mean = (w_small * y).sum() / w_small.sum()  # solved as a deviation from the mean: the Laplacian ignores constants
        y -= mean
        lam = (wavelength / (2 * np.pi * block)) ** 4

        # the preconditioner: the operator with every weight at the average, diagonal in the cosine basis
        k, l = np.arange(m)[:, None], np.arange(n)[None, :]
        mu = -4 * np.sin(np.pi * k / (2 * m)) ** 2 - 4 * np.sin(np.pi * l / (2 * n)) ** 2  # eigenvalues of grid_laplacian
        spectrum = w_small.mean() + lam * mu ** 2

        def apply(v):
            return w_small * v + lam * grid_laplacian(grid_laplacian(v))

        def precondition(r):
            return scipy.fft.idctn(scipy.fft.dctn(r, type=2, norm='ortho') / spectrum, type=2, norm='ortho')

        b = w_small * y
        b_norm = np.sqrt((b * b).sum())
        solution = precondition(b)
        residual = b - apply(solution)
        z = precondition(residual)
        direction = z.copy()
        rz = (residual * z).sum()
        for _ in range(max_iterations):
            a_direction = apply(direction)
            step = rz / (direction * a_direction).sum()
            solution += step * direction
            residual -= step * a_direction
            if np.sqrt((residual * residual).sum()) <= tolerance * b_norm:
                break
            z = precondition(residual)
            rz_new = (residual * z).sum()
            direction = z + (rz_new / rz) * direction
            rz = rz_new

        full = cv2.resize((solution + mean).astype(np.float32), (padded.shape[1], padded.shape[0]),
                          interpolation=cv2.INTER_CUBIC)
        return full[:rows, :cols]


    def local_rms(d, bg, window):
        '''
        typical size of d near each pixel, measured on background pixels only.
        values beyond 3 robust standard deviations are capped, and the result is
        floored at 5 % of the global level

        input: 2d signal, boolean background mask, window sigma in pixels

        output: local rms, same shape
        '''
        level = 1.4826 * np.median(np.abs(d[bg]))
        capped = np.minimum(d ** 2, (3 * level) ** 2)
        return np.sqrt(np.maximum(masked_mean(capped, bg, window), (0.05 * level) ** 2))


    def band_cnr(od, bg, bands=(1, 2, 4, 8, 16, 32)):
        '''
        contrast against the local noise (the report's step 2): at each size s,
        centre minus a surround twice as wide, divided by its local noise on
        background pixels. a thin vessel stands out at a small size, a wide one at
        a large size

        input: optical density, boolean background mask, band sizes in pixels

        output: Z, the contrast-to-noise ratio of the best band
        '''
        z = np.full(od.shape, -np.inf, dtype=np.float32)
        for s in bands:
            d = blur(od, s) - blur(od, 2 * s)
            z = np.maximum(z, d / local_rms(d, bg, max(24, 4 * s)))
        return z


    def fit_background(image, valid=None, radius=60, block=4, cutoff=2, iterations=2,
                       z_threshold=2, z_low=1, noise_threshold=3, dilation=5, close_radius=0,
                       od_threshold=2, glare_threshold=5, sigma=8, wavelength=30.0, noise_window=48,
                       bands=(1, 2, 4, 8, 16, 32), saturation=4095):
        """
        the report's full step 1, with a wider vessel mask: start from the upper
        envelope (first_background), then repeat `iterations` times:
          1. Z = contrast-to-noise of the current OD (band_cnr)
          2. vessel mask M = Z above z_threshold, plus weaker Z above z_low that
             connects to it (hysteresis: faint stretches of a visible vessel count,
             isolated texture doesn't), plus lightly blurred OD above
             noise_threshold x the local noise. optionally closed with a disc of
             close_radius (fills a gap along an artery's central light reflex),
             then dilated by `dilation` px so the vessels' soft edges don't leak
             into the background
          3. refit the background B on the pixels outside M: a local mean
             (masked_mean, sigma) while the mask is still being built, a thin
             plate (thin_plate_background, wavelength) for every background
             that is used: the last iteration and the refits below. with
             wavelength=None those are local means too (§15's smear)
          4. OD = B - L
        then two optional extra refits:
          - od refit: add every pixel whose OD is above od_threshold x noise to
            the mask, refit (the report's "change 1": the density itself finds
            the faint vessel stretches the contrast map missed)
          - glare: pixels far brighter than the background (OD below
            -glare_threshold x noise) are not background either; drop them and
            refit

        on the test burst, the wider mask (hysteresis, 5 px dilation, od refit)
        keeps ~40 % more density on faint vessels and removes the dip of B under
        wide vessels, while the background residual gets flatter, not worse

        input: 2d image, optional valid mask (pass ~saturated, from the frames:
        a pixel saturated in some frames averages below the saturation level),
        first-guess settings (see first_background), number of refits, mask
        thresholds (z_low=None for a plain threshold, od_threshold=None or
        glare_threshold=None to skip those refits), mask closing and dilation,
        background sigma (mask-building refits), thin-plate wavelength
        (final refits; None for a local mean of `sigma` there as well),
        noise window, contrast bands, saturation level (all sizes in pixels)

        output: dict with L, ok, B0, OD0, bg0 (the first guess and its background
        pixels), B (fitted background, log units), OD (B - L, the target),
        M (pixels kept out of the fit: deliberately generous, not a vessel
        segmentation), bg (background
        pixels), Z (contrast-to-noise), noise (local noise of OD), glare (pixels
        dropped as glare), and history: one dict per refit with its name and that
        refit's M, bg, B and OD
        """
        first = first_background(image, valid, radius, block, cutoff, saturation)
        L, ok, bg = first['L'], first['ok'], first['bg']
        B, od = first['B0'], first['OD0']
        vessels, z = ~bg, None
        disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilation + 1,) * 2)
        history = []

        def refit(name, final=False):
            nonlocal bg, B, od
            bg = ok & ~vessels
            B = thin_plate_background(L, bg, wavelength) if final and wavelength else masked_mean(L, bg, sigma)
            od = B - L
            history.append({'name': name, 'M': vessels, 'bg': bg, 'B': B, 'OD': od})

        def noise_of(od, bg):
            smooth = blur(od, 1)
            return smooth, local_rms(smooth - np.median(smooth[bg]), bg, noise_window)

        smooth, noise = noise_of(od, bg)
        for i in range(iterations):
            z = band_cnr(od, bg, bands)
            smooth, noise = noise_of(od, bg)
            if z_low is None:
                vessels = z > z_threshold
            else:
                vessels = apply_hysteresis_threshold(z, z_low, z_threshold)
            vessels |= smooth > noise_threshold * noise
            if close_radius:
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_radius + 1,) * 2)
                vessels = cv2.morphologyEx(vessels.astype(np.uint8), cv2.MORPH_CLOSE,
                                           kernel).astype(bool)
            vessels = cv2.dilate(vessels.astype(np.uint8), disc).astype(bool)
            refit(f'refit {i + 1}', final=(i == iterations - 1))

        if od_threshold is not None:
            vessels = vessels | (blur(od, 1) > od_threshold * noise)
            refit('od refit', final=True)

        glare = np.zeros(od.shape, bool)
        if glare_threshold is not None:
            glare = ok & (od < -glare_threshold * noise)
            if glare.any():
                ok = ok & ~glare
                refit('glare refit', final=True)

        if not ok.all():
            nearest = distance_transform_edt(~ok, return_distances=False, return_indices=True)
            od = od[tuple(nearest)]
            if history:
                history[-1]['OD'] = od

        return {**first, 'bg0': first['bg'], 'ok': ok, 'B': B, 'OD': od, 'M': vessels,
                'bg': bg, 'Z': z, 'noise': noise, 'glare': glare, 'history': history}


    def frame_density(frame, background, background_pixels=None, saturation=4095):
        """
        optical density of a single stabilized frame against a background
        fitted on the fixation's mean frame, so every frame gets exactly the
        same subtraction. if background_pixels is given, the frame's median
        density on those pixels is subtracted, so a frame exposed a little
        differently from the average still centres on zero

        input: 2d frame in the fixation's reference frame, B from
        fit_background, optional background-pixel mask, saturation level

        output: OD of the frame (nan where the frame isn't data), the offset
        that was subtracted
        """
        frame = np.asarray(frame, dtype=np.float32)
        ok = np.isfinite(frame) & (frame > 0) & (frame < saturation)
        L = np.log(np.where(ok, frame, 1))

        od = np.where(ok, background - L, np.nan).astype(np.float32)
        offset = 0.0
        if background_pixels is not None:
            values = od[background_pixels & np.isfinite(od)]
            if values.size:
                offset = float(np.median(values))
                od -= offset
        return od, offset


    def burst_density(frames, background, background_pixels=None, saturation=4095, workers=None):
        """
        optical density of every frame of a stabilized stack against one
        fitted background: frame_density applied to each frame, so the vessels
        of every frame are measured against the same background. the result is
        a density burst in which the vessels sit still and the background is
        flat: the burst to watch, average, or follow over time

        input: stack of shape (frames, rows, cols), B from fit_background,
        optional background-pixel mask (each frame is centred on zero over it),
        saturation level, number of threads

        output: density burst as float32 (nan where a frame has no data), and the
        (frames,) offsets subtracted
        """
        density = np.empty(frames.shape, dtype=np.float32)
        offsets = np.zeros(len(frames))

        def one(i):
            density[i], offsets[i] = frame_density(frames[i], background, background_pixels, saturation)

        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(one, range(len(frames))))

        return density, offsets


    def saturated_pixels(frames, transforms, saturation=4095):
        """
        mask of the pixels saturated in any frame of a fixation, in its
        reference frame, for fit_background's `valid`. tested on the raw frames: the
        stabilized frames are interpolated, which overshoots near bright spots
        and would flag pixels that never saturated, and the average can't tell,
        since a pixel saturated in some frames averages below the saturation level

        input: the fixation's frames as recorded, of shape (frames, rows, cols),
        the (frames, 2, 3) maps from the reference frame to each frame,
        saturation level

        output: boolean mask, same shape as one frame
        """
        rows, cols = frames.shape[1:]
        saturated = np.zeros((rows, cols), bool)
        for frame, transform in zip(frames, transforms):
            hit = frame >= saturation
            if hit.any():
                warped = cv2.warpAffine(hit.astype(np.uint8), transform, (cols, rows),
                                        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                saturated |= warped.astype(bool)
        return saturated

    return (
        blur,
        burst_density,
        fit_background,
        masked_mean,
        robust_sd,
        saturated_pixels,
        thin_plate_background,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Each fixation gets its own background, fitted on its mean frame by `fit_background` alone, without temporal data: the mask is built with local means `BACKGROUND_SIGMA` wide, the background itself is a thin plate that follows the tissue down to `BACKGROUND_WAVELENGTH` pixels. §12 refits it on the quiet pixels. The illumination is fixed to the camera while stabilization fixes the tissue, so after a saccade the lighting pattern lies somewhere else on the tissue. That is why each fixation needs its own fit. Pixels that saturate in any frame are kept out of the fit; they are looked up in `gated_frames`, before any resampling.

    Every stabilized frame is then measured against its fixation's $B$ and centred on 0 over the background pixels (`measure_density`). `temporal_mean` gives the mean density over time. §11 finds the quiet pixels from these, and §12 measures every frame again against the refitted background.

    | Output | Content |
    |---|---|
    | `background_fits` | per fixation, the dictionary from `fit_background`, in the fixation's own reference frame: `B` the fitted background, `OD` the density of the mean frame, `bg` the background pixels, `M` the pixels kept out of the fit, `ok` the usable pixels, and `history` with every refit |
    | `density_fixations` | per fixation, `(frames, rows, columns)` `float32` optical density, `NaN` where a frame has no data |
    | `density_offsets` | per fixation, the offset subtracted from each frame |
    | `density_means` | per fixation, `(rows, columns)`: the mean density over the frames that have data at each pixel |
    | `measure_density()`, `temporal_mean()` | the two functions; §12 uses them again |
    """)
    return


@app.cell
def _(
    burst_density,
    fit_background,
    fixation_means,
    fixations,
    frame_area,
    frame_shape,
    gated_frames,
    np,
    saturated_pixels,
    stabilized_fixations,
    workers,
):
    BACKGROUND_SIGMA = 8        # pixels; width of the local means that build the vessel mask inside fit_background
    BACKGROUND_WAVELENGTH = 30  # pixels; the thin-plate background follows the tissue down to about this wavelength


    def measure_density(number, log_background, background):
        """Return the optical density of every stabilized frame of fixation `number` against a fitted background, each
        frame centred on 0 over the background pixels and NaN where it has no data, and the offsets that were subtracted."""
        density, offsets = burst_density(stabilized_fixations[number], log_background, background_pixels=background,
                                         workers=workers)
        for position, frame in enumerate(density):
            # the data area of the mean frame: without the rim where the resampling blended in the empty outside
            inside = np.zeros(frame_shape, dtype=bool)
            inside[frame_area(number, position)] = True
            frame[~inside] = np.nan
        return density, offsets


    def temporal_mean(stack):
        """Return a stack's mean over time, over the frames that have data at each pixel (NaN where none has)."""
        total = np.zeros(frame_shape, dtype=np.float32)
        count = np.zeros(frame_shape, dtype=np.uint16)
        for frame in stack:
            total += np.nan_to_num(frame)
            count += np.isfinite(frame)
        return np.where(count > 0, total / np.maximum(count, 1), np.nan).astype(np.float32)


    background_fits = []    # per fixation: the dict from fit_background (B, OD, bg, M, ...), in the fixation's own frame
    density_fixations = []  # per fixation: (frames, rows, cols) float32 optical density, NaN where a frame has no data
    density_offsets = []    # per fixation: what was subtracted from each frame to centre its background on 0
    density_means = []      # per fixation: (rows, cols) mean density over the frames that have data at each pixel
    for _number, _fixation in enumerate(fixations):
        _members = _fixation["frames"]
        # a pixel that saturates in any frame is not background data; these are looked up in the frames as recorded
        to_frames = np.float64([[[1, 0, dx], [0, 1, dy]] for dy, dx in _fixation["shifts"]])  # reference (x, y) -> frame
        saturated = saturated_pixels(gated_frames[_members[0]:_members[-1] + 1], to_frames)
        _fit = fit_background(fixation_means[_number], valid=~saturated, sigma=BACKGROUND_SIGMA,
                             wavelength=BACKGROUND_WAVELENGTH)
        _density, _offsets = measure_density(_number, _fit["B"], _fit["bg"])
        background_fits.append(_fit)
        density_fixations.append(_density)
        density_offsets.append(_offsets)
        density_means.append(temporal_mean(_density))
        print(f"Fixation {_number}: background fitted on {_fit['bg'].mean() * 100:.0f}% of the pixels "
              f"({saturated.sum()} saturated and {_fit['glare'].sum()} glare pixels left out) | "
              f"frame offsets {_offsets.min():+.4f} to {_offsets.max():+.4f}")
    return (
        BACKGROUND_WAVELENGTH,
        background_fits,
        density_fixations,
        density_means,
        density_offsets,
        measure_density,
        temporal_mean,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **No flicker left.** Each frame's whole-field level, before and after the background. It is the mean over every pixel with data, vessels included, not only the background pixels the offsets were taken on, of

    - $\ln(\text{frame} / \text{mean frame})$ for the stabilized frame against its fixation's mean (before), and
    - $\bar{D} - D_t$ for the frame's density against its fixation's mean density (after),

    both in log units, which are fractions of the brightness, and both relative to the fixation's own average. Before, whole frames swing by up to 1.5% from one frame to the next; after, they stay within about 0.1%.
    """)
    return


@app.cell
def _(
    INK_MUTED,
    SERIES,
    density_fixations,
    density_means,
    fixation_means,
    fixation_members,
    fixations,
    np,
    num_frames,
    plt,
    stabilized_fixations,
):
    # each frame's whole-field level, on every 4th pixel along each axis, before the background (the stabilized frame
    # against its fixation's mean frame) and after it (the frame's density against the fixation's mean density)
    _sample = (slice(None, None, 4), slice(None, None, 4))
    before, _after = np.zeros(num_frames), np.zeros(num_frames)
    for _number, _fixation in enumerate(fixations):
        _mean, _mean_density = fixation_means[_number][_sample], density_means[_number][_sample]
        for _position, _index in enumerate(_fixation["frames"]):
            _density = density_fixations[_number][_position][_sample]
            _has_data = np.isfinite(_density)
            _frame = stabilized_fixations[_number][_position][_sample][_has_data].astype(np.float64)
            before[_index] = np.mean(np.log(_frame / _mean[_has_data]))
            _after[_index] = np.mean(_mean_density[_has_data] - _density[_has_data])
        for _level in (before, _after):
            _level[_fixation["frames"]] -= _level[_fixation["frames"]].mean()  # relative to the fixation's own average
    print(f"Whole-field level from frame to frame (rms): {np.sqrt(np.mean(before ** 2)) * 100:.2f}% of the brightness "
          f"before the background, {np.sqrt(np.mean(_after ** 2)) * 100:.3f}% after")

    _figure, _axis = plt.subplots(figsize=(14, 3.2))
    for _members in fixation_members[1:]:
        _axis.axvline(_members[0] - 0.5, color="#c3c2b7", linestyle=":", linewidth=1)  # where a new fixation starts
    _axis.plot(before * 100, color=INK_MUTED, linewidth=1.5, label="stabilized frame / mean frame (before the background)")
    _axis.plot(_after * 100, color=SERIES[0], linewidth=1.5, label="mean density - frame density (after)")
    _axis.set_xlabel("frame")
    _axis.set_ylabel("whole-field level (% of brightness)")
    _axis.set_title("flicker: each frame's whole-field level, relative to its fixation's average")
    _low, _high = _axis.get_ylim()
    _axis.set_ylim(_low, _high + 0.45 * (_high - _low))  # room for the legend above the lines
    _axis.legend(loc="upper center", ncol=2)
    _figure.tight_layout()
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 11 · Find the quiet pixels

    §12 refits the background through the pixels that do not change over time. Blood moving through a vessel makes a pixel's brightness fluctuate from frame to frame by more than the camera noise does, while tissue without flow shows only the noise. Pixels that show only the noise are **quiet**.

    The fluctuation is measured on the **temporal burst**, each frame's density minus its fixation's mean density, $\bar{D} - D_t$. The background is the same in every frame, so it drops out. What is left is the frame's relative change in brightness, in log units, with the flicker already gone. For each frame:

    1. The frame's own smooth part is removed (`remove_smooth_part`): structure larger than about `SMOOTH_SIGMA` pixels, the slow shading that drifts as the eye moves. §13 follows that shading properly.
    2. The rest is blurred by `FLUCTUATION_BLUR` pixels to beat the pixel noise.
    3. **The slow movement is removed.** The pixel's running mean over `SLOW_WINDOW` frames (centred on the frame) is subtracted. Blood shows as changes that last a frame or a few; what remains after a quarter of a second is not flow. On this burst, judged by the total fluctuation, two thirds of the field "changed", in large patches between the vessels whose traces wander slowly by 1 to 2% over seconds: a third of that is locked to the eye's drift (parallax, or motion the per-frame translation cannot follow), the rest slow and patchy, tear film or focus. Neither is blood.
    4. What is left is squared, multiplied by the brightness and added up in the anchor's frame.

    Shot noise makes a relative change of about $1/\sqrt{\text{brightness}}$, so multiplying by the brightness makes the result level wherever only noise acts. That level is the **noise floor**, read off as the peak of the histogram. `fluctuation_ratio` is the fluctuation divided by the noise floor: about 1 on quiet tissue, and 2 to 4 in vessels on this burst.

    A pixel **changes** when its ratio is above `ACTIVE_LEVELS[1]`, or above `ACTIVE_LEVELS[0]` and connected to a pixel that is (hysteresis: faint stretches of something that changes count, isolated specks don't). A pixel is **quiet** when it lies more than `ACTIVE_GROW` pixels from every pixel that changes, so that the soft edges of vessels are not taken for background. Where fewer than `MIN_FRAMES` frames have data a pixel is not judged; it is neither.

    With the slow movement removed, this burst's fixation 0 goes from 67% changing and 17% quiet (`SLOW_WINDOW = 0`, the total fluctuation) to 48% changing and 33% quiet with a 9-frame window, or 40% and 40% with a 5-frame window. Vessels without countable cells (deep and blurred, or packed) show no fast change either; §12 keeps them out of the background with a guard.

    | Output | Content |
    |---|---|
    | `fluctuation_ratio` | `(rows, columns)`: the fluctuation over the noise floor in the anchor's frame, `NaN` where not judged |
    | `changing_pixels`, `quiet_pixels` | per fixation, boolean `(rows, columns)` in the fixation's own reference frame |
    | `remove_smooth_part()`, `blur_valid()` | two helpers that ignore the pixels without data; §14 uses `blur_valid` again |
    | `SLOW_WINDOW` | the window of the slow movement; §13 uses it again for the preview |
    """)
    return


@app.cell
def _(
    anchor,
    anchor_to_reference,
    apply_hysteresis_threshold,
    cv2,
    density_fixations,
    density_means,
    fixation_means,
    fixations,
    frame_height,
    frame_shape,
    frame_width,
    np,
    plt,
):
    FLUCTUATION_BLUR = 2.0        # pixels; each frame's change is blurred by this to beat the pixel noise
    ACTIVE_LEVELS = (1.25, 1.5)   # x the noise floor; a pixel changes above the second, or above the first next to one that does
    ACTIVE_GROW = 5               # pixels; a quiet pixel is farther than this from every pixel that changes
    MIN_FRAMES = 40               # a pixel is judged only where at least this many frames have data
    SLOW_WINDOW = 9               # frames; a pixel's running mean over this many frames is its slow movement, and is removed (0: keep it)

    SMOOTH_SIGMA = 32             # pixels; structure larger than about this counts as a frame's smooth part
    SMOOTH_SCALE = 8              # the smooth part is computed on frames reduced by this factor


    def remove_smooth_part(frame):
        """Subtract a frame's own large-scale part, ignoring the pixels without data."""
        reduced = (frame_width // SMOOTH_SCALE, frame_height // SMOOTH_SCALE)
        has_data = np.isfinite(frame)
        values = cv2.resize(np.where(has_data, frame, 0), reduced, interpolation=cv2.INTER_AREA)
        weight = cv2.resize(has_data.astype(np.float32), reduced, interpolation=cv2.INTER_AREA)
        sigma = SMOOTH_SIGMA / SMOOTH_SCALE
        smooth = cv2.GaussianBlur(values, (0, 0), sigma) / np.maximum(cv2.GaussianBlur(weight, (0, 0), sigma), 1e-3)
        return frame - cv2.resize(smooth, (frame_width, frame_height), interpolation=cv2.INTER_CUBIC)


    def blur_valid(frame, sigma):
        """Gaussian blur that ignores the pixels without data, which stay NaN."""
        has_data = np.isfinite(frame)
        values = cv2.GaussianBlur(np.where(has_data, frame, 0), (0, 0), sigma)
        weight = cv2.GaussianBlur(has_data.astype(np.float32), (0, 0), sigma)
        return np.where(has_data, values / np.maximum(weight, 1e-3), np.nan)


    def fast_changes(density, mean_density):
        """Yield each frame's change from the mean with its smooth part, the pixel noise and the slow movement taken out.

        The slow movement is the pixel's running mean over SLOW_WINDOW frames centred on the frame; the first and last
        SLOW_WINDOW // 2 frames of a fixation have no centred window and are skipped."""
        window = []  # the processed changes of the last SLOW_WINDOW frames
        total = np.zeros(frame_shape, dtype=np.float32)
        count = np.zeros(frame_shape, dtype=np.float32)
        for frame in density:
            change = mean_density - frame  # the temporal burst: the frame's relative change from the mean, in log units
            change = blur_valid(remove_smooth_part(change), FLUCTUATION_BLUR)
            if SLOW_WINDOW < 2:
                yield change
                continue
            window.append(change)
            total += np.nan_to_num(change)
            count += np.isfinite(change)
            if len(window) > SLOW_WINDOW:
                gone = window.pop(0)
                total -= np.nan_to_num(gone)
                count -= np.isfinite(gone)
            if len(window) == SLOW_WINDOW:
                slow = np.where(count > 0, total / np.maximum(count, 1), np.nan)
                yield window[SLOW_WINDOW // 2] - slow


    # the fluctuation at each spot of tissue, added up over the frames of all fixations in the anchor's frame
    squares = np.zeros(frame_shape, dtype=np.float32)
    frames_counted = np.zeros(frame_shape, dtype=np.float32)
    for _number, (_fixation, _mean, _density, _mean_density) in enumerate(zip(fixations, fixation_means, density_fixations,
                                                                          density_means)):
        _to_reference = anchor_to_reference(_fixation)
        for _change in fast_changes(_density, _mean_density):
            _has_data = np.isfinite(_change)
            energy = np.where(_has_data, _change**2 * _mean, 0)  # times the brightness, which levels the shot noise
            _has_data = _has_data.astype(np.float32)
            if _number != anchor:
                energy, _has_data = (
                    cv2.warpPerspective(image, _to_reference, (frame_width, frame_height),
                                        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
                    for image in (energy, _has_data)
                )
            squares += energy
            frames_counted += _has_data

    _judged = frames_counted >= MIN_FRAMES
    activity = np.sqrt(squares / np.maximum(frames_counted, 1))
    if _judged.any():
        # the noise floor is where the quiet pixels sit: the peak of the histogram
        _histogram, _edges = np.histogram(activity[_judged], bins=400, range=(0, np.percentile(activity[_judged], 99)))
        noise_floor = _edges[np.argmax(_histogram):][:2].mean()
    else:
        # every fixation is too short: no pixel is judged, so none is quiet or changing and §12 keeps §10's background
        noise_floor = np.nan
        print(f"No pixel is judged: a pixel needs MIN_FRAMES = {MIN_FRAMES} frames, and these fixations give at most "
              f"{frames_counted.max():.0f}. Nothing counts as quiet or changing, so §12 keeps §10's background.")
    fluctuation_ratio = np.where(_judged, activity / noise_floor, np.nan).astype(np.float32)

    changing = apply_hysteresis_threshold(np.nan_to_num(fluctuation_ratio), *ACTIVE_LEVELS)
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ACTIVE_GROW + 1,) * 2)
    quiet = _judged & ~cv2.dilate(changing.astype(np.uint8), disc).astype(bool)

    changing_pixels = []  # per fixation: True where the tissue changes over time, in the fixation's own frame
    quiet_pixels = []     # per fixation: True where it is quiet, clear of everything that changes
    for _number, _fixation in enumerate(fixations):
        masks = [changing, quiet]
        if _number != anchor:
            masks = [
                cv2.warpPerspective(mask.astype(np.uint8), anchor_to_reference(_fixation), (frame_width, frame_height),
                                    flags=cv2.INTER_NEAREST).astype(bool)
                for mask in masks
            ]
        changing_pixels.append(masks[0])
        quiet_pixels.append(masks[1])

    _judged_share = max(_judged.sum(), 1)  # no pixel judged: report 0% of them changing and quiet
    print(f"Fluctuation measured on up to {frames_counted.max():.0f} frames per pixel"
          f"{f', slow movement over {SLOW_WINDOW} frames removed' if SLOW_WINDOW >= 2 else ''}, {_judged.mean() * 100:.1f}% of the "
          f"pixels judged | of those, {changing[_judged].sum() / _judged_share * 100:.1f}% change and "
          f"{quiet[_judged].sum() / _judged_share * 100:.1f}% are quiet")

    # show the fluctuation and the quiet pixels, in the anchor's frame
    _figure, _axes = plt.subplots(1, 2, figsize=(16, 5.3))
    _axes[0].imshow(np.nan_to_num(fluctuation_ratio), cmap="gray", vmin=0.8, vmax=2.5)
    _axes[0].set_title("fluctuation over time / noise floor (black: 0.8 or less, white: 2.5 or more)")
    _axes[1].imshow(quiet, cmap="gray", vmin=0, vmax=1)
    _axes[1].set_title("quiet pixels (white)")
    for _axis in _axes:
        _axis.axis("off")
    _figure.tight_layout()
    plt.show()
    return SLOW_WINDOW, blur_valid, changing_pixels, fluctuation_ratio, quiet_pixels


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 12 · Refit the background on the quiet pixels

    The background of §10 was fitted from the mean frame alone, judging a pixel by how much it stands out from its surroundings. Now the temporal data decide what is background. It is fitted once more as a thin plate (`thin_plate_background`, `BACKGROUND_WAVELENGTH`), but this time a pixel is background when it is quiet (§11). So that there is background close to the vessels as well, a pixel that §10 took as background stays background unless it changes. Where a pixel was not judged, §10's choice stays.

    **The guard.** A quiet pixel is not background when it stands out spatially as a vessel: `blur(OD, 1)` above `VESSEL_GUARD` times the local noise, `fit_background`'s own criterion. Vessels without countable cells show no fast change: the packed cores of the big vessels, and the deep, blurred vessels below the focal plane. On this burst the guard removes about a fifth of the quiet pixels; without it the background would be fitted through those vessels and take them out of the density.

    Every frame is then measured again against the refitted $B$, and `density_means` is made again. Each fixation's first measurement is freed before the second is made, so the two never sit in memory together: §10's lists are refitted in place. The cell gives them back under names of their own, `final_…`, and every later section reads those, so marimo knows that what follows depends on this cell. The cell can be run again: it always refits from §10's fit.

    | Output | Content |
    |---|---|
    | `final_background_fits` | `background_fits`, updated: `B`, `OD`, `bg` and `M` are now the quiet refit's. Its `history` ends with a `"quiet refit"` entry, and the entry before that is §10's fit. |
    | `final_density_fixations`, `final_density_offsets`, `final_density_means` | `density_fixations`, `density_offsets` and `density_means`, measured again against the refitted background: **the final density** |
    """)
    return


@app.cell
def _(
    BACKGROUND_WAVELENGTH,
    background_fits,
    blur,
    changing_pixels,
    density_fixations,
    density_means,
    density_offsets,
    distance_transform_edt,
    fixations,
    measure_density,
    quiet_pixels,
    robust_sd,
    temporal_mean,
    thin_plate_background,
):
    VESSEL_GUARD = 3  # x the local noise; a quiet pixel whose density stands out by this much is a vessel, not background

    for _number in range(len(fixations)):
        _fit = background_fits[_number]
        _fit["history"] = [entry for entry in _fit["history"] if entry["name"] != "quiet refit"]  # when run again
        spatial = _fit["history"][-1]  # §10's fit, made from the mean frame alone
        # quiet refit: one more refit like those inside fit_background, with the temporal data deciding what is
        # background. The quiet pixels are background, and so are the pixels fit_background chose unless they change
        # (which is also what stays where a pixel was not judged).
        usable = _fit["ok"]
        # the guard: a quiet pixel that stands out as a vessel holds blood that shows no fast change (packed, deep or blurred)
        _vessel = blur(spatial["OD"], 1) > VESSEL_GUARD * _fit["noise"]
        guarded = (quiet_pixels[_number] & _vessel).sum() / max(quiet_pixels[_number].sum(), 1)
        _background = usable & ((quiet_pixels[_number] & ~_vessel) | (spatial["bg"] & ~changing_pixels[_number]))
        log_background = thin_plate_background(_fit["L"], _background, BACKGROUND_WAVELENGTH)
        _mean_density = log_background - _fit["L"]
        if not usable.all():
            # as in fit_background: a pixel that is not data takes the density of the nearest one that is
            nearest = distance_transform_edt(~usable, return_distances=False, return_indices=True)
            _mean_density = _mean_density[tuple(nearest)]
        from_quiet = (_background & quiet_pixels[_number]).sum() / _background.sum()
        _fit.update({"B": log_background, "OD": _mean_density, "bg": _background, "M": ~_background})
        _fit["history"].append({"name": "quiet refit", "M": _fit["M"], "bg": _background, "B": log_background,
                               "OD": _mean_density})

        density_fixations[_number] = None  # free the first measurement before the second is made
        density_fixations[_number], density_offsets[_number] = measure_density(_number, _fit["B"], _fit["bg"])
        density_means[_number] = temporal_mean(density_fixations[_number])
        _offsets = density_offsets[_number]
        print(f"Fixation {_number}: background refitted on {_background.mean() * 100:.0f}% of the pixels, "
              f"{from_quiet * 100:.0f}% of them quiet pixels (the guard kept {guarded * 100:.0f}% of the quiet pixels out); "
              f"density of the mean on them "
              f"{robust_sd(_fit['OD'][_fit['bg']]):.4f} (robust sd) | frame offsets {_offsets.min():+.4f} to {_offsets.max():+.4f}")
    final_background_fits, final_density_fixations = background_fits, density_fixations
    final_density_offsets, final_density_means = density_offsets, density_means
    return (
        final_background_fits,
        final_density_fixations,
        final_density_means,
        final_density_offsets,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A check of each fit. From left to right: the fixation's mean frame, the fitted background on the same gray scale, the density of the mean frame, and the pixels kept out of the fit (white). The background should be smooth and free of vessels, and the density flat between the vessels. The pixels kept out are everything that changes, with a margin. They are not a vessel segmentation.
    """)
    return


@app.cell
def _(final_background_fits, fixation_means, fixations, np, plt):
    DENSITY_RANGE = (-0.1, 0.5)  # optical density shown from black to white, here and in the preview below

    # show each fit: the fixation's mean, the fitted background, the density of the mean and the pixels kept out of the fit
    _figure, _axes = plt.subplots(len(fixations), 4, figsize=(16, 2.9 * len(fixations)), squeeze=False)
    for _number, (_fit, _mean, _row) in enumerate(zip(final_background_fits, fixation_means, _axes)):
        brightness = np.nanpercentile(_mean[::4, ::4], [0.5, 99.5])
        _panels = (
            (f"fixation {_number}: mean frame", _mean, brightness),
            ("fitted background, exp(B)", np.exp(_fit["B"]), brightness),
            ("density of the mean, B - ln(mean)", _fit["OD"], DENSITY_RANGE),
            ("kept out of the fit", ~_fit["bg"], (0, 1)),
        )
        for _axis, (_title, _image, (_low, _high)) in zip(_row, _panels):
            _axis.imshow(_image, cmap="gray", vmin=_low, vmax=_high)
            _axis.set_title(_title)
            _axis.axis("off")
    _figure.tight_layout()
    plt.show()
    return (DENSITY_RANGE,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The density burst, in the anchor's frame. The vessels are now bright on a flat, dark background. Black to white is `DENSITY_RANGE`; pixels without data show as 0, the background level. `preview_tile` prepares one frame at preview size, and §13 uses it again.
    """)
    return


@app.cell
def _(
    DENSITY_RANGE,
    PREVIEW_WIDTH,
    SHOW_PREVIEWS,
    anchor,
    anchor_to_reference,
    create_animation,
    cv2,
    final_density_fixations,
    fixations,
    fps,
    frame_height,
    frame_width,
    np,
    num_frames,
):
    preview_height = round(PREVIEW_WIDTH * frame_height / frame_width)


    def preview_tile(frame, number, low, high):
        """Return a frame of fixation `number` in the anchor's frame at preview size, 8-bit with low..high as black..white."""
        if number != anchor:
            frame = cv2.warpPerspective(
                frame, anchor_to_reference(fixations[number]), (frame_width, frame_height),
                flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderValue=np.nan,
            )
        frame = np.clip(np.nan_to_num(frame), low, high)  # pixels without data show as 0
        small = cv2.resize(frame, (PREVIEW_WIDTH, preview_height), interpolation=cv2.INTER_AREA)
        return np.uint8((small - low) * (255 / (high - low)) + 0.5)


    if SHOW_PREVIEWS:
        _preview_frames = np.empty((num_frames, preview_height, PREVIEW_WIDTH), dtype=np.uint8)
        for _number, (_fixation, _density) in enumerate(zip(fixations, final_density_fixations)):
            for _index, _frame in zip(_fixation["frames"], _density):
                _preview_frames[_index] = preview_tile(_frame, _number, *DENSITY_RANGE)
        create_animation(_preview_frames, "density_burst", fps=fps)
        del _preview_frames
    return preview_height, preview_tile


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 13 · Follow the shading from frame to frame

    The **temporal burst** is each frame's density minus its fixation's mean density, `final_density_means` (§12). A fixation's background $B$ is the same in every frame, so it drops out of this difference. That also means it no longer matters which pixels the background was fitted on: fitted on the quiet pixels (§12) or without any temporal data (§10), the two backgrounds differ by one constant per frame. The cell prints how large that constant is.

    What is left in the temporal burst are large soft shadows that drift across the picture. They are not vessels. The illumination is fixed to the camera, and within a fixation the eye still moves by tens of pixels, so the lighting pattern slides over the tissue from frame to frame. One background per fixation cannot follow it.

    **The slow movement.** Finer than the shading, patches of the field drift by 1 to 2% over a second or two (§11). `slow_movement` is each pixel's running mean of the temporal burst over `SLOW_WINDOW` frames, and `fast_frame` takes it out, keeping only what changes within a few frames: the blood. It is a guard for looking, as §11's is for judging; `final_density_fixations` itself is unchanged.

    **A background for every frame removes the shadows.** Each frame's density is brought to 0 on the background pixels around each pixel, not only over the frame as a whole. The local mean of the frame's density over the background pixels, `SHADING_SIGMA` pixels wide, is the frame's **shading**. Under a vessel it is bridged from the background on either side, so what happens inside the vessel is left alone. No temporal data is used here: the background and its pixels are those `fit_background` found from the mean frame alone, before the quiet refit, and each frame's shading is measured in that frame by itself.

    | Output | Content |
    |---|---|
    | `density_noise`, `density_limit` | the noise of the temporal burst, and the ± range (`DISPLAY_SIGMAS` times the noise) that the previews show |
    | `frame_shadings` | per fixation, `(frames, rows / SHADING_SCALE, columns / SHADING_SCALE)`: what each frame's shading adds to the fixation's average shading, on a coarse grid. `enlarge` brings one to full size. |
    | `frame_centres` | per fixation, `(frames,)`: the constant that goes with each frame's shading |
    | `temporal_frame(n, i)` | frame `i` of fixation `n`: its density with the moving shading taken out. Positive in vessels, about 0 on background. `final_density_fixations` itself is unchanged. |
    | `slow_movement(n, i)`, `fast_frame(n, i)` | the running mean of the temporal burst (`temporal_frame` minus `final_density_means`) over `SLOW_WINDOW` frames around frame `i`, §11's slow movement per pixel; and `temporal_frame` with it taken out: what moves from one frame to the next |
    """)
    return


@app.cell
def _(
    SLOW_WINDOW,
    ThreadPoolExecutor,
    anchor,
    changing_pixels,
    cv2,
    final_background_fits,
    final_density_fixations,
    final_density_means,
    fixations,
    frame_height,
    frame_width,
    masked_mean,
    np,
    quiet_pixels,
    workers,
):
    DISPLAY_SIGMAS = 4.0  # the previews show this many noise standard deviations either side of 0

    density_noise = 1.4826 * np.nanmedian(
        np.abs(final_density_fixations[anchor][::8, ::8, ::8] - final_density_means[anchor][::8, ::8])
    )
    density_limit = DISPLAY_SIGMAS * density_noise
    print(f"The temporal burst has a noise of {density_noise:.4f} optical density; "
          f"the previews show -{density_limit:.3f} to +{density_limit:.3f}")

    SHADING_SIGMA = 32  # pixels; shading wider than about this is followed from frame to frame
    SHADING_SCALE = 8   # the shading is smooth, so it is worked out and kept on a grid this many times coarser


    def frame_shading(density, background):
        """Return one density frame's local mean over its background pixels, on the coarse grid: that frame's shading."""
        weight = (background & np.isfinite(density)).astype(np.float32)
        size = (frame_width // SHADING_SCALE, frame_height // SHADING_SCALE)
        values = cv2.resize(np.nan_to_num(density) * weight, size, interpolation=cv2.INTER_AREA)
        weight = cv2.resize(weight, size, interpolation=cv2.INTER_AREA)  # share of background pixels in each block
        return masked_mean(values / np.maximum(weight, 1e-6), weight, SHADING_SIGMA / SHADING_SCALE)


    def enlarge(shading):
        """Bring a shading from the coarse grid to full size."""
        return cv2.resize(shading, (frame_width, frame_height), interpolation=cv2.INTER_CUBIC)


    def spatial_frame(number, position):
        """Return what centres one frame on the background fitted without temporal data, and the frame's shading."""
        fit = final_background_fits[number]
        spatial = fit["history"][-2]  # the last fit made from the mean frame alone, before the quiet refit
        density = final_density_fixations[number][position] + (spatial["B"] - fit["B"])
        centre = np.median(density[spatial["bg"] & np.isfinite(density)])  # centred on 0 over its background, as in §12
        return centre, frame_shading(density - centre, spatial["bg"])


    def temporal_frame(number, position):
        """Return one frame of a fixation with the shading that moves from frame to frame taken out: its density,
        positive in vessels, about 0 on background, NaN where the frame has no data."""
        shading = enlarge(frame_shadings[number][position]) + np.float32(frame_centres[number][position])
        return final_density_fixations[number][position] - shading


    def slow_movement(number, position):
        """Return each pixel's slow movement at frame `position`: the running mean of the temporal burst (`temporal_frame`
        minus the fixation's mean density) over SLOW_WINDOW frames centred on the frame, fewer at the ends of the
        fixation. About 0 wherever a pixel only flickers; the slow wander of the patches between the vessels."""
        count = len(fixations[number]["frames"])
        first = max(0, min(position - SLOW_WINDOW // 2, count - SLOW_WINDOW))
        window = np.stack([temporal_frame(number, p) for p in range(first, min(first + SLOW_WINDOW, count))])
        with np.errstate(invalid="ignore"):
            return np.nanmean(window, axis=0) - final_density_means[number]


    def fast_frame(number, position):
        """Return `temporal_frame` with its slow movement taken out: the frame's density, with only the changes that come
        and go within a few frames left in it."""
        frame = temporal_frame(number, position)
        return frame - slow_movement(number, position) if SLOW_WINDOW >= 2 else frame


    frame_shadings = []  # per fixation: (frames, rows / 8, cols / 8), each frame's shading minus the fixation's average
    frame_centres = []   # per fixation: (frames,), the constant that goes with each frame's shading
    largest_step = 0.0
    for _number, _fixation in enumerate(fixations):
        with ThreadPoolExecutor(max_workers=workers) as _pool:
            results = list(_pool.map(lambda position: spatial_frame(_number, position), range(len(_fixation["frames"]))))
        centres = np.array([centre for centre, _ in results])
        shadings = np.array([shading for _, shading in results])
        shadings -= shadings.mean(axis=0)
        frame_shadings.append(shadings)
        centres -= centres.mean()  # over all frames; at the rim, where some frames have no data, off by under a gray level
        frame_centres.append(centres)
        largest_step = max(largest_step, np.abs(centres).max())

    _moving = np.sqrt(np.mean(np.concatenate([shadings.ravel() for shadings in frame_shadings]) ** 2))
    print(f"Without the temporal data, a frame differs from §12's by one constant: at most {largest_step:.4f} "
          f"of density, against a gray scale of -{density_limit:.3f} to +{density_limit:.3f}")
    print(f"Shading that moves from frame to frame: {_moving:.4f} of density (rms), about {_moving * 100:.1f}% of the "
          f"brightness")

    # how much the slow movement takes out of the temporal burst, on the anchor's quiet and changing pixels
    _sample = range(SLOW_WINDOW // 2, len(fixations[anchor]["frames"]) - SLOW_WINDOW // 2, 8)
    slow_quiet, slow_changing, all_quiet, all_changing = [], [], [], []
    for _position in _sample:
        burst = temporal_frame(anchor, _position) - final_density_means[anchor]  # the temporal burst, as the preview shows it
        slow = slow_movement(anchor, _position)
        for mask, slow_part, whole in ((quiet_pixels[anchor], slow_quiet, all_quiet),
                                       (changing_pixels[anchor], slow_changing, all_changing)):
            _values = mask & np.isfinite(burst) & np.isfinite(slow)
            slow_part.append(np.mean((slow[_values] - slow[_values].mean()) ** 2))
            whole.append(np.mean((burst[_values] - burst[_values].mean()) ** 2))
    print(f"Slow movement over {SLOW_WINDOW} frames: on the quiet pixels it holds {np.mean(slow_quiet) / np.mean(all_quiet) * 100:.0f}% "
          f"of the temporal burst's variance, on the changing pixels {np.mean(slow_changing) / np.mean(all_changing) * 100:.0f}% "
          f"(sampled every 8th frame of fixation {anchor})")
    return density_limit, enlarge, fast_frame, frame_shadings, temporal_frame


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The temporal burst, negated so that dark means less light, on one gray scale of ± `density_limit`. **Left:** the background refitted to every frame (`temporal_frame`), as before. **Right:** the same with the slow movement taken out (`fast_frame`): each pixel's running mean over `SLOW_WINDOW` frames is gone, so only what moves within a few frames is left. The drifting patches between the vessels should be on the left and gone on the right, and the blood the same on both.
    """)
    return


@app.cell
def _(
    PREVIEW_WIDTH,
    SHOW_PREVIEWS,
    create_animation,
    density_limit,
    fast_frame,
    final_density_means,
    fixations,
    fps,
    np,
    num_frames,
    preview_height,
    preview_tile,
    temporal_frame,
):
    if SHOW_PREVIEWS:
        comparison_frames = np.empty((num_frames, preview_height, 2 * PREVIEW_WIDTH), dtype=np.uint8)
        for _number, _fixation in enumerate(fixations):
            for _position, _index in enumerate(_fixation["frames"]):
                # the frame minus the mean over time, negated so dark means less light
                followed = final_density_means[_number] - temporal_frame(_number, _position)
                fast = final_density_means[_number] - fast_frame(_number, _position)
                comparison_frames[_index, :, :PREVIEW_WIDTH] = preview_tile(followed, _number, -density_limit, density_limit)
                comparison_frames[_index, :, PREVIEW_WIDTH:] = preview_tile(fast, _number, -density_limit, density_limit)
        create_animation(comparison_frames, "per_frame_background_and_slow_movement_removed", fps=fps, width=2 * PREVIEW_WIDTH)
        del comparison_frames
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 14 · The smear of the temporal burst

    Three pictures per fixation, in the fixation's own reference frame:

    - **Left: the mean density.** This is what was subtracted: the static picture, in which the vessels are bright.
    - **Middle: the average of the temporal burst over time.** It is 0, because each pixel's own mean over time is exactly what was subtracted. The cell prints how far from 0 it gets; the shading leaves a trace at the rim, where some frames have no data.
    - **Right: the smear.** How far the temporal burst swings around 0 at each pixel: its standard deviation over time. Each frame is first blurred by `SMEAR_BLUR` pixels to beat the pixel noise, and the result is multiplied by the square root of the brightness, which evens out the shot noise. Vessels with flow stand out; tissue without flow stays at the noise level.

    | Output | Content |
    |---|---|
    | `burst_smears` | per fixation, `(rows, columns)`: the smear, `NaN` where fewer than `SMEAR_MIN_FRAMES` of the fixation's frames have data |
    """)
    return


@app.cell
def _(
    DENSITY_RANGE,
    anchor,
    blur_valid,
    density_limit,
    enlarge,
    final_density_fixations,
    final_density_means,
    fixation_means,
    fixations,
    frame_shadings,
    frame_shape,
    np,
    plt,
):
    SMEAR_BLUR = 2.0         # pixels; each frame is blurred by this before its fluctuation is added up
    SMEAR_MIN_FRAMES = 0.25  # a pixel needs data in this fraction of its fixation's frames to appear in the smear

    gray = plt.get_cmap("gray").copy()
    gray.set_bad("black")  # pixels without a value are drawn black

    burst_smears = []  # per fixation: the temporal burst's standard deviation over time, shot noise evened out
    burst_averages = []
    for _number, (_density, _mean_density, _changes) in enumerate(zip(final_density_fixations, final_density_means, frame_shadings)):
        summed, soft_sum, soft_squares = (np.zeros(frame_shape, dtype=np.float64) for _ in range(3))
        _seen = np.zeros(frame_shape, dtype=np.uint16)
        for _frame, _change in zip(_density, _changes):
            temporal = _mean_density - _frame + enlarge(_change)  # negated as in the videos: dark means less light
            soft = np.nan_to_num(blur_valid(temporal, SMEAR_BLUR))
            summed += np.nan_to_num(temporal)
            soft_sum += soft
            soft_squares += soft**2
            _seen += np.isfinite(temporal)
        frames_seen = np.maximum(_seen, 1)
        burst_averages.append(np.where(_seen > 0, summed / frames_seen, np.nan))
        # the spread around each pixel's own mean, times the square root of the brightness to even out the shot noise
        spread = np.sqrt(np.maximum(soft_squares / frames_seen - (soft_sum / frames_seen) ** 2, 0))
        enough = _seen >= SMEAR_MIN_FRAMES * len(_density)
        burst_smears.append(
            np.where(enough, spread * np.sqrt(np.nan_to_num(fixation_means[_number])), np.nan).astype(np.float32)
        )
        print(f"Fixation {_number}: {len(_density)} frames | the temporal burst averages to 0 within "
              f"{np.nanmax(np.abs(burst_averages[_number])):.0e} of density")

    smear_range = np.nanpercentile(burst_smears[anchor], [1, 99.7])  # one gray scale for the smears of all fixations
    _figure, _axes = plt.subplots(len(fixations), 3, figsize=(16, 3.8 * len(fixations)), squeeze=False)
    for _number, _row in enumerate(_axes):
        _shown = (
            (f"fixation {_number}: mean density, which was subtracted", final_density_means[_number], DENSITY_RANGE),
            ("average of the temporal burst over time: 0", burst_averages[_number], (-density_limit, density_limit)),
            ("smear of the temporal burst: its fluctuation over time", burst_smears[_number], smear_range),
        )
        for _axis, (_title, _image, (_low, _high)) in zip(_row, _shown):
            _axis.imshow(_image, cmap=gray, vmin=_low, vmax=_high)
            _axis.set_title(_title, fontsize=10)
            _axis.axis("off")
    _figure.tight_layout()
    plt.show()
    del burst_averages
    return burst_smears, gray


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 15 · Clean the smear's background

    The smear has a background of its own. On tissue without flow it sits at the noise floor, not at 0, and that level is not perfectly even. It is taken out with the same fit that cleans the average frame, `fit_background`.

    That fit expects dark vessels on a bright background, in log space, so it is given $\exp(-\text{smear} / \text{noise floor})$, whose log is minus the smear in multiples of the noise floor. The density it returns is then

    $$
    \text{cleaned smear} \;=\; \frac{\text{smear} - \text{fitted background of the smear}}{\text{noise floor}}:
    $$

    0 where nothing flows and, on a vessel, the fluctuation above the background in multiples of the noise floor. The smear's background is a local mean, `SMEAR_SIGMA` pixels wide, in every refit: `fit_background` is called with `wavelength=None`, so it fits no thin plate here, unlike §10 with its `BACKGROUND_WAVELENGTH` of 30 pixels. The noise floor is nearly flat, and a fit that follows the picture that closely creeps up the widest vessels and hollows them out.

    The cleaned smear is compared with the **background-cleaned average frame**, `final_background_fits[n]["OD"]`. The average frame shows how much light a place takes away on average; the smear shows how much that changes from frame to frame. A pixel *stands out* in either picture when it is more than `STANDS_OUT` times that picture's background noise above 0.

    Two figures: **the cleaning** per fixation (the smear, its fitted background, what is left, and the pixels kept out of the fit), and **the comparison** per fixation. In the comparison's last panel the average frame is magenta and the smear green: white is a place both mark, magenta one that takes light away without changing, green one that only changes.

    | Output | Content |
    |---|---|
    | `smear_fits` | per fixation, the dictionary from `fit_background`, fitted on the smear |
    | `cleaned_smears` | per fixation, `(rows, columns)`: the smear with its background removed, in multiples of its noise floor (`NaN` where the smear has no value) |
    """)
    return


@app.cell
def _(
    DENSITY_RANGE,
    anchor,
    burst_smears,
    final_background_fits,
    fit_background,
    fixations,
    gray,
    np,
    plt,
    robust_sd,
):
    SMEAR_SIGMA = 64  # pixels; width of the local mean that is the smear's background. The noise floor is nearly flat,
                      # and a narrower one (8, as for the average frame) creeps up the widest vessels and hollows them out
    STANDS_OUT = 5    # a pixel stands out when it is this many times its picture's background noise above 0

    smear_fits = []      # per fixation: the dict from fit_background, fitted on the smear
    cleaned_smears = []  # per fixation: the smear minus its fitted background, in multiples of the smear's noise floor
    compared = []        # per fixation: what the figures below show
    for _number, smear in enumerate(burst_smears):
        # the noise floor is where the pixels without flow sit: the peak of the smear's histogram
        _values = smear[np.isfinite(smear)]
        _histogram, _edges = np.histogram(_values, bins=400, range=(0, np.percentile(_values, 99)))
        _floor = _edges[np.argmax(_histogram):][:2].mean()
        # exp(-smear / floor) is bright where the smear is low and dark on the vessels; its log is -smear / floor
        _fit = fit_background(np.exp(-smear / _floor), sigma=SMEAR_SIGMA, wavelength=None)
        _seen = np.isfinite(smear)
        _cleaned = np.where(_seen, _fit["OD"], np.nan)
        smear_fits.append(_fit)
        cleaned_smears.append(_cleaned)

        _average_fit = final_background_fits[_number]
        _average = np.where(_seen, _average_fit["OD"], np.nan)  # the background-cleaned average frame, where the smear has data
        average_noise = robust_sd(_average[_average_fit["bg"] & _seen])
        smear_noise = robust_sd(_cleaned[_fit["bg"] & _seen])
        dark = _seen & (_average > STANDS_OUT * average_noise)   # takes light away on average
        _moving = _seen & (_cleaned > STANDS_OUT * smear_noise)   # changes from frame to frame
        compared.append((smear / _floor, -_fit["B"], _cleaned, ~_fit["bg"], _average))
        print(f"Fixation {_number}: background of the smear fitted on {_fit['bg'].mean() * 100:.0f}% of the pixels; the cleaned "
              f"smear has a background noise of {smear_noise:.2f} noise floors | correlation with the background-cleaned "
              f"average frame {np.corrcoef(_average[_seen], _cleaned[_seen])[0, 1]:.2f}")
        print(f"   stands out ({STANDS_OUT} x its own background noise): in the average frame on {dark.sum() / _seen.sum() * 100:.0f}% "
              f"of the field, in the smear on {_moving.sum() / _seen.sum() * 100:.0f}%, in both on "
              f"{(dark & _moving).sum() / _seen.sum() * 100:.0f}% | where both do, the average frame is "
              f"{np.median(_average[dark & _moving]) / average_noise:.0f} x and the smear "
              f"{np.median(_cleaned[dark & _moving]) / smear_noise:.0f} x its noise (median)")

    # show the cleaning of each smear: the smear, its fitted background, what is left, and the pixels kept out of the fit
    smear_top = np.nanpercentile(compared[anchor][0], 99.7)
    _figure, _axes = plt.subplots(len(fixations), 4, figsize=(16, 2.9 * len(fixations)), squeeze=False)
    for _number, (_row, (smear, _background, _cleaned, kept_out, _average)) in enumerate(zip(_axes, compared)):
        _shown = (
            (f"fixation {_number}: smear, in noise floors", smear, (0, smear_top)),
            ("fitted background of the smear", _background, (0, smear_top)),
            ("smear with its background removed", _cleaned, (-1, smear_top - 1)),
            ("kept out of the fit", kept_out, (0, 1)),
        )
        for _axis, (_title, _image, (_low, _high)) in zip(_row, _shown):
            _axis.imshow(_image, cmap=gray, vmin=_low, vmax=_high)
            _axis.set_title(_title, fontsize=10)
            _axis.axis("off")
    _figure.tight_layout()
    plt.show()

    # show the comparison: the background-cleaned average frame, the cleaned smear, and both in one picture.
    # In the last one the average frame is magenta and the smear green, each up to its 99.5th percentile, so a place
    # that both mark comes out white, one that takes light away without changing magenta, one that only changes green.
    _figure, _axes = plt.subplots(len(fixations), 3, figsize=(16, 3.8 * len(fixations)), squeeze=False)
    for _number, (_row, (smear, _background, _cleaned, kept_out, _average)) in enumerate(zip(_axes, compared)):
        average_share = np.clip(np.nan_to_num(_average) / np.nanpercentile(_average, 99.5), 0, 1)
        smear_share = np.clip(np.nan_to_num(_cleaned) / np.nanpercentile(_cleaned, 99.5), 0, 1)
        _shown = (
            (f"fixation {_number}: background-cleaned average frame", _average, DENSITY_RANGE),
            ("smear with its background removed", _cleaned, (-1, smear_top - 1)),
            ("magenta: average frame, green: smear, white: both", np.dstack([average_share, smear_share, average_share]), (0, 1)),
        )
        for _axis, (_title, _image, (_low, _high)) in zip(_row, _shown):
            _axis.imshow(_image, cmap=gray, vmin=_low, vmax=_high)
            _axis.set_title(_title, fontsize=10)
            _axis.axis("off")
    _figure.tight_layout()
    plt.show()
    del compared
    return STANDS_OUT, cleaned_smears, smear_fits


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 16 · Combine the two vessel pictures

    The background-cleaned average frame and the cleaned smear, put together for each fixation. The two are in different units (optical density, noise floors), so each is first divided by its own background noise; a value then says how many times the noise a pixel stands above 0.

    - **The sum** adds the two. A vessel that either picture shows is in it, and one that both show is twice as strong.
    - **The average** is half the sum: the same picture on half the scale.

    All four panels share one gray scale, that of the two pictures on their own, so the average can be read against either of them directly. Each panel is also saved at full resolution in `vessel_pictures/`.

    | Output | Content |
    |---|---|
    | `combined_sums` | per fixation, `(rows, columns)`: the sum, in multiples of one picture's background noise (`NaN` where the smear has no value). The average is `combined_sums[n] / 2`. |
    """)
    return


@app.cell
def _(
    Image,
    STANDS_OUT,
    anchor,
    cleaned_smears,
    final_background_fits,
    fixations,
    gray,
    np,
    os,
    plt,
    robust_sd,
    smear_fits,
):
    combined_sums = []  # per fixation: average frame / its background noise + cleaned smear / its background noise
    shown_together = []
    for _number, _cleaned in enumerate(cleaned_smears):
        _seen = np.isfinite(_cleaned)
        _average_fit, smear_fit = final_background_fits[_number], smear_fits[_number]
        in_average = np.where(_seen, _average_fit["OD"], np.nan) / robust_sd(_average_fit["OD"][_average_fit["bg"] & _seen])
        in_smear = _cleaned / robust_sd(_cleaned[smear_fit["bg"] & _seen])
        combined_sums.append(in_average + in_smear)
        shown_together.append((in_average, in_smear, combined_sums[_number], combined_sums[_number] / 2))

        # where both pictures see background the sum is noise alone; that is the level the sum is judged against
        sum_noise = robust_sd(combined_sums[_number][_average_fit["bg"] & smear_fit["bg"] & _seen])
        _share = lambda marked: (marked & _seen).sum() / _seen.sum() * 100
        print(f"Fixation {_number}: stands out ({STANDS_OUT} x the background noise) in the sum on "
              f"{_share(combined_sums[_number] > STANDS_OUT * sum_noise):.0f}% of the field | in the average frame alone on "
              f"{_share(in_average > STANDS_OUT):.0f}%, in the smear alone on {_share(in_smear > STANDS_OUT):.0f}%, "
              f"in either on {_share((in_average > STANDS_OUT) | (in_smear > STANDS_OUT)):.0f}% | "
              f"background noise of the sum {sum_noise:.2f} (two independent pictures would give 1.41)")

    # one gray scale for every panel: up to the 99.5th percentile of the fainter of the two pictures in the anchor,
    # so that the fine vessels show; the widest vessels of the other picture then go white
    top = min(np.nanpercentile(picture, 99.5) for picture in shown_together[anchor][:2])
    _figure, _axes = plt.subplots(len(fixations), 4, figsize=(16, 2.9 * len(fixations)), squeeze=False)
    for _number, (_row, _pictures) in enumerate(zip(_axes, shown_together)):
        titles = (f"fixation {_number}: background-cleaned average frame", "smear with its background removed",
                  "sum of the two", "average of the two")
        for _axis, _title, _image in zip(_row, titles, _pictures):
            _axis.imshow(_image, cmap=gray, vmin=0, vmax=top)
            _axis.set_title(_title, fontsize=10)
            _axis.axis("off")
    _figure.suptitle(f"each picture in multiples of its own background noise; black to white is 0 to {top:.0f}", fontsize=10)
    _figure.tight_layout()
    plt.show()

    # the figure shows the panels much reduced; save each one at full resolution too, on the same gray scale,
    # and the average also inverted (dark vessels on a light background)
    os.makedirs("vessel_pictures", exist_ok=True)
    for _number, _pictures in enumerate(shown_together):
        for _name, _picture in zip(("average_frame", "smear", "sum", "average"), _pictures):
            shade = (np.clip(np.nan_to_num(_picture) / top, 0, 1) * 255).astype(np.uint8)
            Image.fromarray(shade).save(f"vessel_pictures/fixation_{_number}_{_name}.png")
            if _name == "average":
                Image.fromarray(255 - shade).save(f"vessel_pictures/fixation_{_number}_{_name}_inverted.png")
    print(f"Saved {5 * len(shown_together)} pictures at full resolution in the folder vessel_pictures")
    del shown_together
    return combined_sums, top


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The average of the two for fixation 1, inverted on the gray scale above, so the vessels come out dark on a light background, the way the frames themselves look.
    """)
    return


@app.cell
def _(combined_sums, fixations, np, plt, top):
    _number = min(1, len(fixations) - 1)  # fixation 1, or fixation 0 when the burst has only one
    inverted_average = 1 - np.clip(np.nan_to_num(combined_sums[_number] / 2) / top, 0, 1)  # 1 is background, 0 the top of the scale

    _figure, _axis = plt.subplots(figsize=(16, 10))
    _axis.imshow(inverted_average, cmap="gray", vmin=0, vmax=1)
    _axis.set_title(f"fixation {_number}: average of the two, inverted")
    _axis.axis("off")
    _figure.tight_layout()
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 17 · Save the result

    What vessel annotation needs from this notebook, and what it takes to redo the alignment, goes into one file, `preprocessed/<burst folder>.npz` in the working directory, so that an annotation notebook can start from it without running this one. The per-fixation pictures are stacked along a first axis of length *fixations*; each lies in its own fixation's reference frame, and `to_anchor[n]` maps the anchor's frame onto fixation `n`'s.

    | Key | Shape · type | Content |
    |---|---|---|
    | `burst`, `fps`, `anchor` | scalars | the burst's folder, its frame rate, the anchor fixation's number |
    | `gated_indices`, `frame_times` | `(kept,)` · `int`, `float` | each kept frame's number in the recording, and when it was recorded, in seconds (§2) |
    | `fixation_starts`, `fixation_lengths` | `(fixations,)` · `int` | each fixation's first frame and its number of frames; its frames are consecutive (§4) |
    | `references` | `(fixations,)` · `int` | each fixation's reference frame (§5) |
    | `shifts` | `(kept, 2)` | `(dy, dx)` of each kept frame from its fixation's reference frame (§5) |
    | `to_anchor` | `(fixations, 3, 3)` | the map from the anchor's `(x, y)` to each fixation's (§6) |
    | `densities` | `(fixations, rows, columns)` · `float32` | **the still picture**: the optical density of the mean frame, $B - \ln(\text{mean})$, vessels bright on 0 (§12) |
    | `usable_pixels`, `background_pixels` | same · `bool` | the pixels with data, and those the background was fitted on (§12) |
    | `quiet_pixels` | same · `bool` | what does not change over time (§11) |
    | `cleaned_smears` | same · `float32` | the fluctuation over time with its background removed (§14, §15) |
    | `combined_sums` | same · `float32` | the still picture and the cleaned smear together, in multiples of the background noise (§16) |

    Frame numbers in `fixation_starts` and `references` are positions in `gated_indices`, as everywhere in this notebook, and row `i` of `shifts` belongs to kept frame `i`: fixation `n`'s frames are `fixation_starts[n]` to `fixation_starts[n] + fixation_lengths[n] - 1`. Shifting a frame back by its shift puts it on its fixation's reference frame, as §5 and §8 do, and `to_anchor` then carries it to the anchor's frame: with these keys the alignment of every kept frame can be redone from the recording.

    `NaN` marks where the smear has no value, in `cleaned_smears` and `combined_sums`. `densities` has no `NaN`: a pixel without data is filled from the nearest usable one, so mask it with `usable_pixels`. `combined_sums` contains that filled density wherever the smear has a value, so its data area is `np.isfinite(combined_sums) & usable_pixels`. To read the result elsewhere:

    ```python
    with np.load("preprocessed/burst_2026-09-16_15-50-52.npz") as saved:
        anchor = int(saved["anchor"])
        still_picture = np.where(saved["usable_pixels"][anchor], saved["densities"][anchor], np.nan)
    ```
    """)
    return


@app.cell
def _(
    Path,
    anchor,
    anchor_to_reference,
    cleaned_smears,
    combined_sums,
    final_background_fits,
    fixations,
    fps,
    frame_times,
    gated_indices,
    np,
    quiet_pixels,
    target_folder,
):
    SAVE_DIR = Path("preprocessed")  # in the working directory

    def _stacked(pictures, dtype=np.float32):
        return np.stack([np.asarray(picture, dtype=dtype) for picture in pictures])

    _result = {
        "burst": str(target_folder),
        "fps": float(fps),
        "anchor": anchor,
        "gated_indices": gated_indices,
        "frame_times": frame_times,
        "fixation_starts": np.array([_fixation["frames"][0] for _fixation in fixations]),
        "fixation_lengths": np.array([len(_fixation["frames"]) for _fixation in fixations]),
        "references": np.array([_fixation["reference"] for _fixation in fixations]),
        "shifts": np.concatenate([_fixation["shifts"] for _fixation in fixations]),
        "to_anchor": np.stack([anchor_to_reference(_fixation) for _fixation in fixations]),
        "densities": _stacked(_fit["OD"] for _fit in final_background_fits),
        "usable_pixels": _stacked((_fit["ok"] for _fit in final_background_fits), bool),
        "background_pixels": _stacked((_fit["bg"] for _fit in final_background_fits), bool),
        "quiet_pixels": _stacked(quiet_pixels, bool),
        "cleaned_smears": _stacked(cleaned_smears),
        "combined_sums": _stacked(combined_sums),
    }

    SAVE_DIR.mkdir(exist_ok=True)
    _saved_path = SAVE_DIR / f"{target_folder.name}.npz"
    _partial = SAVE_DIR / f"{target_folder.name}.partial.npz"  # renamed once complete, so a broken save is never read
    np.savez_compressed(_partial, **_result)
    _partial.replace(_saved_path)
    print(f"Saved {len(_result)} arrays to {_saved_path.resolve()} ({_saved_path.stat().st_size / 1e6:.0f} MB)")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What is in memory.** All of the notebook's names stay available to cells added below. The main ones:

    | Stage | Variables |
    |---|---|
    | The recording | `raw_burst`, `fps`, `gated_frames`, `gated_indices`, `frame_times` |
    | The motion | `step_shifts`, `frame_positions`, `fixation_members`, `fixations`, `anchor` |
    | Frames, per fixation | `raw_fixations` → `stabilized_fixations` → `final_density_fixations` |
    | Frames, whole burst | `stabilized_frames`, in the anchor's frame |
    | Pictures, per fixation | `fixation_means`, `final_density_means`, `final_background_fits[n]["OD"]`, `burst_smears`, `cleaned_smears`, `combined_sums` |
    | Masks, per fixation | `quiet_pixels`, `changing_pixels`, `final_background_fits[n]["bg"]`, `final_background_fits[n]["ok"]` |
    | Functions | `phase_shift`, `frame_spectrum`, `clean_frame`, `anchor_to_reference`, `frame_area`, `fit_background`, `measure_density`, `temporal_mean`, `masked_mean`, `robust_sd`, `blur`, `blur_valid`, `enlarge`, `temporal_frame`, `fast_frame`, `create_animation` |

    Memory is the tight resource: every full stack of `float32` frames is about 1.3 GB, so work on frames or pairs of frames as you go rather than building another stack. The cell below lists the arrays with their shapes, types and sizes in memory.
    """)
    return


@app.cell
def _(
    aligned_fixation_averages,
    burst_smears,
    changing_pixels,
    cleaned_smears,
    combined_sums,
    final_density_fixations,
    final_density_means,
    fixation_means,
    fluctuation_ratio,
    frame_shadings,
    gated_frames,
    quiet_pixels,
    raw_burst,
    raw_fixations,
    sensor_map,
    stabilized_fixations,
    stabilized_frames,
):
    OUTPUTS = {"raw_burst": raw_burst, "gated_frames": gated_frames, "raw_fixations": raw_fixations,
               "stabilized_frames": stabilized_frames, "stabilized_fixations": stabilized_fixations,
               "final_density_fixations": final_density_fixations, "aligned_fixation_averages": aligned_fixation_averages,
               "fixation_means": fixation_means, "final_density_means": final_density_means, "burst_smears": burst_smears,
               "cleaned_smears": cleaned_smears, "combined_sums": combined_sums, "quiet_pixels": quiet_pixels,
               "changing_pixels": changing_pixels, "fluctuation_ratio": fluctuation_ratio, "sensor_map": sensor_map,
               "frame_shadings": frame_shadings}

    held = 0
    print(f"{'name':28s} {'shape':40s} {'dtype':8s} {'MB':>7s}")
    for _name, value in OUTPUTS.items():
        arrays = value if isinstance(value, list) else [value]
        _shapes = ", ".join(str(array.shape) for array in arrays)
        views = sum(array.base is not None for array in arrays)  # a view shows memory that another output holds
        size = sum(array.nbytes for array in arrays if array.base is None) / 1e6
        held += size
        note = f"  + {views} view{'s' if views > 1 else ''} into another output" if views else ""
        print(f"{_name:28s} {_shapes:40s} {str(arrays[0].dtype):8s} {size:7.0f}{note}")
    print(f"{'':78s} {held:7.0f} MB in all")
    return


@app.cell(hide_code=True)
def _(SHOW_ANNOTATION, mo):
    mo.md(r"""
    ---

    # Annotation: from the held-still burst to a vessel network

    The sections above end with pictures. The sections below turn them into a **vessel network**: a centreline and a diameter for every vessel, the places where vessels branch or cross, and the speed and direction of the red cells in each vessel. This is the annotation the session map uses (`python -m limbusmap SESSION_DIR`, [limbusmap/README.md](../limbusmap/README.md)): every cell below calls the functions of the `limbusmap` package, the same functions the pipeline runs on each burst of a session, so what you see here is what the map is built from. Nothing of the algorithm is written out a second time in this notebook.

    | § | Stage | What it settles | `limbusmap` |
    |---|---|---|---|
    | 18 | The fit's inputs | mean optical density, residual video and its variance, the field | `field.from_notebook` |
    | 19 | A window to watch | where the stages are shown at full speed | `field.window` |
    | 20 | Evidence | how strongly each pixel looks like part of a vessel, in noise units | `consol.evidence` |
    | 21 | Footprint | which pixels belong to a vessel: one region, so one centreline per vessel | `consol.footprint` |
    | 22 | Medial axis and graph | the centrelines as a graph; skeleton spurs removed | `consol.graph_of` |
    | 23 | Free ends | a vessel that fades for a few pixels is joined up again | `consol.extend_free_ends` |
    | 24 | Junctions and pricing | close branch points merged; stubs and small loops must pay for themselves | `consol.merge_junctions`, `consol.consolidate` |
    | 25 | Geometry | each centreline on the vessel's axis, its diameter from the cross-section | `consol.fit_geometry` |
    | 26 | Continuity | junction, crossing or T-contact at every meeting point; vessels carried through crossings | `resolve.resolve` |
    | 27 | The thin-vessel cut | vessels under 10 µm left out | `thin.cut` |
    | 28 | Speed and direction | red-cell speed and flow direction along every vessel | `fitfield.vessels`, `vstats.vessel_rows` |
    | 29 | The window's network | the result, with its numbers per vessel | |
    | 30 | The whole field | the same chain on the whole field, as the pipeline runs it | `consol.fit`, `thin.cut`, `vstats.analyse` |

    **How to use the controls.** Each stage shows its result and has sliders for its main settings; every slider starts at the value the pipeline uses. Stages 20–24 take well under a second on the window, so you can try settings freely. Stage 25 (the geometry) takes about 10–30 s, and everything after it reads its result. With this folder's settings (`notebooks/pyproject.toml`) moving a slider does not run anything by itself: it marks the cells that read it as stale; run them with their ▶ button, or run all stale cells. The settings you choose in one stage carry into the next ones, as they would in the fit.

    **Pixel scale.** The recordings do not store the magnification. Lengths and speeds are given in µm with 3.26 µm per pixel, the scale of a millimetre ruler imaged through the camera ([docs/synthetic_conjunctiva_anatomy.md](../docs/synthetic_conjunctiva_anatomy.md) §1.3).

    | Setting | Default | What it does |
    |---|---|---|
    | `SHOW_ANNOTATION` | `True` | `False` leaves the annotation out. The session pipeline runs this notebook that way, for its preprocessing only, and `flow.py` and `archive_vessel_annotation.py` embed it that way (`app.embed(defs={"SHOW_ANNOTATION": False})`) |
    """) if SHOW_ANNOTATION else None
    return


@app.cell
def _():
    SHOW_ANNOTATION = True   # False leaves the annotation out (the session pipeline and flow.py run this notebook for its preprocessing only)
    return (SHOW_ANNOTATION,)


@app.cell
def _(SHOW_ANNOTATION, mo):
    mo.stop(not SHOW_ANNOTATION, mo.md("The annotation is switched off: `SHOW_ANNOTATION = False`."))

    import sys as _sys
    import time as time_module
    import warnings as _warnings

    # the limbusmap package sits next to this folder, in the repository
    _repository = mo.notebook_dir().parent if mo.notebook_dir() is not None else None
    if _repository is not None and (_repository / "limbusmap").is_dir() and str(_repository) not in _sys.path:
        _sys.path.insert(0, str(_repository))
    from scipy import ndimage
    from skimage.morphology import skeletonize
    with _warnings.catch_warnings():   # two of its modules silence every warning when imported: keep that to them
        from limbusmap import consol, fitfield, lagsearch, resolve, skelgraph, thin, vstats
        from limbusmap import field as fieldmod

    UM_PER_PX = consol.P["um"]   # µm per pixel (the ruler measurement); the fit's own value
    return (
        UM_PER_PX,
        consol,
        fieldmod,
        fitfield,
        lagsearch,
        ndimage,
        resolve,
        skeletonize,
        skelgraph,
        thin,
        time_module,
        vstats,
    )


@app.cell
def _(INK, np):
    from matplotlib.collections import LineCollection
    from matplotlib.colors import ListedColormap


    def od_picture(ax, od, valid, title=None):
        """The mean optical density as a picture: vessels dark, the tissue light, no data white."""
        _shown = np.where(valid, od, np.nan)
        _low, _high = np.nanpercentile(_shown, [1, 99.5]) if valid.any() else (0.0, 1.0)
        ax.imshow(_shown, cmap="gray_r", vmin=_low, vmax=_high, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        if title:
            ax.set_title(title, loc="left")


    def overlay(ax, mask, color, alpha=0.9):
        """Paint the pixels of a boolean mask in one color."""
        ax.imshow(np.ma.masked_where(~mask, mask.astype(float)), cmap=ListedColormap([color]), vmin=0, vmax=1,
                  alpha=alpha, interpolation="nearest")


    def draw_paths(ax, paths, color, width=1.2, **options):
        """Draw (n, 2) paths of (x, y) points; color is one color or one per path."""
        _segments = [np.asarray(_path, float)[:, :2] for _path in paths if len(_path) >= 2]
        if _segments:
            ax.add_collection(LineCollection(_segments, colors=color, linewidths=width, **options))


    def export_paths(network):
        """Every edge of a fitted network (limbusmap's export format) as one path from its first node to its second."""
        _nodes = np.asarray(network["nodes"], float).reshape(-1, 2)
        return [np.vstack([_nodes[_edge["u"]], np.asarray(_edge["xy"], float)[:, :2], _nodes[_edge["vv"]]])
                for _edge in network["export"]]


    def mark_places(ax, network):
        """Junctions (dots), T-contacts (rings), crossings (yellow rings) of a network after the continuity stage."""
        _junctions = np.array([_j["p"] for _j in network["junctions"] if _j["kind"] == "junction"]).reshape(-1, 2)
        _contacts = np.array([_j["p"] for _j in network["junctions"] if _j["kind"] == "t-contact"]).reshape(-1, 2)
        _crossings = np.array([_x["p"] for _x in network["crossings"] if _x["kind"] in ("crossing", "contact")]).reshape(-1, 2)
        ax.scatter(*_junctions.T, s=20, facecolor=INK, edgecolor="white", linewidth=0.7, zorder=5, label=f"junction ({len(_junctions)})")
        ax.scatter(*_contacts.T, s=48, facecolor="white", edgecolor=INK, linewidth=1.4, zorder=5, label=f"T-contact, branch or pass-over undecided ({len(_contacts)})")
        ax.scatter(*_crossings.T, s=64, facecolor="none", edgecolor="#eda100", linewidth=2.0, zorder=5, label=f"crossing ({len(_crossings)})")
        ax.legend(loc="lower left", fontsize=7.5, frameon=True, framealpha=0.85, edgecolor="none")
    return draw_paths, export_paths, mark_places, od_picture, overlay


@app.cell(hide_code=True)
def _(SHOW_ANNOTATION, mo):
    mo.md(r"""
    ## 18 · The fit's inputs

    The fit reads three pictures of one stabilized burst, all in the anchor fixation's frame:

    - **The mean optical density** (`field_od`): the density of §13, divided by a fixed gamma of 0.8, averaged over the frames that are fitted. Vessels are dark lines in the light; the darker, the more blood the light crossed. This is the anatomy, and it shows every vessel the camera resolves, whether blood moves in it or not.
    - **The residual video** (`residual_video`): from each pixel's density its mean is subtracted, and then its running mean over 9 frames (within each fixation). What is left is what changes faster than about a third of a second: red cells and the gaps between them passing through the vessels, and camera noise everywhere. The speed of the cells is read from this video (§28).
    - **The residual variance** (`field_vz`): how much the residual video varies at each pixel, as a log against the quiet pixels of §11, in units of their robust spread. It is large where blood flows and about 0 on tissue, so it marks perfused vessels; on a wide vessel it is largest along the walls.

    Only the fixations whose average matches the anchor's are used (correlation of the vessel-scale structure 0.5 or more), and only fixations of 10 frames or more. **The field** (`field_valid`) is the set of pixels the fit may use: those with data in at least 60 % of the fitted frames (and in 40 of them, or 80 %), where the background fit of §12 holds; gaps up to 8 px wide are closed. These rules, and the arithmetic, are the session pipeline's: `limbusmap.field.from_notebook` calls the functions that its patch and merge steps run on each tile, here with the whole frame as one tile.

    | Output | Shape · type | Content |
    |---|---|---|
    | `field_od` | `(rows, columns)` · `float32` | mean optical density, 0 outside the field |
    | `field_vz` | same · `float32` | residual variance in noise units |
    | `field_valid` | same · `bool` | the field |
    | `residual_video` | `(fitted frames, rows, columns)` · `float16` | the residual video, 0 where a frame has no data |
    """) if SHOW_ANNOTATION else None
    return


@app.cell
def _(
    aligned_fixation_averages,
    anchor,
    anchor_to_reference,
    fieldmod,
    final_background_fits,
    fixations,
    fps,
    frame_shape,
    gated_indices,
    mo,
    od_picture,
    plt,
    quiet_pixels,
    stabilized_fixations,
    temporal_frame,
):
    annotation_input = fieldmod.from_notebook(dict(
        anchor=anchor, fixations=fixations, anchor_to_reference=anchor_to_reference,
        aligned_fixation_averages=aligned_fixation_averages, frame_shape=frame_shape,
        stabilized_fixations=stabilized_fixations, temporal_frame=temporal_frame, gated_indices=gated_indices,
        final_background_fits=final_background_fits, quiet_pixels=quiet_pixels))
    _used = ", ".join(f"{_n} ({_c:.2f})" for _n, (_c, _on) in enumerate(zip(annotation_input["fix_cc"], annotation_input["on_anchor"])) if _on)
    print(f"Fixations on the anchor (correlation with it): {_used}")
    mo.stop(not annotation_input["ok"], mo.md(f"**Nothing to annotate:** {annotation_input['why']}."))
    field_od = annotation_input["od"]
    field_vz = annotation_input["vz"]
    field_valid = annotation_input["valid"]
    residual_video = annotation_input["Hv"]
    print(f"Fitted frames: {len(residual_video)} ({len(residual_video) / fps:.1f} s); "
          f"the field: {field_valid.mean() * 100:.0f}% of the frame, {field_valid.sum() / 1e6:.2f} megapixels")

    _figure, _axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    od_picture(_axes[0], field_od, field_valid, "Mean optical density (vessels dark)")
    _image = _axes[1].imshow(field_vz, cmap="magma", vmin=-2, vmax=8, interpolation="nearest")
    _axes[1].set_title("Residual variance, noise units (where blood moves)", loc="left")
    _figure.colorbar(_image, ax=_axes[1], shrink=0.8)
    _axes[2].imshow(field_valid, cmap="gray", interpolation="nearest")
    _axes[2].set_title("The field (white): pixels the fit may use", loc="left")
    for _axis in _axes[1:]:
        _axis.set_xticks([])
        _axis.set_yticks([])
        _axis.grid(False)
    plt.show()
    return field_od, field_valid, field_vz, residual_video


@app.cell(hide_code=True)
def _(SHOW_ANNOTATION, mo):
    mo.md(r"""
    ## 19 · A window to watch the stages

    Stages 20–28 run on a window of the field, so that each one answers in seconds and a change of setting can be seen at once; §30 runs the whole chain on the whole field. The window starts on the part of the field with the most motion evidence. Move it, or make it larger (the geometry of §25 takes about 3 minutes per megapixel).
    """) if SHOW_ANNOTATION else None
    return


@app.cell
def _(field_valid, mo):
    window_size = mo.ui.slider(128, max(128, min(768, *field_valid.shape)), step=32, value=min(320, *field_valid.shape),
                               label="window size (px)", show_value=True)
    window_size
    return (window_size,)


@app.cell
def _(field_od, field_valid, field_vz, fieldmod, mo, window_size):
    _size = window_size.value
    _y0, _x0 = fieldmod.busiest_window(dict(valid=field_valid, vz=field_vz, od=field_od), _size)
    window_y = mo.ui.slider(0, max(1, field_valid.shape[0] - _size), step=1, value=_y0, label="top (px)", show_value=True)
    window_x = mo.ui.slider(0, max(1, field_valid.shape[1] - _size), step=1, value=_x0, label="left (px)", show_value=True)
    mo.hstack([window_y, window_x], justify="start")
    return window_x, window_y


@app.cell
def _(
    field_od,
    field_valid,
    field_vz,
    fieldmod,
    od_picture,
    plt,
    residual_video,
    window_size,
    window_x,
    window_y,
):
    _window = fieldmod.window(dict(od=field_od, vz=field_vz, valid=field_valid, Hv=residual_video),
                              window_y.value, window_x.value, window_size.value, window_size.value)
    win_od, win_vz, win_valid, win_video = _window["od"], _window["vz"], _window["valid"], _window["Hv"]
    _figure, _axis = plt.subplots(figsize=(9, 9 * field_valid.shape[0] / field_valid.shape[1]), constrained_layout=True)
    od_picture(_axis, field_od, field_valid, f"The window: {win_od.shape[1]} × {win_od.shape[0]} px from ({window_x.value}, {window_y.value})")
    _axis.add_patch(plt.Rectangle((window_x.value - 0.5, window_y.value - 0.5), win_od.shape[1], win_od.shape[0],
                                  fill=False, edgecolor="#eb6834", linewidth=2))
    plt.show()
    return win_od, win_valid, win_video, win_vz


@app.cell(hide_code=True)
def _(SHOW_ANNOTATION, mo):
    mo.md(r"""
    ## 20 · Evidence: how much each pixel looks like a vessel

    A vessel is a line: across it the picture bends sharply, along it hardly at all. The fit measures this with a **ridge filter**, the sharpest bend across a line (minus the most negative eigenvalue of the Hessian, times σ² so that widths compare), at several widths (σ = 1 to 3.2 px for the density, 1.5 to 3.2 px for the variance), keeping the best width at each pixel. Each filter output is turned into **noise units** (its median and robust spread over the field), so the same threshold means the same thing in a bright or a dim recording, a short or a long one.

    Two lines of evidence come out, and they answer different questions:

    - **Line strength of the mean density** (`zo`): a dark line in the anatomy. A pigment streak or a fold in the sclera is a dark line too, with no blood in it.
    - **Line strength of the residual variance** (`zv`): a line where something moves. Only blood moves in a stabilized burst.

    So the density counts only where there is motion nearby: the **motion gate** opens smoothly as the variance (smoothed, and read as far into a dark region as the region is deep, since motion shows at the walls of wide vessels) rises from the gate's lower to its upper value. If the whole window shows almost no motion (defocus), the gate stays open and the density is taken on its own. The **combined evidence** `w` is the length of the vector (gated density evidence, motion evidence), capped at 12, where the density evidence is the larger of its line strength and its darkness above the tissue level (in noise units, so that the middle of a wide vessel, which is flat, counts too): the currency in which the later stages pay (§23, §24).

    The fit also marks **bright gaps**: thin strips that are lighter than the tissue on both sides, between two vessels that run close together. They are cut out of the footprint, so that two neighbours are not merged into one wide vessel.
    """) if SHOW_ANNOTATION else None
    return


@app.cell
def _(SHOW_ANNOTATION, mo):
    gate_range = mo.ui.range_slider(0.0, 4.0, step=0.1, value=[0.5, 2.0], show_value=True,
                                    label="motion gate: closed below, open above (variance, noise units)")
    gate_range if SHOW_ANNOTATION else None
    return (gate_range,)


@app.cell
def _(consol, gate_range, np, overlay, plt, win_od, win_valid, win_vz):
    settings_evidence = dict(consol.P, gate=tuple(gate_range.value))
    evidence = consol.evidence(win_od, win_vz, win_valid, settings_evidence)
    _gate_open = evidence["motion_z99"] < 6.0
    print(f"99th percentile of the residual variance in the window: {evidence['motion_z99']:.1f} noise units"
          + (" (under 6: no motion to speak of, the gate stays open)" if _gate_open else ""))

    _figure, _axes = plt.subplots(1, 4, figsize=(17, 4.6), constrained_layout=True)
    for _axis, _picture, _title, _range in (
            (_axes[0], np.clip(evidence["zo"], 0, None), "Line strength of the mean density (zo)", (0, 12)),
            (_axes[1], np.clip(evidence["zv"], 0, None), "Line strength of the residual variance (zv)", (0, 12)),
            (_axes[2], evidence["gate"], "Motion gate (1 = open)", (0, 1)),
            (_axes[3], evidence["w"], "Combined evidence w; bright gaps in cyan", (0, 12))):
        _image = _axis.imshow(np.where(win_valid, _picture, np.nan), cmap="viridis", vmin=_range[0], vmax=_range[1], interpolation="nearest")
        _axis.set_title(_title, loc="left")
        _axis.set_xticks([])
        _axis.set_yticks([])
        _axis.grid(False)
        _figure.colorbar(_image, ax=_axis, shrink=0.75)
    overlay(_axes[3], evidence["gap"], "#00e5ff")
    plt.show()
    return evidence, settings_evidence


@app.cell(hide_code=True)
def _(SHOW_ANNOTATION, mo):
    mo.md(r"""
    ## 21 · The footprint: one region, so one centreline per vessel

    The obvious way to annotate vessels is to trace lines: run a line detector at several widths and connect what it finds. On these pictures that fails in a particular way. A wide vessel shows as **several lines**: the line detector at a small width finds its two walls (and the residual variance is largest at the walls), at a large width its axis. Each becomes a centreline, and the network gets two or three parallel vessels where there is one, joined by false crossings.

    The fit avoids this by deciding first, for every pixel, **whether it belongs to a vessel at all**. That region is the vessel footprint. Its medial axis (§22) then gives each vessel exactly one centreline, however wide it is: a region has one middle. And the footprint decides two things that line tracing has to guess: **a loop exists only where the footprint has a hole**, and **a free end exists only where the footprint has a tip**.

    The footprint has two parts:

    - **The solid part**: pixels whose density (above the tissue level, a low percentile over a wide window) passes a hysteresis threshold (the upper value seeds a region, the lower one lets it grow), and is at least 60 % of the darkest density within 8 px. The second rule puts the boundary on the vessel's wall whatever its darkness: the edge is where the density has fallen to half-way, for a faint vessel as for a dark one.
    - **The line part**: one-pixel ridge lines of the combined line strength (gated density and motion), with their own hysteresis (in noise units), widened by a pixel. These carry the thin vessels that are too faint to be solid. A ridge line that runs along the wall of a solid vessel is that wall, and is dropped; one that runs into the solid part is a branch, and stays.

    **Holes.** A hole in the footprint becomes a loop in the network. Noise makes small holes everywhere, so a hole stays only if it is at least `hole_area` pixels and visibly lighter inside than the vessels around it (its lightest fifth at most `hole_rel` of the density on the footprint next to it). The others are filled.
    """) if SHOW_ANNOTATION else None
    return


@app.cell
def _(SHOW_ANNOTATION, mo):
    od_range = mo.ui.range_slider(0.01, 0.30, step=0.01, value=[0.06, 0.10], show_value=True, label="solid part: density hysteresis (low, high)")
    z_range = mo.ui.range_slider(1.0, 10.0, step=0.5, value=[2.5, 5.0], show_value=True, label="line part: evidence hysteresis (low, high; noise units)")
    hole_area = mo.ui.slider(0, 200, step=5, value=30, show_value=True, label="smallest hole that can be a loop (px)")
    hole_rel = mo.ui.slider(0.2, 1.0, step=0.05, value=0.6, show_value=True, label="a loop's inside: at most this share of the density around it")
    mo.vstack([od_range, z_range, mo.hstack([hole_area, hole_rel], justify="start")]) if SHOW_ANNOTATION else None
    return hole_area, hole_rel, od_range, z_range


@app.cell
def _(
    consol,
    evidence,
    hole_area,
    hole_rel,
    np,
    od_picture,
    od_range,
    overlay,
    plt,
    settings_evidence,
    win_od,
    win_valid,
    win_vz,
    z_range,
):
    settings_footprint = dict(settings_evidence, od_lo=od_range.value[0], od_hi=od_range.value[1],
                              z_lo=z_range.value[0], z_hi=z_range.value[1], hole_area=hole_area.value, hole_rel=hole_rel.value)
    fit_log = {}
    footprint = consol.footprint(evidence, win_vz, win_valid, settings_footprint, fit_log)
    print(f"Footprint: {fit_log['footprint_frac'] * 100:.0f}% of the window (solid part {fit_log['solid_frac'] * 100:.0f}%); "
          f"holes: {fit_log['holes_kept']} kept as loops, {fit_log['holes_filled']} filled")

    _figure, _axes = plt.subplots(1, 2, figsize=(13, 6.2), constrained_layout=True)
    od_picture(_axes[0], win_od, win_valid, "Mean optical density")
    od_picture(_axes[1], win_od, win_valid, "The footprint (blue)")
    overlay(_axes[1], footprint, "#2a78d6", 0.45)
    plt.show()
    return fit_log, footprint, settings_footprint


@app.cell(hide_code=True)
def _(SHOW_ANNOTATION, mo):
    mo.md(r"""
    ## 22 · The medial axis becomes a graph

    The footprint is thinned to its **skeleton**, a one-pixel line down its middle, and the skeleton is read as a graph: pixels with one neighbour are free ends, pixels with three or more are branch points (nodes), and the chains of pixels between them are edges.

    A skeleton has **spurs**: every bump on the footprint's outline grows a short branch to it. A spur is no longer than the footprint is wide where it starts, which a real side branch is. So a branch that ends free is removed when it is shorter than `spur_k` times the footprint's radius at its root plus `spur_c` px; the shortest goes first, one at a time, because removing one changes the degree of its root, and a real fork must not be eaten from both sides. A branch that ends at the edge of the field is kept: there the vessel simply leaves the picture.

    Left: the raw skeleton. Right: what remains after the spurs are removed (blue), over the raw skeleton (red, so the red you see is what was removed); dots are free ends.
    """) if SHOW_ANNOTATION else None
    return


@app.cell
def _(SHOW_ANNOTATION, mo):
    spur_k = mo.ui.slider(0.0, 3.0, step=0.1, value=1.3, show_value=True, label="spur: times the root's radius")
    spur_c = mo.ui.slider(0.0, 12.0, step=0.5, value=4.0, show_value=True, label="spur: plus px")
    mo.hstack([spur_k, spur_c], justify="start") if SHOW_ANNOTATION else None
    return spur_c, spur_k


@app.cell
def _(
    INK,
    consol,
    draw_paths,
    footprint,
    np,
    od_picture,
    plt,
    settings_footprint,
    skeletonize,
    skelgraph,
    spur_c,
    spur_k,
    win_od,
    win_valid,
):
    settings_graph = dict(settings_footprint, spur_k=spur_k.value, spur_c=spur_c.value)
    _raw_nodes, _raw_edges = skelgraph.trace(skeletonize(footprint))     # the first step of consol.graph_of, to show it
    graph_nodes, graph_edges, graph_radius, field_distance, _spurs = consol.graph_of(footprint, win_valid, settings_graph)
    _degrees = skelgraph.degrees(graph_nodes, graph_edges)
    print(f"Raw skeleton: {len(_raw_edges)} edges; {_spurs} spurs removed; {len(graph_edges)} edges and "
          f"{int((_degrees >= 3).sum())} branch points left, {int((_degrees == 1).sum())} free ends")

    _figure, _axes = plt.subplots(1, 2, figsize=(13, 6.2), constrained_layout=True)
    od_picture(_axes[0], win_od, win_valid, f"Raw skeleton of the footprint ({len(_raw_edges)} edges)")
    draw_paths(_axes[0], [_edge["path"] for _edge in _raw_edges], "#2a78d6", 1.0)
    od_picture(_axes[1], win_od, win_valid, f"After removing {_spurs} spurs (removed in red)")
    draw_paths(_axes[1], [_edge["path"] for _edge in _raw_edges], "#e34948", 1.6)
    draw_paths(_axes[1], [_edge["path"] for _edge in graph_edges], "#2a78d6", 1.6)
    _ends = np.array([graph_nodes[_n]["xy"] for _n in np.flatnonzero(_degrees == 1)]).reshape(-1, 2)
    _axes[1].scatter(*_ends.T, s=14, color=INK, zorder=4)
    plt.show()
    return field_distance, graph_edges, graph_nodes, graph_radius, settings_graph


@app.cell(hide_code=True)
def _(SHOW_ANNOTATION, mo):
    mo.md(r"""
    ## 23 · Free ends: a vessel that fades is joined up again

    Blood does not stop in the middle of the tissue: a vessel that seems to end inside the picture has gone out of focus, dived deeper, or become too faint for a few pixels, and continues. The footprint breaks there, and the vessel falls into two pieces with a free end each.

    So every free end inside the field (more than 8 px from its edge) **looks ahead** for the vessel it belongs to: the cheapest path through the combined evidence (cost 1 / (0.25 + w) per pixel) to another part of the footprint, or to the edge of the field, within `bridge_reach` px and a cone of about 53° around the direction the vessel was heading. The path must be nearly straight (at most 1.35 times the straight distance, plus 2 px), not lead back into its own branch, and the evidence along the gap must hold up: a mean of at least `bridge_z` noise units, its weakest fifth at least 30 % of that, and its total shortfall from the break-even evidence (§24) less than the price of a free end. A gap of 4 px or less, within the blur, always connects. Accepted paths are added to the footprint, and §22 runs again.

    Cyan: the bridges found; dots: free ends that look ahead.
    """) if SHOW_ANNOTATION else None
    return


@app.cell
def _(SHOW_ANNOTATION, mo):
    bridge_reach = mo.ui.slider(10, 80, step=5, value=40, show_value=True, label="farthest reach (px)")
    bridge_z = mo.ui.slider(0.0, 4.0, step=0.1, value=1.2, show_value=True, label="least mean evidence along the gap (noise units)")
    mo.hstack([bridge_reach, bridge_z], justify="start") if SHOW_ANNOTATION else None
    return bridge_reach, bridge_z


@app.cell
def _(
    INK,
    bridge_reach,
    bridge_z,
    consol,
    draw_paths,
    evidence,
    field_distance,
    footprint,
    graph_edges,
    graph_nodes,
    graph_radius,
    ndimage,
    np,
    od_picture,
    overlay,
    plt,
    settings_graph,
    skelgraph,
    win_od,
    win_valid,
):
    settings_bridges = dict(settings_graph, bridge_reach=float(bridge_reach.value), bridge_z=bridge_z.value)
    _bridges, _count = consol.extend_free_ends(graph_nodes, graph_edges, footprint, evidence, win_valid, graph_radius, field_distance, settings_bridges)
    # as consol.fit does: the bridges join the footprint, its holes are judged again, and the graph is made again
    if _count:
        footprint_bridged = footprint | ndimage.binary_dilation(_bridges, iterations=1) & win_valid
        footprint_bridged, _, _ = consol.fill_holes(footprint_bridged, evidence, win_valid, settings_bridges)
        bridged_nodes, bridged_edges, _, bridged_distance, _ = consol.graph_of(footprint_bridged, win_valid, settings_bridges)
    else:
        footprint_bridged, bridged_nodes, bridged_edges, bridged_distance = footprint, graph_nodes, graph_edges, field_distance
    _degrees = skelgraph.degrees(graph_nodes, graph_edges)
    _looking = [graph_nodes[_n]["xy"] for _n in np.flatnonzero(_degrees == 1)
                if consol.sample(field_distance, graph_nodes[_n]["xy"][None])[0] > settings_bridges["edge_margin"]]
    print(f"{len(_looking)} free ends inside the field looked ahead; {_count} bridges accepted; "
          f"{len(bridged_edges)} edges after the graph is made again")

    _figure, _axis = plt.subplots(figsize=(7.5, 7.5), constrained_layout=True)
    od_picture(_axis, win_od, win_valid, f"{_count} bridges (cyan)")
    draw_paths(_axis, [_edge["path"] for _edge in graph_edges], "#2a78d6", 1.2)
    overlay(_axis, ndimage.binary_dilation(_bridges), "#00c2d6")
    _axis.scatter(*np.array(_looking).reshape(-1, 2).T, s=16, color=INK, zorder=4)
    plt.show()
    return (
        bridged_distance,
        bridged_edges,
        bridged_nodes,
        footprint_bridged,
        settings_bridges,
    )


@app.cell(hide_code=True)
def _(SHOW_ANNOTATION, mo):
    mo.md(r"""
    ## 24 · Junctions merged, and every piece priced

    **Close junctions are one.** Where a branch leaves a wide vessel, or two vessels cross, the medial axis often has two branch points a few pixels apart, joined by a short edge that is no vessel at all. Two branch points closer along the network than `max(7 px, merge_k × the footprint's radius)` are merged into one at the middle of the edge between them. This runs before and after the pricing.

    **Pricing: stubs and eyelets must pay for themselves.** The skeleton is still too generous. Noise leaves short branches that end free (**stubs**) and tiny loops around holes that survived (**eyelets**), and each looks like a vessel to the pixels under it. Both are rare in tissue: a vessel ends inside the field only where it fades from view (§23), and a capillary loop is far larger than a few pixels around. So the fit asks of every piece whether **the evidence along it pays for what it adds to the description of the network**, and minimises the description length

    $$E = -\sum_{\text{centreline px}} (w - e_0) \;+\; p_\text{edge}\cdot\#\text{edges} \;+\; p_\text{end}\cdot\#\text{free ends in the field} \;+\; p_\text{loop}\cdot\#\text{small loops}$$

    - each centreline pixel earns its evidence `w` less the break-even level `e0`: a pixel of a real vessel earns, a pixel of noise costs;
    - each edge costs `edge_price`, each free end inside the field `end_price`, and each small loop `loop_price` (charged in full for a loop of up to 100 px around, and not at all from 250 px: a capillary mesh is not an eyelet);
    - an edge whose median evidence is above 9 is never removed, and a branch with a free end must also be at least 25 px longer than the footprint's radius at its root.

    One move removes one edge, when that lowers `E`: when the edge's evidence above break-even is less than the prices its removal saves (itself, its free ends, the loop it closes). The most favourable removal goes first, and the search repeats, because each removal changes its neighbours' degrees. Raising a price removes more pieces of that kind; lowering `e0` lets weaker evidence pay.

    Blue: the network that remains. Removed: orange, a branch with a free end; purple, an edge of a small loop; red, another weak edge.
    """) if SHOW_ANNOTATION else None
    return


@app.cell
def _(SHOW_ANNOTATION, mo):
    merge_k = mo.ui.slider(0.5, 3.0, step=0.1, value=1.5, show_value=True, label="merge junctions closer than this × radius")
    break_even = mo.ui.slider(0.0, 8.0, step=0.25, value=3.0, show_value=True, label="e0: evidence per px to break even")
    edge_price = mo.ui.slider(0, 100, step=5, value=30, show_value=True, label="price of an edge")
    end_price = mo.ui.slider(0, 200, step=5, value=80, show_value=True, label="price of a free end")
    loop_price = mo.ui.slider(0, 150, step=5, value=60, show_value=True, label="price of a small loop")
    mo.vstack([mo.hstack([merge_k, break_even], justify="start"), mo.hstack([edge_price, end_price, loop_price], justify="start")]) if SHOW_ANNOTATION else None
    return break_even, edge_price, end_price, loop_price, merge_k


@app.cell
def _(
    INK,
    break_even,
    bridged_distance,
    bridged_edges,
    bridged_nodes,
    consol,
    draw_paths,
    edge_price,
    end_price,
    evidence,
    fit_log,
    footprint_bridged,
    loop_price,
    merge_k,
    ndimage,
    np,
    od_picture,
    plt,
    settings_bridges,
    skelgraph,
    win_od,
    win_valid,
):
    settings_priced = dict(settings_bridges, merge_k=merge_k.value, e0=break_even.value, edge_price=float(edge_price.value),
                           end_price=float(end_price.value), loop_price=float(loop_price.value))
    priced_log = dict(fit_log)
    footprint_radius = ndimage.distance_transform_edt(footprint_bridged)
    # the order of consol.fit: merge close junctions, price, merge again, join the chains left at nodes of degree 2
    _nodes, _edges, _merged = consol.merge_junctions(bridged_nodes, bridged_edges, footprint_radius, settings_priced)
    _nodes, _edges, removed_pieces = consol.consolidate(_nodes, _edges, evidence, footprint_radius, bridged_distance, settings_priced, priced_log)
    _nodes, _edges, _merged_again = consol.merge_junctions(_nodes, _edges, footprint_radius, settings_priced)
    priced_nodes, priced_edges = skelgraph.merge_deg2(_nodes, _edges)
    _degrees = skelgraph.degrees(priced_nodes, priced_edges)
    print(f"Junctions merged: {_merged + _merged_again}. Removed by price: {len(removed_pieces)} "
          f"({priced_log['removed_free_end_branches']} branches with a free end, {priced_log['removed_loop_edges']} loop edges). "
          f"Left: {len(priced_edges)} edges, {int((_degrees >= 3).sum())} junctions, {int((_degrees == 1).sum())} ends")

    _figure, _axis = plt.subplots(figsize=(7.5, 7.5), constrained_layout=True)
    od_picture(_axis, win_od, win_valid, f"Priced network: {len(priced_edges)} edges kept, {len(removed_pieces)} removed")
    draw_paths(_axis, [_edge["path"] for _edge in priced_edges], "#2a78d6", 1.6)
    for _piece in removed_pieces:
        _color = "#eb6834" if _piece["free"] else "#6250d6" if _piece["loop"] > 0 else "#e34948"
        draw_paths(_axis, [_piece["path"]], _color, 2.2)
    _junctions = np.array([priced_nodes[_n]["xy"] for _n in np.flatnonzero(_degrees >= 3)]).reshape(-1, 2)
    _axis.scatter(*_junctions.T, s=16, facecolor="white", edgecolor=INK, linewidth=0.7, zorder=5)
    plt.show()

    if removed_pieces:
        print("The removed pieces, most favourable removal first:")
        print(f"{'length px':>10s} {'evidence above e0':>18s} {'free ends':>10s} {'loop share':>11s}")
        for _piece in removed_pieces[:12]:
            print(f"{consol.SG.length(_piece['path']):10.0f} {_piece['S']:18.1f} {_piece['free']:10d} {_piece['loop']:11.2f}")
    return footprint_radius, priced_edges, priced_log, priced_nodes, settings_priced


@app.cell(hide_code=True)
def _(SHOW_ANNOTATION, mo):
    mo.md(r"""
    ## 25 · Geometry: the centreline on the axis, the diameter from the cross-section

    The skeleton runs down the middle of the footprint, which is not quite the middle of the vessel: the footprint's outline is ragged, and a branch pulls the skeleton towards it. Each edge is therefore smoothed along its length (more for wide vessels) and then **moved onto the symmetry axis of its cross-section**: at every point the density across the vessel is read, and the centre is put where the profile is most nearly its own mirror image (twice, at most 2 px sideways, with the move faded out towards the nodes so they stay put). Pixels of another vessel's footprint are left out of the profile, so a neighbour does not pull the axis.

    **The diameter** comes from the same cross-sections: each is fitted by the chord of a cylinder (the path length of light through a round vessel) **blurred by the optics**, on a linear background, over a grid of radii and centre offsets. The blur is not assumed: every edge wide enough to tell width from blur (radius 3.5 px or more) is fitted with each of seven blurs, and the 70th percentile of the blurs they choose is used for the thinner ones. Below about 20 µm the width in the picture is the blur's, not the vessel's; §27 deals with that.

    This stage takes most of the fit's time (about 3 minutes per megapixel); it has no sliders. The colours give the fitted diameter in µm.
    """) if SHOW_ANNOTATION else None
    return


@app.cell
def _(
    UM_PER_PX,
    bridged_distance,
    consol,
    evidence,
    footprint_bridged,
    footprint_radius,
    np,
    od_picture,
    plt,
    priced_edges,
    priced_log,
    priced_nodes,
    settings_priced,
    win_od,
    win_valid,
    win_vz,
):
    _log = dict(priced_log)
    _geometry = consol.fit_geometry(priced_nodes, priced_edges, np.asarray(win_od, np.float32), footprint_radius,
                                    footprint_bridged, win_valid, settings_priced, _log)
    window_fit = consol.to_export(priced_nodes, _geometry, win_vz, evidence, bridged_distance, settings_priced)
    window_fit["log"] = _log
    print(f"Blur of the mean picture (optics, depth and what is left of the motion): {_log['blur_sharp']:.2f} px (σ), measured on {_log['blur_edges']} wide edges "
          f"({'measured' if _log['blur_edges'] >= 3 else 'too few to measure: the default is used'})")

    _diameters = [2 * UM_PER_PX * float(np.median(_g["r"])) for _g in _geometry]
    _figure, _axes = plt.subplots(1, 2, figsize=(14, 6.2), width_ratios=(1.4, 1), constrained_layout=True)
    od_picture(_axes[0], win_od, win_valid, "Fitted centrelines and diameters (band = fitted width)")
    _norm = plt.Normalize(0, max(40.0, float(np.percentile(_diameters, 95)) if _diameters else 40.0))
    for _g, _d in zip(_geometry, _diameters):
        _xy = np.asarray(_g["xy"], float)
        if len(_xy) < 2:
            continue
        _tangent = np.gradient(_xy, axis=0)
        _tangent /= np.linalg.norm(_tangent, axis=1, keepdims=True) + 1e-9
        _normal = np.column_stack([-_tangent[:, 1], _tangent[:, 0]])
        _band = np.vstack([_xy + _g["r"][:, None] * _normal, (_xy - _g["r"][:, None] * _normal)[::-1]])
        _axes[0].fill(*_band.T, color=plt.cm.plasma(_norm(_d)), alpha=0.45, linewidth=0)
        _axes[0].plot(*_xy.T, color=plt.cm.plasma(_norm(_d)), linewidth=1.0)
    _axes[0].set_xlim(-0.5, win_od.shape[1] - 0.5)
    _axes[0].set_ylim(win_od.shape[0] - 0.5, -0.5)
    _figure.colorbar(plt.cm.ScalarMappable(norm=_norm, cmap="plasma"), ax=_axes[0], shrink=0.75, label="fitted diameter (µm)")
    _lengths = [consol.SG.length(np.asarray(_g["xy"], float)) * UM_PER_PX / 1000 for _g in _geometry]
    _axes[1].hist(_diameters, bins=np.arange(0, max(_diameters + [40]) + 4, 3.26 * 2), weights=_lengths, color="#2a78d6")
    _axes[1].axvline(20, color="#898781", linestyle="--", linewidth=1)
    _axes[1].text(20.5, _axes[1].get_ylim()[1] * 0.92, "below: width is the blur's", color="#52514e", fontsize=8)
    _axes[1].set_xlabel("fitted diameter (µm)")
    _axes[1].set_ylabel("length of centreline (mm)")
    _axes[1].set_title("Fitted diameters, weighted by length", loc="left")
    plt.show()
    return (window_fit,)


@app.cell(hide_code=True)
def _(SHOW_ANNOTATION, mo):
    mo.md(r"""
    ## 26 · Continuity: junction, crossing or T-contact?

    The network so far is the medial axis of one flat region, so it is **planar**: wherever two vessels overlap in the picture it has a node, and both vessels are cut there. But vessels lie at different depths and pass over one another. This stage reads the planar graph as the projection of vessels that may cross, and decides at every node which of its arms belong to the same vessel.

    - **Arms.** Every edge end at a node is an arm. Each arm is described where it is clean, from where it has left the other vessels at its node (a thin vessel leaving a wide one at a shallow angle stays inside it for a long way): its position and direction, its width, its contrast (peak density), the sharpness of its edges (deeper vessels are blurred more), its motion level, and the direction its blood flows (from the residual video).
    - **Pairing.** For two arms of one node, a log-odds that they are one vessel running on: a constant, less penalties for bending, for a sideways offset, for a change of width, of contrast and of sharpness, of motion level, and for flow that runs in on both arms (or out on both), plus a bonus when the blood comes in on one and leaves on the other. The weights were fitted on synthetic eyes with exact truth (`limbusmap/weights.json`). Every way of pairing the arms of a node is tried, and the one with the largest total is taken. At a node of four arms, once one pair runs straight on, the other two are taken as one vessel passing on weaker evidence. Most crossings, though, reach this stage as **two three-arm nodes a little apart** on the wider vessel (a thin vessel crossing a wide one at an angle meets its two edges; the shallower the crossing, the farther apart, up to 40-75 px). Read node by node they would be two branchings joined by a short segment, breaking both vessels; so two such nodes on one short edge are read together as one four-arm place. Two close bifurcations on one vessel make the same shape, and two checks keep them junctions: the vessel that crosses must leave on the other side of the one it crosses, and no pair is taken whose two arms both carry cells towards the place or both away.
    - **Jumps.** An arm that nothing at its own node continues may be continued by an arm across a gap: across a wide vessel, or along a stretch that two vessels share.
    - **What it decides.** A node whose arms all pair up is a **crossing**: each pair becomes one vessel through it, and the place is recorded as a point where two vessels pass, not as a node. A node that keeps three arms or more is a **junction** (a branching), and a pair at it is the trunk the others branch from.
    - **What stays undecided: T-contacts.** A thin arm that ends on a much wider vessel which runs straight on (radius at most `t_r` of the trunk's, the trunk bending less than 20°) may be a branch, or a vessel passing over or under the trunk whose far side is hidden. Nothing in these pictures tells them apart: the absorption a thin vessel adds on top of a dark trunk, and the motion of its cells under the trunk, are below the noise (tested on the synthetic eyes, no better than chance). Such a node is kept as a junction and **marked**, and the map shows it as a ring.

    The picker below chooses which cues the pairing may read, with the weights fitted for that set; leaving out motion or depth shows what they contribute. Colours: one per vessel after the stage.
    """) if SHOW_ANNOTATION else None
    return


@app.cell
def _(SHOW_ANNOTATION, mo):
    cues = mo.ui.dropdown(
        options={"geometry only": ("geom",), "geometry, width": ("geom", "width"),
                 "geometry, width, depth": ("geom", "width", "depth"),
                 "geometry, width, depth, motion": ("geom", "width", "depth", "motion")},
        value="geometry, width, depth, motion", label="cues the pairing reads")
    t_ratio = mo.ui.slider(0.2, 0.8, step=0.05, value=0.45, show_value=True, label="T-contact: arm radius at most this share of the trunk's")
    mo.hstack([cues, t_ratio], justify="start") if SHOW_ANNOTATION else None
    return cues, t_ratio


@app.cell
def _(
    SERIES,
    cues,
    draw_paths,
    export_paths,
    mark_places,
    np,
    od_picture,
    plt,
    resolve,
    t_ratio,
    win_od,
    win_valid,
    win_video,
    win_vz,
    window_fit,
):
    settings_continuity = dict(use=cues.value, t_r=t_ratio.value)
    continuity, continuity_state = resolve.resolve(window_fit, win_od, win_vz, win_valid, Hv=win_video, p=settings_continuity)
    _log = continuity["log"]
    print(f"Nodes looked at: {_log['clusters']}; {_log['pairs']} pairs of arms taken as one vessel; "
          f"{_log['crossings']} crossings ({_log['offset_crossings']} of them from two nodes), {_log['jumps']} jumps; "
          f"{_log['junctions'] - _log['t_contacts']} junctions and {_log['t_contacts']} T-contacts remain; "
          f"{len(window_fit['export'])} fitted pieces become {_log['vessels']} vessels")

    _figure, _axis = plt.subplots(figsize=(8, 8), constrained_layout=True)
    od_picture(_axis, win_od, win_valid, "Vessels after the continuity stage (one colour per vessel)")
    _paths = export_paths(continuity)
    _colors = [SERIES[(7 * _v) % len(SERIES)] for _v in continuity["vessel_of_edge"]]
    draw_paths(_axis, _paths, _colors, 2.0)
    for _jump in continuity["jumps"]:
        _axis.plot(*np.asarray(_jump["path"]).T, color="white", linestyle=":", linewidth=1.5)
    mark_places(_axis, continuity)
    plt.show()

    # one place in detail: the node with the most arms, and the log-odds of every pair of its arms
    _clusters = [_c for _c in continuity_state["clusters"] if _c.get("scores")]
    if _clusters:
        _busiest = max(_clusters, key=lambda _c: (len(_c["arms"]), len(_c["pairs"])))
        _taken = {tuple(sorted(_p[:2])) for _p in _busiest["pairs"]}
        print(f"\nThe node at ({_busiest['centre'][0]:.0f}, {_busiest['centre'][1]:.0f}) with {len(_busiest['arms'])} arms: "
              f"log-odds that two arms are one vessel (> 0: more likely than not)")
        print(f"{'arms':>6s} {'log-odds':>9s} {'bend °':>7s} {'offset/r':>9s} {'width':>6s} {'contrast':>9s} {'sharpness':>10s} {'flow':>5s}  taken")
        for (_i, _j), (_z, _f) in sorted(_busiest["scores"].items(), key=lambda _item: -_item[1][0]):
            print(f"{_i:>2d}–{_j:<3d} {_z:9.2f} {max(_f['bend'], _f['turn']):7.0f} {_f['latn']:9.2f} {np.exp(_f['dw']):6.2f}× "
                  f"{np.exp(_f['dpeak']):8.2f}× {np.exp(_f['dflank']):9.2f}× {('agrees' if _f['flow'] > 0 else 'against' if _f['flow'] < 0 else '–'):>7s}"
                  f"  {'yes' if (_i, _j) in _taken else ''}")
    return (settings_continuity,)


@app.cell(hide_code=True)
def _(SHOW_ANNOTATION, mo):
    mo.md(r"""
    ## 27 · The thin-vessel cut: vessels under 10 µm are left out

    **Why the fitted width cannot decide.** Below about 20 µm the width of a vessel in these pictures is the width of the blur, not of the vessel: the blurred-cylinder fit of §25 then takes its smallest radius whatever the vessel, and every thin vessel's profile is about 6 px (20 µm) wide at half its height. What is left of the diameter is **how dark the line is against its two sides** (the line contrast: the curvature of the density across the path, scale-normalised, the largest over five widths). For a vessel narrower than the blur it grows as the square of the diameter, and on the synthetic eyes it does: contrast = 9.4 × 10⁻⁵ × d^1.87 (`limbusmap/thin_calib.json`). So every piece gets an **equivalent diameter**: its fitted diameter from 20 µm up, below that the diameter of the vessels that typically show its contrast.

    **Why 10 µm.** 10 µm is about the finest vessel this camera resolves (about 3 px at half height): post-capillary venules and precapillary arterioles. Below it are capillaries, about one red cell (7.7 µm) wide, which a person cannot follow in these pictures either. They are traced only in patches, and the nodes they make with the network are mostly not real branchings, so they cut real vessels into pieces. Leaving them out makes the vessels that remain longer and the junctions steadier: on the recordings it removes about 5 % of the traced length and raised the agreement of junctions between overlapping windows from 0.66 to 0.73.

    **How.** The continuity stage runs, pieces below the cutoff are taken out, a node left with two arms is dissolved (its two pieces become one), and the stage runs again on what is left, so that a junction or T-contact that only a thin vessel made is gone and the arms are paired afresh. This repeats until nothing more falls below the cutoff. It is a blunt cut: depth and focus change the contrast as much as the diameter does, and a deep 13 µm vessel can look like a sharp 9 µm one.

    Red dashes: pieces cut. The colours give each vessel's equivalent diameter.
    """) if SHOW_ANNOTATION else None
    return


@app.cell
def _(SHOW_ANNOTATION, mo):
    cutoff_um = mo.ui.slider(0, 30, step=1, value=10, show_value=True, label="cutoff (µm, equivalent diameter)")
    cutoff_um if SHOW_ANNOTATION else None
    return (cutoff_um,)


@app.cell
def _(
    UM_PER_PX,
    cutoff_um,
    draw_paths,
    export_paths,
    mark_places,
    np,
    od_picture,
    plt,
    settings_continuity,
    thin,
    win_od,
    win_valid,
    win_video,
    win_vz,
    window_fit,
):
    window_network, _state, _info = thin.cut(window_fit, win_od, win_vz, win_valid, float(cutoff_um.value), Hv=win_video, p=settings_continuity)
    _sources = list(window_network["vessel_d_from"].values())
    print(f"Cut at {cutoff_um.value} µm: {_info['n_dropped']} pieces ({_info['dropped_px'] * UM_PER_PX / 1000:.2f} mm) in {_info['passes']} passes; "
          f"{len(set(window_network['vessel_of_edge']))} vessels left, diameter from the fitted width for {_sources.count('width')}, "
          f"from contrast for {_sources.count('contrast')}")

    _figure, _axis = plt.subplots(figsize=(8, 8), constrained_layout=True)
    od_picture(_axis, win_od, win_valid, f"After the cut at {cutoff_um.value} µm")
    _norm = plt.Normalize(cutoff_um.value, max(40.0, cutoff_um.value + 10.0))
    _d = window_network["vessel_d_um"]
    draw_paths(_axis, export_paths(window_network), [plt.cm.viridis(_norm(_d.get(_v, np.nan))) for _v in window_network["vessel_of_edge"]], 2.2)
    draw_paths(_axis, [_x["path"] for _x in _info["dropped"]], "#e34948", 1.6, linestyles="dashed")
    mark_places(_axis, window_network)
    _figure.colorbar(plt.cm.ScalarMappable(norm=_norm, cmap="viridis"), ax=_axis, shrink=0.7, label="equivalent diameter (µm)")
    plt.show()
    return (window_network,)


@app.cell(hide_code=True)
def _(SHOW_ANNOTATION, mo):
    mo.md(r"""
    ## 28 · Speed and direction of the red cells

    Read the residual video (§18) along a vessel's centreline, frame by frame, and stack the lines: that is a **kymograph**, position along the vessel across, time down. Red cells and the plasma gaps between them travel along the vessel, so they draw **slanted streaks**, and the slant is the speed: a streak that moves `v` px along the vessel in one frame has slope `v` px per frame. The direction of the slant is the direction of flow.

    The speed is found by a **lag search**: for every trial speed `v` (−12 to +12 px per frame, in steps of 0.1) each row of the kymograph is compared with the row `lag` frames later, shifted by `v × lag` (lags of 1 to 3 frames), and the correlation is averaged. The best `v` is the speed; the **direction confidence** is how far its correlation stands above the best one of the opposite sign. A speed and direction are **reported** when the confidence is above 0.05, the speed between 0.3 and 9.5 px per frame (above 9.5 px a cell has moved more than the search can follow from frame to frame, and the speed aliases), and the vessel at least 14 px long.

    The statistics (`vstats`) read the speed again with an estimator that avoids a bias of the search: interpolating a row between pixels averages its noise, which inflates the correlation at fractional shifts and makes speeds lock to whole numbers ± 0.2 px per frame. It correlates at whole-pixel shifts and interpolates the correlation instead, and gives a bootstrap interval over 1 s blocks, the spread over time, and the speed along 60 px stretches of a long vessel. The tables report that speed; flow direction is given as a heading, in degrees counter-clockwise from the +x axis of the picture.

    Pick a vessel: its kymograph, with the reported slope drawn over it, and the lag search's correlation against trial speed.
    """) if SHOW_ANNOTATION else None
    return


@app.cell
def _(UM_PER_PX, fitfield, fps, mo, vstats, win_od, win_valid, win_video, window_network):
    window_vessels = fitfield.vessels(window_network, win_video)
    window_rows, _ = vstats.vessel_rows(window_vessels, window_network, win_od, win_valid, win_video, fps, um=UM_PER_PX)
    _rows = {_r["vessel"]: _r for _r in window_rows}
    _long = sorted((_v for _v in window_vessels if len(_v["path"]) >= 14),
                   key=lambda _v: (not _rows[_v["id"]]["speed_reportable"], -len(_v["path"])))
    _options = {}
    for _v in _long:
        _r = _rows[_v["id"]]
        _speed = f"{_r['speed_um_s']:.0f} µm/s" if _r["speed_reportable"] else "no reportable speed"
        _options[f"vessel {_v['id']}: {_r['length_mm'] * 1000:.0f} µm, {_speed}"] = _v["id"]
    vessel_pick = mo.ui.dropdown(options=_options, value=next(iter(_options), None), label="vessel")
    vessel_pick
    return vessel_pick, window_rows, window_vessels


@app.cell
def _(
    INK,
    UM_PER_PX,
    draw_paths,
    fps,
    lagsearch,
    mo,
    np,
    od_picture,
    plt,
    vessel_pick,
    win_od,
    win_valid,
    win_video,
    window_rows,
    window_vessels,
):
    mo.stop(vessel_pick.value is None, mo.md("No vessel is long enough for a speed."))
    _vessel = next(_v for _v in window_vessels if _v["id"] == vessel_pick.value)
    _row = next(_r for _r in window_rows if _r["vessel"] == vessel_pick.value)
    _kymograph = lagsearch.kymograph(win_video, _vessel["path"], 1.0)
    _best, _score, _, _scores = lagsearch.lag_search(_kymograph, vmax=12.0)
    _trial = np.arange(-12.0, 12.0 + 1e-9, 0.1)

    _figure, _axes = plt.subplots(1, 3, figsize=(16, 4.8), width_ratios=(1, 1.3, 1), constrained_layout=True)
    od_picture(_axes[0], win_od, win_valid, f"Vessel {_vessel['id']}: start ●, end ▲")
    draw_paths(_axes[0], [_vessel["path"]], "#eb6834", 2.4)
    _axes[0].plot(*_vessel["path"][0], "o", color=INK)
    _axes[0].plot(*_vessel["path"][-1], "^", color=INK)
    _shown = _kymograph[: min(len(_kymograph), 200)]
    _limit = float(np.percentile(np.abs(_shown), 99)) or 1.0
    _axes[1].imshow(_shown, cmap="gray", vmin=-_limit, vmax=_limit, aspect="auto", interpolation="nearest")
    _axes[1].set_xlabel("position along the vessel, start → end (px)")
    _axes[1].set_ylabel("fitted frame")
    _axes[1].set_title("Kymograph (residual video along the centreline)", loc="left")
    _axes[1].grid(False)
    if _row["speed_reportable"]:
        # lines of the reported slope, v px along the vessel per frame, through three points of the first frame
        _v = _row["speed_px_frame"]
        for _start in np.linspace(0, _shown.shape[1], 5)[1:-1]:
            _axes[1].plot([_start, _start + _v * (len(_shown) - 1)], [0, len(_shown) - 1], color="#eb6834", linewidth=2.0, linestyle="--")
        _axes[1].set_xlim(-0.5, _shown.shape[1] - 0.5)
        _axes[1].set_ylim(len(_shown) - 0.5, -0.5)
    _axes[2].plot(_trial, _scores, color="#2a78d6")
    _axes[2].axvline(_best, color="#eb6834", linewidth=1)
    _axes[2].axvline(0, color="#898781", linewidth=0.6)
    _axes[2].set_xlabel("trial speed (px per frame, + = towards the end)")
    _axes[2].set_ylabel("correlation")
    _axes[2].set_title("Lag search", loc="left")
    plt.show()
    _speed = (f"{_row['speed_um_s']:.0f} µm/s ({_row['speed_px_frame']:+.2f} px per frame; 95% interval "
              f"{_row['speed_lo_um_s']:.0f}–{_row['speed_hi_um_s']:.0f} µm/s), heading {_row['heading_deg']:.0f}°"
              if _row["speed_reportable"] else "not reportable")
    print(f"Vessel {_vessel['id']}: {_row['length_mm'] * 1000:.0f} µm long, diameter {_row['d_um']:.1f} µm ({_row['d_class']}); "
          f"speed {_speed}; direction confidence {_row['speed_conf']:.3f}")
    if "speed_along" in _vessel:
        _middles, _speeds = _vessel["speed_along"]
        print("Speed along 60 px stretches (µm/s): " + ", ".join(f"{_s:.0f} at {_m * UM_PER_PX:.0f} µm" for _m, _s in zip(_middles, _speeds)))
    return


@app.cell(hide_code=True)
def _(SHOW_ANNOTATION, mo):
    mo.md(r"""
    ## 29 · The window's network, and its numbers per vessel

    The result of stages 20–28 on the window: every vessel drawn with its width class, coloured by its red-cell speed (grey: no reportable speed) with arrows in the direction of flow; junctions, T-contacts and crossings marked. The table has one row per vessel (the full set of columns is described in `limbusmap/vstats.py`, `COLUMNS`); click a column to sort.
    """) if SHOW_ANNOTATION else None
    return


@app.cell
def _(UM_PER_PX, mark_places, np, od_picture, plt):
    VESSEL_COLUMNS = {"vessel": "vessel", "length_mm": "length (mm)", "d_um": "diameter (µm)", "d_class": "diameter class",
                      "speed_um_s": "speed (µm/s)", "speed_lo_um_s": "speed 2.5%", "speed_hi_um_s": "speed 97.5%",
                      "heading_deg": "flow heading (°)", "speed_reportable": "speed reportable", "tort_dm": "tortuosity (arc/chord)",
                      "flow_pl_s": "flow (pL/s)", "touches_border": "touches the edge"}


    def vessel_table(rows):
        """The main numbers of each vessel, rounded, for display."""
        _table = []
        for _row in rows:
            _entry = {}
            for _key, _label in VESSEL_COLUMNS.items():
                _value = _row.get(_key)
                if isinstance(_value, (float, np.floating)):
                    _value = None if not np.isfinite(_value) else round(float(_value), 3 if _key == "length_mm" else 1)
                elif isinstance(_value, np.bool_):
                    _value = bool(_value)
                _entry[_label] = _value
            _table.append(_entry)
        return _table


    def network_figure(od, valid, network, vessels, rows, title, width=9.0):
        """The network over the mean density: width by diameter class, color by speed, arrows along the flow."""
        _rows = {_r["vessel"]: _r for _r in rows}
        _speeds = [_r["speed_um_s"] for _r in rows if _r["speed_reportable"]]
        _norm = plt.Normalize(0, float(np.percentile(_speeds, 95)) if _speeds else 1.0)
        _figure, _axis = plt.subplots(figsize=(width, width * valid.shape[0] / valid.shape[1]), constrained_layout=True)
        od_picture(_axis, od, valid, title)
        for _vessel in vessels:
            _row = _rows[_vessel["id"]]
            _path = np.asarray(_vessel["path"])
            _line = {"measured": 3.0, "provisional": 2.2}.get(_row["d_class"], 1.4)
            _color = plt.cm.plasma(_norm(_row["speed_um_s"])) if _row["speed_reportable"] else "#9c9c9c"
            _axis.plot(*_path.T, color="white", linewidth=_line + 1.2, solid_capstyle="round", zorder=2)
            _axis.plot(*_path.T, color=_color, linewidth=_line, solid_capstyle="round", zorder=3)
            if _row["speed_reportable"] and len(_path) >= 30:
                _step = max(40, len(_path) // 3)
                for _i in range(_step // 2, len(_path) - 6, _step):
                    _a, _b = (_path[_i], _path[_i + 5]) if _row["speed_px_frame"] > 0 else (_path[_i + 5], _path[_i])
                    _axis.annotate("", xy=_b, xytext=_a, arrowprops=dict(arrowstyle="-|>", color="#0b0b0b", lw=0.8, mutation_scale=9), zorder=4)
        mark_places(_axis, network)
        _figure.colorbar(plt.cm.ScalarMappable(norm=_norm, cmap="plasma"), ax=_axis, shrink=0.6, label="red-cell speed (µm/s)")
        _scale = 200 / UM_PER_PX
        _axis.plot([valid.shape[1] - _scale - 12, valid.shape[1] - 12], [valid.shape[0] - 12] * 2, color="#0b0b0b", linewidth=3)
        _axis.text(valid.shape[1] - _scale / 2 - 12, valid.shape[0] - 18, "200 µm", ha="center", fontsize=8)
        return _figure
    return network_figure, vessel_table


@app.cell
def _(
    mo,
    network_figure,
    plt,
    vessel_table,
    win_od,
    win_valid,
    window_network,
    window_rows,
    window_vessels,
):
    network_figure(win_od, win_valid, window_network, window_vessels, window_rows, f"The window's network: {len(window_vessels)} vessels", 8.0)
    plt.show()
    mo.ui.table(vessel_table(window_rows), selection=None, page_size=15, label="Vessels of the window")
    return


@app.cell(hide_code=True)
def _(SHOW_ANNOTATION, mo):
    mo.md(r"""
    ## 30 · The whole field, as the pipeline runs it

    The same chain on the whole field, with the pipeline's settings (the sliders above are for the window only), through the pipeline's own entry points: `consol.fit` (stages 20–25 in one call), `thin.cut` at 10 µm (stages 26 and 27), `fitfield.vessels` and `vstats.analyse` (stage 28 and the statistics of the network). This is what `python -m limbusmap` does with each burst after merging its tiles, and the session map is made of these networks.

    It takes about 3 minutes per megapixel of field for the fit (a whole 1920 × 1200 frame: 6–8 minutes, and a few GB of memory). It is off by default: switch it on to run it.
    """) if SHOW_ANNOTATION else None
    return


@app.cell
def _(SHOW_ANNOTATION, mo):
    whole_field = mo.ui.switch(value=False, label="annotate the whole field")
    whole_field if SHOW_ANNOTATION else None
    return (whole_field,)


@app.cell
def _(
    UM_PER_PX,
    consol,
    field_od,
    field_valid,
    field_vz,
    fitfield,
    fps,
    mo,
    network_figure,
    plt,
    residual_video,
    target_folder,
    thin,
    time_module,
    vessel_table,
    vstats,
    whole_field,
):
    mo.stop(not whole_field.value, mo.md("The whole field is not annotated (switched off)."))
    _start = time_module.time()
    _fit = consol.fit(field_od, field_vz, field_valid)
    _fit_time = time_module.time() - _start
    field_network, _, _cut = thin.cut(_fit, field_od, field_vz, field_valid, 10.0, Hv=residual_video)
    field_vessels = fitfield.vessels(field_network, residual_video)
    field_statistics = vstats.analyse(field_vessels, field_network, field_od, field_valid, residual_video, fps, um=UM_PER_PX, name=target_folder.name)
    _log, _net = field_network["log"], field_statistics["network"]
    _area = field_valid.sum() * (UM_PER_PX / 1000) ** 2
    print(f"Fit {_fit_time:.0f} s, everything {time_module.time() - _start:.0f} s. Field {_area:.2f} mm²: {len(_fit['export'])} fitted pieces; "
          f"cut at 10 µm: {_cut['n_dropped']} pieces; {len(field_vessels)} vessels, {_log['junctions'] - _log['t_contacts']} junctions, "
          f"{_log['t_contacts']} T-contacts, {_log['crossings'] + _log['contacts']} crossings")
    _speed = _net["speed"]
    print(f"Length {sum(_r['length_mm'] for _r in field_statistics['rows']):.1f} mm ({_net['length_density_mm_mm2']:.1f} mm per mm²); "
          f"speed reportable for {_speed['reportable']} vessels ({_speed['length_share'] * 100:.0f}% of the length), "
          f"median {_speed['median_um_s'] or float('nan'):.0f} µm/s (the frame rate allows up to {_speed['aliasing_limit_um_s']:.0f} µm/s)")
    network_figure(field_od, field_valid, field_network, field_vessels, field_statistics["rows"], f"The whole field: {len(field_vessels)} vessels", 12.0)
    plt.show()
    mo.ui.table(vessel_table(field_statistics["rows"]), selection=None, page_size=20, label="Vessels of the whole field")
    return field_network, field_statistics, field_vessels


if __name__ == "__main__":
    app.run()

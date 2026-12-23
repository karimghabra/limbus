import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="How the live vessel tracker works")


@app.cell(hide_code=True)
def _():
    import os
    import sys
    import time
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image, ImageDraw

    # from a checkout, the package beside this notebook is used; else the installed one
    REPOSITORY = Path(__file__).resolve().parents[1]
    if (REPOSITORY / "limbustrack").is_dir() and str(REPOSITORY) not in sys.path:
        sys.path.insert(0, str(REPOSITORY))

    import limbustrack as lt
    from limbustrack import drawing, pruning, weights
    from limbustrack.assemble import connect
    from limbustrack.confidence import confidence
    from limbustrack.convert import to_graph
    from limbustrack.graph import RefinerNotAvailable
    from limbustrack.replay import SEEN, SIDE, record
    from limbustrack.settings import NET_UM_PER_PX, REACH, PruneSettings, Settings
    from limbustrack.update import to_frame
    return (Image, ImageDraw, NET_UM_PER_PX, Path, PruneSettings, REACH, RefinerNotAvailable, SEEN, SIDE, Settings, confidence, connect, drawing, lt, mo,
            np, os, plt, pruning, record, time, to_frame, to_graph, weights)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # How the live vessel tracker works

    `limbustrack` reads slit-lamp video of the conjunctiva and draws the vessel network while the video plays. This
    notebook runs it once and then opens it up, one step after another. Every picture below comes from that run.

    | § | Step | Try |
    |:---|:---|:---|
    | 1 | **One raw frame** | step through the video |
    | 2 | **Holding the picture still, and averaging** | average more frames, with and without stabilising |
    | 3 | **One step**: what the network sees, and what it answers | walk along a vessel |
    | 4 | **One vessel**, from where it was started to where it ended | pick another one |
    | 5 | **The network growing** | move through time |
    | 6 | **Checks**: drawn lines are looked at again | |
    | 7 | **Pruning**: which lines are not worth keeping | change the price of a line |
    | 8 | **Flow**: which way the blood runs | demand more certainty |
    | 9 | **The graph** and its three kinds of meeting place | look at each place |
    | 10 | **Scoring** against the known truth | pick a vessel width |
    | 11 | **What it cannot do**, and where to go from here | |

    **Words used throughout.** A *pixel* (px) is 3.26 µm of tissue here, so a 20 µm vessel is about 6 px wide. The *average* is the mean of all
    frames so far, each moved back to where the first one was. *Darkness* says how much light a vessel takes away: 0 is tissue without blood, 0.1 is
    about 10 % darker than that, and 0.7 is half as bright. The *network* is two things in this field, so here the trained program is
    the **step network** and the drawn vessels are the **vessel network**.
    """)
    return


@app.cell(hide_code=True)
def _(mo, os):
    recording_box = mo.ui.text(value=os.environ.get("LIMBUSTRACK_RECORDING", "example"), full_width=True,
                               label="Recording: `example` (a synthetic clip with a known vessel network), or a recorder's folder of TIFF frames")
    frames_box = mo.ui.number(10, 5000, step=10, value=int(os.environ.get("LIMBUSTRACK_FRAMES", 300)), label="use at most this many frames")
    device_box = mo.ui.dropdown(["auto", "cpu", "cuda"], value=os.environ.get("LIMBUSTRACK_DEVICE", "auto"), label="run on")
    mo.vstack([mo.md("## 0 · The run"), recording_box, mo.hstack([frames_box, device_box], justify="start")])
    return device_box, frames_box, recording_box


@app.cell(hide_code=True)
def _(lt, mo, recording_box, weights):
    try:
        recording = lt.open_recording(recording_box.value.strip())
        _problem = None
    except (OSError, ValueError) as _e:
        recording, _problem = None, str(_e)
    _gone = weights.missing()
    mo.stop(_problem is not None, mo.callout(mo.md(f"**This recording cannot be opened.** {_problem}"), kind="danger"))
    mo.stop(bool(_gone), mo.callout(mo.md(f"**The trained weights are missing**, so the tracker cannot run: {weights.missing_text()}."), kind="warn"))
    mo.md(f"""
    `{recording.name}`: {len(recording)} frames of {recording.width} × {recording.height} px, {recording.fps:.0f} per second.
    {"Its vessel network is known, because it is synthetic. The clip was picked because it shows a wide vessel, splits, joins and crossings in a small space; it is **not** a measure of accuracy." if recording.truth is not None else "Its true vessel network is not known, so §10 stays empty."}
    """)
    return (recording,)


@app.cell(hide_code=True)
def _(device_box, frames_box, mo, record, recording, time):
    _n = min(len(recording), int(frames_box.value))
    _started = time.time()
    with mo.status.progress_bar(total=_n, title="Tracing", subtitle="seconds on a graphics card, some minutes on a processor", remove_on_exit=True) as _bar:
        replay = record(recording, frames=_n, device=device_box.value, progress=lambda k, n: _bar.update())
    _g = replay.graph.count()
    run_frames = _n
    mo.md(f"""
    Traced in {time.time() - _started:.0f} s on the {"graphics card" if replay.tracker.device.startswith("cuda") else "processor"}. The heads took
    **{len(replay.steps)} steps**, drawn lines were checked **{len(replay.checks)} times**, and {len(replay.tracks)} lines stood at the end. The finished
    vessel network has **{_g["edges"]} edges**, **{_g["bifurcations"]} bifurcations**, **{_g["merges"]} merges**, {_g["undecided_nodes"]} meeting places of
    unknown type and **{_g["crossovers"]} crossovers**.

    The tracker measures time by counting: one call of the step network counts as 1/70 s, about what it takes on an RTX 3080. So the vessel network
    grows here as it would beside a camera, however slow this computer is, and comes out the same when you run it again.
    """)
    return replay, run_frames


@app.cell(hide_code=True)
def _(Image, ImageDraw, drawing, np, replay):
    # what the sections below draw with
    UM = replay.tracker.settings.um_per_px
    MARGIN = replay.tracker.settings.stabiliser.margin                    # (y, x): the average is this much larger than a frame on each side
    _ys, _xs = np.nonzero(replay.image.seen) if replay.image.seen.any() else (np.array([0, 1]), np.array([0, 1]))
    FIELD = (int(_xs.min()), int(_ys.min()), int(_xs.max()) + 1, int(_ys.max()) + 1)
    SCALE = max(1.0, min(3.0, 1000 / (FIELD[2] - FIELD[0])))
    COLOUR = {k: tuple(v) for k, v in drawing.COLOURS.items()}

    def hexed(name):
        return "#%02x%02x%02x" % COLOUR[name]

    def canvas(picture, box=FIELD, scale=SCALE):
        """a part of an 8-bit picture enlarged, a pen for it, and the function from canvas px to its px"""
        x0, y0, x1, y1 = (int(v) for v in box)
        back = Image.new("L", (x1 - x0, y1 - y0), 24)
        back.paste(Image.fromarray(picture), (-x0, -y0))
        back = back.resize((int((x1 - x0) * scale), int((y1 - y0) * scale)), Image.BICUBIC).convert("RGB")
        to = lambda P: [(float((x - x0 + 0.5) * scale), float((y - y0 + 0.5) * scale)) for x, y in np.asarray(P, float).reshape(-1, 2)]
        return back, ImageDraw.Draw(back), to

    def dot(pen, at, r, fill, outline=(10, 12, 16)):
        pen.ellipse((at[0] - r, at[1] - r, at[0] + r, at[1] + r), fill=fill, outline=outline)

    GREY = drawing.grey(replay.image.darkness, replay.image.seen)

    def key(*entries):
        """a line of text that says what the colours mean"""
        chip = lambda c: f'<span style="display:inline-block;width:14px;height:4px;border-radius:2px;outline:1px solid #8888;background:{c};vertical-align:middle;margin-right:6px"></span>'
        return "<small>" + " &nbsp; ".join(chip(hexed(c) if c in COLOUR else c) + t for c, t in entries) + "</small>"
    return FIELD, GREY, MARGIN, SCALE, UM, canvas, dot, hexed, key


@app.cell(hide_code=True)
def _(mo, run_frames):
    frame_slider = mo.ui.slider(0, run_frames - 1, value=min(20, run_frames - 1), show_value=True, full_width=True, label="frame")
    mo.vstack([mo.md(r"""
    ## 1 · One raw frame

    This is what the camera delivers, 59 times a second. A single frame is grainy, so the thinnest vessels are hard to make out, and the eye never holds still:
    the picture drifts and jumps by tens of micrometres. Blinks, fast movements and lost focus spoil some frames altogether.
    """), frame_slider])
    return (frame_slider,)


@app.cell(hide_code=True)
def _(Image, UM, frame_slider, mo, np, recording, replay):
    _f = np.asarray(recording[frame_slider.value], float)
    _p = replay.tracker.placements[frame_slider.value]
    _top = np.quantile(_f[::4, ::4], 0.998)
    _why = dict({"": "used", "moving": "left out: the eye was moving too fast", "blurred": "left out: out of focus", "no match": "left out: it fits nowhere on the picture (a blink, or another place)"})
    _where = f"{_p['dx'] * UM:+.0f} µm sideways, {_p['dy'] * UM:+.0f} µm up or down" if _p["placed"] else "nowhere"
    _scale = max(1, round(1000 / _f.shape[1]))
    _picture = Image.fromarray(np.clip(_f / _top * 235, 0, 255).astype(np.uint8)).resize((_f.shape[1] * _scale, _f.shape[0] * _scale), Image.BICUBIC)
    mo.vstack([mo.image(_picture), mo.md(f"Frame {frame_slider.value}: **{_why[_p['why']]}**. To lie on the first frame it must be moved by {_where}.")])
    return


@app.cell(hide_code=True)
def _(mo, replay):
    average_slider = mo.ui.slider(0, len(replay.pictures) - 1, value=len(replay.pictures) - 1, full_width=True, label="earlier ↔ later")
    mo.vstack([mo.md(r"""
    ## 2 · Holding the picture still, and averaging

    Each frame is compared with the average so far, at every possible shift at once. The shift with the best match says where the eye has
    moved, and the frame is moved back. A small rotation is corrected too. Then the frame is added to the average. A frame
    that matches nowhere, is blurred, or was taken in the middle of a fast movement is left out.

    Averaging N frames makes the grain about √N times weaker. The left picture below shows why the frames must be moved first: without
    that, the vessels smear.
    """), average_slider])
    return (average_slider,)


@app.cell(hide_code=True)
def _(FIELD, Image, MARGIN, average_slider, canvas, drawing, mo, np, recording, replay):
    _p = replay.pictures[average_slider.value]
    _n = _p.frame + 1
    _sum = np.zeros((recording.height, recording.width))
    for _k in range(_n):
        _sum += np.log(np.maximum(np.asarray(recording[_k], float), 1))
    _mean = _sum / _n
    from scipy import ndimage as _ndi
    _dark = _ndi.gaussian_filter(_mean, 40) - _mean
    _whole = np.zeros_like(replay.pictures[0].grey) + 24
    _whole[MARGIN[0]:MARGIN[0] + recording.height, MARGIN[1]:MARGIN[1] + recording.width] = drawing.grey(_dark)
    _scale = min(2.0, 520 / (FIELD[2] - FIELD[0]))
    _left, _right = canvas(_whole, scale=_scale)[0], canvas(_p.grey, scale=_scale)[0]
    mo.vstack([
        mo.hstack([mo.vstack([mo.md(f"**All {_n} frames averaged as they came**"), mo.image(_left)]),
                   mo.vstack([mo.md(f"**{_p.frames} good frames, each moved back first**"), mo.image(_right)])], widths="equal"),
        mo.md(f"After {_p.time:.1f} s of video.")])
    return


@app.cell(hide_code=True)
def _(UM, hexed, mo, np, plt, replay):
    _log = replay.tracker.placements
    _t = np.arange(len(_log)) / replay.tracker.fps
    _fig, _ax = plt.subplots(figsize=(9, 2.6), layout="constrained")
    for _name, _key, _c in (("sideways", "dx", "#257de0"), ("up and down", "dy", "#f47230")):
        _v = np.array([p[_key] if p["placed"] else np.nan for p in _log]) * UM
        _ax.plot(_t, _v, color=_c, lw=1.6, label=_name)
    _out = np.array([not p["kept"] for p in _log])
    if _out.any():
        _ax.plot(_t[_out], np.full(_out.sum(), _ax.get_ylim()[0]), "|", color="#666666", ms=9, label="frame left out")
    _ax.set(xlabel="time (s)", ylabel="eye position (µm)", title="How the eye moved, as the stabiliser found it")
    _ax.spines[["top", "right"]].set_visible(False)
    _ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    _ax.legend(frameon=False, ncols=3, loc="upper left", bbox_to_anchor=(0, -0.28))
    mo.vstack([_fig])
    return


@app.cell(hide_code=True)
def _(mo, np, replay):
    _end = {"free": "it faded", "edge": "it left the view", "join": "another head met it", "joined": "another head met it", "junction": "it reached another vessel", "maxlen": "it got too long"}
    _taken = {}
    for _s in replay.steps:
        _taken[_s.track] = _taken.get(_s.track, 0) + 1
    _by = {t.id: t for t in replay.tracks}
    _most = sorted((i for i in _taken if i in _by), key=lambda i: -_taken[i])[:25]
    vessel_pick = mo.ui.dropdown({f"line {i}: {_taken[i]} steps, {np.median(_by[i].diameter):.0f} µm wide, ended because {_end.get(_by[i].end['kind'], 'it stopped')}": i for i in _most},
                                 value=None if not _most else f"line {_most[0]}: {_taken[_most[0]]} steps, {np.median(_by[_most[0]].diameter):.0f} µm wide, ended because {_end.get(_by[_most[0]].end['kind'], 'it stopped')}",
                                 label="line to follow")
    mo.vstack([mo.md(r"""
    ## 3 · One step: what the step network sees, and what it answers

    A **head** is a point that follows one vessel. At every step it cuts two square patches out of the average, turned so that its own heading
    points to the right: a *fine* one that shows every pixel, and a *wide* one that shows three times as much around it. Both go into the step
    network, which answers:

    - **Which ways does this vessel leave the small circle (8 px) around me?** 64 directions, each with a probability.
    - Am I on a vessel at all? How wide is it? How far am I from its middle?
    - Is there a meeting place nearby? Which way do the red cells run?
    - Has this vessel been drawn already? Each head can see what all heads have drawn.

    The head moves on by about the vessel's radius in the likeliest direction ahead, and shifts towards the middle. Then it asks again.
    """), vessel_pick])
    return (vessel_pick,)


@app.cell(hide_code=True)
def _(mo, replay, vessel_pick):
    mo.stop(vessel_pick.value is None, mo.md("*No line was traced.*"))
    line_steps = replay.steps_of(vessel_pick.value)
    step_slider = mo.ui.slider(0, len(line_steps) - 1, value=len(line_steps) // 2, show_value=True, full_width=True, label="step")
    step_slider
    return line_steps, step_slider


@app.cell(hide_code=True)
def _(REACH, SEEN, SIDE, canvas, dot, hexed, key, line_steps, mo, np, plt, replay, step_slider):
    _s = line_steps[step_slider.value]
    _reach = 78 / _s.zoom
    _box = (_s.at[0] - _reach, _s.at[1] - _reach, _s.at[0] + _reach, _s.at[1] + _reach)
    _scale = 380 / (2 * _reach)
    _img, _pen, _to = canvas(replay.picture_at(_s.time).grey, _box, _scale)
    _before = [q.at for q in line_steps[:step_slider.value + 1]]
    if len(_before) > 1:
        _pen.line(_to(_before), fill=tuple(int(hexed("vessel")[i:i + 2], 16) for i in (1, 3, 5)), width=3)
    _c, _n = np.cos(_s.heading), np.sin(_s.heading)
    for _name, _colour in (("fine", (255, 224, 102)), ("wide", (230, 230, 230))):
        _h = 23.5 * SIDE[_name] / _s.zoom
        _corners = [(_s.at[0] + u * _h * _c - v * _h * _n, _s.at[1] + u * _h * _n + v * _h * _c) for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))]
        _pen.line(_to(_corners), fill=_colour, width=2)
    dot(_pen, _to(_s.at)[0], 5, (255, 255, 255))

    _fig = plt.figure(figsize=(9.6, 5.6), layout="constrained")
    _grid = _fig.add_gridspec(2, 6)
    _titles = dict(darkness="darkness", motion="flicker (red cells)", drawn="drawn already", newest="newest frame")
    if _s.saw is not None:
        for _i, _patch in enumerate(("fine", "wide")):
            for _j, _what in enumerate(SEEN):
                _ax = _fig.add_subplot(_grid[_i, _j])
                _ax.imshow(_s.saw[_i, _j].astype(float), cmap="gray" if _what in ("drawn", "newest") else "gray_r", vmin=0 if _what in ("drawn", "darkness") else None, vmax=1 if _what == "drawn" else None)
                _ax.set_xticks([]), _ax.set_yticks([])
                _ax.set_title(_titles[_what], fontsize=9)
                if _j == 0:
                    _ax.set_ylabel(f"{_patch}: {48 * SIDE[_patch] / _s.zoom * 3.26:.0f} µm", fontsize=9)
                _ax.plot(23.5, 23.5, ".", color="#f47230", ms=6)
    _polar = _fig.add_subplot(_grid[:, 4:], projection="polar")
    _angles = np.arange(64) * 2 * np.pi / 64
    _polar.bar(_angles, _s.answer.prob, width=2 * np.pi / 64 * 0.86, color="#257de0")
    if _s.way is not None:
        _polar.plot([_s.way[0]] * 2, [0, 1], color="#f47230", lw=2)
    _polar.set_theta_direction(-1)
    _polar.set_ylim(0, 1), _polar.set_yticks([0.5, 1.0], ["0.5", "1"], fontsize=7)
    _polar.set_xticks(np.radians([0, 90, 180, 270]), ["ahead", "right", "back", "left"], fontsize=9)
    _polar.set_title(f"a vessel leaves the {REACH / _s.zoom * 3.26:.0f} µm circle here", fontsize=10)
    _a = _s.answer
    _flow = "cannot tell" if abs(_a.along) < 0.5 else ("with the heading" if _a.along > 0 else "against the heading")
    mo.vstack([
        mo.hstack([mo.vstack([mo.image(_img), mo.md(key(("#ffe066", "fine patch"), ("#e6e6e6", "wide patch"), ("vessel", "drawn so far")))]),
                   mo.md(f"""
    | the step network's answer | |
    |:---|:---|
    | on a vessel | {100 * _a.on:.0f} % |
    | lumen diameter | {_a.diameter:.0f} µm |
    | off the middle by | {np.hypot(*_a.offset) * 3.26:.1f} µm |
    | a meeting place near here | {100 * _a.junction:.0f} % |
    | the line is drawn already | {100 * _a.drawn:.0f} % |
    | red cells run | {_flow} |
    | **way taken** | {"none: the head stops" if _s.way is None else f"{np.degrees(_s.way[0]):+.0f}°, with {100 * _s.way[1]:.0f} % certainty"} |
    """)], widths=[1, 1.1]),
        _fig,
        mo.md("The patches are shown as the step network gets them: turned to the heading, and enlarged or reduced so that a wide vessel fills about as much of a patch as a thin one. "
              "It also gets the five frames before the newest, two cleaned versions of each, and the edge of the known area.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4 · One vessel, from start to end

    A head starts from a **seed**: a second, smaller network marks where centrelines probably run, and the best marks are started first. From
    a seed, one head goes each way. Where the step network sees another vessel leave sideways, a new head starts there (a **branch**).

    A head stops when it is unsure for three steps in a row, when it leaves the picture, when it meets the head coming the other way, or when it
    reaches a vessel that is drawn already. In that last case it first tries to walk on in its own direction. If a vessel goes on beyond, the two only **cross**.
    If not, the line ends there, at a possible meeting place.

    The chart shows how sure the head was at each step of the line you picked above.
    """)
    return


@app.cell(hide_code=True)
def _(FIELD, GREY, SCALE, UM, canvas, dot, drawing, hexed, key, line_steps, mo, np, plt, replay, step_slider, vessel_pick):
    _t = next(t for t in replay.tracks if t.id == vessel_pick.value)
    _img, _pen, _to = canvas(GREY)
    for _o in replay.tracks:
        if _o.id != _t.id and len(_o.points) > 1:
            _pen.line(_to(_o.points), fill=(120, 130, 144), width=1)
    _steps = [s for s in line_steps]
    for _p, _q in zip(_steps, _steps[1:]):
        if np.hypot(*(_q.at - _p.at)) < 30:
            _pen.line(_to([_p.at, _q.at]), fill=drawing.ramp(_p.way[1] if _p.way else 0), width=4)
    dot(_pen, _to(_steps[0].at)[0], 6, (255, 255, 255))
    dot(_pen, _to(_steps[step_slider.value].at)[0], 5, (244, 114, 48))
    _sure = np.array([s.way[1] if s.way else 0 for s in _steps])
    _fig, _ax = plt.subplots(figsize=(9, 2.4), layout="constrained")
    _ax.axhspan(0, 0.5, color="#f2f2f2", lw=0)
    _ax.plot(_sure, color="#257de0", lw=1.8)
    _ax.plot(step_slider.value, _sure[step_slider.value], "o", color="#f47230", ms=8)
    _ax.text(0.5, 0.04, "unsure: three of these in a row end the line", fontsize=9, color="#666666")
    _ax.set(xlabel="step", ylabel="certainty of the way taken", ylim=(0, 1.03), xlim=(-0.5, len(_sure) - 0.5))
    _ax.spines[["top", "right"]].set_visible(False)
    mo.vstack([mo.image(_img), mo.md(key(("#54278f", "unsure"), ("#f0f03c", "sure"), ("#788290", "other lines")) + "<small> &nbsp; white dot: where it started, orange dot: the step shown in §3</small>"), _fig,
               mo.md(f"Line {_t.id} is {_t.length() * UM / 1000:.2f} mm long and about {np.median(_t.diameter):.0f} µm wide.")])
    return


@app.cell(hide_code=True)
def _(mo, replay):
    time_slider = mo.ui.slider(0, max(len(replay.updates) - 1, 0), value=len(replay.updates) // 3, full_width=True, label="earlier ↔ later")
    mo.vstack([mo.md(r"""
    ## 5 · The network growing

    Up to 256 questions are put to the step network in one call, so dozens of heads move at once. Each sees at once what the others have drawn. The
    tracing does not wait for a good average. It starts after a few frames, with the widest and darkest vessels, and follows with the
    thin ones as the average clears. About four times a second the current state is reported: this is what the live view draws.
    """), time_slider])
    return (time_slider,)


@app.cell(hide_code=True)
def _(UM, canvas, drawing, key, mo, np, replay, time_slider):
    mo.stop(not replay.updates, mo.md("*Too few frames for a network.*"))
    _u = replay.updates[time_slider.value]
    _img, _, _to = canvas(replay.picture_at(_u.time).grey)
    from PIL import Image as _Image
    _img = _Image.fromarray(drawing.draw_update(_u, np.array(_img), lambda P: np.array(_to(P))))
    _behind = "the first network is still being built" if _u.caught_up_to is None else f"all places are worked through up to the average of {(_u.time - _u.caught_up_to / replay.tracker.fps):.1f} s ago"
    mo.vstack([mo.image(_img), mo.md(key(("vessel", "drawn"), ("fresh", "new or moved in the last 2 s"), ("gone", "taken back"), ("head", "heads at work"))),
               mo.md(f"After **{_u.time:.1f} s**: {_u.length_px() * UM / 1000:.1f} mm of vessel in {len(_u.lines)} lines, {len(_u.heads)} heads at work; {_behind}.")])
    return


@app.cell(hide_code=True)
def _(UM, canvas, dot, GREY, hexed, key, mo, np, plt, replay):
    _P = np.concatenate([c.points for c in replay.checks] or [np.zeros((0, 2))])
    _off = np.concatenate([np.hypot(*c.offset.T) for c in replay.checks] or [np.zeros(0)]) * UM
    _on, _bad = (np.concatenate([getattr(c, a) for c in replay.checks] or [np.zeros(0)]) for a in ("on", "bad"))
    _bad = _bad.astype(bool)
    _img, _pen, _to = canvas(GREY)
    for _p, _o, _b in zip(_to(_P), _off, _bad):
        dot(_pen, _p, 4 if _b else 2, (255, 92, 92) if _b else (255, 224, 102) if _o > 0.3 * UM else (74, 180, 242), None)
    _fig, _ax = plt.subplots(figsize=(9, 2.3), layout="constrained")
    _ax.hist(np.minimum(_off[~_bad], 12), bins=np.arange(0, 12.5, 0.5), color="#257de0", rwidth=0.9)
    _ax.set(xlabel="distance of the drawn line from the middle of the vessel, at a check (µm)", ylabel="points")
    _ax.spines[["top", "right"]].set_visible(False)
    mo.vstack([mo.md(r"""
    ## 6 · Checks

    An early line was drawn on a poor average. So wherever the number of averaged frames has doubled, the drawn lines are looked at again: the step
    network is asked at every third point. The line is moved onto the middle it sees now, by 2 px (6.5 µm) at most per check, and its
    width is renewed. Where two checks in a row find no vessel, the stretch is **taken back**.

    These checks are **local**: each looks at a small patch. Nothing in the tracker yet looks at the whole network at once and asks whether it
    explains the picture.
    """), mo.image(_img), mo.md(key(("vessel", "in place"), ("fresh", "moved"), ("gone", "no vessel seen here"))), _fig,
               mo.md(f"{len(_P)} points were checked; {100 * np.mean(_off[~_bad] > 0.3 * UM) if (~_bad).any() else 0:.0f} % of them were moved, {_bad.sum()} saw no vessel, and {sum(len(p) for _, p in replay.taken_back)} "
                     "points in this run were taken back." + (" That is usual: in runs on a 43 s recording of an eye, 0 to 5 stretches were taken back. Mostly a check confirms a line or nudges it." if not replay.taken_back else ""))])
    return


@app.cell(hide_code=True)
def _(mo):
    price_line = mo.ui.slider(0, 60, step=1, value=5, show_value=True, label="price of a line (px of vessel)")
    price_join = mo.ui.slider(0, 60, step=1, value=5, show_value=True, label="price of each attachment (px)")
    spare_wide = mo.ui.checkbox(value=True, label="do not leave a vessel of 80 µm or wider bare")
    mo.vstack([mo.md(r"""
    ## 7 · Pruning: which lines are not worth keeping

    Not every line is right. For each stretch of about 20 px, rules fitted on synthetic recordings turn what the head
    read there (how sure it was, how wide, how long the line is, what later checks said) into the probability that the stretch is
    right. From those, and from how the line is attached, comes the probability $p$ that the line as a whole is right. A line of length $L$ with nothing attached to it stays only while

    $$(2p-1)\,L \;>\; \text{price of a line} + \text{price of an attachment} \times \text{number of attachments}$$

    so a short doubtful line goes, and a long one stays even when it is not certain. One exception: wide vessels are often traced in several short pieces
    that each look doubtful. Where removing them would leave a vessel of 80 µm or more without any line, the longest piece comes back.

    Pruning is a separate stage that can be switched off (`Settings().change(prune=dict(on=False))`).
    """), mo.hstack([price_line, price_join, spare_wide], justify="start", gap=2)])
    return price_join, price_line, spare_wide


@app.cell(hide_code=True)
def _(GREY, PruneSettings, UM, canvas, confidence, key, mo, np, plt, price_join, price_line, pruning, replay, spare_wide):
    _s = PruneSettings(per_line=price_line.value, per_junction=price_join.value, spare_um=80.0 if spare_wide.value else 0.0)
    _p = pruning.line_probability(replay.tracks, confidence(replay.tracks))
    pruned_away = pruning.lines_to_leave_out(replay.tracks, _s)
    _img, _pen, _to = canvas(GREY)
    for _t in replay.tracks:
        if _t.id not in pruned_away:
            _pen.line(_to(_t.points), fill=(74, 180, 242), width=2)
    for _t in replay.tracks:
        if _t.id in pruned_away:
            _pen.line(_to(_t.points), fill=(255, 92, 92), width=3)
    _fig, _ax = plt.subplots(figsize=(9, 3.2), layout="constrained")
    for _gone, _c, _m, _l in ((False, "#257de0", "o", "stays"), (True, "#d03b3b", "X", "goes")):
        _q = [(t.length() * UM, _p[t.id]) for t in replay.tracks if (t.id in pruned_away) == _gone and t.id in _p]
        if _q:
            _ax.scatter(*zip(*_q), s=34, color=_c, marker=_m, edgecolor="white", lw=0.8, label=f"{_l} ({len(_q)})")
    _L = np.geomspace(2, 400, 200)
    for _n, _style in ((0, "-"), (1, "--")):
        _need = 0.5 + 0.5 * (_s.per_line + _n * _s.per_junction) / _L
        _ax.plot(_L[_need <= 1] * UM, _need[_need <= 1], color="#666666", lw=1.2, ls=_style, label=f"limit with {_n} attachment{'s' if _n != 1 else ''}")
    _ax.set(xscale="log", xlabel="length of the line (µm)", ylabel="probability that it is right", ylim=(-0.03, 1.03), xlim=(3, 1500))
    _ax.spines[["top", "right"]].set_visible(False)
    _ax.legend(frameon=False, fontsize=9, loc="lower right")
    _lost = sum(t.length() for t in replay.tracks if t.id in pruned_away) / max(sum(t.length() for t in replay.tracks), 1e-9)
    mo.vstack([mo.image(_img), mo.md(key(("vessel", "stays"), ("gone", "goes"))), _fig,
               mo.md(f"**{len(pruned_away)} of {len(replay.tracks)} lines go**, {100 * _lost:.1f} % of the traced length. A line below its limit can still stay: because another line hangs on it, or because the same vessel goes on at both its ends.")])
    return (pruned_away,)


@app.cell(hide_code=True)
def _(mo):
    flow_sure = mo.ui.slider(0.5, 0.99, step=0.01, value=0.8, show_value=True, full_width=True, label="give a direction from this probability on")
    mo.vstack([mo.md(r"""
    ## 8 · Flow: which way the blood runs

    At every step the step network also compares the newest frames with one another. Red cells and the plasma gaps between them travel along the vessel, so it can say
    whether they run with the head or against it. One such reading is uncertain, so all readings taken along an edge are combined. How well they agree is
    turned into a probability by a curve fitted on synthetic recordings. Below the limit an edge **keeps no direction**: none is made up.

    Blood does not run in circles. If the arrows ever form a closed loop, the least certain one in it loses its direction.
    """), flow_sure])
    return (flow_sure,)


@app.cell(hide_code=True)
def _(connect, flow_sure, pruned_away, pruning, replay, to_graph):
    # the vessel network again, with the pruning of §7 and the limit of §8
    _s = replay.tracker.settings.change(graph=dict(flow_sure=flow_sure.value))
    _tracks, _crossings = pruning.without(replay.tracks, replay.crossings, pruned_away)
    graph = to_graph(connect(_tracks, _crossings, _s.graph), _tracks, replay.tracker.loop.flow, _s, replay.graph.fps, replay.graph.canvas, replay.graph.frame_offset, replay.graph.provenance)
    return (graph,)


@app.cell(hide_code=True)
def _(FIELD, SCALE, graph, key, lt, mo, np, plt, replay):
    _length = np.array([e.length_px() for e in graph.edges])
    _sure = np.array([max(e.p_a_to_b, 1 - e.p_a_to_b) for e in graph.edges])
    _given = np.array([e.direction == "a_to_b" for e in graph.edges], bool)
    _um = replay.tracker.settings.um_per_px / 1000
    _fig, _ax = plt.subplots(figsize=(9, 2.4), layout="constrained")
    _bins = np.linspace(0.5, 1.0001, 26)
    for _sel, _c, _l in ((_given, "#257de0", "direction given"), (~_given, "#9aa3af", "left open")):
        if _sel.any():
            _ax.hist(_sure[_sel], bins=_bins, weights=_length[_sel] * _um, color=_c, rwidth=0.9, label=_l)
    _ax.set(xlabel="probability of the likelier direction", ylabel="vessel length (mm)")
    _ax.spines[["top", "right"]].set_visible(False)
    _ax.legend(frameon=False, loc="upper left")
    mo.vstack([mo.image(lt.draw(graph, replay.image, by="flow", box=FIELD, scale=SCALE, nodes=False, crossovers=False)),
               mo.md(key(("vessel", "direction known, with arrows"), ("undirected", "not known"))), _fig,
               mo.md(f"**{100 * _length[_given].sum() / max(_length.sum(), 1e-9):.0f} % of the length** has a direction. The step network also estimates the speed of the cells. On synthetic recordings that is off by about 30 % "
                     "for a typical vessel, and it has not been checked on a person, so treat it as an order of magnitude.")])
    return


@app.cell(hide_code=True)
def _(graph, mo):
    _what = {"bifurcation": "a split", "merge": "a join", "undecided": "type not known"}
    _order = {"bifurcation": 0, "merge": 1, "undecided": 3}
    _places = sorted([(_order[n.kind], -(n.confidence or 0), f"{n.kind} {n.id}: {_what[n.kind]}", n.id) for n in graph.nodes]
                     + [(2, -x.angle_deg, f"crossover {x.id}: two vessels pass over one another", x.id) for x in graph.crossovers])
    place_pick = mo.ui.dropdown({label: i for _, _, label, i in _places}, value=_places[0][2] if _places else None, label="place to look at")
    mo.vstack([mo.md(r"""
    ## 9 · The graph, and its three kinds of meeting place

    The finished vessel network is a directed graph. Its **edges** are stretches of vessel that point along the blood flow. The picture is flat but the tissue is
    not, so lines can meet in three ways:

    | place | what happens there | in the graph |
    |:---|:---|:---|
    | **bifurcation** (dot) | one vessel flows in, two flow out: the arterial side | a node |
    | **merge** (square) | two flow in, one flows out: the venous side | a node |
    | **crossover** (cross) | two vessels pass over one another at different depths; no blood is exchanged | *not* a node: both edges run on, and the place is noted on them |

    The type follows from the flow in the three arms. If the flow in one arm is not known, or more than three vessels meet, the place stays **undecided** (ring), with its probabilities.
    Telling a true meeting place from a crossing in a flat picture is the **weakest part** of the tracker.
    """), place_pick])
    return (place_pick,)


@app.cell(hide_code=True)
def _(FIELD, SCALE, graph, key, lt, mo, place_pick, replay):
    _whole = lt.draw(graph, replay.image, box=FIELD, scale=SCALE, arrows=False)
    _n = next((n for n in graph.nodes if n.id == place_pick.value), None)
    _x = next((x for x in graph.crossovers if x.id == place_pick.value), None)
    _at = _n or _x
    if _at is None:
        _side = mo.md("*No meeting place was found.*")
    else:
        _crop = lt.draw(graph, replay.image, box=(_at.x - 45, _at.y - 45, _at.x + 45, _at.y + 45), scale=4.2)
        if _n is not None:
            _rows = "\n".join(f"    | {a.edge} | {a.flow} | {100 * a.p_in:.0f} % | {graph.edge(a.edge).diameter_um:.0f} µm |" for a in _n.arms)
            _p = ", ".join(f"{k.replace('_', ' ')} {100 * v:.0f} %" for k, v in _n.p.items())
            _text = f"""
    **{_n.kind}** {_n.id}{': ' + _n.why if _n.why else ''}

    | edge | blood flows | chance that it flows in | width |
    |:---|:---|:---|:---|
{_rows}

    Probabilities: {_p}.
    """
        else:
            _a, _b = graph.edge(_x.edge_1), graph.edge(_x.edge_2)
            _text = f"""
    **crossover** {_x.id}

    Edge {_a.id} ({_a.diameter_um:.0f} µm wide) and edge {_b.id} ({_b.diameter_um:.0f} µm) cross at {_x.angle_deg:.0f}°. Both run on unbroken. Which of the two lies on top is not read from the picture.
    """
        _side = mo.hstack([mo.image(_crop), mo.md(_text)], widths=[1, 1.2], align="center")
    _c = graph.count()
    mo.vstack([_side, mo.image(_whole), mo.md(key(("bifurcation", f"{_c['bifurcations']} bifurcations (dot)"), ("merge", f"{_c['merges']} merges (square)"), ("undecided", f"{_c['undecided_nodes']} undecided (ring)"), ("crossover", f"{_c['crossovers']} crossovers (cross)"))),
               mo.md("`graph.save(\"network.json\")` writes all of this to one file; `limbustrack/docs/graph-schema.md` says what is in it.")])
    return


@app.cell(hide_code=True)
def _(mo, recording):
    width_pick = mo.ui.dropdown({"all from 10 µm": (10, 1000), "10 to 20 µm": (10, 20), "20 to 40 µm": (20, 40), "40 to 80 µm": (40, 80), "over 80 µm": (80, 1000)}, value="all from 10 µm", label="true vessels of this width")
    mo.vstack([mo.md(r"""
    ## 10 · Scoring against the known truth

    In a synthetic recording the true vessel network is known exactly, so the traced one can be marked like an exam. A true vessel counts as
    **found** where a traced line runs along it, within 3 px plus a quarter of its width. A traced line is **real** where it runs along a true vessel.
    """), width_pick if recording.truth is not None else mo.callout(mo.md("The truth of this recording is not known, so there is nothing to score against."), kind="neutral")])
    return (width_pick,)


@app.cell(hide_code=True)
def _(FIELD, GREY, canvas, graph, key, lt, mo, np, recording, replay, width_pick):
    mo.stop(recording.truth is None)
    from limbustrack.scoring import NEAR, WIDTH_SHARE, _follows
    _truth = recording.truth
    _shift = np.array(graph.frame_offset) - np.array(_truth.frame_offset)
    _lo, _hi = width_pick.value
    _tangents = lambda P: np.gradient(P, axis=0) / (np.linalg.norm(np.gradient(P, axis=0), axis=1, keepdims=True) + 1e-9)
    _Q, _V = np.vstack([e.path for e in graph.edges]), np.vstack([_tangents(e.path) for e in graph.edges])
    _img, _pen, _to = canvas(GREY)
    _x0, _y0, _x1, _y1 = *(_shift + 12), *(_shift + [_truth.canvas["width"] - 13, _truth.canvas["height"] - 13])       # where the truth is known
    _pen.rectangle((*_to([_x0, _y0])[0], *_to([_x1, _y1])[0]), outline=(230, 230, 230))
    _P = [e.path + _shift for e in _truth.edges]
    _real = _follows(_Q, _V, np.vstack(_P), np.vstack([_tangents(p) for p in _P]), reach_q=NEAR + WIDTH_SHARE * np.concatenate([2 * e.radius_px for e in _truth.edges])) >= 0
    _real |= (_Q[:, 0] < _x0) | (_Q[:, 1] < _y0) | (_Q[:, 0] > _x1) | (_Q[:, 1] > _y1)

    def _draw(P, good, colours, width):
        for a in range(0, len(P) - 1, 2):
            b = min(a + 3, len(P))
            c = colours[0] if good[a] else colours[1]
            if c is not None:
                _pen.line(_to(P[a:b]), fill=c, width=width)

    for _e, _p in zip(_truth.edges, _P):
        if _lo <= _e.diameter_um < _hi:
            _good = _follows(_p, _tangents(_p), _Q, _V, reach_p=NEAR + WIDTH_SHARE * 2 * _e.radius_px) >= 0
            _draw(_p, _good, ((74, 180, 242), (255, 92, 92)), 4)
    _k = 0
    for _e in graph.edges:
        _draw(_e.path, _real[_k:_k + len(_e.path)], (None, (255, 224, 102)), 3)
        _k += len(_e.path)
    _s = lt.score(graph, _truth, replay.image)
    mo.vstack([mo.image(_img), mo.md(key(("vessel", "true vessel, found"), ("gone", "true vessel, missed"), ("fresh", "traced where no vessel is"))),
               mo.md("The truth is known inside the first frame, and only what lies inside the thin white box is scored. _In one line_ is the share of a long vessel that its longest single line covers.\n\n"
                     + "| | share | of |\n|:---|:---|:---|\n" + "\n".join(f"| {n.replace('um', 'µm')} | {'–' if v is None or not np.isfinite(v) else f'{100 * v:.0f} %'} | {w} |" for n, v, w in _s.table()))])
    return


@app.cell(hide_code=True)
def _(RefinerNotAvailable, graph, lt, mo, replay):
    try:
        lt.refine(graph, replay.image)
        _refined = "A refining step is installed."
    except RefinerNotAvailable as _e:
        _refined = f"`lt.refine(graph, image)` answers today: *{_e}*"
    mo.md(f"""
    ## 11 · What it cannot do, and where to go from here

    - **Wide vessels can be drawn in several pieces.** The tracker often follows one wide vessel with several short lines. On one real
      recording a 140 µm vein came out broken; putting pieces back (§7) closes many of the gaps, not all.
    - **The type of a meeting place is weak.** Look at the last rows of the table in §10, and at `docs/specification.md` for recordings the tracker never learned from.
    - **Thin vessels are missed more often** than wide ones, and those under 10 µm are not aimed at.
    - **After a line is drawn it is only checked locally** (§6). A step that refines the whole vessel network at once, so that it explains the picture best, has a place in the
      package but does not exist yet. {_refined}
    - **One view at a time.** When the eye moves on to another part of the conjunctiva, the new frames fit nowhere and are left out.
    - **It learned from synthetic recordings only**, and so are all scores. On recordings of people there is no exact truth to compare with.

    **Next:** `limbustrack track FOLDER` and `limbustrack live FOLDER` on the command line, `limbustrack/README.md` for use from Python, and `limbustrack/docs/specification.md` for speed and accuracy.
    To open this notebook on a recording of your own: `LIMBUSTRACK_RECORDING=FOLDER marimo run notebooks/vessel_tracker.py`.
    """)
    return


if __name__ == "__main__":
    app.run()

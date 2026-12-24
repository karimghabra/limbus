"""The acquisition over a whole recording, as measured on the reference strips (parameter set V3).

What the camera sees move is the tissue against the instrument (eye, head and microscope together): between fast
events the path is not a random walk but a tremor near 10 Hz, mostly along the strip, on a slow drift; fast events
(microsaccades and saccades) come about twice a second, and nearly half of those that follow another within half a
second go back (the eye re-fixates); no recording holds a blink. The focal plane holds for seconds and then leaves the vessels
for seconds. Measured on three recordings of 43 s, 20 s
and 5 s, all 59 frames/s, 3.26 µm per pixel; the same code measures the twin's bursts.

camera_path(NF, fps, rng, **cfg)   the pose per frame (the keys of rawcam.camera_path, plus per-frame flags)
focus_path(NF, fps, base_um, rng, **cfg)   the focal depth per frame (µm below the surface)
"""
import math
import numpy as np

# Power of the frame-to-frame step (px^2 per frame^2 per axis at 59.03 frames/s, 3.26 µm/px) against frequency,
# within fixations (the frames between fast events), pooled over the three strips (93 windows of 32 frames, Hann;
# white noise of variance v reads v in every bin). x is the strip's long side. The tremor is the peak at 9-11 Hz in x.
PSD_HZ = (0.00, 1.84, 3.69, 5.53, 7.38, 9.22, 11.07, 12.91, 14.76, 16.60, 18.45, 20.29, 22.14, 23.98, 25.83, 27.67, 29.52)
PSD_X = (5.02, 12.92, 11.14, 4.98, 12.84, 37.42, 37.45, 8.43, 1.29, 0.67, 0.74, 0.55, 0.50, 0.52, 0.60, 0.89, 1.48)
PSD_Y = (2.69, 6.40, 7.44, 8.51, 10.21, 10.31, 7.55, 3.12, 1.68, 2.75, 4.72, 1.49, 0.77, 0.88, 0.80, 3.28, 7.90)
PSD_FPS = 59.03

MOTION_DEFAULT = dict(
    tremor_gain=1.0,               # amplitude of the in-fixation motion relative to the measured spectrum
    tremor_hz_scale=1.0,           # stretches the spectrum's frequency axis (the tremor's rate, 10 Hz at 1)
    drift_px_s=22.0,               # steady drift of the field (px/s at 3.26 µm/px): the strips drift 11-24 px/s net
    drift_wander_px_s=46.0,        # slow wander of the drift velocity, SD per axis (px/s) ...
    drift_tau_s=0.7,               # ... and its correlation time; with the spectrum: RMS displacement 36-43 px after
                                   # 0.5 s, 49-77 px after 1 s within a fixation (recordings)
    event_gap_s=(0.34, 0.95),      # time between fast events: log-normal median (s) and log SD (measured median
                                   # 0.34 s, 10 % under 0.08 s, 90 % under 1.0 s: 1.9 events/s over 68 s)
    event_px=(24.0, 0.72),         # their amplitude: log-normal median (px) and log SD (10 % under 11 px, half
                                   # under 28 px, 90 % under 75-82 px, the largest 150-230 px)
    event_max_px=230.0,
    event_ms=(21.0, 0.035),        # an event's duration: ms, and ms per px of amplitude (ASSUMED: the main sequence of
                                   # saccades, 21 ms + 2.2 ms per degree; the recordings show 1-2 frames per event)
    saccade_gain=1.0, microsaccade_gain=1.0,   # amplitude factors of events from / under saccade_px (0 removes them)
    scale=1.0,                     # the path in pixels this many times finer than 3.26 µm/px
    oversample=4,                  # samples of the path per frame (the renderer follows them within an exposure)
    exposure_frac=0.95,            # the exposure's share of the frame period in the recordings the spectrum is from
    return_within_s=0.5,           # an event that follows one of at least 15 px within this time ...
    p_return=0.44,                 # ... goes back with this probability (measured 0.44), by return_ratio of it,
    return_ratio=(0.76, 0.3),      #     log-normal median and log SD (measured median 0.76)
    p_same=0.30,                   # ... or goes on the same way (measured 0.30); else any direction
    horizontal_bias=0.72,          # share of events within 45 degrees of the strip's long side (measured 0.67-0.77)
    saccade_px=15.0,               # events from this amplitude are listed as saccades, smaller ones as microsaccades
    bound_px=300.0,                # beyond this from the centre events turn back to it and the drift reverses (the
                                   # recordings roam 150 px in 5 s, 470-550 px in 20 s, 780 px in 43 s)
    reach_px=None,                 # the path is held softly within this distance of the centre (the tissue's margin)
    roll_deg=0.3, roll_tau_s=8.0,  # slow head roll (not measurable on the strips beyond: under 1 degree in 5 s)
    reach_xy=None,                 # (x, y): as reach_px, per axis (a patient with more tissue along the strip)
    big_shifts=None,               # large gaze shifts within a burst: not drawn (each field is its own fixation)
    blink_rate_per_min=0.0,        # the recordings hold no blink in 76 s; a rate is a choice (rawcam.CAMERA_DEFAULT: 14)
    blink_duration_s=0.3, bell_px=100.0, landing_px=8.0, lid_margin_um=600.0, first_blink_s=None,
)



def _spectrum_noise(n, fps, rng, psd, gain, hz_scale, oversample=1, exposure_frac=0.95):
    """A Gaussian series of n * oversample steps of the path, sampled oversample times per frame, such that the steps
    a recording shows (differences between the exposure-averaged positions of successive frames) have the measured
    power: below half the frame rate the table is undone for the differencing over a frame and the averaging over
    the exposure; above it nothing was measured and nothing is drawn."""
    N = n * oversample
    fs = fps * oversample
    m = int(2 ** math.ceil(math.log2(max(N + 64 * oversample, 128))))
    f = np.fft.rfftfreq(m, 1.0 / fs)
    p = np.interp(f / hz_scale, PSD_HZ, psd, right=0.0)
    p[0] = 0.0                                                  # the mean step is the drift's
    p[f > 0.5 * fps] = 0.0
    x = np.pi * np.minimum(f, 0.5 * fps) / fps
    undo = np.where(x > 1e-9, x / np.sin(np.maximum(x, 1e-9)), 1.0) / np.sinc(np.minimum(f, 0.5 * fps) * exposure_frac / fps)
    # the table is the step's power at PSD_FPS; the same velocity sampled at another rate has power p * PSD_FPS / rate,
    # and a step of the finer series is 1 / oversample of a frame's
    amp = np.sqrt(p * PSD_FPS / fps * oversample) * undo / oversample
    z = np.fft.rfft(rng.standard_normal(m))
    v = np.fft.irfft(z * amp, m)[32 * oversample:32 * oversample + N]
    return gain * v


def _profile(tau):
    """A fast event's displacement against time, 0 to 1 (minimum jerk)."""
    tau = np.clip(tau, 0.0, 1.0)
    return tau ** 3 * (10.0 - 15.0 * tau + 6.0 * tau ** 2)


def camera_path(NF, fps, rng, **cfg):
    """Per-frame pose of the tissue in camera pixels and the lid: the keys of rawcam.camera_path (dx, dy, rotation,
    blink, lid_angle, saccades, microsaccades, blink_starts, config: the pose when each exposure opens), and
      fine        the same path `oversample` times per frame (dict oversample, dx, dy, rotation), which the renderer
                  follows within an exposure (twin.FineMotion): a saccade starts and ends inside a frame;
      event_px    per frame, what fast events move the image while the frame is exposed and read out;
      in_saccade, in_microsaccade   per frame, whether its interval holds part of such an event;
      events      the list of fast events (time, amplitude, direction, duration, kind).
    Amounts in px are at 3.26 µm/px; scale=k gives the path in pixels k times finer."""
    c = dict(MOTION_DEFAULT, **cfg)
    os_ = int(c["oversample"])
    N = NF * os_
    fs = fps * os_
    t = np.arange(N) / fs
    # 1. within fixations: the measured spectrum (the tremor and what is broadband), per axis
    vx = _spectrum_noise(NF, fps, rng, PSD_X, c["tremor_gain"], c["tremor_hz_scale"], os_, c["exposure_frac"])
    vy = _spectrum_noise(NF, fps, rng, PSD_Y, c["tremor_gain"], c["tremor_hz_scale"], os_, c["exposure_frac"])
    # 2. the slow drift: a steady velocity in one direction (half the recordings along the strip) and a slow wander
    ang = rng.uniform(0, 2 * np.pi)
    if rng.random() < 0.5:
        ang = rng.choice([0.0, np.pi]) + rng.normal(0, 0.5)
    d0 = c["drift_px_s"] * np.array([math.cos(ang), math.sin(ang)])
    a = math.exp(-1.0 / (c["drift_tau_s"] * fs))
    w = np.zeros((N, 2))
    w[0] = rng.normal(0, c["drift_wander_px_s"], 2)
    e = rng.normal(0, c["drift_wander_px_s"] * math.sqrt(1 - a * a), (N, 2))
    for k in range(1, N):
        w[k] = a * w[k - 1] + e[k]
    # 3. fast events: a renewal process; an event soon after another often goes back (the eye re-fixates)
    gm, gs = c["event_gap_s"]
    am, as_ = c["event_px"]
    times = []
    tk = float(np.exp(rng.normal(math.log(gm), gs))) * rng.uniform(0, 1)
    while tk < t[-1] and (gm > 0):
        times.append(tk)
        tk += float(np.exp(rng.normal(math.log(gm), gs)))
    by_step = {}
    for te in times:
        k = int(np.searchsorted(t, te))
        if 1 <= k < N:
            by_step.setdefault(k, []).append(te)
    base = np.zeros(2)
    jump = np.zeros((N, 2))
    x = np.zeros((N, 2))
    centre_of = np.zeros((N, 2))
    bound = c["bound_px"]
    if c.get("big_shifts") not in (None, False):
        raise ValueError("large gaze shifts within a burst are not drawn: record each field as its own fixation")
    events, prev, sign = [], None, 1.0
    for k in range(1, N):
        pos = x[k - 1] - centre_of[k - 1]
        far = np.linalg.norm(pos) > bound
        if far and float((d0 * sign) @ pos) > 0:                  # drifting further out: the drift turns round
            sign = -sign
        base = base + np.array([vx[k], vy[k]]) + (d0 * sign + w[k]) / fs
        for te in by_step.get(k, ()):
            amp = float(np.exp(rng.normal(math.log(am), as_)))
            u = rng.random()
            soon = prev is not None and prev["amp"] >= 15.0 and te - prev["t"] < c["return_within_s"]
            if far:                                               # a corrective event, towards the centre
                direction = math.atan2(-pos[1], -pos[0]) + rng.normal(0, 0.5); kind = "corrective"
                amp = max(amp, 0.35 * float(np.linalg.norm(pos)))
            elif soon and u < c["p_return"]:
                amp = prev["amp"] * float(np.exp(rng.normal(math.log(c["return_ratio"][0]), c["return_ratio"][1])))
                direction = prev["ang"] + np.pi + rng.normal(0, 0.35); kind = "return"
            elif soon and u < c["p_return"] + c["p_same"]:
                direction = prev["ang"] + rng.normal(0, 0.35); kind = "onward"
            elif rng.random() < 2.0 * c["horizontal_bias"] - 1.0:
                direction = rng.choice([0.0, np.pi]) + rng.uniform(-np.pi / 4, np.pi / 4); kind = "free"
            else:
                direction = rng.uniform(0, 2 * np.pi); kind = "free"
            amp = min(amp, c["event_max_px"])
            amp *= c["saccade_gain"] if amp >= c["saccade_px"] else c["microsaccade_gain"]
            if amp <= 0:
                continue
            dur = (c["event_ms"][0] + c["event_ms"][1] * amp) * 1e-3
            jump += amp * np.array([math.cos(direction), math.sin(direction)])[None, :] * _profile((t - te) / dur)[:, None]
            prev = dict(t=te, amp=amp, ang=float(direction))
            events.append(dict(time_s=float(te), frame=int(k // os_), amplitude_px=amp, direction_rad=float(direction), duration_s=float(dur), kind=kind))
        x[k] = base + jump[k]
    from . import hsnet, rawcam
    roll = math.radians(c["roll_deg"]) * hsnet.Features(rng, c["roll_tau_s"], n=48)(t)
    roll -= roll[0]
    # blinks, as rawcam.camera_path: the eye rolls up under the closing lid and lands back with an error
    blink = np.zeros(N); starts = []
    lid_angle = rng.uniform(-0.35, 0.35)
    up = np.array([math.sin(lid_angle), -math.cos(lid_angle)])
    land = np.zeros((N, 2))
    rate = c["blink_rate_per_min"]
    if c["first_blink_s"] is not None or rate > 0:
        tb = c["first_blink_s"] if c["first_blink_s"] is not None else rng.exponential(60.0 / rate)
        while tb < t[-1] + 1e-9:
            ph = (t - tb) / c["blink_duration_s"]
            on = (ph >= 0) & (ph <= 1)
            blink[on] = np.maximum(blink[on], rawcam._blink_closing(ph[on]))
            starts.append(int(np.searchsorted(t, tb)) // os_)
            land[int(np.searchsorted(t, tb + c["blink_duration_s"])):] += rng.normal(0, c["landing_px"], 2)
            if rate <= 0:
                break
            tb += c["blink_duration_s"] + rng.exponential(60.0 / rate)
    bell = blink[:, None] * c["bell_px"] * (-up)[None, :]
    d = x + land + bell
    if c.get("reach_xy"):                                         # held softly inside the tissue's margin, per axis
        for ax_, R in enumerate(c["reach_xy"]):
            R = float(R); r = np.abs(d[:, ax_])
            d[:, ax_] = np.sign(d[:, ax_]) * np.where(r > 0.8 * R, 0.8 * R + 0.2 * R * np.tanh((r - 0.8 * R) / (0.2 * R)), r)
    elif c.get("reach_px"):                                       # held softly inside the tissue's margin
        R = float(c["reach_px"])
        r = np.linalg.norm(d, axis=1)
        d = d * (np.where(r > 0.5 * R, (0.5 * R + 0.5 * R * np.tanh((r - 0.5 * R) / (0.5 * R))) / np.maximum(r, 1e-9), 1.0))[:, None]
    sc = float(c["scale"])
    d = d * sc
    jf = np.linalg.norm(np.diff(jump, axis=0, append=jump[-1:]), axis=1) * sc      # what fast events move per fine step
    ev_px = jf.reshape(NF, os_).sum(1)
    big = np.zeros(NF, bool); small = np.zeros(NF, bool)
    for ev in events:
        k0 = int(math.floor(ev["time_s"] * fps)); k1 = int(math.floor((ev["time_s"] + ev["duration_s"]) * fps))
        (big if ev["amplitude_px"] >= c["saccade_px"] else small)[max(k0, 0):min(k1, NF - 1) + 1] = True
        ev["amplitude_px"] *= sc
    in_shift = np.zeros(NF, bool); field = np.zeros(NF, int); shifts = []          # no field shifts within a burst
    events.sort(key=lambda e_: e_["time_s"])
    return dict(dx=d[::os_, 0].copy(), dy=d[::os_, 1].copy(), rotation=roll[::os_].copy(), blink=blink[::os_].copy(), lid_angle=lid_angle,
                saccades=np.array(sorted({e_["frame"] for e_ in events if e_["amplitude_px"] >= c["saccade_px"] * sc}), int),
                microsaccades=np.array(sorted({e_["frame"] for e_ in events if e_["amplitude_px"] < c["saccade_px"] * sc}), int),
                blink_starts=np.array(starts, int), config=c, event_px=ev_px, in_saccade=big, in_microsaccade=small, events=events,
                in_field_shift=in_shift, field=field, field_shifts=shifts,
                fine=dict(oversample=os_, dx=d[:, 0].copy(), dy=d[:, 1].copy(), rotation=roll))


# The focal plane over a recording. What was measured: the energy of fine detail (1.5-3 px band of the log frame, noise
# floor removed, per 120 px block relative to the block's own 90th percentile) holds near its best for 2 to 5 s at a
# time; in a 43 s recording it stays within 0.4-0.7 throughout, in a 20 s one it is under a quarter for 60 % of the
# frames (two spells of 4.5 and 3 s far out of focus, entered and left in 0.2-0.5 s), in a 5 s one it holds.
# A recording therefore draws how steady its focus is. The path: a slow drift (smooth, SD drift_um over drift_tau_s), a
# breathing and a cardiac wobble, and "holds": the focal plane rests at a level for hold_s (log-uniform) and moves
# to the next in move_s; a level is either in the vessels (within in_um of the best focus) or, with probability
# p_out, out of them by out_um (uniform, either side).
FOCUS_DEFAULT = dict(drift_um=18.0, drift_tau_s=6.0, breath_um=6.0, breath_hz=0.25, pulse_um=2.0, pulse_hz=1.1,
                     hold_s=(1.5, 6.0), move_s=(0.2, 0.6), in_um=25.0, p_out=0.3, out_um=(160.0, 380.0), start_in=None)


def draw_focus_out(rng):
    """A recording's share of focus holds that are out of the vessels: of the three strips two hold their focus (0) and one
    is out for most of its length. Drawn as: 0 for half the recordings, 0.25 for three in ten, 0.55 for one in five."""
    u = rng.random()
    return 0.0 if u < 0.5 else 0.25 if u < 0.8 else 0.55


def focus_path(NF, fps, base_um, rng, **cfg):
    c = dict(FOCUS_DEFAULT, **cfg)
    from . import hsnet
    t = np.arange(NF) / fps
    out = c["drift_um"] * hsnet.Features(rng, c["drift_tau_s"] / 2.0, n=48)(t)
    for amp, hz in ((c["breath_um"], c["breath_hz"]), (c["pulse_um"], c["pulse_hz"])):
        if amp > 0:
            out = out + amp * np.sin(2 * np.pi * hz * t * (1 + 0.05 * rng.normal()) + rng.uniform(0, 2 * np.pi))
    # the holds
    level = np.zeros(NF)
    def draw_level(first=False):
        go_out = (rng.random() < c["p_out"]) if (not first or c["start_in"] is None) else (not c["start_in"])
        if go_out:
            return float(rng.uniform(*c["out_um"]) * rng.choice([-1.0, 1.0])), True
        return float(rng.normal(0, c["in_um"])), False
    cur, is_out = draw_level(True)
    tk = 0.0
    holds = []
    while tk < t[-1] + 1e-9:
        dur = float(np.exp(rng.uniform(math.log(c["hold_s"][0]), math.log(c["hold_s"][1]))))
        if tk == 0.0:
            dur *= rng.uniform(0.3, 1.0)
        nxt, nxt_out = draw_level()
        mv = float(rng.uniform(*c["move_s"]))
        s_ = np.clip((t - (tk + dur)) / mv, 0, 1)
        ramp = 0.5 * (1 - np.cos(np.pi * s_))                    # from this level to the next
        on = t >= tk
        level[on] = cur + (nxt - cur) * ramp[on]
        holds.append(dict(start_s=tk, hold_s=dur, level_um=cur, out_of_focus=bool(is_out)))
        tk += dur + mv
        cur, is_out = nxt, nxt_out
    return np.maximum(base_um + out + level, 0.0), holds

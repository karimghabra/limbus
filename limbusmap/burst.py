"""One burst, end to end, each step in its own process under a memory cap and a time limit:

    scan      every frame read once: sharpness per block, eye motion, brightness            -> scan.npz
    plan      the in-focus span (up to 20 s), the reference frame, tiles and chunks          -> plan.json
    raw       the span's raw frames as one array on local disk                               -> raw.npy (removed at the end)
    patches   each tile x chunk through the repository's preprocessing (notebooks/foundation.py: glint gating,
              stabilisation with cubic resampling), two at a time                            -> patches/ (removed at the end)
    merge     the patches into one field: mean optical density, residual-variance map, residual video
                                                                                             -> field/, merge.json
    steps     (keep_steps) the preprocessing's intermediate fields for a look: raw and stabilised frame, gating
              timeline, mean optical density, residual variance (steps.py)                   -> steps/
    fit       consolidated network, continuity through crossings, junction / crossing / T-contact typing, 10 um cut,
              flow direction                                                                 -> fit/, fit.json
    stats     per-vessel statistics with the corrected speed estimator                       -> stats/
    annotate  (optional, per learned annotator: annotators.py) the learned tracker's network from the fit's seeds,
              learned diameter and provisional heat-map junctions, then its statistics       -> annotators/<name>/
    video     (optional) annotated playback                                                  -> <name>.mp4

A step is skipped when its output exists, so an interrupted run continues where it stopped. A step that fails or is
stopped leaves a record of why in its json, and the burst is reported as such; the session carries on.

Ported from the whole-field playback prototype (burst.py): same steps, caps and retry rule; paths and platform
details changed so it runs from the repository on Linux and Windows."""
import sys, os, json, subprocess, time, shutil
from concurrent.futures import ThreadPoolExecutor
from .sysutil import tree_rss_gb, LINUX

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEPS = ["scan", "plan", "raw", "patches", "merge", "fit", "stats", "video"]
THREADS = int(os.environ.get("LIMBUSMAP_THREADS", "6"))      # thread budget of the whole run
PEAKS = {}                                                   # log file -> step -> peak resident memory of one process of that step, GB


def _env(threads):
    e = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""), MPLBACKEND="Agg", OPENCV_LOG_LEVEL="ERROR",
             PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): e[k] = str(threads)
    return e


def _cores(lo, n):
    """a taskset core list on Linux (keeps parallel steps off each other's cores); nothing elsewhere"""
    if not LINUX or not shutil.which("taskset"): return None
    k = os.cpu_count() or 1; return ",".join(str((lo + i) % k) for i in range(n))


def run(mod, args, log, threads=2, cores=None, cap_gb=3.0, timeout_s=3600, extra_env=None):
    """Run `python -m limbusmap.<mod> args`. It is stopped when its resident memory passes cap_gb or it runs longer
    than timeout_s. Returns the exit code, or "memory" / "time" when it was stopped."""
    cmd = [sys.executable, "-m", "limbusmap." + mod] + [str(a) for a in args]
    if cores: cmd = ["taskset", "-c", cores] + cmd
    env = _env(threads); env.update(extra_env or {})
    with open(log, "a") as f:
        f.write("$ " + " ".join(cmd) + "\n"); f.flush(); t0 = time.time()
        pr = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
        peak = 0.0; last = time.time()
        while pr.poll() is None:
            time.sleep(1.0); g = tree_rss_gb(pr.pid); peak = max(peak, g)
            now = time.time()
            if now - last > 10.0: t0 += now - last - 1.0          # the run was suspended (the recorder pauses it while it captures): not the step's time
            last = now
            why = "memory" if g > cap_gb else "time" if time.time() - t0 > timeout_s else None
            if why:
                pr.kill(); pr.wait(); f.write(f"STOPPED: {why} (cap {cap_gb} GB, {timeout_s} s)\n"); return why
        f.write(f"# {mod}: {time.time() - t0:.0f} s, peak {peak:.2f} GB\n")
        PEAKS.setdefault(log, {}); PEAKS[log][mod] = round(max(PEAKS[log].get(mod, 0.0), peak), 2)
        return pr.returncode


def _rm(p):
    if os.path.isdir(p): shutil.rmtree(p, ignore_errors=True)
    elif os.path.exists(p): os.remove(p)


def process(burst_dir, d, video=False, keep=False, upto="stats", log_fn=print, keep_steps=False, annotators=None, models=None, device=None):
    """Run burst_dir (a recorder burst folder) through the steps into folder d. Returns a summary dict.
    annotators: the learned annotators (annotators.py) to annotate the burst with as well, each into
    d/annotators/<name>/ beside the non-learning result; models: the folder of their weights; device: auto | cpu | cuda.
    keep_steps: every intermediate field and graph is also kept in d/steps/ (steps.py). A burst fitted earlier without
    them is fitted again while its residual video is still there; otherwise its preprocessing steps are made from what
    is left and the rest is reported as not kept (limbusmap --redo processes it again from its frames)."""
    name = os.path.basename(os.path.normpath(burst_dir)); name = name[len("burst_"):] if name.startswith("burst_") else name
    os.makedirs(d, exist_ok=True); log = os.path.join(d, "log.txt"); t0 = time.time(); times = {}
    todo = STEPS[:STEPS.index(upto) + 1] + (["video"] if video and upto != "video" else [])
    if not video and "video" in todo and upto != "video": todo.remove("video")

    def timed(step, fn):
        t = time.time(); r = fn(); times[step] = round(time.time() - t, 1); return r
    J = lambda f: json.load(open(os.path.join(d, f))) if os.path.exists(os.path.join(d, f)) else {}

    if not os.path.exists(f"{d}/scan.npz"): timed("scan", lambda: run("scan", [burst_dir, f"{d}/scan.npz"], log, threads=2, cap_gb=2.0, timeout_s=1800))
    if not os.path.exists(f"{d}/scan.npz"): return dict(name=name, ok=False, why="the frames could not be read (scan failed; see log.txt)", t_s=time.time() - t0)
    if not os.path.exists(f"{d}/plan.json"): run("plan", [f"{d}/scan.npz", f"{d}/plan.json"], log, threads=1, cap_gb=1.0, timeout_s=300)
    plan = J("plan.json")
    if not plan.get("ok"): return dict(name=name, ok=False, why="not processed: " + str(plan.get("why", "no plan")), t_s=time.time() - t0, plan=plan)
    s0, s1 = plan["span"]
    log_fn(f"  {name}: span {s0}-{s1} ({plan['span_s']:.1f} s at {plan['fps']:.0f} fps), {len(plan['tiles'])} tiles x {len(plan['chunks'])} chunks, "
           f"{100 * plan['sharp_share']:.0f}% of the span in focus")

    have_field = os.path.exists(f"{d}/field/maps.npz")
    if "raw" in todo and not have_field and not os.path.exists(f"{d}/raw.npy"):
        timed("raw", lambda: run("cache_raw", [burst_dir, s0, s1, f"{d}/raw.npy"], log, threads=1, cap_gb=1.0, timeout_s=1800))

    def patches():
        jobs = []
        for ci, (c0, c1) in enumerate(plan["chunks"]):
            for ti, tile in enumerate(plan["tiles"]):
                pd = f"{d}/patches/c{ci}_t{ti:02d}"
                if not os.path.exists(pd + "/meta.json"): jobs.append([f"{d}/raw.npy", ",".join(str(v) for v in tile), f"{c0 - s0},{c1 - s0}", plan["fps"], pd])
        nslot = max(1, THREADS // 3); big = []                   # a patch of 400 frames takes up to 2.2 GB: two at a time

        def work(k):
            for j in jobs[k::nslot]:
                if run("patch", j, log, threads=2, cores=_cores(3 * k, 3), cap_gb=2.8, timeout_s=900, extra_env=dict(FND_WORKERS="2")) == "memory": big.append(j)
        with ThreadPoolExecutor(nslot) as ex: list(ex.map(work, range(nslot)))
        for j in big:                                            # a tile with many fixations can need more: once more, alone
            _rm(j[-1])
            if run("patch", j, log, threads=THREADS, cap_gb=5.0, timeout_s=1500, extra_env=dict(FND_WORKERS=str(THREADS))) is not None and not os.path.exists(j[-1] + "/meta.json"):
                _rm(j[-1]); os.makedirs(j[-1]); json.dump(dict(ok=False, error="stopped at the memory cap (5 GB for one tile)"), open(j[-1] + "/meta.json", "w"))

    def merge():
        for f in ("fit", "fit.json", "merge.json", "stats", "annotators"): _rm(f"{d}/{f}")      # a new field: the fit made on the old one goes
        run("tiles", [d], log, threads=4, cap_gb=4.0, timeout_s=1800)
        return J("merge.json") or dict(ok=False, patches=0)

    score = lambda m: m.get("valid_px", 0) * m.get("frames_fitted", 0)
    if "patches" in todo and not have_field: timed("patches", patches)
    if "merge" in todo and not os.path.exists(f"{d}/merge.json"):
        t = time.time(); mj = merge(); planned = len(plan["chunks"]) * len(plan["tiles"])
        # the eye roamed: the preprocessing breaks down on long chunks, or the tiles hang on frames that show different
        # tissue. Chunks of about 100 frames are tried once, and the run with the larger field x fitted frames is kept.
        if mj.get("patches", 0) < 0.6 * planned and max(c1 - c0 for c0, c1 in plan["chunks"]) > 120 and not plan.get("retry"):
            import numpy as np
            first = f"{d}/try1"; _rm(first); os.makedirs(first)
            for f in ("patches", "field", "merge.json", "plan.json"):
                if os.path.exists(f"{d}/{f}"): shutil.move(f"{d}/{f}", f"{first}/{f}")
            n = int(np.ceil((s1 - s0) / 100)); cb = np.round(np.linspace(s0, s1, n + 1)).astype(int)
            plan = dict(plan, chunks=[[int(a), int(b)] for a, b in zip(cb[:-1], cb[1:])], retry=True, first_try=dict(chunks=plan["chunks"], placed=mj.get("patches", 0), planned=planned, score=score(mj)))
            json.dump(plan, open(f"{d}/plan.json", "w"), indent=1); patches(); m2 = merge()
            if score(m2) < score(mj):                            # the first try was better after all
                for f in ("patches", "field", "merge.json"): _rm(f"{d}/{f}")
                for f in ("patches", "field", "merge.json"):
                    if os.path.exists(f"{first}/{f}"): shutil.move(f"{first}/{f}", f"{d}/{f}")
                plan = dict(json.load(open(first + "/plan.json")), retry=True, second_try=dict(chunks=plan["chunks"], placed=m2.get("patches", 0), score=score(m2)))
                json.dump(plan, open(f"{d}/plan.json", "w"), indent=1)
            _rm(first)
        times["merge"] = round(time.time() - t, 1)
    mj = J("merge.json")
    if keep_steps and mj.get("ok") and not os.path.exists(f"{d}/steps/pre.json"):
        timed("steps", lambda: run("steps", [d, burst_dir], log, threads=1, cap_gb=2.0, timeout_s=900))
    if keep_steps and "fit" in todo and os.path.exists(f"{d}/fit.json") and not os.path.exists(f"{d}/steps/fit.json") and os.path.exists(f"{d}/field/hvp.npy"):
        for f in ("fit", "fit.json", "stats", "annotators"): _rm(f"{d}/{f}")             # fitted without its steps: once more, recording them
    if "fit" in todo and not os.path.exists(f"{d}/fit.json"):
        limit = 900 + 600 * mj.get("valid_px", 0) / 1e6          # a field that fits takes about 3 min per megapixel
        rc = timed("fit", lambda: run("fitfield", [d, name] + (["--keep-steps"] if keep_steps else []), log, threads=4, cores=_cores(0, 4), cap_gb=5.5, timeout_s=limit))
        if not os.path.exists(f"{d}/fit.json"):                  # stopped, or it died: that is the result
            why = {"memory": "the fit was stopped at 5.5 GB of memory",
                   "time": f"the fit was stopped after {limit / 60:.0f} min (about 3 min per megapixel is usual)"}.get(rc, f"the fit ended without a result (exit {rc})")
            json.dump(dict(name=name, ok=False, why=why), open(f"{d}/fit.json", "w"), indent=1)
            if keep_steps:
                from . import steps as ST
                ST.Recorder(d).save(why)
    fj = J("fit.json"); fitted = bool(fj.get("ok") and fj.get("vessels"))
    if "stats" in todo and fitted and not os.path.exists(f"{d}/stats/vessels.csv"):
        timed("stats", lambda: run("vstats", [d, "--out", f"{d}/stats", "--name", name], log, threads=2, cap_gb=4.0, timeout_s=1800))
    from . import annotators as AN
    learned = [m for m in AN.expand(annotators) if m != AN.DEFAULT] if "stats" in todo else []
    annot = {}
    for mode in learned:
        od = AN.out_dir(d, mode)
        if keep_steps and AN.done(d, mode) and not os.path.exists(f"{d}/steps/fit-{mode}.json") and os.path.exists(f"{d}/field/hvp.npy"): _rm(od)
        if fitted and not AN.done(d, mode):
            miss = AN.missing(mode, models)
            if miss:
                log_fn(f"  {name}: {AN.label(mode)} not run: " + "; ".join(miss)); annot[mode] = dict(ok=False, why="; ".join(miss)); continue
            if not os.path.exists(f"{d}/field/hvp.npy"): log_fn(f"  {name}: WARNING: {AN.label(mode)} without speeds: the residual video went after an earlier run (process the burst again, or give --keep)")
            os.makedirs(od, exist_ok=True)
            args = [d, name, "--annotator", mode] + (["--keep-steps"] if keep_steps else []) + (["--models", models] if models else []) + (["--device", device] if device else [])
            rc = timed(f"annotate:{mode}", lambda: run("annotate", args, log, threads=min(4, THREADS), cores=_cores(0, min(4, THREADS)), cap_gb=4.0, timeout_s=1800 + 900 * mj.get("valid_px", 0) / 1e6))
            if not AN.done(d, mode):
                why = {"memory": "stopped at 4 GB of memory", "time": "stopped at its time limit"}.get(rc, f"ended without a result (exit {rc})")
                json.dump(dict(name=name, ok=False, annotator=mode, why=why), open(f"{od}/fit.json", "w"), indent=1)
        aj = J(os.path.relpath(f"{od}/fit.json", d)) if AN.done(d, mode) else {}
        if aj.get("ok") and not os.path.exists(f"{od}/stats/vessels.csv"):
            timed(f"stats:{mode}", lambda: run("vstats", [od, "--out", f"{od}/stats", "--name", name, "--field", d], log, threads=2, cap_gb=4.0, timeout_s=1800))
        if mode not in annot: annot[mode] = dict(ok=bool(aj.get("ok")), why=aj.get("why"), vessels=aj.get("vessels"), device=aj.get("device"), t_s=aj.get("t_s"),
                                                 stats=os.path.exists(f"{od}/stats/vessels.csv"))
    annotated = all(not AN.done(d, m) or J(os.path.relpath(f"{AN.out_dir(d, m)}/fit.json", d)).get("ok") is False or os.path.exists(f"{AN.out_dir(d, m)}/stats/vessels.csv") for m in learned)
    if "video" in todo and mj.get("ok") and not os.path.exists(f"{d}/video.json"):
        if os.path.exists(f"{d}/field/stab8.npy"): timed("video", lambda: run("playback", [d, name], log, threads=2, cap_gb=3.0, timeout_s=1800))
        else: log_fn(f"  {name}: WARNING: no playback: its stabilised frames went after an earlier run without --video; delete {d} to process the burst again from its frames, or give --video (or --keep) on the first run")
    if not keep and (fj or not mj.get("ok", True)):              # the large intermediates go once the fit is through
        _rm(f"{d}/raw.npy"); _rm(f"{d}/patches")
        if not video or os.path.exists(f"{d}/video.json"): _rm(f"{d}/field/stab8.npy")
        if (os.path.exists(f"{d}/stats/vessels.csv") and annotated) or not fitted: _rm(f"{d}/field/hvp.npy")      # the residual video: GBs; the map needs maps.npz, fit/ and stats/
    no_stats = "stats" in todo and fitted and not os.path.exists(f"{d}/stats/vessels.csv")
    out = dict(name=name, ok=bool(fj.get("ok")), why=fj.get("why") or mj.get("why"), warning="no per-vessel statistics (speeds, diameters): the stats step did not finish" if no_stats else None, t_s=round(time.time() - t0, 1), steps_s=times,
               span_s=plan.get("span_s"), fps=plan.get("fps"), vessels=fj.get("vessels"), field_mm2=fj.get("field_mm2"),
               peak_gb=max([fj.get("peak_gb") or 0.0] + list(PEAKS.get(log, {}).values())))
    if annot: out["annotators"] = annot
    prev = J("burst.json"); prev_t = prev.get("steps_s", {}) if prev else {}
    out["steps_s"] = dict(prev_t, **times); out["step_peak_gb"] = dict(prev.get("step_peak_gb", {}) if prev else {}, **PEAKS.get(log, {}))
    out["peak_gb"] = max([out["peak_gb"]] + list(out["step_peak_gb"].values()))
    out["processing_s"] = round(sum(out["steps_s"].values()), 1)              # every step, over all the runs that made this burst
    json.dump(out, open(f"{d}/burst.json", "w"), indent=1, default=float)
    return out

"""A recording session (the recorder's burst folders of one patient) into one map of the vasculature.

    full    every burst through burst.py (skipped where its outputs exist), the bursts registered jointly
            (register.py), the networks merged and every output written (sessionmap.py): OUT/map/ for the largest
            island, OUT/map_island<k>/ for any other
    quick   one burst's quick mean (quick.py) placed on the map so far: the coverage map with the new burst
            outlined, in OUT/quick/

    bursts  (--no-map) only the bursts through burst.py: each burst's network and statistics, no map; the session's
            map and session.json are left as they are

OUT/session.json holds what was done: per burst its steps, runtimes and peak memory; the registration; the islands."""
import os, sys, json, time, glob, shutil
import numpy as np
from . import burst as BU, register as RG, sessionmap as SM, quick as QK

UM = 3.26


def find_bursts(session):
    """burst folders of a session in recording order (their names carry the time); a burst folder given directly is
    a session of one"""
    session = os.path.abspath(session)
    has_tif = lambda d: any(f.lower().endswith((".tif", ".tiff")) for f in os.listdir(d))
    if os.path.basename(session).startswith("burst_") and has_tif(session): return [session]
    out = [d for d in sorted(glob.glob(os.path.join(session, "burst_*"))) if os.path.isdir(d) and not d.endswith("_truth") and has_tif(d)]
    return out


def short(path):
    n = os.path.basename(os.path.normpath(path)); return n[len("burst_"):] if n.startswith("burst_") else n


class Log:
    def __init__(self, path=None): self.f = open(path, "a") if path else None
    def __call__(self, *a):
        s = " ".join(str(x) for x in a); print(s, flush=True)
        if self.f: self.f.write(s + "\n"); self.f.flush()


def _load_fields(out, names, log, prefer_quick=False):
    """for each burst, its full field when the full run made one, else its quick field (when there is one)"""
    fields = []
    for n in names:
        d = os.path.join(out, "bursts", n); q = os.path.join(out, "quick", n + ".npz")
        try:
            if not prefer_quick and os.path.exists(os.path.join(d, "field", "maps.npz")) and json.load(open(os.path.join(d, "merge.json"))).get("ok"):
                fields.append(RG.field_from_burst(d, n))
            elif os.path.exists(q): fields.append(RG.field_from_quick(q, n))
        except Exception as e:
            log(f"  {n}: its field could not be read ({type(e).__name__}: {e}); left out of the map")
    return fields


def make_map(out, fields, log, newest=None, quick=False):
    """register the fields, then (full mode) merge and write every output; returns the session's map record"""
    t0 = time.time(); cache_f = os.path.join(out, "quick" if quick else "", "pairs.json"); cache = json.load(open(cache_f)) if os.path.exists(cache_f) else {}
    log(f"registering {len(fields)} bursts jointly ...")
    R = RG.register(fields, log=log, cache=cache); json.dump(cache, open(cache_f, "w"), indent=1)
    rec = dict(registration=dict(pairs=R["pairs"], islands=R["islands"], t_s=round(R["t_s"], 1)), islands=[])
    FF = {F["name"]: F for F in fields}
    for k, isl in enumerate(R["islands"]):
        fl = [FF[n] for n in isl["fields"]]; poses = {n: R["poses"][n] for n in isl["fields"]}
        d = os.path.join(out, "quick" if quick else "", "map" if k == 0 else f"map_island{k + 1}")
        if quick:
            os.makedirs(d, exist_ok=True)
            Mg_origin, shape = _extent(fl, poses)
            cov, ci = SM.coverage_image(fl, poses, Mg_origin, shape, RG.RE_UM, newest=newest, title="Quick map: " + ", ".join(f"{i + 1}={short(F['name'])[-8:]}" for i, F in enumerate(fl)))
            import cv2
            img, _ = SM.mosaic(fl, poses, Mg_origin, shape)
            base = cv2.cvtColor(np.where(np.isfinite(img), img, 40).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            if newest in poses:                                  # the new burst outlined in red on the mosaic
                Fn = FF[newest]; m = SM.M.render_to_map(Fn, Fn["valid"].astype(np.float32), poses[newest], Mg_origin, shape, 1.0) > 0.5
                cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(base, cs, -1, (30, 30, 230), 4, cv2.LINE_AA)
            cv2.imwrite(os.path.join(d, "coverage.png"), cov); cv2.imwrite(os.path.join(d, "mosaic.jpg"), base, [cv2.IMWRITE_JPEG_QUALITY, 88])
            rec["islands"].append(dict(dir=d, bursts=isl["fields"], **ci))
        else:
            log(f"island {k + 1}: {len(fl)} bursts; merging the networks and writing the map into {d}")
            B = SM.build(fl, poses, log=log)
            net = SM.write_island(fl, poses, B, d, f"Vessel map: {len(fl)} bursts" + (f" (island {k + 1})" if k else ""), log=log)
            rec["islands"].append(dict(dir=d, bursts=isl["fields"], vessels=net.get("vessels"), area_mm2=net.get("area_mm2"), gap_mm2=net.get("gap_mm2"),
                                       length_mm=net.get("length_mm"), median_speed_um_s=net.get("median_speed_um_s"), stitched=net.get("stitched_vessels"),
                                       registration=isl))
    rec["t_s"] = round(time.time() - t0, 1)
    return rec


def _extent(fields, poses, pad=30):
    pts = []
    for F in fields:
        h, w = F["shape"]; t = np.linspace(0, 1, 9)
        e = np.vstack([np.c_[t * (w - 1), np.zeros(9)], np.c_[t * (w - 1), np.full(9, h - 1)], np.c_[np.zeros(9), t * (h - 1)], np.c_[np.full(9, w - 1), t * (h - 1)]])
        pts.append(SM.M.canvas_to_map(F, e, poses[F["name"]], 0.0))
    p = np.vstack(pts); lo = np.floor(p.min(0)) - pad; hi = np.ceil(p.max(0)) + pad
    return lo, (int(hi[1] - lo[1]), int(hi[0] - lo[0]))


def summary_lines(rec, bursts):
    L = []
    for b in bursts:
        st = ("ok" + (f" (WARNING: {b['warning']})" if b.get("warning") else "")) if b.get("ok") else "NOT USED: " + str(b.get("why"))
        L.append(f"  {b['name']}: {st}; {b.get('vessels') or 0} vessels, field {b.get('field_mm2') or 0:.1f} mm2, processed in {(b.get('processing_s') or b.get('t_s', 0)) / 60:.1f} min, peak {b.get('peak_gb') or 0:.1f} GB per process")
    isl = rec.get("islands", [])
    for k, i in enumerate(isl):
        L.append(f"  map{'' if k == 0 else f' island {k + 1}'}: {len(i['bursts'])} bursts, {i.get('area_mm2', 0):.1f} mm2 seen, {i.get('gap_mm2', 0):.2f} mm2 of gaps inside"
                 + (f", {i.get('vessels')} vessels, {i.get('length_mm', 0):.0f} mm of centreline" if i.get("vessels") is not None else "") + f" -> {i['dir']}")
    if len(isl) > 1:
        L.append(f"  {len(isl) - 1} burst group(s) do not overlap the main map: record a field between them and the main map to join them")
    return L


def _process_bursts(session, out, names, video, keep, log, keep_steps=False, redo=False, annotators=None, models=None, device=None):
    dirs = find_bursts(session)
    if names: dirs = [d for d in dirs if short(d) in names or os.path.basename(d) in names]
    if not dirs: raise SystemExit(f"no burst folders (burst_*) with TIFF frames in {session}" + (f" named {' '.join(names)}" if names else ""))
    os.makedirs(os.path.join(out, "bursts"), exist_ok=True)
    log(f"{len(dirs)} bursts in {session}")
    res = []
    for i, d in enumerate(dirs):
        n = short(d); log(f"[{i + 1}/{len(dirs)}] {n}"); bd = os.path.join(out, "bursts", n)
        vid = video
        if redo and os.path.isdir(bd):
            vid = video or os.path.exists(os.path.join(bd, "video.json"))      # a playback it had is made again
            log(f"  {n}: processed again from its frames (its earlier outputs are deleted)"); shutil.rmtree(bd, ignore_errors=True)
        try: r = BU.process(d, bd, video=vid, keep=keep, log_fn=log, keep_steps=keep_steps, annotators=annotators, models=models, device=device)
        except Exception as e: r = dict(name=n, ok=False, why=f"{type(e).__name__}: {e}")
        res.append(r)
        log(f"  {n}: {('ok' + (' (WARNING: ' + r['warning'] + ')' if r.get('warning') else '')) if r.get('ok') else 'NOT USED: ' + str(r.get('why'))} ({r.get('t_s', 0) / 60:.1f} min this run" + (f", {r.get('vessels')} vessels" if r.get("vessels") else "") + ")")
        for m, a in (r.get("annotators") or {}).items():
            log(f"  {n}: {m}: " + (f"{a.get('vessels')} vessels ({(a.get('t_s') or 0):.0f} s on {a.get('device')})" if a.get("ok") else f"not annotated: {a.get('why')}"))
    return res


def run_bursts(session, out, names=None, video=False, keep=False, log=print, keep_steps=False, redo=False, annotators=None, models=None, device=None):
    """the bursts only (each one's network, statistics and, with keep_steps, its steps), no map; annotators: learned
    annotators (annotators.py) to annotate each burst with as well, beside the non-learning network"""
    t0 = time.time(); res = _process_bursts(session, out, names, video, keep, log, keep_steps, redo, annotators, models, device)
    log(""); log(f"bursts done in {(time.time() - t0) / 60:.1f} min")
    for b in res:
        st = ("ok" + (f" (WARNING: {b['warning']})" if b.get("warning") else "")) if b.get("ok") else "NOT USED: " + str(b.get("why"))
        log(f"  {b['name']}: {st}; {b.get('vessels') or 0} vessels -> {os.path.join(out, 'bursts', b['name'])}")
    return dict(bursts=res, t_s=round(time.time() - t0, 1), mode="bursts")


def run_full(session, out, names=None, video=False, keep=False, log=print, keep_steps=False, redo=False, annotators=None, models=None, device=None):
    """the bursts, then the map (built from the non-learning networks; learned annotators, when asked for, annotate
    each burst beside them)"""
    t0 = time.time(); res = _process_bursts(session, out, names, video, keep, log, keep_steps, redo, annotators, models, device)
    fields = _load_fields(out, [r["name"] for r in res], log)
    rec = make_map(out, fields, log) if fields else dict(islands=[], why="no burst produced a field")
    rec.update(session=os.path.abspath(session), bursts=res, t_s=round(time.time() - t0, 1), mode="full")
    json.dump(rec, open(os.path.join(out, "session.json"), "w"), indent=1, default=float)
    log(""); log(f"session done in {rec['t_s'] / 60:.1f} min"); [log(s) for s in summary_lines(rec, res)]
    if rec.get("islands"): log(f"open {os.path.join(rec['islands'][0]['dir'], 'map.html')} for the zoomable map")
    return rec


def run_quick(session, out, burst=None, show=False, log=print):
    """the newest burst (or `burst`) quickly, placed on the map so far"""
    t0 = time.time(); dirs = find_bursts(session)
    if not dirs: raise SystemExit(f"no burst folders (burst_*) with TIFF frames in {session}")
    if burst: dirs_new = [d for d in dirs if short(d) == short(burst) or os.path.basename(d) == os.path.basename(os.path.normpath(burst))]
    else: dirs_new = [dirs[-1]]
    if not dirs_new: raise SystemExit(f"{burst} is not a burst folder of {session}")
    new = short(dirs_new[0]); os.makedirs(os.path.join(out, "quick"), exist_ok=True)
    # every burst of the session that has neither a full nor a quick field yet gets a quick one (the new one first)
    todo = [dirs_new[0]] + [d for d in dirs if d != dirs_new[0]]; why = {}
    for d in todo:
        n = short(d); q = os.path.join(out, "quick", n + ".npz"); bd = os.path.join(out, "bursts", n)
        if os.path.exists(q) or os.path.exists(os.path.join(bd, "field", "maps.npz")): continue
        t = time.time(); os.makedirs(bd, exist_ok=True); lg = os.path.join(bd, "log.txt")
        if not os.path.exists(os.path.join(bd, "scan.npz")): BU.run("scan", [d, os.path.join(bd, "scan.npz")], lg, threads=2, cap_gb=2.0, timeout_s=900)
        if not os.path.exists(os.path.join(bd, "plan.json")) and os.path.exists(os.path.join(bd, "scan.npz")): BU.run("plan", [os.path.join(bd, "scan.npz"), os.path.join(bd, "plan.json")], lg, threads=1, cap_gb=1.0, timeout_s=120)
        plan = json.load(open(os.path.join(bd, "plan.json"))) if os.path.exists(os.path.join(bd, "plan.json")) else dict(ok=False, why="the frames could not be read")
        if not plan.get("ok"):
            why[n] = str(plan.get("why")); log(f"  {n}: NOT USABLE: {plan.get('why')}" + (" - record this field again" if n == new else "")); continue
        info = QK.quick_field(d, os.path.join(bd, "scan.npz"), plan, q)
        if not info.get("ok"): why[n] = str(info.get("why"))
        log(f"  {n}: {'quick mean of ' + str(info.get('frames')) + ' frames' if info.get('ok') else 'NOT USABLE: ' + str(info.get('why'))}, "
            f"{100 * plan.get('sharp_share', 0):.0f}% of {plan.get('span_s', 0):.1f} s in focus ({time.time() - t:.0f} s)")
    fields = _load_fields(out, [short(d) for d in dirs], log)
    qj = os.path.join(out, "quick", "quick.json")
    if not any(F["name"] == new for F in fields):
        log(f"{new} could not be placed (no usable frames)"); why.setdefault(new, "no usable frames")
        rec = make_map(out, fields, log, quick=True) if fields else dict(islands=[])
        json.dump(dict(rec, ok=False, newest=new, why=why[new], status="unusable", message=f"{new}: not usable ({why[new]}): record this field again",
                       island_dir=rec["islands"][0]["dir"] if rec["islands"] else None, not_usable=why,
                       t_s=round(time.time() - t0, 1), mode="quick"), open(qj, "w"), indent=1, default=float)
        return dict(ok=False)
    rec = make_map(out, fields, log, newest=new, quick=True)
    where = [i for i in rec["islands"] if new in i["bursts"]][0]
    others = [p for p, r in rec["registration"]["pairs"].items() if new in p.split("|") and r["ok"]]
    overlaps = [p.replace(new, "").strip("|") for p in others]
    if len(fields) == 1: status, msg = "first", "the first burst of the map"
    elif len(where["bursts"]) == 1: status, msg = "island", "it overlaps NO earlier burst: it is an island of its own. Record a field between it and the map (30-50% overlap with both)."
    else: status, msg = "placed", f"overlaps {len(others)} burst(s): " + ", ".join(overlaps)
    log(""); log(f"{new}: placed in {time.time() - t0:.0f} s"); log("  " + msg)
    for k, i in enumerate(rec["islands"]):
        log(f"  {'map' if k == 0 else f'island {k + 1}'}: {len(i['bursts'])} bursts, {i['area_mm2']:.1f} mm2 seen, {i['gap_mm2']:.2f} mm2 of gaps inside -> {i['dir']}/coverage.png")
    json.dump(dict(rec, ok=True, newest=new, status=status, message=f"{new}: {msg}", overlaps=overlaps, island_dir=where["dir"], not_usable=why,
                   t_s=round(time.time() - t0, 1), mode="quick"), open(qj, "w"), indent=1, default=float)
    if show: _open(os.path.join(where["dir"], "coverage.png"))
    return rec


def _open(path):
    try:
        if sys.platform.startswith("win"): os.startfile(path)                      # noqa: the lab PC
        elif sys.platform == "darwin": import subprocess; subprocess.Popen(["open", path])
        else: import subprocess; subprocess.Popen(["xdg-open", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception: pass

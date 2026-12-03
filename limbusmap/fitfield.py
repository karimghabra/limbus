"""The merged field of one burst through the fit: consolidated fit (footprint and medial axis on the whole field at
once) -> junctions / crossings / continuous vessels -> 10 um cut -> speed and flow direction per vessel.

Direction is reportable for a vessel when the lag search's direction confidence is above 0.05 (the previous
pipeline's rule), the speed is between 0.3 and 9.5 px/frame (9.5: the lag search's limit, as limbus_fit) and the vessel
is at least 14 px long.
Writes DIR/fit/: base.pkl, resolved.pkl, dropped.pkl, vessels.pkl (paths, diameter, speed), network.json (the same
network for viewers, steps.py), and DIR/fit.json. With --keep-steps every stage of the fit is also kept in DIR/steps/
(steps.py); the fit is then made again even where base.pkl exists, since base.pkl holds only its result.
Usage: fit_field.py DIR NAME [cutoff_um] [--keep-steps]

Ported from the whole-field playback prototype (fit_field.py), with its two repairs of the consolidated fit (the ring that never ends in merge_deg2, one full-field mask per piece); memory caps through sysutil.py."""
import sys, os, json, pickle, time, traceback, warnings, numpy as np
warnings.filterwarnings("ignore")
from . import consol
from . import skelgraph as SG
from . import thin
from . import vessels as VS
from . import evid as EV

UM, CONF, VMIN, VMAX = 3.26, 0.05, 0.3, 9.5
CAP_GB = 5.0            # memory the fit may take on top of what is loaded when it starts (address space; the run stops there)


from .sysutil import cap, peak_gb, madvise_dontneed


def merge_deg2(nodes, edges, keep=()):
    """skelgraph.merge_deg2 with its self-loop case closed. As written, a closed ring that hangs on one node of degree 2
    (one edge from the node to itself: a vessel loop with no branch left after the fit's pricing) is 'joined' with
    itself for ever, its path doubling every pass: 167 million points and 18 GB on the first recording that had one.
    Here a node whose two edge ends belong to the same edge is left alone; everything else is the original, which
    returns new edges and leaves the ones it is given as they were."""
    keep = set(keep); changed = True
    while changed:
        changed = False; d = SG.degrees(nodes, edges); inc = {}
        for i, e in enumerate(edges):
            inc.setdefault(e["u"], []).append(i); inc.setdefault(e["v"], []).append(i)
        for n, ii in inc.items():
            if d[n] == 2 and len(ii) == 2 and ii[0] != ii[1] and n not in keep:
                a, b = edges[ii[0]], edges[ii[1]]
                pa = a["path"] if a["v"] == n else a["path"][::-1]; pb = b["path"] if b["u"] == n else b["path"][::-1]
                ua = a["u"] if a["v"] == n else a["v"]; vb = b["v"] if b["u"] == n else b["u"]
                edges = [e for k, e in enumerate(edges) if k not in ii] + [dict(a, u=ua, v=vb, path=np.vstack([pa, pb[1:]]))]
                changed = True; break
    used = sorted({e["u"] for e in edges} | {e["v"] for e in edges}); remap = {n: i for i, n in enumerate(used)}; nodes = [nodes[n] for n in used]
    edges = [dict(e, u=remap[e["u"]], v=remap[e["v"]]) for e in edges]     # new edges: the input is left as it was
    return nodes, edges


SG.merge_deg2 = merge_deg2                      # consol calls it through the module


class OtherVessels:
    """The mask 'footprint pixels of another piece', made when it is asked for. consol.fit_geometry keeps one such
    full-field mask for every piece until the end: pieces x field bytes, nothing on a 320 x 480 window, 3.7 GB on a
    2.8-megapixel field with 1340 pieces and past the cap on a 3.3-megapixel one. The mask is only ever read through
    .astype(np.float32), so this object in its place gives the same numbers."""
    def __init__(self, own, k): self.own, self.k = own, k
    def astype(self, dtype): return ((self.own >= 0) & (self.own != self.k)).astype(dtype)


def lean_geometry():
    """consol.fit_geometry with the one line that builds the mask replaced (the rest is the original source)"""
    import inspect
    src = inspect.getsource(consol.fit_geometry); line = "other = (own >= 0) & (own != k)"
    assert src.count(line) == 1, "consol.fit_geometry has changed: check OtherVessels against it"
    consol.__dict__["_OtherVessels"] = OtherVessels
    exec(compile(src.replace(line, "other = _OtherVessels(own, k)"), consol.__file__, "exec"), consol.__dict__)


lean_geometry()
BUSY = {}
_graph_of = consol.graph_of


def graph_of(fp, valid, p, **kw):
    """consol.graph_of, noting how busy the skeleton is (pieces per megapixel of field) the first time it is built"""
    out = _graph_of(fp, valid, p, **kw)
    if not BUSY: BUSY.update(pieces=len(out[1]), per_megapixel=len(out[1]) / max(float(np.asarray(valid).sum()) / 1e6, 0.05))
    return out


consol.graph_of = graph_of


def vessels(R, Hv):
    """The vessels of the network R after the cut, as ordered paths (vessels.vessel_paths), each with its red-cell speed
    along the path (v, px/frame, signed: positive from the first point to the last), the lag search's peak score and
    direction confidence, whether the speed and direction are reportable (CONF, VMIN, VMAX, at least 14 px long), and
    its equivalent diameter (d_um) and where that comes from (d_from: width or contrast)."""
    V = VS.vessel_paths(R) if R["export"] else []; M = EV.Motion(Hv)
    for v in V:
        v["v"], v["score"], v["conf"] = M.speed(v["path"]) if len(v["path"]) >= 14 else (np.nan, 0.0, 0.0)
        v["reportable"] = bool(np.isfinite(v["v"]) and v["conf"] > CONF and VMIN <= abs(v["v"]) <= VMAX)
        v["d_um"] = float(R.get("vessel_d_um", {}).get(v["id"], np.nan)); v["d_from"] = R.get("vessel_d_from", {}).get(v["id"], "")
    return V


def main():
    args = [a for a in sys.argv[1:] if a != "--keep-steps"]; keep_steps = "--keep-steps" in sys.argv
    d, name = args[:2]; cutoff = float(args[2]) if len(args) > 2 else 10.0; os.makedirs(d + "/fit", exist_ok=True); t0 = time.time()
    rec = None
    if keep_steps:
        from . import steps as ST
        rec = ST.Recorder(d)
    plan = json.load(open(d + "/plan.json")); mj = json.load(open(d + "/merge.json")); out = dict(name=name, ok=False, cutoff_um=cutoff, fps=plan["fps"])
    try:
        if not mj.get("ok"): raise RuntimeError(mj.get("why", "the merged field is empty"))
        m = np.load(d + "/field/maps.npz"); od, vz, valid = m["mean_od"], m["residual_var_z"], m["valid"].astype(bool)
        bp = d + "/fit/base.pkl"
        if os.path.exists(bp) and rec is None: F = pickle.load(open(bp, "rb"))
        else: cap(CAP_GB * 1e9); F = consol.fit(od, vz, valid, rec=rec); pickle.dump(F, open(bp, "wb"))
        out["t_fit_s"] = time.time() - t0; t1 = time.time()
        if not F["export"]: raise RuntimeError("the fit found no vessel")
        cap(CAP_GB * 1e9 + os.path.getsize(d + "/field/hvp.npy"))                   # the residual video is mapped, not loaded
        hvm = np.load(d + "/field/hvp.npy", mmap_mode="r"); Hv = hvm.transpose(2, 0, 1)       # (T, H, W) view of the pixel-major file
        import threading
        def letgo():                                                               # the pages read go back to the file cache every 2 s (MADV_DONTNEED)
            while True:
                time.sleep(2.0)
                try: hvm._mmap
                except (ValueError, OSError, AttributeError): return
                madvise_dontneed(hvm)
        threading.Thread(target=letgo, daemon=True).start()
        R, S, info = thin.cut(F, od, vz, valid, cutoff, Hv=Hv, rec=rec); out["t_stage_s"] = time.time() - t1; t2 = time.time()
        madvise_dontneed(hvm)                                                       # MADV_DONTNEED: the pages read so far go back to the file cache
        pickle.dump(R, open(d + "/fit/resolved.pkl", "wb")); pickle.dump(info["dropped"], open(d + "/fit/dropped.pkl", "wb"))
        V = vessels(R, Hv); fps = plan["fps"]
        pickle.dump(V, open(d + "/fit/vessels.pkl", "wb")); out["t_speed_s"] = time.time() - t2
        from . import steps as ST
        ST.write_network(d, R, V, fps, valid.shape)
        if rec is not None: rec.speed(V, fps, {"direction confidence above": CONF, "speed range (px/frame)": [VMIN, VMAX], "shortest vessel (px)": 14})
        deg = np.zeros(len(F["nodes"]), int)
        for e in F["export"]: deg[e["u"]] += 1; deg[e["vv"]] += 1
        L = np.array([len(v["path"]) for v in V], float); rep = np.array([v["reportable"] for v in V], bool)
        nt = sum(j["kind"] == "t-contact" for j in R["junctions"]); X = [x for x in R["crossings"] if x["kind"] in ("crossing", "contact")]
        area = float(valid.sum()) * (UM / 1000) ** 2
        out.update(ok=True, field_px=int(valid.sum()), field_mm2=area, canvas=list(valid.shape),
                   as_fitted=dict(pieces=len(F["export"]), nodes=int((deg >= 3).sum()), motion_z99=float(F["log"].get("motion_z99", np.nan))),
                   dropped=dict(pieces=info["n_dropped"], length_px=info["dropped_px"], passes=info["passes"]),
                   vessels=len(V), junctions=len(R["junctions"]) - nt, t_contacts=nt, crossings=len(X), nodes_per_mm2=(len(R["junctions"]) + len(X)) / max(area, 1e-9),
                   length_mm=float(L.sum() * UM / 1000), direction=dict(vessels=int(rep.sum()), length_share=float(L[rep].sum() / max(L.sum(), 1)),
                                                                         median_speed_um_s=float(np.median([abs(v["v"]) for v in V if v["reportable"]]) * UM * fps) if rep.any() else None,
                                                                         median_score=float(np.median([v["score"] for v in V if v["reportable"]])) if rep.any() else None),
                   diameter_from_width=int(sum(v["d_from"] == "width" for v in V)))
    except MemoryError:
        out["why"] = f"the fit ran into its memory cap ({CAP_GB:.0f} GB)"; out["trace"] = traceback.format_exc()[-1500:]
    except Exception as e:
        out["why"] = f"{type(e).__name__}: {e}"; out["trace"] = traceback.format_exc()[-2500:]
    if rec is not None:
        try: rec.save(None if out["ok"] else out.get("why")); out["steps"] = True
        except Exception as e: out["steps_why"] = f"{type(e).__name__}: {e}"
    out["skeleton"] = dict(BUSY); out["t_s"] = time.time() - t0; out["peak_gb"] = peak_gb()
    json.dump(out, open(d + "/fit.json", "w"), indent=1, default=float)
    print("fit", name, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in out.items() if k not in ("trace",)}, flush=True)


if __name__ == "__main__":
    main()

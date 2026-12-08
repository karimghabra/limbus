"""A burst's field annotated by a learned annotator (annotators.py), after the non-learning fit.

    python -m limbusmap.annotate DIR NAME --annotator learned-lifelike [--keep-steps] [--models FOLDER] [--device auto]

    tracker    seeds every 10 px along the consolidated fit's pieces (DIR/fit/base.pkl, written by fitfield.py); the
               learned tracker grows each one along its vessel, walks through crossings and starts branches; the
               tracks are assembled into the continuity stage's format (junctions, crossings, vessel ids)
    diameter   each vessel's diameter as the analytic stage measures it on this network (fitted width from 20 um,
               contrast below: thin.d_equiv), and the diameter head's learned lumen diameter beside it for the vessels
               measured under 30 um
    heat       the dense network's junction heat map: which junctions of the network it confirms, and the peaks on
               the network it adds (a second, provisional list). Its crossing heat map is kept for inspection only
               (it found few crossings on synthetic truth and marks dark single vessels on recordings)
    speed      red-cell speed and direction along every vessel, as fitfield.py measures them

Writes DIR/annotators/<annotator>/: fit/resolved.pkl, fit/vessels.pkl, fit/network.json, fit/heat.npz and fit.json, in
the format fitfield.py writes them, so the statistics (vstats.py) and the viewers read them unchanged; with
--keep-steps the annotator's steps go into DIR/steps/ (steps.py) beside the non-learning ones."""
import sys, os, json, pickle, time, argparse, traceback, warnings, numpy as np
warnings.filterwarnings("ignore")
from . import annotators as AN

UM = 3.26


def vessel_diameters(R, S, M):
    """the analytic stage's equivalent diameter of every vessel of R (thin.cut's rule, on R's own pieces): per piece
    thin.d_equiv on its clear stretch, the length-weighted median over the pieces of a vessel; 'width' where the
    fitted width is 20 um or more over half of the vessel's length, 'contrast' below"""
    from . import thin as TH
    de = np.array([TH.d_equiv(m) for m in M]); Lc = np.array([max(m["Lc"], 1.0) for m in M]); res = np.array([float(m["d_fit"] >= TH.CAL["resolved_um"]) for m in M])
    by = {}
    for k, v in enumerate(R["vessel_of_edge"]): by.setdefault(v, []).append(k)
    d_um, d_from = {}, {}
    for v, ks in by.items():
        d_um[v] = TH.wmedian(de[ks], Lc[ks]); d_from[v] = "width" if TH.wmedian(res[ks], Lc[ks]) >= 0.5 else "contrast"
    return d_um, d_from, de


def vessels_without_speed(R):
    """fitfield.vessels when the residual video is gone: the paths and diameters, no speed"""
    from . import vessels as VS
    V = VS.vessel_paths(R) if R["export"] else []
    for v in V:
        v["v"], v["score"], v["conf"], v["reportable"] = np.nan, 0.0, 0.0, False
        v["d_um"] = float(R.get("vessel_d_um", {}).get(v["id"], np.nan)); v["d_from"] = R.get("vessel_d_from", {}).get(v["id"], "")
    return V


def centreline_points(R):
    from . import vessels as VS
    P = [p["path"] for p in VS.vessel_paths(R)] if R.get("export") else []
    return np.vstack(P) if P else np.zeros((0, 2))


def annotate(mode, od, vz, valid, F, models=None, device=None, rec=None, log=print):
    """the learned annotator `mode` on a field: returns R (continuity stage format, with vessel_d_um / vessel_d_from
    as thin.cut gives them and vessel_d_learned_um / vessel_d_learned_col_um), the heat maps and the timings"""
    import torch
    from .learned import runtime as RT, tracker as TK, tracknet as TN, trackgraph as TG, dense as DN, diameter as DM
    from . import resolve as RS, thin as TH
    dev = RT.device(device); RT.threads(); paths = AN.model_paths(mode, models); miss = AN.missing(mode, models)
    if miss: raise RuntimeError(f"the {AN.label(mode)} cannot run: " + "; ".join(miss))
    T = dict(device=dev); t = time.time()
    net, _ = TN.load_model(paths["tracker"], dev)
    seeds = TK.seeds_from_fit(F); TR = TK.Tracker(TK.Field(net, od, vz, valid, dev)).run(seeds)
    R = TG.build(TR, {}); T["t_track_s"] = time.time() - t; T["tracker"] = {k: (round(v, 1) if isinstance(v, float) else v) for k, v in TR.stats.items()}
    log(f"  tracker: {len(R['export'])} pieces, {len(set(R['vessel_of_edge']))} vessels, {len(R['junctions'])} junctions, {len(R['crossings'])} crossings "
        f"({TR.stats['queries']} queries, {T['t_track_s']:.0f} s on {dev})")
    del net, TR
    if dev == "cuda": torch.cuda.empty_cache()
    t = time.time()
    S = RS.prepare(dict(export=R["export"], nodes=np.asarray(R["nodes"], float)), od, vz, valid)
    M = TH.measures(S); R["vessel_d_um"], R["vessel_d_from"], _ = vessel_diameters(R, S, M); R["cutoff_um"] = 0.0
    qnet, _ = DM.load_model(paths["diameter"], dev)
    D = DM.vessel_diameters(qnet, S, M, R["vessel_of_edge"], dev, tta=8 if dev == "cuda" else 2)
    R["vessel_d_learned_um"], R["vessel_d_learned_col_um"] = D["lumen"], D["column"]; T["t_diameter_s"] = time.time() - t; T["diameter_queries"] = D["queries"]; T["diameter_views"] = D.get("views")
    del qnet
    if dev == "cuda": torch.cuda.empty_cache()
    t = time.time()
    dnet, _ = DN.load_model(paths["dense"], dev); q = DN.predict(dnet, od, vz, valid, dev); del dnet
    if dev == "cuda": torch.cuda.empty_cache()
    J = DN.junction_lists(q[1], [j["p"] for j in R["junctions"]], centreline_points(R))
    for j, h, c in zip(R["junctions"], J["heat"], J["confirmed"]): j["heat"] = float(h); j["heat_confirmed"] = bool(c)
    R["provisional"] = dict(source=os.path.basename(paths["dense"]),
                            rule=f"heat-map junctions: a junction of the network with junction heat {DN.TC} or more within 6 px is confirmed; a junction-heat peak of "
                                 f"{DN.TA} or more with no junction of the network within {DN.R_NODE:.0f} px, on the network (within {DN.ON_NET:.0f} px of a centreline), is added. "
                                 f"Provisional: not checked against hand marks on recordings.",
                            junctions=[dict(p=p, heat=float(h)) for p, h in zip(J["added"], J["added_heat"])],
                            confirmed=int(J["confirmed"].sum()), network_junctions=len(R["junctions"]))
    T["t_dense_s"] = time.time() - t
    log(f"  diameter head: {D['queries']} queries ({T['t_diameter_s']:.0f} s); heat maps: {R['provisional']['confirmed']} of {len(R['junctions'])} junctions confirmed, "
        f"{len(R['provisional']['junctions'])} added ({T['t_dense_s']:.0f} s)")
    if rec is not None: rec.learned(mode, R, D, q, paths, seeds, TK.P0, (DN.TC, DN.TA))
    return R, q, T


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("dir"); ap.add_argument("name")
    ap.add_argument("--annotator", required=True, choices=AN.LEARNED); ap.add_argument("--keep-steps", action="store_true")
    ap.add_argument("--models"); ap.add_argument("--device", default=None)
    a = ap.parse_args(); d, mode = a.dir, a.annotator; od_dir = AN.out_dir(d, mode); t0 = time.time()
    if not os.path.exists(os.path.join(d, "plan.json")):
        print(f"annotate: {d} is not a burst output folder that limbusmap has processed (no plan.json)", file=sys.stderr); return 2
    miss = AN.missing(mode, a.models)
    if miss:
        print(f"annotate: the {AN.label(mode)} cannot run: " + "; ".join(miss) + " (models/README.md)", file=sys.stderr); return 2
    os.makedirs(od_dir + "/fit", exist_ok=True)
    from . import fitfield as FF, steps as ST
    from .sysutil import peak_gb
    plan = json.load(open(d + "/plan.json")); out = dict(name=a.name, ok=False, annotator=mode, annotator_label=AN.label(mode), fps=plan["fps"],
                                                        models={k: os.path.basename(p) for k, p in AN.model_paths(mode, a.models).items()})
    rec = ST.Recorder(d, annotator=mode) if a.keep_steps else None
    try:
        fj = json.load(open(d + "/fit.json")) if os.path.exists(d + "/fit.json") else {}
        if not os.path.exists(d + "/fit/base.pkl"): raise RuntimeError("the non-learning fit has not run (its consolidated fit gives the tracker its seeds): " + str(fj.get("why", "no fit/base.pkl")))
        m = np.load(d + "/field/maps.npz"); od, vz, valid = m["mean_od"], m["residual_var_z"], m["valid"].astype(bool)
        F = pickle.load(open(d + "/fit/base.pkl", "rb"))
        hp = d + "/field/hvp.npy"; Hv = np.load(hp, mmap_mode="r").transpose(2, 0, 1) if os.path.exists(hp) else None
        R, q, T = annotate(mode, od, vz, valid, F, models=a.models, device=a.device, rec=rec); out.update(T)
        if not R["export"]: raise RuntimeError("the tracker found no vessel")
        t = time.time(); V = FF.vessels(R, Hv) if Hv is not None else vessels_without_speed(R)
        for v in V:
            dl = float(R["vessel_d_learned_um"].get(v["id"], np.nan))
            v["d_learned_raw_um"] = dl; v["d_learned_col_um"] = float(R["vessel_d_learned_col_um"].get(v["id"], np.nan))
            v["d_learned_um"] = dl if np.isfinite(v["d_um"]) and v["d_um"] < AN.LEARNED_D_MAX_UM else float("nan")
        out["t_speed_s"] = time.time() - t
        pickle.dump(R, open(od_dir + "/fit/resolved.pkl", "wb")); pickle.dump(V, open(od_dir + "/fit/vessels.pkl", "wb")); pickle.dump([], open(od_dir + "/fit/dropped.pkl", "wb"))
        np.savez_compressed(od_dir + "/fit/heat.npz", centreline=np.round(q[0] * 255).astype(np.uint8), junction=np.round(q[1] * 255).astype(np.uint8), crossing=np.round(q[2] * 255).astype(np.uint8))
        ST.write_network(od_dir, R, V, plan["fps"], valid.shape, annotator=mode)
        if rec is not None: rec.speed(V, plan["fps"], {"direction confidence above": FF.CONF, "speed range (px/frame)": [FF.VMIN, FF.VMAX], "shortest vessel (px)": 14})
        L = np.array([len(v["path"]) for v in V], float); rep = np.array([v["reportable"] for v in V], bool); X = [x for x in R["crossings"] if x["kind"] in ("crossing", "contact")]
        area = float(valid.sum()) * (UM / 1000) ** 2; nt = sum(j["kind"] == "t-contact" for j in R["junctions"])
        out.update(ok=True, field_px=int(valid.sum()), field_mm2=area, canvas=list(valid.shape), vessels=len(V), junctions=len(R["junctions"]) - nt, t_contacts=nt, crossings=len(X),
                   nodes_per_mm2=(len(R["junctions"]) + len(X)) / max(area, 1e-9), length_mm=float(L.sum() * UM / 1000),
                   direction=dict(vessels=int(rep.sum()), length_share=float(L[rep].sum() / max(L.sum(), 1)),
                                  median_speed_um_s=float(np.median([abs(v["v"]) for v in V if v["reportable"]]) * UM * plan["fps"]) if rep.any() else None),
                   diameter_from_width=int(sum(v["d_from"] == "width" for v in V)), learned_diameter=int(sum(np.isfinite(v["d_learned_um"]) for v in V)),
                   provisional_junctions=len(R["provisional"]["junctions"]), heat_confirmed_junctions=R["provisional"]["confirmed"],
                   speeds=Hv is not None)
    except MemoryError:
        out["why"] = "the learned annotator ran out of memory"; out["trace"] = traceback.format_exc()[-1500:]
    except Exception as e:
        out["why"] = f"{type(e).__name__}: {e}"; out["trace"] = traceback.format_exc()[-2500:]
    if rec is not None:
        try: rec.save(None if out["ok"] else out.get("why")); out["steps"] = True
        except Exception as e: out["steps_why"] = f"{type(e).__name__}: {e}"
    out["t_s"] = time.time() - t0; out["peak_gb"] = peak_gb()
    json.dump(out, open(od_dir + "/fit.json", "w"), indent=1, default=float)
    print("annotate", a.name, mode, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in out.items() if k not in ("trace", "tracker")}, flush=True)
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

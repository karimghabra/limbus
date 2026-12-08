"""python -m limbusmap SESSION_DIR [-o OUT] [--quick [BURST]] [--protocol] ...  (see limbusmap/README.md)"""
import argparse, os, sys, time


def protocol_text():
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "README.md"); s = open(p, encoding="utf-8").read()
    a, b = s.find("<!-- protocol -->"), s.find("<!-- /protocol -->")
    return s[a + len("<!-- protocol -->"):b].strip() if a >= 0 and b > a else s


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m limbusmap", description="One map of the vasculature from the bursts of a recording session: each burst stabilised and fitted "
                                 "(vessel network, junctions and crossings, diameter, red-cell speed and direction), the bursts registered jointly, the networks merged.")
    ap.add_argument("session", nargs="?", help="folder holding the recorder's burst_* folders of one session (or one burst folder)")
    ap.add_argument("-o", "--out", help="output folder (default: SESSION/limbusmap)")
    ap.add_argument("--quick", nargs="?", const="", metavar="BURST", help="quick look between recordings: place the newest burst (or BURST) on the map so far, in a minute or two")
    ap.add_argument("--show", action="store_true", help="with --quick: open the coverage map when it is ready")
    ap.add_argument("--bursts", nargs="*", help="only these bursts of the session (names like 2026-11-27_11-29-57)")
    ap.add_argument("--video", action="store_true", help="also write each burst's annotated playback (H.264, slower)")
    ap.add_argument("--keep", action="store_true", help="keep the large intermediate files (raw frames, patches)")
    ap.add_argument("--keep-steps", action="store_true", help="also keep every intermediate field and graph of each burst's processing, for a look (OUT/bursts/<burst>/steps/)")
    ap.add_argument("--no-map", action="store_true", help="process the bursts only (each one's network and statistics), without registering them into a map")
    ap.add_argument("--redo", action="store_true", help="process the chosen bursts again from their frames (their earlier outputs are deleted first; a playback one had is made again)")
    ap.add_argument("--annotator", action="append", metavar="NAME", help="also annotate each burst with a learned annotator, beside the non-learning network (default): "
                    "learned-initial, learned-lifelike, or all; may be given more than once. Needs torch and the weights (models/README.md)")
    ap.add_argument("--models", metavar="FOLDER", help="folder of the learned annotators' weights (default: LIMBUS_MODELS, else models/ of the repository)")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), help="where the learned annotators run (default auto: the graphics card when it has room, else the processor)")
    ap.add_argument("--threads", type=int, default=6, help="thread budget for the whole run (default 6)")
    ap.add_argument("--protocol", action="store_true", help="print the recording protocol for a map and stop")
    a = ap.parse_args(argv)
    for st in (sys.stdout, sys.stderr):                          # a Windows console cannot print every character of the protocol
        try: st.reconfigure(errors="replace")
        except (AttributeError, ValueError): pass
    if a.protocol:
        print(protocol_text()); return 0
    if not a.session: ap.error("SESSION_DIR is needed (or --protocol)")
    from . import annotators as AN
    try: AN.expand(a.annotator)
    except ValueError as e: ap.error(str(e))
    if a.models: a.models = os.path.abspath(a.models)
    os.environ["LIMBUSMAP_THREADS"] = str(max(1, a.threads))
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(k, "2")
    import cv2; cv2.setNumThreads(2)
    from . import session as S, burst as BU
    BU.THREADS = max(1, a.threads)
    out = os.path.abspath(a.out or os.path.join(a.session, "limbusmap")); os.makedirs(out, exist_ok=True)
    log = S.Log(os.path.join(out, "run.log")); log(f"=== limbusmap {'quick' if a.quick is not None else 'bursts' if a.no_map else 'full'} run {time.strftime('%Y-%m-%d %H:%M:%S')} -> {out}")
    if a.quick is not None: S.run_quick(a.session, out, burst=a.quick or None, show=a.show, log=log)
    else:
        kw = dict(names=a.bursts, video=a.video, keep=a.keep, log=log, keep_steps=a.keep_steps, redo=a.redo, annotators=a.annotator, models=a.models, device=a.device)
        for m in AN.expand(a.annotator):
            if AN.missing(m, a.models): log(f"WARNING: {AN.label(m)} cannot run: " + "; ".join(AN.missing(m, a.models)))
        S.run_bursts(a.session, out, **kw) if a.no_map else S.run_full(a.session, out, **kw)
    return 0


if __name__ == "__main__":
    sys.exit(main())

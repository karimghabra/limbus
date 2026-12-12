"""python -m limbustrack: the vessel network of a recording, from the command line."""
import argparse
import json
import pathlib
import sys


def main(argv=None):
    from . import __version__
    ap = argparse.ArgumentParser(prog="limbustrack", description="Trace the vessel network of a slit-lamp recording of the conjunctiva.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="command", required=True)
    t = sub.add_parser("track", help="trace a recording (the same network every time)")
    live = sub.add_parser("live", help="trace a recording at its own speed and watch it in the browser")
    for p in (t, live):
        p.add_argument("recording", help="a folder of TIFF frames, an .npz clip, or 'example' for the synthetic clip that comes with the package")
        p.add_argument("--out", type=pathlib.Path, help="folder for network.json, network.png and (live) timing.json [default: limbustrack_out/NAME]")
        p.add_argument("--um-per-px", type=float, help="the picture's scale [default: the clip's own, else 3.26]")
        p.add_argument("--device", default="auto", help="auto, cpu or cuda")
        p.add_argument("--colour", default="flow", choices=("flow", "confidence", "width", "vessel"), help="what the picture's colours show")
    live.add_argument("--port", type=int, default=8765)
    live.add_argument("--no-browser", action="store_true", help="do not open the page")
    d = sub.add_parser("draw", help="draw a saved network")
    d.add_argument("graph", type=pathlib.Path)
    d.add_argument("picture", type=pathlib.Path)
    d.add_argument("--colour", default="flow", choices=("flow", "confidence", "width", "vessel"))
    c = sub.add_parser("check", help="check a saved network against the rules of the schema, and count what is in it")
    c.add_argument("graph", type=pathlib.Path)
    a = ap.parse_args(argv)

    from .graph import VesselGraph
    if a.command == "check":
        graph = VesselGraph.load(a.graph)
        broken = graph.check()
        print("\n".join(broken) or "valid", json.dumps(graph.count()), sep="\n")
        return 1 if broken else 0
    from .drawing import draw
    if a.command == "draw":
        draw(VesselGraph.load(a.graph), by=a.colour).save(a.picture)
        return 0

    from .recording import open_recording
    from .weights import WeightsMissing
    try:
        recording = open_recording(a.recording)
    except (OSError, ValueError) as e:
        ap.error(str(e))
    if a.um_per_px is not None:
        recording.um_per_px = a.um_per_px
    out = a.out or pathlib.Path("limbustrack_out") / recording.name
    report = None
    try:
        if a.command == "track":
            from .runner import track
            last = [-1]

            def progress(k, n):
                if 100 * k // n > last[0]:
                    last[0] = 100 * k // n
                    print(f"\r{k} of {n} frames", end="", file=sys.stderr, flush=True)

            graph, image = track(recording, device=a.device, progress=progress)
            print(file=sys.stderr)
        else:
            from .page import run_live
            graph, image, report = run_live(recording, None, a.device, a.port, not a.no_browser)
    except WeightsMissing as e:
        ap.exit(2, f"limbustrack: {e}\n")
    out.mkdir(parents=True, exist_ok=True)
    graph.save(out / "network.json")
    draw(graph, image, by=a.colour).save(out / "network.png")
    if report is not None:
        (out / "timing.json").write_text(json.dumps(report, indent=1))
        print(f"network updated {report['updates_per_s']:.1f} times a second, {report['behind_s_median'] or float('nan'):.1f} s behind the video (median); "
              f"finished {report['finished_after_video_s']:.1f} s after its end")
    print(json.dumps(graph.count()))
    if recording.truth is not None:
        from .scoring import score
        print("against the known network of this synthetic clip:", score(graph, recording.truth, image), sep="\n")
    print(out / "network.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())

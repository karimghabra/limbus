"""Build limbustrack/docs/spec-sheet.html: one file with everything in it, made from a run on the bundled synthetic clip.

    python -m limbustrack.tools.spec_sheet [--out FILE] [--device cuda]

The page (text, figures, drawing code) is spec_sheet.html beside this file; this script runs the tracker and puts the
run's data into it. The accuracy and speed figures in the page are typed in from docs/specification.md. The timing trace
(spec_sheet_timing.json) was recorded in a live run on a 43 s recording of an eye: times and lengths, no picture.
"""
import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..confidence import confidence
from ..pruning import line_probability, lines_to_leave_out
from ..recording import open_recording
from ..replay import record
from ..scoring import score

HERE = Path(__file__).resolve().parent
VIDEO_EVERY, VIDEO_SCALE, COLUMNS = 2, 0.75, 10
PATCHES = ((0, 0), (0, 1), (1, 0), (1, 2))          # fine darkness, fine flicker, wide darkness, wide drawn already


def webp(pictures, columns, quality):
    """same-sized grey pictures side by side on one sheet, as a data address"""
    h, w = pictures[0].shape
    rows = -(-len(pictures) // columns)
    sheet = np.zeros((rows * h, columns * w), np.uint8)
    for k, p in enumerate(pictures):
        sheet[k // columns * h:(k // columns + 1) * h, k % columns * w:(k % columns + 1) * w] = p
    f = io.BytesIO()
    Image.fromarray(sheet).save(f, "WEBP", quality=quality, method=6)
    return dict(src="data:image/webp;base64," + base64.b64encode(f.getvalue()).decode(), columns=columns, w=w, h=h, n=len(pictures))


def flat(points, origin, every=1):
    """x, y, x, y ... to a tenth of a pixel; the last point is always kept"""
    p = np.asarray(points, float)
    k = np.unique(np.r_[np.arange(0, len(p), every), len(p) - 1])
    return [round(float(v), 1) for v in (p[k] - origin).ravel()]


def grown(track, steps, origin):
    """a finished line and the time each of its points was drawn"""
    p, at, t = np.asarray(track.points, float), np.array([s.at for s in steps]), np.array([s.time for s in steps])
    when = t[np.argmin(np.linalg.norm(p[:, None] - at[None], axis=2), axis=1)]
    return flat(p, origin), [round(float(v), 2) for v in when]


def one_step(replay, origin):
    """the longest walk of a thin vessel across a wide one, step by step"""
    crossed = {c["a"] for c in replay.crossings} | {c["b"] for c in replay.crossings}
    walks = [(len(replay.steps_of(t.id)), t.id) for t in replay.tracks if t.id in crossed and np.median(t.diameter) < 25]
    steps = [s for s in replay.steps_of(max(walks)[1]) if s.saw is not None]
    sheets, out = [], []
    for s in steps:
        row = []
        for scale, channel in PATCHES:
            a = s.saw[scale, channel].astype(float)
            if channel == 1:
                lo, hi = np.percentile(a, [2, 98])
                a = 1 - (a - lo) / max(hi - lo, 1e-6)
            elif channel == 0:
                a = 1 - 0.85 * np.sqrt(np.clip(a, 0, 1))         # thin vessels are faint
            row.append((np.clip(a, 0, 1) * 255).astype(np.uint8))
        sheets.append(np.hstack(row))
        a, (x, y) = s.answer, s.at - origin
        out.append(dict(x=round(float(x), 1), y=round(float(y), 1), h=round(s.heading, 3), z=round(s.zoom, 2), t=round(s.time, 2),
                        p=[int(round(100 * float(v))) for v in a.prob], way=None if s.way is None else [round(float(s.way[0]), 2), int(round(100 * s.way[1]))],
                        on=int(round(100 * a.on)), d=int(round(a.diameter)), off=round(float(np.hypot(*a.offset)) * 3.26, 1), j=int(round(100 * a.junction)),
                        drawn=int(round(100 * a.drawn)), flow=round(float(a.along), 2)))
    return dict(sheet=webp(sheets, 5, 60), steps=out)


def places(replay, result, origin, size):
    """one place of each kind that is right by the truth, the surest first"""
    right = {a: b for a, b in result.node_pairs}
    truth = {n.id: n for n in replay.truth.nodes}
    out = {}
    for kind in ("bifurcation", "merge"):
        good = [n for n in replay.graph.nodes if n.kind == kind and n.id in right and truth[right[n.id]].kind == kind]
        out[kind] = max(good, key=lambda n: n.confidence).id
    shift = np.subtract(replay.graph.frame_offset, replay.truth.frame_offset)
    known = np.array([[x.x, x.y] for x in replay.truth.crossovers]) + shift
    nodes = np.array([[n.x, n.y] for n in replay.graph.nodes])
    edge = {e.id: e for e in replay.graph.edges}

    def clear(x):
        """directed on both edges, true, and far from other meeting places, the ends and the picture's border"""
        others = np.array([[q.x, q.y] for q in replay.graph.crossovers if q is not x])
        here = np.array([x.x, x.y])
        if np.linalg.norm(known - here, axis=1).min() > 6 or any(edge[e].direction != "a_to_b" for e in (x.edge_1, x.edge_2)):
            return -1
        ends = np.array([edge[e].path[k] for e in (x.edge_1, x.edge_2) for k in (0, -1)])
        border = min(*(here - origin), *(origin + size - here))
        return min(np.linalg.norm(q - here, axis=1).min() for q in (nodes, others, ends)) if border > 40 else -1
    out["crossover"] = max(replay.graph.crossovers, key=clear).id
    return out


def data(device):
    recording = open_recording("example")
    replay = record(recording, device=device)
    graph, result = replay.graph, score(replay.graph, replay.truth, replay.image)
    origin = np.array(graph.frame_offset, float)
    x0, y0, w, h = int(origin[0]), int(origin[1]), recording.width, recording.height
    video = []
    frames = range(0, len(recording), VIDEO_EVERY)
    top = np.percentile(np.asarray(recording[0], float), 99.7)
    for k in frames:
        a = Image.fromarray(np.clip(np.asarray(recording[k], float) / top * 235, 0, 255).astype(np.uint8))
        video.append(np.asarray(a.resize((int(w * VIDEO_SCALE), int(h * VIDEO_SCALE)), Image.BILINEAR)))
    by = {}
    for s in replay.steps:
        by.setdefault(s.track, []).append(s)
    p, gone = line_probability(replay.tracks, confidence(replay.tracks)), lines_to_leave_out(replay.tracks)
    tracks = []
    for t in replay.tracks:
        path, when = grown(t, by[t.id], origin)
        tracks.append(dict(p=path, t=when, sure=round(float(p.get(t.id, 1)), 2), gone=int(t.id in gone), um=round(float(t.length()) * 3.26)))
    checks = []
    for c in replay.checks:
        for q, off, bad in zip(c.points - origin, np.hypot(*np.reshape(c.offset, (-1, 2)).T), c.bad):
            checks.append([round(c.time, 2), round(float(q[0]), 1), round(float(q[1]), 1), 2 if bad else int(off > 0.3)])
    out = dict(
        um=graph.um_per_px, w=w, h=h, fps=recording.fps, frames=len(recording), end=round(replay.updates[-1].time, 2),
        video=webp(video, COLUMNS, 78), every=VIDEO_EVERY,
        average=webp([q.grey[y0:y0 + h, x0:x0 + w] for q in replay.pictures], 4, 72),
        averages=[[round(q.time, 2), q.frames] for q in replay.pictures],
        tracks=tracks, checks=checks, step=one_step(replay, origin), count=graph.count(),
        asked=len(replay.steps), places=places(replay, result, origin, (w, h)),
        edges=[dict(id=e.id, a=e.a, b=e.b, p=flat(e.path, origin, 3), w=round(float(np.median(2 * e.radius_px)), 1), um=round(float(e.diameter_um)),
                    dir=int(e.direction == "a_to_b"), sure=round(float(max(e.p_a_to_b, 1 - e.p_a_to_b)), 2)) for e in graph.edges],
        nodes=[dict(id=n.id, kind=n.kind, x=round(n.x - x0, 1), y=round(n.y - y0, 1), p={k: round(float(v), 2) for k, v in n.p.items()},
                    arms=[[a.edge, a.flow] for a in n.arms]) for n in graph.nodes],
        crossovers=[dict(id=c.id, x=round(c.x - x0, 1), y=round(c.y - y0, 1), e=[c.edge_1, c.edge_2]) for c in graph.crossovers],
        timing=json.loads((HERE / "spec_sheet_timing.json").read_text()))
    return out


def build(out, device="auto"):
    d = data(device)
    page = (HERE / "spec_sheet.html").read_text(encoding="utf8")
    text = json.dumps(d, separators=(",", ":"), ensure_ascii=False)
    assert page.count("/*DATA*/null") == 1 and "</" not in text
    Path(out).write_text(page.replace("/*DATA*/null", text), encoding="utf8")
    return d


def main(args=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default=str(HERE.parent / "docs" / "spec-sheet.html"))
    p.add_argument("--device", default="auto")
    a = p.parse_args(args)
    d = build(a.out, a.device)
    print(f"{a.out}: {Path(a.out).stat().st_size / 1e6:.2f} MB, {len(d['tracks'])} lines, {d['count']}")


if __name__ == "__main__":
    main()

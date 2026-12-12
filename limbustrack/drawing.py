"""Pictures of a network.

`draw(graph, image)` gives a PIL picture: the averaged picture behind, vessels coloured by flow, width or confidence,
and the places where they meet. `COLOURS` is the one place for colours, so that the notebook, the live view and the spec sheet agree.
A bifurcation is a dot, a merge a square, a place whose type is not known a ring, and a crossover a cross.
"""
import math

import numpy as np

COLOURS = dict(background=(12, 16, 22), vessel=(74, 180, 242), undirected=(158, 166, 178), bifurcation=(255, 165, 31), merge=(240, 120, 216),
               undecided=(235, 238, 242), crossover=(111, 227, 111), open_end=(120, 130, 144), fresh=(255, 224, 102), gone=(255, 92, 92), head=(255, 255, 255))


def grey(darkness, seen=None, top=None):
    """the averaged picture as 8-bit grey, vessels dark on a light ground"""
    a = np.nan_to_num(np.asarray(darkness, float))
    inside = np.ones(a.shape, bool) if seen is None else np.asarray(seen, bool)
    if top is None:
        top = float(np.quantile(a[inside][::7], 0.995)) if inside.any() else 1.0
    out = 205 - 185 * np.clip((a + 0.15 * top) / (1.15 * max(top, 1e-6)), 0, 1)
    return np.where(inside, out, 24).astype(np.uint8)


def ramp(v):
    """0..1 -> a colour from violet over orange to yellow, brighter as it grows"""
    stops = np.array([(84, 39, 143), (177, 42, 144), (225, 100, 98), (252, 166, 54), (240, 240, 60)], float)
    x = float(np.clip(v, 0, 1)) * (len(stops) - 1)
    k = min(int(x), len(stops) - 2)
    return tuple(int(c) for c in stops[k] + (x - k) * (stops[k + 1] - stops[k]))


def edge_colour(edge, by):
    if by == "flow":
        return COLOURS["vessel"] if edge.direction == "a_to_b" else COLOURS["undirected"]
    if by == "confidence":
        return COLOURS["undirected"] if edge.confidence is None else ramp((edge.confidence - 0.4) / 0.6)
    if by == "width":
        d = edge.diameter_um if edge.diameter_um is not None else 2 * float(np.median(edge.radius_px)) * 3.26
        return ramp(math.log(max(d, 5) / 5) / math.log(20))
    if by == "vessel":
        import colorsys
        return tuple(int(255 * c) for c in colorsys.hsv_to_rgb(((edge.vessel or 0) * 0.61803) % 1, 0.55, 1.0))
    raise ValueError(f"colour by flow, confidence, width or vessel, not by {by!r}")


def ribbon(pen, points, width, colour):
    """a smooth line of any width (a wide line drawn through points a pixel apart would fray)"""
    step = max(1, int(width / 6))
    points = points[::step] + ([points[-1]] if (len(points) - 1) % step else [])
    pen.line(points, fill=colour, width=int(width), joint="curve")


def draw(graph, image=None, by="flow", box=None, scale=2.0, nodes=True, crossovers=True, arrows=True, open_ends=False, line=None):
    """box: (x0, y0, x1, y1) in canvas px, the part to show; scale: picture px per canvas px; line: line width in
    picture px (None: as wide as the vessel, see-through)"""
    from PIL import Image, ImageDraw
    if box is None:
        box = (0, 0, graph.canvas.get("width") or 1, graph.canvas.get("height") or 1)
        if image is not None and np.asarray(image.seen).any():
            ys, xs = np.nonzero(image.seen)
            box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    size = (max(1, int((x1 - x0) * scale)), max(1, int((y1 - y0) * scale)))
    if image is not None:
        back = Image.fromarray(grey(image.darkness, image.seen)[max(y0, 0):y1, max(x0, 0):x1]).resize(size, Image.BICUBIC).convert("RGB")
    else:
        back = Image.new("RGB", size, COLOURS["background"])
    to = lambda P: [(float((x - x0 + 0.5) * scale), float((y - y0 + 0.5) * scale)) for x, y in np.atleast_2d(P)]
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    pen = ImageDraw.Draw(layer)
    for e in sorted(graph.edges, key=lambda e: -float(np.median(e.radius_px))):
        w = line or max(2, int(round(2 * float(np.median(e.radius_px)) * scale)))
        ribbon(pen, to(e.path), w, edge_colour(e, by) + ((255,) if line else (110,)))
        if not line:
            pen.line(to(e.path), fill=edge_colour(e, by) + (255,), width=max(1, int(round(0.7 * scale))), joint="curve")
    if arrows:
        for e in graph.edges:
            length = e.length_px()
            if e.direction == "a_to_b" and length >= 24:
                for s in np.arange(length / 2 % 90 if length > 90 else length / 2, length - 6, 90.0):
                    p, q = e.at(s), e.at(min(s + 6, length))
                    d = (q - p) / (np.linalg.norm(q - p) + 1e-9)
                    n, size_ = np.array([-d[1], d[0]]), 5.0
                    pen.polygon(to(np.array([p + d * size_, p - 0.4 * d * size_ + 0.7 * n * size_, p - 0.4 * d * size_ - 0.7 * n * size_])), fill=(255, 255, 255, 235))
    r = 3.2 * scale

    def mark(x, y, kind, shape):
        (cx, cy), c = to((x, y))[0], COLOURS[kind] + (255,)
        if shape == "dot":
            pen.ellipse((cx - r, cy - r, cx + r, cy + r), fill=c, outline=(10, 12, 16, 255), width=max(1, int(scale / 2)))
        elif shape == "square":
            pen.rectangle((cx - 0.9 * r, cy - 0.9 * r, cx + 0.9 * r, cy + 0.9 * r), fill=c, outline=(10, 12, 16, 255), width=max(1, int(scale / 2)))
        elif shape == "ring":
            pen.ellipse((cx - r, cy - r, cx + r, cy + r), outline=c, width=max(2, int(scale)))
        else:
            for a, b in ((-1, -1), (-1, 1)):
                pen.line((cx + a * r, cy + b * r, cx - a * r, cy - b * r), fill=c, width=max(2, int(scale)))

    if open_ends:
        for o in graph.open_ends:
            mark(o.x, o.y, "open_end", "ring")
    if crossovers:
        for x in graph.crossovers:
            mark(x.x, x.y, "crossover", "cross")
    if nodes:
        for n in graph.nodes:
            mark(n.x, n.y, n.kind, dict(bifurcation="dot", merge="square").get(n.kind, "ring"))
    return Image.alpha_composite(back.convert("RGBA"), layer).convert("RGB")


def draw_update(update, picture, to_xy=lambda P: P):
    """an Update drawn on an 8-bit grey or RGB picture (changed in place and returned; used while the tracker runs).
    to_xy turns canvas positions (n, 2) into positions in the picture"""
    import cv2
    if picture.ndim == 2:
        picture = cv2.cvtColor(picture, cv2.COLOR_GRAY2RGB)
    pts = lambda P: np.round(np.asarray(to_xy(np.asarray(P, float))) * 16).astype(np.int32).reshape(-1, 1, 2)
    for P, fresh in zip(update.lines, update.fresh):
        q, start = pts(P), 0
        for end in list(np.flatnonzero(np.diff(fresh.astype(np.int8))) + 1) + [len(P)]:
            colour = COLOURS["fresh"] if fresh[start] else COLOURS["vessel"]
            cv2.polylines(picture, [q[max(start - 1, 0):end]], False, colour, 2, cv2.LINE_AA, 4)
            start = end
    for P in update.taken_back:
        cv2.polylines(picture, [pts(P)], False, COLOURS["gone"], 2, cv2.LINE_AA, 4)
    if update.heads:
        for x, y in pts(np.array(update.heads)).reshape(-1, 2) / 16:
            cv2.circle(picture, (int(x), int(y)), 3, COLOURS["head"], -1, cv2.LINE_AA)
    return picture

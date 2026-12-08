"""The recorder's Analysis tab, and the burst vessel network the Review tab
shows.

    steps     limbusmap --keep-steps keeps every intermediate field and graph
              of a burst's processing (limbusmap/steps.py: steps/steps.json,
              images and vector layers). The tab pages through them in the
              order of the processing, each with what it is in one line, its
              key parameters and its numbers, in the Map tab's zoom/pan
              viewer. Every step keeps the view (zoom and position), so one
              place can be followed through the processing.
    map       a session's map (mosaic, coverage, merged network) as a short
              gallery of its own, with its bursts' galleries a click away
    network   a burst's vessels (fit/network.json joined with the burst's
              statistics, stats/vessels.csv) coloured by red-cell speed or by
              diameter class, with junctions, crossings, T-contacts and flow
              arrows: the last step of the gallery, and the Review tab's
              "Vessel network" view
    runs      a burst without its steps is processed with them
              (python -m limbusmap FOLDER --bursts NAME --no-map --keep-steps)
              through the Map tab's queue: one analysis at a time, at the
              lowest priority, suspended while the camera captures
    annotator the vessel annotator whose result is shown: the non-learning
              pipeline (default) or a learned one (limbusmap/annotators.py:
              the learned tracker's network, its learned diameter and the
              heat map's provisional junctions), each in its own folder of
              the burst's output. A burst is processed with every annotator
              that can run here (torch and the weights present), so the
              choice switches between results side by side

Nothing of the pipeline runs in the recorder's own process: everything shown
is read from the files limbusmap writes.
"""
import os

import numpy as np
import cv2
from PyQt5 import QtCore, QtGui, QtWidgets

import maptab
from limbusmap import annotators as AN
from maptab import UM_PER_PX, read_json, read_csv, num, truthy, fmt, short, open_path, MapView

MEASURED_UM, RESOLVED_UM = 30.0, 20.0         # limbusmap/vstats.py
CLASS_COL = {"measured": "#257de0", "provisional": "#f47230", "unresolved": "#00b894", "unknown": "#a8a8a8"}   # limbusmap/vfig.py
CLASS_WIDTH = {"measured": 3.2, "provisional": 2.3, "unresolved": 1.5, "unknown": 1.2}
CLASS_TEXT = {"measured": "30 µm and up (fitted width)", "provisional": "20-30 µm (fitted width)",
              "unresolved": "under 20 µm (from contrast)", "unknown": "no diameter"}
NO_SPEED = "#969696"
NODE_STYLE = {"junction": ("dot", "#ffffff", 4, "junction"), "t-contact": ("ring", "#ffffff", 5, "T-contact"),
              "crossing": ("ring", "#ffeb00", 7, "crossing"), "contact": ("ring", "#ffb000", 7, "contact (shared stretch)")}
PROVISIONAL_STYLE = {"junctions": ("dot", "#c058ff", 5, "heat-map junction (provisional)")}
SPEED_BINS = 16
# switching annotators keeps the step, or goes to its counterpart: the non-learning continuity stage <-> the tracker
STEP_COUNTERPART = {"continuity": "tracker", "thin": "tracker", "tracker": "thin", "seeds": "geometry", "heat_junctions": "thin",
                    "heat_crossings": "thin", "learned_diameter": "thin"}
MAP_STEPS = [
    ("map_mosaic", "Map", "Mosaic", "Each burst's stabilised mean, placed by the joint registration of all the bursts and blended at the seams.",
     "map_mosaic.jpg", "field"),
    ("map_network", "Map", "Merged network", "The bursts' networks cut to their own parts of the map and joined across the seams: colour = red-cell "
     "speed (grey: none reportable), width = diameter class; junctions white dots, T-contacts white rings, crossings yellow rings.",
     "map_network.jpg", "field"),
    ("map_coverage", "Map", "Coverage", "Where tissue was seen and by how many bursts, the gaps inside the mapped area (red hatching), each burst outlined "
     "and numbered in recording order.", "coverage.png", "chart"),
]


def d_class(d, src=""):
    """limbusmap/vstats.py's class: a diameter from contrast is unresolved whatever its value"""
    if not np.isfinite(d):
        return "unknown"
    src = src or ("width" if d > RESOLVED_UM else "contrast")
    return "unresolved" if src != "width" else "measured" if d >= MEASURED_UM else "provisional"


def _plasma():
    """matplotlib's 'plasma' without its darkest eighth (limbusmap/sessionmap.speed_cmap), from OpenCV's table"""
    lut = cv2.applyColorMap(np.arange(256, dtype=np.uint8)[:, None], cv2.COLORMAP_PLASMA)[:, 0, ::-1]
    return [tuple(int(c) for c in lut[int(round((0.14 + 0.83 * t) * 255))]) for t in np.linspace(0, 1, SPEED_BINS)]


PLASMA = _plasma()


def speed_hex(v, vmax):
    if not np.isfinite(v):
        return NO_SPEED
    r, g, b = PLASMA[int(np.clip(v / max(vmax, 1e-9), 0, 1) * (SPEED_BINS - 1) + 0.5)]
    return "#%02x%02x%02x" % (r, g, b)


def burst_out(burst_dir):
    """where limbusmap writes a burst's outputs when the burst's own folder is the session (Review, Analysis) or when
    a Map-tab session holds it: <folder of the burst>/limbusmap/bursts/<name>"""
    burst_dir = os.path.abspath(burst_dir)
    return os.path.join(os.path.dirname(burst_dir), "limbusmap", "bursts", short(burst_dir))


def confirm_redo(parent, name):
    """asked before limbusmap --redo replaces a burst's results"""
    return QtWidgets.QMessageBox.question(
        parent, "Process again",
        f"Process {name} again from its frames, with every step kept?\nIts earlier results are replaced, and its "
        "annotated playback is made again if it had one (a map that uses it shows the new ones once it is built "
        "again).") == QtWidgets.QMessageBox.Yes


# ---- a burst's network -----------------------------------------------------------

class BurstNetwork:
    """fit/network.json of a burst, with each vessel's speed and diameter from
    its statistics (stats/vessels.csv: the corrected estimator) where the
    statistics exist, else the fit's own"""

    def __init__(self, d):
        j = read_json(os.path.join(d, "fit", "network.json"))
        if not j or "vessels" not in j:
            raise FileNotFoundError(os.path.join(d, "fit", "network.json"))
        self.dir = d
        self.canvas = j.get("canvas")
        self.fps = float(j.get("fps") or 0.0)
        rows = {}
        for r in read_csv(os.path.join(d, "stats", "vessels.csv")):
            try:
                rows[int(r["vessel"])] = r
            except (KeyError, ValueError):
                pass
        self.from_stats = bool(rows)
        self.vessels = []
        for v in j["vessels"]:
            P = np.asarray(v.get("xy") or [], float).reshape(-1, 2)
            if len(P) < 2:
                continue
            r = rows.get(int(v["id"]))
            if r is not None:
                rep = truthy(r.get("speed_reportable"))
                signed = num(r.get("speed_px_frame"))
                speed = num(r.get("speed_um_s")) if rep else float("nan")
                d_um = num(r.get("d_um"))
            else:
                rep = bool(v.get("reportable"))
                signed = num(v.get("v_px_frame"))
                speed = abs(signed) * UM_PER_PX * self.fps if rep and np.isfinite(signed) else float("nan")
                d_um = num(v.get("d_um"))
            sign = (1 if signed > 0 else -1 if signed < 0 else 0) if rep and np.isfinite(signed) else 0
            cls = r.get("d_class") if r is not None and np.isfinite(d_um) else None
            if cls not in CLASS_COL:
                cls = d_class(d_um, v.get("d_from") or "")
            dl = num(r.get("d_learned_um")) if r is not None and "d_learned_um" in r else num(v.get("d_learned_um"))
            self.vessels.append(dict(id=int(v["id"]), P=P, speed=speed, sign=sign, d_um=d_um, d_class=cls, d_learned=dl))
        self.nodes = [n for n in j.get("nodes", []) if n.get("kind") in NODE_STYLE]
        self.annotator = j.get("annotator") or AN.DEFAULT
        self.provisional = j.get("provisional") or {}
        sp = np.array([v["speed"] for v in self.vessels], float)
        sp = sp[np.isfinite(sp)]
        self.vmax = max(100.0, round(float(np.percentile(sp, 95)) / 100.0) * 100.0) if len(sp) else 1000.0
        self.speeds = sp

    def counts(self):
        out = {}
        for n in self.nodes:
            out[n["kind"]] = out.get(n["kind"], 0) + 1
        return out

    def summary(self):
        c = self.counts()
        rows = [("Vessels", f"{len(self.vessels)}"),
                ("With a speed", f"{len(self.speeds)}" + (f", median {np.median(self.speeds):.0f} µm/s" if len(self.speeds) else "")),
                ("Junctions", f"{c.get('junction', 0)}"), ("T-contacts", f"{c.get('t-contact', 0)}"),
                ("Crossings", f"{c.get('crossing', 0) + c.get('contact', 0)}"),
                ("Speeds from", "the statistics (corrected estimator)" if self.from_stats else "the fit (lag search); no statistics yet")]
        if self.annotator != AN.DEFAULT:
            rows.insert(0, ("Annotator", AN.label(self.annotator)))
            pairs = [(v["d_learned"], v["d_um"]) for v in self.vessels if np.isfinite(v["d_learned"]) and np.isfinite(v["d_um"]) and v["d_um"] > 0]
            rows.append(("Learned diameter", f"{len(pairs)} vessels under {AN.LEARNED_D_MAX_UM:.0f} µm" +
                         (f", median {np.median([a for a, _ in pairs]):.1f} µm, {np.median([a / b for a, b in pairs]):.2f} × the fitted value" if pairs else "")))
            pv = self.provisional
            if pv:
                rows.append(("Heat-map junctions (provisional)", f"{len(pv.get('confirmed', []))} of the network's junctions confirmed, "
                             f"{len(pv.get('junctions', []))} added"))
        return rows

    def layer(self, mode="speed", lines=True, nodes=True, arrows=True, provisional=True):
        """the network as a vector layer (limbusmap/steps.py's format); a learned annotator's provisional heat-map
        junctions with it unless provisional=False"""
        paths, marks, arr = {}, [], {}
        order = sorted(self.vessels, key=lambda v: (np.isfinite(v["speed"]), v["d_um"] if np.isfinite(v["d_um"]) else 0.0))
        for v in order:
            col = speed_hex(v["speed"], self.vmax) if mode == "speed" else CLASS_COL[v["d_class"]]
            w = CLASS_WIDTH[v["d_class"]]
            if lines:
                paths.setdefault((col, w), []).append([round(float(x), 1) for x in v["P"].ravel()])
            P = v["P"]
            if arrows and v["sign"] and len(P) >= 12:
                m = len(P) // 2
                t = P[min(m + 3, len(P) - 1)] - P[max(m - 3, 0)]
                n = float(np.hypot(*t))
                if n > 0:
                    t = t / n * v["sign"]
                    arr.setdefault(col if mode == "speed" else "#ffffff", []).extend([float(P[m, 0]), float(P[m, 1]), float(t[0]), float(t[1])])
        out = dict(paths=[dict(color=c, width=w, label=None, lines=L) for (c, w), L in paths.items()], marks=[], arrows=[])
        if nodes:
            for kind, (shape, col, size, label) in NODE_STYLE.items():
                xy = [c for n in self.nodes if n["kind"] == kind for c in (n["x"], n["y"])]
                if xy:
                    marks.append(dict(shape=shape, color=col, size=size, label=label, xy=xy))
            if provisional:
                for key, (shape, col, size, label) in PROVISIONAL_STYLE.items():
                    xy = [c for n in self.provisional.get(key, []) for c in (n["x"], n["y"])]
                    if xy:
                        marks.append(dict(shape=shape, color=col, size=size, label=label, xy=xy))
            out["marks"] = marks
        out["arrows"] = [dict(color=c, size=9, label="flow", xy=xy) for c, xy in arr.items()]
        return out

    def legend(self, mode):
        """[(colour, width, text)] for the lines, then the symbols"""
        if mode == "speed":
            L = [(speed_hex(self.vmax * k / 3, self.vmax), 2.4, f"{self.vmax * k / 3:.0f} µm/s") for k in range(4)]
            L.append((NO_SPEED, 2.0, "no reportable speed"))
        else:
            L = [(CLASS_COL[c], CLASS_WIDTH[c], CLASS_TEXT[c]) for c in ("measured", "provisional", "unresolved")]
        return L


def background_pixmap(d):
    """the burst's stabilised mean: steps/mean.jpg, else the field's mean8"""
    p = os.path.join(d, "steps", "mean.jpg")
    if os.path.isfile(p):
        pm = QtGui.QPixmap(p)
        if not pm.isNull():
            return pm
    try:
        with np.load(os.path.join(d, "field", "maps.npz")) as m:
            g = np.ascontiguousarray(np.where(m["mean8"] > 0, m["mean8"], 40).astype(np.uint8))
        h, w = g.shape
        return QtGui.QPixmap.fromImage(QtGui.QImage(g.data, w, h, w, QtGui.QImage.Format_Grayscale8).copy())
    except Exception:
        return QtGui.QPixmap()


# ---- drawing vector layers -------------------------------------------------------

class MarksItem(QtWidgets.QGraphicsItem):
    """Points (dots, rings, squares) and arrows of one layer, drawn at a fixed
    size on the screen whatever the zoom; one item for all of them."""
    MARGIN = 800.0          # scene px: a 16 px symbol at the viewer's least zoom (0.02)

    def __init__(self, marks, arrows):
        super().__init__()
        self.setFlag(QtWidgets.QGraphicsItem.ItemUsesExtendedStyleOption, True)
        self.marks = [(m.get("shape", "dot"), QtGui.QColor(m.get("color", "#ffffff")), float(m.get("size", 4)),
                       np.asarray(m.get("xy") or [], float).reshape(-1, 2)) for m in marks]
        self.arrows = [(QtGui.QColor(a.get("color", "#ffffff")), float(a.get("size", 9)),
                        np.asarray(a.get("xy") or [], float).reshape(-1, 4)) for a in arrows]
        pts = [m[3] for m in self.marks] + [a[2][:, :2] for a in self.arrows]
        pts = np.vstack(pts) if pts else np.zeros((0, 2))
        if len(pts):
            lo, hi = pts.min(0), pts.max(0)
            self.rect = QtCore.QRectF(lo[0], lo[1], hi[0] - lo[0], hi[1] - lo[1]).adjusted(-self.MARGIN, -self.MARGIN, self.MARGIN, self.MARGIN)
        else:
            self.rect = QtCore.QRectF()

    def boundingRect(self):
        return self.rect

    def paint(self, painter, option, widget=None):
        t = painter.worldTransform()
        sx, sy, dx, dy = t.m11(), t.m22(), t.dx(), t.dy()
        ex = option.exposedRect.adjusted(-60, -60, 60, 60) if option is not None else self.rect
        x0, y0, x1, y1 = ex.left(), ex.top(), ex.right(), ex.bottom()
        painter.save()
        painter.resetTransform()
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        black = QtGui.QPen(QtGui.QColor(0, 0, 0, 200), 1.0)
        for shape, col, size, xy in self.marks:
            if not len(xy):
                continue
            sel = (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)
            for x, y in xy[sel]:
                c = QtCore.QPointF(sx * x + dx, sy * y + dy)
                if shape == "ring":
                    painter.setBrush(QtCore.Qt.NoBrush)
                    painter.setPen(QtGui.QPen(QtGui.QColor(0, 0, 0, 200), 4.0))
                    painter.drawEllipse(c, size, size)
                    painter.setPen(QtGui.QPen(col, 2.0))
                    painter.drawEllipse(c, size, size)
                elif shape == "square":
                    painter.setPen(black)
                    painter.setBrush(col)
                    painter.drawRect(QtCore.QRectF(c.x() - size, c.y() - size, 2 * size, 2 * size))
                else:
                    painter.setPen(black)
                    painter.setBrush(col)
                    painter.drawEllipse(c, size, size)
        for col, size, a in self.arrows:
            if not len(a):
                continue
            sel = (a[:, 0] >= x0) & (a[:, 0] <= x1) & (a[:, 1] >= y0) & (a[:, 1] <= y1)
            painter.setPen(black)
            painter.setBrush(col)
            for x, y, ux, uy in a[sel]:
                vx, vy = ux * sx, uy * sy
                n = (vx * vx + vy * vy) ** 0.5
                if n <= 0:
                    continue
                vx, vy = vx / n, vy / n
                cx, cy = sx * x + dx, sy * y + dy
                tip = QtCore.QPointF(cx + vx * size, cy + vy * size)
                l = QtCore.QPointF(cx - vx * size * 0.6 - vy * size * 0.6, cy - vy * size * 0.6 + vx * size * 0.6)
                r = QtCore.QPointF(cx - vx * size * 0.6 + vy * size * 0.6, cy - vy * size * 0.6 - vx * size * 0.6)
                painter.drawPolygon(QtGui.QPolygonF([tip, l, QtCore.QPointF(cx - vx * size * 0.25, cy - vy * size * 0.25), r]))
        painter.restore()


def add_vectors(scene, layer, z=5):
    """a vector layer as one group of items in the scene (lines with cosmetic pens: their width is on the screen)"""
    group = QtWidgets.QGraphicsItemGroup()
    scene.addItem(group)
    group.setZValue(z)
    for p in layer.get("paths", []):
        path = QtGui.QPainterPath()
        for a in p.get("lines", []):
            if len(a) < 4:
                continue
            path.moveTo(a[0], a[1])
            for i in range(2, len(a) - 1, 2):
                path.lineTo(a[i], a[i + 1])
        pen = QtGui.QPen(QtGui.QColor(p.get("color", "#38c8ff")), float(p.get("width") or 1.5))
        pen.setCosmetic(True)
        pen.setCapStyle(QtCore.Qt.RoundCap)
        pen.setJoinStyle(QtCore.Qt.RoundJoin)
        item = QtWidgets.QGraphicsPathItem(path)
        item.setPen(pen)
        group.addToGroup(item)
    if layer.get("marks") or layer.get("arrows"):
        group.addToGroup(MarksItem(layer.get("marks", []), layer.get("arrows", [])))
    return group


def legend_entries(layer):
    """[(colour, kind, text)] of a vector layer's labelled parts"""
    out, seen = [], set()
    for p in layer.get("paths", []):
        if p.get("label") and p["label"] not in seen:
            seen.add(p["label"])
            out.append((p["color"], "line", p["label"]))
    for m in layer.get("marks", []):
        if m.get("label") and m["label"] not in seen:
            seen.add(m["label"])
            out.append((m["color"], m.get("shape", "dot"), m["label"]))
    return out


def swatch(colour, kind, w=22, h=14):
    pm = QtGui.QPixmap(w, h)
    pm.fill(QtGui.QColor("#303030"))
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    col = QtGui.QColor(colour)
    if kind == "line":
        p.setPen(QtGui.QPen(col, 3))
        p.drawLine(3, h // 2, w - 3, h // 2)
    elif kind == "ring":
        p.setPen(QtGui.QPen(col, 2))
        p.drawEllipse(QtCore.QPointF(w / 2, h / 2), 5, 5)
    elif kind == "square":
        p.fillRect(w // 2 - 4, h // 2 - 4, 8, 8, col)
    else:
        p.setBrush(col)
        p.setPen(QtGui.QPen(QtGui.QColor("#000000"), 1))
        p.drawEllipse(QtCore.QPointF(w / 2, h / 2), 4, 4)
    p.end()
    return pm


# ---- the viewer ------------------------------------------------------------------

class StepView(MapView):
    """The Map tab's viewer (wheel to zoom about the pointer, drag to pan,
    double-click to fit) that keeps its view from one step to the next."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.auto = True        # fitted, and refitted when resized, until zoomed or panned

    def scrollContentsBy(self, dx, dy):
        super().scrollContentsBy(dx, dy)
        if self._press is not None:         # dragged by hand
            self.auto = False

    def wheelEvent(self, event):
        self.auto = False
        super().wheelEvent(event)

    def zoom_by(self, f):
        """zoom about the centre, as the wheel does about the pointer"""
        self.auto = False
        self.scale(f, f)

    def fit(self):
        super().fit()
        self.auto = True

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.auto and self._fitted:
            self.fit()

    def clear(self):
        super().clear()
        self.scene().setSceneRect(QtCore.QRectF())          # back to following the items

    def state(self):
        """(transform, scene point at the centre, fitted): a fitted view is shown fitted again, at its own size"""
        return (QtGui.QTransform(self.transform()), self.mapToScene(self.viewport().rect().center()), self.auto)

    def set_state(self, st):
        if st is None:
            return
        if st[2]:
            self.fit()
        else:
            self.setTransform(st[0])
            self.centerOn(st[1])
            self._fitted = True
            self.auto = False

    def lock_extent(self):
        """the scene is the base layer's extent: symbols drawn at a fixed screen size reach far beyond their points
        (MarksItem), and must not let the view pan off the image"""
        base = self.layers.get("base")
        if base is not None:
            r = base.sceneBoundingRect()
            m = 0.02 * max(r.width(), r.height())
            self.scene().setSceneRect(r.adjusted(-m, -m, m, m))

    def message(self, text):
        self.clear()
        item = self.scene().addText(text)
        item.setDefaultTextColor(QtGui.QColor("#bbbbbb"))
        item.setTextWidth(520)
        self.layers["base"] = item
        self.resetTransform()
        self.centerOn(item)
        self._fitted = True


def add_image(view, name, path, z, opacity=1.0, base=False):
    pm = QtGui.QPixmap(path)
    if pm.isNull():
        return None
    item = view.add_layer("base" if base else name, pm, opacity=opacity, z=z)
    return item


# ---- galleries -------------------------------------------------------------------

class Gallery:
    """What one entry of the Analysis tab shows: a burst's steps or a map's"""

    def __init__(self, kind, folder, label, steps, background=None, network=None, why=None, burst_dir=None):
        self.kind, self.folder, self.label = kind, folder, label
        self.steps, self.background, self.network, self.why = steps, background, network, why
        self.burst_dir = burst_dir
        self.canvas = None
        self.annotator = AN.DEFAULT

    @staticmethod
    def of_burst(d, burst_dir=None, annotator=AN.DEFAULT):
        """the burst's steps and network as `annotator` (limbusmap/annotators.py) made them"""
        man = read_json(os.path.join(d, "steps", "steps.json" if annotator == AN.DEFAULT else f"steps-{annotator}.json"))
        net = None
        try:
            net = BurstNetwork(AN.out_dir(d, annotator))
        except Exception:
            pass
        name = os.path.basename(os.path.normpath(d))
        if not man:
            fit = read_json(os.path.join(AN.out_dir(d, annotator), "fit.json"), {})
            if annotator != AN.DEFAULT and not fit:
                miss = AN.missing(annotator)
                why = (f"This burst has not been annotated by the {AN.label(annotator)} yet."
                       + (" It cannot run here: " + "; ".join(miss) + "." if miss else
                          " Press \"Process with steps\" to process it again with every annotator that can run here."))
            else:
                why = ("This burst was processed without its steps." if fit.get("ok") else
                       f"This burst has no fit: {fit.get('why')}" if fit else "This burst has not been processed yet.")
            g = Gallery("burst", d, name, [], network=net, why=why, burst_dir=burst_dir)
            g.annotator = annotator
            return g
        bg = man.get("background")
        g = Gallery("burst", d, name, man.get("steps", []), background=os.path.join(d, "steps", bg) if bg else None, network=net,
                    burst_dir=burst_dir)
        g.canvas = man.get("canvas")
        g.annotator = annotator
        return g

    @staticmethod
    def of_map(d, label):
        steps = []
        for sid, group, title, explain, f, space in MAP_STEPS:
            e = dict(id=sid, group=group, title=title, explain=explain, params={}, stats={}, vectors=[], background=False, space=space,
                     images=[dict(file=f, label=title)])
            if not os.path.isfile(os.path.join(d, f)):
                e["missing"] = f"{f} is not in {d}"
            steps.append(e)
        net = read_json(os.path.join(d, "network.json"), {})
        if net:
            steps[1]["stats"] = {k: net.get(k) for k in ("vessels", "length_mm", "junctions", "t_contacts", "crossings", "median_speed_um_s",
                                                          "median_d_um", "stitched_vessels", "area_mm2", "gap_mm2") if k in net}
        g = Gallery("map", d, label, steps)
        g.bursts = list(net.get("bursts") or [])
        return g

    def path(self, f):
        return os.path.join(self.folder, "steps", f) if self.kind == "burst" else os.path.join(self.folder, f)


def find_entries(roots):
    """(kind, label, folder) of every burst limbusmap has processed and every map, under these folders: each folder's
    own limbusmap/ output and those of the session folders in it"""
    out, seen = [], set()

    def scan(base):
        lm = os.path.join(base, "limbusmap")
        if not os.path.isdir(lm):
            return
        where = os.path.basename(os.path.normpath(base))
        for n in sorted(os.listdir(lm)):
            d = os.path.join(lm, n)
            if (n == "map" or n.startswith("map_island")) and os.path.isfile(os.path.join(d, "map_mosaic.jpg")):
                key = os.path.normcase(os.path.abspath(d))
                if key not in seen:
                    seen.add(key)
                    out.append(("map", f"Map of {where}" + ("" if n == "map" else f" ({n[4:].replace('_', ' ')})"), d))
        bd = os.path.join(lm, "bursts")
        if os.path.isdir(bd):
            for n in sorted(os.listdir(bd), reverse=True):
                d = os.path.join(bd, n)
                if os.path.isfile(os.path.join(d, "plan.json")):
                    key = os.path.normcase(os.path.abspath(d))
                    if key not in seen:
                        seen.add(key)
                        has = os.path.isfile(os.path.join(d, "steps", "steps.json"))
                        out.append(("burst", f"{n}  ({where})" + ("" if has else "  - no steps kept"), d))

    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        scan(root)
        try:
            subs = sorted(os.listdir(root))
        except OSError:
            subs = []
        for n in subs:
            s = os.path.join(root, n)
            if os.path.isdir(s) and not n.startswith(("burst_", "limbusmap")) and os.path.isdir(os.path.join(s, "limbusmap")):
                scan(s)
    return out


class AnalysisTab(QtWidgets.QWidget):
    def __init__(self, main, parent=None):
        super().__init__(parent)
        self.main = main
        self.gallery = None
        self.index = 0
        self.items = {}             # layer key -> item, for the step in view
        self.checks = {}            # layer key -> checkbox
        self.field_state = None     # the field view's zoom and position, kept from step to step
        self.waiting = None         # (folder, name) of a burst being processed for the tab
        self._kept_view = None      # the view kept while the annotator is switched (the same place, another annotator)
        self._build_ui()
        mt = getattr(main, "map_tab", None)
        if mt is not None:
            mt.bursts_line.connect(self._job_line)
            mt.bursts_done.connect(self._job_done)
            mt.env_ready.connect(self._update_buttons)

    # ---- layout ----
    def _build_ui(self):
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("<b>Recording</b>"))
        self.source = QtWidgets.QComboBox()
        self.source.setMinimumWidth(360)
        self.source.activated.connect(lambda _i: self._load_source())
        top.addWidget(self.source, 1)
        top.addWidget(QtWidgets.QLabel("Annotator"))
        self.annotator = QtWidgets.QComboBox()
        for m in AN.ORDER:
            self.annotator.addItem(AN.label(m), m)
            self.annotator.setItemData(self.annotator.count() - 1, f"{AN.label(m)}: {AN.MODES[m]['what']}", QtCore.Qt.ToolTipRole)
        self.annotator.setToolTip("Whose vessel network the steps and the network show: the non-learning pipeline, or a\n"
                                  "learned annotator (its own network, its learned diameter, provisional heat-map junctions).\n"
                                  "A burst is processed with every annotator that can run here, side by side.")
        self.annotator.activated.connect(lambda _i: self._annotator_changed())
        top.addWidget(self.annotator)
        refresh = QtWidgets.QPushButton("⟳ Refresh")
        refresh.clicked.connect(lambda: self.refresh())
        top.addWidget(refresh)
        self.process_btn = QtWidgets.QPushButton("Process with steps")
        self.process_btn.setToolTip("Process this burst again from its frames with every step kept\n"
                                    "(limbusmap --keep-steps; about 3 min per second of in-focus burst),\n"
                                    "annotated by every annotator that can run here (a few minutes more for each learned one).\n"
                                    "It runs at the lowest priority and pauses while the camera captures.")
        self.process_btn.clicked.connect(self._process_clicked)
        top.addWidget(self.process_btn)
        choose = QtWidgets.QPushButton("Open burst…")
        choose.setToolTip("A recorder burst folder (burst_...): its steps, or process it with its steps")
        choose.clicked.connect(self._choose_burst)
        top.addWidget(choose)
        lay.addLayout(top)
        self.banner = QtWidgets.QLabel()
        self.banner.setWordWrap(True)
        self.banner.hide()
        lay.addWidget(self.banner)

        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        lay.addWidget(split, 1)
        self.step_list = QtWidgets.QListWidget()
        self.step_list.setMinimumWidth(240)
        self.step_list.currentRowChanged.connect(self._row_changed)
        split.addWidget(self.step_list)

        mid = QtWidgets.QWidget()
        ml = QtWidgets.QVBoxLayout(mid)
        ml.setContentsMargins(0, 0, 0, 0)
        bar = QtWidgets.QHBoxLayout()
        self.prev_btn = QtWidgets.QPushButton("◀ Previous")
        self.prev_btn.clicked.connect(lambda: self.page(-1))
        self.next_btn = QtWidgets.QPushButton("Next ▶")
        self.next_btn.clicked.connect(lambda: self.page(1))
        self.counter = QtWidgets.QLabel("-")
        self.counter.setMinimumWidth(60)
        bar.addWidget(self.prev_btn)
        bar.addWidget(self.next_btn)
        bar.addWidget(self.counter)
        bar.addSpacing(12)
        self.bg_check = QtWidgets.QCheckBox("Stabilised mean under it")
        self.bg_check.setChecked(True)
        self.bg_check.toggled.connect(lambda on: self._set_visible("background", on))
        bar.addWidget(self.bg_check)
        self.net_check = QtWidgets.QCheckBox("Final network")
        self.net_check.setToolTip("The burst's final network over every step")
        self.net_check.toggled.connect(lambda _on: self._network_overlay())
        bar.addWidget(self.net_check)
        self.mode = QtWidgets.QComboBox()
        self.mode.addItem("by speed", "speed")
        self.mode.addItem("by diameter class", "diameter")
        self.mode.activated.connect(lambda _i: self._mode_changed())
        bar.addWidget(self.mode)
        bar.addWidget(QtWidgets.QLabel("Opacity"))
        self.opacity = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.opacity.setRange(10, 100)
        self.opacity.setValue(100)
        self.opacity.setFixedWidth(90)
        self.opacity.valueChanged.connect(self._opacity_changed)
        bar.addWidget(self.opacity)
        bar.addStretch(1)
        fit = QtWidgets.QPushButton("Fit")
        fit.clicked.connect(self._fit)
        bar.addWidget(fit)
        ml.addLayout(bar)
        self.layer_bar = QtWidgets.QHBoxLayout()
        self.layer_bar.setContentsMargins(0, 0, 0, 0)
        ml.addLayout(self.layer_bar)
        self.view = StepView()
        ml.addWidget(self.view, 1)
        self.legend = QtWidgets.QGridLayout()
        self.legend.setContentsMargins(0, 0, 0, 0)
        self.legend.setHorizontalSpacing(4)
        ml.addLayout(self.legend)
        split.addWidget(mid)

        side = QtWidgets.QWidget()
        sl = QtWidgets.QVBoxLayout(side)
        sl.setContentsMargins(4, 0, 0, 0)
        self.title = QtWidgets.QLabel("")
        self.title.setWordWrap(True)
        self.title.setStyleSheet("font-size: 15px; font-weight: bold;")
        sl.addWidget(self.title)
        self.explain = QtWidgets.QLabel("")
        self.explain.setWordWrap(True)
        self.explain.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        sl.addWidget(self.explain)
        self.params_box = QtWidgets.QGroupBox("Parameters")
        self.params = QtWidgets.QFormLayout(self.params_box)
        sl.addWidget(self.params_box)
        self.stats_box = QtWidgets.QGroupBox("Numbers")
        self.stats = QtWidgets.QFormLayout(self.stats_box)
        sl.addWidget(self.stats_box)
        self.links = QtWidgets.QLabel("")
        self.links.setWordWrap(True)
        self.links.linkActivated.connect(self._link)
        sl.addWidget(self.links)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(2000)
        self.log.setStyleSheet("font-family: monospace; font-size: 10px;")
        self.log.setFixedHeight(120)
        self.log.hide()
        sl.addWidget(self.log)
        open_btn = QtWidgets.QPushButton("Open the steps folder")
        open_btn.clicked.connect(self._open_folder)
        sl.addWidget(open_btn)
        sl.addStretch(1)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(side)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setMinimumWidth(280)
        split.addWidget(scroll)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 4)
        split.setStretchFactor(2, 1)
        split.setSizes([250, 800, 290])

        for keys, step in (("PgDown", 1), ("PgUp", -1), ("N", 1), ("P", -1)):
            sc = QtWidgets.QShortcut(QtGui.QKeySequence(keys), self)
            sc.setContext(QtCore.Qt.WidgetWithChildrenShortcut)
            sc.activated.connect(lambda s=step: self.page(s))
        self._update_buttons()

    # ---- sources ----
    def roots(self):
        m = self.main
        out = []
        mt = getattr(m, "map_tab", None)
        for r in (getattr(mt, "folder", None), getattr(m, "output_dir", None)):
            if r and r not in out:
                out.append(r)
        sess = getattr(mt, "session_box", None)
        if sess is not None and getattr(sess, "root", None) and sess.root not in out:
            out.append(sess.root)
        return out

    def refresh(self, select=None):
        keep = select or self.source.currentData()
        entries = find_entries(self.roots())
        if keep and keep[0] == "burst" and not any(os.path.normcase(e[2]) == os.path.normcase(keep[1]) for e in entries):
            entries.insert(0, ("burst", os.path.basename(keep[1]) + "  - not processed yet", keep[1]))
        self.source.blockSignals(True)
        self.source.clear()
        for kind, label, d in entries:
            self.source.addItem(label, (kind, d))
        if not entries:
            self.source.addItem("nothing processed yet: find vessels in the Review tab, or build a map", None)
        idx = 0
        for i in range(self.source.count()):
            data = self.source.itemData(i)
            if data and keep and data[0] == keep[0] and os.path.normcase(data[1]) == os.path.normcase(keep[1]):
                idx = i
                break
        self.source.setCurrentIndex(idx)
        self.source.blockSignals(False)
        self._load_source()

    def show_burst(self, burst_dir):
        """the steps of this recorder burst folder (from the Review tab)"""
        self.refresh(select=("burst", burst_out(burst_dir)))
        if self.gallery is not None:
            self.gallery.burst_dir = burst_dir

    def _choose_burst(self):
        start = getattr(self.main, "output_dir", "") or ""
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "A recorder burst folder (burst_...)", start)
        if path:
            self.show_burst(path)

    def _load_source(self):
        data = self.source.currentData()
        self.gallery = None
        if data:
            kind, d = data
            if kind == "map":
                self.gallery = Gallery.of_map(d, self.source.currentText())
            else:
                self.gallery = Gallery.of_burst(d, burst_dir=self._burst_dir_of(d), annotator=self.annotator.currentData() or AN.DEFAULT)
        self.annotator.setEnabled(not data or data[0] != "map")
        self._fill_steps()

    def _annotator_changed(self):
        """the same burst, step and view, as another annotator made them"""
        g = self.gallery
        sid = g.steps[self.index].get("id") if g is not None and g.steps and 0 <= self.index < len(g.steps) else None
        if g is not None and g.steps and self._space(self.index) == "field" and self.view.layers.get("base") is not None:
            self._kept_view = self.view.state()
        self._load_source()
        g = self.gallery
        if sid and g is not None and g.steps:
            ids = [e.get("id") for e in g.steps]
            alt = STEP_COUNTERPART.get(sid)
            k = ids.index(sid) if sid in ids else ids.index(alt) if alt in ids else None
            if k is not None and k != self.index:
                self.go(k)

    def _burst_dir_of(self, d):
        """the recorder burst folder of limbusmap's output folder <folder>/limbusmap/bursts/<name>"""
        folder = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(d))))
        p = os.path.join(folder, "burst_" + os.path.basename(os.path.normpath(d)))
        return p if os.path.isdir(p) else None

    def _fill_steps(self):
        self.step_list.blockSignals(True)
        self.step_list.clear()
        self.rows = []
        g = self.gallery
        group = None
        if g is not None:
            for k, e in enumerate(g.steps):
                if e.get("group") != group:
                    group = e.get("group")
                    head = QtWidgets.QListWidgetItem(group or "")
                    head.setFlags(QtCore.Qt.NoItemFlags)
                    f = head.font()
                    f.setBold(True)
                    head.setFont(f)
                    self.step_list.addItem(head)
                    self.rows.append(None)
                it = QtWidgets.QListWidgetItem(f"{k + 1:2d}  {e.get('title', e.get('id'))}")
                it.setToolTip(e.get("explain", ""))
                if e.get("missing"):
                    it.setForeground(QtGui.QBrush(QtGui.QColor("#999999")))
                self.step_list.addItem(it)
                self.rows.append(k)
        self.step_list.blockSignals(False)
        self.field_state = None
        if g is not None and g.steps:
            self.index = min(self.index, len(g.steps) - 1)
            keep = self._kept_view is not None
            self.field_state, self._kept_view = self._kept_view, None
            self.go(self.index, keep_view=keep)
        else:
            self.view.message(self._empty_text())
            self.title.setText(g.label if g else "")
            self.explain.setText(g.why if g and g.why else "")
            self._fill_form(self.params, {})
            self._fill_form(self.stats, dict(g.network.summary()) if g and g.network else {})
            self.links.setText("")
            self.counter.setText("-")
            self._clear_layer_bar()
            self._legend([])
        self._update_buttons()

    def _empty_text(self):
        g = self.gallery
        if g is None:
            return ("Nothing processed yet.\n\nFind vessels in a burst on the Review tab, or build a map on the Map tab: "
                    "every step of the processing is kept for this tab.")
        if self.waiting:
            return "Processing with its steps… (progress on the right)"
        return (g.why or "") + "\n\nPress \"Process with steps\" to process it again from its frames with every step kept."

    # ---- paging ----
    def page(self, step):
        if self.gallery is None or not self.gallery.steps:
            return
        self.go(int(np.clip(self.index + step, 0, len(self.gallery.steps) - 1)))

    def _row_changed(self, row):
        if 0 <= row < len(getattr(self, "rows", [])):
            k = self.rows[row]
            if k is None:                       # a group heading: on to its first step
                k = next((x for x in self.rows[row:] if x is not None), None)
            if k is not None and k != self.index:
                self.go(k)

    def go(self, k, keep_view=True):
        g = self.gallery
        e = g.steps[k]
        if keep_view and self.view.layers.get("base") is not None and self._space(self.index) == "field":
            self.field_state = self.view.state()
        self.index = k
        self._draw(self.view, e, main=True)
        if e.get("space") == "field" and self.field_state is not None and keep_view:
            self.view.set_state(self.field_state)
        else:
            self.view._fitted = False
            self.view.fit()
        self.step_list.blockSignals(True)
        self.step_list.setCurrentRow(self.rows.index(k))
        self.step_list.blockSignals(False)
        self.counter.setText(f"{k + 1} / {len(g.steps)}")
        self.title.setText(f"{k + 1}. {e.get('title')}")
        self.explain.setText(e.get("explain", "") + (f"\n\n<i>{e['missing']}</i>" if e.get("missing") else ""))
        self.explain.setTextFormat(QtCore.Qt.RichText if e.get("missing") else QtCore.Qt.PlainText)
        if e.get("missing"):
            self.explain.setText(f"{e.get('explain', '')}<br><br><i>{e['missing']}</i>")
        self._fill_form(self.params, e.get("params") or {})
        stats = dict(e.get("stats") or {})
        if e.get("network") and g.network is not None:
            stats.update(dict(g.network.summary()))
        self._fill_form(self.stats, stats)
        self._fill_links()
        self._update_buttons()

    def _space(self, k):
        g = self.gallery
        if g is None or not (0 <= k < len(g.steps)):
            return None
        return g.steps[k].get("space", "field")

    def _draw(self, view, e, main=False):
        """one step into a viewer: its images, its vector layers, the background, the network"""
        g = self.gallery
        view.clear()
        if main:
            self.items = {}
            self._clear_layer_bar()
        legend = []
        if e.get("missing"):
            view.message(e["missing"])
            if main:
                self._legend([])
            return
        field = e.get("space", "field") == "field"
        z = 0
        if field and g.background and (e.get("background") or e.get("network")):
            it = add_image(view, "background", g.background, z, base=True)
            if main and it is not None:
                self.items["background"] = it
                it.setVisible(self.bg_check.isChecked())
            z += 1
        for k, im in enumerate(e.get("images", [])):
            it = add_image(view, f"img{k}", g.path(im["file"]), z, base=("base" not in view.layers))
            if it is None:
                continue
            z += 1
            if main:
                key = f"img{k}"
                self.items[key] = it
                it.setOpacity(self.opacity.value() / 100.0)
                self._layer_check(key, im.get("label") or im["file"], True, im.get("legend"))
        for k, v in enumerate(e.get("vectors", [])):
            layer = read_json(g.path(v["file"]), {})
            if not layer:
                continue
            it = add_vectors(view.scene(), layer, z=10 + k)
            legend += legend_entries(layer)
            if main:
                key = f"vec{k}"
                self.items[key] = it
                self._layer_check(key, v.get("label") or v["file"], True)
        if e.get("network") and g.network is not None:
            layer = g.network.layer(self.mode.currentData())
            it = add_vectors(view.scene(), layer, z=20)
            legend += [(c, "line", t) for c, _w, t in g.network.legend(self.mode.currentData())] + legend_entries(layer)
            if main:
                self.items["network_step"] = it
        if "base" not in view.layers and g.canvas:
            # vectors only and no background: the field's outline so that the view has an extent
            r = view.scene().addRect(QtCore.QRectF(0, 0, g.canvas[1], g.canvas[0]), QtGui.QPen(QtGui.QColor("#555555")))
            view.layers["base"] = r
        view.lock_extent()
        if main:
            self._network_overlay(legend)
        return legend

    def _network_overlay(self, legend=None):
        g = self.gallery
        old = self.items.pop("network", None)
        if old is not None:
            self.view.scene().removeItem(old)
        e = g.steps[self.index] if g is not None and g.steps else None
        if legend is None:
            legend = getattr(self, "_legend_base", [])
        self._legend_base = list(legend)
        extra = []
        if self.net_check.isChecked() and g is not None and g.network is not None and e is not None and not e.get("missing") \
                and e.get("space", "field") == "field" and not e.get("network"):
            layer = g.network.layer(self.mode.currentData())
            self.items["network"] = add_vectors(self.view.scene(), layer, z=30)
            extra = [(c, "line", t) for c, _w, t in g.network.legend(self.mode.currentData())] + legend_entries(layer)
        self._legend(legend + [x for x in extra if x not in legend])

    def _mode_changed(self):
        if self.gallery is not None and self.gallery.steps:
            self.go(self.index)

    def _opacity_changed(self, v):
        for key, it in self.items.items():
            if key.startswith("img"):
                it.setOpacity(v / 100.0)

    def _set_visible(self, key, on):
        it = self.items.get(key)
        if it is not None:
            it.setVisible(on)

    def _clear_layer_bar(self):
        while self.layer_bar.count():
            w = self.layer_bar.takeAt(0).widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        self.checks = {}

    def _layer_check(self, key, label, on, tip=None):
        box = QtWidgets.QCheckBox(label)
        box.setChecked(on)
        if tip:
            box.setToolTip(tip)
        box.toggled.connect(lambda v, k=key: self._set_visible(k, v))
        if self.layer_bar.count():
            self.layer_bar.takeAt(self.layer_bar.count() - 1)        # the stretch stays last
        self.layer_bar.addWidget(box)
        self.layer_bar.addStretch(1)
        self.checks[key] = box

    def _legend(self, entries):
        while self.legend.count():
            w = self.legend.takeAt(0).widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        for n, (col, kind, text) in enumerate(entries[:16]):
            s = QtWidgets.QLabel()
            s.setPixmap(swatch(col, kind))
            t = QtWidgets.QLabel(text)
            t.setStyleSheet("font-size: 10px;")
            self.legend.addWidget(s, n // 4, 2 * (n % 4))
            self.legend.addWidget(t, n // 4, 2 * (n % 4) + 1)
        for c in range(8):
            self.legend.setColumnStretch(c, 0)
        self.legend.setColumnStretch(8, 1)

    def _fit(self):
        self.view.fit()

    # ---- the side panel ----
    @staticmethod
    def _fill_form(form, d):
        while form.rowCount():
            form.removeRow(0)
        for k, v in d.items():
            if v is None or v == "" or v == []:
                continue
            if isinstance(v, float):
                v = f"{v:.4g}"
            elif isinstance(v, (list, tuple)):
                v = ", ".join(f"{x:.4g}" if isinstance(x, float) else str(x) for x in v)
            elif isinstance(v, dict):
                v = ", ".join(f"{a} {b:.4g}" if isinstance(b, float) else f"{a} {b}" for a, b in v.items())
            lab = QtWidgets.QLabel(str(v))
            lab.setWordWrap(True)
            lab.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            form.addRow(str(k).replace("_", " "), lab)

    def _fill_links(self):
        g = self.gallery
        if g is not None and g.kind == "map" and getattr(g, "bursts", None):
            self.links.setText("Its bursts' steps: " + ", ".join(f'<a href="burst:{b}">{b}</a>' for b in g.bursts))
        else:
            self.links.setText("")

    def _link(self, href):
        if href.startswith("burst:") and self.gallery is not None:
            name = href[len("burst:"):]
            d = os.path.join(os.path.dirname(os.path.normpath(self.gallery.folder)), "bursts", name)
            self.refresh(select=("burst", d))

    def _open_folder(self):
        g = self.gallery
        if g is None:
            return
        d = os.path.join(g.folder, "steps") if g.kind == "burst" else g.folder
        open_path(d if os.path.isdir(d) else g.folder)

    # ---- processing ----
    def _process_target(self):
        """(folder, name) of the recorder burst behind the entry in view, or None"""
        g = self.gallery
        if g is None or g.kind != "burst":
            return None
        b = g.burst_dir or self._burst_dir_of(g.folder)
        if not b or not os.path.isdir(b):
            return None
        return os.path.dirname(os.path.abspath(b)), short(b)

    def _process_clicked(self):
        mt = getattr(self.main, "map_tab", None)
        t = self._process_target()
        if mt is None or t is None:
            return
        if self.waiting is not None:
            if self.waiting == t:
                mt.cancel_bursts(*t)
            return
        redo = os.path.isfile(os.path.join(self.gallery.folder, "plan.json"))
        if redo and not confirm_redo(self, t[1]):
            return
        self.waiting = t
        self.log.clear()
        self.log.show()
        self.log.appendPlainText(f"processing {t[1]} with its steps…")
        mt.request_bursts(t[0], [t[1]], redo=redo, annotators=[m for m in AN.LEARNED if AN.available(m)])
        self._fill_steps()

    def _job_line(self, ln):
        if self.waiting:
            self.log.appendPlainText(ln)

    def _job_done(self, folder, names, code):
        if self.waiting and os.path.normcase(folder) == os.path.normcase(self.waiting[0]) and self.waiting[1] in names:
            name = self.waiting[1]
            self.waiting = None
            self.log.appendPlainText("finished" if code == 0 else "cancelled" if code == -1 else f"exited with code {code}")
            self.refresh(select=("burst", os.path.join(folder, "limbusmap", "bursts", name)))
        self._update_buttons()

    def _update_buttons(self):
        g = self.gallery
        n = len(g.steps) if g is not None else 0
        self.prev_btn.setEnabled(n > 0 and self.index > 0)
        self.next_btn.setEnabled(n > 0 and self.index < n - 1)
        t = self._process_target()
        mt = getattr(self.main, "map_tab", None)
        if self.waiting is not None and self.waiting == t:
            self.process_btn.setText("Cancel")
            self.process_btn.setEnabled(True)
        else:
            self.process_btn.setText("Process with steps")
            self.process_btn.setEnabled(self.waiting is None and t is not None and mt is not None and mt.env is None)
            if mt is not None and mt.env not in (None, "checking"):
                self.process_btn.setToolTip("The vessel map's packages are missing: see the Map tab.")
        has_net = g is not None and g.network is not None
        self.net_check.setEnabled(has_net)
        self.mode.setEnabled(has_net)

    def showEvent(self, event):
        super().showEvent(event)
        if self.source.count() == 0:
            self.refresh()

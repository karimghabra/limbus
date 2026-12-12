"""Which way the red cells run.

At every step a head also lets the network look at the newest frames one by one. From how the cells have moved between
them it says whether they run with the heading or against it, and how fast. One reading is uncertain; all readings taken
near a place are summed on a grid over the canvas, and a track's direction is the sum along it.
"""
import numpy as np


class FlowGrid:
    """Readings summed per cell of 2 px as vectors: each adds its certainty (-1..1) times the unit heading, so the sum
    points the way the cells run, whichever way the heads were going."""

    def __init__(self, height, width, cell=2):
        shape = (height // cell + 1, width // cell + 1)
        self.cell = cell
        self.x, self.y, self.n, self.v = (np.zeros(shape, np.float32) for _ in range(4))
        self.readings = 0

    def add(self, x, y, heading, along, speed):
        x, y = np.asarray(x, float), np.asarray(y, float)
        i, j = (y / self.cell).astype(int), (x / self.cell).astype(int)
        sure = np.tanh(np.asarray(along) / 2)
        np.add.at(self.x, (i, j), sure * np.cos(heading))
        np.add.at(self.y, (i, j), sure * np.sin(heading))
        np.add.at(self.n, (i, j), 1.0)
        np.add.at(self.v, (i, j), speed)
        self.readings += len(i)

    def along(self, points):
        """for each point of a path: flow along the path's own direction (-1..1), how many readings it comes from, and the
        speed (px per frame), from the 3 x 3 cells around it"""
        P = np.asarray(points, float)
        if len(P) < 2:
            return np.zeros(len(P)), np.zeros(len(P)), np.zeros(len(P))
        t = np.gradient(P, axis=0)
        t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
        i = np.clip((P[:, 1] / self.cell).astype(int), 1, self.x.shape[0] - 2)
        j = np.clip((P[:, 0] / self.cell).astype(int), 1, self.x.shape[1] - 2)
        around = lambda a: sum(a[i + di, j + dj] for di in (-1, 0, 1) for dj in (-1, 0, 1))
        n = around(self.n)
        flow = (around(self.x) * t[:, 0] + around(self.y) * t[:, 1]) / np.maximum(n, 1e-6)
        return np.clip(flow, -1, 1), n, around(self.v) / np.maximum(n, 1e-6)

    def give(self, tracks):
        """each track's own readings replaced by what the grid holds along it"""
        for t in tracks:
            if t.dead or len(t.points) < 2:
                continue
            flow, n, v = self.along(t.points)
            known = n > 0
            t.along = list(2 * np.arctanh(np.clip(np.where(known, flow, 0.0), -0.999, 0.999)))
            t.speed = list(np.where(known, v, 0.0))

"""The fitted rules (gradient-boosted decision trees), kept as plain arrays and evaluated with numpy.

They were fitted with scikit-learn on synthetic recordings; `tools/export_rules.py` writes the file. Plain arrays load
with any version of any library and cannot carry code, and they give the same probabilities.
"""
import functools
import pathlib

import numpy as np

FILE = pathlib.Path(__file__).parent / "data" / "rules.npz"


class Trees:
    """p = 1 / (1 + exp(-(base + sum over trees of the leaf's value)))"""

    def __init__(self, columns, base, roots, feature, threshold, left, right, missing_left, leaf, value):
        self.columns = [str(c) for c in columns]
        self.base, self.roots = float(base), roots
        self.feature, self.threshold = feature, threshold
        self.left, self.right, self.missing_left = left, right, missing_left
        self.leaf, self.value = leaf, value

    def probability(self, x):
        """x: (n, columns), missing readings as NaN"""
        x = np.asarray(x, np.float64)
        at = np.repeat(self.roots[None], len(x), 0)                # the node each row has reached in each tree
        rows = np.arange(len(x))[:, None]
        while True:
            inner = ~self.leaf[at]
            if not inner.any():
                break
            v = x[rows, self.feature[at]]
            left = np.where(np.isnan(v), self.missing_left[at], v <= self.threshold[at])
            at = np.where(inner, np.where(left, self.left[at], self.right[at]), at)
        score = np.full(len(x), self.base)
        for k in range(at.shape[1]):                               # summed tree by tree, as the fit did
            score += self.value[at[:, k]]
        return 1.0 / (1.0 + np.exp(-score))


class Steps:
    """a rising curve given by its corners: turns a raw reading into how often it was right"""

    def __init__(self, x, y):
        self.x, self.y = x, y

    def __call__(self, v):
        return np.interp(v, self.x, self.y)


@functools.lru_cache(maxsize=1)
def load_rules():
    """dict(confidence, line: Trees; junction, flow: Steps)"""
    z = np.load(FILE)
    names = ("columns", "base", "roots", "feature", "threshold", "left", "right", "missing_left", "leaf", "value")
    trees = {k: Trees(*(z[f"{k}.{n}"] for n in names)) for k in ("confidence", "line")}
    return dict(trees, **{k: Steps(z[f"{k}.x"], z[f"{k}.y"]) for k in ("junction", "flow")})

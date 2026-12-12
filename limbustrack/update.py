"""What the tracker reports while it works."""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Update:
    """The network at one moment, for drawing. Positions are canvas pixels (Memory.to_frame turns them into pixels of a
    raw frame)."""
    time: float                              # seconds on the tracker's clock
    frame: int                               # newest frame in the average the tracker is working on
    caught_up_to: int = None                 # newest frame whose average has been worked through completely; None: none yet
    lines: list = field(default_factory=list)       # (n, 2) points of every line, pruned ones left out
    ids: list = field(default_factory=list)         # the track each line belongs to
    fresh: list = field(default_factory=list)       # per line and point: drawn or moved within the last seconds
    taken_back: list = field(default_factory=list)  # stretches removed within the last seconds
    heads: list = field(default_factory=list)       # where the heads are asking

    def length_px(self):
        return float(sum(np.linalg.norm(np.diff(P, axis=0), axis=1).sum() for P in self.lines))

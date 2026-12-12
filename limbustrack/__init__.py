"""limbustrack: the vessel network of the conjunctiva, traced while the video plays.

    import limbustrack as lt
    recording = lt.open_recording("burst_...")       # or "example": a synthetic clip with known truth
    graph, image = lt.track(recording)               # a VesselGraph, and the averaged picture it was traced on
    graph.save("network.json")
    lt.draw(graph, image).save("network.png")

Frame by frame: `tracker = lt.Tracker(height, width); tracker.push(frame); graph = tracker.finish()`.
README.md in this folder says how it works, docs/graph-schema.md what a graph holds, docs/specification.md what it can do.
"""
__version__ = "0.1.0"

_WHERE = dict(open_recording="recording", Recording="recording", Tracker="runner", track="runner", VesselGraph="graph", Edge="graph",
              Node="graph", Crossover="graph", OpenEnd="graph", Arm="graph", MemoryImage="graph", refine="graph", register_refiner="graph",
              RefinerNotAvailable="graph", Settings="settings", Update="update", draw="drawing", score="scoring", run_live="live",
              WeightsMissing="weights", load_models="weights")
__all__ = sorted(_WHERE) + ["__version__"]


def __getattr__(name):                  # (parts are loaded when they are used: reading a graph needs no torch)
    if name in _WHERE:
        import importlib
        return getattr(importlib.import_module("." + _WHERE[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return __all__

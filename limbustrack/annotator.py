"""limbustrack as one of several interchangeable vessel annotators: what a program needs to offer it, start it and stop
it, without knowing anything else about it.

    from limbustrack import annotator
    why_not = annotator.requirements()           # [] when it can run here, else reasons in words
    run = annotator.start(height, width, fps)    # own processes; annotator.start(..., live=False): in this one
    run.feed(frame)                              # every frame; live: never waits
    run.latest()                                 # what to draw now (Update), None at first
    run.network()                                # the network now (VesselGraph)
    graph = run.finish()                         # the finished network
    run.close()                                  # give up at any time

    graph, image = annotator.annotate(folder)    # a recording already on the disk; the same network every time

Importing this module loads numpy only. Nothing in limbustrack uses a window toolkit.
"""
from . import __version__

NAME = "limbustrack"
LABEL = "Live vessel tracker"
WHAT = "follows each vessel step by step on the running average of the video, with networks trained on synthetic recordings"
VERSION = __version__
MODULES = dict(numpy="numpy", scipy="scipy", torch="torch", cv2="opencv-python", PIL="pillow", tifffile="tifffile")


def requirements(models=None):
    """why it cannot run here, in words (an empty list: it can). models: the folder of the weights files. Weights whose
    checksum is wrong are found here too, so this reads the files; ask once, not on every frame"""
    import importlib.util
    from . import weights
    out = [f"{package} is not installed (pip install {package})" for module, package in MODULES.items() if importlib.util.find_spec(module) is None]
    folder = weights.models_folder(models)
    for name, sha in weights.FILES.items():
        if not (folder / name).is_file():
            out.append(f"the weights {name} are not in {folder}")
        elif weights.checksum(folder / name) != sha:
            out.append(f"{folder / name} is not the file version {VERSION} was measured with (its checksum differs)")
    return out


def describe(models=None):
    """name, version, and the weights with their checksums, as plain data that can be written beside a result"""
    from . import weights
    from .graph import FORMAT, VERSION as graph_version
    folder = weights.models_folder(models)
    return dict(name=NAME, label=LABEL, what=WHAT, version=VERSION, graph=dict(format=FORMAT, version=graph_version), models_folder=str(folder),
                weights=[dict(file=f, sha256=sha, present=(folder / f).is_file()) for f, sha in weights.FILES.items()])


def start(height, width, fps, um_per_px=None, live=True, **more):
    """a running tracker for frames of this size. more: what LiveTracker (or Tracker, with live=False) takes besides"""
    if live:
        from .live import LiveTracker
        wait = more.pop("wait", True)
        return LiveTracker(height, width, fps, um_per_px, **more).start(wait)
    from .runner import Tracker
    return Tracker(height, width, fps, um_per_px, **more)


def annotate(recording, **more):
    """(VesselGraph, MemoryImage) of a recording on the disk. more: what runner.track takes besides"""
    from .runner import track
    return track(recording, **more)

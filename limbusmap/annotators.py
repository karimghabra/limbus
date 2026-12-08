"""The vessel annotators a burst can be annotated with, side by side, and where each one's results go.

    analytic           the non-learning pipeline (consolidated fit, continuity stage, 10 um cut): the default, and
                       always run, since its consolidated fit gives the learned tracker its seeds
    learned-initial    the first learned models, trained on the earlier randomised synthetic patients: the vessel
                       tracker (tracker_m3.pt), the dense junction / crossing heat maps (dense_net.pt) and the
                       diameter head (query_net.pt)
    learned-lifelike   the same three parts after training on the life-like synthetic vessels (still images so
                       far): the tracker trained on them (tracker_m5_lifelike.pt; its retraining on the second
                       life-like set gained little), the heat maps retrained on that set (dense_lf.pt) and the
                       diameter head retrained on it (query_sup.pt)

A learned annotator's network is the tracker's: grown step by step from seeds every 10 px along the consolidated fit,
walking through crossings and starting branches, assembled into the continuity stage's format, so every later step
(speed and direction, statistics, the viewers) reads it as it reads the analytic network. On top of the common output
it adds, clearly labelled: the learned lumen diameter of every vessel the fit measures under 30 um (beside the
fitted value, which it does not replace), and the heat maps' junctions and crossings as a second, provisional list.

Results: the analytic annotator's in the burst's own folder (fit/, fit.json, stats/), a learned one's in
annotators/<name>/ of the burst's folder, with the same files. The weights are not part of the repository: they are
read from the models folder (LIMBUS_MODELS, or models/ at the repository root; models/README.md says where to get
them). Nothing here imports torch: the recorder asks what is available without loading it."""
import os, importlib.util

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT = "analytic"
MODES = {
    "analytic": dict(label="Non-learning pipeline", short="non-learning",
                     what="consolidated fit, continuity stage through crossings, 10 µm cut", models={}),
    "learned-initial": dict(label="Initial learned models", short="initial learned",
                            what="learned tracker, heat maps and diameter head trained on the first randomised synthetic patients",
                            models=dict(tracker="tracker_m3.pt", dense="dense_net.pt", diameter="query_net.pt")),
    "learned-lifelike": dict(label="Learned, retrained on life-like synthetic vessels", short="retrained learned",
                             what="tracker trained on the life-like synthetic vessels; heat maps and diameter head retrained on them",
                             models=dict(tracker="tracker_m5_lifelike.pt", dense="dense_lf.pt", diameter="query_sup.pt")),
}
ORDER = list(MODES)
LEARNED = [m for m in ORDER if MODES[m]["models"]]
LEARNED_D_MAX_UM = 30.0         # the learned diameter is given for vessels the fit measures under this; the fitted width from here up


def models_dir(folder=None):
    return os.path.abspath(folder or os.environ.get("LIMBUS_MODELS") or os.path.join(ROOT, "models"))


def model_paths(mode, folder=None):
    return {part: os.path.join(models_dir(folder), f) for part, f in MODES[mode]["models"].items()}


def torch_available():
    return importlib.util.find_spec("torch") is not None


def missing(mode, folder=None):
    """why `mode` cannot run here, in words (an empty list: it can)"""
    if mode not in MODES: return [f"no annotator called {mode!r} (one of {', '.join(ORDER)})"]
    out = []
    if MODES[mode]["models"] and not torch_available():
        out.append("torch is not installed (pip install -r requirements-learned.txt)")
    for part, p in model_paths(mode, folder).items():
        if not os.path.isfile(p): out.append(f"the {part} weights {os.path.basename(p)} are not in {models_dir(folder)}")
    return out


def available(mode, folder=None):
    return not missing(mode, folder)


def expand(names):
    """the annotators asked for (names, 'all' for every one) in their order, the analytic one always included"""
    want = {DEFAULT}
    for n in names or []:
        for m in str(n).split(","):
            m = m.strip()
            if not m: continue
            if m == "all": want.update(ORDER)
            elif m in MODES: want.add(m)
            else: raise ValueError(f"no annotator called {m!r}: use one of {', '.join(ORDER)} or all")
    return [m for m in ORDER if m in want]


def out_dir(d, mode=DEFAULT):
    """the folder holding fit/, fit.json and stats/ of `mode` for the burst folder d"""
    return d if mode == DEFAULT else os.path.join(d, "annotators", mode)


def done(d, mode=DEFAULT):
    return os.path.isfile(os.path.join(out_dir(d, mode), "fit.json"))


def label(mode):
    return MODES.get(mode, {}).get("label", mode)

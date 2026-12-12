"""Write limbustrack/data/rules.npz from fitted scikit-learn models (only needed after fitting them again).

    python limbustrack/tools/export_rules.py --confidence conf_models.pkl --line prune_model.pkl --curves jf_iso.pkl

Pickles run code when they are loaded: give only files you made yourself.
"""
import argparse
import pickle

import numpy as np

from limbustrack.trees import FILE


def trees(model, columns):
    out = {k: [] for k in ("roots", "feature", "threshold", "left", "right", "missing_left", "leaf", "value")}
    start = 0
    for (tree,) in model._predictors:
        n = tree.nodes
        if n["is_categorical"].any():
            raise ValueError("categorical splits are not supported")
        out["roots"].append([start])
        out["feature"].append(n["feature_idx"])
        out["threshold"].append(n["num_threshold"])
        out["left"].append(n["left"].astype(np.int64) + start)
        out["right"].append(n["right"].astype(np.int64) + start)
        out["missing_left"].append(n["missing_go_to_left"].astype(bool))
        out["leaf"].append(n["is_leaf"].astype(bool))
        out["value"].append(n["value"])
        start += len(n)
    out = {k: np.concatenate(v) for k, v in out.items()}
    for k, t in dict(roots=np.int32, feature=np.int8, left=np.int32, right=np.int32).items():
        out[k] = out[k].astype(t)
    return dict(out, base=np.ravel(model._baseline_prediction)[0], columns=np.array([str(c) for c in columns]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("confidence", "line", "curves"):
        ap.add_argument("--" + name, required=True)
    ap.add_argument("--out", default=str(FILE))
    a = ap.parse_args()
    load = lambda p: pickle.load(open(p, "rb"))
    confidence, line, curves = load(a.confidence)["live"], load(a.line), load(a.curves)
    out = {f"confidence.{k}": v for k, v in trees(confidence["model"], confidence["cols"]).items()}
    out.update({f"line.{k}": v for k, v in trees(line["model"], line["cols"]).items()})
    for k in ("junction", "flow"):
        out[f"{k}.x"], out[f"{k}.y"] = curves[k].X_thresholds_, curves[k].y_thresholds_
    np.savez_compressed(a.out, **out)
    print(a.out, confidence["cols"], line["cols"])


if __name__ == "__main__":
    main()

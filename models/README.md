# Weights of the learned vessel annotators

The learned annotators (`limbusmap/annotators.py`) read their trained networks from this folder, or from the folder
named by `LIMBUS_MODELS` (or `python -m limbusmap ... --models FOLDER`). The files are 8-70 MB each and are not kept in
git: copy them here by hand. Without them (or without torch) the recorder and limbusmap run as before with the
non-learning pipeline, and the Analysis tab says which file or package is missing.

| annotator | file | part | size | sha256 |
|---|---|---|---|---|
| Initial learned models (`learned-initial`) | `tracker_m3.pt` | vessel tracker | 36.6 MB | `a4965b053894554925a0a9fda263417b29da9c636744e1f31e025964539e8149` |
| | `dense_net.pt` | junction / crossing heat maps | 7.8 MB | `6459899c208e5000447ddb645c684129998f306cb772d9bf3426035ea0df409f` |
| | `query_net.pt` | diameter head | 17.5 MB | `c0600825615c227d75ff68fb4918bd2fa966e805a48805e1ea030de7c1b2b7bc` |
| Retrained on life-like synthetic vessels (`learned-lifelike`) | `tracker_m5_lifelike.pt` | vessel tracker | 36.6 MB | `50d920b3471b2ae131de2b0be93da6e18baf74cf95735b22d4d2991f2baec1b6` |
| | `dense_lf.pt` | junction / crossing heat maps | 31.3 MB | `7735507612b967746569827fc23eb8cca40ab3e0a3175076a78f61a4edb5ea6e` |
| | `query_sup.pt` | diameter head | 69.7 MB | `ad7ee7b2667589a9dfb6139a44ee33e06acdb44725c9fe4650cf8d6c244be598` |

On the analysis machine they sit beside the reports of the work that trained them: `data/limbus-vessel-tracker/models/`
(the two trackers), `data/limbus-neural-refine/models/` (`dense_net.pt`, `query_net.pt`) and
`data/limbus-label-free-retrain/models/` (`dense_lf.pt`, `query_sup.pt`). Check a copy with `sha256sum models/*.pt`.

The weights are read as tensors only (`torch.load(..., weights_only=True)`), and only for inference; nothing here
trains. torch itself: `pip install -r requirements-learned.txt` (the processor build is enough; a graphics card is
used when it has 1.5 GB free, see `limbusmap/learned/runtime.py`).

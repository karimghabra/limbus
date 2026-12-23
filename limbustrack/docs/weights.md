# The trained weights

The tracker needs two files that are not kept in git. Put them into `models/` at the top of the checkout (or into
`models/` of the folder you work in), or name their folder in the environment variable `LIMBUS_MODELS`. `models/` is the
same folder that the learned annotators of `limbusmap` read theirs from.

| file | what it does | weights | size | sha256 |
|---|---|---|---|---|
| `limbustrack_step_v1.pt` | reads the place under a tracing head: which ways the vessel goes on | 3.09 million | 12.4 MB | `8b1608c7107dabcf2d0b4a02b33ba025ac2668177f71fc365f627dfbdd552859` |
| `limbustrack_seed_v1.pt` | finds places to start from | 0.80 million | 3.2 MB | `883626c597843bdd1c28f020fc70939a7b0c82f93d52473c7f18c65521446fb8` |

Check a copy with `sha256sum models/limbustrack_*.pt`. The package checks them as well and refuses other files, because
the accuracy in [specification.md](specification.md) belongs to these two. `check_weights=False`
(`LiveTracker`) or `weights.load_models(check=False)` takes others.

Both were trained on synthetic recordings only, never on a patient's. The files hold tensors and nothing else, and are
read with `torch.load(..., weights_only=True)`, which runs no code from them.

`python -c "from limbustrack import annotator; print(annotator.requirements())"` says what is missing on a computer; an
empty list means that the tracker can run.

The rules that rate the traced lines (`limbustrack/data/rules.npz`, 150 kB) are in the repository.
`limbustrack/tools/export_rules.py` made them from the fitted models.

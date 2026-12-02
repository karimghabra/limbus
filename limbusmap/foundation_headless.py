"""The repository's preprocessing notebook (notebooks/foundation.py) as a module that runs without a browser.

Two settings are changed in the source before it runs, nothing else: the animated previews are skipped (nobody
looks at them here, and they take most of the notebook's time on long bursts), and the number of threads for the
per-frame work comes from FND_WORKERS (default 2) instead of half the machine's cores, so that two patches at a time
stay within the thread budget. `load()` returns the marimo app; `app.run()` returns (outputs, definitions)."""
import os, types

NOTEBOOK = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "notebooks", "foundation.py")
EDITS = (
    ('SHOW_PREVIEWS = True ', 'SHOW_PREVIEWS = False'),
    ('workers = max(1, (os.cpu_count() or 2) // 2)', 'workers = int(os.environ.get("FND_WORKERS", "2"))'),
)


def load(path=NOTEBOOK):
    src = open(path, encoding="utf-8").read()
    for a, b in EDITS:
        if src.count(a) != 1:
            raise RuntimeError(f"notebooks/foundation.py has changed: expected one '{a}' (limbusmap/foundation_headless.py)")
        src = src.replace(a, b)
    mod = types.ModuleType("foundation_nb"); mod.__file__ = path
    exec(compile(src, path, "exec"), mod.__dict__)
    return mod

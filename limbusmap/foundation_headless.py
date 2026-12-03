"""The repository's preprocessing notebook (notebooks/foundation.py) as a module that runs without a browser.

Three settings are changed in the source before it runs, nothing else: the animated previews are skipped (nobody
looks at them here, and they take most of the notebook's time on long bursts), the annotation section at its end is
left out (the pipeline annotates the merged field, not each patch), and the number of threads for the per-frame work
comes from FND_WORKERS (default 2) instead of half the machine's cores, so that two patches at a time stay within the
thread budget. `load()` returns the module that holds the marimo app; `app.run()` returns (outputs, definitions).

marimo builds each cell from its function's source as `inspect` finds it, through the line cache, not from the code
that was executed: the edited source is therefore put in the line cache under a name of its own, which is also the
name it is compiled under, or the edits would not reach the cells."""
import os, types, linecache

NOTEBOOK = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "notebooks", "foundation.py")
EDITS = (
    ('SHOW_PREVIEWS = True ', 'SHOW_PREVIEWS = False'),
    ('SHOW_ANNOTATION = True ', 'SHOW_ANNOTATION = False'),
    ('workers = max(1, (os.cpu_count() or 2) // 2)', 'workers = int(os.environ.get("FND_WORKERS", "2"))'),
)


def load(path=NOTEBOOK, edits=EDITS):
    """The notebook at path with the textual edits (old, new) made, each of which must match exactly once."""
    src = open(path, encoding="utf-8").read()
    for a, b in edits:
        if src.count(a) != 1:
            raise RuntimeError(f"notebooks/foundation.py has changed: expected one '{a}' (limbusmap/foundation_headless.py)")
        src = src.replace(a, b)
    name = f"<foundation_headless {path}>"                     # the edited source, where inspect looks for it
    linecache.cache[name] = (len(src), None, src.splitlines(True), name)
    mod = types.ModuleType("foundation_nb"); mod.__file__ = path
    exec(compile(src, name, "exec"), mod.__dict__)
    return mod

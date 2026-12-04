"""The repository's preprocessing notebook (notebooks/foundation.py) as a module that runs without a browser.

Three settings are changed in the source before it runs, nothing else: the animated previews are skipped (nobody
looks at them here, and they take most of the notebook's time on long bursts), the annotation section at its end is
left out (the pipeline annotates the merged field, not each patch), and the number of threads for the per-frame work
comes from FND_WORKERS (default 2) instead of half the machine's cores, so that two patches at a time stay within the
thread budget. `load()` returns the module that holds the marimo app; `app.run()` returns (outputs, definitions).

`load(needs=names)` also leaves out every cell that none of those names depends on (marimo skips disabled cells): the
pictures drawn for a reader, the smear and its combination with the average frame, the saved file. What the names
hold is computed by the same cells in the same order, so it is the same to the last bit.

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


def load(path=NOTEBOOK, edits=EDITS, needs=None):
    """The notebook at path with the textual edits (old, new) made, each of which must match exactly once; with needs
    (names the caller reads from app.run()'s definitions), only the cells those names depend on are run."""
    src = open(path, encoding="utf-8").read()
    for a, b in edits:
        if src.count(a) != 1:
            raise RuntimeError(f"notebooks/foundation.py has changed: expected one '{a}' (limbusmap/foundation_headless.py)")
        src = src.replace(a, b)
    name = f"<foundation_headless {path}>"                     # the edited source, where inspect looks for it
    linecache.cache[name] = (len(src), None, src.splitlines(True), name)
    mod = types.ModuleType("foundation_nb"); mod.__file__ = path
    exec(compile(src, name, "exec"), mod.__dict__)
    if needs: only(mod.app, needs)
    return mod


def only(app, needs):
    """Disable every cell of the marimo app that is not an ancestor of a cell defining one of `needs` (a cell nothing
    needed depends on, and so are all its descendants). Returns the number of cells left out."""
    from marimo._ast.app import InternalApp
    g = InternalApp(app).graph; needs = set(needs)
    keep = {cid for cid, c in g.cells.items() if c.defs & needs}
    missing = needs - set().union(*(g.cells[c].defs for c in keep)) if keep else needs
    if missing: raise KeyError(f"notebooks/foundation.py defines no {', '.join(sorted(missing))} (limbusmap/foundation_headless.py)")
    for cid in list(keep): keep |= g.ancestors(cid)
    off = [cid for cid in g.cells if cid not in keep]
    for cid in off: g.cells[cid].config.disabled = True
    return len(off)

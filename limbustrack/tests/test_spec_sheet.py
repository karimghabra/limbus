"""The built spec sheet (docs/spec-sheet.html), read as a browser would: it needs no other file, and the run inside it holds
together."""
import json
from html.parser import HTMLParser
from pathlib import Path

PAGE = Path(__file__).resolve().parents[1] / "docs" / "spec-sheet.html"
LOADS = {"src", "href", "srcset", "poster", "data", "action"}


class Document(HTMLParser):
    def __init__(self):
        super().__init__()
        self.loads, self.scripts, self.inside = [], [], None

    def handle_starttag(self, tag, attributes):
        self.inside = tag
        self.loads += [(tag, k, v) for k, v in attributes if k in LOADS]
        if tag == "script":
            self.scripts.append("")

    def handle_data(self, data):
        if self.inside == "script":
            self.scripts[-1] += data

    def handle_endtag(self, tag):
        self.inside = None


def document():
    d = Document()
    d.feed(PAGE.read_text(encoding="utf8"))
    return d


def run_inside():
    """the data the animations are drawn from: the first value assigned in the script"""
    script = document().scripts[0]
    return json.JSONDecoder().raw_decode(script, script.index("{"))[0]


def test_no_element_loads_another_file():
    assert not [x for x in document().loads if not x[2].startswith(("data:", "#"))]


def test_the_run_inside_is_a_whole_network():
    d = run_inside()
    edges = {e["id"]: e for e in d["edges"]}
    assert len(edges) == d["count"]["edges"] and len(d["crossovers"]) == d["count"]["crossovers"]
    for n in d["nodes"]:
        flows = sorted(flow for _, flow in n["arms"])
        assert all(n["id"] in (edges[e]["a"], edges[e]["b"]) for e, _ in n["arms"])
        if n["kind"] != "undecided":                        # docs/graph-schema.md: what the two kinds mean
            assert flows == {"bifurcation": ["in", "out", "out"], "merge": ["in", "in", "out"]}[n["kind"]]
    for c in d["crossovers"]:
        assert set(c["e"]) <= set(edges) and not any(c["id"] in (e["a"], e["b"]) for e in edges.values())


def test_the_shown_places_are_of_the_kind_they_stand_for():
    d = run_inside()
    kinds = {n["id"]: n["kind"] for n in d["nodes"]}
    assert kinds[d["places"]["bifurcation"]] == "bifurcation" and kinds[d["places"]["merge"]] == "merge"
    assert d["places"]["crossover"] in {c["id"] for c in d["crossovers"]}

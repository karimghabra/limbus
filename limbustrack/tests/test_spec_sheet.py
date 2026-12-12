"""The spec sheet is one file that loads nothing, and says what the specification says."""
import json
import re
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
PAGE = (PACKAGE / "docs" / "spec-sheet.html").read_text(encoding="utf8")
TEMPLATE = (PACKAGE / "tools" / "spec_sheet.html").read_text(encoding="utf8")
SPECIFICATION = (PACKAGE / "docs" / "specification.md").read_text(encoding="utf8")


def test_is_built_from_the_template_beside_the_script():
    before, after = TEMPLATE.split("/*DATA*/null")
    assert PAGE.startswith(before) and PAGE.endswith(after), "run python -m limbustrack.tools.spec_sheet again"
    data = json.loads(PAGE[len(before):len(PAGE) - len(after)])
    assert data["count"]["edges"] == len(data["edges"]) and data["count"]["crossovers"] == len(data["crossovers"])


def test_loads_nothing_from_outside():
    addresses = re.findall(r"""(?:src|href)\s*=\s*["']([^"']+)|url\(([^)]+)\)|(https?://[^\s"'<]+)""", PAGE)
    found = {a for group in addresses for a in group if a}
    assert all(a.startswith(("data:", "#", "http://www.w3.org/2000/svg")) for a in found), found
    assert not re.search(r"\b(fetch|XMLHttpRequest|WebSocket|importScripts)\b", PAGE.split("/*")[0] + TEMPLATE)


def test_accuracy_is_that_of_the_specification():
    """every share in the page's table stands in the same words or place in specification.md"""
    for label, share in (("found, 10 to 20 µm wide", 83), ("found, 20 to 40 µm", 90), ("found, 40 to 80 µm", 85), ("found, over 80 µm", 96),
                         ("traced lines that are real", 97), ("flow direction given", 89), ("flow direction right, where given", 97),
                         ("true bifurcations and merges found", 45), ("traced nodes that are real", 49), ("true crossovers found", 34), ("traced crossovers that are real", 95)):
        assert f"| {label} | **{share} %**" in SPECIFICATION, label
        assert re.search(rf'\["{re.escape(label.replace("found, ", "").replace(" wide", "") if label.startswith("found") else label)}",{share},', TEMPLATE), label


def test_every_animation_can_be_paused_and_respects_reduced_motion():
    assert TEMPLATE.count("new Film(") == TEMPLATE.count('<div class="bar"></div>') == 5
    assert "prefers-reduced-motion" in TEMPLATE and 'id="all"' in TEMPLATE

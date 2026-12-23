"""The graph type keeps the rules of docs/graph-schema.md."""
import json

import numpy as np
import pytest

import limbustrack as lt
from limbustrack.graph import break_cycles, decide_node, find_cycle, type_probabilities

import phantom


def edge(id, a, b, p=0.95, direction="a_to_b"):
    return lt.Edge(id, a, b, np.array([[0, 0], [5, 0]]), np.ones(2), direction=direction, p_a_to_b=p)


def test_the_known_network_is_valid_and_survives_the_disk(tmp_path):
    g = phantom.known_network()
    assert g.check() == []
    g.save(tmp_path / "g.json")
    h = lt.VesselGraph.load(tmp_path / "g.json")
    assert h.check() == [] and h.count() == g.count() and h.node("n1").kind == "merge"
    assert np.allclose(h.edge("top").path, g.edge("top").path, atol=0.01)
    assert json.loads((tmp_path / "g.json").read_text())["format"] == "limbustrack.graph"


def test_a_file_of_another_kind_or_version_is_refused():
    d = phantom.known_network().to_dict()
    with pytest.raises(ValueError):
        lt.VesselGraph.from_dict(dict(d, version=99))
    with pytest.raises(ValueError):
        lt.VesselGraph.from_dict(dict(d, format="something else"))


@pytest.mark.parametrize("spoil, says", [
    (lambda g: g.edge("in1").turn_round(), "points against"),
    (lambda g: setattr(g.node("n0"), "kind", "merge"), "a merge with arms"),
    (lambda g: g.node("n0").p.update(bifurcation=0.3, not_a_junction=0.7), "at probability 0.30"),
    (lambda g: g.node("n0").p.update(bifurcation=0.7), "sum to 1"),
    (lambda g: g.open_ends.pop(), "is named by []"),
    (lambda g: setattr(g.crossovers[0], "edge_1", "nothing"), "does not exist"),
    (lambda g: setattr(g.crossovers[0], "s_1", 1e4), "beyond the end"),
    (lambda g: setattr(g.node("n0"), "x", 0.0), "does not end at"),
])
def test_what_breaks_a_rule_is_named(spoil, says):
    g = phantom.known_network()
    spoil(g)
    assert any(says in line for line in g.check()), g.check()


def test_blood_does_not_run_in_a_circle():
    edges = [edge("e0", "n0", "n1", 0.97), edge("e1", "n1", "n2", 0.81), edge("e2", "n2", "n0", 0.93), edge("e3", "n2", "n3", 0.80)]
    assert sorted(find_cycle(edges)) == ["e0", "e1", "e2"]
    assert break_cycles(edges) == ["e1"]                           # the least certain one of the circle, not of the graph
    assert edges[1].direction == "undecided" and edges[1].p_a_to_b == 0.81 and edges[3].direction == "a_to_b"
    assert find_cycle(edges) == []


def test_type_follows_from_the_flow_in_the_arms():
    p = type_probabilities([0.98, 0.01, 0.01], 0.9)
    assert p["bifurcation"] > 0.85 and abs(sum(p.values()) - 1) < 1e-9
    assert type_probabilities([0.99, 0.99, 0.02], 0.9)["merge"] > 0.85
    p = type_probabilities([0.5, 0.5, 0.5], 0.8)
    assert p["bifurcation"] == pytest.approx(0.4) and p["merge"] == pytest.approx(0.4)
    assert type_probabilities([0.9] * 4, 0.8) == pytest.approx(dict(bifurcation=0, merge=0, not_a_junction=0.2, other=0.8))


@pytest.mark.parametrize("flows, p_junction, kind, why", [
    (("in", "out", "out"), 0.9, "bifurcation", ""),
    (("in", "in", "out"), 0.9, "merge", ""),
    (("in", "undecided", "out"), 0.9, "undecided", "not known in every arm"),
    (("in", "in", "in"), 0.9, "undecided", "towards it in every arm"),
    (("in", "out", "out"), 0.3, "undecided", "not sure that the vessels join"),
    (("in", "out", "out", "out"), 0.9, "undecided", "4 vessels meet here"),
])
def test_a_type_is_only_given_when_it_is_known(flows, p_junction, kind, why):
    sure = {"in": 0.97, "out": 0.03, "undecided": 0.6}
    arms = [lt.Arm(f"e{k}", "a", f, sure[f]) for k, f in enumerate(flows)]
    n = decide_node(lt.Node("n", "undecided", 0, 0, arms, type_probabilities([a.p_in for a in arms], p_junction)))
    assert n.kind == kind and why in n.why


def test_refining_has_one_place_and_says_that_it_is_empty():
    from limbustrack import graph as G
    g, image = phantom.known_network(), None
    with pytest.raises(lt.RefinerNotAvailable):
        lt.refine(g, image)
    try:
        lt.register_refiner("shift", lambda graph, image: graph)
        assert lt.refine(g, image) is not g
        lt.register_refiner("broken", lambda graph, image: (graph.open_ends.clear(), graph)[1])
        with pytest.raises(ValueError, match="breaks the rules"):
            lt.refine(g, image, "broken")
        assert len(g.open_ends) == 6                                # the refiner was given a copy
    finally:
        G._refiners.clear()


def test_reading_a_graph_needs_no_torch():
    import subprocess
    import sys
    code = "import sys; sys.modules['torch'] = None; import limbustrack as lt; lt.VesselGraph; lt.draw; lt.refine"
    subprocess.run([sys.executable, "-c", code], check=True)

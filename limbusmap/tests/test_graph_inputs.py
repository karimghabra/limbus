"""The graph stages return new graphs and leave the graph they are given as it was, so that the notebook's stages
(notebooks/foundation.py §24) can be run again on the same upstream graph after a slider moves."""
import copy

import numpy as np

from limbusmap import consol, skelgraph

skelgraph_merge_deg2 = skelgraph.merge_deg2          # skelgraph's own, before fitfield can replace it


def _star_with_tail():
    """A junction (node 1) with three arms; one arm goes through a node of degree 2 (node 3) to its end (node 4).
    Node 0 is not on any edge, so every node is renumbered when unused nodes are dropped."""
    xy = [(0, 0), (50, 50), (90, 50), (50, 80), (50, 95), (20, 30)]
    nodes = [dict(xy=np.array(p, float)) for p in xy]

    def edge(u, v):
        a, b = np.array(xy[u], float), np.array(xy[v], float)
        steps = int(np.ceil(np.abs(b - a).max()))
        return dict(u=u, v=v, path=np.rint(a + (b - a) * np.linspace(0, 1, steps + 1)[:, None]).astype(int))

    return nodes, [edge(1, 2), edge(1, 3), edge(3, 4), edge(1, 5)]


def _snapshot(nodes, edges):
    return copy.deepcopy(nodes), [dict(e, path=e["path"].copy()) for e in edges]


def _same(edges, snapshot):
    return len(edges) == len(snapshot) and all(
        e["u"] == s["u"] and e["v"] == s["v"] and np.array_equal(e["path"], s["path"]) for e, s in zip(edges, snapshot))


def test_merge_deg2_leaves_its_input_alone():
    # both versions: skelgraph's own, and fitfield's, which replaces it in skelgraph once fitfield is imported (the
    # pipeline and the notebook run that one)
    from limbusmap import fitfield
    for merge_deg2 in (skelgraph_merge_deg2, fitfield.merge_deg2):
        nodes, edges = _star_with_tail()
        nodes0, edges0 = _snapshot(nodes, edges)
        out_nodes, out_edges = merge_deg2(list(nodes), list(edges))
        assert len(out_edges) == 3 and len(out_nodes) == 4      # node 3 joined away, node 0 dropped
        assert _same(edges, edges0), merge_deg2.__module__
        assert all(np.array_equal(n["xy"], m["xy"]) for n, m in zip(nodes, nodes0))


def test_merge_junctions_leaves_its_input_alone():
    nodes, edges = _star_with_tail()
    nodes0, edges0 = _snapshot(nodes, edges)
    radius = np.full((128, 128), 3.0)
    out_nodes, out_edges, merged = consol.merge_junctions(nodes, edges, radius, dict(merge_len=7.0, merge_k=1.0))
    assert merged == 0 and len(out_nodes) == 5                   # nothing close enough to merge; node 0 dropped
    assert _same(edges, edges0)
    assert len(nodes) == 6 and all(np.array_equal(n["xy"], m["xy"]) for n, m in zip(nodes, nodes0))

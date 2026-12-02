"""Skeleton image -> graph. Nodes are end pixels and clusters of branch pixels; edges are the pixel chains between
them. Everything is in (x, y) pixel coordinates.

Ported from the consolidated vessel-network fit prototype (skelgraph.py), unchanged."""
import numpy as np
from scipy import ndimage as ndi

N8 = np.ones((3, 3), int)


def neighbours(sk):
    return ndi.convolve(sk.astype(np.uint8), N8, mode="constant") - sk.astype(np.uint8)


def trace(sk):
    """sk: bool skeleton (one pixel wide). Returns (nodes, edges):
    nodes: list of dict(xy=(x, y) float, px=[(y, x), ...]);  edges: list of dict(u, v, path=(n, 2) array of (x, y)
    including both node positions). A closed ring with no branch gets one artificial node."""
    sk = sk.astype(bool)
    nb = neighbours(sk) * sk
    branch = sk & (nb >= 3)
    endp = sk & (nb == 1)
    iso = sk & (nb == 0)
    lab, nlab = ndi.label(branch, structure=N8)
    nodes = []
    node_of = -np.ones(sk.shape, int)
    for i, sl in enumerate(ndi.find_objects(lab)):
        yy, xx = np.nonzero(lab[sl] == i + 1)
        yy = yy + sl[0].start; xx = xx + sl[1].start
        node_of[yy, xx] = len(nodes)
        nodes.append(dict(xy=np.array([xx.mean(), yy.mean()]), px=list(zip(yy.tolist(), xx.tolist()))))
    for y, x in zip(*np.nonzero(endp | iso)):
        node_of[y, x] = len(nodes)
        nodes.append(dict(xy=np.array([float(x), float(y)]), px=[(int(y), int(x))]))
    # chains: skeleton pixels that are neither branch nor end pixels
    chain = sk & (node_of < 0)
    clab, nc = ndi.label(chain, structure=N8)
    H, W = sk.shape
    edges = []
    offs = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]   # 4-neighbours first

    def nbrs(y, x):
        for dy, dx in offs:
            yy, xx = y + dy, x + dx
            if 0 <= yy < H and 0 <= xx < W:
                yield yy, xx

    seen_pairs = set()
    for c, sl in enumerate(ndi.find_objects(clab)):
        yy, xx = np.nonzero(clab[sl] == c + 1)
        pix = list(zip((yy + sl[0].start).tolist(), (xx + sl[1].start).tolist()))
        pset = set(pix)
        # ends of the chain: pixels with at most one chain neighbour
        def cn(p):
            return [q for q in nbrs(*p) if q in pset]
        ends = [p for p in pix if len(cn(p)) <= 1]
        if not ends:                                   # closed ring of chain pixels: either isolated or touching a node
            touch = [p for p in pix if any(node_of[q] >= 0 for q in nbrs(*p))]
            start = touch[0] if touch else pix[0]
        else:
            start = ends[0]
        order = [start]; used = {start}
        while True:
            nxt = [q for q in cn(order[-1]) if q not in used]
            if not nxt: break
            order.append(nxt[0]); used.add(nxt[0])
        # attach nodes at both ends
        def node_near(p, exclude=None):
            cand = [node_of[q] for q in nbrs(*p) if node_of[q] >= 0]
            cand = [k for k in dict.fromkeys(cand)]
            if exclude is not None and len(cand) > 1:
                cand = [k for k in cand if k != exclude] or cand
            return cand[0] if cand else None
        u = node_near(order[0])
        v = node_near(order[-1], exclude=u if len(order) <= 2 else None)
        if len(order) == 1 and u is not None:
            cand = [k for k in dict.fromkeys(node_of[q] for q in nbrs(*order[0]) if node_of[q] >= 0)]
            v = cand[1] if len(cand) > 1 else None
        if u is None or v is None:
            # a ring or a chain with a missing end: make artificial nodes at the loose ends
            if u is None:
                u = len(nodes); nodes.append(dict(xy=np.array([float(order[0][1]), float(order[0][0])]), px=[order[0]]))
            if v is None:
                if not ends:                           # closed ring: both ends at the same artificial node
                    v = u
                else:
                    v = len(nodes); nodes.append(dict(xy=np.array([float(order[-1][1]), float(order[-1][0])]), px=[order[-1]]))
        path = np.array([nodes[u]["xy"]] + [(float(x), float(y)) for y, x in order] + [nodes[v]["xy"]])
        edges.append(dict(u=int(u), v=int(v), path=path))
        seen_pairs.add((min(u, v), max(u, v)))
    # node pixels that touch each other directly (no chain pixel between): a zero-length edge
    for k, n in enumerate(nodes):
        for (y, x) in n["px"]:
            for q in nbrs(y, x):
                j = node_of[q]
                if j >= 0 and j != k and (min(j, k), max(j, k)) not in seen_pairs:
                    seen_pairs.add((min(j, k), max(j, k)))
                    edges.append(dict(u=int(k), v=int(j), path=np.array([nodes[k]["xy"], nodes[j]["xy"]])))
    return nodes, edges


def length(path):
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def degrees(nodes, edges):
    d = np.zeros(len(nodes), int)
    for e in edges:
        d[e["u"]] += 1; d[e["v"]] += 1
    return d


def merge_deg2(nodes, edges, keep=()):
    """Join the two edges at every node of degree 2 (not a self loop), drop unused nodes. keep: node ids never merged."""
    keep = set(keep)
    changed = True
    while changed:
        changed = False
        d = degrees(nodes, edges)
        inc = {}
        for i, e in enumerate(edges):
            inc.setdefault(e["u"], []).append(i); inc.setdefault(e["v"], []).append(i)
        for n, ii in inc.items():
            if d[n] == 2 and len(ii) == 2 and n not in keep:
                a, b = edges[ii[0]], edges[ii[1]]
                pa = a["path"] if a["v"] == n else a["path"][::-1]
                pb = b["path"] if b["u"] == n else b["path"][::-1]
                ua = a["u"] if a["v"] == n else a["v"]
                vb = b["v"] if b["u"] == n else b["u"]
                new = dict(a, u=ua, v=vb, path=np.vstack([pa, pb[1:]]))
                edges = [e for k, e in enumerate(edges) if k not in ii] + [new]
                changed = True
                break
    used = sorted({e["u"] for e in edges} | {e["v"] for e in edges})
    remap = {n: i for i, n in enumerate(used)}
    nodes = [nodes[n] for n in used]
    for e in edges:
        e["u"] = remap[e["u"]]; e["v"] = remap[e["v"]]
    return nodes, edges

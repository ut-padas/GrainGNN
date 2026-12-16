"""Tests for extract.slice_graph: synthetic images with a lens, a one-cell lens, a diagonal self-contact, a wrap
shift, a walled domain, and few grains in a periodic box. Run with pytest or `python tests/test_slice_graph.py`."""
import sys, os, functools, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from extract.slice_graph import build_slice_graph, fit_lines
from extract.periodic_grid import wrap_delta, whole_boxes, image_near


def voronoi_image(n=160, seed=3, ngrains=40, periodic=True):
    rng = np.random.default_rng(seed); pts = rng.random((ngrains, 2)) * n
    yy, xx = np.mgrid[0:n, 0:n]
    best = np.full((n, n), np.inf); lab = np.zeros((n, n), int)
    for g, (px, py) in enumerate(pts, start=1):
        dx, dy = xx - px, yy - py
        if periodic: dx = (dx + n / 2) % n - n / 2; dy = (dy + n / 2) % n - n / 2
        d = dx * dx + dy * dy
        m = d < best; best[m] = d[m]; lab[m] = g
    return lab


@functools.lru_cache(None)
def few_grains(n=120):
    """Valid periodic slices of 4 to 12 grains: grains wider than half the box, edges longer than it."""
    images = [voronoi_image(n=n, seed=seed, ngrains=ngrains) for seed in range(6) for ngrains in (4, 6, 8, 12)]
    return [G for G in map(build_slice_graph, images) if G.valid]


def test_image_near_moves_by_whole_boxes():
    shape, d = (40, 100), np.array([[30.0, 5.0], [-45.0, 19.0], [2.0, -21.0]])
    assert whole_boxes(d, shape, (True, True)).tolist() == [[0, 0], [0, 0], [0, -1]]
    assert whole_boxes(d, shape, (False, False)).tolist() == [[0, 0]] * 3
    boxes = np.array([[1, 0], [-1, 1], [0, -2]])
    near = d + boxes * [100, 40]
    assert np.array_equal(image_near(d, near + 3, shape, (True, True)), near)
    assert np.array_equal(image_near(d, near + 3, shape, (True, False)), d + boxes * [100, 0])
    for axis, L in enumerate((100, 40)):
        assert np.array_equal(image_near(d, 0 * d, shape, (True, True))[:, axis], wrap_delta(d[:, axis], L, True))


def test_edge_vectors_follow_the_boundary():
    n, long_edges = 120, 0
    for G in few_grains(n):
        for e in G.edges.values():
            boxes = (e.vector - (G.junctions[e.j2].pos - G.junctions[e.j1].pos)) / n
            assert np.allclose(boxes, np.round(boxes)), 'between its junctions, up to whole boxes'
            assert np.abs(e.vector - (e.path[-1] - e.path[0])).max() < 5, 'the image the path reaches'
            assert np.isclose(e.length, np.hypot(*e.vector), atol=5)
            long_edges += max(np.abs(e.vector)) > n / 2
    assert long_edges > 2


def test_wide_grains_hold_their_centroid():
    n, wide = 120, 0
    for G in few_grains(n):
        for g in G.grains.values():
            forward = [[1] if G.edges[e].j1 == j else [-1] for j, e in zip(g.junctions, g.edges)]
            steps = np.array([G.edges[e].vector for e in g.edges]) * forward
            assert np.allclose(steps.sum(0), 0), 'the polygon closes in the plane'
            wide += np.ptp(np.cumsum(steps, 0), 0).max() > n / 2
            x, y = g.centroid
            assert G.cleaned[int(y), int(x)] == g.gid, 'convex: the mean of its junctions lies inside'
    assert wide > 50


def test_periodic_voronoi_is_trivalent():
    S = voronoi_image(); G = build_slice_graph(S)
    assert G.valid, G.report
    assert G.report['junctions'] == 2 * G.report['grains'], G.report
    assert set(G.report['degree_hist']) == {3}
    assert all(len(g.junctions) >= 3 for g in G.grains.values())


def test_lens_grain_is_allowed():
    S = voronoi_image()
    # carve a lens: a thin strip of a new grain along part of the boundary between two neighbouring grains
    G0 = build_slice_graph(S); E = max(G0.edges.values(), key=lambda e: e.length)       # longest boundary
    a, b = E.pair; P = E.path[len(E.path) // 4: 3 * len(E.path) // 4]                   # middle half of that boundary
    S2 = G0.cleaned.copy(); lens_id = S2.max() + 1; H, W = S2.shape
    for x, y in P:
        for dy in (-1, 0):
            for dx in (-1, 0):
                yy, xx = (int(np.floor(y)) + dy) % H, (int(np.floor(x)) + dx) % W
                if S2[yy, xx] in (a, b): S2[yy, xx] = lens_id
    G = build_slice_graph(S2)
    assert G.valid, G.report
    lens = G.grains[lens_id]
    assert lens.two_sided and lens.neighbours == {a, b}, (lens.neighbours, lens.two_sided)
    assert len(lens.junctions) == 2 and len(lens.edges) == 2
    assert G.junctions[lens.junctions[0]].triple == G.junctions[lens.junctions[1]].triple, 'both lens junctions carry the same triple'
    assert G.report['duplicate_triples'] >= 1


def test_one_cell_lens_has_its_junctions_on_neighbouring_corners():
    S = np.empty((40, 40), int)                                                     # four bricks on a torus
    S[:20, :20], S[:20, 20:] = 1, 2
    S[20:] = np.roll(np.where(np.arange(40) < 20, 3, 4), 10)[None]
    S[10, 20] = 5                                                                   # one cell of 2 beside 1
    G = build_slice_graph(S)
    assert G.valid, G.report
    lens = G.grains[5]
    assert lens.two_sided and lens.neighbours == {1, 2} and len(lens.junctions) == 2
    assert sorted(G.junctions[j].corner for j in lens.junctions) == [(9, 19), (10, 19)]
    assert all(G.junctions[j].triple == (1, 2, 5) for j in lens.junctions)
    assert sorted(G.edges[e].length_path for e in lens.edges) == [1, 3]

def test_enclosed_grain_is_allowed():
    S = voronoi_image(); G0 = build_slice_graph(S)
    host = max(G0.grains.values(), key=lambda g: g.area); cx, cy = host.centroid        # paint a disk inside the largest grain
    yy, xx = np.mgrid[0:S.shape[0], 0:S.shape[1]]; disk = np.hypot(xx - cx, yy - cy) <= 2.5
    S2 = G0.cleaned.copy(); new_id = S2.max() + 1; S2[disk & (S2 == host.gid)] = new_id
    G = build_slice_graph(S2)
    assert G.valid, G.report
    assert G.report['enclosed'] == 1 and G.report['junctions'] == G0.report['junctions']
    inner = G.grains[new_id]
    assert inner.neighbours == {host.gid} and not inner.junctions and not inner.two_sided
    assert new_id in G.grains[host.gid].neighbours
    assert np.allclose(inner.centroid, [cx, cy], atol=0.5)


def test_diagonal_self_contact_is_resolved():
    S = voronoi_image().copy(); G0 = build_slice_graph(S, cleanup=False)
    J = next(iter(G0.junctions.values())); i, j = J.corner; H, W = S.shape
    a, b, c = S[i, j], S[(i + 1) % H, j], S[i, (j + 1) % W]
    S[(i + 1) % H, j] = S[i, (j + 1) % W]                                           # make one grain touch itself across the diagonal
    G = build_slice_graph(S)
    assert G.valid and set(G.report['degree_hist']) == {3}, G.report


def test_wrap_shift_invariance():
    S = voronoi_image(); G = build_slice_graph(S); sx, sy = 37, 91
    G2 = build_slice_graph(np.roll(np.roll(S, sy, 0), sx, 1))
    assert G2.valid and G2.report['junctions'] == G.report['junctions'] and G2.report['edges'] == G.report['edges']
    p1 = sorted((J.triple, tuple(np.round(J.pos, 2))) for J in G.junctions.values())
    p2 = sorted((J.triple, tuple(np.round((J.pos - np.array([sx, sy])) % np.array(S.shape[::-1]), 2))) for J in G2.junctions.values())
    assert [t for t, _ in p1] == [t for t, _ in p2]
    d = np.array([np.hypot(*(((np.array(q1) - np.array(q2)) + 80) % 160 - 80)) for (_, q1), (_, q2) in zip(p1, p2)])
    assert d.max() < 1e-6, d.max()


def test_walled_domain_is_a_disk():
    S = voronoi_image(periodic=False)                                                # ids 1..40; 0 is the wall
    G = build_slice_graph(S, periodic=(False, False), wall_id=0)
    assert G.valid, G.report
    assert G.report['euler'] == 2 and set(G.report['degree_hist']) == {3}
    assert G.report['junctions'] == 2 * (G.report['grains'] - 1)                    # trivalent planar: V = 2 (F - 2)
    assert 0 not in G.grains and any(0 in g.neighbours for g in G.grains.values())
    assert G.shape == (S.shape[0] + 2, S.shape[1] + 2)                               # positions refer to the padded image
    P = np.array([J.pos for J in G.junctions.values()])
    assert (P >= 0.5 - 1e-9).all() and (P[:, 0] <= S.shape[1] + 1.5).all() and (P[:, 1] <= S.shape[0] + 1.5).all()   # wall junctions sit on the wall line


def noisy_image(n=30, seed=0, ids=4):
    """Random ids cell by cell: without cleanup, corners of degree 4 and corners of four ids."""
    return np.random.default_rng(seed).integers(1, ids + 1, (n, n))


def test_edges_run_between_the_corners_of_their_junctions():
    for S, kwargs in ((voronoi_image(), {}), (noisy_image(), dict(cleanup=False)),
                      (noisy_image(seed=1), dict(periodic=(False, True), wall_id=0, cleanup=False))):
        G = build_slice_graph(S, **kwargs); H, W = G.shape
        assert G.valid or set(G.report['degree_hist']) != {3}
        corner_of = {J.corner: J.jid for J in G.junctions.values()}
        assert len(corner_of) == len(G.junctions), 'a corner belongs to one junction'
        listed = sorted((jid, eid) for jid, J in G.junctions.items() for eid in J.edges)
        assert listed == sorted((j, E.eid) for E in G.edges.values() for j in (E.j1, E.j2))
        assert all(J.edges == sorted(J.edges) for J in G.junctions.values())
        for E in G.edges.values():
            ends = [(int(np.floor(y)) % H, int(np.floor(x)) % W) for x, y in (E.path[0], E.path[-1])]
            assert [corner_of[c] for c in ends] == [E.j1, E.j2]
            assert (np.abs(np.diff(E.path, axis=0)).sum(1) == 1).all() and E.length_path == len(E.path) - 1
            inner = {(int(np.floor(y)) % H, int(np.floor(x)) % W) for x, y in E.path[1:-1]}
            assert not inner & set(corner_of), 'a path passes no junction corner'
        first = [E for E in G.edges.values() if E.j1 == 0 and E.eid < len(G.junctions[0].edges)]
        assert [E.eid for E in first] == list(range(len(first))) and first, 'edges are numbered junction by junction'


def refined_one_by_one(G, fit_len=8, max_shift=2.0, max_condition=1e6):
    """The refined positions of an unrefined network, each junction fitted on its own with np.cov and eigh."""
    H, W = G.shape; out = {}
    for J in G.junctions.values():
        A, b, n = np.zeros((2, 2)), np.zeros(2), 0
        for eid in J.edges:
            E = G.edges[eid]; path = E.path
            if E.j1 != J.jid:
                path = path[::-1]
                start = J.pos_raw + [wrap_delta(path[0, 0] - J.pos_raw[0], W, G.periodic[0]), wrap_delta(path[0, 1] - J.pos_raw[1], H, G.periodic[1])]
                path = path - path[0] + start
            pts = path[:fit_len]
            if len(pts) < 3: continue
            c = pts.mean(0); nrm = np.linalg.eigh(np.cov((pts - c).T))[1][:, 0]
            A += np.outer(nrm, nrm); b += np.outer(nrm, nrm) @ c; n += 1
        out[J.jid] = J.pos_raw
        if n >= 2 and np.linalg.cond(A) < max_condition:
            p = np.linalg.solve(A, b)
            if np.hypot(*(p - J.pos_raw)) <= max_shift:
                out[J.jid] = np.array([p[0] % W if G.periodic[0] else p[0], p[1] % H if G.periodic[1] else p[1]])
    return out


def test_refined_positions_are_those_of_each_junction_alone():
    for S, kwargs in ((voronoi_image(), {}), (voronoi_image(periodic=False), dict(periodic=(False, False), wall_id=0)),
                      (noisy_image(), dict(cleanup=False))):
        G = build_slice_graph(S, **kwargs); raw = build_slice_graph(S, refine=False, **kwargs)
        want = refined_one_by_one(raw)
        assert list(G.junctions) == list(want)
        moved = sum(not np.array_equal(J.pos, J.pos_raw) for J in G.junctions.values())
        assert moved > len(G.junctions) // 2 or not G.valid
        assert all(np.array_equal(J.pos, J.pos_raw) for J in raw.junctions.values())
        d = max(np.abs(G.junctions[j].pos - want[j]).max() for j in want)
        assert d < 1e-9, d


def test_line_fits_are_those_of_each_run_alone():
    rng = np.random.default_rng(0)
    for n in range(3, 10):
        steps = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])[rng.integers(0, 4, (60, n - 1))]
        P = np.concatenate([np.zeros((60, 1, 2)), np.cumsum(steps, 1)], 1) + rng.integers(0, 100, (60, 1, 2)) + 0.5
        P[::2] += rng.random((30, 1, 2))                                          # re-anchored paths lie off the grid
        centre, normal = fit_lines(P)
        for pts, c, nrm in zip(P, centre, normal):
            w, v = np.linalg.eigh(np.cov((pts - pts.mean(0)).T))
            assert np.allclose(c, pts.mean(0), atol=1e-12)
            assert w[1] - w[0] < 1e-6 or np.allclose(np.outer(nrm, nrm), np.outer(v[:, 0], v[:, 0]), atol=1e-9)


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('ok', name)

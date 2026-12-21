"""Tests for extract.graph3d: synthetic grids with a steady drift, a shrinking grain and moving
Voronoi seeds, the edge vectors of few grains, the reuse of 2D graphs, and save/load.
Run with pytest or `python tests/test_graph3d.py`."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from extract.voxel_grid import VoxelGrid
from extract.graph2d import build_graph2d
from extract import graph3d as graph3d_module
from extract.junction_matching import match_junctions, distance
from extract.graph3d import Graph3D, build_graphs2d, build_graph3d, read_meta, ARRAY_FIELDS, FIDELITY_KEYS
from extract.periodic_grid import wrap_delta, image_near
from extract.checks import check_graph3d


def voronoi_image(pts, n=120):
    yy, xx = np.mgrid[0:n, 0:n]
    best = np.full((n, n), np.inf); lab = np.zeros((n, n), int)
    for g, (px, py) in enumerate(pts, start=1):
        dx = (xx - px + n / 2) % n - n / 2; dy = (yy - py + n / 2) % n - n / 2
        d = dx * dx + dy * dy; m = d < best; best[m] = d[m]; lab[m] = g
    return lab


def seeds(n=120, ngrains=30, seed=5):
    return np.random.default_rng(seed).random((ngrains, 2)) * n


def check_against_layers(graph3d, ids):
    """The tracker must reproduce every layer: same triples alive in each layer, same edge count."""
    for k in range(graph3d.n_layers):
        G = build_graph2d(ids[k])
        want = sorted(tuple(j.triple) for j in G.junctions.values())
        have = sorted(tuple(t) for t in graph3d.triple[k][graph3d.track[k] >= 0])
        assert want == have, k
        assert graph3d.edge_offsets[k + 1] - graph3d.edge_offsets[k] == len(G.edges)
        assert np.isfinite(graph3d.pos[k][graph3d.track[k] >= 0]).all()
        assert (graph3d.area[k] > 0).sum() == len(G.grains)


def test_static_stack_has_constant_tracks_and_no_events():
    S = voronoi_image(seeds()); ids = np.stack([S] * 4)
    graph3d = build_graph3d(VoxelGrid(ids=ids, cell=1.0, dz=1.0))
    check_against_layers(graph3d, ids)
    assert len(graph3d.events) == 0
    assert graph3d.n_slots == 2 * len(np.unique(S))
    assert (graph3d.track == graph3d.track[0]).all() and (graph3d.triple == graph3d.triple[0]).all()
    assert np.allclose(graph3d.pos, graph3d.pos[0])


def test_drifting_stack_tracks_every_junction():
    S = voronoi_image(seeds()); n = S.shape[0]
    ids = np.stack([np.roll(np.roll(S, k, 0), 2 * k, 1) for k in range(6)])      # each layer moves by (2, 1) cells
    graph3d = build_graph3d(VoxelGrid(ids=ids, cell=1.0, dz=1.0))
    check_against_layers(graph3d, ids)
    assert len(graph3d.events) == 0 and (graph3d.track >= 0).all()
    step = np.diff(graph3d.pos, axis=0)
    assert np.allclose(wrap_delta(step[..., 0], n, True), 2) and np.allclose(wrap_delta(step[..., 1], n, True), 1)


def shrinking_grid(layers=8):
    """A Voronoi image in which one grain is eroded towards its seed until it is gone in the last layer."""
    pts = seeds(); S = voronoi_image(pts); n = S.shape[0]
    g = int(np.argmax(np.bincount(S.ravel())))                                   # the largest grain
    without = voronoi_image(np.delete(pts, g - 1, 0)); without[without >= g] += 1  # same ids, g absent
    yy, xx = np.mgrid[0:n, 0:n]; px, py = pts[g - 1]
    r = np.hypot((xx - px + n / 2) % n - n / 2, (yy - py + n / 2) % n - n / 2)
    rmax = r[S == g].max()
    layers_ids = []
    for k in range(layers):
        keep = (S == g) & (r <= rmax * (1 - k / (layers - 1)) - 0.5)
        layers_ids.append(np.where(S == g, np.where(keep, S, without), S))
    return np.stack(layers_ids), g


def test_shrinking_grain_is_eliminated_and_slots_are_reused():
    ids, g = shrinking_grid()
    graph3d = build_graph3d(VoxelGrid(ids=ids, cell=1.0, dz=1.0))
    check_against_layers(graph3d, ids)
    assert graph3d.valid.all()
    elim = graph3d.events_of('eliminate')
    assert len(elim) == 1 and elim[0]['grain'] == g and elim[0]['k'] == graph3d.n_layers - 1
    assert elim[0]['n'] == graph3d.n_sides[-2, list(graph3d.gids).index(g)] >= 1
    onsets = [(ev['kind'], int(ev['k'])) for ev in graph3d.events if ev['kind'] in ('two_sided', 'enclosed')]
    assert onsets, 'the eroded disk must pass through a two-sided or enclosed state before it vanishes'
    assert all(ev['grain'] == g for ev in graph3d.events if ev['kind'] in ('two_sided', 'enclosed'))
    assert (graph3d.area[:, list(graph3d.gids).index(g)] > 0).tolist() == [True] * (graph3d.n_layers - 1) + [False]
    assert len(graph3d.events_of('appear')) == 0
    for k in range(graph3d.n_layers):                           # torus: junctions = 2 * polygons (enclosed grains are none)
        assert (graph3d.track[k] >= 0).sum() == 2 * (graph3d.n_sides[k] >= 2).sum()
    assert graph3d.n_slots == (graph3d.track[0] >= 0).sum(), 'no slot was opened beyond the first layer'
    for ev in graph3d.events_of('switch'):                                          # every switch names real pairs
        k = ev['k']
        pairs_after = {tuple(p) for p in graph3d.edge_pair[graph3d.edges_of(k)]}
        pairs_before = {tuple(p) for p in graph3d.edge_pair[graph3d.edges_of(k - 1)]}
        assert tuple(ev['pair_old']) in pairs_before and tuple(ev['pair_old']) not in pairs_after
        assert ev['pair_new'][0] < 0 or tuple(ev['pair_new']) in pairs_after
        assert (graph3d.track[k - 1, ev['slots']] >= 0).all(), 'the slots name the junctions at the ends of the lost boundary'


def moving_seeds_grid(speed, layers=10, ngrains=24, seed=11, n=120):
    pts = seeds(ngrains=ngrains, seed=seed); vel = np.random.default_rng(1).normal(size=pts.shape) * speed
    return np.stack([voronoi_image((pts + k * vel) % n, n) for k in range(layers)])


def few_grains_grid(seed=8, layers=6):
    """Eight moving grains in the box: valid layers with edges longer than half the box (seed 11: with switches)."""
    return moving_seeds_grid(0.5, layers=layers, ngrains=8, seed=seed)


def lost_pairs(graph3d):
    lost = 0
    for k in range(1, graph3d.n_layers):
        before = {tuple(p) for p in graph3d.edge_pair[graph3d.edges_of(k - 1)]}
        after = {tuple(p) for p in graph3d.edge_pair[graph3d.edges_of(k)]}
        lost += len(before - after)
    return lost


def test_moving_seeds_switches_match_lost_boundaries():
    ids = moving_seeds_grid(speed=0.5)
    graph3d = build_graph3d(VoxelGrid(ids=ids, cell=1.0, dz=1.0))
    check_against_layers(graph3d, ids)
    assert len(graph3d.events_of('eliminate')) == 0 and len(graph3d.events_of('appear')) == 0
    switches = graph3d.events_of('switch')
    assert lost_pairs(graph3d) > 0 and len(switches) == lost_pairs(graph3d)
    assert (graph3d.track >= 0).all(), 'every junction is carried through the switches'
    resolved = switches[switches['pair_new'][:, 0] >= 0]
    assert len(resolved) >= len(switches) // 2, 'most switches are clean: one boundary closes, one opens'
    for ev in resolved:                                      # the two slots trade one grain each and share the new pair
        k, (p, q) = ev['k'], ev['slots']
        four = set(graph3d.triple[k - 1, p]) | set(graph3d.triple[k - 1, q])
        assert set(ev['pair_new']) == four - set(ev['pair_old'])
        for slot in (p, q):
            assert len(set(graph3d.triple[k - 1, slot]) & set(graph3d.triple[k, slot])) == 2
            assert set(ev['pair_new']) <= set(graph3d.triple[k, slot])


def test_fast_seeds_overlapping_switches_keep_identities():
    ids = moving_seeds_grid(speed=1.5)
    graph3d = build_graph3d(VoxelGrid(ids=ids, cell=1.0, dz=1.0))
    check_against_layers(graph3d, ids)
    switches = graph3d.events_of('switch')
    assert len(switches) == lost_pairs(graph3d)
    assert (graph3d.track >= 0).all()
    assert (switches['pair_new'] < 0).any(), 'fast seeds: some switches overlap within one layer step'


def test_changed_junctions_keep_two_grains_and_stay_within_max_jump():
    graphs2d = build_graphs2d(VoxelGrid(ids=moving_seeds_grid(speed=1.5), cell=1.0, dz=1.0))
    changed = 0
    for prev, cur in zip(graphs2d, graphs2d[1:]):
        free, near = match_junctions(prev, cur), match_junctions(prev, cur, max_jump=2.0)
        for m, limit in ((free, np.inf), (near, 2.0)):
            assert sorted(m.matched.values()) == sorted(set(cur.junctions) - set(m.started))
            assert sorted(m.ended) == sorted(set(prev.junctions) - set(m.matched))
            for o in m.changed:
                old, new = prev.junctions[o], cur.junctions[m.matched[o]]
                assert len(set(old.triple) & set(new.triple)) == 2
                assert distance(old.pos, new.pos, cur.shape, cur.periodic) <= limit
        same = {o: n for o, n in free.matched.items() if o not in free.changed}
        assert same == {o: n for o, n in near.matched.items() if o not in near.changed}, 'max_jump leaves the triple matches alone'
        assert len(near.changed) <= len(free.changed)
        changed += len(free.changed)
    assert changed > 20


def test_boundary_with_the_wall_switches():
    """A grain (3) between two others at the wall (0) leaves the wall: the lost boundary with the wall is a switch
    to the boundary that opens between its two neighbours. Over a slab (4) the grain keeps three sides; without the
    slab it is a lens, which is no state of a supported graph."""
    halves = np.ones((12, 12), int); halves[:, 6:] = 2
    slab = halves.copy(); slab[6:] = 4
    for base, supported in ((slab, True), (halves, False)):
        at_wall = base.copy(); at_wall[:8, 4:8] = 3
        inside = at_wall.copy(); inside[:2] = base[:2]
        grid = VoxelGrid(ids=np.stack([at_wall, at_wall, inside, inside]), cell=1.0, dz=1.0, periodic=(False, False))
        graph3d = build_graph3d(grid, wall_id=0)
        switches = graph3d.events_of('switch')
        assert graph3d.valid.all() and len(switches) == 1 and switches[0]['k'] == 2
        assert tuple(switches[0]['pair_old']) == (0, 3) and tuple(switches[0]['pair_new']) == (1, 2)
        assert check_graph3d(graph3d, supported=supported) == []


def same_graph3d(a, b):
    return all(np.array_equal(getattr(a, name), getattr(b, name), equal_nan=getattr(a, name).dtype.kind == 'f')
               for name in ARRAY_FIELDS)


class count_builds:
    """Counts the build_graph2d calls of graph3d inside a with block."""
    def __enter__(self):
        self.n, self.build = 0, graph3d_module.build_graph2d
        def counted(*args, **kwargs):
            self.n += 1
            return self.build(*args, **kwargs)
        graph3d_module.build_graph2d = counted
        return self

    def __exit__(self, *exc):
        graph3d_module.build_graph2d = self.build


def test_given_graphs_give_the_same_trajectory():
    ids, _ = shrinking_grid(layers=6); grid = VoxelGrid(ids=ids, cell=1.0, dz=1.0)
    graphs2d = build_graphs2d(grid)
    with count_builds() as built:
        graph3d = build_graph3d(grid, graphs2d=graphs2d)
        again = build_graphs2d(grid, known=[None, *graphs2d[1:]])
    assert built.n == 1 and all(a is b for a, b in zip(again[1:], graphs2d[1:]))
    assert same_graph3d(graph3d, build_graph3d(grid))
    assert same_graph3d(graph3d, build_graph3d(grid, graphs2d=again))


def test_edge_vectors_are_those_of_the_slices():
    ids = few_grains_grid()
    n = ids.shape[1]
    graph3d = build_graph3d(VoxelGrid(ids=ids, cell=1.0, dz=1.0))
    assert graph3d.valid.all() and graph3d.edge_vector.shape == graph3d.edge_slots.shape
    for k in range(graph3d.n_layers):
        e = graph3d.edges_of(k)
        vector = graph3d.edge_vector[e]
        assert np.array_equal(vector, [edge.vector for edge in build_graph2d(ids[k]).edges.values()])
        a, b = graph3d.edge_slots[e].T
        between = graph3d.pos[k, b] - graph3d.pos[k, a]
        assert np.array_equal(image_near(between, vector, graph3d.shape, graph3d.periodic), vector)
        assert np.array_equal(image_near(between + 1.5, vector, graph3d.shape, graph3d.periodic), vector + 1.5)
        nearest = np.stack([wrap_delta(between[:, axis], n, True) for axis in (0, 1)], 1)
        long = np.abs(vector).max(1) > n / 2
        assert long.sum() >= 2 and np.array_equal(np.abs(vector - nearest).max(1) == n, long)
        assert np.array_equal(vector[~long], nearest[~long])


def test_save_load_roundtrip(tmp_path=None):
    ids, _ = shrinking_grid(layers=4)
    graph3d = build_graph3d(VoxelGrid(ids=ids, cell=0.5, dz=0.25, z0=2.0, source='synthetic'))
    graph3d.name, graph3d.params = 'run1', {'G': 1.9, 'seed': 7, 'material': 'a.json'}
    path = os.path.join(tmp_path or os.environ.get('TMPDIR', '/tmp'), 'traj_test.npz')
    graph3d.save(path); back = Graph3D.load(path)
    assert back.name == 'run1' and back.params == graph3d.params and not os.path.exists(path + '.tmp')
    assert back.fidelity is None
    graph3d.fidelity = np.arange(4 * len(FIDELITY_KEYS), dtype=np.int32).reshape(4, -1)
    graph3d.save(path)
    assert np.array_equal(Graph3D.load(path).fidelity, graph3d.fidelity) and read_meta(path)['fidelity_keys'] == list(FIDELITY_KEYS)
    assert read_meta(path)['params'] == graph3d.params and read_meta(path)['shape'] == list(graph3d.shape)
    for name in ('area', 'triple', 'track', 'edge_slots', 'edge_pair', 'edge_vector', 'valid'):
        assert np.array_equal(getattr(graph3d, name), getattr(back, name)), name
    assert np.allclose(graph3d.pos, back.pos, equal_nan=True)
    assert back.events.dtype == graph3d.events.dtype and len(back.events) == len(graph3d.events)
    assert back.cell == 0.5 and back.dz == 0.25 and back.z0 == 2.0
    assert np.allclose(back.heights(), 2.0 + 0.25 * np.arange(4))
    with np.load(path) as data:                                     # saved elsewhere: one more report column, a smoothed copy
        saved = {name: data[name] for name in data.files}
    meta = json.loads(str(saved['meta']))
    meta['report_keys'].insert(5, 'split_clusters')
    saved['report'] = np.insert(saved['report'], 5, 9, axis=1)
    saved['pos_smooth'], meta['smooth_window'] = saved['pos'], 5
    np.savez(path, **{**saved, 'meta': json.dumps(meta)})
    assert np.array_equal(Graph3D.load(path).report, graph3d.report)
    os.remove(path)


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('ok', name)

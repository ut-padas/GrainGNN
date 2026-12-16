"""Tests for extract.stack_tracking: synthetic stacks with a steady drift, a shrinking grain and moving
Voronoi seeds, the edge vectors of few grains, the reuse of slice graphs, and save/load.
Run with pytest or `python tests/test_stack_tracking.py`."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from extract.grain_field import Field
from extract.slice_graph import build_slice_graph
from extract import stack_tracking
from extract.stack_tracking import slice_graphs, track_stack
from extract.junction_matching import match_junctions, distance
from extract.trajectory import Trajectory, smooth_tracks, read_meta, ARRAY_FIELDS, FIDELITY_KEYS
from extract.periodic_grid import wrap_delta, image_near
from extract.checks import check_trajectory


def voronoi_image(pts, n=120):
    yy, xx = np.mgrid[0:n, 0:n]
    best = np.full((n, n), np.inf); lab = np.zeros((n, n), int)
    for g, (px, py) in enumerate(pts, start=1):
        dx = (xx - px + n / 2) % n - n / 2; dy = (yy - py + n / 2) % n - n / 2
        d = dx * dx + dy * dy; m = d < best; best[m] = d[m]; lab[m] = g
    return lab


def seeds(n=120, ngrains=30, seed=5):
    return np.random.default_rng(seed).random((ngrains, 2)) * n


def check_against_slices(traj, ids):
    """The tracker must reproduce every slice: same triples alive in each layer, same edge count."""
    for k in range(traj.n_layers):
        G = build_slice_graph(ids[k])
        want = sorted(tuple(j.triple) for j in G.junctions.values())
        have = sorted(tuple(t) for t in traj.triple[k][traj.track[k] >= 0])
        assert want == have, k
        assert traj.edge_offsets[k + 1] - traj.edge_offsets[k] == len(G.edges)
        assert np.isfinite(traj.pos[k][traj.track[k] >= 0]).all()
        assert (traj.area[k] > 0).sum() == len(G.grains)


def test_static_stack_has_constant_tracks_and_no_events():
    S = voronoi_image(seeds()); ids = np.stack([S] * 4)
    traj = track_stack(Field(ids=ids, cell=1.0, dz=1.0))
    check_against_slices(traj, ids)
    assert len(traj.events) == 0
    assert traj.n_slots == 2 * len(np.unique(S))
    assert (traj.track == traj.track[0]).all() and (traj.triple == traj.triple[0]).all()
    assert np.allclose(traj.pos, traj.pos[0])


def test_drifting_stack_tracks_every_junction_and_smoothing_is_exact():
    S = voronoi_image(seeds()); n = S.shape[0]
    ids = np.stack([np.roll(np.roll(S, k, 0), 2 * k, 1) for k in range(6)])      # each layer moves by (2, 1) cells
    traj = track_stack(Field(ids=ids, cell=1.0, dz=1.0), smooth=5)
    check_against_slices(traj, ids)
    assert len(traj.events) == 0 and (traj.track >= 0).all()
    step = np.diff(traj.pos, axis=0)
    assert np.allclose(wrap_delta(step[..., 0], n, True), 2) and np.allclose(wrap_delta(step[..., 1], n, True), 1)
    assert traj.smooth_window == 5
    d = traj.pos_smooth - traj.pos
    assert np.allclose(wrap_delta(d[..., 0], n, True), 0, atol=1e-8) and np.allclose(wrap_delta(d[..., 1], n, True), 0, atol=1e-8)
    try:
        smooth_tracks(traj, 4)                                       # not centred: off by half a layer's drift
    except ValueError as err:
        assert 'odd' in str(err)
    else:
        raise AssertionError('an even smoothing window')


def shrinking_stack(layers=8):
    """A Voronoi image in which one grain is eroded towards its seed until it is gone in the last layer."""
    pts = seeds(); S = voronoi_image(pts); n = S.shape[0]
    g = int(np.argmax(np.bincount(S.ravel())))                                   # the largest grain
    without = voronoi_image(np.delete(pts, g - 1, 0)); without[without >= g] += 1  # same ids, g absent
    yy, xx = np.mgrid[0:n, 0:n]; px, py = pts[g - 1]
    r = np.hypot((xx - px + n / 2) % n - n / 2, (yy - py + n / 2) % n - n / 2)
    rmax = r[S == g].max()
    stack = []
    for k in range(layers):
        keep = (S == g) & (r <= rmax * (1 - k / (layers - 1)) - 0.5)
        stack.append(np.where(S == g, np.where(keep, S, without), S))
    return np.stack(stack), g


def test_shrinking_grain_is_eliminated_and_slots_are_reused():
    ids, g = shrinking_stack()
    traj = track_stack(Field(ids=ids, cell=1.0, dz=1.0))
    check_against_slices(traj, ids)
    assert traj.valid.all()
    elim = traj.events_of('eliminate')
    assert len(elim) == 1 and elim[0]['grain'] == g and elim[0]['k'] == traj.n_layers - 1
    assert elim[0]['n'] == traj.n_sides[-2, list(traj.gids).index(g)] >= 1
    onsets = [(ev['kind'], int(ev['k'])) for ev in traj.events if ev['kind'] in ('two_sided', 'enclosed')]
    assert onsets, 'the eroded disk must pass through a two-sided or enclosed state before it vanishes'
    assert all(ev['grain'] == g for ev in traj.events if ev['kind'] in ('two_sided', 'enclosed'))
    assert (traj.area[:, list(traj.gids).index(g)] > 0).tolist() == [True] * (traj.n_layers - 1) + [False]
    assert len(traj.events_of('appear')) == 0
    for k in range(traj.n_layers):                           # torus: junctions = 2 * polygons (enclosed grains are none)
        assert (traj.track[k] >= 0).sum() == 2 * (traj.n_sides[k] >= 2).sum()
    assert traj.n_slots == (traj.track[0] >= 0).sum(), 'no slot was opened beyond the first layer'
    for ev in traj.events_of('switch'):                                          # every switch names real pairs
        k = ev['k']
        pairs_after = {tuple(p) for p in traj.edge_pair[traj.edges_of(k)]}
        pairs_before = {tuple(p) for p in traj.edge_pair[traj.edges_of(k - 1)]}
        assert tuple(ev['pair_old']) in pairs_before and tuple(ev['pair_old']) not in pairs_after
        assert ev['pair_new'][0] < 0 or tuple(ev['pair_new']) in pairs_after
        assert (traj.track[k - 1, ev['slots']] >= 0).all(), 'the slots name the junctions at the ends of the lost boundary'


def moving_seeds_stack(speed, layers=10, ngrains=24, seed=11, n=120):
    pts = seeds(ngrains=ngrains, seed=seed); vel = np.random.default_rng(1).normal(size=pts.shape) * speed
    return np.stack([voronoi_image((pts + k * vel) % n, n) for k in range(layers)])


def few_grains_stack(seed=8, layers=6):
    """Eight moving grains in the box: valid layers with edges longer than half the box (seed 11: with switches)."""
    return moving_seeds_stack(0.5, layers=layers, ngrains=8, seed=seed)


def lost_pairs(traj):
    lost = 0
    for k in range(1, traj.n_layers):
        before = {tuple(p) for p in traj.edge_pair[traj.edges_of(k - 1)]}
        after = {tuple(p) for p in traj.edge_pair[traj.edges_of(k)]}
        lost += len(before - after)
    return lost


def test_moving_seeds_switches_match_lost_boundaries():
    ids = moving_seeds_stack(speed=0.5)
    traj = track_stack(Field(ids=ids, cell=1.0, dz=1.0))
    check_against_slices(traj, ids)
    assert len(traj.events_of('eliminate')) == 0 and len(traj.events_of('appear')) == 0
    switches = traj.events_of('switch')
    assert lost_pairs(traj) > 0 and len(switches) == lost_pairs(traj)
    assert (traj.track >= 0).all(), 'every junction is carried through the switches'
    resolved = switches[switches['pair_new'][:, 0] >= 0]
    assert len(resolved) >= len(switches) // 2, 'most switches are clean: one boundary closes, one opens'
    for ev in resolved:                                      # the two slots trade one grain each and share the new pair
        k, (p, q) = ev['k'], ev['slots']
        four = set(traj.triple[k - 1, p]) | set(traj.triple[k - 1, q])
        assert set(ev['pair_new']) == four - set(ev['pair_old'])
        for slot in (p, q):
            assert len(set(traj.triple[k - 1, slot]) & set(traj.triple[k, slot])) == 2
            assert set(ev['pair_new']) <= set(traj.triple[k, slot])


def test_fast_seeds_overlapping_switches_keep_identities():
    ids = moving_seeds_stack(speed=1.5)
    traj = track_stack(Field(ids=ids, cell=1.0, dz=1.0))
    check_against_slices(traj, ids)
    switches = traj.events_of('switch')
    assert len(switches) == lost_pairs(traj)
    assert (traj.track >= 0).all()
    assert (switches['pair_new'] < 0).any(), 'fast seeds: some switches overlap within one layer step'


def test_changed_junctions_keep_two_grains_and_stay_within_max_jump():
    graphs = slice_graphs(Field(ids=moving_seeds_stack(speed=1.5), cell=1.0, dz=1.0))
    changed = 0
    for prev, cur in zip(graphs, graphs[1:]):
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
    slab it is a lens, which is no state of a view."""
    halves = np.ones((12, 12), int); halves[:, 6:] = 2
    slab = halves.copy(); slab[6:] = 4
    for base, view in ((slab, True), (halves, False)):
        at_wall = base.copy(); at_wall[:8, 4:8] = 3
        inside = at_wall.copy(); inside[:2] = base[:2]
        field = Field(ids=np.stack([at_wall, at_wall, inside, inside]), cell=1.0, dz=1.0, periodic=(False, False))
        traj = track_stack(field, wall_id=0)
        switches = traj.events_of('switch')
        assert traj.valid.all() and len(switches) == 1 and switches[0]['k'] == 2
        assert tuple(switches[0]['pair_old']) == (0, 3) and tuple(switches[0]['pair_new']) == (1, 2)
        assert check_trajectory(traj, view=view) == []


def same_trajectory(a, b):
    return all(np.array_equal(getattr(a, name), getattr(b, name), equal_nan=getattr(a, name).dtype.kind == 'f')
               for name in ARRAY_FIELDS)


class count_builds:
    """Counts the build_slice_graph calls of stack_tracking inside a with block."""
    def __enter__(self):
        self.n, self.build = 0, stack_tracking.build_slice_graph
        def counted(*args, **kwargs):
            self.n += 1
            return self.build(*args, **kwargs)
        stack_tracking.build_slice_graph = counted
        return self

    def __exit__(self, *exc):
        stack_tracking.build_slice_graph = self.build


def test_given_graphs_give_the_same_trajectory():
    ids, _ = shrinking_stack(layers=6); field = Field(ids=ids, cell=1.0, dz=1.0)
    graphs = slice_graphs(field)
    with count_builds() as built:
        traj = track_stack(field, graphs=graphs)
        again = slice_graphs(field, known=[None, *graphs[1:]])
    assert built.n == 1 and all(a is b for a, b in zip(again[1:], graphs[1:]))
    assert same_trajectory(traj, track_stack(field))
    assert same_trajectory(traj, track_stack(field, graphs=again))


def test_edge_vectors_are_those_of_the_slices():
    ids = few_grains_stack()
    n = ids.shape[1]
    traj = track_stack(Field(ids=ids, cell=1.0, dz=1.0))
    assert traj.valid.all() and traj.edge_vector.shape == traj.edge_slots.shape
    for k in range(traj.n_layers):
        e = traj.edges_of(k)
        vector = traj.edge_vector[e]
        assert np.array_equal(vector, [edge.vector for edge in build_slice_graph(ids[k]).edges.values()])
        a, b = traj.edge_slots[e].T
        between = traj.pos[k, b] - traj.pos[k, a]
        assert np.array_equal(image_near(between, vector, traj.shape, traj.periodic), vector)
        assert np.array_equal(image_near(between + 1.5, vector, traj.shape, traj.periodic), vector + 1.5)
        nearest = np.stack([wrap_delta(between[:, axis], n, True) for axis in (0, 1)], 1)
        long = np.abs(vector).max(1) > n / 2
        assert long.sum() >= 2 and np.array_equal(np.abs(vector - nearest).max(1) == n, long)
        assert np.array_equal(vector[~long], nearest[~long])


def test_save_load_roundtrip(tmp_path=None):
    ids, _ = shrinking_stack(layers=4)
    traj = track_stack(Field(ids=ids, cell=0.5, dz=0.25, z0=2.0, source='synthetic'), smooth=3)
    traj.name, traj.params = 'run1', {'G': 1.9, 'seed': 7, 'material': 'a.json'}
    path = os.path.join(tmp_path or os.environ.get('TMPDIR', '/tmp'), 'traj_test.npz')
    traj.save(path); back = Trajectory.load(path)
    assert back.name == 'run1' and back.params == traj.params and not os.path.exists(path + '.tmp')
    assert back.fidelity is None
    traj.fidelity = np.arange(4 * len(FIDELITY_KEYS), dtype=np.int32).reshape(4, -1)
    traj.save(path)
    assert np.array_equal(Trajectory.load(path).fidelity, traj.fidelity) and read_meta(path)['fidelity_keys'] == list(FIDELITY_KEYS)
    assert read_meta(path)['params'] == traj.params and read_meta(path)['shape'] == list(traj.shape)
    for name in ('area', 'triple', 'track', 'edge_slots', 'edge_pair', 'edge_vector', 'valid'):
        assert np.array_equal(getattr(traj, name), getattr(back, name)), name
    assert np.allclose(traj.pos, back.pos, equal_nan=True) and np.allclose(traj.pos_smooth, back.pos_smooth, equal_nan=True)
    assert back.events.dtype == traj.events.dtype and len(back.events) == len(traj.events)
    assert back.cell == 0.5 and back.dz == 0.25 and back.z0 == 2.0 and back.smooth_window == 3
    assert np.allclose(back.heights(), 2.0 + 0.25 * np.arange(4))
    with np.load(path) as data:                                     # saved with one more report column, elsewhere
        saved = {name: data[name] for name in data.files}
    meta = json.loads(str(saved['meta']))
    meta['report_keys'].insert(5, 'split_clusters')
    saved['report'] = np.insert(saved['report'], 5, 9, axis=1)
    np.savez(path, **{**saved, 'meta': json.dumps(meta)})
    assert np.array_equal(Trajectory.load(path).report, traj.report)
    os.remove(path)


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('ok', name)

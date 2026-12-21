"""Tests for extract.samples: the training samples of a 3D graph, the run parameters on them, the span, a model step.
Run with pytest or `python tests/test_samples.py`."""
import sys, os, types, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(__file__))
from test_graph3d import voronoi_image, seeds, moving_seeds_grid, few_grains_grid
from extract.voxel_grid import VoxelGrid
from extract.graph3d import build_graph3d
from extract.graph3d import EVENT_DTYPE
from extract.features import fit_features
from extract.samples import build_samples, calibrate_span, span_choices, summary, SCALING, Z_RANGE_UM


def test_static_samples():
    S = voronoi_image(seeds()); ids = np.stack([S] * 6)
    graph3d = build_graph3d(VoxelGrid(ids=ids, cell=0.5, dz=0.25))
    samples = build_samples(graph3d, G=5.0, R=1.0, span=2)
    assert len(samples) == 4 and [s.physical_params['height'] for s in samples] == [0, 1, 2, 3]
    s = samples[0]; nG, J = len(graph3d.gids), graph3d.n_slots
    assert s.features == {'grain': ['x', 'y', 'z', 'area', 'cosx', 'sinx', 'cosz', 'sinz', 'span', 'darea'],
                          'joint': ['x', 'y', 'z', 'G', 'V', 'span', 'dx', 'dy']}
    assert s.feature_dicts['grain'].shape == (nG, 10) and s.feature_dicts['joint'].shape == (J, 8)
    assert s.target_dicts['grain'].shape == (nG, 1) and s.target_dicts['joint'].shape == (J, 2)
    assert np.allclose(s.target_dicts['grain'], 0) and np.allclose(s.target_dicts['joint'], 0)
    assert (s.mask['grain'] == 1).all() and (s.mask['joint'] == 1).all() and (s.mask['edge'] == 1).all()
    assert (s.target_dicts['edge_event'] == 0).all() and (s.target_dicts['grain_event'] == 0).all()
    assert np.allclose(s.target_dicts['edge'], 0)
    assert np.isclose(s.feature_dicts['grain'][:, 3].sum(), 1.0)
    x = s.feature_dicts['joint'][:, :2]; assert (x >= 0).all() and (x < 1).all()
    assert np.allclose(s.feature_dicts['joint'][:, 3], 0.5) and np.allclose(s.feature_dicts['joint'][:, 4], 0.5)
    assert np.allclose(s.feature_dicts['joint'][:, 5], 2 * 0.25 / Z_RANGE_UM) and np.allclose(s.feature_dicts['grain'][:, 8], 2 * 0.25 / Z_RANGE_UM)
    assert np.allclose(samples[1].feature_dicts['joint'][:, 2], 0.25 / Z_RANGE_UM)
    assert (s.feature_dicts['grain'][:, 4:8] == 0).all(), 'unknown orientation -> zeros'
    E = s.edge_index_dicts[('joint', 'connect', 'joint')]
    assert E.shape == (2, 3 * J) and s.edge_index_dicts[('grain', 'push', 'joint')].shape == (2, 3 * J)
    assert (s.edge_index_dicts[('grain', 'push', 'joint')][::-1] == s.edge_index_dicts[('joint', 'pull', 'grain')]).all()
    assert all(len(t) == 3 and all(1 <= g <= nG for g in t) for t in s.vertex2joint.values()) and len(s.vertex2joint) == J
    w = s.edge_weight_dicts[('joint', 'connect', 'joint')]; assert w.shape == (3 * J, 1) and (w > 0).all() and (w < 0.5).all()
    assert np.allclose(samples[2].feature_dicts['joint'][:, 6:8], 0) and np.allclose(samples[2].feature_dicts['grain'][:, 9], 0)
    assert len(s.target_dicts['edge']) == 3 * J and len(s.mask['edge']) == 3 * J


def test_run_parameters_on_the_junctions():
    S = voronoi_image(seeds()); ids = np.stack([S] * 6)
    graph3d = build_graph3d(VoxelGrid(ids=ids, cell=0.5, dz=0.25))
    base = build_samples(graph3d, G=5.0, R=1.0, span=2)
    eps = build_samples(graph3d, G=5.0, R=1.0, span=2, params={'epsilon': 0.002}, features=('G', 'V', 'epsilon'))
    s, e = base[2], eps[2]
    assert e.features['joint'] == ['x', 'y', 'z', 'G', 'V', 'epsilon', 'span', 'dx', 'dy']
    assert e.feature_dicts['joint'].shape == (graph3d.n_slots, 9) and np.allclose(e.feature_dicts['joint'][:, 5], 0.5)
    assert np.array_equal(np.delete(e.feature_dicts['joint'], 5, axis=1), s.feature_dicts['joint'])
    only = build_samples(graph3d, G=5.0, R=1.0, span=2, params={'epsilon': 0.001}, features=('epsilon',))[0]
    assert only.features['joint'] == ['x', 'y', 'z', 'epsilon', 'span', 'dx', 'dy'] and np.allclose(only.feature_dicts['joint'][:, 3], 0.25)
    for call in (lambda: build_samples(graph3d, G=5.0, R=1.0, span=2, features=('G', 'V', 'epsilon')),             # no epsilon
                 lambda: build_samples(graph3d, G=5.0, R=1.0, span=2, params={'material': 'a'}, features=('G', 'material'))):
        try:
            call()
        except (KeyError, ValueError) as err:
            assert 'epsilon' in str(err) or 'material' in str(err)
        else:
            raise AssertionError('no error for a feature without a value or a fixed scaling')


def test_parameters_of_the_run_graph_and_fitted_features():
    S = voronoi_image(seeds()); ids = np.stack([S] * 6)
    graph3d = build_graph3d(VoxelGrid(ids=ids, cell=0.5, dz=0.25))
    given = build_samples(graph3d, G=5.0, R=1.0, span=2, seed=3, params={'epsilon': 0.002}, features=('G', 'V', 'epsilon'))
    graph3d.name, graph3d.params = 'run1', {'G': 5.0, 'V': 1.0, 'seed': 3, 'epsilon': 0.002, 'material': 'a.json'}
    stored = build_samples(graph3d, span=2, features=('G', 'V', 'epsilon'))
    assert all(np.array_equal(a.feature_dicts['joint'], b.feature_dicts['joint']) for a, b in zip(given, stored))
    assert stored[1].physical_params == {'name': 'run1', 'G': 5.0, 'R': 1.0, 'seed': 3, 'height': 1, 'run': graph3d.params}
    assert given[1].physical_params['name'] == '' and given[1].physical_params['run'] == {'G': 5.0, 'V': 1.0, 'seed': 3, 'epsilon': 0.002}
    runs = [graph3d.params, {'G': 0.5, 'V': 3.0, 'material': 'b.json'}]
    f = fit_features(('G', 'material', 'V'), runs, log=('G',))
    s = build_samples(graph3d, span=2, features=f)[0]
    assert s.features['joint'] == ['x', 'y', 'z', 'G', 'material=a.json', 'material=b.json', 'V', 'span', 'dx', 'dy']
    assert np.allclose(s.feature_dicts['joint'][:, 3:7], [1, 1, 0, 0])
    over = build_samples(graph3d, span=2, params={'V': 2.0}, features=f)[0]            # a parameter replaced
    assert np.allclose(over.feature_dicts['joint'][:, 6], 0.5) and over.physical_params['R'] == 2.0
    bare = build_samples(build_graph3d(VoxelGrid(ids=ids, cell=0.5, dz=0.25)), span=2, features=())[0]   # no run parameters
    assert bare.features['joint'] == ['x', 'y', 'z', 'span', 'dx', 'dy'] and bare.physical_params == {'name': '', 'seed': 0, 'height': 0, 'run': {}}


def test_drifting_samples_have_exact_labels_and_history():
    S = voronoi_image(seeds()); n = S.shape[0]
    ids = np.stack([np.roll(np.roll(S, k, 0), 2 * k, 1) for k in range(8)])
    graph3d = build_graph3d(VoxelGrid(ids=ids, cell=1.0, dz=1.0))
    span = 3
    samples = build_samples(graph3d, 1.0, 1.0, span=span)
    assert [s.physical_params['height'] for s in samples] == [0, 1, 2, 3, 4]
    for s in samples:
        assert (s.mask['joint'] == 1).all() and (s.target_dicts['edge_event'] == 0).all()
        assert np.allclose(s.target_dicts['joint'][:, 0], SCALING['joint'] * 2 * span / n)
        assert np.allclose(s.target_dicts['joint'][:, 1], SCALING['joint'] * span / n)
        assert np.allclose(s.target_dicts['edge'], 0, atol=1e-9) and np.allclose(s.target_dicts['grain'], 0)
        h = s.feature_dicts['joint'][:, 6:8]
        if s.physical_params['height'] >= span:
            assert np.allclose(h[:, 0], SCALING['joint'] * 2 * span / n) and np.allclose(h[:, 1], SCALING['joint'] * span / n)
        else:
            assert np.allclose(h, 0)


def test_moving_seeds_samples_masks_and_events():
    ids = moving_seeds_grid(speed=0.5); n = ids.shape[1]
    graph3d = build_graph3d(VoxelGrid(ids=ids, cell=1.0, dz=1.0))
    span = 3
    samples = build_samples(graph3d, 1.0, 1.0, span=span)
    n_switch = 0
    for s in samples:
        k = s.physical_params['height']; m = k + span
        mask = s.mask['joint'][:, 0].astype(bool)
        same = (graph3d.track[k] >= 0) & (graph3d.track[k] == graph3d.track[m]) & np.all(graph3d.triple[k] == graph3d.triple[m], axis=1)
        assert (mask == same).all()
        ev = s.target_dicts['edge_event']; E = s.edge_index_dicts[('joint', 'connect', 'joint')]
        assert (s.mask['edge'] == (ev >= 0)).all() and (ev[:len(ev) // 2] == ev[len(ev) // 2:]).all()
        joined = {frozenset(p) for p in graph3d.edge_slots[graph3d.edges_of(m)].tolist()}
        for i in range(len(ev)):
            a, b = int(E[0, i]), int(E[1, i])
            kept = graph3d.track[k, a] == graph3d.track[m, a] and graph3d.track[k, b] == graph3d.track[m, b] and frozenset((a, b)) in joined
            assert (ev[i] >= 0) == kept
        n_switch += int((ev == 1).sum()) // 2
        gone = (graph3d.track[k] >= 0) & (graph3d.track[m] != graph3d.track[k])
        assert np.allclose(s.target_dicts['joint'][gone], -SCALING['joint'] * graph3d.pos[k, gone] / n)
    assert n_switch > 0
    # at span 1 every resolved switch of the 3D graph is a switching edge of the sample
    by_layer = {}
    for s in build_samples(graph3d, 1.0, 1.0, span=1, stride=1):
        ev = s.target_dicts['edge_event']; E = s.edge_index_dicts[('joint', 'connect', 'joint')]
        by_layer[s.physical_params['height'] + 1] = {frozenset((int(E[0, i]), int(E[1, i]))) for i in np.flatnonzero(ev == 1)}
    resolved = [e for e in graph3d.events_of('switch') if e['pair_new'][0] >= 0]
    assert resolved and all(frozenset(e['slots'].tolist()) in by_layer[int(e['k'])] for e in resolved)


def test_long_edges_keep_their_length():
    ids = few_grains_grid(); n = ids.shape[1]
    graph3d = build_graph3d(VoxelGrid(ids=ids, cell=1.0, dz=1.0))
    assert graph3d.valid.all()
    length = [dict(zip(map(tuple, np.sort(graph3d.edge_slots[graph3d.edges_of(k)], 1).tolist()),
                       (np.hypot(*graph3d.edge_vector[graph3d.edges_of(k)].T) / n).tolist())) for k in range(graph3d.n_layers)]
    samples = build_samples(graph3d, 1.0, 1.0, span=2, stride=1)
    assert len(samples) == 4
    for s in samples:
        k = s.physical_params['height']
        ends = list(map(tuple, np.sort(s.edge_index_dicts[('joint', 'connect', 'joint')].T, 1).tolist()))
        assert len(set(ends)) == len(length[k]) == len(ends) // 2, 'one edge per two junctions'
        now = np.array([length[k][e] for e in ends])
        assert np.allclose(s.edge_weight_dicts[('joint', 'connect', 'joint')][:, 0], now)
        kept = s.mask['edge'] == 1
        then = np.array([length[k + 2][e] for e, keep in zip(ends, kept) if keep])
        change = np.where(s.target_dicts['edge_event'][kept] == 1, -then, then) - now[kept]
        assert (now[kept] > 0.5).any() and np.allclose(s.target_dicts['edge'][kept], 0.5 * SCALING['joint'] * change)


def test_summary_gives_the_motion_in_cells_of_a_wide_box():
    S = voronoi_image(seeds())
    wide = np.concatenate([S, S + S.max() + 1], axis=1)                # 120 x 240
    ids = np.stack([np.roll(wide, k, 0) for k in range(6)])            # one cell per layer along y
    graph3d = build_graph3d(VoxelGrid(ids=ids, cell=1.0, dz=1.0))
    assert 'max 2.0' in summary(build_samples(graph3d, 2.0, 1.0, span=2), graph3d).splitlines()[1]


def test_calibrate_span_follows_the_legacy_rule():
    def fake(n_switch, n_elim, n_layers):
        ev = np.zeros(n_switch + n_elim, EVENT_DTYPE); ev['kind'][:n_switch] = 'switch'; ev['kind'][n_switch:] = 'eliminate'
        return types.SimpleNamespace(events=ev, n_layers=n_layers)
    choices = span_choices(0.4, 121)
    assert choices == [6, 8, 10, 12, 15, 20, 24, 30, 40, 60, 120]
    assert calibrate_span(fake(134, 75, 121), choices) == 6           # cuPF seed 10020: the paper's span
    assert calibrate_span(fake(30, 10, 121), choices) == 30
    assert calibrate_span(fake(0, 0, 121), choices) == 120
    assert span_choices(0.25, 200) == [10, 13, 16, 19, 24, 32, 38, 48, 64, 96, 192]


def test_samples_need_a_periodic_box():
    ids = np.stack([voronoi_image(seeds()) + 1] * 3)
    graph3d = build_graph3d(VoxelGrid(ids=ids, cell=1.0, dz=1.0, periodic=(False, True)), wall_id=0)
    try:
        build_samples(graph3d, 2.0, 1.0, span=1)
    except ValueError as err:
        assert 'periodic in x and y' in str(err)
    else:
        raise AssertionError('samples of a walled box')


def test_samples_feed_the_model():
    try:
        import torch
        from data_loader import DynamicHeteroGraphTemporalSignal
        from models import GrainNN_regressor
        from parameters import regressor
    except ImportError as err:
        print('skipped (', err, ')'); return
    ids = moving_seeds_grid(speed=0.5)
    graph3d = build_graph3d(VoxelGrid(ids=ids, cell=1.0, dz=1.0))
    samples = build_samples(graph3d, 2.0, 1.0, span=3, params={'epsilon': 0.002}, features=('G', 'V', 'epsilon'))
    ds = DynamicHeteroGraphTemporalSignal(samples); b = ds[0]
    hp = regressor(0); hp.features, hp.targets, hp.device, hp.metadata = samples[0].features, samples[0].targets, 'cpu', b.metadata()
    model = GrainNN_regressor(hp, False, True); model.eval()
    with torch.no_grad():
        out = model(b.x_dict, b.edge_index_dict, b.edge_attr_dict)
    J, nG = graph3d.n_slots, len(graph3d.gids)
    assert out['joint'].shape == (J, 2) and out['grain'].shape[0] == nG and out['edge'].shape == (b['mask']['edge'].shape[0],)
    loss = torch.mean(b['mask']['joint'] * (b.y_dict['joint'] - out['joint']) ** 2) + torch.mean(b['mask']['edge'] * (b.y_dict['edge'] - out['edge']) ** 2)
    assert torch.isfinite(loss)
    x = {k: v.clone() for k, v in b.x_dict.items()}
    model.update(x, out, {})                                        # rollout step: history into the last two columns
    assert torch.equal(x['joint'][:, 3:7], b.x_dict['joint'][:, 3:7]) and torch.equal(x['joint'][:, -2:], out['joint'])
    print('   ', summary(samples, graph3d).replace('\n', '\n    '))


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('ok', name)

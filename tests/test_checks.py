"""Tests for extract.checks: the checks pass on synthetic grids and on a small ExaCA grid, catch deliberate
corruptions of a 2D graph, a 3D graph and a sample, and the graph follows shifts, flips and rotations.
tests/data/exaca_48x48x60.npz: the grain ids of a directional ExaCA run (external/ExaCA) and, as `input`, the input
file that reproduces it.
Run with pytest or `python tests/test_checks.py`."""
import sys, os, copy, functools, collections, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(__file__))
from test_graph3d import voronoi_image, seeds, shrinking_grid, moving_seeds_grid, few_grains_grid
from test_graph2d import voronoi_image as walled_image
from extract.voxel_grid import VoxelGrid
from extract.graph2d import build_graph2d
from extract.graph3d import build_graph3d
from extract.graph3d import REPORT_KEYS
from extract.grain_removal import remove_unsupported_grains
from extract.periodic_grid import wrap_delta
from extract.samples import build_samples, EDGE_TYPES, Z_RANGE_UM
from extract.voxel_cleanup import remove_islands, split_bad_corners
from extract.checks import check_graph2d, check_graph3d, check_samples, MAX_SHIFT

PUSH, PULL, CONNECT = EDGE_TYPES
K0 = 30                                                   # the layer of the ExaCA grid that is corrupted


def extract(ids, voxel_size=1.0, dz=1.0, span=3):
    """(exaca_graph, graph3d, ids after grain removal, samples) of a voxel grid."""
    grid = VoxelGrid(ids=np.ascontiguousarray(ids), voxel_size=voxel_size, dz=dz)
    exaca_graph = build_graph3d(grid)
    graph3d, kept, *_ = remove_unsupported_grains(grid, exaca_graph=exaca_graph)
    samples = build_samples(graph3d, 2.0, 1.0, span=span)
    return exaca_graph, graph3d, kept.ids, samples


@functools.lru_cache(None)
def exaca():
    """(ids, exaca_graph, graph3d, ids after grain removal, samples) of the ExaCA grid."""
    with np.load(os.path.join(os.path.dirname(__file__), 'data', 'exaca_48x48x60.npz')) as data:
        ids, voxel_size, dz = data['ids'].astype(np.int32), float(data['cell']), float(data['dz'])
    return (ids, *extract(ids, voxel_size, dz))


def stripes(n=40):
    """Three grains without junctions."""
    return np.tile(np.repeat([2, 3, 4], [14, 13, 13]), (n, 1))


def has(violations, kind):
    return any(line.startswith(kind + ': ') for line in violations)


def all_valid(ids, exaca_graph, graph3d, kept_ids, samples):
    assert check_graph3d(exaca_graph, supported=False) == []
    assert check_graph3d(graph3d) == []
    assert samples and check_samples(samples, graph3d) == []
    assert check_samples(build_samples(exaca_graph, 2.0, 1.0, span=2), exaca_graph) == []
    for grid in (ids, kept_ids):
        for S in grid:
            assert check_graph2d(build_graph2d(S)) == []


def test_synthetic_stacks_are_valid():
    S = voronoi_image(seeds())
    for ids in (np.stack([S] * 5), shrinking_grid()[0], moving_seeds_grid(0.5), moving_seeds_grid(1.5)):
        all_valid(ids, *extract(ids))


def test_few_grains_are_valid():
    for seed in (8, 11):                                  # edges longer than half the box; with switches
        ids = few_grains_grid(seed)
        exaca_graph, graph3d, kept_ids, samples = extract(ids, span=2)
        assert graph3d.valid.all() and (np.abs(graph3d.edge_vector).max(1) > ids.shape[1] / 2).any()
        all_valid(ids, exaca_graph, graph3d, kept_ids, samples)
    assert len(graph3d.events_of('switch')) and any((s.target_dicts['edge_event'] == 1).any() for s in samples)


def test_exaca_stack_is_valid():
    ids, exaca_graph, graph3d, kept_ids, samples = exaca()
    all_valid(ids, exaca_graph, graph3d, kept_ids, samples)
    assert check_samples(samples, graph3d, z_range_um=Z_RANGE_UM) == []
    assert {'eliminate', 'switch', 'two_sided', 'enclosed', 'appear'} <= set(exaca_graph.events['kind'])
    assert set(graph3d.events['kind']) == {'eliminate', 'switch'} and exaca_graph.valid.all() and graph3d.valid.all()
    report = dict(zip(REPORT_KEYS, exaca_graph.report.sum(0)))
    assert report['island_voxels'] and report['corner_voxels'], 'the cleanup is exercised'
    assert has(check_graph3d(exaca_graph), 'unsupported: grain with fewer than three sides')
    assert has(check_graph3d(exaca_graph), 'unsupported: grain present after being absent')


def test_walled_stack_is_valid():
    S = walled_image(periodic=False)                      # ids from 1; 0 is the wall
    for periodic in ((False, False), (False, True), (True, False)):
        assert check_graph2d(build_graph2d(S, periodic=periodic, wall_id=0)) == [], periodic
        graph3d = build_graph3d(VoxelGrid(ids=np.stack([S] * 3), voxel_size=1.0, dz=1.0, periodic=periodic), wall_id=0)
        assert graph3d.valid.all() and check_graph3d(graph3d, supported=False) == [], periodic


def test_grains_without_junctions_are_valid():
    S = stripes()
    S[30:33, 3:6] = 5                                     # a grain inside one of them
    graph = build_graph2d(S)
    assert graph.valid and not graph.junctions and check_graph2d(graph) == []
    graph3d = build_graph3d(VoxelGrid(ids=np.stack([S] * 3), voxel_size=1.0, dz=1.0))
    assert check_graph3d(graph3d, supported=False) == []
    assert check_samples(build_samples(graph3d, 2.0, 1.0, span=1), graph3d) == []
    graph.grains[5].centroid = graph.grains[5].centroid + 1
    assert has(check_graph2d(graph), 'grain centroid differs from its voxels')


def test_wrapping_grain_is_reported_and_its_layers_are_invalid():
    S = stripes()
    S[10:20] = 1                                          # a band that wraps the box in x: its boundary is two loops
    graph = build_graph2d(S)
    found = check_graph2d(graph)
    assert not graph.valid and len(found) == 3
    assert has(found, 'grain boundary not one closed cycle') and has(found, 'Euler count') and has(found, 'marked invalid')
    graph3d = build_graph3d(VoxelGrid(ids=np.stack([S] * 3), voxel_size=1.0, dz=1.0))
    assert not graph3d.valid.any() and check_graph3d(graph3d) == []
    graph3d.valid[:] = True
    found = check_graph3d(graph3d)
    assert has(found, 'grain boundary not one closed cycle') and has(found, 'Euler count')


# ------------------------------------------------------------------------------------------------ corruptions

def put(array, index, value):
    array[index] = value


def caught(check, fresh, cases):
    """Every (kinds, mutation) applied to a fresh object makes the check report those kinds."""
    for kinds, mutate in cases:
        thing = fresh()
        mutate(thing)
        found = check(thing)
        for kind in [kinds] if isinstance(kinds, str) else kinds:
            assert has(found, kind), (kind, found)


def junction(t, k=K0):
    return int(np.flatnonzero(t.present()[k])[0])


def lasting(t, k=K0):
    """A junction with one triple from layer k - 1 to k + 1."""
    same = (t.triple[k - 1] == t.triple[k]).all(1) & (t.triple[k] == t.triple[k + 1]).all(1)
    return int(np.flatnonzero(same & t.present()[k])[0])


def no_junction(t):
    """(layer, junction) of a junction absent from the layer."""
    return tuple(int(i) for i in np.argwhere(~t.present())[0])


def interrupt(t, j, k=K0):
    """Takes junction j out of layer k only."""
    t.triple[k, j], t.pos[k, j], t.pos_corner[k, j] = -1, np.nan, np.nan


def absent(t, k=K0):
    return int(np.flatnonzero(t.area[k] == 0)[0])


def present(t, k=K0):
    return int(np.flatnonzero(t.area[k] > 0)[0])


def two_sided_edge(t):
    """An edge row whose two junctions hold the same three grains, and another pair of them."""
    layer = np.repeat(np.arange(t.n_layers), np.diff(t.edge_offsets))
    same = (t.triple[layer, t.edge_junctions[:, 0]] == t.triple[layer, t.edge_junctions[:, 1]]).all(1)
    e = int(np.flatnonzero(same)[0])
    a, b, c = t.triple[layer[e], t.edge_junctions[e, 0]].tolist()
    return e, next(pair for pair in ((a, b), (a, c), (b, c)) if pair != tuple(t.edge_pair[e].tolist()))


def drop_edge(t, e):
    k = int(np.searchsorted(t.edge_offsets, e, side='right')) - 1
    for name in ('edge_junctions', 'edge_pair', 'edge_len_path', 'edge_vector'):
        setattr(t, name, np.delete(getattr(t, name), e, axis=0))
    t.edge_offsets[k + 1:] -= 1


def unlike(t, j, k=K0):
    """A junction of layer k that shares at most one grain with junction j."""
    shared = (t.triple[k][:, :, None] == t.triple[k, j][None, None, :]).sum((1, 2))
    return int(np.flatnonzero((t.present()[k]) & (shared < 2))[0])


def fake_event(t, kind, k, grain):
    row = np.array([(kind, k, grain, (-1, -1), (-1, -1), (-1, -1), 3)], dtype=t.events.dtype)
    t.events = np.append(t.events, row)


def test_graph3d_corruptions_are_caught():
    exaca_graph = copy.deepcopy(exaca()[1])
    assert check_graph3d(exaca_graph, supported=False) == []
    W = exaca_graph.shape[1]
    e0, j0, j1, g0 = int(exaca_graph.edge_offsets[K0]), junction(exaca_graph), lasting(exaca_graph), present(exaca_graph)
    first_switch = int(np.flatnonzero(exaca_graph.events['kind'] == 'switch')[0])
    cases = [
        ('array shapes', lambda t: setattr(t, 'area', t.area[:, :-1])),
        ('absent junction with grains or a position', lambda t: put(t.pos, no_junction(t), 1.0)),
        ('junction without three distinct sorted grains', lambda t: put(t.triple, (K0, j0, 1), t.triple[K0, j0, 0])),
        ('junction of an id that is no grain', lambda t: put(t.triple, (K0, j0, 2), 10 ** 6)),
        ('junction of a grain without voxels',
         lambda t: put(t.triple, (K0, j0), sorted([*t.triple[K0, j0, :2].tolist(), int(t.gids[absent(t)])]))),
        ('junction position outside the layer', lambda t: put(t.pos, (K0, j0, 0), -3.0)),
        ('junction position far from its corner', lambda t: put(t.pos, (K0, j0), (t.pos_corner[K0, j0] + 3) % W)),
        ('junction not in one run of consecutive layers', lambda t: interrupt(t, j1)),
        ('junction changes more than one grain in a layer', lambda t: put(t.triple, (K0, j1), t.triple[K0, unlike(t, j1)])),
        ('edge junction out of range', lambda t: put(t.edge_junctions, (e0, 0), t.n_junctions)),
        ('edge at an absent junction', lambda t: put(t.edge_junctions, (int(t.edge_offsets[no_junction(t)[0]]), 0), no_junction(t)[1])),
        ('edge from a junction to itself', lambda t: put(t.edge_junctions, (e0, 1), t.edge_junctions[e0, 0])),
        ('edge pair not two sorted grains', lambda t: put(t.edge_pair, e0, t.edge_pair[e0, ::-1].copy())),
        ('edge length not a whole number of voxel sides', lambda t: put(t.edge_len_path, e0, 2.5)),
        ('edge vector differs from its junctions', lambda t: put(t.edge_vector, (e0, 0), t.edge_vector[e0, 0] + 0.5)),
        ('grain boundary does not close in the plane', lambda t: put(t.edge_vector, (e0, 0), t.edge_vector[e0, 0] + W)),
        ('edge between grains that do not meet at its junctions', lambda t: put(t.edge_pair, e0, (10 ** 6, 10 ** 6 + 1))),
        (('junction degree not 3', 'Euler count', 'report edges differs from the arrays'), lambda t: drop_edge(t, e0)),
        ('junction without one edge per pair of its grains', lambda t: put(t.edge_pair, two_sided_edge(t)[0], two_sided_edge(t)[1])),
        ('layer marked invalid with a sound network', lambda t: put(t.valid, K0, False)),
        ('grain areas do not fill the layer', lambda t: put(t.area, (K0, g0), t.area[K0, g0] + 1)),
        ('absent grain with sides or a centroid', lambda t: put(t.n_sides, (K0, absent(t)), 3)),
        ('grain centroid outside the layer', lambda t: put(t.centroid, (K0, g0), np.nan)),
        ('side count differs from the neighbours across the edges', lambda t: put(t.n_sides, (K0, g0), t.n_sides[K0, g0] - 1)),
        ('grain centroid differs from its junctions', lambda t: put(t.centroid, (K0, g0), (t.centroid[K0, g0] + 3) % W)),
        ('report junctions differs from the arrays', lambda t: put(t.report, (K0, 0), t.report[K0, 0] + 1)),
        ('report duplicate_triples differs from the arrays', lambda t: put(t.report, (K0, -1), t.report[K0, -1] + 1)),
        ('eliminate event missing', lambda t: setattr(t, 'events', t.events[t.events['kind'] != 'eliminate'])),
        (('switch event missing', 'switch event unfounded'), lambda t: put(t.events['pair_new'], first_switch, (0, 0))),
        ('appear event unfounded', lambda t: fake_event(t, 'appear', 5, int(t.gids[0]))),
    ]
    caught(lambda t: check_graph3d(t, supported=False), lambda: copy.deepcopy(exaca_graph), cases)


def test_sample_corruptions_are_caught():
    _, _, graph3d, _, samples = exaca()
    G, J = len(graph3d.gids), graph3d.n_junctions
    base = samples[4]                                      # with a history layer
    k = base.physical_params['height']
    j = junction(graph3d, k)
    assert k >= base.span and check_samples([samples[0], base], graph3d) == []
    cases = [
        ('sample without a layer of the grid', lambda s: put(s.physical_params, 'height', -1)),
        ('sample span or target scaling', lambda s: setattr(s, 'span', 0)),
        ('sample feature names', lambda s: put(s.features['joint'], 0, 'u')),
        ('sample array shapes', lambda s: put(s.feature_dicts, 'joint', s.feature_dicts['joint'][:-1])),
        ('sample edge index outside the nodes', lambda s: put(s.edge_index_dicts[CONNECT], (0, 0), J)),
        ('sample layout incomplete', lambda s: s.mask.pop('edge')),
        ('sample layers outside the grid', lambda s: setattr(s, 'span', 10 ** 3)),
        ('value not finite', lambda s: put(s.target_dicts['joint'], (0, 0), np.nan)),
        ('height or run parameter differs between rows', lambda s: put(s.feature_dicts['joint'], (0, 3), 7.0)),
        ('z or span feature differs from the layer and the span',
         lambda s: [put(s.feature_dicts[n], (slice(None), 2), 0.5) for n in ('grain', 'joint')]),
        ('run parameter differs between samples', lambda s: put(s.feature_dicts['joint'], (slice(None), 3), 7.0)),
        ('grain features differ from the 3D graph', lambda s: put(s.feature_dicts['grain'], (0, 3), 0.5)),
        ('grain target differs from the 3D graph', lambda s: put(s.target_dicts['grain'], (0, 0), 0.5)),
        ('grain event differs from the 3D graph',
         lambda s: put(s.target_dicts['grain_event'], 0, 1 - s.target_dicts['grain_event'][0])),
        ('grain mask differs from the 3D graph', lambda s: put(s.mask['grain'], (0, 0), 1 - s.mask['grain'][0, 0])),
        ('junction position differs from the 3D graph', lambda s: put(s.feature_dicts['joint'], (j, 0), 0.5)),
        ('junction history differs from the 3D graph', lambda s: put(s.feature_dicts['joint'], (j, -1), 0.5)),
        ('junction target differs from the 3D graph', lambda s: put(s.target_dicts['joint'], (j, 0), 0.5)),
        ('junction mask differs from the 3D graph', lambda s: put(s.mask['joint'], (j, 0), 1 - s.mask['joint'][j, 0])),
        (('edges differ from the 3D graph', 'edge list differs from the edges'),
         lambda s: put(s.edge_index_dicts[CONNECT], (slice(None), [0, 1]), s.edge_index_dicts[CONNECT][:, [1, 0]])),
        ('edge length differs from the 3D graph', lambda s: put(s.edge_weight_dicts[CONNECT], (0, 0), 0.9)),
        ('edge event differs from the 3D graph',
         lambda s: put(s.target_dicts['edge_event'], 0, 1 if s.target_dicts['edge_event'][0] == 0 else 0)),
        ('edge target differs from the 3D graph', lambda s: put(s.target_dicts['edge'], 0, 0.9)),
        (('edge mask differs from the 3D graph', 'edge mask differs from the edge event'),
         lambda s: put(s.mask['edge'], 0, 1 - s.mask['edge'][0])),
        ('edge list differs from the edges', lambda s: put(s.edges, 0, [0, 0])),
        ('push edges are not the three grains of every junction',
         lambda s: put(s.edge_index_dicts[PUSH], (0, 0), (s.edge_index_dicts[PUSH][0, 0] + 1) % G)),
        ('push weight differs from the 3D graph', lambda s: put(s.edge_weight_dicts[PUSH], (0, 0), 0.9)),
        ('pull edges are not the push edges reversed',
         lambda s: put(s.edge_index_dicts[PULL], (slice(None), 0), s.edge_index_dicts[PULL][:, 1])),
        ('vertex2joint differs from the 3D graph', lambda s: s.vertex2joint.popitem()),
        ('gids differ from the 3D graph', lambda s: setattr(s, 'gids', s.gids[::-1])),
    ]
    caught(lambda s: check_samples([samples[0], s], graph3d), lambda: copy.deepcopy(base), cases)
    stale = copy.deepcopy(graph3d)
    stale.valid[k] = False
    assert has(check_samples([base], stale), 'sample at an invalid layer')


def run_through(graph):
    """Make one edge run on along a second one, through the junction corner where they meet."""
    for a in graph.edges.values():
        for b in graph.edges.values():
            if a.eid != b.eid and a.j2 == b.j1 and not ((a.path[-1] - b.path[0]) % graph.shape[0]).any():
                a.path, a.j2 = np.vstack([a.path, b.path[1:] - b.path[0] + a.path[-1]]), b.j2
                return


def far_voxel(graph, gid):
    """A voxel of another grain that does not touch grain gid."""
    S = graph.cleaned
    near = sum(np.roll(S == gid, shift, axis) for shift in (1, -1) for axis in (0, 1)) + (S == gid)
    return tuple(np.argwhere(near == 0)[0])


def checkerboard(graph, corner):
    """Two grains meeting across both diagonals of a corner."""
    i, j = corner
    a, b = np.unique(graph.cleaned[i:i + 2, j:j + 2])[:2]
    graph.cleaned[i:i + 2, j:j + 2] = [[a, b], [b, a]]


def test_slice_corruptions_are_caught():
    ids, exaca_graph = exaca()[:2]
    k = int(np.flatnonzero(exaca_graph.report[:, REPORT_KEYS.index('two_sided')] > 0)[0])
    graph = build_graph2d(ids[k])
    assert graph.valid and check_graph2d(graph) == []
    jid = next(j.jid for j in graph.junctions.values() if 3 < j.corner[0] < 40 and 3 < j.corner[1] < 40)
    eid = next(e.eid for e in graph.edges.values() if len(e.path) >= 4 and e.j1 != jid != e.j2)
    lens = next(g for g in graph.grains.values() if g.two_sided and len(g.junctions) == 2)
    gid = next(g.gid for g in graph.grains.values() if len(g.junctions) >= 4)
    J, E, Gr = (lambda g: g.junctions[jid]), (lambda g: g.edges[eid]), (lambda g: g.grains[gid])
    other = lambda g: next(j for j in g.junctions.values() if not set(j.triple) & set(J(g).triple))
    longer = lambda g, dx: (E(g).vector[0] + dx, E(g).vector[1])
    cases = [
        ('corner of four boundaries', lambda g: checkerboard(g, J(g).corner)),
        ('junction without three distinct sorted grains', lambda g: setattr(J(g), 'triple', J(g).triple[:1] * 2 + J(g).triple[2:])),
        ('corner in two junctions', lambda g: setattr(J(g), 'corner', other(g).corner)),
        ('junction corner where its grains do not meet',
         lambda g: setattr(J(g), 'corner', (J(g).corner[0] + 2, J(g).corner[1] + 2))),
        ('junction not at its corner', lambda g: setattr(J(g), 'pos_corner', J(g).pos_corner + 0.5)),
        ('junction position outside the layer', lambda g: setattr(J(g), 'pos', np.full(2, np.nan))),
        ('junction position far from its corner', lambda g: setattr(J(g), 'pos', J(g).pos_corner + 3)),
        (('junction degree not 3', 'edge missing at its junction'), lambda g: J(g).edges.pop()),
        ('junction without one edge per pair of its grains',
         lambda g: setattr(g.edges[lens.edges[0]], 'pair', tuple(sorted(lens.neighbours)))),
        (('junction corner of the image in no junction', 'edge at a missing junction'), lambda g: g.junctions.pop(jid)),
        ('edge from a junction to itself', lambda g: setattr(E(g), 'j2', E(g).j1)),
        ('edge pair not two sorted grains', lambda g: setattr(E(g), 'pair', E(g).pair[::-1])),
        (('edge between grains that do not meet at its junctions', 'edge path not between its two grains'),
         lambda g: setattr(E(g), 'pair', (10 ** 6, 10 ** 6 + 1))),
        ('edge length differs from its path', lambda g: setattr(E(g), 'length_path', E(g).length_path + 1)),
        ('edge chord differs from its junctions', lambda g: setattr(E(g), 'length', E(g).length + 0.5)),
        ('edge vector differs from its junctions', lambda g: setattr(E(g), 'vector', longer(g, 0.5))),
        ('grain boundary does not close in the plane', lambda g: setattr(E(g), 'vector', longer(g, g.shape[1]))),
        ('edge path not along voxel sides',
         lambda g: setattr(E(g), 'path', E(g).path + np.linspace(0, 0.5, len(E(g).path))[:, None])),
        ('edge path not from junction to junction', lambda g: setattr(E(g), 'path', E(g).path[:-1])),
        ('edge path through a junction', run_through),
        (('boundary voxel side on no edge', 'edges and junctions not trivalent', 'report edges differs from the graph'),
         lambda g: g.edges.pop(eid)),
        ('voxel side on two edges', lambda g: g.edges.update({10 ** 6: copy.copy(E(g))})),
        ('id of the image without a grain', lambda g: g.grains.pop(gid)),
        ('grain without voxels', lambda g: g.grains.update({10 ** 6: copy.copy(Gr(g))})),
        ('grain area differs from its voxels', lambda g: setattr(Gr(g), 'area', Gr(g).area + 1)),
        ('grain in several pieces', lambda g: put(g.cleaned, far_voxel(g, gid), gid)),
        ('grain neighbours differ from the image', lambda g: Gr(g).neighbours.pop()),
        ('two-sided flag differs from the neighbours', lambda g: setattr(Gr(g), 'two_sided', not Gr(g).two_sided)),
        ('grain boundary not one closed cycle',
         lambda g: setattr(Gr(g), 'junctions', Gr(g).junctions[1:] + Gr(g).junctions[:1])),
        ('grain centroid differs from its junctions', lambda g: setattr(Gr(g), 'centroid', Gr(g).centroid + 1)),
        ('report junctions differs from the graph', lambda g: g.report.update(junctions=g.report['junctions'] + 1)),
        ('report two_sided differs from the graph', lambda g: g.report.update(two_sided=0)),
        ('marked invalid', lambda g: setattr(g, 'valid', False)),
    ]
    caught(check_graph2d, lambda: copy.deepcopy(graph), cases)


# ---------------------------------------------------------------------------------------------------- symmetry

def transforms(H, W):
    """name -> (transform of a grid, where it takes a point (x, y))."""
    return {'shift': (lambda a: np.roll(a, (5, 17), (1, 2)), lambda p: (p + [17, 5]) % [W, H]),
            'flip x': (lambda a: a[:, :, ::-1], lambda p: (p * [-1, 1] + [W - 1, 0]) % [W, H]),
            'flip y': (lambda a: a[:, ::-1], lambda p: (p * [1, -1] + [0, H - 1]) % [W, H]),
            'transpose': (lambda a: a.transpose(0, 2, 1), lambda p: p[:, ::-1]),
            'rot90': (lambda a: a.transpose(0, 2, 1)[:, ::-1], lambda p: (p[:, ::-1] * [1, -1] + [0, W - 1]) % [H, W])}


def differences(A, B, move):
    """What differs between 3D graph B and 3D graph A with its points moved: counts by kind (layers for
    triples and edges, junctions for moved and matched), and the largest distance between matched junctions."""
    H, W = B.shape
    d = collections.Counter(valid=int((A.valid != B.valid).sum()), area=int((A.area != B.area).sum()),
                            sides=int((A.n_sides != B.n_sides).sum()))
    worst, matched = 0.0, {}
    for k in range(A.n_layers):
        ja, jb = (np.flatnonzero(t.present()[k]) for t in (A, B))
        ta, tb = (list(map(tuple, t.triple[k, j].tolist())) for t, j in ((A, ja), (B, jb)))
        d['triples'] += sorted(ta) != sorted(tb)
        edges = lambda t: sorted(zip(map(tuple, t.edge_pair[t.edges_of(k)].tolist()), t.edge_len_path[t.edges_of(k)].tolist()))
        d['edges'] += edges(A) != edges(B)
        by_triple = collections.defaultdict(list)
        for j, triple in zip(jb, tb):
            by_triple[triple].append(j)
        for j, triple, p in zip(ja, ta, move(A.pos[k, ja])):
            same = by_triple[triple]
            if same:
                off = np.hypot(*(wrap_delta(B.pos[k, same, i] - p[i], n, True) for i, n in ((0, W), (1, H))))
                i = same[int(off.argmin())]
                worst = max(worst, float(off.min()))
                d['moved'] += off.min() > 1e-9
                d['matched'] += matched.setdefault(int(j), int(i)) != i
    events = lambda t: sorted((str(e['kind']), int(e['k']), int(e['grain']), *e['pair_old'].tolist(), int(e['n']))
                              for e in t.events)
    d['events'] = int(events(A) != events(B))
    return +d, worst


def test_graph_follows_shift_flip_and_rotation():
    ids = moving_seeds_grid(0.5)
    exaca_graph, graph3d = extract(ids)[:2]
    for T, move in transforms(*ids.shape[1:]).values():
        exaca_graph_t, graph3d_t = extract(T(ids))[:2]
        for a, b in ((exaca_graph, exaca_graph_t), (graph3d, graph3d_t)):
            assert differences(a, b, move)[0] == {}


def test_exaca_graph_follows_the_stack_once_cleaned():
    """The cleanup breaks its ties in raster order, so only a cleaned grid is followed; then the network and the
    events are the same, and so are the positions except where a line fit has no direction."""
    periodic = (True, True)
    lower = exaca()[0][:30]
    ids = np.stack([split_bad_corners(remove_islands(S, periodic)[0], periodic)[0] for S in lower])
    exaca_graph, graph3d, kept_ids = extract(ids)[:3]
    for name in ('shift', 'flip y', 'rot90'):
        T, move = transforms(*ids.shape[1:])[name]
        exaca_graph_t, graph3d_t, kept_ids_t = extract(T(ids))[:3]
        assert (T(kept_ids) == kept_ids_t).all()
        for a, b in ((exaca_graph, exaca_graph_t), (graph3d, graph3d_t)):
            d, worst = differences(a, b, move)
            moved = d.pop('moved', 0)
            d.pop('matched', 0)                            # which junction of a switch continues: distance ties
            assert d == {}, (name, d)
            if name != 'rot90':
                assert moved == 0, (name, moved)
            else:
                assert moved < 0.01 * a.present().sum() and worst <= 2 * MAX_SHIFT, (name, moved, worst)


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('ok', name)

"""Tests for extract.grain_removal: painting dead grains out, the schedule of the dead grains, their removal, and the
layers it rebuilds. Run with pytest or `python tests/test_grain_removal.py`."""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(__file__))
from test_graph3d import voronoi_image, seeds, shrinking_grid, moving_seeds_grid, same_graph3d, count_builds
from extract.voxel_grid import VoxelGrid
from extract.graph2d import build_graph2d
from extract.graph3d import build_graphs2d, build_graph3d
from extract.grain_removal import dead_schedule, paint_dead, remove_unsupported_grains, schedule_kinds
from extract.checks import check_graph3d
from extract.samples import build_samples

PER = (True, True)


def painted_voxel_by_voxel(S, dead, periodic, wall_id=None):
    """paint_dead one voxel at a time: each shell of dead voxels takes the commonest id among its live neighbours,
    the lowest on a tie."""
    S = S.copy(); H, W = S.shape
    while np.isin(S, dead).any():
        new = S.copy()
        for y, x in zip(*np.nonzero(np.isin(S, dead))):
            near = [(y + dy, x + dx) for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1))]
            near = [(v % H if periodic[1] else v, u % W if periodic[0] else u) for v, u in near]
            live = [int(S[v, u]) for v, u in near if 0 <= v < H and 0 <= u < W and S[v, u] not in dead and S[v, u] != wall_id]
            if live:
                new[y, x] = max(set(live), key=lambda g: (live.count(g), -g))
        S = new
    return S


def test_paint_takes_the_commonest_live_neighbour_lowest_id_on_a_tie():
    S = np.array([[1, 1, 2, 2],
                  [1, 9, 9, 2],
                  [3, 9, 9, 2],
                  [3, 3, 4, 4]])
    want = np.array([[1, 1, 2, 2],
                     [1, 1, 2, 2],
                     [3, 3, 2, 2],
                     [3, 3, 4, 4]])
    assert (paint_dead(S, [9], (False, False)) == want).all()
    assert (S == 9).sum() == 4, 'the image given is left alone'
    rng = np.random.default_rng(3)
    for case in range(40):
        periodic = (bool(case & 1), bool(case & 2))
        S = rng.integers(0, 12, (rng.integers(6, 20), rng.integers(6, 20)))
        S = np.kron(S, np.ones((2, 2), int)) if case % 3 else S                # blocks two voxels wide: several shells
        dead = rng.choice(12, rng.integers(1, 5), replace=False).tolist()
        wall = 11 if case & 4 else None
        assert (paint_dead(S, dead, periodic, wall) == painted_voxel_by_voxel(S, dead, periodic, wall)).all(), case


def test_paint_dead_hands_voxels_to_neighbours_only():
    S = voronoi_image(seeds()); G0 = build_graph2d(S)
    g = max(G0.grains.values(), key=lambda x: x.area).gid
    P = paint_dead(S, [g], PER)
    assert not (P == g).any() and (P[S != g] == S[S != g]).all()
    assert set(P[S == g].tolist()) <= G0.grains[g].neighbours
    # an enclosed disk goes back to its host entirely
    yy, xx = np.mgrid[0:S.shape[0], 0:S.shape[1]]; cx, cy = G0.grains[g].centroid
    S2 = S.copy(); S2[(np.hypot(xx - cx, yy - cy) <= 3) & (S2 == g)] = 999
    assert (paint_dead(S2, [999], PER) == S).all()
    assert (paint_dead(S, [], PER) == S).all()


def test_schedule_is_lens_onset_or_first_gap():
    ids, g = shrinking_grid(layers=8)
    exaca_graph = build_graph3d(VoxelGrid(ids=ids, voxel_size=1.0, dz=1.0))
    r = exaca_graph.gids.tolist().index(g)
    k_low = next(k for k in range(exaca_graph.n_layers) if exaca_graph.area[k, r] > 0 and exaca_graph.n_sides[k, r] <= 2)
    sched = dead_schedule(exaca_graph)
    assert sched[g] == k_low and all(sched[x] == exaca_graph.n_layers for x in exaca_graph.gids.tolist() if x != g)
    assert schedule_kinds(exaca_graph, sched) == dict(few_sides=1, gap=0, came_in=0, no_voxels=0, never=len(exaca_graph.gids) - 1)
    # a grain missing from one middle layer only is dead from that layer on
    other = max((x for x in exaca_graph.gids.tolist() if x != g), key=lambda x: exaca_graph.area[0, exaca_graph.gids.tolist().index(x)])
    ids2 = ids.copy(); ids2[3] = paint_dead(ids2[3], [other], PER)
    sched2 = dead_schedule(build_graph3d(VoxelGrid(ids=ids2, voxel_size=1.0, dz=1.0)))
    assert sched2[other] == 3


def test_removal_shows_the_elimination_at_the_onset():
    ids, g = shrinking_grid(layers=8); grid = VoxelGrid(ids=ids, voxel_size=1.0, dz=1.0)
    exaca_graph = build_graph3d(grid)
    graph3d, kept, sched, painted, _ = remove_unsupported_grains(grid, exaca_graph=exaca_graph)
    k0 = sched[g]
    assert graph3d.valid.all()
    assert len(graph3d.events_of('two_sided')) == 0 and len(graph3d.events_of('enclosed')) == 0
    elim = graph3d.events_of('eliminate')
    assert len(elim) == 1 and elim[0]['grain'] == g and elim[0]['k'] == k0 and elim[0]['n'] >= 3
    has_voxels = (ids == g).reshape(len(ids), -1).any(1)
    assert ((painted > 0) == (has_voxels & (np.arange(len(ids)) >= k0))).all()
    assert painted.tolist() == (kept.ids != ids).reshape(len(ids), -1).sum(1).tolist()
    r = graph3d.gids.tolist().index(g)
    assert (graph3d.area[:, r] > 0).tolist() == [k < k0 for k in range(graph3d.n_layers)]
    for k in range(graph3d.n_layers):                                   # torus with no lens: junctions = 2 * grains
        assert graph3d.present()[k].sum() == 2 * graph3d.alive()[k].sum()
        assert graph3d.area[k].sum() == ids[k].size


def test_removal_ends_where_every_grain_is_dead():
    """A grid that coarsens to bands around the box, or to one grain: those layers stay as they are, invalid, and
    give no samples."""
    start = moving_seeds_grid(speed=0.3, layers=8)
    g = int(start[0, 0, 0])
    bands = np.where(np.arange(start.shape[2]) < start.shape[2] // 3, g, g + 1000) * np.ones_like(start[0])
    for last in (bands, np.full_like(start[0], g)):
        ids = np.concatenate([start, np.stack([last] * 3)])
        graph3d, kept, sched, painted, _ = remove_unsupported_grains(VoxelGrid(ids=ids, voxel_size=1.0, dz=1.0))
        assert graph3d.valid.tolist() == [True] * 8 + [False] * 3
        assert (kept.ids[8:] == ids[8:]).all() and not painted[8:].any()
        assert check_graph3d(graph3d) == []
        samples = build_samples(graph3d, 2.0, 1.0, span=2)
        assert samples and max(s.physical_params['height'] for s in samples) == 5
    assert paint_dead(bands, np.unique(bands), PER) is None


def test_removal_drops_a_grain_that_comes_in():
    """A grain without voxels in the first layers is dead from the layer it comes in: GrainGNN brings no grain in."""
    pts = seeds()
    S = voronoi_image(pts[:-1])
    new = len(pts)
    ids = np.stack([S] * 3 + [voronoi_image(pts)] * 3)
    assert not (ids[:3] == new).any() and (ids[3:] == new).any()
    exaca_graph = build_graph3d(VoxelGrid(ids=ids, voxel_size=1.0, dz=1.0))
    graph3d, kept, sched, painted, _ = remove_unsupported_grains(VoxelGrid(ids=ids, voxel_size=1.0, dz=1.0), exaca_graph=exaca_graph)
    before, after = exaca_graph.present()[2], exaca_graph.present()[3]
    assert exaca_graph.n_junctions == before.sum() + (after & ~before).sum(), 'a junction that starts gets its own row'
    assert sched[new] == 3 and not (kept.ids == new).any()
    assert schedule_kinds(exaca_graph, sched)['came_in'] == 1 and schedule_kinds(exaca_graph, sched)['few_sides'] == 0
    assert graph3d.valid.all() and check_graph3d(graph3d) == []
    assert painted.tolist() == [0] * 3 + [int((ids[3] == new).sum())] * 3


def brick_grid():
    """Four bricks (ids 1-4) on a 40 x 40 torus. Layers 1-2 carry a lens (5) on one boundary; layers 3-5 a
    three-sided grain (6) on another boundary with a lens (7) between it and brick 1."""
    S = np.empty((40, 40), int)
    S[:20, :20], S[:20, 20:] = 1, 2
    S[20:] = np.roll(np.where(np.arange(40) < 20, 3, 4), 10)[None]
    lens = S.copy(); lens[18:22, 23:27] = 5
    both = S.copy(); both[17:23, 12:18] = 6; both[15:19, 14:16] = 7
    return np.stack([S, lens, lens, both, both, both])


def test_removal_rebuilds_only_the_layers_the_painting_changed():
    grid = VoxelGrid(ids=brick_grid(), voxel_size=1.0, dz=1.0)
    graphs2d = build_graphs2d(grid); exaca_graph = build_graph3d(grid, graphs2d=graphs2d)
    with count_builds() as alone:
        graph3d, kept, schedule, painted, _ = remove_unsupported_grains(grid, exaca_graph=exaca_graph)
    with count_builds() as reusing:
        again, kept2, schedule2, painted2, graphs2 = remove_unsupported_grains(grid, exaca_graph=exaca_graph, graphs2d=graphs2d)
    with count_builds() as whole:
        whole_run = remove_unsupported_grains(grid)[0]
    assert schedule == {1: 6, 2: 6, 3: 6, 4: 6, 5: 1, 6: 3, 7: 3}, 'grain 6 is a lens once 7 is painted: a second round'
    assert painted.tolist() == [0, 16, 16, 40, 40, 40]
    assert alone.n == 6 + 3, 'first round every layer, second round those of grain 6'
    assert reusing.n == 5 + 3, 'first round the painted layers only'
    assert whole.n == 6 + 5 + 3
    assert same_graph3d(graph3d, again) and same_graph3d(graph3d, whole_run)
    assert (kept.ids == kept2.ids).all() and schedule == schedule2 and (painted == painted2).all()
    assert same_graph3d(graph3d, build_graph3d(kept)) and len(graph3d.events) == 0
    assert graphs2[0] is graphs2d[0] and same_graph3d(graph3d, build_graph3d(kept, graphs2d=graphs2)), 'the 2D graphs of what is left'

if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('ok', name)

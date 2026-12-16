"""Tests for extract.graingnn_view: painting dead grains out, the schedule of the dead grains, the view, and the
slices it rebuilds. Run with pytest or `python tests/test_graingnn_view.py`."""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(__file__))
from test_stack_tracking import voronoi_image, seeds, shrinking_stack, moving_seeds_stack, same_trajectory, count_builds
from extract.grain_field import Field
from extract.slice_graph import build_slice_graph
from extract.stack_tracking import slice_graphs, track_stack
from extract.graingnn_view import dead_schedule, paint_dead, track_view, schedule_kinds
from extract.checks import check_trajectory
from extract.samples import build_samples

PER = (True, True)


def painted_cell_by_cell(S, dead, periodic, wall_id=None):
    """paint_dead one cell at a time: each shell of dead cells takes the commonest id among its live neighbours,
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
        S = np.kron(S, np.ones((2, 2), int)) if case % 3 else S                # blocks two cells wide: several shells
        dead = rng.choice(12, rng.integers(1, 5), replace=False).tolist()
        wall = 11 if case & 4 else None
        assert (paint_dead(S, dead, periodic, wall) == painted_cell_by_cell(S, dead, periodic, wall)).all(), case


def test_paint_dead_hands_cells_to_neighbours_only():
    S = voronoi_image(seeds()); G0 = build_slice_graph(S)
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
    ids, g = shrinking_stack(layers=8)
    raw = track_stack(Field(ids=ids, cell=1.0, dz=1.0))
    r = raw.gids.tolist().index(g)
    k_low = next(k for k in range(raw.n_layers) if raw.area[k, r] > 0 and raw.n_sides[k, r] <= 2)
    sched = dead_schedule(raw)
    assert sched[g] == k_low and all(sched[x] == raw.n_layers for x in raw.gids.tolist() if x != g)
    assert schedule_kinds(raw, sched) == dict(few_sides=1, gap=0, came_in=0, no_cells=0, never=len(raw.gids) - 1)
    # a grain missing from one middle layer only is dead from that layer on
    other = max((x for x in raw.gids.tolist() if x != g), key=lambda x: raw.area[0, raw.gids.tolist().index(x)])
    ids2 = ids.copy(); ids2[3] = paint_dead(ids2[3], [other], PER)
    sched2 = dead_schedule(track_stack(Field(ids=ids2, cell=1.0, dz=1.0)))
    assert sched2[other] == 3


def test_view_shows_the_elimination_at_the_onset():
    ids, g = shrinking_stack(layers=8); field = Field(ids=ids, cell=1.0, dz=1.0)
    raw = track_stack(field)
    traj, vfield, sched, painted, _ = track_view(field, raw=raw)
    k0 = sched[g]
    assert traj.valid.all()
    assert len(traj.events_of('two_sided')) == 0 and len(traj.events_of('enclosed')) == 0
    elim = traj.events_of('eliminate')
    assert len(elim) == 1 and elim[0]['grain'] == g and elim[0]['k'] == k0 and elim[0]['n'] >= 3
    has_cells = (ids == g).reshape(len(ids), -1).any(1)
    assert ((painted > 0) == (has_cells & (np.arange(len(ids)) >= k0))).all()
    assert painted.tolist() == (vfield.ids != ids).reshape(len(ids), -1).sum(1).tolist()
    r = traj.gids.tolist().index(g)
    assert (traj.area[:, r] > 0).tolist() == [k < k0 for k in range(traj.n_layers)]
    for k in range(traj.n_layers):                                   # torus with no lens: junctions = 2 * grains
        assert traj.occupied()[k].sum() == 2 * traj.alive()[k].sum()
        assert traj.area[k].sum() == ids[k].size


def test_view_ends_where_every_grain_is_dead():
    """A stack that coarsens to bands around the box, or to one grain: those layers stay as they are, invalid, and
    give no samples."""
    start = moving_seeds_stack(speed=0.3, layers=8)
    g = int(start[0, 0, 0])
    bands = np.where(np.arange(start.shape[2]) < start.shape[2] // 3, g, g + 1000) * np.ones_like(start[0])
    for last in (bands, np.full_like(start[0], g)):
        ids = np.concatenate([start, np.stack([last] * 3)])
        traj, vfield, sched, painted, _ = track_view(Field(ids=ids, cell=1.0, dz=1.0))
        assert traj.valid.tolist() == [True] * 8 + [False] * 3
        assert (vfield.ids[8:] == ids[8:]).all() and not painted[8:].any()
        assert check_trajectory(traj) == []
        samples = build_samples(traj, 2.0, 1.0, span=2)
        assert samples and max(s.physical_params['height'] for s in samples) == 5
    assert paint_dead(bands, np.unique(bands), PER) is None


def test_view_drops_a_grain_that_comes_in():
    """A grain without cells in the first layers is dead from the layer it comes in: GrainGNN brings no grain in."""
    pts = seeds()
    S = voronoi_image(pts[:-1])
    new = len(pts)
    ids = np.stack([S] * 3 + [voronoi_image(pts)] * 3)
    assert not (ids[:3] == new).any() and (ids[3:] == new).any()
    raw = track_stack(Field(ids=ids, cell=1.0, dz=1.0))
    traj, vfield, sched, painted, _ = track_view(Field(ids=ids, cell=1.0, dz=1.0), raw=raw)
    assert sched[new] == 3 and not (vfield.ids == new).any()
    assert schedule_kinds(raw, sched)['came_in'] == 1 and schedule_kinds(raw, sched)['few_sides'] == 0
    assert traj.valid.all() and check_trajectory(traj) == []
    assert painted.tolist() == [0] * 3 + [int((ids[3] == new).sum())] * 3


def brick_stack():
    """Four bricks (ids 1-4) on a 40 x 40 torus. Layers 1-2 carry a lens (5) on one boundary; layers 3-5 a
    three-sided grain (6) on another boundary with a lens (7) between it and brick 1."""
    S = np.empty((40, 40), int)
    S[:20, :20], S[:20, 20:] = 1, 2
    S[20:] = np.roll(np.where(np.arange(40) < 20, 3, 4), 10)[None]
    lens = S.copy(); lens[18:22, 23:27] = 5
    both = S.copy(); both[17:23, 12:18] = 6; both[15:19, 14:16] = 7
    return np.stack([S, lens, lens, both, both, both])


def test_view_rebuilds_only_the_slices_the_painting_changed():
    field = Field(ids=brick_stack(), cell=1.0, dz=1.0)
    graphs = slice_graphs(field); raw = track_stack(field, graphs=graphs)
    with count_builds() as alone:
        view, vfield, schedule, painted, _ = track_view(field, raw=raw)
    with count_builds() as reusing:
        view2, vfield2, schedule2, painted2, graphs2 = track_view(field, raw=raw, graphs=graphs)
    with count_builds() as whole:
        view3 = track_view(field)[0]
    assert schedule == {1: 6, 2: 6, 3: 6, 4: 6, 5: 1, 6: 3, 7: 3}, 'grain 6 is a lens once 7 is painted: a second round'
    assert painted.tolist() == [0, 16, 16, 40, 40, 40]
    assert alone.n == 6 + 3, 'first round every slice, second round those of grain 6'
    assert reusing.n == 5 + 3, 'first round the painted slices only'
    assert whole.n == 6 + 5 + 3
    assert same_trajectory(view, view2) and same_trajectory(view, view3)
    assert (vfield.ids == vfield2.ids).all() and schedule == schedule2 and (painted == painted2).all()
    assert same_trajectory(view, track_stack(vfield)) and len(view.events) == 0
    assert graphs2[0] is graphs[0] and same_trajectory(view, track_stack(vfield, graphs=graphs2)), 'the graphs of the view'

if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('ok', name)

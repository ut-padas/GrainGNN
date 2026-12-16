"""Tests for extract.fidelity: the drawing against a point-in-polygon reference, lattice positions drawn exactly,
grains across the seams and wider than half the box, an edge longer than half the box, a walled stack, a lens,
overlapping polygons, a broken cycle, and the counts of a view. Run with pytest or `python tests/test_fidelity.py`."""
import sys, os, numpy as np
from collections import defaultdict
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(__file__))
from test_stack_tracking import voronoi_image, seeds, shrinking_stack, moving_seeds_stack, few_grains_stack
from test_slice_graph import voronoi_image as seeded_voronoi
from extract.grain_field import Field
from extract.periodic_grid import image_near
from extract.slice_graph import build_slice_graph
from extract.stack_tracking import track_stack
from extract.graingnn_view import track_view
from extract.fidelity import draw_layer, stack_fidelity, summary, KEYS


def static(S, **kwargs):
    """The trajectory of two copies of the slice S."""
    return track_stack(Field(ids=np.stack([S, S]), cell=1.0, dz=1.0), **kwargs)


def polygons(traj, k, smooth=True):
    """grain id -> corners (n, 2) of each of its boundary cycles: a walk in python from junction to junction, each
    taken along the edge from the one before."""
    pos = traj.pos_smooth[k] if smooth and traj.pos_smooth is not None else traj.pos[k]
    e = traj.edges_of(k)
    slots = traj.edge_slots[e]
    vector = image_near(pos[slots[:, 1]] - pos[slots[:, 0]], traj.edge_vector[e], traj.shape, traj.periodic)
    at = defaultdict(list)                                           # (grain, junction) -> (junction joined, the way there)
    for (u, v), pair, step in zip(slots.tolist(), traj.edge_pair[e].tolist(), vector):
        for g in pair:
            at[g, u].append((v, step))
            at[g, v].append((u, -step))
    out, done = defaultdict(list), set()
    for g, first in list(at):
        if (g, first) in done or g not in traj.gids:
            continue
        xy, came, u = [pos[first]], None, first
        while True:
            done.add((g, u))
            ways = [way for way in at[g, u] if way is not came]
            v, step = ways[0]
            came = next(back for back in at[g, v] if back[0] == u and (back[1] == -step).all())
            xy.append(xy[-1] + step)
            u = v
            if u == first:
                break
        assert np.allclose(xy[-1], xy[0]), 'the cycle closes in the plane'
        out[g].append(np.array(xy[:-1]))
    return out


def reference(traj, k, smooth=True, eps=1e-5):
    """(grain id per cell, -1 where none or several polygons hold its centre; the cells whose centre is farther
    than eps from every edge), with matplotlib's point-in-polygon test on every image of every polygon."""
    Path = pytest.importorskip('matplotlib.path').Path
    H, W = traj.shape
    yy, xx = np.mgrid[0:H, 0:W]
    centres = np.column_stack([xx.ravel(), yy.ravel()]).astype(float)
    count, who, sure = np.zeros(H * W, int), np.zeros(H * W, int), np.ones(H * W, bool)
    for g, cycles in polygons(traj, k, smooth).items():
        for xy in cycles:
            if len(xy) < 3:
                continue
            for ix in ((-1, 0, 1) if traj.periodic[0] else (0,)):
                for iy in ((-1, 0, 1) if traj.periodic[1] else (0,)):
                    path = Path(xy + np.array([ix * W, iy * H]))
                    wide, narrow = path.contains_points(centres, radius=eps), path.contains_points(centres, radius=-eps)
                    sure &= wide == narrow
                    count += wide
                    who[wide] += g
    return np.where(count == 1, who, -1).reshape(H, W), sure.reshape(H, W)


def test_voronoi_layers_match_point_in_polygon():
    ids = moving_seeds_stack(speed=0.5, layers=6)
    traj = track_stack(Field(ids=ids, cell=1.0, dz=1.0), smooth=5)
    for smooth in (True, False):
        for k in (0, 3, 5):
            drawn = draw_layer(traj, k, smooth)
            want, sure = reference(traj, k, smooth)
            assert drawn.shape == ids[k].shape and drawn.dtype == np.int32
            assert sure.mean() > 0.999 and (drawn[sure] == want[sure]).all()
            assert (drawn >= 0).all(), 'straight Voronoi edges: every cell is covered once'
            assert (drawn != ids[k]).mean() < 0.02


def test_edges_longer_than_half_the_box():
    ids = few_grains_stack()
    traj = track_stack(Field(ids=ids, cell=1.0, dz=1.0), smooth=5)
    for k in range(traj.n_layers):
        assert (np.abs(traj.edge_vector[traj.edges_of(k)]).max(1) > ids.shape[1] / 2).any()
        drawn = draw_layer(traj, k)
        want, sure = reference(traj, k)
        assert (drawn[sure] == want[sure]).all() and (drawn >= 0).all()
        assert (drawn != ids[k]).mean() < 0.02


def test_corner_positions_cover_every_cell_once():
    ids = moving_seeds_stack(speed=0.5, layers=6)
    traj = track_stack(Field(ids=ids, cell=1.0, dz=1.0))
    traj.pos = traj.pos_raw                                          # on the half-cell lattice: corners on rows of centres
    for k in range(traj.n_layers):
        assert (draw_layer(traj, k) >= 0).all()


def brick_rows(starts, width, height):
    """A periodic slice of rows of bricks, each `height` cells high; starts[r] are the first columns of the bricks of
    row r, the last brick running on around the seam. Ids from 1."""
    rows, n = [], 0
    for first in starts:
        brick = np.searchsorted(first, np.arange(width), side='right') - 1
        rows.append(brick % len(first) + n + 1)
        n += len(first)
    return np.repeat(np.array(rows), height, axis=0)


def test_lattice_positions_are_drawn_exactly():
    # bricks 2 and 3 of the second and third row share a boundary of 25 cells in a box of 40; every corner is a T
    S = brick_rows([[5, 15, 25, 35], [0, 30], [5, 35], [0, 10, 20, 30], [3, 13, 23, 33]], width=40, height=8)
    traj = static(S)
    assert traj.valid.all() and S.shape == (40, 40)
    assert traj.edge_len_path[traj.edges_of(0)].max() == 25
    traj.pos = traj.pos_raw + 0.5                                    # corners on cell centres, edges along rows and columns
    assert (draw_layer(traj, 0) == S).all()
    traj.pos = np.nextafter(traj.pos, np.inf)                        # off the lattice by less than its step
    assert (draw_layer(traj, 0) == S).all()
    traj.pos = traj.pos_raw + 0.5
    traj.pos = traj.pos + [1, 0] * traj.pos[..., 1:]                 # sheared: the upright edges pass through centres
    i, j = np.mgrid[0:40, 0:40]
    assert (draw_layer(traj, 0) == S[i, (j - i) % 40]).all()


def two_columns(shape=(120, 40)):
    """Two staggered columns of four grains in a tall periodic box, rolled to put a grain on the box corner: every
    grain is wider than half the box and meets its neighbours of the other column on both its sides."""
    H, W = shape
    pts = np.array([(10, 30 * m) for m in range(4)] + [(30, 30 * m + 15) for m in range(4)], float)
    pts += np.random.default_rng(0).uniform(-2, 2, pts.shape)
    yy, xx = np.mgrid[0:H, 0:W]
    d = [((xx - x + W / 2) % W - W / 2) ** 2 + ((yy - y + H / 2) % H - H / 2) ** 2 for x, y in pts]
    return np.roll(np.argmin(d, axis=0) + 1, (-int(pts[1, 1]), -int(pts[1, 0])), (0, 1))


def test_grains_across_the_seams_and_wider_than_half_the_box():
    S = two_columns()
    traj = static(S)
    H, W = S.shape
    assert traj.valid.all()
    extent = [np.ptp(xy, axis=0) for cycles in polygons(traj, 0).values() for xy in cycles]
    assert len(extent) == 8 and min(e[0] for e in extent) > W / 2
    drawn = draw_layer(traj, 0)
    want, sure = reference(traj, 0)
    assert (drawn[sure] == want[sure]).all() and (drawn >= 0).all()
    corner = S[0, 0]
    assert corner == S[0, -1] == S[-1, 0] == S[-1, -1], 'one grain lies across both seams'
    assert drawn[0, 0] == drawn[0, -1] == drawn[-1, 0] == drawn[-1, -1] == corner
    assert (drawn != S).mean() < 0.03


def test_walled_stack_is_drawn_inside_the_wall():
    S = seeded_voronoi(periodic=False)                               # ids 1..40; 0 is the wall
    traj = track_stack(Field(ids=np.stack([S, S]), cell=1.0, dz=1.0, periodic=(False, False)), wall_id=0)
    drawn = draw_layer(traj, 0)
    want, sure = reference(traj, 0)
    assert drawn.shape == (S.shape[0] + 2, S.shape[1] + 2) and (drawn[sure] == want[sure]).all()
    inside = np.zeros(drawn.shape, bool)
    inside[1:-1, 1:-1] = True
    assert (drawn[~inside] == -1).all() and 0 not in drawn
    core = slice(31, -31)                                            # the straight wall edges cut the corners of the box
    assert (drawn[core, core] >= 0).all() and (drawn[core, core] != S[30:-30, 30:-30]).mean() < 0.02
    f = dict(zip(KEYS, stack_fidelity(np.stack([S, S]), np.stack([S, S]), traj)[0]))
    assert f['lost'] == f['lost_view'] == (drawn[1:-1, 1:-1] != S).sum() and f['painted'] == 0
    assert f['untiled'] == (drawn[1:-1, 1:-1] < 0).sum() and f['grains'] == 40 and f['lost_grains'] == 0


def test_lens_goes_to_its_two_neighbours():
    G0 = build_slice_graph(seeded_voronoi())
    longest = max(G0.edges.values(), key=lambda e: e.length)
    a, b = longest.pair
    S = G0.cleaned.copy()
    H, W = S.shape
    lens = S.max() + 1
    for x, y in longest.path[len(longest.path) // 4: 3 * len(longest.path) // 4]:      # a strip along the middle of the boundary
        for dy in (-1, 0):
            for dx in (-1, 0):
                cell = (int(np.floor(y)) + dy) % H, (int(np.floor(x)) + dx) % W
                if S[cell] in (a, b):
                    S[cell] = lens
    traj = static(S)
    assert traj.valid.all() and traj.n_sides[0, traj.gids.tolist().index(lens)] == 2
    drawn = draw_layer(traj, 0)
    assert (drawn >= 0).all() and set(drawn[S == lens].tolist()) == {a, b}
    f = dict(zip(KEYS, stack_fidelity(np.stack([S, S]), np.stack([S, S]), traj)[0]))
    assert f['lost_grains'] == 1 and f['untiled'] == 0 and f['lost'] >= (S == lens).sum()


def test_overlapping_polygons_are_untiled():
    traj = static(voronoi_image(seeds()))
    traj.pos[0, 0] += (45, 0)                                        # a junction pushed across its neighbours
    drawn = draw_layer(traj, 0)
    want, sure = reference(traj, 0)
    assert (drawn[sure] == want[sure]).all() and (drawn < 0).sum() > 50


def test_broken_cycle_is_left_undrawn():
    S = voronoi_image(seeds())
    traj = static(S)
    whole = draw_layer(traj, 0)
    a, b = traj.edge_pair[0]
    for name in ('edge_slots', 'edge_pair', 'edge_len_path', 'edge_vector'):
        setattr(traj, name, getattr(traj, name)[1:])
    traj.edge_offsets = np.r_[0, traj.edge_offsets[1:] - 1]
    drawn = draw_layer(traj, 0)
    gone = np.isin(whole, (a, b))
    assert (drawn[gone] == -1).all() and (drawn[~gone] == whole[~gone]).all()
    assert (draw_layer(traj, 1) == whole).all()


def test_counts_of_a_view():
    ids, g = shrinking_stack(layers=8)
    field = Field(ids=ids, cell=1.0, dz=1.0)
    view, vfield, schedule, painted, _ = track_view(field, smooth=5)
    f = stack_fidelity(ids, vfield.ids, view)
    assert f.shape == (8, len(KEYS)) and f.dtype == np.int32
    count = dict(zip(KEYS, f.T))
    assert count['painted'].tolist() == painted.tolist() and painted.sum() > 0
    assert (count['lost'] >= count['painted']).all() and (count['untiled'] == 0).all()
    assert count['grains'].tolist() == [len(np.unique(layer)) for layer in ids]
    has_cells = (ids == g).reshape(len(ids), -1).any(axis=1)
    assert count['lost_grains'].tolist() == (has_cells & (np.arange(len(ids)) >= schedule[g])).astype(int).tolist()
    for k in range(len(ids)):
        drawn = draw_layer(view, k)
        assert count['lost'][k] == (drawn != ids[k]).sum() and count['lost_view'][k] == (drawn != vfield.ids[k]).sum()
    plain = stack_fidelity(ids, vfield.ids, view, smooth=False)
    assert (plain[:, [0, 4]] == f[:, [0, 4]]).all() and (plain != f).any()

    lines = summary(f, view).split('\n')
    assert len(lines) == 2 and 'valid layers' not in lines[0]
    assert f'{100 * count["lost"].sum() / ids.size:.2f}% of the cells' in lines[0]
    assert f'{100 * painted.sum() / ids.size:.2f}% are painted out' in lines[1]
    view.valid[-1] = False
    assert 'over the 7 valid layers' in summary(f, view)
    assert f'{100 * count["lost"][:-1].sum() / ids[:-1].size:.2f}% of the cells' in summary(f, view)


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('ok', name)

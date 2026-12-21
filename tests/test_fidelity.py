"""Tests for extract.fidelity: the drawing against a point-in-polygon reference, lattice positions drawn exactly,
grains across the seams and wider than half the box, an edge longer than half the box, a walled grid, a lens,
overlapping polygons, a broken cycle, and the counts after grain removal. Run with pytest or `python tests/test_fidelity.py`."""
import sys, os, numpy as np
from collections import defaultdict
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(__file__))
from test_graph3d import voronoi_image, seeds, shrinking_grid, moving_seeds_grid, few_grains_grid
from test_graph2d import voronoi_image as seeded_voronoi
from extract.voxel_grid import VoxelGrid
from extract.periodic_grid import image_near
from extract.graph2d import build_graph2d
from extract.graph3d import build_graph3d
from extract.grain_removal import remove_unsupported_grains
from extract.fidelity import draw_layer, graph_fidelity, summary, KEYS


def static(S, **kwargs):
    """The 3D graph of two copies of the layer S."""
    return build_graph3d(VoxelGrid(ids=np.stack([S, S]), voxel_size=1.0, dz=1.0), **kwargs)


def polygons(graph3d, k):
    """grain id -> corners (n, 2) of each of its boundary cycles: a walk in python from junction to junction, each
    taken along the edge from the one before."""
    pos = graph3d.pos[k]
    e = graph3d.edges_of(k)
    ends = graph3d.edge_junctions[e]
    vector = image_near(pos[ends[:, 1]] - pos[ends[:, 0]], graph3d.edge_vector[e], graph3d.shape, graph3d.periodic)
    at = defaultdict(list)                                           # (grain, junction) -> (junction joined, the way there)
    for (u, v), pair, step in zip(ends.tolist(), graph3d.edge_pair[e].tolist(), vector):
        for g in pair:
            at[g, u].append((v, step))
            at[g, v].append((u, -step))
    out, done = defaultdict(list), set()
    for g, first in list(at):
        if (g, first) in done or g not in graph3d.gids:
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


def reference(graph3d, k, eps=1e-5):
    """(grain id per voxel, -1 where none or several polygons hold its centre; the voxels whose centre is farther
    than eps from every edge), with matplotlib's point-in-polygon test on every image of every polygon."""
    Path = pytest.importorskip('matplotlib.path').Path
    H, W = graph3d.shape
    yy, xx = np.mgrid[0:H, 0:W]
    centres = np.column_stack([xx.ravel(), yy.ravel()]).astype(float)
    count, who, sure = np.zeros(H * W, int), np.zeros(H * W, int), np.ones(H * W, bool)
    for g, cycles in polygons(graph3d, k).items():
        for xy in cycles:
            if len(xy) < 3:
                continue
            for ix in ((-1, 0, 1) if graph3d.periodic[0] else (0,)):
                for iy in ((-1, 0, 1) if graph3d.periodic[1] else (0,)):
                    path = Path(xy + np.array([ix * W, iy * H]))
                    wide, narrow = path.contains_points(centres, radius=eps), path.contains_points(centres, radius=-eps)
                    sure &= wide == narrow
                    count += wide
                    who[wide] += g
    return np.where(count == 1, who, -1).reshape(H, W), sure.reshape(H, W)


def test_voronoi_layers_match_point_in_polygon():
    ids = moving_seeds_grid(speed=0.5, layers=6)
    graph3d = build_graph3d(VoxelGrid(ids=ids, voxel_size=1.0, dz=1.0))
    for k in (0, 3, 5):
        drawn = draw_layer(graph3d, k)
        want, sure = reference(graph3d, k)
        assert drawn.shape == ids[k].shape and drawn.dtype == np.int32
        assert sure.mean() > 0.999 and (drawn[sure] == want[sure]).all()
        assert (drawn >= 0).all(), 'straight Voronoi edges: every voxel is covered once'
        assert (drawn != ids[k]).mean() < 0.02


def test_edges_longer_than_half_the_box():
    ids = few_grains_grid()
    graph3d = build_graph3d(VoxelGrid(ids=ids, voxel_size=1.0, dz=1.0))
    for k in range(graph3d.n_layers):
        assert (np.abs(graph3d.edge_vector[graph3d.edges_of(k)]).max(1) > ids.shape[1] / 2).any()
        drawn = draw_layer(graph3d, k)
        want, sure = reference(graph3d, k)
        assert (drawn[sure] == want[sure]).all() and (drawn >= 0).all()
        assert (drawn != ids[k]).mean() < 0.02


def test_corner_positions_cover_every_voxel_once():
    ids = moving_seeds_grid(speed=0.5, layers=6)
    graph3d = build_graph3d(VoxelGrid(ids=ids, voxel_size=1.0, dz=1.0))
    graph3d.pos = graph3d.pos_corner                                          # on the half-voxel lattice: corners on rows of centres
    for k in range(graph3d.n_layers):
        assert (draw_layer(graph3d, k) >= 0).all()


def brick_rows(starts, width, height):
    """A periodic layer of rows of bricks, each `height` voxels high; starts[r] are the first columns of the bricks of
    row r, the last brick running on around the seam. Ids from 1."""
    rows, n = [], 0
    for first in starts:
        brick = np.searchsorted(first, np.arange(width), side='right') - 1
        rows.append(brick % len(first) + n + 1)
        n += len(first)
    return np.repeat(np.array(rows), height, axis=0)


def test_lattice_positions_are_drawn_exactly():
    # bricks 2 and 3 of the second and third row share a boundary of 25 voxels in a box of 40; every corner is a T
    S = brick_rows([[5, 15, 25, 35], [0, 30], [5, 35], [0, 10, 20, 30], [3, 13, 23, 33]], width=40, height=8)
    graph3d = static(S)
    assert graph3d.valid.all() and S.shape == (40, 40)
    assert graph3d.edge_len_path[graph3d.edges_of(0)].max() == 25
    graph3d.pos = graph3d.pos_corner + 0.5                                    # corners on voxel centres, edges along rows and columns
    assert (draw_layer(graph3d, 0) == S).all()
    graph3d.pos = np.nextafter(graph3d.pos, np.inf)                        # off the lattice by less than its step
    assert (draw_layer(graph3d, 0) == S).all()
    graph3d.pos = graph3d.pos_corner + 0.5
    graph3d.pos = graph3d.pos + [1, 0] * graph3d.pos[..., 1:]                 # sheared: the upright edges pass through centres
    i, j = np.mgrid[0:40, 0:40]
    assert (draw_layer(graph3d, 0) == S[i, (j - i) % 40]).all()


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
    graph3d = static(S)
    H, W = S.shape
    assert graph3d.valid.all()
    extent = [np.ptp(xy, axis=0) for cycles in polygons(graph3d, 0).values() for xy in cycles]
    assert len(extent) == 8 and min(e[0] for e in extent) > W / 2
    drawn = draw_layer(graph3d, 0)
    want, sure = reference(graph3d, 0)
    assert (drawn[sure] == want[sure]).all() and (drawn >= 0).all()
    corner = S[0, 0]
    assert corner == S[0, -1] == S[-1, 0] == S[-1, -1], 'one grain lies across both seams'
    assert drawn[0, 0] == drawn[0, -1] == drawn[-1, 0] == drawn[-1, -1] == corner
    assert (drawn != S).mean() < 0.03


def test_walled_stack_is_drawn_inside_the_wall():
    S = seeded_voronoi(periodic=False)                               # ids 1..40; 0 is the wall
    graph3d = build_graph3d(VoxelGrid(ids=np.stack([S, S]), voxel_size=1.0, dz=1.0, periodic=(False, False)), wall_id=0)
    drawn = draw_layer(graph3d, 0)
    want, sure = reference(graph3d, 0)
    assert drawn.shape == (S.shape[0] + 2, S.shape[1] + 2) and (drawn[sure] == want[sure]).all()
    inside = np.zeros(drawn.shape, bool)
    inside[1:-1, 1:-1] = True
    assert (drawn[~inside] == -1).all() and 0 not in drawn
    core = slice(31, -31)                                            # the straight wall edges cut the corners of the box
    assert (drawn[core, core] >= 0).all() and (drawn[core, core] != S[30:-30, 30:-30]).mean() < 0.02
    f = dict(zip(KEYS, graph_fidelity(np.stack([S, S]), np.stack([S, S]), graph3d)[0]))
    assert f['lost'] == f['lost_drawing'] == (drawn[1:-1, 1:-1] != S).sum() and f['painted'] == 0
    assert f['untiled'] == (drawn[1:-1, 1:-1] < 0).sum() and f['grains'] == 40 and f['lost_grains'] == 0


def test_lens_goes_to_its_two_neighbours():
    G0 = build_graph2d(seeded_voronoi())
    longest = max(G0.edges.values(), key=lambda e: e.length)
    a, b = longest.pair
    S = G0.cleaned.copy()
    H, W = S.shape
    lens = S.max() + 1
    for x, y in longest.path[len(longest.path) // 4: 3 * len(longest.path) // 4]:      # a strip along the middle of the boundary
        for dy in (-1, 0):
            for dx in (-1, 0):
                voxel = (int(np.floor(y)) + dy) % H, (int(np.floor(x)) + dx) % W
                if S[voxel] in (a, b):
                    S[voxel] = lens
    graph3d = static(S)
    assert graph3d.valid.all() and graph3d.n_sides[0, graph3d.gids.tolist().index(lens)] == 2
    drawn = draw_layer(graph3d, 0)
    assert (drawn >= 0).all() and set(drawn[S == lens].tolist()) == {a, b}
    f = dict(zip(KEYS, graph_fidelity(np.stack([S, S]), np.stack([S, S]), graph3d)[0]))
    assert f['lost_grains'] == 1 and f['untiled'] == 0 and f['lost'] >= (S == lens).sum()


def test_overlapping_polygons_are_untiled():
    graph3d = static(voronoi_image(seeds()))
    graph3d.pos[0, 0] += (45, 0)                                        # a junction pushed across its neighbours
    drawn = draw_layer(graph3d, 0)
    want, sure = reference(graph3d, 0)
    assert (drawn[sure] == want[sure]).all() and (drawn < 0).sum() > 50


def test_broken_cycle_is_left_undrawn():
    S = voronoi_image(seeds())
    graph3d = static(S)
    whole = draw_layer(graph3d, 0)
    a, b = graph3d.edge_pair[0]
    for name in ('edge_junctions', 'edge_pair', 'edge_len_path', 'edge_vector'):
        setattr(graph3d, name, getattr(graph3d, name)[1:])
    graph3d.edge_offsets = np.r_[0, graph3d.edge_offsets[1:] - 1]
    drawn = draw_layer(graph3d, 0)
    gone = np.isin(whole, (a, b))
    assert (drawn[gone] == -1).all() and (drawn[~gone] == whole[~gone]).all()
    assert (draw_layer(graph3d, 1) == whole).all()


def test_counts_after_grain_removal():
    ids, g = shrinking_grid(layers=8)
    grid = VoxelGrid(ids=ids, voxel_size=1.0, dz=1.0)
    graph3d, kept, schedule, painted, _ = remove_unsupported_grains(grid)
    f = graph_fidelity(ids, kept.ids, graph3d)
    assert f.shape == (8, len(KEYS)) and f.dtype == np.int32
    count = dict(zip(KEYS, f.T))
    assert count['painted'].tolist() == painted.tolist() and painted.sum() > 0
    assert (count['lost'] >= count['painted']).all() and (count['untiled'] == 0).all()
    assert count['grains'].tolist() == [len(np.unique(layer)) for layer in ids]
    has_voxels = (ids == g).reshape(len(ids), -1).any(axis=1)
    assert count['lost_grains'].tolist() == (has_voxels & (np.arange(len(ids)) >= schedule[g])).astype(int).tolist()
    for k in range(len(ids)):
        drawn = draw_layer(graph3d, k)
        assert count['lost'][k] == (drawn != ids[k]).sum() and count['lost_drawing'][k] == (drawn != kept.ids[k]).sum()

    lines = summary(f, graph3d).split('\n')
    assert len(lines) == 2 and 'valid layers' not in lines[0]
    assert f'{100 * count["lost"].sum() / ids.size:.2f}% of the voxels' in lines[0]
    assert f'{100 * painted.sum() / ids.size:.2f}% are painted out' in lines[1]
    graph3d.valid[-1] = False
    assert 'over the 7 valid layers' in summary(f, graph3d)
    assert f'{100 * count["lost"][:-1].sum() / ids[:-1].size:.2f}% of the voxels' in summary(f, graph3d)


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('ok', name)

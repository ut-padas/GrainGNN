"""Helpers for 2D grain-id images on a grid that is periodic in x, y, both or neither.

Conventions used throughout the package:
  S[i, j]     the grain id of the voxel in row i (y) and column j (x)
  periodic    the pair (x, y); array axis 0 is y, array axis 1 is x
  -1          marks "outside the image" in arrays of neighbour values on a non-periodic axis
"""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components as _csgraph_components

SIDES = ((1, 0), (-1, 0), (0, 1), (0, -1))             # roll shifts (dy, dx) bringing the voxel above, below, left, right
DIAGONALS = ((1, 1), (1, -1), (-1, 1), (-1, -1))       # and the four diagonal neighbours


def roll(S, shift, axis, periodic):
    """np.roll by one voxel (shift +1 or -1) along one array axis; the row or column that wrapped around is -1 when
    that axis is not periodic. roll(S, 1, 0, periodic) holds, at every voxel, the id of the voxel above it (or -1)."""
    R = np.roll(S, shift, axis)
    axis_is_periodic = periodic[1] if axis == 0 else periodic[0]
    if not axis_is_periodic:
        wrapped = [slice(None), slice(None)]
        wrapped[axis] = 0 if shift > 0 else -1
        R[tuple(wrapped)] = -1
    return R


def neighbour_voxels(yy, xx, shifts, shape, periodic):
    """For every voxel (yy[n], xx[n]) and every (dy, dx) of `shifts`: its neighbour (y - dy, x - dx), the voxel that
    roll by (dy, dx) brings there. Returns (y, x, inside), each of shape (len(yy), len(shifts)); inside is False,
    and y, x are 0, where the neighbour lies outside a non-periodic image."""
    H, W = shape
    dy, dx = np.array(shifts).T
    y, x = yy[:, None] - dy, xx[:, None] - dx
    inside = np.ones(y.shape, bool)
    if periodic[1]:
        y %= H
    else:
        inside &= (y >= 0) & (y < H)
    if periodic[0]:
        x %= W
    else:
        inside &= (x >= 0) & (x < W)
    return np.where(inside, y, 0), np.where(inside, x, 0), inside


def wrap_delta(d, L, periodic_axis):
    """Shortest signed difference along an axis of length L: d is reduced to within half a length, [-L/2, L/2],
    when the axis is periodic and returned unchanged otherwise. Works elementwise on arrays."""
    if not periodic_axis:
        return d
    return d - np.round(d / L) * L


def offset(a, b, shape, periodic):
    """a - b for points (x, y) (..., 2), the short way round on the periodic axes; shape is (H, W)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    return np.stack([wrap_delta(d[..., 0], shape[1], periodic[0]), wrap_delta(d[..., 1], shape[0], periodic[1])], -1)


def unit_delta(b, a, periodic):
    """offset(b, a) in the unit square."""
    return offset(b, a, (1.0, 1.0), periodic)


def distance(p, q, shape, periodic):
    """Shortest distance between two points (x, y), across periodic seams where the axis is periodic. Works
    elementwise on arrays of x and y: p[0], p[1]."""
    H, W = shape
    return np.hypot(wrap_delta(q[0] - p[0], W, periodic[0]), wrap_delta(q[1] - p[1], H, periodic[1]))


def whole_boxes(d, shape, periodic):
    """d (..., 2), displacements (dx, dy) in voxels, as whole numbers of boxes (W, H), rounded to the nearest; zero on
    a non-periodic axis. shape is (H, W)."""
    return np.where(periodic, np.round(np.asarray(d, float) / shape[::-1]), 0.0)


def image_near(d, near, shape, periodic):
    """d (..., 2) moved by whole boxes to its periodic image nearest to `near`. Use: d is the difference of the
    wrapped positions of an edge's two junctions and `near` the edge's vector; the result is that difference along
    the edge."""
    return d + whole_boxes(near - d, shape, periodic) * shape[::-1]


def ranges(start, count):
    """The runs start[k], ..., start[k] + count[k] - 1 of all k, one after another."""
    return np.repeat(start - (np.cumsum(count) - count), count) + np.arange(count.sum())


def wrap_point(p, shape, periodic):
    """Bring a point (x, y) back into the image on the periodic axes; shape is (H, W)."""
    H, W = shape
    x = p[0] % W if periodic[0] else p[0]
    y = p[1] % H if periodic[1] else p[1]
    return np.array([x, y])


def window(c, n, periodic_axis):
    """Indices c-1, c, c+1 along an axis of length n: wrapped when the axis is periodic, clipped to 0..n-1
    otherwise, so that a 3x3 neighbourhood never reaches across a wall."""
    candidates = (c - 1, c, c + 1)
    if periodic_axis:
        return [k % n for k in candidates]
    return [k for k in candidates if 0 <= k < n]


def connected_runs(S, periodic):
    """The runs of equal id along the rows and the 4-connected pieces they form.

    The voxels of a row between two changes of id are a run. Two runs of the same id are linked when they overlap
    in consecutive rows, the last and the first row of a periodic image included, and the first and the last run
    of a row when x is periodic. The components of that graph are the pieces of the grains.
    Returns (run, first, piece, n): run[i, j] numbers the runs in raster order, first[r] is the flat index of the
    first voxel of run r, and piece[r] in 0..n-1 its piece, numbered in raster order of each piece's first voxel.
    """
    H, W = S.shape
    starts = np.ones((H, W), bool)
    starts[:, 1:] = S[:, 1:] != S[:, :-1]
    run = (np.cumsum(starts) - 1).reshape(H, W)
    first = np.flatnonzero(starts)
    id_of_voxel, run_of_voxel = S.ravel(), run.ravel()
    links = []
    for step in (W, -W):               # the voxel below, then above, the first voxel of every run: two overlapping runs
        neighbour = first + step       # share the column where one of them starts
        inside = np.ones(len(first), bool) if periodic[1] else (neighbour >= 0) & (neighbour < H * W)
        neighbour = neighbour[inside] % (H * W)
        same = id_of_voxel[neighbour] == id_of_voxel[first[inside]]
        links.append((np.flatnonzero(inside)[same], run_of_voxel[neighbour[same]]))
    if periodic[0]:
        seam = S[:, 0] == S[:, -1]
        links.append((run[seam, 0], run[seam, -1]))
    rows, cols = (np.concatenate(side) for side in zip(*links))
    graph = sparse.coo_matrix((np.ones(len(rows), bool), (rows, cols)), shape=(len(first), len(first)))
    n, piece = _csgraph_components(graph, directed=False)        # numbered by their first node: raster order
    return run, first, piece, n


def connected_components(S, periodic):
    """Label the 4-connected regions of equal id in one pass (connected_runs).
    Returns (labels, n): labels[i, j] in 0..n-1, numbered in raster order of each piece's first voxel."""
    run, _, piece, n = connected_runs(S, periodic)
    return piece[run], n

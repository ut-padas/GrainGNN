"""From a cleaned layer to junctions and traced boundaries.

Corner (i, j) is the grid vertex shared by voxels (i,j), (i+1,j), (i,j+1), (i+1,j+1); it sits at (x, y) = (j+0.5, i+0.5)
and has the flat index i * W + j. A grain boundary runs along voxel edges, so it is a chain of unit segments between
neighbouring corners.

boundary_segments   the unit segments as a graph on corners, each carrying the pair of grains it separates
junction_corners    corners whose 2x2 block holds three or more distinct ids, with those ids; each is one junction
trace_edges         walk the segment graph from junction to junction; every walk is one edge
find_junctions      junction_corners + trace_edges
Each works on the whole layer at once; the tables they pass on are defined first.
"""
from typing import NamedTuple
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import depth_first_order
from .periodic_grid import roll, wrap_delta, image_near, ranges
from .voxel_cleanup import corner_blocks


class SegmentGraph(NamedTuple):
    """The unit boundary segments of a layer as half-edges on corners: every segment once from each end."""
    offsets: np.ndarray          # (H * W + 1,) corner c leaves the half-edges offsets[c]:offsets[c + 1]
    source: np.ndarray           # (2N,) corner a half-edge leaves
    target: np.ndarray           # (2N,) corner it reaches
    reverse: np.ndarray          # (2N,) the half-edge of the same segment from the other end
    pair: np.ndarray             # (2N, 2) the two grains the segment separates (sorted)


class JunctionTable(NamedTuple):
    """The junctions of a layer, one per junction corner; a junction id is a row."""
    corners: np.ndarray          # (J,) flat index of the corner of each junction, in raster order
    ids: np.ndarray              # (J, 4) the distinct grain ids meeting there (sorted), filled up with -1
    pos_corner: np.ndarray       # (J, 2) (x, y) of the corner


class EdgeTable(NamedTuple):
    """The traced boundaries of a layer; an edge id is a row."""
    j1: np.ndarray               # (E,) junction the walk left
    j2: np.ndarray               # (E,) junction it reached
    pair: np.ndarray             # (E, 2) the two grains the boundary separates (sorted)
    offsets: np.ndarray          # (E + 1,) edge k has the path points[offsets[k]:offsets[k + 1]]
    points: np.ndarray           # (P, 2) corner points (x, y) of all paths, each unwrapped relative to its start
    chord: np.ndarray            # (E, 2) from the corner position of j1 to the image of that of j2 the path reaches


def boundary_segments(S, periodic):
    """The boundary as a graph on corners (SegmentGraph).

    Every unit segment is held as two half-edges, one leaving either of its corners. A corner leaves 0 half-edges
    inside a grain, 2 on a boundary and 3 at a junction (4 only where cleanup is off or left a defect; trace_edges
    abandons the walk there). The half-edges of a corner are ordered: horizontal segments before vertical ones, each
    kind by the raster position of the voxel it bounds. trace_edges numbers and orients the edges by this order.
    """
    H, W = S.shape
    below = roll(S, -1, 0, periodic)
    right = roll(S, -1, 1, periodic)
    # The bottom edge of voxel (i, j) is a boundary segment when the voxel below differs; it joins corner (i, j-1)
    # to corner (i, j). On a non-periodic axis a segment whose corner would fall outside the image is skipped.
    i, j = np.nonzero((S != below) & (below >= 0))
    left = (j - 1) % W if periodic[0] else j - 1
    keep = left >= 0
    first, second = [i[keep] * W + left[keep]], [i[keep] * W + j[keep]]
    pairs = [np.stack([S[i, j], below[i, j]], 1)[keep]]
    # The right edge of voxel (i, j) is a boundary segment when the voxel to the right differs; it joins
    # corner (i-1, j) to corner (i, j).
    i, j = np.nonzero((S != right) & (right >= 0))
    upper = (i - 1) % H if periodic[1] else i - 1
    keep = upper >= 0
    first.append(upper[keep] * W + j[keep])
    second.append(i[keep] * W + j[keep])
    pairs.append(np.stack([S[i, j], right[i, j]], 1)[keep])

    first, second = np.concatenate(first), np.concatenate(second)
    source = np.stack([first, second], 1).ravel()                  # half-edges 2s and 2s + 1: segment s both ways
    order = np.argsort(source, kind='stable')                      # the half-edges by the corner they leave
    place = np.empty(len(order), np.intp)                          # where that order puts each half-edge
    place[order] = np.arange(len(order))
    twin = order ^ 1                                               # the other half-edge of the same segment
    segment = order >> 1
    offsets = np.zeros(H * W + 1, np.intp)
    np.cumsum(np.bincount(source, minlength=H * W), out=offsets[1:])
    return SegmentGraph(offsets=offsets, source=source[order], target=np.stack([second, first], 1).ravel()[order],
                        reverse=place[twin], pair=np.sort(np.concatenate(pairs), 1)[segment])


def junction_corners(blocks):
    """The corners whose 2x2 block (blocks, shape (H, W, 4)) holds three or more distinct ids and no outside voxel.
    Returns (corners, ids): the flat indices of the corners in raster order; ids[n] lists the distinct ids of corner
    n in ascending order, a triple after cleanup, and is filled up with -1."""
    a, b, c, d = (blocks[..., k] for k in range(4))
    n_distinct = 1 + (b != a) + ((c != a) & (c != b)) + ((d != a) & (d != b) & (d != c))
    inside = (a >= 0) & (b >= 0) & (c >= 0) & (d >= 0)
    corners = np.flatnonzero((n_distinct >= 3) & inside)
    ordered = np.sort(blocks.reshape(-1, 4)[corners], 1)
    distinct = np.ones(ordered.shape, bool)
    distinct[:, 1:] = ordered[:, 1:] != ordered[:, :-1]
    ids = np.full(ordered.shape, -1, ordered.dtype)
    rank = np.cumsum(distinct, 1) - 1                              # of every distinct id among those of its row
    ids[np.nonzero(distinct)[0], rank[distinct]] = ordered[distinct]
    return corners, ids


def follow_walks(seg, starts, start_rank, corner_jid):
    """The walks from the half-edges `starts`, in their order: (walked, begin, length); walk w is the half-edges
    walked[begin[w]:begin[w] + length[w]]. start_rank is the place of a half-edge among the starts, -1 for the
    others; corner_jid the junction at a corner, -1 where there is none."""
    n_half = len(seg.target)
    # The way on from the corner c a half-edge reaches. A corner that leaves two half-edges leaves offsets[c] and
    # offsets[c] + 1: their sum less the way back is the way on.
    reached = seg.target
    onward = 2 * seg.offsets[reached] + 1 - seg.reverse
    passes = (corner_jid[reached] < 0) & (seg.offsets[reached + 1] - seg.offsets[reached] == 2)
    passes[passes] = seg.target[onward[passes]] != seg.source[passes]     # leads back only on a periodic axis two voxels long
    # Depth-first order from a chain of extra nodes, link k leading to starts[k] and then to link k + 1, lists
    # each walk as one run of half-edges, in walking order.
    chain = np.stack([starts, n_half + 1 + np.arange(len(starts))], 1).ravel()
    degree = np.concatenate([passes, np.full(len(starts), 2), [0]])               # the last link leads nowhere
    indptr = np.concatenate([[0], np.cumsum(degree)])
    graph = sparse.csr_matrix((np.ones(indptr[-1]), np.concatenate([onward[passes], chain]), indptr), shape=(len(degree),) * 2)
    walked = depth_first_order(graph, n_half, directed=True, return_predecessors=False)
    walked = walked[walked < n_half]
    begin = np.flatnonzero(start_rank[walked] >= 0)
    length = np.diff(np.append(begin, len(walked)))
    # The search already takes the starts in their order; sorted so as not to rely on the order it takes children in.
    by_rank = np.argsort(start_rank[walked[begin]])
    return walked, begin[by_rank], length[by_rank]


def walk_points(seg, walked, begin, length, shape, periodic):
    """The corners along each walk as points (x, y), unwrapped from its first corner: (offsets, points) as in
    EdgeTable."""
    H, W = shape
    offsets = np.concatenate([[0], np.cumsum(length + 1)])         # a walk of n segments passes n + 1 corners
    at_start = np.zeros(offsets[-1], bool)
    at_start[offsets[:-1]] = True
    path = np.empty(offsets[-1], np.intp)                          # the corners of all walks, as flat indices
    path[at_start] = seg.source[walked[begin]]
    path[~at_start] = seg.target[walked[ranges(begin, length)]]
    origin = np.repeat(offsets[:-1], length + 1)                   # the first point of the walk of each point
    points = np.empty((offsets[-1], 2))
    for axis, (coord, L) in enumerate(((path % W + 0.5, W), (path // W + 0.5, H))):
        # Steps summed over all walks at once; the step from one walk to the next drops out against the origin.
        travelled = np.concatenate([[0.0], np.cumsum(wrap_delta(np.diff(coord), L, periodic[axis]))])
        points[:, axis] = coord[origin] + (travelled - travelled[origin])
    return offsets, points


def trace_edges(junctions, segments, shape, periodic):
    """Follow the boundary from every junction to the next junction (EdgeTable).

    A walk leaves a junction along one half-edge and goes on through corners that are no junction and leave exactly
    one way forward, until it reaches a junction; a walk that stops elsewhere met a defect (a corner of degree 1 or
    4) and is abandoned. Every boundary is walked from both of its ends and becomes one edge, in the direction of
    the walk that comes first when the walks are taken junction by junction, half-edge by half-edge; the edges are
    numbered in that order. The path is unwrapped across periodic seams, and the chord runs to the periodic image of
    the second junction that the path reaches.
    """
    H, W = shape
    seg = segments
    corner = junctions.corners
    corner_jid = np.full(H * W, -1, np.intp)
    corner_jid[corner] = np.arange(len(corner))
    starts = ranges(seg.offsets[corner], seg.offsets[corner + 1] - seg.offsets[corner])
    if not len(starts):
        return EdgeTable(j1=np.zeros(0, np.intp), j2=np.zeros(0, np.intp), pair=np.zeros((0, 2), seg.pair.dtype),
                         offsets=np.zeros(1, np.intp), points=np.zeros((0, 2)), chord=np.zeros((0, 2)))
    start_rank = np.full(len(seg.target), -1, np.intp)             # place of a start among the starts
    start_rank[starts] = np.arange(len(starts))

    walked, begin, length = follow_walks(seg, starts, start_rank, corner_jid)
    first, last = walked[begin], walked[begin + length - 1]
    j1, j2 = corner_jid[seg.source[first]], corner_jid[seg.target[last]]
    reaches_junction = j2 >= 0                                     # else the walk met a defect
    walked_first = np.arange(len(starts)) < start_rank[seg.reverse[last]]     # of the two walks of a boundary
    is_edge = reaches_junction & walked_first
    begin, length, first, j1, j2 = begin[is_edge], length[is_edge], first[is_edge], j1[is_edge], j2[is_edge]

    offsets, points = walk_points(seg, walked, begin, length, shape, periodic)
    chord = image_near(junctions.pos_corner[j2] - junctions.pos_corner[j1], points[offsets[1:] - 1] - points[offsets[:-1]],
                       shape, periodic)
    return EdgeTable(j1=j1, j2=j2, pair=seg.pair[first], offsets=offsets, points=points, chord=chord)


def find_junctions(S, periodic):
    """Junctions and edges of a cleaned layer: (JunctionTable, EdgeTable). Every junction corner is a junction,
    numbered in raster order, at the corner's position."""
    corners, ids = junction_corners(corner_blocks(S, periodic))
    i, j = np.divmod(corners, S.shape[1])
    junctions = JunctionTable(corners=corners, ids=ids, pos_corner=np.stack([j + 0.5, i + 0.5], 1))
    return junctions, trace_edges(junctions, boundary_segments(S, periodic), S.shape, periodic)

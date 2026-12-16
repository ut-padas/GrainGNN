"""How much of the cells the graph keeps: each layer's graph drawn back onto the cells and compared with them.

draw_layer       the grain whose polygon covers each cell centre of one layer
stack_fidelity   per layer, the cells and grains that the drawing loses (trajectory.FIDELITY_KEYS)
summary          those counts as percentages, for the extraction log
A layer is drawn from its junction positions and its edges, taken as straight segments along their vectors.
The edges around a grain close into its polygon; the centre of cell (i, j) is the point (x, y) = (j, i). A centre
on an edge goes to the polygon on its +x side, on a horizontal edge to the one on its +y side, and the two
polygons of an edge compute its crossings alike, so polygons that share their edges cover every cell once.
"""
import numpy as np
from .periodic_grid import whole_boxes, ranges
from .trajectory import REPORT_KEYS, FIDELITY_KEYS as KEYS

LATTICE = 2.0 ** 20      # positions are rounded to 1 / LATTICE of a cell, which keeps whole-box shifts exact


def closed_walks(follows):
    """The closed walks through a table of successors: follows[t] comes after entry t (-1: nothing does), and
    entry t ^ 1 is entry t walked the other way, so each walk is taken in one direction only.
    Returns (the entries in walk order, the first position of every walk)."""
    follows = follows.tolist()
    seen = bytearray(len(follows))
    walk, start = [], []
    for t0 in range(len(follows)):
        if seen[t0]:
            continue
        n, t = len(walk), t0
        while t >= 0 and not seen[t]:
            seen[t] = seen[t ^ 1] = 1
            walk.append(t)
            t = follows[t]
        if t == t0:
            start.append(n)
        else:
            del walk[n:]
    return np.array(walk, dtype=int), np.array(start, dtype=int)


def side_walks(ends, rows, n_slots):
    """Chain the sides of the edges of one layer around its grains.

    ends   (E, 2) junction slots of every edge
    rows   (E, 2) grain rows on its two sides, -1 for a side that is not drawn
    A side is an edge seen from one of its grains. A grain has two sides at each of its junctions, so its sides
    chain into closed walks, its boundary cycles. Returns, for the sides of every closed walk in walk order: the
    edge, the grain row, whether the side is walked from its second end, and the first position of every walk.
    """
    t = np.arange(4 * len(ends))                               # side end t = 4 edge + 2 side + end
    edge, side, end = t >> 2, (t >> 1) & 1, t & 1
    key = rows[edge, side] * n_slots + ends[edge, end]         # the grain and the junction of every side end
    order = t[rows[edge, side] >= 0]
    order = order[np.argsort(key[order], kind='stable')]
    same = key[order[1:]] == key[order[:-1]]
    two = np.flatnonzero(same & ~np.r_[False, same[:-1]] & ~np.r_[same[1:], False])      # exactly two ends meet
    meets = np.full(len(t), -1)
    meets[order[two]], meets[order[two + 1]] = order[two + 1], order[two]
    walk, start = closed_walks(meets[t ^ 1])                   # in at one end, out at the other, on to the side met there
    return edge[walk], rows[edge[walk], side[walk]], end[walk], start


def span_sum(shape, row, first, stop, value):
    """(H, W) sum of `value` over the cells first..stop - 1 of `row`, one term per span."""
    H, W = shape
    at = np.concatenate([row * (W + 1) + first, row * (W + 1) + stop])
    total = np.bincount(at, np.concatenate([value, -value]), H * (W + 1))
    return total.reshape(H, W + 1)[:, :W].cumsum(axis=1).astype(int)


def layer_cycles(traj, k, smooth):
    """The closed boundary cycles of layer k, for draw_layer: (a, b, edge, grain, cycle, boxes).

    a, b    (E, 2) the ends of every edge: a at its lower slot, b where its vector leads from there
    edge, grain, cycle   of every side of a closed cycle, in walk order: its edge, its grain row, its cycle
    boxes   (sides, 2) whole boxes from the first junction of the cycle to end a of the side's edge
    """
    size, periodic = np.array(traj.shape[::-1]), np.array(traj.periodic, bool)
    pos = traj.pos_smooth if smooth and traj.pos_smooth is not None else traj.pos
    xy = np.round(pos[k] * LATTICE) / LATTICE
    e = traj.edges_of(k)
    ends, pair, vector = traj.edge_slots[e], traj.edge_pair[e], traj.edge_vector[e]
    known = np.isfinite(xy[ends]).all(axis=(1, 2))
    ends, pair, vector = ends[known], pair[known], vector[known]
    side_grain = np.searchsorted(traj.gids, pair).clip(max=len(traj.gids) - 1)         # (E, 2) grain row on either side
    side_grain[traj.gids[side_grain] != pair] = -1                             # the wall is not a grain
    vector = np.where(ends[:, :1] > ends[:, 1:], -vector, vector)              # from the lower slot, for both sides alike
    ends = np.sort(ends, axis=1)
    a, chord = xy[ends[:, 0]], xy[ends[:, 1]] - xy[ends[:, 0]]
    wraps = whole_boxes(vector - chord, traj.shape, periodic).astype(int)      # whole boxes to the second end along the edge
    b = a + chord + wraps * size
    edge, grain, backwards, start = side_walks(ends, side_grain, traj.n_slots)
    cycle = np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(edge)]))
    step = wraps[edge] * (1 - 2 * backwards)[:, None]                          # whole boxes crossed along every side, as walked
    before = np.cumsum(step, axis=0) - step                                    # and before it, over all cycles
    before -= before[start][cycle]                                             # within its cycle
    boxes = before + backwards[:, None] * step                                 # at end a: a side walked backwards ends there
    closed = ~np.add.reduceat(step, start, axis=0).any(axis=1)[cycle]          # the cycle comes back to its first junction
    return a, b, edge[closed], grain[closed], cycle[closed], boxes[closed]


def row_spans(a, b, edge, grain, cycle, boxes, shape):
    """The spans of cell centres inside every cycle of layer_cycles, not yet wrapped into the image:
    (row, first, stop, label), the columns first..stop - 1 of `row`; label is the grain row + 1."""
    H, W = shape
    # crossings of every side with the rows of cell centres: rows ceil(min y) <= i < ceil(max y), the same for both sides
    ay, by = a[edge, 1], b[edge, 1]
    low = np.ceil(np.minimum(ay, by)).astype(int)
    count = np.ceil(np.maximum(ay, by)).astype(int) - low
    side = np.repeat(np.arange(len(edge)), count)
    i = ranges(low, count)
    t = (i - ay[side]) / (by[side] - ay[side])
    x = a[edge[side], 0] + t * (b[edge[side], 0] - a[edge[side], 0])
    col = np.ceil(x).astype(int) + boxes[side, 0] * W                          # first centre at or right of the crossing
    row = i + boxes[side, 1] * H
    # a cycle covers, in each row, the centres between its crossings 0 and 1, 2 and 3, ...
    order = np.lexsort((col, row, cycle[side]))
    enter, leave = order[0::2], order[1::2]
    return row[enter], col[enter], col[leave], grain[side][enter] + 1


def wrap_spans(row, first, stop, label, shape, periodic):
    """The spans of row_spans inside the image: wrapped on a periodic axis, where a span across the seam becomes
    two, and cut at the border on the others."""
    H, W = shape
    if periodic[1]:
        row = row % H
    if periodic[0]:
        stop = first % W + np.minimum(stop - first, W)
        first = first % W
        over = stop > W                                                        # the span goes on from column 0
        row, label = np.r_[row, row[over]], np.r_[label, label[over]]
        first, stop = np.r_[first, np.zeros(over.sum(), int)], np.r_[np.minimum(stop, W), stop[over] - W]
    inside = (row >= 0) & (row < H)
    return row[inside], first[inside].clip(0, W), stop[inside].clip(0, W), label[inside]


def draw_layer(traj, k, smooth=True):
    """The grain id whose polygon covers each cell centre of layer k, (H, W) int32; -1 where none or several do.

    smooth   draw from pos_smooth when the trajectory has it, else from pos
    (H, W) is traj.shape, padded for a walled stack. An edge runs to the periodic image of its second end that its
    vector gives. A cycle that does not close, in an invalid layer or around a periodic axis, is not drawn.
    """
    a, b, edge, grain, cycle, boxes = layer_cycles(traj, k, smooth)
    row, first, stop, label = row_spans(a, b, edge, grain, cycle, boxes, traj.shape)
    row, first, stop, label = wrap_spans(row, first, stop, label, traj.shape, traj.periodic)
    cover = span_sum(traj.shape, row, first, stop, np.ones(len(row)))          # polygons over every cell centre
    who = span_sum(traj.shape, row, first, stop, label)                        # and the sum of their labels
    return np.r_[-1, traj.gids][np.where(cover == 1, who, 0)].astype(np.int32)


def stack_fidelity(ids, view_ids, traj, smooth=True):
    """(K, len(KEYS)) int32: per layer, the cells and grains lost between the original ids, the view and the graph.

    ids        (K, H, W) original grain ids
    view_ids   (K, H, W) ids of the GrainGNN view, the stack `traj` was tracked on
    smooth     as in draw_layer
    """
    H, W = ids.shape[1:]
    pad = [(n - m) // 2 for n, m in zip(traj.shape, (H, W))]                    # walled axes are padded by one cell
    out = np.zeros((traj.n_layers, len(KEYS)), np.int32)
    for k in range(traj.n_layers):
        drawn = draw_layer(traj, k, smooth)[pad[0]:pad[0] + H, pad[1]:pad[1] + W]
        grains = np.unique(ids[k])
        count = dict(painted=(view_ids[k] != ids[k]).sum(), lost=(drawn != ids[k]).sum(), lost_view=(drawn != view_ids[k]).sum(),
                     untiled=(drawn < 0).sum(), grains=len(grains), lost_grains=len(grains) - np.isin(grains, drawn).sum())
        out[k] = [count[key] for key in KEYS]
    return out


def summary(fidelity, traj):
    """Two lines for the extraction log, over the valid layers: the cells that lose their id in the drawing (of
    the stack and of its lower, middle and upper third), the grains left without a cell, and where the cells go."""
    count = dict(zip(KEYS, np.asarray(fidelity, float).T))
    count['cleanup'] = traj.report[:, [REPORT_KEYS.index(key) for key in ('island_cells', 'corner_cells')]].sum(axis=1)
    valid = np.asarray(traj.valid, bool)
    cells = np.prod([n - 2 * (not p) for n, p in zip(traj.shape, traj.periodic[::-1])])       # per layer, unpadded
    third = 3 * np.arange(len(valid)) // max(len(valid), 1)

    def share(key, layers=valid):
        """The cells counted under `key` in `layers`, as a percentage of their cells."""
        return f'{100 * count[key][layers].sum() / (cells * layers.sum()):.2f}%' if layers.any() else 'no valid layer'

    lower, middle, upper = (share('lost', valid & (third == i)) for i in range(3))
    lost_grains = 100 * count['lost_grains'][valid].sum() / max(count['grains'][valid].sum(), 1)
    over = '' if valid.all() else f', over the {valid.sum()} valid layers'
    return (f'drawn back, the graph loses {share("lost")} of the cells (lower third of the stack {lower}, middle {middle}, '
            f'upper {upper}) and {lost_grains:.2f}% of the grains{over}\n'
            f'of the cells, {share("painted")} are painted out by the view and {share("lost_view")} differ between the view '
            f'and the drawing (cleanup {share("cleanup")}, untiled {share("untiled")})')

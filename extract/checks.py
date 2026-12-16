"""Validity checks of the extracted graph structure.

check_slice        a SliceGraph against its cleaned image (more than slice_graph.validate)
check_trajectory   the arrays of a Trajectory against each other
check_run          an extracted run: the slice graphs of its view, the graph before the view and the run graph
check_samples      samples against the Trajectory they were cut from
Each returns its violations, one line per kind with the count and the first place; an empty list means valid.
The commands raise Invalid with them (--check, require_valid).
"""
from collections import Counter
from itertools import combinations
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components as graph_components
from .periodic_grid import roll, wrap_point, image_near, connected_components, offset, unit_delta
from .slice_cleanup import corner_blocks, corner_degree
from .boundary_tracing import junction_corners
from .slice_graph import MAX_SHIFT                   # cells from the corner to a refined junction
from .trajectory import REPORT_KEYS, NONE2
from .fidelity import side_walks
from .samples import NO_EDGE, PUSH, PULL, CONNECT

TOL = 1e-9


class Invalid(ValueError):
    """Invalid(run, lines): the violations a check found in a run that has to be valid."""

    def __str__(self):
        run, lines = self.args
        return f'{run}: not valid\n  ' + '\n  '.join(lines)


def require_valid(run, lines):
    """Raise Invalid for a run with violations."""
    if lines:
        raise Invalid(run, lines)


class Found:
    """Violations by kind: how many, and where the first one is."""

    def __init__(self):
        self.count, self.first = {}, {}

    def add(self, kind, bad, where=''):
        """bad: a bool, a count or a bool array; where: text, or a function of the index of the first True."""
        n = int(bad) if np.ndim(bad) == 0 else int(np.count_nonzero(bad))
        if n:
            self.count[kind] = self.count.get(kind, 0) + n
            if kind not in self.first:
                self.first[kind] = where(*np.argwhere(bad)[0].tolist()) if callable(where) else where

    def lines(self):
        """One line per kind, in the order they were first found."""
        return [f'{kind}: {n} (first: {self.first[kind]})' if self.first[kind] else f'{kind}: {n}'
                for kind, n in self.count.items()]


# places, as Found.add calls them with the index of the first violation
def at_layer(k):
    return f'layer {k}'


def at_slot(k, j):
    return f'layer {k} slot {j}'


def apart(a, b, shape, periodic, tol=TOL):
    """True where the points a and b are more than tol cells apart (or not finite)."""
    return ~(np.hypot(*np.moveaxis(offset(a, b, shape, periodic), -1, 0)) <= tol)


def inside(p, shape):
    """True where the point (x, y) lies within the image (False where it is not finite)."""
    x, y = p[..., 0], p[..., 1]
    return (x >= 0) & (x <= shape[1]) & (y >= 0) & (y <= shape[0])


def differ(a, b):
    """True where a and b differ by more than TOL (or are not finite)."""
    return ~(np.abs(np.asarray(a, float) - np.asarray(b, float)) <= TOL)


def euler_ok(V, E, F, periodic):
    """V - E + F of a trivalent network: 0 on the torus, 2 on a walled disk with the wall as a face; a cylinder
    is not checked."""
    if all(periodic):
        return V - E + F == 0
    if not any(periodic):
        return V - E + F + 1 == 2
    return np.ones(np.shape(V), bool)


# ---------------------------------------------------------------------------------------------------- one slice

def side_cells(path, shape, periodic):
    """The cells on the two sides of every unit segment of a corner path: (cells a, cells b, horizontal), cells as
    (rows, columns); None when a step is not one cell side."""
    H, W = shape
    steps, mid = np.diff(path, axis=0), (path[1:] + path[:-1]) / 2
    horizontal = np.abs(steps[:, 0]) == 1
    if len(path) < 2 or not ((np.abs(steps).sum(1) == 1) & (np.abs(steps).max(1) == 1)).all():
        return None
    i = np.where(horizontal, np.floor(mid[:, 1]), np.round(mid[:, 1])).astype(int)
    j = np.where(horizontal, np.round(mid[:, 0]), np.floor(mid[:, 0])).astype(int)
    i2, j2 = i + horizontal, j + ~horizontal
    if periodic[1]:
        i, i2 = i % H, i2 % H
    if periodic[0]:
        j, j2 = j % W, j2 % W
    if min(i.min(), j.min()) < 0 or i2.max() >= H or j2.max() >= W:
        return None
    return (i, j), (i2, j2), horizontal


def slice_junctions(graph, found, blocks):
    """The junctions of check_slice. Returns owner: corner (i, j) -> the junction at it."""
    shape, periodic, edges = graph.shape, graph.periodic, graph.edges
    owner = {}
    for jn in graph.junctions.values():
        at, triple = f'junction {jn.jid}', tuple(jn.triple)
        found.add('junction without three distinct sorted grains', len(triple) != 3 or list(triple) != sorted(set(triple)), at)
        found.add('corner in two junctions', jn.corner in owner, at)
        owner[jn.corner] = jn.jid
        i, j = jn.corner
        found.add('junction corner where its grains do not meet', set(blocks[i, j].tolist()) != set(triple), at)
        found.add('junction not at its corner', apart(jn.pos_raw, (j + 0.5, i + 0.5), shape, periodic), at)
        found.add('junction position outside the slice', not (inside(jn.pos, shape) and inside(jn.pos_raw, shape)), at)
        found.add('junction position far from its corner',
                  apart(jn.pos, jn.pos_raw, shape, periodic, MAX_SHIFT + TOL), at)
        mine = [eid for eid in jn.edges if eid in edges and jn.jid in (edges[eid].j1, edges[eid].j2)]
        found.add('junction degree not 3', len(jn.edges) != 3 or len(mine) != 3, at)
        found.add('junction without one edge per pair of its grains', len(triple) == 3 and len(mine) == 3
                  and sorted(edges[eid].pair for eid in mine) != list(combinations(triple, 2)), at)
    found.add('junction corner of the image in no junction',
              len({divmod(corner, shape[1]) for corner in junction_corners(blocks)[0].tolist()} - set(owner)))
    return owner


def slice_edges(graph, found, owner):
    """The edges of check_slice. Returns (used (2, H, W): the edges on the side below [0] and right [1] of every
    cell, around: grain -> the edges whose pair holds it)."""
    S, shape, periodic, junctions = graph.cleaned, graph.shape, graph.periodic, graph.junctions
    H, W = shape
    owner_of = np.full((H, W), -1)                       # owner as an array, -1: no junction
    for (i, j), jid in owner.items():
        owner_of[i, j] = jid
    used = np.zeros((2, H, W), int)
    around = {}
    for edge in graph.edges.values():
        at = f'edge {edge.eid}'
        for gid in edge.pair:
            around.setdefault(gid, set()).add(edge.eid)
        if edge.j1 not in junctions or edge.j2 not in junctions:
            found.add('edge at a missing junction', True, at)
            continue
        a, b = junctions[edge.j1], junctions[edge.j2]
        found.add('edge from a junction to itself', edge.j1 == edge.j2, at)
        found.add('edge missing at its junction', edge.eid not in a.edges or edge.eid not in b.edges, at)
        found.add('edge pair not two sorted grains', len(edge.pair) != 2 or not edge.pair[0] < edge.pair[1], at)
        found.add('edge between grains that do not meet at its junctions',
                  not set(edge.pair) <= set(a.triple) & set(b.triple), at)
        found.add('edge length differs from its path', edge.length_path != len(edge.path) - 1, at)
        along = edge.path[-1] - edge.path[0]
        found.add('edge chord differs from its junctions',
                  differ(edge.length, np.hypot(*image_near(b.pos_raw - a.pos_raw, along, shape, periodic))), at)
        found.add('edge vector differs from its junctions',
                  differ(edge.vector, image_near(b.pos - a.pos, along, shape, periodic)).any(), at)
        sides = side_cells(edge.path, shape, periodic)
        if sides is None:
            found.add('edge path not along cell sides', True, at)
            continue
        i, j = np.round(edge.path[:, 1] - 0.5).astype(int) % H, np.round(edge.path[:, 0] - 0.5).astype(int) % W
        junction_at = owner_of[i, j]                     # the junction at every corner of the path
        found.add('edge path not from junction to junction', junction_at[0] != edge.j1 or junction_at[-1] != edge.j2, at)
        found.add('edge path through a junction', junction_at[1:-1] >= 0, at)
        cells_a, cells_b, horizontal = sides
        ids = np.sort(np.stack([S[cells_a], S[cells_b]]), 0)
        found.add('edge path not between its two grains', (ids[0] != edge.pair[0]) | (ids[1] != edge.pair[1]), at)
        np.add.at(used, (1 - horizontal.astype(int), *cells_a), 1)
    return used, around


def slice_coverage(graph, found, used, beyond, is_side):
    """The coverage of check_slice; beyond, is_side: the cell below [0] and to the right [1] of every cell, and
    whether a boundary lies between the two."""
    S = graph.cleaned
    lone = [grain.gid for grain in graph.grains.values() if not grain.edges]
    exempt = np.stack([np.isin(S, lone) | np.isin(other, lone) for other in beyond])
    at_side = lambda d, i, j: f'{"below" if d == 0 else "right of"} cell ({i}, {j})'
    found.add('boundary cell side on no edge', is_side & ~exempt & (used == 0), at_side)
    found.add('cell side on two edges', used > 1, at_side)


def is_cycle(grain, edges, mine):
    """The junctions and edges of a grain are one closed cycle through `mine`, the edges whose pair holds it."""
    n = len(grain.edges)
    if not (len(grain.junctions) == n == len(mine) and set(grain.edges) == mine):
        return False
    ends = [{edges[eid].j1, edges[eid].j2} for eid in grain.edges]
    return all(ends[i] == {grain.junctions[i], grain.junctions[(i + 1) % n]} for i in range(n))


def slice_grains(graph, found, around, beyond, is_side):
    """The grains of check_slice; around as slice_edges returns it, beyond and is_side as in slice_coverage."""
    S, shape, periodic = graph.cleaned, graph.shape, graph.periodic
    junctions, edges, grains = graph.junctions, graph.edges, graph.grains
    ids, cells = np.unique(S, return_counts=True)
    area = dict(zip(ids.tolist(), cells.tolist()))
    walls = [gid for gid in area if gid not in grains]
    found.add('id of the image without a grain', len(walls) > (0 if all(periodic) else 1),
              f'id {walls[0]}' if walls else '')
    found.add('grain without cells', len(set(grains) - set(area)))
    labels, n_pieces = connected_components(S, periodic)
    piece_grain = np.empty(n_pieces, S.dtype)
    piece_grain[labels.ravel()] = S.ravel()
    pieces = Counter(piece_grain.tolist())
    touching = np.concatenate([np.stack([S[side], other[side]]) for side, other in zip(is_side, beyond)], 1)
    neighbours = {}
    for a, b in np.unique(touching, axis=1).T.tolist():
        neighbours.setdefault(a, set()).add(b)
        neighbours.setdefault(b, set()).add(a)
    for grain in grains.values():
        at = f'grain {grain.gid}'
        found.add('grain area differs from its cells', grain.area != area.get(grain.gid, 0), at)
        found.add('grain in several pieces', pieces[grain.gid] > 1, at)
        found.add('grain neighbours differ from the image', set(grain.neighbours) != neighbours.get(grain.gid, set()), at)
        found.add('two-sided flag differs from the neighbours', bool(grain.two_sided) != (len(grain.neighbours) == 2), at)
        closed = is_cycle(grain, edges, around.get(grain.gid, set()))
        found.add('grain boundary not one closed cycle', not closed, at)
        if not grain.junctions:
            centroid = np.argwhere(S == grain.gid).mean(0)[::-1] if grain.gid in area else np.full(2, np.nan)
            found.add('grain centroid differs from its cells', apart(grain.centroid, centroid, shape, periodic), at)
        elif closed and grain.junctions[0] in junctions:                 # every junction along the edge from the one before
            forward = [[1] if edges[eid].j1 == jid else [-1] for jid, eid in zip(grain.junctions, grain.edges)]
            steps = np.array([edges[eid].vector for eid in grain.edges]) * forward
            found.add('grain boundary does not close in the plane', differ(steps.sum(0), 0).any(), at)
            ring = junctions[grain.junctions[0]].pos + np.vstack([np.zeros((1, 2)), np.cumsum(steps[:-1], 0)])
            found.add('grain centroid differs from its junctions',
                      apart(grain.centroid, wrap_point(ring.mean(0), shape, periodic), shape, periodic), at)


def slice_network(graph, found):
    """The network of check_slice."""
    junctions, edges, grains, report = graph.junctions, graph.edges, graph.grains, graph.report
    V, E = len(junctions), len(edges)
    F = sum(bool(grain.junctions) for grain in grains.values())
    found.add('edges and junctions not trivalent', 2 * E != 3 * V, f'{V} junctions, {E} edges')
    found.add('Euler count', not euler_ok(V, E, F, graph.periodic), f'{V} junctions, {E} edges, {F} faces')
    triples = Counter(tuple(jn.triple) for jn in junctions.values())
    counts = dict(junctions=V, edges=E, grains=len(grains), lenses=sum(len(grain.neighbours) == 2 for grain in grains.values()),
                  enclosed=len(grains) - F, duplicate_triples=sum(n > 1 for n in triples.values()))
    for key, n in counts.items():
        found.add(f'report {key} differs from the graph', report.get(key) != n)
    found.add('marked invalid', not graph.valid,
              f'degrees {report.get("degree_hist")}, open cycles {report.get("bad_cycles")}, euler {report.get("euler")}')


def check_slice(graph):
    """Violations of a SliceGraph against its cleaned image, the groups from junctions on each in its slice_<group>.

    corners     no corner of four boundaries
    junctions   three distinct grains, which are the grains of the cells around its corner; every junction corner
                of the image in one junction; raw position at the corner, refined position within MAX_SHIFT of it;
                three edges, one for every pair of its grains
    edges       two different junctions; a path of cell sides from a corner of one to a corner of the other with
                the edge's two grains on its sides; length_path, length and vector as defined in network_types
    coverage    every boundary cell side of the image lies on exactly one edge or around a grain without junctions
    grains      the ids of the image; area = cells; one 4-connected piece; neighbours = the ids sharing a cell side;
                junctions and edges one closed cycle through all its edges, whose vectors sum to zero; centroid as
                defined in network_types
    network     2 E = 3 V, Euler count, the report's counts, the valid flag
    """
    found = Found()
    S, periodic = graph.cleaned, graph.periodic
    blocks = corner_blocks(S, periodic)
    found.add('corner of four boundaries', (corner_degree(blocks) == 4) & (blocks.min(-1) >= 0),
              lambda i, j: f'corner ({i}, {j})')
    beyond = roll(S, -1, 0, periodic), roll(S, -1, 1, periodic)                     # the cell below, the cell to the right
    is_side = np.stack([(S != other) & (other >= 0) for other in beyond])           # a boundary between the two
    owner = slice_junctions(graph, found, blocks)
    used, around = slice_edges(graph, found, owner)
    slice_coverage(graph, found, used, beyond, is_side)
    slice_grains(graph, found, around, beyond, is_side)
    slice_network(graph, found)
    return found.lines()


# ----------------------------------------------------------------------------------------------- one trajectory

def grain_rows(gids, ids):
    """The row in gids of every id of `ids` (any shape), -1 where it is not a grain."""
    order = np.argsort(gids)
    i = np.searchsorted(gids[order], ids).clip(max=len(gids) - 1)
    return np.where(gids[order][i] == ids, order[i], -1)


class Layers:
    """A Trajectory with the lookups its checks share."""

    def __init__(self, traj):
        self.traj = traj
        K, G, J = self.K, self.G, self.J = len(traj.valid), len(traj.gids), traj.track.shape[1]
        self.occupied, self.alive = traj.occupied(), traj.alive()                     # (K, J) slots, (K, G) grains
        self.edge_layer = np.repeat(np.arange(K), np.diff(traj.edge_offsets))         # (E,) layer of every edge row
        self.edge_ends = traj.edge_slots.clip(0, max(J - 1, 0))                       # (E, 2) edge_slots, safe to index with
        self.triple_rows = grain_rows(traj.gids, traj.triple)                         # (K, J, 3), -1: no grain
        self.pair_rows = grain_rows(traj.gids, traj.edge_pair)                        # (E, 2), -1: no grain
        a, b = np.where(self.pair_rows >= 0, self.pair_rows, G).T                     # the wall as G
        self.n_pairs = (G + 1) ** 2
        self.pair_code = a * (G + 1) + b                                              # (E,) the two grains as one number
        self.pair_key = self.edge_layer * self.n_pairs + self.pair_code               # (E,) with the layer
        self.slot_key = self.edge_ends.min(1) * J + self.edge_ends.max(1)             # (E,) the two slots as one number
        self.has_edge = np.zeros((K, G), bool)                                        # (K, G) the grain is in the pair of an edge
        for rows in self.pair_rows.T:
            self.has_edge[self.edge_layer[rows >= 0], rows[rows >= 0]] = True
        self.lone = self.alive & ~self.has_edge                                       # (K, G) grains without junctions
        # the wall: the smallest id in the triples that is no grain; None on a periodic stack or when there is none
        foreign = np.unique(traj.triple[self.occupied[..., None] & (self.triple_rows < 0)])
        self.wall = int(foreign[0]) if len(foreign) and not all(traj.periodic) else None

    def at_grain(self, k, r):
        return f'layer {k} grain {self.traj.gids[r]}'

    def at_edge(self, e):
        k = self.edge_layer[e]
        return f'layer {k} edge {e - self.traj.edge_offsets[k]}'

    def alive_or_wall(self, k, rows):
        """Grain rows (-1: the wall) have cells in layer k."""
        return np.where(rows >= 0, self.alive[k, rows.clip(0)], True)


def shape_violations(traj):
    """What keeps the arrays of a Trajectory from being checked ([] when nothing)."""
    K, G, J, E = len(traj.valid), len(traj.gids), np.shape(traj.track)[-1], len(traj.edge_slots)
    shapes = dict(report=(K, len(REPORT_KEYS)), theta=(G, 2), area=(K, G), centroid=(K, G, 2), n_sides=(K, G),
                  pos=(K, J, 2), pos_raw=(K, J, 2), triple=(K, J, 3), track=(K, J), edge_offsets=(K + 1,),
                  edge_slots=(E, 2), edge_pair=(E, 2), edge_len_path=(E,), edge_vector=(E, 2))
    if traj.pos_smooth is not None:
        shapes['pos_smooth'] = (K, J, 2)
    wrong = [name for name, shape in shapes.items() if np.shape(getattr(traj, name)) != shape]
    if wrong:
        return [f'array shapes: {len(wrong)} (first: {wrong[0]})']
    offsets = traj.edge_offsets
    if K == 0 or G == 0 or offsets[0] != 0 or offsets[-1] != E or (np.diff(offsets) < 0).any():
        return ['edge offsets or empty trajectory: 1']
    if len(np.unique(traj.gids)) != G:
        return ['grain id twice in gids: 1']
    return []


def check_slots(layers, found):
    """Empty slots are empty; occupied slots hold three distinct grains with cells and a position in the slice."""
    traj, occupied, triple = layers.traj, layers.occupied, layers.traj.triple
    blank = (triple == -1).all(-1) & np.isnan(traj.pos).all(-1) & np.isnan(traj.pos_raw).all(-1)
    found.add('empty slot with a triple or a position', ~occupied & ~blank, at_slot)
    found.add('junction without three distinct sorted grains',
              occupied & ~((triple[..., 0] >= 0) & (triple[..., 0] < triple[..., 1]) & (triple[..., 1] < triple[..., 2])), at_slot)
    known = (layers.triple_rows >= 0) | (triple == layers.wall if layers.wall is not None else False)
    found.add('junction of an id that is no grain', (occupied[..., None] & ~known).any(-1), at_slot)
    dead = ~layers.alive_or_wall(np.arange(layers.K)[:, None, None], layers.triple_rows)      # (K, J, 3)
    found.add('junction of a grain without cells', occupied & dead.any(-1), at_slot)
    found.add('junction position outside the slice',
              occupied & ~(inside(traj.pos, traj.shape) & inside(traj.pos_raw, traj.shape)), at_slot)
    found.add('junction position far from its corner',
              occupied & apart(traj.pos, traj.pos_raw, traj.shape, traj.periodic, MAX_SHIFT + TOL), at_slot)
    if traj.pos_smooth is not None:
        found.add('smoothed position missing or outside the slice', occupied & ~inside(traj.pos_smooth, traj.shape), at_slot)
        found.add('smoothed position in an empty slot', ~occupied & ~np.isnan(traj.pos_smooth).all(-1), at_slot)


def check_tracks(layers, found):
    """A track id is one junction: one slot, consecutive layers, at most one grain of its triple changed per layer."""
    traj, occupied = layers.traj, layers.occupied
    ordered = np.sort(traj.track, 1)
    found.add('track id twice in a layer', (ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0),
              lambda k, j: f'layer {k} track {ordered[k, j + 1]}')
    kk, jj = np.nonzero(occupied)
    track = traj.track[kk, jj]
    order = np.lexsort((kk, track))
    track, kk, jj = track[order], kk[order], jj[order]
    found.add('track not in one slot over consecutive layers',
              (track[1:] == track[:-1]) & ((jj[1:] != jj[:-1]) | (kk[1:] != kk[:-1] + 1)),
              lambda i: f'track {track[i + 1]}, layer {kk[i + 1]}')
    carried = occupied[1:] & (traj.track[1:] == traj.track[:-1])
    shared = (traj.triple[1:, :, :, None] == traj.triple[:-1, :, None, :]).sum((-1, -2))
    found.add('track changes more than one grain in a layer', carried & (shared < 2), lambda k, j: at_slot(k + 1, j))


def check_edges(layers, found):
    """Every edge joins two different occupied slots, by a vector that is the difference of their positions up to
    whole boxes, and separates two grains that meet at both. Returns
    (ok: the edges that do, place (E, end, grain of the pair): where that grain stands in the triple of that end)."""
    traj, at, edge_layer = layers.traj, layers.at_edge, layers.edge_layer
    ends, pair = layers.edge_ends, traj.edge_pair
    in_range = (ends == traj.edge_slots).all(1)                                       # edge_ends is edge_slots where in range
    found.add('edge slot out of range', ~in_range, at)
    both_occupied = in_range & layers.occupied[edge_layer[:, None], ends].all(1)
    found.add('edge at an empty slot', in_range & ~both_occupied, at)
    found.add('edge from a junction to itself', in_range & (ends[:, 0] == ends[:, 1]), at)
    found.add('edge pair not two sorted grains', ~(pair[:, 0] < pair[:, 1]), at)
    whole = (traj.edge_len_path >= 1) & (traj.edge_len_path == np.round(traj.edge_len_path))
    found.add('edge length not a whole number of cell sides', ~whole, at)
    between = traj.pos[edge_layer, ends[:, 1]] - traj.pos[edge_layer, ends[:, 0]]
    found.add('edge vector differs from its junctions',
              both_occupied & differ(traj.edge_vector, image_near(between, traj.edge_vector, traj.shape, traj.periodic)).any(1), at)
    same = traj.triple[edge_layer[:, None], ends][:, :, :, None] == pair[:, None, None, :]     # (E, end, triple member, pair grain)
    meet = same.any(2).all((1, 2))
    found.add('edge between grains that do not meet at its junctions', both_occupied & ~meet, at)
    ok = both_occupied & meet & (pair[:, 0] < pair[:, 1]) & (ends[:, 0] != ends[:, 1])
    return ok, same.argmax(2)


def network_counts(layers, ok, place):
    """Per layer, what slice_graph.validate asks of a network, counted over the edges `ok` (check_edges).
    Returns (flags, degree, per_pair, pieces).

    flags      name -> (K,) bool: degree (every junction has three edges), pairs (one for every pair of its grains),
               cycles (the edges of every grain are one closed cycle), euler
    degree     (K, J) edges at every slot
    per_pair   (K, J, 3) edges at the slot that separate the two grains of its triple other than this one
    pieces     (K, G) connected pieces of the boundary of every grain
    """
    traj, K, J, G = layers.traj, layers.K, layers.J, layers.G
    ends, edge_layer = layers.edge_ends[ok], layers.edge_layer[ok]
    node = edge_layer[:, None] * J + ends                                             # (E, end)
    degree = np.bincount(node.ravel(), minlength=K * J).reshape(K, J)
    opposite = 3 - place[ok].sum(2)                                                   # the triple member not in the pair
    per_pair = np.bincount((node * 3 + opposite).ravel(), minlength=K * J * 3).reshape(K, J, 3)
    # a grain's boundary: the graph on (junction, grain) with one link per edge and grain of its pair
    grain_corner = node[:, :, None] * 3 + place[ok]                                   # (E, end, pair grain)
    N = K * J * 3
    links = sparse.coo_matrix((np.ones(2 * len(ends), bool), (grain_corner[:, 0].ravel(), grain_corner[:, 1].ravel())),
                              shape=(N, N))
    label = graph_components(links, directed=False)[1].reshape(K, J, 3)
    held = layers.occupied[..., None] & (layers.triple_rows >= 0)
    grain = (np.arange(K)[:, None, None] * G + layers.triple_rows)[held]
    pieces = np.bincount(np.unique(grain * N + label[held]) // N, minlength=K * G).reshape(K, G)
    V, E, F = layers.occupied.sum(1), np.diff(traj.edge_offsets), (layers.alive & layers.has_edge).sum(1)
    flags = dict(degree=((degree == 3) | ~layers.occupied).all(1) & (2 * E == 3 * V),
                 pairs=(per_pair == layers.occupied[..., None]).all((1, 2)),
                 cycles=(pieces <= 1).all(1),
                 euler=euler_ok(V, E, F, traj.periodic))
    return flags, degree, per_pair, pieces


def check_network(layers, found, ok, place, view):
    """The valid layers are trivalent networks of closed polygons, and the invalid ones are not, except those a
    view marks as beyond what it represents. ok, place: as check_edges returns them."""
    traj, occupied = layers.traj, layers.occupied
    flags, degree, per_pair, pieces = network_counts(layers, ok, place)
    valid = traj.valid[:, None]
    found.add('junction degree not 3', valid & occupied & (degree != 3), at_slot)
    found.add('junction without one edge per pair of its grains',
              valid & occupied & (degree == 3) & (per_pair != 1).any(-1), at_slot)
    found.add('grain boundary not one closed cycle', valid & (pieces > 1), layers.at_grain)
    found.add('Euler count', traj.valid & ~flags['euler'], at_layer)
    if not view:
        found.add('layer marked invalid with a sound network', ~traj.valid & np.all(list(flags.values()), 0), at_layer)


def check_grains(layers, found):
    """Areas fill the slice; absent grains carry nothing; the centroid of a grain lies in the slice."""
    traj, alive, at = layers.traj, layers.alive, layers.at_grain
    H, W = traj.shape
    cells = (H - 2 * (not traj.periodic[1])) * (W - 2 * (not traj.periodic[0]))       # without the wall
    found.add('grain areas do not fill the slice', (traj.area.sum(1) != cells) | (traj.area < 0).any(1), at_layer)
    found.add('absent grain with sides or a centroid', ~alive & ((traj.n_sides != 0) | ~np.isnan(traj.centroid).all(-1)), at)
    found.add('grain centroid outside the slice', alive & ~inside(traj.centroid, traj.shape), at)


def check_sides(layers, found):
    """n_sides of a grain counts its neighbours across the edges and the grains without junctions that touch it."""
    traj, alive, lone = layers.traj, layers.alive, layers.lone
    K, G = layers.K, layers.G
    once = np.unique(layers.pair_key, return_index=True)[1]                           # one edge of every pair of a layer
    k, pair = layers.edge_layer[once], layers.pair_rows[once]

    def neighbours(side):
        """(K, G) the pairs of the layer that hold the grain on this side."""
        is_grain = pair[:, side] >= 0                                                 # not the wall
        return np.bincount(k[is_grain] * G + pair[is_grain, side], minlength=K * G).reshape(K, G)

    # a grain without junctions is one more side of every grain it touches, and they are its sides
    extra = np.where(alive, traj.n_sides - neighbours(0) - neighbours(1), 0)          # sides that no edge accounts for
    hosts, guests = np.where(lone, 0, extra).sum(1), np.where(lone, traj.n_sides, 0).sum(1)
    kind = 'side count differs from the neighbours across the edges'
    found.add(kind, extra < 0, layers.at_grain)
    # a side between a grain with edges and one without counts once among the hosts and once among the guests,
    # a side between two grains without edges twice among the guests
    found.add(kind, (hosts > guests) | ((guests - hosts) % 2 == 1), at_layer)


def boundary_rings(layers, k):
    """The closed boundary walks of the grains of layer k: (grain row, closure (2,), centre (2,)) of every walk.
    closure is the sum of the edge vectors around it; centre the mean of its junctions, every junction along the
    edge from the one before it."""
    traj = layers.traj
    here = traj.edges_of(k)
    edge, grain, backwards, start = side_walks(layers.edge_ends[here], layers.pair_rows[here], layers.J)
    origin = traj.pos[k, layers.edge_ends[here][edge, backwards]]                     # the junction every side starts at
    vector = traj.edge_vector[here][edge] * (1 - 2 * backwards)[:, None]              # and the way to the next one
    step = np.roll(vector, 1, 0)                                                      # the way to it from the one before
    step[start] = 0
    count = np.diff(np.r_[start, len(edge)])
    first = np.repeat(start, count)
    along = np.cumsum(step, 0)
    centre = np.add.reduceat(origin[first] + along - along[first], start) / count[:, None]
    return grain[start], np.add.reduceat(vector, start), centre


def check_centroids(layers, found):
    """In valid layers the edge vectors around a grain sum to zero and its centroid is the mean of the polygon's
    junctions along them."""
    traj = layers.traj
    H, W = traj.shape
    mean = np.full((layers.K, layers.G, 2), np.nan)
    for k in np.flatnonzero(traj.valid):
        grain, closure, centre = boundary_rings(layers, k)
        found.add('grain boundary does not close in the plane', differ(closure, 0).any(1),
                  lambda i: layers.at_grain(k, grain[i]))
        mean[k, grain] = centre
    for axis, (size, wraps) in enumerate(zip((W, H), traj.periodic)):
        if wraps:
            mean[..., axis] %= size
    found.add('grain centroid differs from its junctions',
              traj.valid[:, None] & layers.has_edge & layers.alive & apart(traj.centroid, mean, traj.shape, traj.periodic),
              layers.at_grain)


def check_report(layers, found):
    """The per-layer counts of the report are those of the arrays."""
    traj, occupied, alive = layers.traj, layers.occupied, layers.alive
    kk, jj = np.nonzero(occupied)
    # every triple of a layer once, with its first junction and the number of junctions that hold it
    _, first, holders = np.unique(np.column_stack([kk, traj.triple[kk, jj]]), axis=0, return_index=True, return_counts=True)
    counts = dict(junctions=occupied.sum(1), edges=np.diff(traj.edge_offsets), grains=alive.sum(1),
                  lenses=(alive & (traj.n_sides == 2)).sum(1), enclosed=layers.lone.sum(1),
                  duplicate_triples=np.bincount(kk[first[holders > 1]], minlength=layers.K))
    for key, count in counts.items():
        found.add(f'report {key} differs from the arrays', traj.report[:, REPORT_KEYS.index(key)] != count, at_layer)


def event_rows(events):
    """Events as tuples (kind, k, grain, pair_old, pair_new, slots, n) of plain values."""
    return [(str(e['kind']), int(e['k']), int(e['grain']), *e['pair_old'].tolist(), *e['pair_new'].tolist(),
             *e['slots'].tolist(), int(e['n'])) for e in events]


def implied_grain_events(layers):
    """The eliminate, appear, two_sided and enclosed events that the arrays imply, as event_rows."""
    alive, sides, gids = layers.alive, layers.traj.n_sides, layers.traj.gids.tolist()
    row = lambda kind, k, r, n: (kind, int(k), gids[r], *NONE2, *NONE2, *NONE2, int(n))
    rows = [row('eliminate', k + 1, r, sides[k, r]) for k, r in np.argwhere(alive[:-1] & ~alive[1:])]
    rows += [row('appear', k + 1, r, sides[k + 1, r]) for k, r in np.argwhere(~alive[:-1] & alive[1:])]
    before = np.vstack([np.zeros_like(sides[:1]), sides[:-1]])
    for n, kind in ((2, 'two_sided'), (1, 'enclosed')):
        rows += [row(kind, k, r, n) for k, r in np.argwhere((sides == n) & (before != n) & alive)]
    return rows


def implied_switches(layers):
    """The switch events that the arrays imply, as event_rows: an edge of layer k - 1 whose pair has no edge in
    layer k while both grains still have cells."""
    traj, K, J = layers.traj, layers.K, layers.J
    edge_layer = layers.edge_layer
    after = (edge_layer + 1).clip(max=K - 1)
    still = lambda side: layers.alive_or_wall(after, layers.pair_rows[:, side])
    lost = (edge_layer < K - 1) & ~np.isin(layers.pair_key + layers.n_pairs, layers.pair_key) & still(0) & still(1)
    joining = edge_layer * J ** 2 + layers.slot_key                                   # (layer, the two slots) of every edge
    order = np.argsort(joining, kind='stable')
    joining = joining[order]
    rows = []
    for e in np.flatnonzero(lost).tolist():
        k = int(edge_layer[e]) + 1
        p, q = layers.edge_ends[e].tolist()
        old = tuple(traj.edge_pair[e].tolist())
        four = set(traj.triple[k - 1, p].tolist()) | set(traj.triple[k - 1, q].tolist())
        opened = tuple(sorted(four - set(old)))                                       # the pair of a clean switch
        key = k * J ** 2 + min(p, q) * J + max(p, q)
        lo, hi = np.searchsorted(joining, [key, key + 1])
        joined = {tuple(pair) for pair in traj.edge_pair[order[lo:hi]].tolist()}      # the pairs joining p and q in layer k
        rows.append(('switch', k, -1, *old, *(opened if opened in joined else NONE2), p, q, -1))
    return rows


def check_events(layers, found):
    """The recorded events are exactly those the arrays imply (definitions in stack_tracking)."""
    stored = Counter(event_rows(layers.traj.events))
    implied = Counter(implied_grain_events(layers) + implied_switches(layers))
    for name, extra in (('missing', implied - stored), ('unfounded', stored - implied)):
        for kind, k, grain, *_, p, q, _ in sorted(extra.elements()):
            place = f'slots {p}, {q}' if kind == 'switch' else f'grain {grain}'
            found.add(f'{kind} event {name}', True, f'layer {k} {place}')


def check_view(layers, found):
    """What GrainGNN represents: in valid layers every grain has at least three sides and none comes back."""
    traj, alive = layers.traj, layers.alive
    valid = traj.valid[:, None]
    found.add('view: grain with fewer than three sides', valid & alive & (traj.n_sides < 3), layers.at_grain)
    found.add('view: grain present after being absent', valid[1:] & alive[1:] & ~alive[:-1],
              lambda k, r: layers.at_grain(k + 1, r))


def check_trajectory(traj, view=True):
    """Violations among the arrays of a Trajectory, each group in its check_<group>.

    slots       empty slots hold nothing; a junction has three distinct grains with cells in its layer, positions in
                the slice and the refined one within MAX_SHIFT of the raw one
    tracks      a track id is unique in a layer, keeps one slot over consecutive layers and changes at most one grain
                of its triple per layer
    edges       an edge joins two different junctions of its layer and separates two grains that meet at both; its
                vector is the difference of their positions up to whole boxes
    network     in valid layers: three edges per junction, one for every pair of its grains; the edges of every grain
                form one closed cycle; Euler count (0 on the torus, 2 on a walled disk); a layer marked invalid fails
                one of these
    grains      areas fill the slice; absent grains carry nothing; centroids lie in the slice
    sides       n_sides counts the neighbours across the edges (and the grains without junctions inside)
    centroids   in valid layers the edge vectors around a grain sum to zero and its centroid is the mean of the
                polygon's junctions along them
    report      junctions, edges, grains, lenses, enclosed, duplicate_triples as counted from the arrays
    events      exactly those implied by the arrays (definitions in stack_tracking)
    view        what GrainGNN represents: in valid layers every grain has at least three sides and none comes back;
                a layer may be invalid with a sound network (beyond the view)
    """
    wrong = shape_violations(traj)
    if wrong:
        return wrong
    found, layers = Found(), Layers(traj)
    check_slots(layers, found)
    check_tracks(layers, found)
    ok, place = check_edges(layers, found)
    check_network(layers, found, ok, place, view)
    check_grains(layers, found)
    check_sides(layers, found)
    check_centroids(layers, found)
    check_report(layers, found)
    check_events(layers, found)
    if view:
        check_view(layers, found)
    return found.lines()


# ------------------------------------------------------------------------------------------------------ one run

def check_run(raw, view):
    """Violations of an extracted run: the slice graphs of its view (graingnn_view.View), the graph before the view
    and the run graph."""
    return ([f'layer {k}: {line}' for k, graph in enumerate(view.graphs) if graph.valid for line in check_slice(graph)]
            + [f'graph before the view: {line}' for line in check_trajectory(raw, view=False)] + check_trajectory(view.traj))


# ---------------------------------------------------------------------------------------------------- samples

GRAIN_STATE = ['x', 'y', 'area', 'cosx', 'sinx', 'cosz', 'sinz', 'darea']     # grain features of the group grains; z and span: heights


def layout_violation(s, layers):
    """What keeps a sample from being compared with the trajectory ('' when nothing)."""
    G, J = layers.G, layers.J
    try:
        k = int(s.physical_params['height'])
        if not 0 <= k < layers.K:
            return 'without a layer of the stack'
        if not (int(s.span) > 0 and s.targets_scaling['grain'] > 0 and s.targets_scaling['joint'] > 0):
            return 'span or target scaling'
        E = int(layers.traj.edge_offsets[k + 1] - layers.traj.edge_offsets[k])
        grain_names, joint_names = list(s.features['grain']), list(s.features['joint'])
        if (not set(GRAIN_STATE + ['z', 'span']) <= set(grain_names) or joint_names[:3] != ['x', 'y', 'z']
                or joint_names[-3:] != ['span', 'dx', 'dy']):
            return 'feature names'
        feature, target, mask, index, weight = s.feature_dicts, s.target_dicts, s.mask, s.edge_index_dicts, s.edge_weight_dicts
        shapes = [(feature['grain'], (G, len(grain_names))), (feature['joint'], (J, len(joint_names))),
                  (target['grain'], (G, 1)), (target['joint'], (J, 2)),
                  (target['grain_event'], (G,)), (target['edge_event'], (2 * E,)), (target['edge'], (2 * E,)),
                  (mask['grain'], (G, 1)), (mask['joint'], (J, 1)), (mask['edge'], (2 * E,)), (s.gids, (G,)),
                  (index[CONNECT], (2, 2 * E)), (weight[CONNECT], (2 * E, 1))]
        for kind in (PUSH, PULL):
            n_edges = np.shape(index[kind])[-1]
            shapes += [(index[kind], (2, n_edges)), (weight[kind], (n_edges, 1))]
        if any(np.shape(array) != shape for array, shape in shapes):
            return 'array shapes'
        nodes = dict(grain=G, joint=J)
        for (src, _, dst), rows in index.items():
            if rows.size and (rows.min() < 0 or rows[0].max() >= nodes[src] or rows[1].max() >= nodes[dst]):
                return 'edge index outside the nodes'
    except (KeyError, ValueError, AttributeError, IndexError, TypeError):
        return 'layout incomplete'
    return ''


def run_features(s):
    """The run parameters on the junctions of a sample, as its first junction has them."""
    joint = s.feature_dicts['joint']                                                  # x, y, z, run parameters, span, dx, dy
    return joint[0, 3:-3] if len(joint) else np.zeros(joint.shape[1] - 6)


def edge_lengths(layers, k, positions):
    """Straight length of every edge of layer k along its vector, between positions[k] in the unit square."""
    traj = layers.traj
    here = traj.edges_of(k)
    a, b = layers.edge_ends[here].T
    between = image_near(positions[k, b] - positions[k, a], traj.edge_vector[here] / traj.shape[::-1], (1, 1), traj.periodic)
    return np.hypot(*between.T)


def expected_edges(layers, k, n, stays, positions):
    """The edges of layer k with the labels of layer n, one direction, by the rules of samples.py:
    (slots (E, 2), length, event, length change, mask)."""
    traj = layers.traj
    here, later = traj.edges_of(k), traj.edges_of(n)
    slots = layers.edge_ends[here]
    ends_k, ends_n = layers.slot_key[here], layers.slot_key[later]                    # the two slots of every edge as one number
    edge_k = ends_k * layers.n_pairs + layers.pair_code[here]                         # and with its two grains
    edge_n = ends_n * layers.n_pairs + layers.pair_code[later]
    kept = stays[slots].all(1) & np.isin(ends_k, ends_n)
    both_alive = layers.alive_or_wall(n, layers.pair_rows[here, 0]) & layers.alive_or_wall(n, layers.pair_rows[here, 1])
    switched = kept & ~np.isin(edge_k, edge_n) & both_alive
    # the length at n: of the edge joining the two slots between the same grains, else of the shortest joining them
    shortest, of_grains = {}, {}
    lengths_n = edge_lengths(layers, n, positions).tolist()
    for length, ends, edge in sorted(zip(lengths_n, ends_n.tolist(), edge_n.tolist()), reverse=True):
        shortest[ends] = of_grains[edge] = length                                     # longest first: the shortest stays
    length = edge_lengths(layers, k, positions)
    length_n = np.array([of_grains.get(edge, shortest.get(ends, 0.0)) for ends, edge in zip(ends_k.tolist(), edge_k.tolist())])
    change = np.where(kept, np.where(switched, -length_n, length_n) - length, 0.0)
    event = np.where(kept, switched.astype(int), NO_EDGE)
    return slots, length, event, change, kept.astype(int)


def check_sample(layers, found, s, at, positions, z_range_um):
    """One sample against the layers k, n = k + span and p = k - span of the trajectory, in the groups of
    check_samples from `layers` on.

    at          the place of the sample, for its violations
    positions   (K, J, 2) the junction positions it was cut from, in the unit square
    """
    traj, G, J = layers.traj, layers.G, layers.J
    k, span = int(s.physical_params['height']), int(s.span)
    n, p = k + span, k - span
    grain_f, joint_f, grain_names = s.feature_dicts['grain'], s.feature_dicts['joint'], list(s.features['grain'])
    target, mask, index, weight = s.target_dicts, s.mask, s.edge_index_dicts, s.edge_weight_dicts
    grain_scale, joint_scale = s.targets_scaling['grain'], s.targets_scaling['joint']
    col = lambda name: grain_f[:, grain_names.index(name)]         # grain columns by name; joint columns as in run_features
    of_grain = lambda r: f'{at} grain {traj.gids[r]}'
    of_slot = lambda j: f'{at} slot {j}'

    # layers
    if n >= layers.K:
        found.add('sample layers outside the stack', True, at)
        return
    found.add('sample at an invalid layer', not (traj.valid[k] and traj.valid[n] and (p < 0 or traj.valid[p])), at)
    arrays = [grain_f, joint_f, *target.values(), *mask.values(), *weight.values()]
    found.add('value not finite', sum(int((~np.isfinite(np.asarray(a, float))).sum()) for a in arrays), at)

    # heights: z = k dz / range and span = span dz / range in every row of both node types
    z, span_f, params = col('z')[0], col('span')[0], run_features(s)
    uniform = [(col('z'), z), (joint_f[:, 2], z), (col('span'), span_f), (joint_f[:, -3], span_f), (joint_f[:, 3:-3], params)]
    found.add('height or run parameter differs between rows', sum(int(differ(a, b).sum()) for a, b in uniform), at)
    scale = traj.dz / z_range_um if z_range_um else span_f / span
    found.add('z or span feature differs from the layer and the span',
              differ(z, k * scale) | differ(span_f, span * scale) | ~(span_f > 0), at)

    # grains
    H, W = traj.shape
    area, centroid = traj.area / float(H * W), traj.centroid / np.array([W, H], float)
    alive, live = layers.alive, layers.alive[k]
    cos_sin = [fn(traj.theta[:, i]) for i in (0, 1) for fn in (np.cos, np.sin)]       # cosx, sinx, cosz, sinz
    darea = grain_scale * (area[k] - area[p]) if p >= 0 else np.zeros(G)
    state = np.column_stack([np.where(live[:, None], centroid[k], 0), area[k],
                             np.nan_to_num(np.column_stack(cos_sin)) * live[:, None], darea])
    found.add('grain features differ from the trajectory',
              differ(np.column_stack([col(name) for name in GRAIN_STATE]), state).any(1), of_grain)
    found.add('grain target differs from the trajectory',
              differ(target['grain'][:, 0], grain_scale * (area[n] - area[k])), of_grain)
    found.add('grain event differs from the trajectory', np.asarray(target['grain_event']) != (live & ~alive[n]), of_grain)
    found.add('grain mask differs from the trajectory', np.asarray(mask['grain'])[:, 0] != live, of_grain)

    # junctions
    occupied, track, here = layers.occupied, traj.track, layers.occupied[k]
    found.add('junction position differs from the trajectory',
              differ(joint_f[:, :2], np.where(here[:, None], positions[k], 0)).any(1), of_slot)
    history = np.zeros((J, 2))
    if p >= 0:
        was = here & occupied[p] & (track[k] == track[p])
        history[was] = joint_scale * unit_delta(positions[k, was], positions[p, was], traj.periodic)
    found.add('junction history differs from the trajectory', differ(joint_f[:, -2:], history).any(1), of_slot)
    stays = here & occupied[n] & (track[k] == track[n])
    move = np.zeros((J, 2))
    move[stays] = joint_scale * unit_delta(positions[n, stays], positions[k, stays], traj.periodic)
    move[here & ~stays] = -joint_scale * positions[k, here & ~stays]                  # gone at n: as samples.joint_targets
    found.add('junction target differs from the trajectory', differ(target['joint'], move).any(1), of_slot)
    found.add('junction mask differs from the trajectory',
              np.asarray(mask['joint'])[:, 0] != (stays & (traj.triple[k] == traj.triple[n]).all(1)), of_slot)

    # edges: between junctions, both directions
    slots, length, event, change, kept = expected_edges(layers, k, n, stays, positions)
    both = lambda x: np.concatenate([x, x])
    of_edge = lambda i: f'{at} edge {i % max(len(slots), 1)}'
    found.add('edges differ from the trajectory', (index[CONNECT] != np.hstack([slots.T, slots.T[::-1]])).any(0), of_edge)
    found.add('edge length differs from the trajectory', differ(weight[CONNECT][:, 0], both(length)), of_edge)
    found.add('edge event differs from the trajectory', np.asarray(target['edge_event']) != both(event), of_edge)
    edge_target = 0.5 * joint_scale * change                                          # scaled as samples.edge_labels
    found.add('edge target differs from the trajectory', differ(target['edge'], both(edge_target)), of_edge)
    found.add('edge mask differs from the trajectory', np.asarray(mask['edge']) != both(kept), of_edge)
    found.add('edge mask differs from the edge event',
              np.asarray(mask['edge']) != (np.asarray(target['edge_event']) >= 0), of_edge)
    found.add('edge list differs from the edges', getattr(s, 'edges', None) != index[CONNECT].T.tolist(), at)

    # push/pull: grains to junctions and back
    junctions = np.flatnonzero(here)
    push = np.vstack([layers.triple_rows[k, junctions].ravel(), np.repeat(junctions, 3)])
    if index[PUSH].shape != push.shape or (index[PUSH] != push).any():
        found.add('push edges are not the three grains of every junction', True, at)
    else:
        dist = np.hypot(*unit_delta(positions[k, push[1]], centroid[k, push[0]], traj.periodic).T)
        found.add('push weight differs from the trajectory', differ(weight[PUSH][:, 0], dist), lambda i: of_slot(push[1, i]))
    found.add('pull edges are not the push edges reversed', index[PULL].shape != index[PUSH].shape
              or (index[PULL] != index[PUSH][::-1]).any() or differ(weight[PULL], weight[PUSH]).any(), at)
    vertex2joint = {int(j): tuple(int(r) + 1 for r in layers.triple_rows[k, j]) for j in junctions}     # sample grain ids: row + 1
    found.add('vertex2joint differs from the trajectory', getattr(s, 'vertex2joint', None) != vertex2joint, at)
    found.add('gids differ from the trajectory', not np.array_equal(s.gids, traj.gids), at)


def check_samples(samples, traj, z_range_um=None):
    """Violations of samples (extract.samples layout) against the Trajectory they were cut from.

    layout      feature and target names, array shapes, edge indices inside the node counts
    layers      k = physical_params['height'], k + span and the history layer k - span are valid layers; finite values
    heights     z and span as fractions of one height (z_range_um when given); z, span and the run parameters equal
                in all rows, the run parameters in all samples
    grains      state of layer k and the change over the previous span; target, event and mask from layer k + span
    junctions   position and the displacement over the previous span; target and mask from layer k + span
    edges       the edges of layer k in both directions; length, event, target and mask by the rules of samples.py
    push/pull   three push edges per junction from its triple, pull = push reversed, weights = distances in the unit
                square; vertex2joint and gids
    The junction positions are pos_smooth or pos, whichever more samples reproduce.
    """
    wrong = shape_violations(traj)
    if wrong:
        return wrong
    found, layers = Found(), Layers(traj)
    sound = []                                                     # (sample, its layer, its place) where the layout is right
    for i, s in enumerate(samples):
        why = layout_violation(s, layers)
        if why:
            found.add(f'sample {why}', True, f'sample {i}')
        else:
            k = int(s.physical_params['height'])
            sound.append((s, k, f'sample {i} (layer {k})'))

    def reproduced(positions):
        """The number of samples whose junction positions are those of `positions`."""
        here = layers.occupied
        return sum(not differ(s.feature_dicts['joint'][here[k], :2], positions[k, here[k]]).any() for s, k, _ in sound)

    size = np.array([traj.shape[1], traj.shape[0]], float)
    positions = max((pos / size for pos in (traj.pos_smooth, traj.pos) if pos is not None), key=reproduced)
    run = None
    for s, k, at in sound:
        check_sample(layers, found, s, at, positions, z_range_um)
        params = run_features(s)
        run = params if run is None else run
        found.add('run parameter differs between samples', len(params) != len(run) or differ(params, run).any(), at)
    return found.lines()

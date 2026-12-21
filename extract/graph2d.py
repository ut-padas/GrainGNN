"""The 2D graph: the grain-boundary network of a 2D grain-id image.

build_graph2d(S) runs, in order:
  cleanup      voxel_cleanup.remove_islands and voxel_cleanup.split_bad_corners (reported, never silent)
  junctions    boundary_tracing.find_junctions: one junction per junction corner, traced edges
  positions    refine_junctions: intersect lines fitted to the start of the incident boundary paths
  grains       build_grains: polygon cycle, area (voxels), centroid (mean of junction positions), neighbours
  validation   every junction degree 3, every grain one closed cycle, Euler characteristic of the domain
Coordinates are voxels: x along columns, y along rows; corner (i, j) is at (x, y) = (j + 0.5, i + 0.5).
Grain ids must be >= 0. For a non-periodic axis pass wall_id: the image is padded by one voxel of that id, all
positions refer to the padded image, and the wall appears as a neighbour of the grains touching it, not as a grain.
Two-sided grains (two junctions joined by two edges) and enclosed grains (one neighbour, no junctions) are
legal states of a shrinking grain and are reported, not rejected.
"""
from collections import defaultdict, Counter
from dataclasses import dataclass
from typing import NamedTuple
import numpy as np
from .periodic_grid import roll, wrap_delta, image_near, offset
from .voxel_cleanup import remove_islands, split_bad_corners
from .boundary_tracing import find_junctions

FIT_LEN = 8             # corners of a path fitted at each of its ends
MAX_SHIFT = 2.0         # voxels a junction may move from its corner
MAX_CONDITION = 1e6     # condition number above which the fitted lines of a junction count as parallel


@dataclass
class Junction:
    """A grid corner where three grains meet."""
    jid: int
    triple: tuple                # the grain ids meeting here (sorted): three; four at a corner of four ids without cleanup
    pos: np.ndarray              # (x, y), refined by the line fit
    pos_corner: np.ndarray       # (x, y) of the corner
    corner: tuple                # the grid corner (i, j)
    edges: list                  # ids of its edges, ascending; an edge from the junction to itself twice


@dataclass
class Edge:
    """One grain boundary between two junctions. Two junctions may share several edges (a two-sided grain).
    vector and length go to the periodic image of j2 that the path reaches, the nearest one or not."""
    eid: int
    j1: int
    j2: int
    pair: tuple                  # the two grains this boundary separates (sorted)
    path: np.ndarray             # corner points (x, y) along the boundary, j1 -> j2, unwrapped relative to j1
    vector: tuple                # (x, y) from the position of j1 to that of j2
    length_path: float           # along the voxel boundary (voxels)
    length: float                # of the chord between the corner positions of j1 and j2 (voxels); not |vector|


@dataclass
class Grain:
    """One grain of the layer as a polygon: junctions and edges in cyclic order, area and centroid."""
    gid: int
    area: int                    # voxels
    centroid: np.ndarray         # (x, y), mean of its junction positions, unwrapped along the edges of the polygon;
                                 # of its voxels for a grain without junctions
    neighbours: set              # grain ids sharing an edge (the wall id included when walled)
    junctions: list              # cyclic order around the polygon
    edges: list                  # cyclic order around the polygon
    two_sided: bool              # exactly two neighbours


@dataclass
class Graph2D:
    """The 2D graph: the network of one layer, as returned by build_graph2d."""
    shape: tuple                 # (H, W) of `cleaned`, padded by one voxel on each walled axis
    periodic: tuple              # (x, y)
    junctions: dict              # jid -> Junction
    edges: dict                  # eid -> Edge
    grains: dict                 # gid -> Grain (the wall is not a grain)
    valid: bool                  # every junction of degree 3, every polygon closed, Euler count (graph2d.validate)
    report: dict                 # counts of the cleanup and of graph2d.validate; graph3d.REPORT_KEYS are those
                                 # kept per layer
    cleaned: np.ndarray          # the image after cleanup, in the coordinates of all positions


def sum_in_order(a):
    """Sum over axis 1, added term by term, so that the result does not depend on numpy's summation order."""
    total = a[:, 0].copy()
    for k in range(1, a.shape[1]):
        total += a[:, k]
    return total


def fit_lines(points):
    """The line through each run of points (m, n, 2) with the least squared distance to them: (a point on it,
    its unit normal), both (m, 2). Same floating-point steps as np.cov(run - mean) and eigh on one run alone, so
    that the fit of a run does not depend on the runs fitted with it."""
    n = points.shape[1]
    centre = sum_in_order(points) / n
    spread = points - centre[:, None]
    spread = spread - (sum_in_order(spread) / n)[:, None]          # as np.cov does: the mean taken off a second time
    covariance = np.matmul(spread.transpose(0, 2, 1), spread) * np.true_divide(1, n - 1)     # and 1 / (n - 1) as a factor
    return centre, np.linalg.eigh(covariance)[1][:, :, 0]          # direction of least spread: the line's normal


def junction_edges(edge_table, n_junctions):
    """The edges at each junction: (eids, offsets), junction k has eids[offsets[k]:offsets[k + 1]] in ascending
    order; an edge from a junction to itself is listed twice."""
    end_junction = np.stack([edge_table.j1, edge_table.j2], 1).ravel()     # end 2e is j1 of edge e, end 2e + 1 its j2
    offsets = np.concatenate([[0], np.cumsum(np.bincount(end_junction, minlength=n_junctions))])
    return np.argsort(end_junction, kind='stable') >> 1, offsets


def incident_lines(junction_table, edge_table, shape, periodic, fit_len):
    """A line fitted to the first fit_len corners of every path at each junction: (jid, centre, normal), one row per
    path end with 3 or more corners to fit, junction by junction; centre and normal as from fit_lines."""
    n_junctions = len(junction_table.pos_corner)
    eid, offsets = junction_edges(edge_table, n_junctions)
    jid = np.repeat(np.arange(n_junctions), np.diff(offsets))
    n_points = np.minimum(np.diff(edge_table.offsets)[eid], fit_len)
    fitted = n_points >= 3
    jid, eid, n_points = jid[fitted], eid[fitted], n_points[fitted]
    from_start = edge_table.j1[eid] == jid
    centre, normal = np.empty((len(eid), 2)), np.empty((len(eid), 2))
    for n in np.unique(n_points):
        rows = np.flatnonzero(n_points == n)
        step = np.arange(n)
        # The first n corners from the junction's end of the path: forwards from its start, backwards from its end.
        points = edge_table.points[np.where(from_start[rows, None], edge_table.offsets[eid[rows], None] + step,
                                            edge_table.offsets[eid[rows] + 1, None] - 1 - step)]
        # A path is unwrapped from its start: read from its end, it is moved to the image next to this junction.
        back = ~from_start[rows]
        corner = junction_table.pos_corner[jid[rows[back]]]
        start = points[back, 0]
        start = corner + offset(start, corner, shape, periodic)
        points[back] = points[back] - points[back, :1] + start[:, None]
        centre[rows], normal[rows] = fit_lines(points)
    return jid, centre, normal


def intersect_lines(jid, centre, normal, n_junctions, max_condition):
    """The least-squares intersection of the lines of each junction (incident_lines): (meet, intersection), meet the
    junctions with two or more lines that are not nearly parallel, intersection (len(meet), 2) their points."""
    outer = normal[:, :, None] * normal[:, None, :]
    normal_matrix = np.zeros((n_junctions, 2, 2))              # sum of normal normal^T over the lines of a junction
    rhs = np.zeros((n_junctions, 2))                           # sum of normal normal^T centre
    np.add.at(normal_matrix, jid, outer)                       # line by line, so that each sum keeps its order
    np.add.at(rhs, jid, np.matmul(outer, centre[:, :, None])[:, :, 0])
    meet = np.flatnonzero(np.bincount(jid, minlength=n_junctions) >= 2)
    meet = meet[np.linalg.cond(normal_matrix[meet]) < max_condition]
    return meet, np.linalg.solve(normal_matrix[meet], rhs[meet, :, None])[:, :, 0]


def refine_junctions(junction_table, edge_table, shape, periodic, fit_len=FIT_LEN, max_shift=MAX_SHIFT,
                     max_condition=MAX_CONDITION):
    """Move each junction from its grid corner to where its boundaries meet. Returns the positions (J, 2).

    Close to a junction each boundary is nearly straight, so a line fitted to the first fit_len corners of each
    incident path (enough to average out the voxel staircase, few enough that curvature does not bias it) locates
    that boundary to a fraction of a voxel. The junction becomes the least-squares intersection of the fitted lines.
    The corner position is kept when fewer than two paths have 3 or more points to fit, when the lines are nearly
    parallel (condition number above max_condition), or when the intersection lies more than max_shift voxels from
    the corner, which only happens when a fit went wrong.
    """
    pos = junction_table.pos_corner.copy()
    jid, centre, normal = incident_lines(junction_table, edge_table, shape, periodic, fit_len)
    meet, intersection = intersect_lines(jid, centre, normal, len(pos), max_condition)
    near = np.hypot(*(intersection - junction_table.pos_corner[meet]).T) <= max_shift
    for axis, L in enumerate(shape[::-1]):
        pos[meet[near], axis] = intersection[near, axis] % L if periodic[axis] else intersection[near, axis]
    return pos


def junction_objects(junction_table, pos, edge_table, shape):
    """The junctions of the tables as objects at the positions pos: jid -> Junction."""
    triple = [tuple(ids[:3] if ids[3] < 0 else ids) for ids in junction_table.ids.tolist()]     # four ids only without cleanup
    i, j = np.divmod(junction_table.corners, shape[1])
    corners = zip(i.tolist(), j.tolist())
    eids, edge_start = (a.tolist() for a in junction_edges(edge_table, len(triple)))
    edges = [eids[a:b] for a, b in zip(edge_start, edge_start[1:])]
    fields = zip(triple, pos, junction_table.pos_corner, corners, edges)     # the fields of Junction after jid, in order
    return {jid: Junction(jid, *row) for jid, row in enumerate(fields)}


def edge_objects(edge_table, pos, shape, periodic):
    """The edges of the table as objects, their vectors between the positions pos: eid -> Edge."""
    j1, j2 = edge_table.j1.tolist(), edge_table.j2.tolist()
    pair = map(tuple, edge_table.pair.tolist())
    point_start = edge_table.offsets.tolist()
    path = [edge_table.points[a:b] for a, b in zip(point_start, point_start[1:])]
    vector = map(tuple, image_near(pos[edge_table.j2] - pos[edge_table.j1], edge_table.chord, shape, periodic).tolist())
    length_path = (np.diff(edge_table.offsets) - 1.0).tolist()    # segments of each path
    length = np.hypot(*edge_table.chord.T).tolist()
    fields = zip(j1, j2, pair, path, vector, length_path, length)  # the fields of Edge after eid, in their order
    return {eid: Edge(eid, *row) for eid, row in enumerate(fields)}


class Cycle(NamedTuple):
    """The walk of polygon_cycle around a grain."""
    junctions: list              # in cyclic order
    edges: list                  # in cyclic order, edges[n] leaves junctions[n]
    closed: bool                 # False when the walk does not return to its start or leaves edges unused


def polygon_cycle(grain_edges, edges):
    """Walk a grain's edges from junction to junction around its polygon.

    At each junction of a trivalent network a grain borders exactly two edges, so the walk is forced. Returns the
    Cycle; it is not closed when the grain has a hole or a second piece.
    """
    if not grain_edges:
        return Cycle([], [], True)
    edges_at, ends = defaultdict(list), {}                     # junction -> the grain's edges there, edge -> its ends
    for eid in grain_edges:
        ends[eid] = j1, j2 = edges[eid].j1, edges[eid].j2
        edges_at[j1].append(eid)
        if j2 != j1:
            edges_at[j2].append(eid)
    used = set()
    start = current = ends[grain_edges[0]][0]
    cycle_junctions = [current]
    cycle_edges = []
    while True:
        for eid in edges_at[current]:                          # the first edge not walked yet
            if eid not in used:
                break
        else:                                                  # none left at this junction: the walk ends
            break
        used.add(eid)
        cycle_edges.append(eid)
        j1, j2 = ends[eid]
        current = j2 if j1 == current else j1
        if current == start:
            break
        cycle_junctions.append(current)
    closed = current == start and len(used) == len(grain_edges)
    return Cycle(cycle_junctions, cycle_edges, closed)


def cycle_steps(cycle_junctions, cycle_edges, edges):
    """The vector along the polygon to every junction of a cycle from the one before it; zero for the first."""
    steps = [(0.0, 0.0)]
    for before, eid in zip(cycle_junctions, cycle_edges[:len(cycle_junctions) - 1]):
        x, y = edges[eid].vector
        steps.append((x, y) if edges[eid].j1 == before else (-x, -y))
    return steps


def polygon_centroids(points, steps, count, shape, periodic):
    """Mean of the junction positions of each polygon, unwrapped across periodic seams along its edges, so a grain
    may be wider than half the box and an edge longer.
    points (n, 2) lists the polygons one after another, each in cyclic order; steps (n, 2) the vector to every
    junction from the one before it (cycle_steps); count (m,) their numbers of junctions (none zero)."""
    owner = np.repeat(np.arange(len(count)), count)
    first = (np.cumsum(count) - count)[owner]
    along = np.cumsum(steps, axis=0)
    along -= along[first]                                                             # from the first junction
    centroid = np.zeros((len(count), 2))
    for axis, L in enumerate(shape[::-1]):
        ref = points[first, axis]
        from_first = wrap_delta(points[:, axis] - ref, L, periodic[axis])             # the short way from the first junction
        if periodic[axis]:
            from_first += np.round((along[:, axis] - from_first) / L) * L             # whole boxes, where it is wide
        total = np.zeros(len(count))
        np.add.at(total, owner, ref + from_first)                                     # in cyclic order
        centroid[:, axis] = total / count % L if periodic[axis] else total / count
    return centroid


def image_neighbours(S, gid, periodic):
    """Ids sharing a voxel side with grain gid, read from the image. Used for a grain that has no junctions, whose
    boundary is a closed loop inside a single neighbour and therefore carries no edge."""
    mask = S == gid
    ids = set()
    for shift, axis in ((1, 0), (-1, 0), (1, 1), (-1, 1)):
        ids.update(np.unique(roll(S, shift, axis, periodic)[mask]).tolist())
    ids.discard(gid)
    ids.discard(-1)
    return ids


def build_grains(S, junctions, edges, periodic, wall_id=None):
    """One Grain per id in the cleaned image, the wall excluded.

    Neighbours and incident edges come from the edge pairs; the area is the voxel count; the centroid is the mean
    of the polygon's junction positions, unwrapped along its edges (polygon_centroids): for a grain narrower than
    half the box, the legacy GrainGNN centroid.
    A grain without junctions (enclosed by one neighbour) gets its neighbour from the image and its centroid from
    its voxels. Returns (grains: gid -> Grain, number of grains whose polygon walk did not close).
    """
    neighbours = defaultdict(set)
    edges_of_grain = defaultdict(list)
    for edge in edges.values():
        a, b = edge.pair
        neighbours[a].add(b)
        neighbours[b].add(a)
        edges_of_grain[a].append(edge.eid)
        edges_of_grain[b].append(edge.eid)
    ids, counts = np.unique(S, return_counts=True)
    area = {gid: n for gid, n in zip(ids.tolist(), counts.tolist()) if gid != wall_id}
    for gid in area:
        if gid not in edges_of_grain:                                    # enclosed grain
            for other in image_neighbours(S, gid, periodic):
                neighbours[gid].add(other)
                neighbours[other].add(gid)
    cycles = {gid: polygon_cycle(edges_of_grain[gid], edges) for gid in area}
    polygons = [gid for gid in area if cycles[gid].junctions]
    points = np.array([junctions[jid].pos for gid in polygons for jid in cycles[gid].junctions]).reshape(-1, 2)
    steps = np.array([step for gid in polygons
                      for step in cycle_steps(cycles[gid].junctions, cycles[gid].edges, edges)]).reshape(-1, 2)
    count = np.array([len(cycles[gid].junctions) for gid in polygons], int)
    centroid = dict(zip(polygons, polygon_centroids(points, steps, count, S.shape, periodic)))
    grains = {}
    for gid in area:
        cycle = cycles[gid]
        if gid not in centroid:                                # enclosed grain, or one grain filling the layer:
            yy, xx = np.where(S == gid)                        # the mean of its voxels, not unwrapped across a periodic seam
            centroid[gid] = np.array([xx.mean(), yy.mean()])
        two_sided = len(neighbours[gid]) == 2
        grains[gid] = Grain(gid, area[gid], centroid[gid], neighbours[gid], cycle.junctions, cycle.edges, two_sided)
    return grains, sum(not cycle.closed for cycle in cycles.values())


def validate(junctions, edges, grains, n_open_cycles, periodic, wall_id=None):
    """Consistency checks and summary statistics. Returns (valid, report).

    valid requires every junction to have degree 3, every grain's polygon to close, and the Euler characteristic
    V - E + F of the domain: 0 on the torus (both axes periodic), 2 on a disk (both axes walled, the wall counted
    as the outer face); a cylinder (one periodic axis) is not checked. The Euler count catches global defects,
    such as a lost junction or a ring-shaped grain, that the local checks can miss. Enclosed grains have no
    junctions and are not faces of the junction network, so they are left out of F and counted separately.
    """
    degree_hist = Counter(len(junction.edges) for junction in junctions.values())
    V = len(junctions)
    E = len(edges)
    enclosed = sum(not grain.junctions for grain in grains.values())
    F = len(grains) - enclosed + (1 if wall_id is not None else 0)
    euler = V - E + F
    if all(periodic):
        euler_ok = euler == 0
    elif wall_id is not None and not any(periodic):
        euler_ok = euler == 2
    else:
        euler_ok = True
    triple_counts = Counter(junction.triple for junction in junctions.values())
    report = dict(junctions=V, edges=E, grains=len(grains), euler=euler, degree_hist=dict(degree_hist),
                  bad_cycles=n_open_cycles,
                  two_sided=sum(grain.two_sided for grain in grains.values()), enclosed=enclosed,
                  duplicate_triples=sum(count > 1 for count in triple_counts.values()))
    valid = euler_ok and n_open_cycles == 0 and set(degree_hist) <= {3}
    return valid, report


def build_graph2d(S, periodic=(True, True), wall_id=None, cleanup=True, fit_len=FIT_LEN, refine=True):
    """Build the grain-boundary network of one layer (see the module docstring).

    S          2D integer grain ids, S[i, j] with i = y and j = x
    periodic   (x, y) periodicity flags
    wall_id    id used to pad each non-periodic axis by one voxel (needed when an axis is not periodic)
    cleanup    run remove_islands and split_bad_corners first (False only for diagnostics)
    fit_len    corners per boundary used by the line fit of refine_junctions
    refine     replace the corner-based junction positions by the line-fit intersections
    """
    S = np.asarray(S).astype(np.int32)
    if S.min() < 0:
        raise ValueError('grain ids must be >= 0 (-1 marks the outside of a non-periodic axis)')
    if wall_id is not None:
        pad_rows = (0, 0) if periodic[1] else (1, 1)
        pad_cols = (0, 0) if periodic[0] else (1, 1)
        S = np.pad(S, [pad_rows, pad_cols], constant_values=wall_id)
    report = {}
    if cleanup:
        S, n_island_voxels = remove_islands(S, periodic, wall_id)
        S, n_corner_voxels = split_bad_corners(S, periodic)
        report.update(island_voxels=n_island_voxels, corner_voxels=n_corner_voxels)
    junction_table, edge_table = find_junctions(S, periodic)
    pos = junction_table.pos_corner.copy()
    if refine:
        pos = refine_junctions(junction_table, edge_table, S.shape, periodic, fit_len)
    junctions = junction_objects(junction_table, pos, edge_table, S.shape)
    edges = edge_objects(edge_table, pos, S.shape, periodic)
    grains, n_open = build_grains(S, junctions, edges, periodic, wall_id)
    valid, stats = validate(junctions, edges, grains, n_open, periodic, wall_id)
    report.update(stats)
    return Graph2D(shape=S.shape, periodic=periodic, junctions=junctions, edges=edges, grains=grains, valid=valid,
                      report=report, cleaned=S)

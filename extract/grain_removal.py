"""Removal of the grains that GrainGNN cannot represent.

GrainGNN removes a grain once it is down to two junctions and brings none in or back, so a grain is dead from the
first layer in which
  - it has at most two neighbours (two-sided, enclosed, or alone in its layer),
  - it has no voxels, after a layer in which it had some, or
  - it has voxels, after a layer in which it had none (it comes in above layer 0, or comes back).
Those are the unsupported grains. remove_unsupported_grains takes the first two cases from the grid as ExaCA wrote it
(dead_schedule), paints the dead grains out (paint_dead: their voxels go to the live neighbours) and builds the 3D
graph of the painted grid. unsupported_onsets then finds the grains that are still unsupported, the third case and
the neighbours that painting left with two sides, and the round is repeated with them until there are none. A layer
whose grains are all dead is kept as it is and marked invalid.
On the painted grid a two-sided grain is one edge between its two neighbours and an enclosed grain is absorbed; the
elimination of the grain is seen at the layer of its onset, with the number of sides it had the layer before.
"""
from dataclasses import replace
from typing import NamedTuple
import numpy as np
from .voxel_grid import VoxelGrid
from .periodic_grid import neighbour_voxels, SIDES
from .graph3d import Graph3D, build_graphs2d, build_graph3d

MAX_ROUNDS = 4          # rounds of remove_unsupported_grains before it gives up


class RemovalResult(NamedTuple):
    """What remove_unsupported_grains returns."""
    graph3d: Graph3D        # the 3D graph of `grid`
    grid: VoxelGrid         # the grid with the dead grains painted out
    schedule: dict          # grain id -> first layer from which it is dead
    painted: np.ndarray     # (K,) voxels painted in each layer
    graphs2d: list          # the 2D graphs of `grid`


def first_layers(graph3d, where):
    """gid -> first layer in which where[layer, grain] holds, for the grains that have one."""
    return {gid: k for gid, k, found in zip(graph3d.gids.tolist(), where.argmax(0).tolist(), where.any(0).tolist()) if found}


def few_sided(graph3d):
    """(K, G) bool: the grain has voxels in the layer and at most two neighbours."""
    return graph3d.alive() & (graph3d.n_sides <= 2)


def unsupported_onsets(graph3d):
    """gid -> first layer in which GrainGNN cannot represent the grain, for the grains that have one: the grain has
    at most two neighbours there, or it has voxels there, in a valid layer, and had none in the layer below (it
    comes in or comes back)."""
    alive = graph3d.alive()
    entered = np.zeros_like(alive)
    entered[1:] = graph3d.valid[1:, None] & alive[1:] & ~alive[:-1]
    return first_layers(graph3d, few_sided(graph3d) | entered)


def dead_schedule(graph3d):
    """gid -> first layer from which the grain counts as dead, from the Graph3D of a grid as it is: the first
    layer in which it has at most two neighbours or, after a layer with voxels, none. n_layers for a grain that is
    never dead, 0 for one without voxels in any layer."""
    K = graph3d.n_layers
    alive = graph3d.alive()
    seen = np.logical_or.accumulate(alive, axis=0)                 # the grain has voxels in this layer or one below
    low = first_layers(graph3d, few_sided(graph3d))
    gap = first_layers(graph3d, seen & ~alive)
    schedule = {}
    for r, gid in enumerate(graph3d.gids.tolist()):
        schedule[gid] = min(low.get(gid, K), gap.get(gid, K)) if seen[-1, r] else 0
    return schedule


def paint_dead(S, dead, periodic, wall_id=None):
    """S with the voxels of the grains in `dead` handed to their live neighbours, shell by shell: every dead voxel
    with at least one live 4-neighbour takes the id carried by most of them, ties going to the smaller id, and the
    pass is repeated until no dead voxel is left. The wall id never spreads. None when dead voxels cannot be reached
    from a live grain, as in a layer whose grains are all dead."""
    S = np.array(S, dtype=np.int32, copy=True)
    dead = np.asarray(sorted(set(dead)), dtype=np.int32)
    if dead.size == 0:
        return S
    yy, xx = np.nonzero(np.isin(S, dead))
    while len(yy):
        y, x, inside = neighbour_voxels(yy, xx, SIDES, S.shape, periodic)
        near = S[y, x]  # (dead voxels, 4) ids of their 4-neighbours
        live = inside & (near >= 0) & ~np.isin(near, dead)
        if wall_id is not None:
            live &= near != wall_id
        votes = (live[:, None, :] & (near[:, None, :] == near[:, :, None])).sum(-1)    # live neighbours with the same id
        # for each dead voxel: the live neighbour id with the most votes, the smaller id on a tie
        best_votes = np.full(len(yy), -1)
        best_id = np.full(len(yy), np.iinfo(np.int32).max, np.int32)
        for side in range(len(SIDES)):
            better = live[:, side] & ((votes[:, side] > best_votes)
                                      | ((votes[:, side] == best_votes) & (near[:, side] < best_id)))
            best_votes = np.where(better, votes[:, side], best_votes)
            best_id = np.where(better, near[:, side], best_id)
        fill = best_votes > 0
        if not fill.any():
            return None
        S[yy[fill], xx[fill]] = best_id[fill]
        yy, xx = yy[~fill], xx[~fill]
    return S


def painted_grid(grid, schedule, wall_id=None):
    """The grid with every grain painted out from its scheduled layer on. A layer that cannot be painted, its
    grains being all dead, stays as it is.
    Returns (VoxelGrid, (K,) voxels painted in each layer, (K,) bool: those layers)."""
    ids = np.empty_like(grid.ids)
    n_painted = np.zeros(grid.nk, int)
    all_dead = np.zeros(grid.nk, bool)
    for k in range(grid.nk):
        dead = [gid for gid, dead_from in schedule.items() if dead_from <= k]
        painted_layer = paint_dead(grid.ids[k], dead, grid.periodic, wall_id)
        all_dead[k] = painted_layer is None
        ids[k] = grid.ids[k] if all_dead[k] else painted_layer
        n_painted[k] = int((ids[k] != grid.ids[k]).sum())
    return replace(grid, ids=ids), n_painted, all_dead


def changed_graphs(graphs2d, old, new, wall_id=None, **graph2d_kwargs):
    """The 2D graphs of VoxelGrid `new`: those of VoxelGrid `old` (graphs2d) for the layers that are the same in both,
    the others built. graphs2d None: all built."""
    if graphs2d is not None:
        graphs2d = [graph if np.array_equal(new.ids[k], old.ids[k]) else None for k, graph in enumerate(graphs2d)]
    return build_graphs2d(new, wall_id, graphs2d, **graph2d_kwargs)


def remove_unsupported_grains(grid, exaca_graph=None, wall_id=None, rounds=MAX_ROUNDS, verbose=False,
                              graphs2d=None, max_jump=None, **graph2d_kwargs):
    """Paint out the grains of `grid` that GrainGNN cannot represent and build the 3D graph of what is left. Returns a
    RemovalResult. The layers whose grains are all dead stay as they are and are marked invalid.

    exaca_graph   the Graph3D of `grid` as it is, if already computed (else build_graph3d is run first)
    wall_id       the id of the wall of a non-periodic grid (build_graph2d); it never spreads into painted voxels
    rounds        rounds of painting before RuntimeError
    verbose       build_graph3d prints a line per layer in every round
    graphs2d      the 2D graphs of `grid` if already built (build_graphs2d); those of unpainted layers are reused
    max_jump, graph2d_kwargs    passed to build_graph3d, graph2d_kwargs also to build_graphs2d
    """
    if exaca_graph is None:
        graphs2d = graphs2d if graphs2d is not None else build_graphs2d(grid, wall_id, **graph2d_kwargs)
        exaca_graph = build_graph3d(grid, wall_id=wall_id, max_jump=max_jump, graphs2d=graphs2d)
    schedule = dead_schedule(exaca_graph)
    graphs2d_of = grid                                          # the grid `graphs2d` belong to
    for _ in range(rounds):
        painted, n_painted, all_dead = painted_grid(grid, schedule, wall_id)
        graphs2d = changed_graphs(graphs2d, graphs2d_of, painted, wall_id, **graph2d_kwargs)
        graphs2d_of = painted
        graph3d = build_graph3d(painted, wall_id=wall_id, max_jump=max_jump, verbose=verbose, graphs2d=graphs2d)
        graph3d.valid[all_dead] = False
        earlier = {g: k for g, k in unsupported_onsets(graph3d).items() if k < schedule.get(g, graph3d.n_layers)}
        if not earlier:                                        # the painting has left no further grain to end
            return RemovalResult(graph3d, painted, schedule, n_painted, graphs2d)
        schedule.update(earlier)
    raise RuntimeError('remove_unsupported_grains: the painted grid still has unsupported grains')


def end_kind(alive, dead_from):
    """How the schedule ends a grain that is dead from layer dead_from; alive is its (K,) bool column.
    no_voxels   it has voxels in no layer
    never      it is never dead
    gap        it has no voxels in layer dead_from
    came_in    it has voxels there and had none in the layer below
    few_sides  it has voxels there and two neighbours or fewer (two-sided, enclosed, alone)
    """
    if not alive.any():
        return 'no_voxels'
    if dead_from >= len(alive):
        return 'never'
    if not alive[dead_from]:
        return 'gap'
    if dead_from > 0 and not alive[dead_from - 1]:
        return 'came_in'
    return 'few_sides'


def schedule_kinds(exaca_graph, schedule):
    """Counts of the grains of exaca_graph by end_kind."""
    kinds = dict(few_sides=0, gap=0, came_in=0, no_voxels=0, never=0)
    alive = exaca_graph.alive()
    for r, gid in enumerate(exaca_graph.gids.tolist()):
        kinds[end_kind(alive[:, r], schedule[gid])] += 1
    return kinds


def summary(exaca_graph, removal):
    """Two lines for the extraction log: how the schedule ends the grains of exaca_graph, and the 3D graph."""
    K, graph3d, kinds = exaca_graph.n_layers, removal.graph3d, schedule_kinds(exaca_graph, removal.schedule)
    events = {str(kind): int(n) for kind, n in zip(*np.unique(graph3d.events['kind'], return_counts=True))}
    return (f'{K} layers, {len(exaca_graph.gids)} grains; dead with two sides or fewer {kinds["few_sides"]}, '
            f'at a gap {kinds["gap"]}, where they come in {kinds["came_in"]}; '
            f'without voxels {kinds["no_voxels"]}, never dead {kinds["never"]}; '
            f'painted voxels {int(removal.painted.sum())} (max {int(removal.painted.max())} in one layer)\n'
            f'3D graph {len(graph3d.gids)} grains, {graph3d.n_junctions} junctions, '
            f'valid {int(graph3d.valid.sum())}/{K}, events {events}')

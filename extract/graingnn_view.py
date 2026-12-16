"""The stack as GrainGNN can represent it.

GrainGNN removes a grain once it is down to two junctions and brings none in or back, so a grain is dead from the
first layer in which
  - it has at most two neighbours (a lens, an enclosed grain, a grain alone in its layer),
  - it has no cells, after a layer in which it had some, or
  - it has cells, after a layer in which it had none (it comes in above layer 0, or comes back).
track_view takes the first two from the stack as it is (dead_schedule), paints the dead grains out (paint_dead:
their cells go to the live neighbours) and tracks the painted stack. view_onsets then finds the grains that the
painted stack still cannot keep, the third case and the neighbours that painting left with two sides, and the
round is repeated with them until there are none. A layer whose grains are all dead is beyond the view: it is kept
as it is and marked invalid.
On the painted stack a lens is one boundary between its two neighbours and an enclosed grain is absorbed; the
elimination of the grain is seen at the layer of its onset, with the number of sides it had the layer before.
"""
from dataclasses import replace
from typing import NamedTuple
import numpy as np
from .grain_field import Field
from .periodic_grid import neighbour_cells, SIDES
from .stack_tracking import slice_graphs, track_stack
from .trajectory import Trajectory

MAX_ROUNDS = 4          # paint-and-track rounds of track_view before it gives up


class View(NamedTuple):
    """What track_view returns."""
    traj: Trajectory        # the view tracked: the run graph
    field: Field            # the stack with the dead grains painted out
    schedule: dict          # grain id -> first layer from which it is dead
    painted: np.ndarray     # (K,) cells painted in each layer
    graphs: list            # the slice graphs of `field`


def first_layers(traj, where):
    """gid -> first layer in which where[layer, grain] holds, for the grains that have one."""
    return {gid: k for gid, k, found in zip(traj.gids.tolist(), where.argmax(0).tolist(), where.any(0).tolist()) if found}


def few_sided(traj):
    """(K, G) bool: the grain has cells in the layer and at most two neighbours."""
    return traj.alive() & (traj.n_sides <= 2)


def view_onsets(traj):
    """gid -> first layer in which a tracked view cannot keep the grain, for the grains that have one: the grain has
    at most two neighbours there, or it has cells there, in a valid layer, and had none in the layer below (it
    comes in or comes back)."""
    alive = traj.alive()
    entered = np.zeros_like(alive)
    entered[1:] = traj.valid[1:, None] & alive[1:] & ~alive[:-1]
    return first_layers(traj, few_sided(traj) | entered)


def dead_schedule(traj):
    """gid -> first layer from which the grain counts as dead, from the Trajectory of a stack as it is: the first
    layer in which it has at most two neighbours or, after a layer with cells, none. n_layers for a grain that is
    never dead, 0 for one without cells in any layer."""
    K = traj.n_layers
    alive = traj.alive()
    seen = np.logical_or.accumulate(alive, axis=0)                 # the grain has cells in this layer or one below
    low = first_layers(traj, few_sided(traj))
    gap = first_layers(traj, seen & ~alive)
    schedule = {}
    for r, gid in enumerate(traj.gids.tolist()):
        schedule[gid] = min(low.get(gid, K), gap.get(gid, K)) if seen[-1, r] else 0
    return schedule


def paint_dead(S, dead, periodic, wall_id=None):
    """S with the cells of the grains in `dead` handed to their live neighbours, shell by shell: every dead cell
    with at least one live 4-neighbour takes the id carried by most of them, ties going to the smaller id, and the
    pass is repeated until no dead cell is left. The wall id never spreads. None when dead cells cannot be reached
    from a live grain, as in a layer whose grains are all dead."""
    S = np.array(S, dtype=np.int32, copy=True)
    dead = np.asarray(sorted(set(dead)), dtype=np.int32)
    if dead.size == 0:
        return S
    yy, xx = np.nonzero(np.isin(S, dead))
    while len(yy):
        y, x, inside = neighbour_cells(yy, xx, SIDES, S.shape, periodic)
        near = S[y, x]                                                                 # (dead cells, 4) ids of their 4-neighbours
        live = inside & (near >= 0) & ~np.isin(near, dead)
        if wall_id is not None:
            live &= near != wall_id
        votes = (live[:, None, :] & (near[:, None, :] == near[:, :, None])).sum(-1)    # live neighbours with the same id
        # for each dead cell: the live neighbour id with the most votes, the smaller id on a tie
        best_votes = np.full(len(yy), -1)
        best_id = np.full(len(yy), np.iinfo(np.int32).max, np.int32)
        for side in range(len(SIDES)):
            better = live[:, side] & ((votes[:, side] > best_votes) | ((votes[:, side] == best_votes) & (near[:, side] < best_id)))
            best_votes = np.where(better, votes[:, side], best_votes)
            best_id = np.where(better, near[:, side], best_id)
        fill = best_votes > 0
        if not fill.any():
            return None
        S[yy[fill], xx[fill]] = best_id[fill]
        yy, xx = yy[~fill], xx[~fill]
    return S


def view_field(field, schedule, wall_id=None):
    """The stack with every grain painted out from its scheduled layer on. A layer that cannot be painted, its
    grains being all dead, is beyond what the view represents and stays as it is.
    Returns (Field, (K,) cells painted in each layer, (K,) bool: the layers beyond the view)."""
    ids = np.empty_like(field.ids)
    n_painted = np.zeros(field.nk, int)
    beyond = np.zeros(field.nk, bool)
    for k in range(field.nk):
        dead = [gid for gid, dead_from in schedule.items() if dead_from <= k]
        painted_layer = paint_dead(field.ids[k], dead, field.periodic, wall_id)
        beyond[k] = painted_layer is None
        ids[k] = field.ids[k] if beyond[k] else painted_layer
        n_painted[k] = int((ids[k] != field.ids[k]).sum())
    return replace(field, ids=ids), n_painted, beyond


def changed_graphs(graphs, old, new, wall_id=None, **slice_kwargs):
    """The slice graphs of Field `new`: those of Field `old` (graphs) for the layers that are the same in both,
    the others built. graphs None: all built."""
    if graphs is not None:
        graphs = [graph if np.array_equal(new.ids[k], old.ids[k]) else None for k, graph in enumerate(graphs)]
    return slice_graphs(new, wall_id, graphs, **slice_kwargs)


def track_view(field, raw=None, wall_id=None, rounds=MAX_ROUNDS, verbose=False, graphs=None, max_jump=None, smooth=0,
               **slice_kwargs):
    """Track the GrainGNN view of `field`. Returns a View.
    The layers beyond the view (view_field) are tracked as they are and marked invalid.

    raw           the Trajectory of `field` as it is, if already computed (else track_stack is run first)
    wall_id       the id of the wall of a non-periodic stack (build_slice_graph); it never spreads into painted cells
    rounds        paint-and-track rounds before RuntimeError
    verbose       track_stack prints a line per layer in every round
    graphs        the slice graphs of `field` if already built (slice_graphs); those of unpainted layers are reused
    max_jump, smooth, slice_kwargs    passed to track_stack, slice_kwargs also to slice_graphs
    """
    if raw is None:
        graphs = graphs if graphs is not None else slice_graphs(field, wall_id, **slice_kwargs)
        raw = track_stack(field, wall_id=wall_id, max_jump=max_jump, graphs=graphs)
    schedule = dead_schedule(raw)
    graphs_of = field                                          # the stack `graphs` belong to
    for _ in range(rounds):
        painted_stack, n_painted, beyond = view_field(field, schedule, wall_id)
        graphs = changed_graphs(graphs, graphs_of, painted_stack, wall_id, **slice_kwargs)
        graphs_of = painted_stack
        traj = track_stack(painted_stack, wall_id=wall_id, max_jump=max_jump, smooth=smooth, verbose=verbose, graphs=graphs)
        traj.valid[beyond] = False
        earlier = {g: k for g, k in view_onsets(traj).items() if k < schedule.get(g, traj.n_layers)}
        if not earlier:                                        # the painting has left no further grain to end
            return View(traj, painted_stack, schedule, n_painted, graphs)
        schedule.update(earlier)
    raise RuntimeError('track_view: the painted stack still shows grains that the view cannot keep')


def end_kind(alive, dead_from):
    """How the schedule ends a grain that is dead from layer dead_from; alive is its (K,) bool column.
    no_cells   it has cells in no layer
    never      it is never dead
    gap        it has no cells in layer dead_from
    came_in    it has cells there and had none in the layer below
    few_sides  it has cells there and two neighbours or fewer (a lens, enclosed, alone)
    """
    if not alive.any():
        return 'no_cells'
    if dead_from >= len(alive):
        return 'never'
    if not alive[dead_from]:
        return 'gap'
    if dead_from > 0 and not alive[dead_from - 1]:
        return 'came_in'
    return 'few_sides'


def schedule_kinds(raw, schedule):
    """Counts of the grains of the raw graph by end_kind."""
    kinds = dict(few_sides=0, gap=0, came_in=0, no_cells=0, never=0)
    alive = raw.alive()
    for r, gid in enumerate(raw.gids.tolist()):
        kinds[end_kind(alive[:, r], schedule[gid])] += 1
    return kinds


def summary(raw, view):
    """Two lines for the extraction log: how the schedule ends the grains of the raw graph, and the view."""
    K, traj, kinds = raw.n_layers, view.traj, schedule_kinds(raw, view.schedule)
    events = {str(kind): int(n) for kind, n in zip(*np.unique(traj.events['kind'], return_counts=True))}
    return (f'{K} layers, {len(raw.gids)} grains; dead with two sides or fewer {kinds["few_sides"]}, '
            f'at a gap {kinds["gap"]}, where they come in {kinds["came_in"]}; '
            f'without cells {kinds["no_cells"]}, never dead {kinds["never"]}; '
            f'painted cells {int(view.painted.sum())} (max {int(view.painted.max())} in one layer)\n'
            f'view {len(traj.gids)} grains, {traj.n_slots} slots, valid {int(traj.valid.sum())}/{K}, events {events}')

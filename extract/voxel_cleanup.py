"""Voxel cleanup of one layer: the smallest edits that make it representable as a trivalent polygon network.

remove_islands      every grain keeps its largest 4-connected piece; the other pieces are repainted from the
                    outside in, each voxel taking the id of the surrounding grain it touches most; the wall keeps
                    its voxels and takes none
split_bad_corners   a corner where four boundary segments meet (four ids, or a grain touching itself across the
                    diagonal) cannot be a trivalent junction; one voxel of its 2x2 block is changed to another id of
                    the block, the change that leaves the fewest such corners and has the least support against it
Both return (image, count): the island voxels repainted, the voxels changed. No other voxel is touched.
"""
import numpy as np
from .periodic_grid import roll, window, connected_runs, neighbour_voxels, SIDES, DIAGONALS


def island_mask(S, periodic, wall_id=None):
    """True for every voxel that is not in the largest 4-connected piece of its grain, never for a wall voxel (the
    wall is two pieces when one axis is walled). Among equal-sized pieces the one whose first voxel comes first in
    raster order is kept."""
    run, first, piece, n = connected_runs(S, periodic)
    run_length = np.diff(first, append=S.size)                  # voxels in each run
    size = np.bincount(piece, weights=run_length, minlength=n)  # voxels in each piece
    grain_of = np.empty(n, S.dtype)
    grain_of[piece] = S.ravel()[first]                         # the grain id of every piece
    by_grain_then_size = np.lexsort((-size, grain_of))         # pieces grouped by grain, largest first (stable on ties)
    sorted_grains = grain_of[by_grain_then_size]
    first_of_grain = np.r_[True, sorted_grains[1:] != sorted_grains[:-1]]
    keep = np.zeros(n, bool)
    keep[by_grain_then_size[first_of_grain]] = True
    keep[grain_of == wall_id] = True
    if keep.all():                                             # shortcut: no islands
        return np.zeros(S.shape, bool)
    return ~keep[piece[run]]


def stable_neighbours(S, island, yy, xx, shifts, periodic, wall_id):
    """The ids of the neighbours of the voxels (yy, xx) at the given roll shifts, shape (len(yy), len(shifts)); -1
    where the neighbour is an island voxel, a wall voxel or lies outside a non-periodic image."""
    y, x, inside = neighbour_voxels(yy, xx, shifts, S.shape, periodic)
    ids = S[y, x]
    return np.where(inside & ~island[y, x] & (ids != wall_id), ids, -1)


def flood_islands(S, island, periodic, wall_id=None):
    """Repaint the island voxels from the outside in.

    In each pass every island voxel that touches a stable voxel (one that is not an island, or was repainted in an
    earlier pass) takes an id from its stable 4-neighbours: the id held by most of them; on a tie the id also
    held by most stable diagonal neighbours; on a second tie the smaller id. Voxels deeper inside a piece wait for
    the next pass, so a multi-voxel piece is shared between the grains around it in proportion to contact. Wall
    voxels do not vote.
    """
    S = S.copy()
    island = island.copy()
    n_ids = int(S.max()) + 1                                   # ids are 0..n_ids-1; used to pack the tie-break key
    yy, xx = np.nonzero(island)
    while len(yy):
        sides = stable_neighbours(S, island, yy, xx, SIDES, periodic, wall_id)
        diagonals = stable_neighbours(S, island, yy, xx, DIAGONALS, periodic, wall_id)
        # For each of the four sides: how many stable sides and how many stable diagonals hold the same id.
        side_votes = (sides[:, :, None] == sides[:, None, :]).sum(-1)
        diagonal_votes = (sides[:, :, None] == diagonals[:, None, :]).sum(-1)
        # One integer per side that sorts by (side votes, diagonal votes, smaller id): both vote counts are at
        # most 4, so side_votes * 5 + diagonal_votes orders them lexicographically; multiplying by n_ids and
        # adding (n_ids - 1 - id) then prefers the smaller id among equal votes.
        score = (side_votes * 5 + diagonal_votes) * n_ids + (n_ids - 1 - sides)
        score[sides < 0] = -1                                  # empty or unstable sides never win
        ready = score.max(1) >= 0                              # island voxels with at least one stable 4-neighbour
        if not ready.any():                                    # cannot happen; keeps the loop finite
            break
        S[yy[ready], xx[ready]] = sides[np.arange(len(yy)), score.argmax(1)][ready]
        island[yy[ready], xx[ready]] = False
        yy, xx = yy[~ready], xx[~ready]
    return S


def remove_islands(S, periodic, wall_id=None):
    """Keep the largest component of every grain and repaint the other pieces from the surrounding grains; the
    wall (wall_id) is left as it is.

    Repainting joins every island voxel to a kept piece, so no new island can appear.
    Returns (cleaned image, number of repainted voxels).
    """
    island = island_mask(S, periodic, wall_id)
    if not island.any():                                       # shortcut: flood_islands would return the same
        return S.copy(), 0
    return flood_islands(S, island, periodic, wall_id), int(island.sum())


def block_ids(S, periodic):
    """The ids of the 2x2 block of voxels around every corner: (here, below, right, below_right), each of shape (H, W).

    Corner (i, j) is the grid vertex shared by voxels (i, j), (i+1, j), (i, j+1), (i+1, j+1). An id is -1 where its
    voxel lies outside a non-periodic image.
    """
    below = roll(S, -1, 0, periodic)
    right = roll(S, -1, 1, periodic)
    below_right = roll(below, -1, 1, periodic)
    return S, below, right, below_right


def corner_blocks(S, periodic):
    """block_ids as one array of shape (H, W, 4): the four ids of every corner along the last axis."""
    return np.stack(block_ids(S, periodic), -1)


def corner_degree(blocks):
    """Number of boundary segments meeting at a corner: 0 inside a grain, 2 on a boundary, 3 at a junction, 4 at a
    defect (four ids, or two ids in a checkerboard). blocks: the (H, W, 4) array of corner_blocks."""
    here, below, right, below_right = (blocks[..., k] for k in range(4))
    return (here != below).astype(int) + (below != below_right) + (below_right != right) + (right != here)


def defect_corners(here, below, right, below_right):
    """True at the corners of degree 4 whose 2x2 block lies inside the image; the four id arrays as from block_ids
    (stacked into one array they are slower to compare)."""
    inside = (here >= 0) & (below >= 0) & (right >= 0) & (below_right >= 0)
    return (here != below) & (below != below_right) & (below_right != right) & (right != here) & inside


def bad_corners(S, periodic):
    """The corners (i, j) of degree 4 whose 2x2 block lies inside the image, in raster order."""
    return np.argwhere(defect_corners(*block_ids(S, periodic)))


def split_bad_corners(S, periodic, max_pass=8):
    """Resolve every corner of degree 4 by changing one voxel of its 2x2 block to another id of the block.

    The change kept leaves the fewest degree-4 corners around the changed voxel; among those, the voxel whose own id
    has the least support (voxels of that id in its 3x3 neighbourhood, not across a wall), given the id with the most.
    A change can make a new degree-4 corner next to it, hence up to max_pass sweeps.
    Returns (image, number of changed voxels).
    """
    S = S.copy()
    H, W = S.shape
    changed = 0

    def wrap(i, j):
        """Voxel (i, j) brought into the image on the periodic axes; None when it lies outside on a walled axis."""
        i = i % H if periodic[1] else i
        j = j % W if periodic[0] else j
        return (i, j) if 0 <= i < H and 0 <= j < W else None

    def block(i, j):
        """The voxels (here, below, right, below_right) of corner (i, j); None when one lies outside the image."""
        voxels = [wrap(i, j), wrap(i + 1, j), wrap(i, j + 1), wrap(i + 1, j + 1)]
        return None if None in voxels else voxels

    def degree(voxels):
        """corner_degree of one block, read from S as it is now."""
        here, below, right, below_right = (S.item(c) for c in voxels)
        return (here != below) + (below != below_right) + (below_right != right) + (right != here)

    def support(voxel, g):
        """Voxels of id g among the neighbours of `voxel` in its 3x3 window."""
        ys, xs = window(voxel[0], H, periodic[1]), window(voxel[1], W, periodic[0])
        return sum(S.item(y, x) == g for y in ys for x in xs) - (S.item(voxel) == g)

    def defects_around(voxel):
        """Degree-4 corners among the four corners of `voxel`."""
        i, j = voxel
        blocks = (block(i + di, j + dj) for di in (-1, 0) for dj in (-1, 0))
        return sum(degree(b) == 4 for b in blocks if b is not None)

    def cost(voxel, g):
        """Rank of changing `voxel` to g, lowest first: defects left around the voxel, support of its own id,
        -support of g, g."""
        old = S.item(voxel)
        S[voxel] = g                                            # tried, counted, undone below
        remaining = defects_around(voxel)
        S[voxel] = old
        return remaining, support(voxel, old), -support(voxel, g), g

    for _ in range(max_pass):
        bad = bad_corners(S, periodic).tolist()
        if not bad:
            break
        for i, j in bad:
            voxels = block(i, j)
            if degree(voxels) < 4:
                continue                                       # resolved by an earlier change in this sweep
            ids = {S.item(c) for c in voxels}
            changes = [(c, g) for c in voxels for g in ids - {S.item(c)}]     # every voxel to every other id of its block
            voxel, g = min(changes, key=lambda change: cost(*change))
            S[voxel] = g
            changed += 1
    return S, changed

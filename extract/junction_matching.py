"""Link the junctions of two consecutive layers.

A junction is the same junction for as long as the same three grains meet at it, so most are found again by their
triple. The others were touched by an event between the two layers:
  neighbour switch    the two junctions at the ends of the closing boundary each trade one grain for another
  grain elimination   the n junctions of the grain go, n - 2 new ones appear among its neighbours
In both, an old junction and its replacement share two grains and lie close: the leftovers are paired by the
assignment of least total distance among such pairs. Old junctions left over end, new ones start. Which junction
of a switch keeps which identity is decided by distance alone.
"""
from collections import defaultdict
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment
from .periodic_grid import distance

FORBIDDEN = 1e9                     # cost of a pair the assignment must not make


@dataclass
class Matching:
    """How the junctions of a layer map to those of the next layer."""
    matched: dict                    # jid in prev -> jid in cur
    ended: list                      # jids of prev with no successor
    started: list                    # jids of cur with no predecessor
    changed: set                     # jids of prev whose successor has a different triple (build_graph3d does not read it)


def distances(old, new, shape, periodic):
    """(len(old), len(new)) distances between the positions of two lists of Junction."""
    old_pos = np.array([junction.pos for junction in old]).T[:, :, None]
    new_pos = np.array([junction.pos for junction in new]).T[:, None, :]
    return distance(old_pos, new_pos, shape, periodic)


def id_rows(triples, fill):
    """The id tuples as rows of one array, the shorter ones filled up with `fill` (an id none of them holds). A
    triple has four ids where four grains meet in a 2D graph built without cleanup."""
    width = max(map(len, triples))
    return np.array([triple + (fill,) * (width - len(triple)) for triple in triples])


def shared_grains(old, new):
    """(len(old), len(new)) number of grain ids that the triples of two lists of Junction have in common."""
    old_ids = id_rows([junction.triple for junction in old], -1)           # different fills: padding is never shared
    new_ids = id_rows([junction.triple for junction in new], -2)
    return (old_ids[:, None, :, None] == new_ids[None, :, None, :]).sum((2, 3))


def assign(old_jids, new_jids, cost):
    """Minimum-cost pairing (old jid, new jid); cost is len(old_jids) x len(new_jids), forbidden pairs are dropped."""
    if cost.size == 0:
        return []
    rows, cols = linear_sum_assignment(cost)
    return [(old_jids[i], new_jids[j]) for i, j in zip(rows, cols) if cost[i, j] < FORBIDDEN]


def match_by_triple(prev, cur):
    """Stage 1 of match_junctions: the junctions with the same triple in both layers. A triple found once in each
    is a match; one found several times in a layer (the two junctions of a two-sided grain) is paired by distance.
    Returns (matched: jid in prev -> jid in cur, jids of prev left over, jids of cur left over)."""
    prev_by_triple, cur_by_triple = defaultdict(list), defaultdict(list)
    for junction in prev.junctions.values():
        prev_by_triple[junction.triple].append(junction.jid)
    for junction in cur.junctions.values():
        cur_by_triple[junction.triple].append(junction.jid)

    matched, leftover_prev, leftover_cur = {}, [], []
    for triple, olds in prev_by_triple.items():
        news = cur_by_triple.get(triple, [])
        if len(olds) == 1 and len(news) == 1:
            matched[olds[0]] = news[0]
        elif news:                                                         # the triple several times in a layer: a two-sided grain
            cost = distances([prev.junctions[o] for o in olds], [cur.junctions[n] for n in news], cur.shape, cur.periodic)
            pairs = dict(assign(olds, news, cost))
            matched.update(pairs)
            leftover_prev += [o for o in olds if o not in pairs]
            leftover_cur += [n for n in news if n not in pairs.values()]
        else:
            leftover_prev += olds
    for triple, news in cur_by_triple.items():
        if triple not in prev_by_triple:
            leftover_cur += news
    return matched, leftover_prev, leftover_cur


def match_changed(prev, cur, leftover_prev, leftover_cur, max_jump=None):
    """Stage 2 of match_junctions: the pairs (jid in prev, jid in cur) of leftover junctions whose triples share
    two grains, at minimum total distance. The order of the leftovers decides between equal distances."""
    if not (leftover_prev and leftover_cur):
        return []
    old, new = [prev.junctions[o] for o in leftover_prev], [cur.junctions[n] for n in leftover_cur]
    dist = distances(old, new, cur.shape, cur.periodic)
    allowed = shared_grains(old, new) == 2
    if max_jump is not None:
        allowed &= dist <= max_jump
    return assign(leftover_prev, leftover_cur, np.where(allowed, dist, FORBIDDEN))


def match_junctions(prev, cur, max_jump=None):
    """Link the junctions of Graph2D prev to those of Graph2D cur (same shape and periodicity). Returns a
    Matching.

    Stage 1 matches by triple (match_by_triple). Stage 2 pairs the leftovers whose triples share two grains, by
    minimum total distance (match_changed); max_jump (voxels) optionally forbids pairs farther apart than that.
    """
    matched, leftover_prev, leftover_cur = match_by_triple(prev, cur)
    changed = dict(match_changed(prev, cur, leftover_prev, leftover_cur, max_jump))
    matched.update(changed)
    successors = set(matched.values())
    ended = sorted(jid for jid in prev.junctions if jid not in matched)
    started = sorted(jid for jid in cur.junctions if jid not in successors)
    return Matching(matched, ended, started, set(changed))

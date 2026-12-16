"""Track grains and junctions through the layers of a stack.

track_stack links the slice graphs of consecutive layers (junction_matching) into a Trajectory. Slots: see
trajectory. A slot freed by a junction that ended is handed to a junction that started in the same step, first to
one that shares two grains with it (the GrainGNN convention of a new junction inheriting an old vertex). Grains are
tracked by their id, which is the same in every layer. Events are recorded at the first layer where the new state
is seen:
  eliminate    a grain present in layer k - 1 has no cells in layer k
  two_sided    a grain has exactly two neighbours in layer k and had another number (or did not exist) in k - 1
  enclosed     a grain has exactly one neighbour in layer k and had another number (or did not exist) in k - 1
  switch       two grains, or a grain and the wall, that shared a boundary in layer k - 1 no longer do in layer k
               while both still exist; slots are the junctions at the ends of that boundary and pair_new the
               boundary now joining those two slots, which is the one that opened between the other two grains in
               a clean switch, or (-1, -1) when overlapping events in one step left no boundary between them
  appear       a grain id has cells in layer k > 0 and had none in layer k - 1
Two-sided and enclosed grains, and grains that come in or back, are states GrainGNN cannot hold; graingnn_view
ends them.
"""
import numpy as np
from .slice_graph import build_slice_graph
from .periodic_grid import distance
from .junction_matching import match_junctions
from .trajectory import Trajectory, REPORT_KEYS, EVENT_DTYPE, smooth_tracks, NONE2



def event(kind, k, grain=-1, pair_old=NONE2, pair_new=NONE2, slots=NONE2, n=-1):
    """One row of Trajectory.events, in the field order of EVENT_DTYPE."""
    return (kind, k, grain, pair_old, pair_new, slots, n)


class SlotTable:
    """Hands out junction slots, the lowest freed one before a new one, and numbers the junction tracks."""

    def __init__(self):
        self.n_slots = 0
        self.free = []                                     # slots freed in earlier layers, ascending
        self.next_track = 0

    def open(self):
        """A slot for a junction: the lowest free one, else a new one."""
        if self.free:
            return self.free.pop(0)
        self.n_slots += 1
        return self.n_slots - 1

    def release(self, slots):
        """Add `slots` to the free ones."""
        self.free = sorted(self.free + list(slots))

    def new_track(self):
        """The id of a new junction track."""
        self.next_track += 1
        return self.next_track - 1


def inherits(old, new):
    """True when the triples of two Junctions share two grains: an event replaced the old one by the new one."""
    return len(set(old.triple) & set(new.triple)) == 2


def place_started(started, ended, prev_slot, cur, table):
    """jid -> slot for the junctions of cur that have no predecessor (started).

    ended holds the Junctions of the previous layer that ended in this step. A started junction takes the slot of
    the nearest ended one that it inherits from, else of the nearest ended one, else a slot of the table. The
    slots of the ended junctions that are left go to the table for the later steps.
    """
    chosen = {}
    ended = list(ended)
    for jid in started:
        new = cur.junctions[jid]
        if ended:
            ranks = [(not inherits(old, new), distance(old.pos, new.pos, cur.shape, cur.periodic)) for old in ended]
            best = ended.pop(ranks.index(min(ranks)))
            chosen[jid] = prev_slot[best.jid]
        else:
            chosen[jid] = table.open()
    table.release(prev_slot[old.jid] for old in ended)
    return chosen


def assign_slots(matching, prev, cur, prev_slot, prev_track, table):
    """(jid -> slot, jid -> track) of the junctions of cur from their Matching against prev: a matched junction
    keeps the slot and track of its predecessor, a started junction is placed by place_started and gets a new
    track."""
    slot = {n: prev_slot[o] for o, n in matching.matched.items()}
    track = {n: prev_track[o] for o, n in matching.matched.items()}
    ended = [prev.junctions[o] for o in matching.ended]
    placed = place_started(matching.started, ended, prev_slot, cur, table)
    slot.update(placed)
    track.update({jid: table.new_track() for jid in placed})
    return slot, track


def pairs_between_slots(cur, slot):
    """frozenset of two slots -> the grain pairs of the edges of cur that join them."""
    between = {}
    for edge in cur.edges.values():
        between.setdefault(frozenset((slot[edge.j1], slot[edge.j2])), set()).add(edge.pair)
    return between


def switch_events(k, prev, cur, prev_slot, slot, wall_id=None):
    """Switch events between layers k - 1 and k: boundaries of prev whose two sides, grains with cells in cur or
    the wall, no longer share a boundary. See the module docstring for the slots and pair_new recorded."""
    cur_pairs = {edge.pair for edge in cur.edges.values()}
    lost = [edge for edge in prev.edges.values()
            if edge.pair not in cur_pairs and all(gid in cur.grains or gid == wall_id for gid in edge.pair)]
    if not lost:
        return []
    between = pairs_between_slots(cur, slot)
    events = []
    for edge in lost:
        ends = (prev_slot[edge.j1], prev_slot[edge.j2])
        around = set(prev.junctions[edge.j1].triple) | set(prev.junctions[edge.j2].triple)     # the grains at its two ends
        opened = tuple(sorted(around - set(edge.pair)))
        if opened not in between.get(frozenset(ends), ()):
            opened = NONE2
        events.append(event('switch', k, pair_old=edge.pair, pair_new=opened, slots=ends))
    return events


def grain_events(k, gids, area, n_sides):
    """Grain events at layer k from the per-layer area and side counts: eliminate, appear, two_sided, enclosed."""
    events = []
    if k > 0:
        for r in np.flatnonzero((area[k - 1] > 0) & (area[k] == 0)):
            events.append(event('eliminate', k, grain=gids[r], n=n_sides[k - 1, r]))
        for r in np.flatnonzero((area[k - 1] == 0) & (area[k] > 0)):
            events.append(event('appear', k, grain=gids[r], n=n_sides[k, r]))
    before = n_sides[k - 1] if k > 0 else np.zeros_like(n_sides[k])
    for n, kind in ((2, 'two_sided'), (1, 'enclosed')):
        for r in np.flatnonzero((n_sides[k] == n) & (before != n) & (area[k] > 0)):
            events.append(event(kind, k, grain=gids[r], n=n))
    return events


def layer_rows(cur, slot, track):
    """The junction arrays of one layer in jid order and its edge arrays in eid order, the junctions named by slot."""
    order = sorted(cur.junctions)
    junctions = dict(slot=np.array([slot[j] for j in order], int),
                     track=np.array([track[j] for j in order], int),
                     pos=np.array([cur.junctions[j].pos for j in order]).reshape(-1, 2),
                     pos_raw=np.array([cur.junctions[j].pos_raw for j in order]).reshape(-1, 2),
                     triple=np.array([cur.junctions[j].triple for j in order], int).reshape(-1, 3))
    by_eid = sorted(cur.edges.values(), key=lambda edge: edge.eid)
    edges = dict(edge_slots=np.array([(slot[edge.j1], slot[edge.j2]) for edge in by_eid], np.int32).reshape(-1, 2),
                 edge_pair=np.array([edge.pair for edge in by_eid], np.int32).reshape(-1, 2),
                 edge_len_path=np.array([edge.length_path for edge in by_eid], float),
                 edge_vector=np.array([edge.vector for edge in by_eid], float).reshape(-1, 2))
    return junctions, edges


def pack_layers(junction_layers, edge_layers, n_slots):
    """The arrays that layer_rows gives for every layer as those of a Trajectory: the junction arrays scattered by
    slot into (K, J, ...) arrays, the edge arrays joined, with the offset of each layer."""
    K, J = len(junction_layers), n_slots
    junctions = dict(pos=np.full((K, J, 2), np.nan), pos_raw=np.full((K, J, 2), np.nan),
                     triple=np.full((K, J, 3), -1, np.int32), track=np.full((K, J), -1, np.int32))
    for k, layer in enumerate(junction_layers):
        for name, array in junctions.items():
            array[k, layer['slot']] = layer[name]
    counts = [len(layer['edge_slots']) for layer in edge_layers]
    edges = {name: np.concatenate([layer[name] for layer in edge_layers])
             for name in ('edge_slots', 'edge_pair', 'edge_len_path', 'edge_vector')}
    return dict(junctions, edge_offsets=np.concatenate([[0], np.cumsum(counts)]).astype(np.int64), **edges)


def slice_graphs(field, wall_id=None, known=None, **slice_kwargs):
    """The slice graph of every layer of `field`, as a list of SliceGraph.

    wall_id       passed to build_slice_graph for non-periodic axes
    known         the slice graphs built before, None in the place of each one still to build
    slice_kwargs  further arguments of build_slice_graph (cleanup, fit_len, refine)
    """
    known = known if known is not None else [None] * field.nk
    return [graph if graph is not None else build_slice_graph(field.ids[k], field.periodic, wall_id=wall_id, **slice_kwargs)
            for k, graph in enumerate(known)]


def grain_table(field, wall_id=None):
    """The grains of a stack, the wall excluded. Returns (gids: their ids in ascending order, row: id -> row in
    gids, theta: (G, 2) orientation of each grain, nan where field.theta has none)."""
    gids = np.unique(field.ids)
    if wall_id is not None:
        gids = gids[gids != wall_id]
    row = {int(g): r for r, g in enumerate(gids)}
    theta = np.full((len(gids), 2), np.nan)
    for g, r in row.items():
        if g in field.theta:
            theta[r] = field.theta[g]
    return gids, row, theta


def grain_layers(graphs, row):
    """The arrays of a Trajectory that the slice graphs give without tracking: valid, report, area, centroid,
    n_sides. row is id -> grain row (grain_table)."""
    K, G = len(graphs), len(row)
    valid = np.zeros(K, bool)
    report = np.zeros((K, len(REPORT_KEYS)), np.int32)
    area = np.zeros((K, G), np.int32)
    centroid = np.full((K, G, 2), np.nan)
    n_sides = np.zeros((K, G), np.int16)
    for k, graph in enumerate(graphs):
        valid[k] = graph.valid
        report[k] = [graph.report.get(key, 0) for key in REPORT_KEYS]
        for grain in graph.grains.values():
            r = row[grain.gid]
            area[k, r] = grain.area
            centroid[k, r] = grain.centroid
            n_sides[k, r] = len(grain.neighbours)
    return dict(valid=valid, report=report, area=area, centroid=centroid, n_sides=n_sides)


def track_stack(field, wall_id=None, max_jump=None, smooth=0, verbose=False, graphs=None, **slice_kwargs):
    """The slice graphs of `field` linked into a Trajectory.

    field         extract.grain_field.Field
    wall_id       passed to build_slice_graph for non-periodic axes
    max_jump      cells; the farthest a junction may move between layers while changing its triple (None: no limit;
                  sharing two grains already confines the candidates to one grain boundary)
    smooth        window in layers for smooth_tracks, odd (0 or 1: no smoothing)
    graphs        the slice graphs when already built (slice_graphs with the same wall_id and slice_kwargs)
    slice_kwargs  further arguments of build_slice_graph (cleanup, fit_len, refine)
    """
    graphs = slice_graphs(field, wall_id, graphs, **slice_kwargs)
    gids, row, theta = grain_table(field, wall_id)
    grains = grain_layers(graphs, row)
    junction_layers, edge_layers, events = [], [], []
    table = SlotTable()
    prev, prev_slot, prev_track = None, None, None

    for k, cur in enumerate(graphs):
        if prev is None:                                                   # layer 0: one slot and track per junction
            slot = {jid: table.open() for jid in sorted(cur.junctions)}
            track = {jid: table.new_track() for jid in sorted(cur.junctions)}
        else:
            matching = match_junctions(prev, cur, max_jump)
            slot, track = assign_slots(matching, prev, cur, prev_slot, prev_track, table)
            events += switch_events(k, prev, cur, prev_slot, slot, wall_id)
        events += grain_events(k, gids, grains['area'], grains['n_sides'])

        junctions, edges = layer_rows(cur, slot, track)
        junction_layers.append(junctions)
        edge_layers.append(edges)
        prev, prev_slot, prev_track = cur, slot, track
        if verbose:
            print(f'layer {k}: {len(cur.junctions)} junctions, {len(cur.grains)} grains, '
                  f'{"valid" if cur.valid else "INVALID"}, slots {table.n_slots}')

    traj = Trajectory(shape=graphs[0].shape, periodic=field.periodic, cell=field.cell, dz=field.dz, z0=field.z0,
                      source=field.source, gids=gids.astype(np.int32), theta=theta, events=np.array(events, dtype=EVENT_DTYPE),
                      **grains, **pack_layers(junction_layers, edge_layers, table.n_slots))
    if smooth > 1:
        smooth_tracks(traj, smooth)
    return traj

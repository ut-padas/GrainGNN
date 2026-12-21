"""The run graph: the tracked graph of one stack with the parameters of its run, written by python -m extract.graph and
read by the sample builder.

Everything is indexed by layer k and, for junctions, by slot. A slot is a row that a junction occupies for as long
as it is tracked; when the junction vanishes, the slot is handed to a junction created by the same event (or kept
free for a later one). This is the form GrainGNN consumes: a fixed set of junction rows whose occupants come and
go. The `track` array distinguishes successive occupants of the same slot. Grains are indexed by row in `gids`.
Positions are in cells of the (padded, when walled) slice image; heights are in um. The run parameters are kept as
given (units: exaca_reader); features and their scaling are chosen when the dataset is built.

Track grains and junctions through the layers of a stack.

track_stack links the slice graphs of consecutive layers (junction_matching) into a Trajectory. Slots: see
Trajectory. A slot freed by a junction that ended is handed to a junction that started in the same step, first to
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
Two-sided and enclosed grains, and grains that come in or back, are states GrainGNN cannot hold; grain_removal
ends them.
"""
from dataclasses import dataclass, field
import json, os
import numpy as np
from .graph2d import build_slice_graph
from .periodic_grid import distance
from .junction_matching import match_junctions

# Counts kept per layer from the report of its slice graph (build_slice_graph).
REPORT_KEYS = ('junctions', 'edges', 'grains', 'island_cells', 'corner_cells', 'lenses', 'enclosed',
               'duplicate_triples')
FIDELITY_KEYS = ('painted',       # cells whose id the GrainGNN view changed
                 'lost',          # cells whose id in the drawing differs from the original
                 'lost_view',     # cells whose id in the drawing differs from the view
                 'untiled',       # cells covered by no polygon or by several
                 'grains',        # grains with cells in the original layer
                 'lost_grains')   # of those, the grains with no cell in the drawing
NONE2 = (-1, -1)                  # a pair or the two slots of an event row that does not have one
EVENT_DTYPE = np.dtype([('kind', 'U10'),            # eliminate, two_sided, enclosed, switch, appear
                        ('k', np.int32),            # first layer where the new state is seen
                        ('grain', np.int32),        # the grain concerned, -1 for a switch
                        ('pair_old', np.int32, 2),  # switch: grains separated by the edge before (-1 otherwise)
                        ('pair_new', np.int32, 2),  # switch: grains separated by the edge after
                        ('slots', np.int32, 2),     # switch: the two junction slots at the ends of the edge
                        ('n', np.int32)])           # eliminate: sides before; appear/two_sided/enclosed: sides now

# The arrays of a saved run graph, under the names of the Trajectory fields: those always written, those written when set.
ARRAY_FIELDS = ('valid', 'report', 'gids', 'theta', 'area', 'centroid', 'n_sides', 'pos', 'pos_raw', 'triple',
                'track', 'edge_offsets', 'edge_slots', 'edge_pair', 'edge_len_path', 'edge_vector', 'events')
OPTIONAL_FIELDS = ('fidelity',)


@dataclass
class Trajectory:
    """Grain and junction tracks of one stack; see the module docstring for the indexing."""
    shape: tuple                 # (H, W) of the slice images used for positions
    periodic: tuple              # (x, y)
    cell: float                  # um per cell in the plane
    dz: float                    # um between layers
    z0: float                    # height of layer 0 (um)
    source: str                  # path of the VTK file the stack was read from (Field.source)
    valid: np.ndarray            # (K,) bool: the slice graph of the layer is valid and the layer is within the GrainGNN view
    report: np.ndarray           # (K, len(REPORT_KEYS)) int: counts from the report of the layer's slice graph
    gids: np.ndarray             # (G,) grain id of each grain row
    theta: np.ndarray            # (G, 2) theta_x, theta_z in radians, nan when unknown
    area: np.ndarray             # (K, G) cells, 0 when the grain is absent
    centroid: np.ndarray         # (K, G, 2) mean of the junction positions, nan when absent
    n_sides: np.ndarray          # (K, G) number of neighbours, 0 when absent
    pos: np.ndarray              # (K, J, 2) refined junction position, nan when the slot is empty
    pos_raw: np.ndarray          # (K, J, 2) corner-based position
    triple: np.ndarray           # (K, J, 3) sorted grain ids, -1 when empty
    track: np.ndarray            # (K, J) id of the junction occupying the slot, -1 when empty
    edge_offsets: np.ndarray     # (K + 1,) edges of layer k are rows edge_offsets[k]:edge_offsets[k + 1]
    edge_slots: np.ndarray       # (E, 2) junction slots at the two ends
    edge_pair: np.ndarray        # (E, 2) grains separated by the edge
    edge_len_path: np.ndarray    # (E,) length along the pixel boundary (cells)
    edge_vector: np.ndarray      # (E, 2) from pos of the first slot to the periodic image of pos of the second
                                 # that the boundary reaches
    events: np.ndarray           # structured, EVENT_DTYPE
    fidelity: np.ndarray = None     # (K, len(FIDELITY_KEYS)) int, what the graph drawn back onto the cells loses (fidelity)
    name: str = ''                  # run name
    params: dict = field(default_factory=dict)   # run parameters as given: numbers and text

    @property
    def n_layers(self):
        return self.area.shape[0]

    @property
    def n_slots(self):
        return self.pos.shape[1]

    def heights(self):
        """(K,) height of each layer (um)."""
        return self.z0 + self.dz * np.arange(self.n_layers)

    def alive(self):
        """(K, G) bool: the grain has cells in the layer."""
        return self.area > 0

    def occupied(self):
        """(K, J) bool: the slot holds a junction in the layer."""
        return self.track >= 0

    def edges_of(self, k):
        """Rows of the edge arrays belonging to layer k."""
        return slice(int(self.edge_offsets[k]), int(self.edge_offsets[k + 1]))

    def events_of(self, kind):
        """The events of one kind (EVENT_DTYPE)."""
        return self.events[self.events['kind'] == kind]

    def save(self, path):
        """One compressed npz, written whole or not at all."""
        # report_keys, fidelity_keys: the columns of report and fidelity, for other readers of the file
        meta = dict(shape=list(self.shape), periodic=list(self.periodic), cell=self.cell, dz=self.dz, z0=self.z0,
                    source=self.source, report_keys=list(REPORT_KEYS),
                    fidelity_keys=list(FIDELITY_KEYS), name=self.name, params=self.params)
        arrays = {name: getattr(self, name) for name in ARRAY_FIELDS}
        arrays.update({name: getattr(self, name) for name in OPTIONAL_FIELDS if getattr(self, name) is not None})
        tmp = f'{path}.tmp'
        with open(tmp, 'wb') as f:
            np.savez_compressed(f, meta=json.dumps(meta), **arrays)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path):
        """The Trajectory saved at `path`; name and params are empty for a file saved without them. ValueError for a
        file that is not a run graph of this version."""
        with np.load(path, allow_pickle=False) as data:
            meta = saved_meta(data, path)
            missing = [name for name in ARRAY_FIELDS if name not in data]
            if missing:
                raise ValueError(f'{path}: a run graph of another version, without {", ".join(missing)}')
            arrays = {name: data[name] for name in ARRAY_FIELDS}
            arrays.update({name: data[name] for name in OPTIONAL_FIELDS if name in data})
        # Report and fidelity columns by name: a run graph saved with other columns loads in this version's layout.
        arrays['report'] = named_columns(arrays['report'], meta.get('report_keys', REPORT_KEYS), REPORT_KEYS, path)
        if 'fidelity' in arrays:
            saved = meta.get('fidelity_keys', FIDELITY_KEYS)
            arrays['fidelity'] = named_columns(arrays['fidelity'], saved, FIDELITY_KEYS, path)
        return cls(shape=tuple(meta['shape']), periodic=tuple(meta['periodic']), cell=meta['cell'], dz=meta['dz'],
                   z0=meta['z0'], source=meta['source'],
                   name=meta.get('name', ''), params=meta.get('params', {}), **arrays)


def named_columns(table, saved, wanted, path):
    """The columns `wanted` of a table saved with the columns `saved`."""
    saved = list(saved)
    missing = [key for key in wanted if key not in saved]
    if missing:
        raise ValueError(f'{path}: a run graph of another version, without {", ".join(missing)}')
    return table[:, [saved.index(key) for key in wanted]]


def saved_meta(data, path):
    """The meta entry of an open npz file; ValueError for a file that is not a run graph."""
    if 'meta' not in data:
        raise ValueError(f'{path}: not a run graph')
    return json.loads(str(data['meta']))


def read_meta(path):
    """The scalar entries of a saved Trajectory (name, params, shape, ...) without its arrays."""
    with np.load(path, allow_pickle=False) as data:
        return saved_meta(data, path)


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


def track_stack(field, wall_id=None, max_jump=None, verbose=False, graphs=None, **slice_kwargs):
    """The slice graphs of `field` linked into a Trajectory.

    field         extract.voxel_grid.Field
    wall_id       passed to build_slice_graph for non-periodic axes
    max_jump      cells; the farthest a junction may move between layers while changing its triple (None: no limit;
                  sharing two grains already confines the candidates to one grain boundary)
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
    return traj

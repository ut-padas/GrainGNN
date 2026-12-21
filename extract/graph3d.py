"""The 3D graph: the 2D graphs of all layers of a run linked into one, with the parameters of the run. Written by
python -m extract.graph and read by the sample builder.

Everything is indexed by layer k. A junction is a row of the junction arrays, its own from the layer it starts in to
the layer it ends in, whatever its grains (a neighbour switch changes one of them); elsewhere the row is empty. A
grain is a row in `gids`: its id is the same in every layer. Positions are in voxels of the layer (padded, when
walled); heights are in um. The run parameters are kept as given (units: exaca_reader); features and their scaling
are chosen when the dataset is built.

build_graph3d links the 2D graphs of consecutive layers (junction_matching). Events are recorded at the first layer
where the new state is seen:
  eliminate    a grain present in layer k - 1 has no voxels in layer k
  two_sided    a grain has exactly two neighbours in layer k and had another number (or did not exist) in k - 1
  enclosed     a grain has exactly one neighbour in layer k and had another number (or did not exist) in k - 1
  switch       two grains, or a grain and the wall, that shared an edge in layer k - 1 no longer do in layer k while
               both still exist; junctions are those at the ends of that edge and pair_new the edge now joining the
               two, which is the one that opened between the other two grains in a clean switch, or (-1, -1) when
               overlapping events in one step left no edge between them
  appear       a grain id has voxels in layer k > 0 and had none in layer k - 1
GrainGNN cannot hold two-sided and enclosed grains, nor grains that come in or back; grain_removal ends them.
"""
from dataclasses import dataclass, field
import json, os
import numpy as np
from .graph2d import build_graph2d
from .junction_matching import match_junctions

# Counts kept per layer from the report of its 2D graph (build_graph2d).
REPORT_KEYS = ('junctions', 'edges', 'grains', 'island_voxels', 'corner_voxels', 'two_sided', 'enclosed',
               'duplicate_triples')
FIDELITY_KEYS = ('painted',       # voxels whose id changed by grain removal
                 'lost',          # voxels whose id in the drawing differs from the original
                 'lost_drawing',  # voxels whose id in the drawing differs from the grid after grain removal
                 'untiled',       # voxels covered by no polygon or by several
                 'grains',        # grains with voxels in the original layer
                 'lost_grains')   # of those, the grains with no voxel in the drawing
NONE2 = (-1, -1)                  # a pair or the two junctions of an event row that does not have one
EVENT_DTYPE = np.dtype([('kind', 'U10'),            # eliminate, two_sided, enclosed, switch, appear
                        ('k', np.int32),            # first layer where the new state is seen
                        ('grain', np.int32),        # the grain concerned, -1 for a switch
                        ('pair_old', np.int32, 2),  # switch: grains separated by the edge before (-1 otherwise)
                        ('pair_new', np.int32, 2),  # switch: grains separated by the edge after
                        ('junctions', np.int32, 2),     # switch: the junctions at the two ends of the edge
                        ('n', np.int32)])           # eliminate: sides before; appear/two_sided/enclosed: sides now

# The arrays of a saved 3D graph, under the names of the Graph3D fields: those always written, those written when set.
ARRAY_FIELDS = ('valid', 'report', 'gids', 'theta', 'area', 'centroid', 'n_sides', 'pos', 'pos_corner', 'triple',
                'edge_offsets', 'edge_junctions', 'edge_pair', 'edge_len_path', 'edge_vector', 'events')
OPTIONAL_FIELDS = ('fidelity',)


@dataclass
class Graph3D:
    """The grains, junctions and edges of one run over its layers; see the module docstring for the indexing."""
    shape: tuple                 # (H, W) of the layer images used for positions
    periodic: tuple              # (x, y)
    voxel_size: float            # um per voxel in the plane
    dz: float                    # um between layers
    z0: float                    # height of layer 0 (um)
    source: str                  # path of the VTK file the grid was read from (VoxelGrid.source)
    valid: np.ndarray            # (K,) bool: the 2D graph of the layer is valid and its grains are not all dead
    report: np.ndarray           # (K, len(REPORT_KEYS)) int: counts from the report of the layer's 2D graph
    gids: np.ndarray             # (G,) grain id of each grain row
    theta: np.ndarray            # (G, 2) theta_x, theta_z in radians, nan when unknown
    area: np.ndarray             # (K, G) voxels, 0 when the grain is absent
    centroid: np.ndarray         # (K, G, 2) mean of the junction positions, nan when absent
    n_sides: np.ndarray          # (K, G) number of neighbours, 0 when absent
    pos: np.ndarray              # (K, J, 2) refined junction position, nan where the junction does not exist
    pos_corner: np.ndarray       # (K, J, 2) corner-based position
    triple: np.ndarray           # (K, J, 3) sorted grain ids, -1 where the junction does not exist
    edge_offsets: np.ndarray     # (K + 1,) edges of layer k are rows edge_offsets[k]:edge_offsets[k + 1]
    edge_junctions: np.ndarray   # (E, 2) the junctions at the two ends
    edge_pair: np.ndarray        # (E, 2) grains separated by the edge
    edge_len_path: np.ndarray    # (E,) length along the voxel sides (voxels)
    edge_vector: np.ndarray      # (E, 2) from pos of the first junction to the periodic image of pos of the second
                                 # that the boundary reaches
    events: np.ndarray              # structured, EVENT_DTYPE
    fidelity: np.ndarray = None     # (K, len(FIDELITY_KEYS)) int, what the graph drawn back onto the voxels loses (fidelity)
    name: str = ''                  # run name
    params: dict = field(default_factory=dict)   # run parameters as given: numbers and text

    @property
    def n_layers(self):
        return self.area.shape[0]

    @property
    def n_junctions(self):
        return self.pos.shape[1]

    def heights(self):
        """(K,) height of each layer (um)."""
        return self.z0 + self.dz * np.arange(self.n_layers)

    def alive(self):
        """(K, G) bool: the grain has voxels in the layer."""
        return self.area > 0

    def present(self):
        """(K, J) bool: the junction exists in the layer."""
        return self.triple[..., 0] >= 0

    def edges_of(self, k):
        """Rows of the edge arrays belonging to layer k."""
        return slice(int(self.edge_offsets[k]), int(self.edge_offsets[k + 1]))

    def events_of(self, kind):
        """The events of one kind (EVENT_DTYPE)."""
        return self.events[self.events['kind'] == kind]

    def save(self, path):
        """One compressed npz, written whole or not at all."""
        # report_keys, fidelity_keys: the columns of report and fidelity, for other readers of the file
        meta = dict(shape=list(self.shape), periodic=list(self.periodic), voxel_size=self.voxel_size, dz=self.dz, z0=self.z0,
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
        """The Graph3D saved at `path`; name and params are empty for a file saved without them. ValueError for a
        file that is not a 3D graph of this version."""
        with np.load(path, allow_pickle=False) as data:
            meta = saved_meta(data, path)
            missing = [name for name in ARRAY_FIELDS if name not in data]
            if missing:
                raise ValueError(f'{path}: a 3D graph of another version, without {", ".join(missing)}: extract the run again')
            arrays = {name: data[name] for name in ARRAY_FIELDS}
            arrays.update({name: data[name] for name in OPTIONAL_FIELDS if name in data})
        # Report and fidelity columns by name: a 3D graph saved with other columns loads in this version's layout.
        arrays['report'] = named_columns(arrays['report'], meta.get('report_keys', REPORT_KEYS), REPORT_KEYS, path)
        if 'fidelity' in arrays:
            saved = meta.get('fidelity_keys', FIDELITY_KEYS)
            arrays['fidelity'] = named_columns(arrays['fidelity'], saved, FIDELITY_KEYS, path)
        return cls(shape=tuple(meta['shape']), periodic=tuple(meta['periodic']), voxel_size=meta['voxel_size'], dz=meta['dz'],
                   z0=meta['z0'], source=meta['source'],
                   name=meta.get('name', ''), params=meta.get('params', {}), **arrays)


def named_columns(table, saved, wanted, path):
    """The columns `wanted` of a table saved with the columns `saved`."""
    saved = list(saved)
    missing = [key for key in wanted if key not in saved]
    if missing:
        raise ValueError(f'{path}: a 3D graph of another version, without {", ".join(missing)}: extract the run again')
    return table[:, [saved.index(key) for key in wanted]]


def saved_meta(data, path):
    """The meta entry of an open npz file; ValueError for a file that is not a 3D graph."""
    if 'meta' not in data:
        raise ValueError(f'{path}: not a 3D graph')
    return json.loads(str(data['meta']))


def read_meta(path):
    """The scalar entries of a saved Graph3D (name, params, shape, ...) without its arrays."""
    with np.load(path, allow_pickle=False) as data:
        return saved_meta(data, path)


def event(kind, k, grain=-1, pair_old=NONE2, pair_new=NONE2, junctions=NONE2, n=-1):
    """One row of Graph3D.events, in the field order of EVENT_DTYPE."""
    return (kind, k, grain, pair_old, pair_new, junctions, n)


def junction_rows(matching, prev_row, n_rows):
    """jid -> row of the 3D graph for the junctions of a layer, from their Matching against the layer below: a matched
    junction keeps the row of its predecessor, a started one gets a new row, from n_rows on."""
    row = {new: prev_row[old] for old, new in matching.matched.items()}
    row.update({jid: n_rows + i for i, jid in enumerate(matching.started)})
    return row


def pairs_between(cur, row):
    """frozenset of two junction rows -> the grain pairs of the edges of cur that join them."""
    between = {}
    for edge in cur.edges.values():
        between.setdefault(frozenset((row[edge.j1], row[edge.j2])), set()).add(edge.pair)
    return between


def switch_events(k, prev, cur, prev_row, row, wall_id=None):
    """Switch events between layers k - 1 and k: edges of prev whose two sides, grains with voxels in cur or the wall,
    no longer share an edge. See the module docstring for the junctions and pair_new recorded."""
    cur_pairs = {edge.pair for edge in cur.edges.values()}
    lost = [edge for edge in prev.edges.values()
            if edge.pair not in cur_pairs and all(gid in cur.grains or gid == wall_id for gid in edge.pair)]
    if not lost:
        return []
    between = pairs_between(cur, row)
    events = []
    for edge in lost:
        ends = (prev_row[edge.j1], prev_row[edge.j2])
        around = set(prev.junctions[edge.j1].triple) | set(prev.junctions[edge.j2].triple)     # the grains at its two ends
        opened = tuple(sorted(around - set(edge.pair)))
        if opened not in between.get(frozenset(ends), ()):
            opened = NONE2
        events.append(event('switch', k, pair_old=edge.pair, pair_new=opened, junctions=ends))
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


def layer_arrays(cur, row):
    """The junction arrays of one layer in jid order and its edge arrays in eid order, the junctions named by row."""
    order = sorted(cur.junctions)
    junctions = dict(row=np.array([row[j] for j in order], int),
                     pos=np.array([cur.junctions[j].pos for j in order]).reshape(-1, 2),
                     pos_corner=np.array([cur.junctions[j].pos_corner for j in order]).reshape(-1, 2),
                     triple=np.array([cur.junctions[j].triple for j in order], int).reshape(-1, 3))
    by_eid = sorted(cur.edges.values(), key=lambda edge: edge.eid)
    edges = dict(edge_junctions=np.array([(row[edge.j1], row[edge.j2]) for edge in by_eid], np.int32).reshape(-1, 2),
                 edge_pair=np.array([edge.pair for edge in by_eid], np.int32).reshape(-1, 2),
                 edge_len_path=np.array([edge.length_path for edge in by_eid], float),
                 edge_vector=np.array([edge.vector for edge in by_eid], float).reshape(-1, 2))
    return junctions, edges


def pack_layers(junction_layers, edge_layers, n_junctions):
    """The arrays that layer_arrays gives for every layer as those of a Graph3D: the junction arrays scattered by row
    into (K, J, ...) arrays, the edge arrays joined, with the offset of each layer."""
    K, J = len(junction_layers), n_junctions
    junctions = dict(pos=np.full((K, J, 2), np.nan), pos_corner=np.full((K, J, 2), np.nan),
                     triple=np.full((K, J, 3), -1, np.int32))
    for k, layer in enumerate(junction_layers):
        for name, array in junctions.items():
            array[k, layer['row']] = layer[name]
    counts = [len(layer['edge_junctions']) for layer in edge_layers]
    edges = {name: np.concatenate([layer[name] for layer in edge_layers])
             for name in ('edge_junctions', 'edge_pair', 'edge_len_path', 'edge_vector')}
    return dict(junctions, edge_offsets=np.concatenate([[0], np.cumsum(counts)]).astype(np.int64), **edges)


def build_graphs2d(grid, wall_id=None, known=None, **graph2d_kwargs):
    """The 2D graph of every layer of `grid`, as a list of Graph2D.

    wall_id       passed to build_graph2d for non-periodic axes
    known         the 2D graphs built before, None in the place of each one still to build
    graph2d_kwargs  further arguments of build_graph2d (cleanup, fit_len, refine)
    """
    known = known if known is not None else [None] * grid.nk
    return [graph if graph is not None else build_graph2d(grid.ids[k], grid.periodic, wall_id=wall_id, **graph2d_kwargs)
            for k, graph in enumerate(known)]


def grain_table(grid, wall_id=None):
    """The grains of a voxel grid, the wall excluded. Returns (gids: their ids in ascending order, row: id -> row in
    gids, theta: (G, 2) orientation of each grain, nan where grid.theta has none)."""
    gids = np.unique(grid.ids)
    if wall_id is not None:
        gids = gids[gids != wall_id]
    row = {int(g): r for r, g in enumerate(gids)}
    theta = np.full((len(gids), 2), np.nan)
    for g, r in row.items():
        if g in grid.theta:
            theta[r] = grid.theta[g]
    return gids, row, theta


def grain_layers(graphs2d, row):
    """The arrays of a Graph3D that the 2D graphs give before they are linked: valid, report, area, centroid,
    n_sides. row is id -> grain row (grain_table)."""
    K, G = len(graphs2d), len(row)
    valid = np.zeros(K, bool)
    report = np.zeros((K, len(REPORT_KEYS)), np.int32)
    area = np.zeros((K, G), np.int32)
    centroid = np.full((K, G, 2), np.nan)
    n_sides = np.zeros((K, G), np.int16)
    for k, graph in enumerate(graphs2d):
        valid[k] = graph.valid
        report[k] = [graph.report.get(key, 0) for key in REPORT_KEYS]
        for grain in graph.grains.values():
            r = row[grain.gid]
            area[k, r] = grain.area
            centroid[k, r] = grain.centroid
            n_sides[k, r] = len(grain.neighbours)
    return dict(valid=valid, report=report, area=area, centroid=centroid, n_sides=n_sides)


def build_graph3d(grid, wall_id=None, max_jump=None, verbose=False, graphs2d=None, **graph2d_kwargs):
    """The 2D graphs of `grid` linked into a Graph3D.

    grid          extract.voxel_grid.VoxelGrid
    wall_id       passed to build_graph2d for non-periodic axes
    max_jump      voxels; the farthest a junction may move between layers while changing its triple (None: no limit;
                  sharing two grains already confines the candidates to one grain boundary)
    graphs2d      the 2D graphs when already built (build_graphs2d with the same wall_id and graph2d_kwargs)
    graph2d_kwargs  further arguments of build_graph2d (cleanup, fit_len, refine)
    """
    graphs2d = build_graphs2d(grid, wall_id, graphs2d, **graph2d_kwargs)
    gids, grain_row, theta = grain_table(grid, wall_id)
    grains = grain_layers(graphs2d, grain_row)
    junction_layers, edge_layers, events = [], [], []
    prev, prev_row, n_junctions = None, None, 0

    for k, cur in enumerate(graphs2d):
        if prev is None:
            row = {jid: i for i, jid in enumerate(sorted(cur.junctions))}
        else:
            row = junction_rows(match_junctions(prev, cur, max_jump), prev_row, n_junctions)
            events += switch_events(k, prev, cur, prev_row, row, wall_id)
        n_junctions = max([n_junctions, *(j + 1 for j in row.values())])
        events += grain_events(k, gids, grains['area'], grains['n_sides'])

        junctions, edges = layer_arrays(cur, row)
        junction_layers.append(junctions)
        edge_layers.append(edges)
        prev, prev_row = cur, row
        if verbose:
            print(f'layer {k}: {len(cur.junctions)} junctions, {len(cur.grains)} grains, '
                  f'{"valid" if cur.valid else "INVALID"}, junctions so far {n_junctions}')

    return Graph3D(shape=graphs2d[0].shape, periodic=grid.periodic, voxel_size=grid.voxel_size, dz=grid.dz, z0=grid.z0,
                   source=grid.source, gids=gids.astype(np.int32), theta=theta, events=np.array(events, dtype=EVENT_DTYPE),
                   **grains, **pack_layers(junction_layers, edge_layers, n_junctions))

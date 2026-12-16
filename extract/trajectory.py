"""The run graph: the tracked graph of one stack with the parameters of its run, written by python -m extract.graph and
read by the sample builder.

Everything is indexed by layer k and, for junctions, by slot. A slot is a row that a junction occupies for as long
as it is tracked; when the junction vanishes, the slot is handed to a junction created by the same event (or kept
free for a later one). This is the form GrainGNN consumes: a fixed set of junction rows whose occupants come and
go. The `track` array distinguishes successive occupants of the same slot. Grains are indexed by row in `gids`.
Positions are in cells of the (padded, when walled) slice image; heights are in um. The run parameters are kept as
given (units: exaca_reader); features and their scaling are chosen when the dataset is built.
"""
from dataclasses import dataclass, field
import json, os
import numpy as np
from scipy.signal import savgol_filter
from .periodic_grid import wrap_delta, wrap_point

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
OPTIONAL_FIELDS = ('pos_smooth', 'fidelity')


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
                                 # that the boundary reaches; for other positions of the two junctions (pos_smooth):
                                 # periodic_grid.image_near(their difference, edge_vector)
    events: np.ndarray           # structured, EVENT_DTYPE
    pos_smooth: np.ndarray = None   # (K, J, 2) after smooth_tracks, else None
    fidelity: np.ndarray = None     # (K, len(FIDELITY_KEYS)) int, what the graph drawn back onto the cells loses (fidelity)
    smooth_window: int = 0          # window of smooth_tracks in layers, 0 when not smoothed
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
                    source=self.source, smooth_window=self.smooth_window, report_keys=list(REPORT_KEYS),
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
                   z0=meta['z0'], source=meta['source'], smooth_window=meta['smooth_window'],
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


def unwrap(points, shape, periodic):
    """Make a sequence of positions continuous across periodic seams: each step is taken the short way round."""
    H, W = shape
    steps = np.diff(points, axis=0)
    steps[:, 0] = wrap_delta(steps[:, 0], W, periodic[0])
    steps[:, 1] = wrap_delta(steps[:, 1], H, periodic[1])
    return points[0] + np.vstack([np.zeros(2), np.cumsum(steps, axis=0)])


def track_segments(traj, slot):
    """Runs of layers [a, b) over which the slot holds the same junction with the same triple."""
    occupied = traj.track[:, slot] >= 0
    same = (traj.track[1:, slot] == traj.track[:-1, slot]) & np.all(traj.triple[1:, slot] == traj.triple[:-1, slot], axis=1)
    starts = np.flatnonzero(occupied & ~np.concatenate([[False], same]))
    ends = np.flatnonzero(occupied & ~np.concatenate([same, [False]])) + 1
    return list(zip(starts.tolist(), ends.tolist()))


def smooth_tracks(traj, window):
    """Fill pos_smooth: each junction track of `pos` fitted along z by a straight line over `window` layers centred
    on the layer (Savitzky-Golay of order 1; at the ends of a track, the line of the last full window).

    Tracks are cut where the junction changes its triple. A track shorter than the window takes the largest odd
    window it holds; one of fewer than 3 layers is copied. The window is odd: an even one is not centred on the
    layer and moves every position by half a layer's drift.
    """
    window = int(window)
    if window < 1 or window % 2 == 0:
        raise ValueError(f'smoothing window {window}: an odd number of layers')
    smooth = np.full_like(traj.pos, np.nan)
    for slot in range(traj.n_slots):
        for a, b in track_segments(traj, slot):
            points = unwrap(traj.pos[a:b, slot], traj.shape, traj.periodic)
            length = b - a
            fit_window = min(window, length if length % 2 else length - 1)
            if fit_window >= 3:
                points = savgol_filter(points, fit_window, 1, axis=0, mode='interp')
            smooth[a:b, slot] = wrap_point(points.T, traj.shape, traj.periodic).T
    traj.pos_smooth = smooth
    traj.smooth_window = window
    return traj

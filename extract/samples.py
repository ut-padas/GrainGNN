"""GrainGNN training samples from a run graph.

A sample is the state of one layer k with the labels of layer k + span, in the attribute layout of
graph_datastruct.GrainHeterograph so that train.py and data_loader.py read it unchanged:
  features   grain: x, y, z, area, cosx, sinx, cosz, sinz, span, darea     joint: x, y, z, <run parameters>, span, dx, dy
  targets    grain: darea (x20)                                            joint: dx, dy (x5)
  events     grain_event  1 for a grain without cells at k + span
             edge_event   by what joins the two junctions of the edge at k + span:
                            1     a boundary between another pair of grains, both grains of the old pair still there
                                  (a neighbour switch)
                            0     any other boundary: the same pair, or a pair that changed because one of its grains
                                  was eliminated (the grain event covers that)
                            -100  none, or one of the two junctions is gone (NO_EDGE)
             edge         change of the straight edge length (x2.5); the new length counts negative through a switch
  masks      grain: has cells at k.  joint: the slot holds the same junction with the same triple at k and
             k + span.  edge: edge_event >= 0.
  edges      grain -> joint (push) and joint -> grain (pull) for the three grains of every junction, weighted by
             the junction-to-centroid distance; joint -> joint (connect) in both directions, weighted by the
             straight length.
Units: positions in the unit square (cells / image size), area as a fraction of the slice, z and span as
fractions of Z_RANGE_UM (the height of the paper's trajectories: 120 frames of 0.4 um). The run parameters are
scaled by their features (features.py; default G, V as in the paper). Displacements are the shortest periodic
difference, edge lengths those of the edge vectors, and positions stay in the unit square.
vertex2joint names the grains 1..G (row + 1, in the row order of the Trajectory); `gids` keeps the original ids. The
history columns (darea, dx, dy) hold the change over the previous span, zero for a junction that was not there and
where k < span. A junction that is gone at k + span carries the legacy signature target -5 * (x, y), i.e. a zero
next row, and has mask 0.
One span per run, chosen by the paper's rule unless given (calibrate_span).
"""
import numpy as np
from dataclasses import dataclass
from types import SimpleNamespace
from .periodic_grid import image_near, unit_delta
from .features import as_features, feature_values

GRAIN_FEATURES = ['x', 'y', 'z', 'area', 'cosx', 'sinx', 'cosz', 'sinz', 'span']
PARAM_FEATURES = ('G', 'V')                       # default run parameters on the junctions, between z and span
HISTORY = {'grain': ['darea'], 'joint': ['dx', 'dy']}
TARGETS = {'grain': ['darea'], 'joint': ['dx', 'dy']}
SCALING = {'grain': 20, 'joint': 5}               # the targets are multiplied by these
EDGE_SCALING = 0.5 * SCALING['joint']             # and the change of an edge length by this
EDGE_TYPES = [('grain', 'push', 'joint'), ('joint', 'pull', 'grain'), ('joint', 'connect', 'joint')]
PUSH, PULL, CONNECT = EDGE_TYPES
Z_RANGE_UM = 48.0                                 # default height that z and span are fractions of
SPAN_CHOICES_UM = (2.4, 3.2, 4.0, 4.8, 6.0, 8.0, 9.6, 12.0, 16.0, 24.0, 48.0)     # the paper's 6..120 frames
MAX_SWITCHES, MAX_ELIMINATIONS = 9, 4.5           # calibrate_span: events in a window of one span, on average
NO_EDGE = -100                                    # edge_event of an edge that is gone at k + span


def joint_features(names=PARAM_FEATURES):
    """Junction feature names without the history columns; `names` those of the run-parameter features."""
    return ['x', 'y', 'z', *names, 'span']


def new_sample(span, names=PARAM_FEATURES):
    """One training sample: a plain namespace (so the pickle loads without this package) whose attribute names
    follow graph_datastruct.GrainHeterograph. `names`: those of the run-parameter features."""
    return SimpleNamespace(
        features={'grain': GRAIN_FEATURES + HISTORY['grain'], 'joint': joint_features(names) + HISTORY['joint']},
        targets={k: list(v) for k, v in TARGETS.items()},
        events={'grain_event': 'elimination', 'edge_event': 'rotation'},
        edge_type=list(EDGE_TYPES), targets_scaling=dict(SCALING),
        feature_dicts={}, target_dicts={}, edge_index_dicts={}, edge_weight_dicts={},
        mask={}, additional_features={}, physical_params={}, vertex2joint={}, edges=[], gids=None, span=int(span))


def span_choices(dz, n_layers, choices_um=SPAN_CHOICES_UM):
    """The paper's span choices converted to layers of spacing dz, those shorter than the stack."""
    layers = sorted({max(1, int(round(um / dz))) for um in choices_um})
    return [s for s in layers if s < n_layers] or [1]


def calibrate_span(traj, choices):
    """Largest choice whose window holds on average fewer than MAX_SWITCHES switches and MAX_ELIMINATIONS
    eliminations, else the smallest. The legacy rule (graph_trajectory.py train mode), with its event counts per
    120 frames turned into rates."""
    kinds = traj.events['kind']
    n_switch, n_elim = int((kinds == 'switch').sum()), int((kinds == 'eliminate').sum())
    steps = max(traj.n_layers - 1, 1)
    allowed = [s for s in choices if n_switch * s / steps < MAX_SWITCHES and n_elim * s / steps < MAX_ELIMINATIONS]
    return max(allowed) if allowed else choices[0]


def default_span(traj):
    """The span of a run when none is given: calibrate_span over the paper's choices."""
    return calibrate_span(traj, span_choices(traj.dz, traj.n_layers))


@dataclass
class Prepared:
    """A Trajectory in sample units: positions and centroids in the unit square, areas as fractions of the slice."""
    traj: object
    pos: np.ndarray            # (K, J, 2), smoothed when available
    centroid: np.ndarray       # (K, G, 2)
    area: np.ndarray           # (K, G)
    occupied: np.ndarray       # (K, J) bool
    alive: np.ndarray          # (K, G) bool
    orient: np.ndarray         # (G, 4) cosx, sinx, cosz, sinz; zeros where the orientation is unknown
    z: np.ndarray              # (K,) height above layer 0 as a fraction of z_range_um
    row_of: dict               # grain id -> row


def prepare(traj, z_range_um, use_smooth):
    """The Trajectory in sample units (Prepared); the smoothed positions when use_smooth and they exist."""
    H, W = traj.shape
    size = np.array([W, H], float)
    pos = traj.pos_smooth if use_smooth and traj.pos_smooth is not None else traj.pos
    theta_x, theta_z = traj.theta[:, 0], traj.theta[:, 1]
    orient = np.nan_to_num(np.column_stack([np.cos(theta_x), np.sin(theta_x), np.cos(theta_z), np.sin(theta_z)]))
    z = np.arange(traj.n_layers) * traj.dz / z_range_um
    row_of = {int(g): r for r, g in enumerate(traj.gids.tolist())}
    return Prepared(traj=traj, pos=pos / size, centroid=traj.centroid / size, area=traj.area / float(H * W),
                    occupied=traj.occupied(), alive=traj.alive(), orient=orient, z=z, row_of=row_of)


def same_junction(prep, k, other):
    """(J,) bool: the slot holds the same junction in layers k and other."""
    track = prep.traj.track
    return prep.occupied[k] & prep.occupied[other] & (track[k] == track[other])


def grain_state(prep, k, k_prev, span_feature):
    """(G, 10) grain features of layer k; k_prev is the history layer or None."""
    live = prep.alive[k]
    grain = np.zeros((len(prep.row_of), len(GRAIN_FEATURES) + len(HISTORY['grain'])))
    grain[live, 0:2] = prep.centroid[k, live]                  # x, y
    grain[:, 2] = prep.z[k]
    grain[:, 3] = prep.area[k]
    grain[live, 4:8] = prep.orient[live]                       # cosx, sinx, cosz, sinz
    grain[:, 8] = span_feature
    if k_prev is not None:
        grain[:, 9] = SCALING['grain'] * (prep.area[k] - prep.area[k_prev])     # darea
    return grain


def joint_state(prep, k, k_prev, values, span_feature):
    """(J, 6 + len(values)) junction features of layer k: position, z, the run-parameter features `values`, span
    and the displacement over the previous span for a junction that was already there at k_prev."""
    occupied, n_params = prep.occupied[k], len(values)
    joint = np.zeros((prep.pos.shape[1], 4 + n_params + len(HISTORY['joint'])))
    joint[occupied, 0:2] = prep.pos[k, occupied]               # x, y
    joint[:, 2] = prep.z[k]                                    # z, the run parameters and span on every row, occupied or not
    joint[:, 3:3 + n_params] = values
    joint[:, 3 + n_params] = span_feature
    if k_prev is not None:
        same = same_junction(prep, k, k_prev)
        joint[same, -2:] = SCALING['joint'] * unit_delta(prep.pos[k, same], prep.pos[k_prev, same], prep.traj.periodic)   # dx, dy
    return joint


def joint_targets(prep, k, k_next):
    """Displacement targets (J, 2), the junction mask (J,), and `stays`: the slots holding the same junction at k
    and k_next. A junction gone at k_next gets the legacy signature -5 * (x, y), a zero next row."""
    triple = prep.traj.triple
    stays = same_junction(prep, k, k_next)
    target = np.zeros((prep.pos.shape[1], 2))
    target[stays] = SCALING['joint'] * unit_delta(prep.pos[k_next, stays], prep.pos[k, stays], prep.traj.periodic)
    gone = prep.occupied[k] & ~stays
    target[gone] = -SCALING['joint'] * prep.pos[k, gone]
    mask = stays & np.all(triple[k] == triple[k_next], axis=1)
    return target, mask, stays


def edge_lengths(prep, k):
    """Straight length of every edge of layer k in the unit square, along its vector."""
    traj = prep.traj
    rows = traj.edges_of(k)
    a, b = traj.edge_slots[rows].T
    H, W = traj.shape
    vector = image_near(prep.pos[k, b] - prep.pos[k, a], traj.edge_vector[rows] / (W, H), (1, 1), traj.periodic)
    return np.hypot(vector[:, 0], vector[:, 1])


def edges_joining(prep, k):
    """{the two slots of an edge of layer k: {its grain pair: its length}}: what joins two junctions in layer k."""
    traj = prep.traj
    rows = traj.edges_of(k)
    joined = {}
    for ends, pair, length in zip(traj.edge_slots[rows].tolist(), traj.edge_pair[rows].tolist(), edge_lengths(prep, k).tolist()):
        joined.setdefault(frozenset(ends), {})[tuple(pair)] = length
    return joined


def edge_labels(prep, k, k_next, stays):
    """Connect edges of layer k in both directions: index (2, 2E), weights (2E, 1), and per edge the event, the
    signed length-change target and the mask (rules in the module docstring). The length at k_next is that of the
    edge joining the two junctions there: the one between the same grains, else the shortest."""
    traj = prep.traj
    rows = traj.edges_of(k)
    slots, pairs = traj.edge_slots[rows], traj.edge_pair[rows]
    joined = edges_joining(prep, k_next)
    still_there = lambda grain: prep.alive[k_next, prep.row_of[grain]]
    E = len(slots)
    event, target, mask = np.full(E, NO_EDGE, int), np.zeros(E), np.zeros(E, int)
    length = edge_lengths(prep, k)
    for i, (ends, pair) in enumerate(zip(slots.tolist(), pairs.tolist())):
        later = joined.get(frozenset(ends))                    # the edges joining the two junctions at k_next
        if later is None or not (stays[ends[0]] and stays[ends[1]]):
            continue
        pair = tuple(pair)
        switched = pair not in later and bool(still_there(pair[0]) and still_there(pair[1]))
        length_next = later.get(pair, min(later.values()))
        event[i], mask[i] = int(switched), 1
        target[i] = EDGE_SCALING * ((-length_next if switched else length_next) - length[i])
    both = lambda x: np.concatenate([x, x])
    first, second = slots.T
    index = np.vstack([np.concatenate([first, second]), np.concatenate([second, first])]).astype(np.int64)
    return index, both(length)[:, None], both(event), both(target), both(mask)


def grain_joint_edges(prep, k):
    """Push edges, grain row -> slot, for the three grains of every junction of layer k, weighted by the
    junction-to-centroid distance. The pull edges are the same rows reversed."""
    slots = np.flatnonzero(prep.occupied[k])
    grain_rows = np.array([prep.row_of[int(g)] for j in slots for g in prep.traj.triple[k, j]], int)
    joint_rows = np.repeat(slots, 3)
    distance = np.hypot(*unit_delta(prep.pos[k, joint_rows], prep.centroid[k, grain_rows], prep.traj.periodic).T)
    return np.vstack([grain_rows, joint_rows]).astype(np.int64), distance[:, None]


def layer_sample(prep, k, k_prev, span, names, values, span_feature):
    """The sample of layer k: its state, with the history from layer k_prev (None: no history), and the labels of
    layer k + span. `names`, `values`: the run-parameter features. physical_params is left to the caller."""
    traj, k_next = prep.traj, k + span
    joint_target, joint_mask, stays = joint_targets(prep, k, k_next)
    connect, connect_weight, edge_event, edge_target, edge_mask = edge_labels(prep, k, k_next, stays)
    push, push_weight = grain_joint_edges(prep, k)
    live = prep.alive[k]
    s = new_sample(span, names)
    s.feature_dicts = {'grain': grain_state(prep, k, k_prev, span_feature),
                       'joint': joint_state(prep, k, k_prev, values, span_feature)}
    s.target_dicts = {'grain': (SCALING['grain'] * (prep.area[k_next] - prep.area[k]))[:, None], 'joint': joint_target,
                      'grain_event': (live & ~prep.alive[k_next]).astype(int), 'edge_event': edge_event, 'edge': edge_target}
    s.mask = {'grain': live.astype(int)[:, None], 'joint': joint_mask.astype(int)[:, None], 'edge': edge_mask}
    s.edge_index_dicts = {PUSH: push, PULL: push[::-1].copy(), CONNECT: connect}
    s.edge_weight_dicts = {PUSH: push_weight, PULL: push_weight, CONNECT: connect_weight}
    s.vertex2joint = {int(j): tuple(prep.row_of[int(g)] + 1 for g in traj.triple[k, j]) for j in np.flatnonzero(prep.occupied[k])}
    s.edges = connect.T.tolist()
    s.gids = traj.gids.copy()
    return s


def run_info(traj, run_params):
    """physical_params of every sample of a run: its name, G, R (= V) and seed under the legacy keys, and all run
    parameters under 'run'."""
    info = {'name': traj.name}
    if 'G' in run_params:
        info['G'] = float(run_params['G'])
    if 'V' in run_params:
        info['R'] = float(run_params['V'])
    info['seed'] = int(run_params.get('seed', 0))
    info['run'] = run_params
    return info


def build_samples(traj, G=None, R=None, span=None, stride=None, seed=None, z_range_um=Z_RANGE_UM, use_smooth=True,
                  params=None, features=PARAM_FEATURES):
    """The samples of a run graph: one for every layer k = 0, stride, 2 stride, ... with k + span inside the stack,
    as a list of namespaces (module docstring). A layer is skipped when it, k + span or k - span is not valid. The
    box must be periodic in x and y: a junction on a wall has no third grain.

    span        layers between a state and its labels (default: default_span)
    stride      layers between samples (default: span // 2)
    z_range_um  the height z and span are fractions of
    use_smooth  the smoothed junction positions where the run graph has them
    features    the run parameters on the junctions: Feature objects (features.fit_features), or names with a fixed
                scaling (features.PAPER)
    params      run parameters added to those of the run graph; G, R (= V) and seed are short for three of them
    All run parameters are kept as physical_params['run'], the run name as physical_params['name'].
    """
    if not all(traj.periodic):
        raise ValueError(f'samples need a box periodic in x and y, not periodic (x, y) = {tuple(traj.periodic)}')
    K = traj.n_layers
    span = int(span) if span else default_span(traj)
    stride = max(1, int(stride) if stride else span // 2)
    span_feature = span * traj.dz / z_range_um
    prep = prepare(traj, z_range_um, use_smooth)
    run_params = {**traj.params, **(params or {})}
    run_params.update({key: value for key, value in (('G', G), ('V', R), ('seed', seed)) if value is not None})
    features = as_features(features)
    names, values = [f.name for f in features], feature_values(features, run_params)
    info = run_info(traj, run_params)                          # one dict for all samples of the run
    samples = []
    for k in range(0, K - span, stride):
        k_prev = k - span if k >= span else None               # the history layer
        if not (traj.valid[k] and traj.valid[k + span]) or (k_prev is not None and not traj.valid[k_prev]):
            continue
        s = layer_sample(prep, k, k_prev, span, names, values, span_feature)
        s.physical_params = {**info, 'height': int(k)}
        samples.append(s)
    return samples


def summary(samples, traj=None):
    """Counts of the samples in one line; with the trajectory, a second line of label statistics in pixels."""
    if not samples:
        return 'no samples'
    joint_mask = np.concatenate([s.mask['joint'][:, 0] for s in samples]).astype(bool)
    n_present = sum(len(s.vertex2joint) for s in samples)                          # occupied slots
    edge_event = np.concatenate([s.target_dicts['edge_event'] for s in samples])
    n_eliminated = int(np.concatenate([s.target_dicts['grain_event'] for s in samples]).sum())
    n_edges = lambda chosen: int(chosen.sum()) // 2                                # every edge is listed in both directions
    lines = [f'{len(samples)} samples, span {samples[0].span} layers; '
             f'junction rows present {n_present}, masked in {joint_mask.sum()} ({100 * joint_mask.sum() / max(n_present, 1):.1f}%); '
             f'grain eliminations {n_eliminated}; '
             f'edges {len(edge_event) // 2}: switching {n_edges(edge_event == 1)}, kept {n_edges(edge_event == 0)}, '
             f'gone {n_edges(edge_event < 0)}']
    if traj is not None:
        px = SCALING['joint'] / np.array([traj.shape[1], traj.shape[0]])         # one cell along x and y, as a target
        moved = np.abs(np.concatenate([s.target_dicts['joint'] for s in samples])[joint_mask]) / px
        lines.append(f'|dx|,|dy| of masked-in junctions: RMS {np.sqrt((moved ** 2).mean()):.2f} px, median {np.median(moved):.1f}, '
                     f'p99 {np.percentile(moved, 99):.1f}, max {moved.max():.1f}')
    return '\n'.join(lines)

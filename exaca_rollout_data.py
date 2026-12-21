"""ExaCA voxel grid -> GrainGNN rollout test data, the two files test.py reads from --truth_dir:
    seed<S>_G<G>_R<R>_span<N>.pkl   [hg0], the initial GrainHeterograph
    traj<S>.pkl                     graph_trajectory holding the ExaCA truth (areas, eliminations, cross-sections)
The grid is linked with extract (build_graph3d, then remove_unsupported_grains), then resampled onto the legacy frame of reference:
0.08 um / 501 px images (nearest neighbour) and 0.4 um frames from z = 2 um, so test.py, GNN_update and the QoIs run
unchanged. R, in the file name and in graph_trajectory, is V under its legacy name.
usage: python exaca_rollout_data.py <run dir | input json> --orientations csv --save_dir graphs/exaca/
The run parameters on the junctions are those of the model: --spec dataset_NAME.json, the spec written with its
training dataset (extract.dataset), or --features NAMES with the fixed scalings (default G,V).
A VTK file without a run directory takes its parameters from its row in --directory TABLE, as in python -m extract.graph.
"""
import argparse, os
import numpy as np, dill
from scipy.interpolate import griddata
from extract.exaca_reader import read_vtk, exaca_theta, exaca_run, read_directory
from extract.features import parse_names, as_features, feature_values, load_spec
from extract.samples import joint_features
from extract.graph3d import build_graph3d
from extract.grain_removal import remove_unsupported_grains
from graph_trajectory import graph_trajectory

# the legacy test geometry
MESH = 0.08        # um per pixel of the legacy images
LXD = 40.0         # um, width of the legacy domain
Z0 = 2.0           # um, height of the first legacy frame
DZ = 0.4           # um between legacy frames
FRAMES = 121       # legacy frames


def resample(img, size):
    """Nearest-neighbour resize of a periodic (H, W) image to (size, size); pixel i covers [i*W/size, (i+1)*W/size)."""
    iy = (np.arange(size) * img.shape[0] / size).astype(int) % img.shape[0]
    ix = (np.arange(size) * img.shape[1] / size).astype(int) % img.shape[1]
    return img[np.ix_(iy, ix)]


def frame_areas(frames, n_grains):
    """The grains in the legacy images `frames` (y, x, frame): totalV (G, FRAMES), the pixels of each grain per frame;
    the same per frame as {grain: pixels} of the grains present; and per frame the grains gone since the frame before."""
    totalV = np.zeros((n_grains, FRAMES), int)
    counts = []
    for j in range(FRAMES):
        ids, n = np.unique(frames[:, :, j], return_counts=True)
        totalV[ids - 1, j] = n
        counts.append(dict(zip(ids.tolist(), n.tolist())))
    events = [set()] + [set(counts[j - 1]) - set(counts[j]) for j in range(1, FRAMES)]
    return totalV, counts, events


def layer_graph(traj, graph3d, k, legacy_id, scale):
    """The graph of layer k on the legacy trajectory traj: the junctions as vertices at their positions
    times `scale`, their three grains, and the boundaries in both directions as the legacy init would list them (its
    own angular sort of each grain's vertices fails on non-convex grains). Returns the junctions, in vertex order."""
    junctions = np.flatnonzero(graph3d.present()[k])
    for v, j in enumerate(junctions):
        traj.vertices[v] = np.array(graph3d.pos[k, j]) * scale
        traj.vertex2joint[v] = set(int(legacy_id[g]) for g in graph3d.triple[k, j])
    traj.joint2vertex = dict((tuple(sorted(grains)), j) for j, grains in traj.vertex2joint.items())
    vertex_of = {int(j): v for v, j in enumerate(junctions)}
    for a, b in graph3d.edge_junctions[graph3d.edges_of(k)].tolist():
        traj.edges += [[vertex_of[a], vertex_of[b]], [vertex_of[b], vertex_of[a]]]
    return junctions


def build(vtk, orientations, G, R, seed, theta_x='tilted', verbose=False):
    """One ExaCA run -> (legacy graph_trajectory holding the ExaCA truth, its first GrainHeterograph, counts for the
    log)."""
    grid = read_vtk(vtk)
    grid.theta = exaca_theta(grid.ids, orientations, theta_x=theta_x)
    traj, hg0, info = build_from_grid(grid, G, R, seed, verbose)
    traj.source['vtk'] = os.path.abspath(vtk)
    return traj, hg0, info


def build_from_grid(grid, G, R, seed, verbose=False):
    """build() of a VoxelGrid whose theta is set."""
    exaca_graph = build_graph3d(grid, verbose=verbose)
    removal = remove_unsupported_grains(grid, exaca_graph=exaca_graph)
    graph3d, voxels = removal.graph3d, removal.grid.ids              # what is left after grain removal
    K, H, W = voxels.shape
    assert H == W and grid.periodic == (True, True), 'periodic square grids only'
    size = int(LXD / MESH) + 1                                      # pixels across a legacy image
    # the layer nearest to each legacy frame; the top layer for the frames above the grid
    layers = np.minimum(np.round((Z0 + DZ * np.arange(FRAMES) - grid.z0) / grid.dz).astype(int), K - 1)
    gids = graph3d.gids
    n_grains = len(gids)
    legacy_id = np.full(int(gids.max()) + 1, 0, int)                # grain id -> 1..G
    legacy_id[gids] = np.arange(1, n_grains + 1)
    frames = np.stack([resample(legacy_id[voxels[k]], size) for k in layers], axis=-1)     # (y, x, frame)
    totalV, counts, events = frame_areas(frames, n_grains)

    traj = graph_trajectory(lxd=LXD, randInit=False, seed=seed, frames=FRAMES, BC='periodic',
                            physical_params={'G': float(G), 'R': float(R)})
    k0 = int(layers[0])
    scale = size / W / (size - 1)                                   # voxels -> legacy normalised units
    junctions = layer_graph(traj, graph3d, k0, legacy_id, scale)
    traj.theta_x, traj.theta_z = np.zeros(1 + n_grains), np.zeros(1 + n_grains)
    theta = np.nan_to_num(graph3d.theta)
    traj.theta_x[1:], traj.theta_z[1:] = theta[:, 0], theta[:, 1]
    traj.num_regions, traj.num_vertices = n_grains, len(junctions)
    traj.alpha_pde_frames = np.ascontiguousarray(np.transpose(frames, (1, 0, 2)))     # (x, y, frame), as load_pde_data
    traj.alpha_pde = traj.alpha_pde_frames[:, :, 0].T
    traj.alpha_field = traj.alpha_pde.copy()
    traj.totalV_frames, traj.extraV_frames = totalV, np.zeros_like(totalV)
    traj.area_counts = counts[0]
    traj.area_traj = [counts[0]]
    traj.grain_events = events
    traj.period = np.array([size, size]) * MESH / LXD
    traj.raise_err = False
    traj.source = dict(vtk=grid.source, cell=grid.cell, dz=grid.dz, layers=layers.tolist(),
                       schedule_painted=int(removal.painted.sum()))
    traj.update(init=False)                                          # regions, centres, vertex_neighbor from the given edges
    traj.plot_polygons()                                             # polygon image and error_layer against the ExaCA slice
    traj.num_edges = len(traj.edges)
    bad = [v for v, n in traj.vertex_neighbor.items() if len(n) != 3]
    if bad:
        raise RuntimeError(f'{len(bad)} junctions without three neighbours: {bad[:5]}')
    traj.form_states_tensor(0)
    hg0 = traj.states[0]
    return traj, hg0, dict(layers=K, grains=n_grains, junctions=len(junctions), edges=len(traj.edges),
                           eliminations=sum(len(e) for e in events), error_layer=float(traj.error_layer))


def set_joint_params(hg, params, features):
    """Replace the legacy G, R junction columns of hg (x, y, z, G, R, span, dx, dy) by the run-parameter `features`
    (extract.features), as extract.samples lays them out: x, y, z, <features>, span, dx, dy."""
    names, x = hg.features['joint'], hg.feature_dicts['joint']
    assert names == ['x', 'y', 'z', 'G', 'R', 'span', 'dx', 'dy'], names
    cols = np.tile(feature_values(features, params), (len(x), 1))
    hg.feature_dicts['joint'] = np.hstack([x[:, :3], cols, x[:, 5:]])
    hg.features['joint'] = joint_features([f.name for f in features]) + ['dx', 'dy']


def grid_span(G, V):
    """The span (frames per step) of the point of the training grid GR_train_grid.pkl nearest to (G, V)."""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'GR_train_grid.pkl'), 'rb') as f:
        grid = dill.load(f)
    g = (G - grid['G_min']) / (grid['G_max'] - grid['G_min'])
    v = (V - grid['R_min']) / (grid['R_max'] - grid['R_min'])
    return int(griddata(np.array([grid['G'], grid['R']]).T, np.array(grid['span']), (g, v), method='nearest'))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('source', help='ExaCA run directory or input json, or a VTK file listed in --directory')
    parser.add_argument('--directory', metavar='TABLE', help='directory table with the parameters of a VTK file')
    parser.add_argument('--orientations', required=True)
    parser.add_argument('--save_dir', default='./graphs/exaca/')
    parser.add_argument('--theta-x', choices=('tilted', 'lateral'), default='tilted')
    how = parser.add_mutually_exclusive_group()
    how.add_argument('--spec', metavar='FILE', help='spec of the training dataset (dataset_NAME.json): its features')
    how.add_argument('--features', default='G,V', help='run parameters on the junctions with the fixed scalings of '
                     'extract.features.PAPER (default G,V)')
    parser.add_argument('--span', type=int, help='frames per step (default: the training grid value at G, R)')
    parser.add_argument('-v', '--verbose', action='store_true')
    args = parser.parse_args()
    try:
        run = exaca_run(args.source, read_directory(args.directory) if args.directory else None)
        features = load_spec(args.spec)[0] if args.spec else as_features(parse_names(args.features))
        feature_values(features, run['params'])                      # every feature has its parameter
    except (OSError, ValueError) as e:
        parser.error(str(e))
    except KeyError as e:                                            # a spec without features
        parser.error(e.args[0])
    params = run['params']
    missing = [name for name in ('G', 'V', 'seed') if name not in params]
    if missing:
        parser.error(f'{args.source}: {", ".join(missing)} not among the run parameters')
    G, V, seed = float(params['G']), float(params['V']), int(params['seed'])
    os.makedirs(args.save_dir, exist_ok=True)
    traj, hg0, info = build(run['vtk'], args.orientations, G, V, seed, args.theta_x, args.verbose)
    hg0.span = args.span or grid_span(G, V)
    hg0.form_gradient(prev=None, nxt=None, event_list=None, elim_list=None)     # the span column, from hg0.span; zero history columns
    hg0.append_history([])                                                      # drops the connect weights of absent edges
    set_joint_params(hg0, params, features)
    name = f'seed{seed}_G{round(G, 3)}_R{round(V, 3)}_span{hg0.span}.pkl'
    with open(os.path.join(args.save_dir, name), 'wb') as f:
        dill.dump([hg0], f)
    with open(os.path.join(args.save_dir, f'traj{seed}.pkl'), 'wb') as f:
        dill.dump(traj, f)
    shapes = f'grain features {hg0.feature_dicts["grain"].shape}, joint {hg0.feature_dicts["joint"].shape}'
    print(f'{info}; span {hg0.span}; {shapes}; wrote {name}, traj{seed}.pkl in {args.save_dir}')


if __name__ == '__main__':
    main()

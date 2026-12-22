"""Tests for the command lines: python -m extract.graph (3D graphs) and python -m extract.dataset (the training dataset).
Run with pytest or `python tests/test_cli.py`."""
import sys, os, io, json, pickle, tempfile, subprocess, contextlib, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(__file__))
from test_graph3d import moving_seeds_grid
from test_exaca_reader import TABLE, write_exaca_run, table_layout, flat_layout, expect
from extract.voxel_grid import VoxelGrid
from extract.graph3d import build_graph3d
from extract.graph3d import Graph3D, FIDELITY_KEYS
from extract.samples import build_samples
from extract.shards import ShardSet, read_manifest, sample_to_arrays
from extract.dataset import main as dataset
from extract.graph import main as extract
from extract.checks import Invalid
REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')


def graphs_of(d, seeds=(7, 8)):
    """Synthetic runs run<seed> under d, extracted to d/graphs. Returns (run directories, graph directory, orientation csv)."""
    runs = [write_exaca_run(os.path.join(d, f'run{seed}'), moving_seeds_grid(speed=0.5, seed=seed), seed=seed) for seed in seeds]
    csv = os.path.join(runs[0], 'orient.csv')
    extract(runs + [os.path.join(d, 'graphs'), '--orientations', csv])
    return runs, os.path.join(d, 'graphs'), csv


def run(module, *args):
    """python -m <module> in a new process, as a user starts it; fails on a warning."""
    r = subprocess.run([sys.executable, '-m', module, *args], cwd=REPO, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and 'Warning' not in r.stderr, r.stderr


def stderr_of(command, args):
    """What a command writes to stderr before it stops."""
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        expect(SystemExit, command, args)
    return err.getvalue()


def by_run(root):
    """{run name: its samples in order, each {field: array}} of a dataset."""
    manifest, runs = read_manifest(root), {}
    for shards in manifest['splits'].values():
        data = ShardSet(root, shards)
        for sample in map(data.sample, range(len(data))):
            runs.setdefault(manifest['runs'][int(sample['meta.run'][0])]['name'], []).append(sample)
    return runs


def features_of(root):
    with open(os.path.join(root, 'features.json')) as f:
        return json.load(f)


def same(a, b):
    """Whether two lists of samples hold the same arrays, apart from the index of their run."""
    return len(a) == len(b) and all(np.array_equal(x[field], y[field]) for x, y in zip(a, b) for field in x if field != 'meta.run')


def test_extract_alone_names_the_commands():
    r = subprocess.run([sys.executable, '-m', 'extract'], cwd=REPO, capture_output=True, text=True, timeout=600)
    assert r.returncode == 1 and 'python -m extract.graph' in r.stderr and 'python -m extract.dataset' in r.stderr


def test_extract_writes_one_graph_per_run(tmp_path=None):
    d = str(tmp_path or tempfile.mkdtemp())
    runs, graphs, csv = graphs_of(d)
    assert sorted(os.listdir(graphs)) == ['run7.npz', 'run8.npz']
    t = Graph3D.load(os.path.join(graphs, 'run7.npz'))
    assert t.name == 'run7' and t.params == {'G': t.params['G'], 'V': t.params['V'], 'seed': 7}       # as the json gives them
    assert abs(t.params['G'] - 1.9) < 1e-9 and abs(t.params['V'] - 0.558) < 1e-9
    assert np.isfinite(t.theta).all()                                                                # orientations applied
    lost = dict(zip(FIDELITY_KEYS, t.fidelity.sum(axis=0)))
    assert t.fidelity.shape == (t.n_layers, len(FIDELITY_KEYS)) and 0 < lost['lost'] < 0.2 * t.n_layers * np.prod(t.shape)
    again = os.path.join(d, 'again')
    run('extract.graph', *runs, again, '--orientations', csv, '--jobs', '2', '--check')             # spawn under -m
    assert sorted(os.listdir(again)) == ['run7.npz', 'run8.npz']
    u = Graph3D.load(os.path.join(again, 'run7.npz'))
    assert u.params == t.params and np.array_equal(u.triple, t.triple) and np.array_equal(u.pos, t.pos, equal_nan=True)
    assert np.array_equal(u.fidelity, t.fidelity)
    cut = write_exaca_run(os.path.join(d, 'cut'), moving_seeds_grid(speed=0.5), seed=1)
    with open(os.path.join(cut, 'test.vtk'), 'r+') as f:
        f.truncate(os.path.getsize(os.path.join(cut, 'test.vtk')) // 2)
    expect(SystemExit, extract, [cut, runs[0], os.path.join(d, 'cut_graphs'), '--orientations', csv])  # a VTK file cut short
    assert os.listdir(os.path.join(d, 'cut_graphs')) == ['run7.npz']                                   # the other run is saved
    for args in (runs + [os.path.join(d, 'dataset_x.pkl'), '--orientations', csv],                     # a pickle as the output
                 runs + [os.path.join(d, 'none')],                                                     # no orientations
                 [runs[0], write_exaca_run(os.path.join(d, 'other', 'run7'), moving_seeds_grid(speed=0.5), seed=1),
                  os.path.join(d, 'none'), '--orientations', csv],                                  # two runs named run7
                 [os.path.join(d, 'none'), '--orientations', csv]):                                 # no source
        expect(SystemExit, extract, args)
    assert not os.path.exists(os.path.join(d, 'none'))


def test_dataset_from_run_graphs(tmp_path=None):
    d = str(tmp_path or tempfile.mkdtemp())
    _, graphs, _ = graphs_of(d)
    out = os.path.join(d, 'a')
    dataset([graphs, out, '--span', '3', '--scaling', 'paper'])
    S, manifest = by_run(out), read_manifest(out)
    assert sorted(S) == ['run7', 'run8'] and {run['name']: run['params']['seed'] for run in manifest['runs']} == {'run7': 7, 'run8': 8}
    assert manifest['schema']['nodes']['joint'] == ['x', 'y', 'z', 'G', 'V', 'span', 'dx', 'dy']
    params = manifest['runs'][0]['params']
    assert abs(params['V'] - 0.558) < 1e-9
    x = S['run7'][0]['x.joint']
    assert np.allclose(x[:, 3], 1 - params['G'] / 10) and np.allclose(x[:, 4], params['V'] / 2)
    assert all(np.isfinite(s['x.grain']).all() for samples in S.values() for s in samples)
    spec = features_of(out)
    assert [f['name'] for f in spec['features']] == ['G', 'V'] and spec['z_range_um'] == 48.0
    assert spec['runs'] == 2 and spec['samples'] == sum(map(len, S.values())) and spec['ranges']['V'] == [params['V']] * 2
    direct = build_samples(Graph3D.load(os.path.join(graphs, 'run7.npz')), span=3)               # the 3D graph alone
    assert same([sample_to_arrays(s, 0) for s in direct], S['run7'])
    listing = os.path.join(d, 'graphs.txt')                                                       # files, @file, jobs
    with open(listing, 'w') as f:
        f.write('\n'.join(os.path.join(graphs, n) for n in ('run7.npz', 'run8.npz')) + '\n')
    run('extract.dataset', '@' + listing, os.path.join(d, 'b'), '--span', '3', '--scaling', 'paper', '--jobs', '2', '--check')
    B = by_run(os.path.join(d, 'b'))
    assert B.keys() == S.keys() and all(same(B[name], S[name]) for name in S)
    dataset([os.path.join(graphs, 'run8.npz'), os.path.join(d, 'c'), '--stride', '1', '--z-range', '24', '--check'])
    C = by_run(os.path.join(d, 'c'))['run8']
    assert [int(s['meta.layer'][0]) for s in C[:3]] == [0, 1, 2] and C[0]['meta.span'][0] == 1     # calibrated span
    assert np.allclose(C[1]['x.joint'][:, 2], 0.25 / 24) and (C[0]['x.joint'][:, 3:5] == 0).all()
    x = os.path.join(d, 'x')
    for args in ([graphs, x + '.npz'],                                          # a 3D graph as the output
                 [graphs, x + '.pkl'],
                 [x],                                                           # no 3D graph
                 [os.path.join(d, 'run7'), x],                                  # a directory without graphs
                 [listing, x],                                                  # not a 3D graph
                 [graphs, out],                                                 # not empty
                 [graphs, x, '--features', 'G,epsilon'],                        # not a parameter of the runs
                 [graphs, x, '--features', 'G,seed', '--scaling', 'paper'],     # no fixed scaling
                 [graphs, x, '--features', 'G', '--log', 'V'],
                 [graphs, x, '--features', 'G', '--spec', os.path.join(out, 'features.json')]):
        expect(SystemExit, dataset, args)
    assert not os.path.exists(x)


def test_features_are_chosen_when_the_dataset_is_built(tmp_path=None):
    d = str(tmp_path or tempfile.mkdtemp())
    table, csv = flat_layout(d)
    graphs = os.path.join(d, 'graphs')
    extract(['--dataset', os.path.join(d, 'Data1.vtk'), os.path.join(d, 'Data2.vtk'), graphs, '--directory', table,
             '--orientations', csv])
    fit = os.path.join(d, 'fit')
    dataset([graphs, fit, '--span', '3', '--features', 'G,V,epsilon,material', '--log', 'G'])
    S = by_run(fit)
    assert sorted(S) == ['Data1', 'Data2']
    assert read_manifest(fit)['schema']['nodes']['joint'] == ['x', 'y', 'z', 'G', 'V', 'epsilon', 'material=IN718.json',
                                                              'material=SS316L.json', 'span', 'dx', 'dy']
    row = lambda s: s['x.joint'][0, 3:8]
    assert np.allclose(row(S['Data1'][0]), [0, 0, 1, 0, 1]) and np.allclose(row(S['Data2'][0]), [1, 1, 0, 1, 0])
    one = os.path.join(d, 'one')                                             # one run later, with the same features
    dataset([os.path.join(graphs, 'Data2.npz'), one, '--span', '3', '--spec', os.path.join(fit, 'features.json')])
    assert same(by_run(one)['Data2'], S['Data2']) and features_of(one)['features'] == features_of(fit)['features']
    extra = os.path.join(d, 'extra.csv')                                     # a parameter the graphs do not have
    with open(extra, 'w') as f:
        f.write('sim_num,delta_IRF\nData1,0.0007\n2,0.049\n')
    irf = os.path.join(d, 'irf')
    dataset([graphs, irf, '--span', '3', '--features', 'G,V,delta_IRF', '--params', extra])
    T, manifest = by_run(irf), read_manifest(irf)
    assert manifest['schema']['nodes']['joint'][3:6] == ['G', 'V', 'delta_IRF']
    params = {run['name']: run['params'] for run in manifest['runs']}['Data2']
    assert params['delta_IRF'] == 0.049 and params['material'] == 'IN718.json'
    assert np.allclose(T['Data1'][0]['x.joint'][:, 5], 0) and np.allclose(T['Data2'][0]['x.joint'][:, 5], 1)
    expect(SystemExit, dataset, [graphs, os.path.join(d, 'x'), '--features', 'G,delta_IRF'])       # without the table
    expect(SystemExit, dataset, [graphs, os.path.join(d, 'x'), '--features', 'material', '--log', 'material'])


def test_check_failures_end_the_commands(tmp_path=None):
    """--check: a run with violations is not saved, and no dataset is written from it."""
    d = str(tmp_path or tempfile.mkdtemp())
    e = pickle.loads(pickle.dumps(Invalid('run7', ['a: 1 (first: layer 2)', 'b: 3'])))                # as from a worker
    assert str(e) == 'run7: not valid\n  a: 1 (first: layer 2)\n  b: 3'
    runs, graphs, csv = graphs_of(d, seeds=(7,))
    import extract.graph as command, extract.dataset as builder
    real = command.check_run, builder.check_samples
    command.check_run = builder.check_samples = lambda *args, **kw: ['made up: 1']
    try:
        expect(SystemExit, extract, runs + [os.path.join(d, 'checked'), '--orientations', csv, '--check'])
        expect(SystemExit, dataset, [graphs, os.path.join(d, 'x'), '--check'])
    finally:
        command.check_run, builder.check_samples = real
    assert os.listdir(os.path.join(d, 'checked')) == [] and not os.path.exists(os.path.join(d, 'x'))


def test_dataset_errors_say_what_is_wrong(tmp_path=None):
    d = str(tmp_path or tempfile.mkdtemp())
    out = os.path.join(d, 'x')
    walled = os.path.join(d, 'walled.npz')
    graph3d = build_graph3d(VoxelGrid(ids=moving_seeds_grid(speed=0.5) + 1, voxel_size=1.0, dz=1.0, periodic=(False, True)), wall_id=0)
    graph3d.params = dict(G=2.0, V=1.0)
    graph3d.save(walled)
    assert 'walled: samples need a box periodic in x and y' in stderr_of(dataset, [walled, out, '--span', '3'])
    other, older = os.path.join(d, 'other.npz'), os.path.join(d, 'older.npz')
    np.savez(other, a=np.zeros(3))
    assert 'other.npz: not a 3D graph' in stderr_of(dataset, [other, out])
    with np.load(walled) as data:
        np.savez(older, **{name: data[name] for name in data.files if name != 'edge_vector'})
    assert 'older.npz: a 3D graph of another version, without edge_vector' in stderr_of(dataset, [older, out])
    graph = graphs_of(d, seeds=(7,))[1]
    for name, text in (('none.json', '{"z_range_um": 48}'), ('broken.json', '{"features": ')):
        with open(os.path.join(d, name), 'w') as f:
            f.write(text)
    assert 'none.json: not a dataset spec' in stderr_of(dataset, [graph, out, '--spec', os.path.join(d, 'none.json')])
    assert 'broken.json: not json' in stderr_of(dataset, [graph, out, '--spec', os.path.join(d, 'broken.json')])
    assert not os.path.exists(out)


def test_run_names_stay_unique(tmp_path=None):
    d = str(tmp_path or tempfile.mkdtemp())
    for campaign, seed in (('a', 1), ('b', 2)):
        src = write_exaca_run(os.path.join(d, 'src', campaign, 'run'), moving_seeds_grid(speed=0.5, seed=seed), seed=seed)
        extract([src, os.path.join(d, campaign, 'graphs'), '--orientations', os.path.join(src, 'orient.csv')])
    out = os.path.join(d, 'ab')
    dataset([os.path.join(d, 'a', 'graphs'), os.path.join(d, 'b', 'graphs'), out, '--span', '3'])
    assert {run['name']: run['params']['seed'] for run in read_manifest(out)['runs']} == {'a/graphs/run': 1, 'b/graphs/run': 2}
    expect(SystemExit, dataset, [os.path.join(d, 'a', 'graphs'), os.path.join(d, 'a', 'graphs', 'run.npz'), os.path.join(d, 'aa')])   # one 3D graph twice


def test_extract_table_way(tmp_path=None):
    d = str(tmp_path or tempfile.mkdtemp())
    table, csv = table_layout(d, sep='\t')
    out = os.path.join(d, 'graphs')
    extract([out, '--directory', table, '--orientations', csv])
    P = {n: Graph3D.load(os.path.join(out, n + '.npz')).params for n in ('Data1', 'Data2')}
    assert P['Data1']['seed'] == 0 and P['Data2']['seed'] == 1
    assert abs(P['Data1']['G'] - 1.9) < 1e-12 and abs(P['Data1']['V'] - 0.558) < 1e-12
    assert P['Data1']['epsilon'] == 0.002 and 'material' not in P['Data1']                       # from the json, not the table
    select = os.path.join(d, 'select.csv')                                       # a selection: the rows kept
    with open(select, 'w') as f:
        f.write('\n'.join([TABLE[0], TABLE[2]]) + '\n')
    extract([os.path.join(d, 'one'), '--directory', select, '--orientations', csv])
    assert os.listdir(os.path.join(d, 'one')) == ['Data2.npz']
    missing = os.path.join(d, 'missing.csv')
    with open(missing, 'w') as f:
        f.write('\n'.join([TABLE[0], TABLE[1].replace('Data1', 'Data9')]) + '\n')
    os.remove(os.path.join(d, 'Data2', 'input.json'))
    for args in ([out, '--directory', os.path.join(d, 'none.csv'), '--orientations', csv],  # no table
                 [out, '--directory', missing, '--orientations', csv],                      # no run directory Data9
                 [os.path.join(d, 'Data1', 'test.vtk'), out, '--orientations', csv],        # a VTK file
                 [os.path.join(d, 'Data2'), out, '--orientations', csv]):                   # no input json
        expect(SystemExit, extract, args)


def test_extract_vtk_files(tmp_path=None):
    d = str(tmp_path or tempfile.mkdtemp())
    table, csv = flat_layout(d)
    params = lambda out: {n[:-4]: Graph3D.load(os.path.join(d, out, n)).params for n in sorted(os.listdir(os.path.join(d, out)))}
    vtk1, vtk2 = os.path.join(d, 'Data1.vtk'), os.path.join(d, 'Data2.vtk')
    extract(['--dataset', vtk1, vtk2, os.path.join(d, 'out'), '--directory', table, '--orientations', csv])   # output last
    P = params('out')
    assert sorted(P) == ['Data1', 'Data2'] and abs(P['Data1']['G'] - 0.05) < 1e-12 and abs(P['Data2']['V'] - 0.558) < 1e-12
    assert P['Data1'] == {'epsilon': 0.015, 'V': 0.005, 'G': P['Data1']['G'], 'surface_site_frac': 0.005,
                          'material': 'SS316L.json', 'seed': 0}                 # the table row
    extract([os.path.join(d, 'two'), '--dataset', vtk1, vtk2, '--directory', os.path.join(d, 'numbered.csv'), '--orientations', csv])
    assert params('two') == P                                                 # rows 1, 2
    extract([os.path.join(d, 'one'), '--dataset', vtk2, '--directory', os.path.join(d, 'numbered.csv'), '--orientations', csv])
    assert params('one') == {'Data2': P['Data2']}
    out = os.path.join(d, 'none')
    for args in ([out, '--directory', table, '--orientations', csv],                          # the table alone: no run directories
                 [vtk1, out, '--directory', table, '--orientations', csv],                    # a VTK file as a source
                 ['--dataset', vtk1, out, '--orientations', csv],                             # no table
                 ['--dataset', os.path.join(d, 'src', 'Data1', 'test.vtk'), out, '--directory', table,
                  '--orientations', csv],                                                    # no row 'test'
                 ['--dataset', os.path.join(d, 'Data7.vtk'), out, '--directory', table, '--orientations', csv]):  # no file
        expect(SystemExit, extract, args)
    assert not os.path.exists(out)


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('ok', name)

"""Tests for extract.exaca_reader: the directory table, run parameters and VTK reading.
Run with pytest or `python tests/test_exaca_reader.py`."""
import sys, os, json, shutil, tempfile, importlib.util, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(__file__))
from test_stack_tracking import moving_seeds_stack
from test_cli import write_exaca_run
from extract.exaca_reader import read_directory, directory_runs, exaca_run, read_vtk
from extract.dataset import load_samples
from extract.__main__ import main as cli

TABLE = ['sim_num    epsilon    V    G    surface_site_frac    material    random_seed',
         'Data1    0.015    0.005    50000    0.005    SS316L.json    0',
         'Data2    0.002    0.558    1900000    0.005    IN718.json    1']


def skip_without_vtk(name):
    if importlib.util.find_spec('vtk') is not None:
        return False
    reason = 'the ExaCA VTK reader needs the optional vtk package'
    if 'pytest' in sys.modules:
        import pytest
        pytest.skip(reason)
    print(f'skip {name}:', reason)
    return True


def expect(error, fn, *args, text=''):
    try:
        fn(*args)
    except error as e:
        assert text in str(e), str(e)
    else:
        raise AssertionError(f'no {error.__name__} from {fn.__name__}{args}')


def table_layout(d, sep=None):
    """Run directories Data1, Data2 (input.json with epsilon 0.002, test.vtk), directory.csv next to them (columns
    joined by sep, default spaces) and the orientation csv."""
    for seed, name in enumerate(('Data1', 'Data2')):
        run = write_exaca_run(os.path.join(d, name), moving_seeds_stack(speed=0.5, seed=seed), seed=seed)
        cfg = json.load(open(os.path.join(run, 'input.json')))
        cfg['Substrate'] = {'Epsilon': 0.002}
        json.dump(cfg, open(os.path.join(run, 'input.json'), 'w'))
    with open(os.path.join(d, 'directory.csv'), 'w') as f:
        f.write('\n'.join(TABLE if sep is None else [sep.join(l.split()) for l in TABLE]) + '\n')
    return os.path.join(d, 'directory.csv'), os.path.join(d, 'Data1', 'orient.csv')


def flat_layout(d):
    """VTK files Data1.vtk, Data2.vtk next to directory.csv (spaces), no run directories; and the orientation csv."""
    for seed, name in enumerate(('Data1', 'Data2')):
        run = write_exaca_run(os.path.join(d, 'src', name), moving_seeds_stack(speed=0.5, seed=seed), seed=seed)
        shutil.copy(os.path.join(run, 'test.vtk'), os.path.join(d, name + '.vtk'))
    with open(os.path.join(d, 'directory.csv'), 'w') as f:
        f.write('\n'.join(TABLE) + '\n')
    with open(os.path.join(d, 'numbered.csv'), 'w') as f:                   # runs 1, 2 -> Data1.vtk, Data2.vtk; 3 missing
        f.write('\n'.join([TABLE[0]] + [TABLE[i].replace(f'Data{j}', str(k)) for i, j, k in ((1, 1, 1), (2, 2, 2), (2, 2, 3))]) + '\n')
    return os.path.join(d, 'directory.csv'), os.path.join(d, 'src', 'Data1', 'orient.csv')


def test_directory_runs(tmp_path=None):
    d = str(tmp_path or tempfile.mkdtemp())
    table, _ = table_layout(d)
    assert directory_runs(table) == [os.path.join(d, 'Data1'), os.path.join(d, 'Data2')]


def test_vtk_files_with_table_rows(tmp_path=None):
    d = str(tmp_path or tempfile.mkdtemp())
    table, _ = flat_layout(d)
    vtks = [os.path.join(d, 'Data1.vtk'), os.path.join(d, 'Data2.vtk')]
    assert directory_runs(table) == vtks
    rows = read_directory(table)
    run = exaca_run(vtks[0], rows)
    assert run['name'] == 'Data1' and run['vtk'] == vtks[0]
    assert run['params'] == {'epsilon': 0.015, 'V': 0.005, 'G': 0.05, 'surface_site_frac': 0.005,
                             'material': 'SS316L.json', 'seed': 0}
    expect(ValueError, exaca_run, vtks[0], text='directory table')                               # no table
    expect(ValueError, exaca_run, os.path.join(d, 'Data3.vtk'), rows, text='directory table')    # not listed
    expect(ValueError, exaca_run, vtks[0], {'Data1': {'G': 1.9, 'V': 0.5}}, text='K/m')          # G in K/um
    numbered = read_directory(os.path.join(d, 'numbered.csv'))
    assert list(numbered) == ['1', '2', '3'] and directory_runs(os.path.join(d, 'numbered.csv')) == vtks   # 3 skipped
    run = exaca_run(vtks[1], numbered)
    assert run['name'] == 'Data2' and run['params']['seed'] == 1 and run['params']['material'] == 'IN718.json'
    os.makedirs(os.path.join(d, 'Data2'))                                                       # a run directory first
    assert directory_runs(table) == [vtks[0], os.path.join(d, 'Data2')]


def test_directory_table_any_separator(tmp_path=None):
    d = str(tmp_path or tempfile.mkdtemp())
    for sep in (None, '\t', ','):
        path = os.path.join(d, f'table{len(sep or "")}{sep == ","}.csv')
        with open(path, 'w') as f:
            f.write('\n'.join(TABLE if sep is None else [sep.join(l.split()) for l in TABLE]) + '\n')
        rows = read_directory(path)
        assert list(rows) == ['Data1', 'Data2'], repr(sep)
        assert rows['Data1'] == {'epsilon': 0.015, 'V': 0.005, 'G': 50000, 'surface_site_frac': 0.005,
                                 'material': 'SS316L.json', 'random_seed': 0}, repr(sep)


def test_directory_table_rejects_bad_rows(tmp_path=None):
    d = str(tmp_path or tempfile.mkdtemp())
    for lines, text in ((TABLE + [TABLE[1]], 'twice'), (TABLE + ['Data3 0.01'], 'columns')):
        path = os.path.join(d, 'bad.csv')
        with open(path, 'w') as f:
            f.write('\n'.join(lines) + '\n')
        expect(ValueError, read_directory, path, text=text)


def test_json_way(tmp_path=None):
    d = write_exaca_run(os.path.join(str(tmp_path or tempfile.mkdtemp()), 'run7'), moving_seeds_stack(speed=0.5), seed=7)
    cfg = json.load(open(os.path.join(d, 'input.json')))
    cfg.update(MaterialFileName='/x/Inconel625.json', Substrate={'SurfaceSiteDensity': 0.074, 'Epsilon': 0.002})
    json.dump(cfg, open(os.path.join(d, 'input.json'), 'w'))
    run = exaca_run(d)
    p = run['params']
    assert abs(p['G'] - 1.9) < 1e-9 and abs(p['V'] - 0.558) < 1e-9 and p['seed'] == 7 and p['epsilon'] == 0.002
    assert p['surface_site_density'] == 0.074 and p['material'] == 'Inconel625.json' and run['name'] == 'run7'
    assert run['vtk'] == os.path.join(d, 'test.vtk') and os.path.isfile(run['vtk'])
    assert exaca_run(os.path.join(d, 'input.json')) == run
    expect(ValueError, exaca_run, os.path.join(d, 'test.vtk'), text='run directory')


def test_read_vtk(tmp_path=None):
    if skip_without_vtk('test_read_vtk'):
        return
    ids = moving_seeds_stack(speed=0.5)
    d = write_exaca_run(os.path.join(str(tmp_path or tempfile.mkdtemp()), 'run1'), ids, seed=1)
    field = read_vtk(os.path.join(d, 'test.vtk'))
    assert np.array_equal(field.ids, ids) and field.cell == 0.25 and field.dz == 0.25


def test_cli_table_way(tmp_path=None):
    if skip_without_vtk('test_cli_table_way'):
        return
    d = str(tmp_path or tempfile.mkdtemp())
    table, csv = table_layout(d, sep='\t')
    out = os.path.join(d, 'out.pkl')
    cli([out, '--directory', table, '--orientations', csv, '--span', '3'])
    S = load_samples(out)
    assert {s.physical_params['seed'] for s in S} == {0, 1}
    s0 = next(s for s in S if s.physical_params['seed'] == 0)
    assert abs(s0.physical_params['G'] - 1.9) < 1e-12 and abs(s0.physical_params['R'] - 0.558) < 1e-12
    assert s0.physical_params['run']['epsilon'] == 0.002                         # from the json, not the table
    eps = os.path.join(d, 'eps.pkl')
    cli([eps, '--directory', table, '--orientations', csv, '--span', '3', '--features=["G","V","epsilon"]'])
    e = load_samples(eps)[0]
    assert e.features['joint'] == ['x', 'y', 'z', 'G', 'V', 'epsilon', 'span', 'dx', 'dy']
    assert np.allclose(e.feature_dicts['joint'][:, 5], 0.002 / 0.004)
    select = os.path.join(d, 'select.csv')                                       # a selection: the rows kept
    with open(select, 'w') as f:
        f.write('\n'.join([TABLE[0], TABLE[2]]) + '\n')
    one = os.path.join(d, 'one.pkl')
    cli([one, '--directory', select, '--orientations', csv, '--span', '3'])
    assert {s.physical_params['seed'] for s in load_samples(one)} == {1}
    missing = os.path.join(d, 'missing.csv')
    with open(missing, 'w') as f:
        f.write('\n'.join([TABLE[0], TABLE[1].replace('Data1', 'Data9')]) + '\n')
    for args in ([out, '--directory', table],                                            # no orientations
                 [out, '--directory', os.path.join(d, 'none.csv'), '--orientations', csv],  # no table
                 [out, '--directory', missing, '--orientations', csv],                    # no run directory Data9
                 [os.path.join(d, 'Data1', 'test.vtk'), out, '--orientations', csv],     # a VTK file
                 [eps, out, '--directory', select, '--orientations', csv],                # layouts differ
                 [out, '--directory', table, '--orientations', csv, '--features', 'G,material']):
        expect(SystemExit, cli, args)
    os.remove(os.path.join(d, 'Data1', 'input.json'))
    cfg_less = os.path.join(d, 'Data1')
    expect(SystemExit, cli, [cfg_less, out, '--orientations', csv, '--features', 'G,V,epsilon'])   # no input json


def test_cli_vtk_files(tmp_path=None):
    if skip_without_vtk('test_cli_vtk_files'):
        return
    d = str(tmp_path or tempfile.mkdtemp())
    table, csv = flat_layout(d)
    out = os.path.join(d, 'out.pkl')
    cli([out, '--directory', table, '--orientations', csv, '--span', '3', '--features', 'G,V,epsilon'])
    p = {s.physical_params['seed']: s.physical_params for s in load_samples(out)}
    assert set(p) == {0, 1} and abs(p[0]['G'] - 0.05) < 1e-12 and abs(p[1]['R'] - 0.558) < 1e-12
    assert p[0]['run']['epsilon'] == 0.015 and p[1]['run']['material'] == 'IN718.json'   # from the table rows
    two = os.path.join(d, 'two.pkl')
    cli([two, '--directory', os.path.join(d, 'numbered.csv'), '--orientations', csv, '--span', '3'])
    assert {s.physical_params['seed'] for s in load_samples(two)} == {0, 1}
    vtk1, vtk2 = os.path.join(d, 'Data1.vtk'), os.path.join(d, 'Data2.vtk')
    pair = os.path.join(d, 'pair.pkl')                                       # --dataset: the files given, output last
    cli(['--dataset', vtk1, vtk2, pair, '--directory', table, '--orientations', csv, '--span', '3'])
    assert [s.physical_params for s in load_samples(pair)] == [s.physical_params for s in load_samples(two)]
    one = os.path.join(d, 'one.pkl')                                         # one file, numbered rows; row 3 not used
    cli([one, '--dataset', vtk2, '--directory', os.path.join(d, 'numbered.csv'), '--orientations', csv, '--span', '3'])
    assert {s.physical_params['seed'] for s in load_samples(one)} == {1}
    for args in ([vtk1, out, '--directory', table, '--orientations', csv],                    # a VTK file as a source
                 ['--dataset', vtk1, out, '--orientations', csv],                            # no table
                 ['--dataset', os.path.join(d, 'src', 'Data1', 'test.vtk'), out, '--directory', table,
                  '--orientations', csv],                                                    # no row 'test'
                 ['--dataset', os.path.join(d, 'Data7.vtk'), out, '--directory', table, '--orientations', csv]):  # no file
        expect(SystemExit, cli, args)


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('ok', name)

"""Tests for exaca/make_runs.py: the run inputs, and the directory table as the record of the runs.
Run with pytest or `python tests/test_exaca_runs.py`."""
import sys, os, json, tempfile, importlib.util, numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
from extract.exaca_reader import read_directory, directory_runs, exaca_run

spec = importlib.util.spec_from_file_location('make_runs', os.path.join(ROOT, 'exaca', 'make_runs.py'))
make_runs = importlib.util.module_from_spec(spec); spec.loader.exec_module(make_runs)
BASE = os.path.join(ROOT, 'exaca', 'input.json')


def generate(args, tmp_path=None):
    out = os.path.join(str(tmp_path or tempfile.mkdtemp()), 'out')
    make_runs.main([BASE, out] + args)
    return out


def expect_exit(args):
    try:
        make_runs.main(args)
    except SystemExit as e:
        assert e.code != 0
    else:
        raise AssertionError(f'no error for {args}')


def test_random_runs_and_table(tmp_path=None):
    out = generate(['--runs', '6', '--G', '0.5', '10', '--V', '2', '--epsilon', '0.001', '0.004', '--seed', '1001'], tmp_path)
    tasks = open(os.path.join(out, 'tasks.txt')).read().split()
    names = [f'Data{i}' for i in range(1, 7)]
    rows = read_directory(os.path.join(out, 'directory.csv'))
    assert sorted(tasks) == names and [rows[n]['G'] for n in tasks] == sorted(r['G'] for r in rows.values())
    assert list(rows) == names and list(rows['Data1']) == ['epsilon', 'V', 'G', 'surface_site_density', 'material', 'random_seed']
    assert directory_runs(os.path.join(out, 'directory.csv')) == [os.path.join(os.path.abspath(out), n) for n in names]
    for i, name in enumerate(names):
        cfg = json.load(open(os.path.join(out, name, 'input.json')))
        assert cfg['RandomSeed'] == 1001 + i and cfg['Printing']['OutputFile'] == name and cfg['Printing']['PathToOutput'] == './'
        assert np.isclose(cfg['Domain']['TimeStep'], 0.25 / (144 * 2.0))
        run, r = exaca_run(os.path.join(out, name)), rows[name]
        p = run['params']
        assert run['name'] == name and run['vtk'] == os.path.join(os.path.abspath(out), name, name + '.vtk')
        assert np.isclose(p['G'], r['G'] / 1e6, rtol=1e-12) and np.isclose(p['V'], r['V'], rtol=1e-12)      # table = json
        assert (p['epsilon'], p['seed'], p['surface_site_density'], p['material']) == \
               (r['epsilon'], r['random_seed'], r['surface_site_density'], r['material'])
        assert 0.5 <= p['G'] <= 10 and p['V'] == 2.0 and 0.001 <= p['epsilon'] <= 0.004 and p['material'] == 'Inconel625.json'
    assert len({r['epsilon'] for r in rows.values()}) == 6                              # drawn per run
    again = generate(['--runs', '6', '--G', '0.5', '10', '--V', '2', '--epsilon', '0.001', '0.004', '--seed', '1001'])
    assert open(os.path.join(again, 'directory.csv')).read() == open(os.path.join(out, 'directory.csv')).read()


def test_grid_runs(tmp_path=None):
    out = generate(['--grid', '--G', '0.5', '5', '--V', '0.2', '2', '--epsilon', '0.002', '--repeats', '3',
                    '--prefix', 'run', '--steps-per-cell', '0'], tmp_path)
    rows = read_directory(os.path.join(out, 'directory.csv'))
    assert len(rows) == 12 and list(rows)[0] == 'run1'
    combos = [(r['G'], r['V']) for r in rows.values()]
    assert sorted(set(combos)) == [(500000.0, 0.2), (500000.0, 2.0), (5000000.0, 0.2), (5000000.0, 2.0)]
    assert all(combos.count(c) == 3 for c in set(combos)) and len({r['random_seed'] for r in rows.values()}) == 12
    assert json.load(open(os.path.join(out, 'run1', 'input.json')))['Domain']['TimeStep'] == json.load(open(BASE))['Domain']['TimeStep']
    assert json.load(open(os.path.join(out, 'make_runs.json')))['repeats'] == 3


def test_refuses_bad_input(tmp_path=None):
    out = generate(['--runs', '1', '--G', '1', '--V', '1', '--epsilon', '0.002'], tmp_path)
    expect_exit([BASE, out, '--runs', '1', '--G', '1', '--V', '1', '--epsilon', '0.002'])               # not empty
    fresh = os.path.join(str(tmp_path or tempfile.mkdtemp()), 'fresh')
    expect_exit([BASE, fresh, '--G', '1', '--V', '1', '--epsilon', '0.002'])                            # no --runs
    expect_exit([BASE, fresh, '--runs', '2', '--G', '1', '2', '3', '--V', '1', '--epsilon', '0.002'])   # 3 values, no grid


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('ok', name)

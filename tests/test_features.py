"""Tests for extract.features: fixed and fitted scalings of the run parameters, and the spec file.
Run with pytest or `python tests/test_features.py`."""
import sys, os, json, math, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from extract.features import Feature, PAPER, parse_names, as_features, fit_features, feature_values, parameter_ranges, save_spec, load_spec

RUNS = [{'G': 0.05, 'V': 0.005, 'epsilon': 0.015, 'material': 'SS316L.json', 'seed': 0},
        {'G': 0.5, 'V': 0.05, 'epsilon': 0.045, 'material': 'IN718.json', 'seed': 1},
        {'G': 5.0, 'V': 0.5, 'epsilon': 0.03, 'material': 'IN625.json', 'seed': 2}]


def expect(error, fn, *args, text=''):
    try:
        fn(*args)
    except error as e:
        assert text in str(e), str(e)
    else:
        raise AssertionError(f'no {error.__name__} from {fn.__name__}{args}')


def test_fixed_scalings_are_the_papers():
    p = {'G': 1.9, 'V': 0.558, 'epsilon': 0.002}
    assert feature_values(as_features(('G', 'V', 'epsilon')), p) == [1 - 1.9 / 10, 0.558 / 2, 0.002 / 0.004]
    assert as_features([PAPER['V'], 'G']) == [PAPER['V'], PAPER['G']]
    expect(ValueError, as_features, ('G', 'material'), text='material')
    expect(ValueError, PAPER['epsilon'].value, {'G': 1.9}, text='epsilon')


def test_names():
    assert parse_names('G,V') == ('G', 'V') and parse_names('["G", "V","delta_IRF"]') == ('G', 'V', 'delta_IRF')
    assert parse_names('') == ()
    expect(ValueError, parse_names, 'G,G', text='twice')


def test_fit_spans_the_unit_interval():
    f = fit_features(('G', 'V', 'epsilon'), RUNS, log=('G', 'V'))
    assert [x.name for x in f] == ['G', 'V', 'epsilon'] and [x.log for x in f] == [True, True, False]
    rows = [feature_values(f, p) for p in RUNS]
    for column in zip(*rows):
        assert abs(min(column)) < 1e-12 and abs(max(column) - 1) < 1e-12
    assert abs(rows[1][0] - 0.5) < 1e-12 and abs(rows[1][1] - 0.5) < 1e-12        # log: the middle decade at one half
    assert abs(rows[2][2] - 0.5) < 1e-12                                          # linear
    beyond = feature_values(f, {'G': 50.0, 'V': 0.5, 'epsilon': 0.0})             # outside the fitted runs
    assert abs(beyond[0] - 1.5) < 1e-12 and abs(beyond[2] + 0.5) < 1e-12
    assert parameter_ranges(f, RUNS) == {'G': [0.05, 5.0], 'V': [0.005, 0.5], 'epsilon': [0.015, 0.045]}


def test_fit_text_and_constant_parameters():
    f = fit_features(('material', 'seed'), RUNS)
    assert [x.name for x in f] == ['material=IN625.json', 'material=IN718.json', 'material=SS316L.json', 'seed']
    assert [feature_values(f, p)[:3] for p in RUNS] == [[0, 0, 1], [0, 1, 0], [1, 0, 0]]
    assert feature_values(f, {'material': 'other.json', 'seed': 1})[:3] == [0, 0, 0]
    constant = fit_features(('G',), [RUNS[0], dict(RUNS[1], G=0.05)])[0]
    assert constant.value({'G': 0.05}) == 0 and constant.value({'G': 1.05}) == 1
    assert parameter_ranges(f, RUNS) == {'seed': [0, 2]}


def test_fit_rejects_what_it_cannot_scale():
    expect(ValueError, fit_features, ('G', 'delta_IRF'), RUNS, text='delta_IRF')
    expect(ValueError, fit_features, ('material',), RUNS, ('material',), text='text')
    expect(ValueError, fit_features, ('seed',), RUNS, ('seed',), text='positive')
    f = fit_features(('G',), RUNS, log=('G',))[0]
    expect(ValueError, f.value, {'G': 0.0}, text='positive')
    expect(ValueError, f.value, {'G': 'high'}, text='number')


def test_spec_file_roundtrip(tmp_path=None):
    path = os.path.join(str(tmp_path or tempfile.mkdtemp()), 'dataset_x.json')
    f = fit_features(('G', 'material', 'epsilon'), RUNS, log=('G',))
    save_spec(path, f, z_range_um=48.0, runs=3)
    back, info = load_spec(path)
    assert back == f and info == {'z_range_um': 48.0, 'runs': 3}
    assert all(feature_values(back, p) == feature_values(f, p) for p in RUNS)
    written = json.load(open(path))['features']
    assert written[0] == {'name': 'G', 'column': 'G', 'scale': math.log10(5.0) - math.log10(0.05), 'shift': f[0].shift, 'log': True}
    assert written[1] == {'name': 'material=IN625.json', 'column': 'material', 'equals': 'IN625.json'}


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('ok', name)

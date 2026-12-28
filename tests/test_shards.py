"""Tests for extract/shards.py: the dataset as a directory of shards. Run with pytest."""
import os
import sys
from types import SimpleNamespace
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_cli import graphs_of  # noqa: E402
from extract.dataset import main as dataset  # noqa: E402
from extract.features import load_spec  # noqa: E402
from extract.graph3d import Graph3D  # noqa: E402
from extract.samples import build_samples  # noqa: E402
from extract.shards import ShardSet, assign_shards, select_features, read_manifest, sample_to_arrays, write_shards  # noqa: E402

FEATURES = {'grain': ['x', 'y', 'z', 'area', 'cosx', 'sinx', 'cosz', 'sinz', 'span', 'darea'],
            'joint': ['x', 'y', 'z', 'G', 'V', 'epsilon', 'span', 'dx', 'dy']}
PUSH, PULL, CONNECT = ('grain', 'push', 'joint'), ('joint', 'pull', 'grain'), ('joint', 'connect', 'joint')


def fake_run(seed, n=6, grains=10):
    """n samples of one run, laid out as extract.dataset writes them, with random values."""
    rng, samples = np.random.default_rng(seed), []
    for k in range(n):
        g = grains + int(rng.integers(0, 4))
        j = 2 * g
        e = 3 * j
        push = np.stack([rng.integers(0, g, e), np.repeat(np.arange(j), 3)])
        connect = np.stack([np.repeat(np.arange(j), 3), rng.integers(0, j, e)])
        samples.append(SimpleNamespace(
            feature_dicts={'grain': rng.random((g, 10)), 'joint': rng.random((j, 9))},
            target_dicts={'grain': 0.01 * rng.normal(size=(g, 1)), 'joint': 0.01 * rng.normal(size=(j, 2)),
                          'grain_event': rng.integers(0, 2, g), 'edge_event': rng.choice([-100, 0, 1], e),
                          'edge': 0.01 * rng.normal(size=e)},
            mask={'grain': rng.integers(0, 2, (g, 1)), 'joint': rng.integers(0, 2, (j, 1)), 'edge': rng.integers(0, 2, e)},
            edge_index_dicts={PUSH: push, PULL: push[::-1].copy(), CONNECT: connect},
            edge_weight_dicts={edge: rng.random((e, 1)) for edge in (PUSH, PULL, CONNECT)},
            features=FEATURES, targets={'grain': ['darea'], 'joint': ['dx', 'dy']},
            targets_scaling={'grain': 20, 'joint': 5}, events={'grain_event': 'elimination', 'edge_event': 'rotation'},
            physical_params={'seed': seed, 'height': k}, span=3, additional_features={}))
    return samples


def fake_dataset(path, runs=6, n=6, params={}, **options):
    """A dataset of fake runs at `path`: ({run name: its samples}, manifest, train ShardSet)."""
    runs = {f'run{i}': fake_run(i, n) for i in range(runs)}
    write_shards(path, [(name, params.get(name, {}), samples) for name, samples in runs.items()], list,
                 **{'val_fraction': 0.34, 'runs_per_shard': 2, **options})
    manifest = read_manifest(path)
    return runs, manifest, ShardSet(path, manifest['splits']['train'])


def original(data, manifest, runs, i):
    """The sample that sample i of a ShardSet was written from."""
    sample = data.sample(i)
    return runs[manifest['runs'][int(sample['meta.run'][0])]['name']][int(sample['meta.layer'][0])]


def test_shards_hold_every_sample_and_split_by_run(tmp_path):
    root = str(tmp_path / 'shards')
    runs, manifest, _ = fake_dataset(root)
    val = {r['name'] for r in manifest['runs'] if r['split'] == 'val'}
    assert len(val) == 2 and sum(s['samples'] for s in manifest['splits']['val']) == 12
    seen = set()
    for split, shards in manifest['splits'].items():
        data = ShardSet(root, shards)
        for i in range(len(data)):
            sample, run = data.sample(i), int(data.sample(i)['meta.run'][0])
            name = manifest['runs'][run]['name']
            assert (name in val) == (split == 'val')
            seen.add((name, int(sample['meta.layer'][0])))
            for field, a in sample_to_arrays(original(data, manifest, runs, i), run).items():
                assert np.array_equal(sample[field], a) and sample[field].dtype == a.dtype, field
    assert len(seen) == 36
    with pytest.raises(FileExistsError):
        fake_dataset(root)
    _, manifest, _ = fake_dataset(str(tmp_path / 'named'), val_runs=['run1'])
    assert [r['name'] for r in manifest['runs'] if r['split'] == 'val'] == ['run1']
    with pytest.raises(ValueError):
        fake_dataset(str(tmp_path / 'missing'), val_runs=['run9'])


def test_assign_shards_gives_every_shard_to_one_rank():
    shards = [{'file': str(i), 'samples': n} for i, n in enumerate([5, 9, 1, 7, 3, 3])]
    ranks = assign_shards(shards, 3)
    assert sorted(s['file'] for rank in ranks for s in rank) == list('012345')
    assert [sum(s['samples'] for s in rank) for rank in ranks] == [9, 10, 9] and ranks == assign_shards(shards[::-1], 3)


def test_order_and_layout_of_the_runs(tmp_path):
    order = lambda manifest, data: [manifest['runs'][int(i)]['name'] for i in data.fields['meta.run'][::6]]
    _, *a = fake_dataset(str(tmp_path / 'a'), val_fraction=0)
    _, *b = fake_dataset(str(tmp_path / 'b'), val_fraction=0)
    _, *c = fake_dataset(str(tmp_path / 'c'), val_fraction=0, seed=None)
    assert order(*a) == order(*b) != order(*c) == [f'run{i}' for i in range(6)]
    other = fake_run(1)
    for sample in other:
        sample.features = dict(FEATURES, grain=FEATURES['grain'][::-1])
    for runs_per_shard in (1, 2):
        with pytest.raises(ValueError, match='layouts'):
            write_shards(str(tmp_path / f'd{runs_per_shard}'), [('a', {}, fake_run(0)), ('b', {}, other)], list, 0,
                         runs_per_shard=runs_per_shard)


def test_dataset_command(tmp_path):
    _, graphs, _ = graphs_of(str(tmp_path), seeds=(7, 8, 9))
    root, val = str(tmp_path / 'dataset'), tmp_path / 'val.txt'
    val.write_text('run8\n')
    dataset([graphs, root, '--features', 'V,seed', '--span', '3', '--val-runs', str(val), '--runs-per-shard', '1', '--jobs', '2'])
    manifest = read_manifest(root)
    assert [(r['name'], r['split'], r['params']['seed']) for r in manifest['runs']] == [
        ('run7', 'train', 7), ('run8', 'val', 8), ('run9', 'train', 9)]
    assert manifest['schema']['nodes']['joint'] == ['x', 'y', 'z', 'V', 'seed', 'span', 'dx', 'dy']
    assert [len(shards) for shards in manifest['splits'].values()] == [2, 1]
    features = load_spec(os.path.join(root, 'features.json'))[0]
    for shards in manifest['splits'].values():
        for shard in shards:
            data = ShardSet(root, [shard])
            run = int(data.fields['meta.run'][0])
            graph3d = Graph3D.load(os.path.join(graphs, manifest['runs'][run]['name'] + '.npz'))
            samples = build_samples(graph3d, span=3, features=features)
            assert len(samples) == len(data) == manifest['runs'][run]['samples']
            for i, sample in enumerate(samples):
                assert all(np.array_equal(data.field(field, i), a) for field, a in sample_to_arrays(sample, run).items())


def test_select_features():
    joint = ['x', 'y', 'z', 'G', 'V', 'material=a', 'material=b', 'span', 'dx', 'dy']
    schema = {'nodes': {'grain': ['x'], 'joint': joint}}
    keep, chosen = select_features(schema, ['material', 'V'])
    assert keep == [0, 1, 2, 4, 5, 6, 7, 8, 9]
    assert chosen['nodes'] == {'grain': ['x'], 'joint': [joint[i] for i in keep]}
    assert select_features(schema, ['material=b'])[0] == [0, 1, 2, 6, 7, 8, 9]
    assert select_features(schema)[0] == list(range(10))
    with pytest.raises(ValueError):
        select_features(schema, ['G', 'epsilon'])

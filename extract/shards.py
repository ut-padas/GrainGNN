"""A dataset as a directory of shards: whole runs packed into .npz files of named arrays.

DIR/manifest.json      layout of the samples, runs (name, split, samples, parameters), shards per split
DIR/features.json      how the run parameters became features (features.save_spec)
DIR/<split>/NNNNN.npz  per field, the arrays of all samples one after the other, and <field>.len, their lengths
Fields: x.<node>, y.<target>, mask.<target>, edge_index.<src>__<rel>__<dst> (E, 2), edge_attr.<src>__<rel>__<dst>,
meta.<name>.
"""
import json
import multiprocessing
import os
import random
import numpy as np

FORMAT = 1
SPLITS = ('train', 'val')


def edge_key(edge_type):
    return '__'.join(edge_type)


def edge_type(key):
    return tuple(key.split('__'))


# ------------------------------------------------------------------------------------------------ writing

def schema_of(sample):
    """The layout that all samples of a dataset share."""
    return {'nodes': {node: list(names) for node, names in sample.features.items()},
            'edges': [list(et) for et in sample.edge_index_dicts],
            'targets': {node: list(names) for node, names in sample.targets.items()},
            'targets_scaling': dict(sample.targets_scaling), 'events': dict(sample.events)}


def to_32bit(a):
    """float32 or int32."""
    a = np.asarray(a)
    return a.astype(np.float32 if a.dtype.kind == 'f' else np.int32)


def sample_to_arrays(sample, run):
    """The named arrays of one sample; `run` is the index of its run in the manifest."""
    fields = {f'x.{node}': to_32bit(a) for node, a in sample.feature_dicts.items()}
    fields.update({f'y.{target}': to_32bit(a) for target, a in sample.target_dicts.items()})
    fields.update({f'mask.{target}': np.asarray(a).astype(np.uint8) for target, a in sample.mask.items()})
    fields.update({f'edge_index.{edge_key(et)}': to_32bit(a).T for et, a in sample.edge_index_dicts.items()})
    fields.update({f'edge_attr.{edge_key(et)}': to_32bit(a) for et, a in sample.edge_weight_dicts.items()})
    meta = dict(run=run, layer=sample.physical_params['height'], span=sample.span)
    fields.update({f'meta.{name}': np.array([value], np.int32) for name, value in meta.items()})
    return fields


def write_shard(path, runs, make_samples):
    """One shard from runs [(index in the manifest, task)] (write_shards). Returns (samples per run, schema)."""
    columns, counts, schema = {}, [], None
    for index, task in runs:
        samples = make_samples(task)
        counts.append(len(samples))
        for sample in samples:
            schema = schema or schema_of(sample)
            if schema_of(sample) != schema:
                raise ValueError(f'{path}: samples with different layouts: {schema_of(sample)} and {schema}')
            for name, a in sample_to_arrays(sample, index).items():
                columns.setdefault(name, []).append(a)
    arrays = {name: np.concatenate(parts) for name, parts in columns.items()}
    arrays.update({f'{name}.len': np.array([len(a) for a in parts], np.int32) for name, parts in columns.items()})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(f'{path}.tmp.npz', **arrays)
    os.replace(f'{path}.tmp.npz', path)
    return counts, schema


def split_runs(names, order, val_fraction, val_runs):
    """{split: indices of its runs, in `order`}: the runs named in val_runs, or the first val_fraction of the order (at
    least one run, unless it is 0), are for val."""
    if val_runs is None:
        val = set(order[:max(round(val_fraction * len(names)), val_fraction > 0)])
    else:
        missing = sorted(set(val_runs) - set(names))
        if missing:
            raise ValueError(f'val runs not found: {missing[:5]}')
        val = {i for i, name in enumerate(names) if name in set(val_runs)}
    return {'train': [i for i in order if i not in val], 'val': [i for i in order if i in val]}


def write_shards(out, runs, make_samples, val_fraction=0.05, val_runs=None, runs_per_shard=16, seed=35, jobs=1):
    """The dataset of runs [(name, parameters, task)] in the new or empty directory `out`: whole runs in one split
    (split_runs), in an order shuffled with `seed` (None: the given order). make_samples(task) gives the samples of a
    run. Returns the manifest."""
    names = [name for name, _, _ in runs]
    if len(set(names)) < len(names):
        raise ValueError('run names are not unique')
    if os.path.isdir(out) and os.listdir(out):
        raise FileExistsError(f'{out}: the directory is not empty')
    order = list(range(len(runs)))
    if seed is not None:
        random.Random(seed).shuffle(order)
    plan = []                                              # per shard (split, file, indices of its runs)
    for split, run_ids in split_runs(names, order, val_fraction, val_runs).items():
        for n, first in enumerate(range(0, len(run_ids), runs_per_shard)):
            plan.append((split, os.path.join(split, f'{n:05d}.npz'), run_ids[first:first + runs_per_shard]))
    calls = [(os.path.join(out, file), [(i, runs[i][2]) for i in run_ids], make_samples) for _, file, run_ids in plan]
    if jobs > 1:
        with multiprocessing.get_context('spawn').Pool(jobs) as pool:      # fork from a threaded process can deadlock
            written = pool.starmap(write_shard, calls, chunksize=1)
    else:
        written = [write_shard(*call) for call in calls]

    schemas = [schema for _, schema in written if schema is not None]
    if not schemas:
        raise ValueError('the runs have no samples')
    if any(schema != schemas[0] for schema in schemas):
        raise ValueError('shards with different sample layouts')
    manifest = {'format': FORMAT, 'schema': schemas[0],
                'runs': [{'name': name, 'params': params} for name, params, _ in runs],
                'splits': {split: [] for split in SPLITS}}
    for (split, file, run_ids), (counts, _) in zip(plan, written):
        if sum(counts):
            manifest['splits'][split].append({'file': file, 'samples': sum(counts), 'runs': len(run_ids)})
        for i, count in zip(run_ids, counts):
            manifest['runs'][i].update(split=split, samples=count)
    path = os.path.join(out, 'manifest.json')
    with open(f'{path}.tmp', 'w') as f:
        json.dump(manifest, f, indent=1)
    os.replace(f'{path}.tmp', path)
    return manifest


# ------------------------------------------------------------------------------------------------ reading

def read_manifest(root):
    with open(os.path.join(root, 'manifest.json')) as f:
        manifest = json.load(f)
    if manifest.get('format') != FORMAT:
        raise ValueError(f'{root}: shard format {manifest.get("format")}, expected {FORMAT}')
    return manifest


def select_features(schema, names=None):
    """(columns of x.joint to keep, schema with those columns): all, or of the run parameters only `names`. A name
    stands for its feature, and for the 0/1 features <name>=<value> of a text parameter."""
    joint = schema['nodes']['joint']
    if names is None:
        return list(range(len(joint))), schema
    first, stop = joint.index('z') + 1, joint.index('span')            # the run parameters
    parameter = {i: joint[i].split('=')[0] for i in range(first, stop)}
    unknown = [name for name in names if name not in joint[first:stop] and name not in parameter.values()]
    if unknown:
        raise ValueError(f'features {unknown} are not among the run parameters {joint[first:stop]} of the dataset')
    keep = [i for i in range(len(joint)) if i not in parameter or joint[i] in names or parameter[i] in names]
    return keep, {**schema, 'nodes': {**schema['nodes'], 'joint': [joint[i] for i in keep]}}


def feature_scaling(root, names):
    """How the features `names` were made from the run parameters: their entries in features.json ([] without one)."""
    path = os.path.join(root, 'features.json')
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [entry for entry in json.load(f)['features'] if entry['name'] in names]


def assign_shards(shards, world_size):
    """The shards of each rank: largest first, to the rank with the fewest samples. The same on every rank."""
    ranks, load = [[] for _ in range(world_size)], [0] * world_size
    for shard in sorted(shards, key=lambda s: (-s['samples'], s['file'])):
        rank = load.index(min(load))
        ranks[rank].append(shard)
        load[rank] += shard['samples']
    return ranks


class ShardSet:
    """The samples of some shards, in memory: per field one array, with the first row and the length of every sample.
    joint: the columns of x.joint to keep (select_features), default all."""

    def __init__(self, root, shards, joint=None):
        arrays = {}
        for shard in shards:
            with np.load(os.path.join(root, shard['file'])) as z:
                for name in z.files:
                    a = z[name]
                    arrays.setdefault(name, []).append(a[:, joint] if name == 'x.joint' and joint is not None else a)
        arrays = {name: np.concatenate(parts) for name, parts in arrays.items()}
        self.fields = {name: a for name, a in arrays.items() if not name.endswith('.len')}
        self.length = {name: arrays[f'{name}.len'].astype(np.int64) for name in self.fields}
        self.first = {name: np.cumsum(length) - length for name, length in self.length.items()}
        self.n = len(self.length['meta.run']) if self.fields else 0

    def __len__(self):
        return self.n

    def field(self, name, i):
        """Field `name` of sample i, a view."""
        first = self.first[name][i]
        return self.fields[name][first:first + self.length[name][i]]

    def sample(self, i):
        return {name: self.field(name, i) for name in self.fields}

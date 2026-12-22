"""python -m extract.dataset <graph> [<graph> ...] <out dir> [options]      (graingnn-dataset ... after pip install)

The training dataset from 3D graphs (python -m extract.graph), for python -m training: shards of the samples and
manifest.json (shards.py). A 3D graph is given as a .npz file or a directory of them; @FILE reads the paths from a file.
The run parameters on the junctions are chosen and scaled here, not in the 3D graphs. <out dir>/features.json records
them (the spec); --spec gives the same features to a later dataset or to rollout data.
"""
import argparse, os, re
from collections import Counter
from typing import NamedTuple
from .exaca_reader import read_directory, run_row, directory_params
from .features import parse_names, as_features, fit_features, feature_values, parameter_ranges, save_spec, load_spec
from .shards import write_shards
from .samples import build_samples, default_span, summary, PARAM_FEATURES, Z_RANGE_UM
from .graph3d import Graph3D, read_meta
from .checks import check_samples, require_valid, Invalid


def log(name, text):
    """Print the lines of `text` under the name of the run."""
    print('\n'.join(f'{name}: {line}' for line in text.split('\n')), flush=True)


def natural_order(name):
    """Sort key that orders digit runs as numbers: Data2 before Data10."""
    return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', name)]


def find_graphs(sources):
    """The 3D graph files of `sources`: a .npz file as given, a directory as the .npz files in it in number order."""
    paths = []
    for src in sources:
        if os.path.isdir(src):
            found = [os.path.join(src, f) for f in sorted(os.listdir(src), key=natural_order) if f.endswith('.npz')]
        else:
            found = [src] if src.endswith('.npz') and os.path.isfile(src) else []
        if not found:
            raise ValueError(f'{src}: not a 3D graph (.npz) or a directory of them')
        paths += found
    return paths


def unique_run_names(paths, stored):
    """Run names for a dataset: the name stored in each 3D graph, prefixed by the directory of its file (relative to
    the common directory of all) where several 3D graphs store the same one. ValueError if two still coincide."""
    count = Counter(stored)
    folders = [os.path.dirname(os.path.abspath(p)) for p in paths]
    base = os.path.commonpath(folders)
    names = []
    for name, folder in zip(stored, folders):
        if count[name] > 1:
            name = os.path.normpath(os.path.join(os.path.relpath(folder, base), name))
        names.append(name)
    twice = sorted(name for name, n in Counter(names).items() if n > 1)
    if twice:
        raise ValueError(f'run names must differ within a dataset: {", ".join(twice[:5])} occur twice')
    return names


def read_runs(paths, rows=None):
    """[(name, parameters)] of the 3D graphs: the names made unique (unique_run_names), the parameters extended by the
    run's row of a directory table (rows: read_directory)."""
    metas = [read_meta(p) for p in paths]
    stored = [meta.get('name') or os.path.splitext(os.path.basename(p))[0] for meta, p in zip(metas, paths)]
    names = unique_run_names(paths, stored)
    runs = []
    for name, stored_name, meta in zip(names, stored, metas):
        params = dict(meta.get('params', {}))
        row = run_row(stored_name, rows) if rows else None     # the table row goes by the stored name, not the prefixed one
        if row is not None:
            params.update(directory_params(rows[row]))
        runs.append((name, params))
    return runs


class Task(NamedTuple):
    """What the samples of one run are built from."""
    path: str               # of its 3D graph
    name: str
    params: dict
    features: list
    z_range: float          # um
    args: argparse.Namespace


def samples_from_graph(task):
    """The samples of one run."""
    path, name, params, features, z_range, args = task
    graph3d = Graph3D.load(path)
    graph3d.name, graph3d.params = name, params
    span = args.span or default_span(graph3d)
    try:
        samples = build_samples(graph3d, span=span, stride=args.stride, z_range_um=z_range, features=features)
    except ValueError as e:
        raise ValueError(f'{name}: {e}') from None
    if args.check:
        require_valid(name, check_samples(samples, graph3d, z_range))
    log(name, f'span {span} layers = {span * graph3d.dz:.2f} um\n' + summary(samples, graph3d))
    return samples


def choose_features(args, runs):
    """(features, z range) of the dataset: those of --spec, or --features scaled as --scaling says. Every run must
    have the parameters of the features."""
    spec = {}
    if args.spec:
        features, spec = load_spec(args.spec)
    else:
        names = parse_names(args.features) if args.features else PARAM_FEATURES
        log_names = parse_names(args.log or '')
        if set(log_names) - set(names):
            raise ValueError(f'--log {args.log}: not among the features {", ".join(names)}')
        if args.scaling == 'paper':
            features = as_features(names)
        else:
            features = fit_features(names, [params for _, params in runs], log_names)
    z_range = args.z_range or spec.get('z_range_um', Z_RANGE_UM)
    for name, params in runs:
        try:
            feature_values(features, params)
        except ValueError as e:
            raise ValueError(f'{name}: {e}')
    return features, z_range


def add_options(parser):
    """The options that choose the samples of the runs and their features. --features, --scaling and --log have no
    default value: prepare_dataset has to see whether they were given next to --spec."""
    parser.add_argument('--features', metavar='NAMES', help='run parameters on the junctions, comma separated (default G,V); '
                        'a text parameter gives one 0/1 feature per value')
    parser.add_argument('--scaling', choices=('fit', 'paper'), help='fit: every feature spans 0..1 over these runs (default); '
                        'paper: the fixed scalings of extract.features.PAPER')
    parser.add_argument('--log', metavar='NAMES', help='features fitted in log10, comma separated')
    parser.add_argument('--spec', metavar='FILE', help='the features of an earlier dataset (features.json), in place of '
                        '--features, --scaling and --log')
    parser.add_argument('--params', metavar='TABLE', help='directory table whose columns are added to the run parameters, '
                        'by run name (format and units as --directory of python -m extract.graph)')
    parser.add_argument('--span', type=int, help='layers (default: calibrated from the event rates of each run)')
    parser.add_argument('--stride', type=int, help='layers between the samples of a run (default: half the span)')
    parser.add_argument('--z-range', type=float, help=f'um, the height z and span are scaled by (default {Z_RANGE_UM:g}, '
                        'or that of --spec)')
    parser.add_argument('--check', action='store_true', help='verify the samples of every run against its 3D graph (checks)')


def prepare_dataset(args, sources):
    """(tasks, spec) for the options of add_options: a Task per 3D graph of `sources`, and what save_spec
    records of their dataset. ValueError or OSError on what cannot be used."""
    if args.spec and (args.features or args.scaling or args.log):
        raise ValueError('--spec replaces --features, --scaling and --log')
    if args.log and args.scaling == 'paper':
        raise ValueError('--log goes with --scaling fit')
    paths = find_graphs(sources)
    runs = read_runs(paths, read_directory(args.params) if args.params else None)
    features, z_range = choose_features(args, runs)
    spec = dict(features=features, z_range_um=z_range, runs=len(runs),
                ranges=parameter_ranges(features, [params for _, params in runs]))
    return [Task(path, name, params, features, z_range, args) for path, (name, params) in zip(paths, runs)], spec


def read_run_names(path):
    """Run names: one per line, or the first column of a directory table (.csv)."""
    if path.endswith('.csv'):
        return list(read_directory(path))
    with open(path) as f:
        return f.read().split()


def write_dataset(args, tasks, spec):
    """The shards, their manifest and the spec, in args.out."""
    from extract.dataset import samples_from_graph    # importable name: spawn workers cannot see -m's __main__
    val_runs = read_run_names(args.val_runs) if args.val_runs else None
    manifest = write_shards(args.out, [(task.name, task.params, task) for task in tasks], samples_from_graph,
                            args.val_fraction, val_runs, args.runs_per_shard,
                            args.shuffle_seed if args.shuffle_seed >= 0 else None, args.jobs)
    save_spec(os.path.join(args.out, 'features.json'), **spec, samples=sum(run['samples'] for run in manifest['runs']))
    for split, shards in manifest['splits'].items():
        print(f'{split}: {sum(s["samples"] for s in shards)} samples from {sum(s["runs"] for s in shards)} runs in '
              f'{len(shards)} shards -> {os.path.join(args.out, split)}')


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m extract.dataset', description=__doc__, fromfile_prefix_chars='@',
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('paths', nargs='+', metavar='graph ... out', help='3D graphs (.npz files or directories of them), '
                        'then the output, a new directory')
    add_options(parser)
    parser.add_argument('--val-fraction', type=float, default=0.05, help='fraction of the runs for val (default 0.05)')
    parser.add_argument('--val-runs', metavar='FILE', help='the runs for val: names, one per line, or a directory table')
    parser.add_argument('--runs-per-shard', type=int, default=16, help='default 16')
    parser.add_argument('--shuffle-seed', type=int, default=35, help='run order in the dataset (-1: the given order)')
    parser.add_argument('--jobs', type=int, default=1, help='shards built in parallel')
    args = parser.parse_args(argv)
    *sources, args.out = args.paths
    if args.out.endswith(('.pkl', '.npz')):
        parser.error(f'{args.out}: the output is a directory, for python -m training')
    if not sources:
        parser.error('no 3D graph given')
    try:
        tasks, spec = prepare_dataset(args, sources)
    except (OSError, ValueError) as e:
        parser.error(str(e))
    try:
        write_dataset(args, tasks, spec)
    except (Invalid, OSError, ValueError) as e:
        parser.exit(1, f'{parser.prog}: {e}\n')


if __name__ == '__main__':
    main()

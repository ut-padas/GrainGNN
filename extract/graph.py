"""python -m extract.graph <source> [<source> ...] <out dir> [options]      (graingnn-graph ... after pip install)

One run graph per ExaCA run, <out dir>/<name>.npz: the tracked junction graph, the run parameters as given, and what
the graph loses when it is drawn back onto the cells.
A source is a run directory of exaca/make_runs.py or its input json. --dataset VTK ... with --directory TABLE takes
VTK files and the parameters of their rows in the table.
A run that cannot be read, or that fails --check, is not saved; the others are, and the command ends with an error.
"""
import argparse, os, traceback
import multiprocessing
from collections import Counter
from .exaca_reader import read_vtk, exaca_theta, exaca_run, read_directory, directory_runs, table_row
from .stack_tracking import slice_graphs, track_stack
from .trajectory import smooth_tracks
from .graingnn_view import track_view, summary as view_summary
from .fidelity import stack_fidelity, summary as fidelity_summary
from .checks import check_run, require_valid, Invalid


def log(name, text):
    """Print the lines of `text` under the name of the run."""
    print('\n'.join(f'{name}: {line}' for line in text.split('\n')), flush=True)


def save_graph(run, args):
    """Extract one run (exaca_run) and save its run graph. Returns the path."""
    name = run['name']
    field = read_vtk(run['vtk'])
    field.theta = exaca_theta(field.ids, args.orientations, theta_x=args.theta_x)
    graphs = slice_graphs(field)
    raw = track_stack(field, verbose=args.verbose, graphs=graphs)
    view = track_view(field, raw=raw, graphs=graphs)
    traj = view.traj
    log(name, view_summary(raw, view) + f'\nparameters {run["params"]}')
    if args.smooth > 1:
        smooth_tracks(traj, args.smooth)
    traj.fidelity = stack_fidelity(field.ids, view.field.ids, traj)
    log(name, fidelity_summary(traj.fidelity, traj))
    if args.check:
        require_valid(name, check_run(raw, view))
    path = os.path.join(args.out, name + '.npz')
    traj.name, traj.params = name, run['params']
    traj.save(path)
    return path


def extract_run(task):
    """save_graph for Pool.map, on a (run, args) pair. Returns (path, None), or (None, why) for a run that cannot
    be saved, so that the other runs go on."""
    run, args = task
    try:
        return save_graph(run, args), None
    except (OSError, Invalid) as e:                                  # a VTK file that cannot be read, a failed --check
        return None, str(e)
    except Exception as e:
        traceback.print_exc()
        return None, f'{run["name"]}: {type(e).__name__}: {e}'


def split_paths(paths, vtks):
    """(sources, VTK files, output directory) from the names on the command line and those of --dataset."""
    paths, vtks = list(paths), list(vtks)
    if not paths and vtks and not vtks[-1].endswith('.vtk'):
        paths = [vtks.pop()]                                         # --dataset a.vtk b.vtk out
    if not paths:
        raise ValueError('the output directory is required')
    *sources, out = paths
    if out.endswith(('.pkl', '.npz', '.json', '.vtk')) or os.path.isfile(out):
        raise ValueError(f'{out}: the output is a directory of run graphs; python -m extract.dataset builds dataset_NAME.pkl from it')
    if any(s.endswith('.vtk') for s in sources):
        raise ValueError('VTK files go in --dataset, with --directory for their parameters')
    return sources, vtks, out


def table_sources(table, rows, vtks):
    """The sources a directory table gives: the VTK files of --dataset, each with its row, or without them the run
    directories named in the table."""
    for vtk in vtks:
        if not (vtk.endswith('.vtk') and os.path.isfile(vtk)):
            raise ValueError(f'{vtk}: not a VTK file')
        if table_row(vtk, rows) is None:
            raise ValueError(f'{vtk}: no row for it in {table}')
    if vtks:
        return vtks
    listed = directory_runs(table, rows)
    if not listed:
        raise ValueError(f'{table}: none of its {len(rows)} runs has a run directory next to the table; VTK files go in --dataset')
    if len(listed) < len(rows):
        print(f'{table}: {len(rows) - len(listed)} of {len(rows)} rows have no run directory, skipped')
    return listed


def find_runs(args):
    """(runs to extract (exaca_run), output directory) from the command line. ValueError or OSError on what cannot
    be used."""
    sources, vtks, out = split_paths(args.paths, args.dataset)
    if vtks and not args.directory:
        raise ValueError('--dataset needs --directory, the table of their parameters')
    rows = read_directory(args.directory) if args.directory else None
    if rows is not None:
        sources += table_sources(args.directory, rows, vtks)
    if not sources:
        raise ValueError('no source given')
    runs = [exaca_run(src, rows) for src in sources]
    twice = sorted(n for n, c in Counter(run['name'] for run in runs).items() if c > 1)
    if twice:
        raise ValueError(f'runs of the same name ({", ".join(twice[:5])}) need different output directories')
    return runs, out


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m extract.graph', description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('paths', nargs='*', metavar='source ... out',
                        help='sources (ExaCA run directory or input json), then the output directory of the run graphs')
    parser.add_argument('--dataset', nargs='+', default=[], metavar='VTK', help='ExaCA VTK files, with the parameters of '
                        'their rows in the --directory table (Data1.vtk: row Data1 or 1); the output directory may come last')
    parser.add_argument('--directory', metavar='TABLE', help='directory table (make_runs.py): with --dataset, the parameters '
                        'of those files; otherwise the run directories named in it, next to it, are added as sources')
    parser.add_argument('--orientations', required=True, help='ExaCA orientation csv, share/ExaCA/GrainOrientationVectors.csv')
    parser.add_argument('--theta-x', choices=('tilted', 'lateral'), default='tilted', help='ExaCA theta_x definition (exaca_theta)')
    parser.add_argument('--smooth', type=int, default=5, help='smooth_tracks window in layers, odd; 0 keeps the raw positions')
    parser.add_argument('--check', action='store_true', help='verify the graph of every run before it is saved (checks)')
    parser.add_argument('--jobs', type=int, default=1, help='runs extracted in parallel')
    parser.add_argument('-v', '--verbose', action='store_true')
    args = parser.parse_args(argv)
    if args.smooth < 0 or (args.smooth > 0 and args.smooth % 2 == 0):
        parser.error(f'--smooth {args.smooth}: 0 or an odd number of layers')
    try:
        runs, args.out = find_runs(args)
    except (OSError, ValueError) as e:
        parser.error(str(e))
    os.makedirs(args.out, exist_ok=True)
    tasks = [(run, args) for run in runs]
    if args.jobs > 1:
        from extract.graph import extract_run as worker             # importable name: spawn workers cannot see -m's __main__
        with multiprocessing.get_context('spawn').Pool(args.jobs) as pool:   # fork from a threaded process can deadlock
            results = pool.map(worker, tasks, chunksize=1)
    else:
        results = [extract_run(task) for task in tasks]
    failed = [why for _, why in results if why]
    print(f'{len(results) - len(failed)} run graphs -> {args.out}')
    if failed:
        parser.exit(1, f'{parser.prog}: {len(failed)} runs not saved\n  ' + '\n  '.join(failed) + '\n')


if __name__ == '__main__':
    main()

"""ExaCA runs for GrainGNN data: one directory per run with its input json, the directory table and the task list.

python exaca/make_runs.py base.json out/ --runs 168 --G 0.5 10 --V 0.2 2 --epsilon 0.001 0.004 --seed 1001
python exaca/make_runs.py base.json out/ --grid --G 0.5 1 2 5 10 --V 0.2 0.6 2 --epsilon 0.002 --repeats 3

G (K/um), V (m/s), epsilon (cells per degree):
  random (default)  one value = fixed, two values = range drawn log-uniform per run; --runs runs
  --grid            the values are lists; every combination --repeats times
Each run gets the next RandomSeed from --seed. Everything else comes from base.json; the time step is set to
CellSize / (steps-per-cell * V) unless --steps-per-cell 0.

out/<name>/input.json   writes <name>.vtk in its own directory (name = --prefix + number: Data1, Data2, ...)
out/directory.csv       sim_num, epsilon, V, G (K/m), surface site fraction or density, material, random_seed
                        (the run list of python -m extract.graph --directory)
out/tasks.txt           the run directories, longest first, for a parallel job
out/make_runs.json      the arguments, to regenerate the campaign
"""
import argparse, copy, itertools, json, os, sys
import numpy as np

UNITS = {'G': 'K/um', 'V': 'm/s', 'epsilon': 'cells per degree'}        # the parameters of a run, in this order
UNDERCOOLING = 85.0     # front undercooling in K at V = 1 m/s, taken to grow as sqrt(V); only orders tasks.txt
SITE_COLUMNS = {'SurfaceSiteFraction': 'surface_site_frac',            # Substrate key -> directory column, as read by
                'SurfaceSiteDensity': 'surface_site_density'}          # extract/exaca_reader.py


def sig(x):
    """6 significant digits, so the table and the json hold the same number."""
    return float(f'{x:.6g}')


def draw(rng, values, runs):
    """`runs` values of one parameter: the fixed value, or log-uniform between the two."""
    if len(values) == 1:
        return np.full(runs, values[0])
    return np.exp(rng.uniform(np.log(min(values)), np.log(max(values)), runs))


def conditions(args):
    """[(G, V, epsilon), ...] for every run."""
    values = [getattr(args, name) for name in UNITS]
    if args.grid:
        return [c for c in itertools.product(*values) for _ in range(args.repeats)]
    for name, v in zip(UNITS, values):
        if len(v) not in (1, 2) or min(v) <= 0:
            raise ValueError(f'--{name}: one value or a range of two positive values without --grid')
    rng = np.random.default_rng(args.sample_seed)
    return list(zip(*[draw(rng, v, args.runs) for v in values]))


def est_steps(cfg, G, V):
    """Estimated time steps of a run, for the order of tasks.txt: domain height plus undercooled zone, crossed at V
    (G K/um, V m/s = um/us, CellSize um, TimeStep us)."""
    domain = cfg['Domain']
    return (domain['Nz'] * domain['CellSize'] + UNDERCOOLING * V ** 0.5 / G) / (V * domain['TimeStep'])


def run_input(base, name, G, V, eps, seed, steps_per_cell):
    """The input json of one run: base with G (K/um), V, epsilon, the seed and the output name set."""
    cfg = copy.deepcopy(base)
    G_m = sig(G * 1e6)                                                  # ExaCA: K/m and the cooling rate G*V in K/s
    cfg['TemperatureData'].update(G=G_m, R=G_m * V)                    # R unrounded: R / G is V
    cfg['Substrate']['Epsilon'] = eps
    cfg['RandomSeed'] = seed
    cfg.setdefault('Printing', {}).update(PathToOutput='./', OutputFile=name)
    if steps_per_cell:
        cfg['Domain']['TimeStep'] = cfg['Domain']['CellSize'] / (steps_per_cell * V)
    return cfg


def table_row(name, cfg, V, site):
    """The row of a run in directory.csv, {column: value} in column order. site: the surface-site key of the json, if any."""
    row = dict(sim_num=name, epsilon=cfg['Substrate']['Epsilon'], V=V, G=cfg['TemperatureData']['G'])
    if site:
        row[SITE_COLUMNS[site]] = cfg['Substrate'][site]
    row.update(material=os.path.basename(cfg.get('MaterialFileName', '')), random_seed=cfg['RandomSeed'])
    return row


def write_lines(path, lines):
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')


def make_runs(args):
    """Write the campaign of the command line into args.out. Returns the run names."""
    with open(args.base) as f:
        base = json.load(f)
    if 'TemperatureData' not in base or 'Substrate' not in base:
        raise ValueError(f'{args.base}: a directional input json with TemperatureData and Substrate')
    if os.path.isdir(args.out) and os.listdir(args.out):
        raise FileExistsError(f'{args.out}: not empty')
    runs = conditions(args)
    if not runs:
        raise ValueError('no runs')
    site = next((key for key in SITE_COLUMNS if key in base['Substrate']), None)
    rows, steps = [], []
    for i, (G, V, eps) in enumerate(runs):
        G, V, eps = sig(G), sig(V), sig(eps)
        name = f'{args.prefix}{i + 1}'
        cfg = run_input(base, name, G, V, eps, args.seed + i, args.steps_per_cell)
        os.makedirs(os.path.join(args.out, name))
        with open(os.path.join(args.out, name, 'input.json'), 'w') as f:
            json.dump(cfg, f, indent=1)
        rows.append(table_row(name, cfg, V, site))
        steps.append(est_steps(cfg, G, V))
    names = [row['sim_num'] for row in rows]
    longest_first = [name for _, name in sorted(zip(steps, names), key=lambda pair: -pair[0])]
    table = [list(rows[0])] + [list(row.values()) for row in rows]
    write_lines(os.path.join(args.out, 'directory.csv'), [','.join(str(cell) for cell in line) for line in table])
    write_lines(os.path.join(args.out, 'tasks.txt'), longest_first)
    with open(os.path.join(args.out, 'make_runs.json'), 'w') as f:
        json.dump(vars(args), f, indent=1)
    return names


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('base', help='ExaCA input json with the fixed settings (domain, material, substrate, output)')
    parser.add_argument('out', help='output directory (new or empty)')
    for name, unit in UNITS.items():
        parser.add_argument(f'--{name}', type=float, nargs='+', required=True, metavar='VALUE', help=unit)
    parser.add_argument('--grid', action='store_true', help='every combination of the values, --repeats times')
    parser.add_argument('--repeats', type=int, default=1, help='runs per combination with --grid (default 1)')
    parser.add_argument('--runs', type=int, help='number of runs without --grid')
    parser.add_argument('--seed', type=int, default=1, help='RandomSeed of the first run; the next runs count up (default 1)')
    parser.add_argument('--sample-seed', type=int, default=0, help='seed of the parameter draws (default 0)')
    parser.add_argument('--steps-per-cell', type=float, default=144, help='time steps for the front to cross one cell: '
                        'TimeStep = CellSize / (this * V) (default 144; 0 keeps the base TimeStep)')
    parser.add_argument('--prefix', default='Data', help='run names: prefix + number (default Data)')
    args = parser.parse_args(argv)
    if not args.grid and not args.runs:
        parser.error('--runs is required without --grid')
    try:
        names = make_runs(args)
    except (ValueError, FileExistsError) as e:
        parser.error(str(e))
    print(f'{len(names)} runs ({names[0]} .. {names[-1]}) -> {args.out}: directory.csv, tasks.txt')


if __name__ == '__main__':
    sys.exit(main())

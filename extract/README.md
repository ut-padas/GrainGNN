# extract: GrainGNN training data from ExaCA

The `GrainID` field of an ExaCA run -> the sample pickle `train.py` reads. One command. Self-contained; the
training code is not needed.

## Install

```sh
pip install .              # from the repository root
```
Python >= 3.9, numpy, scipy, vtk. Without installing: run from the repository root.

## Use

`--orientations` is the orientation table of the ExaCA install, `share/ExaCA/GrainOrientationVectors.csv`.

Run directories, each holding its `input.json` and the VTK it wrote (or the input jsons):
```sh
python -m extract runs/run1 runs/run2 dataset_exaca.pkl --orientations GrainOrientationVectors.csv
```
G = `TemperatureData.G` / 1e6, R = `TemperatureData.R` / `TemperatureData.G`, seed = `RandomSeed`, epsilon =
`Substrate.Epsilon`; the VTK = `Printing.PathToOutput/OutputFile.vtk`.

Or the runs of a directory table (`exaca/make_runs.py` writes `directory.csv`); the first column names the run
directories next to the table. Filter its rows to select runs:
```sh
awk -F, 'NR == 1 || $4 < 2e6' out/directory.csv > out/lowG.csv          # G < 2 K/um
python -m extract dataset_exaca.pkl --directory out/lowG.csv --orientations GrainOrientationVectors.csv
```
A run without a directory is the VTK file `<name>.vtk` (`Data<name>.vtk` for a numbered run) next to the table, with
the parameters of its row: `G` (K/m), `V` (m/s), and `epsilon`, `random_seed` if given. Rows with neither are skipped.

Or VTK files without run directories, with the parameters of their rows in a table (`Data1.vtk`: row `Data1` or `1`):
```sh
python -m extract --dataset out/Data1.vtk out/Data2.vtk dataset_exaca.pkl --directory out/input_directory.csv \
  --orientations GrainOrientationVectors.csv
```

Then:
```sh
python train.py --dataset exaca
```
`train.py --dataset NAME` reads `dataset_NAME.pkl` from the working directory. `graingnn-extract` is the same
command after `pip install`.

All run parameters (names and units in the `extract.exaca_reader` docstring) are kept in each sample as `physical_params['run']`.
`--features` puts some of them on the junctions; build the rollout start graphs (`exaca_rollout_data.py`) with the same
`--features`. Samples with different features cannot be merged.

The stacks are shuffled with a fixed seed into one list; `train.py` takes the tail as the validation split. On a
cluster: `exaca/run_tasks.sh`, then merge the per-run pickles with one call.

| option | default | |
|---|---|---|
| `--dataset VTK ...` | | ExaCA VTK files, with the parameters of their rows in the `--directory` table |
| `--directory TABLE` | | with `--dataset`: their parameters; otherwise the runs named in the table, as sources |
| `--orientations CSV` | | required for ExaCA sources |
| `--features NAMES` | G,V | run parameters on the junctions, between z and span: `G` (1 - G/10), `V` (V/2), `epsilon` (/0.004) |
| `--span N` | per stack | layers between a state and its labels; default: the largest span with fewer than 9 switches and 4.5 eliminations per window |
| `--smooth N` | 5 | window in layers of the line fit along z applied to junction tracks; `0` keeps the raw positions |
| `--z-range UM` | 48 | height that z and span are scaled by |
| `--jobs N` | 1 | stacks extracted in parallel |
| `--shuffle-seed N` | 35 | stack order in the dataset; `-1` keeps the given order |
| `--save-traj DIR` | | also the raw and painted junction trajectories per stack, npz |
| `--theta-x` | tilted | azimuth of the tilted `<100>` axis, or `lateral` for the in-plane axis |

## What ExaCA must provide

- Directional solidification, periodic in x and y.
- The final `GrainID` field written once: `Printing.Interlayer.Fields: ["GrainID"]`, ASCII or binary VTK.
  Time snapshots (`Printing.Intralayer`) are not used.
- The `input.json` of the run, and the orientation table the run used.
- [`examples/input.json`](examples/input.json): the campaign setup. 0.25 um cells, 40 x 40 x 50 um, no nucleation,
  `Substrate.Epsilon` 0.002 (cells per degree; keep `Epsilon x CellSize` fixed when changing the cell size).

ExaCA version notes (`external/ExaCA`, pipit d4a7c61, includes the campaign fixes: `acos(|z|)` in the capture rule,
periodic substrate seeds). `UndercoolingStart` is written as zero everywhere (`fmin` where `fmax` is meant); it is
not used here. Above 82.6 M cells an int32 overflow aborts the run; use two or more MPI ranks.

## Output

A list of samples. A sample is one layer k with the labels of layer k + span, a plain namespace in the attribute
layout of `graph_datastruct.GrainHeterograph`:

| attribute | content |
|---|---|
| `feature_dicts` | `grain` (G, 10): x, y, z, area, cosx, sinx, cosz, sinz, span, darea history; `joint` (J, 6 + features): x, y, z, features (G, V), span, dx, dy history |
| `target_dicts` | `grain` darea x20; `joint` dx, dy x5; `grain_event` eliminated; `edge_event` neighbour switch (1), kept (0), gone (-100); `edge` signed length change x2.5 |
| `mask` | `grain` has cells; `joint` same junction with the same grains at k and k + span; `edge` still joined |
| `edge_index_dicts`, `edge_weight_dicts` | grain -> joint and joint -> grain (distance to centroid), joint -> joint (edge length) |
| `features`, `targets`, `targets_scaling`, `edge_type`, `events` | names and scalings; the model sizes itself from them |
| `physical_params` | G, R (= V), seed, height (layer index), run (all run parameters) |
| `vertex2joint`, `edges`, `gids`, `span` | junction triples, edge list, original grain ids, span in layers |

Units as in the paper: positions in the unit square, area as a fraction of the slice, z and span as fractions of
`--z-range`, G as 1 - G/10, R as R/2, displacements the shortest periodic difference.

## How it works

| stage | modules | |
|---|---|---|
| 1 slice | `slice_cleanup`, `boundary_tracing`, `slice_graph` | one layer -> junctions, boundaries, grains; islands repainted, degree-4 corners split, positions by line fit, Euler check |
| 2 track | `junction_matching`, `stack_tracking`, `trajectory` | junctions matched layer to layer by grain triple; events: eliminate, two-sided, enclosed, switch; tracks smoothed along z |
| 3 view | `graingnn_view` | what GrainGNN can represent: a grain is dead from its first layer with at most two junctions, its cells go to the neighbours |
| 3 samples | `samples`, `dataset` | states, labels, masks; span calibration; pickles |
| readers | `exaca_reader`, `grain_field`, `periodic_grid` | run directory, json, VTK, directory table; grids periodic in x, y, both or neither |

## Checks

- Every layer of the campaign stacks is a valid trivalent network (200/200 at 0.25 um). About 0.05% of cells are
  changed by the cleanup.
- 48 ms per 160 x 160 layer, about 10 s per 200-layer stack.

```sh
pip install ".[test]"
pytest tests/test_slice_cleanup.py tests/test_slice_graph.py tests/test_stack_tracking.py tests/test_samples.py tests/test_cli.py
```

Rollout evaluation against ExaCA, which needs the training code: `exaca_rollout_data.py` at the repository root.

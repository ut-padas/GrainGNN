# extract: GrainGNN training data from ExaCA

| | |
|---|---|
| `python -m extract.graph` | ExaCA runs -> run graphs, once per run |
| `python -m extract.dataset` | run graphs -> the dataset `train.py` reads, once per choice of features |

## Install

```sh
pip install .              # from the repository root
```
Python >= 3.9, numpy, scipy. Without installing: run from the repository root. Installed, the commands are
`graingnn-graph` and `graingnn-dataset`.

## Run graphs

One `<name>.npz` per run in the output directory.

VTK files with a table of their parameters:
```sh
python -m extract.graph --dataset out/Data1.vtk out/Data2.vtk graphs/ --directory out/input_directory.csv \
  --orientations GrainOrientationVectors.csv
```

Runs of `exaca/make_runs.py` (`exaca/run_tasks.sh` does this on a cluster):
```sh
python -m extract.graph graphs/ --directory out/directory.csv --orientations GrainOrientationVectors.csv
```

| option | default | |
|---|---|---|
| `--dataset VTK ...` | | VTK files; the row of `Data1.vtk` in the `--directory` table is `Data1` or `1`, `G` in K/m |
| `--directory TABLE` | | with `--dataset`: the parameters of those files; alone: the run directories named in it, next to it |
| `--orientations CSV` | | required: `share/ExaCA/GrainOrientationVectors.csv` of the ExaCA install |
| `--smooth N` | 5 | layers of the line fit along z on the junction tracks, odd; `0`: none |
| `--theta-x` | tilted | azimuth of the tilted `<100>` axis, or `lateral` for the in-plane axis |
| `--check` | | verify the graph of every run before it is saved |
| `--jobs N` | 1 | runs in parallel |

Run directories or input jsons can also be named in place of `--directory`. A run that cannot be read or fails
`--check` is not saved, and the command exits non-zero.

## Dataset

```sh
python -m extract.dataset graphs/ dataset_exaca.pkl --features G,V,epsilon
python train.py --dataset exaca
```
Run graphs are given as `.npz` files, directories of them, or `@FILE` listing paths. `dataset_NAME.json`, written
with the dataset, holds its features and scaling.

| option | default | |
|---|---|---|
| `--features NAMES` | G,V | run parameters on the junctions; a text parameter (`material`) gives one 0/1 feature per value |
| `--scaling fit\|paper` | fit | `fit`: each feature spans 0..1 over the runs; `paper`: `G` as 1 - G/10, `V` as V/2, `epsilon` as epsilon/0.004 |
| `--log NAMES` | | features fitted in log10 |
| `--spec FILE` | | the `dataset_NAME.json` of an earlier dataset, in place of the three options above |
| `--params TABLE` | | table with further parameters of the runs, by run name |
| `--span N` | per run | layers between a state and its labels |
| `--stride N` | span / 2 | layers between the samples of a run |
| `--z-range UM` | 48 | height that z and span are scaled by |
| `--check` | | verify the samples of every run against its run graph |
| `--jobs N` | 1 | runs in parallel |
| `--shuffle-seed N` | 35 | run order in the dataset; `-1` keeps the given order |

## Checks

| | |
|---|---|
| fidelity | the graph drawn back onto the cells: the cells and grains that lose their id, in the run graph (`Trajectory.fidelity`) and the extraction log |
| `--check` | slice graphs, run graph and samples verified against the cells and each other (`extract.checks`) |
| `Trajectory.valid` | False for a layer that is not a GrainGNN graph; such layers give no samples |

```sh
pip install ".[test]"
pytest tests/test_slice_cleanup.py tests/test_slice_graph.py tests/test_stack_tracking.py \
       tests/test_graingnn_view.py tests/test_features.py tests/test_samples.py tests/test_fidelity.py \
       tests/test_checks.py tests/test_exaca_reader.py tests/test_cli.py tests/test_exaca_runs.py
```

Rollout test data, which needs the training code: `exaca_rollout_data.py` at the repository root (`--spec dataset_NAME.json`).

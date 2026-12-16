# ExaCA

`external/ExaCA` pins the ExaCA version used for GrainGNN data (MattRolchigo/ExaCA, branch `pipit`).

```
git submodule update --init external/ExaCA
```

Build it as in ExaCA's README (CMake with your Kokkos and MPI). Vista, Kokkos OpenMP:

```
module load kokkos/4.5.01-omp
cmake -S external/ExaCA -B external/ExaCA-build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=mpicxx \
      -DKokkos_DIR=$TACC_KOKKOS_DIR/lib64/cmake/Kokkos -DCMAKE_INSTALL_PREFIX=$PWD/external/ExaCA-install
cmake --build external/ExaCA-build && cmake --install external/ExaCA-build
```

Horizon: the same with `module load gcc/16.2.0 kokkos/5.3.0-omp` (no Kokkos 4.5 module there).

Run `external/ExaCA-install/bin/ExaCA input.json` with the same Kokkos module loaded.

ExaCA records its commit in the output json only when built from a clone (`git clone external/ExaCA src`, then
`cmake -S src ...`); a submodule build reports "Not a git repository".

Keep `OMP_NUM_THREADS` fixed within a campaign: the grain field changes slightly with the thread count. Runs are not
bitwise reproducible at a fixed count either.

## Runs

```
python exaca/make_runs.py exaca/input.json out/ --runs 168 --G 0.5 10 --V 0.2 2 --epsilon 0.001 0.004 --seed 1001
```

`exaca/input.json` is the base input; each run sets G, V, epsilon, the seed and the output name in it.
One value fixes a parameter, two give a log-uniform range; `--grid` takes lists and makes every combination
(`--repeats` per combination). Writes `out/<name>/input.json` (output `<name>.vtk`), `out/directory.csv`,
`out/tasks.txt` (longest run first) and `out/make_runs.json`; `python exaca/make_runs.py -h` for the options.

One job simulates each run and extracts its run graph, `out/<name>/<name>.npz`; existing VTKs and run graphs are skipped.
Vista CPU node (Horizon: the modules above, `-p gpu-dev`, account in capitals):

```
#!/bin/bash
#SBATCH -p gg -N 1 -n 1 -t 01:00:00 -A <account>
module load kokkos/4.5.01-omp
source $WORK/anaconda3/bin/activate GNN
REPO=<graphGNN>
export OMPI_MCA_smsc=^knem EXACA=$REPO/external/ExaCA-install/bin/ExaCA
export EXTRACT_ARGS="--orientations $REPO/external/ExaCA-install/share/ExaCA/GrainOrientationVectors.csv"
$REPO/exaca/run_tasks.sh out
```

Several nodes: a job array (`#SBATCH --array=0-3`). Then the dataset, with the features chosen here:

```
python -m extract.dataset $(sed 's|.*|out/&/&.npz|' out/tasks.txt) dataset_exaca.pkl --features G,V,epsilon
```

Other features or scalings: build the dataset again from the same run graphs (`extract/README.md`).

`out/directory.csv` records the campaign. Selected runs: list their run graphs in a file.

```
awk -F, 'NR > 1 && $4 < 2e6 {print "out/" $1 "/" $1 ".npz"}' out/directory.csv > lowG.txt          # G < 2 K/um
python -m extract.dataset @lowG.txt dataset_lowG.pkl --features G,V,epsilon
```

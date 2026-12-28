#!/bin/bash
# training/sweep.sh CONFIG "KEY=VALUE ..." ...    one training per GPU of this node, each with its own overrides
# Training i uses GPU i and an equal share of the cores; output $OUT/i, log $OUT/i.log.
# Environment: OUT (default trainings/sweep), PYTHON (default python)
set -u
OUT=${OUT:-trainings/sweep}
(( $# >= 2 )) || { echo 'usage: training/sweep.sh CONFIG "KEY=VALUE ..." ...' >&2; exit 1; }
config=$1; shift
gpus=$(nvidia-smi -L 2>/dev/null | wc -l)
(( $# <= gpus )) || { echo "$# trainings for $gpus GPUs" >&2; exit 1; }
cores=$(( $(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc) / gpus ))
mkdir -p "$OUT"
pids=()
trap 'kill -TERM "${pids[@]}"; wait' TERM USR1        # the trainings save a checkpoint and stop
i=0
for overrides in "$@"; do
    sets=(--set "out=$OUT/$i")
    for assignment in $overrides; do sets+=(--set "$assignment"); done
    echo "training $i: $overrides"
    CUDA_VISIBLE_DEVICES=$i taskset -c $(( i * cores ))-$(( (i + 1) * cores - 1 )) \
        "${PYTHON:-python}" -m training train "$config" "${sets[@]}" > "$OUT/$i.log" 2>&1 &
    pids+=($!)
    i=$(( i + 1 ))
done
failed=0
for i in "${!pids[@]}"; do wait "${pids[$i]}" || { echo "training $i failed: $OUT/$i.log" >&2; failed=1; }; done
exit $failed

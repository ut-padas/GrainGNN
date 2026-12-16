#!/bin/bash
# exaca/run_tasks.sh CAMPAIGN [SLOTS] [THREADS]
# Simulations of a make_runs.py campaign in SLOTS x THREADS pinned cores (default: 8 threads, all cores), in the
# order of tasks.txt, then the run graph of each run, <run>/<run>.npz, on all cores. Existing VTKs and run graphs are
# skipped. Array task i of n takes every n-th run (consecutive array ids).
# env: EXACA (required), EXTRACT_ARGS (extract options; unset: no extraction), EXTRACT (default: python -m extract.graph)
set -u
CAMPAIGN=$(realpath "$1")
THREADS=${3:-8}
NCPU=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)          # TACC sets OMP_NUM_THREADS=1
SLOTS=${2:-$(( NCPU / THREADS ))}
export CAMPAIGN EXTRACT=${EXTRACT:-python -m extract.graph} EXTRACT_ARGS=${EXTRACT_ARGS:-}     # for extract under xargs
[ -x "${EXACA:-}" ] || { echo "EXACA: not an executable"; exit 1; }
(( SLOTS >= 1 && SLOTS * THREADS <= NCPU )) || { echo "$SLOTS slots x $THREADS threads > $NCPU cores"; exit 1; }
WORK=$(mktemp -d)
QUEUE=$WORK/queue
TASK=$(( ${SLURM_ARRAY_TASK_ID:-0} - ${SLURM_ARRAY_TASK_MIN:-0} ))
NTASKS=${SLURM_ARRAY_TASK_COUNT:-1}
# lines TASK, TASK + NTASKS, ... of tasks.txt. runs: kept for the extraction; queue: the runs no slot has taken yet
awk -v i=$TASK -v n=$NTASKS 'NF && (NR - 1) % n == i' "$CAMPAIGN/tasks.txt" | tee $WORK/runs > $QUEUE
echo "$(wc -l < $QUEUE) runs, $SLOTS slots x $THREADS threads ($(hostname))"

# The next run of the queue, removed from it; fails when the queue is empty.
# fd 9 holds a lock for the length of the call: the slots pop at the same time.
pop() {
    local run
    flock 9
    run=$(head -n 1 $QUEUE)
    [ -n "$run" ] && sed -i 1d $QUEUE && echo "$run"
} 9> $QUEUE.lock

simulate() {  # slot
    local first=$(( $1 * THREADS ))
    local cores=$first-$(( first + THREADS - 1 ))                  # the slot's own cores
    local run start
    while run=$(pop); do
        [ -s $CAMPAIGN/$run/$run.vtk ] && continue
        start=$SECONDS
        if (cd $CAMPAIGN/$run && OMP_NUM_THREADS=$THREADS OMP_PLACES=cores OMP_PROC_BIND=close \
                taskset -c $cores $EXACA input.json > exaca.log 2>&1); then
            echo "$run simulated $((SECONDS - start)) s"
        else
            echo "$run FAILED exaca"
        fi
    done
}

extract() {   # run
    local dir=$CAMPAIGN/$1
    [ -s $dir/$1.vtk ] || return 0                                  # not simulated
    [ -s $dir/$1.npz ] && return 0                                  # run graph already there
    # source and output directory: the run directory
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $EXTRACT $dir $dir $EXTRACT_ARGS > $dir/extract.log 2>&1 || echo "$1 FAILED extract"
}
export -f extract

start=$SECONDS
for slot in $(seq 0 $(( SLOTS - 1 ))); do simulate $slot & done
wait
echo "simulations done in $((SECONDS - start)) s"
if [ -n "$EXTRACT_ARGS" ]; then
    start=$SECONDS
    xargs -P $NCPU -I{} bash -c 'extract {}' < $WORK/runs
    echo "extraction done in $((SECONDS - start)) s"
fi
echo "vtk $(ls $CAMPAIGN/*/*.vtk 2>/dev/null | wc -l), graphs $(ls $CAMPAIGN/*/*.npz 2>/dev/null | wc -l)"
rm -rf $WORK

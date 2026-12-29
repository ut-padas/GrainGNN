#!/usr/bin/env python3
"""Single-node weak-scaling benchmark for GrainGNN's DDP training path (dist_train.py).

Each rank trains on a fixed number of samples, so total work grows with the number of GPUs.
By default the samples are a small synthetic stack built in memory; with --dataset they are
drawn from a GrainGNN training pickle such as the published dataset_train.pkl. Per-epoch training
and validation times come from dist_train's `epoch_timings` hook. Results are written as JSON:

    {"measurements": {"<world_size>": [{"train": s, "validation": s}, ...]},
     "summary": {"<world_size>": {"train_median": s, "validation_median": s,
                                   "train_repeats": [s, ...], "weak_efficiency": train_median(1 GPU) / train_median}},
     ...metadata}

Weak efficiency is relative to the smallest world size. --world-sizes and --samples-per-rank
(the fixed per-GPU workload) are the inputs; the other options default to a short, warmed-up,
repeated measurement.

Example:  python benchmarks/weak_scaling.py --world-sizes 1 2 4 8 --repeats 3 --output result.json
          python benchmarks/weak_scaling.py --dataset ~/.cache/graingnn/dataset_train.pkl --output result.json
"""

import argparse
import json
import random
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_SAMPLES_PER_RANK = 8
VALIDATION_SAMPLES = 2
sys.path.insert(0, str(REPO))


def voronoi_image(points, size):
    import numpy as np

    y_grid, x_grid = np.mgrid[0:size, 0:size]
    best_distance = np.full((size, size), np.inf)
    labels = np.zeros((size, size), dtype=np.int32)
    for grain_id, (point_x, point_y) in enumerate(points, start=1):
        delta_x = (x_grid - point_x + size / 2) % size - size / 2
        delta_y = (y_grid - point_y + size / 2) % size - size / 2
        distance = delta_x * delta_x + delta_y * delta_y
        closer = distance < best_distance
        best_distance[closer] = distance[closer]
        labels[closer] = grain_id
    return labels


def moving_seeds_stack(size=120, grain_count=24, layers=16, speed=0.5):
    import numpy as np

    points = np.random.default_rng(11).random((grain_count, 2)) * size
    velocity = np.random.default_rng(1).normal(size=points.shape) * speed
    return np.stack([voronoi_image((points + k * velocity) % size, size) for k in range(layers)])


def make_samples():
    from extract.graph3d import build_graph3d
    from extract.samples import build_samples
    from extract.voxel_grid import VoxelGrid

    graph3d = build_graph3d(VoxelGrid(ids=moving_seeds_stack(), voxel_size=1.0, dz=1.0))
    return build_samples(graph3d, G=2.0, R=1.0, span=3)


def dataset_samples(path, count, seed):
    """`count` distinct samples from a GrainGNN training pickle, in a fixed seeded random order.

    The order is kept (not sorted) so that every prefix is a random subset: the dataset is stored in blocks, and
    sorting would give small GPU counts the earliest blocks and always reserve the last ones for validation.
    """
    import pickle

    with open(path, "rb") as source:
        samples = pickle.load(source)
    if len(samples) < count:
        raise ValueError("{} has {} samples; the run needs {}".format(path, len(samples), count))
    return [samples[index] for index in random.Random(seed).sample(range(len(samples)), count)]


def training_samples(world_size, config, pool=None):
    """Training and validation samples for one run, and whether they carry edge-length targets.

    `pool` holds dataset samples drawn once for the largest world size; the last ones are kept for validation.
    """
    needed = config["samples_per_rank"] * world_size
    if pool is not None:
        return pool[:needed], pool[-VALIDATION_SAMPLES:], False
    samples = make_samples()
    if not samples:
        raise RuntimeError("synthetic stack produced no training samples")
    return [samples[i % len(samples)] for i in range(needed)], samples[-VALIDATION_SAMPLES:], True


def steady_state_means(timings, warmup_epochs):
    """Mean (train, validation) seconds per epoch, dropping the first warmup_epochs epochs."""
    steady = timings[warmup_epochs:]
    if not steady:
        raise ValueError("no epochs left after dropping {} warmup epochs".format(warmup_epochs))
    return (sum(t["train_seconds"] for t in steady) / len(steady),
            sum(t["valid_seconds"] for t in steady) / len(steady))


def summarize(measurements):
    """Median timings and weak-scaling efficiency (smallest world size = 1.0) per world size."""
    import math
    import statistics

    sizes = sorted(measurements, key=int)
    summary = {}
    for size in sizes:
        runs = measurements[size]
        if not runs:
            raise ValueError("{} GPUs: no runs".format(size))
        for run in runs:
            if not all(math.isfinite(run[key]) and run[key] > 0 for key in ("train", "validation")):
                raise ValueError("{} GPUs: invalid timing".format(size))
        summary[size] = {"train_median": statistics.median(run["train"] for run in runs),
                         "validation_median": statistics.median(run["validation"] for run in runs),
                         "train_repeats": [run["train"] for run in runs]}
    baseline = summary[sizes[0]]["train_median"]
    for size in sizes:
        summary[size]["weak_efficiency"] = baseline / summary[size]["train_median"]
    return summary


def run_rank(rank, world_size, result_path, config, pool=None):
    import argparse as _argparse
    import numpy as np
    import torch
    import torch.distributed as dist

    import dist_train
    from data_loader import DynamicHeteroGraphTemporalSignal
    from models import GrainNN_regressor
    from parameters import regressor

    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)

    train_list, test_list, edge_len = training_samples(world_size, config, pool)

    hp = regressor(0)
    hp.features, hp.targets, hp.device = train_list[0].features, train_list[0].targets, "cuda:{}".format(rank)
    hp.epoch = config["epochs"]
    sample_batch = DynamicHeteroGraphTemporalSignal(train_list)[0]
    hp.metadata = sample_batch.metadata()
    model = GrainNN_regressor(hp, False, edge_len).to(device)
    # One forward pass materialises lazily initialised layers before DDP wraps the model.
    batch = sample_batch.to(device)
    model(batch.x_dict, batch.edge_index_dict, batch.edge_attr_dict)

    args = _argparse.Namespace(model_type="regressor", model_id=0, edge_len=edge_len,
                               history=False, transfer=False, regressor_id=0)
    epoch_timings = []
    try:
        dist_train.dist_train(rank, world_size, model, train_list, test_list, hp, args, [], [],
                              epoch_timings=epoch_timings)
        if rank == 0:
            if len(epoch_timings) != config["epochs"]:
                raise RuntimeError("expected {} epoch timings, got {}".format(config["epochs"], len(epoch_timings)))
            with open(result_path, "w", encoding="utf-8") as output:
                json.dump(epoch_timings, output)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def seconds_per_epoch(world_size, result_dir, config, pool=None):
    import torch.multiprocessing as mp

    result_path = Path(result_dir) / "world_size_{}.json".format(world_size)
    mp.spawn(run_rank, args=(world_size, str(result_path), config, pool), nprocs=world_size, join=True)
    with open(result_path, "r", encoding="utf-8") as result:
        return steady_state_means(json.load(result), config["warmup_epochs"])


def git_output(*command):
    return subprocess.run(["git", "-C", str(REPO), *command], capture_output=True, text=True).stdout.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True, help="JSON file to write")
    parser.add_argument("--world-sizes", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=11)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--samples-per-rank", type=int, default=DEFAULT_SAMPLES_PER_RANK)
    parser.add_argument("--seed", type=int, default=35)
    parser.add_argument("--dataset", type=Path,
                        help="GrainGNN training pickle (e.g. dataset_train.pkl) to draw distinct samples from; "
                             "without it the benchmark uses its synthetic stack")
    options = parser.parse_args()
    if options.warmup_epochs >= options.epochs:
        parser.error("--warmup-epochs must be smaller than --epochs")
    if options.dataset is not None and not options.dataset.is_file():
        parser.error("--dataset {} does not exist".format(options.dataset))

    import torch
    import torch_geometric

    available = torch.cuda.device_count()
    if available < max(options.world_sizes):
        raise SystemExit("need {} visible GPUs, found {}".format(max(options.world_sizes), available))

    config = {"seed": options.seed, "epochs": options.epochs, "warmup_epochs": options.warmup_epochs,
              "samples_per_rank": options.samples_per_rank,
              "dataset": str(options.dataset.resolve()) if options.dataset else None}
    pool = None
    if options.dataset:
        pool = dataset_samples(options.dataset, options.samples_per_rank * max(options.world_sizes) + VALIDATION_SAMPLES,
                               options.seed)
    measurements = {str(size): [] for size in options.world_sizes}
    with tempfile.TemporaryDirectory(prefix="graingnn-weak-scaling-") as result_dir:
        for repeat in range(options.repeats):
            for world_size in options.world_sizes:
                train, valid = seconds_per_epoch(world_size, result_dir, config, pool)
                measurements[str(world_size)].append({"train": train, "validation": valid})
                print("{} GPU(s), repeat {}: training {:.6f} s, validation {:.6f} s".format(
                    world_size, repeat + 1, train, valid), flush=True)

    result = {
        "measurements": measurements,
        "node": socket.gethostname(),
        "graingnn_revision": git_output("rev-parse", "HEAD"),
        "graingnn_changes": git_output("status", "--short"),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "torch_geometric": torch_geometric.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "config": config,
    }
    result["summary"] = summarize(measurements)
    for size, row in result["summary"].items():
        print("{} GPU(s) @ {} samples/rank: median training {:.6f} s, validation {:.6f} s, weak efficiency {:.3f}".format(
            size, options.samples_per_rank, row["train_median"], row["validation_median"],
            row["weak_efficiency"]), flush=True)
    options.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

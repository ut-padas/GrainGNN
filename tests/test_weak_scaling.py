"""CPU-only tests for the weak-scaling benchmark helpers."""

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "weak_scaling", Path(__file__).resolve().parents[1] / "benchmarks" / "weak_scaling.py")
weak_scaling = importlib.util.module_from_spec(spec)
spec.loader.exec_module(weak_scaling)


def test_steady_state_means_drop_warmup():
    timings = [{"train_seconds": 9.0, "valid_seconds": 5.0},
               {"train_seconds": 1.0, "valid_seconds": 0.5},
               {"train_seconds": 3.0, "valid_seconds": 1.5}]
    assert weak_scaling.steady_state_means(timings, 1) == (2.0, 1.0)


def test_steady_state_means_require_remaining_epochs():
    with pytest.raises(ValueError):
        weak_scaling.steady_state_means([{"train_seconds": 1.0, "valid_seconds": 1.0}], 1)


def test_voronoi_image_labels_every_pixel():
    pytest.importorskip("numpy")
    labels = weak_scaling.voronoi_image([(2, 2), (7, 7)], 10)
    assert labels.shape == (10, 10) and set(labels.flat) == {1, 2}


def test_summarize_uses_medians_and_smallest_world_size_baseline():
    runs = lambda *times: [{"train": t, "validation": 0.03} for t in times]
    summary = weak_scaling.summarize({"1": runs(1.0, 1.0, 1.0), "2": runs(1.0, 2.0, 10.0), "8": runs(2.0, 2.0, 2.0)})
    assert summary["2"]["train_median"] == 2.0 and summary["2"]["weak_efficiency"] == 0.5
    assert summary["8"]["weak_efficiency"] == 0.5 and summary["1"]["weak_efficiency"] == 1.0


def test_summarize_rejects_invalid_timings():
    with pytest.raises(ValueError):
        weak_scaling.summarize({"1": [{"train": float("nan"), "validation": 0.03}]})



def test_dist_train_criterion_uses_explicit_args():
    """dist_train.criterion must not rely on a module-level `args` (set only under __main__)."""
    import sys
    import types

    torch = pytest.importorskip("torch")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    dist_train = pytest.importorskip("dist_train")
    assert not hasattr(dist_train, "args")
    ones = lambda: torch.ones(3, 2)
    target = {"joint": ones(), "grain": ones(), "edge": ones()}
    mask = {"joint": ones(), "grain": ones(), "edge": ones()}
    args = types.SimpleNamespace(model_type="regressor", edge_len=True)
    assert float(dist_train.criterion(target, target, mask, None, args, None)) == 0.0


def test_dataset_samples_are_distinct_seeded_and_not_sorted(tmp_path):
    import pickle

    path = tmp_path / "dataset.pkl"
    path.write_bytes(pickle.dumps(list(range(100))))
    first = weak_scaling.dataset_samples(path, 10, seed=35)
    assert first == weak_scaling.dataset_samples(path, 10, seed=35)
    assert len(set(first)) == 10
    assert first != sorted(first)
    assert first != weak_scaling.dataset_samples(path, 10, seed=36)


def test_dataset_prefixes_are_random_subsets_of_the_whole_file(tmp_path):
    import pickle

    path = tmp_path / "dataset.pkl"
    path.write_bytes(pickle.dumps(list(range(1000))))
    pool = weak_scaling.dataset_samples(path, 100, seed=35)
    # A sorted pool would put every sample of a small GPU count in the first block of the file.
    assert max(pool[:10]) > 500 and min(pool[:10]) < 500
    assert pool[-weak_scaling.VALIDATION_SAMPLES:] != sorted(pool)[-weak_scaling.VALIDATION_SAMPLES:]


def test_dataset_samples_reject_a_dataset_that_is_too_small(tmp_path):
    import pickle

    path = tmp_path / "dataset.pkl"
    path.write_bytes(pickle.dumps(list(range(5))))
    with pytest.raises(ValueError, match="has 5 samples; the run needs 6"):
        weak_scaling.dataset_samples(path, 6, seed=35)


def test_dataset_pool_gives_each_world_size_its_share_and_fixed_validation():
    pool = list(range(8 * 4 + weak_scaling.VALIDATION_SAMPLES))
    config = {"samples_per_rank": 4}
    train, valid, edge_len = weak_scaling.training_samples(2, config, pool)
    assert train == list(range(8)) and valid == [32, 33] and edge_len is False
    train, valid, _ = weak_scaling.training_samples(8, config, pool)
    assert train == list(range(32)) and valid == [32, 33]

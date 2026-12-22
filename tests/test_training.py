"""Tests for training/: batches, loss and steps against train.py, resume, two processes. Run with pytest."""
import json
import os
import shutil
import signal
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('torch_geometric')
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from torch_geometric.loader import DataLoader  # noqa: E402
from data_loader import DynamicHeteroGraphTemporalSignal  # noqa: E402
from extract.shards import write_shards  # noqa: E402
from models import GrainNN_classifier, GrainNN_regressor  # noqa: E402
from test_shards import FEATURES, fake_dataset, fake_run, original  # noqa: E402
from training import config  # noqa: E402
from training.__main__ import main as training  # noqa: E402
from training.batches import collate, epoch_batches  # noqa: E402
from training.evaluate import classification_scores, evaluate  # noqa: E402
from training.fused import from_fused, to_fused  # noqa: E402
from training.graingnn import hyperparameters  # noqa: E402
from training.losses import Loss  # noqa: E402
from training.registry import build_model  # noqa: E402
from training.trainer import Trainer, lr_factor, train  # noqa: E402

def pyg_batch(samples):
    """The batch that train.py makes of samples."""
    return next(iter(DataLoader(DynamicHeteroGraphTemporalSignal(samples), batch_size=len(samples))))


def settings(dataset, out, *sets):
    return config.load(None, [f'data.dir="{dataset}"', f'out="{out}"', 'data.batch_size=3', 'model.layer_size=16',
                              'train.device="cpu"', 'train.log_every=2', *sets])


def rows_of(path):
    """The rows of a log, {column: text}."""
    header, *rows = open(path).read().split()
    return [dict(zip(header.split(','), row.split(','))) for row in rows]


# ------------------------------------------------------------------------------------------------------ batches

def test_batches_are_those_of_pyg(tmp_path):
    runs, manifest, data = fake_dataset(str(tmp_path / 'dataset'))
    idx = [5, 0, 9, 3]
    batch, pyg = collate(data, idx), pyg_batch([original(data, manifest, runs, i) for i in idx])
    for node, x in pyg.x_dict.items():
        assert torch.equal(batch.x[node], x)
    for edge, index in pyg.edge_index_dict.items():
        assert torch.equal(batch.edge_index[edge], index) and torch.equal(batch.edge_attr[edge], pyg.edge_attr_dict[edge])
    for target, y in pyg.y_dict.items():
        assert torch.equal(batch.y[target], y) and batch.y[target].dtype == y.dtype
    for target, mask in pyg['mask'].items():
        assert torch.equal(batch.mask[target], mask.float())


def test_epoch_batches():
    batches = epoch_batches(10, 3, 3, seed=35, epoch=0, rank=0)
    assert batches.shape == (3, 3) and len(set(batches.ravel())) == 9
    assert np.array_equal(batches, epoch_batches(10, 3, 3, 35, 0, 0))
    assert not np.array_equal(batches, epoch_batches(10, 3, 3, 35, 1, 0))
    assert not np.array_equal(batches, epoch_batches(10, 3, 3, 35, 0, 1))


# ------------------------------------------------------------------------------------------------------- config

def test_config(tmp_path):
    path = tmp_path / 'c.toml'
    path.write_text('out = "a"\n[model]\nname = "m"\nwidth = 3\n[optim]\nlr = 1e-2\n[loss.joint]\nkind = "mse"\n')
    cfg = config.load(str(path), ['optim.lr=2e-2', 'loss.joint.weight=5', 'data.features=["G"]', 'out=b/c'])
    assert cfg['optim']['lr'] == 2e-2 and cfg['optim']['weight_decay'] == 0 and cfg['out'] == 'b/c'
    assert cfg['model'] == {'name': 'm', 'width': 3} and cfg['loss'] == {'joint': {'kind': 'mse', 'weight': 5}}
    assert config.DEFAULTS['optim']['lr'] == 5e-3 and config.DEFAULTS['model'] == {'name': 'graingnn_regressor'}
    for wrong in ('optim.learning_rate=1', 'optimizer.lr=1', 'batch=1', 'train.resume=False'):
        with pytest.raises(ValueError):
            config.load(None, [wrong])
    path.write_text('[train]\nepochs = 3\n')
    with pytest.raises(ValueError):
        config.load(str(path))
    assert [config.duration_in_steps(d, 40) for d in (7, '2ep', '0.5ep')] == [7, 80, 20]


def test_schedules():
    def factors(at, **schedule):
        factor = lr_factor({**config.DEFAULTS['schedule'], **schedule}, total_steps=100, steps_per_epoch=10)
        return [round(factor(step), 6) for step in at]
    assert factors([0, 19, 20, 40], name='step', every='2ep', gamma=0.5) == [1, 1, 0.5, 0.25]
    assert factors([0, 50, 100], name='cosine', min_factor=0.1) == [1, 0.55, 0.1]
    assert factors([0, 4, 10], name='constant', warmup=5) == [0.2, 1, 1]
    with pytest.raises(ValueError):
        factors([0], name='exponential')


# ------------------------------------------------------------------------------------------ models and training

def old_loss(model, pyg, positive_weight):
    """The loss of train.py's criterion."""
    pred, y, mask = model(pyg.x_dict, pyg.edge_index_dict, pyg.edge_attr_dict), pyg.y_dict, pyg['mask']
    if isinstance(model, GrainNN_regressor):
        return 100 * sum(torch.mean(mask[node] * (y[node] - pred[node]) ** 2) for node in ('joint', 'grain'))
    keep = torch.where(y['edge_event'] > -1)
    loss = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(positive_weight))
    return loss(pred['edge_event'][keep], y['edge_event'][keep].float())


@pytest.mark.parametrize('name, original_model, terms', [
    ('graingnn_regressor', GrainNN_regressor, None),
    ('graingnn_classifier', GrainNN_classifier, {'edge_event': {'kind': 'bce', 'pos_weight': 3.0}})])
def test_steps_are_those_of_train_py(tmp_path, name, original_model, terms):
    """From the same weights, on the same batches: the same losses, and the same weights after Adam steps."""
    runs, manifest, data = fake_dataset(str(tmp_path / 'dataset'))
    order = [[1, 4, 7], [0, 2, 8], [3, 5, 6]]
    batches = [pyg_batch([original(data, manifest, runs, i) for i in idx]) for idx in order]
    torch.manual_seed(0)
    new = build_model({'name': name, 'layer_size': 16, 'fused': False}, manifest['schema'], 'cpu', collate(data, order[0]))
    old = original_model(hyperparameters(manifest['schema'], 'cpu', 16))
    old_loss(old, batches[0], 1.0)                         # creates the lazy layers
    old.load_state_dict(new.export())
    loss_fn = Loss(terms or new.default_loss)
    optimizers = [torch.optim.Adam(model.parameters(), lr=5e-3) for model in (new, old)]
    for idx, pyg in zip(order, batches):
        batch = collate(data, idx)
        losses = [loss_fn(new(batch), batch)[0], old_loss(old, pyg, 3.0)]
        assert torch.allclose(*losses, rtol=1e-6, atol=0)
        for optimizer, loss in zip(optimizers, losses):
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    for (weight, a), b in zip(new.export().items(), old.state_dict().values()):
        if not weight.endswith('lin_key.bias'):            # no gradient but rounding, which Adam scales up
            assert torch.allclose(a, b, rtol=1e-4, atol=1e-6), weight


@pytest.mark.parametrize('name', ['graingnn_regressor', 'graingnn_classifier'])
def test_fused_model_is_the_original(tmp_path, name):
    """The same predictions and gradients; the state dicts convert both ways."""
    _, manifest, data = fake_dataset(str(tmp_path / 'dataset'))
    batch = collate(data, [1, 4, 7, 2])
    torch.manual_seed(0)
    plain, fused = (build_model({'name': name, 'layer_size': 16, 'fused': fuse}, manifest['schema'], 'cpu', batch)
                    for fuse in (False, True))
    state = plain.export()
    back = from_fused(to_fused(state))
    assert back.keys() == state.keys() and all(torch.equal(back[weight], state[weight]) for weight in state)
    fused.net.load_state_dict(to_fused(state))
    assert fused.export().keys() == state.keys()
    predictions = [plain(batch), fused(batch)]
    for target in predictions[0]:
        assert torch.allclose(predictions[0][target], predictions[1][target], rtol=1e-5, atol=1e-6), target
    loss_fn = Loss(plain.default_loss)
    for prediction in predictions:
        loss_fn(prediction, batch)[0].backward()
    grads = [{weight: p.grad for weight, p in model.net.named_parameters() if p.grad is not None} for model in (plain, fused)]
    grads[1] = from_fused(grads[1])
    assert grads[0].keys() == grads[1].keys()
    for weight, grad in grads[0].items():
        assert torch.allclose(grad, grads[1][weight], rtol=1e-4, atol=1e-6), weight


def test_classifier_starts_from_a_regressor(tmp_path):
    """From a checkpoint and from model.pt; fused or not, the same predictions."""
    root, out = str(tmp_path / 'dataset'), str(tmp_path / 'regressor')
    _, manifest, data = fake_dataset(root)
    train(settings(root, out, 'train.duration=2'))
    batch, trained = collate(data, [0, 3]), torch.load(os.path.join(out, 'model.pt'))
    GrainNN_regressor(hyperparameters(manifest['schema'], 'cpu', 16), False, False).load_state_dict(trained)
    outputs = []
    for weights in ('model.pt', 'ckpt/00000002.pt'):
        for fused in (False, True):
            regressor = {'weights': os.path.join(out, weights), 'layer_size': 16}
            torch.manual_seed(0)
            model = build_model({'name': 'graingnn_classifier', 'regressor': regressor, 'fused': fused}, manifest['schema'], 'cpu', batch)
            state = model.export()
            assert all(torch.equal(state[weight], a) for weight, a in trained.items() if weight.startswith('gclstm'))
            state.update({weight: torch.full_like(a, 0.1) for weight, a in state.items() if weight.startswith('lin')})
            model.net.load_state_dict(to_fused(state) if fused else state)
            outputs.append(model(batch)['edge_event'])
    assert all(torch.allclose(outputs[0], other, rtol=1e-5, atol=1e-6) for other in outputs[1:])


def test_classification_scores():
    """Positives at 0.9, 0.7, 0.2 and negatives at 0.8, 0.1."""
    histogram = lambda p: torch.histc(torch.tensor(p), 1000, 0, 1).double()
    scores = classification_scores(histogram([0.9, 0.7, 0.2]), histogram([0.8, 0.1]))
    assert scores['precision'] == pytest.approx(2 / 3) and scores['recall'] == pytest.approx(2 / 3)
    assert scores['average_precision'] == pytest.approx((1 + 2 / 3 + 3 / 4) / 3)


def test_resumed_training_is_exact(tmp_path):
    root = str(tmp_path / 'dataset')
    fake_dataset(root)
    whole, parts = str(tmp_path / 'whole'), str(tmp_path / 'parts')
    total = train(settings(root, whole, 'train.duration=3ep', 'schedule.every=1ep'))
    assert train(settings(root, parts, 'train.duration=1ep', 'schedule.every=1ep')) == total // 3
    with open(os.path.join(parts, 'train.csv'), 'a') as f:                     # written after the checkpoint
        f.write(f'{total // 3 + 1},9,9,9,9,9,9,9\n')
    assert train(settings(root, parts, 'train.duration=3ep', 'schedule.every=1ep')) == total
    a, b = (torch.load(os.path.join(out, 'model.pt')) for out in (whole, parts))
    assert all(torch.equal(a[weight], b[weight]) for weight in a)
    with open(os.path.join(parts, 'config.json')) as f:
        assert json.load(f)['derived']['resumed_at'] == total // 3
    val = [rows_of(os.path.join(out, 'val.csv')) for out in (whole, parts)]
    assert val[0] == val[1] and len(val[0]) == 3
    assert [float(row['lr']) for row in rows_of(os.path.join(whole, 'train.csv'))][::total // 6] == [5e-3, 2.5e-3, 1.25e-3]
    logged = [int(row['step']) for row in rows_of(os.path.join(parts, 'train.csv'))]
    assert logged == sorted(set(logged)) and logged[-1] == total


def test_resume_refuses_another_training(tmp_path):
    root, out = str(tmp_path / 'dataset'), str(tmp_path / 'out')
    fake_dataset(root)
    train(settings(root, out, 'train.duration=4', 'train.ckpt_every=1', 'train.keep_ckpts=2'))
    assert sorted(os.listdir(os.path.join(out, 'ckpt'))) == ['00000003.pt', '00000004.pt', 'last']
    for change, message in (('optim.lr=1e-4', 'optim.lr'), ('data.batch_size=2', 'data.batch_size'),
                            ('loss.joint.kind=mse', 'loss'), ('train.duration=2', 'past'), ('train.resume=false', 'already')):
        with pytest.raises(ValueError, match=message):
            train(settings(root, out, 'train.duration=4', change))
    assert train(settings(root, out, 'train.duration=5', 'data.val_batch_size=8')) == 5


def test_sigterm_saves_and_stops(tmp_path):
    root, out = str(tmp_path / 'dataset'), str(tmp_path / 'out')
    fake_dataset(root)
    handlers = [signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGUSR1)]
    trainer = Trainer(settings(root, out, 'train.duration=20'))
    step = trainer.train_step

    def step_with_signal():
        if trainer.step == 4:
            os.kill(os.getpid(), signal.SIGTERM)
        return step()

    trainer.train_step = step_with_signal
    assert trainer.run() == 6                                  # the next log step
    assert os.path.exists(os.path.join(out, 'ckpt', '00000006.pt')) and not os.path.exists(os.path.join(out, 'model.pt'))
    assert train(settings(root, out, 'train.duration=20')) == 20
    for s, handler in zip((signal.SIGTERM, signal.SIGUSR1), handlers):
        signal.signal(s, handler)


def test_evaluate_is_the_validation_of_the_training(tmp_path):
    """With a choice of features, by a run parameter; other features are refused."""
    root, out, other = (str(tmp_path / name) for name in ('dataset', 'out', 'other'))
    fake_dataset(root, runs=4, n=4, val_runs=['run1', 'run3'],
                params={f'run{i}': {'material': 'b' if i % 3 == 0 else 'a'} for i in range(4)})
    train(settings(root, out, 'train.duration=1ep', 'data.features=["G", "epsilon"]'))
    training(['evaluate', out, '--by', 'material', '--out', str(tmp_path / 'scores.json')])
    with open(tmp_path / 'scores.json') as f:
        scores = json.load(f)
    assert {group: score['samples'] for group, score in scores.items()} == {'all': 8, 'material=a': 4, 'material=b': 4}
    assert scores['all']['loss'] == pytest.approx(float(rows_of(os.path.join(out, 'val.csv'))[-1]['loss']), rel=1e-5)
    samples = fake_run(9, 2)
    for sample in samples:
        sample.features = dict(FEATURES, joint=[name.replace('epsilon', 'eps') for name in FEATURES['joint']])
    write_shards(other, [('run9', {}, samples)], list, val_fraction=1)
    with pytest.raises(ValueError, match='eps'):
        evaluate(out, dataset=other)
    with pytest.raises(ValueError, match='nosuch'):
        evaluate(out, by='nosuch')
    for name, scale in (('dataset', 1), ('rescaled', 2)):
        if name == 'rescaled':
            shutil.copytree(root, str(tmp_path / name))
        with open(tmp_path / name / 'features.json', 'w') as f:
            json.dump({'features': [{'name': 'G', 'scale': scale}, {'name': 'V', 'scale': scale}]}, f)
    train(settings(root, str(tmp_path / 'scaled'), 'train.duration=1'))
    with pytest.raises(ValueError, match='scaled'):
        evaluate(str(tmp_path / 'scaled'), dataset=str(tmp_path / 'rescaled'))


def test_training_without_val_samples(tmp_path):
    root, out = str(tmp_path / 'dataset'), str(tmp_path / 'out')
    fake_dataset(root, val_fraction=0)
    assert train(settings(root, out, 'train.duration=3', 'model.name=graingnn_classifier')) == 3
    assert os.path.isfile(os.path.join(out, 'model.pt')) and not os.path.exists(os.path.join(out, 'val.csv'))


def test_two_processes(tmp_path):
    """The classifier, some of whose weights get no gradient: a resumed training is the unbroken one."""
    root = str(tmp_path / 'dataset')
    fake_dataset(root, runs=8)

    def launch(name, duration):
        out = str(tmp_path / name)
        sets = [f'data.dir={root}', f'out={out}', 'data.batch_size=2', 'model.name=graingnn_classifier', 'model.layer_size=16',
                'train.device=cpu', 'train.log_every=1', f'train.duration={duration}']
        command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node', '2', '-m', 'training',
                   'train', *(arg for assignment in sets for arg in ('--set', assignment))]
        result = subprocess.run(command, cwd=ROOT, env=dict(os.environ, OMP_NUM_THREADS='1'), timeout=600,
                                capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        with open(os.path.join(out, 'config.json')) as f:
            return out, json.load(f)['derived']

    with ThreadPoolExecutor(2) as pool:
        whole, parts = pool.map(launch, ('whole', 'parts'), ('2ep', '1ep'))
    out, first = parts
    assert first['world_size'] == 2 and sum(first['train_samples_per_rank']) == 30
    assert first['steps_per_epoch'] == min(first['train_samples_per_rank']) // 2
    assert launch('parts', '2ep')[1]['resumed_at'] == first['steps_per_epoch']
    a, b = (torch.load(os.path.join(folder, 'model.pt')) for folder in (whole[0], out))
    assert all(torch.equal(a[weight], b[weight]) for weight in a)
    logs = [[row['loss'] for row in rows_of(os.path.join(folder, 'train.csv'))] for folder in (whole[0], out)]
    assert logs[0] == logs[1] and len(logs[0]) == 2 * first['steps_per_epoch']
    assert evaluate(out, device='cpu')['all']['samples'] == first['val_samples']

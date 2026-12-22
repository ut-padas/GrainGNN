"""Loss terms of a model over samples; for bce terms also average precision, and precision and recall at 0.5."""
import numpy as np
import torch
from extract.shards import ShardSet, feature_scaling, select_features, read_manifest
from .checkpoint import load_checkpoint
from .batches import collate
from .distributed import Process
from .losses import Loss
from .registry import build_model

BINS = 1000                    # of the predicted probability, for the scores of bce terms


def classification_scores(positives, negatives):
    """Average precision, and precision and recall at 0.5, from the histograms over [0, 1] of the probabilities
    predicted for the positives and for the negatives."""
    true, false = torch.cumsum(positives.flip(0), 0), torch.cumsum(negatives.flip(0), 0)     # above each threshold
    precision, recall = true / (true + false).clamp(min=1), true / positives.sum().clamp(min=1)
    average = torch.sum(torch.diff(recall, prepend=recall.new_zeros(1)) * precision)
    half = len(positives) // 2 - 1
    return {'average_precision': float(average), 'precision': float(precision[half]), 'recall': float(recall[half])}


def validate(model, data, idx, loss_fn, process, batch_size):
    """{loss, each term, scores of bce terms} of `model` over the samples idx of `data`; idx is this process's share of
    them, the result is over all processes."""
    model.eval()
    sums = torch.zeros(len(loss_fn.terms) + 2, dtype=torch.float64, device=process.device)    # loss, terms, samples
    histograms = {target: torch.zeros(2, BINS, dtype=torch.float64, device=process.device)
                  for target, term in loss_fn.terms.items() if term['kind'] == 'bce'}
    for start in range(0, len(idx), batch_size):
        batch = collate(data, idx[start:start + batch_size]).to(process.device)
        with torch.no_grad():
            pred = model(batch)
            loss, terms = loss_fn(pred, batch)
        sums += torch.stack([loss, *terms.values(), loss.new_ones(())]).double() * batch.num_graphs
        for target, histogram in histograms.items():
            p, y = torch.sigmoid(pred[target]), batch.y[target]
            histogram[0] += torch.histc(p[y == 1], BINS, 0, 1)
            histogram[1] += torch.histc(p[y == 0], BINS, 0, 1)
    sums = process.sum(sums)
    means = (sums[:-1] / sums[-1].clamp(min=1)).tolist()
    result = dict(zip(['loss', *loss_fn.terms], means))
    for target, histogram in histograms.items():
        for score, value in classification_scores(*process.sum(histogram)).items():
            result[f'{score}.{target}'] = value
    return result


def evaluate(out, dataset=None, split='val', by=None, device='auto'):
    """{group: validate's result and the number of samples} for the newest checkpoint of the training in `out`, on a
    split of `dataset` (default: its own). The groups are all samples and, with `by`, the runs of each value of that run
    parameter."""
    checkpoint = load_checkpoint(out)
    if checkpoint is None:
        raise ValueError(f'{out}: no checkpoint')
    cfg = checkpoint['config']
    root = dataset or cfg['data']['dir']
    manifest = read_manifest(root)
    columns, schema = select_features(manifest['schema'], cfg['data']['features'])
    if schema != checkpoint['schema']:
        raise ValueError(f'{root}: the samples are laid out differently from those of {out}')
    if feature_scaling(root, schema['nodes']['joint']) != checkpoint['features']:
        raise ValueError(f'{root}: the run parameters are scaled differently from those of {out} '
                         '(python -m extract.dataset --spec)')
    if by and not any(by in r['params'] for r in manifest['runs']):
        raise ValueError(f'{by!r} is not a run parameter in {root}')
    data = ShardSet(root, manifest['splits'][split], columns)
    if not len(data):
        raise ValueError(f'{root}: no {split} samples')
    process = Process(device)
    model = build_model(cfg['model'], schema, str(process.device), example=collate(data, [0]))
    model.load_state_dict(checkpoint['model'])
    groups = {'all': np.arange(len(data))}
    if by:
        value_of_run = np.array([str(r['params'].get(by)) for r in manifest['runs']])
        values = value_of_run[data.fields['meta.run']]
        groups.update({f'{by}={value}': np.flatnonzero(values == value) for value in np.unique(values)})
    loss_fn = Loss(cfg['loss'] or model.default_loss)
    return {group: {**validate(model, data, idx, loss_fn, process, cfg['data']['val_batch_size']),
                    'samples': len(idx)} for group, idx in groups.items()}

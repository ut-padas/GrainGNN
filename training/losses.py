"""Loss terms by target name: {target: {'kind': 'mse' or 'bce', 'weight': w, ...}}.

mse  mean of mask * (y - p)^2 over all elements, as train.py
bce  p are logits; targets below 0 are left out; pos_weight weighs the positives
"""
import torch
import torch.nn.functional as F


def mse(p, y, mask):
    squared = (y - p) ** 2
    return torch.mean(squared if mask is None else mask * squared)


def bce(p, y, mask, pos_weight=1.0):
    keep = (y > -1).to(p.dtype)                            # a weight: indexing with it would wait for the GPU
    total = F.binary_cross_entropy_with_logits(p, y.clamp(min=0).to(p.dtype), weight=keep, reduction='sum',
                                               pos_weight=p.new_full((), pos_weight))
    return total / keep.sum().clamp(min=1)


KINDS = {'mse': mse, 'bce': bce}


class Loss:
    def __init__(self, terms):
        for target, term in terms.items():
            if term.get('kind') not in KINDS:
                raise ValueError(f'loss {target}: kind {term.get("kind")!r} is not one of {sorted(KINDS)}')
        self.terms = {target: dict(term) for target, term in terms.items()}

    def __call__(self, pred, batch):
        """(total, {target: its term before weighting})"""
        values = {}
        for target, term in self.terms.items():
            options = {key: value for key, value in term.items() if key not in ('kind', 'weight')}
            values[target] = KINDS[term['kind']](pred[target], batch.y[target], batch.mask.get(target), **options)
        return sum(self.terms[target].get('weight', 1.0) * value for target, value in values.items()), values

"""The regressor and classifier of GrainGNN (models.py at the repository root) as registered models.

fused: compute the four gate convolutions of the LSTM cells as one (fused.py): the same model, faster. export() gives
the weights in the layout of models.py.
"""
import os
import sys
import torch
from .fused import from_fused, fuse, to_fused
from .registry import register

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from models import GrainNN_classifier, GrainNN_regressor  # noqa: E402
from parameters import Param  # noqa: E402


def hyperparameters(schema, device, layer_size):
    """The settings that the models of models.py read."""
    metadata = (list(schema['nodes']), [tuple(edge) for edge in schema['edges']])
    return Param(features=schema['nodes'], targets=schema['targets'], device=device, layer_size=layer_size,
                 layers=1, window=1, out_win=1, metadata=metadata)


class GrainGNN(torch.nn.Module):
    """A model of models.py, on a Batch."""

    def __init__(self, net, fused):
        super().__init__()
        self.net, self.fused = net, fused

    def forward(self, batch):
        return self.net(batch.x, batch.edge_index, batch.edge_attr)

    def export(self):
        state = self.net.state_dict()
        return from_fused(state) if self.fused else state


@register('graingnn_regressor')
class Regressor(GrainGNN):
    default_loss = {'joint': {'kind': 'mse', 'weight': 100}, 'grain': {'kind': 'mse', 'weight': 100}}

    def __init__(self, schema, device, layer_size=96, fused=True):
        net = GrainNN_regressor(hyperparameters(schema, device, layer_size), False, False)
        super().__init__(fuse(net) if fused else net, fused)


def load_regressor(schema, device, weights, layer_size=96):
    """The regressor of models.py with the weights of a model.pt, a checkpoint, or a file of train.py."""
    net = GrainNN_regressor(hyperparameters(schema, device, layer_size), False, False)
    state = torch.load(weights, map_location='cpu', weights_only=False)
    state = {name.removeprefix('net.'): a for name, a in state.get('model', state).items()}
    net.load_state_dict(from_fused(state))
    return net


@register('graingnn_classifier')
class Classifier(GrainGNN):
    default_loss = {'edge_event': {'kind': 'bce', 'weight': 1, 'pos_weight': 1.0}}
    find_unused_parameters = True              # the grain branch of the decoder and lin1 get no gradient

    def __init__(self, schema, device, layer_size=32, regressor=None, fused=True):
        """regressor: the arguments of load_regressor; its LSTM cells, and their size, are where training starts."""
        pretrained = None
        if regressor:
            pretrained = load_regressor(schema, device, **regressor)
            layer_size = regressor.get('layer_size', 96)
        net = GrainNN_classifier(hyperparameters(schema, device, layer_size), pretrained)
        if fused:
            state = net.state_dict() if pretrained else None
            fuse(net)
            if pretrained:
                net.load_state_dict(to_fused(state))
        super().__init__(net, fused)

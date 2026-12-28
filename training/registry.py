"""Model registry. A model is built as Model(schema, device, **config) and maps a Batch to {target: prediction}.

It may define: default_loss (losses.py), find_unused_parameters (for DDP), export() (the state dict saved as model.pt
in place of state_dict()).
"""
import torch

MODELS = {}


def register(name):
    def add(cls):
        MODELS[name] = cls
        return cls
    return add


def build_model(cfg, schema, device, example):
    """The model of a config section {'name': ..., **arguments}. It runs once on the Batch `example`, without
    gradients, to create its lazy layers."""
    from . import graingnn  # noqa: F401  (registers the GrainGNN models)
    arguments = dict(cfg)
    name = arguments.pop('name')
    if name not in MODELS:
        raise ValueError(f'model {name!r} is not one of {sorted(MODELS)}')
    model = MODELS[name](schema, device, **arguments).to(device)
    with torch.no_grad():
        model(example.to(device))
    return model

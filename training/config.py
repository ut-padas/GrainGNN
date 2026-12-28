"""The settings of a training: a TOML or JSON file over the defaults below; --set section.key=value overrides both.

Durations are steps (an int) or epochs ("10ep").
"""
import copy
import json
import tomllib

DEFAULTS = {
    'out': 'trainings/default',
    'data': {'dir': None,                  # dataset (python -m extract.dataset)
             'batch_size': 16,             # per GPU
             'val_batch_size': 64,
             'features': None},            # run parameters on the junctions, of those in the dataset (None: all)
    'model': {'name': 'graingnn_regressor'},             # and the arguments of the model
    'loss': None,                          # terms (losses.py); None: the model's default_loss
    'optim': {'lr': 5e-3, 'weight_decay': 0.0},          # Adam
    'schedule': {'name': 'step',           # step, cosine or constant
                 'warmup': 0,              # duration of a linear start from 0
                 'every': '10ep', 'gamma': 0.5,          # step
                 'min_factor': 0.0},       # cosine: the last lr over the first
    'train': {'duration': '50ep', 'val_every': '1ep', 'ckpt_every': '1ep', 'keep_ckpts': 3,
              'log_every': 50,             # steps
              'seed': 35,
              'device': 'auto',            # cuda, cpu, or auto: cuda when there is one
              'compile': False,            # torch.compile: faster steps, slower start; needs CC=gcc CXX=g++
              'tf32': False,               # matrix products of the GPU in TF32: faster for large batches, less exact
              'resume': True},             # from the newest checkpoint in out; false: out must be a new directory
}
FREE = ('model', 'loss')                   # sections whose keys depend on the model


def merge(base, over, where=''):
    """`base` with the values of `over`, section by section. ValueError on a key that is not in the defaults."""
    out = copy.deepcopy(base)
    for key, value in over.items():
        if key not in base:
            raise ValueError(f'unknown config key {where}{key}')
        if key == 'model':
            out[key].update(value)
        elif isinstance(base[key], dict):
            out[key] = merge(base[key], value, f'{where}{key}.')
        else:
            out[key] = value
    return out


def parse_value(text):
    """A --set value: JSON, else the text itself."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def override(cfg, assignment):
    """Apply one section.key=value to cfg."""
    path, equals, value = assignment.partition('=')
    if not equals:
        raise ValueError(f'--set {assignment}: expected key=value')
    *parents, last = path.split('.')
    section = cfg
    for i, key in enumerate(parents):
        if section.get(key) is None and path.split('.')[0] in FREE:
            section[key] = {}
        if not isinstance(section.get(key), dict):
            raise ValueError(f'unknown config section {".".join(parents[:i + 1])}')
        section = section[key]
    if path.split('.')[0] not in FREE and last not in section:
        raise ValueError(f'unknown config key {path}')
    section[last] = parse_value(value)


def load(path=None, sets=()):
    """The settings of a training: DEFAULTS, the file at `path`, then the assignments `sets`."""
    given = {}
    if path:
        with open(path, 'rb') as f:
            given = tomllib.load(f) if path.endswith('.toml') else json.load(f)
    cfg = merge(DEFAULTS, given)
    for assignment in sets:
        override(cfg, assignment)
    for key in ('compile', 'tf32', 'resume'):
        if not isinstance(cfg['train'][key], bool):
            raise ValueError(f'train.{key} is true or false, not {cfg["train"][key]!r}')
    return cfg


def duration_in_steps(duration, steps_per_epoch):
    """A duration in steps: an int as it is, "<x>ep" times the steps per epoch, at least 1."""
    if isinstance(duration, str) and duration.endswith('ep'):
        return max(1, round(float(duration[:-2]) * steps_per_epoch))
    return int(duration)

"""Run parameters as junction features, scaled when the dataset is built.

A run graph keeps the parameters of its run as given (units: exaca_reader). A Feature makes one junction column
from one of them:
  number   x / scale + shift, x the parameter or its log10
  text     1 where the parameter equals `equals`, else 0
PAPER holds the fixed scalings (--scaling paper). fit_features sets scale and shift from the runs of a dataset, so
that every column spans 0..1; a text parameter becomes one feature per value. The spec file (json) of a dataset
keeps its features for the datasets and rollout graphs made later for the same model.
"""
import json, math, numbers
from dataclasses import dataclass


@dataclass(frozen=True)
class Feature:
    """One junction feature, made from one run parameter."""
    name: str                  # feature name in the samples
    column: str                # run parameter it is made from (a key of Trajectory.params)
    scale: float = 1.0
    shift: float = 0.0
    log: bool = False          # scale log10 of the parameter
    equals: str = None         # text feature: the value that gives 1

    def value(self, params):
        """The feature of a run with the parameters `params`. ValueError: the run lacks the parameter, or it is not a
        number (not a positive one, for log)."""
        if self.column not in params:
            raise ValueError(f'{self.column!r} not among the run parameters {sorted(params)}')
        x = params[self.column]
        if self.equals is not None:
            return float(str(x) == self.equals)
        if not is_number(x) or (self.log and x <= 0):
            raise ValueError(f'{self.column} = {x!r}: not a {"positive " if self.log else ""}number')
        return (math.log10(x) if self.log else float(x)) / self.scale + self.shift


PAPER = {f.name: f for f in (Feature('G', 'G', scale=-10.0, shift=1.0),          # 1 - G / 10, G in K/um
                             Feature('V', 'V', scale=2.0),                       # V / 2, V in m/s
                             Feature('epsilon', 'epsilon', scale=0.004))}        # epsilon / 0.004, epsilon in cells/degree


def is_number(x):
    return isinstance(x, numbers.Real) and not isinstance(x, bool)


def parse_names(text):
    """'G,V,epsilon' or '["G","V","epsilon"]' -> ('G', 'V', 'epsilon'), each name once."""
    names = tuple(n.strip(' \'"') for n in text.strip('[] ').split(',') if n.strip(' \'"'))
    if len(set(names)) != len(names):
        raise ValueError(f'{text!r}: a name is given twice')
    return names


def as_features(features):
    """Feature objects as given, names as their fixed scaling (PAPER)."""
    bad = [f for f in features if not isinstance(f, Feature) and f not in PAPER]
    if bad:
        raise ValueError(f'no fixed scaling for {bad} (fixed: {list(PAPER)}); fit them to the dataset, fit_features')
    return [f if isinstance(f, Feature) else PAPER[f] for f in features]


def fit_features(names, run_params, log=()):
    """The features `names` scaled to the runs of a dataset (`run_params`: their parameter dicts). A numeric
    parameter spans 0..1, linearly or in log10 for the names in `log`; a constant one gives 0. A text parameter
    gives one 0/1 feature per value, named <parameter>=<value>. ValueError for a parameter that a run lacks."""
    features = []
    for name in names:
        missing = sum(name not in p for p in run_params)
        if missing:
            raise ValueError(f'{name!r} is not a parameter of {missing} of the {len(run_params)} runs')
        values = [p[name] for p in run_params]
        if not all(map(is_number, values)):
            if name in log:
                raise ValueError(f'{name}: log scaling of a text parameter')
            features += [Feature(f'{name}={v}', name, equals=v) for v in sorted({str(v) for v in values})]
            continue
        if name in log and min(values) <= 0:
            raise ValueError(f'{name}: log scaling needs positive values, the smallest is {min(values)}')
        x = [math.log10(v) for v in values] if name in log else values
        lo, hi = float(min(x)), float(max(x))
        scale = hi - lo or 1.0
        features.append(Feature(name, name, scale=scale, shift=-lo / scale, log=name in log))
    return features


def feature_values(features, params):
    """The values of `features` for one run, in that order."""
    return [f.value(params) for f in features]


def parameter_ranges(features, run_params):
    """{parameter: [min, max]} over the runs (`run_params`: their parameter dicts), for the numeric parameters
    behind `features`."""
    parameters = dict.fromkeys(f.column for f in features if f.equals is None)
    return {name: [min(p[name] for p in run_params), max(p[name] for p in run_params)] for name in parameters}


def spec_entry(feature):
    """A feature as its entry of the spec file; Feature(**entry) rebuilds it."""
    if feature.equals is not None:
        return {'name': feature.name, 'column': feature.column, 'equals': feature.equals}
    entry = {'name': feature.name, 'column': feature.column, 'scale': feature.scale, 'shift': feature.shift}
    if feature.log:
        entry['log'] = True
    return entry


def save_spec(path, features, **info):
    """The features of a dataset and what else describes it, as json with one feature per line."""
    rows = ',\n  '.join(json.dumps(spec_entry(f)) for f in features)
    entries = [f'"features": [\n  {rows}\n ]'] + [f'{json.dumps(key)}: {json.dumps(value)}' for key, value in info.items()]
    with open(path, 'w') as f:
        f.write('{\n ' + ',\n '.join(entries) + '\n}\n')


def load_spec(path):
    """-> (features, the other entries). ValueError for a file that is not a dataset spec."""
    with open(path) as f:
        try:
            spec = json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f'{path}: not json ({e})') from None
    if not isinstance(spec, dict) or 'features' not in spec:
        raise ValueError(f'{path}: not a dataset spec (the .json of a dataset), it has no features')
    return [Feature(**x) for x in spec.pop('features')], spec

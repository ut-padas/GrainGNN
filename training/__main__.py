"""python -m training COMMAND ... : training GrainGNN on one or several GPUs. COMMAND --help gives the options.

train CONFIG [--set K=V]     train a model; one process per GPU under torchrun:
                             torchrun --standalone --nproc_per_node 4 -m training train CONFIG
evaluate OUT                 the validation scores of a trained model, on its own or on another dataset
"""
import argparse
import json
import sys


def train(argv):
    from .config import load
    from .trainer import Trainer
    parser = argparse.ArgumentParser(prog='python -m training train')
    parser.add_argument('config', nargs='?', help='TOML or JSON file (default: the defaults of config.py)')
    parser.add_argument('--set', action='append', default=[], metavar='KEY=VALUE', help='e.g. --set optim.lr=1e-3')
    args = parser.parse_args(argv)
    try:
        trainer = Trainer(load(args.config, args.set))
    except (OSError, ValueError) as e:
        parser.error(str(e))
    trainer.run()


def evaluate(argv):
    from .evaluate import evaluate as scores_of
    parser = argparse.ArgumentParser(prog='python -m training evaluate')
    parser.add_argument('training', metavar='OUT', help='output directory of python -m training train')
    parser.add_argument('--dataset', metavar='DIR', help='default: the one it was trained on')
    parser.add_argument('--split', default='val', choices=('train', 'val'))
    parser.add_argument('--by', metavar='PARAM', help='also for each value of this run parameter, e.g. material')
    parser.add_argument('--out', help='JSON file for the result')
    args = parser.parse_args(argv)
    try:
        result = scores_of(args.training, args.dataset, args.split, args.by)
    except (OSError, ValueError) as e:
        parser.error(str(e))
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(result, f, indent=1)
    print(json.dumps(result, indent=1))


COMMANDS = {'train': train, 'evaluate': evaluate}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in COMMANDS:
        sys.exit(__doc__)
    COMMANDS[argv[0]](argv[1:])


if __name__ == '__main__':
    main()

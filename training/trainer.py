"""Training: a single process, or one per GPU under torchrun.

OUT/config.json           the settings and the sizes that follow from it
OUT/train.csv, val.csv    the log, also for TensorBoard in OUT/tb when it is installed
OUT/ckpt                  checkpoints (checkpoint.py)
OUT/model.pt              the final weights, in the layout of models.py
The batches follow from (seed, epoch, rank), so a resumed training continues exactly on the same number of processes.
"""
import csv
import json
import math
import os
import signal
import time
import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel
from extract.shards import ShardSet, assign_shards, feature_scaling, select_features, read_manifest
from .batches import collate, epoch_batches
from .checkpoint import load_checkpoint, save_checkpoint, write_atomic
from .config import duration_in_steps
from .distributed import Process
from .evaluate import validate
from .losses import Loss
from .registry import build_model


def lr_factor(schedule, total_steps, steps_per_epoch):
    """step -> factor on the learning rate, in a training of `total_steps` steps."""
    name, warmup = schedule['name'], duration_in_steps(schedule['warmup'], steps_per_epoch)
    if name == 'step':
        every, gamma = duration_in_steps(schedule['every'], steps_per_epoch), schedule['gamma']
        factor = lambda step: gamma ** (step // every)
    elif name == 'cosine':
        low = schedule['min_factor']
        factor = lambda step: low + (1 - low) * (1 + math.cos(math.pi * min(step / total_steps, 1))) / 2
    elif name == 'constant':
        factor = lambda step: 1.0
    else:
        raise ValueError(f'schedule {name!r} is not step, cosine or constant')
    return lambda step: factor(step) * (min(1, (step + 1) / warmup) if warmup else 1)


def rng_state(cuda):
    return {'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state() if cuda else None}


def set_rng_state(state, cuda):
    torch.set_rng_state(state['torch'])
    if cuda and state['cuda'] is not None:
        torch.cuda.set_rng_state(state['cuda'])


class Log:
    """Rows of named values, printed and added to OUT/<name>.csv and to TensorBoard. Rows after step `start`, which a
    resumed training repeats, are dropped."""

    def __init__(self, out, start):
        self.out, self.tensorboard = out, None
        for name in ('train', 'val'):
            self.drop_after(os.path.join(out, f'{name}.csv'), start)
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.tensorboard = SummaryWriter(os.path.join(out, 'tb'), purge_step=start + 1)
        except ImportError:
            pass

    @staticmethod
    def drop_after(path, step):
        if not os.path.exists(path):
            return
        with open(path) as f:
            lines = f.readlines()
        with open(path, 'w') as f:
            f.writelines(lines[:1] + [line for line in lines[1:] if int(line.split(',')[0]) <= step])

    def row(self, name, step, values):
        path = os.path.join(self.out, f'{name}.csv')
        values = {'step': step, **values}
        new = not os.path.exists(path) or not os.path.getsize(path)
        with open(path, 'a', newline='') as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(values)
            writer.writerow([f'{v:.6g}' if isinstance(v, float) else v for v in values.values()])
        print(name, *(f'{key} {v:.4g}' if isinstance(v, float) else f'{key} {v}' for key, v in values.items()), flush=True)
        if self.tensorboard:
            for key, v in values.items():
                if key not in ('step', 'epoch'):
                    self.tensorboard.add_scalar(f'{name}/{key}', v, step)

    def close(self):
        if self.tensorboard:
            self.tensorboard.close()


class Trainer:
    def __init__(self, cfg):
        self.cfg, self.out, self.step = cfg, cfg['out'], 0
        self.process = process = Process(cfg['train']['device'])
        torch.manual_seed(cfg['train']['seed'])
        torch.set_float32_matmul_precision('high' if cfg['train']['tf32'] else 'highest')
        self.load_data()
        self.total_steps = duration_in_steps(cfg['train']['duration'], self.steps_per_epoch)
        self.lr_factor = lr_factor(cfg['schedule'], self.total_steps, self.steps_per_epoch)

        first = np.arange(min(self.batch_size, len(self.train_set)))
        self.model = build_model(cfg['model'], self.schema, str(process.device), example=collate(self.train_set, first))
        if cfg['train']['compile']:
            self.model.compile(dynamic=True)                 # in place; dynamic: every batch has its own size
        self.loss_fn = Loss(cfg['loss'] or self.model.default_loss)
        self.ddp_model = self.model                        # with several processes, wrapped to average their gradients
        if process.world_size > 1:
            unused = (getattr(self.model, 'find_unused_parameters', False)
                      or set(self.loss_fn.terms) != set(self.model.default_loss))
            self.ddp_model = DistributedDataParallel(self.model, device_ids=[process.device] if process.cuda else None,
                                                     find_unused_parameters=unused, gradient_as_bucket_view=True)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg['optim']['lr'],
                                          weight_decay=cfg['optim']['weight_decay'], fused=process.cuda)
        self.resume()
        self.log = self.start_log() if process.rank == 0 else None
        self.epoch, self.batches = None, None              # the sample indices of the current epoch

    def load_data(self):
        """This process's shards of train, and all of val, of which each process validates an equal part."""
        cfg, world_size, rank = self.cfg['data'], self.process.world_size, self.process.rank
        if not cfg['dir']:
            raise ValueError('data.dir, the directory of the dataset, is not set')
        manifest = read_manifest(cfg['dir'])
        columns, self.schema = select_features(manifest['schema'], cfg['features'])
        self.features = feature_scaling(cfg['dir'], self.schema['nodes']['joint'])
        train = manifest['splits']['train']
        self.shards = assign_shards(train, world_size)
        self.batch_size = cfg['batch_size']
        self.steps_per_epoch = min(sum(s['samples'] for s in shards) for shards in self.shards) // self.batch_size
        if self.steps_per_epoch < 1:
            raise ValueError(f'{cfg["dir"]}: {len(train)} train shards over {world_size} processes leave one with '
                             f'fewer than batch_size={self.batch_size} samples (python -m extract.dataset --runs-per-shard)')
        self.train_set = ShardSet(cfg['dir'], self.shards[rank], columns)
        self.val_set = ShardSet(cfg['dir'], manifest['splits']['val'], columns)
        self.val_idx = np.arange(rank, len(self.val_set), world_size)

    def start_log(self):
        """Write config.json. Returns the Log."""
        os.makedirs(self.out, exist_ok=True)
        derived = {'world_size': self.process.world_size, 'steps_per_epoch': self.steps_per_epoch,
                   'total_steps': self.total_steps, 'parameters': sum(p.numel() for p in self.model.parameters()),
                   'train_samples_per_rank': [sum(s['samples'] for s in shards) for shards in self.shards],
                   'val_samples': len(self.val_set), 'resumed_at': self.step}
        with open(os.path.join(self.out, 'config.json'), 'w') as f:
            json.dump({'config': self.cfg, 'derived': derived}, f, indent=1)
        print('train', json.dumps(derived), flush=True)
        return Log(self.out, self.step)

    # ------------------------------------------------------------------------------------------- checkpoints

    def resume(self):
        """Continue from the newest checkpoint, if there is one. Only the duration, the validation, the checkpoints and
        the place of the dataset may have changed."""
        checkpoint = load_checkpoint(self.out)
        if checkpoint is None:
            return
        if not self.cfg['train']['resume']:
            raise ValueError(f'{self.out} already holds a training')
        before = checkpoint['config']
        changed = [f'{section}.{key}' for section in ('data', 'model', 'optim', 'schedule')
                   for key in {**before[section], **self.cfg[section]}
                   if before[section].get(key) != self.cfg[section].get(key)
                   and (section, key) not in (('data', 'dir'), ('data', 'val_batch_size'))]
        changed += ['loss'] if before['loss'] != self.cfg['loss'] else []
        changed += ['the number of processes'] if len(checkpoint['rng']) != self.process.world_size else []
        changed += ['the shards'] if checkpoint['steps_per_epoch'] != self.steps_per_epoch else []
        if changed:
            raise ValueError(f'{self.out} holds a training that differs in {", ".join(changed)}: choose another out')
        if checkpoint['step'] > self.total_steps:
            raise ValueError(f'{self.out} is at step {checkpoint["step"]}, past train.duration '
                             f'({self.total_steps} steps)')
        self.model.load_state_dict(checkpoint['model'])
        self.optimizer.load_state_dict(checkpoint['optim'])
        self.step = checkpoint['step']
        set_rng_state(checkpoint['rng'][self.process.rank], self.process.cuda)

    def save(self):
        rng = self.process.gather(rng_state(self.process.cuda))
        if self.process.rank == 0:
            state = {'model': self.model.state_dict(), 'optim': self.optimizer.state_dict(), 'step': self.step,
                     'steps_per_epoch': self.steps_per_epoch, 'config': self.cfg, 'schema': self.schema,
                     'features': self.features, 'rng': rng}
            save_checkpoint(self.out, self.step, state, self.cfg['train']['keep_ckpts'])

    # --------------------------------------------------------------------------------------------- the loop

    def next_batch(self):
        epoch, i = divmod(self.step, self.steps_per_epoch)
        if epoch != self.epoch:
            self.epoch = epoch
            self.batches = epoch_batches(len(self.train_set), self.batch_size, self.steps_per_epoch,
                                         self.cfg['train']['seed'], epoch, self.process.rank)
        return collate(self.train_set, self.batches[i]).to(self.process.device)

    def train_step(self):
        """One update. Returns the loss and its terms, on the device."""
        batch = self.next_batch()
        loss, terms = self.loss_fn(self.ddp_model(batch), batch)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.param_groups[0]['lr'] = self.cfg['optim']['lr'] * self.lr_factor(self.step)
        self.optimizer.step()
        self.step += 1
        return torch.stack([loss, *terms.values()]).detach().double()

    def validate(self):
        if not len(self.val_set):
            return
        result = validate(self.model, self.val_set, self.val_idx, self.loss_fn, self.process,
                          self.cfg['data']['val_batch_size'])
        if self.log:
            self.log.row('val', self.step, {'epoch': self.step / self.steps_per_epoch, **result})
        self.model.train()

    def log_train(self, sums, n, seconds):
        """Log the means over the last n steps; sums: the loss and its terms over them and over the processes."""
        if self.log:
            samples = n * self.batch_size * self.process.world_size
            means = (sums / (n * self.process.world_size)).tolist()
            self.log.row('train', self.step, {
                'epoch': self.step / self.steps_per_epoch, 'lr': self.optimizer.param_groups[0]['lr'],
                **dict(zip(['loss', *self.loss_fn.terms], means)),
                'ms_per_step': 1000 * seconds / n, 'samples_per_s': samples / seconds})

    def run(self):
        """Train to the end, or to the next log step after SIGTERM or SIGUSR1. Returns the step reached."""
        signals = []
        for s in (signal.SIGTERM, signal.SIGUSR1):
            signal.signal(s, lambda *_: signals.append(1))
        train, total_steps = self.cfg['train'], self.total_steps
        val_every, ckpt_every = (duration_in_steps(train[key], self.steps_per_epoch)
                                 for key in ('val_every', 'ckpt_every'))
        self.model.train()
        stop, sums, n, seconds, start = False, 0, 0, 0.0, time.perf_counter()
        while self.step < total_steps and not stop:
            sums, n = sums + self.train_step(), n + 1
            log, val, ckpt = (self.step % every == 0 or self.step == total_steps
                              for every in (train['log_every'], val_every, ckpt_every))
            if log:
                stop = bool(self.process.sum([len(signals)]) > 0)          # all processes stop at the same step
                sums = self.process.sum(sums)
            if not (log or val or ckpt):
                continue
            seconds += time.perf_counter() - start         # validation and checkpoints are not timed
            if log:
                self.log_train(sums, n, seconds)
                sums, n, seconds = 0, 0, 0.0
            if ckpt or stop:
                self.save()
            if val:
                self.validate()
            start = time.perf_counter()
        if self.process.rank == 0 and self.step == total_steps:
            weights = self.model.export() if hasattr(self.model, 'export') else self.model.state_dict()
            write_atomic(os.path.join(self.out, 'model.pt'), lambda path: torch.save(weights, path))
        if self.log:
            self.log.close()
        self.process.close()
        return self.step


def train(cfg):
    return Trainer(cfg).run()

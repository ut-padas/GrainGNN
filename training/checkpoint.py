"""The checkpoints of a training in OUT: OUT/ckpt/<step>.pt, and OUT/ckpt/last, which names the newest."""
import os
import torch


def write_atomic(path, write):
    """Write the file at `path` with write(temporary path), so that it is never there in part."""
    write(f'{path}.tmp')
    os.replace(f'{path}.tmp', path)


def save_checkpoint(out, step, state, keep):
    """Write the checkpoint of `step` and remove all but the newest `keep`."""
    folder, name = os.path.join(out, 'ckpt'), f'{step:08d}.pt'

    def write_name(path):
        with open(path, 'w') as f:
            f.write(name)

    os.makedirs(folder, exist_ok=True)
    write_atomic(os.path.join(folder, name), lambda path: torch.save(state, path))
    write_atomic(os.path.join(folder, 'last'), write_name)
    for old in sorted(file for file in os.listdir(folder) if file.endswith('.pt'))[:-max(keep, 1)]:
        os.remove(os.path.join(folder, old))


def load_checkpoint(out):
    """The newest checkpoint of the training in `out`, on the CPU; None when there is none."""
    folder = os.path.join(out, 'ckpt')
    if not os.path.exists(os.path.join(folder, 'last')):
        return None
    with open(os.path.join(folder, 'last')) as f:
        return torch.load(os.path.join(folder, f.read().strip()), map_location='cpu', weights_only=False)

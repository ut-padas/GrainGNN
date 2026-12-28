"""The process of a training: alone, or one per GPU under torchrun."""
import os
import torch
import torch.distributed as dist


def pick_device(name):
    """'cuda' or 'cpu'; 'auto' is cuda when there is one."""
    return ('cuda' if torch.cuda.is_available() else 'cpu') if name == 'auto' else name


class Process:
    def __init__(self, device='auto'):
        self.world_size, self.rank = int(os.environ.get('WORLD_SIZE', 1)), int(os.environ.get('RANK', 0))
        self.cuda = pick_device(device) == 'cuda'
        self.device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', 0))) if self.cuda else torch.device('cpu')
        if self.cuda:
            torch.cuda.set_device(self.device)
        if self.world_size > 1:
            if self.cuda:
                dist.init_process_group('nccl', device_id=self.device)
            else:
                dist.init_process_group('gloo')

    def sum(self, values):
        """`values` summed over the processes, float64."""
        total = torch.as_tensor(values, dtype=torch.float64, device=self.device)
        if self.world_size > 1:
            dist.all_reduce(total)
        return total

    def gather(self, obj):
        """[obj of every process]"""
        if self.world_size == 1:
            return [obj]
        objs = [None] * self.world_size
        dist.all_gather_object(objs, obj)
        return objs

    def close(self):
        if self.world_size > 1:
            dist.destroy_process_group()

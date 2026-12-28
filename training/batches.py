"""Batches from a ShardSet: the samples' nodes and edges one after the other, as PyG batches them."""
from dataclasses import dataclass, fields
import numpy as np
import torch
from extract.shards import edge_type


@dataclass
class Batch:
    x: dict                    # node type -> (N, F) features
    edge_index: dict           # (src, rel, dst) -> (2, E) long
    edge_attr: dict            # (src, rel, dst) -> (E, 1)
    y: dict                    # target -> float or long
    mask: dict                 # target -> float, 1 where the target counts
    num_graphs: int

    def to(self, device):
        moved = {f.name: {key: a.to(device) for key, a in getattr(self, f.name).items()}
                 for f in fields(self) if f.name != 'num_graphs'}
        return Batch(**moved, num_graphs=self.num_graphs)


def shifted_edges(data, name, idx, first_node):
    """(2, E) long: the edge_index field `name` of samples idx, its ends shifted to the nodes of the batch.
    first_node: node type -> (B,) first node of each sample in the batch."""
    src, _, dst = edge_type(name.split('.', 1)[1])
    parts = [data.field(name, i) for i in idx]
    ends = np.concatenate(parts).astype(np.int64)
    length = data.length[name][idx]
    ends += np.repeat(np.stack([first_node[src], first_node[dst]], axis=1), length, axis=0)
    return torch.from_numpy(ends).T.contiguous()


def collate(data, idx):
    """The Batch of samples idx of a ShardSet."""
    idx = np.asarray(idx)
    batch = Batch(*({} for _ in range(5)), num_graphs=len(idx))
    first_node = {}
    for name in data.fields:
        if name.startswith('x.'):
            node, count = name[2:], data.length[name][idx]
            first_node[node] = np.cumsum(count) - count
    for name in data.fields:
        kind, key = name.split('.', 1)
        if kind == 'meta':
            continue
        if kind == 'edge_index':
            batch.edge_index[edge_type(key)] = shifted_edges(data, name, idx, first_node)
            continue
        a = torch.from_numpy(np.concatenate([data.field(name, i) for i in idx]))
        if kind == 'edge_attr':
            batch.edge_attr[edge_type(key)] = a
        elif kind == 'mask':
            batch.mask[key] = a.float()
        elif kind == 'x':
            batch.x[key] = a
        else:
            batch.y[key] = a if a.is_floating_point() else a.long()
    return batch


def epoch_batches(n, batch_size, steps, seed, epoch, rank):
    """(steps, batch_size) sample indices: the batches of one rank in one epoch, no sample twice."""
    order = np.random.default_rng([seed, epoch, rank]).permutation(n)
    return order[:steps * batch_size].reshape(steps, batch_size)

"""The LSTM cell of GrainGNN (heteropgclstm.HeteroPGCLSTM) with its four gate convolutions computed as one.

The weights of the four periodGATconv.PeriodConvs are stacked; each gate keeps its own attention. The outputs are
those of the original cell, with about a quarter of the kernels. to_fused and from_fused convert state dicts.
"""
import math
import re
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import HeteroConv
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.dense.linear import Linear
from torch_geometric.nn.inits import glorot
from torch_geometric.utils import softmax

GATES = 'ifco'                 # input, forget, cell, output: the order in the stacked weights


class FusedPeriodConv(MessagePassing):
    """`gates` PeriodConvs of one head: (N, gates * out_channels), the outputs side by side."""

    def __init__(self, in_channels, out_channels, gates=len(GATES), bias=True):
        super().__init__(aggr='add', node_dim=0)
        source, target = in_channels
        self.gates, self.channels, width = gates, out_channels, gates * out_channels
        self.lin_query, self.lin_key, self.lin_value = Linear(target, width), Linear(source, width), Linear(source, width)
        self.lin_edge = Linear(1, width, bias=False)
        self.lin_skip = Linear(target, width, bias=bias)
        self.l2_weight = nn.Parameter(torch.empty(gates, out_channels, out_channels))
        self.l2_bias = nn.Parameter(torch.empty(gates, out_channels)) if bias else None
        for weight in self.l2_weight:                      # as a Linear(out_channels, out_channels) per gate
            nn.init.kaiming_uniform_(weight, a=math.sqrt(5))
        if bias:
            nn.init.uniform_(self.l2_bias, -1 / math.sqrt(out_channels), 1 / math.sqrt(out_channels))

    def forward(self, x, edge_index, edge_attr):
        if isinstance(x, torch.Tensor):                    # source and target of the same node type
            x = (x, x)
        out = self.propagate(edge_index, x=x, edge_attr=edge_attr, size=None)
        return out.flatten(1) + self.lin_skip(x[1])

    def per_gate(self, a):
        return a.view(-1, self.gates, self.channels)

    def message(self, x_j, x_i, edge_attr, index, ptr, size_i):
        offset = x_j[:, :3] - x_i[:, :3]                   # to the nearest periodic image, as PeriodConv
        offset = offset - offset.round().clamp(-1, 1)
        x_j = torch.cat([offset, x_j[:, 3:]], dim=1)
        edge = self.per_gate(self.lin_edge(edge_attr))
        query, key = self.per_gate(self.lin_query(x_i)), self.per_gate(self.lin_key(x_j)) + edge
        value = torch.einsum('egc,gdc->egd', F.relu(self.per_gate(self.lin_value(x_j))), self.l2_weight)
        if self.l2_bias is not None:
            value = value + self.l2_bias
        attention = softmax((query * key).sum(dim=-1) / math.sqrt(self.channels), index, ptr, size_i)
        return (value + edge) * attention.unsqueeze(-1)


class FusedPGCLSTM(nn.Module):
    """HeteroPGCLSTM, called the same way."""

    def __init__(self, in_channels_dict, out_channels, metadata, bias=True, device='cpu'):
        super().__init__()
        self.out_channels, self.device = out_channels, device
        width = {node: channels + out_channels for node, channels in in_channels_dict.items()}
        self.conv = HeteroConv({edge: FusedPeriodConv((width[edge[0]], width[edge[2]]), out_channels, bias=bias)
                                for edge in metadata[1]})
        self.b = nn.ParameterDict({node: nn.Parameter(torch.empty(1, len(GATES) * out_channels))
                                   for node in in_channels_dict})
        for b in self.b.values():
            for gate in b.data.chunk(len(GATES), dim=1):
                glorot(gate)

    def _set_hidden_state(self, x_dict, state):            # models.py calls it by this name
        if state is not None:
            return state
        return {node: torch.zeros(len(x), self.out_channels, device=self.device) for node, x in x_dict.items()}

    def forward(self, x_dict, edge_index_dict, edge_attr=None, h_dict=None, c_dict=None):
        h_dict, c_dict = self._set_hidden_state(x_dict, h_dict), self._set_hidden_state(x_dict, c_dict)
        gates = self.conv({node: torch.cat([x, h_dict[node]], dim=1) for node, x in x_dict.items()}, edge_index_dict,
                          edge_attr_dict=edge_attr)
        h_new, c_new = {}, {}
        for node in x_dict:
            i, f, c, o = (gates[node] + self.b[node]).chunk(len(GATES), dim=1)
            c_new[node] = torch.sigmoid(f) * c_dict[node] + torch.sigmoid(i) * torch.tanh(c)
            h_new[node] = torch.sigmoid(o) * torch.tanh(c_new[node])
        return h_new, c_new


def fuse(net):
    """`net`, a model of models.py, with the cells of its encoder and decoder fused and newly initialized."""
    for stack in (net.gclstm_encoder, net.gclstm_decoder):
        cell = stack.cell_list[0]
        stack.cell_list[0] = FusedPGCLSTM(cell.in_channels_dict, cell.out_channels, cell.metadata, cell.bias, cell.device)
    return net


LINEAR = 'lin_query|lin_key|lin_value|lin_edge|lin_skip'
GATE_WEIGHT = re.compile(rf'(.*)\.conv_([{GATES}])\.convs\.(.+)\.({LINEAR}|lin_l2)\.(weight|bias)')
GATE_BIAS = re.compile(rf'(.*)\.b_([{GATES}])\.(\w+)')
FUSED_LINEAR = re.compile(rf'(.*)\.conv\.convs\.(.+)\.({LINEAR})\.(weight|bias)')
FUSED_L2 = re.compile(r'(.*)\.conv\.convs\.(.+)\.l2_(weight|bias)')
FUSED_BIAS = re.compile(r'(.*)\.b\.(\w+)')


def to_fused(state):
    """The state dict of a model of models.py for its fused form."""
    out, linear, l2, bias = {}, {}, {}, {}                 # fused name -> {gate: weight}
    for name, a in state.items():
        if m := GATE_WEIGHT.fullmatch(name):
            cell, gate, edge, layer, kind = m.groups()
            if layer == 'lin_l2':
                l2.setdefault(f'{cell}.conv.convs.{edge}.l2_{kind}', {})[gate] = a
            else:
                linear.setdefault(f'{cell}.conv.convs.{edge}.{layer}.{kind}', {})[gate] = a
        elif m := GATE_BIAS.fullmatch(name):
            cell, gate, node = m.groups()
            bias.setdefault(f'{cell}.b.{node}', {})[gate] = a
        else:
            out[name] = a
    out.update({name: torch.cat([a[gate] for gate in GATES], dim=0) for name, a in linear.items()})
    out.update({name: torch.stack([a[gate] for gate in GATES]) for name, a in l2.items()})
    out.update({name: torch.cat([a[gate] for gate in GATES], dim=1) for name, a in bias.items()})
    return out


def from_fused(state):
    """The inverse of to_fused; names of the original cells are kept."""
    out = {}
    for name, a in state.items():
        if m := FUSED_LINEAR.fullmatch(name):
            cell, edge, layer, kind = m.groups()
            names, parts = f'{cell}.conv_{{}}.convs.{edge}.{layer}.{kind}', a.chunk(len(GATES), dim=0)
        elif m := FUSED_L2.fullmatch(name):
            cell, edge, kind = m.groups()
            names, parts = f'{cell}.conv_{{}}.convs.{edge}.lin_l2.{kind}', a.unbind(0)
        elif m := FUSED_BIAS.fullmatch(name):
            cell, node = m.groups()
            names, parts = f'{cell}.b_{{}}.{node}', a.chunk(len(GATES), dim=1)
        else:
            out[name] = a
            continue
        out.update({names.format(gate): part.clone() for gate, part in zip(GATES, parts)})
    return out

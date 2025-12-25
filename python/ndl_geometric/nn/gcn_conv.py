from typing import Optional, Tuple, List
import sys

from ndl_geometric.ops import *
from needle.autograd import Tensor
from needle.ops import *
import needle as ndl
from ndl_geometric.nn.message_passing import MessagePassing
import needle.nn as nn
import math


class GCNConv(MessagePassing):
    def __init__(self, in_channels, out_channels, device=ndl.cpu()):
        super().__init__(["sum"], {})
        self.lin = nn.Linear(in_channels, out_channels,
                             bias=False, device=device)
        self.bias = nn.Parameter(
            transpose(init.kaiming_uniform(out_channels, 1)), device=device)

    def forward(self, x, edge_index, degree=None):
        assert degree != None  # degree is precomputed to avoid needless tensor overhead
        row, col = split(edge_index, 0)
        # norm = multi_index(degree, row) * multi_index(degree, col) # gather is superior thank you
        norm = gather(degree, row) * gather(degree, col)
        x = self.lin(x)
        out = self.propagate(edge_index, x=x, norm=norm)

        out = out + broadcast_to(self.bias, out.shape)

        return out

    def message(self, x_j, norm, **kwargs):
        # Step 4: Normalize node features.
        s = norm.shape
        return broadcast_to(reshape(norm, (*s, 1)), x_j.shape) * x_j

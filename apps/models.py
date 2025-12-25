import sys
sys.path.append('./python')
import needle as ndl
import needle.nn as nn
if 0: from ..python.needle import nn # typing
import math
import numpy as np
np.random.seed(0)

from ndl_geometric.data import *
from ndl_geometric.nn import *

class GraphModel(nn.Module):
    def __init__(self, embedding_size, hidden_size, num_layers=4,
                device=None, dtype="float32"):
        self.embedding_size = embedding_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.device = device
        self.dtype = dtype

        # model
        self.embedding = nn.Embedding(5, embedding_size)
        self.layer_list = [GCNConv(embedding_size, hidden_size)]
        for _ in range(num_layers):
            self.layer_list.append(GCNConv(hidden_size, hidden_size))
            self.layer_list.append(nn.Linear(hidden_size, hidden_size * 2))
            self.layer_list.append(nn.Linear(hidden_size * 2, hidden_size))
        self.layer_list.append(nn.Linear(hidden_size, 1))

    def forward(self, batch):
        x = self.embedding(batch.numbers)
        x = self.layer_list[0](x, batch.edge_index, batch.degree)
        for i in range(self.num_layers):
            x = self.layer_list[1 + i * 3](x, batch.edge_index, batch.degree)
            x = self.layer_list[1 + i * 3 + 1](x)
            x = self.layer_list[1 + i * 3 + 2](x)
        x = self.layer_list[-1](x)
        # this is a bunch of "atomic" energies, ie node level single scalar values, which need to be
        # added up toget the molecular energy
        batch_size = batch.ptr.shape[0] - 1
        ptrs = batch.ptr.realize_cached_data()
        energies = []
        for i in range(batch_size): 
            start_idx, end_idx = int(item(ptrs[i])), int(item(ptrs[i+1]))
            indices = Tensor(np.array(list(range(start_idx, end_idx))), device=self.device)
            energies.append(ndl.summation(gather(x, indices)))
        return ndl.ops.stack(energies, 0)

from typing import Optional, Tuple, List
from needle.autograd import Tensor
from needle.ops import *
from ndl_geometric.ops.ops_pool import *
# from needle.ops.ops_mathematic import *
from needle.nn.nn_basic import Parameter, Module


def moveaxis(x: Tensor, source: int, target: int) -> Tensor:
    ndim = len(x.shape)
    src = source if source >= 0 else ndim + source
    tgt = target if target >= 0 else ndim + target

    if src == tgt:
        return x
    if src < tgt:
        for i in range(src, tgt):
            x = transpose(x, (i, i + 1))
    else:
        for i in range(src, tgt, -1):
            x = transpose(x, (i - 1, i))

    return x


class MessagePassing(Module):
    '''
    aggr: List of ('mean', 'sum', 'min', 'max', 'softmax')
    aggr_kwargs: {'tau': 1.0} for 'softmax' aggr, None otherwise
    flow: 1 of ('source_to_target', 'target_to_source')
    node_dim: dimension corresponding to nodes in data (typically [N, F])
    decomposed_layers: optimization (not implemented here)
    '''

    def __init__(self, aggr: List[str], aggr_kwargs: Optional[dict], flow: str = 'source_to_target', node_dim: int = -2):
        assert len(aggr) >= 1
        for a in aggr:
            assert a in ('mean', 'sum', 'min', 'max', 'softmax')
        assert flow in ('source_to_target', 'target_to_source')

        self.aggr = aggr
        self.aggr_kwargs = aggr_kwargs
        self.flow = flow
        self.node_dim = node_dim

    ### Might need to override ###
    # Override if implementing GCN, GAT, or GIN
    def reset_parameters(self):
        pass

    # Override if implementing GAT, default for GCN or GIN
    def message(self, x_j: Tensor, **kwargs) -> Tensor:
        return x_j

    # Override if implementing GIN, default for GCN or GAT
    def update(self, inputs: Tensor) -> Tensor:
        return inputs

    # Can override with adding layers before propagation, adding biases/residuals, or doing edge updates
    # TODO: maybe allow for accepting Data class along with (x, edge_index, size)
    def forward(self, x: Tensor, edge_index: Tensor, size: Optional[Tuple[int, int]] = None, **kwargs):
        return self.propagate(x=x, edge_index=edge_index, size=size, **kwargs)

    ### Should not need to override ###
    def _move_node_dim_first(self, x: Tensor) -> Tensor:
        if self.node_dim == 0:
            return x

        nd = self.node_dim
        if nd < 0:
            nd = len(x.shape) + nd
        return moveaxis(x, nd, 0)

    def _move_node_dim_back(self, x: Tensor, original_ndim: int) -> Tensor:
        if self.node_dim == 0:
            return x

        nd = self.node_dim
        if nd < 0:
            nd = original_ndim + nd
        return moveaxis(x, 0, nd)

    def _get_flow_indices(self, edge_index: Tensor) -> Tuple[Tensor, Tensor]:
        ei = edge_index.realize_cached_data()
        E = edge_index.shape[1]

        if self.flow == 'source_to_target':
            srcs = ei[0, :]
            tgts = ei[1, :]
        elif self.flow == 'target_to_source':
            srcs = ei[1, :]
            tgts = ei[0, :]
        else:
            raise ValueError(f'Invalid flow direction: {self.flow}')
        srcs = Tensor(srcs.compact(), device=srcs.device,
                      dtype=srcs.dtype)  # SHENG: added this
        tgts = Tensor(tgts.compact(), device=tgts.device, dtype=tgts.dtype)
        return Tensor(srcs.reshape((E,))), Tensor(tgts.reshape((E,)))

    # TODO: maybe allow for accepting Data class along with (x, edge_index, size)
    def propagate(self, edge_index: Tensor, x: Tensor, size: Optional[Tuple[int, int]] = None, **kwargs) -> Tensor:
        '''
        Message passing algorithm:
        1) Build per-edge messages via self.message(...)
        2) Aggregate messages per target node via self.aggregate(...)
        3) Update node embeddings via self.update(...)
        '''
        assert edge_index.shape[0] == 2  # edge_index: [2, E]

        # Get list of source and target node indices based on flow direction
        srcs, tgts = self._get_flow_indices(edge_index)  # srcs, targets: [E,]
        x_new = self._move_node_dim_first(x)
        original_ndim = len(x.shape)

        # x_j, x_i: [E, F]
        x_j = gather(x_new, srcs)  # Source node features for each edge
        x_i = gather(x_new, tgts)  # Target node features for each edge

        # 1) Compute messages
        messages = self.message(
            x_j=x_j, x_i=x_i, edge_index=edge_index, size=size, **kwargs)

        # 2) Aggregate messages
        # size: [num_source, num_target]
        dim_size = size[1] if size is not None else None
        out = self.aggregate(
            inputs=messages, index=tgts, dim_size=dim_size)

        # 3) Update node embeddings
        out = self._move_node_dim_back(out, original_ndim)
        out = self.update(out)
        return out

    def edge_updater(self, edge_index: Tensor, x: Tensor, size: Optional[Tuple[int, int]], **kwargs) -> Tensor:
        assert edge_index.shape[0] == 2

        srcs, tgts = self._get_flow_indices(edge_index)
        x_new = self._move_node_dim_first(x)

        x_j = gather(x_new, srcs)
        x_i = gather(x_new, tgts)

        edge_values = self.message(
            x_j=x_j, x_i=x_i, edge_index=edge_index, size=size, **kwargs)
        return edge_values

    def _aggregate_case(self, inputs: Tensor, index: Tensor, dim_size: int, aggr: str) -> Tensor:
        match aggr:
            case 'mean':
                return pool_mean(inputs, index, dim_size)
            case 'sum':
                return pool_sum(inputs, index, dim_size)
            case 'min':
                return pool_min(inputs, index, dim_size)
            case 'max':
                return pool_max(inputs, index, dim_size)
            case 'softmax':
                if self.aggr_kwargs is None:
                    return pool_softmax(inputs, index, dim_size)

                tau = self.aggr_kwargs.get('tau')
                return pool_softmax(inputs, index, dim_size, tau)
            case _:
                raise ValueError(f'Invalid aggregation method: {aggr}')

    def _aggregate_multi(self, inputs: Tensor, index: Tensor, dim_size: int) -> Tensor:
        outs = [self._aggregate_case(inputs, index, dim_size, a)
                for a in self.aggr]

        base_shape = outs[0].shape
        assert all(o.shape == base_shape for o in outs)
        assert len(base_shape) == 2
        assert base_shape[0] == dim_size

        N, F = base_shape
        K = len(outs)

        stacked = stack(tuple(outs), axis=1)  # (N, K, F)
        return stacked.reshape((N, K * F))

    def aggregate(self, inputs: Tensor, index: Tensor, dim_size: Optional[int]) -> Tensor:
        '''
        inputs: shape [E, F], source node messages
        index: shape [E,], target node indices
        '''
        if dim_size is None and index.shape[0] == 0:
            return inputs  # No edges => no messages
        if dim_size is None:
            '''If index has indices like [2, 0, 4, 1], then we know that we have 
            at least 5 (4+1) nodes. We assume the largest node idx is in index'''
            idx_arr = index.realize_cached_data().numpy()
            dim_size = int(idx_arr.max()) + 1

        if len(self.aggr) > 1:
            return self._aggregate_multi(inputs, index, dim_size)

        return self._aggregate_case(inputs, index, dim_size, self.aggr[0])

from ..ops import *
from .data import Data
from typing import Iterable
from collections import defaultdict
from typing import Any
import needle as ndl
from typing import overload

class Batch(Data):
    """Batched collection of `ndl_geometric.Data` objects, inspired by `torch_geometric.data.Batch`.

    The `ndl_geometric.Batch` object organizes attributes into three namespaces:

    - `node_attrs`: Node-level attributes.
    - `graph_attrs`: Graph-level attributes.
    - `edge_attrs`: Edge-level attributes.

    Attribute assignment uses shape inference, so `batch.foo = tensor` will place `foo` into the 
    appropriate namespace if it isn't already defined, and running `batch.foo` will automatically 
    extract the attribute from the appropriate namespace.

    Attributes:
        node_attrs (dict[str, ndl.Tensor]): Mapping of node-level attributes; the first 
            dimension of each tensor must match `num_nodes`.
        graph_attrs (dict[str, ndl.Tensor | list[Any]]): Mapping of graph-level attributes.
        edge_attrs (dict[str, ndl.Tensor]): Mapping of edge-level attributes; the first 
            dimension of each tensor must match `num_edges`.
        edge_index (ndl.Tensor, optional): Edge connectivity tensor with shape `[2, num_edges]`.
        batch (Tensor, optional): Node-to-graph assignment vector of length `total_nodes` where 
            `batch[i]` indicates the graph index for node `i`.
        edge_batch (Tensor, optional): Edge-to-graph assignment vector of length `total_edges` where 
            `edge_batch[i]` indicates the graph index for edge `i`.
        ptr (Tensor, optional): Graph-to-node assignment vector of length `num_graphs + 1` where
            `ptr[i]:ptr[i+1]` indicates the range of node indices for graph `i`.
        edge_ptr (Tensor, optional): Graph-to-node assignment vector of length `num_graphs + 1` where
            `edge_ptr[i]:edge_ptr[i+1]` indicates the range of edge indices for graph `i`.
    """
    node_attrs: dict[str, Tensor]
    graph_attrs: dict[str, Tensor | list[Any]] # type: ignore[override]
    edge_attrs: dict[str, Tensor]
    edge_index: Tensor | None
    batch: Tensor | None
    edge_batch: Tensor | None
    ptr: Tensor | None
    edge_ptr: Tensor | None

    def __init__(self): 
        """Create an empty `ndl_geometric.Batch`.

        Note:
            Prefer constructing a `ndl_geometric.Batch` using `ndl_geometric.from_data_list`.
        """
        super().__init__()  # only allow batch creation through `from_data_list`
        object.__setattr__(self, 'edge_index', None)
        object.__setattr__(self, 'batch', None)
        object.__setattr__(self, 'edge_batch', None)
        object.__setattr__(self, 'ptr', None)
        object.__setattr__(self, 'edge_ptr', None)

    @classmethod
    def from_data_list(cls, data_list: Iterable[Data]) -> 'Batch':
        """Construct a `ndl_geometric.Batch` from an iterable of `ndl_geometric.Data` objects.

        Args:
            data_list (Iterable[ndl_geometric.Data]): Iterable (e.g., list) of `ndl_geometric.Data` 
                objects to batch. All `ndl_geometric.Data` objects must have the same attributes and 
                device.

        Returns:
            Batch: A `ndl_geometric.Batch` object containing concatenated attributes and helper tensors.
        """
        node_attrs, graph_attrs, edge_attrs = defaultdict(list), defaultdict(list), defaultdict(list)
        node_counts, batch_indices = [], []
        edge_indices, edge_counts, edge_batch_indices = [], [], []
        device: ndl.Device = None # type: ignore
        for i, data in enumerate(data_list):
            if device is None: device = data.device
            elif device != data.device: raise ValueError("All data must be on the same device")
            for key, value in data.node_attrs.items(): node_attrs[key].append(value)
            for key, value in data.graph_attrs.items(): graph_attrs[key].append(value)
            for key, value in data.edge_attrs.items(): edge_attrs[key].append(value)
            node_counts.append(data.num_nodes)
            if node_counts[i] > 0:
                batch_indices.append(init.constant(node_counts[i], c=i, device=device)) # dtype=int not supported
            
            if data.edge_index is None: continue
            edge_indices.append(data.edge_index)
            edge_counts.append(data.num_edges)
            if edge_counts[i] > 0:
                edge_batch_indices.append(init.constant(edge_counts[i], c=i, device=device)) # dtype=int not supported
        
        if device is None: device = ndl.cpu() # default to needle cpu

        ptr = device.empty((len(node_counts) + 1,)) # type: ignore
        edge_ptr = device.empty((len(edge_counts) + 1,)) # type: ignore
        ptr[0] = 0
        edge_ptr[0] = 0
        for i in range(len(node_counts)): ptr[i + 1] = ptr[i] + node_counts[i]
        for i in range(len(edge_counts)): edge_ptr[i + 1] = edge_ptr[i] + edge_counts[i]

        edge_index = None
        if len(edge_indices) > 0:
            # can't vectorize because of ndl limitations
            for i in range(len(edge_indices)): 
                edge_indices[i] += ptr[i].broadcast_to(edge_indices[i].shape)
            edge_index = concat(edge_indices, 1)
            
        batch = Batch()
        batch.node_attrs = dict()
        batch.graph_attrs = dict()
        batch.edge_attrs = dict()
        for key, values in node_attrs.items(): batch.node_attrs[key] = concat(values, 0)
        for key, values in graph_attrs.items(): batch.graph_attrs[key] = ndl.stack(values, 0) if isinstance(values[0], Tensor) else values
        for key, values in edge_attrs.items(): batch.edge_attrs[key] = concat(values, 0)
        batch.edge_index = edge_index
        if len(batch_indices) > 0:
            batch.batch = concat(batch_indices, 0)
            batch.ptr = ndl.Tensor(ptr)
        if len(edge_batch_indices) > 0:
            batch.edge_batch = concat(edge_batch_indices, 0)
            batch.edge_ptr = ndl.Tensor(edge_ptr)
        
        return batch
    
    def to(self, device: ndl.Device):
        """Move all stored `ndl.Tensor`s to a target `ndl.Device`.

        Args:
            device (ndl.Device): Target device to move all tensors to.
        """
        for key, value in self.node_attrs.items(): 
            if isinstance(value, Tensor): self.node_attrs[key] = Tensor(value, device=device)
        for key, value in self.graph_attrs.items(): 
            if isinstance(value, Tensor): self.graph_attrs[key] = Tensor(value, device=device)
        for key, value in self.edge_attrs.items(): 
            if isinstance(value, Tensor): self.edge_attrs[key] = Tensor(value, device=device)
        if isinstance(self.edge_index, Tensor): self.edge_index = Tensor(self.edge_index, device=device)
        if isinstance(self.batch, Tensor): self.batch = Tensor(self.batch, device=device)
        if isinstance(self.edge_batch, Tensor): self.edge_batch = Tensor(self.edge_batch, device=device)
        if isinstance(self.ptr, Tensor): self.ptr = Tensor(self.ptr, device=device)
        if isinstance(self.edge_ptr, Tensor): self.edge_ptr = Tensor(self.edge_ptr, device=device)

    def get_example(self, index: int) -> Data:
        """Reconstruct the original `ndl_geometric.Data` object at the given index.

        The `ndl_geometric.Batch` must have been created from `ndl_geometric.from_data_list`.

        Args:
            index (int): Index of the original `ndl_geometric.Data` object to retrieve.

        Returns:
            ndl_geometric.Data: Reconstructed `ndl_geometric.Data` object corresponding to the index.
        """
        if index < 0 or index >= self.num_graphs: raise IndexError("Batch index out of range")

        graph_attrs = {key: get_slice(value, index).reshape(value.shape[1:]) if isinstance(value, Tensor) else value[index] for key, value in self.graph_attrs.items()}

        if self.ptr is None: return Data(graph_attrs=graph_attrs)

        node_slice = slice(int(item(get_slice(self.ptr, index))), int(item(get_slice(self.ptr, index + 1))))
        node_attrs = {key: get_slice(value, node_slice) for key, value in self.node_attrs.items()}
        
        if self.edge_index is None or self.edge_ptr is None:
            return Data(node_attrs=node_attrs, graph_attrs=graph_attrs)
                
        edge_slice = slice(int(item(get_slice(self.edge_ptr, index))), int(item(get_slice(self.edge_ptr, index + 1))))
        edge_attrs = {key: get_slice(value, edge_slice) for key, value in self.edge_attrs.items()}
        edge_index = get_slice(self.edge_index, (slice(None), edge_slice)) - int(item(get_slice(self.ptr, index)))

        return Data(edge_index=edge_index,
                    node_attrs=node_attrs,
                    graph_attrs=graph_attrs,
                    edge_attrs=edge_attrs)

    @overload
    def __getitem__(self, index: int) -> Data:
        """Reconstruct the original `ndl_geometric.Data` object at the given index.

        The `ndl_geometric.Batch` must have been created from `ndl_geometric.from_data_list`.

        Args:
            index (int): Index of the original `ndl_geometric.Data` object to retrieve.

        Returns:
            ndl_geometric.Data: Reconstructed `ndl_geometric.Data` object corresponding to the index.
        """

    @overload
    def __getitem__(self, index: str) -> Tensor | list[Any]: 
        """Retrieve the corresponding attribute from node/edge/graph maps.

        Args:
            index (str): Attribute name to retrieve.

        Returns:
            Tensor or list[Any]: The stored attribute value. 
        """

    @overload
    def __getitem__(self, index: Iterable[int]) -> list[Data]: 
        """Retrieve multiple `ndl_geometric.Data` objects at the given indices.

        The `ndl_geometric.Batch` must have been created from `ndl_geometric.from_data_list`.

        Args:
            index (int): Index of the original `ndl_geometric.Data` object to retrieve.

        Returns:
            ndl_geometric.Data: Reconstructed `ndl_geometric.Data` object corresponding to the index.
        """

    def __getitem__(self, index: int | str | Iterable[int]) -> Data | Tensor | list[Any] | list[Data]:
        if isinstance(index, int): return self.get_example(index)
        if isinstance(index, str): return getattr(self, index)
        if isinstance(index, Iterable): return [self.get_example(i) for i in index]
        raise IndexError("Invalid index")

    def to_data_list(self) -> list[Data]:
        """Reconstruct the list of `ndl_geometric.Data` objects from the `ndl_geometric.Batch`.

        Returns:
            list[ndl_geometric.Data]: List of `ndl_geometric.Data` objects reconstructed from the batch.
        """
        return [self.get_example(i) for i in range(self.num_graphs)]

    @property
    def num_graphs(self) -> int:
        """Number of graphs contained in the batch.

        Returns:
            int: Number of graphs inferred from `batch` if it exists, or the first graph-level value
                if it doesn't.
        """
        if self.batch is not None: return self.batch.shape[0]
        if len(self.graph_attrs) == 0: return 0
        value = next(iter(self.graph_attrs.values()))
        return int(value.shape[0] if isinstance(value, Tensor) else len(value))
    
    @property
    def batch_size(self) -> int:
        """Size of the batch. Alias for `num_graphs`.

        Returns:
            int: Size of the batch.
        """
        return self.num_graphs

    def __len__(self) -> int:
        """Length of the batch.

        Returns:
            int: Number of graphs in the batch.
        """
        return self.num_graphs

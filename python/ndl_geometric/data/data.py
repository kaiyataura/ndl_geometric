from needle.autograd import Tensor, Device, cpu
from typing import Any, Sized

class Data:
    """Container for a single graph's node-level, edge-level, and graph-level attributes, inspired
    by `torch_geometric.data.Data`.

    The `ndl_geometric.Data` object organizes attributes into three namespaces:

    - `node_attrs`: Node-level attributes.
    - `graph_attrs`: Graph-level attributes.
    - `edge_attrs`: Edge-level attributes.

    Attribute assignment uses shape inference, so `data.foo = tensor` will place `foo` into the 
    appropriate namespace if it isn't already defined, and running `data.foo` will automatically 
    extract the attribute from the appropriate namespace.

    Attributes:
        x (ndl.Tensor, optional): Node feature tensor.
        y (Any, optional): Node- or graph-level labels/targets. 
        node_attrs (dict[str, ndl.Tensor], optional): Mapping of node-level attributes; the first 
            dimension of each tensor must match `num_nodes`.
        graph_attrs (dict[str, ndl.Tensor], optional): Mapping of graph-level attributes.
        edge_attrs (dict[str, ndl.Tensor], optional): Mapping of edge-level attributes; the first 
            dimension of each tensor must match `num_edges`.
        edge_index (ndl.Tensor, optional): Edge connectivity tensor with shape `[2, num_edges]`.
    """
    x: Tensor | None
    y: Any | None
    node_attrs: dict[str, Tensor]
    graph_attrs: dict[str, Tensor]
    edge_attrs: dict[str, Tensor]
    edge_index: Tensor | None

    def __init__(
        self,
        x: None | Tensor = None,
        y: None | Any = None,
        edge_index: None | Tensor = None,
        node_attrs: None | dict[str, Tensor] = None,
        graph_attrs: None | dict[str, Tensor] = None,
        edge_attrs: None | dict[str, Tensor] = None,
        **kwargs,
    ):
        """
        Initialize a Data object.

        Args:
            x (ndl.Tensor, optional): Node feature tensor (default: `None`).
            y (Any, optional): Node- or graph-level labels/targets, inferred automatically. (default: `None`). 
            edge_index (ndl.Tensor, optional): Edge connectivity tensor with shape `[2, num_edges]` (default: `None`).
            node_attrs (dict[str, ndl.Tensor], optional): Pre-existing node-level attributes (default: `{}`).
            graph_attrs (dict[str, ndl.Tensor], optional): Pre-existing graph-level attributes (default: `{}`).
            edge_attrs (dict[str, ndl.Tensor], optional): Pre-existing edge-level attributes. 
                `edge_index` must be defined (default: `{}`).
            **kwargs (optional): Additional attributes inferred automatically.
        """
        super().__setattr__('node_attrs', node_attrs or dict())
        super().__setattr__('graph_attrs', graph_attrs or dict())
        super().__setattr__('edge_attrs', edge_attrs or dict())

        if (edge_index is None and edge_attrs is not None):
            raise ValueError("edge_index must be defined to store edge attributes")
        
        if edge_index is not None and (len(edge_index.shape) != 2 or edge_index.shape[0] != 2):
            raise ValueError("edge_index must be have shape [2, num_edges]")
        
        if x is not None: self.node_attrs['x'] = x # always node-level
        if y is not None: self.y = y # infer level
        
        super().__setattr__('edge_index', edge_index)

        for key, value in kwargs.items():
            setattr(self, key, value) # infer all kwargs

        device = None
        for value in self.node_attrs.values():
            if isinstance(value, Tensor):
                if device is not None and device != value.device: raise ValueError("All tensors must be on the same device")
                device = value.device
        for value in self.graph_attrs.values():
            if isinstance(value, Tensor):
                if device is not None and device != value.device: raise ValueError("All tensors must be on the same device")
                device = value.device
        for value in self.edge_attrs.values():
            if isinstance(value, Tensor):
                if device is not None and device != value.device: raise ValueError("All tensors must be on the same device")
                device = value.device
        if isinstance(self.edge_index, Tensor):
            if device is not None and device != self.edge_index.device: raise ValueError("All tensors must be on the same device")
            device = self.edge_index.device

    @property
    def num_nodes(self) -> int:
        """Number of nodes in the graph.

        Returns:
            int: Number of nodes inferred from `x` if it exists, or the first node-level tensor if it doesn't.
        """
        if len(self.node_attrs) == 0: return 0 # unknown

        x = self.node_attrs.get('x')
        if x is not None and hasattr(x, 'shape'):
            return int(x.shape[0])
        
        # try one of the node attributes
        return int(next(iter(self.node_attrs.values())).shape[0])

    @property
    def num_edges(self) -> int:
        """Number of edges in the graph.

        Returns:
            int: Number of edges inferred from `edge_index`.
        """
        if self.edge_index is None: return 0 # unknown
        return int(self.edge_index.shape[1])
    
    @property
    def device(self) -> Device:
        """Device of the graph.

        Returns:
            ndl.Device: The device of the first `ndl.Tensor` found in `node_attrs`, `graph_attrs`,
                `edge_attrs`, or `edge_index`.
        """
        for value in self.node_attrs.values():
            if isinstance(value, Tensor): return value.device
        for value in self.graph_attrs.values():
            if isinstance(value, Tensor): return value.device
        for value in self.edge_attrs.values():
            if isinstance(value, Tensor): return value.device
        if isinstance(self.edge_index, Tensor): return self.edge_index.device
        return cpu()

    def to(self, device: Device):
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

    def __setattr__(self, name: str, value: Any) -> None:
        """Route attribute assignments into node/edge/graph maps or regular attributes.

        Inference rules (applied in order):
            1. If `name` exists as an internal attribute, set it directly.
            2. If `name` exists in `node_attrs`, `edge_attrs`, or `graph_attrs`,
               update that mapping.
            3. If `value` is not a :class:`Tensor` or is a scalar Tensor (zero-dim),
               store as a graph-level attribute.
            4. If `node_attrs` is empty or `value.shape[0] == num_nodes`, store in `node_attrs`.
            5. If `edge_index` is defined and `value.shape[0] == num_edges`, store in `edge_attrs`.
            6. Otherwise store in `graph_attrs`.

        Args:
            name (str): Attribute name.
            value (Any): Attribute value to assign.
        """
        if name in self.__dict__: super().__setattr__(name, value)
        elif name in self.node_attrs: self.node_attrs[name] = value
        elif name in self.graph_attrs: self.graph_attrs[name] = value
        elif name in self.edge_attrs: self.edge_attrs[name] = value
        elif not isinstance(value, Tensor) or len(value.shape) == 0: self.graph_attrs[name] = value
        elif len(self.node_attrs) == 0 or value.shape[0] == self.num_nodes: self.node_attrs[name] = value
        elif self.edge_index is not None and value.shape[0] == self.num_edges: self.edge_attrs[name] = value
        else: self.graph_attrs[name] = value
    
    def __getattr__(self, name: str) -> Any:
        """Lookup attributes from node/edge/graph maps.

        Args:
            name (str): Attribute name to retrieve.

        Returns:
            Any: The stored attribute value.
        """
        if name in self.node_attrs: return self.node_attrs[name]
        if name in self.edge_attrs: return self.edge_attrs[name]
        if name in self.graph_attrs: return self.graph_attrs[name]
        raise AttributeError(f"{name} not found")
    
    def __repr__(self) -> str:
        """Compact string representation of the `ndl_geometric.Data` object.

        Returns:
            str: Summary listing attribute names and tensor shapes.
        """
        info = [f"{key}=[{', '.join(repr(x) for x in value.shape)}]" for key, value in self.node_attrs.items()]
        info += [f"{key}=" + (f"[{', '.join(str(x) for x in value.shape)}]" if hasattr(value, 'shape') 
                              else repr(value) if isinstance(value, str) 
                              else f"[{len(value)}]" if isinstance(value, Sized) 
                              else repr(value)) for key, value in self.graph_attrs.items()]
        info += [f"{key}=[{', '.join(repr(x) for x in value.shape)}]" for key, value in self.edge_attrs.items()]
        return f"{self.__class__.__name__}({', '.join(info)})"
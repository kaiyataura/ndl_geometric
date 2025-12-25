from needle.autograd import NDArray
from needle.autograd import Tensor, Value, TensorOp

from needle import init
from typing import Iterable

from math import prod

class GetSlice(TensorOp):
    def __init__(self, indices: int | slice | tuple[int | slice, ...]):
        self.indices = indices

    def compute(self, a: NDArray) -> NDArray:
        indices = tuple(self.indices) if isinstance(self.indices, Iterable) else (self.indices,)
        indices += (slice(None),) * (len(a.shape) - len(indices))
        return a[indices]

    def gradient(self, out_grad: Tensor, node: Value) -> Tensor | float:
        a, = node.inputs
        return set_slice(out_grad, a, self.indices)

def get_slice(a: Tensor, indices: int | slice | tuple[int | slice, ...]):
    return GetSlice(indices)(a)

class SetSliceScalar(TensorOp):
    def __init__(self, indices: int | slice | tuple[int | slice, ...], scalar: float):
        self.indices = indices
        self.scalar = scalar

    def compute(self, a: NDArray) -> NDArray:
        indices = tuple(self.indices) if isinstance(self.indices, Iterable) else (self.indices,)
        indices += (slice(None),) * (len(a.shape) - len(indices))
        a = NDArray(a) # copy
        a[indices] = self.scalar
        return a

    def gradient(self, out_grad: Tensor, node: Value):
        a, = node.inputs
        return set_slice(out_grad, 0.0, self.indices),

class SetSliceEWise(TensorOp):
    def __init__(self, indices: int | slice | tuple[int | slice, ...]):
        self.indices = indices

    def compute(self, a: NDArray, b: NDArray) -> NDArray:
        indices = tuple(self.indices) if isinstance(self.indices, Iterable) else (self.indices,)
        indices += (slice(None),) * (len(a.shape) - len(indices))
        a = NDArray(a) # copy
        a[indices] = b
        return a

    def gradient(self, out_grad: Tensor, node: Value):
        a, b = node.inputs
        return set_slice(out_grad, Tensor(init.zeros_like(b)), self.indices), get_slice(out_grad, self.indices)

def set_slice(a: Tensor, b: Tensor | float, indices: int | slice | tuple[int | slice, ...]):
    return SetSliceEWise(indices)(a, b) if isinstance(b, Tensor) else SetSliceScalar(indices, b)(a)

def item(a: Tensor) -> float:
    if prod(a.shape) != 1: raise ValueError("Tensor must have one element")
    return a.numpy().item() # only way to get the value without changing the backend c++/cuda implementation
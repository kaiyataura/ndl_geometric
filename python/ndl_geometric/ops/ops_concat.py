from numbers import Number
from typing import Optional, List, Tuple, Union

from needle.autograd import NDArray
from needle.autograd import Op, Tensor, Value, TensorOp
from needle.autograd import TensorTuple, TensorTupleOp

from needle import init
from needle.ops import make_tuple
from needle import array_api
from typing import overload

from .ops_index import *


class Concatenate(TensorOp):
    def __init__(self, axis: int):
        """
        Concatenates a sequence of arrays along an existing dimension.
        Parameters:
        axis - dimension to concatenate along
        All arrays need to be of the same size.
        """
        self.axis = axis

    def compute(self, args: TensorTuple) -> Tensor:
        ### BEGIN YOUR SOLUTION
        shape = list(args[0].shape)
        shape[self.axis] = sum(arg.shape[self.axis] for arg in args)
        out = array_api.empty(shape, device=args[0].device, dtype=args[0].dtype)

        index = [slice(None)] * len(shape)
        start = 0
        for tensor in args:
            index[self.axis] = slice(start, start + tensor.shape[self.axis])
            out[tuple(index)] = tensor
            start += tensor.shape[self.axis]
        return out
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        args, = node.inputs

        grads = []
        index = [slice(None)] * len(out_grad.shape)
        start = 0
        for tensor in args:
            index[self.axis] = slice(start, start + tensor.shape[self.axis])
            grads.append(get_slice(out_grad, tuple(index)))
            start += tensor.shape[self.axis]
        return make_tuple(*grads)
        ### END YOUR SOLUTION

def cat(args, axis):
    return Concatenate(axis)(make_tuple(*args))

def concat(args, axis):
    return Concatenate(axis)(make_tuple(*args))

def concatenate(args, axis):
    return Concatenate(axis)(make_tuple(*args))

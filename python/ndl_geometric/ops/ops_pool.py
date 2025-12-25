from needle.autograd import NDArray
from needle.autograd import Op, Tensor, Value, TensorOp
from needle.autograd import TensorTuple, TensorTupleOp

from needle.ops.ops_tuple import *

from needle.init.init_basic import zeros, constant

import numpy as np


class PoolMean(TensorOp):
    def __init__(self, dim_size: int):
        self.dim_size = dim_size

    def compute(self, inputs: NDArray, index: NDArray) -> NDArray:
        device = inputs.device
        inputs = inputs.numpy()
        index = index.numpy()

        E = inputs.shape[0]
        F = inputs.shape[1:]

        out_np = np.zeros((self.dim_size, *F), dtype=inputs.dtype)
        counts = np.zeros((self.dim_size,), dtype=inputs.dtype)

        for e in range(E):
            tgt = index[e].astype(int)
            out_np[tgt] += inputs[e]
            counts[tgt] += 1.0

        mask = counts > 0
        out_np[mask] /= counts[mask].reshape(
            (-1,) + (1,) * len(F)
        )

        return NDArray(out_np, device=device)

    def gradient(self, out_grad: Tensor, node: Tensor):
        inputs, index = node.inputs

        inputs_np = inputs.realize_cached_data().numpy()
        index_np = index.realize_cached_data().numpy()
        out_grad_np = out_grad.realize_cached_data().numpy()

        E = inputs_np.shape[0]
        dim_size = self.dim_size

        counts = np.zeros((dim_size,), dtype=inputs_np.dtype)
        for e in range(E):
            t = int(index_np[e])
            counts[t] += 1.0

        grad_inputs = np.zeros_like(inputs_np)
        for e in range(E):
            t = int(index_np[e])
            if counts[t] > 0:
                grad_inputs[e] = out_grad_np[t] / counts[t]

        grad_inputs_t = Tensor(
            grad_inputs, device=inputs.device, dtype=inputs.dtype)
        grad_index_t = zeros(
            *index.shape, device=index.device, dtype=index.dtype)

        return grad_inputs_t, grad_index_t


def pool_mean(inputs: Tensor, index: Tensor, dim_size: int) -> Tensor:
    return PoolMean(dim_size)(inputs, index)


class PoolSum(TensorOp):
    def __init__(self, dim_size: int):
        self.dim_size = dim_size

    def compute(self, inputs: NDArray, index: NDArray) -> NDArray:
        device = inputs.device
        inputs_np = inputs.numpy()
        index_np = index.numpy()

        E = inputs_np.shape[0]
        F = inputs_np.shape[1:]

        out_np = np.zeros((self.dim_size, *F), dtype=inputs_np.dtype)

        for e in range(E):
            tgt = int(index_np[e])
            out_np[tgt] += inputs_np[e]

        return NDArray(out_np, device=device)

    def gradient(self, out_grad: Tensor, node: Tensor):
        inputs, index = node.inputs

        index_np = index.realize_cached_data().numpy()
        out_grad_np = out_grad.realize_cached_data().numpy()

        E = index_np.shape[0]
        grad_inputs = np.zeros_like(inputs.realize_cached_data().numpy())

        for e in range(E):
            tgt = int(index_np[e])
            grad_inputs[e] = out_grad_np[tgt]

        grad_inputs_t = Tensor(
            grad_inputs, device=inputs.device, dtype=inputs.dtype
        )
        grad_index_t = zeros(
            *index.shape, device=index.device, dtype=index.dtype
        )

        return grad_inputs_t, grad_index_t


def pool_sum(inputs: Tensor, index: Tensor, dim_size: int) -> Tensor:
    return PoolSum(dim_size)(inputs, index)


class PoolMin(TensorOp):
    def __init__(self, dim_size: int):
        self.dim_size = dim_size

    def compute(self, inputs: NDArray, index: NDArray) -> NDArray:
        device = inputs.device
        inputs = inputs.numpy()
        index = index.numpy()

        E = inputs.shape[0]
        F = inputs.shape[1:]

        out_np = np.full((self.dim_size, *F), float('inf'), dtype=inputs.dtype)
        updated = np.zeros((self.dim_size,), dtype=bool)

        for e in range(E):
            tgt = index[e].astype(int)

            curr = out_np[tgt]
            msg = inputs[e]
            out_np[tgt] = np.where(msg < curr, msg, curr)
            updated[tgt] = True

        # Even if starting out values are +inf, we should set nodes with no updates to 0
        for j in range(self.dim_size):
            if not updated[j]:
                out_np[j] = 0.0

        return NDArray(out_np, device=device)

    def gradient(self, out_grad: Tensor, node: Tensor):
        inputs, index = node.inputs

        inputs_nd = inputs.realize_cached_data()
        index_nd = index.realize_cached_data()

        inputs_np = inputs_nd.numpy()
        index_np = index_nd.numpy()
        out_grad_np = out_grad.realize_cached_data().numpy()

        out_np = self.compute(inputs_nd, index_nd).numpy()

        E = inputs_np.shape[0]

        grad_inputs = np.zeros_like(inputs_np)
        for e in range(E):
            t = int(index_np[e])
            is_min = (inputs_np[e] == out_np[t])
            grad_inputs[e] = out_grad_np[t] * is_min

        grad_inputs_t = Tensor(
            grad_inputs, device=inputs.device, dtype=inputs.dtype)
        grad_index_t = zeros(
            *index.shape, device=index.device, dtype=index.dtype)

        return grad_inputs_t, grad_index_t


def pool_min(inputs: Tensor, index: Tensor, dim_size: int) -> Tensor:
    return PoolMin(dim_size)(inputs, index)


class PoolMax(TensorOp):
    def __init__(self, dim_size: int):
        self.dim_size = dim_size

    def compute(self, inputs: NDArray, index: NDArray) -> NDArray:
        device = inputs.device
        inputs = inputs.numpy()
        index = index.numpy()

        E = inputs.shape[0]
        F = inputs.shape[1:]

        out_np = np.full((self.dim_size, *F),
                         float('-inf'), dtype=inputs.dtype)
        updated = np.zeros((self.dim_size,), dtype=bool)

        for e in range(E):
            tgt = index[e].astype(int)

            curr = out_np[tgt]
            msg = inputs[e]
            out_np[tgt] = np.where(msg > curr, msg, curr)
            updated[tgt] = True

        # Even if starting out values are -inf, we should set nodes with no updates to 0
        for j in range(self.dim_size):
            if not updated[j]:
                out_np[j] = 0.0

        return NDArray(out_np, device=device)

    def gradient(self, out_grad: Tensor, node: Tensor):
        inputs, index = node.inputs

        inputs_nd = inputs.realize_cached_data()
        index_nd = index.realize_cached_data()

        inputs_np = inputs_nd.numpy()
        index_np = index_nd.numpy()
        out_grad_np = out_grad.realize_cached_data().numpy()

        out_np = self.compute(inputs_nd, index_nd).numpy()

        E = inputs_np.shape[0]

        grad_inputs = np.zeros_like(inputs_np)
        for e in range(E):
            t = int(index_np[e])
            is_max = (inputs_np[e] == out_np[t])
            grad_inputs[e] = out_grad_np[t] * is_max

        grad_inputs_t = Tensor(
            grad_inputs, device=inputs.device, dtype=inputs.dtype)
        grad_index_t = zeros(
            *index.shape, device=index.device, dtype=index.dtype)

        return grad_inputs_t, grad_index_t


def pool_max(inputs: Tensor, index: Tensor, dim_size: int) -> Tensor:
    return PoolMax(dim_size)(inputs, index)


class PoolSoftmax(TensorOp):
    def __init__(self, dim_size: int, tau: float = 1.0):
        self.dim_size = dim_size
        self.tau = tau

    def compute(self, inputs: NDArray, index: NDArray) -> NDArray:
        device = inputs.device
        inputs = inputs.numpy()
        index = index.numpy()

        E = inputs.shape[0]
        F = inputs.shape[1:]

        out_np = np.zeros((self.dim_size, *F), dtype=inputs.dtype)
        eps = 1e-12

        for j in range(self.dim_size):
            mask = (index == j)
            if np.sum(mask) == 0:
                continue

            msgs_j = inputs[mask]
            scores = msgs_j / self.tau
            exp_scores = np.exp(scores)

            denom = np.sum(exp_scores, axis=0, keepdims=True)
            weights = exp_scores / (denom + eps)

            weighted = weights * msgs_j
            out_np[j] = np.sum(weighted, axis=0)

        return NDArray(out_np, device=device)

    def gradient(self, out_grad: Tensor, node: Tensor):
        inputs, index = node.inputs

        inputs_np = inputs.realize_cached_data().numpy()
        index_np = index.realize_cached_data().numpy()
        out_grad_np = out_grad.realize_cached_data().numpy()

        dim_size = self.dim_size
        tau = self.tau
        eps = 1e-12

        grad_inputs = np.zeros_like(inputs_np)
        for j in range(dim_size):
            mask = (index_np == j)
            if np.sum(mask) == 0:
                continue

            msgs_j = inputs_np[mask]
            scores = msgs_j / tau
            exp_scores = np.exp(scores)

            denom = np.sum(exp_scores, axis=0, keepdims=True)
            weights = exp_scores / (denom + eps)

            y = np.sum(weights * msgs_j, axis=0)

            g_j = out_grad_np[j]
            grad_j = weights + (weights / tau) * (msgs_j - y)
            grad_j *= g_j

            grad_inputs[mask] += grad_j

        grad_inputs_t = Tensor(
            grad_inputs, device=inputs.device, dtype=inputs.dtype)
        grad_index_t = zeros(
            *index.shape, device=index.device, dtype=index.dtype)

        return grad_inputs_t, grad_index_t


def pool_softmax(inputs: Tensor, index: Tensor, dim_size: int, tau: float = 1.0) -> Tensor:
    return PoolSoftmax(dim_size, tau)(inputs, index)


class Gather(TensorOp):
    def compute(self, a: NDArray, index: NDArray) -> NDArray:
        device = a.device
        a_np = a.numpy()
        idx_np = index.numpy().astype(np.int64)

        out_np = a_np[idx_np]
        return NDArray(out_np, device=device)

    def gradient(self, out_grad: Tensor, node: Tensor):
        a, index = node.inputs

        a_nd = a.realize_cached_data()
        idx_np = index.realize_cached_data().numpy().astype(np.int64)
        out_grad_np = out_grad.realize_cached_data().numpy()

        grad_a_np = np.zeros_like(a_nd.numpy())

        for e in range(idx_np.shape[0]):
            grad_a_np[idx_np[e]] += out_grad_np[e]

        grad_a = Tensor(grad_a_np, device=a.device, dtype=a.dtype)
        grad_index = zeros(
            *index.shape, device=index.device, dtype=index.dtype)

        return grad_a, grad_index


def gather(a: Tensor, index: Tensor) -> Tensor:
    return Gather()(a, index)

import sys
sys.path.append('./python')

from ndl_geometric import MessagePassing
from needle import Tensor
from needle.init.init_basic import ones
from needle.autograd import compute_gradient_of_variables
import pytest
import numpy as np


class DummyMP(MessagePassing):
    def __init__(self, aggr, aggr_kwargs=None, flow='source_to_target', node_dim=-2):
        super().__init__(aggr, aggr_kwargs, flow, node_dim)


class DummyMPNodeDim1(MessagePassing):
    def __init__(self, aggr, aggr_kwargs=None, flow='source_to_target', node_dim=1):
        super().__init__(aggr, aggr_kwargs, flow, node_dim)


class SumMessageMP(MessagePassing):
    def __init__(self, aggr, aggr_kwargs=None, flow='source_to_target', node_dim=-2):
        super().__init__(aggr, aggr_kwargs, flow, node_dim)

    def message(self, x_j: Tensor, x_i: Tensor, **kwargs) -> Tensor:
        return x_j + x_i


class EdgeMP(MessagePassing):
    def __init__(self, aggr, aggr_kwargs=None, flow='source_to_target', node_dim=-2):
        super().__init__(aggr, aggr_kwargs, flow, node_dim)

    def message(self, x_j: Tensor, x_i: Tensor, **kwargs) -> Tensor:
        return 2.0 * x_j + 3.0 * x_i


class FancyMP(MessagePassing):
    def __init__(self):
        super().__init__(
            aggr=['mean', 'max', 'softmax'],
            aggr_kwargs={'tau': 0.5},
            flow='source_to_target',
            node_dim=0,
        )

        W_np = np.array([[1.0, -0.5],
                         [0.3,  2.0]], dtype=np.float32)
        self.W = Tensor(W_np)

    def message(self, x_j: Tensor, x_i: Tensor, **kwargs) -> Tensor:
        h = x_j @ self.W
        g = x_i ** 2
        return h + g

    def update(self, inputs: Tensor) -> Tensor:
        return 0.5 * inputs + 1.0


def test_aggregate_mean():
    mp = DummyMP(aggr=['mean'])
    inputs = Tensor(np.array([[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]]))
    index = Tensor(np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0]))
    dim_size = 2

    out = mp.aggregate(inputs, index, dim_size)
    expected = np.array([[3.0], [4.0]])
    assert np.allclose(out.numpy(), expected)


def test_aggregate_min():
    mp = DummyMP(aggr=['min'])
    inputs = Tensor(np.array([[5.0], [2.0], [7.0], [3.0], [1.0], [9.0]]))
    index = Tensor(np.array([0, 0, 1, 1, 1, 0]))
    dim_size = 2

    # For node 0 → values: 5, 2, 9 -> min = 2
    # For node 1 → values: 7, 3, 1 -> min = 1
    out = mp.aggregate(inputs, index, dim_size)
    expected = np.array([[2.0], [1.0]])
    assert np.allclose(out.numpy(), expected)


def test_aggregate_max():
    mp = DummyMP(aggr=['max'])
    inputs = Tensor(np.array([[5.0], [2.0], [7.0], [3.0], [1.0], [9.0]]))
    index = Tensor(np.array([0, 0, 1, 1, 1, 0]))
    dim_size = 2

    # Node 0 → 5, 2, 9 -> max = 9
    # Node 1 → 7, 3, 1 -> max = 7
    out = mp.aggregate(inputs, index, dim_size)
    expected = np.array([[9.0], [7.0]])
    assert np.allclose(out.numpy(), expected)


def test_aggregate_softmax():
    mp = DummyMP(aggr=['softmax'], aggr_kwargs={'tau': 1.0})
    inputs = Tensor(np.array([[1.0], [2.0], [3.0], [2.0]]))
    index = Tensor(np.array([0, 0, 1, 1]))
    dim_size = 2

    out = mp.aggregate(inputs, index, dim_size)

    # Node 0 has values [1, 2]
    s0 = np.exp([1.0, 2.0])
    s0 /= s0.sum()
    expected0 = (np.array([1.0, 2.0]) * s0).sum()

    # Node 1 has values [3, 2]
    s1 = np.exp([3.0, 2.0])
    s1 /= s1.sum()
    expected1 = (np.array([3.0, 2.0]) * s1).sum()

    expected = np.array([[expected0], [expected1]])
    assert np.allclose(out.numpy(), expected)


def test_aggregate_multi():
    mp = DummyMP(aggr=['mean', 'max'])
    inputs = Tensor(np.array([[1.0], [4.0], [3.0], [6.0], [5.0], [9.0]]))
    index = Tensor(np.array([0, 0, 1, 1, 0, 1]))
    dim_size = 2

    out = mp.aggregate(inputs, index, dim_size)

    # Node 0 -> values: [1, 4, 5]
    mean0 = (1 + 4 + 5) / 3
    max0 = max(1, 4, 5)

    # Node 1 -> values: [3, 6, 9]
    mean1 = (3 + 6 + 9) / 3
    max1 = max(3, 6, 9)

    expected = np.array([
        [mean0, max0],
        [mean1, max1],
    ])

    assert np.allclose(out.numpy(), expected)


def make_test_graph_multi_feature():
    # E = 6 edges, F = 2 features
    # edges -> (node, [feat1, feat2]):
    inputs_np = np.array([
        [1.0,  2.0],
        [3.0,  4.0],
        [5.0,  6.0],
        [7.0,  8.0],
        [9.0, 10.0],
        [11.0, 12.0],
    ], dtype=np.float32)
    sources_np = np.array([0, 1, 2, 3, 4, 5], dtype=np.float32)
    targets_np = np.array([0, 0, 1, 1, 1, 2], dtype=np.float32)
    dim_size = 3

    return Tensor(inputs_np), Tensor(sources_np), Tensor(targets_np), dim_size


def test_aggregate_mean_complex():
    mp = DummyMP(aggr=['mean'])
    inputs, _, index, dim_size = make_test_graph_multi_feature()

    out = mp.aggregate(inputs, index, dim_size)
    out_np = out.numpy()

    # Node 0: edges 0,1 -> [[1,2],[3,4]]
    node0 = np.array([[1.0, 2.0],
                      [3.0, 4.0]])
    expected0 = node0.mean(axis=0)  # [2, 3]

    # Node 1: edges 2,3,4 -> [[5,6],[7,8],[9,10]]
    node1 = np.array([[5.0,  6.0],
                      [7.0,  8.0],
                      [9.0, 10.0]])
    expected1 = node1.mean(axis=0)  # [7, 8]

    # Node 2: edge 5 -> [[11,12]]
    node2 = np.array([[11.0, 12.0]])
    expected2 = node2.mean(axis=0)  # [11, 12]

    expected = np.vstack([expected0, expected1, expected2])

    assert out_np.shape == (dim_size, 2)
    assert np.allclose(out_np, expected)


def test_aggregate_min_complex():
    mp = DummyMP(aggr=['min'])
    inputs, _, index, dim_size = make_test_graph_multi_feature()

    out = mp.aggregate(inputs, index, dim_size)
    out_np = out.numpy()

    # Node 0: edges 0,1 -> [[1,2],[3,4]]
    node0 = np.array([[1.0, 2.0],
                      [3.0, 4.0]])
    expected0 = node0.min(axis=0)  # [1, 2]

    # Node 1: edges 2,3,4 -> [[5,6],[7,8],[9,10]]
    node1 = np.array([[5.0,  6.0],
                      [7.0,  8.0],
                      [9.0, 10.0]])
    expected1 = node1.min(axis=0)  # [5, 6]

    # Node 2: edge 5 -> [[11,12]]
    node2 = np.array([[11.0, 12.0]])
    expected2 = node2.min(axis=0)  # [11, 12]

    expected = np.vstack([expected0, expected1, expected2])

    assert out_np.shape == (dim_size, 2)
    assert np.allclose(out_np, expected)


def test_aggregate_max_complex():
    mp = DummyMP(aggr=['max'])
    inputs, _, index, dim_size = make_test_graph_multi_feature()

    out = mp.aggregate(inputs, index, dim_size)
    out_np = out.numpy()

    # Node 0: edges 0,1 -> [[1,2],[3,4]]
    node0 = np.array([[1.0, 2.0],
                      [3.0, 4.0]])
    expected0 = node0.max(axis=0)  # [3, 4]

    # Node 1: edges 2,3,4 -> [[5,6],[7,8],[9,10]]
    node1 = np.array([[5.0,  6.0],
                      [7.0,  8.0],
                      [9.0, 10.0]])
    expected1 = node1.max(axis=0)  # [9, 10]

    # Node 2: edge 5 -> [[11,12]]
    node2 = np.array([[11.0, 12.0]])
    expected2 = node2.max(axis=0)  # [11, 12]

    expected = np.vstack([expected0, expected1, expected2])

    assert out_np.shape == (dim_size, 2)
    assert np.allclose(out_np, expected)


def test_aggregate_softmax_complex():
    mp = DummyMP(aggr=['softmax'], aggr_kwargs={'tau': 1.0})
    inputs, _, index, dim_size = make_test_graph_multi_feature()

    out = mp.aggregate(inputs, index, dim_size)
    out_np = out.numpy()

    # Node 0: edges 0,1 -> [[1,2],[3,4]]
    node0 = np.array([[1.0, 2.0],
                      [3.0, 4.0]])
    s0_feat1 = np.exp(node0[:, 0])
    s0_feat1 /= s0_feat1.sum()
    expected0_feat1 = (node0[:, 0] * s0_feat1).sum()

    s0_feat2 = np.exp(node0[:, 1])
    s0_feat2 /= s0_feat2.sum()
    expected0_feat2 = (node0[:, 1] * s0_feat2).sum()

    expected0 = np.array([expected0_feat1, expected0_feat2])

    # Node 1: edges 2,3,4 -> [[5,6],[7,8],[9,10]]
    node1 = np.array([[5.0,  6.0],
                      [7.0,  8.0],
                      [9.0, 10.0]])
    s1_feat1 = np.exp(node1[:, 0])
    s1_feat1 /= s1_feat1.sum()
    expected1_feat1 = (node1[:, 0] * s1_feat1).sum()

    s1_feat2 = np.exp(node1[:, 1])
    s1_feat2 /= s1_feat2.sum()
    expected1_feat2 = (node1[:, 1] * s1_feat2).sum()

    expected1 = np.array([expected1_feat1, expected1_feat2])

    # Node 2: edge 5 -> [[11,12]]
    node2 = np.array([[11.0, 12.0]])
    expected2 = node2[0]

    expected = np.vstack([expected0, expected1, expected2])

    assert out_np.shape == (dim_size, 2)
    assert np.allclose(out_np, expected)


def test_propagate_mean():
    mp = DummyMP(aggr=['mean'])

    # Node features
    x_np = np.array([[1.0], [2.0], [3.0]], dtype=np.float32)
    x = Tensor(x_np)

    # Edges
    edge_index_np = np.array([
        [0, 1, 2],  # sources
        [1, 2, 0],  # targets
    ], dtype=np.int64)
    edge_index = Tensor(edge_index_np)

    size = (3, 3)
    out = mp.propagate(edge_index=edge_index, x=x, size=size)
    out_np = out.numpy()

    expected = np.array([[3.0],
                         [1.0],
                         [2.0]])

    assert out_np.shape == (3, 1)
    assert np.allclose(out_np, expected)


def test_propagate_mean_complex():
    mp = DummyMP(aggr=['mean'])

    x, sources, targets, dim_size = make_test_graph_multi_feature()
    inputs_np = x.numpy()
    srcs_np = sources.numpy().astype(np.int64)
    tgts_np = targets.numpy().astype(np.int64)

    edge_index_np = np.vstack([srcs_np, tgts_np])
    edge_index = Tensor(edge_index_np)

    E = inputs_np.shape[0]
    size = (E, dim_size)

    out = mp.propagate(edge_index=edge_index, x=x, size=size)
    out_np = out.numpy()

    expected = np.array([
        [2.0, 3.0],
        [7.0, 8.0],
        [11.0, 12.0],
    ], dtype=np.float32)

    assert out_np.shape == (dim_size, 2)
    assert np.allclose(out_np, expected)


def test_propagate_target_to_source():
    mp_src_to_tgt = DummyMP(aggr=['mean'], flow='source_to_target')
    mp_tgt_to_src = DummyMP(aggr=['mean'], flow='target_to_source')

    x_np = np.array([[1.0], [2.0], [3.0]], dtype=np.float32)
    x = Tensor(x_np)

    edge_index_np = np.array([
        [0, 1, 2],  # sources
        [1, 2, 0],  # targets
    ], dtype=np.int64)
    edge_index = Tensor(edge_index_np)
    size = (3, 3)

    out_src_to_tgt = mp_src_to_tgt.propagate(
        edge_index=edge_index, x=x, size=size).numpy()
    out_tgt_to_src = mp_tgt_to_src.propagate(
        edge_index=edge_index, x=x, size=size).numpy()

    expected_src_to_tgt = np.array([[3.0], [1.0], [2.0]])
    assert np.allclose(out_src_to_tgt, expected_src_to_tgt)

    expected_tgt_to_src = np.array([[2.0], [3.0], [1.0]])
    assert np.allclose(out_tgt_to_src, expected_tgt_to_src)


def test_propagate_dim_size_inferred():
    mp = DummyMP(aggr=['mean'])

    x_np = np.array([[1.0], [2.0], [3.0]], dtype=np.float32)
    x = Tensor(x_np)
    edge_index_np = np.array([[0, 1, 2],
                              [1, 2, 0]], dtype=np.int64)
    edge_index = Tensor(edge_index_np)

    out_with_size = mp.propagate(
        edge_index=edge_index, x=x, size=(3, 3)).numpy()
    out_no_size = mp.propagate(edge_index=edge_index, x=x, size=None).numpy()

    assert out_with_size.shape == (3, 1)
    assert np.allclose(out_with_size, out_no_size)


def test_propagate_zero_degree_nodes():
    mp = DummyMP(aggr=['mean'])

    x_np = np.array([[1.0], [2.0], [3.0], [4.0]], dtype=np.float32)
    x = Tensor(x_np)

    # edges: 0->1, 1->0  (nodes 2 and 3 have no incoming edges)
    edge_index_np = np.array([
        [0, 1],
        [1, 0],
    ], dtype=np.int64)
    edge_index = Tensor(edge_index_np)
    size = (4, 4)

    out = mp.propagate(edge_index=edge_index, x=x, size=size).numpy()

    # Node 2: no incoming -> expected 0 (from PoolMean init)
    # Node 3: no incoming -> expected 0
    expected = np.array([
        [2.0],
        [1.0],
        [0.0],
        [0.0],
    ], dtype=np.float32)

    assert out.shape == (4, 1)
    assert np.allclose(out, expected)


def test_propagate_multi_aggr():
    mp = DummyMP(aggr=['mean', 'max'])

    x_np = np.array([[1.0], [4.0], [3.0]], dtype=np.float32)
    x = Tensor(x_np)
    edge_index_np = np.array([
        [0, 1, 2],
        [1, 1, 2],
    ], dtype=np.int64)
    edge_index = Tensor(edge_index_np)
    size = (3, 3)

    out = mp.propagate(edge_index=edge_index, x=x, size=size).numpy()

    # Node 0: no incoming -> [0, 0]
    mean0 = 0.0
    max0 = 0.0   # Should not be -inf
    # Node 1: incoming from 0 and 1 -> vals [1, 4]
    mean1 = (1.0 + 4.0) / 2.0
    max1 = 4.0
    # Node 2: incoming from 2 -> [3]
    mean2 = 3.0
    max2 = 3.0

    expected = np.array([
        [mean0, max0],
        [mean1, max1],
        [mean2, max2],
    ], dtype=np.float32)

    assert out.shape == (3, 2)
    assert np.allclose(out, expected)


def test_propagate_node_dim1():
    mp = DummyMPNodeDim1(aggr=['mean'])

    # Batch size 2, 3 nodes, 1 feature => shape (2,3,1)
    x_np = np.array([
        [[1.0], [2.0], [3.0]],   # batch 0
        [[10.0], [20.0], [30.0]]  # batch 1
    ], dtype=np.float32)
    x = Tensor(x_np)

    # Same edges for both batches: 0→1, 1→2, 2→0
    edge_index_np = np.array([[0, 1, 2],
                              [1, 2, 0]], dtype=np.int64)
    edge_index = Tensor(edge_index_np)
    size = (3, 3)

    out = mp.propagate(edge_index=edge_index, x=x, size=size).numpy()

    # For each batch, same logic as test_propagate_mean
    expected_batch0 = np.array([[3.0], [1.0], [2.0]])
    expected_batch1 = np.array([[30.0], [10.0], [20.0]])
    expected = np.stack([expected_batch0, expected_batch1], axis=0)

    assert out.shape == (2, 3, 1)
    assert np.allclose(out, expected)


def test_edge_update_identity():
    mp = DummyMP(aggr=['mean'])

    x_np = np.array([[1.0], [2.0], [3.0]], dtype=np.float32)
    x = Tensor(x_np)

    edge_index_np = np.array([
        [0, 1, 2],  # sources
        [1, 2, 0],  # targets
    ], dtype=np.int64)
    edge_index = Tensor(edge_index_np)

    size = (3, 3)
    out = mp.edge_updater(edge_index=edge_index, x=x, size=size)
    out_np = out.numpy()

    expected = np.array([[1.0], [2.0], [3.0]], dtype=np.float32)

    assert out_np.shape == (3, 1)
    assert np.allclose(out_np, expected)


def test_edge_update_sum():
    mp = SumMessageMP(aggr=['mean'])

    x_np = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]], dtype=np.float32)
    x = Tensor(x_np)

    edge_index_np = np.array([
        [0, 1, 2],  # sources
        [1, 2, 0],  # targets
    ], dtype=np.int64)
    edge_index = Tensor(edge_index_np)

    size = (3, 3)
    out = mp.edge_updater(edge_index=edge_index, x=x, size=size)
    out_np = out.numpy()

    expected = np.array(
        [[3.0, 30.0], [5.0, 50.0], [4.0, 40.0]], dtype=np.float32)

    assert out_np.shape == (3, 2)
    assert np.allclose(out_np, expected)


def test_message_passing_backward_mean():
    mp = DummyMP(aggr=['mean'])

    x_np = np.array([[1.0], [2.0], [3.0]], dtype=np.float32)
    x = Tensor(x_np, requires_grad=True)

    edge_index_np = np.array([
        [0, 1, 2],  # sources
        [1, 2, 0],  # targets
    ], dtype=np.int64)
    edge_index = Tensor(edge_index_np)

    out = mp.propagate(edge_index=edge_index, x=x, size=(3, 3))
    loss = (out * out).sum()   # L = sum(out^2)

    loss.backward()
    grad_x = x.grad.numpy()

    expected_grad = np.array([[2.0], [4.0], [6.0]], dtype=np.float32)
    assert grad_x.shape == expected_grad.shape
    assert np.allclose(grad_x, expected_grad)


def test_message_passing_backward_max():
    mp = DummyMP(aggr=['max'])

    x_np = np.array([[1.0], [4.0], [3.0]], dtype=np.float32)
    x = Tensor(x_np, requires_grad=True)

    edge_index_np = np.array([
        [0, 1, 2],
        [1, 1, 2],
    ], dtype=np.int64)
    edge_index = Tensor(edge_index_np)

    out = mp.propagate(edge_index=edge_index, x=x, size=(3, 3))
    loss = out.sum()
    loss.backward()

    grad_x = x.grad.numpy()
    expected = np.array([[0.0], [1.0], [1.0]], dtype=np.float32)

    assert grad_x.shape == expected.shape
    assert np.allclose(grad_x, expected)


def test_edge_updater_backward():
    mp = EdgeMP(aggr=['mean'])

    x_np = np.array([[1.0], [2.0], [3.0]], dtype=np.float32)
    x = Tensor(x_np, requires_grad=True)

    edge_index_np = np.array([
        [0, 1, 2],  # sources
        [1, 2, 0],  # targets
    ], dtype=np.int64)
    edge_index = Tensor(edge_index_np)

    size = (3, 3)

    edge_vals = mp.edge_updater(edge_index=edge_index, x=x, size=size)
    edge_vals_np = edge_vals.numpy()

    # Scalar loss: L = sum(m_e^2)
    loss = (edge_vals * edge_vals).sum()
    loss.backward()

    grad_x = x.grad.numpy()

    # ---- Manual gradient check in NumPy ----
    srcs = edge_index_np[0]
    tgts = edge_index_np[1]

    dL_dm = 2.0 * edge_vals_np
    grad_x_manual = np.zeros_like(x_np)

    E = edge_index_np.shape[1]
    for e in range(E):
        s = srcs[e]
        t = tgts[e]
        grad_x_manual[s] += 2.0 * dL_dm[e]
        grad_x_manual[t] += 3.0 * dL_dm[e]

    assert grad_x.shape == x_np.shape
    assert np.allclose(grad_x, grad_x_manual, atol=1e-5)
    assert not np.isnan(grad_x).any()


def test_end_to_end():
    mp = FancyMP()

    x_np = np.array([
        [1.0,  0.5],
        [2.0, -1.0],
        [0.0,  3.0],
    ], dtype=np.float32)
    x = Tensor(x_np, requires_grad=True)

    edge_index_np = np.array([
        [0, 1, 2, 0],  # sources
        [1, 2, 0, 2],  # targets
    ], dtype=np.int64)
    edge_index = Tensor(edge_index_np)

    N = 3
    size = (N, N)

    # Forward message passing
    out = mp.propagate(edge_index=edge_index, x=x, size=size)
    out_np = out.numpy()

    # Check expected shape: multi-agg with mean, max, softmax -> K = 3
    # F = 2, so output feature size = K * F = 6
    assert out_np.shape == (N, 6)

    loss = (out * out).sum()
    loss.backward()

    # Check gradient properties
    assert hasattr(x, "grad")
    grad_x = x.grad.numpy()
    print(grad_x)
    assert grad_x.shape == x_np.shape
    assert not np.isnan(grad_x).any()

    # At least some gradient entries should be non-zero (graph is connected)
    assert np.any(np.abs(grad_x) > 1e-6)

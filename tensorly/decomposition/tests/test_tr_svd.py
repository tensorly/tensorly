import pytest
import tensorly as tl

from .._tr_svd import tensor_ring, TensorRing
from ...random import random_tr
from ...testing import (
    assert_,
    assert_array_almost_equal,
    assert_raises,
    assert_class_wrapper_correctly_passes_arguments,
)


def test_tensor_ring():
    """Test for tensor_ring"""
    # Create tensor with random elements
    tensor_shape = (6, 2, 3, 2, 6)
    rank = (3, 2, 4, 12, 18, 3)
    tensor = random_tr(tensor_shape, rank, full=True, random_state=1234)

    # Compute TR decomposition
    tr_tensor = tensor_ring(tensor, rank)
    assert_(
        len(tr_tensor.factors) == len(tensor_shape),
        f"Number of factors should be {len(tensor_shape)}, currently has {len(tr_tensor.factors)}",
    )

    for k in range(len(tensor_shape)):
        r_prev_k, n_k, r_k = tr_tensor[k].shape
        assert_(
            n_k == tensor_shape[k],
            f"Mode 2 of factor {k} should have {tensor_shape[k]} dimensions, currently has {n_k}",
        )
        assert_(r_prev_k == rank[k], "Incorrect ranks")
        if k:
            assert_(r_prev_k == r_prev_iteration, "Incorrect ranks")
        r_prev_iteration = r_k

    assert_array_almost_equal(tr_tensor.to_tensor(), tensor, decimal=2)


def test_tensor_ring_mode():
    """Test for tensor_ring `mode` argument"""
    # Create tensor with random elements
    tensor_shape = (6, 2, 3, 2, 6)
    rank = (12, 2, 1, 3, 6, 12)
    tensor = random_tr(tensor_shape, rank, full=True, random_state=1234)

    # Compute TR decomposition
    tr_tensor = tensor_ring(tensor, rank, mode=1)
    assert_(
        len(tr_tensor.factors) == len(tensor_shape),
        f"Number of factors should be {len(tensor_shape)}, currently has {len(tr_tensor.factors)}",
    )

    for k in range(len(tensor_shape)):
        r_prev_k, n_k, r_k = tr_tensor[k].shape
        assert_(
            n_k == tensor_shape[k],
            f"Mode 2 of factor {k} should have {tensor_shape[k]} dimensions, currently has {n_k}",
        )
        assert_(r_prev_k == rank[k], "Incorrect ranks")
        if k:
            assert_(r_prev_k == r_prev_iteration, "Incorrect ranks")
        r_prev_iteration = r_k

    assert_array_almost_equal(tr_tensor.to_tensor(), tensor, decimal=2)

    with assert_raises(ValueError):
        tensor_ring(tensor, rank=(12, 2, 10, 3, 6, 12), mode=1)


@pytest.mark.parametrize("mode", range(4))
def test_tensor_ring_mode_preserves_nonuniform_ranks(mode):
    """The closing bond must not shift the ranks when the first mode changes."""
    shape = (6, 7, 8, 9)
    rank = (1, 2, 3, 2, 1)
    tensor = tl.tensor(tl.check_random_state(0).random_sample(shape))

    result = tensor_ring(tensor, rank, mode=mode)

    assert result.shape == shape
    assert result.rank == rank


def test_tensor_ring_last_mode_full_rank_reconstruction():
    """Starting at the last mode preserves an exactly representable tensor."""
    tensor = tl.tensor(tl.check_random_state(0).random_sample((4, 5, 6)))

    result = tensor_ring(tensor, rank=(1, 4, 6, 1), mode=2)

    assert result.rank == (1, 4, 6, 1)
    assert_array_almost_equal(result.to_tensor(), tensor, decimal=5)


def test_tensor_ring_class_passes_arguments(monkeypatch):
    """The TensorRing class forwards all its arguments to tensor_ring."""
    assert_class_wrapper_correctly_passes_arguments(
        monkeypatch, tensor_ring, TensorRing, ignore_args={}, rank=3
    )


def test_tensor_ring_class_random_state():
    """TensorRing and tensor_ring agree when given the same random_state."""
    shape = (6, 7, 8, 9)
    rank = (1, 2, 3, 2, 1)
    tensor = tl.tensor(tl.check_random_state(0).random_sample(shape))

    class_result = TensorRing(rank, svd="randomized_svd", random_state=0).fit_transform(
        tensor
    )
    func_result = tensor_ring(tensor, rank, svd="randomized_svd", random_state=0)

    assert_array_almost_equal(class_result.to_tensor(), func_result.to_tensor())

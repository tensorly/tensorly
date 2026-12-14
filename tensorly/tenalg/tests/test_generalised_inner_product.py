import numpy as np

from ... import backend as T
from .. import inner
from ...testing import assert_equal, assert_array_almost_equal, assert_raises

# Author: Jean Kossaifi
# License: BSD 3 clause


def test_inner():
    tensor_1 = T.tensor(np.arange(3 * 4, dtype=float).reshape((3, 4)))
    tensor_2 = T.tensor(np.arange(4 * 2, dtype=float).reshape((4, 2)))

    # For one common mode, equivalent to dot product
    res = inner(tensor_1, tensor_2, n_modes=1)
    true_res = T.dot(tensor_1, tensor_2)
    assert_array_almost_equal(res, true_res)

    # For no common mode, equivalent to inner product
    res = inner(tensor_1, tensor_1, n_modes=None)
    true_res = T.sum(tensor_1**2)
    assert_equal(res, true_res)

    # Inner product of tensors with different shapes is not defined
    with assert_raises(ValueError):
        inner(tensor_1, tensor_2)


def test_inner_zero_modes():
    """With no contracted modes, keep all axes of both operands."""
    left = T.tensor([[1.0, 2.0], [3.0, 4.0]])
    right = T.tensor([2.0, 3.0, 4.0])
    expected = T.reshape(left, (2, 2, 1)) * right
    result = inner(left, right, n_modes=0)
    assert_equal(tuple(T.shape(result)), (2, 2, 3))
    assert_array_almost_equal(result, expected)

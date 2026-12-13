import numpy as np
import pytest
from numpy.linalg import matrix_rank

from ... import backend as T
from ..base import (
    random_tensor,
    random_cp,
    random_parafac2,
    random_tucker,
    random_tt,
    random_tt_matrix,
    random_tr,
)
from ...tucker_tensor import tucker_to_tensor
from ...tenalg import multi_mode_dot
from ...base import unfold
from ...testing import assert_equal, assert_array_almost_equal, assert_raises


@pytest.mark.parametrize("dtype", ["float64", "complex64", "complex128"])
def test_random_tensor_components(dtype):
    shape = (3, 4)
    reference = np.random.RandomState(10)
    expected = reference.random_sample(shape)
    if np.issubdtype(dtype, np.complexfloating):
        expected = expected + 1j * reference.random_sample(shape)

    rng = T.check_random_state(10)
    actual = random_tensor(shape, random_state=rng, dtype=getattr(T, dtype))
    assert T.context(actual)["dtype"] == getattr(T, dtype)
    np.testing.assert_array_equal(T.to_numpy(actual), expected.astype(dtype))
    assert rng.random_sample() == reference.random_sample()


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_random_complex_cp(dtype):
    shape = (3, 4, 5)
    dtype = getattr(T, dtype)
    cp = random_cp(shape, 2, random_state=10, dtype=dtype)
    for factor in cp.factors:
        assert T.context(factor)["dtype"] == dtype
        values = T.to_numpy(factor)
        assert np.any(values.imag)
        np.testing.assert_allclose(np.linalg.norm(values, axis=0), 1, rtol=1e-6)

    # Normalizing the factors must preserve the tensor drawn with the same seed.
    dense = random_cp(shape, 2, full=True, random_state=10, dtype=dtype)
    assert_array_almost_equal(cp.to_tensor(), dense, decimal=5)


@pytest.mark.parametrize(
    "generator, shape, rank",
    [
        (random_tucker, (3, 4, 5), (2, 2, 2)),
        (random_tt, (3, 4, 5), 2),
        (random_tt_matrix, (2, 3, 2, 3), 2),
        (random_tr, (3, 4, 5), 2),
    ],
)
def test_random_complex_factors(generator, shape, rank):
    decomposition = generator(shape, rank, random_state=10, dtype=T.complex128)
    factors = list(decomposition.factors)
    if generator is random_tucker:
        factors.append(decomposition.core)
    for factor in factors:
        assert np.any(T.to_numpy(factor).imag)


def test_random_complex_parafac2():
    if T.get_backend() == "paddle":
        try:
            T.qr(T.tensor([[1j]], dtype=T.complex128))
        except RuntimeError as error:
            if "of kernel `qr` is not registered" in str(error):
                pytest.skip("This Paddle build has no complex QR kernel")
            raise

    tensor = random_parafac2([(3, 4), (1, 4)], 2, random_state=10, dtype=T.complex128)
    for factor in [*tensor.factors, *tensor.projections]:
        assert np.any(T.to_numpy(factor).imag)


def test_check_random_state():
    """Test for check_random_state"""

    # Generate a random state for me
    rns = T.check_random_state(seed=None)
    assert isinstance(rns, np.random.RandomState)

    # random state from integer seed
    rns = T.check_random_state(seed=10)
    assert isinstance(rns, np.random.RandomState)

    # if it is already a random state, just return it
    cpy_rns = T.check_random_state(seed=rns)
    assert cpy_rns is rns

    # only takes as seed a random state, an int or None
    assert_raises(ValueError, T.check_random_state, seed="bs")


def test_random_cp():
    """test for random.random_cp"""
    shape = (10, 11, 12)
    rank = 4

    tensor = random_cp(shape, rank, full=True)
    assert T.shape(tensor) == shape

    for i in range(T.ndim(tensor)):
        assert_equal(matrix_rank(T.to_numpy(unfold(tensor, i)), tol=1e-6), rank)

    weights, factors = random_cp(shape, rank, full=False)
    for i, factor in enumerate(factors):
        assert_equal(
            factor.shape,
            (shape[i], rank),
            err_msg=f"{i}-th factor has shape {factor.shape}, expected {(shape[i], rank)}",
        )

    # tests that the columns of each factor matrix are indeed orthogonal
    weights, factors = random_cp(shape, rank, full=False, orthogonal=True)
    for i, factor in enumerate(factors):
        for j in range(rank):
            for k in range(j):
                # (See issue #40)
                dot_product = T.dot(factor[:, j], factor[:, k])
                try:
                    T.shape(dot_product)
                except:
                    dot_product = T.tensor([dot_product], **T.context(weights))
                assert_array_almost_equal(dot_product, T.tensor([0]))

    with np.testing.assert_raises(ValueError):
        shape = (10, 11, 12)
        rank = 11
        _ = random_cp(shape, rank, orthogonal=True)


def test_random_tucker():
    """test for random.random_tucker"""
    shape = (10, 11, 12)
    rank = 4

    tensor = random_tucker(shape, rank, full=True)
    for i in range(T.ndim(tensor)):
        assert_equal(matrix_rank(T.to_numpy(unfold(tensor, i))), rank)

    core, factors = random_tucker(shape, rank, full=False)
    for i, factor in enumerate(factors):
        assert_equal(
            factor.shape,
            (shape[i], rank),
            err_msg=f"{i}-th factor has shape {factor.shape}, expected {(shape[i], rank)}",
        )

    shape = (10, 11, 12)
    rank = (6, 4, 5)
    tensor = random_tucker(shape, rank, full=True)
    for i in range(T.ndim(tensor)):
        assert_equal(matrix_rank(T.to_numpy(unfold(tensor, i))), min(shape[i], rank[i]))

    core, factors = random_tucker(shape, rank, orthogonal=True, full=False)
    for i, factor in enumerate(factors):
        assert_equal(
            factor.shape,
            (shape[i], rank[i]),
            err_msg=f"{i}-th factor has shape {factor.shape}, expected {(shape[i], rank[i])}.",
        )
    assert_equal(
        core.shape, rank, err_msg=f"core has shape {core.shape}, expected {rank}."
    )
    for factor in factors:
        assert_array_almost_equal(
            T.dot(T.transpose(factor), factor), T.tensor(np.eye(factor.shape[1]))
        )
    tensor = tucker_to_tensor((core, factors))
    reconstructed = multi_mode_dot(tensor, factors, transpose=True)
    assert_array_almost_equal(core, reconstructed)


def test_random_tt():
    """test for random.random_tt"""
    shape = (10, 11, 12)
    rank = (1, 4, 3, 1)
    true_shapes = [(1, 10, 4), (4, 11, 3), (3, 12, 1)]

    factors = random_tt(shape, rank, full=False)
    for i, (true_shape, factor) in enumerate(zip(true_shapes, factors)):
        assert_equal(
            factor.shape,
            true_shape,
            err_msg=f"{i}-th factor has shape {factor.shape}, expected {true_shape}",
        )

    # Missing a rank
    with np.testing.assert_raises(ValueError):
        shape = (10, 11, 12)
        rank = (1, 3, 1)
        _ = random_tt(shape, rank)

    # Not respecting the boundary rank conditions
    with np.testing.assert_raises(ValueError):
        shape = (10, 11, 12)
        rank = (1, 3, 3, 3)
        _ = random_tt(shape, rank)


def test_random_tr():
    """test for random.random_tr"""
    shape = (10, 11, 12)
    rank = (2, 4, 3, 2)
    true_shapes = [(2, 10, 4), (4, 11, 3), (3, 12, 2)]

    factors = random_tr(shape, rank, full=False)
    for i, (true_shape, factor) in enumerate(zip(true_shapes, factors)):
        assert_equal(
            factor.shape,
            true_shape,
            err_msg=f"{i}-th factor has shape {factor.shape}, expected {true_shape}",
        )

    # Missing a rank
    with np.testing.assert_raises(ValueError):
        shape = (10, 11, 12)
        rank = (2, 4, 2)
        _ = random_tr(shape, rank)

    # Not respecting the boundary rank conditions
    with np.testing.assert_raises(ValueError):
        shape = (10, 11, 12)
        rank = (2, 3, 3, 3)
        _ = random_tr(shape, rank)

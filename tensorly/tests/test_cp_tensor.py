import numpy as np
import pytest

import tensorly as tl
from ..tenalg import khatri_rao, mode_dot
from ..cp_tensor import (
    cp_to_tensor,
    cp_to_unfolded,
    cp_to_vec,
    _validate_cp_tensor,
    cp_normalize,
    CPTensor,
    cp_mode_dot,
    cp_norm,
    cp_flip_sign,
    _cp_n_param,
    validate_cp_rank,
    cp_lstsq_grad,
    cp_permute_factors,
)
from ..base import unfold, tensor_to_vec
from tensorly.random import random_cp, random_tensor
from tensorly.testing import (
    assert_equal,
    assert_raises,
    assert_,
    assert_array_equal,
    assert_array_almost_equal,
    assert_allclose,
)


@pytest.mark.parametrize(
    "weights, mask, expected",
    [
        (None, None, [3.0, 7.0, 11.0]),
        (None, [1.0, 0.0, 1.0], [3.0, 0.0, 11.0]),
        ([2.0, -3.0], None, [-4.0, -6.0, -8.0]),
        ([2.0, -3.0], [1.0, 0.0, 1.0], [-4.0, 0.0, -8.0]),
    ],
)
def test_cp_to_tensor_single_mode_matrix_factor(weights, mask, expected):
    factor = tl.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    weights = None if weights is None else tl.tensor(weights, **tl.context(factor))
    mask = None if mask is None else tl.tensor(mask, **tl.context(factor))
    for cp in ((weights, [factor]), CPTensor((weights, [factor]))):
        result = cp_to_tensor(cp, mask=mask)
        assert_array_almost_equal(result, tl.tensor(expected, **tl.context(factor)))
        assert_equal(tl.shape(result), (3,))
    assert_array_equal(factor, tl.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]))


def test_cp_normalize():
    shape = (3, 4, 5)
    rank = 4
    cp_tensor = random_cp(shape, rank)
    weights, factors = cp_normalize(cp_tensor)
    expected_norm = tl.ones(rank)
    for f in factors:
        assert_array_almost_equal(tl.norm(f, axis=0), expected_norm)
    assert_array_almost_equal(cp_to_tensor((weights, factors)), cp_to_tensor(cp_tensor))


@pytest.mark.parametrize(
    "weights, first_factor, second_factor, expected_norms",
    [
        ([-3.0], [2.0, 1.0], [1.0, -2.0, 3.0], [1.0, 1.0]),
        (None, [[2.0], [1.0]], [1.0, -2.0, 3.0], [1.0, 1.0]),
        ([3.0], [2.0, 1.0], [[1.0], [-2.0], [3.0]], [1.0, 1.0]),
        (None, [0.0, 0.0], [1.0, -2.0, 3.0], [0.0, 1.0]),
    ],
)
def test_cp_normalize_rank_one_vector_factors(
    weights, first_factor, second_factor, expected_norms
):
    weights = None if weights is None else tl.tensor(weights)
    factors = [tl.tensor(first_factor), tl.tensor(second_factor)]
    cp = CPTensor((weights, factors))
    expected = cp_to_tensor(cp)

    result = cp.normalize(inplace=False)

    assert result is not cp

    assert result.rank == 1
    assert result.shape == (2, 3)
    assert_equal(tl.shape(result.factors[0]), (2, 1))
    assert_equal(tl.shape(result.factors[1]), (3, 1))
    for factor, norm in zip(result.factors, expected_norms):
        assert_allclose(tl.norm(factor, axis=0), tl.tensor([norm]), atol=1e-6)
    assert_allclose(cp_to_tensor(result), expected, atol=1e-6)
    assert_array_equal(cp.factors[0], tl.tensor(first_factor))
    assert_array_equal(cp.factors[1], tl.tensor(second_factor))
    assert_allclose(cp_to_tensor(cp), expected, atol=1e-6)

    assert cp.normalize(inplace=True) is cp
    assert_allclose(cp_to_tensor(cp), expected, atol=1e-6)


def test_cptensor_normalize_inplace():
    """CPTensor.normalize must honour `inplace` and return the tensor.

    It used to ignore the flag, always mutating the caller, and returned
    None in both cases.
    """
    shape = (3, 4, 5)
    rank = 4

    # inplace=False must leave the caller alone and hand back a normalized copy
    cp_tensor = random_cp(shape, rank)
    original = cp_to_tensor(cp_tensor)
    original_factors = [tl.copy(f) for f in cp_tensor.factors]

    normalized = cp_tensor.normalize(inplace=False)

    assert_(normalized is not cp_tensor)
    for before, after in zip(original_factors, cp_tensor.factors):
        assert_array_almost_equal(before, after)
    for f in normalized.factors:
        assert_array_almost_equal(tl.norm(f, axis=0), tl.ones(rank))
    assert_array_almost_equal(cp_to_tensor(normalized), original)

    # inplace=True must normalize in place and return the tensor itself
    cp_tensor = random_cp(shape, rank)
    original = cp_to_tensor(cp_tensor)

    returned = cp_tensor.normalize(inplace=True)

    assert_(returned is cp_tensor)
    for f in cp_tensor.factors:
        assert_array_almost_equal(tl.norm(f, axis=0), tl.ones(rank))
    assert_array_almost_equal(cp_to_tensor(cp_tensor), original)


def test_cp_flip_sign():
    shape = (3, 4, 5)
    rank = 4
    cp_tensor = random_cp(shape, rank)
    weights, factors = cp_flip_sign(cp_tensor)

    assert_(tl.all(tl.mean(factors[1], axis=0) > 0))
    assert_(tl.all(tl.mean(factors[2], axis=0) > 0))
    assert_equal(cp_tensor.rank, cp_tensor.rank)
    assert_array_equal(cp_tensor.weights, weights)
    assert_array_almost_equal(cp_to_tensor((weights, factors)), cp_to_tensor(cp_tensor))


def test_cp_flip_sign_does_not_modify_input():
    rng = tl.check_random_state(1234)
    factors = [tl.tensor(rng.random_sample((s, 3)) - 0.5) for s in (3, 4, 5)]
    weights = tl.tensor([1.5, -2.0, -0.5])
    cp_tensor = CPTensor((weights, factors))
    expected = cp_to_tensor(cp_tensor)
    factors_copy = [tl.copy(f) for f in factors]

    flipped = cp_flip_sign(cp_tensor)

    for factor, factor_copy in zip(cp_tensor.factors, factors_copy):
        assert_array_equal(factor, factor_copy)
    assert_array_almost_equal(cp_to_tensor(cp_tensor), expected)
    assert_array_almost_equal(cp_to_tensor(flipped), expected)


@pytest.mark.skipif(
    tl.get_backend() == "paddle", reason="Paddle does not support complex tensors"
)
@pytest.mark.parametrize("mode", [0, 1, 2])
def test_cp_flip_sign_complex(mode):
    rng = tl.check_random_state(1234)
    shape, rank = (3, 4, 5), 3
    factors = [
        tl.tensor(rng.standard_normal((s, rank)) + 1j * rng.standard_normal((s, rank)))
        for s in shape
    ]
    weights = tl.tensor(rng.standard_normal(rank) + 1j * rng.standard_normal(rank))
    expected = cp_to_tensor((weights, factors))

    weights, factors = cp_flip_sign((weights, factors), mode=mode)

    assert_array_almost_equal(cp_to_tensor((weights, factors)), expected)
    for i, factor in enumerate(factors):
        if i == mode:
            continue
        summary = tl.to_numpy(tl.mean(factor, axis=0))
        assert_array_almost_equal(summary.imag, np.zeros(rank))
        assert_(np.all(summary.real > 0))


def test_validate_cp_tensor():
    rng = tl.check_random_state(12345)
    true_shape = (3, 4, 5)
    true_rank = 3
    cp_tensor = random_cp(true_shape, true_rank)
    weights, factors = cp_normalize(cp_tensor)

    # Check correct rank and shapes are returned
    shape, rank = _validate_cp_tensor((weights, factors))
    assert_equal(
        shape,
        true_shape,
        err_msg=f"Returned incorrect shape (got {shape}, expected {true_shape})",
    )
    assert_equal(
        rank,
        true_rank,
        err_msg=f"Returned incorrect rank (got {rank}, expected {true_rank})",
    )

    # One of the factors has the wrong rank
    factors[0], copy = tl.tensor(rng.random_sample((4, 4))), factors[0]
    with assert_raises(ValueError):
        _validate_cp_tensor((weights, factors))

    # Not the correct amount of weights
    factors[0] = copy
    wrong_weights = weights[1:]
    with assert_raises(ValueError):
        _validate_cp_tensor((wrong_weights, factors))

    # Not enough factors
    with assert_raises(ValueError):
        _validate_cp_tensor((weights[:1], factors[:1]))


def test_cp_to_tensor():
    """Test for cp_to_tensor."""
    U1 = np.reshape(np.arange(1, 10, dtype=float), (3, 3))
    U2 = np.reshape(np.arange(10, 22, dtype=float), (4, 3))
    U3 = np.reshape(np.arange(22, 28, dtype=float), (2, 3))
    U4 = np.reshape(np.arange(28, 34, dtype=float), (2, 3))
    U = [tl.tensor(t) for t in [U1, U2, U3, U4]]
    true_res = tl.tensor(
        [
            [
                [[46754.0, 51524.0], [52748.0, 58130.0]],
                [[59084.0, 65114.0], [66662.0, 73466.0]],
                [[71414.0, 78704.0], [80576.0, 88802.0]],
                [[83744.0, 92294.0], [94490.0, 104138.0]],
            ],
            [
                [[113165.0, 124784.0], [127790.0, 140912.0]],
                [[143522.0, 158264.0], [162080.0, 178730.0]],
                [[173879.0, 191744.0], [196370.0, 216548.0]],
                [[204236.0, 225224.0], [230660.0, 254366.0]],
            ],
            [
                [[179576.0, 198044.0], [202832.0, 223694.0]],
                [[227960.0, 251414.0], [257498.0, 283994.0]],
                [[276344.0, 304784.0], [312164.0, 344294.0]],
                [[324728.0, 358154.0], [366830.0, 404594.0]],
            ],
        ]
    )
    res = cp_to_tensor((tl.ones(3), U))
    assert_array_equal(
        res, true_res, err_msg="Khatri-rao incorrectly transformed into full tensor."
    )

    columns = 4
    rows = [3, 4, 2]
    matrices = [
        tl.tensor(np.arange(k * columns, dtype=float).reshape((k, columns)))
        for k in rows
    ]
    tensor = cp_to_tensor((tl.ones(columns), matrices))
    for i in range(len(rows)):
        unfolded = unfold(tensor, mode=i)
        U_i = matrices.pop(i)
        reconstructed = tl.dot(U_i, tl.transpose(khatri_rao(matrices)))
        assert_array_almost_equal(reconstructed, unfolded)
        matrices.insert(i, U_i)


def test_cp_to_tensor_with_vector_factors():
    vectors = [tl.tensor([1.0, 2.0]), tl.tensor([3.0, 4.0, 5.0])]
    expected = tl.tenalg.outer(vectors)
    mask = tl.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])

    assert_array_equal(cp_to_tensor((None, vectors)), expected)
    assert_array_equal(cp_to_tensor((None, [vectors[0]])), vectors[0])
    assert_array_equal(cp_to_tensor((tl.tensor([2.0]), vectors)), 2 * expected)
    assert_array_equal(cp_to_tensor((None, vectors), mask=mask), expected * mask)
    assert_array_equal(cp_to_tensor(CPTensor((None, vectors))), expected)
    assert_array_equal(
        cp_to_tensor((None, [tl.reshape(vectors[0], (-1, 1)), vectors[1]])),
        expected,
    )


def test_cp_to_tensor_with_weights():
    A = tl.reshape(tl.arange(1, 5, dtype=float), (2, 2))
    B = tl.reshape(tl.arange(5, 9, dtype=float), (2, 2))
    weigths = tl.tensor([2, -1], **tl.context(A))

    out = cp_to_tensor((weigths, [A, B]))
    expected = tl.tensor([[-2, -2], [6, 10]])  # computed by hand
    assert_array_equal(out, expected)

    weigths, factors = random_cp((5, 5, 5), rank=5, normalise_factors=True, full=False)
    true_res = tl.dot(
        tl.dot(factors[0], tl.diag(weigths)),
        tl.transpose(tl.tenalg.khatri_rao(factors[1:])),
    )
    true_res = tl.fold(true_res, 0, (5, 5, 5))
    res = cp_to_tensor((weigths, factors))
    assert_array_almost_equal(
        true_res, res, err_msg="weights incorrectly incorporated in cp_to_tensor"
    )


def test_cp_to_unfolded():
    """Test for cp_to_unfolded.
    !!Assumes that cp_to_tensor and unfold are properly tested and work!!
    """
    U1 = np.reshape(np.arange(1, 10, dtype=float), (3, 3))
    U2 = np.reshape(np.arange(10, 22, dtype=float), (4, 3))
    U3 = np.reshape(np.arange(22, 28, dtype=float), (2, 3))
    U4 = np.reshape(np.arange(28, 34, dtype=float), (2, 3))
    U = [tl.tensor(t) for t in [U1, U2, U3, U4]]
    cp_tensor = CPTensor((tl.ones(3), U))

    full_tensor = cp_to_tensor(cp_tensor)
    for mode in range(4):
        true_res = unfold(full_tensor, mode)
        res = cp_to_unfolded(cp_tensor, mode)
        assert_array_equal(
            true_res,
            res,
            err_msg=f"khatri_rao product unfolded incorrectly for mode {mode}.",
        )


def test_cp_to_vec():
    """Test for cp_to_vec"""
    U1 = np.reshape(np.arange(1, 10, dtype=float), (3, 3))
    U2 = np.reshape(np.arange(10, 22, dtype=float), (4, 3))
    U3 = np.reshape(np.arange(22, 28, dtype=float), (2, 3))
    U4 = np.reshape(np.arange(28, 34, dtype=float), (2, 3))
    U = [tl.tensor(t) for t in [U1, U2, U3, U4]]
    cp_tensor = CPTensor((tl.ones(3), U))
    full_tensor = cp_to_tensor(cp_tensor)
    true_res = tensor_to_vec(full_tensor)
    res = cp_to_vec(cp_tensor)
    assert_array_equal(
        true_res, res, err_msg="khatri_rao product converted incorrectly to vec."
    )


def test_cp_mode_dot():
    """Test for cp_mode_dot

    We will compare cp_mode_dot
    (which operates directly on decomposed tensors)
    with mode_dot (which operates on full tensors)
    and check that the results are the same.
    """
    rng = tl.check_random_state(12345)
    shape = (5, 4, 6)
    rank = 3
    cp_ten = random_cp(shape, rank=rank, orthogonal=True, full=False)
    full_tensor = tl.cp_to_tensor(cp_ten)
    # matrix for mode 1
    matrix = tl.tensor(rng.random_sample((7, shape[1])))
    # vec for mode 2
    vec = tl.tensor(rng.random_sample(shape[2]))

    # Test cp_mode_dot with matrix
    res = cp_mode_dot(cp_ten, matrix, mode=1, copy=True)
    # Note that if copy=True is not respected, factors will be changes
    # And the next test will fail
    res = tl.cp_to_tensor(res)
    true_res = mode_dot(full_tensor, matrix, mode=1)
    assert_array_almost_equal(true_res, res)

    # Check that the data was indeed copied
    rec = tl.cp_to_tensor(cp_ten)
    assert_array_almost_equal(full_tensor, rec)

    # Test cp_mode_dot with vec
    res = cp_mode_dot(cp_ten, vec, mode=2, copy=True)
    res = tl.cp_to_tensor(res)
    true_res = mode_dot(full_tensor, vec, mode=2)
    assert_equal(res.shape, true_res.shape)
    assert_array_almost_equal(true_res, res)

    # Test cp_mode_dot with vec, keeping the contracted mode
    res = cp_mode_dot(cp_ten, vec, mode=2, keep_dim=True, copy=True)
    res = tl.cp_to_tensor(res)
    true_res = tl.reshape(mode_dot(full_tensor, vec, mode=2), shape[:2] + (1,))
    assert_equal(res.shape, true_res.shape)
    assert_array_almost_equal(true_res, res)


def test_cp_norm():
    """Test for cp_norm"""
    shape = (8, 5, 6, 4)
    rank = 25
    cp_tensor = random_cp(shape=shape, rank=rank, full=False, normalise_factors=True)
    tol = 10e-5
    rec = tl.cp_to_tensor(cp_tensor)
    true_res = tl.norm(rec, 2)
    res = cp_norm(cp_tensor)
    assert_(tl.abs(true_res - res) <= tol)


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
@pytest.mark.parametrize("complex_factors", [False, True])
@pytest.mark.parametrize("weights", [[1j, 0], [1 + 2j, -2 + 0.5j], [1, -2], None])
def test_cp_norm_complex_weights(dtype, complex_factors, weights):
    dtype = getattr(tl, dtype)
    factor_data = [
        np.array([[1, 2], [3, -1]]),
        np.array([[0.5, 4], [2, -3], [1, 2]]),
    ]
    if complex_factors:
        factor_data[0] = factor_data[0] + 1j * np.array([[2, -1], [0.5, 3]])
        factor_data[1] = factor_data[1] + 1j * np.array([[1, 0], [2, 1], [-1, 0.5]])
    factors = [tl.tensor(factor, dtype=dtype) for factor in factor_data]
    weights = None if weights is None else tl.tensor(weights, dtype=dtype)
    dense = cp_to_tensor((weights, factors))
    expected = tl.sqrt(tl.sum(tl.abs(dense) ** 2))

    result = cp_norm((weights, factors))
    assert_equal(tl.context(result)["dtype"], tl.context(expected)["dtype"])
    assert_allclose(result, expected, rtol=1e-5, atol=1e-5)
    assert_allclose(CPTensor((weights, factors)).norm(), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("weights", [[1, -2], None])
def test_cp_norm_real_dtype(dtype, weights):
    dtype = getattr(tl, dtype)
    factors = [
        tl.tensor([[1, 2], [3, -1]], dtype=dtype),
        tl.tensor([[0.5, 4], [2, -3], [1, 2]], dtype=dtype),
    ]
    weights = None if weights is None else tl.tensor(weights, dtype=dtype)
    expected = tl.norm(cp_to_tensor((weights, factors)))
    result = cp_norm((weights, factors))
    assert_equal(tl.context(result)["dtype"], dtype)
    assert_allclose(result, expected, rtol=1e-5, atol=1e-5)
    assert_allclose(CPTensor((weights, factors)).norm(), expected, rtol=1e-5, atol=1e-5)


def testvalidate_cp_rank():
    """Test validate_cp_rank with random sizes"""
    tensor_shape = tuple(np.random.randint(1, 100, size=4))
    n_param_tensor = np.prod(tensor_shape)

    # Rounding = floor
    rank = validate_cp_rank(tensor_shape, rank="same", rounding="floor")
    n_param = _cp_n_param(tensor_shape, rank)
    assert_(n_param <= n_param_tensor)

    # Rounding = ceil
    rank = validate_cp_rank(tensor_shape, rank="same", rounding="ceil")
    n_param = _cp_n_param(tensor_shape, rank)
    assert_(n_param >= n_param_tensor)

    # A small fraction of the parameters should still give a rank of at least 1
    assert_equal(validate_cp_rank((3, 4, 5), rank=0.1), 1)


def test_cp_lstsq_grad():
    """Validate the gradient calculation between a CP and dense tensor."""
    shape = (2, 3, 4)
    rank = 2
    cp_tensor = random_cp(shape, rank, normalise_factors=False)

    # If we're taking the gradient of comparison with self it should be 0
    cp_grad = cp_lstsq_grad(cp_tensor, cp_to_tensor(cp_tensor))
    assert_(cp_norm(cp_grad) <= 10e-5)

    # Check that we can solve for a direction of descent
    dense = random_cp(shape, rank, full=True, normalise_factors=False)
    cost_before = tl.norm(cp_to_tensor(cp_tensor) - dense)

    cp_grad = cp_lstsq_grad(cp_tensor, dense)
    cp_new = CPTensor(cp_tensor)
    for ii in range(len(shape)):
        cp_new.factors[ii] = cp_tensor.factors[ii] - 1e-3 * cp_grad.factors[ii]

    cost_after = tl.norm(cp_to_tensor(cp_new) - dense)
    assert_(cost_before > cost_after)


def test_cp_copy():
    shape = (3, 4, 5)
    rank = 4
    cp_tensor = random_cp(shape, rank)
    weights, factors = cp_tensor
    weights_normalized, factors_normalized = cp_normalize(cp_tensor.cp_copy())
    # Check that modifying copy tensor doesn't change the original tensor
    assert_array_almost_equal(cp_to_tensor((weights, factors)), cp_to_tensor(cp_tensor))


def test_cp_permute_factors():
    """Test cp_permute_factors function ."""
    shape = (3, 4, 5)
    rank = 4

    # one target cp tensor
    cp_tensor_1 = random_cp(shape, rank)
    cp_tensor_2 = random_cp(shape, rank)
    permuted_cp_tensor, permutation = cp_permute_factors(cp_tensor_1, cp_tensor_2)
    assert_array_almost_equal(
        cp_to_tensor(cp_tensor_2), cp_to_tensor(permuted_cp_tensor)
    )

    # two target cp tensors
    cp_tensor_2 = cp_tensor_1.cp_copy()
    cp_tensor_3 = cp_tensor_1.cp_copy()

    col_order_1 = [1, 0, 3, 2]
    for f in range(3):
        cp_tensor_2.factors[f] = cp_tensor_2.factors[f][:, col_order_1]

    col_order_2 = [3, 1, 2, 0]
    for f in range(3):
        cp_tensor_3.factors[f] = cp_tensor_3.factors[f][:, col_order_2]

    cp_tensors, permutation = cp_permute_factors(
        cp_tensor_1, [cp_tensor_2, cp_tensor_3]
    )
    assert_array_almost_equal(permutation[0], col_order_1)
    assert_array_almost_equal(permutation[1], col_order_2)
    assert_array_almost_equal(cp_to_tensor(cp_tensors[0]), cp_to_tensor(cp_tensor_2))
    assert_array_almost_equal(cp_to_tensor(cp_tensors[1]), cp_to_tensor(cp_tensor_3))


def test_cp_norm_vector_factors():
    vectors = [tl.tensor([1.0, -2.0]), tl.tensor([3.0, 4.0, -5.0])]
    for columns in [(False, False), (True, False), (False, True), (True, True)]:
        factors = [
            tl.reshape(f, (-1, 1)) if column else f
            for f, column in zip(vectors, columns)
        ]
        for weight in [None, 0.0, -2.0, 3.0]:
            weights = None if weight is None else tl.tensor([weight])
            expected = (
                tl.norm(vectors[0])
                * tl.norm(vectors[1])
                * (1 if weight is None else abs(weight))
            )
            np.testing.assert_allclose(
                tl.to_numpy(cp_norm((weights, factors))),
                tl.to_numpy(expected),
                rtol=1e-6,
            )
            np.testing.assert_allclose(
                tl.to_numpy(CPTensor((weights, factors)).norm()),
                tl.to_numpy(expected),
                rtol=1e-6,
            )


@pytest.mark.parametrize("copy", [False, True])
@pytest.mark.parametrize("with_weights", [False, True])
@pytest.mark.parametrize("operation", ["matrix", "vector", "keep_dim"])
def test_cp_mode_dot_tuple_input(copy, with_weights, operation):
    rng = tl.check_random_state(1234)
    factors = [tl.tensor(rng.normal(size=(size, 2))) for size in (2, 3, 4)]
    weights = tl.tensor([2.0, -1.0], **tl.context(factors[0])) if with_weights else None
    cp = (weights, factors)
    dense = cp_to_tensor(cp)
    operand = tl.tensor(
        (
            [[1.0, 2.0, -1.0], [0.0, 1.0, 3.0]]
            if operation == "matrix"
            else [1.0, 2.0, -1.0]
        ),
        **tl.context(factors[0]),
    )
    result = cp_mode_dot(
        cp, operand, mode=1, keep_dim=operation == "keep_dim", copy=copy
    )
    expected = mode_dot(dense, operand, mode=1)
    if operation == "keep_dim":
        expected = tl.reshape(expected, (2, 1, 4))
    assert_(isinstance(result, CPTensor))
    assert_equal(result.shape, tl.shape(expected))
    assert_array_almost_equal(cp_to_tensor(result), expected)
    if copy:
        assert_array_almost_equal(cp_to_tensor(cp), dense)


@pytest.mark.parametrize("mode", [0, 1, 2])
@pytest.mark.parametrize("with_weights", [False, True])
@pytest.mark.parametrize("custom_summary", [False, True])
def test_cp_flip_sign_zero_summary(mode, with_weights, custom_summary):
    factors = [
        tl.tensor([[1.0, 2.0], [3.0, -2.0]]),
        tl.tensor([[1.0, 1.0], [-1.0, 2.0]]),
        tl.tensor([[2.0, 1.0], [0.0, -3.0]]),
    ]
    weights = tl.tensor([2.0, -3.0]) if with_weights else None
    cp = (weights, factors)
    expected = cp_to_tensor(cp)
    summary = tl.sum if custom_summary else None
    result = cp_flip_sign(cp, mode=mode, func=summary)
    assert_array_almost_equal(cp_to_tensor(result), expected)
    assert_(tl.all(result.weights >= 0))
    for i, factor in enumerate(result.factors):
        if i != mode:
            assert_(tl.all(tl.mean(factor, axis=0) >= 0))


@pytest.mark.parametrize("copy", [False, True])
@pytest.mark.parametrize("mode", [0, -1])
@pytest.mark.parametrize("weighted", [False, True])
def test_cp_mode_dot_contracts_only_mode(copy, mode, weighted):
    """The last vector contraction returns the dense scalar and preserves the input."""
    cp = random_cp(shape=(3,), rank=2, random_state=1234)
    if not weighted:
        cp = CPTensor((None, cp.factors))
    factor = tl.copy(cp.factors[0])
    vector = random_tensor((3,), random_state=4321)
    expected = tl.dot(cp.to_tensor(), vector)
    for as_object in [False, True]:
        result = (
            cp.mode_dot(vector, mode, copy=copy)
            if as_object
            else cp_mode_dot(cp, vector, mode, copy=copy)
        )
        assert tl.shape(result) == ()
        assert_array_almost_equal(result, expected)
        assert cp.shape == (3,)
        assert len(cp.factors) == 1
        assert_array_equal(cp.factors[0], factor)
    kept = cp_mode_dot(cp, vector, mode, keep_dim=True, copy=True)
    assert kept.shape == (1,)
    assert_array_almost_equal(kept.to_tensor(), tl.reshape(expected, (1,)))

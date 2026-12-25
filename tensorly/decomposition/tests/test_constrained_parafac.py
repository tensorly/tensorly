import numpy as np
import pytest
from ...cp_tensor import cp_to_tensor, CPTensor
from .._constrained_cp import (
    constrained_parafac,
    initialize_constrained_parafac,
    ConstrainedCP,
)
from ... import backend as T
from ...testing import (
    assert_,
    assert_array_almost_equal,
    assert_class_wrapper_correctly_passes_arguments,
)
from ...random import random_cp


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("device", [None, "cuda"])
def test_constrained_parafac_preserves_context(dtype, device):
    context = {"dtype": getattr(T, dtype)}
    if device is not None:
        if T.get_backend() != "pytorch":
            pytest.skip("Explicit CUDA device selection requires the PyTorch backend")
        import torch

        if not torch.cuda.is_available():
            pytest.skip("CUDA is not available")
        context["device"] = device

    tensor = T.tensor(
        np.arange(1, 5)[:, None, None] * np.arange(1, 4)[None, :, None] * [1, 2],
        **context,
    )
    decomposition = constrained_parafac(
        tensor,
        rank=1,
        init="random",
        random_state=0,
        non_negative=True,
        n_iter_max=4,
        n_iter_max_inner=200,
        tol_outer=0,
    )
    for factor in decomposition.factors:
        assert T.context(factor) == T.context(tensor)
        assert T.all(factor >= 0)
    assert_array_almost_equal(cp_to_tensor(decomposition), tensor, decimal=4)


def test_constrained_parafac_does_not_stop_when_only_admm_is_feasible():
    """An exact ADMM split is not convergence of the outer CP optimization."""
    rng = np.random.RandomState(623)
    shape = (8, 7, 6)
    tensor = cp_to_tensor(
        random_cp(shape, rank=2, random_state=rng, normalise_factors=False)
    )
    tensor += T.tensor(0.001 * rng.random_sample(shape), **T.context(tensor))
    init = random_cp(shape, rank=2, random_state=1, normalise_factors=False)

    _, errors = constrained_parafac(
        tensor,
        rank=2,
        init=init,
        non_negative=True,
        tol_outer=1e-8,
        n_iter_max=12,
        return_errors=True,
    )

    # The split is already feasible after two iterations, while the
    # reconstruction error is still falling substantially.
    assert len(errors) > 2
    assert float(T.to_numpy(errors[-1])) < float(T.to_numpy(errors[1])) - 1e-3


def test_constrained_parafac_l1_factor_collapse():
    """An l1 penalty can shrink a factor to zero; the ADMM solve must not become singular."""
    rng = np.random.RandomState(0)
    tensor = T.tensor(rng.random_sample((6, 8, 10)))

    factors = constrained_parafac(tensor, rank=3, l1_reg=0.05, random_state=0)[1]

    for factor in factors:
        assert np.all(np.isfinite(T.to_numpy(factor)))


def test_constrained_parafac_nonnegative(monkeypatch):
    """Test for the CANDECOMP-PARAFAC decomposition with ADMM under nonnegativity constraints"""
    rng = T.check_random_state(1234)
    tol_norm_2 = 0.5
    tol_max_abs = 0.5
    rank = 3
    init = "random"
    weights_init, factors_init = initialize_constrained_parafac(
        T.zeros([6, 8, 4]), rank, non_negative=True, init=init
    )
    tensor = cp_to_tensor((weights_init, factors_init))
    for i in range(len(factors_init)):
        factors_init[i] += T.tensor(
            0.1 * rng.random_sample(T.shape(factors_init[i])),
            **T.context(factors_init[i]),
        )
    tensor_init = CPTensor((weights_init, factors_init))
    nn_res, errors = constrained_parafac(
        tensor,
        non_negative=True,
        rank=rank,
        init=tensor_init,
        random_state=rng,
        return_errors=True,
    )
    # Make sure all components are positive
    _, nn_factors = nn_res
    for factor in nn_factors:
        assert_(T.all(factor >= 0))
    nn_res = cp_to_tensor(nn_res)

    error = T.norm(nn_res - tensor, 2)
    error /= T.norm(tensor, 2)
    assert_(
        error < tol_norm_2,
        f"norm 2 of reconstruction higher = {error} than tolerance={tol_norm_2}",
    )
    # Test the max abs difference between the reconstruction and the tensor
    assert_(
        T.max(T.abs(nn_res - tensor)) < tol_max_abs,
        f"abs norm of reconstruction error = {T.max(T.abs(nn_res - tensor))} higher than tolerance={tol_max_abs}",
    )
    assert_class_wrapper_correctly_passes_arguments(
        monkeypatch,
        constrained_parafac,
        ConstrainedCP,
        ignore_args={"return_errors"},
        rank=3,
    )


def test_constrained_parafac_l1():
    """Test for the CANDECOMP-PARAFAC decomposition with ADMM and l1 regularization"""
    rng = T.check_random_state(1234)
    tol_norm_2 = 0.5
    tol_max_abs = 0.5
    rank = 3
    init = "random"
    weights_init, factors_init = initialize_constrained_parafac(
        T.zeros([6, 8, 4]), rank, l1_reg=1e-3, init=init
    )
    tensor = cp_to_tensor((weights_init, factors_init))
    for i in range(len(factors_init)):
        factors_init[i] += T.tensor(
            0.1 * rng.random_sample(T.shape(factors_init[i])),
            **T.context(factors_init[i]),
        )
    tensor_init = CPTensor((weights_init, factors_init))
    res, errors = constrained_parafac(
        tensor,
        l1_reg=1e-3,
        rank=rank,
        init=tensor_init,
        random_state=rng,
        return_errors=True,
        tol_outer=1e-16,
        # tol_outer=1e-16 never triggers early stopping (especially on
        # backends with lower numerical precision, e.g. jax/tensorflow), so
        # this always runs the full n_iter_max. 50 already reaches well
        # within tol_norm_2/tol_max_abs below; no need for 1000.
        n_iter_max=50,
    )
    res = cp_to_tensor(res)
    error = T.norm(res - tensor, 2)
    error /= T.norm(tensor, 2)
    assert_(
        error < tol_norm_2,
        f"norm 2 of reconstruction higher = {error} than tolerance={tol_norm_2}",
    )
    # Test the max abs difference between the reconstruction and the tensor
    assert_(
        T.max(T.abs(res - tensor)) < tol_max_abs,
        f"abs norm of reconstruction error = {T.max(T.abs(res - tensor))} higher than tolerance={tol_max_abs}",
    )


def test_constrained_parafac_l2():
    """Test for the CANDECOMP-PARAFAC decomposition with ADMM and l2 norm regularization"""
    rng = T.check_random_state(1234)
    tol_norm_2 = 0.5
    tol_max_abs = 0.5
    rank = 3
    init = "random"
    weights_init, factors_init = initialize_constrained_parafac(
        T.zeros([6, 8, 4]), rank, l2_reg=1e-2, init=init
    )
    tensor = cp_to_tensor((weights_init, factors_init))
    for i in range(len(factors_init)):
        factors_init[i] += T.tensor(
            0.1 * rng.random_sample(T.shape(factors_init[i])),
            **T.context(factors_init[i]),
        )
    tensor_init = CPTensor((weights_init, factors_init))
    res, errors = constrained_parafac(
        tensor,
        l2_reg=1e-2,
        rank=rank,
        init=tensor_init,
        random_state=rng,
        return_errors=True,
        tol_outer=1 - 16,
    )
    res = cp_to_tensor(res)
    error = T.norm(res - tensor, 2)
    error /= T.norm(tensor, 2)
    assert_(
        error < tol_norm_2,
        f"norm 2 of reconstruction higher = {error} than tolerance={tol_norm_2}",
    )
    # Test the max abs difference between the reconstruction and the tensor
    assert_(
        T.max(T.abs(res - tensor)) < tol_max_abs,
        f"abs norm of reconstruction error = {T.max(T.abs(res - tensor))} higher than tolerance={tol_max_abs}",
    )


def test_constrained_parafac_group_lasso():
    """Test for the CANDECOMP-PARAFAC decomposition with row-wise group lasso regularization"""
    rng = T.check_random_state(1234)
    tol_norm_2 = 0.5
    tol_max_abs = 0.5
    rank = 3
    init = "random"
    weights_init, factors_init = initialize_constrained_parafac(
        T.zeros([6, 8, 4]), rank, group_lasso=[1e-3, 1e-3, 1e-3], init=init
    )
    tensor = cp_to_tensor((weights_init, factors_init))
    for i in range(len(factors_init)):
        factors_init[i] += T.tensor(
            0.1 * rng.random_sample(T.shape(factors_init[i])),
            **T.context(factors_init[i]),
        )
    tensor_init = CPTensor((weights_init, factors_init))
    res, errors = constrained_parafac(
        tensor,
        group_lasso=[1e-3, 1e-3, 1e-3],
        rank=rank,
        init=tensor_init,
        random_state=rng,
        return_errors=True,
        tol_outer=1e-16,
        # tol_outer=1e-16 never triggers early stopping (especially on
        # backends with lower numerical precision, e.g. jax/tensorflow), so
        # this always runs the full n_iter_max. 50 already reaches well
        # within tol_norm_2/tol_max_abs below; no need for 1000.
        n_iter_max=50,
    )
    res = cp_to_tensor(res)
    error = T.norm(res - tensor, 2)
    error /= T.norm(tensor, 2)
    assert_(
        error < tol_norm_2,
        f"norm 2 of reconstruction higher = {error} than tolerance={tol_norm_2}",
    )
    # Test the max abs difference between the reconstruction and the tensor
    assert_(
        T.max(T.abs(res - tensor)) < tol_max_abs,
        f"abs norm of reconstruction error = {T.max(T.abs(res - tensor))} higher than tolerance={tol_max_abs}",
    )


def test_constrained_parafac_squared_l2():
    """Test for the CANDECOMP-PARAFAC decomposition with ADMM and squared l2 norm regularization"""
    rng = T.check_random_state(1234)
    tol_norm_2 = 0.5
    tol_max_abs = 0.5
    rank = 3
    init = "random"
    weights_init, factors_init = initialize_constrained_parafac(
        T.zeros([6, 8, 4]), rank, l2_square_reg=1e-2, init=init
    )
    tensor = cp_to_tensor((weights_init, factors_init))
    for i in range(len(factors_init)):
        factors_init[i] += T.tensor(
            0.1 * rng.random_sample(T.shape(factors_init[i])),
            **T.context(factors_init[i]),
        )
    tensor_init = CPTensor((weights_init, factors_init))
    res, errors = constrained_parafac(
        tensor,
        l2_square_reg=1e-2,
        rank=rank,
        init=tensor_init,
        random_state=rng,
        return_errors=True,
        tol_outer=1 - 16,
    )
    res = cp_to_tensor(res)
    error = T.norm(res - tensor, 2)
    error /= T.norm(tensor, 2)
    assert_(
        error < tol_norm_2,
        f"norm 2 of reconstruction higher = {error} than tolerance={tol_norm_2}",
    )
    # Test the max abs difference between the reconstruction and the tensor
    assert_(
        T.max(T.abs(res - tensor)) < tol_max_abs,
        f"abs norm of reconstruction error = {T.max(T.abs(res - tensor))} higher than tolerance={tol_max_abs}",
    )


def test_constrained_parafac_complex():
    """Test for the CANDECOMP-PARAFAC decomposition with ADMM on a complex tensor"""
    if T.get_backend() in ["tensorflow", "paddle"]:
        pytest.skip("Complex tensors are not supported on this backend")

    rng = np.random.default_rng(0)
    tol = 1e-3
    factors = [
        T.tensor(rng.standard_normal((n, 2)) + 1j * rng.standard_normal((n, 2)))
        for n in (5, 6, 7)
    ]
    tensor = cp_to_tensor((None, factors))

    res, errors = constrained_parafac(
        tensor, rank=2, l2_square_reg=1e-8, n_iter_max=200, return_errors=True
    )
    error = T.norm(cp_to_tensor(res) - tensor, 2)
    error /= T.norm(tensor, 2)
    assert_(
        error < tol,
        f"norm 2 of reconstruction higher = {error} than tolerance={tol}",
    )
    assert_(
        abs(errors[-1] - error) < tol,
        f"reported error = {errors[-1]} differs from reconstruction error = {error}",
    )


def test_constrained_parafac_monotonicity():
    """Test for the CANDECOMP-PARAFAC decomposition with ADMM under monotonicity constraints"""
    rng = T.check_random_state(1234)
    rank = 3
    init = "random"
    tensor_init = initialize_constrained_parafac(
        T.zeros([6, 8, 4]), rank, monotonicity=True, init=init
    )
    tensor = cp_to_tensor(tensor_init)
    _, factors = constrained_parafac(
        tensor, monotonicity=True, rank=rank, init=tensor_init, random_state=rng
    )
    # Testing if estimated factors are monotonic
    for factor in factors:
        assert_(np.all(np.diff(T.to_numpy(factor), axis=0) >= 0))


def test_constrained_parafac_rank_one_simplex():
    rng = T.check_random_state(1234)
    tensor = T.tensor(rng.random_sample((4, 5, 3)))
    _, factors = constrained_parafac(
        tensor, rank=1, simplex=1.0, n_iter_max=5, random_state=rng
    )
    for factor, size in zip(factors, (4, 5, 3)):
        assert_(T.shape(factor) == (size, 1))
        assert_array_almost_equal(T.sum(factor, axis=0), T.ones(1), decimal=3)


def test_constrained_parafac_simplex():
    """Test for the CANDECOMP-PARAFAC decomposition with ADMM simplex constraint"""
    rng = T.check_random_state(1234)
    rank = 3
    init = "random"
    weights_init, factors_init = initialize_constrained_parafac(
        T.zeros([6, 8, 4]), rank, simplex=[3, 3, 3], init=init
    )
    tensor = cp_to_tensor((weights_init, factors_init))
    for i in range(len(factors_init)):
        factors_init[i] += T.tensor(
            0.1 * rng.random_sample(T.shape(factors_init[i])),
            **T.context(factors_init[i]),
        )
    tensor_init = CPTensor((weights_init, factors_init))
    # The default tol_outer may not be met on backends with lower numerical
    # precision (e.g. jax/tensorflow), letting this run to the default
    # n_iter_max=100; the decimal=0 assertion below is reached well before
    # that, so cap it explicitly to bound worst-case cost.
    _, factors = constrained_parafac(
        tensor,
        simplex=[3, 3, 3],
        rank=rank,
        init=tensor_init,
        random_state=rng,
        n_iter_max=25,
    )
    for factor in factors:
        assert_array_almost_equal(np.sum(T.to_numpy(factor), axis=0)[0], 3, decimal=0)


def test_constrained_parafac_normalize():
    """Test for the CANDECOMP-PARAFAC decomposition with ADMM under normalization constraints"""
    rng = T.check_random_state(1234)
    rank = 3
    init = "random"
    weights_init, factors_init = initialize_constrained_parafac(
        T.zeros([6, 8, 4]), rank, normalize=True, init=init, random_state=rng
    )
    tensor = cp_to_tensor((weights_init, factors_init))
    for i in range(len(factors_init)):
        factors_init[i] += T.tensor(
            0.1 * rng.random_sample(T.shape(factors_init[i])),
            **T.context(factors_init[i]),
        )
    tensor_init = CPTensor((weights_init, factors_init))
    res, errors = constrained_parafac(
        tensor,
        normalize=True,
        rank=rank,
        init=tensor_init,
        random_state=rng,
        return_errors=True,
    )
    # The normalize constraint divides by the maximum absolute value
    for i in range(len(factors_init)):
        assert_array_almost_equal(T.max(T.abs(res.factors[i])), 1.0)


def test_constrained_parafac_soft_sparsity():
    """Test for the CANDECOMP-PARAFAC decomposition with ADMM under soft_sparsity constraints"""
    rng = T.check_random_state(1234)
    rank = 3
    init = "random"
    weights_init, factors_init = initialize_constrained_parafac(
        T.zeros([6, 8, 4]), rank, soft_sparsity=[1, 1, 1], init=init
    )
    tensor = cp_to_tensor((weights_init, factors_init))
    for i in range(len(factors_init)):
        factors_init[i] += T.tensor(
            0.1 * rng.random_sample(T.shape(factors_init[i])),
            **T.context(factors_init[i]),
        )
    tensor_init = CPTensor((weights_init, factors_init))
    res = constrained_parafac(
        tensor, soft_sparsity=[1, 1, 1], rank=rank, init=tensor_init, random_state=rng
    )
    # Check if factors have l1 norm smaller than threshold
    for i in range(len(factors_init)):
        assert_(np.all(T.to_numpy(T.norm(res.factors[i], 1, axis=0))) <= 1)


def test_constrained_parafac_unimodality():
    """Test for the CANDECOMP-PARAFAC decomposition with ADMM under unimodality constraints"""
    rng = T.check_random_state(1234)
    rank = 3
    init = "random"
    tensor_init = initialize_constrained_parafac(
        T.zeros([6, 8, 4]), rank, unimodality=True, init=init
    )
    tensor = cp_to_tensor(tensor_init)
    _, factors = constrained_parafac(
        tensor,
        unimodality=True,
        rank=rank,
        init=tensor_init,
        n_iter_max=2,
        random_state=rng,
    )
    for factor in factors:
        max_location = T.argmax(factor[:, 0])
        assert_(
            np.all(np.diff(T.to_numpy(factor)[: int(max_location), 0], axis=0) >= 0)
        )
        assert_(
            np.all(np.diff(T.to_numpy(factor)[int(max_location) :, 0], axis=0) <= 0)
        )


def test_constrained_parafac_normalized_sparsity():
    """Test for the CANDECOMP-PARAFAC decomposition with ADMM under normalized sparsity constraints"""
    rng = T.check_random_state(1234)
    rank = 3
    init = "random"
    weights_init, factors_init = initialize_constrained_parafac(
        T.zeros([6, 8, 4]), rank, normalized_sparsity=[5, 5, 5], init=init
    )
    tensor = cp_to_tensor((weights_init, factors_init))
    for i in range(len(factors_init)):
        factors_init[i] += T.tensor(
            0.1 * rng.random_sample(T.shape(factors_init[i])),
            **T.context(factors_init[i]),
        )
    tensor_init = CPTensor((weights_init, factors_init))
    res, errors = constrained_parafac(
        tensor,
        normalized_sparsity=[5, 5, 5],
        rank=rank,
        init=tensor_init,
        random_state=rng,
        return_errors=True,
    )
    # Check if factors are normalized and k-sparse
    for i in range(len(factors_init)):
        assert_array_almost_equal(T.norm(res.factors[i]), 1, decimal=6)
        assert_(T.count_nonzero(res.factors[i]) == 5)


def test_constrained_parafac_hard_sparsity():
    """Test for the CANDECOMP-PARAFAC decomposition with ADMM normalized sparsity constraint"""
    rng = T.check_random_state(1234)
    rank = 3
    init = "random"
    weights_init, factors_init = initialize_constrained_parafac(
        T.zeros([6, 8, 4]), rank, hard_sparsity=[5, 5, 5], init=init
    )
    tensor = cp_to_tensor((weights_init, factors_init))
    for i in range(len(factors_init)):
        factors_init[i] += T.tensor(
            0.1 * rng.random_sample(T.shape(factors_init[i])),
            **T.context(factors_init[i]),
        )
    tensor_init = CPTensor((weights_init, factors_init))
    res, errors = constrained_parafac(
        tensor,
        hard_sparsity=[5, 5, 5],
        rank=rank,
        init=tensor_init,
        random_state=rng,
        return_errors=True,
        tol_outer=1 - 16,
    )
    # Check if factors are normalized and k-sparse
    for i in range(len(factors_init)):
        assert_(T.count_nonzero(res.factors[i]) == 5)


def test_constrained_parafac_smoothness():
    """Test for the CANDECOMP-PARAFAC decomposition with smoothness constraint"""
    rng = T.check_random_state(1234)
    tol_norm = 0.5
    tol_max_abs = 0.5
    rank = 3
    init = "random"
    weightsinit, facinit = initialize_constrained_parafac(
        T.zeros([6, 8, 4]), rank, init=init, smoothness=0.01
    )
    tensor = cp_to_tensor((weightsinit, facinit))
    for i in range(len(facinit)):
        facinit[i] += T.tensor(
            0.1 * rng.random_sample(T.shape(facinit[i])), **T.context(facinit[i])
        )
    tensorinit = CPTensor((weightsinit, facinit))
    res, errors = constrained_parafac(
        tensor,
        smoothness=0.01,
        rank=rank,
        init=tensorinit,
        random_state=rng,
        return_errors=True,
    )
    res = cp_to_tensor(res)
    error = T.norm(res - tensor, 2)
    error /= T.norm(tensor, 2)
    assert_(
        error < tol_norm,
        f"norm 2 of reconstruction higher = {error} than tolerance={tol_norm}",
    )
    # Test the max abs difference between the reconstruction and the tensor
    assert_(
        T.max(T.abs(res - tensor)) < tol_max_abs,
        f"abs norm of reconstruction error = {T.max(T.abs(res - tensor))} higher than tolerance={tol_max_abs}",
    )


def test_constrained_parafac_random_initialization_seed():
    """An explicit seed makes random initialization reproducible."""
    tensor = T.zeros((3, 4, 2))
    first = initialize_constrained_parafac(tensor, 2, init="random", random_state=1234)
    second = initialize_constrained_parafac(tensor, 2, init="random", random_state=1234)
    assert_array_almost_equal(first.weights, second.weights)
    for first_factor, second_factor in zip(first.factors, second.factors):
        assert_array_almost_equal(first_factor, second_factor)


def test_constrained_parafac_svd_init_rank_above_unfolding_columns():
    """SVD init pads the factors when an unfolding has fewer columns than the rank"""
    tensor = T.tensor(np.arange(20, dtype=float).reshape(5, 2, 2))

    for rank in (5, 6):
        out = constrained_parafac(
            tensor, rank=rank, init="svd", non_negative=True, n_iter_max=2
        )
        shapes = [tuple(T.shape(f)) for f in out.factors]
        assert shapes == [(5, rank), (2, rank), (2, rank)]

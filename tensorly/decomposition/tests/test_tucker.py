import pytest
import numpy as np
import tensorly as tl
from .._tucker import (
    initialize_tucker,
    tucker,
    partial_tucker,
    non_negative_tucker,
    non_negative_tucker_hals,
    Tucker,
    Tucker_NN,
    Tucker_NN_HALS,
)
from ...tucker_tensor import tucker_to_tensor
from ...tenalg import multi_mode_dot
from ...random import random_tucker
from ...testing import (
    assert_array_almost_equal,
    assert_equal,
    assert_,
    assert_array_equal,
    assert_class_wrapper_correctly_passes_arguments,
)


def test_partial_tucker():
    """Test for the Partial Tucker decomposition"""
    rng = tl.check_random_state(1234)
    tol_norm_2 = 10e-3
    tol_max_abs = 10e-1
    tensor = tl.tensor(rng.random_sample((3, 4, 3)))
    modes = [1, 2]
    (core, factors), rec_errors = partial_tucker(
        tensor, rank=None, modes=modes, n_iter_max=200, verbose=True
    )
    reconstructed_tensor = multi_mode_dot(core, factors, modes=modes)
    norm_rec = tl.norm(reconstructed_tensor, 2)
    norm_tensor = tl.norm(tensor, 2)
    assert_((norm_rec - norm_tensor) / norm_rec < tol_norm_2)

    # Test the max abs difference between the reconstruction and the tensor
    assert_(tl.max(tl.abs(norm_rec - norm_tensor)) < tol_max_abs)

    # Test the shape of the core and factors
    ranks = [3, 1]
    (core, factors), rec_errors = partial_tucker(
        tensor, rank=ranks, modes=modes, n_iter_max=100, verbose=1
    )
    for i, rank in enumerate(ranks):
        assert_equal(
            factors[i].shape,
            (tensor.shape[i + 1], ranks[i]),
            err_msg=f"factors[i].shape = {factors[i].shape}, expected {(tensor.shape[i + 1], ranks[i])}",
        )
    assert_equal(
        core.shape,
        [tensor.shape[0]] + ranks,
        err_msg=f"core.shape = {core.shape}, expected {[tensor.shape[0]] + ranks}",
    )

    # Test random_state fixes the core and the factor matrices
    (core1, factors1), rec_errors = partial_tucker(
        tensor,
        rank=ranks,
        modes=modes,
        random_state=0,
        init="random",
    )
    (core2, factors2), rec_errors = partial_tucker(
        tensor,
        rank=ranks,
        modes=modes,
        random_state=0,
        init="random",
    )
    assert_array_equal(core1, core2)
    for factor1, factor2 in zip(factors1, factors2):
        assert_array_equal(factor1, factor2)


@pytest.mark.parametrize("modes", [(0, 1), (1, 2), (0, 2), (2, 0)])
def test_partial_tucker_random_initial_core_shape(modes):
    """Random initialization keeps the axes that are not decomposed."""
    tensor = tl.ones((4, 5, 6))
    ranks = (2, 3)

    core, factors = initialize_tucker(
        tensor, ranks, modes, random_state=0, init="random"
    )

    shape = list(tensor.shape)
    for mode, rank, factor in zip(modes, ranks, factors):
        shape[mode] = rank
        assert tl.shape(factor) == (tensor.shape[mode], rank)
    assert tl.shape(core) == tuple(shape)
    assert tl.context(core) == tl.context(tensor)


@pytest.mark.parametrize("modes", [(0, 1), (1, 2), (0, 2)])
def test_partial_tucker_random_all_observed(modes):
    """An all-observed mask agrees with unmasked random initialization."""
    tensor = tl.tensor(tl.check_random_state(0).random_sample((4, 5, 6)))
    kwargs = dict(rank=(2, 3), modes=modes, init="random", random_state=1, n_iter_max=3)

    mask = tl.ones(tensor.shape, **tl.context(tensor))
    (core, factors), _ = partial_tucker(tensor, mask=mask, **kwargs)
    (expected_core, expected_factors), _ = partial_tucker(tensor, **kwargs)

    assert_array_equal(core, expected_core)
    for factor, expected_factor in zip(factors, expected_factors):
        assert_array_equal(factor, expected_factor)


def test_tucker(monkeypatch):
    """Test for the Tucker decomposition"""
    rng = tl.check_random_state(1234)

    tol_norm_2 = 10e-3
    tol_max_abs = 10e-1
    tensor = tl.tensor(rng.random_sample((3, 4, 3)))
    core, factors = tucker(tensor, rank=None, n_iter_max=200, verbose=True)
    reconstructed_tensor = tucker_to_tensor((core, factors))
    norm_rec = tl.norm(reconstructed_tensor, 2)
    norm_tensor = tl.norm(tensor, 2)
    assert (norm_rec - norm_tensor) / norm_rec < tol_norm_2

    # Test the max abs difference between the reconstruction and the tensor
    assert tl.max(tl.abs(reconstructed_tensor - tensor)) < tol_max_abs

    # Test the shape of the core and factors
    ranks = [2, 3, 1]
    core, factors = tucker(tensor, rank=ranks, n_iter_max=100, verbose=1)
    for i, rank in enumerate(ranks):
        assert_equal(
            factors[i].shape,
            (tensor.shape[i], ranks[i]),
            err_msg=f"factors[i].shape = {factors[i].shape}, expected {(tensor.shape[i], ranks[i])}",
        )
        assert_equal(
            tl.shape(core)[i],
            rank,
            err_msg=f"core.shape[i] = {core.shape[i]}, expected {rank}",
        )

    # try fixing the core
    factors_init = [tl.copy(f) for f in factors]
    _, factors = tucker(
        tensor,
        rank=ranks,
        init=(core, factors),
        fixed_factors=[1],
        n_iter_max=100,
        verbose=1,
    )
    assert_array_equal(factors[1], factors_init[1])

    # Random and SVD init should converge to a similar solution
    tol_norm_2 = 10e-1
    tol_max_abs = 10e-1

    core_svd, factors_svd = tucker(
        tensor, rank=[3, 4, 3], n_iter_max=200, init="svd", verbose=1
    )
    core_random, factors_random = tucker(
        tensor, rank=[3, 4, 3], n_iter_max=200, init="random", random_state=1234
    )
    rec_svd = tucker_to_tensor((core_svd, factors_svd))
    rec_random = tucker_to_tensor((core_random, factors_random))
    error = tl.norm(rec_svd - rec_random, 2)
    error /= tl.norm(rec_svd, 2)
    assert_(
        error < tol_norm_2, "norm 2 of difference between svd and random init too high"
    )
    assert_(
        tl.max(tl.abs(rec_svd - rec_random)) < tol_max_abs,
        "abs norm of difference between svd and random init too high",
    )
    assert_class_wrapper_correctly_passes_arguments(
        monkeypatch, tucker, Tucker, ignore_args={}, rank=3
    )


@pytest.mark.parametrize("fixed_factors", [[0], [1], [0, 2], [-1]])
def test_tucker_fixed_factors(fixed_factors):
    """Fixed factors without orthonormal columns, and one rank per mode."""
    shape, rank = (6, 7, 8), [2, 3, 4]
    init = random_tucker(shape, rank, random_state=0)

    # Exactly representable data is recovered
    tensor = tucker_to_tensor(init)
    res = tucker(tensor, rank, fixed_factors=fixed_factors, init=init)
    assert_(tl.shape(res.core) == tuple(rank))
    assert_array_almost_equal(tucker_to_tensor(res), tensor, decimal=4)
    for mode in fixed_factors:
        assert_array_almost_equal(res.factors[mode], init.factors[mode])

    # The core is the least-squares one and the last error is the true one
    tensor = tl.tensor(np.random.RandomState(1).random_sample(shape))
    res, errors = tucker(
        tensor, rank, fixed_factors=fixed_factors, init=init, return_errors=True
    )
    pinvs = [tl.tensor(np.linalg.pinv(tl.to_numpy(f))) for f in res.factors]
    assert_array_almost_equal(res.core, multi_mode_dot(tensor, pinvs), decimal=4)
    rec_error = tl.norm(tucker_to_tensor(res) - tensor, 2) / tl.norm(tensor, 2)
    assert_array_almost_equal(errors[-1], rec_error, decimal=4)


def test_tucker_factors_only_init_recomputes_core():
    rng = tl.check_random_state(1234)
    rank = (2, 3, 2)
    core, factors = random_tucker((4, 5, 6), rank=rank, random_state=rng)
    tensor = tucker_to_tensor((core, factors))

    initialized_core, initialized_factors = initialize_tucker(
        tensor,
        rank=rank,
        modes=list(range(tl.ndim(tensor))),
        random_state=rng,
        init=[tl.copy(factor) for factor in factors],
    )

    expected_core = multi_mode_dot(
        tensor, initialized_factors, modes=list(range(tl.ndim(tensor))), transpose=True
    )

    assert_array_equal(initialized_core, expected_core)
    for factor, expected_factor in zip(initialized_factors, factors):
        assert_array_equal(factor, expected_factor)


def test_tucker_runs_with_factors_only_init():
    rng = tl.check_random_state(1234)
    rank = (2, 2, 2)
    core, factors = random_tucker((3, 4, 5), rank=rank, random_state=rng)
    tensor = tucker_to_tensor((core, factors))

    decomposition = tucker(
        tensor,
        rank=rank,
        init=[tl.copy(factor) for factor in factors],
        n_iter_max=5,
    )
    reconstruction_error = tl.norm(tucker_to_tensor(decomposition) - tensor, 2)
    reconstruction_error /= tl.norm(tensor, 2)

    assert_(reconstruction_error < 1e-6)


def test_masked_tucker():
    """Test all-observed masks, ignored outliers, and masked convergence."""
    rng = tl.check_random_state(1234)
    tensor = tl.tensor(rng.random_sample((3, 3, 3)))
    mask = tl.tensor(np.ones((3, 3, 3)))

    mask_fact = tucker(tensor, rank=(2, 2, 2), mask=mask)
    fact = tucker(tensor, rank=(2, 2, 2))
    diff = tucker_to_tensor(mask_fact) - tucker_to_tensor(fact)
    assert_(tl.norm(diff) < 0.001, "norm 2 of reconstruction higher than 0.001")

    # Mask an outlier value, and check that the decomposition ignores it
    tensor = random_tucker((5, 5, 5), (1, 1, 1), full=True, random_state=1234)
    mask = tl.tensor(np.ones((5, 5, 5)))

    mask_tensor = tl.tensor(tensor)
    mask_tensor = tl.index_update(mask_tensor, tl.index[0, 0, 0], 1.0)
    mask = tl.index_update(mask, tl.index[0, 0, 0], 0)

    # We won't use the SVD decomposition, but check that it at least runs successfully
    mask_fact = tucker(mask_tensor, rank=(1, 1, 1), mask=mask, init="svd")
    mask_fact = tucker(
        mask_tensor, rank=(1, 1, 1), mask=mask, init="random", random_state=1234
    )
    mask_err = tl.norm(tucker_to_tensor(mask_fact) - tensor)

    assert_(mask_err < 0.001, "norm 2 of reconstruction higher than 0.001")

    # Check reconstruction and reported errors on a masked low-rank tensor.
    rng = tl.check_random_state(0)
    factors = [rng.normal(size=(size, 2)) for size in (12, 10, 8)]
    tensor = tl.tensor(np.einsum("ir,jr,kr->ijk", *factors), dtype=tl.float64)
    mask = tl.tensor(rng.random_sample(tensor.shape) > 0.3, **tl.context(tensor))
    masked_tensor = tensor * mask
    tensor_norm = tl.norm(tensor)

    decomposition, errors = tucker(
        masked_tensor,
        rank=(2, 2, 2),
        mask=mask,
        tol=1e-8,
        return_errors=True,
    )

    reconstruction = tucker_to_tensor(decomposition)
    assert tl.norm(tensor - reconstruction) / tensor_norm < 1e-5
    assert errors[-1] < 1e-5

    modes = (0, 2)
    (core, factors), errors = partial_tucker(
        masked_tensor, rank=(2, 2), modes=modes, mask=mask, tol=1e-8
    )
    reconstruction = multi_mode_dot(core, factors, modes=modes)
    assert tl.norm(tensor - reconstruction) / tensor_norm < 1e-5
    assert errors[-1] < 1e-5


@pytest.mark.parametrize("init", ["svd", "random"])
@pytest.mark.parametrize("hals", [False, True])
def test_non_negative_tucker(init, hals, monkeypatch):
    """Test for non-negative Tucker"""
    tol_norm_2 = 10e-1
    tol_max_abs = 10e-1
    core, factors = random_tucker((3, 4, 3), rank=[3, 4, 3], non_negative=True)
    tensor = tucker_to_tensor((core, factors))
    if hals:
        nn_method = non_negative_tucker_hals
    else:
        nn_method = non_negative_tucker

    # This outer tol may never trigger early stopping on backends with lower
    # numerical precision (e.g. jax/tensorflow), letting this run to
    # n_iter_max regardless. 40 already reaches well within tol_norm_2/
    # tol_max_abs below for both the hals and multiplicative-update variants.
    nn_core, nn_factors = nn_method(tensor, rank=[3, 4, 3], init=init, n_iter_max=40)

    # Make sure all components are positive
    for factor in nn_factors:
        assert_(tl.all(factor >= 0))
    assert_(tl.all(nn_core >= 0))

    nn_reconstructed_tensor = tucker_to_tensor((nn_core, nn_factors))
    error = tl.norm(tensor - nn_reconstructed_tensor, 2)
    error /= tl.norm(tensor, 2)
    assert_(error < tol_norm_2, "norm 2 of reconstruction error higher than tol")

    # Test the max abs difference between the reconstruction and the tensor
    assert_(
        tl.norm(tensor - nn_reconstructed_tensor, "inf") < tol_max_abs,
        "abs norm of reconstruction error higher than tol",
    )

    # Test for a single rank passed
    # (should be used for all modes)
    rank = 3
    target_shape = (rank,) * tl.ndim(tensor)
    core, factors = nn_method(tensor, rank=rank, n_iter_max=2)
    assert_(
        tl.shape(core) == target_shape,
        f"core has the wrong shape, got {tl.shape(core)}, but expected {target_shape}.",
    )
    for i, f in enumerate(factors):
        expected_shape = (tl.shape(tensor)[i], rank)
        assert_(
            tl.shape(f) == expected_shape,
            f"{i}-th factor has the wrong shape, got {tl.shape(f)}, but expected {expected_shape}.",
        )

    if hals:
        assert_class_wrapper_correctly_passes_arguments(
            monkeypatch,
            non_negative_tucker_hals,
            Tucker_NN_HALS,
            ignore_args={"return_errors"},
            rank=3,
        )
    else:
        assert_class_wrapper_correctly_passes_arguments(
            monkeypatch,
            non_negative_tucker,
            Tucker_NN,
            ignore_args={"return_errors"},
            rank=3,
        )


@pytest.mark.skipif(
    tl.get_backend() == "tensorflow",
    reason="Active set is not supported with the tensorflow backend",
)
@pytest.mark.parametrize("init", ["svd", "random"])
def test_non_negative_tucker_hals_active_set(init):
    """Test non_negative_tucker_hals with algorithm="active_set" (issue #581)"""
    tol_norm_2 = 10e-1
    tol_max_abs = 10e-1
    core, factors = random_tucker((3, 4, 3), rank=[3, 4, 3], non_negative=True)
    tensor = tucker_to_tensor((core, factors))

    nn_core, nn_factors = non_negative_tucker_hals(
        tensor, rank=[3, 4, 3], init=init, n_iter_max=40, algorithm="active_set"
    )

    # Make sure all components are non-negative
    for factor in nn_factors:
        assert_(tl.all(factor >= 0))
    assert_(tl.all(nn_core >= 0))

    nn_reconstructed_tensor = tucker_to_tensor((nn_core, nn_factors))
    error = tl.norm(tensor - nn_reconstructed_tensor, 2)
    error /= tl.norm(tensor, 2)
    assert_(error < tol_norm_2, "norm 2 of reconstruction error higher than tol")
    assert_(
        tl.norm(tensor - nn_reconstructed_tensor, "inf") < tol_max_abs,
        "abs norm of reconstruction error higher than tol",
    )

    # A single rank is used for all modes
    rank = 3
    core, factors = non_negative_tucker_hals(
        tensor, rank=rank, n_iter_max=2, algorithm="active_set"
    )
    assert_(tl.shape(core) == (rank,) * tl.ndim(tensor))
    for i, f in enumerate(factors):
        assert_(tl.shape(f) == (tl.shape(tensor)[i], rank))


@pytest.mark.parametrize("init", ["svd", "random", "explicit"])
@pytest.mark.parametrize("fixed_modes", [[0], [1], [0, 1], []])
@pytest.mark.parametrize("rank", [[2, 2, 2], [2, 3, 4]])
def test_non_negative_tucker_hals_fixed_modes(init, fixed_modes, rank):
    """Initialize every factor, but only update the factors that are not fixed."""
    shape = (4, 5, 6)
    tensor = tl.tensor(tl.check_random_state(1234).random_sample(shape))
    initial_core, initial_factors = initialize_tucker(
        tensor,
        rank,
        modes=list(range(tl.ndim(tensor))),
        init="random" if init == "explicit" else init,
        random_state=0,
        non_negative=True,
    )
    fixed_factors = {mode: tl.copy(initial_factors[mode]) for mode in fixed_modes}
    if init == "explicit":
        init = (initial_core, initial_factors)

    core, factors = non_negative_tucker_hals(
        tensor,
        rank=rank,
        init=init,
        fixed_modes=fixed_modes.copy(),
        random_state=0,
        n_iter_max=3,
        normalize_factors=False,
    )

    assert_equal(tl.shape(core), tuple(rank))
    assert_equal(len(factors), len(shape))
    assert_(tl.all(core >= 0))
    for mode, factor in enumerate(factors):
        assert_equal(tl.shape(factor), (shape[mode], rank[mode]))
        assert_(tl.all(factor >= 0))
    for mode, initial_factor in fixed_factors.items():
        assert_array_equal(factors[mode], initial_factor)
    assert_equal(tl.shape(tucker_to_tensor((core, factors))), shape)

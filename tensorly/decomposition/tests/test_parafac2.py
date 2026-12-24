import pytest

import tensorly as tl
import numpy as np
from ...random import random_parafac2
from ...testing import (
    assert_,
    assert_class_wrapper_correctly_passes_arguments,
    assert_array_almost_equal,
    assert_allclose,
)
from .._parafac2 import (
    Parafac2,
    parafac2,
    initialize_decomposition,
    _BroThesisLineSearch,
    _update_imputed,
)
from ...parafac2_tensor import Parafac2Tensor, parafac2_to_tensor, parafac2_to_slices
from ...metrics.factors import congruence_coefficient


@pytest.mark.parametrize("normalize_factors", [True, False])
@pytest.mark.parametrize("init", ["random", "svd"])
@pytest.mark.parametrize("linesearch", [False, True])
def test_parafac2(monkeypatch, normalize_factors, init, linesearch):
    rng = tl.check_random_state(1234)
    tol_norm_2 = 10e-2
    rank = 3

    random_parafac2_tensor = random_parafac2(
        shapes=[(15 + rng.randint(5), 30) for _ in range(25)],
        rank=rank,
        random_state=rng,
    )
    # It is difficult to correctly identify B[i, :, r] if A[i, r] is small.
    # This is sensible, since then B[i, :, r] contributes little to the total value of X.
    # To test the PARAFAC2 decomposition in the precence of roundoff errors, we therefore add
    # 0.01 to the A factor matrix.
    random_parafac2_tensor.factors[0] = random_parafac2_tensor.factors[0] + 0.01

    tensor = parafac2_to_tensor(random_parafac2_tensor)
    slices = parafac2_to_slices(random_parafac2_tensor)

    rec, err = parafac2(
        slices,
        rank,
        random_state=rng,
        init=init,
        n_iter_parafac=2,  # Otherwise, the SVD init will converge too quickly
        normalize_factors=normalize_factors,
        return_errors=True,
        n_iter_max=100,
        linesearch=linesearch,
    )
    rec_tensor = parafac2_to_tensor(rec)

    error = tl.norm(rec_tensor - tensor, 2)
    error /= tl.norm(tensor, 2)
    assert_(error < tol_norm_2, "norm 2 of reconstruction higher than tol")

    # Test factor correlation
    A_sign = tl.sign(random_parafac2_tensor.factors[0])
    rec_A_sign = tl.sign(rec.factors[0])
    A_corr = congruence_coefficient(
        A_sign * random_parafac2_tensor.factors[0], rec_A_sign * rec.factors[0]
    )[0]
    assert_(A_corr > 0.98)

    C_corr = congruence_coefficient(random_parafac2_tensor.factors[2], rec.factors[2])[
        0
    ]
    assert_(C_corr > 0.98)

    for i, (true_proj, rec_proj) in enumerate(
        zip(random_parafac2_tensor.projections, rec.projections)
    ):
        true_Bi = tl.dot(true_proj, random_parafac2_tensor.factors[1]) * A_sign[i]
        rec_Bi = tl.dot(rec_proj, rec.factors[1]) * rec_A_sign[i]
        Bi_corr = congruence_coefficient(true_Bi, rec_Bi)[0]
        assert_(Bi_corr > 0.98)

    # Test convergence criterion
    noisy_slices = [
        slice_ + tl.tensor(0.001 * rng.standard_normal(tl.shape(slice_)))
        for slice_ in slices
    ]

    rec, err = parafac2(
        noisy_slices,
        rank,
        random_state=rng,
        init=init,
        normalize_factors=normalize_factors,
        tol=1.0e-2,
        return_errors=True,
        linesearch=linesearch,
    )
    assert len(err) > 2  # Check that we didn't just immediately exit
    assert err[-2] - err[-1] < 1.0e-2

    # Check that the previous iteration didn't meet the criteria
    assert err[-3] - err[-2] > 1.0e-2

    assert_class_wrapper_correctly_passes_arguments(
        monkeypatch, parafac2, Parafac2, ignore_args={"return_errors"}, rank=3
    )


def test_parafac2_linesearch():
    """Test that we end up with a better fit at the same number of iterations with linesearch."""
    rng = tl.check_random_state(1234)
    rank = 4

    random_parafac2_tensor = random_parafac2(
        shapes=[(25 + rng.randint(5), 300) for _ in range(15)],
        rank=rank,
        random_state=rng,
    )

    slices = parafac2_to_slices(random_parafac2_tensor)

    _, err = parafac2(
        slices,
        rank,
        init="svd",
        return_errors=True,
        n_iter_max=10,
        linesearch=False,
    )
    standard_error = err[-1]

    _, err = parafac2(
        slices,
        rank,
        init="svd",
        return_errors=True,
        n_iter_max=10,
        linesearch=True,
    )
    ls_error = err[-1]
    assert ls_error < standard_error


def test_linesearch_accepts_only_improved_fit():
    rng = tl.check_random_state(123)
    rank = 4

    weights, factors, projections = random_parafac2(
        shapes=[(25 + rng.randint(5), 300) for _ in range(15)],
        rank=rank,
        random_state=rng,
    )
    slices = parafac2_to_slices((weights, factors, projections))

    # Create dummy variable for the previous iteration
    previous_iteration = random_parafac2(
        shapes=[(25 + rng.randint(5), 300) for _ in range(15)],
        rank=rank,
        random_state=rng,
    )

    # Test with line search where the reconstruction error would worsen if accepted
    line_search = _BroThesisLineSearch(norm_tensor=1, svd="truncated_svd")
    ls_factors, ls_projections, ls_rec_error = line_search.line_step(
        iteration=10,
        tensor_slices=slices,
        factors_last=previous_iteration[1],
        weights=weights,
        factors=factors,
        projections=projections,
        rec_error=0,
    )

    # Assert that the factor matrices, projection and reconstruction error all
    # are unaffected by the line search
    for fm, ls_fm in zip(factors, ls_factors):
        assert_array_almost_equal(fm, ls_fm)
    for proj, ls_proj in zip(projections, ls_projections):
        assert_array_almost_equal(proj, ls_proj)
    assert ls_rec_error == 0
    assert line_search.acc_fail == 1

    # Test with line search where the reconstruction error would improve if accepted
    line_search = _BroThesisLineSearch(norm_tensor=1, svd="truncated_svd")
    ls_factors, ls_projections, ls_rec_error = line_search.line_step(
        iteration=10,
        tensor_slices=slices,
        factors_last=previous_iteration[1],
        weights=weights,
        factors=factors,
        projections=projections,
        rec_error=float("inf"),  # float('inf') to force accepting the line search
    )
    # Assert that the factor matrices, projection and reconstruction error all
    # are changed by the line search
    for fm, ls_fm in zip(factors, ls_factors):
        assert_(tl.norm(fm - ls_fm) > 1e-5)
    for proj, ls_proj in zip(projections, ls_projections):
        assert_(tl.norm(proj - ls_proj) > 1e-5)
    assert 0 < ls_rec_error < float("inf")
    assert line_search.acc_fail == 0


@pytest.mark.parametrize("linesearch", [False, True])
def test_parafac2_nn(linesearch):
    rng = tl.check_random_state(1234)
    tol_norm_2 = 1e-2
    rank = 3

    weights, factors, projections = random_parafac2(
        shapes=[(15 + rng.randint(5), 30) for _ in range(10)],
        rank=rank,
        random_state=rng,
    )
    factors = [tl.abs(factors[0]), factors[1], tl.abs(factors[2])]
    random_parafac2_tensor = Parafac2Tensor((weights, factors, projections))

    # It is difficult to correctly identify B[i, :, r] if A[i, r] is small.
    # This is sensible, since then B[i, :, r] contributes little to the total value of X.
    # To test the PARAFAC2 decomposition in the precence of roundoff errors, we therefore add
    # 0.01 to the A factor matrix.
    random_parafac2_tensor.factors[0] = random_parafac2_tensor.factors[0] + 0.01

    tensor = parafac2_to_tensor(random_parafac2_tensor)
    slices = parafac2_to_slices(random_parafac2_tensor)

    rec, _ = parafac2(
        slices,
        rank,
        random_state=rng,
        init="svd",
        nn_modes=[0, 2],
        n_iter_parafac=2,  # Otherwise, the SVD init will converge too quickly
        normalize_factors=False,
        return_errors=True,
        n_iter_max=20,
        linesearch=linesearch,
    )
    rec_tensor = parafac2_to_tensor(rec)

    error = tl.norm(rec_tensor - tensor, 2)
    error /= tl.norm(tensor, 2)
    assert_(error < tol_norm_2, "norm 2 of reconstruction higher than tol")

    # Test factor correlation
    A_corr = congruence_coefficient(random_parafac2_tensor.factors[0], rec.factors[0])[
        0
    ]
    assert_(A_corr > 0.98)

    C_corr = congruence_coefficient(random_parafac2_tensor.factors[2], rec.factors[2])[
        0
    ]
    assert_(C_corr > 0.98)

    for i, (true_proj, rec_proj) in enumerate(
        zip(random_parafac2_tensor.projections, rec.projections)
    ):
        true_Bi = tl.dot(true_proj, random_parafac2_tensor.factors[1])
        rec_Bi = tl.dot(rec_proj, rec.factors[1])
        Bi_corr = congruence_coefficient(true_Bi, rec_Bi)[0]
        assert_(Bi_corr > 0.98)

    # Fit with only one iteration to check non-negativity
    weights, factors, projections = random_parafac2(
        shapes=[(15 + rng.randint(5), 30) for _ in range(25)],
        rank=rank,
        random_state=rng,
    )
    # The default random parafac2 tensor has non-negative A and C
    # we therefore multiply them randomly with -1, 0 or 1 to get both positive and negative components
    factors = [
        factors[0] * tl.tensor(rng.randint(-1, 2, factors[0].shape), dtype=tl.float64),
        factors[1],
        factors[2] * tl.tensor(rng.randint(-1, 2, factors[2].shape), dtype=tl.float64),
    ]
    slices = parafac2_to_slices((weights, factors, projections))
    rec, _ = parafac2(
        slices,
        rank,
        random_state=rng,
        init="random",
        nn_modes=[0, 2],
        n_iter_parafac=2,  # Otherwise, the SVD init will converge too quickly
        normalize_factors=False,
        return_errors=True,
        n_iter_max=1,
        linesearch=linesearch,
    )
    assert_(tl.all(rec[1][0] > -1e-10))
    assert_(tl.all(rec[1][2] > -1e-10))

    # Test that constraining B leads to a warning
    with pytest.warns(UserWarning):
        rec = parafac2(
            slices,
            rank,
            random_state=rng,
            init="random",
            nn_modes=[0, 1, 2],
            n_iter_parafac=2,  # Otherwise, the SVD init will converge too quickly
            normalize_factors=False,
            n_iter_max=1,
            linesearch=linesearch,
        )
    with pytest.warns(UserWarning):
        rec = parafac2(
            slices,
            rank,
            random_state=rng,
            init="random",
            nn_modes="all",
            n_iter_parafac=2,  # Otherwise, the SVD init will converge too quickly
            normalize_factors=False,
            n_iter_max=1,
            linesearch=linesearch,
        )


def test_parafac2_slice_and_tensor_input():
    rng = tl.check_random_state(1234)
    rank = 3

    random_parafac2_tensor = random_parafac2(
        shapes=[(15, 30) for _ in range(25)], rank=rank, random_state=rng
    )
    tensor = parafac2_to_tensor(random_parafac2_tensor)
    slices = parafac2_to_slices(random_parafac2_tensor)

    slice_rec = parafac2(
        slices, rank, init="svd", normalize_factors=False, n_iter_max=2
    )
    slice_rec_tensor = parafac2_to_tensor(slice_rec)

    tensor_rec = parafac2(
        tensor, rank, init="svd", normalize_factors=False, n_iter_max=2
    )
    tensor_rec_tensor = parafac2_to_tensor(tensor_rec)

    assert_array_almost_equal(slice_rec_tensor, tensor_rec_tensor)


def test_parafac2_normalize_factors():
    rng = tl.check_random_state(1234)
    rank = 2  # Rank 2 so we only need to test rank of minimum and maximum

    random_parafac2_tensor = random_parafac2(
        shapes=[(15 + rng.randint(5), 30) for _ in range(25)],
        rank=rank,
        random_state=rng,
    )
    random_parafac2_tensor.factors[0] = random_parafac2_tensor.factors[0] + 0.1
    norms = tl.ones(rank)
    for factor in random_parafac2_tensor.factors:
        norms = norms * tl.norm(factor, axis=0)

    slices = parafac2_to_tensor(random_parafac2_tensor)

    unnormalized_rec = parafac2(
        slices, rank, random_state=rng, normalize_factors=False, n_iter_max=2
    )
    assert unnormalized_rec.weights[0] == 1

    normalized_rec = parafac2(slices, rank, random_state=rng, normalize_factors=True)

    assert_array_almost_equal(tl.norm(normalized_rec.factors[0], axis=0), tl.ones(rank))
    assert_array_almost_equal(tl.norm(normalized_rec.factors[1], axis=0), tl.ones(rank))
    assert_array_almost_equal(tl.norm(normalized_rec.factors[2], axis=0), tl.ones(rank))
    assert tl.abs(tl.max(norms) - tl.max(normalized_rec.weights)) / tl.max(norms) < 0.05
    assert tl.abs(tl.min(norms) - tl.min(normalized_rec.weights)) / tl.min(norms) < 0.05


def test_parafac2_init_valid():
    rng = tl.check_random_state(1234)
    rank = 3

    random_parafac2_tensor = random_parafac2(
        shapes=[(15, 30)] * 25, rank=rank, random_state=rng
    )
    tensor = parafac2_to_tensor(random_parafac2_tensor)
    weights, (A, B, C), projections = random_parafac2_tensor
    B = tl.dot(projections[0], B)

    for init_method in ["random", "svd", random_parafac2_tensor, (weights, (A, B, C))]:
        init = initialize_decomposition(tensor, rank, init=init_method)
        assert init.shape == random_parafac2_tensor.shape


def test_parafac2_init_cross_product():
    """Test that SVD initialization using the cross-product or concatenated
    tensor yields the same result."""
    rng = tl.check_random_state(1234)
    rank = 3

    random_parafac2_tensor = random_parafac2(
        shapes=[(25, 100)] * 3, rank=rank, random_state=rng
    )
    slices = parafac2_to_slices(random_parafac2_tensor)

    init = initialize_decomposition(slices, rank, init="svd")

    # Double the number of matrices so that we switch to the cross-product
    init_double = initialize_decomposition(slices + slices, rank, init="svd")

    # These factor matrices should be essentially the same
    assert_allclose(init.factors[1], init_double.factors[1], rtol=1e-3, atol=1e-5)
    assert_allclose(init.factors[2], init_double.factors[2], rtol=1e-3, atol=1e-5)


def test_parafac2_init_error():
    rng = tl.check_random_state(1234)
    rank = 3

    random_parafac2_tensor = random_parafac2(
        shapes=[(15, 30)] * 25, rank=rank, random_state=rng
    )
    tensor = parafac2_to_tensor(random_parafac2_tensor)

    with pytest.raises(ValueError):
        _ = initialize_decomposition(tensor, rank, init="bogus init type")

    with pytest.raises(ValueError):
        _ = initialize_decomposition(
            tensor, rank, init=("another", "bogus", "init", "type")
        )


def test_parafac2_init_svd_warns_and_is_reproducible_for_high_rank():
    rng = tl.check_random_state(1234)
    rank = 4

    random_parafac2_tensor = random_parafac2(
        shapes=[(15, 3)] * 25, rank=rank, random_state=rng
    )
    tensor = parafac2_to_tensor(random_parafac2_tensor)

    with pytest.warns(UserWarning):
        init_1 = initialize_decomposition(tensor, rank, init="svd", random_state=123)
    with pytest.warns(UserWarning):
        init_2 = initialize_decomposition(tensor, rank, init="svd", random_state=123)

    assert init_1.shape == random_parafac2_tensor.shape
    assert_array_almost_equal(init_1.factors[0], init_2.factors[0])
    assert_array_almost_equal(init_1.factors[1], init_2.factors[1])
    assert_array_almost_equal(init_1.factors[2], init_2.factors[2])

    rank_equal = 3
    random_parafac2_tensor_equal = random_parafac2(
        shapes=[(15, 3)] * 25, rank=rank_equal, random_state=rng
    )
    tensor_equal = parafac2_to_tensor(random_parafac2_tensor_equal)
    with pytest.warns(UserWarning):
        initialize_decomposition(tensor_equal, rank_equal, init="svd", random_state=123)


@pytest.mark.parametrize("init", ["random", "svd"])
def test_parafac2_slice_with_fewer_rows_than_rank(init):
    """Slices may have fewer rows than the rank (only columns must exceed it)."""
    rng = tl.check_random_state(1234)
    rank = 4
    slices = [tl.tensor(rng.random_sample((n, 6))) for n in (10, 2, 12)]

    decomposition = parafac2(slices, rank, n_iter_max=5, init=init, random_state=0)

    for projection, n in zip(decomposition.projections, (10, 2, 12)):
        assert tl.shape(projection) == (n, rank)

    # The short slice has orthonormal rows, as orthonormal columns are impossible
    short = decomposition.projections[1]
    assert_array_almost_equal(short @ tl.transpose(short), tl.eye(2))


@pytest.mark.parametrize("linesearch", [False, True])
def test_parafac2_randomized_svd_is_reproducible(linesearch):
    """random_state must reach every SVD call, not only the initialization."""
    rng = tl.check_random_state(1234)
    rank = 3
    slices = parafac2_to_slices(
        random_parafac2(shapes=[(15, 8)] * 6, rank=rank, random_state=rng)
    )
    slices = [s + 0.1 * tl.tensor(rng.random_sample(tl.shape(s))) for s in slices]

    kwargs = dict(
        n_iter_max=10,
        init="svd",
        svd="randomized_svd",
        linesearch=linesearch,
        random_state=42,
        tol=1e-100,
    )
    first = parafac2(slices, rank, **kwargs)
    second = parafac2(slices, rank, **kwargs)

    for f_1, f_2 in zip(first.factors, second.factors):
        assert_array_almost_equal(f_1, f_2)
    for p_1, p_2 in zip(first.projections, second.projections):
        assert_array_almost_equal(p_1, p_2)


def test_parafac2_to_tensor():
    rng = tl.check_random_state(1234)
    rank = 3

    I = 25
    J = 15
    K = 30

    weights, factors, projections = random_parafac2(
        shapes=[(J, K)] * I, rank=rank, random_state=rng
    )

    constructed_tensor = parafac2_to_tensor((weights, factors, projections))

    for i in range(I):
        Bi = tl.dot(projections[i], factors[1])
        manual_tensor = tl.einsum("r,jr,kr", factors[0][i], Bi, factors[2])
        assert_(tl.max(tl.abs(constructed_tensor[i, :, :] - manual_tensor)) < 1e-6)


def test_update_imputed():

    rng = tl.check_random_state(1234)

    random_parafac2_tensor = random_parafac2(
        shapes=[(15, 30) for _ in range(25)],
        rank=3,
        random_state=rng,
    )

    # Check that _update_imputed works correctly when imputing values according to the reconstructed tensor,
    # i.e. mode='factors'

    slices = parafac2_to_slices(random_parafac2_tensor)
    slices_masks = [
        tl.tensor(rng.binomial(1, 0.25, size=tl.shape(slice)), dtype=tl.float64)
        for slice in slices
    ]

    imputed_tensor = _update_imputed(
        tensor_slices=slices,
        mask=slices_masks,
        decomposition=random_parafac2_tensor,
        method="factors",
    )

    assert_allclose(imputed_tensor, slices)

    # Check that _update_imputed works correctly when imputing values according to nanmean of mode-2 slices

    # The missing entries are filled with the mean of the entries that are not
    # missing, which is the nanmean of the slice once the missing entries are NaN.
    nan_slices = [
        tl.where(tl.tensor(slice_mask == 0), tl.tensor(np.nan), tl.tensor(slice))
        for slice, slice_mask in zip(slices, slices_masks)
    ]
    expected_slices = [
        tl.where(
            tl.tensor(slice_mask == 0),
            tl.tensor(np.nanmean(nan_slice)),
            tl.tensor(slice),
        )
        for slice, nan_slice, slice_mask in zip(slices, nan_slices, slices_masks)
    ]

    imputed_tensor = _update_imputed(
        tensor_slices=list(slices),
        mask=slices_masks,
        decomposition=random_parafac2_tensor,
        method="mode-2",
    )

    assert_allclose(imputed_tensor, expected_slices)


@pytest.mark.parametrize("linesearch", [False, True])
def test_parafac2_em(linesearch):
    rng = tl.check_random_state(1234)
    rank = 3

    # Create a random tensor

    random_parafac2_tensor = random_parafac2(
        shapes=[(15 + rng.randint(5), 30) for _ in range(25)],
        rank=rank,
        random_state=rng,
    )

    random_parafac2_tensor.factors[0] = random_parafac2_tensor.factors[0] + 0.01

    slices = parafac2_to_slices(random_parafac2_tensor)

    # Form the full data and a mask with ~10% missing values

    slices_masks = [
        tl.tensor(rng.binomial(1, 0.9, size=tl.shape(slice)), dtype=tl.float64)
        for slice in slices
    ]

    # apply the mask, setting missing values to zero

    slices = [
        tl.where(slice_mask == 0.0, 0.0, slice)
        for slice, slice_mask in zip(slices, slices_masks)
    ]

    # apply parafac2

    # 100 already reaches >0.9999 congruence on both factors (verified against
    # the >0.98 assertions below) on backends that early-stop; on backends
    # with lower numerical precision (e.g. jax/tensorflow) that never trigger
    # the default tol and always run to n_iter_max, 1000 was 10x more than
    # needed.
    rec = parafac2(
        slices,
        rank,
        random_state=rng,
        n_iter_max=100,
        linesearch=linesearch,
        mask=slices_masks,
    )

    # assert FMS > 0.98
    A_sign = tl.sign(random_parafac2_tensor.factors[0])
    rec_A_sign = tl.sign(rec.factors[0])
    A_corr = congruence_coefficient(
        A_sign * random_parafac2_tensor.factors[0], rec_A_sign * rec.factors[0]
    )[0]
    assert_(A_corr > 0.98)

    C_corr = congruence_coefficient(random_parafac2_tensor.factors[2], rec.factors[2])[
        0
    ]
    assert_(C_corr > 0.98)

    for i, (true_proj, rec_proj) in enumerate(
        zip(random_parafac2_tensor.projections, rec.projections)
    ):
        true_Bi = tl.dot(true_proj, random_parafac2_tensor.factors[1]) * A_sign[i]
        rec_Bi = tl.dot(rec_proj, rec.factors[1]) * rec_A_sign[i]
        Bi_corr = congruence_coefficient(true_Bi, rec_Bi)[0]
        assert_(Bi_corr > 0.98)


@pytest.mark.parametrize("linesearch", [False, True])
def test_parafac2_l2_reg(linesearch):
    """The ridge penalized fit is a stationary point of the penalized loss."""
    rng = tl.check_random_state(1234)
    rank = 3
    l2_reg = 0.5
    slices = parafac2_to_slices(
        random_parafac2(
            shapes=[(12 + i, 9) for i in range(7)], rank=rank, random_state=rng
        )
    )
    slices = [s + 0.1 * tl.tensor(rng.standard_normal(tl.shape(s))) for s in slices]

    weights, (A, B, C), projections = parafac2(
        slices,
        rank,
        n_iter_max=1000,
        init="svd",
        linesearch=linesearch,
        random_state=0,
        tol=1e-12,
        l2_reg=l2_reg,
    )
    assert_array_almost_equal(weights, tl.ones(rank))

    # Each factor matrix solves its ridge regression problem
    projected = tl.stack([tl.transpose(p) @ s for p, s in zip(projections, slices)])
    AtA, BtB, CtC = (tl.transpose(f) @ f for f in (A, B, C))
    Id = l2_reg * tl.eye(rank)
    assert_allclose(
        A @ (BtB * CtC + Id), tl.einsum("ijk,jr,kr->ir", projected, B, C), rtol=1e-4
    )
    assert_allclose(
        B @ (AtA * CtC + Id), tl.einsum("ijk,ir,kr->jr", projected, A, C), rtol=1e-4
    )
    assert_allclose(
        C @ (AtA * BtB + Id), tl.einsum("ijk,ir,jr->kr", projected, A, B), rtol=1e-4
    )

    # which implies that the penalty is evenly split between the modes,
    norms = [tl.to_numpy(tl.norm(f)) for f in (A, B, C)]
    assert_allclose(norms, [norms[0]] * 3, rtol=1e-4)

    # and every evolving factor matrix is penalized as much as the blueprint
    for projection in projections:
        assert_allclose(tl.norm(projection @ B), tl.norm(B), rtol=1e-6)


def test_parafac2_l2_reg_shrinks_factors():
    rng = tl.check_random_state(1234)
    rank = 2
    slices = parafac2_to_slices(
        random_parafac2(shapes=[(10, 8)] * 6, rank=rank, random_state=rng)
    )

    norms = []
    for l2_reg in [0.01, 0.1, 1.0, 10.0]:
        _, factors, _ = parafac2(
            slices, rank, init="svd", l2_reg=l2_reg, random_state=0, tol=1e-12
        )
        norms.append(sum(tl.to_numpy(tl.norm(f)) ** 2 for f in factors))

    assert_(all(larger > smaller for larger, smaller in zip(norms, norms[1:])))


def test_parafac2_l2_reg_linesearch():
    """With a ridge penalty, a jump has to improve the penalized loss."""
    rng = tl.check_random_state(123)
    weights, factors, projections = random_parafac2(
        shapes=[(10, 8)] * 5, rank=2, random_state=rng
    )
    slices = parafac2_to_slices((weights, factors, projections))
    norm_tensor = tl.sqrt(sum(tl.norm(s) ** 2 for s in slices))

    # The jump moves from the exact factors to twice the exact factors
    step = dict(
        iteration=4,
        tensor_slices=slices,
        factors_last=[tl.zeros(tl.shape(f)) for f in factors],
        weights=weights,
        factors=factors,
        projections=projections,
    )

    # so it lowers the reconstruction error if the current error is large,
    line_search = _BroThesisLineSearch(norm_tensor=norm_tensor, svd="truncated_svd")
    ls_factors, _, _ = line_search.line_step(rec_error=10.0, **step)
    assert_array_almost_equal(ls_factors[0], 2 * factors[0])
    assert line_search.acc_fail == 0

    # but a large enough ridge penalty makes the larger factors too expensive
    line_search = _BroThesisLineSearch(
        norm_tensor=norm_tensor, svd="truncated_svd", l2_reg=1e6
    )
    ls_factors, _, ls_rec_error = line_search.line_step(rec_error=10.0, **step)
    assert_array_almost_equal(ls_factors[0], factors[0])
    assert ls_rec_error == 10.0
    assert line_search.acc_fail == 1


def test_parafac2_l2_reg_invalid():
    rng = tl.check_random_state(1234)
    slices = parafac2_to_slices(
        random_parafac2(shapes=[(10, 8)] * 4, rank=2, random_state=rng)
    )

    with pytest.raises(ValueError):
        parafac2(slices, 2, l2_reg=-1.0)
    with pytest.raises(ValueError):
        parafac2(slices, 2, l2_reg=1.0, nn_modes=[0])

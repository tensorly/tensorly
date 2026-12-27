import pytest
import tensorly as tl
import numpy as np

from .._tr_als import (
    tensor_ring_als,
    tensor_ring_als_sampled,
    TensorRingALS,
    TensorRingALSSampled,
)
from ...random import random_tr
from ...testing import (
    assert_,
    assert_array_almost_equal,
    assert_class_wrapper_correctly_passes_arguments,
)


class ErrorTracker:
    def __init__(self):
        self.error = list()

    def __call__(self, decomp, rec_error):
        self.error.append(tl.to_numpy(rec_error))


@pytest.mark.parametrize(
    "tensor_shape, rank",
    [((6, 2, 3, 2, 6), (3, 2, 4, 12, 18, 3)), ((20, 18, 19), (6, 7, 8, 6))],
)
@pytest.mark.parametrize(
    "ls_solve, er_decrease_tol", [("lstsq", 1e-7), ("normal_eq", 1e-3)]
)  # Lower tolerance for normal equation approach due to lower accuracy in solves
@pytest.mark.parametrize("random_state", [1, 1234])
def test_tensor_ring_als(
    tensor_shape, rank, ls_solve, random_state, er_decrease_tol, monkeypatch
):
    rng = tl.check_random_state(random_state)

    # Generate random tensor which has exact tensor ring decomposition
    tensor = random_tr(
        tensor_shape, rank, full=True, random_state=rng, dtype=tl.float64
    )

    # Ensure ValueError is raised for when invalid ls_solve is given
    with np.testing.assert_raises(ValueError):
        tr_decomp = tensor_ring_als(
            tensor, rank, random_state=rng, ls_solve="invalid_ls_solve"
        )

    # Create callback function for error tracking and run decomposition
    callback = ErrorTracker()
    tr_decomp = tensor_ring_als(
        tensor, rank, random_state=rng, callback=callback, ls_solve=ls_solve
    )

    # Ensure decomposition returns right number of factors
    assert_(len(tr_decomp.factors) == len(tensor_shape))

    # Ensure cores are sized correctly
    for i in range(len(tensor_shape)):
        core_shape = tr_decomp[i].shape
        assert_(core_shape[0] == rank[i])
        assert_(core_shape[1] == tensor_shape[i])
        assert_(core_shape[2] == rank[i + 1])

    # Compute decomposition relative error and ensure it's small enough
    rel_error_tol = 1e-2
    rel_error = tl.norm(tl.tr_to_tensor(tr_decomp) - tensor) / tl.norm(tensor)
    assert_(rel_error < rel_error_tol)

    # Ensure error decreases monotonically (up to numerical error)
    for i in range(len(callback.error) - 1):
        assert_(callback.error[i + 1] < callback.error[i] + er_decrease_tol)

    # Ensure TensorRingALS class passes arguments correctly to decomposition function
    assert_class_wrapper_correctly_passes_arguments(
        monkeypatch, tensor_ring_als, TensorRingALS, rank=3
    )

    # Ensure that the computed decomposition is the same when the same random seed is
    # used
    rng1 = tl.check_random_state(random_state)
    rng2 = tl.check_random_state(random_state)
    callback1 = ErrorTracker()
    callback2 = ErrorTracker()
    tr_decomp1 = tensor_ring_als(
        tensor, rank, random_state=rng1, callback=callback1, ls_solve=ls_solve
    )
    tr_decomp2 = tensor_ring_als(
        tensor, rank, random_state=rng2, callback=callback2, ls_solve=ls_solve
    )
    assert_array_almost_equal(callback1.error, callback2.error)
    for i in range(len(tr_decomp1.factors)):
        assert_array_almost_equal(tr_decomp1[i], tr_decomp2[i])


@pytest.mark.skipif(
    tl.get_backend() == "paddle",
    reason="Paddle's CPU solve only supports real matrices",
)
@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_tensor_ring_als_complex_normal_equations(dtype):
    tensor = tl.tensor(
        [[[1 + 0j, 0j], [0j, 0j]], [[0j, 0j], [0j, 1j]]], dtype=getattr(tl, dtype)
    )
    decomp = tensor_ring_als(
        tensor, rank=1, ls_solve="normal_eq", n_iter_max=1, tol=0, random_state=1234
    )

    # For a rank-one fit, the residual of each slice must be orthogonal
    # to the outer product of the first two cores after the last update.
    residual = tensor - tl.tr_to_tensor(decomp)
    projection = tl.einsum(
        "i,j,ijk->k", tl.conj(decomp[0][0, :, 0]), tl.conj(decomp[1][0, :, 0]), residual
    )
    assert_array_almost_equal(projection, tl.zeros_like(projection))


@pytest.mark.parametrize(
    "tensor_shape, rank, n_samples",
    [((6, 2, 3, 2, 6), (3, 2, 4, 12, 18, 3), 300), ((20, 18, 19), (6, 7, 8, 6), 300)],
)
@pytest.mark.parametrize("random_state", [1, 1234])
def test_tensor_ring_als_sampled(
    tensor_shape, rank, n_samples, random_state, monkeypatch
):
    rng = tl.check_random_state(random_state)

    # Generate random tensor which has exact tensor ring decomposition
    tensor = random_tr(
        tensor_shape, rank, full=True, random_state=rng, dtype=tl.float64
    )

    # Create callback function for error tracking and run decomposition.
    # `tol` is left at its default (rather than forced to 0) so the algorithm can
    # stop early once converged: for this problem size the error plateaus after a
    # handful of iterations, and running the full 100 iterations regardless just
    # burns time (especially on backends with higher per-iteration dispatch
    # overhead, e.g. jax/tensorflow) without improving on the achieved accuracy.
    callback = ErrorTracker()
    tr_decomp = tensor_ring_als_sampled(
        tensor=tensor,
        rank=rank,
        n_samples=n_samples,
        n_iter_max=100,
        random_state=rng,
        callback=callback,
    )

    # Ensure decomposition returns right number of factors
    assert_(len(tr_decomp.factors) == len(tensor_shape))

    # Ensure cores are sized correctly
    for i in range(len(tensor_shape)):
        core_shape = tr_decomp[i].shape
        assert_(core_shape[0] == rank[i])
        assert_(core_shape[1] == tensor_shape[i])
        assert_(core_shape[2] == rank[i + 1])

    # Compute decomposition relative error and ensure it's small enough.
    # Note that sampling-based decomposition of the small tensors used in this test
    # is somewhat precarious, so the rel_error_tol or number of samples used may have
    # to be adapted in case of failure for other backends/random seeds.
    rel_error_tol = 1e-2
    rel_error = tl.norm(tl.tr_to_tensor(tr_decomp) - tensor) / tl.norm(tensor)
    assert_(
        rel_error < rel_error_tol,
        msg="Consider increasing number of samples used in test or changing seed.",
    )

    # Ensure TensorRingALS class passes arguments correctly to decomposition function
    assert_class_wrapper_correctly_passes_arguments(
        monkeypatch,
        tensor_ring_als_sampled,
        TensorRingALSSampled,
        rank=3,
        n_samples=10,
    )

    # Ensure that the computed decomposition is the same when the same random seed is
    # used
    rng1 = tl.check_random_state(random_state)
    rng2 = tl.check_random_state(random_state)
    callback1 = ErrorTracker()
    callback2 = ErrorTracker()
    tr_decomp1 = tensor_ring_als_sampled(
        tensor=tensor,
        rank=rank,
        n_samples=n_samples,
        random_state=rng1,
        callback=callback1,
    )
    tr_decomp2 = tensor_ring_als_sampled(
        tensor=tensor,
        rank=rank,
        n_samples=n_samples,
        random_state=rng2,
        callback=callback2,
    )
    assert_array_almost_equal(callback1.error, callback2.error)
    for i in range(len(tr_decomp1.factors)):
        assert_array_almost_equal(tr_decomp1[i], tr_decomp2[i])


@pytest.mark.parametrize("uniform_sampling", [False, True])
@pytest.mark.parametrize("randomized_error", [False, True])
def test_tensor_ring_als_sampled_large_decomp(uniform_sampling, randomized_error):
    # The point of this test is to attempt decomposing a sligthly larger tensor than the
    # test in test_tensor_ring_als_sampled. The tensor in the present function is
    # approaching a size where we can expect sampling to yield an accurate result even
    # with meaningful downsampling.

    rng = tl.check_random_state(1234)

    # Define tensor properties
    tensor_shape = [10, 11, 12, 13, 14]
    rank = [2, 3, 4, 5, 3, 2]

    # Some decomposition properties
    n_samples = 2000  # Note: The smallest least squares problem has 17160 rows
    # For seed 1234, convergence to the required 1e-7 accuracy happens by iteration 57
    # at the latest (across the uniform_sampling/randomized_error combinations below);
    # 75 keeps a healthy margin above that while still cutting a third of the
    # iterations off the previous n_iter_max=100, which matters since each iteration
    # is expensive on backends with high per-op dispatch overhead (e.g. jax/tensorflow).
    # Note tol-based early stopping is NOT a safe way to cut this further: with
    # uniform_sampling=True or randomized_error=True, the per-iteration error estimate
    # is noisy enough that the decrease can spuriously fall below a small tol well
    # before the decomposition has actually converged, causing early exit at ~2%
    # relative error instead of the ~1e-15 reached once let run to convergence.
    n_iter_max = 75

    # Generate random tensor which has exact tensor ring decomposition
    tensor = random_tr(
        tensor_shape, rank, full=True, random_state=rng, dtype=tl.float64
    )

    # Create callback function for error tracking and run decomposition
    callback = ErrorTracker()
    tr_decomp = tensor_ring_als_sampled(
        tensor=tensor,
        rank=rank,
        n_samples=n_samples,
        n_iter_max=n_iter_max,
        tol=0,
        uniform_sampling=uniform_sampling,
        randomized_error=randomized_error,
        random_state=rng,
        callback=callback,
    )

    # Get relative error from callback object
    rel_error = callback.error[-1]

    # Check if computed relative error is less than acceptable tolerance
    rel_error_tol = 1e-7
    assert_(
        rel_error < rel_error_tol,
        msg="Consider increasing number of samples used in test or changing seed.",
    )

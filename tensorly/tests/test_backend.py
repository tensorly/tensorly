from concurrent.futures import ThreadPoolExecutor

import pytest
from time import time
import numpy as np
from scipy.linalg import svd
from scipy import special

import tensorly as tl
from .. import backend as T
from ..testing import (
    assert_allclose,
    assert_array_equal,
    assert_equal,
    assert_,
    assert_array_almost_equal,
    assert_raises,
)
from tensorly.tenalg.svd import SVD_FUNS, svd_interface

# Author: Jean Kossaifi


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
@pytest.mark.parametrize("scalar", [False, True])
def test_real(dtype, scalar):
    values = np.array([1.5, -2.0])
    if dtype.startswith("complex"):
        values = values + 1j * np.array([3.0, -4.0])
    if scalar:
        values = values[0]
    tensor = tl.tensor(values, dtype=getattr(tl, dtype))
    result = tl.real(tensor)
    expected_dtype = getattr(
        tl, {"complex64": "float32", "complex128": "float64"}.get(dtype, dtype)
    )
    assert_equal(tl.context(result)["dtype"], expected_dtype)
    assert_equal(tl.shape(result), tl.shape(tensor))
    assert_allclose(result, np.real(values))
    assert_allclose(tl.to_numpy(tensor), values)
    assert_allclose(T.real(tensor), result)


def test_set_backend():
    torch = pytest.importorskip("torch")
    paddle = pytest.importorskip("paddle")

    toplevel_backend = tl.get_backend()

    # Set in context manager
    with tl.backend_context("numpy"):
        assert tl.get_backend() == "numpy"
        assert isinstance(tl.tensor([1, 2, 3]), np.ndarray)
        assert isinstance(T.tensor([1, 2, 3]), np.ndarray)
        assert tl.float32 is T.float32 is np.float32

        with tl.backend_context("pytorch"):
            assert tl.get_backend() == "pytorch"
            assert torch.is_tensor(tl.tensor([1, 2, 3]))
            assert torch.is_tensor(T.tensor([1, 2, 3]))
            assert tl.float32 is T.float32 is torch.float32

        with tl.backend_context("paddle"):
            assert tl.get_backend() == "paddle"
            assert paddle.is_tensor(tl.tensor([1, 2, 3]))
            assert paddle.is_tensor(T.tensor([1, 2, 3]))
            assert tl.float32 is T.float32 is paddle.float32

        # Sets back to numpy
        assert tl.get_backend() == "numpy"
        assert isinstance(tl.tensor([1, 2, 3]), np.ndarray)
        assert isinstance(T.tensor([1, 2, 3]), np.ndarray)
        assert tl.float32 is T.float32 is np.float32

    # Reset back to initial backend
    assert tl.get_backend() == toplevel_backend

    # Set not in context manager
    tl.set_backend("pytorch")
    assert tl.get_backend() == "pytorch"
    tl.set_backend(toplevel_backend)

    assert tl.get_backend() == toplevel_backend

    tl.set_backend("paddle")
    assert tl.get_backend() == "paddle"
    tl.set_backend(toplevel_backend)

    assert tl.get_backend() == toplevel_backend

    # Improper name doesn't reset backend
    with assert_raises(ValueError):
        tl.set_backend("not-a-real-backend")
    assert tl.get_backend() == toplevel_backend


def test_set_backend_local_threadsafe():
    pytest.importorskip("torch")

    global_default = tl.get_backend()

    with ThreadPoolExecutor(max_workers=1) as executor:
        with tl.backend_context("numpy", local_threadsafe=True):
            assert tl.get_backend() == "numpy"
            # Changes only happen locally in this thread
            assert executor.submit(tl.get_backend).result() == global_default

        # Set the global default backend
        try:
            tl.set_backend("pytorch", local_threadsafe=False)

            # Changed toplevel default in all threads
            assert executor.submit(tl.get_backend).result() == "pytorch"

            with tl.backend_context("numpy", local_threadsafe=True):
                assert tl.get_backend() == "numpy"

                def check():
                    assert tl.get_backend() == "pytorch"
                    with tl.backend_context("numpy", local_threadsafe=True):
                        assert tl.get_backend() == "numpy"
                    assert tl.get_backend() == "pytorch"

                executor.submit(check).result()
        finally:
            tl.set_backend(global_default, local_threadsafe=False)
            executor.submit(tl.set_backend, global_default).result()

        assert tl.get_backend() == global_default
        assert executor.submit(tl.get_backend).result() == global_default


def test_set_backend_local_threadsafe_paddle():
    pytest.importorskip("paddle")

    global_default = tl.get_backend()

    with ThreadPoolExecutor(max_workers=1) as executor:
        with tl.backend_context("numpy", local_threadsafe=True):
            assert tl.get_backend() == "numpy"
            # Changes only happen locally in this thread
            assert executor.submit(tl.get_backend).result() == global_default

        # Set the global default backend
        try:
            tl.set_backend("paddle", local_threadsafe=False)

            # Changed toplevel default in all threads
            assert executor.submit(tl.get_backend).result() == "paddle"

            with tl.backend_context("numpy", local_threadsafe=True):
                assert tl.get_backend() == "numpy"

                def check():
                    assert tl.get_backend() == "paddle"
                    with tl.backend_context("numpy", local_threadsafe=True):
                        assert tl.get_backend() == "numpy"
                    assert tl.get_backend() == "paddle"

                executor.submit(check).result()
        finally:
            tl.set_backend(global_default, local_threadsafe=False)
            executor.submit(tl.set_backend, global_default).result()

        assert tl.get_backend() == global_default
        assert executor.submit(tl.get_backend).result() == global_default


def test_backend_and_tensorly_module_attributes():
    for dtype in ["int32", "int64", "float32", "float64"]:
        assert dtype in dir(tl)
        assert dtype in dir(T)
        assert getattr(T, dtype) is getattr(tl, dtype)

    with assert_raises(AttributeError):
        tl.not_a_real_attribute


def test_tensor_creation():
    tensor = T.tensor(np.arange(12).reshape((4, 3)))
    tensor2 = tl.tensor(np.arange(12).reshape((4, 3)))

    assert T.is_tensor(tensor)
    assert T.is_tensor(tensor2)


def test_svd_time():
    """Test SVD time

    SVD shouldn't be slow for tall and skinny matrices
    if n_eigenvec == min(matrix.shape)

    The time limit is loose because shared CI runners are noisy; computing
    the full 10000 x 10000 factor by mistake takes many seconds.
    """
    for shape in [(4, 10000), (10000, 4)]:
        M = tl.tensor(np.random.random_sample(shape))
        # Warm-up call so backend compilation/dispatch overhead is not timed
        _ = tl.truncated_svd(M, 4)
        t = time()
        _ = tl.truncated_svd(M, 4)
        t = time() - t
        assert_(t <= 1.0, f"Partial_SVD took too long, maybe full_matrices set wrongly")


def test_svd():
    """Test for the SVD functions"""
    tol = 0.1
    tol_orthogonality = 0.01

    for svd in SVD_FUNS:
        rng = tl.check_random_state(1234)
        if svd == "randomized_svd":
            decimal = 2
        else:
            decimal = 3
        sizes = [(100, 100), (100, 5), (10, 10), (10, 4), (5, 100)]
        n_eigenvecs = [90, 4, 5, 4, 5]

        for s, n in zip(sizes, n_eigenvecs):
            matrix = np.random.random(s)
            matrix_backend = T.tensor(matrix)
            fU, fS, fV = svd_interface(
                matrix_backend, n_eigenvecs=n, method=svd, random_state=rng
            )
            U, S, V = np.linalg.svd(matrix, full_matrices=True)
            U, S, V = U[:, :n], S[:n], V[:n, :]

            assert_array_almost_equal(
                np.abs(S),
                T.abs(fS),
                decimal=decimal,
                err_msg=f'eigenvals not correct for "{svd}" svd fun VS svd and backend="{tl.get_backend()}, for {n} eigenenvecs, and size {s}".',
            )

            # True reconstruction error (based on numpy SVD)
            true_rec_error = np.sum((matrix - np.dot(U, S.reshape((-1, 1)) * V)) ** 2)
            # Reconstruction error with the backend's SVD
            rec_error = T.sum(
                (matrix_backend - T.dot(fU, T.reshape(fS, (-1, 1)) * fV)) ** 2
            )
            # Check that the two are similar
            assert_(
                true_rec_error - rec_error <= tol,
                msg='Reconstruction not correct for "{svd}" svd fun VS svd and backend="{tl.get_backend()}, for {n} eigenenvecs, and size {s}".',
            )

            # Check for orthogonality when relevant
            left_orthogonality_error = T.norm(T.dot(T.transpose(fU), fU) - T.eye(n))
            assert_(
                left_orthogonality_error <= tol_orthogonality,
                msg='Left eigenvecs not orthogonal for "{svd}" svd fun VS svd and backend="{tl.get_backend()}, for {n} eigenenvecs, and size {s}".',
            )
            right_orthogonality_error = T.norm(T.dot(fV, T.transpose(fV)) - T.eye(n))
            assert_(
                right_orthogonality_error <= tol_orthogonality,
                msg='Right eigenvecs not orthogonal for "{svd}" svd fun VS svd and backend="{tl.get_backend()}, for {n} eigenenvecs, and size {s}".',
            )

        # Should fail on non-matrices
        with assert_raises(ValueError):
            tensor = T.tensor(np.random.random((3, 3, 3)))
            svd_interface(tensor, n_eigenvecs=n, method=svd, random_state=rng)

        # Test for singular matrices (some eigenvals will be zero)
        # Rank at most 5
        matrix = tl.dot(tl.randn((20, 5), seed=12), tl.randn((5, 20), seed=23))
        U, S, V = tl.truncated_svd(matrix, n_eigenvecs=6, random_state=0)
        true_rec_error = tl.sum((matrix - tl.dot(U, tl.reshape(S, (-1, 1)) * V)) ** 2)
        assert_(true_rec_error <= tol)
        assert_(
            np.isfinite(T.to_numpy(U)).all(), msg="Left singular vectors are not finite"
        )
        assert_(
            np.isfinite(T.to_numpy(V)).all(),
            msg="Right singular vectors are not finite",
        )

        # Test orthonormality when  max_dim > n_eigenvecs > matrix_rank
        matrix = tl.dot(tl.randn((4, 2), seed=1), tl.randn((2, 4), seed=12))
        U, S, V = tl.truncated_svd(matrix, n_eigenvecs=3, random_state=0)
        left_orthogonality_error = T.norm(T.dot(T.transpose(U), U) - T.eye(3))
        assert_(left_orthogonality_error <= tol_orthogonality)
        right_orthogonality_error = T.norm(T.dot(V, T.transpose(V)) - T.eye(3))
        assert_(right_orthogonality_error <= tol_orthogonality)

        # Test if truncated_svd returns the same result for the same setting
        matrix = T.tensor(np.random.random((20, 5)))
        random_state = np.random.RandomState(0)
        U1, S1, V1 = tl.truncated_svd(matrix, n_eigenvecs=2, random_state=random_state)
        U2, S2, V2 = tl.truncated_svd(matrix, n_eigenvecs=2, random_state=0)
        assert_array_equal(U1, U2)
        assert_array_equal(S1, S2)
        assert_array_equal(V1, V2)


def test_randomized_range_finder():
    size = (7, 5)
    A = T.randn(size)
    Q = tl.tenalg.svd.randomized_range_finder(A, n_dims=min(size))
    assert_array_almost_equal(A, tl.dot(tl.dot(Q, tl.transpose(T.conj(Q))), A))


def test_shape():
    A = T.arange(3 * 4 * 5)

    shape1 = (3 * 4, 5)
    A1 = T.reshape(A, shape1)
    assert_equal(T.shape(A1), shape1)

    shape2 = (3, 4, 5)
    A2 = T.reshape(A, shape2)
    assert_equal(T.shape(A2), shape2)

    assert type(T.shape(A2)) == tuple


def test_ndim():
    A = T.arange(3 * 4 * 5)
    assert_equal(T.ndim(A), 1)

    shape1 = (3 * 4, 5)
    A1 = T.reshape(A, shape1)
    assert_equal(T.ndim(A1), 2)

    shape2 = (3, 4, 5)
    A2 = T.reshape(A, shape2)
    assert_equal(T.ndim(A2), 3)


def test_arange():
    # Integer arguments give an integer range, as in NumPy
    A = T.arange(5)
    assert_array_equal(A, T.tensor([0, 1, 2, 3, 4]))
    assert not np.issubdtype(T.to_numpy(A).dtype, np.floating)

    assert_array_equal(T.arange(2, 8, 2), T.tensor([2, 4, 6]))

    A = T.arange(0.0, 1.0, 0.25)
    assert np.issubdtype(T.to_numpy(A).dtype, np.floating)
    assert_array_almost_equal(A, T.tensor([0.0, 0.25, 0.5, 0.75]))


def test_gamma():
    samples = T.gamma(2.0, scale=1.5, size=(4, 5), seed=0)
    assert T.is_tensor(samples)
    assert_equal(T.shape(samples), (4, 5))
    assert np.all(T.to_numpy(samples) > 0)

    # The same seed gives the same samples
    assert_array_equal(samples, T.gamma(2.0, scale=1.5, size=(4, 5), seed=0))

    samples = T.gamma(2.0, size=(3,), seed=0, dtype=T.float32)
    assert T.to_numpy(samples).dtype == np.float32


def test_norm():
    v = T.tensor([1.0, 2.0, 3.0])
    assert_equal(T.norm(v, 1), 6)

    A = T.reshape(T.arange(6, dtype=T.float32), (3, 2))
    assert_equal(T.norm(A, 1), 15)

    column_norms1 = T.norm(A, 1, axis=0)
    row_norms1 = T.norm(A, 1, axis=1)
    assert_array_equal(column_norms1, T.tensor([6.0, 9]))
    assert_array_equal(row_norms1, T.tensor([1, 5, 9]))

    column_norms2 = T.norm(A, 2, axis=0)
    row_norms2 = T.norm(A, 2, axis=1)
    assert_array_almost_equal(column_norms2, T.tensor([4.47213602, 5.91608]))
    assert_array_almost_equal(row_norms2, T.tensor([1.0, 3.60555124, 6.40312433]))

    # limit as order->oo is the oo-norm
    column_norms10 = T.norm(A, 10, axis=0)
    row_norms10 = T.norm(A, 10, axis=1)
    assert_array_almost_equal(column_norms10, T.tensor([4.00039053, 5.00301552]))
    assert_array_almost_equal(row_norms10, T.tensor([1.0, 3.00516224, 5.05125666]))

    column_norms_oo = T.norm(A, "inf", axis=0)
    row_norms_oo = T.norm(A, "inf", axis=1)
    assert_array_equal(column_norms_oo, T.tensor([4, 5]))
    assert_array_equal(row_norms_oo, T.tensor([1, 3, 5]))


def test_clip():
    # Test that clip can work with single arguments
    X = T.tensor([0.0, -1.0, 1.0])
    X_low = T.tensor([0.0, 0.0, 1.0])
    X_high = T.tensor([0.0, -1.0, 0.0])
    assert_array_equal(tl.clip(X, a_min=0.0), X_low)
    assert_array_equal(tl.clip(X, a_max=0.0), X_high)

    # More extensive test with a larger random tensor
    rng = tl.check_random_state(0)
    tensor = tl.tensor(rng.random_sample((10, 10, 10)).astype("float32"))

    val1 = np.float32(rng.random_sample())
    val2 = np.float32(rng.random_sample())
    limits = [
        (min(val1, val2), max(val1, val2)),
        (-1, 2),
        (tl.max(tensor) + 1, None),
        (None, tl.min(tensor) - 1),
        (tl.max(tensor), None),
        (tl.min(tensor), None),
        (None, tl.max(tensor)),
        (None, tl.min(tensor)),
    ]

    for min_val, max_val in limits:
        message = f"Tensor clipped incorrectly with min_val={min_val} and max_val={max_val}. Tensor bounds are ({tl.to_numpy(tl.min(tensor))}, {tl.to_numpy(tl.max(tensor))}"
        if min_val is not None:
            assert tl.all(tl.clip(tensor, min_val, None) >= min_val), message
            assert tl.all(tl.clip(tensor, min_val, max_val) >= min_val), message
        if max_val is not None:
            assert tl.all(tl.clip(tensor, None, max_val) <= max_val), message
            assert tl.all(tl.clip(tensor, min_val, max_val) <= max_val), message


def test_clips_all_negative_tensor_correctly():
    # Regression test for bug found with the pytorch backend
    negative_valued_tensor = tl.zeros((10, 10)) - 0.1
    clipped_tensor = tl.clip(negative_valued_tensor, 0)
    assert tl.all(clipped_tensor == 0)


def test_where():
    # 1D
    shape = (2 * 3 * 4,)
    N = np.prod(shape)
    X = T.arange(N)
    zeros = T.zeros(X.shape)
    ones = T.ones(X.shape)
    out = T.where(X < 2 * 3, zeros, ones)
    for i in range(N):
        if i < 2 * 3:
            assert_equal(out[i], 0, f"Unexpected result on vector for element {i}")
        else:
            assert_equal(out[i], 1, f"Unexpected result on vector for element {i}")

    # 2D
    shape = (2 * 3, 4)
    N = np.prod(shape)
    X = T.reshape(T.arange(N), shape)
    zeros = T.zeros(X.shape)
    ones = T.ones(X.shape)
    out = T.where(X < 2 * 3, zeros, ones)
    for i in range(shape[0]):
        for j in range(shape[1]):
            index = i * shape[1] + j
            if index < 2 * 3:
                assert_equal(out[i, j], 0, "Unexpected result on matrix")
            else:
                assert_equal(out[i, j], 1, "Unexpected result on matrix")

    # 3D
    shape = (2, 3, 4)
    N = np.prod(shape)
    X = T.reshape(T.arange(N), shape)
    zeros = T.zeros(X.shape)
    ones = T.ones(X.shape)
    out = T.where(X < 2 * 3, zeros, ones)
    for i in range(shape[0]):
        for j in range(shape[1]):
            for k in range(shape[2]):
                index = (i * shape[1] + j) * shape[2] + k
                if index < 2 * 3:
                    assert_equal(out[i, j, k], 0, "Unexpected result on matrix")
                else:
                    assert_equal(out[i, j, k], 1, "Unexpected result on matrix")

    # random testing against Numpy's output
    shapes = (16, 8, 4, 2)
    for order in range(1, 5):
        shape = shapes[:order]
        tensor = T.tensor(np.random.randn(*shape))
        args = (tensor < 0, T.zeros(shape), T.ones(shape))
        result = T.where(*args)
        expected = np.where(*map(T.to_numpy, args))
        assert_array_equal(result, expected)


def test_matmul():
    # 1-dim x n-dim
    a = tl.randn((4,))
    b = tl.randn((2, 3, 4, 5))
    res = tl.matmul(a, b)
    assert_equal(res.shape, (2, 3, 5))

    # n_dim x 1-dim
    a = tl.randn((5,))
    res = tl.matmul(b, a)
    assert_equal(res.shape, (2, 3, 4))

    # n-dim x n-dim
    a = tl.randn((2, 3, 6, 4))
    res = tl.matmul(a, b)
    assert_equal(res.shape, (2, 3, 6, 5))


def test_lstsq():
    m, n, k = 4, 3, 2

    # test dimensions
    a = T.randn((m, n))
    b = T.randn((m, k))
    x, res, *_ = T.lstsq(a, b)
    assert_equal(x.shape, (n, k))

    # test residuals
    assert_array_almost_equal(T.norm(T.dot(a, x) - b, axis=0) ** 2, res)
    rank = 2
    a = T.dot(T.randn((m, rank)), T.randn((rank, n)))
    _, res, *_ = T.lstsq(a, b)
    assert_array_almost_equal(tl.tensor([]), res)

    # test least squares solution
    a = T.randn((m, n))
    x = T.randn((n,))
    b = T.dot(a, x)
    x_lstsq, *_ = T.lstsq(a, b)
    assert_array_almost_equal(T.dot(a, x_lstsq), b, decimal=5)


def test_cuda_lstsq():
    if tl.get_backend() != "pytorch":
        pytest.skip("CUDA least squares is tested with PyTorch")
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    a = tl.tensor([[1.0, 2.0], [3.0, 1.0], [1.0, 1.0]], dtype=tl.float64)
    b = tl.tensor([[2.0], [1.0], [4.0]], dtype=tl.float64)
    expected, residual, *_ = T.lstsq(a, b)
    actual, actual_residual, *_ = T.lstsq(a.cuda(), b.cuda())
    assert tl.context(actual)["device"].type == "cuda"
    assert_array_almost_equal(actual.cpu(), expected)
    assert_array_almost_equal(actual_residual.cpu(), residual)


def test_qr():
    M = 8
    N = 5
    A = T.tensor(np.random.random((M, N)))
    Q, R = T.qr(A)

    assert T.shape(Q) == (M, N), "Unexpected shape"
    assert T.shape(R) == (N, N), "Unexpected shape"

    # assert that the columns of Q are orthonormal
    Q_column_norms = T.norm(Q, 2, axis=0)
    assert_array_almost_equal(Q_column_norms, T.ones(N))
    for i in range(N):
        for j in range(i):
            dot_product = T.to_numpy(T.dot(Q[:, i], Q[:, j]))
            assert dot_product < 1e-6, "Columns of Q not orthogonal"

    A_reconstructed = T.dot(Q, R)
    assert_array_almost_equal(A, A_reconstructed)


def test_prod():
    v = T.tensor([3, 4, 5])
    x = T.to_numpy(T.prod(v))
    assert_equal(x, 60)


def test_index_update():
    np_tensor = np.random.random((3, 5)).astype(dtype=np.float32)
    tensor = tl.tensor(np.copy(np_tensor))
    np_insert = np.random.random((3, 2)).astype(dtype=np.float32)
    insert = tl.tensor(np.copy(np_insert))

    np_tensor[:, 1:3] = np_insert
    tensor = tl.index_update(tensor, tl.index[:, 1:3], insert)
    assert_array_equal(np_tensor, tensor)

    np_tensor = np.random.random((3, 5)).astype(dtype=np.float32)
    tensor = tl.tensor(np.copy(np_tensor))
    np_tensor[2, :] = 2
    tensor = tl.index_update(tensor, tl.index[2, :], 2)
    assert_array_equal(np_tensor, tensor)


def test_sum():
    rng = tl.check_random_state(0)
    tensor = tl.tensor(rng.random_sample((5, 6, 7)))
    all_kwargs = [
        {},
        {"axis": 1},
        {"axis": 1, "keepdims": True},
        {"axis": 1, "keepdims": False},
        {"keepdims": True},
        {"keepdims": False},
        {"axis": None, "keepdims": True},
        {"axis": (0, 2), "keepdims": True},
        {"axis": (0, 2), "keepdims": False},
        {"axis": (0, 2)},
    ]
    for kwargs in all_kwargs:
        np.testing.assert_allclose(
            tl.to_numpy(tl.sum(tensor, **kwargs)),
            np.sum(tl.to_numpy(tensor), **kwargs),
            rtol=1e-5,  # Single precision
            err_msg=f"Sum not same as numpy with kwargs: {kwargs}",
        )


def test_sum_keepdims():
    rng = tl.check_random_state(0)
    random_matrix = tl.tensor(rng.random_sample((10, 20)))

    summed_matrix1 = tl.sum(random_matrix, axis=0)
    assert tl.shape(summed_matrix1) == (20,)
    summed_matrix2 = tl.sum(random_matrix, axis=0, keepdims=False)
    assert tl.shape(summed_matrix2) == (20,)
    summed_matrix3 = tl.sum(random_matrix, axis=0, keepdims=True)
    assert tl.shape(summed_matrix3) == (1, 20)

    summed_matrix4 = tl.sum(random_matrix, axis=1)
    assert tl.shape(summed_matrix4) == (10,)
    summed_matrix5 = tl.sum(random_matrix, axis=1, keepdims=False)
    assert tl.shape(summed_matrix5) == (10,)
    summed_matrix6 = tl.sum(random_matrix, axis=1, keepdims=True)
    assert tl.shape(summed_matrix6) == (10, 1)

    # Third order tensor
    random_tensor = tl.tensor(rng.random_sample((10, 20, 30)))

    summed_tensor1 = tl.sum(random_tensor, axis=0)
    assert tl.shape(summed_tensor1) == (20, 30)
    summed_tensor2 = tl.sum(random_tensor, axis=0, keepdims=False)
    assert tl.shape(summed_tensor2) == (20, 30)
    summed_tensor3 = tl.sum(random_tensor, axis=0, keepdims=True)
    assert tl.shape(summed_tensor3) == (1, 20, 30)

    summed_tensor4 = tl.sum(random_tensor, axis=1)
    assert tl.shape(summed_tensor4) == (10, 30)
    summed_tensor5 = tl.sum(random_tensor, axis=1, keepdims=False)
    assert tl.shape(summed_tensor5) == (10, 30)
    summed_tensor6 = tl.sum(random_tensor, axis=1, keepdims=True)
    assert tl.shape(summed_tensor6) == (10, 1, 30)

    summed_tensor7 = tl.sum(random_tensor, axis=2)
    assert tl.shape(summed_tensor7) == (10, 20)
    summed_tensor8 = tl.sum(random_tensor, axis=2, keepdims=False)
    assert tl.shape(summed_tensor8) == (10, 20)
    summed_tensor9 = tl.sum(random_tensor, axis=2, keepdims=True)
    assert tl.shape(summed_tensor9) == (10, 20, 1)


def test_logsumexp():
    """Test the logsumexp implementation against the scipy baseline result."""

    # Example data
    x = np.arange(24).reshape((3, 4, 2)).astype(np.float32)

    # Tensorly tensor
    tensor = tl.tensor(x)

    # Compare against scipy baseline result
    for axis in [0, 1, 2]:
        # Run tensorly logsumexp
        tensorly_result = tl.logsumexp(tensor, axis=axis)
        scipy_result = special.logsumexp(x, axis=axis)
        assert_allclose(tensorly_result, scipy_result)


def test_dtype_tensor_init():
    dtypes_np = [np.float32, np.float64, np.int32, np.int64]
    dtypes_torch = [
        tl.float32,
        tl.float64,
        tl.int32,
        tl.int64,
    ]
    for dtype_np, dtype_torch in zip(dtypes_np, dtypes_torch):
        # Numpy array
        array = np.zeros((1,), dtype=dtype_np)

        # No dtype given -> dtype should be inferred from input array
        tensor = T.tensor(array)
        assert tensor.dtype == dtype_torch

        # dtype given -> dtype should be overwritten
        for dtype in dtypes_torch:
            # Check init from numpy array
            tensor = T.tensor(array, dtype=dtype)
            assert tensor.dtype == dtype

            # Check init from python list
            array_py = array.tolist()
            tensor = T.tensor(array_py, dtype=dtype)
            assert tensor.dtype == dtype


def test_dtype_tensor_init_paddle():
    dtypes_np = [np.float32, np.float64, np.int32, np.int64]
    dtypes_paddle = [
        tl.float32,
        tl.float64,
        tl.int32,
        tl.int64,
    ]
    for dtype_np, dtype_paddle in zip(dtypes_np, dtypes_paddle):
        # Numpy array
        array = np.zeros((1,), dtype=dtype_np)

        # No dtype given -> dtype should be inferred from input array
        tensor = T.tensor(array)
        assert tensor.dtype == dtype_paddle

        # dtype given -> dtype should be overwritten
        for dtype in dtypes_paddle:
            # Check init from numpy array
            tensor = T.tensor(array, dtype=dtype)
            assert tensor.dtype == dtype

            # Check init from python list
            array_py = array.tolist()
            tensor = T.tensor(array_py, dtype=dtype)
            assert tensor.dtype == dtype


@pytest.mark.parametrize("shape", [(3, 3), (2, 4), (4, 2), (1, 1)])
@pytest.mark.parametrize("vector", [False, True])
@pytest.mark.parametrize("transpose", [False, True])
def test_fill_diagonal(shape, vector, transpose):
    original = np.arange(np.prod(shape), dtype=float).reshape(shape)
    values = np.arange(min(shape), dtype=float) if vector else 2.5
    expected = original.copy()
    np.fill_diagonal(expected, values)
    tensor = tl.transpose(tl.tensor(original.T)) if transpose else tl.tensor(original)
    values = tl.tensor(values) if vector else values
    result = tl.fill_diagonal(tensor, values)
    assert_array_equal(result, expected)
    assert_equal(tl.context(result), tl.context(tensor))
    assert_array_equal(T.fill_diagonal(tl.tensor(original), values), expected)


def test_fill_diagonal_requires_matrix():
    with pytest.raises(ValueError, match="two-dimensional"):
        tl.fill_diagonal(tl.ones(3), 0)


def test_fill_diagonal_tensorflow_gradient():
    if tl.get_backend() != "tensorflow":
        pytest.skip("TensorFlow-specific gradient control")
    import tensorflow as tf

    tensor = tf.Variable([[1.0, 2.0], [3.0, 4.0]])
    with tf.GradientTape() as tape:
        values = tf.linalg.diag_part(tensor) + 0.1
        result = tl.fill_diagonal(tensor, values)
        loss = tf.reduce_sum(result**2)
    assert_array_almost_equal(tape.gradient(loss, tensor), [[2.2, 4.0], [6.0, 8.2]])


def test_numpy_device():
    with tl.backend_context("numpy"):
        tensor = tl.tensor((3, 3), dtype=T.float64, device="cpu")
        assert_equal(tensor.device, "cpu")
        assert_equal(
            tl.context(tensor), {"dtype": np.dtype("float64"), "device": "cpu"}
        )

        # Creating tensors from context preserves dtype and device
        ctx = tl.context(tensor)
        for created in (
            tl.tensor([1, 2, 3], **ctx),
            tl.zeros((2, 2), **ctx),
            tl.ones((2, 2), **ctx),
            tl.eye(2, **ctx),
            tl.zeros_like(tensor, **ctx),
        ):
            assert_equal(created.dtype, tensor.dtype)
            assert_equal(created.device, "cpu")

        # Invalid device should raise ValueError
        with assert_raises(ValueError):
            tl.tensor((3, 3), dtype=T.float64, device="cuda")

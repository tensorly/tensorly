from copy import copy as _py_copy
from packaging.version import Version

import numpy as np
import scipy
import scipy.linalg
import scipy.sparse.linalg
import sparse

from . import register_sparse_backend
from ....backend.core import Backend

_MIN_SPARSE_VERSION = Version("0.4.1+10.g81eccee")
_REQUIRED_SPARSE_FUNCTIONS = [
    "where",
    "concatenate",
    "kron",
    "zeros",
    "zeros_like",
    "eye",
    "ones",
    "stack",
]
_missing = [name for name in _REQUIRED_SPARSE_FUNCTIONS if not hasattr(sparse, name)]
if _missing or not hasattr(sparse, "__version__"):
    raise ImportError(
        "NumPy sparse backend requires the PyData `sparse` package, but the "
        f"`sparse` module imported from {getattr(sparse, '__file__', None)!r} is "
        f"missing {_missing or '__version__'}. Check for a different package or a "
        "local file named `sparse` shadowing it."
    )
if Version(sparse.__version__) < _MIN_SPARSE_VERSION:
    raise ImportError(
        f"NumPy sparse backend requires `sparse` version >= {_MIN_SPARSE_VERSION!r}"
    )


def is_sparse(x):
    return isinstance(x, sparse.SparseArray)


class NumpySparseBackend(Backend, backend_name="numpy.sparse"):
    @staticmethod
    def context(tensor):
        return {"dtype": tensor.dtype}  # , 'density':tensor.density}

    @staticmethod
    def tensor(data, dtype=None):
        if is_sparse(data):
            return (
                data.astype(dtype)
                if dtype is not None and dtype != data.dtype
                else data
            )
        elif isinstance(data, np.ndarray):
            return sparse.COO.from_numpy(data.astype(dtype, copy=False))
        else:
            return sparse.COO.from_numpy(np.array(data, dtype=dtype))

    @staticmethod
    def is_tensor(obj):
        return is_sparse(obj)

    @staticmethod
    def to_numpy(tensor):
        return tensor.todense() if is_sparse(tensor) else np.array(tensor)

    @staticmethod
    def copy(tensor):
        return _py_copy(tensor)

    @staticmethod
    def clip(tensor, a_min=None, a_max=None):
        return np.clip(tensor, a_min, a_max)

    @staticmethod
    def argmax(tensor, axis=None):
        # `np.argmax` on a COO array returns a sparse array; indices are
        # needed as plain integers (e.g. for sign flipping in the SVD).
        result = np.argmax(tensor, axis=axis)
        return result.todense() if is_sparse(result) else result

    @staticmethod
    def index_update(tensor, indices, values):
        # COO arrays are immutable, so rebuild from a dense copy. This is
        # intended for small arrays such as factor matrices.
        if not is_sparse(tensor):
            tensor[indices] = values
            return tensor
        dense = tensor.todense()
        dense[indices] = values.todense() if is_sparse(values) else values
        return sparse.COO.from_numpy(dense)

    @staticmethod
    def norm(tensor, order=2, axis=None):
        # handle difference in default axis notation
        if axis == ():
            axis = None

        if order == "inf":
            result = np.max(np.abs(tensor), axis=axis)
        elif order == 1:
            result = np.sum(np.abs(tensor), axis=axis)
        elif order == 2:
            result = np.sqrt(np.sum(tensor**2, axis=axis))
        else:
            result = np.sum(np.abs(tensor) ** order, axis=axis) ** (1 / order)

        # Older sparse versions reduce to NumPy scalars, while newer versions
        # return 0-dimensional COO arrays. Keep the backend result consistent.
        if np.ndim(result) == 0 and not is_sparse(result):
            return NumpySparseBackend.tensor(result)
        return result

    def dot(self, x, y):
        if is_sparse(x) or is_sparse(y):
            return sparse.dot(x, y)
        return np.dot(x, y)

    @staticmethod
    def einsum(subscripts, *operands):
        # `sparse.einsum` requires all its SparseArray operands to have a
        # zero fill value (it can't do the einsum on the implicit fill
        # values), but e.g. `tl.ones(...)` produces a COO array with fill
        # value 1 and no stored entries. Such operands aren't meaningfully
        # sparse anyway (they hold no explicit zeros to exploit), so densify
        # just those before delegating, and leave zero-filled sparse operands
        # untouched to avoid blowing up memory.
        operands = [
            (
                operand.todense()
                if is_sparse(operand) and operand.fill_value != 0
                else operand
            )
            for operand in operands
        ]
        return sparse.einsum(subscripts, *operands)

    def solve(self, A, b):
        """
        Compute x s.t. Ax = b
        """
        if is_sparse(A) or is_sparse(b):
            A, b = A.tocsc(), b.tocsc()
            x = sparse.COO(scipy.sparse.linalg.spsolve(A, b))
        else:
            x = np.linalg.solve(A, b)

        return x

    def svd(self, matrix, full_matrices=True):
        """Compute the singular value decomposition of a sparse matrix.

        A reduced decomposition can be computed from a sparse Gram matrix. A
        full decomposition necessarily returns dense square singular-vector
        matrices, so defer to SciPy's dense implementation in that case.
        """
        if not is_sparse(matrix) or full_matrices:
            if is_sparse(matrix):
                matrix = matrix.todense()
            return scipy.linalg.svd(matrix, full_matrices=full_matrices)

        return self.partial_svd(matrix, n_eigenvecs=min(matrix.shape))

    def partial_svd(self, matrix, n_eigenvecs=None, random_state=None, **kwargs):
        # Check that matrix is... a matrix!
        if matrix.ndim != 2:
            raise ValueError(
                f"matrix must be a matrix. Dimension number is {matrix.ndim} != 2"
            )

        # Choose what to do depending on the params
        dim_1, dim_2 = matrix.shape
        if dim_1 <= dim_2:
            min_dim = dim_1
        else:
            min_dim = dim_2

        # Promote before the Gram product to avoid integer overflow, boolean
        # arithmetic and loss of precision for nearly dependent rows or columns.
        if is_sparse(matrix) and (
            matrix.dtype.kind in "biu" or matrix.dtype.type is np.float16
        ):
            matrix = matrix.astype(np.float64)

        if not is_sparse(matrix) and (n_eigenvecs is None or n_eigenvecs >= min_dim):
            if n_eigenvecs is None or n_eigenvecs > min_dim:
                full_matrices = True
            else:
                full_matrices = False
            # Default on standard SVD
            U, S, V = scipy.linalg.svd(matrix, full_matrices=full_matrices)
            U, S, V = U[:, :n_eigenvecs], S[:n_eigenvecs], V[:n_eigenvecs, :]
            return U, S, V
        elif n_eigenvecs is None:
            raise ValueError("n_eigenvecs cannot be none")
        elif is_sparse(matrix) and matrix.nnz == 0:
            # all-zeros matrix, so we should do a quick return.
            U = sparse.eye(dim_1, n_eigenvecs, dtype=matrix.dtype)
            S = np.zeros(n_eigenvecs, dtype=matrix.dtype)
            V = sparse.eye(dim_2, n_eigenvecs, dtype=matrix.dtype)
        else:
            if n_eigenvecs > min_dim:
                msg = (
                    f"n_eigenvecs is {n_eigenvecs}; greater than the minimum matrix "
                    f"dimension ({min(matrix.shape)})"
                )
                raise ValueError(msg)
            if np.issubdtype(matrix.dtype, np.complexfloating):
                raise NotImplementedError("Complex dtypes")
            # We can perform a partial SVD
            rng = self.check_random_state(random_state)
            # initilize with [-1, 1] as in ARPACK
            v0 = rng.uniform(-1, 1, min_dim)

            # First choose whether to use X * X.T or X.T *X
            if dim_1 < dim_2:
                conj = matrix.T
                xxT = matrix.dot(conj)
                if is_sparse(xxT):
                    xxT = xxT.to_scipy_sparse()
                if n_eigenvecs >= xxT.shape[0]:
                    # use dense form when sparse form will fail
                    S, U = scipy.linalg.eigh(xxT.toarray())
                else:
                    S, U = scipy.sparse.linalg.eigsh(
                        xxT, k=n_eigenvecs, which="LM", v0=v0
                    )
                S = np.sqrt(np.clip(S, 0, None))
                inverse = np.divide(
                    1,
                    S,
                    out=np.zeros_like(S),
                    where=S > np.finfo(S.dtype).eps,
                )
                V = conj.dot(U * inverse[None, :])
            else:
                xTx = matrix.T.dot(matrix)
                if is_sparse(xTx):
                    xTx = xTx.to_scipy_sparse()
                if n_eigenvecs >= xTx.shape[0]:
                    # use dense form when sparse form will fail
                    S, V = scipy.linalg.eigh(xTx.toarray())
                else:
                    S, V = scipy.sparse.linalg.eigsh(
                        xTx, k=n_eigenvecs, which="LM", v0=v0
                    )
                S = np.sqrt(np.clip(S, 0, None))
                inverse = np.divide(
                    1,
                    S,
                    out=np.zeros_like(S),
                    where=S > np.finfo(S.dtype).eps,
                )
                U = matrix.dot(V * inverse[None, :])

            # WARNING: here, V is still the transpose of what it should be
            U, S, V = U[:, ::-1], S[::-1], V[:, ::-1]
            if dim_1 < dim_2:
                V, R = np.linalg.qr(V)
                V *= np.where(np.diag(R) >= 0, 1, -1)
            else:
                U, R = np.linalg.qr(U)
                U *= np.where(np.diag(R) >= 0, 1, -1)
        return U, S, V.T.conj()


for name in [
    "int64",
    "int32",
    "float64",
    "float32",
    "transpose",
    "moveaxis",
    "reshape",
    "ndim",
    "max",
    "min",
    "all",
    "mean",
    "sum",
    "prod",
    "sqrt",
    "abs",
    "sign",
    "arange",
    "conj",
    "real",
    "shape",
]:
    NumpySparseBackend.register_method(name, getattr(np, name))

for name in _REQUIRED_SPARSE_FUNCTIONS:
    NumpySparseBackend.register_method(name, getattr(sparse, name))

"""Check that ArrayAPIBackend relies only on the array API standard.

The shared backend is instantiated on ``array_api_strict``, a namespace that
provides the standard and nothing else, and every generic method is compared
with NumPy's own result. A method that used a non-standard function or keyword
would fail here.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_almost_equal, assert_array_equal

from ..backend.core import ArrayAPIBackend

xps = pytest.importorskip("array_api_strict")


class StrictBackend(ArrayAPIBackend, backend_name=None):
    """Not registered as a backend: backend_name=None."""

    xp = xps
    native = np  # only used by einsum, kron, trace, diag and lstsq: not tested here

    @staticmethod
    def tensor(data, dtype=None, **kwargs):
        return xps.asarray(data, dtype=dtype, copy=True)

    @staticmethod
    def context(tensor):
        return {"dtype": tensor.dtype}

    @staticmethod
    def is_tensor(tensor):
        return isinstance(tensor, xps.Array)

    @staticmethod
    def to_numpy(tensor):
        return np.from_dlpack(tensor)


strict = StrictBackend()
rng = np.random.RandomState(0)
A = rng.randn(3, 4)
B = rng.randn(4, 5)
T = rng.randn(2, 3, 4)
v = rng.randn(4)

# (method name, args, kwargs, reference computed with NumPy)
CASES = [
    ("shape", (T,), {}, T.shape),
    ("ndim", (T,), {}, T.ndim),
    ("copy", (A,), {}, A),
    ("concatenate", ([A, A],), {}, np.concatenate([A, A])),
    ("concatenate", ((A, A),), {"axis": 1}, np.concatenate([A, A], axis=1)),
    ("transpose", (T,), {}, np.transpose(T)),
    ("transpose", (T, [1, 0, 2]), {}, np.transpose(T, [1, 0, 2])),
    ("cumsum", (A,), {}, np.cumsum(A)),
    ("cumsum", (A,), {"axis": 1}, np.cumsum(A, axis=1)),
    ("clip", (A, -0.5, 0.5), {}, np.clip(A, -0.5, 0.5)),
    ("clip", (A,), {"a_max": 0.2}, np.clip(A, None, 0.2)),
    ("sort", (A,), {"axis": None}, np.sort(A, axis=None)),
    ("sort", (A,), {"axis": 0}, np.sort(A, axis=0)),
    ("sort", (v,), {}, np.sort(v)),
    ("argsort", (A,), {"axis": None}, np.argsort(A, axis=None)),
    ("argsort", (A,), {"axis": 0}, np.argsort(A, axis=0)),
    ("dot", (A, B), {}, np.dot(A, B)),
    ("dot", (A, v), {}, np.dot(A, v)),
    ("dot", (v, v), {}, np.dot(v, v)),
    ("dot", (T, B), {}, np.dot(T, B)),
    ("dot", (A, T.transpose(0, 2, 1)), {}, np.dot(A, T.transpose(0, 2, 1))),
    ("norm", (A,), {}, np.sqrt(np.sum(A**2))),
    ("norm", (A, 1), {}, np.sum(np.abs(A))),
    ("norm", (A, "inf"), {}, np.max(np.abs(A))),
    ("norm", (A, 2), {"axis": 0}, np.sqrt(np.sum(A**2, axis=0))),
    ("norm", (A, 3), {"axis": ()}, np.sum(np.abs(A) ** 3) ** (1 / 3)),
    ("logsumexp", (A,), {}, np.log(np.sum(np.exp(A), axis=0))),
    ("logsumexp", (A,), {"axis": 1}, np.log(np.sum(np.exp(A), axis=1))),
    ("logsumexp", (A,), {"axis": None}, np.log(np.sum(np.exp(A)))),
    # Functions bound directly from the namespace
    ("sum", (A,), {"axis": 0}, np.sum(A, axis=0)),
    ("max", (A,), {"axis": 1}, np.max(A, axis=1)),
    ("argmin", (A,), {}, np.argmin(A)),
    ("flip", (A,), {}, np.flip(A)),
    ("moveaxis", (T, 0, -1), {}, np.moveaxis(T, 0, -1)),
    ("arcsin", (A * 0.3,), {}, np.arcsin(A * 0.3)),
    ("tensordot", (T, T), {"axes": ([1, 2], [1, 2])}, np.tensordot(T, T, ([1, 2], [1, 2]))),
    # Arguments passed positionally, as TensorLy code does: the standard makes
    # several of these keyword-only.
    ("max", (A, 1), {}, np.max(A, 1)),
    ("min", (A, 0), {}, np.min(A, 0)),
    ("sum", (A, 0), {}, np.sum(A, 0)),
    ("mean", (A, 1), {}, np.mean(A, 1)),
    ("prod", (A, 0), {}, np.prod(A, 0)),
    ("all", (A > 0, 0), {}, np.all(A > 0, 0)),
    ("any", (A > 0, 1), {}, np.any(A > 0, 1)),
    ("flip", (A, 0), {}, np.flip(A, 0)),
    ("count_nonzero", (A > 0, 0), {}, np.count_nonzero(A > 0, 0)),
    ("tensordot", (A, B, 1), {}, np.tensordot(A, B, 1)),
    ("tensordot", (T, T, ([1, 2], [1, 2])), {}, np.tensordot(T, T, ([1, 2], [1, 2]))),
    ("ones", ((2, 3), xps.float32), {}, np.ones((2, 3), np.float32)),
    ("zeros", ((2, 3), xps.float32), {}, np.zeros((2, 3), np.float32)),
    ("eye", (3, 4, 1), {}, np.eye(3, 4, 1)),
    ("max", (A,), {"axis": 0, "keepdims": True}, np.max(A, axis=0, keepdims=True)),
    ("where", (A > 0,), {}, np.where(A > 0)),
    ("where", (A > 0, A, 0.0), {}, np.where(A > 0, A, 0.0)),
]


@pytest.mark.parametrize(
    "name, args, kwargs, expected", CASES, ids=[c[0] for c in CASES]
)
def test_generic_methods_use_only_the_standard(name, args, kwargs, expected):
    def convert(arg):
        if isinstance(arg, np.ndarray):
            return strict.tensor(arg)
        if isinstance(arg, (list, tuple)) and any(
            isinstance(a, np.ndarray) for a in arg
        ):
            return type(arg)(convert(a) for a in arg)
        return arg

    result = getattr(strict, name)(*[convert(a) for a in args], **kwargs)
    if isinstance(expected, tuple) and expected and isinstance(expected[0], np.ndarray):
        assert len(result) == len(expected)
        for r, e in zip(result, expected):
            assert_array_equal(strict.to_numpy(r), e)
    elif isinstance(expected, (tuple, int)) and not isinstance(expected, np.ndarray):
        assert result == expected
    elif np.asarray(expected).dtype.kind in "iub":
        assert_array_equal(strict.to_numpy(result), expected)
    else:
        assert_array_almost_equal(strict.to_numpy(result), expected)


def test_abstract_backend_is_not_registered():
    assert StrictBackend not in ArrayAPIBackend._available_backends.values()
    assert ArrayAPIBackend not in ArrayAPIBackend._available_backends.values()

import numpy as np
import scipy.special

from .core import ArrayAPIBackend


class NumpyBackend(ArrayAPIBackend, backend_name="numpy"):
    # NumPy >= 2 follows the array API standard, so it is its own namespace.
    xp = np
    native = np
    native_numpy_signatures = True

    @staticmethod
    def context(tensor):
        return {"dtype": tensor.dtype, "device": tensor.device}

    @staticmethod
    def tensor(data, dtype=None, device=None, **kwargs):
        return np.asarray(data, dtype=dtype, copy=True, device=device)

    @staticmethod
    def is_tensor(tensor):
        return isinstance(tensor, np.ndarray)

    @staticmethod
    def to_numpy(tensor):
        return np.copy(tensor)

    @staticmethod
    def logsumexp(tensor, axis=0):
        return scipy.special.logsumexp(tensor, axis=axis)

    # np.shape also accepts array-likes such as nested lists.
    shape = staticmethod(np.shape)
    digamma = staticmethod(scipy.special.digamma)

try:
    import cupy as cp
    import cupyx.scipy.special
except ImportError as error:
    message = (
        "Impossible to import cupy.\n"
        "To use TensorLy with the cupy backend, "
        "you must first install cupy!"
    )
    raise ImportError(message) from error

import array_api_compat.cupy as cupy_xp

from .core import ArrayAPIBackend


class CupyBackend(ArrayAPIBackend, backend_name="cupy"):
    xp = cupy_xp
    native = cp
    native_numpy_signatures = True

    @staticmethod
    def context(tensor):
        return {"dtype": tensor.dtype}

    @staticmethod
    def tensor(data, dtype=None, **kwargs):
        return cp.array(data, dtype=dtype)

    @staticmethod
    def is_tensor(tensor):
        return isinstance(tensor, cp.ndarray)

    @staticmethod
    def to_numpy(tensor):
        if isinstance(tensor, cp.ndarray):
            return cp.asnumpy(tensor)
        return tensor

    digamma = staticmethod(cupyx.scipy.special.digamma)

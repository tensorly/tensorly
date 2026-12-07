from packaging.version import Version

try:
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import jax.scipy.special
except ImportError as error:
    message = (
        "Impossible to import JAX.\n"
        "To use TensorLy with the JAX backend, "
        "you must first install JAX!"
    )
    raise ImportError(message) from error

import numpy

from .core import ArrayAPIBackend

if Version(jax.__version__) < Version("0.4.32"):
    raise RuntimeError("TensorLy only supports JAX v0.4.32 and above.")


class JaxBackend(ArrayAPIBackend, backend_name="jax"):
    # jax.numpy follows the array API standard since JAX 0.4.32.
    xp = jnp
    native = jnp
    native_numpy_signatures = True

    @staticmethod
    def context(tensor):
        return {"dtype": tensor.dtype}

    @staticmethod
    def tensor(data, dtype=None, **kwargs):
        return jnp.array(data, dtype=dtype)

    @staticmethod
    def is_tensor(tensor):
        return isinstance(tensor, jnp.ndarray)

    @staticmethod
    def to_numpy(tensor):
        return numpy.asarray(tensor)

    def copy(self, tensor):
        # See https://github.com/tensorly/tensorly/pull/397
        # and https://github.com/google/jax/issues/3473
        return self.tensor(tensor.copy(), **self.context(tensor))

    @staticmethod
    def lstsq(a, b, rcond=None):
        return jnp.linalg.lstsq(a, b, rcond=rcond, numpy_resid=True)

    @staticmethod
    def logsumexp(tensor, axis=0):
        return jax.scipy.special.logsumexp(tensor, axis=axis)

    @staticmethod
    def index_update(tensor, indices, values):
        return tensor.at[indices].set(values)

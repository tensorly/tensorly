from packaging.version import Version

try:
    import torch
except ImportError as error:
    message = (
        "Impossible to import PyTorch.\n"
        "To use TensorLy with the PyTorch backend, "
        "you must first install PyTorch!"
    )
    raise ImportError(message) from error

import array_api_compat.torch as torch_xp

import numpy as np

from .core import ArrayAPIBackend

if Version(torch.__version__) < Version("1.9.0"):
    raise RuntimeError("TensorLy only supports pytorch v1.9.0 and above.")


class PyTorchBackend(ArrayAPIBackend, backend_name="pytorch"):
    xp = torch_xp
    native = torch

    @staticmethod
    def context(tensor):
        return {
            "dtype": tensor.dtype,
            "device": tensor.device,
            "requires_grad": tensor.requires_grad,
        }

    @staticmethod
    def tensor(data, dtype=None, device=None, requires_grad=None):
        """
        Tensor constructor for the PyTorch backend.

        Parameters
        ----------
        data : array-like
            Data for the tensor.
        dtype : torch.dtype, optional
            Data type of the tensor. If None, the dtype is inferred from the data.
        device : Union[str, torch.device], optional
            Device on which the tensor is allocated. If None, the device is inferred from the data in case of a torch
            Tensor.
        requires_grad : bool, optional.
            If autograd should record operations on the returned tensor. If None, requires_grad is inferred from the
            data.

        """
        if isinstance(data, torch.Tensor):
            # If source is a tensor, use clone-detach as suggested by PyTorch
            tensor = data.clone().detach()
        else:
            # Else, use PyTorch's tensor constructor
            tensor = torch.tensor(data)

        # Set dtype/device/requires_grad if specified
        if dtype is not None:
            tensor = tensor.type(dtype)
        if device is not None:
            tensor = tensor.to(device=device)
        if requires_grad is not None:
            tensor.requires_grad_(requires_grad)
        return tensor

    @staticmethod
    def is_tensor(tensor):
        return torch.is_tensor(tensor)

    @staticmethod
    def to_numpy(tensor):
        if torch.is_tensor(tensor):
            if tensor.requires_grad:
                tensor = tensor.detach()
            if tensor.cuda:
                tensor = tensor.cpu()
            return tensor.numpy()
        elif isinstance(tensor, np.ndarray):
            return tensor
        else:
            return np.asarray(tensor)

    @staticmethod
    def copy(tensor):
        return tensor.clone()

    @staticmethod
    def clip(tensor, a_min=None, a_max=None, inplace=False):
        if inplace:
            return torch.clip(tensor, a_min, a_max, out=tensor)
        return torch_xp.clip(tensor, a_min, a_max)

    @staticmethod
    def lstsq(a, b, rcond=None, driver=None):
        """Keep the CPU SVD driver and use CUDA's full-rank driver."""
        if driver is None:
            driver = "gels" if a.is_cuda else "gelsd"
        return torch.linalg.lstsq(a, b, rcond=rcond, driver=driver)

    @staticmethod
    def logsumexp(tensor, axis=0):
        return torch.logsumexp(tensor, dim=axis)

    digamma = staticmethod(torch.digamma)

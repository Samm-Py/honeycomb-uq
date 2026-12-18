"""Models compiled from C++ with SPARROW and loaded as shared libraries."""
import ctypes
import os
from math import comb
from pathlib import Path

import numpy as np

__all__ = ["CppModel", "include_dir"]

ABI_VERSION = 1                                       # honeycomb::uq::detail::export_abi_version in export.hpp
_double_p = ctypes.POINTER(ctypes.c_double)


def include_dir():
    """The folder holding Honeycomb UQ's C++ headers (``honeycomb_uq/export.hpp`` and the headers it includes): pass it
    to the compiler with ``-I``, next to SPARROW's own include folder."""
    here = Path(__file__).resolve().parent
    for candidate in (here / "include", here.parents[1] / "include"):     # installed package; source checkout
        if (candidate / "honeycomb_uq" / "export.hpp").is_file():
            return str(candidate)
    raise FileNotFoundError("Honeycomb UQ's C++ headers were not found next to the package or in a source checkout")


class CppModel:
    """A model compiled into a shared library with ``HONEYCOMB_EXPORT_MODEL`` (``honeycomb_uq/export.hpp``).

    ``CppModel(path)`` loads the library; give the object to `Study.drive` or `SROM.build` like any model. Its TSEs
    (`jets`) and its plain runs (`values`, the model on doubles) come from the library in one call per batch of
    points, and a C++ exception becomes a Python ``RuntimeError`` carrying its message, so the workflow records the
    run as failed.
    """

    def __init__(self, path):
        self.path = os.path.abspath(os.fspath(path))
        lib = ctypes.CDLL(self.path)
        try:
            for name in ("honeycomb_abi_version", "honeycomb_dimension", "honeycomb_max_order"):
                getattr(lib, name).restype = ctypes.c_int
                getattr(lib, name).argtypes = []
            jets, values = lib.honeycomb_jets, lib.honeycomb_values
        except AttributeError as error:
            missing = str(error).split("undefined symbol: ")[-1].split(".")[0]
            raise ValueError(f"{self.path} does not export a model ({missing} is missing): build it with this "
                             "version's HONEYCOMB_EXPORT_MODEL (honeycomb_uq/export.hpp)") from error
        version = lib.honeycomb_abi_version()
        if version != ABI_VERSION:
            raise ValueError(f"{self.path} was built with interface version {version}; this Honeycomb UQ reads "
                             f"version {ABI_VERSION}: rebuild it against these headers (include_dir())")
        jets.restype = ctypes.c_int
        jets.argtypes = [_double_p, ctypes.c_size_t, ctypes.c_int, _double_p, ctypes.c_char_p, ctypes.c_size_t]
        values.restype = ctypes.c_int
        values.argtypes = [_double_p, ctypes.c_size_t, _double_p, ctypes.c_char_p, ctypes.c_size_t]
        self._lib = lib
        self.dimension = lib.honeycomb_dimension()
        self.max_order = lib.honeycomb_max_order()
        self.provider_id = f"cpp:{os.path.basename(self.path)}"

    def __repr__(self):
        return f"CppModel({self.path!r}: {self.dimension} inputs, orders 0..{self.max_order})"

    def preflight(self, dimension, order):
        """Raise ``ValueError`` unless the library takes `dimension` inputs and was compiled for `order`."""
        if dimension != self.dimension or not 0 <= order <= self.max_order:
            raise ValueError(f"{self.provider_id} takes {self.dimension} inputs and orders 0..{self.max_order}; "
                             f"asked for {dimension} inputs at order {order}")

    def values(self, x):
        """Plain runs: the model on doubles at the points `x` (n by dimension), an array of n values."""
        x = np.ascontiguousarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.dimension:
            raise ValueError(f"points must have shape (n, {self.dimension})")
        out = np.empty(len(x))
        error = ctypes.create_string_buffer(1024)
        code = self._lib.honeycomb_values(x.ctypes.data_as(_double_p), len(x), out.ctypes.data_as(_double_p),
                                          error, len(error))
        if code != 0:
            raise RuntimeError(f"{self.provider_id}: {error.value.decode(errors='replace')}")
        return out

    def jets(self, anchors, order):
        """TSEs of `order` at `anchors` (n by dimension): an n by ``comb(dimension + order, order)`` array of the
        coefficients :math:`D^\\alpha f/\\alpha!`, in the order of `multi_indices`."""
        x = np.ascontiguousarray(anchors, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError("anchors must have shape (n, dimension)")
        order = int(order)
        self.preflight(x.shape[1], order)
        out = np.empty((len(x), comb(self.dimension + order, order)))
        error = ctypes.create_string_buffer(1024)
        code = self._lib.honeycomb_jets(x.ctypes.data_as(_double_p), len(x), order, out.ctypes.data_as(_double_p),
                                        error, len(error))
        if code != 0:
            raise RuntimeError(f"{self.provider_id}: {error.value.decode(errors='replace')}")
        return out

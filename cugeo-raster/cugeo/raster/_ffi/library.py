# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load and configure the process-wide cugeo-raster C ABI library."""

from __future__ import annotations

import ctypes as ct
import importlib.util
import os
import pathlib
from typing import Any

from .signatures import configure_signatures
from .structures import _Error


def _repository_root() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parents[3]


def _library_path() -> pathlib.Path:
    if value := os.environ.get("CUGEO_RASTER_LIBRARY"):
        return pathlib.Path(value)
    packaged = pathlib.Path(__file__).resolve().parent.parent / "libcugeo_raster.so"
    if packaged.exists():
        return packaged
    root = _repository_root()
    target = pathlib.Path(os.environ.get("CARGO_TARGET_DIR", root / "target"))
    if not target.is_absolute():
        target = root / target
    for profile in ("debug", "release"):
        candidate = target / profile / "libcugeo_raster.so"
        if candidate.exists():
            return candidate
    raise ImportError(
        "libcugeo_raster.so is not installed; build it with `cargo build --locked`"
    )


_loaded: ct.CDLL | None = None
_preloaded_nvimagecodec: ct.CDLL | None = None
_preloaded_nvjpeg2k: ct.CDLL | None = None
_preloaded_nvtiff: ct.CDLL | None = None
_preloaded_nvcomp: ct.CDLL | None = None
_preloaded_cugeo_proj: ct.CDLL | None = None
# Finalizers cannot return a retryable handle to Python. If an explicit close
# was omitted and cleanup fails, fail-stop before Python can reclaim external
# CUDA owners. Cache the callable for interpreter teardown.
_abort_process = os.abort


def _close_raw_handle_or_abort(
    close: Any,
    handle: ct.c_void_p,
    error: _Error,
    _abort: Any = _abort_process,
) -> None:
    """Close a newly returned pointer-to-pointer handle without allocating."""
    if not handle:
        return
    try:
        result = close(ct.byref(handle), ct.byref(error))
    except BaseException:
        _abort()
    if result != 0 or handle:
        _abort()


def _preload_optional_native_dependencies() -> None:
    global _preloaded_nvimagecodec, _preloaded_nvjpeg2k, _preloaded_nvtiff, _preloaded_cugeo_proj
    for package, relative_library, current in (
        ("nvimgcodec", pathlib.Path("libnvimgcodec.so.0"), _preloaded_nvimagecodec),
        ("nvjpeg2k", pathlib.Path("lib/libnvjpeg2k.so.0"), _preloaded_nvjpeg2k),
        ("nvtiff", pathlib.Path("lib/libnvtiff.so.0"), _preloaded_nvtiff),
    ):
        if current is not None:
            continue
        try:
            specification = importlib.util.find_spec(f"nvidia.{package}")
        except ModuleNotFoundError:
            continue
        if specification is None or not specification.submodule_search_locations:
            continue
        root = pathlib.Path(next(iter(specification.submodule_search_locations)))
        library = root / relative_library
        if library.exists():
            try:
                loaded = ct.CDLL(str(library), mode=ct.RTLD_GLOBAL)
            except OSError:
                continue
            if package == "nvimgcodec":
                _preloaded_nvimagecodec = loaded
            elif package == "nvjpeg2k":
                _preloaded_nvjpeg2k = loaded
            else:
                _preloaded_nvtiff = loaded


def _preload_nvcomp() -> None:
    """Load nvCOMP from the optional pip package so native code finds it by soname.

    The nvCOMP Deflate reader and nvTIFF's Deflate decoding and encoding
    resolve libnvcomp.so.6 at runtime; without the package the normal loader
    search applies.
    """
    global _preloaded_nvcomp
    if _preloaded_nvcomp is not None or os.environ.get("CUGEO_RASTER_NVCOMP_LIBRARY"):
        return
    try:
        specification = importlib.util.find_spec("nvidia.libnvcomp")
    except ModuleNotFoundError:
        return
    if specification is None or not specification.submodule_search_locations:
        return
    root = pathlib.Path(next(iter(specification.submodule_search_locations)))
    library = root / "lib64" / "libnvcomp.so.6"
    if library.exists():
        try:
            _preloaded_nvcomp = ct.CDLL(str(library), mode=ct.RTLD_GLOBAL)
        except OSError:
            # The native codec resolves its runtime when the operation needs it.
            pass


def _configure_nvimagecodec_extensions() -> None:
    """Point native sources at the extension directory from the installed extra."""
    if os.environ.get("CUGEO_RASTER_NVIMAGECODEC_EXTENSIONS"):
        return
    try:
        specification = importlib.util.find_spec("nvidia.nvimgcodec")
    except ModuleNotFoundError:
        return
    if specification is None or not specification.submodule_search_locations:
        return
    root = pathlib.Path(next(iter(specification.submodule_search_locations)))
    extensions = root / "extensions"
    if extensions.is_dir():
        os.environ["CUGEO_RASTER_NVIMAGECODEC_EXTENSIONS"] = str(extensions)


def _lib() -> ct.CDLL:
    global _loaded
    if _loaded is not None:
        return _loaded
    from cugeo.proj import native_library_path
    global _preloaded_cugeo_proj
    if _preloaded_cugeo_proj is None:
        try:
            _preloaded_cugeo_proj = ct.CDLL(str(native_library_path()), mode=ct.RTLD_LOCAL)
        except OSError as error:
            raise ImportError(f"cannot load selected cugeo-proj native payload: {error}") from error
    _preload_nvcomp()
    try:
        library = ct.CDLL(str(_library_path()))
    except OSError as first_error:
        _preload_optional_native_dependencies()
        try:
            library = ct.CDLL(str(_library_path()))
        except OSError:
            raise first_error
    library.cugeo_raster_abi_version.argtypes = []
    library.cugeo_raster_abi_version.restype = ct.c_uint32
    observed = library.cugeo_raster_abi_version()
    if observed != 8:
        raise ImportError(f"cugeo-raster ABI {observed} is incompatible with ABI 8")
    configure_signatures(library)
    _loaded = library
    return library

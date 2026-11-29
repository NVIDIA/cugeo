# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import base64
import csv
import ctypes as ct
import hashlib
import importlib.metadata
import json
import os
import pathlib
from collections.abc import Callable, Mapping
from urllib.parse import urlsplit
from urllib.request import url2pathname


CUDA_DISTRIBUTIONS = {
    12: "cupy-cuda12x",
    13: "cupy-cuda13x",
}


def _installed_cuda_majors(
    version: Callable[[str], str] = importlib.metadata.version,
) -> tuple[int, ...]:
    installed: list[int] = []
    for major, distribution in CUDA_DISTRIBUTIONS.items():
        try:
            version(distribution)
        except importlib.metadata.PackageNotFoundError:
            continue
        installed.append(major)
    return tuple(installed)


def _validate_record_payload(path: pathlib.Path, entry: importlib.metadata.PackagePath) -> None:
    if entry.hash is None or entry.hash.mode != "sha256":
        raise ValueError(f"missing SHA-256 for {path}")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").digest()
    actual = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
    if actual != entry.hash.value:
        raise ValueError(f"payload hash mismatch: {path}")


def _editable_payloads(
    source_root: pathlib.Path,
) -> tuple[pathlib.Path, dict[int, pathlib.Path]] | None:
    """Return owned payloads for an editable install of the resolved checkout.

    Local file URLs accept no authority or localhost; decoded paths resolve
    symlinks before comparison. Return None when no matching install exists.
    Raise ImportError on an invalid editable origin, missing payload or hash,
    or bytes that differ from the installed RECORD. Never fall back to checkout
    outputs for a matching install with an invalid payload.
    """
    for distribution in importlib.metadata.distributions(name="cugeo-proj"):
        try:
            origin = json.loads(distribution.read_text("direct_url.json") or "{}")
            if not origin.get("dir_info", {}).get("editable"):
                continue
            url = urlsplit(origin["url"])
            path = pathlib.Path(url2pathname(url.path))
            if (
                url.scheme != "file" or url.netloc.lower() not in ("", "localhost")
                or url.query or url.fragment or not path.is_absolute()
            ):
                raise ValueError("editable origin must be an absolute local file URL")
            if path.resolve() != source_root.resolve():
                continue
            entries = {
                entry.name: entry
                for entry in distribution.files or ()
                if entry.parent.name == "native"
                and entry.parent.parent.name.endswith(".dist-info")
                and entry.name in {
                    "libcugeo_proj.so",
                    *(f"libcugeo_proj_cuda{major}.so" for major in CUDA_DISTRIBUTIONS),
                }
            }
            host = entries["libcugeo_proj.so"]
            for entry in entries.values():
                path = pathlib.Path(distribution.locate_file(entry))
                _validate_record_payload(path, entry)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            raise ImportError(
                f"invalid cugeo-proj editable payload ({error}); reinstall cugeo-proj"
            ) from error
        return pathlib.Path(distribution.locate_file(host)), {
            major: pathlib.Path(distribution.locate_file(entries[name]))
            for major in CUDA_DISTRIBUTIONS
            if (name := f"libcugeo_proj_cuda{major}.so") in entries
        }
    return None


def _select_payload(
    host: pathlib.Path | None,
    cuda: Mapping[int, pathlib.Path],
    installed_majors: tuple[int, ...],
    origin: str,
) -> pathlib.Path | None:
    """Select from one payload set; None when it has no payload for this install."""

    if installed_majors:
        requested_major = installed_majors[0]
        if requested_major in cuda:
            return cuda[requested_major]
        if cuda:
            available = ", ".join(f"CUDA {major}" for major in sorted(cuda))
            raise ImportError(
                f"cugeo-proj[cu{requested_major}] is installed, but this {origin} has "
                f"only {available} native payloads"
            )
    return host


class _SymbolInfo(ct.Structure):
    _fields_ = [("file", ct.c_char_p), ("base", ct.c_void_p),
                ("symbol", ct.c_char_p), ("address", ct.c_void_p)]


def _geometry_image_provider(image: str) -> pathlib.Path | None:
    """The cugeo-proj library the cugeo-geometry image at ``image`` links, or
    None when the image links none.

    Loads the image with the dynamic loader, which also loads that library and
    the CUDA runtime the image resolves, and names the object defining
    ``cugeo_proj_abi_version`` in the image's lookup scope. The image stays
    loaded. Raise ImportError when the image does not load.
    """
    try:
        loaded = ct.CDLL(str(pathlib.Path(image).resolve(strict=True)))
    except OSError as error:
        raise ImportError(
            f"cannot load the cugeo-geometry image CUGEO_GEOMETRY_CUDF_LIBRARY names: {error}"
        ) from error
    try:
        symbol = loaded.cugeo_proj_abi_version
    except AttributeError:
        return None
    info = _SymbolInfo()
    if not ct.CDLL(None).dladdr(ct.cast(symbol, ct.c_void_p), ct.byref(info)):
        raise ImportError(f"cannot locate the cugeo-proj library {image} links")
    return pathlib.Path(os.fsdecode(info.file))


def _resolve_native_payloads(
    package_directory: pathlib.Path,
    source_root: pathlib.Path,
    *,
    environ: Mapping[str, str] = os.environ,
    version: Callable[[str], str] = importlib.metadata.version,
) -> tuple[pathlib.Path, pathlib.Path | None]:
    """Resolve one native backend without probing the CUDA driver.

    Order: ``CUGEO_PROJ_LIBRARY``; the cugeo-proj library linked by the
    cugeo-geometry image ``CUGEO_GEOMETRY_CUDF_LIBRARY`` names, which loads that image
    (an image without one falls through, and one that does not load raises
    ImportError); the installed editable distribution; the payloads packaged
    beside this module; ``target/debug`` then ``target/release`` of an
    uninstalled source checkout. A packaged or editable set with CUDA payloads
    but none for the installed CuPy major raises ImportError.
    """

    if value := environ.get("CUGEO_PROJ_LIBRARY"):
        return pathlib.Path(value).expanduser(), None
    if (image := environ.get("CUGEO_GEOMETRY_CUDF_LIBRARY")) and (
        provider := _geometry_image_provider(image)
    ):
        return provider, None

    installed_majors = _installed_cuda_majors(version)
    if len(installed_majors) > 1:
        distributions = ", ".join(
            CUDA_DISTRIBUTIONS[major] for major in installed_majors
        )
        raise ImportError(
            "multiple cugeo-proj CUDA dependency lanes are installed "
            f"({distributions}); retain exactly one of cugeo-proj[cu12] or "
            "cugeo-proj[cu13], or set CUGEO_PROJ_LIBRARY explicitly"
        )

    if editable := _editable_payloads(source_root):
        if selected := _select_payload(*editable, installed_majors, "editable install"):
            return selected, editable[0] if selected != editable[0] else None

    packaged_host = package_directory / "libcugeo_proj.so"
    if installed_majors:
        requested = package_directory / f"libcugeo_proj_cuda{installed_majors[0]}.so"
        if not requested.is_file():
            try:
                distribution = importlib.metadata.distribution("cugeo-proj")
            except importlib.metadata.PackageNotFoundError:
                pass
            else:
                if any(
                    entry
                    and pathlib.PurePosixPath(entry[0]).name == requested.name
                    and pathlib.Path(distribution.locate_file(entry[0])).resolve()
                    == requested.resolve()
                    for entry in csv.reader((distribution.read_text("RECORD") or "").splitlines())
                ):
                    raise ImportError(
                        f"the installed cugeo-proj wheel's selected payload {requested} "
                        "is missing; reinstall cugeo-proj"
                    )
    packaged_cuda = {
        major: package_directory / f"libcugeo_proj_cuda{major}.so"
        for major in CUDA_DISTRIBUTIONS
    }
    packaged_cuda = {
        major: path for major, path in packaged_cuda.items() if path.is_file()
    }
    if selected := _select_payload(
        packaged_host if packaged_host.is_file() else None,
        packaged_cuda,
        installed_majors,
        "wheel",
    ):
        return selected, packaged_host if selected != packaged_host else None

    # A source checkout keeps its active development library in the Cargo
    # target tree. It is already selected by that build, so package-extra
    # discovery must not reinterpret its filename.
    for profile in ("debug", "release"):
        candidate = source_root / "target" / profile / "libcugeo_proj.so"
        if candidate.is_file():
            return candidate, None

    if packaged_cuda:
        available = ", ".join(f"cu{major}" for major in sorted(packaged_cuda))
        raise ImportError(
            "this cugeo-proj wheel has CUDA payloads but no host payload and no "
            f"matching extra was detected (available: {available})"
        )
    raise ImportError(
        "libcugeo_proj.so is not installed; build it with `cargo build --locked`"
    )


def resolve_native_library(
    package_directory: pathlib.Path,
    source_root: pathlib.Path,
    *,
    environ: Mapping[str, str] = os.environ,
    version: Callable[[str], str] = importlib.metadata.version,
) -> pathlib.Path:
    """Resolve the preferred payload, loading a configured Geometry image first."""
    return _resolve_native_payloads(
        package_directory, source_root, environ=environ, version=version,
    )[0]


def _validate_installed_payload(path: pathlib.Path) -> None:
    try:
        for distribution in importlib.metadata.distributions(name="cugeo-proj"):
            for entry in distribution.files or ():
                if pathlib.Path(distribution.locate_file(entry)).resolve() == path.resolve():
                    _validate_record_payload(path, entry)
                    return
        raise ValueError(f"missing RECORD entry for {path}")
    except (OSError, ValueError, TypeError, AttributeError) as error:
        raise ImportError(f"invalid cugeo-proj payload ({error}); reinstall cugeo-proj") from error


def load_native_library(package_directory: pathlib.Path, source_root: pathlib.Path) -> ct.CDLL:
    """Load one payload; an unavailable automatic CUDA runtime selects the installed host.

    Fallback requires intact installed SHA-256 records for both payloads.
    Explicit overrides, Geometry providers and checkout builds never fall back.
    No device is probed.
    """
    selected, host = _resolve_native_payloads(package_directory, source_root)
    try:
        return ct.CDLL(str(selected.resolve()))
    except OSError:
        if host is None:
            raise
        _validate_installed_payload(selected)
        _validate_installed_payload(host)
        major = next(major for major in CUDA_DISTRIBUTIONS
                     if selected.name == f"libcugeo_proj_cuda{major}.so")
        for dependency in (f"libcudart.so.{major}", "libcuda.so.1"):
            try:
                ct.CDLL(dependency)
            except OSError:
                return ct.CDLL(str(host.resolve()))
        raise

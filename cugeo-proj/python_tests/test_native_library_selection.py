# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import base64
import hashlib
import importlib.metadata
import json
import pathlib

import pytest

from cugeo.proj._native import resolve_native_library


def _versions(*installed: str):
    present = set(installed)

    def version(distribution: str) -> str:
        if distribution not in present:
            raise importlib.metadata.PackageNotFoundError(distribution)
        return "test"

    return version


def test_explicit_library_overrides_package_detection(tmp_path: pathlib.Path) -> None:
    explicit = tmp_path / "chosen.so"
    assert resolve_native_library(
        tmp_path / "package",
        tmp_path / "source",
        environ={"CUGEO_PROJ_LIBRARY": str(explicit)},
        version=_versions("cupy-cuda12x", "cupy-cuda13x"),
    ) == explicit


def _host_package(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    package = tmp_path / "package"
    package.mkdir()
    host = package / "libcugeo_proj.so"
    host.touch()
    return package, host


def test_configured_geometry_image_selects_the_provider_it_links(tmp_path: pathlib.Path) -> None:
    from cugeo.proj import native_library_path

    provider = native_library_path().resolve()
    package, _ = _host_package(tmp_path)
    assert resolve_native_library(
        package, tmp_path, environ={"CUGEO_GEOMETRY_CUDF_LIBRARY": str(provider)}, version=_versions()
    ).resolve() == provider


def test_geometry_image_without_a_provider_leaves_package_selection(tmp_path: pathlib.Path) -> None:
    libc = next(path for line in pathlib.Path("/proc/self/maps").read_text().splitlines()
                if (path := pathlib.Path(line.split()[-1])).name.startswith("libc.so"))
    package, host = _host_package(tmp_path)
    assert resolve_native_library(
        package, tmp_path, environ={"CUGEO_GEOMETRY_CUDF_LIBRARY": str(libc)}, version=_versions()
    ) == host


def test_unloadable_geometry_image_fails_closed(tmp_path: pathlib.Path) -> None:
    package, _ = _host_package(tmp_path)
    image = tmp_path / "libcugeo_geometry_cudf.so"
    image.write_text("not a shared library")
    with pytest.raises(ImportError, match="CUGEO_GEOMETRY_CUDF_LIBRARY"):
        resolve_native_library(
            package, tmp_path, environ={"CUGEO_GEOMETRY_CUDF_LIBRARY": str(image)}, version=_versions()
        )


def test_explicit_library_precedes_the_geometry_image(tmp_path: pathlib.Path) -> None:
    explicit = tmp_path / "chosen.so"
    assert resolve_native_library(
        tmp_path,
        tmp_path,
        environ={"CUGEO_PROJ_LIBRARY": str(explicit), "CUGEO_GEOMETRY_CUDF_LIBRARY": str(tmp_path / "absent.so")},
        version=_versions(),
    ) == explicit


def test_base_install_selects_host_without_cuda_probe(tmp_path: pathlib.Path) -> None:
    package = tmp_path / "package"
    package.mkdir()
    host = package / "libcugeo_proj.so"
    host.touch()
    assert resolve_native_library(
        package, tmp_path, environ={}, version=_versions()
    ) == host


@pytest.mark.parametrize("major", (12, 13))
def test_extra_selects_matching_internal_backend(
    tmp_path: pathlib.Path, major: int
) -> None:
    package = tmp_path / "package"
    package.mkdir()
    (package / "libcugeo_proj.so").touch()
    selected = package / f"libcugeo_proj_cuda{major}.so"
    selected.touch()
    assert resolve_native_library(
        package,
        tmp_path,
        environ={},
        version=_versions(f"cupy-cuda{major}x"),
    ) == selected


def test_ambiguous_cuda_dependencies_fail_closed(tmp_path: pathlib.Path) -> None:
    with pytest.raises(ImportError, match="multiple cugeo-proj CUDA dependency lanes"):
        resolve_native_library(
            tmp_path,
            tmp_path,
            environ={},
            version=_versions("cupy-cuda12x", "cupy-cuda13x"),
        )


def test_mismatched_wheel_backend_fails_closed(tmp_path: pathlib.Path) -> None:
    package = tmp_path / "package"
    package.mkdir()
    (package / "libcugeo_proj.so").touch()
    (package / "libcugeo_proj_cuda12.so").touch()
    with pytest.raises(ImportError, match="only CUDA 12 native payloads"):
        resolve_native_library(
            package,
            tmp_path,
            environ={},
            version=_versions("cupy-cuda13x"),
        )


def test_host_only_wheel_remains_usable_with_unrelated_cupy(
    tmp_path: pathlib.Path,
) -> None:
    package = tmp_path / "package"
    package.mkdir()
    host = package / "libcugeo_proj.so"
    host.touch()
    assert resolve_native_library(
        package,
        tmp_path,
        environ={},
        version=_versions("cupy-cuda13x"),
    ) == host


def _installed_wheel(tmp_path, monkeypatch, *cuda_majors):
    package = tmp_path / "cugeo" / "proj"
    package.mkdir(parents=True)
    metadata = tmp_path / "cugeo_proj-0.1.0.dist-info"
    metadata.mkdir(exist_ok=True)
    (metadata / "METADATA").write_text("Name: cugeo-proj\nVersion: 0.1.0\n")
    names = ["libcugeo_proj.so", *(f"libcugeo_proj_cuda{major}.so" for major in cuda_majors)]
    (metadata / "RECORD").write_text("".join(f"cugeo/proj/{name},,\n" for name in names))
    monkeypatch.syspath_prepend(str(tmp_path))
    return package


@pytest.mark.parametrize("major", (12, 13))
def test_missing_declared_wheel_payload_fails_closed(tmp_path, monkeypatch, major):
    package = _installed_wheel(tmp_path, monkeypatch, major)
    (package / "libcugeo_proj.so").touch()
    selected = package / f"libcugeo_proj_cuda{major}.so"
    selected.touch()
    assert resolve_native_library(
        package, tmp_path, environ={}, version=_versions(f"cupy-cuda{major}x")
    ) == selected
    selected.unlink()
    with pytest.raises(ImportError):
        resolve_native_library(
            package, tmp_path, environ={}, version=_versions(f"cupy-cuda{major}x")
        )


def test_declared_host_only_wheel_allows_unrelated_cupy(tmp_path, monkeypatch):
    package = _installed_wheel(tmp_path, monkeypatch)
    host = package / "libcugeo_proj.so"
    host.touch()
    assert resolve_native_library(
        package, tmp_path, environ={}, version=_versions("cupy-cuda13x")
    ) == host


def test_installed_inventory_does_not_claim_a_checkout_payload(tmp_path, monkeypatch):
    _installed_wheel(tmp_path, monkeypatch, 13)
    package = tmp_path / "checkout" / "cugeo" / "proj"
    package.mkdir(parents=True)
    host = package / "libcugeo_proj.so"
    host.touch()
    assert resolve_native_library(
        package, tmp_path / "checkout", environ={}, version=_versions("cupy-cuda13x")
    ) == host


@pytest.mark.parametrize("profile", ("debug", "release"))
def test_uninstalled_checkout_uses_active_cargo_artifact(tmp_path: pathlib.Path, profile: str) -> None:
    package = tmp_path / "cugeo" / "proj"
    package.mkdir(parents=True)
    target = tmp_path / "target" / profile
    target.mkdir(parents=True)
    library = target / "libcugeo_proj.so"
    library.touch()
    assert resolve_native_library(
        package,
        tmp_path,
        environ={},
        version=_versions("cupy-cuda13x"),
    ) == library


def _setup_payload(root: pathlib.Path, variant: str) -> pathlib.Path:
    directory = root / "site" / "cugeo_proj-0.1.0.dist-info" / "native"
    directory.mkdir(parents=True, exist_ok=True)
    name = "libcugeo_proj.so" if variant == "host" else f"libcugeo_proj_{variant}.so"
    library = directory / name
    library.write_bytes(f"{variant} build".encode())
    return library


def _record(root, monkeypatch, payloads, *, url=None):
    site = root / "site"
    metadata = site / "cugeo_proj-0.1.0.dist-info"
    metadata.mkdir(exist_ok=True)
    (metadata / "METADATA").write_text("Name: cugeo-proj\nVersion: 0.1.0\n")
    (metadata / "direct_url.json").write_text(json.dumps({
        "url": url if url is not None else f"file://{root}", "dir_info": {"editable": True},
    }))
    record = metadata / "RECORD"
    record.write_text("".join(
        f"{path.relative_to(site).as_posix()},sha256="
        f"{base64.urlsafe_b64encode(hashlib.sha256(path.read_bytes()).digest()).rstrip(b'=').decode()},"
        f"{path.stat().st_size}\n"
        for path in payloads.values()
    ))
    monkeypatch.syspath_prepend(str(site))
    return record


@pytest.mark.parametrize("major", (12, 13))
def test_editable_install_uses_its_installed_cuda_payload(tmp_path, monkeypatch, major):
    host = _setup_payload(tmp_path, "host")
    cuda = _setup_payload(tmp_path, f"cuda{major}")
    _record(tmp_path, monkeypatch, {"host": host, f"cuda{major}": cuda})
    assert resolve_native_library(
        tmp_path / "cugeo/proj", tmp_path, environ={},
        version=_versions(f"cupy-cuda{major}x"),
    ) == cuda


def test_editable_install_without_cuda_extra_uses_its_host_payload(tmp_path, monkeypatch):
    host = _setup_payload(tmp_path, "host")
    cuda = _setup_payload(tmp_path, "cuda13")
    _record(tmp_path, monkeypatch, {"host": host, "cuda13": cuda})
    assert resolve_native_library(
        tmp_path / "cugeo/proj", tmp_path, environ={}, version=_versions()
    ) == host


def test_host_only_reinstall_ignores_a_cuda_payload_from_an_earlier_install(tmp_path, monkeypatch):
    _setup_payload(tmp_path, "cuda13")
    host = _setup_payload(tmp_path, "host")
    _record(tmp_path, monkeypatch, {"host": host})
    assert resolve_native_library(
        tmp_path / "cugeo/proj", tmp_path, environ={}, version=_versions("cupy-cuda13x")
    ) == host


def test_editable_install_without_the_extra_major_fails_closed(tmp_path, monkeypatch):
    host = _setup_payload(tmp_path, "host")
    cuda = _setup_payload(tmp_path, "cuda12")
    _setup_payload(tmp_path, "cuda13")
    _record(tmp_path, monkeypatch, {"host": host, "cuda12": cuda})
    with pytest.raises(ImportError, match="editable install has only CUDA 12"):
        resolve_native_library(
            tmp_path / "cugeo/proj", tmp_path, environ={}, version=_versions("cupy-cuda13x")
        )


@pytest.mark.parametrize("damage", ("rebuild", "remove", "record", "hash"))
def test_invalid_editable_payload_fails_closed(tmp_path, monkeypatch, damage):
    host = _setup_payload(tmp_path, "host")
    record = _record(tmp_path, monkeypatch, {"host": host})
    if damage == "rebuild":
        host.write_bytes(b"a later build")
    elif damage == "remove":
        host.unlink()
    elif damage == "hash":
        record.write_text(f"cugeo_proj-0.1.0.dist-info/native/{host.name},,\n")
    else:
        record.write_text("")
    target = tmp_path / "target" / "debug" / "libcugeo_proj.so"
    target.parent.mkdir(parents=True)
    target.touch()
    with pytest.raises(ImportError, match="invalid cugeo-proj editable payload"):
        resolve_native_library(tmp_path / "cugeo/proj", tmp_path, environ={}, version=_versions())
    assert resolve_native_library(
        tmp_path / "cugeo/proj", tmp_path,
        environ={"CUGEO_PROJ_LIBRARY": str(target)}, version=_versions(),
    ) == target


def test_build_outputs_without_an_editable_install_are_not_loaded(tmp_path):
    output = tmp_path / "target/python-wheel/host/release/libcugeo_proj.so"
    output.parent.mkdir(parents=True)
    output.touch()
    with pytest.raises(ImportError):
        resolve_native_library(
            tmp_path / "cugeo/proj", tmp_path, environ={}, version=_versions("cupy-cuda13x")
        )


def test_editable_payload_precedes_checkout_payloads(tmp_path, monkeypatch):
    host = _setup_payload(tmp_path, "host")
    _record(tmp_path, monkeypatch, {"host": host})
    metadata = tmp_path / "cugeo_proj.egg-info"
    metadata.mkdir()
    (metadata / "PKG-INFO").write_text("Name: cugeo-proj\nVersion: 0.1.0\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    package = tmp_path / "cugeo/proj"
    package.mkdir(parents=True)
    (package / "libcugeo_proj.so").touch()
    target = tmp_path / "target/debug/libcugeo_proj.so"
    target.parent.mkdir(parents=True)
    target.touch()
    assert resolve_native_library(package, tmp_path, environ={}, version=_versions()) == host


def test_editable_install_does_not_claim_another_checkout(tmp_path, monkeypatch):
    host = _setup_payload(tmp_path, "host")
    _record(tmp_path, monkeypatch, {"host": host})
    checkout = tmp_path / "other-checkout"
    target = checkout / "target/release/libcugeo_proj.so"
    target.parent.mkdir(parents=True)
    target.touch()
    assert resolve_native_library(
        checkout / "cugeo/proj", checkout, environ={}, version=_versions()
    ) == target


@pytest.mark.parametrize("url_form", ("unescaped", "escaped", "localhost", "single-slash", "symlink"))
def test_editable_origin_matches_local_path(tmp_path, monkeypatch, url_form):
    root = tmp_path / "a+b@c"
    host = _setup_payload(root, "host")
    encoded = root.as_uri().removeprefix("file://")
    urls = {
        "unescaped": f"file://{root}",
        "escaped": f"file://{encoded}",
        "localhost": f"file://localhost{encoded}",
        "single-slash": f"file:{encoded}",
    }
    alias = tmp_path / "checkout-link"
    alias.symlink_to(root, target_is_directory=True)
    urls["symlink"] = f"file://{alias}"
    _record(root, monkeypatch, {"host": host}, url=urls[url_form])
    target = root / "target/debug/libcugeo_proj.so"
    target.parent.mkdir(parents=True)
    target.touch()
    assert resolve_native_library(
        root / "cugeo/proj", root, environ={}, version=_versions()
    ) == host
    host.unlink()
    with pytest.raises(ImportError):
        resolve_native_library(root / "cugeo/proj", root, environ={}, version=_versions())


@pytest.mark.parametrize("url_form", ("remote", "relative", "query", "fragment"))
def test_editable_origin_requires_absolute_local_file_url(tmp_path, monkeypatch, url_form):
    host = _setup_payload(tmp_path, "host")
    urls = {
        "remote": f"file://server{tmp_path}",
        "relative": "file:relative/path",
        "query": f"file://{tmp_path}?query",
        "fragment": f"file://{tmp_path}#fragment",
    }
    _record(tmp_path, monkeypatch, {"host": host}, url=urls[url_form])
    target = tmp_path / "target/debug/libcugeo_proj.so"
    target.parent.mkdir(parents=True)
    target.touch()
    with pytest.raises(ImportError):
        resolve_native_library(tmp_path / "cugeo/proj", tmp_path, environ={}, version=_versions())

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""cugeo-proj ships cugeo.proj into the shared, implicit cugeo namespace.

Other cuGeo libraries install their own packages under ``cugeo``. A
``cugeo/__init__.py`` from any one of them turns the namespace into a regular
package and hides the packages of the others, so cugeo-proj must never ship
one. These tests build the sdist and the wheel and install the wheel alone
into a clean uv environment.

They need ``uv``, the locked test extra, the build dependencies and ``numpy``
from a package index or a warm uv cache, and a Cargo-built ``libcugeo_proj.so``
newer than every input of its build. The library is ``CUGEO_PROJ_LIBRARY``
when set, else the newest build under ``CARGO_TARGET_DIR`` when set, else
under ``target/``; a relative path is relative to the working directory, as
for Cargo. A missing tool or library, or a stale library, is a failure, not
a skip. CUDA test builds require Cargo to produce a separate host payload
for the installed-package checks.
"""

from __future__ import annotations

import ctypes as ct
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile

import pytest

from tools import artifact_inventory

ROOT = pathlib.Path(__file__).resolve().parents[1]

_PROBE = """
import importlib.metadata
import json

import cugeo
import cugeo.proj

crs = cugeo.proj.CRS.from_epsg(6318)
print(json.dumps({
    "cugeo_file": getattr(cugeo, "__file__", None),
    "cugeo_path": list(cugeo.__path__),
    "proj_file": cugeo.proj.__file__,
    "schema_version": cugeo.proj.capabilities()["schema_version"],
    "crs": [crs.is_geographic, crs.is_projected, crs.to_epsg()],
    "native_library": str(cugeo.proj.native_library_path()),
    "distributions": sorted(
        dist.metadata["Name"] for dist in importlib.metadata.distributions()
    ),
}))
"""


def _uv() -> str:
    uv = shutil.which("uv")
    if uv is None:
        pytest.fail("uv is required to build and install the cugeo-proj wheel")
    return uv


_CARGO_INPUTS = ("src", "build.rs", "Cargo.toml", "Cargo.lock")


def _build_inputs() -> list[pathlib.Path]:
    """Cargo's package inputs, build.rs's fixed rerun inputs and the CUDA contract's inputs."""
    names = [
        *_CARGO_INPUTS,
        *artifact_inventory.source_build_inputs(
            (ROOT / "config/cuda-build-contract.json").read_bytes()
        ),
    ]
    files: list[pathlib.Path] = []
    for name in names:
        path = ROOT / name
        if path.is_dir():
            files.extend(child for child in path.rglob("*") if child.is_file())
        else:
            files.append(path)
    return files


def _newest_build_input() -> pathlib.Path:
    return max(_build_inputs(), key=lambda path: path.stat().st_mtime_ns)


def _host_library() -> pathlib.Path:
    if supplied := os.environ.get("CUGEO_PROJ_LIBRARY"):
        library = pathlib.Path(supplied).resolve()
        if not library.is_file():
            pytest.fail(f"CUGEO_PROJ_LIBRARY names no file: {library}")
    else:
        target = pathlib.Path(
            os.environ.get("CARGO_TARGET_DIR", ROOT / "target")
        ).resolve()
        candidates = [
            target / profile / "libcugeo_proj.so"
            for profile in ("debug", "release")
            if (target / profile / "libcugeo_proj.so").is_file()
        ]
        if not candidates:
            pytest.fail(
                f"no libcugeo_proj.so under {target}; run `cargo build --locked` first"
            )
        library = max(candidates, key=lambda path: path.stat().st_mtime_ns)
    newest = _newest_build_input()
    if library.stat().st_mtime_ns < newest.stat().st_mtime_ns:
        pytest.fail(f"{library} is older than {newest.relative_to(ROOT)}; rebuild it")
    return library


def test_build_script_inputs_match_build_rs() -> None:
    build_rs = (ROOT / "build.rs").read_text()
    contract = re.search(r'const CUDA_BUILD_CONTRACT: &str = "([^"]+)";', build_rs)
    assert contract is not None
    declared = {
        name.replace("{CUDA_BUILD_CONTRACT}", contract.group(1))
        for name in re.findall(
            r'"cargo:rerun-if-changed=([^"{]*(?:\{CUDA_BUILD_CONTRACT\})?)"', build_rs
        )
    }
    assert declared == set(artifact_inventory.BUILD_SCRIPT_INPUTS)


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("CUGEO_PROJ_LIBRARY", "target/debug/libcugeo_proj.so"),
        ("CARGO_TARGET_DIR", "target"),
    ],
)
def test_host_library_resolves_a_relative_override(
    variable: str,
    value: str,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    copy = tmp_path / "target" / "debug" / "libcugeo_proj.so"
    copy.parent.mkdir(parents=True)
    shutil.copy2(_host_library(), copy)
    monkeypatch.delenv("CUGEO_PROJ_LIBRARY", raising=False)
    monkeypatch.delenv("CARGO_TARGET_DIR", raising=False)
    monkeypatch.setenv(variable, value)
    monkeypatch.chdir(tmp_path)
    assert _host_library() == copy


def _clean_environment() -> dict[str, str]:
    return {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("CUGEO_PROJ_", "PYTHON", "VIRTUAL_ENV", "UV_PROJECT"))
    }


@pytest.fixture(scope="module")
def distributions(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Build the sdist, then the wheel from it, so no build state of the checkout leaks in."""
    out = tmp_path_factory.mktemp("dist")
    env = _clean_environment()
    selected = _host_library()
    native = ct.CDLL(str(selected))
    native.cugeo_proj_built_with_cuda.restype = ct.c_uint32
    if native.cugeo_proj_built_with_cuda():
        env["CARGO_TARGET_DIR"] = str(out / "cargo")
    else:
        env["CUGEO_PROJ_PREBUILT_LIBRARY"] = str(selected)
    subprocess.run(
        [_uv(), "build", "--out-dir", str(out), str(ROOT)],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    sdists = sorted(out.glob("cugeo_proj-*.tar.gz"))
    wheels = sorted(out.glob("cugeo_proj-*.whl"))
    assert len(sdists) == 1, sdists
    assert len(wheels) == 1, wheels
    return sdists[0], wheels[0]


@pytest.fixture(scope="module")
def wheel(distributions: tuple[pathlib.Path, pathlib.Path]) -> pathlib.Path:
    return distributions[1]


def test_source_tree_has_no_cugeo_init() -> None:
    assert not (ROOT / "cugeo" / "__init__.py").exists()
    assert (ROOT / "cugeo" / "proj" / "__init__.py").is_file()


def test_sdist_ships_no_cugeo_init(
    distributions: tuple[pathlib.Path, pathlib.Path],
) -> None:
    sdist = distributions[0]
    prefix = sdist.name.removesuffix(".tar.gz")
    with tarfile.open(sdist) as archive:
        members = set(archive.getnames())
    assert f"{prefix}/cugeo/__init__.py" not in members
    assert f"{prefix}/cugeo/proj/__init__.py" in members


def test_sdist_ships_native_build_inputs(
    distributions: tuple[pathlib.Path, pathlib.Path],
) -> None:
    sdist = distributions[0]
    prefix = sdist.name.removesuffix(".tar.gz")
    kind, archive_members = artifact_inventory.read_archive(sdist)
    artifact_inventory.validate_distribution(kind, archive_members)
    inputs = _build_inputs()
    assert inputs
    with tarfile.open(sdist) as archive:
        members = set(archive.getnames())
        for path in inputs:
            member = f"{prefix}/{path.relative_to(ROOT).as_posix()}"
            assert member in members, member
            archived = archive.extractfile(member)
            assert archived is not None, member
            with archived:
                assert archived.read() == path.read_bytes(), member


def test_wheel_ships_cugeo_proj_without_cugeo_init(wheel: pathlib.Path) -> None:
    with zipfile.ZipFile(wheel) as archive:
        members = set(archive.namelist())
    assert "cugeo/__init__.py" not in members
    assert "cugeo/proj/__init__.py" in members
    top_level = {name.split("/", 1)[0] for name in members}
    assert {name for name in top_level if not name.endswith(".dist-info")} == {"cugeo"}


def test_cugeo_proj_imports_from_its_wheel_alone(
    wheel: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    uv = _uv()
    env = _clean_environment()
    venv = tmp_path / "venv"
    subprocess.run(
        [uv, "venv", "--python", sys.executable, str(venv)],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    python = venv / "bin" / "python"
    subprocess.run(
        [uv, "pip", "install", "--python", str(python), str(wheel)],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    probe = subprocess.run(
        [str(python), "-I", "-c", _PROBE],
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    result = json.loads(probe.stdout)

    site = pathlib.Path(
        subprocess.run(
            [
                str(python),
                "-I",
                "-c",
                "import sysconfig; print(sysconfig.get_paths()['purelib'])",
            ],
            env=env,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
    assert result["cugeo_file"] is None
    assert [pathlib.Path(path) for path in result["cugeo_path"]] == [site / "cugeo"]
    assert pathlib.Path(result["proj_file"]) == site / "cugeo" / "proj" / "__init__.py"
    assert result["schema_version"] == 4
    assert result["crs"] == [True, False, 6318]
    assert pathlib.Path(result["native_library"]) == site / "cugeo" / "proj" / "libcugeo_proj.so"
    assert not {"rasterio", "pyproj", "cupy"}.intersection(
        name.lower() for name in result["distributions"]
    )
    cugeo_distributions = [
        name for name in result["distributions"] if name.lower().startswith("cugeo")
    ]
    assert cugeo_distributions == ["cugeo-proj"]


@pytest.mark.parametrize("checkout_form", ("plain", "reserved", "symlink"))
def test_editable_installs_own_their_native_bytes(
    distributions: tuple[pathlib.Path, pathlib.Path], tmp_path: pathlib.Path,
    checkout_form: str,
) -> None:
    """Merge tier: install isolation, native loading and Python editability."""
    env = _clean_environment()
    source = tmp_path / ("a+b@c" if checkout_form == "reserved" else "source")
    with tarfile.open(distributions[0]) as archive:
        archive.extractall(source, filter="data")
    checkout, = source.iterdir()
    shutil.copy2(ROOT / "uv.lock", checkout / "uv.lock")
    install_checkout = checkout
    if checkout_form == "symlink":
        install_checkout = tmp_path / "checkout-link"
        install_checkout.symlink_to(checkout, target_is_directory=True)
    with zipfile.ZipFile(distributions[1]) as archive:
        host_bytes = archive.read("cugeo/proj/libcugeo_proj.so")
    payloads = []
    for name in ("a", "b"):
        payload = tmp_path / f"{name}.so"
        # ELF loaders ignore a trailing marker; both inputs remain real host
        # libraries while byte equality distinguishes the installed payloads.
        payload.write_bytes(host_bytes + f"\n{name}\n".encode())
        payloads.append(payload)

    expected_bytes = {payload: payload.read_bytes() for payload in payloads}
    interpreters = []
    for name in ("a", "b"):
        venv = tmp_path / name
        subprocess.run(
            [_uv(), "venv", "--python", sys.executable, str(venv)],
            env=env, check=True, capture_output=True, text=True,
        )
        python = venv / "bin/python"
        subprocess.run(
            [_uv(), "pip", "install", "--python", str(python), "numpy>=2", "setuptools>=77"],
            env=env, check=True, capture_output=True, text=True,
        )
        interpreters.append(python)

    def install(index: int, payload: pathlib.Path):
        install_env = {**env, "CUGEO_PROJ_PREBUILT_LIBRARY": str(payload)}
        if index == 0:
            install_env["UV_PROJECT_ENVIRONMENT"] = str(interpreters[index].parent.parent)
            command = [_uv(), "sync", "--locked", "--project", str(install_checkout),
                       "--reinstall-package", "cugeo-proj"]
        else:
            command = [_uv(), "pip", "install", "--python", str(interpreters[index]),
                       "--no-build-isolation", "--reinstall-package", "cugeo-proj",
                       "-e", str(install_checkout)]
        return subprocess.run(command, env=install_env, capture_output=True, text=True)

    def probe(index: int, expected: pathlib.Path, override: bool = False):
        probe_env = {**env, "CUGEO_PROJ_LIBRARY": str(expected)} if override else env
        result = subprocess.run(
            [str(interpreters[index]), "-I", "-c", _PROBE],
            cwd=tmp_path, env=probe_env, check=True, capture_output=True, text=True,
        )
        observed = json.loads(result.stdout)
        selected = pathlib.Path(observed["native_library"])
        assert selected.read_bytes() == expected_bytes[expected]
        if override:
            assert selected == expected
        else:
            assert selected.is_relative_to(interpreters[index].parent.parent)
        assert pathlib.Path(observed["proj_file"]) == checkout / "cugeo/proj/__init__.py"
        assert observed["crs"] == [True, False, 6318]
        return selected

    result = install(0, payloads[0])
    assert result.returncode == 0, result.stderr
    probe(0, payloads[0])
    for profile in ("debug", "release", "python-wheel/host/release"):
        output = checkout / "target" / profile / "libcugeo_proj.so"
        output.parent.mkdir(parents=True)
        shutil.copy2(payloads[1], output)
    result = install(1, payloads[1])
    assert result.returncode == 0, result.stderr
    probe(0, payloads[0])
    probe(1, payloads[1])
    result = subprocess.run(
        [str(interpreters[1]), "-c", _PROBE],
        cwd=checkout, env=env, check=True, capture_output=True, text=True,
    )
    assert pathlib.Path(json.loads(result.stdout)["native_library"]).is_relative_to(
        interpreters[1].parent.parent
    )

    result = install(0, payloads[1])
    assert result.returncode == 0, result.stderr
    payloads[0].unlink()
    probe(0, payloads[1])
    selected_b = probe(1, payloads[1])
    result = install(0, tmp_path / "missing.so")
    assert result.returncode != 0
    probe(1, payloads[1])
    payloads[1].unlink()
    shutil.rmtree(checkout / "target")
    probe(1, payloads[1])

    with (checkout / "cugeo/proj/__init__.py").open("a") as stream:
        stream.write('\n__version__ = "editable-test"\n')
    result = subprocess.run(
        [str(interpreters[1]), "-I", "-c", "import cugeo.proj; print(cugeo.proj.__version__)"],
        cwd=tmp_path, env=env, check=True, capture_output=True, text=True,
    )
    assert result.stdout.strip() == "editable-test"
    selected_b.write_bytes(selected_b.read_bytes() + b"changed")
    result = subprocess.run(
        [str(interpreters[1]), "-I", "-c", _PROBE],
        cwd=tmp_path, env=env, capture_output=True, text=True,
    )
    assert result.returncode != 0
    explicit = tmp_path / "override.so"
    expected_bytes[explicit] = expected_bytes[payloads[1]]
    explicit.write_bytes(expected_bytes[explicit])
    probe(1, explicit, override=True)


@pytest.fixture(scope="module")
def isolated_payload_python(tmp_path_factory):
    directory = tmp_path_factory.mktemp("payload-python")
    environment = _clean_environment()
    environment["UV_PROJECT_ENVIRONMENT"] = str(directory)
    result = subprocess.run(
        [_uv(), "sync", "--locked", "--project", str(ROOT), "--python", sys.executable,
         "--no-default-groups", "--extra", "test", "--no-install-project"],
        env=environment, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return directory / "bin/python"


@pytest.mark.parametrize("major", (12, 13))
@pytest.mark.parametrize("install", ("wheel", "editable"))
def test_installed_host_calls_with_unavailable_automatic_cuda(
    wheel, tmp_path, major, install, isolated_payload_python,
):
    """Merge tier: an installed payload set with an unloadable optional runtime."""
    import base64
    import hashlib

    from elf_payloads import shared_library

    site = tmp_path / "site"
    with zipfile.ZipFile(wheel) as archive:
        archive.extractall(site)
    runtime_dir = tmp_path / "runtime"
    runtime = shared_library(runtime_dir, f"libcudart.so.{major}")
    package = site / "cugeo/proj"
    cuda = shared_library(package, f"libcugeo_proj_cuda{major}.so", runtime)
    runtime_bytes = runtime.read_bytes()
    runtime.write_bytes(b"unavailable optional runtime")
    metadata = site / f"cupy_cuda{major}x-14.0.1.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text(f"Name: cupy-cuda{major}x\nVersion: 14.0.1\n")
    record, = site.glob("cugeo_proj-*.dist-info/RECORD")
    digest = base64.urlsafe_b64encode(hashlib.sha256(cuda.read_bytes()).digest()).rstrip(b"=").decode()
    with record.open("a") as stream:
        stream.write(f"cugeo/proj/{cuda.name},sha256={digest},{cuda.stat().st_size}\n")
    host = package / "libcugeo_proj.so"
    if install == "editable":
        native = record.parent / "native"
        native.mkdir()
        for payload in (host, cuda):
            shutil.move(payload, native / payload.name)
        host, cuda = native / host.name, native / cuda.name
        record.write_text(record.read_text().replace("cugeo/proj/libcugeo_proj", f"{record.parent.name}/native/libcugeo_proj"))
        (record.parent / "direct_url.json").write_text(json.dumps({
            "url": site.as_uri(), "dir_info": {"editable": True},
        }))
    environment = {**_clean_environment(), "LD_LIBRARY_PATH": str(runtime_dir)}
    preamble = f"import sys; sys.path.insert(0, {str(site)!r})\n"

    def run(code, **extra):
        return subprocess.run(
            [str(isolated_payload_python), "-I", "-c", preamble + code],
            cwd=tmp_path, env={**environment, **extra}, capture_output=True, text=True,
        )

    probe = '''
import pathlib
import numpy as np
from pyproj import Transformer as Reference
from cugeo.proj import CRS, Transformer, DeviceResource, CudaUnavailableError, built_with_cuda, native_library_path
assert CRS.from_epsg(4326).to_epsg() == 4326
selected = native_library_path()
assert selected.name == "libcugeo_proj.so"
assert not built_with_cuda()
x, y = np.array([3., 4.]), np.array([0., 45.])
with Transformer.from_crs(4326, 32631, always_xy=True) as transformer:
    actual = transformer.transform(x, y)
    expected = Reference.from_crs(4326, 32631, always_xy=True).transform(x, y)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)
try:
    DeviceResource(lambda *_: 0, lambda *_: None, context=1, stream=2)
except CudaUnavailableError:
    pass
else:
    raise AssertionError("explicit CUDA resource creation succeeded with the host payload")
assert native_library_path() == selected
'''
    result = run(probe)
    assert result.returncode == 0, result.stderr
    explicit = run("from cugeo.proj import CRS; CRS.from_epsg(4326)", CUGEO_PROJ_LIBRARY=str(cuda))
    assert explicit.returncode != 0

    runtime.write_bytes(runtime_bytes)
    incompatible = run("from cugeo.proj import CRS; CRS.from_epsg(4326)")
    assert incompatible.returncode != 0
    runtime.write_bytes(b"unavailable optional runtime")
    original_record = record.read_text()
    for damaged_record in ("", original_record.replace(f"sha256={digest}", "")):
        record.write_text(damaged_record)
        damaged = run("from cugeo.proj import CRS; CRS.from_epsg(4326)")
        assert damaged.returncode != 0
    record.write_text(original_record)
    host_bytes = host.read_bytes()
    host.write_bytes(host_bytes + b"damaged")
    damaged = run("from cugeo.proj import CRS; CRS.from_epsg(4326)")
    assert damaged.returncode != 0
    host.write_bytes(host_bytes)
    cuda.write_bytes(cuda.read_bytes() + b"damaged")
    damaged = run("from cugeo.proj import CRS; CRS.from_epsg(4326)")
    assert damaged.returncode != 0

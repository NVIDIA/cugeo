# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Committed source install and first SQL query using the native backend's Python."""

import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]

_SQL_PROBE = r"""
from collections import Counter
from importlib.metadata import distribution
import hashlib
import json
import os
from pathlib import Path
import sys

import cugeo.geometry as geo
from cugeo.geometry import _rust

data, library, mode = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
snapshot, native_python = Path(sys.argv[4]).resolve(), Path(sys.argv[5])
prefix = Path(sys.prefix).resolve()
installed = distribution('cugeo-geometry')
distribution_root = Path(installed.locate_file('')).resolve()
assert distribution_root.is_relative_to(prefix), distribution_root
assert json.loads(installed.read_text('direct_url.json'))['url'] == (snapshot / 'cugeo-geometry').as_uri()
for module in (geo, _rust):
    path = Path(module.__file__).resolve()
    assert path.is_relative_to(prefix) or path.is_relative_to(snapshot), path
assert Path(sys._base_executable).samefile(native_python), sys._base_executable
assert Path(sys.base_prefix).resolve() == native_python.parent.parent.resolve(), sys.base_prefix
assert not Path.cwd().resolve().is_relative_to(snapshot), Path.cwd()
tables = {name: geo.table_from_file(data / (name + '.parquet'))
          for name in ('trip', 'building')}
query = (data / 'q8.sql').read_text()
if mode == 'missing':
    os.environ.pop('CUGEO_GEOMETRY_CUDF_LIBRARY', None)
    os.environ.pop('CUGEO_GEOMETRY_CUDF_EXPECTED_BACKEND_DIGEST', None)
    try:
        geo.sql(query, tables=tables)
    except geo.QueryError as error:
        assert error.stage is None and error.layer is None
        assert error.native_status is None and error.refusal_class is None
        assert 'CUGEO_GEOMETRY_CUDF_LIBRARY' in str(error)
    else:
        raise AssertionError('SQL executed without a selected backend')
    print(json.dumps({'missing_backend': 'rejected'}))
    sys.exit(0)

os.environ['CUGEO_GEOMETRY_CUDF_LIBRARY'] = str(library)
identity = geo.build_identity()
assert Path(identity.library) == library.resolve(), identity.library
assert identity.cuda_sdk.provider == 'cuda-cpp'
assert identity.cuda_sdk.profile == 'postgis:3.6.4:geometry:xy'
assert len(bytes.fromhex(identity.complete_backend_digest)) == 32
assert int(identity.complete_backend_digest, 16) != 0
os.environ['CUGEO_GEOMETRY_CUDF_EXPECTED_BACKEND_DIGEST'] = identity.complete_backend_digest
result = geo.sql(query, tables=tables)
columns = ('b_buildingkey', 'b_name', 'nearby_pickup_count')
expected = [tuple(row[name] for name in columns)
            for row in json.loads((data / 'q8-expected.json').read_text())['rows']]
assert expected, 'empty oracle'
assert result.columns == columns, result.schema
assert result.types == ('bigint', 'text', 'bigint'), result.schema

def compare(rows):
    assert Counter(result.rows) == Counter(rows), 'SQL rows differ from stored oracle'

compare(expected)
keys = [(-row[2], row[0]) for row in result.rows]
assert keys == sorted(keys), 'SQL ORDER BY keys differ'
changed = expected.copy()
changed[0] = (*changed[0][:2], changed[0][2] + 1)
try:
    compare(changed)
except AssertionError:
    pass
else:
    raise AssertionError('changed oracle row was accepted')
assert geo.build_identity() == identity
print(json.dumps({'rows': len(result.rows), 'changed_oracle': 'rejected',
                  'identity': identity.to_dict(),
                  'distribution': str(distribution_root), 'package': geo.__file__,
                  'base_executable': sys._base_executable, 'source': str(snapshot),
                  'install': json.loads(installed.read_text('direct_url.json')),
                  'library_sha256': hashlib.sha256(library.read_bytes()).hexdigest(),
                  'extension': _rust.__file__,
                  'extension_sha256': hashlib.sha256(Path(_rust.__file__).read_bytes()).hexdigest()}))
"""

_ENVIRONMENT = (
    "PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "SSL_CERT_FILE", "SSL_CERT_DIR",
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
    "http_proxy", "https_proxy", "all_proxy", "no_proxy",
    "UV_CACHE_DIR", "UV_SYSTEM_CERTS", "UV_NATIVE_TLS", "UV_OFFLINE", "UV_LINK_MODE",
    "CARGO_HOME", "CARGO_TARGET_DIR", "CARGO_BUILD_JOBS", "CARGO_NET_OFFLINE", "RUSTUP_HOME",
    "LIBCLANG_PATH",
    "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER",
    "CUGEO_GPU_LOCK_DIR", "CUGEO_GPU_SLOTS", "CUGEO_GPU_HELD",
)


def qualify_source_install(library: Path, native_python: Path) -> list[dict]:
    """Check a committed checkout's default install, provenance and first SQL query."""
    library = library.resolve(strict=True)
    native_python = native_python.absolute()
    assert native_python.is_file(), native_python
    with tempfile.TemporaryDirectory(prefix="cugeo-source-install-") as temporary:
        directory = Path(temporary).resolve()
        snapshot = directory / "source"
        snapshot.mkdir()
        environment = {name: os.environ[name] for name in _ENVIRONMENT if name in os.environ}
        environment.update(
            UV_PROJECT_ENVIRONMENT=str(directory / "venv"), UV_PYTHON=str(native_python),
            UV_PYTHON_DOWNLOADS="never", MATURIN_NO_INSTALL_RUST="1",
            CUGEO_GEOMETRY_CUDF_LIBRARY=str(library), CUDA_CACHE_PATH=str(directory / "cuda-cache"),
        )

        def run(command):
            result = subprocess.run(command, cwd=directory, env=environment,
                                    capture_output=True, text=True)
            assert result.returncode == 0, result.stdout + result.stderr
            return result.stdout

        commit = run(["git", "-C", str(ROOT.parent), "rev-parse", "HEAD"]).strip()
        archive = directory / "source.tar"
        run(["git", "-C", str(ROOT.parent), "archive", "--format=tar", "--output", str(archive),
             commit, "cugeo-geometry", "cugeo-proj"])
        with tarfile.open(archive) as source:
            source.extractall(snapshot, filter="data")
        run(["uv", "sync", "--project", str(snapshot / "cugeo-geometry"), "--locked",
             "--python", str(native_python)])
        python = directory / "venv/bin/python"
        data = snapshot / "cugeo-geometry/crates/execution/tests/fixtures/spatialbench-q8-local-files"
        reports = []
        for mode in ("missing", "query"):
            report = json.loads(run([str(ROOT / "tools/gpu_run"), "--", str(python), "-I", "-c",
                                     _SQL_PROBE, str(data), str(library), mode, str(snapshot),
                                     str(native_python)]))
            if mode == "missing":
                assert report == {"missing_backend": "rejected"}, report
            else:
                assert report["rows"] > 0, report
                assert report["changed_oracle"] == "rejected", report
            report["source_commit"] = commit
            print(json.dumps(report, sort_keys=True), flush=True)
            reports.append(report)
        return reports

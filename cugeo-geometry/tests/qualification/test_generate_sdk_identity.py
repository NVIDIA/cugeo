# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SDK identity discovery rejects an incompatible scalar before records; ctypes matches the C compiler,
and identity outputs are replaced only when their bytes change."""

from __future__ import annotations

import ctypes
import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "generate_sdk_identity", ROOT / "backends/cudf/tools/generate_sdk_identity.py")
generator = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(generator)
sys.path.insert(0, str(ROOT / "tools"))
from abi_mirrors import contract_header  # noqa: E402


class InspectSdkTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.scratch = Path(self.directory.name)
        self.include, _ = self.enterContext(contract_header(ROOT))

    def compile(self, source: str, name: str, shared: bool = False) -> Path:
        path = self.scratch / f"{name}.c"
        path.write_text(source)
        output = self.scratch / name
        command = [os.environ.get("CC", "cc"), "-std=c11", "-Wall", "-Wextra", "-Werror",
                   f"-I{self.include}", f"-I{ROOT / 'backends/cuda/include'}"]
        if shared:
            command += ["-shared", "-fPIC"]
        subprocess.run([*command, str(path), "-o", str(output)], check=True,
                       capture_output=True, text=True)
        return output

    def test_ctypes_matches_each_compiler_field_size_offset_and_alignment(self) -> None:
        types = [("cugeo_geometry_cuda_diagnostic", generator.Diagnostic),
                 ("cugeo_geometry_cuda_build_info_t", generator.BuildInfo),
                 ("cugeo_geometry_cuda_capability", generator.Capability)]
        lines = ['#include <cugeo/geometry/cuda/api.h>', '#include <stddef.h>', '#include <stdio.h>',
                 'int main(void) {']
        expected = []
        for name, mirror in types:
            lines.append(f'printf("%zu %zu\\n", sizeof({name}), _Alignof({name}));')
            expected.append((ctypes.sizeof(mirror), ctypes.alignment(mirror)))
            for field, kind in mirror._fields_:
                lines.append(f'printf("%zu %zu\\n", offsetof({name}, {field}), '
                             f'sizeof((({name}*)0)->{field}));')
                expected.append((getattr(mirror, field).offset, ctypes.sizeof(kind)))
        lines.append('return 0; }')
        binary = self.compile('\n'.join(lines), "layout")
        result = subprocess.run([str(binary)], check=True, capture_output=True, text=True)
        actual = [tuple(map(int, line.split())) for line in result.stdout.splitlines()]
        self.assertEqual(actual, expected)

    def test_scalar_rejects_missing_null_and_wrong_before_discovery(self) -> None:
        for mode in ("missing", "null", "wrong", "matching"):
            with self.subTest(mode=mode):
                scalar = "" if mode == "missing" else (
                    'const char* cugeo_geometry_cuda_contract_digest(void) { return ' +
                    ('0' if mode == "null" else '"' + ('b' if mode == "wrong" else 'a') * 64 + '"') + '; }')
                discovery = 'abort();' if mode != "matching" else '''
  if (info->struct_size != sizeof(*info) || d->struct_size != sizeof(*d)) abort();
  info->provider=CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP; info->profile=CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
  info->qualification=CUGEO_GEOMETRY_CUDA_IMPLEMENTED_UNQUALIFIED;
  info->implementation="host-boundary"; info->build_contract_json="{}";
  return CUGEO_GEOMETRY_CUDA_SUCCESS;'''
                source = '''#include <cugeo/geometry/cuda/api.h>
#include <stdlib.h>
''' + scalar + '''
cugeo_geometry_cuda_status cugeo_geometry_cuda_build_info(cugeo_geometry_cuda_provider p, cugeo_geometry_cuda_build_info_t* info, cugeo_geometry_cuda_diagnostic* d) {
  (void)p; (void)info; (void)d;
''' + discovery + '''
}
cugeo_geometry_cuda_status cugeo_geometry_cuda_capabilities(cugeo_geometry_cuda_provider p, cugeo_geometry_cuda_capability* c, uint64_t capacity,
                              uint64_t* count, cugeo_geometry_cuda_diagnostic* d) {
  (void)p; (void)d; *count=1;
  if (capacity) {
    if (capacity!=1 || c->struct_size!=sizeof(*c)) abort();
    c->provider=CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP; c->profile=CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
    c->qualification=CUGEO_GEOMETRY_CUDA_IMPLEMENTED_UNQUALIFIED;
  }
  return CUGEO_GEOMETRY_CUDA_SUCCESS;
}
'''
                library = self.compile(source, mode + ".so", shared=True)
                if mode == "matching":
                    self.assertEqual(generator.inspect_sdk(library, "a" * 64),
                                     (b"host-boundary", b"{}", [(1, 1, 0, 0, 0, 0, 1)]))
                else:
                    with self.assertRaises(AttributeError if mode == "missing" else ValueError):
                        generator.inspect_sdk(library, "a" * 64)

    def test_invalid_expected_digest_fails_before_library_open(self) -> None:
        for value in ("", "a" * 63, "A" * 64, "a" * 65):
            with self.subTest(value=value), self.assertRaises(ValueError):
                generator.inspect_sdk(self.scratch / "absent.so", value)


class WriteIfChangedTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "include" / "out.h"

    def entries(self) -> list[str]:
        return sorted(entry.name for entry in self.path.parent.iterdir())

    def test_an_absent_output_is_created(self) -> None:
        generator.write_if_changed(self.path, "a\n")
        self.assertEqual(self.path.read_text(), "a\n")
        self.assertEqual(self.entries(), ["out.h"])

    def test_identical_bytes_keep_the_file_and_its_timestamp(self) -> None:
        generator.write_if_changed(self.path, "a\n")
        os.utime(self.path, ns=(1_000_000_000, 1_000_000_000))
        before = self.path.stat()
        generator.write_if_changed(self.path, "a\n")
        after = self.path.stat()
        self.assertEqual((after.st_mtime_ns, after.st_ino), (before.st_mtime_ns, before.st_ino))
        self.assertEqual(self.entries(), ["out.h"])

    def test_different_bytes_replace_the_file_with_a_new_timestamp(self) -> None:
        generator.write_if_changed(self.path, "a\n")
        os.utime(self.path, ns=(1_000_000_000, 1_000_000_000))
        generator.write_if_changed(self.path, "b\n")
        self.assertEqual(self.path.read_text(), "b\n")
        self.assertGreater(self.path.stat().st_mtime_ns, 1_000_000_000)
        self.assertEqual(self.entries(), ["out.h"])

    def test_a_failed_replace_leaves_the_output_and_no_temporary(self) -> None:
        generator.write_if_changed(self.path, "a\n")
        with mock.patch.object(generator.os, "replace", side_effect=OSError("denied")):
            with self.assertRaises(OSError):
                generator.write_if_changed(self.path, "b\n")
        self.assertEqual(self.path.read_text(), "a\n")
        self.assertEqual(self.entries(), ["out.h"])

    def test_the_output_has_the_mode_of_an_ordinary_write(self) -> None:
        mask = os.umask(0)
        os.umask(mask)
        generator.write_if_changed(self.path, "a\n")
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o666 & ~mask)


if __name__ == "__main__":
    unittest.main()

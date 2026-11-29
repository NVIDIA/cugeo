# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of the status-class tables tools/abi_mirrors.py renders (tools/status_classes.py): a status of
either C ABI without its row, a row the tables cannot hold, and a mapping that changes a status's refusal
class each stop the generation with exit 2, and a changed table reaches the renderings that read it.

Every case edits a copy of the header directories and the tables, never the checkout, and renders into a
scratch directory. libclang is required: without it the tool exits 2 and these tests fail rather than
skip.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import abi_mirrors  # noqa: E402
import status_classes  # noqa: E402

CUDA_HEADER = "backends/cuda/include/cugeo/geometry/cuda/api.h"
CUDF_HEADER = "backends/cudf/include/cugeo/geometry/cudf/api.h"
SDK_TABLE = status_classes.SDK_TABLE
CUDF_TABLE = status_classes.CUDF_TABLE
RECORD_TABLE = status_classes.RECORD_TABLE
LAST_SDK = "CUGEO_GEOMETRY_CUDA_GEOMETRY_EVALUATION_FAILED=16"
CUDF_STATUS_ANCHOR = "    CUGEO_GEOMETRY_CUDF_SUCCESS = 0,\n"
SDK_SUCCESS = '[sdk.CUGEO_GEOMETRY_CUDA_SUCCESS]\nspatial = "CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE"\n'
SDK_UNKNOWN = '[sdk_unknown]\nspatial = "CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE"\n'
CAPACITY = ('[sdk.CUGEO_GEOMETRY_CUDA_CAPACITY]\nspatial = "CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED"\n'
            'decode = "CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED"\n')
BACKEND = '[status.CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH]\nrefusal = "missing_capability"\n'
ALLOCATION = '[status.CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED]\nrefusal = "resource_limit"\nsqlstate = "53200"\n'
INTERNAL = '[status.CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE]\nsqlstate = "XX000"\n'
CRS_DECODE = 'decode = "CUGEO_GEOMETRY_CUDF_SRID_MISMATCH"\n'
SELECT_REFUSAL = ('[planner_refusal.select]\ncode = "NotExecutable"\nsubject = true\nfragment = true\n'
                  'refusal = "missing_capability"\n'
                  'doc = "Select\'s refusal (`NotExecutable`) of a plan no stage program executes"\n')

# (case, file, old text, new text, a fragment of the refusal): each edit must make the check exit 2.
REFUSED = (
    ("an SDK status without a class", CUDA_HEADER, LAST_SDK, LAST_SDK + ", CUGEO_GEOMETRY_CUDA_ADDED=17",
     f"{SDK_TABLE} [status]: no row for ['CUGEO_GEOMETRY_CUDA_ADDED'], enumerators of the status enum of cugeo/geometry/cuda/api.h"),
    ("a class row for no SDK status", SDK_TABLE, '[status.CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS]\nclass = "evaluation_error"\n',
     '[status.CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS]\nclass = "evaluation_error"\n[status.CUGEO_GEOMETRY_CUDA_ADDED]\nclass = "internal"\n',
     f"{SDK_TABLE} [status]: ['CUGEO_GEOMETRY_CUDA_ADDED'] name no enumerator of the status enum of cugeo/geometry/cuda/api.h"),
    ("a cugeo-geometry-cudf status without a row", CUDF_HEADER, CUDF_STATUS_ANCHOR,
     CUDF_STATUS_ANCHOR + "    CUGEO_GEOMETRY_CUDF_ADDED = 1024,\n",
     f"{CUDF_TABLE} [status]: no row for ['CUGEO_GEOMETRY_CUDF_ADDED'], enumerators of the status enum of cugeo/geometry/cudf/api.h"),
    ("a row for no cugeo-geometry-cudf status", CUDF_TABLE, INTERNAL, INTERNAL + "\n[status.CUGEO_GEOMETRY_CUDF_ADDED]\n",
     f"{CUDF_TABLE} [status]: ['CUGEO_GEOMETRY_CUDF_ADDED'] name no enumerator of the status enum of cugeo/geometry/cudf/api.h"),
    ("an SDK status of no class", SDK_TABLE, '[status.CUGEO_GEOMETRY_CUDA_CAPACITY]\nclass = "resource_limit"\n',
     '[status.CUGEO_GEOMETRY_CUDA_CAPACITY]\nclass = "resource_limits"\n', "class 'resource_limits' is not in [classes]"),
    ("an unknown context", CUDF_TABLE, SDK_SUCCESS, SDK_SUCCESS + 'added = "CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE"\n',
     f"{CUDF_TABLE} [sdk.CUGEO_GEOMETRY_CUDA_SUCCESS]: missing keys [], unknown keys ['added']"),
    ("a context without a mapping", CUDF_TABLE, SDK_UNKNOWN, '[sdk_unknown]\n',
     f"{CUDF_TABLE} [sdk_unknown]: missing keys ['spatial'], unknown keys []"),
    ("a mapping to no status", CUDF_TABLE, CAPACITY, CAPACITY.replace('decode = "CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED"',
                                                                      'decode = "CUGEO_GEOMETRY_CUDF_LIMIT_EXCEDED"'),
     "decode 'CUGEO_GEOMETRY_CUDF_LIMIT_EXCEDED' is no enumerator of the status enum of cugeo/geometry/cudf/api.h"),
    ("a malformed SQLSTATE", CUDF_TABLE, ALLOCATION, ALLOCATION.replace("53200", "5320"),
     "[status.CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED]: sqlstate '5320' is not a SQLSTATE"),
    ("a refusal of no class", CUDF_TABLE, BACKEND, BACKEND.replace("missing_capability", "missing"),
     f"refusal 'missing' is no class of {RECORD_TABLE}"),
    ("an exhausting status that is no resource limit", CUDF_TABLE, INTERNAL, INTERNAL + 'exhausts = "device"\n',
     "[status.CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE]: a status that exhausts resources is a resource_limit refusal"),
    ("exhausted memory that is neither device nor host", CUDF_TABLE, 'exhausts = "host"', 'exhausts = "pinned"',
     '[status.CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED]: exhausts is "device" or "host"'),
    ("a row error mark that is not true", CUDF_TABLE, INTERNAL, INTERNAL + "row_error = false\n",
     "[status.CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE]: row_error is true or absent"),
    ("a refusal marked a row error", CUDF_TABLE, BACKEND, BACKEND + "row_error = true\n",
     "[status.CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH]: a row error is no refusal"),
    ("a capability gap mapped to no refusal", CUDF_TABLE, BACKEND, "[status.CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH]\n",
     "CUGEO_GEOMETRY_CUDA_UNSUPPORTED in context spatial reports CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH, refusal class None, but its SDK "
     "class missing_capability is refusal class missing_capability"),
    ("a resource limit mapped to an internal failure", CUDF_TABLE, CAPACITY,
     CAPACITY.replace('decode = "CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED"', 'decode = "CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE"'),
     "CUGEO_GEOMETRY_CUDA_CAPACITY in context decode reports CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, refusal class None"),
    ("an internal status mapped to a refusal", CUDF_TABLE, SDK_UNKNOWN,
     SDK_UNKNOWN.replace("CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE", "CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE"),
     "an undefined SDK status in context spatial reports CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, refusal class missing_capability"),
    ("a SQL code refused as no class", RECORD_TABLE, '[sql_code.LimitExceeded]\nrefusal = "resource_limit"\n',
     '[sql_code.LimitExceeded]\nrefusal = "limit"\n', f"refusal 'limit' is no class of {RECORD_TABLE}"),
    ("a planner refusal of no class", RECORD_TABLE, SELECT_REFUSAL, SELECT_REFUSAL.replace(
        'refusal = "missing_capability"', 'refusal = "missing"'),
     f"{RECORD_TABLE} [planner_refusal.select]: refusal 'missing' is no class of {RECORD_TABLE}"),
    ("a planner refusal without a code", RECORD_TABLE, SELECT_REFUSAL,
     SELECT_REFUSAL.replace('code = "NotExecutable"\n', ''),
     f"{RECORD_TABLE} [planner_refusal.select]: missing keys ['code'], unknown keys []"),
    ("a planner refusal code that is no reason code", RECORD_TABLE, SELECT_REFUSAL,
     SELECT_REFUSAL.replace('code = "NotExecutable"', 'code = "not executable"'),
     f"{RECORD_TABLE} [planner_refusal.select]: code is a CamelCase reason code"),
    ("two planner refusals of one code", RECORD_TABLE, 'code = "CapabilityGap"', 'code = "NotExecutable"',
     f"{RECORD_TABLE} [planner_refusal.driver]: code NotExecutable is the code of [planner_refusal.select] too"),
    ("a planner refusal doc without its code", RECORD_TABLE, "(`UnsupportedOption`)", "(`UnsupportedFormat`)",
     f"{RECORD_TABLE} [planner_refusal.source_option]: doc does not name the code `UnsupportedOption`"),
    ("a planner refusal subject that is no boolean", RECORD_TABLE, 'code = "NotExecutable"\nsubject = true\n',
     'code = "NotExecutable"\nsubject = "braces"\n',
     f"{RECORD_TABLE} [planner_refusal.select]: subject is true or false"),
    ("a planner refusal name that is not lower_snake_case", RECORD_TABLE, "[planner_refusal.driver]",
     "[planner_refusal.Driver-Gap]",
     f"{RECORD_TABLE} [planner_refusal.Driver-Gap]: a planner refusal name is lower_snake_case"),
    ("a planner refusal without a doc", RECORD_TABLE,
     'doc = "a physical lowering (`LimitExceeded`) that exceeds a configured physical planning limit"\n', "",
     f"{RECORD_TABLE} [planner_refusal.lowering_limit]: missing keys ['doc'], unknown keys []"),
    ("a planner refusal fragment flag that is no boolean", RECORD_TABLE, "fragment = true\n", "fragment = 1\n",
     f"{RECORD_TABLE} [planner_refusal.select]: fragment is true or false"),
    ("a planner refusal with an unknown key", RECORD_TABLE, SELECT_REFUSAL, SELECT_REFUSAL + 'stage = "lowering"\n',
     f"{RECORD_TABLE} [planner_refusal.select]: missing keys [], unknown keys ['stage']"),
    ("a refusal class without a SQLSTATE", RECORD_TABLE, '[class.missing_capability]\nsqlstate = "0A000"\n',
     "[class.missing_capability]\n", "[class.missing_capability]: missing keys ['sqlstate']"),
    ("a status enum without its anchor", CUDF_HEADER, CUDF_STATUS_ANCHOR, "    CUGEO_GEOMETRY_CUDF_OK = 0,\n",
     "CUGEO_GEOMETRY_CUDF_SUCCESS, the anchor of a status enum, is not a constant of the parsed header"),
    ("an unreadable table", SDK_TABLE, "\n[unknown]\n", "\n[unknown\n", f"cannot read the status table {SDK_TABLE}"),
)


def run(*arguments: str) -> tuple[int, str]:
    """`abi_mirrors.main(arguments)`'s exit status and its stdout and stderr."""
    output = io.StringIO()
    with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
        status = abi_mirrors.main(list(arguments))
    return status, output.getvalue()


class StatusClassTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="status-classes-"))
        self.addCleanup(shutil.rmtree, self.root)
        self.out = Path(tempfile.mkdtemp(prefix="status-classes-out-"))
        self.addCleanup(shutil.rmtree, self.out)

    def populate(self) -> None:
        shutil.rmtree(self.root)
        self.root.mkdir()
        for directory in abi_mirrors.header_dirs():
            shutil.copytree(ROOT / directory, self.root / directory)
        for path in abi_mirrors.table_paths() + abi_mirrors.contract_inputs() + [
                v[0] for v in status_classes.ENUM_INPUTS]:
            (self.root / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / path, self.root / path)

    def edit(self, path: str, old: str, new: str) -> None:
        target = self.root / path
        text = target.read_text(encoding="utf-8")
        self.assertEqual(text.count(old), 1, f"{path}: {old!r} is not unique")
        target.write_text(text.replace(old, new), encoding="utf-8")

    def check(self) -> tuple[int, str]:
        return run(str(self.out), *status_classes.OUTPUTS, "--root", str(self.root))

    def rendered(self) -> dict[str, str]:
        status, output = self.check()
        self.assertEqual(status, 0, output)
        return {path: (self.out / path).read_text(encoding="utf-8") for path in status_classes.OUTPUTS}

    def test_geojson_admission_refusals_match_every_sdk_row_status(self) -> None:
        """The admission bitset and error code agree with the SDK row classifier."""
        with abi_mirrors.contract_header(ROOT) as (include, _):
            api = abi_mirrors.Parser(abi_mirrors.Clang(), ROOT, abi_mirrors.CUGEO_GEOMETRY_CUDA,
                                     (include,)).parse()
            rows = abi_mirrors.statuses(api, "CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED")
            self.assertTrue(rows, "the SDK row-status enumeration must be read")
            sdk = (ROOT / "backends/cuda/src/providers/text_decode.cpp").read_text()
            owner = sdk.split("struct GeoJsonFormat {", 1)[1]
            failure = re.findall(r"static cugeo_geometry_cuda_status failure\(unsigned status\) \{(.*?)\n    \}",
                                 owner, re.S)
            self.assertEqual(len(failure), 1, "the SDK classification owner must be unique")
            adapter = (ROOT / "backends/cudf/src/geojson_source.cpp").read_text()
            refusals = re.findall(r"constexpr auto refusals = (.*?);", adapter, re.S)
            self.assertEqual(len(refusals), 1, "the admission refusal set must be unique")
            mapped = re.findall(r"auto const failure = (flagged\.refusal_status .*?);", adapter, re.S)
            self.assertEqual(len(mapped), 1, "the admission refusal mapping must be unique")
            mapping = mapped[0].replace("flagged.refusal_status", "status")
            probe = self.root / "geojson-status.cpp"
            comparisons = "\n".join(
                f"if (!agrees({name})) return 1;" for name, _ in rows)
            constants = "\n".join(f"constexpr unsigned {name} = {value};" for name, value in rows)
            probe.write_text(
                '#include <cugeo/geometry/cuda/api.h>\n#include <cstdint>\n' + constants + '\n'
                'cugeo_geometry_cuda_status sdk_failure(unsigned status) {' + failure[0] + '}\n'
                'cugeo_geometry_cuda_status adapter_failure(unsigned status) { return ' + mapping + '; }\n'
                'bool agrees(unsigned status) { constexpr auto refusals = ' + refusals[0] + ';'
                'return status < CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED || (status < 64 && '
                '((sdk_failure(status) != CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR) == '
                '((refusals & (std::uint64_t{1} << status)) != 0)) && '
                '(sdk_failure(status) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR || '
                'adapter_failure(status) == sdk_failure(status))); }\n'
                'int main() {' + comparisons + '}\n')
            binary = self.root / "geojson-status"
            command = [os.environ.get("CXX", "c++"), "-std=c++17",
                       "-I" + str(ROOT / "backends/cuda/include"), "-I" + str(include),
                       str(probe), "-o", str(binary)]
            compiled = subprocess.run(command, capture_output=True, text=True, check=False, timeout=120)
            self.assertEqual(compiled.returncode, 0, compiled.stdout + compiled.stderr)
            checked = subprocess.run([str(binary)], capture_output=True, text=True, check=False, timeout=30)
            self.assertEqual(checked.returncode, 0, checked.stdout + checked.stderr)

    def test_the_tables_render_every_output(self) -> None:
        self.assertLessEqual(set(status_classes.OUTPUTS), set(abi_mirrors.output_names()))
        self.populate()
        self.assertTrue(all(self.rendered().values()))

    def test_each_table_the_check_cannot_hold_is_refused(self) -> None:
        for case, path, old, new, refusal in REFUSED:
            with self.subTest(case=case):
                self.populate()
                self.edit(path, old, new)
                status, output = self.check()
                self.assertEqual(status, 2, output)
                self.assertIn(refusal, output)

    def test_contextual_refusal_requires_a_declared_non_refusal_sdk_status(self) -> None:
        for old, new, reason in [
            ('CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR = "missing_capability"', 'CUGEO_GEOMETRY_CUDA_ADDED = "missing_capability"',
             "unknown keys ['CUGEO_GEOMETRY_CUDA_ADDED']"),
            ('CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR = "missing_capability"', 'CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR = "missing_capability", CUGEO_GEOMETRY_CUDA_CAPACITY = "missing_capability"',
             'only a non-refusal SDK status'),
            ('CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR = "missing_capability"', 'CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR = "resource_limit"',
             'CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR in context encoded_srid_decode reports CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE'),
        ]:
            with self.subTest(reason=reason):
                self.populate()
                self.edit(CUDF_TABLE, old, new)
                status, output = self.check()
                self.assertEqual(status, 2, output)
                self.assertIn(reason, output)

    def test_common_codes_require_exact_enum_coverage_and_known_components(self) -> None:
        for origin, code in (("binder", "TypeMismatch"), ("builder", "ForeignHandle"), ("decimal", "MalformedParts"), ("coercion", "TypeMismatch")):
            section = f"[common_code.{origin}.{code}]\n" + ('sql_code = "Binder"\n' if origin == "binder" else 'sql_code = "Unsupported"\n' if origin == "decimal" else 'sql_code = "TypeMismatch"\n' if origin == "coercion" else "")
            for replacement in ("", section.replace(code, "UnknownCode"), section + 'unknown = true\n'):
                with self.subTest(origin=origin, replacement=replacement):
                    self.populate()
                    self.edit(RECORD_TABLE, section, replacement)
                    status, output = self.check()
                    self.assertEqual(status, 2, output)
        for pairing in ("", 'sql_code = "Unknown"\n'):
            self.populate()
            self.edit(RECORD_TABLE, '[common_code.binder.TypeMismatch]\nsql_code = "Binder"\n',
                      '[common_code.binder.TypeMismatch]\n' + pairing)
            status, output = self.check()
            self.assertEqual(status, 2, output)
            self.assertIn("sql_code", output)
        for path, enum in status_classes.ENUM_INPUTS:
            self.populate()
            self.edit(path, f"pub enum {enum} {{", f"pub enum {enum} {{\n    AddedCode,")
            status, output = self.check()
            self.assertEqual(status, 2, output)
            self.assertIn("AddedCode", output)
            self.populate()
            self.edit(path, f"pub enum {enum} {{", f"pub enum {enum} {{\n    AddedCode {{ value: u32 }},")
            self.assertEqual(self.check()[0], 2)
            self.populate()
            (self.root / path).unlink()
            self.assertEqual(self.check()[0], 2)

    def test_a_missing_table_is_refused(self) -> None:
        for path in abi_mirrors.table_paths():
            with self.subTest(path=path):
                self.populate()
                (self.root / path).unlink()
                status, output = self.check()
                self.assertEqual(status, 2, output)
                self.assertIn(f"cannot read the status table {path}", output)

    def test_a_changed_mapping_reaches_only_the_renderings_that_read_it(self) -> None:
        self.populate()
        before = self.rendered()
        self.edit(CUDF_TABLE, CRS_DECODE, CRS_DECODE.replace("CUGEO_GEOMETRY_CUDF_SRID_MISMATCH", "CUGEO_GEOMETRY_CUDF_DATA_CONTRACT"))
        after = self.rendered()
        self.assertEqual({path for path in after if after[path] != before[path]},
                         {status_classes.CUDF_HEADER, status_classes.JSON_COPY})
        decode = re.search(r"map_decode_status\(cugeo_geometry_cuda_status status\) noexcept \{(.*?)\n\}",
                           after[status_classes.CUDF_HEADER], re.S)
        self.assertIsNotNone(decode)
        self.assertIn("case CUGEO_GEOMETRY_CUDA_CRS_MISMATCH: return CUGEO_GEOMETRY_CUDF_DATA_CONTRACT;", decode.group(1))
        copy = json.loads(after[status_classes.JSON_COPY])
        self.assertEqual(copy["cugeo_geometry_cuda_statuses"]["CUGEO_GEOMETRY_CUDA_CRS_MISMATCH"]["cugeo_geometry_cudf"]["decode"], "CUGEO_GEOMETRY_CUDF_DATA_CONTRACT")

    def test_an_added_status_with_its_rows_is_generated_into_every_consumer(self) -> None:
        self.populate()
        self.edit(CUDA_HEADER, LAST_SDK, LAST_SDK + ", CUGEO_GEOMETRY_CUDA_ADDED=17")
        self.edit(SDK_TABLE, "\n[unknown]\n", '\n[status.CUGEO_GEOMETRY_CUDA_ADDED]\nclass = "resource_limit"\n\n[unknown]\n')
        mapping = "".join(f'{context} = "CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED"\n' for context in
                          ("spatial", "decode", "undeclared_decode", "encoded_srid_decode", "geometry_export",
                           "geojson_frame"))
        self.edit(CUDF_TABLE, "\n[sdk_unknown]\n", f"\n[sdk.CUGEO_GEOMETRY_CUDA_ADDED]\n{mapping}\n[sdk_unknown]\n")
        rendered = self.rendered()
        self.assertIn("case CUGEO_GEOMETRY_CUDA_ADDED: return failure::resource_limit;", rendered[status_classes.INTEROP_HEADER])
        self.assertEqual(rendered[status_classes.CUDF_HEADER].count("case CUGEO_GEOMETRY_CUDA_ADDED: return CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;"),
                         6)
        copy = json.loads(rendered[status_classes.JSON_COPY])
        self.assertEqual(copy["cugeo_geometry_cuda_statuses"]["CUGEO_GEOMETRY_CUDA_ADDED"]["value"], 17)

if __name__ == "__main__":
    unittest.main()

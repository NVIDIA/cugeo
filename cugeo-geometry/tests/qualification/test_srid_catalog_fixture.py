# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline integrity controls for the full spatial_ref_sys authority capture."""

from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import srid_catalog_fixture as catalog  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pre_commit_selection as selection  # noqa: E402


class CatalogFixtureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "fixture"
        self.path.mkdir()
        self.native_table = Path(self.directory.name) / "srid_authority_rows.inc"
        self.data = {"schema": [
            {"name": "srid", "type": "integer", "nullable": False},
            {"name": "auth_name", "type": "character varying(256)", "nullable": True},
            {"name": "auth_srid", "type": "integer", "nullable": True}],
            "rows": [{"srid": 0, "auth_name": None, "auth_srid": None},
                     {"srid": 1, "auth_name": "other:authority", "auth_srid": -2}]}
        self.manifest = {"generator": catalog.GENERATOR, "source": "spatial_ref_sys",
                         "query": catalog.QUERY, "schema_query": catalog.SCHEMA_QUERY,
                         "ordering": "srid ASC",
                         "schema_sha256": catalog.digest(catalog.encoded(self.data["schema"])),
                         "row_count": len(self.data["rows"]),
                         "reference": json.loads((catalog.FIXTURE / "manifest.json").read_text())["reference"],
                         "capture_sha256": catalog.oracle_manifest.digest(catalog.capture_sql().encode())}
        self.write()
        catalog.write_native(catalog.encoded(self.data), self.native_table)

    def write(self) -> None:
        payload = catalog.encoded(self.data)
        self.manifest["sha256"] = {"catalog.json": catalog.digest(payload)}
        (self.path / "catalog.json").write_bytes(payload)
        (self.path / "manifest.json").write_bytes(catalog.oracle_manifest.encode(self.manifest))

    def refused(self) -> None:
        with self.assertRaises((ValueError, FileNotFoundError, json.JSONDecodeError)):
            catalog.offline_check(self.path)

    def test_checked_in_catalog_integrity(self) -> None:
        payload, _ = catalog.offline_check()
        catalog.check_native(payload)

    def test_native_missing_stale_and_wrong_stored_label_fail(self) -> None:
        self.data["rows"] += [
            {"srid": srid, "auth_name": "EPSG", "auth_srid": srid + 10000}
            for srid in range(2, 2052)]
        payload = catalog.encoded(self.data)
        catalog.write_native(payload, self.native_table)
        retained = catalog.render_native(payload)
        fragments = sorted(name for name in retained if name != catalog.NATIVE_TABLE.name)
        first = retained[fragments[0]].splitlines(keepends=True)
        wrong_row = next(name for name in fragments if b", -2, 1}" in retained[name])
        aggregate = retained[catalog.NATIVE_TABLE.name].splitlines(keepends=True)
        violations = [
            {catalog.NATIVE_TABLE.name: None},
            {catalog.NATIVE_TABLE.name: b"stale\n"},
            {fragments[0]: None},
            {fragments[0]: b"stale\n"},
            {wrong_row: retained[wrong_row].replace(b", -2, 1}", b", -2, -2}")},
            {fragments[0]: b"".join([*first[:2], first[3], first[2], *first[4:]])},
            {fragments[0]: retained[fragments[0]].replace(b"SHA-256: ", b"SHA-256: wrong")},
            {catalog.NATIVE_TABLE.name:
             b"".join([*aggregate[:3], aggregate[4], aggregate[3], *aggregate[5:]])},
            {f"{catalog.NATIVE_DATA}/extra.inc": b"unexpected\n"},
            {f"{catalog.NATIVE_DATA}/rows_00000_09999.inc": retained[fragments[0]]},
        ]
        for violation in violations:
            with self.subTest(files=list(violation)):
                for name, changed in violation.items():
                    path = self.native_table.parent / name
                    if changed is None:
                        path.unlink()
                    else:
                        self.assertNotEqual(changed, retained.get(name))
                        path.write_bytes(changed)
                with self.assertRaises(ValueError):
                    catalog.check_native(payload, self.native_table)
                catalog.write_native(payload, self.native_table)
                catalog.check_native(payload, self.native_table)
                self.assertEqual(
                    {path.relative_to(self.native_table.parent).as_posix(): path.read_bytes()
                     for path in self.native_table.parent.rglob("*.inc")}, retained)

    def test_native_lookup_uses_authority_and_stored_label_from_input_model(self) -> None:
        # A deterministic catalog model distinguishes authority codes from stored
        # labels, which happen to be equal throughout the pinned capture.
        self.data["rows"] = [
            {"srid": 7, "auth_name": "EPSG", "auth_srid": 4326},
            {"srid": 9, "auth_name": "EPSG", "auth_srid": 3857},
            {"srid": 11, "auth_name": "ESRI", "auth_srid": 4326},
            {"srid": 13, "auth_name": None, "auth_srid": 4326},
            {"srid": 15, "auth_name": "other", "auth_srid": None}]
        self.write()
        catalog.write_native(catalog.encoded(self.data), self.native_table)
        source = ROOT / "common/metadata"
        implementation = self.native_table.parent / "geoparquet.cpp"
        shutil.copyfile(source / "src/geoparquet.cpp", implementation)
        driver = self.native_table.parent / "model.cpp"
        driver.write_text(r'''
#include <cugeo/geometry/metadata/geoarrow.h>
#include <tuple>
using namespace cugeo::geometry::metadata;
int main() {
  for (auto const& [authority, code, expected] : {
       std::tuple{"EPSG", 4326, 7}, {"ESRI", 4326, 11}, {"epsg", 3857, 9}}) {
    auto const object = std::string{"{\"id\":{\"authority\":\""}+authority+
        "\",\"code\":"+std::to_string(code)+"}}";
    auto const arrow = parseGeoArrowMetadata("{\"crs\":"+object+"}");
    auto const parquet = parseGeoParquet("{\"columns\":{\"g\":{\"crs\":"+object+"}}}").at(0);
    if (postgisSrid(arrow)!=expected || postgisSrid(parquet)!=expected) return 1;
  }
  return postgisSrid(parseGeoArrowMetadata(
      R"({"crs":{"id":{"authority":"ESRI","code":3857}}})")).has_value();
}
''')
        binary = self.native_table.parent / "model"
        build = subprocess.run([os.environ.get("CXX", "c++"), "-std=c++20", "-Wall", "-Werror",
                                "-I", str(source / "include"), str(implementation), str(driver),
                                "-o", str(binary)], capture_output=True, text=True, check=False)
        self.assertEqual(build.returncode, 0, build.stdout + build.stderr)
        subprocess.run([str(binary)], check=True)

    def test_native_renderer_preserves_every_nullable_triple(self) -> None:
        self.data["rows"] = [
            {"srid": -5, "auth_name": 'a"\\\n\0é', "auth_srid": -2147483648},
            {"srid": 0, "auth_name": None, "auth_srid": 5},
            {"srid": 1, "auth_name": "unrecognized", "auth_srid": None},
            {"srid": 2, "auth_name": None, "auth_srid": None}]
        self.data["rows"] += [
            {"srid": srid, "auth_name": "EPSG", "auth_srid": 10000 - srid}
            for srid in range(3, 2053)]
        catalog.write_native(catalog.encoded(self.data), self.native_table)
        driver = self.native_table.parent / "triples.cpp"
        driver.write_text(r'''
#include <cstdint>
#include <iostream>
#include <optional>
#include <string_view>
struct SridAuthorityRow {
  std::optional<std::string_view> authority;
  std::optional<std::int32_t> code;
  std::int32_t srid;
};
#include "srid_authority_rows.inc"
int main() {
  constexpr char digits[] = "0123456789abcdef";
  for (auto const& row : srid_authority_rows) {
    std::cout << row.srid << ' ';
    if (!row.authority) std::cout << "null";
    else for (unsigned char byte : *row.authority)
      std::cout << digits[byte >> 4] << digits[byte & 15];
    std::cout << ' ';
    if (row.code) std::cout << *row.code;
    else std::cout << "null";
    std::cout << '\n';
  }
}
''')
        binary = self.native_table.parent / "triples"
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++20", str(driver), "-o", str(binary)],
                       check=True)
        result = subprocess.run([str(binary)], check=True, capture_output=True, text=True)
        actual = []
        for line in result.stdout.splitlines():
            srid, authority, code = line.split()
            actual.append({"srid": int(srid),
                           "auth_name": None if authority == "null" else bytes.fromhex(authority).decode(),
                           "auth_srid": None if code == "null" else int(code)})
        self.assertEqual(sorted(actual, key=lambda row: row["srid"]), self.data["rows"])

    def test_text_and_null_schema_survive_canonical_round_trip(self) -> None:
        payload, manifest = catalog.offline_check(self.path)
        self.assertEqual(json.loads(payload), self.data)
        self.assertEqual(json.loads(manifest)["schema_sha256"],
                         catalog.digest(catalog.encoded(self.data["schema"])))

    def test_missing_empty_and_untracked_payloads_fail(self) -> None:
        (self.path / "catalog.json").unlink()
        self.refused()
        self.write()
        (self.path / "manifest.json").unlink()
        self.refused()
        self.write()
        self.data["rows"] = []
        self.manifest["row_count"] = 0
        self.write()
        self.refused()
        self.data["rows"] = [{"srid": 0, "auth_name": None, "auth_srid": None}]
        self.manifest["row_count"] = 1
        self.write()
        (self.path / "extra.json").write_text("{}")
        self.refused()

    def test_duplicate_order_and_malformed_rows_fail_with_valid_hashes(self) -> None:
        changes = [
            [{"srid": 1, "auth_name": None, "auth_srid": None}] * 2,
            list(reversed(self.data["rows"])),
            [{"srid": True, "auth_name": None, "auth_srid": None}],
            [{"srid": 1, "auth_name": 10, "auth_srid": None}],
            [{"srid": 1, "auth_name": "EPSG", "auth_srid": "1"}],
            [{"srid": 7, "auth_name": "EPSG", "auth_srid": 4326},
             {"srid": 9, "auth_name": "EPSG", "auth_srid": 4326}],
            [{"srid": 7, "auth_name": "ESRI", "auth_srid": 4326},
             {"srid": 9, "auth_name": "ESRI", "auth_srid": 4326}],
            [{"srid": 7, "auth_name": "EPSG", "auth_srid": 4326},
             {"srid": 9, "auth_name": "epsg", "auth_srid": 4326}],
        ]
        changes += [[{"srid": 7, "auth_name": name, "auth_srid": 4326}]
                    for name in ("epsg", "ePsG", "esri", "eSrI")]
        for rows in changes:
            with self.subTest(rows=rows):
                self.data["rows"] = rows
                self.manifest["row_count"] = len(rows)
                self.write()
                self.refused()
                with self.assertRaises(ValueError):
                    catalog.render_native(catalog.encoded(self.data))

    def test_schema_query_source_pin_and_hash_drift_fail(self) -> None:
        for field, value in (("source", "other"), ("query", "SELECT 1"),
                             ("schema_query", "SELECT 1"),
                             ("ordering", "other"), ("row_count", 0),
                             ("schema_sha256", "stale"), ("generator", "other")):
            with self.subTest(field=field):
                original = self.manifest[field]
                self.manifest[field] = value
                self.write()
                self.refused()
                self.manifest[field] = original
        original = self.manifest["reference"]
        for key in ("build", "initdb", "server_version"):
            with self.subTest(identity=key):
                self.manifest["reference"] = {**original, key: "stale"}
                self.write()
                self.refused()
        self.manifest["reference"] = original
        self.write()
        (self.path / "catalog.json").write_bytes(b"{}\n")
        self.refused()
        self.write()
        self.data["schema"][1]["nullable"] = False
        self.manifest["schema_sha256"] = catalog.digest(catalog.encoded(self.data["schema"]))
        self.write()
        self.refused()
        self.data["schema"][1]["nullable"] = True
        self.manifest["schema_sha256"] = catalog.digest(catalog.encoded(self.data["schema"]))
        postgis = self.manifest["reference"].pop("postgis")
        self.write()
        self.refused()
        self.manifest["reference"]["postgis"] = postgis
        self.write()
        catalog.offline_check(self.path)

    def test_coherent_wrong_answer_needs_live_comparison(self) -> None:
        self.data["rows"][1]["auth_name"] = "valid but wrong"
        self.write()
        catalog.offline_check(self.path)

    def test_payload_hash_and_canonical_json_guards(self) -> None:
        self.data["rows"][1]["auth_name"] = "changed"
        (self.path / "catalog.json").write_bytes(catalog.encoded(self.data))
        with self.assertRaisesRegex(ValueError, "catalog.json differs from its recorded sha256"):
            catalog.offline_check(self.path)
        self.write()
        payload = (json.dumps(self.data, sort_keys=True, ensure_ascii=False,
                              separators=(",", ":")) + "\n").encode()
        self.manifest["sha256"] = {"catalog.json": catalog.digest(payload)}
        (self.path / "catalog.json").write_bytes(payload)
        (self.path / "manifest.json").write_bytes(catalog.oracle_manifest.encode(self.manifest))
        with self.assertRaisesRegex(ValueError, "canonical JSON"):
            catalog.offline_check(self.path)

    def test_exact_schema_and_int4_guards(self) -> None:
        for column, field, wrong in ((0, "type", "text"), (1, "type", "text"),
                                     (2, "type", "text"), (0, "nullable", True),
                                     (2, "nullable", False)):
            with self.subTest(column=column, field=field):
                changed = copy.deepcopy(self.data)
                changed["schema"][column][field] = wrong
                with self.assertRaisesRegex(ValueError, "source types or srid nullability differ"):
                    catalog.validate_catalog(changed)
        for field, row, wrong in (("srid", 1, 2**31), ("srid", 0, -2**31 - 1),
                                  ("auth_srid", 1, 2**31), ("auth_srid", 1, -2**31 - 1)):
            with self.subTest(field=field, value=wrong):
                changed = copy.deepcopy(self.data)
                changed["rows"][row][field] = wrong
                message = "srid is not int4" if field == "srid" else "auth_srid is neither int4"
                with self.assertRaisesRegex(ValueError, message):
                    catalog.validate_catalog(changed)

    def test_identity_uses_the_shared_pin(self) -> None:
        self.manifest["reference"]["build"] = catalog.oracle_manifest.builds()[1]
        self.write()
        catalog.offline_check(self.path)
        self.manifest["reference"]["build"] = catalog.oracle_manifest.RECORDED_BUILD[:-16] + "0" * 16
        self.write()
        with self.assertRaisesRegex(ValueError, "reference identity: build"):
            catalog.offline_check(self.path)
        self.manifest["reference"]["build"] = catalog.oracle_manifest.builds()[1]
        self.manifest["reference"]["postgis"] = "3.6.3 other"
        self.write()
        with self.assertRaisesRegex(ValueError, "reference identity: the capture differs from the pin"):
            catalog.offline_check(self.path)

    def test_check_works_without_user(self) -> None:
        environment = {key: value for key, value in os.environ.items() if key != "USER"}
        result = subprocess.run([sys.executable, str(ROOT / catalog.GENERATOR), "check",
                                 "--fixture", str(self.path),
                                 "--native-table", str(self.native_table)], env=environment,
                                capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)



class PreCommitSelection(unittest.TestCase):
    def test_srid_catalog_selects_its_fixture_inputs_pin_and_no_tooling(self) -> None:
        selection.assert_fixture_check(self, "srid-catalog", "tools/srid_catalog_fixture.py",
                                       "crates/plan/tests/fixtures/srid-authority-catalog/",
                                       shared_inputs=False)


if __name__ == "__main__":
    unittest.main()

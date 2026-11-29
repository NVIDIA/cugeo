# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier offline FileGDB corpus qualification; see contracts/filegdb.md at cugeo-geometry-cudf.

Expected values and row associations come from original inputs and independent captures.
Tampered expected rows are rehashed so semantic checks must reject them independently
of the file-integrity guard. Offline checks need no GDAL; the registered live oracle checks use the qualified locked x86 pyogrio closure.
Their explicit architecture skips leave the offline integrity and admission controls active. No GPU is required.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import filegdb_file_fixture as fixture  # noqa: E402


class _FixtureCopy(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "filegdb"
        shutil.copytree(fixture.FIXTURE, self.path)
        self.enterContext(mock.patch.object(fixture, "FIXTURE", self.path))

    def manifest(self) -> dict:
        return json.loads((self.path / "manifest.json").read_text())

    def write_manifest(self, manifest: dict) -> None:
        (self.path / "manifest.json").write_text(fixture.render(manifest))

    def rehash(self, name: str, data: bytes) -> None:
        (self.path / name).write_bytes(data)
        manifest = self.manifest()
        manifest["sha256"][name] = fixture.sha(data)
        self.write_manifest(manifest)

    def change_rows(self, name: str, change) -> None:
        path = f"{name}.rows.json"
        captured = json.loads((self.path / path).read_text())
        change(captured)
        self.rehash(path, fixture.render(captured).encode())

    def alternate_identity(self) -> dict:
        identity = self.manifest()["reference"]
        wheels = json.loads((self.path / "producer-wheels.json").read_text())
        name = "pyogrio-0.13.0-cp311-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.whl"
        identity["artifacts"] = wheels[name]["artifacts"]
        for package in ("pyarrow", "shapely"):
            identity[package] = fixture._locked_package(package)["version"]
        return identity

    def change_raw_m_extents(self) -> tuple[str, bytes]:
        case = next(case for case in fixture._capture_inputs()["captures"] if case["name"] == "measured-xym")
        metadata = case["evidence"]["raw_metadata"]
        name = case["path"] + "/" + case["evidence"]["metadata"]["table"]
        original = (self.path / name).read_bytes()
        data = bytearray(original)
        offset = metadata["m_extent_file_offset"]
        self.assertEqual(data[offset:offset + 16].hex(), metadata["m_extent_bytes_hex"])
        data[offset:offset + 16] = struct.pack("<2d", 1.0, 2.0)
        self.rehash(name, data)
        return name, original


class FileGDBFixtureTests(_FixtureCopy):
    def setUp(self) -> None:
        super().setUp()
        self.enterContext(mock.patch.object(fixture, "_oracle", side_effect=AssertionError("offline check consulted GDAL")))

    def test_rehashed_raw_descriptor_metadata_fails_offline(self) -> None:
        name, original = self.change_raw_m_extents()
        try:
            with self.assertRaisesRegex(ValueError, "retained independent raw/source bytes"):
                fixture.check_fixture()
        finally:
            self.rehash(name, original)
        fixture.check_fixture()

    def test_the_complete_corpus_checks_without_the_filegdb_oracle(self) -> None:
        fixture.check_fixture()

    def test_changed_generator_inputs_fail_without_recapture(self) -> None:
        model = fixture.corpus()
        model["ordinary"]["layers"][0]["rows"][0]["attributes"]["value"] += 1
        with mock.patch.object(fixture, "corpus", return_value=model):
            with self.assertRaises(fixture.InputModelMismatch):
                fixture.check_fixture()

    def test_changed_expected_unicode_value_fails_after_rehash(self) -> None:
        self.change_rows("utf16", lambda rows: rows[0]["rows"][0]["attributes"].update(text="wrong"))
        with self.assertRaisesRegex(ValueError, "expected row"):
            fixture.check_fixture()

    def test_changed_expected_objectid_fails_after_rehash(self) -> None:
        self.change_rows("utf16", lambda rows: rows[0]["rows"][0].update(fid=2))
        with self.assertRaisesRegex(ValueError, "expected row"):
            fixture.check_fixture()

    def test_changed_scalar_bits_fail_after_rehash(self) -> None:
        def remove_sign(layers):
            layer = next(layer for layer in layers if layer["name"] == "Attributes")
            row = next(row for row in layer["rows"] if row["attributes"]["text"] == "signed zero")
            row["attributes"]["double"] = 0.0
        self.change_rows("ordinary", remove_sign)
        with self.assertRaisesRegex(ValueError, "expected row"):
            fixture.check_fixture()

    def test_changed_temporal_value_fails_after_rehash(self) -> None:
        self.change_rows("dates", lambda rows: rows[0]["rows"][0]["attributes"].update(
            observed="1969-12-31T23:59:59.125"))
        with self.assertRaisesRegex(ValueError, "expected row"):
            fixture.check_fixture()

    def test_dropped_empty_line_member_fails_after_rehash(self) -> None:
        import shapely
        def drop_empty(layers):
            layer = next(layer for layer in layers if layer["name"] == "Lines")
            row = next(row for row in layer["rows"] if row["attributes"]["label"] == "empty members")
            row["wkb"] = shapely.to_wkb(shapely.from_wkt("MULTILINESTRING ((1 2,3 4))")).hex()
        self.change_rows("ordinary", drop_empty)
        with self.assertRaisesRegex(ValueError, "geometry topology/XY differs"):
            fixture.check_fixture()

    def test_changed_expected_hash_fails(self) -> None:
        manifest = self.manifest()
        manifest["sha256"]["utf16.rows.json"] = "0" * 64
        self.write_manifest(manifest)
        with self.assertRaisesRegex(ValueError, "hash differs"):
            fixture.check_fixture()

    def test_changed_multipart_dimensional_carry_fails_after_rehash(self) -> None:
        def reset_carry(layers):
            layers[0]["rows"][0]["coordinates"][3][2] = 32.0
        self.change_rows("measured-xyzm", reset_carry)
        with self.assertRaisesRegex(ValueError, "captured coordinate/topology/scalar"):
            fixture.check_fixture()

    def test_wrong_nested_hole_owner_fails_after_rehash(self) -> None:
        def reassign(layers):
            layer = next(layer for layer in layers if layer["name"] == "Nested")
            parts = layer["rows"][0]["topology"]["parts"]
            hole = parts[1]["rings"].pop()
            parts.append({"family": "Polygon", "rings": [hole]})
        self.change_rows("multipart-nested", reassign)
        with self.assertRaisesRegex(ValueError, "captured coordinate/topology/scalar"):
            fixture.check_fixture()

    def test_dimensional_empty_polygon_wrapper_cannot_be_dropped(self) -> None:
        self.change_rows("multipolygon-zm", lambda layers: layers[0]["rows"][1]["topology"].update(parts=[]))
        with self.assertRaisesRegex(ValueError, "captured coordinate/topology/scalar"):
            fixture.check_fixture()

    def test_decimal_reciprocal_ulp_is_not_the_captured_coordinate(self) -> None:
        import shapely
        def reciprocal(layers):
            wrong = shapely.to_wkb(shapely.Point(3 * (1 / 10), 7 * (1 / 10)), flavor="iso").hex()
            layers[0]["rows"][0].update(fixture._captured_geometry(wrong))
        self.change_rows("point-decimal", reciprocal)
        with self.assertRaisesRegex(ValueError, "captured coordinate/topology/scalar"):
            fixture.check_fixture()

    def test_optional_m_minus_two_is_not_an_absent_m_marker(self) -> None:
        inputs = fixture._capture_inputs()
        case = next(case for case in inputs["captures"] if case["name"] == "optional-m-minus-two")
        record = case["records"][0]
        self.assertTrue(record["payload_hex"].endswith("42"))
        name = case["path"] + "/" + record["table"]
        data = bytearray((self.path / name).read_bytes())
        data[record["offset"] + 4 + len(bytes.fromhex(record["payload_hex"])) - 1] = 0x43
        self.rehash(name, data)
        with self.assertRaisesRegex(ValueError, "captured record/ID span"):
            fixture.check_fixture()

    def test_xml_empty_and_null_remain_distinct(self) -> None:
        self.change_rows("xml-globalid", lambda layers: layers[0]["rows"][2]["attributes"].update(xml=None))
        with self.assertRaisesRegex(ValueError, "captured coordinate/topology/scalar"):
            fixture.check_fixture()

    def test_globalid_mixed_endian_value_is_exact(self) -> None:
        import uuid
        def wrong_endian(layers):
            row = layers[0]["rows"][0]
            value = uuid.UUID(row["attributes"]["gid"].strip("{}"))
            row["attributes"]["gid"] = "{" + str(uuid.UUID(bytes=value.bytes_le)).upper() + "}"
        self.change_rows("xml-globalid", wrong_endian)
        with self.assertRaisesRegex(ValueError, "captured coordinate/topology/scalar"):
            fixture.check_fixture()

    def test_globalid_field_tag_cannot_be_changed_to_guid(self) -> None:
        case = next(case for case in fixture._capture_inputs()["captures"] if case["name"] == "xml-globalid")
        field = next(field for field in case["field_tags"] if field["field"] == "gid")
        name = case["path"] + "/" + field["table"]
        data = bytearray((self.path / name).read_bytes())
        data[field["tag_file_offset"]] = 10
        self.rehash(name, data)
        with self.assertRaisesRegex(ValueError, "captured scalar field tag"):
            fixture.check_fixture()

    def test_retained_sql_projection_rejects_wrong_epoch(self) -> None:
        name = "temporal-sql.rows.json"
        rows = json.loads((self.path / name).read_text())
        rows[5]["epoch_milliseconds"] += 1000
        self.rehash(name, fixture.render(rows).encode())
        with self.assertRaisesRegex(ValueError, "retained SQL scalar projection"):
            fixture.check_fixture()

    def test_retained_sql_projection_rejects_wrong_precision(self) -> None:
        name = "temporal-sql.schema.json"
        schema = json.loads((self.path / name).read_text())
        schema[2]["datetime_precision"] = 6
        self.rehash(name, fixture.render(schema).encode())
        with self.assertRaisesRegex(ValueError, "retained SQL type/schema"):
            fixture.check_fixture()

    def test_independent_capture_inputs_cannot_be_rehashed_to_a_new_oracle(self) -> None:
        name = "capture-inputs.json"
        data = json.loads((self.path / name).read_text())
        data["captures"][0]["layers"][0]["rows"][0]["coordinates"][0][2] = 31
        self.rehash(name, fixture.render(data).encode())
        with self.assertRaisesRegex(ValueError, "independent capture input provenance"):
            fixture.check_fixture()

    def test_missing_database_membership_fails(self) -> None:
        manifest = self.manifest()
        manifest["databases"].pop()
        self.write_manifest(manifest)
        with self.assertRaises(SystemExit):
            fixture.check_fixture()

    def test_missing_raw_file_fails(self) -> None:
        (self.path / "ordinary/utf16.gdb/a00000009.gdbtable").unlink()
        with self.assertRaisesRegex(ValueError, "file set"):
            fixture.check_fixture()

    def test_extra_hashed_file_fails(self) -> None:
        self.rehash("stray.bin", b"unaccounted")
        with self.assertRaisesRegex(ValueError, "file set"):
            fixture.check_fixture()

    def test_changed_unicode_codec_evidence_fails(self) -> None:
        manifest = self.manifest()
        entry = next(entry for entry in manifest["databases"] if entry["name"] == "utf16")
        entry["mutations"]["utf16le"] = "4100"
        self.write_manifest(manifest)
        with self.assertRaisesRegex(ValueError, "Unicode input/codec model"):
            fixture.check_fixture()

    def test_changed_utf16_payload_fails_after_rehash(self) -> None:
        manifest = self.manifest()
        entry = next(entry for entry in manifest["databases"] if entry["name"] == "utf16")
        name = entry["path"] + "/a00000009.gdbtable"
        data = bytearray((self.path / name).read_bytes())
        data[entry["mutations"]["new_offset"] + 6] ^= 1
        self.rehash(name, data)
        with self.assertRaisesRegex(ValueError, "row/ObjectID/input association"):
            fixture.check_fixture()

    def test_failed_gdal_export_cannot_be_reported_as_passing(self) -> None:
        self.change_rows("utf16", lambda rows: rows[0]["gdal_export"].update(status="passed"))
        with self.assertRaisesRegex(ValueError, "Unicode export evidence"):
            fixture.check_fixture()

    def test_failed_gdal_export_objectid_is_checked(self) -> None:
        self.change_rows("utf16", lambda rows: rows[0]["gdal_export"].update(objectids=[2]))
        with self.assertRaisesRegex(ValueError, "Unicode export evidence"):
            fixture.check_fixture()

    def test_changed_negative_code_fails(self) -> None:
        manifest = self.manifest()
        manifest["negatives"][0]["status"] = "CUGEO_GEOMETRY_CUDF_IO_ERROR"
        self.write_manifest(manifest)
        with self.assertRaisesRegex(ValueError, "negative classification"):
            fixture.check_fixture()

    def test_changed_negative_bytes_fail_after_rehash(self) -> None:
        name = "unsupported/unsupported-table-v4.gdb/a00000009.gdbtable"
        data = bytearray((self.path / name).read_bytes())
        data[0] = 3
        self.rehash(name, data)
        with self.assertRaisesRegex(ValueError, "negative raw mutation"):
            fixture.check_fixture()

    def test_changed_ring_stream_fails_after_rehash(self) -> None:
        manifest = self.manifest()
        entry = next(entry for entry in manifest["databases"] if entry["name"] == "ring-order")
        name = entry["path"] + "/a00000009.gdbtable"
        data = bytearray((self.path / name).read_bytes())
        data[-1] ^= 1
        self.rehash(name, data)
        with self.assertRaisesRegex(ValueError, "row/ObjectID/input association"):
            fixture.check_fixture()

    def test_missing_oracle_artifact_identity_fails(self) -> None:
        manifest = self.manifest()
        manifest["reference"]["artifacts"] = {}
        self.write_manifest(manifest)
        with self.assertRaisesRegex(ValueError, "oracle artifact/version"):
            fixture.check_fixture()

    def test_missing_extension_or_geos_evidence_fails(self) -> None:
        original = self.manifest()
        extensions = [name for name in original["reference"]["artifacts"] if name.startswith("pyogrio/_")]
        for name in [*extensions, "geos"]:
            with self.subTest(missing=name):
                manifest = json.loads(json.dumps(original))
                if name == "geos":
                    del manifest["reference"][name]
                else:
                    del manifest["reference"]["artifacts"][name]
                self.write_manifest(manifest)
                with self.assertRaisesRegex(ValueError, "oracle artifact/version"):
                    fixture.check_fixture()

    def test_zero_part_shapes_have_zero_member_semantics(self) -> None:
        import shapely
        layers = json.loads((self.path / "ordinary.rows.json").read_text())
        for name in ("Lines", "Polygons"):
            with self.subTest(layer=name):
                layer = next(layer for layer in layers if layer["name"] == name)
                row = next(row for row in layer["rows"] if row["attributes"]["label"] == "empty")
                geometry = shapely.from_wkb(bytes.fromhex(row["wkb"]))
                self.assertTrue(geometry.is_empty)
                self.assertEqual(shapely.get_num_geometries(geometry), 0)

    def test_table_index_version_mismatch_is_corrupt(self) -> None:
        probe = next(case for case in self.manifest()["negatives"] if case["operation"] == "index-version-4")
        self.assertEqual((probe["category"], probe["status"], probe["class"]), ("corrupt", "CUGEO_GEOMETRY_CUDF_IO_ERROR", None))

    def test_every_producer_artifact_and_identity_field_is_required(self) -> None:
        original = self.manifest()
        for name in original["reference"]["artifacts"]:
            with self.subTest(artifact=name):
                manifest = json.loads(json.dumps(original))
                del manifest["reference"]["artifacts"][name]
                self.write_manifest(manifest)
                with self.assertRaisesRegex(ValueError, "oracle artifact/version"):
                    fixture.check_fixture()
        for name in original["reference"]:
            with self.subTest(identity=name):
                manifest = json.loads(json.dumps(original))
                del manifest["reference"][name]
                self.write_manifest(manifest)
                with self.assertRaisesRegex(ValueError, "oracle"):
                    fixture.check_fixture()

    def test_changed_or_unpinned_wheel_evidence_fails_after_rehash(self) -> None:
        path = "producer-wheels.json"
        original = (self.path / path).read_text()
        for fault in ("wheel-hash", "unpinned-wheel", "missing-artifact", "wrong-artifact"):
            with self.subTest(fault=fault):
                wheels = json.loads(original)
                name = next(iter(wheels))
                entry = wheels[name]
                artifact = next(iter(entry["artifacts"]))
                if fault == "wheel-hash":
                    entry["wheel"]["hash"] = "sha256:" + "0" * 64
                elif fault == "unpinned-wheel":
                    entry["wheel"]["url"] = "https://example.invalid/unlocked.whl"
                elif fault == "missing-artifact":
                    del entry["artifacts"][artifact]
                else:
                    entry["artifacts"][artifact] = "0" * 64
                self.rehash(path, fixture.render(wheels).encode())
                with self.assertRaisesRegex(ValueError, "oracle locked-wheel inventory"):
                    fixture.check_fixture()

    def test_changed_producer_hash_fails_even_when_well_formed(self) -> None:
        manifest = self.manifest()
        name = next(iter(manifest["reference"]["artifacts"]))
        manifest["reference"]["artifacts"][name] = "0" * 64
        self.write_manifest(manifest)
        with self.assertRaisesRegex(ValueError, "oracle artifact/version"):
            fixture.check_fixture()

    def test_rehashed_crs_axes_and_scalar_schema_changes_fail(self) -> None:
        original = (self.path / "ordinary.rows.json").read_text()
        cases = (("Points", "crs", "CRS differs"), ("Measures", "dimensions", "dimensions differ"),
                 ("Attributes", "ogr_types", "scalar types differ"),
                 ("Attributes", "ogr_subtypes", "scalar types differ"))
        for name, field, reason in cases:
            with self.subTest(layer=name, field=field):
                layers = json.loads(original)
                layer = next(layer for layer in layers if layer["name"] == name)
                if field == "dimensions":
                    layer["rows"][0]["dimensions"] = [False, False]
                elif field == "crs":
                    layer["schema"]["crs"] = "EPSG:3857"
                else:
                    layer["schema"][field][0] = "wrong"
                self.rehash("ordinary.rows.json", fixture.render(layers).encode())
                with self.assertRaisesRegex(ValueError, reason):
                    fixture.check_fixture()

    def test_deleted_objectid_cannot_be_resurrected_by_rehash(self) -> None:
        name = "ordinary/mutated.gdb/a00000009.gdbtablx"
        data = bytearray((self.path / name).read_bytes())
        data[21:26] = data[16:21]
        self.rehash(name, data)
        with self.assertRaisesRegex(ValueError, "deleted ObjectID"):
            fixture.check_fixture()

    def test_wrong_live_row_count_fails_after_rehash(self) -> None:
        name = "ordinary/mutated.gdb/a00000009.gdbtable"
        data = bytearray((self.path / name).read_bytes())
        struct.pack_into("<I", data, 4, 3)
        self.rehash(name, data)
        with self.assertRaisesRegex(ValueError, "live row count"):
            fixture.check_fixture()

    def test_date_relocation_objectid_swap_fails_after_rehash(self) -> None:
        name = "ordinary/dates.gdb/a00000009.gdbtablx"
        data = bytearray((self.path / name).read_bytes())
        data[16:21], data[21:26] = data[21:26], data[16:21]
        self.rehash(name, data)
        with self.assertRaisesRegex(ValueError, "temporal scalar/input/ID"):
            fixture.check_fixture()

    def test_changed_sparse_index_evidence_fails(self) -> None:
        manifest = self.manifest()
        entry = next(entry for entry in manifest["databases"] if entry["name"] == "ordinary")
        entry["mutations"]["sparse_index"]["present_blocks"] = [0, 1]
        self.write_manifest(manifest)
        with self.assertRaisesRegex(ValueError, "sparse index evidence"):
            fixture.check_fixture()

    def test_changed_sparse_block_map_fails_after_rehash(self) -> None:
        name = "ordinary/ordinary.gdb/a00000009.gdbtablx"
        data = bytearray((self.path / name).read_bytes())
        _, present, _, width = struct.unpack_from("<4I", data)
        data[16 + present * 1024 * width + 16] = 7
        self.rehash(name, data)
        with self.assertRaisesRegex(ValueError, "sparse block map"):
            fixture.check_fixture()

    def test_utf16_table_cannot_be_flagged_utf8_by_rehash(self) -> None:
        name = "ordinary/utf16.gdb/a00000009.gdbtable"
        data = bytearray((self.path / name).read_bytes())
        fields = struct.unpack_from("<Q", data, 32)[0]
        flags = struct.unpack_from("<I", data, fields + 8)[0]
        struct.pack_into("<I", data, fields + 8, flags | 256)
        self.rehash(name, data)
        with self.assertRaisesRegex(ValueError, "UTF-8 flag"):
            fixture.check_fixture()

    def test_relocated_original_span_cannot_change_by_rehash(self) -> None:
        entry = next(entry for entry in self.manifest()["databases"] if entry["name"] == "mutated")
        name = entry["path"] + "/a00000009.gdbtable"
        data = bytearray((self.path / name).read_bytes())
        data[entry["mutations"]["relocated"]["old_offset"] + 6] ^= 1
        self.rehash(name, data)
        with self.assertRaisesRegex(ValueError, "relocated original span"):
            fixture.check_fixture()

    def test_pinned_invalid_export_bytes_are_not_interchangeable(self) -> None:
        self.change_rows("utf16", lambda rows: rows[0]["gdal_export"].update(
            exported_text_hex=["c3aa20e6b0b420eda0bdedbbb0"]))
        with self.assertRaisesRegex(ValueError, "pinned invalid Unicode"):
            fixture.check_fixture()

    def test_changed_input_model_fails_after_rehash(self) -> None:
        model = json.loads((self.path / "input-model.json").read_text())
        model["utf16"]["layers"][0]["rows"][0]["attributes"]["text"] = "wrong"
        self.rehash("input-model.json", fixture.render(model).encode())
        with self.assertRaisesRegex(ValueError, "original input model"):
            fixture.check_fixture()

    def test_changed_comparison_contract_fails(self) -> None:
        manifest = self.manifest()
        manifest["comparison"]["coordinate_absolute_tolerance"] = 1
        self.write_manifest(manifest)
        with self.assertRaisesRegex(ValueError, "comparison contract"):
            fixture.check_fixture()

    def test_wrong_logical_layer_manifest_fails(self) -> None:
        manifest = self.manifest()
        entry = next(entry for entry in manifest["databases"] if entry["name"] == "ordinary")
        entry["layers"][0]["feature_dataset"] = None
        self.write_manifest(manifest)
        with self.assertRaisesRegex(ValueError, "logical layer/raw table"):
            fixture.check_fixture()

    def test_wrong_captured_catalog_table_id_fails(self) -> None:
        manifest = self.manifest()
        entry = next(entry for entry in manifest["databases"] if entry["name"] == "ordinary")
        table = next(row for row in entry["catalog"]["system"] if row["name"] == "Points")
        table["id"] = 10
        self.write_manifest(manifest)
        with self.assertRaisesRegex(ValueError, "catalog layer/table/path"):
            fixture.check_fixture()

    def test_unaccounted_failed_export_is_rejected(self) -> None:
        evidence = json.loads((self.path / "utf16.rows.json").read_text())[0]["gdal_export"]
        def add_export(rows):
            rows[0]["gdal_export"] = evidence
            rows[0]["oracle"]["kind"] = "original-input/python-unicode-codec"
        self.change_rows("utf8", add_export)
        with self.assertRaisesRegex(ValueError, "unaccounted failed oracle"):
            fixture.check_fixture()

    def test_whole_empty_semantics_cannot_acquire_decoder_wrapper(self) -> None:
        def invent_member(layers):
            layer = next(layer for layer in layers if layer["name"] == "Lines")
            row = next(row for row in layer["rows"] if row["attributes"]["label"] == "empty")
            row.update(row["gdal_geometry"])
        self.change_rows("ordinary", invent_member)
        with self.assertRaisesRegex(ValueError, "zero-member EMPTY"):
            fixture.check_fixture()


class FileGDBProducerTests(_FixtureCopy):
    def test_capture_and_live_package_versions_are_checked_independently(self) -> None:
        retained = self.manifest()["reference"]
        live = json.loads(json.dumps(retained))
        for name in ("pyarrow", "shapely"):
            live[name] = fixture._locked_package(name)["version"]
        fixture._check_reference(retained)
        fixture._check_reference(live, live=True)
        for is_live, original in ((False, retained), (True, live)):
            for name in ("pyarrow", "shapely"):
                with self.subTest(live=is_live, package=name):
                    wrong = json.loads(json.dumps(original))
                    wrong[name] = "0.0.0"
                    with self.assertRaisesRegex(ValueError, "oracle artifact/version"):
                        fixture._check_reference(wrong, live=is_live)
                    other = retained if is_live else live
                    if original[name] != other[name]:
                        wrong[name] = other[name]
                        with self.assertRaisesRegex(ValueError, "oracle artifact/version"):
                            fixture._check_reference(wrong, live=is_live)

    def test_wrong_unpinned_or_missing_runtime_artifacts_fail(self) -> None:
        original = self.alternate_identity()
        artifact = next(name for name in original["artifacts"] if name.startswith("pyogrio/_"))
        for fault in ("hash", "unpinned", "missing", "extra", "version", "missing-field"):
            with self.subTest(fault=fault):
                identity = json.loads(json.dumps(original))
                if fault == "hash":
                    identity["artifacts"][artifact] = "0" * 64
                elif fault == "unpinned":
                    identity["artifacts"]["pyogrio/_unlocked.abi3.so"] = identity["artifacts"].pop(artifact)
                elif fault == "missing":
                    del identity["artifacts"][artifact]
                elif fault == "extra":
                    identity["artifacts"]["pyogrio.libs/libunlocked.so"] = "0" * 64
                elif fault == "version":
                    identity["gdal"] = "0.0.0"
                else:
                    del identity["geos"]
                with mock.patch.object(fixture, "_identity", return_value=identity):
                    with self.assertRaisesRegex(ValueError, "oracle artifact/version"):
                        fixture.check_fixture(verify=True)

    def test_regeneration_rejects_wrong_runtime_inventory(self) -> None:
        captured = (self.path / "manifest.json").read_bytes()
        identity = self.alternate_identity()
        identity["artifacts"][next(iter(identity["artifacts"]))] = "0" * 64
        wheels = json.loads((self.path / "producer-wheels.json").read_text())
        with mock.patch.object(fixture, "_identity", return_value=identity):
            with mock.patch.object(fixture, "_capture_wheels", return_value=wheels):
                with self.assertRaisesRegex(ValueError, "oracle artifact/version"):
                    fixture.generate_fixture()
        self.assertEqual((self.path / "manifest.json").read_bytes(), captured)

    def test_download_must_match_locked_wheel_hash(self) -> None:
        with mock.patch.object(fixture.urllib.request, "urlopen", return_value=io.BytesIO(b"wrong wheel")):
            with self.assertRaisesRegex(ValueError, "oracle wheel hash differs"):
                fixture._capture_wheels()

    def test_arm_inventory_is_retained_but_live_modes_refuse_without_writes(self) -> None:
        identity = self.alternate_identity()
        wheels = fixture._wheel_inventories()
        identity["artifacts"] = wheels["pyogrio-0.13.0-cp311-abi3-manylinux_2_28_aarch64.whl"]["artifacts"]
        retained = self.manifest()["reference"]
        retained["artifacts"] = identity["artifacts"]
        fixture._check_reference(retained)
        before = fixture._directory_bytes(self.path)
        wheels = json.loads((self.path / "producer-wheels.json").read_text())
        with mock.patch.object(fixture, "_identity", return_value=identity), \
                mock.patch.object(fixture, "_capture_wheels", return_value=wheels):
            for mode in ("generate", "verify"):
                with self.subTest(mode=mode), mock.patch.object(sys, "argv", [fixture.GENERATOR, mode]), \
                        mock.patch("sys.stderr", new_callable=io.StringIO) as error:
                    with self.assertRaises(SystemExit) as raised:
                        fixture.main()
                    self.assertEqual(raised.exception.code, 1)
                    self.assertIn("incompatible compiled reference", error.getvalue())
                self.assertEqual(fixture._directory_bytes(self.path), before)
        fixture.check_fixture()


@unittest.skipUnless(fixture.live_reference_host(),
                     "live FileGDB oracle not run: incompatible compiled reference; qualified x86 producer required")
class FileGDBOracleTests(_FixtureCopy):
    def test_alternate_locked_wheel_inventory_is_accepted(self) -> None:
        identity = self.alternate_identity()
        fixture._check_reference(identity, live=True)
        captured = (self.path / "manifest.json").read_bytes()
        with mock.patch.object(fixture, "_identity", return_value=identity):
            fixture.check_fixture(verify=True)
        self.assertEqual((self.path / "manifest.json").read_bytes(), captured)

    def test_alternate_inventory_still_rejects_wrong_objectids(self) -> None:
        identity = self.alternate_identity()
        with mock.patch.object(fixture, "_identity", return_value=identity):
            self.test_rehashed_wrong_raw_objectids_fail()

    def test_alternate_inventory_still_rejects_wrong_catalog(self) -> None:
        identity = self.alternate_identity()
        with mock.patch.object(fixture, "_identity", return_value=identity):
            self.test_rehashed_wrong_feature_dataset_catalog_path_fails()

    def test_regeneration_accepts_an_alternate_locked_inventory(self) -> None:
        identity = self.alternate_identity()
        captured_reference = self.manifest()["reference"]
        captured_files = self.manifest()["sha256"]
        wheels = json.loads((self.path / "producer-wheels.json").read_text())
        with mock.patch.object(fixture, "_identity", return_value=identity):
            with mock.patch.object(fixture, "_capture_wheels", return_value=wheels):
                fixture.generate_fixture()
        self.assertEqual(self.manifest()["reference"], captured_reference)
        self.assertEqual(self.manifest()["sha256"], captured_files)
        fixture.check_fixture(verify=True)

    def test_redecode_mismatch_identifies_field_and_exact_values(self) -> None:
        import math
        read = fixture._read_captured_layer
        case = next(case for case in fixture._capture_inputs()["captures"] if case["name"] == "geo")
        coordinate = case["layers"][0]["rows"][0]["coordinates"][0][0]
        changed = math.nextafter(coordinate, math.inf)
        for fault, path, evidence in (
                ("coordinate", "layers[0].rows[0].coordinates[0][0]", (coordinate.hex(), changed.hex())),
                ("schema", "layers[0].schema.arrow", ("diagnostic-witness",)),
                ("topology", "layers[0].rows[0].topology.parts", ("expected length=1", "actual length=2"))):
            def different(source, expected):
                actual = read(source, expected)
                if source.name == "geo.gdb":
                    if fault == "coordinate":
                        actual["rows"][0]["coordinates"][0][0] = changed
                    elif fault == "schema":
                        actual["schema"]["arrow"] += " diagnostic-witness"
                    else:
                        actual["rows"][0]["topology"]["parts"] *= 2
                return actual
            with self.subTest(fault=fault), mock.patch.object(fixture, "_read_captured_layer", side_effect=different):
                with self.assertRaises(ValueError) as raised:
                    fixture.check_fixture(verify=True)
                self.assertIn(path, str(raised.exception))
                for value in evidence:
                    self.assertIn(value, str(raised.exception))
        fixture.check_fixture(verify=True)

    def test_rehashed_raw_descriptor_metadata_fails_in_both_modes(self) -> None:
        name, original = self.change_raw_m_extents()
        try:
            for verify in (False, True):
                with self.subTest(verify=verify), self.assertRaisesRegex(ValueError, "retained independent raw/source bytes"):
                    fixture.check_fixture(verify=verify)
        finally:
            self.rehash(name, original)
        for verify in (False, True):
            with self.subTest(restored=True, verify=verify):
                fixture.check_fixture(verify=verify)

    def test_complete_corpus_verifies_with_locked_oracle(self) -> None:
        fixture.check_fixture(verify=True)

    def test_rehashed_wrong_raw_objectids_fail(self) -> None:
        name = "ordinary/ordinary.gdb/a00000009.gdbtablx"
        data = bytearray((self.path / name).read_bytes())
        data[16:21], data[21:26] = data[21:26], data[16:21]
        self.rehash(name, data)
        with self.assertRaisesRegex(ValueError, "independent re-decode"):
            fixture.check_fixture(verify=True)

    def test_rehashed_moved_empty_line_member_fails(self) -> None:
        name = "ordinary/ordinary.gdb/a0000000b.gdbtable"
        data = bytearray((self.path / name).read_bytes())
        offset, payload = fixture._dense_record(data, (self.path / "ordinary/ordinary.gdb/a0000000b.gdbtablx").read_bytes(), 4)
        needle = b"\x00\x02" + fixture._varint(1001000) + fixture._varint(1002000)
        location = payload.index(needle)
        data[offset + 4 + location:offset + 6 + location] = b"\x02\x00"
        self.rehash(name, data)
        with self.assertRaisesRegex(ValueError, "independent re-decode"):
            fixture.check_fixture(verify=True)

    def test_rehashed_wrong_system_catalog_table_id_fails(self) -> None:
        name = "ordinary/ordinary.gdb/a00000001.gdbtablx"
        data = bytearray((self.path / name).read_bytes())
        first, second = 16 + 8 * 5, 16 + 9 * 5
        data[first:first + 5], data[second:second + 5] = data[second:second + 5], data[first:first + 5]
        self.rehash(name, data)
        with self.assertRaisesRegex(ValueError, "catalog layer/table/path"):
            fixture.check_fixture(verify=True)

    def test_rehashed_wrong_feature_dataset_catalog_path_fails(self) -> None:
        name = "ordinary/ordinary.gdb/a00000004.gdbtable"
        data = (self.path / name).read_bytes()
        old, new = b"\\Survey\\Points", b"\\Survey\\Xoints"
        self.assertIn(old, data)
        self.rehash(name, data.replace(old, new))
        with self.assertRaisesRegex(ValueError, "catalog"):
            fixture.check_fixture(verify=True)


class FileGDBSourceTests(unittest.TestCase):
    """The offline check depends on the sources that decide the fixture's answers and on no other tooling."""

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for name in ("tools/filegdb_file_fixture.py", "tools/manifest_cases.py", "tools/oracle_manifest.py",
                     "tests/fixtures/reference-environment.json", "uv.lock"):
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, self.root / name)
        shutil.copytree(fixture.FIXTURE, self.root / "tests/fixtures/filegdb")

    def check(self) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "tools/filegdb_file_fixture.py", "check"], cwd=self.root,
                              capture_output=True, text=True, check=False)

    def edit(self, name: str, old: str, new: str) -> None:
        path = self.root / name
        text = path.read_text()
        self.assertEqual(text.count(old), 1, f"{name}: {old!r}")
        path.write_text(text.replace(old, new))

    def test_shared_tooling_edits_leave_the_check_passing(self) -> None:
        self.edit("tools/oracle_manifest.py", "\nROOT = ", "\nUNRELATED = 1\nROOT = ")
        with (self.root / "uv.lock").open("a") as lock:
            lock.write("# unrelated\n")
        result = self.check()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("offline", result.stdout)

    def test_an_answer_deciding_generator_edit_fails_the_check(self) -> None:
        self.edit("tools/filegdb_file_fixture.py", "\"((30 0,30 5,35 5,35 0,30 0)))\")", "\"((30 0,30 6,35 6,35 0,30 0)))\")")
        result = self.check()
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("original input model differs", result.stderr)

    def test_recorded_tooling_sources_are_refused(self) -> None:
        path = self.root / "tests/fixtures/filegdb/manifest.json"
        manifest = json.loads(path.read_text())
        manifest["sources"] = {"tools/oracle_manifest.py": fixture.sha((ROOT / "tools/oracle_manifest.py").read_bytes())}
        path.write_text(fixture.render(manifest))
        result = self.check()
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("manifest fields differ: ['sources']", result.stderr)


if __name__ == "__main__":
    unittest.main()

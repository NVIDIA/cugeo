# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier offline pinned inventory audit and mutations at its comparison boundary."""
from __future__ import annotations

import builtins
import copy
import json
from pathlib import Path
import socket
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import geopandas_contract as contract
import oracle_manifest


class GeoPandasContractTests(unittest.TestCase):
    def setUp(self):
        self.observed = contract.read(contract.FIXTURE / "observations.json")
        self.semantics = contract.read(contract.FIXTURE / "contract.json")
        self.installed = contract.installed_identity()

    def compare(self):
        return contract.compare(self.observed, self.semantics, self.installed)

    def rejected(self, part, member=None, field=None):
        with self.assertRaises(contract.ContractError) as raised:
            self.compare()
        self.assertEqual(raised.exception.part, part)
        if member is not None:
            self.assertIn(member, raised.exception.member)
        if field is not None:
            self.assertEqual(raised.exception.field, field)

    def row(self, receiver, member):
        return next(r for r in self.semantics["members"] if r["receiver"] == receiver and r["member"] == member)

    def test_stored_inventory_and_installed_sources_match(self):
        self.assertEqual(contract.audit(), len(self.observed["members"]))
        checked, problems = oracle_manifest.verify(ROOT, paths=["tests/fixtures/geopandas-contract/manifest.json"])
        self.assertEqual(problems, [])
        self.assertEqual(checked, 1)

    def test_removed_member_is_rejected_and_restored_inventory_passes(self):
        for receiver, member in (("GeoSeries", "__geo_interface__"),
                                 ("GeoDataFrame", "__arrow_c_stream__"),
                                 ("geopandas.io._geoarrow.ArrowTable", "__arrow_c_stream__"),
                                 ("geopandas.io._geoarrow.GeoArrowArray", "__arrow_c_array__")):
            with self.subTest(receiver=receiver, member=member):
                row = self.row(receiver, member)
                self.semantics["members"].remove(row)
                self.rejected("membership", receiver + "." + member)
                self.semantics["members"].append(row)
                self.assertEqual(self.compare(), len(self.observed["members"]))

    def test_added_member_is_rejected(self):
        row = copy.deepcopy(self.semantics["members"][0])
        row["member"] = "unexpected_inventory_member"
        self.semantics["members"].append(row)
        self.rejected("membership", row["receiver"] + "." + row["member"])

    def test_duplicate_members_in_either_input_are_rejected(self):
        for key in ("observed", "semantics"):
            with self.subTest(input=key):
                rows = self.observed["members"] if key == "observed" else self.semantics["members"]
                rows.append(copy.deepcopy(rows[0]))
                self.rejected("duplicate")
                rows.pop()
                self.assertEqual(self.compare(), len(self.observed["members"]))

    def test_unclassified_and_unknown_rules_are_rejected(self):
        row = self.row("GeoSeries", "buffer")
        original = row["rule"]
        for value in (None, "", "unrecognized-rule", []):
            with self.subTest(rule=value):
                row["rule"] = value
                self.rejected("unclassified", "GeoSeries.buffer")
        row["rule"] = original
        self.assertEqual(self.compare(), len(self.observed["members"]))

    def test_missing_and_wrong_component_identity_are_rejected(self):
        for target in (self.observed["components"], self.semantics["components"], self.installed):
            for name in contract.COMPONENTS:
                with self.subTest(component=name):
                    original = target.pop(name)
                    self.rejected("identity")
                    target[name] = "0.0.0"
                    self.rejected("identity")
                    target[name] = original
        self.assertEqual(self.compare(), len(self.observed["members"]))

    def test_owners_callables_descriptors_and_signatures_are_compared(self):
        controls = (("GeoSeries", "buffer", "signature", "(self, distance, resolution=8)"),
                    ("GeoDataFrame", "plot", "descriptor", "function"),
                    ("GeoDataFrame", "__arrow_c_stream__", "owner", "geopandas.io._geoarrow.ArrowTable"),
                    ("GeoSeries", "__geo_interface__", "getter", None),
                    ("GeoDataFrame", "geometry", "setter", None),
                    ("geopandas", "read_file", "callable", "geopandas.GeoDataFrame.from_file"),
                    ("GeometryArray", "__contains__", "owner", "geopandas.geoseries.GeoSeries"))
        for receiver, member, field, value in controls:
            with self.subTest(receiver=receiver, member=member, field=field):
                row = self.row(receiver, member)
                original = row[field]
                self.assertNotEqual(original, value)
                row[field] = value
                self.rejected("identity", receiver + "." + member, field)
                row[field] = original
                self.assertEqual(self.compare(), len(self.observed["members"]))

    def test_empty_and_malformed_member_inputs_are_rejected(self):
        for target in (self.observed, self.semantics):
            original = target["members"]
            for value in (None, [], {}, [None], [{}]):
                with self.subTest(value=value):
                    target["members"] = value
                    with self.assertRaises(contract.ContractError):
                        self.compare()
            target["members"] = original
        self.observed["members"] = []
        self.semantics["members"] = []
        self.rejected("members")

    def test_missing_empty_corrupt_and_unreadable_files_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "input.json"
            for source in (path, Path(temporary)):
                with self.subTest(source=str(source)):
                    with self.assertRaises(contract.ContractError):
                        contract.audit(observations=source)
                    with self.assertRaises(contract.ContractError):
                        contract.audit(contract=source)
            for value in ("", "{", "[]", "{}", '{"components":{},"components":{}}', '\udcff'):
                with self.subTest(value=repr(value)):
                    path.write_bytes(value.encode("utf-8", errors="surrogateescape"))
                    with self.assertRaises(contract.ContractError):
                        contract.audit(observations=path)
                    with self.assertRaises(contract.ContractError):
                        contract.audit(contract=path)

    def test_missing_or_malformed_semantic_rules_are_rejected(self):
        original = copy.deepcopy(self.semantics)
        for field, value in (("rules", {}), ("rules", []), ("schema", 0), ("approved_differences", [])):
            with self.subTest(field=field):
                self.semantics = copy.deepcopy(original)
                self.semantics[field] = value
                with self.assertRaises(contract.ContractError):
                    self.compare()
        self.semantics = copy.deepcopy(original)
        self.semantics["rules"]["binary"].pop("operands")
        self.rejected("classification")
        self.semantics = copy.deepcopy(original)
        self.row("GeoSeries", "buffer")["differences"] = ["unapproved-difference"]
        self.rejected("unclassified")
        self.semantics = original
        self.assertEqual(self.compare(), len(self.observed["members"]))

    def test_absent_or_changed_source_identity_is_rejected(self):
        source = next(iter(self.observed["source_identity"]["geopandas"]["sources"]))
        controls = (
            ("absent", lambda data: data.pop("source_identity")),
            ("digest", lambda data: data["source_identity"]["geopandas"]["sources"].update({source: "0" * 64})),
            ("removed source", lambda data: data["source_identity"]["geopandas"]["sources"].pop(source)),
            ("added source", lambda data: data["source_identity"]["geopandas"]["sources"].update(
                {"geopandas/unknown.py": "0" * 64})),
            ("record version", lambda data: data["source_identity"]["geopandas"].update(version="0.0.0")),
            ("empty sources", lambda data: data["source_identity"]["geopandas"].update(sources={})),
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "observations.json"
            for name, change in controls:
                with self.subTest(control=name):
                    observed = copy.deepcopy(self.observed)
                    change(observed)
                    path.write_text(json.dumps(observed))
                    with self.assertRaises(contract.ContractError) as raised:
                        contract.audit(observations=path)
                    self.assertEqual(raised.exception.part, "identity")
            path.write_text(json.dumps(self.observed))
            self.assertEqual(contract.audit(observations=path), len(self.observed["members"]))

    def test_audit_rejects_missing_or_wrong_installed_versions(self):
        with mock.patch.object(contract.metadata, "version", return_value="0.0.0"):
            with self.assertRaises(contract.ContractError) as raised:
                contract.audit()
            self.assertEqual(raised.exception.part, "identity")
        with mock.patch.object(contract.metadata, "version",
                               side_effect=contract.metadata.PackageNotFoundError("geopandas")):
            with self.assertRaises(contract.ContractError) as raised:
                contract.audit()
            self.assertEqual(raised.exception.part, "identity")

    def test_audit_rejects_a_lock_without_the_reference_version(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            packages = [{"name": name, "version": "0.0.0" if name == "geopandas" else version}
                        for name, version in contract.COMPONENTS.items()]
            (root / "uv.lock").write_text("".join(
                f'[[package]]\nname = "{package["name"]}"\nversion = "{package["version"]}"\n'
                for package in packages))
            with mock.patch.object(contract, "ROOT", root):
                with self.assertRaises(contract.ContractError) as raised:
                    contract.audit()
                self.assertEqual(raised.exception.part, "identity")
                self.assertEqual(raised.exception.member, "geopandas")
                self.assertEqual(raised.exception.field, "lock")

    def test_audit_needs_no_reference_import_or_connection(self):
        real_import = builtins.__import__

        def offline(name, *args, **kwargs):
            if name.split(".")[0] in ("geopandas", "pandas", "shapely", "pyarrow", "psycopg", "psycopg2"):
                raise AssertionError("reference import: " + name)
            return real_import(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=offline), \
                mock.patch.object(socket.socket, "connect", side_effect=AssertionError("reference connection")):
            self.assertEqual(contract.audit(), len(contract.read(contract.FIXTURE / "observations.json")["members"]))


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
from contextlib import contextmanager
import hashlib
import io
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import zipfile

import scripts.product_fixture_acquisition as acquisition
from scripts.product_fixture_acquisition import (
    ContractError,
    DEFAULT_MANIFEST,
    download_asset,
    inspect_jp2,
    load_contract,
    validate_contract,
    verify_asset,
)


ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/product_fixture_acquisition.py"
L1B_DATASET = "sentinel2.l1b-s2b-d06-20260915-n0512"


class ProductFixtureAcquisitionTests(unittest.TestCase):
    def materialized_packet(self, root):
        payloads = {
            "granule.xml": b"<granule/>",
            "IMG_DATA/B02.jp2": b"original analytical bytes",
        }
        files = [
            {
                "path": name,
                "size": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
            for name, payload in {
                **payloads,
                "QI_DATA/optional.jp2": b"optional mask",
            }.items()
        ]
        for name, payload in payloads.items():
            path = root / "GRANULE" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
        product = {
            "id": "GRANULE",
            "files": files,
            "file_count": len(files),
            "size": sum(f["size"] for f in files),
        }
        corpus = {"schema_version": 1, "products": [product]}
        manifest_path = root / "manifest.json"
        manifest_path.write_text(json.dumps(corpus), encoding="utf-8")
        contract = load_contract()
        dataset = next(d for d in contract["datasets"] if d["id"] == L1B_DATASET)
        contract["datasets"] = [dataset]
        asset = dataset["assets"][0]
        asset.update(
            bytes=manifest_path.stat().st_size,
            sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        )
        asset["materialized_product"] = {
            "id": product["id"],
            "expected_records": len(files),
            "expected_payload_bytes": product["size"],
            "required_members": list(payloads),
        }
        contract_path = root / "contract.json"
        contract_path.write_text(json.dumps(contract), encoding="utf-8")
        command = [
            sys.executable,
            str(SCRIPT),
            "--manifest",
            str(contract_path),
            "--verify-only",
            "--dataset",
            L1B_DATASET,
            "--asset",
            asset["id"],
            "--local-file",
            str(manifest_path),
        ]
        return command, contract_path, manifest_path, contract, corpus

    def test_extracted_safe_authenticates_every_member(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory) / "scene.SAFE"
            root.mkdir()
            data = b"stored spectral samples"
            preview = b"preview"
            payload = root / "band.jp2"
            payload.write_bytes(data)
            unlisted = root / "preview.jpg"
            unlisted.write_bytes(preview)
            checksum = hashlib.sha3_256(data).hexdigest()
            manifest = (
                f'<XFDU><dataObject><byteStream size="{len(data)}">'
                '<fileLocation href="./band.jp2"/>'
                f'<checksum checksumName="SHA3-256">{checksum}</checksum>'
                '</byteStream></dataObject></XFDU>'
            ).encode()
            (root / "manifest.safe").write_bytes(manifest)
            asset = {
                "id": "esa-safe-manifest", "path": "manifest.safe", "bytes": len(manifest),
                "sha256": hashlib.sha256(manifest).hexdigest(),
                "materialized_product": {
                    "id": root.name, "format": "esa-safe", "expected_records": 3,
                    "expected_payload_bytes": len(manifest) + len(data) + len(preview),
                    "esa_records": 1, "required_members": ["manifest.safe", "band.jp2"],
                    "unlisted_members": [{"name": unlisted.name, "bytes": len(preview),
                                          "sha256": hashlib.sha256(preview).hexdigest()}],
                },
            }
            packet = verify_asset(root, asset)["materialized_product"]
            self.assertEqual(packet["inventory_records"], 3)
            self.assertEqual(len(packet["required_members"]), 3)
            payload.write_bytes(data[::-1])
            with self.assertRaisesRegex(ContractError, "SHA3-256 mismatch"):
                verify_asset(root, asset)
            payload.write_bytes(data)
            unlisted.write_bytes(preview[::-1])
            with self.assertRaisesRegex(ContractError, "SHA-256 mismatch"):
                verify_asset(root, asset)
            unlisted.write_bytes(preview)
            extra = root / "extra.xml"
            extra.touch()
            with self.assertRaisesRegex(ContractError, "member set mismatch"):
                verify_asset(root, asset)
            extra.unlink()
            payload.unlink()
            payload.symlink_to(unlisted)
            with self.assertRaisesRegex(ContractError, "member is redirected"):
                verify_asset(root, asset)
            payload.unlink()
            payload.write_bytes(data)
            renamed = root.with_name("renamed.SAFE")
            root.rename(renamed)
            with self.assertRaisesRegex(ContractError, "extracted SAFE identity mismatch"):
                verify_asset(renamed, asset)

    def test_extracted_safe_contract_requires_complete_member_counts(self):
        contract = load_contract()
        product = acquisition.datasets_by_id(contract)["sentinel2.l1c-s2a-t18twl-20260918-n0512"]
        product["assets"][0]["materialized_product"]["esa_records"] += 1
        with self.assertRaisesRegex(ContractError, "invalid extracted SAFE record counts"):
            validate_contract(contract)

    def test_materialized_packet_cli_authenticates_required_members_without_masks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            command, _, manifest_path, contract, corpus = self.materialized_packet(root)
            checked = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
            self.assertEqual(checked.returncode, 0, checked.stderr)
            asset = contract["datasets"][0]["assets"][0]
            observed = json.loads(checked.stdout)["results"][0]["assets"][0]
            self.assertEqual(observed["sha256"], asset["sha256"])
            self.assertEqual(
                observed["verification_io"]["temporary_snapshot_bytes"],
                manifest_path.stat().st_size,
            )
            packet = observed["materialized_product"]
            self.assertEqual(packet["product_root"], str(root / "GRANULE"))
            product = corpus["products"][0]
            self.assertEqual(packet["inventory_records"], product["file_count"])
            self.assertEqual(packet["inventory_payload_bytes"], product["size"])
            expected = {
                f["path"]: f
                for f in product["files"]
                if not f["path"].startswith("QI_DATA/")
            }
            self.assertEqual(
                {m["id"] for m in packet["required_members"]}, set(expected)
            )
            self.assertEqual(
                packet["verified_payload_bytes"],
                sum(f["size"] for f in expected.values()),
            )
            for member in packet["required_members"]:
                source = expected[member["id"]]
                self.assertEqual(
                    (member["bytes"], member["sha256"]),
                    (source["size"], source["sha256"]),
                )
                self.assertEqual(
                    member["verification_io"],
                    {
                        **acquisition.VERIFICATION_RECEIPT_SCHEMA,
                        "temporary_snapshot_bytes": source["size"],
                    },
                )
            self.assertFalse((root / "GRANULE/QI_DATA").exists())

    def test_materialized_packet_cli_rejects_replacement_manifest_before_parsing(self):
        for case in ("replacement-inventory", "invalid-json"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                root = pathlib.Path(directory)
                command, _, path, _, corpus = self.materialized_packet(root)
                original_size = path.stat().st_size
                if case == "replacement-inventory":
                    member = root / "GRANULE/IMG_DATA/B02.jp2"
                    member.write_bytes(b"?" * member.stat().st_size)
                    corpus["products"][0]["files"][1]["sha256"] = hashlib.sha256(
                        member.read_bytes()
                    ).hexdigest()
                    path.write_text(json.dumps(corpus), encoding="utf-8")
                else:
                    path.write_bytes(b"?" * original_size)
                self.assertEqual(path.stat().st_size, original_size)
                checked = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
                self.assertEqual(checked.returncode, 1)
                self.assertIn("SHA-256 mismatch", checked.stderr)
                self.assertNotIn("invalid corpus manifest", checked.stderr)

    def test_materialized_packet_cli_rejects_invalid_contract_and_inventory(self):
        cases = [
            ("asset", "materialized_product", None),
            ("spec", "required_members", []),
            ("spec", "required_members", ["granule.xml", "GRANULE.XML"]),
            ("spec", "required_members", ["../outside"]),
            ("spec", "required_members", ["absent.xml"]),
            ("spec", "id", "../outside"),
            ("spec", "expected_records", 0),
            ("spec", "expected_records", 4),
            ("spec", "expected_payload_bytes", 1),
            ("product", "id", "OTHER"),
            ("product", "files", []),
            ("product", "file_count", 0),
            ("product", "size", 1),
            ("member", "path", "../outside"),
            ("member", "path", "/absolute"),
            ("member", "path", "IMG_DATA/B02.jp2"),
            ("member", "size", 0),
            ("member", "sha256", "invalid"),
        ]
        for target, key, value in cases:
            with (
                self.subTest(target=target, key=key, value=value),
                tempfile.TemporaryDirectory() as directory,
            ):
                command, contract_path, path, contract, corpus = (
                    self.materialized_packet(pathlib.Path(directory))
                )
                asset = contract["datasets"][0]["assets"][0]
                product = corpus["products"][0]
                record = {
                    "asset": asset,
                    "spec": asset["materialized_product"],
                    "product": product,
                    "member": product["files"][0],
                }[target]
                record[key] = value
                path.write_text(json.dumps(corpus), encoding="utf-8")
                asset.update(
                    bytes=path.stat().st_size,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                )
                contract_path.write_text(json.dumps(contract), encoding="utf-8")
                checked = subprocess.run(
                    command, cwd=ROOT, text=True, capture_output=True
                )
                self.assertEqual(checked.returncode, 1, checked.stdout)
                self.assertIn("product input acquisition failed:", checked.stderr)
                self.assertNotIn("Traceback", checked.stderr)

    def test_materialized_packet_cli_rejects_missing_corrupt_and_linked_members(self):
        for case in (
            "missing",
            "size",
            "digest",
            "lfs-pointer",
            "symlink",
            "parent-symlink",
            "directory",
            "fifo",
        ):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                root = pathlib.Path(directory)
                command, _, _, _, _ = self.materialized_packet(root)
                path = root / "GRANULE/IMG_DATA/B02.jp2"
                original = path.read_bytes()
                path.unlink()
                if case == "size":
                    path.write_bytes(original[:-1])
                elif case == "digest":
                    path.write_bytes(b"?" * len(original))
                elif case == "lfs-pointer":
                    path.write_bytes(
                        b"version https://git-lfs.github.com/spec/v1\noid sha256:"
                        + b"0" * 64
                        + b"\nsize 25\n"
                    )
                elif case in ("symlink", "parent-symlink"):
                    outside = root / "outside"
                    outside.mkdir()
                    (outside / path.name).write_bytes(original)
                    if case == "symlink":
                        path.symlink_to(outside / path.name)
                    else:
                        path.parent.rmdir()
                        path.parent.symlink_to(outside, target_is_directory=True)
                elif case == "directory":
                    path.mkdir()
                elif case == "fifo":
                    os.mkfifo(path)
                checked = subprocess.run(
                    command, cwd=ROOT, text=True, capture_output=True
                )
                self.assertEqual(checked.returncode, 1, checked.stdout)
                self.assertIn("product input acquisition failed:", checked.stderr)
                self.assertNotIn("Traceback", checked.stderr)

    def test_checked_in_contract_is_fail_closed_and_reproducible(self):
        contract = load_contract(DEFAULT_MANIFEST)
        validate_contract(contract)
        self.assertIn(
            "source input packet", contract["qualification_eligibility_semantics"]
        )
        self.assertEqual(
            contract["verification_receipt_schema"],
            {
                "version": 1,
                "source_passes": 1,
                "temporary_snapshot_storage": "private-unlinked-tempfile",
                "temporary_snapshot_directory_policy": "TMPDIR-or-system-default",
                "archive_extracted": False,
            },
        )
        datasets = {dataset["id"]: dataset for dataset in contract["datasets"]}

        sentinel = datasets["sentinel2.l2a-s2b-31udq-20200624-n0500"]
        self.assertTrue(sentinel["qualification_eligible"])
        self.assertEqual(sentinel["blockers"], [])
        self.assertEqual(
            sentinel["source"]["product_uri"],
            "S2B_MSIL2A_20200624T104629_N0500_R051_T31UDQ_20230507T071809.SAFE",
        )
        b02 = {asset["id"]: asset for asset in sentinel["assets"]}["b02-10m-jp2"]
        self.assertEqual(b02["bytes"], 120_874_117)
        self.assertEqual(b02["jpeg2000"]["resolution_levels"], 5)
        self.assertTrue(b02["jpeg2000"]["reversible"])
        self.assertEqual(
            [entry["discard_levels"] for entry in sentinel["qualification"]["reduced"]],
            [1, 2, 3, 4],
        )

        l1c = datasets["sentinel2.l1c-s2a-19tcg-20260912-n0512"]
        self.assertTrue(l1c["qualification_eligible"])
        self.assertEqual(l1c["state"], "ready-external")
        self.assertEqual(
            l1c["source"]["catalog"]["product_id"],
            "5c799cec-427d-4537-ad35-b015e30bca66",
        )
        archive = {asset["id"]: asset for asset in l1c["assets"]}["safe-archive"]
        self.assertTrue(archive["local_only"])
        self.assertEqual(archive["urls"], [])
        self.assertEqual(archive["safe_manifest"]["expected_records"], 59)
        self.assertEqual(
            archive["sha256"],
            "613f32927914f13e922c8e4b256e684b4b1da77b0e3414036cf15fc7793fcde3",
        )

        l1b = datasets[L1B_DATASET]
        self.assertTrue(l1b["qualification_eligible"])
        self.assertEqual(
            l1b["source"]["id"],
            "S2B_OPER_MSI_L1B_GR_2BPS_20260915T222237_S20260915T190402_D06_N05.12",
        )
        self.assertEqual(
            l1b["licensing"]["required_notice"], "Copernicus Sentinel data 2026"
        )
        packet = l1b["assets"][0]
        self.assertTrue(packet["local_only"])
        self.assertEqual(
            packet["sha256"],
            "8652ce5d071cb8afc0ce44b229ce07199d654021b33c683d478ddd97c6ec386b",
        )
        spec = packet["materialized_product"]
        self.assertEqual(
            (spec["expected_records"], spec["expected_payload_bytes"]), (36, 26_532_155)
        )
        stem = "S2B_OPER_MSI_L1B_GR_2BPS_20260915T222237_S20260915T190402_D06"
        bands = (
            "B01",
            "B02",
            "B03",
            "B04",
            "B05",
            "B06",
            "B07",
            "B08",
            "B8A",
            "B09",
            "B10",
            "B11",
            "B12",
        )
        self.assertEqual(
            set(spec["required_members"]),
            {
                "manifest.safe",
                l1b["source"]["root_metadata"],
                *[f"IMG_DATA/{stem}_{band}.jp2" for band in bands],
            },
        )

    def test_contract_checker_rejects_path_aliases_and_unsafe_paths(self):
        original = load_contract(DEFAULT_MANIFEST)
        datasets = {dataset["id"]: dataset for dataset in original["datasets"]}
        duplicate = copy.deepcopy(original)
        duplicate["datasets"][1]["assets"][0]["path"] = datasets[
            "sentinel2.l2a-s2b-31udq-20200624-n0500"
        ]["assets"][0]["path"]
        with self.assertRaisesRegex(ContractError, "duplicate output path"):
            validate_contract(duplicate)

        traversal = copy.deepcopy(original)
        traversal["datasets"][0]["assets"][0]["path"] = "../escape.jp2"
        with self.assertRaisesRegex(ContractError, "traverse parents"):
            validate_contract(traversal)

        backslash = copy.deepcopy(original)
        backslash["datasets"][1]["assets"][0]["safe_manifest"][
            "allowed_unlisted_members"
        ].append("SAFE\\..\\escape")
        with self.assertRaisesRegex(ContractError, "must use forward slashes"):
            validate_contract(backslash)

        collision = copy.deepcopy(original)
        allowed = collision["datasets"][1]["assets"][0]["safe_manifest"][
            "allowed_unlisted_members"
        ]
        allowed.append(allowed[0].swapcase())
        with self.assertRaisesRegex(ContractError, "platform-colliding"):
            validate_contract(collision)

    def test_contract_checker_couples_eligibility_and_redistribution(self):
        original = load_contract(DEFAULT_MANIFEST)
        positions = {
            dataset["id"]: index for index, dataset in enumerate(original["datasets"])
        }
        sentinel_index = positions["sentinel2.l2a-s2b-31udq-20200624-n0500"]

        uncleared = copy.deepcopy(original)
        uncleared["datasets"][sentinel_index]["licensing"]["redistribution"] = "not-cleared"
        with self.assertRaisesRegex(ContractError, "uncleared input cannot be eligible"):
            validate_contract(uncleared)

        uncleared_ready = copy.deepcopy(original)
        uncleared_ready["datasets"][sentinel_index]["licensing"]["redistribution"] = "not-cleared"
        uncleared_ready["datasets"][sentinel_index]["qualification_eligible"] = False
        uncleared_ready["datasets"][sentinel_index]["blockers"] = ["mutation"]
        with self.assertRaisesRegex(ContractError, "uncleared input cannot be ready"):
            validate_contract(uncleared_ready)

        ready_but_ineligible = copy.deepcopy(original)
        sentinel = ready_but_ineligible["datasets"][0]
        sentinel["qualification_eligible"] = False
        sentinel["blockers"] = ["mutation"]
        with self.assertRaisesRegex(ContractError, "ready state must be qualification eligible"):
            validate_contract(ready_but_ineligible)

        missing_notice = copy.deepcopy(original)
        missing_notice["datasets"][0]["licensing"]["required_notice"] = "  "
        with self.assertRaisesRegex(ContractError, "redistribution notice is required"):
            validate_contract(missing_notice)

        local_with_url = copy.deepcopy(original)
        local_index = positions["sentinel2.l1c-s2a-19tcg-20260912-n0512"]
        local_asset = local_with_url["datasets"][local_index]["assets"][0]
        local_asset["urls"] = ["https://example.invalid/unsupported-claim.zip"]
        with self.assertRaisesRegex(ContractError, "local-only asset cannot claim URLs"):
            validate_contract(local_with_url)

        receipt_drift = copy.deepcopy(original)
        receipt_drift["verification_receipt_schema"]["archive_extracted"] = True
        with self.assertRaisesRegex(ContractError, "verification receipt schema"):
            validate_contract(receipt_drift)

    def test_native_jp2_inspector_reads_bounded_structure(self):
        observed = inspect_jp2(ROOT / "tests/data/jpeg2000/geojp2_u8_c1.jp2")
        self.assertEqual(observed["width"], 32)
        self.assertEqual(observed["height"], 24)
        self.assertEqual(observed["components"], 1)
        self.assertEqual(observed["precision"], [8])
        self.assertEqual(observed["resolution_levels"], 3)
        self.assertTrue(observed["reversible"])

    def test_verifier_checks_hash_size_and_archive_members(self):
        member = b"authentic member bytes\n"
        with tempfile.TemporaryDirectory() as temporary_name:
            root = pathlib.Path(temporary_name)
            path = root / "bundle.zip"
            with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
                archive.writestr("data/member.bin", member)
            payload = path.read_bytes()
            asset = {
                "id": "bundle",
                "path": "bundle.zip",
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "archive_members": [
                    {
                        "name": "data/member.bin",
                        "bytes": len(member),
                        "sha256": hashlib.sha256(member).hexdigest(),
                    }
                ],
            }
            observation = verify_asset(root, asset)
            self.assertEqual(observation["sha256"], asset["sha256"])
            self.assertEqual(
                observation["verification_io"],
                {
                    "version": 1,
                    "source_passes": 1,
                    "temporary_snapshot_storage": "private-unlinked-tempfile",
                    "temporary_snapshot_directory_policy": "TMPDIR-or-system-default",
                    "archive_extracted": False,
                    "temporary_snapshot_bytes": len(payload),
                },
            )
            asset["archive_members"][0]["sha256"] = "0" * 64
            with self.assertRaisesRegex(ContractError, "member.bin: SHA-256 mismatch"):
                verify_asset(root, asset)

    def test_local_file_cli_verifies_safe_manifest_and_complete_inventory(self):
        payload = b"SAFE payload\n"
        root_name = "SYNTHETIC.SAFE"
        member_name = f"{root_name}/payload.bin"
        manifest_name = f"{root_name}/manifest.safe"
        checksum = hashlib.sha3_256(payload).hexdigest().upper()
        manifest = (
            "<XFDU><dataObjectSection><dataObject>"
            f'<byteStream size="{len(payload)}">'
            '<fileLocation href="./payload.bin"/>'
            f'<checksum checksumName="SHA3-256">{checksum}</checksum>'
            "</byteStream></dataObject></dataObjectSection></XFDU>"
        ).encode()

        with tempfile.TemporaryDirectory() as temporary_name:
            root = pathlib.Path(temporary_name)
            path = root / "synthetic-safe.zip"
            with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
                archive.writestr(member_name, payload)
                archive.writestr(manifest_name, manifest)
            archive_bytes = path.read_bytes()
            asset = {
                "id": "safe-archive",
                "path": "unused/synthetic-safe.zip",
                "local_only": True,
                "expected_filename": "synthetic-safe.zip",
                "urls": [],
                "bytes": len(archive_bytes),
                "sha256": hashlib.sha256(archive_bytes).hexdigest(),
                "archive_members": [
                    {
                        "name": manifest_name,
                        "bytes": len(manifest),
                        "sha256": hashlib.sha256(manifest).hexdigest(),
                    }
                ],
                "safe_manifest": {
                    "member": manifest_name,
                    "checksum_algorithm": "SHA3-256",
                    "expected_zip_members": 2,
                    "expected_zip_uncompressed_bytes": len(payload) + len(manifest),
                    "zip_compression": "stored",
                    "expected_records": 1,
                    "verified_payload_bytes": len(payload),
                    "allowed_unlisted_members": [],
                },
            }
            contract = {
                "schema": "cugeo.raster.product-qualification-inputs-v1",
                "schema_version": 1,
                "qualification_eligibility_semantics": (
                    "true means the source input packet is authenticated for input work"
                ),
                "verification_receipt_schema": {
                    "version": 1,
                    "source_passes": 1,
                    "temporary_snapshot_storage": "private-unlinked-tempfile",
                    "temporary_snapshot_directory_policy": "TMPDIR-or-system-default",
                    "archive_extracted": False,
                },
                "datasets": [
                    {
                        "id": "local.synthetic-safe",
                        "state": "ready-external",
                        "qualification_eligible": True,
                        "blockers": [],
                        "licensing": {"redistribution": "public-domain"},
                        "qualification": {"asset_refs": ["safe-archive"]},
                        "assets": [asset],
                    }
                ],
            }
            manifest_path = root / "contract.json"
            manifest_path.write_text(json.dumps(contract), encoding="utf-8")
            command = [
                sys.executable,
                str(SCRIPT),
                "--manifest",
                str(manifest_path),
                "--verify-only",
                "--dataset",
                "local.synthetic-safe",
                "--asset",
                "safe-archive",
                "--local-file",
                str(path),
            ]
            checked = subprocess.run(
                command,
                cwd=ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(checked.returncode, 0, checked.stderr)
            self.assertIn(asset["sha256"], checked.stdout)
            receipt = json.loads(checked.stdout)["results"][0]["assets"][0][
                "verification_io"
            ]
            self.assertEqual(receipt["temporary_snapshot_bytes"], len(archive_bytes))
            self.assertEqual(receipt["source_passes"], 1)
            self.assertFalse(receipt["archive_extracted"])
            self.assertNotIn("path", receipt)

            bad_asset = copy.deepcopy(asset)
            bad_asset["safe_manifest"]["expected_records"] = 2
            with self.assertRaisesRegex(ContractError, "SAFE record count mismatch"):
                verify_asset(root, {**bad_asset, "path": path.name})

            alias = root / "linked-safe.zip"
            alias.symlink_to(path)
            linked = subprocess.run(
                [*command[:-1], str(alias)],
                cwd=ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(linked.returncode, 1)
            self.assertIn("symlink component", linked.stderr)

            directory = root / "not-a-file"
            directory.mkdir()
            non_regular = subprocess.run(
                [*command[:-1], str(directory)],
                cwd=ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(non_regular.returncode, 1)
            self.assertIn("not a regular file", non_regular.stderr)

            extra_path = root / "extra-member.zip"
            with zipfile.ZipFile(
                extra_path, "w", compression=zipfile.ZIP_STORED
            ) as archive:
                archive.writestr(member_name, payload)
                archive.writestr(manifest_name, manifest)
                archive.writestr(f"{root_name}/unexpected.bin", b"unexpected")
            extra_bytes = extra_path.read_bytes()
            extra_asset = copy.deepcopy(asset)
            extra_asset["path"] = extra_path.name
            extra_asset["bytes"] = len(extra_bytes)
            extra_asset["sha256"] = hashlib.sha256(extra_bytes).hexdigest()
            with self.assertRaisesRegex(ContractError, "ZIP member count mismatch"):
                verify_asset(root, extra_asset)

            unsafe_manifest = (
                b'<!DOCTYPE XFDU [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
                b"<XFDU>&xxe;</XFDU>"
            )
            unsafe_path = root / "unsafe-xml.zip"
            with zipfile.ZipFile(
                unsafe_path, "w", compression=zipfile.ZIP_STORED
            ) as archive:
                archive.writestr(member_name, payload)
                archive.writestr(manifest_name, unsafe_manifest)
            unsafe_bytes = unsafe_path.read_bytes()
            unsafe_asset = copy.deepcopy(asset)
            unsafe_asset["path"] = unsafe_path.name
            unsafe_asset["bytes"] = len(unsafe_bytes)
            unsafe_asset["sha256"] = hashlib.sha256(unsafe_bytes).hexdigest()
            unsafe_asset["archive_members"][0]["bytes"] = len(unsafe_manifest)
            unsafe_asset["archive_members"][0]["sha256"] = hashlib.sha256(
                unsafe_manifest
            ).hexdigest()
            unsafe_asset["safe_manifest"]["expected_zip_uncompressed_bytes"] = (
                len(payload) + len(unsafe_manifest)
            )
            with self.assertRaisesRegex(ContractError, "entities are forbidden"):
                verify_asset(root, unsafe_asset)

            fifo_path = root / "named-pipe"
            fifo_path.unlink(missing_ok=True)
            os.mkfifo(fifo_path)
            fifo_asset = {
                "id": "fifo",
                "path": fifo_path.name,
                "bytes": 1,
                "sha256": "0" * 64,
            }
            with self.assertRaisesRegex(ContractError, "not a regular file"):
                verify_asset(root, fifo_asset)

    def test_verifier_parses_immutable_authenticated_snapshot_after_inode_overwrite(self):
        payload = b"SAFE payload\n"
        original_presentation = b"original"
        altered_presentation = b"altered!"
        root_name = "SYNTHETIC.SAFE"
        payload_name = f"{root_name}/payload.bin"
        manifest_name = f"{root_name}/manifest.safe"
        presentation_name = f"{root_name}/presentation.txt"
        checksum = hashlib.sha3_256(payload).hexdigest().upper()
        manifest = (
            "<XFDU><dataObjectSection><dataObject>"
            f'<byteStream size="{len(payload)}">'
            '<fileLocation href="./payload.bin"/>'
            f'<checksum checksumName="SHA3-256">{checksum}</checksum>'
            "</byteStream></dataObject></dataObjectSection></XFDU>"
        ).encode()

        def write_safe(path, presentation):
            with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
                archive.writestr(payload_name, payload)
                archive.writestr(manifest_name, manifest)
                archive.writestr(presentation_name, presentation)

        with tempfile.TemporaryDirectory() as temporary_name:
            root = pathlib.Path(temporary_name)
            path = root / "held.zip"
            replacement = root / "replacement.zip"
            write_safe(path, original_presentation)
            write_safe(replacement, altered_presentation)
            original_bytes = path.read_bytes()
            replacement_bytes = replacement.read_bytes()
            self.assertEqual(len(replacement_bytes), len(original_bytes))
            asset = {
                "id": "held-safe",
                "path": path.name,
                "bytes": len(original_bytes),
                "sha256": hashlib.sha256(original_bytes).hexdigest(),
                "safe_manifest": {
                    "member": manifest_name,
                    "checksum_algorithm": "SHA3-256",
                    "expected_zip_members": 3,
                    "expected_zip_uncompressed_bytes": (
                        len(payload) + len(manifest) + len(original_presentation)
                    ),
                    "zip_compression": "stored",
                    "expected_records": 1,
                    "verified_payload_bytes": len(payload),
                    "allowed_unlisted_members": [presentation_name],
                },
            }
            real_snapshot = acquisition._authenticated_snapshot

            @contextmanager
            def overwrite_after_snapshot(source, selected_asset, label):
                with real_snapshot(source, selected_asset, label) as authenticated:
                    inode = path.stat().st_ino
                    with path.open("r+b") as mutable:
                        mutable.write(replacement_bytes)
                        mutable.flush()
                    self.assertEqual(path.stat().st_ino, inode)
                    yield authenticated

            with mock.patch(
                "scripts.product_fixture_acquisition._authenticated_snapshot",
                side_effect=overwrite_after_snapshot,
            ):
                observation = verify_asset(root, asset)

            expected = hashlib.sha256(original_presentation).hexdigest()
            self.assertEqual(
                observation["safe_manifest"]["allowed_unlisted_sha256"][
                    presentation_name
                ],
                expected,
            )
            with zipfile.ZipFile(path) as current:
                self.assertEqual(current.read(presentation_name), altered_presentation)

    def test_authenticated_snapshot_copy_failures_clean_up_private_file(self):
        real_named_temporary_file = tempfile.NamedTemporaryFile

        class FailingStream(io.BytesIO):
            def __init__(self):
                super().__init__(b"a")
                self.calls = 0

            def read(self, size=-1):
                self.calls += 1
                if self.calls == 2:
                    raise OSError("injected source read failure")
                return super().read(1)

        cases = [
            (
                io.BytesIO(b"abc"),
                {"bytes": 4, "sha256": hashlib.sha256(b"abcd").hexdigest()},
                ContractError,
                "source ended at 3 bytes",
            ),
            (
                io.BytesIO(b"abcde"),
                {"bytes": 4, "sha256": hashlib.sha256(b"abcd").hexdigest()},
                ContractError,
                "source exceeds declared 4 bytes",
            ),
            (
                FailingStream(),
                {"bytes": 2, "sha256": hashlib.sha256(b"ab").hexdigest()},
                OSError,
                "injected source read failure",
            ),
        ]
        with tempfile.TemporaryDirectory() as temporary_name:
            root = pathlib.Path(temporary_name)
            created = []

            def tracked_temporary_file(*args, **kwargs):
                handle = real_named_temporary_file(
                    mode="w+b", dir=root, prefix="tracked-", delete=True
                )
                created.append((handle, pathlib.Path(handle.name)))
                return handle

            with mock.patch(
                "scripts.product_fixture_acquisition.tempfile.TemporaryFile",
                side_effect=tracked_temporary_file,
            ):
                for source, asset, error_type, message in cases:
                    with self.subTest(message=message):
                        with self.assertRaisesRegex(error_type, message):
                            with acquisition._authenticated_snapshot(
                                source, asset, root / "source.bin"
                            ):
                                self.fail("invalid snapshot was yielded")
                        handle, name = created[-1]
                        self.assertTrue(handle.closed)
                        self.assertFalse(name.exists())
            self.assertEqual(list(root.iterdir()), [])

    def test_verifier_rejects_backslash_archive_aliases(self):
        payload = b"payload"
        with tempfile.TemporaryDirectory() as temporary_name:
            root = pathlib.Path(temporary_name)
            path = root / "aliases.zip"
            with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
                archive.writestr("SAFE/path.bin", payload)
                archive.writestr("SAFE\\path.bin", payload)
            archive_bytes = path.read_bytes()
            asset = {
                "id": "aliases",
                "path": path.name,
                "bytes": len(archive_bytes),
                "sha256": hashlib.sha256(archive_bytes).hexdigest(),
                "archive_members": [
                    {
                        "name": "SAFE/path.bin",
                        "bytes": len(payload),
                        "sha256": hashlib.sha256(payload).hexdigest(),
                    }
                ],
                "safe_manifest": {
                    "member": "SAFE/path.bin",
                    "checksum_algorithm": "SHA3-256",
                    "expected_zip_members": 2,
                    "expected_zip_uncompressed_bytes": len(payload) * 2,
                    "zip_compression": "stored",
                    "expected_records": 1,
                    "verified_payload_bytes": len(payload),
                    "allowed_unlisted_members": [],
                },
            }
            with self.assertRaisesRegex(ContractError, "must use forward slashes"):
                verify_asset(root, asset)

    def test_failed_download_verification_preserves_existing_destination(self):
        downloaded = b"size-and-hash-valid-but-not-jp2"
        existing = b"preserve-this-existing-destination-exactly"
        asset = {
            "id": "structurally-invalid-jp2",
            "path": "nested/input.jp2",
            "urls": ["https://example.invalid/input.jp2"],
            "bytes": len(downloaded),
            "sha256": hashlib.sha256(downloaded).hexdigest(),
            "jpeg2000": {
                "width": 1,
                "height": 1,
                "tile_width": 1,
                "tile_height": 1,
                "components": 1,
                "precision": [8],
                "signed": [False],
                "progression": "LRCP",
                "layers": 1,
                "resolution_levels": 1,
                "reversible": True,
            },
        }
        with tempfile.TemporaryDirectory() as temporary_name:
            root = pathlib.Path(temporary_name)
            destination = root / asset["path"]
            destination.parent.mkdir(parents=True)
            destination.write_bytes(existing)
            with mock.patch(
                "scripts.product_fixture_acquisition.urllib.request.urlopen",
                return_value=io.BytesIO(downloaded),
            ):
                with self.assertRaisesRegex(ContractError, "failed to acquire"):
                    download_asset(root, asset)
            self.assertEqual(destination.read_bytes(), existing)
            self.assertEqual(list(destination.parent.glob(".*.part")), [])

    def test_download_rejects_parent_symlink_escape_before_network_or_write(self):
        payload = b"must-not-be-written"
        asset = {
            "id": "escape",
            "path": "linked-parent/payload.bin",
            "urls": ["https://example.invalid/payload.bin"],
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
        with tempfile.TemporaryDirectory() as temporary_name:
            base = pathlib.Path(temporary_name)
            output = base / "output"
            outside = base / "outside"
            output.mkdir()
            outside.mkdir()
            (output / "linked-parent").symlink_to(outside, target_is_directory=True)
            with mock.patch(
                "scripts.product_fixture_acquisition.urllib.request.urlopen"
            ) as urlopen:
                with self.assertRaisesRegex(ContractError, "symlink component"):
                    download_asset(output, asset)
            urlopen.assert_not_called()
            self.assertFalse((outside / "payload.bin").exists())
            self.assertEqual(list(outside.iterdir()), [])

    def test_download_rejects_symlinked_output_root_before_network_or_write(self):
        payload = b"must-not-be-written"
        asset = {
            "id": "root-escape",
            "path": "payload.bin",
            "urls": ["https://example.invalid/payload.bin"],
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
        with tempfile.TemporaryDirectory() as temporary_name:
            base = pathlib.Path(temporary_name)
            outside = base / "outside"
            output = base / "linked-output"
            outside.mkdir()
            output.symlink_to(outside, target_is_directory=True)
            with mock.patch(
                "scripts.product_fixture_acquisition.urllib.request.urlopen"
            ) as urlopen:
                with self.assertRaisesRegex(ContractError, "symlink component"):
                    download_asset(output, asset)
            urlopen.assert_not_called()
            self.assertEqual(list(outside.iterdir()), [])

    def test_oversized_download_is_bounded_and_preserves_existing_destination(self):
        declared = b"12345678"
        oversized = declared + b"excess bytes must never be consumed"
        existing = b"existing destination remains byte-for-byte intact"
        asset = {
            "id": "bounded",
            "path": "input.bin",
            "urls": ["https://example.invalid/input.bin"],
            "bytes": len(declared),
            "sha256": hashlib.sha256(declared).hexdigest(),
        }

        class RecordingResponse(io.BytesIO):
            def __init__(self, value):
                super().__init__(value)
                self.requests = []

            def read(self, size=-1):
                self.requests.append(size)
                return super().read(size)

        response = RecordingResponse(oversized)
        with tempfile.TemporaryDirectory() as temporary_name:
            root = pathlib.Path(temporary_name)
            destination = root / asset["path"]
            destination.write_bytes(existing)
            with mock.patch(
                "scripts.product_fixture_acquisition.urllib.request.urlopen",
                return_value=response,
            ):
                with self.assertRaisesRegex(ContractError, "response exceeds declared"):
                    download_asset(root, asset)
            self.assertEqual(response.requests, [len(declared) + 1])
            self.assertEqual(destination.read_bytes(), existing)
            self.assertEqual(list(root.glob(".*.part")), [])

    def test_cli_contract_check_is_offline_and_restricted_input_needs_ack(self):
        checked = subprocess.run(
            [sys.executable, str(SCRIPT), "--check-contract"],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(checked.returncode, 0, checked.stderr)
        self.assertIn(f"{len(load_contract()['datasets'])} dataset contract(s)", checked.stdout)

        listed = subprocess.run(
            [sys.executable, str(SCRIPT), "--list"],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(listed.returncode, 0, listed.stderr)
        listing = json.loads(listed.stdout)
        self.assertIn("source_input_readiness_semantics", listing)
        self.assertEqual(
            listing["verification_receipt_schema"]["temporary_snapshot_storage"],
            "private-unlinked-tempfile",
        )
        self.assertIn("source_input_ready", listing["datasets"][0])
        self.assertNotIn("qualification_eligible", listing["datasets"][0])
        listed_l1c = next(
            dataset
            for dataset in listing["datasets"]
            if dataset["id"] == "sentinel2.l1c-s2a-19tcg-20260912-n0512"
        )
        listed_archive = listed_l1c["assets"][0]
        self.assertTrue(listed_archive["local_file_verifiable"])
        self.assertEqual(
            listed_archive["expected_temporary_snapshot_bytes"], 728_358_807
        )
        self.assertEqual(
            listed_archive["verification_io_policy"],
            listing["verification_receipt_schema"],
        )
        self.assertNotIn("temporary_snapshot_bytes", listed_archive)

        uncleared = load_contract()
        uncleared_dataset = uncleared["datasets"][0]
        uncleared_dataset["licensing"]["redistribution"] = "not-cleared"
        uncleared_dataset["qualification_eligible"] = False
        uncleared_dataset["state"] = "blocked-provenance"
        uncleared_dataset["blockers"] = ["mutation"]
        with tempfile.TemporaryDirectory() as temporary_name:
            manifest = pathlib.Path(temporary_name) / "uncleared.json"
            manifest.write_text(json.dumps(uncleared), encoding="utf-8")
            restricted = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--verify-only",
                    "--manifest",
                    str(manifest),
                    "--dataset",
                    uncleared_dataset["id"],
                    "--output-dir",
                    temporary_name,
                ],
                cwd=ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
        self.assertEqual(restricted.returncode, 1)
        self.assertIn("not cleared for redistribution", restricted.stderr)


if __name__ == "__main__":
    unittest.main()

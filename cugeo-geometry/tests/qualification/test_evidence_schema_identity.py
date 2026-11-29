# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Canonical evidence schema bytes and early metadata rejection; merge tier."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from tools.native import source_closure_identity as identity

ROOT = Path(__file__).resolve().parents[2]


def sha256(data):
    return subprocess.check_output(["sha256sum"], input=data).decode().split()[0]


class EvidenceSchemaIdentityTests(unittest.TestCase):
    def test_definition_identity_frames_and_normalizes_source_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a").write_bytes(b"first\r\n")
            (root / "b").write_bytes("π\n".encode())
            first, pi = b"first\n", "π\n".encode()
            stream = ("cugeo/evidence-schema\n"
                      f"file=a:{sha256(first)}\n"
                      f"file=b:{sha256(pi)}\n").encode()
            before = identity.evidence_schema_identity(root, ("a", "b"))
            self.assertEqual(before, sha256(stream))
            (root / "a").write_bytes(b"first\n")
            self.assertEqual(identity.evidence_schema_identity(root, ("a", "b")), before)
            (root / "b").write_bytes(b"second\n")
            second = b"second\n"
            changed = ("cugeo/evidence-schema\n"
                       f"file=a:{sha256(first)}\n"
                       f"file=b:{sha256(second)}\n").encode()
            self.assertEqual(identity.evidence_schema_identity(root, ("a", "b")), sha256(changed))
            self.assertNotEqual(sha256(changed), before)

    def test_missing_empty_duplicate_or_unsorted_definitions_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("a", "b"):
                (root / name).write_bytes(b"definition\n")
            for sources in ((), ("a", "a"), ("a", "a", "b"), ("b", "a")):
                with self.subTest(sources=sources), self.assertRaises(ValueError):
                    identity.evidence_schema_identity(root, sources)
            with self.assertRaises(FileNotFoundError):
                identity.evidence_schema_identity(root, ("missing",))
            (root / "a").write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "empty evidence schema definition"):
                identity.evidence_schema_identity(root, ("a",))

    def test_build_metadata_template_identity_has_an_independent_hash(self):
        template = ROOT / "backends/cudf/cmake/build-identity.json.in"
        self.assertEqual(identity.BUILD_METADATA_SCHEMA, sha256(template.read_bytes()))

    def test_metadata_identity_is_checked_before_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metadata.json"
            for value in (None, [], 1, {}, {"schema": "unknown"}, {"schema": "0" * 64}):
                path.write_text(json.dumps(value))
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, "schema identity"):
                    identity.load_build_identity(path)
            value = {"schema": identity.BUILD_METADATA_SCHEMA, "uninterpreted": [None, 42]}
            path.write_text(json.dumps(value))
            self.assertEqual(identity.load_build_identity(path), value)

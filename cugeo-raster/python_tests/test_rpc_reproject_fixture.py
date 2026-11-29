# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier offline RPC fixture storage and complete evidence checks."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts.fixture_manifest import ManifestError, manifest_file_records, verify_manifest
from scripts.generate_rpc_reproject import OUTPUT, ROOT, digest, load_payload, write_corpus


class RpcWarpFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = load_payload()
        cls.directory = tempfile.TemporaryDirectory(dir=ROOT)
        cls.addClassCleanup(cls.directory.cleanup)
        cls.index = Path(cls.directory.name)/OUTPUT.name
        cls.manifest = cls.index.with_name("rpc_reproject_manifest.json")
        write_corpus(cls.original,cls.index)

    def verify(self):
        return verify_manifest(self.manifest,repository_root=ROOT)

    def rejects_and_restores(self, path, replacement):
        original = path.read_bytes()
        try:
            if replacement is None:
                path.unlink()
            else:
                path.write_bytes(replacement)
            with self.assertRaises((OSError,RuntimeError,ValueError)):
                load_payload(self.index)
            with self.assertRaises(ManifestError):
                self.verify()
        finally:
            path.write_bytes(original)
        self.assertEqual(digest(load_payload(self.index)),digest(self.original))
        self.verify()

    def change_index(self, change):
        index = json.loads(self.index.read_bytes())
        change(index)
        self.rejects_and_restores(self.index,json.dumps(index).encode())

    def test_complete_round_trip_and_manifest_closure(self):
        reconstructed = load_payload(self.index)
        self.assertEqual(json.dumps(reconstructed,separators=(",",":")),
                         json.dumps(self.original,separators=(",",":")))
        manifest = self.verify()
        inputs = {record["path"] for record in manifest["fixtures"][0]["recipe"]["inputs"]}
        index = json.loads(self.index.read_bytes())
        self.assertTrue(index["cases"])
        self.assertLessEqual(self.index.stat().st_size,5*1024*1024)
        for record in index["cases"]:
            self.assertIn(record["path"],inputs)
            self.assertEqual(record["source"],manifest["fixtures"][0]["source"]["file"])
        for _,_,record in manifest_file_records(manifest):
            self.assertLessEqual((self.manifest.parent/record["path"]).stat().st_size,5*1024*1024)

    def test_missing_part(self):
        self.rejects_and_restores(self.index.with_suffix("")/"0000.json",None)

    def test_changed_part(self):
        path = self.index.with_suffix("")/"0000.json"
        case = json.loads(path.read_bytes())
        case["pixels"][0][0][0] += 1
        self.rejects_and_restores(path,json.dumps(case).encode())

    def test_missing_record(self):
        self.change_index(lambda index:index["cases"].pop())

    def test_reordered_records(self):
        self.change_index(lambda index:index["cases"].reverse())

    def test_duplicate_record(self):
        self.change_index(lambda index:index["cases"].__setitem__(1,index["cases"][0]))

    def test_empty_index(self):
        self.change_index(lambda index:index.__setitem__("cases",[]))

    def test_unrecognized_record(self):
        self.change_index(lambda index:index["cases"][0].__setitem__("unknown",True))

    def test_resigned_duplicate_and_reordered_cases(self):
        index_bytes = self.index.read_bytes()
        index = json.loads(index_bytes)
        paths = [self.index.parent/record["path"] for record in index["cases"][:2]]
        first,second = [path.read_bytes() for path in paths]
        variants = (([first,first],"duplicate"),([second,first],"reordered"))
        for contents,label in variants:
            with self.subTest(label=label):
                try:
                    index = json.loads(index_bytes)
                    for path,content,record in zip(paths,contents,index["cases"]):
                        path.write_bytes(content)
                        record["sha256"] = hashlib.sha256(content).hexdigest()
                    cases = [json.loads(content) for content in contents]+self.original["cases"][2:]
                    index["sha256"] = digest(dict(self.original,cases=cases))
                    self.index.write_text(json.dumps(index))
                    with self.assertRaisesRegex(RuntimeError,"ordered generation recipe"):
                        load_payload(self.index)
                finally:
                    for path,content in zip(paths,(first,second)):
                        path.write_bytes(content)
                    self.index.write_bytes(index_bytes)
        self.verify()

    def test_missing_manifest_part(self):
        original = self.manifest.read_bytes()
        manifest = json.loads(original)
        manifest["fixtures"][0]["recipe"]["inputs"].pop()
        try:
            self.manifest.write_text(json.dumps(manifest))
            with self.assertRaises(ManifestError):
                self.verify()
        finally:
            self.manifest.write_bytes(original)
        self.verify()


if __name__ == "__main__":
    unittest.main()

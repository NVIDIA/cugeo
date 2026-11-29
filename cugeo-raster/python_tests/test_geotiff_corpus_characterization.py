# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

from python_tests.test_rpc import rpc_tiff_bytes


ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "characterize_geotiff_corpus.py"


class TestGeotiffCorpusCharacterization(unittest.TestCase):
    def test_hash_gate_precedes_native_probe(self):
        with tempfile.TemporaryDirectory() as directory:
            corpus = pathlib.Path(directory)
            rasters = corpus / "rasters"
            rasters.mkdir()
            payload = rpc_tiff_bytes()
            (rasters / "one.tif").write_bytes(payload)
            manifest = {
                "format": "cugeo-geotiff-corpus",
                "files": [{"filename": "one.tif",
                             "bytes": len(payload),
                             "sha256": hashlib.sha256(payload).hexdigest()}],
            }
            (corpus / "manifest.json").write_text(json.dumps(manifest))
            environment = dict(os.environ, PYTHONPATH=str(ROOT))
            def run():
                return subprocess.run(
                    [sys.executable, str(SCRIPT), str(corpus)],
                    cwd=ROOT, env=environment, text=True, capture_output=True,
                    check=False,
                )
            passed = run()
            self.assertEqual(passed.returncode, 0, passed.stderr)
            record = json.loads(passed.stdout)["files"][0]
            self.assertTrue(record["parser"]["ok"])
            self.assertTrue(record["portable_read"]["ok"])
            self.assertTrue(record["writer_preflight"]["ok"])
            manifest["files"][0]["sha256"] = "0" * 64
            (corpus / "manifest.json").write_text(json.dumps(manifest))
            rejected = run()
            self.assertEqual(rejected.returncode, 2, rejected.stderr)
            self.assertNotIn("parser", json.loads(rejected.stdout)["files"][0])


if __name__ == "__main__":
    unittest.main()

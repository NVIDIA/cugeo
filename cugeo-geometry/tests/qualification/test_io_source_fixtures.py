# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""KML/OSM retained checks read files only and reject altered inputs, answers and SQL. Merge tier."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))


def load(name: str):
    spec = importlib.util.spec_from_file_location(f"io_source_{name}", ROOT / f"tools/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def files(root: Path) -> dict[str, bytes]:
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()}


class SourceFixtureTests(unittest.TestCase):
    def modules(self):
        return [load(name) for name in ("kml_file_fixture", "osm_pbf_fixture")]

    def test_check_needs_no_producer_process_or_write(self):
        for module in self.modules():
            before = files(module.FIXTURE)
            with self.subTest(module=module.__name__), \
                    mock.patch.dict(sys.modules, {"pyogrio": None, "shapely": None}), \
                    mock.patch.object(sys, "argv", [module.__file__, "check"]), \
                    mock.patch("subprocess.Popen", side_effect=AssertionError("process")), \
                    contextlib.redirect_stdout(io.StringIO()):
                module.main()
            self.assertEqual(files(module.FIXTURE), before)

    def test_check_rejects_altered_input_answer_identity_and_capture_sql(self):
        for module in self.modules():
            with tempfile.TemporaryDirectory() as directory:
                fixture = Path(directory) / "fixture"
                shutil.copytree(module.FIXTURE, fixture)
                with mock.patch.object(module, "FIXTURE", fixture):
                    manifest_path = fixture / "manifest.json"
                    original = manifest_path.read_bytes()
                    manifest = json.loads(original)
                    input_name = next(name for name in manifest["sha256"] if not name.endswith(".json"))
                    input_path = fixture / input_name
                    content = input_path.read_bytes()
                    with self.subTest(module=module.__name__, violation="input bytes"):
                        input_path.write_bytes(content + b"x")
                        with self.assertRaises(ValueError):
                            module.check()
                        input_path.write_bytes(content)
                    for field in ("reference", "cases"):
                        if field == "cases" and module.__name__.endswith("kml_file_fixture"):
                            continue
                        changed = json.loads(original)
                        if field == "reference":
                            changed[field]["image"] = "sha256:another-image"
                        else:
                            changed[field][0]["group"] = "another-group"
                        with self.subTest(module=module.__name__, violation=field):
                            manifest_path.write_text(json.dumps(changed))
                            with self.assertRaises(ValueError):
                                module.check()
                            manifest_path.write_bytes(original)
                    answers = [name for name in manifest["sha256"] if name.endswith(".rows.json")]
                    if answers:
                        path = fixture / answers[0]
                        content = path.read_bytes()
                        with self.subTest(module=module.__name__, violation="stored rows"):
                            path.write_bytes(content + b" ")
                            with self.assertRaises(ValueError):
                                module.check()
                            path.write_bytes(content)
                    with self.subTest(module=module.__name__, violation="capture SQL"), \
                            mock.patch.object(module, "capture_sql", return_value="SELECT 0\n"):
                        with self.assertRaises(ValueError):
                            module.check()


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The hashed source.tree= rule names every root and file SourceClosureIdentity.cmake hashes; merge tier.

CMake evaluates the closure; a missing cmake fails the test, as in test_receipt_source_closure.
"""

import fnmatch
import re
import subprocess
import tempfile
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
BACKEND = "backends/cudf"
CLOSURE = ROOT / BACKEND / "cmake/SourceClosureIdentity.cmake"
RULE_SITES = (
    ROOT / BACKEND / "BUILD_IDENTITY.md",
    ROOT / BACKEND / "cmake/GenerateBuildIdentity.cmake",
    ROOT / BACKEND / "src/identity.cpp",
    ROOT / "tools/generate_cugeo_geometry_cudf_identity_fixtures.py",
    ROOT / BACKEND / "tests/verify_identity_fixtures.py",
)
PRINT_INPUTS = """\
include("${CLOSURE}")
foreach(_input IN LISTS _cugeo_geometry_cudf_source_inputs)
  message("CLOSURE_INPUT ${_input}")
endforeach()
"""


def closure_files(closure, geometry, scratch):
    """Files, relative to the geometry root, that CMake feeds into the closure at `closure`."""
    script = Path(scratch) / "print_inputs.cmake"
    script.write_text(PRINT_INPUTS)
    result = subprocess.run(["cmake", f"-DCLOSURE={closure}", "-P", str(script)],
                            capture_output=True, text=True, timeout=120)
    if result.returncode:
        raise ValueError(f"cmake failed: {result.stderr}")
    prefix = f"{geometry}/"
    files = [line.removeprefix("CLOSURE_INPUT ").removeprefix(prefix)
             for line in result.stderr.splitlines() if line.startswith("CLOSURE_INPUT ")]
    if not files or any(Path(f).is_absolute() for f in files):
        raise ValueError(f"source closure inputs not derived: {files[:3]}")
    return files


def hashed_rule(text):
    """The source.tree= entries one definition site hashes, with string-literal splits joined."""
    match = re.search(r"source\.tree=((?:[^\\]|\\(?!n))*)\\n", text)
    if match is None:
        raise ValueError("no source.tree= rule")
    return re.sub(r'["\s]+', "", match[1]).split(",")


def covers(entry, file):
    return file == entry or file.startswith(f"{entry}/") or fnmatch.fnmatchcase(file, entry)


def rule_drift(files, rule):
    """Files no rule entry names, and rule entries that name no file."""
    return ([f for f in files if not any(covers(e, f) for e in rule)],
            [e for e in rule if not any(covers(e, f) for f in files)])


class SourceTreeRuleTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.scratch = Path(scratch.name)

    def test_every_definition_names_the_closure_inputs(self):
        files = closure_files(CLOSURE, ROOT, self.scratch)
        for site in RULE_SITES:
            with self.subTest(site=site.name):
                self.assertEqual(rule_drift(files, hashed_rule(site.read_text())), ([], []))

    def scratch_closure(self, edit, extra):
        """A scratch copy of the closure with `edit` applied to its text and `extra` files present."""
        geometry = self.scratch / "cugeo-geometry"
        cmake = geometry / BACKEND / "cmake/SourceClosureIdentity.cmake"
        cmake.parent.mkdir(parents=True)
        text = CLOSURE.read_text()
        marker = "list(FILTER"
        self.assertIn(marker, text)
        cmake.write_text(text.replace(marker, edit + marker, 1))
        for entry in (*hashed_rule(RULE_SITES[0].read_text()), *extra):
            path = geometry / entry.replace("*", "x")
            if not path.suffix:
                path = path / "source.txt"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("source\n")
        return cmake, geometry

    def drift(self, edit, extra=()):
        cmake, geometry = self.scratch_closure(edit, extra)
        return rule_drift(closure_files(cmake, geometry, self.scratch),
                          hashed_rule(RULE_SITES[0].read_text()))

    def test_unedited_scratch_closure_matches_the_rule(self):
        self.assertEqual(self.drift(""), ([], []))

    def test_closure_gain_with_inline_comment_parentheses_is_detected(self):
        edit = ('list(APPEND _cugeo_geometry_cudf_source_inputs # metadata (contract)\n'
                '     "${_semantic_workspace}/AGENTS.md")\n')
        self.assertEqual(self.drift(edit, ["AGENTS.md"]), (["AGENTS.md"], []))

    def test_closure_gain_by_prepend_is_detected(self):
        edit = 'list(PREPEND _cugeo_geometry_cudf_source_inputs "${_semantic_workspace}/AGENTS.md")\n'
        self.assertEqual(self.drift(edit, ["AGENTS.md"]), (["AGENTS.md"], []))

    def test_closure_loss_by_remove_item_is_detected(self):
        edit = 'list(REMOVE_ITEM _cugeo_geometry_cudf_source_inputs "${_semantic_workspace}/Cargo.lock")\n'
        self.assertEqual(self.drift(edit), ([], ["Cargo.lock"]))

    def test_unreadable_closure_fails_closed(self):
        broken = self.scratch / "broken.cmake"
        broken.write_text("message(FATAL_ERROR boom)\n")
        with self.assertRaises(ValueError):
            closure_files(broken, ROOT, self.scratch)
        empty = self.scratch / "empty.cmake"
        empty.write_text("set(_cugeo_geometry_cudf_source_inputs)\n")
        with self.assertRaises(ValueError):
            closure_files(empty, ROOT, self.scratch)


if __name__ == "__main__":
    unittest.main()

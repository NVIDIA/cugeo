# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of tools/upstream_names.py, the lint of upstream internal names in tracked text (U1), on a fixture git
repository and on this repository. The names under test are assembled from parts so that this file names none."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools/upstream_names.py"
sys.path.insert(0, str(ROOT / "tools"))
import oracle_manifest  # noqa: E402
import upstream_names  # noqa: E402

CLASS = "Edge" + "NodingBuilder"
IDENTIFIER = "k" + "Overlay" + "NG"
PREFIX = "LWGEOM" + "_dwithin"
STORED = "g" + "serialized v2 body as PostGIS stores the geometry"
MESSAGE = PREFIX + ": Operation on mixed SRID geometries (Point, 4326) != (Point, 3857)"


class UpstreamNamesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        self.write("docs/page.md", "The union follows the reference.\n")
        self.write("tests/io/oracle.json", json.dumps({"hand_built": "test", "sha256": {"stored.hpp": "0" * 64}}))

    def write(self, relative: str, text: str | bytes) -> None:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text if isinstance(text, bytes) else text.encode())
        subprocess.run(["git", "-C", str(self.root), "add", "-A"], check=True)

    def lint(self) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, str(TOOL), "--root", str(self.root)], capture_output=True, text=True,
                              timeout=60)

    def failure(self, *expected: str) -> None:
        done = self.lint()
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertEqual(done.stdout.splitlines(), list(expected))

    def passes(self) -> None:
        done = self.lint()
        self.assertEqual((done.returncode, done.stdout), (0, ""), done.stderr)

    def test_a_clean_tree_passes(self) -> None:
        self.passes()

    def test_an_upstream_class_name_fails(self) -> None:
        self.write("docs/page.md", f"Edges come in `{CLASS}` order.\n")
        self.failure(f"U1 docs/page.md:1: names {CLASS}; {upstream_names.FIX}")

    def test_an_identifier_carrying_an_upstream_name_fails(self) -> None:
        self.write("src/order.h", f"enum class Policy {{ {IDENTIFIER} }};\n")
        self.failure(f"U1 src/order.h:1: names {IDENTIFIER[1:]}; {upstream_names.FIX}")

    def test_stored_oracle_data_is_not_scanned(self) -> None:
        for name in ("cases.json", "cases.tsv", "cases.inc", "cases.bin"):
            self.write(f"tests/{name}", json.dumps({"note": CLASS}) if name.endswith(".json") else f"{CLASS}\n")
        self.passes()

    def test_a_provenance_string_of_stored_json_data_is_scanned(self) -> None:
        self.write("tests/fixture/expected.json", json.dumps({
            "rows_derivation": f"Area is bit for bit the reference's ({CLASS} over the hull ring).",
            "nested": [{"provenance": f"read through {IDENTIFIER[1:]}"}],
            "resolver_source": {"files": {"a.c": "0" * 64}, "source": f"{PREFIX}.c"},
            "note": CLASS, "stderr": f"{PREFIX}: failed"}, indent=1))
        done = self.lint()
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertEqual(done.stdout.splitlines(), [
            f"U1 tests/fixture/expected.json: /nested/0/provenance names {IDENTIFIER[1:]}; {upstream_names.FIX}",
            f"U1 tests/fixture/expected.json: /resolver_source/source names {PREFIX}; {upstream_names.FIX}",
            f"U1 tests/fixture/expected.json: /rows_derivation names {CLASS}; {upstream_names.FIX}"])

    def test_a_provenance_string_naming_no_internal_passes(self) -> None:
        self.write("tests/fixture/expected.json", json.dumps({"rows_derivation": "PostGIS ST_Area bit for bit"}))
        self.passes()

    def test_a_json_file_a_manifest_records_is_not_read_for_provenance(self) -> None:
        self.write("tests/io/stored.json", json.dumps({"source": CLASS}))
        self.write("tests/io/oracle.json", json.dumps({"sha256": {"stored.json": "0" * 64}}))
        self.passes()

    def test_an_allowed_message_passes_and_a_name_beside_it_fails(self) -> None:
        self.write("docs/page.md", f'The message is "{MESSAGE}".\n')
        self.passes()
        self.write("docs/page.md", f'The message is "{MESSAGE}" from {CLASS}.\n')
        self.failure(f"U1 docs/page.md:1: names {CLASS}; {upstream_names.FIX}")

    def test_mixed_srid_collect_diagnostic(self) -> None:
        prefix = "LWGEOM" + "_collect_garray"
        message = f'"{prefix}: Operation on mixed SRID geometries Point 3857 != 4326"'
        self.write("src/check.cpp", f'report({message});\nreport_mixed_srid("{prefix}");\n')
        self.passes()
        self.write("src/check.cpp", f'report({message}, {CLASS});\nuse({prefix});\n')
        self.failure(
            f"U1 src/check.cpp:1: names {CLASS}; {upstream_names.FIX}",
            f"U1 src/check.cpp:2: names {prefix}; {upstream_names.FIX}",
        )

    def test_the_prefix_without_its_message_fails(self) -> None:
        self.write("docs/page.md", f"Guards follow `{PREFIX}` per pair.\n")
        self.failure(f"U1 docs/page.md:1: names {PREFIX}; {upstream_names.FIX}")

    def test_a_file_a_manifest_records_is_stored_oracle_data(self) -> None:
        self.write("tests/io/stored.hpp", f"// {STORED}\n")
        self.passes()

    def test_the_same_text_in_a_file_no_manifest_records_fails(self) -> None:
        self.write("tests/io/stored.hpp", f"// {STORED}\n")
        self.write("docs/page.md", f"{STORED}\n")
        self.write("tests/io/other.hpp", f"// {STORED}\n")
        self.failure(*(f"U1 {path}:1: names {'g' + 'serialized'}; {upstream_names.FIX}"
                       for path in ("docs/page.md", "tests/io/other.hpp")))

    def test_a_tree_with_no_manifest_is_refused(self) -> None:
        (self.root / "tests/io/oracle.json").unlink()
        self.write("docs/page.md", "The union follows the reference.\n")
        done = self.lint()
        self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
        self.assertIn("no stored-oracle manifest was read", done.stderr)

    def test_the_tool_s_own_file_is_not_scanned_wherever_the_repository_tracks_it(self) -> None:
        self.write("tools/upstream_names.py", TOOL.read_text())
        self.write("tools/tracker_references.py", (ROOT / "tools/tracker_references.py").read_text())
        self.write("tools/oracle_manifest.py", (ROOT / "tools/oracle_manifest.py").read_text())
        self.write("tools/project_root.py", (ROOT / "tools/project_root.py").read_text())
        self.write("tests/fixtures/reference-environment.json", (ROOT / "tests/fixtures/reference-environment.json").read_text())
        copy = self.root / "tools/upstream_names.py"
        done = subprocess.run([sys.executable, str(copy), "--root", str(self.root)], capture_output=True, text=True,
                              timeout=60)
        self.assertEqual((done.returncode, done.stdout), (0, ""), done.stderr)
        self.write("docs/page.md", f"Edges come in `{CLASS}` order.\n")
        done = subprocess.run([sys.executable, str(copy), "--root", str(self.root)], capture_output=True, text=True,
                              timeout=60)
        self.assertEqual(done.stdout.splitlines(), [f"U1 docs/page.md:1: names {CLASS}; {upstream_names.FIX}"])

    def test_a_binary_file_is_not_read(self) -> None:
        self.write("lib/data.dat", b"\0\xff" + CLASS.encode())
        self.passes()

    def test_a_tree_without_a_text_file_to_scan_is_refused(self) -> None:
        shutil.rmtree(self.root / "docs")
        self.write("tests/cases.json", "{}\n")
        done = self.lint()
        self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
        self.assertIn("tracks no text file to scan", done.stderr)

    def test_this_repository_is_clean_and_every_allowed_string_occurs_in_it(self) -> None:
        top = upstream_names.top_level(ROOT)
        problems: list[str] = []
        upstream_names.upstream_names(ROOT, problems)
        self.assertEqual(problems, [])
        unused = set(upstream_names.ALLOWED)
        sealed = {(ROOT.relative_to(top) / file).as_posix() for file in oracle_manifest.sealed_files(ROOT)}
        own = upstream_names.own_path(top)
        for mode, path in upstream_names.tracked(top):
            if mode == upstream_names.GITLINK or path == own or path in sealed \
                    or path.endswith(upstream_names.DATA_SUFFIXES):
                continue
            try:
                text = upstream_names.content(top, mode, path).decode("utf-8")
            except UnicodeDecodeError:  # fail-open-ok: a file that is not UTF-8 text is binary data
                continue
            unused -= {entry for entry in unused if entry in text}
        self.assertEqual(unused, set())

if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of the repository root's tools/spdx_headers.py: which tracked files `check` fails and how, where `fix`
puts the header, that a second `fix` changes nothing, and the pre-commit step `fix --staged`.

Each case builds a small git repository and runs the tool's `main` on it, so the expected lines and exit statuses
are the module docstring's contract, not the tool's own functions.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPOSITORY = Path(__file__).resolve().parents[3]
GIT_ENV = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@example.com", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
COPYRIGHT = "SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved."
LICENSE = "SPDX-License-Identifier: Apache-2.0"


def load():
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("spdx_headers", REPOSITORY / "tools/spdx_headers.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TOOL = load()
POLICY = TOOL.EXCLUDED


def headed(prefix: str, body: str = "") -> str:
    return f"{prefix}{COPYRIGHT}\n{prefix}{LICENSE}\n{body}"


class RepositoryCase(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.git("init", "-q")
        excluded = mock.patch.object(TOOL, "EXCLUDED", ())
        excluded.start()
        self.addCleanup(excluded.stop)

    def git(self, *arguments: str) -> str:
        done = subprocess.run(["git", "-C", str(self.root), *arguments], capture_output=True, text=True,
                              env={**os.environ, **GIT_ENV}, check=False)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        return done.stdout

    def write(self, path: str, text: str | bytes, add: bool = True) -> None:
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(text if isinstance(text, bytes) else text.encode())
        if add:
            self.git("add", "--", path)

    def read(self, path: str) -> str:
        return (self.root / path).read_bytes().decode()

    def run_tool(self, *arguments: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), mock.patch.dict(os.environ, GIT_ENV):
            code = TOOL.main([*arguments[:1], "--root", str(self.root), *arguments[1:]])
        return code, out.getvalue(), err.getvalue()

    def check(self) -> tuple[int, list[str]]:
        code, out, _ = self.run_tool("check")
        return code, [line for line in out.splitlines() if not line.startswith("spdx_headers:")]


class CheckTests(RepositoryCase):
    def test_a_headed_file_of_each_syntax_passes(self) -> None:
        self.write("a.rs", headed("// ", "//! doc\n"))
        self.write("b.py", "#!/usr/bin/env python3\n" + headed("# ", '"""doc"""\n'))
        self.write("c.sql", headed("-- ", "SELECT 1;\n"))
        self.write("d.h", "/*\n * " + COPYRIGHT + "\n * " + LICENSE + "\n */\n")
        self.write("e.xml", '<?xml version="1.0"?>\n<!--\n' + COPYRIGHT + "\n" + LICENSE + "\n-->\n<a/>\n")
        self.write("CMakeLists.txt", headed("# ", "project(x)\n"))
        self.write("t.h.in", headed("// ", "#define X\n"))
        self.write("upstream.sql", "-- SPDX-FileCopyrightText: Copyright 2025-2026 The Apache Software Foundation\n"
                   + headed("-- ", "SELECT 1;\n"))
        code, lines = self.check()
        self.assertEqual((code, lines), (0, []))

    def test_a_missing_header_is_listed_by_path_and_exits_one(self) -> None:
        self.write("ok.rs", headed("// "))
        self.write("src/bad.rs", "fn main() {}\n")
        self.write("src/bad.py", "print(1)\n")
        code, lines = self.check()
        self.assertEqual(code, 1)
        self.assertEqual(lines, ["src/bad.py: missing", "src/bad.rs: missing"])

    def test_each_malformed_header_is_listed_as_malformed(self) -> None:
        other_year = COPYRIGHT.replace("2026", "2025")
        cases = {
            "year.rs": f"// {other_year}\n// {LICENSE}\n",
            "self_range.rs": f"// {COPYRIGHT.replace('(c) 2026', '(c) 2026-2026')}\n// {LICENSE}\n",
            "holder.rs": f"// {COPYRIGHT.replace('NVIDIA', 'ACME')}\n// {LICENSE}\n",
            "copyright_only.rs": f"// {COPYRIGHT}\n",
            "license_only.rs": f"// {LICENSE}\n",
            "license.rs": f"// {COPYRIGHT}\n// {LICENSE} AND MIT\n",
            "apart.rs": f"// {COPYRIGHT}\n// other\n// {LICENSE}\n",
            "reversed.rs": f"// {LICENSE}\n// {COPYRIGHT}\n",
            "third_party.rs": "// SPDX-FileCopyrightText: Copyright The Apache Software Foundation\n"
                              f"// {LICENSE}\n",
        }
        for name, text in cases.items():
            self.write(name, text)
        code, lines = self.check()
        self.assertEqual(code, 1)
        self.assertEqual(sorted(line.split(":")[0] for line in lines), sorted(cases))
        self.assertTrue(all(": malformed: " in line for line in lines), lines)

    def test_a_first_year_range_before_2026_passes(self) -> None:
        self.write("a.rs", f"// {COPYRIGHT.replace('(c) 2026', '(c) 2023-2026')}\n// {LICENSE}\n")
        self.assertEqual(self.check(), (0, []))

    def test_the_header_lines_must_be_comments_of_the_files_syntax(self) -> None:
        self.write("a.py", f'"""\n{COPYRIGHT}\n{LICENSE}\n"""\n')
        self.write("b.py", f"// {COPYRIGHT}\n// {LICENSE}\n")
        self.write("c.xml", f"<a/>\n{COPYRIGHT}\n{LICENSE}\n")
        code, lines = self.check()
        self.assertEqual(code, 1)
        self.assertEqual(sorted(line.split(":")[0] for line in lines), ["a.py", "b.py", "c.xml"])

    def test_a_file_with_no_comment_syntax_fails_until_mapped_or_excluded(self) -> None:
        self.write("a.rs", headed("// "))
        self.write("odd.zzz", "data\n")
        code, lines = self.check()
        self.assertEqual((code, [line.split(":")[0] for line in lines]), (1, ["odd.zzz"]))
        self.assertIn("unmapped", lines[0])
        with mock.patch.object(TOOL, "EXCLUDED", (("odd.zzz", "a test input"),)):
            self.assertEqual(self.check(), (0, []))

    def test_data_documentation_lock_and_license_files_are_out_of_scope(self) -> None:
        self.write("a.rs", headed("// "))
        for name in ("README.md", "d.json", "Cargo.lock", "t.tsv", "LICENSE", "LICENSE-Boost", "ERFA-LICENSE",
                     "NOTICE", "build-requirements.in.json", ".python-version", "a.sources", "x.patch"):
            self.write(name, "no header\n")
        self.assertEqual(self.check(), (0, []))

    def test_yaml_txt_ignore_and_attribute_files_pass_with_or_without_a_header_and_fix_adds_none(self) -> None:
        bare = ("a/ci.yml", "b/openai.yaml", ".gitignore", "p/.gitattributes", "config/production-build.txt",
                "tools/requirements.txt", "lib/tests/snapshots/symbols.txt")
        headed_names = ("c/.github/workflows/docs.yml", "q/.gitignore", "cmake/cpu-sources.txt")
        self.write("a.rs", headed("// "))
        for name in bare:
            self.write(name, "key: value\n")
        for name in headed_names:
            self.write(name, headed("# ", "\nkey: value\n"))
        self.assertEqual(self.check(), (0, []))
        code, out, err = self.run_tool("fix")
        self.assertEqual((code, out, err), (0, "", ""))
        for name in bare:
            with self.subTest(name):
                self.assertEqual(self.read(name), "key: value\n")
        code, out, err = self.run_tool("fix", "a/ci.yml", "config/production-build.txt")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("a/ci.yml: out-of-scope", err)
        self.assertIn("config/production-build.txt: out-of-scope", err)
        self.assertEqual(self.read("a/ci.yml"), "key: value\n")

    def test_cmakelists_and_the_requirement_input_need_the_header_and_fix_adds_it(self) -> None:
        names = ("lib/tests/CMakeLists.txt", "tools/build-requirements.in")
        for name in names:
            self.write(name, "x\n")
        code, lines = self.check()
        self.assertEqual((code, sorted(lines)), (1, sorted(f"{name}: missing" for name in names)))
        code, _, err = self.run_tool("fix")
        self.assertEqual((code, err), (0, ""))
        for name in names:
            with self.subTest(name):
                self.assertEqual(self.read(name), headed("# ", "\nx\n"))
        self.assertEqual(self.check(), (0, []))

    def test_a_binary_file_of_any_suffix_is_out_of_scope_and_a_text_file_of_an_unknown_one_is_not(self) -> None:
        self.write("a.rs", headed("// "))
        for name in ("x.gpkg", "y.npz", "z.newbinary", "noextension"):
            self.write(name, b"\x00\x01binary\x00\xff")
        self.assertEqual(self.check(), (0, []))
        self.write("odd.newtext", "text\n")
        code, lines = self.check()
        self.assertEqual((code, [line.split(":")[0] for line in lines]), (1, ["odd.newtext"]))
        self.assertIn("unmapped", lines[0])
        code, out, err = self.run_tool("fix", "x.gpkg")
        self.assertEqual(code, 1)
        self.assertIn("x.gpkg: out-of-scope", err)

    def test_a_tracked_sqlite_geopackage_is_out_of_scope_and_stays_byte_identical(self) -> None:
        database = self.root / "tests" / "fixtures" / "geopackage" / "wide.gpkg"
        database.parent.mkdir(parents=True)
        with contextlib.closing(sqlite3.connect(database)) as connection:
            connection.execute("PRAGMA application_id = 1196444487")
            connection.execute("CREATE TABLE gpkg_contents (table_name TEXT, data_type TEXT)")
            connection.execute("INSERT INTO gpkg_contents VALUES ('wide', 'features')")
            connection.commit()
        before = hashlib.sha256(database.read_bytes()).hexdigest()
        self.assertTrue(database.read_bytes().startswith(b"SQLite format 3\x00"))
        self.git("add", "--", "tests/fixtures/geopackage/wide.gpkg")
        self.write("a.rs", headed("// "))
        self.assertEqual(self.check(), (0, []))
        code, _, _ = self.run_tool("fix")
        self.assertEqual(code, 0)
        self.assertEqual(hashlib.sha256(database.read_bytes()).hexdigest(), before)
        self.write("unheaded.rs", "fn main() {}\n")
        code, lines = self.check()
        self.assertEqual((code, [line.split(":")[0] for line in lines]), (1, ["unheaded.rs"]))
        self.assertIn("missing", lines[0])

    def test_an_excluded_path_or_glob_passes_and_a_stale_entry_fails(self) -> None:
        self.write("a.rs", headed("// "))
        self.write("vendor/x.rs", "fn x() {}\n")
        self.write("vendor/deep/y.c", "int y;\n")
        entries = (("vendor/*", "upstream notices"),)
        with mock.patch.object(TOOL, "EXCLUDED", entries):
            self.assertEqual(self.check(), (0, []))
        with mock.patch.object(TOOL, "EXCLUDED", (*entries, ("gone/*", "removed"))):
            code, lines = self.check()
            self.assertEqual((code, lines), (1, ["gone/*: stale: an EXCLUDED entry that matches no tracked file"]))

    def test_a_file_a_manifest_pins_by_sha256_needs_no_header(self) -> None:
        self.write("fixture/manifest.json", json.dumps({"sha256": {"case.sql": "0" * 64}}))
        self.write("fixture/case.sql", "SELECT 1;\n")
        self.write("fixture/other.sql", "SELECT 2;\n")
        self.write("pinned.sql", "SELECT 3;\n")
        code, lines = self.check()
        self.assertEqual((code, lines), (1, ["fixture/other.sql: missing", "pinned.sql: missing"]))

    def test_reference_defect_sql_identities_seal_only_matching_inputs(self) -> None:
        self.write("anchor.py", headed("# "))
        query, ref = "SELECT 1;\r\n", "SELECT 2;\n"
        digest = lambda text: hashlib.sha256(text.replace("\r\n", "\n").encode()).hexdigest()
        record = {"format": "spatialbench-reference-defect", "sql_sha256": digest(query),
                  "ref_sql_sha256": digest(ref)}
        for directory in ("one/renamed", "another/place"):
            self.write(f"{directory}/query.sql", query)
            self.write(f"{directory}/ref.sql", ref)
            self.write(f"{directory}/record.json", json.dumps(record))
        self.write("ordinary.sql", "SELECT 3;\n")
        self.assertEqual(self.check(), (1, ["ordinary.sql: missing"]))
        before = {p: (self.root / p).read_bytes() for p in (
            "one/renamed/query.sql", "one/renamed/ref.sql", "another/place/query.sql", "another/place/ref.sql")}
        self.assertEqual(self.run_tool("fix"), (0, "fixed ordinary.sql\n", ""))
        self.assertEqual({p: (self.root / p).read_bytes() for p in before}, before)
        self.assertEqual(self.check(), (0, []))

    def test_reference_defect_fallback_and_invalid_identities(self) -> None:
        self.write("anchor.py", headed("# "))
        query = "SELECT 1;\n"
        pin = hashlib.sha256(query.encode()).hexdigest()
        valid = {"format": "spatialbench-reference-defect", "sql_sha256": pin, "ref_sql_sha256": pin}
        self.write("valid/query.sql", query)
        self.write("valid/record.json", json.dumps(valid))
        cases = {
            "unknown": {**valid, "format": "unknown"},
            "missing_query_pin": {"format": valid["format"], "ref_sql_sha256": pin},
            "missing_ref_pin": {"format": valid["format"], "sql_sha256": pin},
            "wrong_query": {**valid, "sql_sha256": "0" * 64},
            "wrong_ref": {**valid, "ref_sql_sha256": "0" * 64},
            "malformed_pin": {**valid, "sql_sha256": [pin]},
        }
        for name, record in cases.items():
            self.write(f"{name}/query.sql", query)
            self.write(f"{name}/record.json", json.dumps(record))
        self.write("broken/query.sql", query)
        self.write("broken/record.json", "{")
        self.write("missing_query/ref.sql", query)
        self.write("missing_query/record.json", json.dumps(valid))
        self.assertEqual(self.check(), (1, sorted([f"{name}/query.sql: missing" for name in
                         ("broken", "malformed_pin", "missing_query_pin", "missing_ref_pin", "unknown", "wrong_query", "wrong_ref")]
                         + ["missing_query/ref.sql: missing"])))

    def test_reference_defect_unreadable_sql_does_not_seal_inputs(self) -> None:
        self.write("anchor.py", headed("# "))
        query, ref = "SELECT 1;\n", "SELECT 2;\n"
        record = {"format": "spatialbench-reference-defect",
                  "sql_sha256": hashlib.sha256(query.encode()).hexdigest(),
                  "ref_sql_sha256": hashlib.sha256(ref.encode()).hexdigest()}
        self.write("case/query.sql", query)
        self.write("case/ref.sql", ref)
        self.write("case/record.json", json.dumps(record))
        self.assertEqual(self.check(), (0, []))
        read_text = Path.read_text
        for name in ("query.sql", "ref.sql"):
            with self.subTest(error="read", name=name):
                def fail_read(path, *args, **kwargs):
                    if path == self.root / "case" / name:
                        raise OSError("read failed")
                    return read_text(path, *args, **kwargs)
                with mock.patch.object(Path, "read_text", fail_read):
                    self.assertEqual(self.check(), (1, ["case/query.sql: missing", "case/ref.sql: missing"]))
            with self.subTest(error="decode", name=name):
                self.write(f"case/{name}", b"\xff\n")
                code, lines = self.check()
                self.assertEqual(code, 1)
                self.assertEqual(len(lines), 2)
                self.assertIn(f"case/{name}: unreadable", "\n".join(lines))
                other = "ref.sql" if name == "query.sql" else "query.sql"
                self.assertIn(f"case/{other}: missing", lines)
                self.write(f"case/{name}", query if name == "query.sql" else ref)
            self.assertEqual(self.check(), (0, []))

    def test_a_check_that_compared_nothing_fails(self) -> None:
        self.write("README.md", "docs\n")
        code, _, err = self.run_tool("check")
        self.assertEqual(code, 2)
        self.assertIn("nothing was checked", err)

    def test_a_symlink_and_an_untracked_file_are_not_checked(self) -> None:
        self.write("a.rs", headed("// "))
        (self.root / "link.rs").symlink_to("a.rs")
        self.git("add", "link.rs")
        self.write("untracked.rs", "fn x() {}\n", add=False)
        self.assertEqual(self.check(), (0, []))

    def test_a_tracked_file_that_is_not_utf8_text_fails_as_unreadable(self) -> None:
        self.write("a.rs", headed("// "))
        self.write("b.rs", b"\xff\xfe\n")
        code, lines = self.check()
        self.assertEqual(code, 1)
        self.assertIn("b.rs: unreadable", lines[0])


class FixTests(RepositoryCase):
    PLACEMENTS = {
        "shebang.py": ("#!/usr/bin/env python3\nprint(1)\n", "#!/usr/bin/env python3\n" + headed("# ", "\nprint(1)\n")),
        "encoding.py": ("# -*- coding: latin-1 -*-\nx = 1\n", "# -*- coding: latin-1 -*-\n" + headed("# ", "\nx = 1\n")),
        "both.py": ("#!/usr/bin/python\n# coding: utf-8\nx = 1\n",
                    "#!/usr/bin/python\n# coding: utf-8\n" + headed("# ", "\nx = 1\n")),
        "docstring.py": ('"""doc"""\nx = 1\n', headed("# ", '\n"""doc"""\nx = 1\n')),
        "future.py": ("from __future__ import annotations\n", headed("# ", "\nfrom __future__ import annotations\n")),
        "attrs.rs": ("#![deny(missing_docs)]\n//! doc\nfn x() {}\n", headed("// ", "\n#![deny(missing_docs)]\n//! doc\nfn x() {}\n")),
        "docs.rs": ("//! module doc\nfn x() {}\n", headed("// ", "\n//! module doc\nfn x() {}\n")),
        "script.rs": ("#!/usr/bin/env -S cargo +nightly -Zscript\nfn main() {}\n",
                      "#!/usr/bin/env -S cargo +nightly -Zscript\n" + headed("// ", "\nfn main() {}\n")),
        "run.sh": ("#!/bin/sh\nset -e\n", "#!/bin/sh\n" + headed("# ", "\nset -e\n")),
        "q.sql": ("SELECT 1;\n", headed("-- ", "\nSELECT 1;\n")),
        "k.cu": ("#pragma once\n", headed("// ", "\n#pragma once\n")),
        "s.css": ("a { }\n", "/*\n * " + COPYRIGHT + "\n * " + LICENSE + "\n */\n\na { }\n"),
        "d.xml": ('<?xml version="1.0"?>\n<a/>\n',
                  '<?xml version="1.0"?>\n<!--\n' + COPYRIGHT + "\n" + LICENSE + "\n-->\n\n<a/>\n"),
        "p.html": ("<!doctype html>\n<p>x</p>\n", "<!doctype html>\n<!--\n" + COPYRIGHT + "\n" + LICENSE + "\n-->\n\n<p>x</p>\n"),
        "Dockerfile": ("# syntax=docker/dockerfile:1\nFROM scratch\n",
                       "# syntax=docker/dockerfile:1\n" + headed("# ", "\nFROM scratch\n")),
        "plain/CMakeLists.txt": ("project(x)\n", headed("# ", "\nproject(x)\n")),
        "after_blank.rs": ("\nfn x() {}\n", headed("// ", "\nfn x() {}\n")),
        "no_newline.rs": ("fn x() {}", headed("// ", "\nfn x() {}")),
        "empty.rs": ("", headed("// ")),
        "shebang_only.sh": ("#!/bin/sh", "#!/bin/sh\n" + headed("# ")),
    }

    def test_fix_places_the_header_after_what_must_stay_first(self) -> None:
        for name, (before, _) in self.PLACEMENTS.items():
            self.write(name, before)
        code, out, err = self.run_tool("fix")
        self.assertEqual((code, err), (0, ""), out)
        self.assertEqual(sorted(out.split("fixed ")[1:]), sorted(f"{name}\n" for name in self.PLACEMENTS))
        for name, (_, after) in self.PLACEMENTS.items():
            with self.subTest(name):
                self.assertEqual(self.read(name), after)
        self.assertEqual(self.check(), (0, []))

    def test_a_second_fix_changes_nothing(self) -> None:
        for name, (before, _) in self.PLACEMENTS.items():
            self.write(name, before)
        self.run_tool("fix")
        first = {name: self.read(name) for name in self.PLACEMENTS}
        code, out, err = self.run_tool("fix")
        self.assertEqual((code, out, err), (0, "", ""))
        self.assertEqual({name: self.read(name) for name in self.PLACEMENTS}, first)

    def test_fix_keeps_crlf_line_endings(self) -> None:
        self.write("a.py", b"#!/usr/bin/env python3\r\nx = 1\r\n")
        self.run_tool("fix")
        self.assertEqual(self.read("a.py"), f"#!/usr/bin/env python3\r\n# {COPYRIGHT}\r\n# {LICENSE}\r\n\r\nx = 1\r\n")

    def test_fix_leaves_a_malformed_header_and_an_unmapped_file_and_exits_one(self) -> None:
        bad = f"// {COPYRIGHT.replace('2026', '2025')}\n// {LICENSE}\nfn x() {{}}\n"
        self.write("bad.rs", bad)
        self.write("odd.zzz", "data\n")
        self.write("new.rs", "fn y() {}\n")
        code, out, err = self.run_tool("fix")
        self.assertEqual(code, 1)
        self.assertEqual(out, "fixed new.rs\n")
        self.assertEqual(self.read("bad.rs"), bad)
        self.assertEqual(self.read("odd.zzz"), "data\n")
        self.assertIn("bad.rs: malformed", err)
        self.assertIn("odd.zzz: unmapped", err)

    def test_fix_with_paths_fixes_only_those_and_refuses_a_path_it_cannot(self) -> None:
        self.write("a.rs", "fn a() {}\n")
        self.write("b.rs", "fn b() {}\n")
        self.write("README.md", "docs\n")
        code, out, err = self.run_tool("fix", "a.rs", "README.md", "missing.rs")
        self.assertEqual(code, 1)
        self.assertEqual(out, "fixed a.rs\n")
        self.assertEqual(self.read("b.rs"), "fn b() {}\n")
        self.assertIn("README.md: out-of-scope", err)
        self.assertIn("missing.rs: untracked", err)

    def test_fix_writes_the_header_a_check_then_accepts_for_an_excluded_path_never(self) -> None:
        self.write("vendor/x.rs", "fn x() {}\n")
        with mock.patch.object(TOOL, "EXCLUDED", (("vendor/*", "upstream"),)):
            code, out, err = self.run_tool("fix", "vendor/x.rs")
        self.assertEqual((code, out), (1, ""))
        self.assertEqual(self.read("vendor/x.rs"), "fn x() {}\n")


class StagedFixTests(RepositoryCase):
    def commit(self) -> None:
        self.git("commit", "-q", "-m", "base")

    def test_a_staged_file_gets_the_header_and_the_fix_is_staged(self) -> None:
        self.write("old.rs", headed("// "))
        self.commit()
        self.write("new.rs", "fn x() {}\n")
        code, out, err = self.run_tool("fix", "--staged")
        self.assertEqual((code, out, err), (0, "fixed new.rs\n", ""))
        self.assertEqual(self.git("diff", "--name-only"), "")
        self.assertEqual(self.git("show", ":new.rs"), headed("// ", "\nfn x() {}\n"))

    def test_only_staged_files_are_fixed(self) -> None:
        self.write("a.rs", "fn a() {}\n")
        self.commit()
        self.write("b.rs", "fn b() {}\n")
        self.write("c.rs", "fn c() {}\n", add=False)
        code, out, _ = self.run_tool("fix", "--staged")
        self.assertEqual((code, out), (0, "fixed b.rs\n"))
        self.assertEqual(self.read("a.rs"), "fn a() {}\n")
        self.assertEqual(self.read("c.rs"), "fn c() {}\n")

    def test_a_staged_file_with_unstaged_changes_fails_the_commit_and_is_not_touched(self) -> None:
        self.write("a.rs", "fn a() {}\n")
        self.write("b.rs", "fn b() {}\n")
        self.commit()
        self.write("a.rs", "fn a() { 1; }\n")
        self.write("a.rs", "fn a() { 2; }\n", add=False)
        self.write("b.rs", "fn b() { 1; }\n")
        code, out, err = self.run_tool("fix", "--staged")
        self.assertEqual((code, out), (1, "fixed b.rs\n"))
        self.assertIn("a.rs: unstaged", err)
        self.assertIn("uv run tools/spdx_headers.py fix a.rs", err)
        self.assertEqual(self.read("a.rs"), "fn a() { 2; }\n")
        self.assertEqual(self.git("show", ":a.rs"), "fn a() { 1; }\n")

    def test_a_staged_yaml_txt_ignore_or_attribute_file_is_left_alone(self) -> None:
        self.write("a.rs", headed("// "))
        self.commit()
        names = ("ci.yml", "config/production-build.txt", "d/.gitignore", "d/.gitattributes")
        for name in names:
            self.write(name, "x\n")
        code, out, err = self.run_tool("fix", "--staged")
        self.assertEqual((code, out, err), (0, "", ""))
        for name in names:
            with self.subTest(name):
                self.assertEqual(self.git("show", f":{name}"), "x\n")

    def test_a_staged_file_that_already_passes_or_is_out_of_scope_is_left_alone(self) -> None:
        self.write("a.rs", headed("// "))
        self.write("notes.md", "docs\n")
        code, out, err = self.run_tool("fix", "--staged")
        self.assertEqual((code, out, err), (0, "", ""))

    def test_a_staged_malformed_header_fails_and_is_not_rewritten(self) -> None:
        text = f"// {COPYRIGHT.replace('2026', '2025')}\n// {LICENSE}\n"
        self.write("a.rs", text)
        code, _, err = self.run_tool("fix", "--staged")
        self.assertEqual(code, 1)
        self.assertIn("a.rs: malformed", err)
        self.assertEqual(self.read("a.rs"), text)

    def test_paths_with_staged_are_a_usage_error(self) -> None:
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.run_tool("fix", "--staged", "a.rs")


if __name__ == "__main__":
    unittest.main()


class PolicyTests(RepositoryCase):
    """The repository's own policy: `IN_SCOPE` fails headerless, so restoring an exclusion of one fails;
    `OUT_OF_SCOPE` (YAML, `.txt`, ignore and attribute files) and `EXCLUDED` pass headerless."""

    IN_SCOPE = (
        "cugeo-geometry/tools/pylibcudf/build-requirements.in",
        "cugeo-geometry/backends/cudf/CMakeLists.txt",
        "cugeo-geometry/tools/ci_image/Dockerfile",
        "cugeo-geometry/tools/ci_image/install-base.sh",
        "cugeo-geometry/tools/pylibcudf/build.py",
        "cugeo-geometry/tools/pylibcudf/pyproject.toml",
        "cugeo-geometry/tools/spatialbench_generalization/sedona-env/pyproject.toml",
        "cugeo-geometry/pyproject.toml",
        "cugeo-geometry/rust-toolchain.toml",
        "cugeo-geometry/crates/execution/tests/fixtures/spatialbench-q4/q4.sql",
        "cugeo-geometry/crates/execution/tests/fixtures/spatialbench-q11/q11.sql",
        "cugeo-geometry/crates/cases/tests/fixtures/admission_probes/spatialbench-q4.sql",
        "cugeo-geometry/crates/cases/tests/fixtures/admission_probes/spatialbench-q11.sql",
        "cugeo-geometry/tools/spatialbench_generalization/cases/canonical/q4/query.sql",
        "cugeo-geometry/tools/spatialbench_generalization/cases/canonical/q11/query.sql",
    )
    OUT_OF_SCOPE = (
        ".github/workflows/docs.yml",
        ".github/other.yml",
        "cugeo-geometry/tools/ci_image/raster-reference-requirements.txt",
        "cugeo-geometry/tools/pylibcudf/build-requirements.txt",
        "cugeo-geometry/backends/cudf/cmake/cpu-admission-sources.txt",
        "cugeo-raster/config/production-build.txt",
        "cugeo-raster/tests/data/sentinel2_safe/.gitattributes",
        "cugeo-geometry/.gitignore",
    )
    EXCLUDED = (
        "cugeo-geometry/crates/execution/tests/fixtures/spatialbench-q1/q1.sql",
        "cugeo-geometry/crates/execution/tests/fixtures/spatialbench-q12/q12.sql",
        "cugeo-geometry/crates/cases/tests/fixtures/admission_probes/spatialbench-q9.sql",
        "cugeo-geometry/tools/spatialbench_generalization/cases/canonical/q10/query.sql",
    )

    def test_build_inputs_and_unpinned_spatialbench_copies_need_the_header_under_the_real_policy(
            self) -> None:
        for name in (*self.IN_SCOPE, *self.OUT_OF_SCOPE, *self.EXCLUDED):
            self.write(name, "x = 1\n")
        with mock.patch.object(TOOL, "EXCLUDED", POLICY):
            code, lines = self.check()
        self.assertEqual(code, 1)
        self.assertEqual(sorted(line for line in lines if ": stale: " not in line),
                         sorted(f"{name}: missing" for name in self.IN_SCOPE))

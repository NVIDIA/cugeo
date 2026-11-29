# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of tools/tracker_references.py, the lint of links to the issue tracker (T1) and bare #IID references (T2),
on a fixture git repository."""

from __future__ import annotations

import contextlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools/tracker_references.py"
sys.path.insert(0, str(ROOT / "tools"))
import tracker_references as tracker  # noqa: E402
HOST = "tracker.example"
PROJECT = {"project_id": 101, "project_path": "group/project"}
CONFIG = {"host": HOST, "projects": {"default": PROJECT,
          "alias": {"project_id": 101, "project_path": "old/group/project"},
          "external": {"project_id": 202, "project_path": "other/project"}}}
ISSUE_LINK = f"https://{HOST}/group/project/-/issues/12"
H = "#"
BARE = H + "12"
MESSAGE = "a bare #IID reference; state the gap or reason instead, write a colour as rgb(), or give an anchor a name"


class TrackerReferencesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        self.write(".gitlab/issues.json", json.dumps(CONFIG))
        self.write("docs/page.md", "The reader does not exist.\n")

    def write(self, relative: str, text: str | bytes) -> None:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(text, bytes):
            path.write_bytes(text)
        else:
            path.write_text(text)
        subprocess.run(["git", "-C", str(self.root), "add", "-A"], check=True)

    def lint(self, root: Path | None = None, *, timeout: int = 60) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, str(TOOL), "--root", str(root or self.root)], capture_output=True,
                              text=True, timeout=timeout)

    def failure(self, *expected: str) -> None:
        done = self.lint()
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertEqual(done.stdout.splitlines(), list(expected))

    def test_a_clean_tree_passes(self) -> None:
        done = self.lint()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(done.stdout, "")

    def test_long_uri_free_text_passes(self) -> None:
        """Non-hex letters contain neither the URI grammar's // delimiter nor T1/T2 tokens."""
        self.write("docs/page.md", "Z" * 500_000 + "\n")
        self.write("lib/data.bin", b"\0\xff" + b"Z" * 500_000 + b"\n")
        done = self.lint(timeout=10)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(done.stdout, "")

    def test_references_after_long_uri_free_text_fail(self) -> None:
        """Without URI spans, qualified and scheme-free host references are T1; a spaced hash ID is T2."""
        cases = (("group/project%12", "T1"),
                 (f"{HOST}/group/project/-/issues/12", "T1"),
                 (BARE, "T2"))
        for suffix, rule in cases:
            with self.subTest(suffix=suffix):
                text = "Z" * 500_000 + " " + suffix + "\n"
                self.write("docs/page.md", text)
                self.write("lib/data.bin", b"\0\xff" + text.encode())
                done = self.lint(timeout=10)
                self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
                expected = ([f"T1 {path}:1: links to the issue tracker; state the gap or reason itself"
                             for path in ("docs/page.md", "lib/data.bin")] if rule == "T1" else
                            [f"T2 docs/page.md:1: {MESSAGE}"])
                self.assertEqual(done.stdout.splitlines(), expected)

    def test_a_tracker_link_fails(self) -> None:
        self.write("docs/page.md", f"The reader does not exist\n([{BARE[1:]}]({ISSUE_LINK})).\n")
        self.failure("T1 docs/page.md:2: links to the issue tracker; state the gap or reason itself")

    def test_external_provenance_and_exact_project_boundaries_pass(self) -> None:
        urls = (
            f"https://{HOST}/other/source",
            f"https://{HOST}/other/project/-/issues/12",
            f"https://{HOST}/group/project-extra/-/issues/12",
            f"https://{HOST}/group/project/subproject/-/merge_requests/12",
            f"https://{HOST}/group/project/-/blob/main/file.py",
            f"https://{HOST}/group/project/-/tree/main",
            f"https://{HOST}/group/project/-/issues_extra/12",
            f"https://{HOST}/group/project/-/blob/main/issues.json",
            f"https://{HOST}/group/project/-/tree/main/issues.json",
            f"https://{HOST}/group/project/-/blob/main/merge_requests.atom",
            f"https://{HOST}/group/project/-/blob/main/issues.ics",
            f"https://{HOST}/other/project/-/milestones.json",
            f"https://{HOST}/group/project/-/issues.jsonl",
            f"https://{HOST}/group/project/-/issues.atomized",
            f"https://{HOST}/group/project/-/issues-atom",
            f"https://{HOST}/group/project/-/issues.ics-extra",
            f"https://{HOST}/group/project",
            f"https://{HOST}/api/v4/projects/202/issues/12",
            f"https://{HOST}/api/v4/projects/1010/issues/12",
            f"https://{HOST}.external/group/project/-/issues/12",
            f"https://external.{HOST}/group/project/-/issues/12",
            f"https://external.example/{HOST}/group/project/-/issues/12",
            f"https://{HOST}@external.example/group/project/-/issues/12",
            "https://external.example/group/project/-/issues/12",
            "other/project" + H + "12",
        )
        for url in urls:
            with self.subTest(url=url):
                self.write("lib/provenance.json", json.dumps({"repository": url}))
                self.write("lib/data.bin", b"\0\xff" + url.encode() + b"\n")
                done = self.lint()
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
                self.assertEqual(done.stdout, "")

    def test_project_tracker_routes_and_configured_aliases_fail_in_text_and_binary(self) -> None:
        bases = (f"https://{HOST}/group/project/-", f"http://{HOST}/group/project",
                 f"https://{HOST}:443/group/project/-", f"http://{HOST}:80/group/project/-",
                 f"//{HOST}/old/group/project/-", f"https://{HOST.upper()}/GROUP/PROJECT/-",
                 f"https://{HOST}/api/v4/projects/101",
                 f"https://{HOST}/api/v4/projects/group%2Fproject",
                 f"https://{HOST}/api/v4/projects/old%2fgroup%2fproject")
        for base in bases:
            for kind in ("issues", "merge_requests", "milestones"):
                for suffix in ("", "/12", "/12?view=all", "/12" + H + "note_34"):
                    with self.subTest(base=base, kind=kind, suffix=suffix):
                        url = f"{base}/{kind}{suffix}"
                        self.write("lib/provenance.json", json.dumps({"source": url}))
                        self.write("lib/data.bin", b"\0\xff\n" + url.encode() + b"\n")
                        self.failure("T1 lib/data.bin:2: links to the issue tracker; state the gap or reason itself",
                                     "T1 lib/provenance.json:1: links to the issue tracker; state the gap or reason itself")

    def test_formatted_tracker_resources_fail_in_text_and_binary(self) -> None:
        bases = (f"https://{HOST}/group/project/-", f"//{HOST}/old/group/project/-",
                 f"https://{HOST}/api/v4/projects/101",
                 f"https://{HOST}/api/v4/projects/group%2Fproject",
                 f"https://{HOST}/api/v4/projects/old%2Fgroup%2Fproject")
        resources = ("issues.atom", "issues.ics", "issues.json", "merge_requests.atom", "milestones.json",
                     "work_items.atom", "work_items.ics")
        for base in bases:
            for resource in resources:
                for suffix in ("", "?state=all", H + "notes"):
                    with self.subTest(base=base, resource=resource, suffix=suffix):
                        text = f"[source](https://example.org),[tracker]({base}/{resource}{suffix})"
                        self.write("docs/page.md", text + "\n")
                        self.write("lib/data.bin", b"\0\xff" + text.encode() + b"\n")
                        self.failure("T1 docs/page.md:1: links to the issue tracker; state the gap or reason itself",
                                     "T1 lib/data.bin:1: links to the issue tracker; state the gap or reason itself")

    def test_each_tracker_occurrence_is_checked_in_text_and_binary(self) -> None:
        for kind in ("issues", "merge_requests", "milestones", "work_items"):
            url = f"https://{HOST}/group/project/-/{kind}/12"
            forms = (
                url,
                f"[source](https://example.org/source),[tracker]({url})",
                f"[source](https://{HOST}/other/source),[tracker]({url})",
                f"https://{HOST}/group/project/-/blob/main/file.py?next={url}",
                f"(https://example.org/source),({url})",
                f"https://example.org/?next={url}",
                f"https://example.org/archive/{url}",
                "//" + url,
                f"//example.org/?next={url}",
                url.removeprefix("https://"),
                json.dumps({"source": url}).replace("/", "\\/"),
                url.replace(HOST, HOST + "."),
                url.replace("https://", "https://reader@"),
            )
            for text in forms:
                with self.subTest(kind=kind, text=text):
                    self.write("docs/page.md", text + "\n")
                    self.write("lib/data.bin", b"\0\xff" + text.encode() + b"\n")
                    self.failure("T1 docs/page.md:1: links to the issue tracker; state the gap or reason itself",
                                 "T1 lib/data.bin:1: links to the issue tracker; state the gap or reason itself")

    def test_parenthesized_userinfo_tracker_references_fail(self) -> None:
        for userinfo in ("user(name)", "user)name("):
            for scheme in ("http://", "https://", "//"):
                for path in ("group/project/-", "old/group/project/-", "api/v4/projects/101",
                             "api/v4/projects/group%2Fproject"):
                    for resource in ("issues/12", "merge_requests/12", "milestones.json", "work_items.atom"):
                        with self.subTest(userinfo=userinfo, scheme=scheme, path=path, resource=resource):
                            text = f"{scheme}{userinfo}@{HOST}/{path}/{resource}"
                            self.write("docs/page.md", text + "\n")
                            self.write("lib/data.bin", b"\0\xff" + text.encode() + b"\n")
                            self.failure("T1 docs/page.md:1: links to the issue tracker; state the gap or reason itself",
                                         "T1 lib/data.bin:1: links to the issue tracker; state the gap or reason itself")

    def test_userinfo_grammar_preserves_authority_boundaries(self) -> None:
        for userinfo in ("", "readerAZaz09-._~", "user(name)", "user)name(", "a!$&'()*+,;=:b", "reader%28%29%27%40%3a"):
            cases = (
                (f"https://{userinfo}@{HOST}/group/project/-/issues/12", 1),
                (f"//{userinfo}@{HOST}/old/group/project/-/milestones.json", 1),
                (f"https://{userinfo}@{HOST}/group/project/-/blob/main/issues.json", 0),
                (f"https://{userinfo}@{HOST}/other/project/-/issues.atom", 0),
                (f"https://{userinfo}@external.example/group/project/-/issues/12", 0),
                (f"https://{HOST}{userinfo}@external.example/group/project/-/issues/12", 0),
                (f"https://external.example/path/{userinfo}@{HOST}/group/project/-/issues/12", 0),
                (f"http://{userinfo}@{HOST}:443/group/project/-/issues/12", 0),
            )
            for text, expected in cases:
                with self.subTest(userinfo=userinfo, text=text):
                    self.write("docs/page.md", text + "\n")
                    self.write("lib/data.bin", b"\0\xff" + text.encode() + b"\n")
                    done = self.lint()
                    self.assertEqual(done.returncode, expected, done.stdout + done.stderr)
                    if expected:
                        self.assertEqual(done.stdout.splitlines(), [
                            "T1 docs/page.md:1: links to the issue tracker; state the gap or reason itself",
                            "T1 lib/data.bin:1: links to the issue tracker; state the gap or reason itself"])
                    else:
                        self.assertEqual(done.stdout, "")

    def test_uri_userinfo_is_opaque_to_markdown_brackets(self) -> None:
        for scheme in ("https://", "//"):
            for userinfo in ("user)name(", "user(name)", "a!$&'()*+,;=:b"):
                external = f"{scheme}{userinfo}@external.example/?q=group/project%2012"
                own = f"{scheme}{userinfo}@{HOST}/group/project/-/issues/12?q=group/project%2012"
                cases = (
                    (external, 0),
                    (own, 1),
                    (external + f"&next=https://{HOST}/group/project/-/issues/12", 1),
                    (f"[source]({external}),[tracker](https://{HOST}/group/project/-/milestones.json)", 1),
                    (f"[source]({external}),(group/project%2012)", 1),
                    (f"[source]({external}),(group/project" + H + "12)", 1),
                    (f"{scheme}{userinfo}@{HOST}/group/project/-/blob/main/issues.json?q=group/project%2012", 0),
                    (f"{scheme}{userinfo}@{HOST}/other/project/-/issues.atom?q=group/project%2012", 0),
                )
                for text, expected in cases:
                    with self.subTest(scheme=scheme, userinfo=userinfo, text=text):
                        self.write("docs/page.md", text + "\n")
                        self.write("lib/data.bin", b"\0\xff" + text.encode() + b"\n")
                        done = self.lint()
                        self.assertEqual(done.returncode, expected, done.stdout + done.stderr)
                        if expected:
                            self.assertEqual(done.stdout.splitlines(), [
                                "T1 docs/page.md:1: links to the issue tracker; state the gap or reason itself",
                                "T1 lib/data.bin:1: links to the issue tracker; state the gap or reason itself"])
                        else:
                            self.assertEqual(done.stdout, "")

    def test_reference_boundaries_and_external_uri_context_pass(self) -> None:
        texts = (
            f"https://{HOST}/x/group/project/-/issues/12",
            f"https://{HOST}/x/group/project/-/work_items/12",
            "xgroup/project" + H + "12",
            "x/group/project" + H + "12",
            "group/project" + H + "12a",
            "group/project%2012a",
            "https://example.org/?q=group/project%2012",
            "https://example.org/?q=(group/project%2012)",
            "https://example.org/?q=((group/project%2012))",
            "https://example.org/?q=(source),group/project%2012",
            "[source](https://example.org),[more](https://external.example/?q=(group/project%2012))",
            "https://example.org/?q=old/group/project%2012",
            "https://example.org/path?q=group/project%12",
            "https://example.org/group/project%2012",
            "s3://source/?q=group/project%2012",
            f"https://{HOST}@external.example/group/project/-/issues/12",
            f"https://external.example/{HOST}/group/project/-/issues/12",
            f"https://{HOST}.external/group/project/-/issues/12",
        )
        for text in texts:
            with self.subTest(text=text):
                self.write("docs/page.md", text + "\n")
                self.write("lib/data.bin", b"\0\xff" + text.encode() + b"\n")
                done = self.lint()
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
                self.assertEqual(done.stdout, "")

    def test_authority_ports_and_root_dot_preserve_identity(self) -> None:
        cases = (
            (HOST, f"https://{HOST}:443", 1),
            (HOST, f"http://{HOST}:80", 1),
            (HOST, f"//{HOST}:443", 1),
            (HOST, f"{HOST}:80", 1),
            (HOST, f"https://{HOST}:8443", 0),
            (HOST, f"http://{HOST}:8443", 0),
            (HOST, f"http://{HOST}:443", 0),
            (HOST, f"https://{HOST}.", 1),
            (HOST + ".", f"https://{HOST}", 1),
            (HOST + ":8443", f"https://{HOST}:8443", 1),
            (HOST + ":8443", f"http://{HOST}:8443", 1),
            (HOST + ":8443", f"{HOST}:8443", 1),
            (HOST + ":8443", f"https://{HOST}", 0),
            (HOST + ":8443", f"https://{HOST}:443", 0),
            (HOST + ":8443", f"https://{HOST}:9443", 0),
        )
        for host, base, expected in cases:
            with self.subTest(host=host, base=base):
                self.write(".gitlab/issues.json", json.dumps(CONFIG | {"host": host}))
                text = base + "/group/project/-/issues/12\n"
                self.write("docs/page.md", text)
                self.write("lib/data.bin", b"\0\xff" + text.encode())
                done = self.lint()
                self.assertEqual(done.returncode, expected, done.stdout + done.stderr)
                if expected:
                    self.assertEqual(done.stdout.splitlines(), [
                        "T1 docs/page.md:1: links to the issue tracker; state the gap or reason itself",
                        "T1 lib/data.bin:1: links to the issue tracker; state the gap or reason itself"])

    def test_qualified_project_references_fail_without_broadening_t2(self) -> None:
        for path in ("group/project", "old/group/project"):
            for marker in (H, "!", "%", "%20"):
                with self.subTest(path=path, marker=marker):
                    for text in (f"See {path}{marker}12.",
                                 f"[source](https://example.org),({path}{marker}12)"):
                        self.write("docs/page.md", text + "\n")
                        self.failure("T1 docs/page.md:1: links to the issue tracker; state the gap or reason itself")

    def test_a_different_default_project_uses_its_configured_identity(self) -> None:
        self.write(".gitlab/issues.json", json.dumps({"host": "elsewhere.example:8443", "projects": {
            "renamed": {"project_id": 303, "project_path": "nested/other/source"}}}))
        self.write("docs/page.md", ISSUE_LINK + "\n")
        self.assertEqual(self.lint().returncode, 0)
        self.write("docs/page.md", "https://elsewhere.example:8443/nested/other/source/-/issues/12\n")
        self.failure("T1 docs/page.md:1: links to the issue tracker; state the gap or reason itself")

    def test_a_bare_issue_reference_fails(self) -> None:
        cases = {"docs/page.md": f"The reader does not exist ({BARE}).\n",
                 "docs/colon.md": f"Tracked in: {H}877.\n",
                 "docs/emphasis.md": f"See **{H}877** for the gap.\n",
                 "docs/long.md": f"Tracked in {H}100000.\n",
                 "docs/attribute.html": f'<p data-issue="{H}877">gap</p>\n',
                 "docs/colour-sized.md": f"The reader is missing ({H}123).\n",
                 "tests/membership/unrun.tsv": f"path\treason\ntools/a.py\tno suite runs it; {BARE}\n",
                 "lib/run.py": f"import os\n# tracked in {BARE}\n",
                 "lib/run.cmake": f'message("[{BARE}] skip")\n',
                 ".gitlab/README.md": f"The reader is missing ({H}877).\n",
                 "lib/fixtures/README.md": f"The reader is missing ({H}877).\n",
                 "lib/fixtures/case.json": f'{{"issue": "{H}197"}}\n'}
        for path, text in cases.items():
            with self.subTest(path=path):
                self.write(path, text)
                number = text.count("\n", 0, text.index(H)) + 1
                self.failure(f"T2 {path}:{number}: {MESSAGE}")
                (self.root / path).unlink()
                subprocess.run(["git", "-C", str(self.root), "add", "-A"], check=True)
        self.write("lib/run.py", f"# tracked in {BARE}\nREASON = '{BARE}'\n")
        self.failure(f"T2 lib/run.py:1: {MESSAGE}",
                     f"T2 lib/run.py:2: {MESSAGE}")

    def test_prose_reference_boundaries_fail(self) -> None:
        for text in (f"The {H}877-related failure", f"See issues {H}877-{H}879",
                     f"tracked as issue={H}877"):
            with self.subTest(text=text):
                self.write("docs/page.md", text + "\n")
                self.failure(f"T2 docs/page.md:1: {MESSAGE}")

    def test_hash_digits_the_boundary_excludes_pass(self) -> None:
        cases = {"docs/upstream.md": "Upstream rapidsai/cudf" + H + "23517 and `&" + H + "12;`.\n",
                 "docs/heading.md": "## 123 heading\n",
                 "lib/directives.c": "#define VALUE 123\n#line 123 \"test.c\"\n",
                 "lib/demangled.txt": "f::{lambda()" + H + "1}::operator()\n",
                 "docs/style.css": f"p {{ color: {H}abc; fill: rgb(148,96,20); }}\n",
                 "docs/anchor.md": f"[Section]({H}section-name)\n"}
        for path, text in cases.items():
            self.write(path, text)
        done = self.lint()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_numeric_colours_and_fragments_are_references_whose_message_names_the_fix(self) -> None:
        cases = {"docs/inline.html": f'<p style="color:  {H}123;">x</p>\n',
                 "docs/block.html": f"<style>\np {{ color:\n {H}385147; }}\n</style>\n",
                 "docs/style.css": f"p {{ color: {H}123; }}\n",
                 "docs/fill.svg": f'<path fill="{H}946014"/>\n',
                 "docs/script.js": f"const series = {{ color:'{H}925018' }};\n",
                 "docs/fenced.md": f"```css\np {{ color: {H}123; }}\n```\n",
                 "docs/fragment.md": f"[Section]({H}123)\n",
                 "docs/definition.md": f"[Section][local]\n\n[local]: {H}123\n",
                 "docs/href.html": f'<a href="{H}45">here</a>\n',
                 "docs/url.css": f'p {{ filter: url("{H}123"); }}\n'}
        for path, text in cases.items():
            with self.subTest(path=path):
                self.write(path, text)
                number = text.count("\n", 0, text.index(H)) + 1
                self.failure(f"T2 {path}:{number}: {MESSAGE}")
                (self.root / path).unlink()
                subprocess.run(["git", "-C", str(self.root), "add", "-A"], check=True)
        for fix in ("state the gap or reason instead", "write a colour as rgb()", "give an anchor a name"):
            self.assertIn(fix, MESSAGE)

    def test_every_review_probe_case_has_its_outcome(self) -> None:
        templates = {"line": "{}", "table": "| {} | reason |", "C comment": "// {}", "Python comment": H + " {}",
                     "YAML": 'reason: "{}"', "TOML": 'reason = "{}"'}
        cases = {f"{label} {reference}": (template.format(reference), 1)
                 for reference in (f"({H}123)", f"see {H}123", f"{H}123.", f"{H}123,")
                 for label, template in templates.items()}
        cases.update({
            "quoted prose": (f'"Tracked: {H}123."', 1),
            "YAML reason with colon": (f"reason: 'Blocked: {H}123.'", 1),
            "TOML reason with colon": (f'reason = "Blocked: {H}123."', 1),
            "table prose with colon": (f"| Blocked; see: {H}123. |", 1),
            "comment prose with colon": (f"// Blocked; see: {H}123.", 1),
            "Markdown fragment": (f"[Section]({H}123)", 1),
            "HTML fragment": (f'<a href="{H}123">Section</a>', 1),
            "reference-style fragment": (f"[Section][local]\n\n[local]: {H}123\n", 1),
            "CSS fragment": (f'p {{ filter: url("{H}123"); }}', 1),
            "CSS numeric colour": (f'<p style="color:  {H}123;">text</p>', 1),
            "CSS multiline numeric colour": (f"<style>p {{ color:\n {H}123; }}</style>", 1),
            "CSS alphabetic colour": (f"<style>p {{ color: {H}abc; }}</style>", 0),
            "upstream": (f"rapidsai/cudf{H}23517", 0),
            "HTML entity": (f"&{H}123;", 0),
            "heading": ("## 123 heading", 0),
            "C directives": (f'{H}define VALUE 123\n{H}line 123 "test.c"', 0),
            "demangled lambda": (f"f::{{lambda(){H}1}}::operator()", 0),
        })
        self.assertEqual(len(cases), 41)
        for label, (text, expected) in cases.items():
            with self.subTest(label):
                self.write("page.md", text + "\n")
                done = self.lint()
                self.assertEqual(done.returncode, expected, done.stdout + done.stderr)

    def test_every_structural_edge_case_is_a_reference(self) -> None:
        cases = [("page.md", f'The missing colour is recorded as color="Tracked: {H}123.".\n'),
                 ("page.css", f"/* Blocked by {H}123. */\np {{ color: red; }}\n"),
                 ("page.html", f"<style>/* Blocked by {H}123. */ p {{ color: red; }}</style>\n"),
                 ("page.css", f'p::after {{ content: "Blocked by {H}123."; }}\n'),
                 ("page.md", f"~~~~text\n```css\nBlocked by {H}123.\n```\n~~~~\n"),
                 ("page.md", f"````css\np {{ color: {H}123; }}\n````\n"),
                 ("page.html", f'<p\nstyle=\n"color:\n{H}123;">x</p>\n'),
                 ("page.html", f"<p style=color:{H}123>x</p>\n"),
                 ("page.svg", f'<path\nfill=\n"{H}123"/>\n'),
                 ("page.html", f'<a href=\n"{H}12">x</a>\n'),
                 ("page.svg", f'<use xlink:href="{H}12"/>\n'),
                 ("page.md", f"[Section](\n{H}12)\n"),
                 ("page.md", f"[local]:\n  {H}12\n\n[Section][local]\n"),
                 ("page.md", f'Blocked: src="{H}12345"\n'),
                 ("page.py", f'reason = url("{H}12345")\n')]
        for path, text in cases:
            for endings in ("\n", "\r\n"):
                with self.subTest(text=text, endings=endings):
                    self.write(path, text.replace("\n", endings).encode())
                    done = self.lint()
                    self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
                    (self.root / path).unlink()
                    subprocess.run(["git", "-C", str(self.root), "add", "-A"], check=True)

    def test_tracker_data_is_not_read_by_t2(self) -> None:
        for path in ("tools/gitlab_issues.py", "tools/lane_merge.py",
                     "cugeo-geometry/tests/qualification/test_lane_merge.py"):
            self.write(path, f'"Closes {BARE}"\n')
        done = self.lint()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.write("tools/gitlab_issues.py", f'"Closes {BARE}" at {ISSUE_LINK}\n')
        self.failure("T1 tools/gitlab_issues.py:1: links to the issue tracker; state the gap or reason itself")

    def test_a_tracked_file_the_checkout_does_not_hold_is_an_error(self) -> None:
        page = self.root / "docs/page.md"
        page.unlink()
        done = self.lint()
        self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
        self.assertIn("T0 docs/page.md: the tracked file is missing", done.stderr)
        page.mkdir()
        (page / "inner.md").write_text("clean\n")
        done = self.lint()
        self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
        self.assertIn("T0 docs/page.md: the tracked file is missing", done.stderr)

    def test_a_symlink_is_read_as_its_target_and_a_gitlink_is_not_read(self) -> None:
        (self.root / "docs/sub").mkdir()
        (self.root / "docs/sub/page.md").write_text("clean\n")
        (self.root / "docs/linked").symlink_to("sub")
        self.write("docs/sub/page.md", "clean\n")
        subprocess.run(["git", "-C", str(self.root), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm",
                        "base"], check=True)
        head = subprocess.run(["git", "-C", str(self.root), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
        subprocess.run(["git", "-C", str(self.root), "update-index", "--add", "--cacheinfo",
                        f"160000,{head},vendor/module"], check=True)
        done = self.lint()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        (self.root / "docs/linked").unlink()
        (self.root / "docs/linked").mkdir()
        done = self.lint()
        self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
        self.assertIn("T0 docs/linked: the tracked symlink is not a symlink", done.stderr)

    def test_an_untracked_file_is_not_read(self) -> None:
        (self.root / "docs/draft.md").write_text(f"{ISSUE_LINK} {BARE}\n")
        self.assertEqual(self.lint().returncode, 0)

    def test_every_library_is_read_from_a_project_directory(self) -> None:
        self.write("cugeo-raster/docs/page.md", f"Not measured ({BARE}).\n")
        self.write("cugeo-geometry/README.md", "cuGeo geometry.\n")
        done = self.lint(self.root / "cugeo-geometry")
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertEqual(done.stdout.splitlines(),
                         [f"T2 cugeo-raster/docs/page.md:1: {MESSAGE}"])

    def test_missing_or_unrecognized_tracker_configuration_is_an_error(self) -> None:
        self.write("docs/page.md", ISSUE_LINK + "\n")
        self.write("lib/data.bin", b"\0\xff" + ISSUE_LINK.encode() + b"\n")
        invalid = (None, "not json", "[]", json.dumps({"projects": {}}),
                   *[json.dumps(CONFIG | {"host": host}) for host in (None, " ", "bad host", "https://example.org",
                                                                 "example.org/path", "example.org:bad", ".", "..", "-", "bad..host",
                                                                 "-bad.host", "bad-.host", "bad_host", "bad.host..",
                                                                 "example.org:0", "example.org:65536", "example.org:",
                                                                 "a" * 64 + ".example", ("a" * 63 + ".") * 4 + "a")],
                   *[json.dumps(CONFIG | {"projects": projects}) for projects in (
                       None, [], {}, {"default": {}}, {"default": {"project_id": 101}},
                       {"default": PROJECT | {"project_id": True}},
                       {"default": PROJECT | {"project_id": "101"}},
                       {"default": PROJECT | {"project_id": 0}},
                       {"default": PROJECT | {"project_path": ""}},
                       {"default": PROJECT | {"project_path": "group/project/"}},
                       {"default": PROJECT | {"project_path": "group/../project"}},
                       {"default": PROJECT, "alias": {}},
                       {"default": PROJECT, "alias": PROJECT | {"project_path": None}},
                   )])
        for text in invalid:
            with self.subTest(text=text):
                config = self.root / ".gitlab/issues.json"
                if text is None:
                    config.unlink()
                else:
                    config.write_text(text)
                done = self.lint()
                self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
                self.assertIn("tracker-references: .gitlab/issues.json", done.stderr)

    def test_a_repository_with_no_tracker_configuration_still_reports_bare_references(self) -> None:
        subprocess.run(["git", "-C", str(self.root), "rm", "-qf", ".gitlab/issues.json"], check=True)
        self.write("docs/page.md", ISSUE_LINK + "\n")
        self.assertEqual(self.lint().returncode, 0)
        self.write("docs/page.md", f"See {BARE}.\n")
        self.failure(f"T2 docs/page.md:1: {MESSAGE}")

    def test_unreadable_configuration_and_tracked_content_are_errors(self) -> None:
        for relative, reader in ((".gitlab/issues.json", "read_text"), ("docs/page.md", "read_bytes")):
            with self.subTest(path=relative):
                path = self.root / relative
                original = getattr(Path, reader)

                def read(file: Path, *args, **kwargs):
                    if file == path:
                        raise PermissionError("read denied")
                    return original(file, *args, **kwargs)

                with mock.patch.object(Path, reader, read), contextlib.redirect_stderr(io.StringIO()) as diagnostic:
                    code = tracker.main(["--root", str(self.root)])
                self.assertEqual(code, 2)
                self.assertIn(relative, diagnostic.getvalue())

    def test_unreadable_git_inventory_is_an_error(self) -> None:
        index = self.root / ".git/index"
        original = index.read_bytes()
        try:
            index.write_bytes(b"unreadable Git index\n")
            done = self.lint()
            self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
            self.assertIn("git ls-files failed", done.stderr)
        finally:
            index.write_bytes(original)
        shutil.rmtree(self.root / ".git")
        done = self.lint()
        self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
        self.assertIn("in no git repository", done.stderr)

    def test_a_root_that_tracks_nothing_is_an_error(self) -> None:
        empty = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, empty)
        subprocess.run(["git", "init", "-q", str(empty)], check=True)
        done = self.lint(empty)
        self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
        self.assertIn("tracks no file", done.stderr)


if __name__ == "__main__":
    unittest.main()

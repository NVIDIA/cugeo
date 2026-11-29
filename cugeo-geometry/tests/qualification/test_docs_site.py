# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of the documentation site's one list of library sections, `libraries` in the repository root's
docs/site/conf.py, and of everything that reads it: tools/docs_site.py,
and the root site's `library` role.

`DocsSiteBuildTests` runs `docs_site.build` on a scratch repository with a `sphinx-build` on PATH that logs its
arguments and writes the index of its output, unless told to fail or to write none. `BrokenLinksTests` runs
`docs_site.broken_links` on hand-written pages. `LibraryRoleTests` and `RedirectTests` build a synthetic root
site with the real Sphinx of the docs dependency group."""
from __future__ import annotations

import ast
import contextlib
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
REPOSITORY = ROOT.parent
sys.path.insert(0, str(ROOT / "tools"))

import docs_site  # noqa: E402

DOCS_ENVIRONMENT = "build/docs-venv"
# Logs "<arguments>" to $FAKE_SPHINX_LOG; exits 3 when its sources directory is in $FAKE_SPHINX_FAIL, and writes
# <out>/index.html unless the sources directory is in $FAKE_SPHINX_NO_INDEX (both space-separated lists). The index
# holds $FAKE_SPHINX_INDEX.
FAKE_SPHINX = textwrap.dedent("""\
    #!/usr/bin/env bash
    echo "$*" >>"$FAKE_SPHINX_LOG"
    source="${@: -2:1}"
    out="${@: -1}"
    case " $FAKE_SPHINX_FAIL " in *" $source "*) exit 3 ;; esac
    mkdir -p "$out"
    printf '# Sphinx build info version 1\\n' >"$out/.buildinfo"
    case " $FAKE_SPHINX_NO_INDEX " in *" $source "*) exit 0 ;; esac
    printf '%s' "$FAKE_SPHINX_INDEX" >"$out/index.html"
    """)
SECTIONS = {"geometry": "cugeo-geometry/docs/site", "raster": "cugeo-raster/docs/site"}


PAGES_COMMAND = "uv run --project cugeo-geometry --locked --only-group docs python cugeo-geometry/tools/docs_site.py public"


class DocsSiteBuildTests(unittest.TestCase):
    def setUp(self) -> None:
        self.work = Path(tempfile.mkdtemp(prefix="docs-site-"))
        self.addCleanup(shutil.rmtree, self.work)
        self.repository = self.work / "repository"
        self.out = self.work / "out"
        self.write_libraries(repr(SECTIONS))
        for source in ("docs/site", *SECTIONS.values()):
            (self.repository / source).mkdir(parents=True, exist_ok=True)
            (self.repository / source / "conf.py").touch()
        shims = self.work / "shims"
        shims.mkdir()
        (shims / "sphinx-build").write_text(FAKE_SPHINX)
        (shims / "sphinx-build").chmod(0o755)
        self.log = self.work / "sphinx.log"
        self.env = {"PATH": f"{shims}:{os.environ['PATH']}", "FAKE_SPHINX_LOG": str(self.log),
                    "FAKE_SPHINX_FAIL": "", "FAKE_SPHINX_NO_INDEX": "",
                    "FAKE_SPHINX_INDEX": '<a href="index.html">x</a>'}

    def write_libraries(self, value: str) -> None:
        conf = self.repository / "docs/site/conf.py"
        conf.parent.mkdir(parents=True, exist_ok=True)
        conf.write_text(f'project = "cuGeo"\nlibraries = {value}\n', encoding="utf-8")

    def build(self, **env: str) -> tuple[int, str]:
        """`docs_site.build` of the scratch repository into `out`: its status and its stderr."""
        err = io.StringIO()
        with mock.patch.dict(os.environ, self.env | env), contextlib.redirect_stderr(err):
            status = docs_site.build(self.repository, self.out)
        return status, err.getvalue()

    def calls(self) -> list[str]:
        return self.log.read_text().splitlines() if self.log.exists() else []

    def test_the_root_and_every_listed_section_are_built_in_list_order(self) -> None:
        status, err = self.build()
        self.assertEqual(status, 0, err)
        options = " ".join(docs_site.SPHINX_OPTIONS)
        self.assertEqual(self.calls(), [
            f"{options} {self.repository / 'docs/site'} {self.out}",
            f"{options} {self.repository / 'cugeo-geometry/docs/site'} {self.out / 'geometry'}",
            f"{options} {self.repository / 'cugeo-raster/docs/site'} {self.out / 'raster'}"])

    def test_a_failing_build_of_the_root_or_of_a_section_fails_the_site(self) -> None:
        for source in ("docs/site", *SECTIONS.values()):
            with self.subTest(source=source):
                status, err = self.build(FAKE_SPHINX_FAIL=str(self.repository / source))
                self.assertEqual(status, 3)
                self.assertIn(f"the build of {self.repository / source} failed (3)", err)

    def test_a_root_or_section_without_an_index_fails_the_site(self) -> None:
        for source, out in (("docs/site", self.out), *((s, self.out / d) for d, s in SECTIONS.items())):
            with self.subTest(source=source):
                shutil.rmtree(self.out, ignore_errors=True)
                status, err = self.build(FAKE_SPHINX_NO_INDEX=str(self.repository / source))
                self.assertEqual(status, 1)
                self.assertIn(f"no index after the builds: {out / 'index.html'}", err)

    def test_an_index_left_from_an_earlier_build_does_not_count(self) -> None:
        status, err = self.build()
        self.assertEqual(status, 0, err)
        for source, out in (("docs/site", self.out), *((s, self.out / d) for d, s in SECTIONS.items())):
            with self.subTest(source=source):
                self.assertTrue((out / "index.html").is_file())
                status, err = self.build(FAKE_SPHINX_NO_INDEX=str(self.repository / source))
                self.assertEqual(status, 1)
                self.assertIn(f"no index after the builds: {out / 'index.html'}", err)
                status, err = self.build()
                self.assertEqual(status, 0, err)

    def test_a_broken_link_after_the_builds_fails_the_site(self) -> None:
        status, err = self.build()
        self.assertEqual(status, 0, err)
        status, err = self.build(FAKE_SPHINX_INDEX='<a href="missing.html">x</a>')
        self.assertEqual(status, 1)
        for page in ("index.html", "geometry/index.html", "raster/index.html"):
            self.assertIn(f"docs_site: link check: {page}: missing.html", err)

    def test_a_site_whose_pages_hold_no_local_link_fails(self) -> None:
        for index in ("", '<a href="https://example.com/">x</a>'):
            with self.subTest(index=index):
                status, err = self.build(FAKE_SPHINX_INDEX=index)
                self.assertEqual(status, 1)
                self.assertIn("docs_site: link check: no local links in 3 pages", err)

    def test_a_listed_source_without_a_configuration_preserves_existing_output(self) -> None:
        status, err = self.build()
        self.assertEqual(status, 0, err)
        self.log.unlink()
        (self.repository / SECTIONS["raster"] / "conf.py").unlink()
        status, err = self.build()
        self.assertEqual(status, 1)
        self.assertIn(f"{self.repository / SECTIONS['raster']} has no conf.py", err)
        self.assertEqual(self.calls(), [])
        self.assertTrue((self.out / "raster/index.html").is_file())

    def test_fresh_checkout_output_needs_no_git_but_reuse_fails_closed_without_it(self) -> None:
        (self.repository / ".git").mkdir()
        self.out = self.repository / "public"
        run = subprocess.run

        def without_git(args: list[str], **kwargs: object) -> subprocess.CompletedProcess:
            if args[0] == "git":
                raise FileNotFoundError("git")
            return run(args, **kwargs)

        with mock.patch.object(docs_site.subprocess, "run", side_effect=without_git):
            status, err = self.build()
            self.assertEqual(status, 0, err)
            status, err = self.build()
            self.assertEqual(status, 1)
            self.assertIn("cannot check output for tracked files", err)
            self.assertTrue((self.out / "index.html").is_file())
            shutil.rmtree(self.out)
            self.out.mkdir()
            status, err = self.build()
            self.assertEqual(status, 0, err)

    def test_unsafe_outputs_are_not_removed(self) -> None:
        source = self.repository / "docs/site"
        unrelated = self.work / "unrelated"
        unrelated.mkdir()
        keep = unrelated / "keep"
        keep.write_text("keep")
        link = self.work / "link"
        link.symlink_to(unrelated, target_is_directory=True)
        checkout = self.work / "checkout"
        checkout.mkdir()
        (checkout / ".git").mkdir()
        (checkout / ".buildinfo").write_text("# Sphinx build info version 1\n")
        malformed = self.work / "malformed"
        malformed.mkdir()
        (malformed / ".buildinfo").write_bytes(b"\xff")
        metadata = self.repository / ".git"
        metadata.mkdir()
        for out in (self.repository, source, source / "conf.py", metadata, metadata / "child", unrelated,
                    link, link / "child", checkout, malformed):
            with self.subTest(out=out), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(docs_site.build(self.repository, out), 1)
        self.assertEqual(keep.read_text(), "keep")
        self.assertTrue((source / "conf.py").is_file())
        self.assertTrue(link.is_symlink())
        self.assertTrue((checkout / ".git").is_dir())

    def test_tracked_checkout_directory_is_not_removed_even_with_a_build_marker(self) -> None:
        subprocess.run(["git", "init", "-q", str(self.repository)], check=True)
        tracked = self.repository / "tracked"
        tracked.mkdir()
        (tracked / "keep").write_text("keep")
        subprocess.run(["git", "-C", str(self.repository), "add", "tracked/keep"], check=True)
        (tracked / ".buildinfo").write_text("# Sphinx build info version 1\n")
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(docs_site.build(self.repository, tracked), 1)
        self.assertEqual((tracked / "keep").read_text(), "keep")

    def test_a_missing_empty_or_malformed_list_fails_before_any_build(self) -> None:
        for value in ("{}", "[]", "{'': 'cugeo-geometry/docs/site'}", "{'a/b': 'cugeo-geometry/docs/site'}",
                      "{'..': 'cugeo-geometry/docs/site'}", "{'geometry': ''}", "dict(geometry='x')"):
            with self.subTest(value=value):
                self.write_libraries(value)
                status, err = self.build()
                self.assertEqual(status, 1)
                self.assertIn("`libraries`", err)
        (self.repository / "docs/site/conf.py").write_text('project = "cuGeo"\n', encoding="utf-8")
        status, err = self.build()
        self.assertEqual(status, 1)
        self.assertIn("`libraries` is assigned 0 times", err)
        self.assertEqual(self.calls(), [])



class RebuildTests(unittest.TestCase):
    def test_deleted_linked_page_fails_in_reused_and_fresh_output(self) -> None:
        with tempfile.TemporaryDirectory(prefix="docs-rebuild-") as directory:
            work = Path(directory)
            root = work / "docs/site"
            section = work / "section"
            root.mkdir(parents=True)
            section.mkdir()
            (root / "conf.py").write_text("libraries = {'geometry': 'section'}\n")
            (section / "conf.py").write_text("")
            tools = work / "cugeo-geometry/tools"
            tools.mkdir(parents=True)
            shutil.copyfile(ROOT / "tools/docs_site.py", tools / "docs_site.py")
            env = {key: value for key, value in os.environ.items() if key != "VIRTUAL_ENV"}
            env["UV_PROJECT_ENVIRONMENT"] = str(ROOT / DOCS_ENVIRONMENT)

            def build(out: Path) -> subprocess.CompletedProcess:
                return subprocess.run(["uv", "run", "--locked", "--only-group", "docs", "python",
                                       str(tools / "docs_site.py"), str(out)], cwd=ROOT, env=env,
                                      capture_output=True, text=True)
            (root / "index.rst").write_text(
                'Root\n====\n\n.. raw:: html\n\n   <a href="geometry/retired.html">Retired</a>\n')
            (section / "index.rst").write_text("Section\n=======\n")
            retired = section / "retired.rst"
            retired.write_text(":orphan:\n\nRetired\n=======\n")
            reused = work / "reused"
            done = build(reused)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertTrue((reused / "geometry/retired.html").is_file())
            (reused / "obsolete.png").write_bytes(b"obsolete")
            retired.unlink()
            for out in (reused, work / "fresh"):
                with self.subTest(out=out):
                    done = build(out)
                    self.assertEqual(done.returncode, 1, done.stderr)
                    self.assertIn("index.html: geometry/retired.html", done.stderr)
                    self.assertFalse((out / "geometry/retired.html").exists())
                    self.assertFalse((out / "obsolete.png").exists())


class BrokenLinksTests(unittest.TestCase):
    def setUp(self) -> None:
        self.out = Path(tempfile.mkdtemp(prefix="docs-links-"))
        self.addCleanup(shutil.rmtree, self.out)
        self.write("index.html", '<h1 id="top">Top</h1>')
        self.write("geometry/index.html", '<h2 id="install">Install</h2>')
        self.write("geometry/tutorials/index.html", "")
        self.write("_static/style.css", "")

    def write(self, page: str, text: str) -> None:
        (self.out / page).parent.mkdir(parents=True, exist_ok=True)
        (self.out / page).write_text(text, encoding="utf-8")

    def links(self, page: str, *links: str) -> list[str]:
        """`broken_links` of the site after `page` is written with an anchor to each of `links`."""
        self.write(page, "".join(f'<a href="{link}">x</a>' for link in links))
        return docs_site.broken_links(self.out)

    def test_links_to_existing_pages_files_directories_and_anchors_are_not_broken(self) -> None:
        self.assertEqual(self.links(
            "geometry/tutorials/page.html", "../index.html", "../index.html#install", "../../index.html#top",
            "index.html", "./", "../tutorials/", "#", "../../_static/style.css", "https://example.com/x.html",
            "mailto:x@example.com", "//example.com/y.html", "../index.html?v=1"), [])

    def test_a_missing_page_anchor_or_directory_index_and_a_link_leaving_the_site_are_broken(self) -> None:
        (self.out / "raster").mkdir()
        self.assertEqual(self.links("geometry/page.html", "missing.html", "index.html#missing", "#missing",
                                    "../raster/", "../../outside.html", "../_static/style.css#x"),
                         ["geometry/page.html: missing.html", "geometry/page.html: index.html#missing",
                          "geometry/page.html: #missing", "geometry/page.html: ../raster/",
                          "geometry/page.html: ../../outside.html"])

    def test_a_site_without_pages_or_local_links_fails(self) -> None:
        self.assertEqual(docs_site.broken_links(self.out), ["no local links in 3 pages"])
        self.links("index.html", "https://example.com/", "mailto:x@example.com")
        self.assertEqual(docs_site.broken_links(self.out), ["no local links in 3 pages"])
        empty = Path(tempfile.mkdtemp(prefix="docs-links-empty-"))
        self.addCleanup(shutil.rmtree, empty)
        self.assertEqual(docs_site.broken_links(empty), ["no pages"])
        (empty / "_static").mkdir()
        (empty / "_static" / "template.html").write_text('<a href="x.html">x</a>', encoding="utf-8")
        self.assertEqual(docs_site.broken_links(empty), ["no pages"])

    def test_a_page_under_another_underscore_directory_is_checked_and_can_be_linked(self) -> None:
        self.write("_guide/index.html", '<h1 id="guide">Guide</h1><a href="missing.html">x</a>')
        self.assertEqual(self.links("index.html", "_guide/index.html#guide", "_guide/"),
                         ["_guide/index.html: missing.html"])

    def test_a_directory_link_whose_index_resolves_outside_the_site_is_broken(self) -> None:
        outside = Path(tempfile.mkdtemp(prefix="docs-links-outside-"))
        self.addCleanup(shutil.rmtree, outside)
        (outside / "index.html").write_text("", encoding="utf-8")
        (self.out / "guide").mkdir()
        (self.out / "guide" / "index.html").symlink_to(outside / "index.html")
        self.assertEqual(self.links("index.html", "guide/", "guide/index.html"),
                         ["index.html: guide/", "index.html: guide/index.html"])

    def test_src_values_are_checked_and_templates_under_underscore_directories_are_not(self) -> None:
        for directory in docs_site.ASSET_DIRECTORIES:
            self.write(f"{directory}/template.html", '<a href="{{ pathto(x) }}">x</a>')
            self.write(f"geometry/{directory}/template.html", '<a href="{{ pathto(x) }}">x</a>')
        self.write("index.html", '<img src="missing.png">')
        self.assertEqual(docs_site.broken_links(self.out), ["index.html: missing.png"])


class CommandLineTests(unittest.TestCase):
    def test_the_driver_builds_one_output_and_refuses_other_arguments(self) -> None:
        work = Path(tempfile.mkdtemp(prefix="docs-driver-"))
        self.addCleanup(shutil.rmtree, work)
        repository = work / "repository"
        tools = repository / "cugeo-geometry/tools"
        tools.mkdir(parents=True)
        shutil.copyfile(ROOT / "tools/docs_site.py", tools / "docs_site.py")
        for source in (repository / "docs/site", repository / "cugeo-geometry/docs/site"):
            source.mkdir(parents=True)
            (source / "conf.py").write_text("libraries = {'geometry': 'cugeo-geometry/docs/site'}\n", encoding="utf-8")
        shims = work / "shims"
        shims.mkdir()
        (shims / "sphinx-build").write_text(FAKE_SPHINX, encoding="utf-8")
        (shims / "sphinx-build").chmod(0o755)
        env = os.environ | {"PATH": f"{shims}:{os.environ['PATH']}", "FAKE_SPHINX_LOG": str(work / "sphinx.log"),
                            "FAKE_SPHINX_INDEX": '<a href="index.html">x</a>', "PYTHONDONTWRITEBYTECODE": "1"}
        out = work / "public"
        for arguments in ((), ("--validate", str(out)), ("--unknown",), ("--unknown", str(out)),
                          (str(out), "extra")):
            with self.subTest(arguments=arguments):
                invalid = subprocess.run([sys.executable, str(tools / "docs_site.py"), *arguments],
                                         env=env, capture_output=True, text=True)
                self.assertEqual(invalid.returncode, 2, invalid.stdout + invalid.stderr)
                self.assertFalse(out.exists())
        done = subprocess.run([sys.executable, str(tools / "docs_site.py"), str(out)],
                              env=env, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertTrue((out / "index.html").is_file())
        self.assertTrue((out / "geometry/index.html").is_file())


class RootSiteBuild(unittest.TestCase):
    def build_root_site(self, page: str | None, name: str = "extra.md") -> tuple[subprocess.CompletedProcess, Path]:
        """Build a synthetic root site with `page` added as the orphan page `name` when given,
        with `docs_site.SPHINX_OPTIONS` in the docs dependency group's environment DOCS_ENVIRONMENT: the build
        and its output directory."""
        work = Path(tempfile.mkdtemp(prefix="root-site-"))
        self.addCleanup(shutil.rmtree, work)
        site = work / "site"
        site.mkdir()
        conf = (REPOSITORY / docs_site.ROOT_SITE / "conf.py").read_text(encoding="utf-8")
        tree = ast.parse(conf)
        for node in reversed(tree.body):
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                setting = getattr(node.targets[0], "id", None)
                if setting in {"libraries", "redirects", "templates_path", "html_static_path", "html_css_files"}:
                    lines = conf.splitlines(keepends=True)
                    lines[node.lineno - 1:node.end_lineno] = []
                    conf = "".join(lines)
        conf += f"\nlibraries = {SECTIONS!r}\nredirects = {docs_site_redirects()!r}\n"
        conf += "templates_path = []\nhtml_static_path = []\nhtml_css_files = []\n"
        (site / "conf.py").write_text(conf, encoding="utf-8")
        (site / "index.md").write_text("# Root\n\n{library}`Geometry <geometry>`\n", encoding="utf-8")
        if page is not None:
            (site / name).parent.mkdir(parents=True, exist_ok=True)
            (site / name).write_text(f"---\norphan: true\n---\n\n# Extra\n\n{page}\n", encoding="utf-8")
        env = {key: value for key, value in os.environ.items() if key != "VIRTUAL_ENV"}
        env["UV_PROJECT_ENVIRONMENT"] = str(ROOT / DOCS_ENVIRONMENT)
        done = subprocess.run(["uv", "run", "--locked", "--only-group", "docs", "sphinx-build",
                               *docs_site.SPHINX_OPTIONS, str(site), str(work / "out")],
                              cwd=ROOT, env=env, capture_output=True, text=True)
        return done, work / "out"


class LibraryRoleTests(RootSiteBuild):
    def test_a_link_to_a_listed_section_builds(self) -> None:
        done, _ = self.build_root_site("{library}`cuGeo geometry <geometry>`")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_a_link_to_a_section_the_list_does_not_hold_fails_the_build(self) -> None:
        for target in ("geometrx", "geometrx/reference/supported-sql"):
            with self.subTest(target=target):
                done, _ = self.build_root_site(f"{{library}}`cuGeo geometry <{target}>`")
                self.assertNotEqual(done.returncode, 0, done.stdout + done.stderr)
                self.assertIn("library section 'geometrx' is not in libraries", done.stderr)

    def test_a_link_to_a_page_or_an_anchor_of_a_section_is_relative_to_the_linking_page(self) -> None:
        text = ("{library}`index <geometry>` {library}`page <geometry/reference/supported-sql>` "
                "{library}`anchor <geometry/tutorials/first-spatial-join#install-the-python-package>`")
        for name, up in (("extra.md", ""), ("a/b/extra.md", "../../")):
            with self.subTest(name=name):
                done, out = self.build_root_site(text, name)
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
                html = (out / name).with_suffix(".html").read_text(encoding="utf-8")
                for uri in ("geometry/index.html", "geometry/reference/supported-sql.html",
                            "geometry/tutorials/first-spatial-join.html#install-the-python-package"):
                    self.assertIn(f'href="{up}{uri}"', html)


class RedirectTests(RootSiteBuild):
    def test_the_root_build_writes_each_redirect_relative_to_its_page(self) -> None:
        redirects = docs_site_redirects()
        self.assertIn("tutorials/first-spatial-join", redirects)
        done, out = self.build_root_site(None)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        for page, target in redirects.items():
            with self.subTest(page=page):
                uri = os.path.relpath(f"{target}.html", os.path.dirname(page) or ".")
                html = (out / f"{page}.html").read_text(encoding="utf-8")
                self.assertIn(f'<meta http-equiv="refresh" content="0; url={uri}">', html)
                self.assertIn(f'<a href="{uri}">', html)
        self.assertIn('url=../geometry/tutorials/first-spatial-join.html"',
                      (out / "tutorials/first-spatial-join.html").read_text(encoding="utf-8"))

    def test_a_redirect_from_a_page_of_the_root_fails_the_build(self) -> None:
        done, _ = self.build_root_site("A page where a redirect is.", "glossary.md")
        self.assertNotEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("redirect 'glossary' is a page of the root", done.stderr)



def docs_site_redirects() -> dict[str, str]:
    """Synthetic redirect registrations for the root role controls."""
    return {"tutorials/first-spatial-join": "geometry/tutorials/first-spatial-join",
            "glossary": "geometry/glossary"}


if __name__ == "__main__":
    unittest.main()

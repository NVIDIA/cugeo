#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build cuGeo's whole documentation site, the root and every library section, and check each section is there.

    uv run --locked --only-group docs python tools/docs_site.py <out>

Builds the repository root's site (``docs/site``) into ``<out>``, then, in the order the root ``conf.py``
lists them in ``libraries``, each library's Sphinx sources into ``<out>/<section>``, each with the
``sphinx-build`` on PATH and SPHINX_OPTIONS. ``libraries`` is read from the file, not run. Exits with the
status of the first build that fails, and 1, after printing why, when ``libraries`` is missing, empty or
not a literal mapping of section directory names to paths, when a listed source has no ``conf.py``, when
the root or a section has no ``index.html`` after the builds, or when the link check of the built site
(``broken_links``) finds a broken link, no page or no local link. The output must be absent, empty, or contain
a Sphinx ``.buildinfo`` marker. The tool refuses symlink paths, checkout or source paths, tracked files and
non-empty unmarked destinations. Git is required to check a populated output inside a Git checkout before
removing it. It removes an admitted output directory before the builds, so files left by an earlier build
cannot be published or satisfy a link.
"""
from __future__ import annotations

import ast
from html.parser import HTMLParser
import os
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

REPOSITORY = Path(__file__).resolve().parents[2]
ROOT_SITE = "docs/site"
# -E rereads every page, so a warning a page raised in an earlier build into the same directory repeats.
SPHINX_OPTIONS = ("-W", "--keep-going", "-E", "-q", "-b", "html")
# The directories the Sphinx HTML builder and the theme write assets, page sources and theme templates into, in
# the root's output and in each section's. Their `.html` files are not pages.
ASSET_DIRECTORIES = ("_downloads", "_images", "_sources", "_static")


def libraries(repository: Path) -> dict[str, str]:
    """``libraries`` of ``<repository>/docs/site/conf.py``: section directory name -> Sphinx sources relative to
    the repository root, in file order. ValueError when it is not assigned exactly once, is not a literal
    non-empty mapping of non-empty strings, or names a section that is not one directory name."""
    conf = repository / ROOT_SITE / "conf.py"
    tree = ast.parse(conf.read_text(encoding="utf-8"))
    values = [node.value for node in tree.body if isinstance(node, ast.Assign)
              and [getattr(target, "id", None) for target in node.targets] == ["libraries"]]
    if len(values) != 1:
        raise ValueError(f"{conf}: `libraries` is assigned {len(values)} times, not once")
    try:
        found = ast.literal_eval(values[0])
    except ValueError as error:
        raise ValueError(f"{conf}: `libraries` is not a literal: {error}") from error
    if not isinstance(found, dict) or not found:
        raise ValueError(f"{conf}: `libraries` is not a non-empty mapping")
    for section, source in found.items():
        if not (isinstance(section, str) and isinstance(source, str) and source) or \
                section in ("", ".", "..") or "/" in section or "\\" in section:
            raise ValueError(f"{conf}: `libraries` entry {section!r}: {source!r} is not a section directory name "
                             "and a source path")
    return found


def builds(repository: Path, out: Path) -> list[tuple[Path, Path]]:
    """The (sources, output) pairs of the site: the root into `out`, then each section into its directory."""
    return [(repository / ROOT_SITE, out)] + [(repository / source, out / section)
                                              for section, source in libraries(repository).items()]


class _Page(HTMLParser):
    """The `href` and `src` values and the `id` values of one HTML page."""

    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []
        self.ids: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for name, value in attrs:
            if name == "id" and value:
                self.ids.add(value)
            elif name in ("href", "src") and value is not None:
                self.links.append(value)


def broken_links(out: Path) -> list[str]:
    """Every problem of the links of the site built into `out`, in page and link order: "<page>: <link>" for a
    broken link, with the page relative to `out`; only "no pages" when `out` has no page, and only "no local links
    in <n> pages" when its pages hold no link to check. The pages are the `.html` files under `out` outside the
    ASSET_DIRECTORIES. A local link is an `href` or `src` value without a scheme or host; it is broken when its
    path, or for a directory its `index.html`, resolves outside `out` or to no file, or when its fragment names no
    `id` of the page it points at. External links are not checked."""
    out = out.resolve()
    pages = {}
    for path in sorted(out.rglob("*.html")):
        if any(part in ASSET_DIRECTORIES for part in path.relative_to(out).parent.parts):
            continue
        page = _Page()
        page.feed(path.read_text(encoding="utf-8"))
        pages[path] = page
    if not pages:
        return ["no pages"]
    broken = []
    checked = 0
    for path, page in pages.items():
        for link in page.links:
            parts = urlsplit(link)
            if parts.scheme or parts.netloc:
                continue
            checked += 1
            target = (path.parent / unquote(parts.path)).resolve() if parts.path else path
            if target.is_dir():
                target = (target / "index.html").resolve()
            fragment = unquote(parts.fragment)
            if not (target.is_relative_to(out) and target.is_file()) or (
                    fragment and target.suffix == ".html" and target not in pages) or (
                    fragment and target in pages and fragment not in pages[target].ids):
                broken.append(f"{path.relative_to(out)}: {link}")
    return broken if checked else [f"no local links in {len(pages)} pages"]


def build(repository: Path, out: Path) -> int:
    """Run every build of `builds` and check each output's index; the exit status the module docstring states."""
    try:
        plan = builds(repository, out)
    except ValueError as error:
        print(f"docs_site: {error}", file=sys.stderr)
        return 1
    for source, _ in plan:
        if not (source / "conf.py").is_file():
            print(f"docs_site: {source} has no conf.py", file=sys.stderr)
            return 1
    out = Path(os.path.abspath(out))
    repository = repository.resolve()
    if (any(path.is_symlink() for path in (out, *out.parents)) or
            repository.is_relative_to(out) or out.is_relative_to(repository / ".git") or
            any(out.is_relative_to(source.resolve()) or source.resolve().is_relative_to(out) for source, _ in plan)):
        print(f"docs_site: unsafe output path: {out}", file=sys.stderr)
        return 1
    if out.exists():
        marker = out / ".buildinfo"
        try:
            populated = out.is_dir() and any(out.iterdir())
            owned = out.is_dir() and not ((out / ".git").exists() or (out / ".git").is_symlink()) and (
                not populated or (not marker.is_symlink() and marker.is_file() and
                                  marker.read_text(encoding="utf-8").startswith("# Sphinx build info version 1\n")))
        except (OSError, UnicodeError):
            owned = False
        if not owned:
            print(f"docs_site: output is not an empty directory or a Sphinx build: {out}", file=sys.stderr)
            return 1
        if populated and out.is_relative_to(repository) and (repository / ".git").exists():
            try:
                tracked = subprocess.run(["git", "--literal-pathspecs", "-C", str(repository), "ls-files", "--",
                                          str(out.relative_to(repository))], capture_output=True)
            except OSError as error:
                print(f"docs_site: cannot check output for tracked files: {error}", file=sys.stderr)
                return 1
            if tracked.returncode or tracked.stdout:
                print(f"docs_site: output contains tracked files or cannot be checked: {out}", file=sys.stderr)
                return 1
        shutil.rmtree(out)
    for source, target in plan:
        status = subprocess.run(["sphinx-build", *SPHINX_OPTIONS, str(source), str(target)]).returncode
        if status:
            print(f"docs_site: the build of {source} failed ({status})", file=sys.stderr)
            return status
    missing = [str(target / "index.html") for _, target in plan if not (target / "index.html").is_file()]
    if missing:
        print(f"docs_site: no index after the builds: {', '.join(missing)}", file=sys.stderr)
        return 1
    problems = broken_links(out)
    for problem in problems:
        print(f"docs_site: link check: {problem}", file=sys.stderr)
    return 1 if problems else 0


def main(argv: list[str]) -> int:
    if len(argv) != 1 or argv[0].startswith("--"):
        print(__doc__.strip().splitlines()[2].strip(), file=sys.stderr)
        return 2
    return build(REPOSITORY, Path(argv[0]))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

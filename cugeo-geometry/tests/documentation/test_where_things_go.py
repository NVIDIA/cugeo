# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checks docs/implementation/where-things-go.md against the tracked tree and the Map of cugeo-geometry/AGENTS.md.

The page has one section per row of that Map. A section's first line names the row's paths
(`Root: ...`), and its one table has the header `Kind | Path | What belongs there` and lists the kinds
of code in KINDS order. Any other table line, an indented one included, is malformed.

Every Markdown link on the page resolves to a tracked file or directory, and its anchor to a heading
there. Every backticked token that looks like a path (it has a `/` or a file suffix), in a table or in
the prose, resolves to the tree: from the project root, from a path of its row's Path cell, or from
the section's root, where a bare file name may sit anywhere below it. PLACEHOLDERS lists the tokens that
name a pattern, not a file. Every AGENTS.md the row's guide cell links, and the one at the row's root,
holds a link that resolves to the page's section.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import fnmatch
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
from typing import Callable
import unittest

ROOT = Path(__file__).resolve().parents[2]

PAGE = "docs/implementation/where-things-go.md"
KINDS = ("Production code", "Public headers and ABI mirrors", "Test helpers and fakes",
         "Fault seams and interposers", "Fixtures and generators", "Oracles", "Tools")
HEADER = ("Kind", "Path", "What belongs there")
PLACEHOLDERS = {"<Area>Targets.cmake", "test_<tool>.py"}
SUFFIX = re.compile(r"\.(?:rs|py|h|hpp|cuh|cu|cpp|c|inc|toml|json|md|txt|cmake|map|tsv|sh|ya?ml)$")
TABLE_LINE = re.compile(r"^ *\|")
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")


@dataclass(frozen=True)
class Component:
    name: str
    paths: tuple[str, ...]
    guides: tuple[str, ...] = ()


def map_components(agents: str) -> list[Component]:
    """The rows of the "## Map" table of the cugeo-geometry/AGENTS.md text `agents`: each row's backticked
    paths in its first cell and the Markdown link targets in its last. Raises ValueError when the
    section is missing or lists no path."""
    section = re.search(r"^## Map\s*$(.*?)(?=^## |\Z)", agents, re.MULTILINE | re.DOTALL)
    if not section:
        raise ValueError("cugeo-geometry/AGENTS.md has no '## Map' section")
    components = []
    for line in section.group(1).splitlines():
        cells = line.strip().strip("|").split("|")
        if not line.lstrip().startswith("|") or len(cells) < 2:
            continue
        paths = tuple(path.strip("/") for path in re.findall(r"`([^`]+)`", cells[0]))
        if paths:
            guides = tuple(re.findall(r"\]\(([^)]+)\)", cells[-1]))
            components.append(Component(", ".join(paths), paths, guides))
    if not components:
        raise ValueError("the '## Map' table of cugeo-geometry/AGENTS.md lists no component path")
    return components


@dataclass
class Section:
    heading: str
    roots: tuple[str, ...]
    rows: list[tuple[str, str, str]] = field(default_factory=list)
    prose: list[str] = field(default_factory=list)


def slug(heading: str) -> str:
    """GitLab's anchor of a heading: lowercase, punctuation removed, spaces to hyphens."""
    return re.sub(r"-+", "-", re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-"))


def headings(text: str) -> set[str]:
    return {slug(match.group(1)) for match in re.finditer(r"^#+ (.+?)\s*$", text, re.MULTILINE)}


def without_fences(text: str) -> str:
    return re.sub(r"^```.*?^```[^\n]*$", "", text, flags=re.MULTILINE | re.DOTALL)


def cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().removeprefix("|").removesuffix("|").split("|")]


def parse(page: str) -> tuple[str, list[Section], list[str]]:
    """(intro, sections, malformed table lines) of the page."""
    found, malformed = [], []
    parts = re.split(r"^## ", without_fences(page), flags=re.MULTILINE)
    intro = parts[0]
    malformed += [f"intro: table line {line.strip()!r}" for line in intro.splitlines() if "|" in line.lstrip()[:1]]
    for part in parts[1:]:
        heading, _, body = part.partition("\n")
        root = re.search(r"^Root: (.+?)\.(?: |$)", body, re.MULTILINE)
        roots = tuple(path.strip("/") for path in re.findall(r"`([^`]+)`", root.group(1))) if root else ()
        section = Section(heading.strip(), roots)
        table = [line for line in body.splitlines() if line.lstrip().startswith("|")]
        for at, line in enumerate(table):
            row = cells(line)
            if not TABLE_LINE.match(line) or len(line) - len(line.lstrip(" ")) > 3:
                malformed.append(f"{section.heading}: indented table line {line.strip()!r}")
            elif len(row) != 3:
                malformed.append(f"{section.heading}: {len(row)} cells in {line.strip()!r}")
            elif at == 0:
                if tuple(row) != HEADER:
                    malformed.append(f"{section.heading}: header {row}, expected {list(HEADER)}")
            elif at == 1:
                if not all(re.fullmatch(r":?-{3,}:?", cell) for cell in row):
                    malformed.append(f"{section.heading}: no separator below the header")
            elif tuple(row) == HEADER or all(re.fullmatch(r":?-{3,}:?", cell) for cell in row):
                malformed.append(f"{section.heading}: a second table")
            else:
                section.rows.append((row[0], row[1], row[2]))
        section.prose = [line for line in body.splitlines() if not line.lstrip().startswith("|")]
        found.append(section)
    return intro, found, malformed


def tracked(root: Path) -> list[str]:
    """Every tracked file of the repository, relative to `root`: a file outside it starts with `../`."""
    listed = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "--", ":/"], check=True,
                            capture_output=True, text=True).stdout
    return [name for name in listed.split("\0") if name]


def exists(path: str, files: list[str]) -> bool:
    """A tracked file, a directory holding one, or a glob matching one."""
    path = path.rstrip("/")
    if any(character in path for character in "*?["):
        return any(fnmatch.fnmatchcase(name, path) for name in files)
    return any(name == path or name.startswith(path + "/") for name in files)


def path_like(word: str) -> bool:
    return "/" in word.strip("/") or bool(SUFFIX.search(word)) or word.endswith("/")


def resolves(word: str, bases: list[str], files: list[str]) -> bool:
    """`word` from the project root, below a base, or, with no `/`, as a file name anywhere below one."""
    word = word.removeprefix("./")
    for base in ["", *bases]:
        if exists(normalized(f"{base}/{word}") if base else word, files):
            return True
    if "/" not in word.strip("/"):
        return any(name.startswith(base.rstrip("/") + "/") and PurePosixPath(name).name == word
                   for base in bases for name in files)
    return any(name.startswith(base.rstrip("/") + "/") and name.endswith("/" + word.rstrip("/"))
               for base in bases for name in files)


def normalized(path: str) -> str:
    return os.path.normpath(path).replace(os.sep, "/")


def token_problems(where: str, text: str, bases: list[str], files: list[str]) -> list[str]:
    found = []
    for token in re.findall(r"`([^`\n]+)`", text):
        if token in PLACEHOLDERS:
            continue
        for word in token.split():
            if path_like(word) and not resolves(word, bases, files):
                found.append(f"{where}: {word} is not in the tree")
    return found


def link_problems(source: str, text: str, files: list[str], read: Callable[[str], str | None]) -> list[str]:
    """Every relative link in `text`, a file at `source`, that names no tracked path or no heading there."""
    found = []
    for target in LINK.findall(without_fences(text)):
        if re.match(r"[a-z]+:", target):
            continue
        path, _, anchor = target.partition("#")
        resolved = normalized(str(PurePosixPath(source).parent / path)) if path else source
        if not exists(resolved, files):
            found.append(f"{source}: link {target} names no tracked path")
        elif anchor:
            text_there = read(resolved) if resolved.endswith(".md") else None
            if text_there is None or anchor not in headings(text_there):
                found.append(f"{source}: link {target} names no heading of {resolved}")
    return found


def links_to(source: str, text: str, page: str, anchor: str) -> bool:
    for target in LINK.findall(text):
        path, _, there = target.partition("#")
        if path and normalized(str(PurePosixPath(source).parent / path)) == page and there == anchor:
            return True
    return False


def problems(page: str, agents: str, files: list[str], read: Callable[[str], str | None]) -> list[str]:
    """Every way the page disagrees with the tree and the map; `read` returns a tracked file's text."""
    intro, found_sections, found = parse(page)
    found += token_problems("intro", intro, [], files)
    found += link_problems(PAGE, page, files, read)
    by_roots = {}
    for section in found_sections:
        if not section.roots:
            found.append(f"{section.heading}: no 'Root:' line")
            continue
        by_roots.setdefault(section.roots, []).append(section)
        roots = list(section.roots)
        found += token_problems(section.heading, "\n".join(section.prose), roots, files)
        kinds = list(dict.fromkeys(kind for kind, _, _ in section.rows))
        if kinds != list(KINDS):
            found.append(f"{section.heading}: kinds {kinds}, expected {list(KINDS)}")
        for kind, cell, description in section.rows:
            paths = re.findall(r"`([^`]+)`", cell)
            if cell != "none" and not paths:
                found.append(f"{section.heading}: {kind}: no path in {cell!r}")
            for path in paths:
                if not exists(path, files):
                    found.append(f"{section.heading}: {kind}: {path} is not in the tree")
            bases = [*paths, *(str(PurePosixPath(path).parent) for path in paths), *roots]
            found += token_problems(f"{section.heading}: {kind}", description, bases, files)
    for component in map_components(agents):
        matches = by_roots.pop(component.paths, [])
        if len(matches) != 1:
            found.append(f"{component.name}: {len(matches)} sections, expected 1")
            continue
        anchor = slug(matches[0].heading)
        guides = {normalized(guide.split("#")[0]) for guide in component.guides
                  if guide.split("#")[0].endswith("AGENTS.md")}
        guides |= {f"{path}/AGENTS.md" for path in component.paths if f"{path}/AGENTS.md" in files}
        for guide in sorted(guides):
            text = read(guide)
            if text is None or not links_to(guide, text, PAGE, anchor):
                found.append(f"{component.name}: {guide} does not link {PAGE}#{anchor}")
            else:
                found += [problem for problem in link_problems(guide, text, files, read) if "where-things-go" in problem]
    for roots in by_roots:
        found.append(f"section for {', '.join(roots)} names no component of the AGENTS.md Map")
    return found


def read_tracked(path: str) -> str | None:
    target = ROOT / path
    return target.read_text() if target.is_file() else None


class WhereThingsGoTests(unittest.TestCase):
    def setUp(self) -> None:
        self.page = (ROOT / PAGE).read_text()
        self.agents = (ROOT / "AGENTS.md").read_text()
        self.files = tracked(ROOT)

    def check(self, page: str | None = None, read=read_tracked, agents: str | None = None) -> list[str]:
        return problems(self.page if page is None else page, self.agents if agents is None else agents,
                        self.files, read)

    def replaced(self, old: str, new: str) -> str:
        self.assertEqual(self.page.count(old), 1, old)
        return self.page.replace(old, new)

    def test_page_matches_the_tree_and_the_root_map(self) -> None:
        self.assertEqual(self.check(), [])
        self.assertEqual(len(parse(self.page)[1]), len(map_components(self.agents)))

    def test_a_path_missing_from_the_tree_fails(self) -> None:
        page = self.replaced("`crates/plan/src/catalog.rs`", "`crates/plan/src/no_such_catalog.rs`")
        self.assertEqual(self.check(page),
                         ["cugeo-geometry-plan: Production code: crates/plan/src/no_such_catalog.rs is not in the tree"])

    def test_an_untracked_path_fails(self) -> None:
        files = [name for name in self.files if name != "crates/plan/src/catalog.rs"]
        self.assertEqual(problems(self.page, self.agents, files, read_tracked),
                         ["cugeo-geometry-plan: Production code: crates/plan/src/catalog.rs is not in the tree"])

    def test_a_glob_that_matches_nothing_fails(self) -> None:
        page = self.replaced("| Oracles | `tools/*_file_fixture.py` |", "| Oracles | `tools/*_no_such_fixture.py` |")
        self.assertEqual(self.check(page),
                         ["cugeo-geometry-execution: Oracles: tools/*_no_such_fixture.py is not in the tree"])

    def test_a_missing_path_in_a_description_fails(self) -> None:
        page = self.replaced("`tools/geometry_unary_union_fixture.py`", "`tools/no_such_names_fixture.py`")
        self.assertEqual(len(self.check(page)), 1)
        self.assertRegex(self.check(page)[0], r": tools/no_such_names_fixture\.py is not in the tree$")

    def test_a_missing_bare_file_name_in_a_description_fails(self) -> None:
        page = self.replaced("`test_support.hpp`", "`no_such_support.hpp`")
        self.assertEqual(len(self.check(page)), 1)
        self.assertRegex(self.check(page)[0], r": no_such_support\.hpp is not in the tree$")

    def test_a_bare_file_name_from_another_component_fails(self) -> None:
        page = self.replaced("with `test_support.hpp`", "with `geoparquet.cpp`")
        self.assertEqual(self.check(page), ["cudf-interop: Fixtures and generators: geoparquet.cpp is not in the tree"])

    def test_a_missing_path_in_the_intro_fails(self) -> None:
        page = self.replaced("`backends/cudf/tests/live_stage_context.hpp` already", "`backends/cudf/tests/no_such_context.hpp` already")
        self.assertEqual(self.check(page), ["intro: backends/cudf/tests/no_such_context.hpp is not in the tree"])
        page = self.replaced("`tests/documentation/test_where_things_go.py`",
                             "`tests/documentation/test_no_such_map.py`")
        self.assertEqual(self.check(page),
                         ["intro: tests/documentation/test_no_such_map.py is not in the tree"])

    def test_a_placeholder_needs_its_allow_list_entry(self) -> None:
        self.assertIn("test_<tool>.py", self.page)
        PLACEHOLDERS.discard("test_<tool>.py")
        self.addCleanup(PLACEHOLDERS.add, "test_<tool>.py")
        self.assertRegex("\n".join(self.check()), r": test_<tool>\.py is not in the tree")

    def test_an_indented_table_line_fails(self) -> None:
        page = self.replaced("| Production code | `crates/plan/src/catalog.rs`",
                             "    | Production code | `crates/plan/src/MISSING.rs`")
        self.assertIn("cugeo-geometry-plan: indented table line", "\n".join(self.check(page)))

    def test_markdown_indentation_of_a_table_line_is_accepted(self) -> None:
        page = self.replaced("| Production code | `crates/plan/src/catalog.rs`",
                             "  | Production code | `crates/plan/src/MISSING.rs`")
        self.assertEqual(self.check(page),
                         ["cugeo-geometry-plan: Production code: crates/plan/src/MISSING.rs is not in the tree"])

    def test_a_row_with_another_number_of_cells_fails(self) -> None:
        page = self.replaced("| Production code | `crates/plan/src/catalog.rs` |",
                             "| Production code | `crates/plan/src/MISSING.rs` | extra |")
        found = self.check(page)
        self.assertEqual(len(found), 1, found)
        self.assertRegex(found[0], r"^cugeo-geometry-plan: 4 cells in ")

    def test_a_wrong_header_or_a_missing_separator_fails(self) -> None:
        start = self.page.index("## cugeo-geometry-plan")
        header = self.page.index("| Kind | Path | What belongs there |", start)
        page = self.page[:header] + "| Kind | Where | What belongs there |" + self.page[header + 36:]
        self.assertEqual(self.check(page),
                         ["cugeo-geometry-plan: header ['Kind', 'Where', 'What belongs there'], expected "
                          "['Kind', 'Path', 'What belongs there']"])
        separator = self.page.index("| --- | --- | --- |", start)
        page = self.page[:separator] + self.page[separator + len("| --- | --- | --- |\n"):]
        self.assertIn("cugeo-geometry-plan: no separator below the header", self.check(page))

    def test_a_table_line_in_the_intro_fails(self) -> None:
        page = self.replaced("\n## cugeo-geometry-plan", "\n| Kind | Path |\n\n## cugeo-geometry-plan")
        self.assertEqual(self.check(page), ["intro: table line '| Kind | Path |'"])

    def test_a_cell_with_no_path_and_not_none_fails(self) -> None:
        page = self.replaced("| Oracles | none | Documentation only |", "| Oracles | documentation | Documentation only |")
        self.assertEqual(self.check(page), ["docs: Oracles: no path in 'documentation'"])

    def test_kinds_out_of_order_or_extra_fail(self) -> None:
        page = self.replaced("| Oracles | none | Documentation only |\n",
                             "| Oracles | none | Documentation only |\n| Shims | none | none |\n")
        self.assertEqual(len(self.check(page)), 1)
        self.assertIn("docs: kinds", self.check(page)[0])
        start = self.page.index("## docs")
        tools_row = re.search(r"^\| Tools \|[^\n]*\n", self.page[start:], re.MULTILINE)
        oracles_row = re.search(r"^\| Oracles \|[^\n]*\n", self.page[start:], re.MULTILINE)
        page = (self.page[:start + oracles_row.start()] + tools_row.group() + oracles_row.group()
                + self.page[start + oracles_row.end():start + tools_row.start()] + self.page[start + tools_row.end():])
        self.assertEqual(len(self.check(page)), 1)
        self.assertIn("docs: kinds", self.check(page)[0])

    def test_a_missing_section_fails(self) -> None:
        start = self.page.index("## cudf-interop")
        page = self.page[:start] + self.page[self.page.index("## cugeo-geometry-velox"):]
        self.assertEqual(self.check(page), ["backends/cudf-interop: 0 sections, expected 1"])

    def test_a_section_for_no_map_row_fails(self) -> None:
        page = self.page + "\n## scratch\n\nRoot: `scratch`.\n"
        self.assertIn("section for scratch names no component of the AGENTS.md Map", self.check(page))

    def test_a_missing_kind_fails(self) -> None:
        page = re.sub(r"^\| Oracles \| `common/metadata/[^\n]*\n", "", self.page, flags=re.MULTILINE)
        self.assertEqual(len(self.check(page)), 1)
        self.assertIn("metadata: kinds", self.check(page)[0])

    def test_an_unlinked_section_fails(self) -> None:
        def read(path: str) -> str | None:
            text = read_tracked(path)
            return text.replace("where-things-go.md#cudf-interop", "where-things-go.md") if text else text

        self.assertEqual(self.check(read=read),
                         ["backends/cudf-interop: backends/cudf-interop/AGENTS.md does not link "
                          "docs/implementation/where-things-go.md#cudf-interop"])

    def test_a_guide_link_that_does_not_resolve_to_the_page_fails(self) -> None:
        def read(path: str) -> str | None:
            text = read_tracked(path)
            if path == "backends/cudf-interop/AGENTS.md":
                return text.replace("../../docs/implementation/where-things-go.md#cudf-interop",
                                    "../../../MISSING/where-things-go.md#cudf-interop")
            return text

        self.assertEqual(self.check(read=read),
                         ["backends/cudf-interop: backends/cudf-interop/AGENTS.md does not link "
                          "docs/implementation/where-things-go.md#cudf-interop"])

    def test_the_guide_at_a_row_root_is_checked_without_a_guide_link(self) -> None:
        def read(path: str) -> str | None:
            text = read_tracked(path)
            return text.replace("where-things-go.md#docs", "where-things-go.md") if path == "docs/AGENTS.md" else text

        self.assertNotIn("](docs/AGENTS.md", self.agents.split("| `docs` |")[1].split("\n")[0])
        self.assertEqual(self.check(read=read),
                         ["docs: docs/AGENTS.md does not link docs/implementation/where-things-go.md#docs"])

    def test_a_page_link_without_a_target_or_heading_fails(self) -> None:
        page = self.replaced("[cudf-interop](#cudf-interop)", "[cudf-interop](#no-such-section)")
        self.assertEqual(self.check(page), [f"{PAGE}: link #no-such-section names no heading of {PAGE}"])
        page = self.replaced("](../../AGENTS.md#map)", "](../../NO_SUCH.md#map)")
        self.assertEqual(self.check(page), [f"{PAGE}: link ../../NO_SUCH.md#map names no tracked path"])

    def test_an_empty_page_fails(self) -> None:
        self.assertEqual(len(self.check("")), len(map_components(self.agents)))

    def test_slug_follows_gitlab(self) -> None:
        self.assertEqual(slug("cugeo (Python)"), "cugeo-python")
        self.assertEqual(slug("cugeo_geometry_execution (Python)"), "cugeo_geometry_execution-python")
        self.assertEqual(slug("include and src"), "include-and-src")


if __name__ == "__main__":
    unittest.main()

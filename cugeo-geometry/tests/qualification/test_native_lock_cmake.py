# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Each stock-libcudf lock's CMake meets every CMake floor the repository's CMake sources state.

``tools/build_native.sh`` configures every native tree with the CMake the lock of the host's conda platform
pins; its ``case $(uname -m)`` maps each host architecture to a platform, and each platform has its own
lock. Its ``SPEC``, with ``$PLATFORM`` expanded, is what the ``lock`` step re-solves and its
``PINNED_<platform>`` (``-`` spelled ``_``) the builds that step holds. The check reads every tracked
``CMakeLists.txt``, ``*.cmake`` and ``*.cmake.in`` with ``#`` and ``#[[...]]`` comments removed, and
takes every occurrence of the tokens ``cmake_minimum_required``, ``cmake_policy``, ``CMAKE_VERSION`` and
``CMAKE_<MAJOR|MINOR|PATCH|TWEAK>_VERSION``, inside identifiers and strings included:

- a direct ``cmake_minimum_required(VERSION min[...max] [FATAL_ERROR])`` or ``cmake_policy(VERSION
  min[...max])`` states the floor ``min``; a direct ``cmake_policy`` call with another subcommand states none;
- a standalone ``CMAKE_VERSION`` or ``${CMAKE_VERSION}``, optionally quoted, compared by ``VERSION_LESS`` or
  ``VERSION_GREATER_EQUAL`` with a literal ``X`` states the floor ``X``, and by ``VERSION_LESS_EQUAL`` or
  ``VERSION_GREATER`` the exclusive floor ``X``, whichever branch fails;
- every other occurrence (``cmake_language(CALL ...)``, a command or variable name held in a variable, any
  other use) raises ``ValueError`` naming ``path:line``, unless ``NOT_FLOORS`` lists that line with its reason.

SPEC's one cmake entry is ``cmake`` plus ``|``-separated alternatives, each ``>=V``, ``>=V,<W`` or ``<W``;
every alternative needs a ``>=`` bound meeting the highest floor, and any other syntax raises. The lock's
``# Spec:`` and ``# Pinned:`` headers equal its platform's SPEC and PINNED, its ``# platform:`` header names
that platform, and each ``name==version=build`` pin names a
package of the lock. The lock's packages are its active rows, as conda's explicit reader takes them: every
non-blank line other than ``#`` comments and ``@EXPLICIT`` must be a package URL, and exactly one names
``cmake``. A missing or repeated header, block, package or cmake entry raises.
"""

import platform
import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCKS = "backends/cudf/dependencies"
BUILDER = "tools/build_native.sh"

NOT_FLOORS = {
    ("backends/cudf/CMakeLists.txt", '"configs require 4.0; this is CMake ${CMAKE_VERSION}. "'):
        "message text that reports the running CMake",
    ("backends/cudf/cmake/GenerateBuildIdentity.cmake",
     "cmake.realpath CUGEO_GEOMETRY_CUDF_CMAKE_PATH cmake.version CMAKE_VERSION cmake.sha256 CUGEO_GEOMETRY_CUDF_CMAKE_SHA256"):
        "records the running CMake's version in the build identity",
}

VERSION = r"[0-9]+(?:\.[0-9]+){0,3}"
TOKEN = re.compile(r"(?i:cmake_minimum_required|cmake_policy)|CMAKE_VERSION|CMAKE_(?:MAJOR|MINOR|PATCH|TWEAK)_VERSION")
WORD = re.compile(r"[A-Za-z0-9_]")
CALL = re.compile(r"\s*\(([^()]*)\)")
MINIMUM_ARGS = re.compile(rf'\s*VERSION\s+("?)({VERSION})(?:\.\.\.{VERSION})?\1(?:\s+FATAL_ERROR)?\s*')
POLICY_ARGS = re.compile(rf'\s*VERSION\s+("?)({VERSION})(?:\.\.\.{VERSION})?\1\s*')
COMPARISON = re.compile(rf'"?\s+(VERSION_LESS|VERSION_LESS_EQUAL|VERSION_GREATER|VERSION_GREATER_EQUAL)\s+("?)({VERSION})\2(?=[\s)])')
EXCLUSIVE = {"VERSION_LESS_EQUAL", "VERSION_GREATER"}
HOST_PLATFORM = re.compile(r"^  ([A-Za-z0-9_]+)\) PLATFORM=([a-z0-9-]+) ;;$", re.MULTILINE)
LOCK_ROW = re.compile(r"https://\S+/([^/#\s]+)\.(?:conda|tar\.bz2)(?:#[0-9a-f]+)?")
PIN = re.compile(r"([A-Za-z0-9_.-]+)==([^=\s]+)=([^=\s]+)")
SPEC_ALTERNATIVE = re.compile(rf">=({VERSION})(?:,<{VERSION})?|<{VERSION}")


def version(text):
    if not re.fullmatch(VERSION, text):
        raise ValueError(f"{text!r} is not a dotted numeric version")
    parts = tuple(int(part) for part in text.split("."))
    return parts + (0,) * (4 - len(parts))


def dotted(parts):
    return ".".join(map(str, parts[:3] if parts[3] == 0 else parts))


def bracket_end(text, start):
    """Returns the index past the ``]=*]`` that closes the ``[=*[`` at ``start``, or None if none opens there."""
    opening = re.match(r"\[(=*)\[", text[start:])
    if not opening:
        return None
    close = text.find(f"]{opening.group(1)}]", start + len(opening.group(0)))
    if close < 0:
        raise ValueError("unterminated CMake bracket argument or comment")
    return close + len(opening.group(1)) + 2


def without_comments(text):
    """Returns ``text`` with CMake comments blanked; quoted and bracket arguments and line numbers are kept."""
    out, i, quoted = [], 0, False
    while i < len(text):
        char = text[i]
        if char == "\\":
            out.append(text[i:i + 2])
            i += 2
            continue
        if char == '"':
            quoted = not quoted
        elif char == "#" and not quoted:
            end = bracket_end(text, i + 1)
            if end is None:
                end = text.find("\n", i)
                end = len(text) if end < 0 else end
            out.append("\n" * text.count("\n", i, end))
            i = end
            continue
        elif char == "[" and not quoted and (end := bracket_end(text, i)) is not None:
            out.append(text[i:end])
            i = end
            continue
        out.append(char)
        i += 1
    return "".join(out)


def floors(path, text):
    """Returns ``[(version, exclusive, "path:line")]`` for every floor ``text`` states."""
    code = without_comments(text)
    lines = code.split("\n")
    found = []

    def site(position):
        line = code.count("\n", 0, position) + 1
        return line, f"{path}:{line}"

    def unrecognized(position, what):
        line, where = site(position)
        if (path, lines[line - 1].strip()) not in NOT_FLOORS:
            raise ValueError(f"{where}: {what} is not a CMake floor form this check reads")

    for token in TOKEN.finditer(code):
        name, start, end = token.group(), token.start(), token.end()
        before, after = code[start - 1:start], code[end:end + 1]
        floor = None
        if not WORD.fullmatch(before or " ") and not WORD.fullmatch(after or " "):
            if name.lower() in ("cmake_minimum_required", "cmake_policy"):
                call = CALL.match(code, end)
                if call and name.lower() == "cmake_policy" and not re.match(r"\s*VERSION\b", call.group(1), re.IGNORECASE):
                    continue
                args = call and (MINIMUM_ARGS if name.lower() == "cmake_minimum_required" else POLICY_ARGS).fullmatch(call.group(1))
                floor = (version(args.group(2)), False) if args else None
            elif name == "CMAKE_VERSION":
                braced = code[start - 2:start] == "${" and after == "}"
                comparison = COMPARISON.match(code, end + braced)
                floor = (version(comparison.group(3)), comparison.group(1) in EXCLUSIVE) if comparison else None
        if floor is None:
            unrecognized(start, f"this use of {name}")
            continue
        found.append((*floor, site(start)[1]))
    return found


def highest_floor(sources):
    """Returns ``(version, exclusive, "path:line")`` of the most demanding floor in ``{path: text}``."""
    found = [floor for path, text in sorted(sources.items()) for floor in floors(path, text)]
    if not found:
        raise ValueError("no CMake source states a floor")
    return max(found)


def meets(candidate, floor, exclusive):
    return candidate > floor or (candidate == floor and not exclusive)


def locked_packages(lock_text):
    """Returns the ``name-version-build`` of each active lock row; raises on a row that is not a package URL."""
    packages = []
    for number, line in enumerate(lock_text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#") or line == "@EXPLICIT":
            continue
        row = LOCK_ROW.fullmatch(line)
        if not row or row.group(1).count("-") < 2:
            raise ValueError(f"lock line {number} is not a package URL")
        packages.append(row.group(1))
    return packages


def locked_cmake(lock_text):
    found = [package.rsplit("-", 2)[1] for package in locked_packages(lock_text) if package.rsplit("-", 2)[0] == "cmake"]
    if len(found) != 1:
        raise ValueError(f"the lock pins {len(found)} cmake packages, expected 1")
    return version(found[0])


def builder_platforms(builder_text):
    """Returns ``{uname -m: conda platform}`` from the builder's host case."""
    found = dict(HOST_PLATFORM.findall(builder_text))
    if not found:
        raise ValueError(f"{BUILDER} maps no host architecture to a conda platform")
    return found


def lock_path(platform_name):
    return f"{LOCKS}/stock-libcudf-{platform_name}.lock"


def builder_array(builder_text, name):
    blocks = re.findall(rf"^{name}=\(\n(.*?)^\)", builder_text, re.MULTILINE | re.DOTALL)
    if len(blocks) != 1:
        raise ValueError(f"{BUILDER} has {len(blocks)} {name}=( ... ) blocks, expected 1")
    entries = re.findall(r'^\s*"([^"]+)"\s*$', blocks[0], re.MULTILINE)
    if len(entries) != len(blocks[0].strip().splitlines()):
        raise ValueError(f"{BUILDER} {name} has a line that is not one quoted entry")
    return entries


def lock_header(lock_text, name):
    prefix = f"# {name}: "
    lines = [line for line in lock_text.splitlines() if line.startswith(prefix) or line == prefix.rstrip()]
    if len(lines) != 1:
        raise ValueError(f"the lock has {len(lines)} '{prefix}' header lines, expected 1")
    return lines[0][len(prefix):].split()


def spec_cmake_bounds(spec):
    """Returns the ``>=`` bound of each alternative of the one ``cmake`` spec, None where it has none."""
    cmake = [entry for entry in spec if re.match(r"cmake(?![\w-])", entry)]
    if len(cmake) != 1:
        raise ValueError(f"the spec names cmake {len(cmake)} times, expected 1")
    constraint = cmake[0][len("cmake"):]
    if not constraint:
        return [None]
    bounds = []
    for alternative in constraint.split("|"):
        match = SPEC_ALTERNATIVE.fullmatch(alternative)
        if not match:
            raise ValueError(f"SPEC entry {cmake[0]!r}: {alternative!r} is not >=V, >=V,<W or <W")
        bounds.append(version(match.group(1)) if match.group(1) else None)
    return bounds


def problems(sources, builder_text, lock_text, platform_name):
    floor, exclusive, where = highest_floor(sources)
    stated = f"{'above ' if exclusive else ''}{dotted(floor)} at {where}"
    if platform_name not in builder_platforms(builder_text).values():
        raise ValueError(f"{BUILDER} maps no host architecture to {platform_name}")
    spec = [entry.replace("$PLATFORM", platform_name) for entry in builder_array(builder_text, "SPEC")]
    pinned = builder_array(builder_text, "PINNED_" + platform_name.replace("-", "_"))
    found = []
    if lock_header(lock_text, "platform") != [platform_name]:
        found.append(f"the lock's '# platform:' header is not {platform_name}; rerun its lock step on that platform")
    locked = locked_cmake(lock_text)
    if not meets(locked, floor, exclusive):
        found.append(f"the lock pins CMake {dotted(locked)}; the floor is {stated}")
    if not all(bound is not None and meets(bound, floor, exclusive) for bound in spec_cmake_bounds(spec)):
        found.append(f"{BUILDER} SPEC lets the lock step pick CMake below the floor {stated}")
    if lock_header(lock_text, "Spec") != spec:
        found.append(f"the lock's '# Spec:' header differs from {BUILDER} SPEC; rerun its lock step")
    if lock_header(lock_text, "Pinned") != pinned:
        found.append(f"the lock's '# Pinned:' header differs from {BUILDER} PINNED; rerun its lock step")
    packages = set(locked_packages(lock_text))
    for pin in pinned:
        match = PIN.fullmatch(pin)
        if not match:
            raise ValueError(f"{BUILDER} PINNED entry {pin!r} is not name==version=build")
        if "-".join(match.groups()) not in packages:
            found.append(f"{BUILDER} PINNED holds {pin}, which the lock does not contain")
    return found


def tracked_sources():
    names = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "-z", "--", "*CMakeLists.txt", "*.cmake", "*.cmake.in"],
        check=True, capture_output=True, text=True,
    ).stdout.split("\0")
    return {name: (ROOT / name).read_text() for name in names if name}


class NativeLockCmakeFloor(unittest.TestCase):
    """The checks of every platform's lock, and the checker's cases on the lock of the host's platform."""

    @classmethod
    def setUpClass(cls):
        cls.sources = tracked_sources()
        cls.builder = (ROOT / BUILDER).read_text()
        cls.platforms = builder_platforms(cls.builder)
        cls.platform = cls.platforms[platform.machine()]
        cls.pinned_name = "PINNED_" + cls.platform.replace("-", "_")
        cls.lock = (ROOT / lock_path(cls.platform)).read_text()
        cls.locked = dotted(locked_cmake(cls.lock))
        cls.spec_cmake = re.search(r'"(cmake[^"]*)"', cls.builder).group(1)

    def with_spec_cmake(self, entry):
        return (self.builder.replace(f'"{self.spec_cmake}"', f'"{entry}"'),
                self.lock.replace(f" {self.spec_cmake} ", f" {entry} ", 1))

    def with_lock_cmake(self, text):
        return self.lock.replace(f"/cmake-{self.locked}-", f"/cmake-{text}-")

    def test_every_platform_lock_meets_the_highest_stated_floor_and_its_builder_entries(self):
        self.assertEqual(sorted(path.name for path in (ROOT / LOCKS).glob("stock-libcudf-*.lock")),
                         sorted(Path(lock_path(name)).name for name in self.platforms.values()))
        for name in self.platforms.values():
            with self.subTest(platform=name):
                lock = (ROOT / lock_path(name)).read_text()
                self.assertEqual(problems(self.sources, self.builder, lock, name), [])

    def test_a_lock_of_another_platform_fails(self):
        other = self.lock.replace(f"# platform: {self.platform}\n", "# platform: linux-ppc64le\n", 1)
        found = problems(self.sources, self.builder, other, self.platform)
        self.assertEqual(len(found), 1, found)
        self.assertIn("'# platform:' header is not", found[0])

    def test_commented_lock_rows_are_not_packages(self):
        cmake_line = next(line for line in self.lock.splitlines() if f"/cmake-{self.locked}-" in line)
        lock = self.lock.replace(cmake_line, cmake_line + "\n# " + cmake_line.replace(f"/cmake-{self.locked}-", "/cmake-3.0.0-"))
        self.assertEqual(problems(self.sources, self.builder, lock, self.platform), [])

    def test_every_listed_non_floor_line_is_tracked(self):
        lines = {(path, line.strip()) for path, text in self.sources.items() for line in text.splitlines()}
        self.assertEqual(set(NOT_FLOORS) - lines, set())

    def test_a_lock_pinning_cmake_below_the_floor_fails(self):
        found = problems(self.sources, self.builder, self.with_lock_cmake("3.31.6"), self.platform)
        self.assertEqual(len(found), 1, found)
        self.assertRegex(found[0], r"^the lock pins CMake 3\.31\.6; the floor is 4\.0\.0 at .+:\d+$")

    def test_a_lock_at_an_inclusive_floor_passes_and_at_an_exclusive_floor_fails(self):
        builder, lock = self.with_spec_cmake("cmake>=4.0")
        lock = lock.replace(f"/cmake-{self.locked}-", "/cmake-4.0.0-")
        inclusive = "cmake_minimum_required(VERSION 4.0)\n"
        self.assertEqual(problems({"a/CMakeLists.txt": inclusive}, builder, lock, self.platform), [])
        exclusive = inclusive + "if(CMAKE_VERSION VERSION_LESS_EQUAL 4.0)\nendif()\n"
        found = problems({"a/CMakeLists.txt": exclusive}, builder, lock, self.platform)
        self.assertEqual(found, [
            "the lock pins CMake 4.0.0; the floor is above 4.0.0 at a/CMakeLists.txt:2",
            f"{BUILDER} SPEC lets the lock step pick CMake below the floor above 4.0.0 at a/CMakeLists.txt:2",
        ])

    def test_every_floor_form_above_the_lock_fails(self):
        major, minor, patch, _ = version(self.locked)
        above = f"{major}.{minor}.{patch + 1}"
        forms = (
            f"cmake_minimum_required(VERSION {above})",
            f'cmake_minimum_required(VERSION "{above}")',
            f"cmake_minimum_required(VERSION {above}...{major + 1}.0)",
            f"cmake_minimum_required(VERSION {above} FATAL_ERROR)",
            f"CMAKE_MINIMUM_REQUIRED ( VERSION {above} )",
            f"if(CMAKE_VERSION VERSION_LESS {above})\nendif()",
            f'if(CMAKE_VERSION VERSION_LESS "{above}")\nendif()',
            f"if(${{CMAKE_VERSION}} VERSION_LESS {above})\nendif()",
            f'if("${{CMAKE_VERSION}}" VERSION_LESS {above})\nendif()',
            f"if(NOT CMAKE_VERSION VERSION_GREATER_EQUAL {above})\nendif()",
            f"if(NOT CMAKE_VERSION\n    VERSION_GREATER_EQUAL {above})\nendif()",
            f"if(CMAKE_VERSION VERSION_LESS_EQUAL {self.locked})\nendif()",
            f"if(NOT CMAKE_VERSION VERSION_GREATER {self.locked})\nendif()",
            f'set(mark "#") if(CMAKE_VERSION VERSION_LESS {above})\nendif()',
            f"set(mark [[#]]) if(CMAKE_VERSION VERSION_LESS {above})\nendif()",
            f"cmake_policy(VERSION {above})",
            f"cmake_policy(VERSION {above}...{major + 1}.0)",
            f'cmake_language(EVAL CODE "cmake_minimum_required(VERSION {above})")',
        )
        for path in ("backends/cudf/CMakeLists.txt", "backends/cudf-interop/cmake/cugeo_geometry_cudf_interop-config.cmake.in"):
            for form in forms:
                with self.subTest(path=path, form=form):
                    sources = {**self.sources, path: self.sources[path] + form + "\n"}
                    found = problems(sources, self.builder, self.lock, self.platform)
                    self.assertTrue(any(item.startswith("the lock pins") and f"at {path}:" in item for item in found), found)

    def test_a_range_floor_is_its_minimum_and_other_policy_calls_state_none(self):
        major = version(self.locked)[0]
        for form in (f"cmake_minimum_required(VERSION 3.28...{major + 5}.0)", f"cmake_policy(VERSION 3.28...{major + 5}.0)",
                     "cmake_policy(SET CMP0167 NEW)", "cmake_policy(PUSH)"):
            with self.subTest(form=form):
                sources = {**self.sources, "probe/CMakeLists.txt": form + "\n"}
                self.assertEqual(problems(sources, self.builder, self.lock, self.platform), [])

    def test_floors_inside_comments_are_not_floors(self):
        for comment in ("# cmake_minimum_required(VERSION 99)", "#[[\ncmake_minimum_required(VERSION 99)\n]]",
                        "#[==[ if(CMAKE_VERSION VERSION_LESS 99) ]==]", "set(x 1) # if(CMAKE_VERSION VERSION_LESS 99)",
                        'set(x [=[ " ]=]) # cmake_minimum_required(VERSION 99)'):
            with self.subTest(comment=comment):
                sources = {**self.sources, "probe/CMakeLists.txt": comment + "\n"}
                self.assertEqual(problems(sources, self.builder, self.lock, self.platform), [])

    def test_an_unrecognized_floor_form_raises_naming_its_line(self):
        forms = (
            "cmake_minimum_required(VERSION ${_floor})",
            "cmake_minimum_required(VERSION @CMAKE_FLOOR@)",
            "cmake_minimum_required(4.0)",
            "cmake_minimum_required(VERSION 4.0 POLICY)",
            "cmake_minimum_required(VERSION 4.0\n",
            "if(CMAKE_VERSION VERSION_LESS ${_floor})\nendif()",
            "if(CMAKE_VERSION VERSION_EQUAL 99.0)\nendif()",
            "if(99.0 VERSION_GREATER CMAKE_VERSION)\nendif()",
            "if(CMAKE_VERSION LESS 99)\nendif()",
            "if(CMAKE_MAJOR_VERSION LESS 99)\nendif()",
            'message(STATUS "${CMAKE_VERSION}")',
            '"configs require 4.0; this is CMake ${CMAKE_VERSION}. "',
            "cmake_language(CALL cmake_minimum_required VERSION 99.0)",
            "cmake_language(CALL cmake_policy VERSION 99.0)",
            "cmake_language(CALL CMAKE_MINIMUM_REQUIRED VERSION 99.0)",
            "set(command cmake_minimum_required)",
            "cmake_policy(VERSION ${_floor})",
            "cmake_policy",
            "set(running CMAKE_VERSION)",
            'set(running "${CMAKE_VERSION}")',
            "if($ENV{CMAKE_VERSION} VERSION_LESS 99.0)\nendif()",
            "if(MY_CMAKE_VERSION VERSION_LESS 99.0)\nendif()",
            "my_cmake_minimum_required(VERSION 99.0)",
            "cmake_minimum_required_at(VERSION 99.0)",
        )
        for form in forms:
            with self.subTest(form=form):
                sources = {**self.sources, "probe/x.cmake.in": "set(a 1)\n" + form + "\n"}
                with self.assertRaisesRegex(ValueError, re.escape("probe/x.cmake.in:2:")):
                    problems(sources, self.builder, self.lock, self.platform)

    def test_a_spec_with_an_alternative_below_the_floor_or_unbounded_fails(self):
        for entry in ("cmake>=3.30.4", "cmake", "cmake<5", "cmake>=4.0|<4.0", "cmake>=4.4|>=3.0", "cmake>=3.9,<5"):
            with self.subTest(entry=entry):
                found = problems(self.sources, *self.with_spec_cmake(entry), self.platform)
                self.assertEqual(len(found), 1, found)
                self.assertIn("SPEC lets the lock step pick CMake below the floor 4.0.0", found[0])

    def test_a_spec_whose_every_alternative_meets_the_floor_passes(self):
        for entry in ("cmake>=4.0", "cmake>=4.4", "cmake>=4.0,<5", "cmake>=4.0|>=4.2,<5"):
            with self.subTest(entry=entry):
                self.assertEqual(problems(self.sources, *self.with_spec_cmake(entry), self.platform), [])

    def test_unsupported_spec_syntax_raises(self):
        for entry in ("cmake>4.0", "cmake=4.4", "cmake==4.4.4", "cmake 4.*", "cmake>=4.0,>=3.0",
                      "cmake>=4.0,<5,<6", "cmake[version='>=4']", "cmake>=4.0|", "cmake>=4.x", "cmake>=4.0,!=4.1"):
            with self.subTest(entry=entry), self.assertRaises(ValueError):
                problems(self.sources, *self.with_spec_cmake(entry), self.platform)

    def test_a_lock_header_that_differs_from_the_builder_fails(self):
        cases = [
            (self.lock.replace(" ninja ", " ninja=1.12 ", 1), "'# Spec:' header differs"),
            (self.lock.replace("# Pinned: ", "# Pinned: zlib==1.3.1=h0_0 ", 1), "'# Pinned:' header differs"),
        ]
        pin = builder_array(self.builder, self.pinned_name)[0]
        name, version_text, build = PIN.fullmatch(pin).groups()
        row = f"/{name}-{version_text}-{build}."
        self.assertEqual(self.lock.count(row), 1, row)
        cases.append((self.lock.replace(row, f"/{name}-{version_text}-{build}x."),
                      f"PINNED holds {pin}, which the lock does not contain"))
        for lock, message in cases:
            with self.subTest(message=message):
                found = problems(self.sources, self.builder, lock, self.platform)
                self.assertEqual(len(found), 1, found)
                self.assertIn(message, found[0])

    def test_missing_or_repeated_input_is_refused(self):
        cmake_line = next(line for line in self.lock.splitlines() if f"/cmake-{self.locked}-" in line)
        spec_line = next(line for line in self.lock.splitlines() if line.startswith("# Spec: "))
        pinned_line = next(line for line in self.lock.splitlines() if line.startswith("# Pinned: "))
        cases = {
            "no floors": ({}, self.builder, self.lock),
            "no SPEC block": (self.sources, self.builder.replace("SPEC=(", "SPECS=("), self.lock),
            "two SPEC blocks": (self.sources, self.builder + 'SPEC=(\n  "cmake>=4.0"\n)\n', self.lock),
            "no host case": (self.sources, self.builder.replace(") PLATFORM=", ") PLATFORMS="), self.lock),
            "two PINNED blocks": (self.sources, self.builder + f"{self.pinned_name}=(\n)\n", self.lock),
            "no PINNED block": (self.sources, self.builder.replace(f"{self.pinned_name}=(", "PINS=("), self.lock),
            "unquoted SPEC line": (self.sources, self.builder.replace('  "ninja"\n', '  "ninja"\n  make\n'), self.lock),
            "unquoted PINNED line": (self.sources, self.builder.replace(f"{self.pinned_name}=(\n",
                                                                        f"{self.pinned_name}=(\n  zlib\n"), self.lock),
            "malformed pin": (self.sources, self.builder.replace(f"{self.pinned_name}=(\n", f'{self.pinned_name}=(\n  "zlib=1.3"\n'),
                              self.lock.replace("# Pinned: ", "# Pinned: zlib=1.3 ")),
            "two cmake SPEC entries": (self.sources, self.builder.replace('  "ninja"\n', '  "ninja"\n  "cmake>=4.0"\n'),
                                       self.lock.replace(" ninja ", " ninja cmake>=4.0 ", 1)),
            "no cmake package": (self.sources, self.builder, self.lock.replace(cmake_line + "\n", "")),
            "commented-out cmake row": (self.sources, self.builder, self.lock.replace(cmake_line, "# " + cmake_line)),
            "row that is not a package URL": (self.sources, self.builder, self.lock.replace(cmake_line, cmake_line + "\nzlib")),
            "two cmake packages": (self.sources, self.builder,
                                   self.lock.replace(cmake_line, cmake_line + "\n" + cmake_line.replace("_0.conda", "_1.conda"))),
            "no Spec header": (self.sources, self.builder, self.lock.replace("# Spec: ", "# Specs: ")),
            "two Spec headers": (self.sources, self.builder, self.lock.replace(spec_line, spec_line + "\n" + spec_line)),
            "no Pinned header": (self.sources, self.builder, self.lock.replace("# Pinned: ", "# Pins: ")),
            "two Pinned headers": (self.sources, self.builder, self.lock.replace(pinned_line, pinned_line + "\n" + pinned_line)),
            "no platform header": (self.sources, self.builder, self.lock.replace("# platform: ", "# platforms: ")),
        }
        for name, (sources, builder, lock) in cases.items():
            with self.subTest(case=name), self.assertRaises(ValueError):
                problems(sources, builder, lock, self.platform)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fail-open, range-for and index launch lint (read-only check) over the tracked files of a repository; the pre-commit hook runs it.

    python tools/fail_open.py [--root <project directory>]

R1: ``||`` followed by ``true``, ``/bin/true``, ``exit 0`` or ``:`` in a shell, Python or CMake file. R2: in a
Python file under ``R2_SCOPE``, an ``except`` handler that raises nothing and whose body ends in a swallowing
statement (``swallows``), or a ``with suppress(...)``, unless its line carries ``# fail-open-ok: <reason>``. R3: in a
C, C++ or CUDA source of the project (``SOURCE_SUFFIXES``), a range-based ``for`` whose declaration, after its
attributes, is identifiers (any, with ``(...)`` arguments) up to a ``[`` that name both ``const`` and ``auto``, with
no ``&`` or ``&&`` before the ``[``: a ``const`` structured binding by value. It copies each element, which GCC 13
rejects under ``-Werror=range-loop-construct``; bind it as ``auto const& [a, b]``. The source is read in the
translation phases: backslash-newlines are spliced (phase 2), then comments and string and character literals,
prefixed or not, are blanked (phase 3), where a raw string takes its delimiter and contents from the unspliced
text, then preprocessor directives, lines whose first token is ``#`` or ``%:``, macro bodies included, are
blanked; a line is the physical line where the declaration starts. R3 fails when the project holds no such source.
R4: in a C, C++ or CUDA source under ``LAUNCH_SCOPE`` other than ``LAUNCH_OWNER``, whose ``launch_kernel`` every
direct launch there goes through: a direct launch (``LAUNCH``: ``<<<``, a ``cudaLaunchKernel``,
``cudaLaunchCooperativeKernel`` or driver ``cuLaunchKernel`` name with any suffix, ``cuda::launch`` in any nested
namespace, or ``triple_chevron``); a CCCL device algorithm (``CCCL_ALGORITHM``: a ``Device*::`` qualifier such as
``cub::DeviceFor::``, or ``thrust::``), which runs only through the primitive bridge ``BRIDGE``; or token pasting
(``##``, ``%:%:``), which could assemble either from pieces. CCCL algorithms also include a ``cub::Device*`` name
anywhere, as in a using-declaration or alias, and ``THRUST_NS_QUALIFIER::``. It also fails on a namespace alias of,
or a using-directive for, ``cuda``, ``cub`` or ``thrust`` or a namespace under them (``ALIAS``), and on run-time
symbol lookup (``LOOKUP``: ``dlsym``, ``dlvsym``, ``cudaGetDriverEntryPoint*``, ``cuGetProcAddress*``), which reaches
a launch API through a function pointer whatever spelling, stringized or not, builds its name. CUB block and warp
collectives pass. It reads the source as R3 does, macro bodies included. R4 fails when ``LAUNCH_OWNER`` is not
tracked or holds no evaluated launch expression (``owner_launches``).
R4's threat model is an ordinary change, not an adversary: it reads source text and is not a C++ parser. It catches
every spelling such a change would use to launch or dispatch outside the owners, aliases and run-time symbol lookup
included; it does not evaluate the preprocessor beyond refusing token pasting, and it does not resolve overloads,
templates or names a macro defined elsewhere expands to.
The tracked files are every file of the repository that holds the root (default: the project this tool
belongs to, ``project_root.ROOT``), as ``repository_files`` lists them relative to the root: a file outside it
starts with ``../``. ``R2_SCOPE``, ``EXCLUDED`` and ``OTHER_LIBRARY`` match those relative paths; ``../tools/*`` is the
repository root's shared tools. The lint covers cugeo-geometry and the repository root's shared files; a file in
another library's directory (``../cugeo-<name>/``) is outside its scope and not read. It prints one line per
finding; exit 0 when there is none, 1 on a finding, 2 when git lists no file.
"""

from __future__ import annotations

import argparse
import ast
import bisect
import fnmatch
import re
import subprocess
import sys
from pathlib import Path

from project_root import ROOT

R1_SUFFIXES = (".sh", ".bash", ".py", ".cmake")
SOURCE_SUFFIXES = (".c", ".cc", ".cpp", ".cxx", ".cu", ".h", ".hh", ".hpp", ".hxx", ".cuh", ".inl", ".inc")
R1 = re.compile(r"\|\|\s*(?:true|:|/bin/true|/usr/bin/true|exit\s+0)(?=$|[\s;)'\"`])")
R2_SCOPE = ("../tools/*", "tools/*", "tests/*", "backends/*/tests/*", "backends/*/tools/*", "backends/*/cmake/*",
            "crates/*/tests/*")
WAIVER = re.compile(r"#\s*fail-open-ok:\s*(\S.*)$")
EXCLUDED = ("third_party/",)
OTHER_LIBRARY = re.compile(r"\.\./cugeo-[^/]+/")
FOR_HEADER = re.compile(r"\bfor\s*\(")
PREFIX = r"(?<![0-9A-Za-z_])(?:u8|u|U|L)?"
TOKEN = re.compile(
    PREFIX + r'(?P<raw>R")'
    r"|//[^\n]*|/\*.*?\*/"
    r'|(?:(?<![0-9A-Za-z_])(?:u8|u|U|L))?"(?:\\.|[^"\\\n])*"'
    r"|" + PREFIX + r"'(?:\\.|[^'\\\n])+'",
    re.DOTALL)
RAW_DELIMITER = re.compile(r'"([^()\s\\]{0,16})\(')
SPLICE = re.compile(r"\\\r?\n")
IDENTIFIER = re.compile(r"(?:::)?[A-Za-z_]\w*(?:\s*::\s*[A-Za-z_]\w*)*")
DIRECTIVE = re.compile(r"^[ \t\v\f]*(?:#|%:)[^\n]*", re.MULTILINE)
LAUNCH_SCOPE = "backends/cuda/src/index/"
LAUNCH_OWNER = LAUNCH_SCOPE + "kernel_launch.cuh"
LAUNCH_API = (r"\bcu(?:da)?Launch(?:Cooperative)?Kernel\w*|\bcuda\s*::\s*(?:\w+\s*::\s*)*launch\b"
              r"|\btriple_chevron\b")
LAUNCH = re.compile(r"<<<|" + LAUNCH_API)
LAUNCH_CALL = re.compile(r"<<<|(?:" + LAUNCH_API + r")\s*(?:<[^;{}()]*>\s*)?\(")
CALL_CONTEXT = re.compile(r"(?:[=({\[,;}?!]|(?<!:):|\b(?:return|else|do))$")
UNEVALUATED = re.compile(r"\b(?:decltype|sizeof|alignof|_Alignof|noexcept|requires)\b")
CONDITION = ("if", "while", "for", "switch", "return")
CCCL_ALGORITHM = re.compile(r"\bDevice[A-Z]\w*\s*::|\bcub\s*::\s*(?:\w+\s*::\s*)*Device[A-Z]\w*"
                            r"|\b(?:thrust|THRUST_NS_QUALIFIER)\s*::")
CCCL_NAMESPACE = r"(?:::\s*)?(?:cuda|cub|thrust|CUB_NS_QUALIFIER|THRUST_NS_QUALIFIER)\b"
ALIAS = re.compile(r"\bnamespace\s+\w+\s*=\s*" + CCCL_NAMESPACE + r"|\busing\s+namespace\s+" + CCCL_NAMESPACE)
LOOKUP = re.compile(r"\b(?:dlv?sym|cudaGetDriverEntryPoint\w*|cuGetProcAddress\w*)\b")
PASTE = re.compile(r"##|%:%:")
BRIDGE = "backends/cuda/src/primitives/bridge.h"


def fail_open(root: Path, files: list[str], problems: list[str]) -> None:
    const_binding_lint(root, files, problems)
    launch_lint(root, files, problems)
    for path in files:
        base = path.rsplit("/", 1)[-1]
        if not (path.endswith(R1_SUFFIXES) or base == "CMakeLists.txt"):
            continue
        text = (root / path).read_text(errors="replace")
        for number, line in enumerate(text.splitlines(), 1):
            if R1.search(line):
                problems.append(f"R1 {path}:{number}: {line.strip()}")
        if not path.endswith(".py") or not any(fnmatch.fnmatch(path, scope) for scope in R2_SCOPE):
            continue
        try:
            tree = ast.parse(text)
        except SyntaxError as error:  # fail-open-ok: the file is reported as a problem
            problems.append(f"R2 {path}: does not parse: {error}")
            continue
        lines = text.splitlines()
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler) and swallowing(node.body):
                found = f"except body ends in `{ast.unparse(node.body[-1])}` and raises nothing"
            elif isinstance(node, (ast.With, ast.AsyncWith)) and any(suppresses(item.context_expr)
                                                                     for item in node.items):
                found = "`suppress` drops the error"
            else:
                continue
            if not WAIVER.search(lines[node.lineno - 1]):
                problems.append(f"R2 {path}:{node.lineno}: {found}; fail, or waive with `# fail-open-ok: <reason>`")


def spliced(text: str) -> tuple[str, list[int], list[int]]:
    """`text` with every backslash-newline removed (translation phase 2), the offset in `text` where each
    maximal run of the result starts, and the offset in the result where each run starts."""
    origins, starts, pieces, at, size = [], [], [], 0, 0
    for splice in [*SPLICE.finditer(text), None]:
        origins.append(at)
        starts.append(size)
        pieces.append(text[at:splice.start() if splice else len(text)])
        size += len(pieces[-1])
        at = splice.end() if splice else at
    return "".join(pieces), origins, starts


def physical(at: int, origins: list[int], starts: list[int]) -> int:
    """The offset in the unspliced text of the spliced offset `at`."""
    run = bisect.bisect_right(starts, at) - 1
    return origins[run] + at - starts[run]


def blanked(text: str, directives: bool = True) -> tuple[str, list[int], list[int]]:
    """`text` read in the translation phases: the spliced text (``spliced``) with each comment, string literal
    and character literal, prefixed or not, replaced by spaces (phase 3), then, with `directives`, each
    preprocessor directive, a line whose first token is ``#`` or ``%:``, with its continuations. A raw string is
    the exception to phase 2: its contents are the physical ones, where its delimiter and its end are found.
    Returns that code and the run offsets of ``spliced``."""
    code, origins, starts = spliced(text)
    pieces, at, end = [], 0, 0
    while (token := TOKEN.search(code, end)):
        start, end = token.span()
        if token.group("raw"):
            opening = RAW_DELIMITER.match(text, physical(token.end("raw") - 1, origins, starts))
            if not opening:
                end = token.end("raw") - 1
                continue
            closing = text.find(")" + opening.group(1) + '"', opening.end())
            if closing < 0:
                end = len(code)
            else:
                last = closing + len(opening.group(1)) + 1
                run = bisect.bisect_right(origins, last) - 1
                end = starts[run] + last - origins[run] + 1
        pieces += [code[at:start], " " * (end - start)]
        at = end
    pieces.append(code[at:])
    code = "".join(pieces)
    if directives:
        code = DIRECTIVE.sub(lambda match: " " * len(match.group()), code)
    return code, origins, starts


def skip_group(code: str, at: int, end: int) -> int:
    """The offset after the bracket, parenthesis or brace group that opens at `code[at]`, balanced over the three
    kinds; `end` when it does not close."""
    depth = 0
    while at < end:
        if code[at] in "([{":
            depth += 1
        elif code[at] in ")]}":
            depth -= 1
            if not depth:
                return at + 1
        at += 1
    return end


def const_by_value(code: str, at: int, end: int) -> bool:
    """Whether the declaration in `code[at:end]` of a range-based ``for`` is a structured binding by value that
    names both ``const`` and ``auto``: attributes (``[[...]]``, balanced), then identifiers (qualified names, and a
    balanced ``(...)`` after one, as ``alignas(8)`` is written) up to the first ``[``, with nothing else, so a
    ``&`` or ``&&`` before the ``[`` is not one. Which identifiers they are is not examined beyond those two."""
    names = []
    while at < end:
        if code[at].isspace():
            at += 1
        elif code.startswith("[[", at):
            at = skip_group(code, at, end)
        elif code[at] == "[":
            return {"const", "auto"} <= set(names)
        else:
            word = IDENTIFIER.match(code, at, end)
            if not word:
                return False
            names.append(word.group().replace(" ", ""))
            at = word.end()
            while at < end and code[at].isspace():
                at += 1
            if at < end and code[at] == "(":
                at = skip_group(code, at, end)
    return False


def const_bindings(text: str) -> list[int]:
    """The 1-based physical lines of `text`, a C, C++ or CUDA source, where the declaration of a range-based
    ``for`` is a ``const`` structured binding by value (``const_by_value``). Comments, literals and preprocessor
    directives, macro bodies included, are not code; the line is where the declaration starts."""
    code, origins, starts = blanked(text)
    newlines = [match.start() for match in re.finditer("\n", text)]
    lines = []
    for header in FOR_HEADER.finditer(code):
        depth, declaration, colon = 1, header.end(), None
        at = header.end()
        while at < len(code) and depth:
            char = code[at]
            if char in "([{":
                depth += 1
            elif char in ")]}":
                depth -= 1
            elif depth == 1 and char == ";":
                declaration, colon = at + 1, None
            elif depth == 1 and char == ":" and colon is None:
                if code.startswith("::", at):
                    at += 1
                else:
                    colon = at
            at += 1
        if colon is not None and const_by_value(code, declaration, colon):
            first = declaration
            while code[first].isspace():
                first += 1
            lines.append(1 + bisect.bisect_left(newlines, physical(first, origins, starts)))
    return lines


def const_binding_lint(root: Path, files: list[str], problems: list[str]) -> None:
    sources = [path for path in files if path.endswith(SOURCE_SUFFIXES) and not path.startswith("../")]
    if not sources:
        problems.append("R3: no C, C++ or CUDA source to read")
    for path in sources:
        for line in const_bindings((root / path).read_text(errors="replace")):
            problems.append(f"R3 {path}:{line}: range-for binds a `const` structured binding by value; "
                            "bind it as `auto const& [...]`")


def launches(text: str, pattern: re.Pattern[str] = LAUNCH) -> list[tuple[int, str]]:
    """The 1-based physical line and spelling of each match of `pattern` (default: a kernel launch, ``LAUNCH``)
    in `text`, a C, C++ or CUDA source. Comments and literals are not code; preprocessor directives, macro bodies
    included, are."""
    code, origins, starts = blanked(text, directives=False)
    newlines = [match.start() for match in re.finditer("\n", text)]
    return [(1 + bisect.bisect_left(newlines, physical(match.start(), origins, starts)), match.group())
            for match in pattern.finditer(code)]


def unevaluated(code: str) -> list[tuple[int, int]]:
    """The outermost unevaluated operands in `code`, as (start, end) offsets: the parenthesized operand of
    ``decltype``, ``sizeof``, ``alignof``, ``_Alignof`` or ``noexcept``; the operand of ``sizeof`` without parentheses,
    up to the next ``;``, ``,`` or closing bracket outside a group; and the parenthesized parameters and braced body
    of a ``requires`` expression. A keyword inside an earlier operand is part of it."""
    spans: list[tuple[int, int]] = []
    for keyword in UNEVALUATED.finditer(code):
        if spans and keyword.start() < spans[-1][1]:
            continue
        at = keyword.end()
        while at < len(code) and code[at].isspace():
            at += 1
        start = at
        if code.startswith("(", at):
            at = skip_group(code, at, len(code))
            if keyword.group() == "requires":
                after = at
                while after < len(code) and code[after].isspace():
                    after += 1
                if code.startswith("{", after):
                    at = skip_group(code, after, len(code))
        elif keyword.group() == "requires" and code.startswith("{", at):
            at = skip_group(code, at, len(code))
        elif keyword.group() == "sizeof":
            while at < len(code) and code[at] not in ";,)]}":
                at = skip_group(code, at, len(code)) if code[at] in "([{" else at + 1
        else:
            continue
        spans.append((start, at))
    return spans


def opening(code: str, close: int) -> int | None:
    """The offset of the bracket that opens the group closing at `code[close]`; None when none does."""
    depth = 0
    for at in range(close, -1, -1):
        if code[at] in ")]}":
            depth += 1
        elif code[at] in "([{":
            depth -= 1
            if not depth:
                return at
    return None


def call_context(code: str, at: int) -> bool:
    """Whether the name at `code[at]` stands where an expression statement or operand starts, so that a following
    argument list calls it: after ``CALL_CONTEXT``, after a cast or a condition's closing parenthesis, or after a
    global ``::`` in such a place. After a type, a namespace or another identifier it does not: there a name with a
    parameter list is a declaration."""
    prefix = code[:at].rstrip()
    if prefix.endswith("::"):
        prefix = prefix[:-2].rstrip()
        word = re.search(r"\w+$", prefix)
        if prefix.endswith(">") or word and word.group() not in ("return", "else", "do"):
            return False
    if prefix.endswith(")"):
        start = opening(prefix, len(prefix) - 1)
        if start is None:
            return False
        word = re.search(r"\w+$", prefix[:start].rstrip())
        return word is None or word.group() in CONDITION
    return bool(CALL_CONTEXT.search(prefix))


def owner_launches(text: str) -> bool:
    """Whether `text`, the launch owner's source, holds an evaluated launch expression: a ``<<<`` launch, or a
    ``LAUNCH_API`` name called with a template argument list or none in a call context (``call_context``).
    Comments, literals and preprocessor directives, macro bodies included, are not code, and neither are
    unevaluated operands (``unevaluated``); a name after a type, as in a declaration, is not a call. Anything it
    cannot read as a call fails closed."""
    code, _, _ = blanked(text)
    for start, end in unevaluated(code):
        code = code[:start] + " " * (end - start) + code[end:]
    return any(match.group() == "<<<" or call_context(code, match.start())
               for match in LAUNCH_CALL.finditer(code))


def launch_lint(root: Path, files: list[str], problems: list[str]) -> None:
    if LAUNCH_OWNER not in files:
        problems.append(f"R4: {LAUNCH_OWNER}, through which every direct kernel launch in {LAUNCH_SCOPE} goes, "
                        "is not tracked")
        return
    for path in files:
        if not (path.startswith(LAUNCH_SCOPE) and path.endswith(SOURCE_SUFFIXES)):
            continue
        text = (root / path).read_text(errors="replace")
        if path == LAUNCH_OWNER:
            if not owner_launches(text):
                problems.append(f"R4: {LAUNCH_OWNER} launches no kernel")
            continue
        for line, spelling in launches(text):
            problems.append(f"R4 {path}:{line}: `{spelling}` bypasses launch_kernel; launch through "
                            f"launch_kernel ({LAUNCH_OWNER})")
        for line, spelling in launches(text, CCCL_ALGORITHM):
            problems.append(f"R4 {path}:{line}: `{spelling}` dispatches a CCCL device algorithm outside the "
                            f"primitive bridge; run it through {BRIDGE}")
        for line, spelling in launches(text, ALIAS):
            problems.append(f"R4 {path}:{line}: `{spelling}` aliases a CUDA, CUB or Thrust namespace, which can hide "
                            "a launch or a CCCL device algorithm from this check; spell the qualified name out")
        for line, spelling in launches(text, LOOKUP):
            problems.append(f"R4 {path}:{line}: `{spelling}` looks a symbol up at run time, which can reach a launch "
                            "API through a function pointer; call it by name in its owner")
        for line, spelling in launches(text, PASTE):
            problems.append(f"R4 {path}:{line}: `{spelling}` pastes tokens, which can hide a launch from this "
                            f"check; spell the name out")


def swallowing(body: list[ast.stmt]) -> bool:
    """An except body that ends in a swallowing statement and contains no ``raise``."""
    return swallows(body[-1]) and not any(isinstance(node, ast.Raise) for statement in body
                                          for node in ast.walk(statement))


def suppresses(expression: ast.expr) -> bool:
    """A call of ``suppress`` or ``<module>.suppress``, as ``contextlib.suppress`` is spelled."""
    if not isinstance(expression, ast.Call):
        return False
    function = expression.func
    return (isinstance(function, ast.Name) and function.id == "suppress") or (
        isinstance(function, ast.Attribute) and function.attr == "suppress")


def swallows(statement: ast.stmt) -> bool:
    if isinstance(statement, (ast.Pass, ast.Continue)):
        return True
    if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant):
        return statement.value.value is Ellipsis
    if not isinstance(statement, ast.Return):
        return False
    value = statement.value
    if value is None:
        return True
    return isinstance(value, ast.Constant) and (
        value.value is None or value.value is True or (type(value.value) is int and value.value == 0))


def repository_files(root: Path) -> list[str]:
    """Every tracked file of the repository that holds `root`, relative to `root`, outside ``EXCLUDED`` and
    ``OTHER_LIBRARY``, sorted.
    ValueError when git cannot list them or lists none."""
    listed = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "--", ":/"], capture_output=True,
                            check=False)
    if listed.returncode != 0:
        raise ValueError(f"git ls-files failed in {root}: {listed.stderr.decode(errors='replace').strip()}")
    files = sorted(path for path in listed.stdout.decode().split("\0")
                   if path and not path.startswith(EXCLUDED) and not OTHER_LIBRARY.match(path))
    if not files:
        raise ValueError(f"{root} tracks no file")
    return files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=ROOT)
    root = parser.parse_args(argv).root.resolve()
    try:
        files = repository_files(root)
    except ValueError as error:
        print(f"fail-open: {error}", file=sys.stderr)
        return 2
    problems: list[str] = []
    fail_open(root, files, problems)
    for problem in problems:
        print(problem)
    if problems:
        print("R1 and R2: fail it, or waive the line with `# fail-open-ok: <reason>` when the error is reported "
              "another way; R3: bind the range-for declaration as `auto const& [...]`; R4: launch through "
              "launch_kernel and run CCCL device algorithms through the primitive bridge")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

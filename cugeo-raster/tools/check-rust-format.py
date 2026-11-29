#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the formatting of every Rust source under ``src``, including ``include!`` fragments.

``cargo fmt`` follows ``mod`` declarations and never reads a file that a module
pulls in with ``include!``. This check runs ``cargo fmt --all -- --check``, then
``rustfmt --check`` with the crate's edition on every ``include!`` target under
``src``. Discovery scans every ``.rs`` file under ``src`` and, recursively,
every ``include!`` target under ``src`` whatever its extension; a target
resolves against the directory of the file that names it. Comments (line,
nested block and doc) and string, raw-string, byte-string and char literals
are not code, so an ``include!`` inside them is ignored. A target outside
``src`` (the generated ABI pins under ``tests/abi/generated``) belongs to its
generator and is neither checked nor scanned.

Exit 0 when both are clean, 1 on a formatting difference, 2 when the check
cannot run: an ``include!`` argument other than one plain string literal, a
missing target, an unterminated comment or literal, no fragment found, or a
failing or missing ``cargo``/``rustfmt``. ``CARGO`` and ``RUSTFMT`` override
the tools; both run from the crate directory so ``rust-toolchain.toml``
selects them.
"""

from __future__ import annotations

import os
import pathlib
import re
import subprocess
import sys
import tomllib


ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
RAW_START = re.compile(r"(#*)\"")
SPACE = re.compile(r"\s+")


class Refusal(Exception):
    pass


class Source:
    """A cursor over one Rust file that skips comments and literals."""

    def __init__(self, path: pathlib.Path) -> None:
        self.path = path
        self.text = path.read_text(encoding="utf-8")
        self.at = 0

    def where(self, offset: int) -> str:
        return f"{self.path.relative_to(ROOT)}:{self.text.count(chr(10), 0, offset) + 1}"

    def refuse(self, offset: int, reason: str) -> Refusal:
        return Refusal(f"{self.where(offset)}: {reason}")

    def block_comment(self) -> None:
        start, depth = self.at, 0
        while True:
            if self.text.startswith("/*", self.at):
                depth, self.at = depth + 1, self.at + 2
            elif self.text.startswith("*/", self.at):
                depth, self.at = depth - 1, self.at + 2
                if depth == 0:
                    return
            elif self.at >= len(self.text):
                raise self.refuse(start, "unterminated block comment")
            else:
                self.at += 1

    def trivia(self) -> None:
        while True:
            space = SPACE.match(self.text, self.at)
            if space:
                self.at = space.end()
            elif self.text.startswith("//", self.at):
                end = self.text.find("\n", self.at)
                self.at = len(self.text) if end < 0 else end
            elif self.text.startswith("/*", self.at):
                self.block_comment()
            else:
                return

    def quoted(self, quote: str) -> str:
        """Consume a literal whose opening ``quote`` is at the cursor; return its body."""
        start = self.at
        self.at += 1
        while self.at < len(self.text):
            character = self.text[self.at]
            if character == "\\":
                self.at += 2
            elif character == quote:
                self.at += 1
                return self.text[start + 1 : self.at - 1]
            else:
                self.at += 1
        raise self.refuse(start, "unterminated literal")

    def raw(self) -> str | None:
        """Consume a raw string whose ``#``s or quote follow the cursor; None if there is none."""
        opening = RAW_START.match(self.text, self.at)
        if opening is None:
            return None
        closing = '"' + opening.group(1)
        end = self.text.find(closing, opening.end())
        if end < 0:
            raise self.refuse(self.at, "unterminated raw string")
        self.at = end + len(closing)
        return self.text[opening.end() : end]

    def quote(self) -> None:
        """Consume a char literal or the quote of a lifetime or label."""
        if self.text.startswith("\\", self.at + 1):
            self.quoted("'")
        elif self.text.startswith("'", self.at + 2):
            self.at += 3
        else:
            self.at += 1

    def literal(self) -> str | None:
        """Consume a string literal at the cursor and return its value, or None for another token."""
        start = self.at
        if self.text.startswith('"', self.at):
            body = self.quoted('"')
            if "\\" in body:
                raise self.refuse(start, "include! path has an escape sequence")
            return body
        if self.text.startswith("r", self.at):
            self.at += 1
            body = self.raw()
            if body is not None:
                return body
        return None

    def include_argument(self, start: int) -> str:
        self.trivia()
        delimiters = {"(": ")", "[": "]", "{": "}"}
        opening = self.text[self.at : self.at + 1]
        if opening not in delimiters:
            raise self.refuse(start, "include! has no delimited argument")
        self.at += 1
        self.trivia()
        target = self.literal()
        self.trivia()
        if self.text.startswith(",", self.at):
            self.at += 1
            self.trivia()
        if target is None or not self.text.startswith(delimiters[opening], self.at):
            raise self.refuse(start, "include! argument is not one string literal")
        self.at += 1
        return target

    def includes(self) -> list[tuple[int, str]]:
        """Return ``(offset, path)`` for every ``include!`` invocation in the file's code."""
        found = []
        while True:
            self.trivia()
            if self.at >= len(self.text):
                return found
            identifier = IDENTIFIER.match(self.text, self.at)
            character = self.text[self.at]
            if identifier:
                name, start = identifier.group(), self.at
                self.at = identifier.end()
                if name in ("r", "br", "cr") and self.raw() is not None:
                    continue
                if name in ("b", "c") and self.text.startswith('"', self.at):
                    self.quoted('"')
                elif name == "b" and self.text.startswith("'", self.at):
                    self.quoted("'")
                elif name == "include":
                    self.trivia()
                    if self.text.startswith("!", self.at) and not self.text.startswith("!=", self.at):
                        self.at += 1
                        found.append((start, self.include_argument(start)))
            elif character == '"':
                self.quoted('"')
            elif character == "'":
                self.quote()
            else:
                self.at += 1


def fragments() -> list[pathlib.Path]:
    pending = sorted(SRC.rglob("*.rs"))
    scanned: set[pathlib.Path] = set()
    found: set[pathlib.Path] = set()
    while pending:
        path = pending.pop()
        if path in scanned:
            continue
        scanned.add(path)
        source = Source(path)
        for offset, literal in source.includes():
            target = (path.parent / literal).resolve()
            if not target.is_file():
                raise source.refuse(offset, f"include! target does not exist: {literal}")
            if target.is_relative_to(SRC):
                found.add(target)
                pending.append(target)
    if not found:
        raise Refusal(f"no include! fragment found under {SRC.relative_to(ROOT)}")
    return sorted(found)


def edition() -> str:
    with (ROOT / "Cargo.toml").open("rb") as manifest:
        value = tomllib.load(manifest).get("package", {}).get("edition")
    if not isinstance(value, str) or not value:
        raise Refusal("Cargo.toml has no package edition")
    return value


def run(command: list[str]) -> int:
    try:
        done = subprocess.run(command, cwd=ROOT)
    except OSError as error:
        raise Refusal(f"{command[0]} cannot run: {error}") from error
    if done.returncode not in (0, 1):
        raise Refusal(f"{' '.join(command[:2])} failed with exit status {done.returncode}")
    return done.returncode


def main() -> int:
    try:
        targets = fragments()
        crate = run([os.environ.get("CARGO", "cargo"), "fmt", "--all", "--", "--check"])
        rustfmt = [os.environ.get("RUSTFMT", "rustfmt"), "--check", "--edition", edition()]
        relative = [str(target.relative_to(ROOT)) for target in targets]
        included = run([*rustfmt, "--", *relative])
    except Refusal as refusal:
        print(f"check-rust-format: {refusal}", file=sys.stderr)
        return 2
    print(f"check-rust-format: cargo fmt {'clean' if crate == 0 else 'differs'}; "
          f"{len(targets)} include! fragments {'clean' if included == 0 else 'checked, some differ'}")
    if included:
        print(f"format the fragments with: {' '.join(rustfmt[:1] + rustfmt[2:])} <file>...",
              file=sys.stderr)
    return 1 if crate or included else 0


if __name__ == "__main__":
    sys.exit(main())

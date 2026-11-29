#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rust toolchain pin check: whether the Rust tools cargo runs in the project directory are the pinned ones.

    uv run --no-sync python tools/rust_toolchain.py

Read-only check of the toolchain; it writes only a temporary probe crate under `target/`, removed on exit. The pin
is the `channel` of `rust-toolchain.toml` in the project directory, a release number such as `1.85.1`; rustup
selects it for every cargo, rustc, clippy and rustfmt started inside that directory, unless `RUSTUP_TOOLCHAIN`
overrides it or the tools are not rustup's. The compiler is the one cargo itself invokes: `cargo rustc -- -vV` of
a dependency-free probe crate under `target/`, so `RUSTC`, `CARGO_BUILD_RUSTC`, a cargo configuration's
`build.rustc`, `RUSTC_WRAPPER` and `RUSTC_WORKSPACE_WRAPPER` all apply as they do to the workspace, must report
that release. `cargo --version` must be cargo of that release, and `cargo clippy --version` and `cargo fmt
--version` (which honors `RUSTFMT`) must name the commit of that compiler.

Exit status: 0 with one line naming the toolchain when every tool matches; 1 with one line per mismatch when one
does not, a tool cannot run or prints nothing recognizable, or the pin is missing; a channel that is no release
number, such as `stable`, matches no rustc release and fails.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIN = ROOT / "rust-toolchain.toml"
COMMIT_DIGITS = 9


def pinned_channel(text: str) -> str:
    """The `channel` of the `[toolchain]` table of a rust-toolchain.toml; ValueError when it has none."""
    table = re.search(r"(?ms)^\[toolchain\]\s*$(.*?)(?=^\[|\Z)", text)
    channel = re.search(r'(?m)^channel\s*=\s*"([^"]*)"\s*$', table.group(1)) if table else None
    if channel is None:
        raise ValueError(f"{PIN.name} has no [toolchain] channel")
    return channel.group(1)


PROBE_MANIFEST = """[package]
name = "rust-toolchain-probe"
version = "0.0.0"
edition = "2021"

[workspace]
"""


def output(command: list[str], cwd: Path = ROOT) -> str:
    """The standard output of `command` run in `cwd`; ValueError when it cannot run or fails."""
    try:
        result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, check=False, timeout=120,
                                stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ValueError(f"{' '.join(command)}: {error}") from error
    if result.returncode != 0:
        detail = (result.stderr.strip().splitlines() or ["no output"])[-1]
        raise ValueError(f"{' '.join(command)} exited {result.returncode}: {detail}")
    return result.stdout.strip()


def cargo_compiler() -> tuple[str, str]:
    """(the command shown, `rustc -vV` of the compiler cargo invokes in the project directory); ValueError when the
    probe cannot be built."""
    command = ["cargo", "rustc", "--quiet", "--offline", "--lib", "--target-dir", "target", "--", "-vV"]
    target = ROOT / "target"
    try:
        target.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="rust-toolchain-probe-", dir=target) as directory:
            probe = Path(directory)
            (probe / "src").mkdir()
            (probe / "src/lib.rs").write_text("")
            (probe / "Cargo.toml").write_text(PROBE_MANIFEST)
            return " ".join(command), output(command, cwd=probe)
    except OSError as error:
        raise ValueError(f"probe crate under {target}: {error}") from error


def mismatches(channel: str) -> tuple[list[str], list[str]]:
    """(problems, the version lines read) of the tools cargo runs in the project directory against `channel`."""
    problems, versions = [], []
    try:
        shown, verbose = cargo_compiler()
    except ValueError as error:
        return [str(error)], versions
    fields = dict(line.split(": ", 1) for line in verbose.splitlines() if ": " in line)
    release, commit = fields.get("release"), fields.get("commit-hash", "")
    versions.append(verbose.splitlines()[0] if verbose else "rustc: no output")
    if release != channel:
        problems.append(f"the compiler cargo runs ({shown}) reports release {release!r}, not the pinned {channel}")
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        problems.append(f"the compiler cargo runs ({shown}) reports no commit hash")
        return problems, versions
    for command, expected in ((["cargo", "--version"], rf"cargo {re.escape(channel)} "),
                              (["cargo", "clippy", "--version"], rf"\({commit[:COMMIT_DIGITS]}"),
                              (["cargo", "fmt", "--version"], rf"\({commit[:COMMIT_DIGITS]}")):
        try:
            line = output(command)
        except ValueError as error:
            problems.append(str(error))
        else:
            versions.append(line or f"{' '.join(command)}: no output")
            if not re.search(expected, line):
                problems.append(f"{' '.join(command)} prints {line!r}, not the tool of rustc {release} "
                                f"({commit[:COMMIT_DIGITS]})")
    return problems, versions


def main() -> int:
    try:
        channel = pinned_channel(PIN.read_text())
    except (OSError, ValueError) as error:
        print(f"rust-toolchain: {error}", file=sys.stderr)
        return 1
    problems, versions = mismatches(channel)
    for problem in problems:
        print(f"rust-toolchain: {problem}", file=sys.stderr)
    if problems:
        return 1
    print(f"rust-toolchain: {channel} ({'; '.join(versions)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check-only pre-commit driver: runs the generator checks and lints that a commit's staged change selects.

    python tools/pre_commit.py --repo <project directory of the repository>

`.githooks/pre-commit` and `.githooks/pre-merge-commit` at the repository root start it through
`.githooks/bootstrap.py`, which runs this file from a snapshot of the git index; the snapshot's
project directory is the driver's root and the working directory of every check. Paths are relative
to the project directory; a staged path outside it starts with `../` and selects only a check whose
`repository_wide` is set. The driver, its check modules
and the checks are therefore the indexed ones, and a working-tree edit, an untracked or ignored
file, a skip-worktree or assume-unchanged flag or a checkout filter changes nothing. The checks are
the modules of `tools/pre_commit_checks/`, one per check (``pre_commit_checks.discover``): each
declares its command, the command that regenerates its output (none for a lint) and the inputs and
content markers that select it. Nothing is written to the repository: the staged change is read with
plumbing that applies no textconv or external diff.

A check is selected when a path the index changes against HEAD (added, copied, modified, renamed,
deleted or type-changed, both sides of a rename) is one of its `inputs`, or when one of its
`content_markers` selects the change: a staged path with one of the marker's suffixes that is
added, deleted, type-changed, has a changed mode, is or was a symlink, or has a different answer to
"the marker text is in its first `within_bytes` bytes" in HEAD and in the index. A commit that
selects no check runs nothing. A check needs no GPU, CUDA toolkit or build tree. A check that
declares `pass_paths` runs with the paths that selected it appended to its command, so it can
limit itself to the staged change, and with `PRE_COMMIT_REPO`, the committing repository's project
directory, whose HEAD holds what a staged deletion removed (the snapshot has no history).

Exit status: 0 when every selected check passed or none was selected; 1 when a check found stale
files or a lint a finding, or a check could not run; 2 when git cannot be read or a check module
is malformed. A generator check's exit 1 is drift and prints the regeneration command; a lint's exit
1 prints its findings. Exit 2, or a Python traceback, is an error of the check or its environment
and prints no regeneration command.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
import os
from pathlib import Path
import posixpath
import re
import subprocess
import sys
import time
from typing import Iterable, Mapping

from pre_commit_checks import Check, Inputs, Marker, discover
from project_root import ROOT, checkout_prefix


@lru_cache(maxsize=None)
def compile_glob(pattern: str) -> re.Pattern[str]:
    """Compile a path glob: ``*`` and ``?`` stay inside one path segment, ``**`` crosses
    segments, ``**/`` also matches no directory, and a pattern without ``/`` matches the
    file name at any depth. Matches are anchored to the whole project-relative path."""
    out = [] if "/" in pattern else ["(?:.*/)?"]
    index = 0
    while index < len(pattern):
        if pattern.startswith("**/", index):
            out.append("(?:.*/)?")
            index += 3
        elif pattern.startswith("**", index):
            out.append(".*")
            index += 2
        elif pattern[index] == "*":
            out.append("[^/]*")
            index += 1
        elif pattern[index] == "?":
            out.append("[^/]")
            index += 1
        else:
            out.append(re.escape(pattern[index]))
            index += 1
    return re.compile("".join(out))


def selects(inputs: Inputs, path: str) -> bool:
    return any(compile_glob(glob).fullmatch(path) for glob in inputs.globs) and not any(
        compile_glob(glob).fullmatch(path) for glob in inputs.exclude
    )


def outside(path: str) -> bool:
    """A project-relative path that leaves the project directory."""
    return path.startswith("../")


def select_checks(
    checks: Iterable[Check], paths: Iterable[str], marked: Mapping[str, Iterable[str]] | None = None
) -> list[tuple[Check, list[str]]]:
    """The checks, in order, that a change to `paths` selects, each with its sorted selecting
    paths: a path one of the check's `inputs` selects, or one of ``marked[check name]``, the staged
    paths its `content_markers` select. A path outside the project directory selects only a
    `repository_wide` check."""
    paths = sorted(set(paths))
    marked = marked or {}
    selected = []
    for check in checks:
        matched = {path for path in paths if (check.repository_wide or not outside(path))
                   and any(selects(inputs, path) for inputs in check.inputs)}
        matched |= set(marked.get(check.name, ()))
        if matched:
            selected.append((check, sorted(matched)))
    return selected


def git(repo: Path, *args: str, stdin: bytes | None = None) -> bytes:
    result = subprocess.run(["git", *args], cwd=repo, input=stdin, capture_output=True, check=False)
    if result.returncode != 0:
        raise ValueError(f"git {' '.join(args)} failed: {result.stderr.decode().strip()}")
    return result.stdout


def staged_changes(repo: Path, prefix: str) -> list[dict]:
    """The index against HEAD of the repository holding the project directory `repo`, whose path in
    it is `prefix` (``checkout_prefix``), as raw records `{old_mode, new_mode, old_oid, new_oid,
    status, path}`, paths relative to `repo` (``../`` for a path outside it), both sides of a rename
    as a deletion and an addition."""
    raw = git(repo, "diff", "--cached", "--raw", "-z", "--no-relative", "--no-renames", "--no-textconv",
              "--no-ext-diff")
    fields = raw.decode().split("\0")
    changes = []
    for meta, path in zip(fields[0::2], fields[1::2]):
        old_mode, new_mode, old_oid, new_oid, status = meta.lstrip(":").split(" ")
        changes.append(
            {"old_mode": old_mode, "new_mode": new_mode, "old_oid": old_oid, "new_oid": new_oid,
             "status": status[0], "path": posixpath.relpath(path, prefix) if prefix else path}
        )
    return changes


def blob_heads(repo: Path, oids: set[str], size: int) -> dict[str, bytes]:
    """The first `size` bytes of each blob, through `git cat-file --batch`; an all-zero id is empty."""
    heads = {oid: b"" for oid in oids if set(oid) == {"0"}}
    wanted = sorted(oids - set(heads))
    output = git(repo, "cat-file", "--batch", stdin="".join(f"{oid}\n" for oid in wanted).encode())
    offset = 0
    for oid in wanted:
        end = output.index(b"\n", offset)
        header = output[offset:end].split(b" ")
        if len(header) != 3:
            raise ValueError(f"object {oid} is unreadable: {output[offset:end].decode()}")
        count = int(header[2])
        heads[oid] = output[end + 1 : end + 1 + min(count, size)]
        offset = end + 1 + count + 1
    return heads


def marked_paths(repo: Path, changes: list[dict], marker: Marker) -> set[str]:
    """Staged paths that `marker` selects."""
    suffixes = marker.suffixes
    text, size = marker.text.encode(), marker.within_bytes
    candidates = [change for change in changes if change["path"].endswith(suffixes)]
    selected = {
        change["path"]
        for change in candidates
        if change["status"] in "ADT" or change["old_mode"] != change["new_mode"] or "120000" in (
            change["old_mode"], change["new_mode"]
        )
    }
    modified = [change for change in candidates if change["path"] not in selected]
    heads = blob_heads(
        repo, {oid for change in modified for oid in (change["old_oid"], change["new_oid"])}, size
    )
    selected |= {
        change["path"]
        for change in modified
        if (text in heads[change["old_oid"]]) != (text in heads[change["new_oid"]])
    }
    return selected


def check_environment() -> dict[str, str]:
    """The environment of a check: git state of the committing process is not its own."""
    return {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}


def indented(text: str) -> str:
    return "".join(f"    {line}\n" for line in text.splitlines())


def run_checks(tree: Path, selected: list[tuple[Check, list[str]]], prefix: str, repo: Path) -> int:
    """Run each selected check in `tree`; a stale generator's regeneration hint names the project
    directory, `prefix` in the repository, where its command runs. A `pass_paths` check also gets
    `PRE_COMMIT_REPO`, the project directory `repo` of the committing repository."""
    failed = False
    for check, paths in selected:
        name = check.name
        begin = time.monotonic()
        env = {**check_environment(), **({"PRE_COMMIT_REPO": str(repo)} if check.pass_paths else {})}
        result = subprocess.run(
            [sys.executable, "-B", *check.command, *(paths if check.pass_paths else ())],
            cwd=tree, env=env, capture_output=True, text=True,
            check=False, stdin=subprocess.DEVNULL,
        )
        elapsed = time.monotonic() - begin
        output = result.stdout + result.stderr
        if result.returncode == 0:
            print(f"pre-commit: {name}: ok ({elapsed:.2f}s)")
            continue
        failed = True
        if result.returncode == 1 and "Traceback (most recent call last)" not in output:
            print(f"pre-commit: {name}: {'STALE' if check.regenerate else 'FINDINGS'} ({elapsed:.2f}s)",
                  file=sys.stderr)
            sys.stderr.write(indented(output))
            if check.regenerate:
                print(
                    f"pre-commit: regenerate with `{check.regenerate}` in "
                    f"{prefix or 'the repository root'}, stage the result and commit again",
                    file=sys.stderr,
                )
        else:
            print(
                f"pre-commit: {name}: ERROR, the check could not run (exit {result.returncode}); "
                "this is not drift, and regenerating does not help",
                file=sys.stderr,
            )
            sys.stderr.write(indented(output))
    return 1 if failed else 0


def main(argv: list[str], tree: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, required=True,
                        help="the project directory of the repository whose index is staged")
    args = parser.parse_args(argv)
    try:
        prefix = checkout_prefix(args.repo)
        if prefix is None:
            raise ValueError(f"{args.repo} is not in a git checkout")
        checks = discover()
        changes = staged_changes(args.repo, prefix)
        inside = [change for change in changes if not outside(change["path"])]
        marked = {
            check.name: {
                path for marker in check.content_markers
                for path in marked_paths(args.repo, changes if check.repository_wide else inside, marker)
            }
            for check in checks
        }
        selected = select_checks(checks, [c["path"] for c in changes], marked)
        if not selected:
            print("pre-commit: no staged change selects a generator check")
            return 0
        started = time.monotonic()
        status = run_checks(tree, selected, prefix, args.repo)
        if status == 0:
            print(f"pre-commit: {len(selected)} check(s) selected in {time.monotonic() - started:.2f}s")
        return status
    except (OSError, ValueError) as error:
        print(f"pre-commit: error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

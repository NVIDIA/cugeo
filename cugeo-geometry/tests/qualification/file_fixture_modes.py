# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mode assertions shared by the tests of fixture generators.

`assert_generate_and_check_modes`: a local-file generator whose `main()` takes `generate ROOT` and `check
ROOT`; `generate` writes exactly the named files and repeats byte for byte, and `check` passes on them and
fails when any one of them is corrupted.

`assert_sealed_capture_modes`: a generator whose `generate` seals stored captures into the location one
module attribute names and whose `check` reads that location; `generate`, fed the stored captures, rewrites
every output byte for byte, and `check` passes on them and fails when any one of them is changed."""

from __future__ import annotations

import contextlib
import io
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import ModuleType
from typing import Callable
import unittest
from unittest import mock

import pyarrow as pa


@contextlib.contextmanager
def local_only(outputs=(), *, directories=()):
    """Reject processes, sockets and writes outside the declared files and directories, even when
    the caller catches the rejection. Descriptor-relative mutations are refused."""
    allowed = {path.resolve() for path in outputs}
    parents = {path.resolve() for path in directories}
    violations = []
    active = True

    def deny(event):
        violations.append(event)
        raise AssertionError(f"fixture mode attempted {event}")

    def audit(event, args):
        if not active:
            return
        if event == "open":
            path, mode, flags = args
            if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
                if not isinstance(path, (str, bytes)) or (mode is None and not os.path.isabs(path)):
                    deny("unattributable write")
                if Path(os.fsdecode(path)).resolve() not in allowed:
                    deny("undeclared write")
        elif event == "os.mkdir" and args[2] == -1 and Path(os.fsdecode(args[0])).resolve() in parents:
            return
        elif event in {"subprocess.Popen", "os.remove", "os.rename", "os.rmdir", "os.mkdir", "os.symlink",
                       "os.link", "os.truncate", "os.chmod", "os.utime", "os.system", "os.exec",
                       "os.posix_spawn", "os.fork", "os.forkpty", "pty.spawn", "os.startfile",
                       "socket.connect", "socket.bind"}:
            deny(event)

    sys.addaudithook(audit)
    try:
        with mock.patch.object(sys, "dont_write_bytecode", True):
            yield
    finally:
        active = False
        if violations:
            raise AssertionError(f"fixture mode violated local ownership: {violations}")


def assert_generate_and_check_modes(case: unittest.TestCase, tool: ModuleType, names: set[str]) -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)

        def run(mode: str) -> None:
            with mock.patch.object(sys, "argv", [tool.__file__, mode, str(root)]):
                tool.main()

        run("generate")
        case.assertEqual({path.name for path in root.iterdir()}, names)
        original = {name: (root / name).read_bytes() for name in names}
        for _ in range(2):
            run("check")
            run("generate")
            case.assertEqual({path.name: path.read_bytes() for path in root.iterdir()}, original)
        for name in sorted(names):
            with case.subTest(corrupted=name):
                (root / name).write_bytes(original[name] + b"\ncorrupt\n")
                try:
                    with case.assertRaises((SystemExit, AssertionError, ValueError, pa.ArrowException)):
                        run("check")
                finally:
                    (root / name).write_bytes(original[name])
        run("check")


def assert_sealed_capture_modes(case: unittest.TestCase, tool: ModuleType, outputs: list[str],
                                generate: list[str], *, attribute: str = "DIRECTORY",
                                check: Callable[[Path], object] | None = None) -> None:
    """In a scratch copy of `getattr(tool, attribute)` (a fixture directory, or one output file), `check`
    passes and refuses each of `outputs` (names in the directory) changed; then, with every output
    overwritten, `main()` `generate` with the arguments `generate` (the stored captures and identity, read
    from the checked-in fixture) rewrites each output byte for byte and `check` passes again. `check`
    defaults to `main()` `check`; a generator whose `check` binds the location at import passes its own."""
    stored = getattr(tool, attribute)
    with tempfile.TemporaryDirectory() as directory:
        scratch = Path(directory) / stored.name
        if stored.is_dir():
            shutil.copytree(stored, scratch)
        else:
            shutil.copyfile(stored, scratch)

        def path(name: str) -> Path:
            return scratch / name if stored.is_dir() else scratch

        def run(*arguments: str) -> None:
            with mock.patch.object(tool, attribute, scratch), \
                    mock.patch.object(sys, "argv", [tool.__file__, *arguments]), \
                    contextlib.redirect_stdout(io.StringIO()):
                tool.main()

        def checked() -> None:
            check(scratch) if check else run("check")

        original = {name: path(name).read_bytes() for name in outputs}
        checked()
        for name in outputs:
            with case.subTest(changed=name):
                path(name).write_bytes(original[name] + b"\nchanged\n")
                try:
                    with case.assertRaises((SystemExit, AssertionError, ValueError)):
                        checked()
                finally:
                    path(name).write_bytes(original[name])
        for name in outputs:
            path(name).write_bytes(b"overwritten\n")
        run("generate", *generate)
        case.assertEqual({name: path(name).read_bytes() for name in outputs}, original)
        checked()

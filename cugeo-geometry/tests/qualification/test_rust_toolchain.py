# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of tools/rust_toolchain.py, the gate's rust-toolchain suite, and of the agreement between the pin and the
crates' declared rust-version.

RustToolchainTests replace cargo by a fake on PATH that reports a chosen toolchain. CompilerOverrideTests run the
real cargo of the pinned toolchain against a copy of the tool and its pin, with each route by which cargo can be
told to run another compiler pointing at a compiler that reports another release."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools/rust_toolchain.py"
PIN = ROOT / "rust-toolchain.toml"
COMMIT = "4eb161250e340c8f48f66e2b929ef4a5bed7c181"
OTHER_COMMIT = "e457a7b0d326d67b4322ef0d11bd715cfaeda48f"
OTHER_RELEASE = "1.99.1"
OVERRIDES = ("RUSTC", "RUSTUP_TOOLCHAIN", "RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER", "CARGO_BUILD_RUSTC",
             "CARGO_BUILD_RUSTC_WRAPPER", "CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER", "RUSTFMT")


def pinned_release() -> str:
    found = re.search(r'(?m)^channel = "([^"]+)"$', PIN.read_text())
    if found is None:
        raise AssertionError(f"{PIN} has no channel")
    return found.group(1)


def rustc_verbose(release: str, commit: str) -> str:
    return (f"rustc {release} ({commit[:9]} 2025-03-15)\nbinary: rustc\ncommit-hash: {commit}\n"
            f"host: x86_64-unknown-linux-gnu\nrelease: {release}\n")


def fake_cargo(release: str, rustc: tuple[str, str], clippy_commit: str, fmt_commit: str) -> str:
    """A cargo that answers the tool's queries: its version, `rustc ... -- -vV` with the compiler `rustc`
    (release, commit), and the clippy and rustfmt versions."""
    verbose = rustc_verbose(*rustc).replace("\n", "\\n")
    return textwrap.dedent(f"""\
        #!/bin/sh
        case "$*" in
          "--version") echo "cargo {release} (d73d2caf9 2024-12-31)" ;;
          "clippy --version") echo "clippy 0.1.85 ({clippy_commit[:10]} 2025-03-15)" ;;
          "fmt --version") echo "rustfmt 1.8.0-stable ({fmt_commit[:10]} 2025-03-15)" ;;
          "rustc "*" -- -vV") printf '{verbose}' ;;
          *) exit 2 ;;
        esac
        """)


def environment(path: str) -> dict[str, str]:
    env = {name: value for name, value in os.environ.items() if name not in OVERRIDES}
    env["PATH"] = path
    return env


def tool_copy(directory: Path, pin: str | None) -> Path:
    """A copy of the tool in `directory`/tools with `pin` as its rust-toolchain.toml (none when None)."""
    (directory / "tools").mkdir(parents=True)
    shutil.copy(TOOL, directory / "tools/rust_toolchain.py")
    if pin is not None:
        (directory / "rust-toolchain.toml").write_text(pin)
    return directory / "tools/rust_toolchain.py"


def run(tool: Path, env: dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(tool)], env=env, capture_output=True, text=True, timeout=300, cwd="/")


class RustToolchainTests(unittest.TestCase):
    def setUp(self) -> None:
        self.work = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.work)
        self.bin = self.work / "bin"
        self.bin.mkdir()
        self.release = pinned_release()
        self.env = environment(f"{self.bin}:{os.environ['PATH']}")
        self.tool = tool_copy(self.work / "project", PIN.read_text())
        self.cargo(fake_cargo(self.release, (self.release, COMMIT), COMMIT, COMMIT))

    def cargo(self, text: str) -> None:
        (self.bin / "cargo").write_text(text)
        (self.bin / "cargo").chmod(0o755)

    def check(self, tool: Path | None = None) -> subprocess.CompletedProcess:
        return run(tool or self.tool, self.env)

    def assert_refused(self, done: subprocess.CompletedProcess, *named: str) -> None:
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertEqual(done.stdout, "")
        for text in named:
            self.assertIn(text, done.stderr)

    def test_the_pinned_tools_pass_and_are_named(self) -> None:
        done = self.check()
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertRegex(done.stdout, rf"^rust-toolchain: {re.escape(self.release)} \(rustc {re.escape(self.release)} ")
        self.assertIn(f"clippy 0.1.85 ({COMMIT[:10]}", done.stdout)
        self.assertIn(f"rustfmt 1.8.0-stable ({COMMIT[:10]}", done.stdout)
        self.assertEqual([path.name for path in (self.tool.parents[1] / "target").iterdir()], [],
                         "the probe crate is removed")

    def test_a_rustc_of_another_release_fails(self) -> None:
        self.cargo(fake_cargo(self.release, (OTHER_RELEASE, OTHER_COMMIT), COMMIT, COMMIT))
        self.assert_refused(self.check(), f"reports release '{OTHER_RELEASE}'", f"pinned {self.release}")

    def test_a_cargo_of_another_release_fails(self) -> None:
        self.cargo(fake_cargo(OTHER_RELEASE, (self.release, COMMIT), COMMIT, COMMIT))
        self.assert_refused(self.check(), f"cargo --version prints 'cargo {OTHER_RELEASE} ")

    def test_a_clippy_of_another_toolchain_fails(self) -> None:
        self.cargo(fake_cargo(self.release, (self.release, COMMIT), OTHER_COMMIT, COMMIT))
        done = self.check()
        self.assert_refused(done, "cargo clippy --version prints", COMMIT[:9])
        self.assertNotIn("cargo fmt", done.stderr)

    def test_a_rustfmt_of_another_toolchain_fails(self) -> None:
        self.cargo(fake_cargo(self.release, (self.release, COMMIT), COMMIT, OTHER_COMMIT))
        done = self.check()
        self.assert_refused(done, "cargo fmt --version prints", COMMIT[:9])
        self.assertNotIn("cargo clippy", done.stderr)

    def test_a_cargo_that_fails_or_prints_nothing_fails(self) -> None:
        for script in ("#!/bin/sh\nexit 1\n", "#!/bin/sh\n"):
            with self.subTest(script=script):
                self.cargo(script)
                self.assert_refused(self.check(), "rust-toolchain: ")

    def test_a_missing_or_unrecognized_pin_fails(self) -> None:
        for index, text in enumerate((None, "[toolchain]\nprofile = \"minimal\"\n",
                                      "[toolchain]\nchannel = \"stable\"\n", "[other]\nchannel = \"1.85.1\"\n")):
            with self.subTest(pin=text):
                tool = tool_copy(self.work / f"pin-{index}", text)
                self.assert_refused(self.check(tool), "rust-toolchain: ")


class CompilerOverrideTests(unittest.TestCase):
    """The compiler cargo runs is the one checked, whichever route selects it."""

    def setUp(self) -> None:
        self.work = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.work)
        self.project = self.work / "project"
        self.tool = tool_copy(self.project, PIN.read_text())
        self.env = environment(os.environ["PATH"])
        sysroot = subprocess.run(["rustc", "--print", "sysroot"], cwd=ROOT, env=self.env, capture_output=True,
                                 text=True, check=True).stdout.strip()
        pinned = Path(sysroot) / "bin/rustc"
        # A compiler of another release: it answers -vV for itself and leaves every other invocation, such as
        # cargo's target-information queries, to the pinned rustc.
        self.other = self.work / "other-rustc"
        verbose = rustc_verbose(OTHER_RELEASE, OTHER_COMMIT).replace("\n", "\\n")
        self.other.write_text(textwrap.dedent(f"""\
            #!/bin/sh
            for argument in "$@"; do
              [ "$argument" != -vV ] || {{ printf '{verbose}'; exit 0; }}
            done
            exec {pinned} "$@"
            """))
        self.other.chmod(0o755)
        self.wrapper = self.work / "wrapper"
        self.wrapper.write_text(f"#!/bin/sh\nshift\nexec {self.other} \"$@\"\n")
        self.wrapper.chmod(0o755)

    def check(self, **overrides: str) -> subprocess.CompletedProcess:
        return run(self.tool, self.env | overrides)

    def test_the_pinned_toolchain_passes(self) -> None:
        done = self.check()
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn(f"rustc {pinned_release()} ", done.stdout)

    def test_each_route_to_another_compiler_fails(self) -> None:
        routes = {"RUSTC": self.other, "CARGO_BUILD_RUSTC": self.other, "RUSTC_WRAPPER": self.wrapper,
                  "CARGO_BUILD_RUSTC_WRAPPER": self.wrapper, "RUSTC_WORKSPACE_WRAPPER": self.wrapper}
        for name, path in routes.items():
            with self.subTest(route=name):
                done = self.check(**{name: str(path)})
                self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
                self.assertIn(f"reports release '{OTHER_RELEASE}', not the pinned {pinned_release()}", done.stderr)

    def test_a_cargo_configuration_that_names_another_compiler_fails(self) -> None:
        for key, path in (("rustc", self.other), ("rustc-wrapper", self.wrapper)):
            with self.subTest(key=key):
                (self.project / ".cargo").mkdir(exist_ok=True)
                (self.project / ".cargo/config.toml").write_text(f'[build]\n{key} = "{path}"\n')
                done = self.check()
                self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
                self.assertIn(f"reports release '{OTHER_RELEASE}'", done.stderr)


class PinAgreementTests(unittest.TestCase):
    def test_every_crate_declares_the_pinned_release_as_its_rust_version(self) -> None:
        # rust-version is the MSRV cargo enforces; the pin is the only toolchain the gate runs, so any other MSRV
        # is unchecked.
        manifests = [path for path in ROOT.rglob("Cargo.toml")
                     if not {"target", "build", ".venv", "scratch"} & set(path.relative_to(ROOT).parts)]
        declared = {path.relative_to(ROOT).as_posix(): re.findall(r'(?m)^rust-version = "([^"]+)"$',
                                                                 path.read_text()) for path in manifests}
        self.assertIn("Cargo.toml", declared)
        self.assertEqual({path: versions for path, versions in declared.items() if versions},
                         {path: [pinned_release()] for path, versions in declared.items() if versions})
        undeclared = [path for path, text in ((p, (ROOT / p).read_text()) for p in declared)
                      if not declared[path] and "rust-version.workspace = true" not in text
                      and "[package]" in text]
        self.assertEqual(undeclared, [])


if __name__ == "__main__":
    unittest.main()

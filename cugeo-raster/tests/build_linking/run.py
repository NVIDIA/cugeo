#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier Cargo/ELF development linking regressions; requires host PROJ and binutils."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = '''[package]
name = "link-probe"
version = "0.1.0"
edition = "2021"
[lib]
crate-type = ["rlib", "cdylib"]
'''
PROGRAM = 'fn main() { assert_ne!(link_probe::cugeo_raster_link_probe(), 0); }\n'
TEST = '#[test] fn linked() { assert_ne!(link_probe::cugeo_raster_link_probe(), 0); }\n'
LIBRARY = '''#[no_mangle]
pub extern "C" fn cugeo_raster_link_probe() -> u32 { 42 }
#[test] fn linked() { assert_ne!(cugeo_raster_link_probe(), 0); }
'''


class Campaign:
    def __init__(self, root, source):
        self.root = root
        self.source = source
        self.records = []
        self.env = dict(os.environ, CARGO_BUILD_JOBS="2", CARGO_INCREMENTAL="0",
                        CARGO_NET_OFFLINE="true", CARGO_TARGET_DIR=str(root / "target"))
        self.env.pop("CARGO_ENCODED_RUSTFLAGS", None)
        self.env.pop("RUSTFLAGS", None)
        self.cargo = os.environ.get("CARGO", "cargo")
        self.proj = Path(os.environ["CUGEO_PROJ_LIBRARY"]).resolve(strict=True)
        self.env["CUGEO_PROJ_LIBRARY"] = str(self.proj)
        self.capture = root / "link-inputs"
        self.capture.mkdir()
        linker = shutil.which("ld")
        if not linker:
            raise RuntimeError("host ELF linker unavailable")
        recorder = root / "record-linker.py"
        recorder.write_text(
            '#!/usr/bin/env python3\nimport json,os,pathlib,sys\n'
            f'pathlib.Path({str(self.capture)!r}, str(os.getpid())+".json").write_text(json.dumps(sys.argv[1:]))\n'
            f'os.execv({linker!r}, [{linker!r}, *sys.argv[1:]])\n')
        recorder.chmod(0o755)
        self.env["CUGEO_RASTER_REAL_LD"] = str(recorder)

    def run(self, label, command, cwd, *, direct=False):
        env = self.env.copy()
        if direct:
            env.pop("LD_LIBRARY_PATH", None)
        result = subprocess.run([str(arg) for arg in command], cwd=cwd, env=env,
                                capture_output=True, text=True)
        (self.root / f"{label}.log").write_text(result.stdout + result.stderr)
        self.records.append(dict(label=label, command=[str(arg) for arg in command],
                                 cwd=str(cwd), exit=result.returncode))
        (self.root / "commands.json").write_text(json.dumps(self.records, indent=2))
        if result.returncode:
            raise RuntimeError(f"{label} exited {result.returncode}: {result.stderr}")
        return result.stdout

    def cargo_artifacts(self, package, label, *args):
        args = list(args)
        boundary = args.index("--") if "--" in args else len(args)
        args[boundary:boundary] = ["--locked", "--offline", "--message-format=json"]
        output = self.run(label, [self.cargo, *args], package)
        artifacts = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
        for item in artifacts:
            if item.get("reason") == "build-script-executed" and "link-probe" in item["package_id"]:
                self.out_dir = Path(item["out_dir"])
        return [item for item in artifacts if item.get("reason") == "compiler-artifact"]

    def executable(self, package, label, *args):
        artifacts = self.cargo_artifacts(package, label, *args)
        kind = next((kind for kind in ("test", "example", "bench", "bin")
                     if "--" + kind in args), None)
        paths = {item["executable"] for item in artifacts if item.get("executable")
                 and (kind is None or kind in item["target"]["kind"])}
        if len(paths) != 1:
            raise RuntimeError(f"{label}: expected one Cargo executable, got {paths}")
        path = Path(paths.pop())
        self.run(label + "-direct", [path], package, direct=True)
        dynamic = self.run(label + "-elf", ["readelf", "-d", path], package)
        if str(self.proj.parent) not in dynamic or "libcugeo_proj.so" not in dynamic:
            raise RuntimeError(f"{label}: executable lacks PROJ dependency or development RUNPATH")
        return path

    def package(self):
        package = self.root / "package"
        (package / "src").mkdir(parents=True)
        (package / "include/cugeo/raster").mkdir(parents=True)
        (package / "config").mkdir()
        shutil.copytree(self.source / "build_support", package / "build_support",
                        ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copyfile(self.source / "build.rs", package / "build.rs")
        with (package / "build_support/mod.rs").open("a") as module:
            module.write('\npub(crate) fn force_probe_dependency() { link_development_runtime_library("cugeo_proj"); }\n')
        build = package / "build.rs"
        build.write_text(build.read_text().replace(
            "build_support::run();", "build_support::run(); build_support::force_probe_dependency();"))
        shutil.copyfile(self.source / "config/production-build.txt", package / "config/production-build.txt")
        for name in ("kernels/rpc_uncertainty.c", "kernels/cuda/rpc_uncertainty_math.h"):
            destination = package / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.source / name, destination)
        (package / "include/cugeo/raster/raster.h").write_text(
            'CUGEO_RASTER_API unsigned cugeo_raster_link_probe(void);\n')
        (package / "VERSION").write_text("0.1.0\n")
        (package / "Cargo.toml").write_text(MANIFEST)
        (package / "src/lib.rs").write_text(LIBRARY)
        self.run("lock", [self.cargo, "generate-lockfile", "--offline"], package)
        return package

    def check(self):
        package = self.package()
        # Nested support code is not a Cargo target.
        for directory in ("tests/support", "examples/support"):
            (package / directory).mkdir(parents=True)
            (package / directory / "nested.rs").write_text("not a Rust target\n")
        self.cargo_artifacts(package, "targetless", "build", "--lib")
        library = self.root / "target/debug/liblink_probe.so"
        dynamic = self.run("library-elf", ["readelf", "-d", library], package)
        paths = [line for line in dynamic.splitlines() if "RUNPATH" in line or "RPATH" in line]
        if len(paths) != 1 or "[$ORIGIN]" not in paths[0]:
            raise RuntimeError(f"shared library runtime paths: {paths}")
        symbols = self.run("library-symbols", ["nm", "-D", "--defined-only", library], package)
        names = {line.split()[-1] for line in symbols.splitlines()}
        if names != {"CUGEO_RASTER_8.0", "cugeo_raster_link_probe@@CUGEO_RASTER_8.0"}:
            raise RuntimeError(f"unexpected shared exports: {names}")
        self.executable(package, "unit", "test", "--lib", "--no-run")
        (package / "dev").mkdir()
        (package / "dev/example.rs").write_text(PROGRAM)
        (package / "dev/test.rs").write_text(TEST)
        (package / "dev/bench.rs").write_text(PROGRAM)
        (package / "dev/bin.rs").write_text(PROGRAM)
        declarations = '''
[[example]]
name="declared"
path="dev/example.rs"
[[test]]
name="declared"
path="dev/test.rs"
[[bench]]
name="declared"
path="dev/bench.rs"
harness=false
[[bin]]
name="declared"
path="dev/bin.rs"
'''
        (package / "Cargo.toml").write_text(MANIFEST + declarations)
        for label, args in (("example", ("build", "--example", "declared")),
                            ("integration", ("test", "--test", "declared", "--no-run")),
                            ("bench", ("build", "--bench", "declared")),
                            ("bin", ("build", "--bin", "declared"))):
            self.executable(package, label, *args)
        (package / "Cargo.toml").write_text(MANIFEST)
        self.cargo_artifacts(package, "declared-removal", "build", "--lib")
        (package / "examples/automatic.rs").write_text(PROGRAM)
        (package / "tests/automatic.rs").write_text(TEST)
        self.executable(package, "automatic-example", "build", "--example", "automatic")
        self.executable(package, "automatic-test", "test", "--test", "automatic", "--no-run")
        self.executable(package, "non-pie", "rustc", "--example", "automatic", "--",
                        "-C", "relocation-model=static", "-C", "link-arg=-no-pie")
        (package / "examples/automatic.rs").unlink()
        (package / "tests/automatic.rs").unlink()
        self.cargo_artifacts(package, "automatic-removal", "build", "--lib")
        self.run("archive", [self.cargo, "package", "--offline", "--locked", "--allow-dirty", "--no-verify"], package)
        archive = self.root / "target/package/link-probe-0.1.0.crate"
        unrelated = self.root / "unrelated"
        vendor = unrelated / "vendor"
        vendor.mkdir(parents=True)
        (unrelated / "Cargo.toml").write_text('[workspace]\nmembers=[]\n')
        with tarfile.open(archive) as stream:
            stream.extractall(vendor)
        dependency = vendor / "link-probe-0.1.0"
        checksums = {path.relative_to(dependency).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                     for path in dependency.rglob("*") if path.is_file()}
        (dependency / ".cargo-checksum.json").write_text(json.dumps(dict(files=checksums, package=None)))
        consumer = self.root / "consumer"
        (consumer / "src").mkdir(parents=True)
        (consumer / "src/main.rs").write_text(PROGRAM)
        self.consumer(consumer, f'link-probe={{path={json.dumps(str(dependency))}}}', "path-consumer")
        (consumer / ".cargo").mkdir()
        (consumer / ".cargo/config.toml").write_text(
            '[source.crates-io]\nreplace-with="local"\n[source.local]\ndirectory=' + json.dumps(str(vendor)) + '\n')
        self.consumer(consumer, 'link-probe="=0.1.0"', "directory-consumer")
        # A workspace patch must remain in the outer Cargo resolution context.
        (consumer / ".cargo/config.toml").unlink()
        patched = consumer / "patched"
        (patched / "src").mkdir(parents=True)
        (patched / "Cargo.toml").write_text('[package]\nname="only-local-link-probe"\nversion="0.1.0"\n')
        (patched / "src/lib.rs").write_text("pub fn value() {}\n")
        with (package / "Cargo.toml").open("a") as manifest:
            manifest.write('\n[dependencies]\nonly-local-link-probe="=0.1.0"\n')
        self.consumer(consumer, f'link-probe={{path={json.dumps(str(package))}}}', "patched-consumer",
                      '[workspace]\nmembers=["patched"]\n[patch.crates-io]\nonly-local-link-probe={path="patched"}\n')
        inputs = [json.loads(path.read_text()) for path in self.capture.glob("*.json")]
        if not any("-shared" in args or "--shared" in args for args in inputs):
            raise RuntimeError("no shared link captured")
        if not any("-pie" in args for args in inputs) or not any(
                "-pie" not in args and "-shared" not in args and "--shared" not in args for args in inputs):
            raise RuntimeError("PIE/non-PIE executable links not both captured")
        self.reject_invalid_links(package)
        print(f"Cargo/ELF linking passed: {len(self.records)} commands, {len(inputs)} captured links")

    def reject_invalid_links(self, package):
        source = self.root / "guard.c"
        source.write_text("int main(void) { return 0; }\n")
        wrapper = self.out_dir / "cugeo-raster-linker"
        sentinel = "--cugeo-raster-version-wrapper-required"
        anonymous = self.root / "anonymous.map"
        anonymous.write_text("{\n  global:\n    main;\n  local:\n    *;\n};\n")
        cases = {
            "duplicate-sentinel": ["-Wl," + sentinel + "," + sentinel],
            "shared-without-map": ["-shared", "-Wl," + sentinel],
            "map-without-sentinel": ["-shared", "-Wl,--version-script=" + str(anonymous)],
            "unexpected-map": ["-shared", "-Wl," + sentinel + ",--version-script=/dev/null"],
        }
        for label, flags in cases.items():
            command = ["cc", "-fPIC", "-B" + str(wrapper), source, *flags, "-o", self.root / label]
            result = subprocess.run([str(arg) for arg in command], cwd=package, env=self.env,
                                    capture_output=True, text=True)
            (self.root / (label + ".log")).write_text(result.stdout + result.stderr)
            self.records.append(dict(label=label, command=[str(arg) for arg in command],
                                     cwd=str(package), exit=result.returncode, expected_rejection=True))
            (self.root / "commands.json").write_text(json.dumps(self.records, indent=2))
            if result.returncode == 0:
                raise RuntimeError(f"{label}: invalid link unexpectedly succeeded")

    def consumer(self, package, dependency, label, workspace="[workspace]\n"):
        (package / "Cargo.toml").write_text(
            '[package]\nname="consumer"\nversion="0.1.0"\nedition="2021"\n'
            + workspace + '[dependencies]\n' + dependency + '\n')
        self.run(label + "-lock", [self.cargo, "generate-lockfile", "--offline"], package)
        self.cargo_artifacts(package, label, "build")
        # Cargo does not propagate a dependency's build-script link args to its consumers.
        self.run(label + "-direct", [self.root / "target/debug/consumer"], package)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--source-root", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.work_dir:
        args.work_dir.mkdir(parents=True, exist_ok=False)
        Campaign(args.work_dir.resolve(), args.source_root.resolve()).check()
    else:
        with tempfile.TemporaryDirectory(prefix="cugeo-build-linking-") as directory:
            Campaign(Path(directory), args.source_root.resolve()).check()


if __name__ == "__main__":
    main()

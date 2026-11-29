# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the optional ERFA-owning artifact from local, pinned inputs only.

The optional Cargo lock is generated offline from the core lock unless supplied;
every third-party package must match the core's existing closure. The private ERFA
prefix and existing source/build receipts identify the approved static input. No source acquisition, package
installation or core copy is performed. Output must be a new directory.
This is a compiler entry point; run only in an admitted compilation phase.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import shlex
import subprocess
import sys
import tomllib


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def build(output, erfa, receipt_path, identity_path, commands_path, lock=None, core_prefix=None):
    root = Path(__file__).resolve().parents[1]
    source = root/"extensions/sentinel2/physical/native"
    approved = {(p["name"],p["version"],p.get("checksum")) for p in tomllib.loads((root/"Cargo.lock").read_text())["package"]}
    receipt = json.loads(receipt_path.read_text())
    identity = json.loads(identity_path.read_text())
    library = erfa/"lib/liberfa.a"
    require(identity["version"] == "2.0.1" and identity["sha256"] == "d5469fbd0b212b3c7270c1da15c9bd82f37da9218fc89627f98283d27b416cbf", "unapproved ERFA source identity")
    require(digest(library) == receipt["library_sha256"] == "4309c038223d5f14368f079cc0fcd382027d56418d1a86c86ff862afcb44dc65", "unapproved ERFA static input")
    require(Path(receipt["library"]).resolve() == library.resolve(), "ERFA build receipt names another library")
    source_root = Path(identity["source_root"])
    require(digest(erfa/"include/erfa.h") == digest(source_root/"src/erfa.h"), "ERFA installed/source header mismatch")
    commands = [c for c in json.loads(commands_path.read_text()) if c["output"].startswith("src/liberfa.a.p/")]
    require(commands and len(commands) == receipt["pic_library_compile_units"], "incomplete ERFA compile receipt")
    for item in commands:
        flags = shlex.split(item["command"])
        require("-fPIC" in flags and not {"-ffast-math","-Ofast"}.intersection(flags), "ERFA flags are not approved PIC/precise math")
    output.mkdir(parents=True, exist_ok=False)
    shutil.copytree(source, output/"source")
    shutil.copy2(source.parent/"interface.rs",output/"interface.rs")
    shutil.copy2(source/"Cargo.toml.in",output/"source/Cargo.toml")
    shutil.copy2(lock or root/"Cargo.lock",output/"source/Cargo.lock")
    environment = dict(os.environ,CUGEO_SENTINEL2_ERFA_PREFIX=str(erfa),CARGO_TARGET_DIR=str(output/"target"),CARGO_BUILD_JOBS="1")
    if lock is None:
        subprocess.run(["cargo","metadata","--manifest-path",str(output/"source/Cargo.toml"),"--offline","--format-version","1"],
                       env=environment,stdout=subprocess.DEVNULL,check=True)
    packages = tomllib.loads((output/"source/Cargo.lock").read_text())["package"]
    for package in packages:
        own = package["name"] == "cugeo-sentinel2-physical" and package["version"] == "0.1.0" and "source" not in package
        require(own or (package["name"],package["version"],package.get("checksum")) in approved,
                "optional dependency differs from core closure")
    (output/"closure.json").write_text(json.dumps(dict(packages=packages,core_lock_sha256=digest(root/"Cargo.lock"),
        component_lock_sha256=digest(output/"source/Cargo.lock"),all_packages_in_approved_core_closure=True),indent=2)+"\n")
    command = ["cargo","build","--manifest-path",str(output/"source/Cargo.toml"),"--locked","--offline","--release","--jobs","1"]
    terrain = None
    if core_prefix is not None:
        terrain = core_prefix/"include/cugeo/raster/detail/terrain_ray.cuh"
        if not terrain.is_file():
            raise ValueError("CUDA physical builds require the installed core terrain header")
        if not (core_prefix/"include/cugeo/proj/experimental/device/route.cuh").is_file():
            raise ValueError("CUDA physical builds require installed PROJ device headers")
        shutil.copy2(root/"config/production-build.txt",output/"production-build.txt")
        environment.update(CUGEO_RASTER_PRODUCTION_CONTRACT=str(output/"production-build.txt"),
                           CUGEO_RASTER_CORE_INCLUDE=str(core_prefix/"include"))
        command += ["--features","cuda"]
    subprocess.run(command,env=environment,check=True)
    artifact = output/"target/release/libcugeo_sentinel2_physical.so"
    assert artifact.is_file()
    (output/"artifact.json").write_text(json.dumps(dict(artifact=str(artifact),sha256=digest(artifact),
        erfa=dict(existing_build_receipt=dict(path=str(receipt_path),sha256=digest(receipt_path)),
            source_identity=dict(path=str(identity_path),sha256=digest(identity_path)),
            compile_commands=dict(path=str(commands_path),sha256=digest(commands_path)),
            library_sha256=digest(library),header_sha256=digest(erfa/"include/erfa.h"),
            rebuilt=False,retained_build=receipt),command=command,cuda=core_prefix is not None,
        python=sys.executable,compilers={name:subprocess.check_output([name,"-Vv" if name == "rustc" else "--version"],text=True) for name in ("rustc","cargo","cc")},
        sources={str(path.relative_to(output)):digest(path) for path in sorted((output/"source").rglob("*")) if path.is_file()},
        interface_sha256=digest(output/"interface.rs"),
        shared_terrain_header_sha256=None if terrain is None else digest(terrain),
        qualification="not established by compilation"),indent=2)+"\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--erfa-prefix",type=Path,required=True)
    parser.add_argument("--erfa-receipt",type=Path,required=True)
    parser.add_argument("--erfa-source-identity",type=Path,required=True)
    parser.add_argument("--erfa-compile-commands",type=Path,required=True)
    parser.add_argument("--lock-file",type=Path)
    parser.add_argument("--core-prefix",type=Path,help="enable CUDA using an isolated installation containing Raster terrain and PROJ device headers")
    args=parser.parse_args()
    build(args.output.resolve(),args.erfa_prefix.resolve(strict=True),args.erfa_receipt.resolve(strict=True),
          args.erfa_source_identity.resolve(strict=True),args.erfa_compile_commands.resolve(strict=True),
          None if args.lock_file is None else args.lock_file.resolve(strict=True),
          None if args.core_prefix is None else args.core_prefix.resolve(strict=True))

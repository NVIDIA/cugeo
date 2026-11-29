# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fetch every crates.io package the Cargo.lock files given as arguments name into $CARGO_HOME, as `cargo fetch` of
their workspaces would, so cargo builds them with CARGO_NET_OFFLINE. The workspaces' own manifests are not inputs:
for each lock, a scratch package depends on each crate it locks at its exact version (one package per lock, since
cargo resolves no two semver-compatible versions of a crate in one package, and the locks of different workspaces
can hold such versions), `cargo fetch` downloads them with their index entries, and every locked crate's archive is
then checked against its lock checksum. Exit 1 when one is missing or differs, or when the locks name no crate."""
import hashlib
import os
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

REGISTRY = "registry+https://github.com/rust-lang/crates.io-index"


def locked(path):
    """The crates.io packages the Cargo.lock at `path` locks, (name, version) to checksum."""
    return {(package["name"], package["version"]): package["checksum"]
            for package in tomllib.loads(Path(path).read_text()).get("package", [])
            if package.get("source") == REGISTRY}


def fetch(crates):
    """`cargo fetch` of a scratch package depending on each of `crates` at its exact version."""
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        lines = ['[package]', 'name = "cugeo-crate-fetch"', 'version = "0.0.0"', 'edition = "2021"', "",
                 "[dependencies]"]
        for name, version in sorted(crates):
            key = f"{name}-{version}".replace(".", "_").replace("+", "_")
            lines.append(f'"{key}" = {{ package = "{name}", version = "={version}", default-features = false }}')
        (root / "Cargo.toml").write_text("\n".join(lines) + "\n")
        (root / "src").mkdir()
        (root / "src/lib.rs").write_text("")
        subprocess.run(["cargo", "fetch", "--quiet"], cwd=root, check=True)


def main(paths):
    crates = {}
    for path in paths:
        own = locked(path)
        if own:
            fetch(own)
        crates.update(own)
    if not crates:
        print(f"fetch-crates: {', '.join(paths)} name no crates.io package", file=sys.stderr)
        return 1
    cache = Path(os.environ["CARGO_HOME"]) / "registry/cache"
    archives = {path.name: path for path in cache.glob("*/*.crate")}
    bad = []
    for (name, version), checksum in sorted(crates.items()):
        archive = archives.get(f"{name}-{version}.crate")
        if archive is None or hashlib.sha256(archive.read_bytes()).hexdigest() != checksum:
            bad.append(f"{name} {version}")
    if bad:
        print(f"fetch-crates: missing or not the locked checksum: {', '.join(bad)}", file=sys.stderr)
        return 1
    print(f"fetch-crates: {len(crates)} locked crates")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

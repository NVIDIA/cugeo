#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Identity-checked caches that let build.sh rebuild without the network.

`deps stamp --root R` records, in R/deps.stamp.json, the sha256 of
ubuntu-deps.sh (which holds the package list), of each .deb in R/debs and of
the extracted prefix R/deps (files by content, links by target), and the
resolved extraction prefix R/deps/usr. `deps check --root R` exits 0 when the
stamp exists and all four still match. It exits 1 naming the first difference
otherwise. Both refuse a root without R/debs and R/deps/usr, with no .deb,
with nothing extracted, or with a symlink at R/deps or R/deps/usr; build.sh
then extracts again.

`downloads harvest --cache C --velox-source S --build B` copies the third-party
archives a finished adapter build B downloaded (Velox's FetchContent and
ExternalProject sources, Arrow's own bundled dependencies) into
C/<inventory sha256 of S>/ with an index of name, variable, original URL,
pinned sha256 and file. Only archives whose sha256 equals the hash the build
pinned are kept; downloads with no known override variable are listed and
left out. `downloads env --cache C --velox-source S` verifies every indexed
archive and prints one VARIABLE=VALUE line per override: VELOX_<NAME>_URL and
VELOX_<NAME>_SHA256 for Velox's dependencies (CMake/ResolveDependency.cmake
reads them at configure time), ARROW_<NAME>_URL for Arrow's (its
ThirdpartyToolchain.cmake reads them when the build configures Arrow). It
prints nothing when C holds no entry for S, and exits 1 naming an archive whose
content differs from its index.

The key is the snapshot's recorded inventory digest, so a new Velox commit or
patch series starts a new entry and never reuses archives pinned by another.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

UBUNTU_DEPS = Path(__file__).resolve().parent / "ubuntu-deps.sh"
# Download script name (download-<name>.cmake) -> override variable prefix.
VELOX_DOWNLOADS = {
    "arrow_ep": "VELOX_ARROW", "curl-populate": "VELOX_CURL", "fastfloat-populate": "VELOX_FASTFLOAT",
    "folly-populate": "VELOX_FOLLY", "libstemmer": "VELOX_STEMMER", "protobuf-populate": "VELOX_PROTOBUF",
    "simdjson-populate": "VELOX_SIMDJSON", "xsimd-populate": "VELOX_XSIMD",
}
ARROW_DOWNLOADS = {
    "boost_ep": "ARROW_BOOST", "googletest-populate": "ARROW_GTEST", "lz4_ep": "ARROW_LZ4",
    "rapidjson_ep": "ARROW_RAPIDJSON", "snappy_ep": "ARROW_SNAPPY",
}


class CacheError(Exception):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_sha256(root: Path) -> tuple[str, int]:
    """Digest of every file (by content) and link (by target) under root, and their count."""
    digest, count = hashlib.sha256(), 0
    for directory, names, files in os.walk(root):
        names.sort()
        base = Path(directory)
        for name in sorted(files + [n for n in names if (base / n).is_symlink()]):
            path = base / name
            relative = path.relative_to(root).as_posix()
            entry = f"L {relative} {os.readlink(path)}" if path.is_symlink() else f"F {relative} {sha256(path)}"
            digest.update(entry.encode() + b"\n")
            count += 1
    return digest.hexdigest(), count


def deps_state(root: Path) -> dict:
    """The digests and resolved extraction prefix; refuses missing or linked extraction directories and empty inputs."""
    if (root / "deps").is_symlink() or (root / "deps" / "usr").is_symlink():
        raise CacheError(f"{root}/deps and {root}/deps/usr must be directories, not symlinks; "
                         f"run ubuntu-deps.sh {root}")
    if not (root / "debs").is_dir() or not (root / "deps" / "usr").is_dir():
        raise CacheError(f"{root}/debs or {root}/deps/usr is missing; run ubuntu-deps.sh {root}")
    debs = {path.name: sha256(path) for path in sorted((root / "debs").glob("*.deb"))}
    tree, count = tree_sha256(root / "deps")
    if not debs or not count:
        raise CacheError(f"{root}: {len(debs)} .deb files and {count} extracted entries; "
                         f"an ubuntu-deps.sh prefix holds both")
    return {"ubuntu_deps_sha256": sha256(UBUNTU_DEPS), "debs": debs, "deps_sha256": tree,
            "deps_entries": count, "deps_prefix": str((root / "deps" / "usr").resolve())}


def deps_stamp(root: Path) -> None:
    state = deps_state(root)
    (root / "deps.stamp.json").write_text(json.dumps(state, indent=2) + "\n")
    print(f"{root}/deps.stamp.json: {len(state['debs'])} packages, {state['deps_entries']} entries")


def deps_check(root: Path) -> None:
    stamp_path = root / "deps.stamp.json"
    try:
        stamp = json.loads(stamp_path.read_text())
    except (OSError, ValueError):
        raise CacheError(f"{stamp_path} is missing or unreadable; the extraction did not finish")
    if stamp.get("ubuntu_deps_sha256") != sha256(UBUNTU_DEPS):
        raise CacheError(f"{stamp_path} records another ubuntu-deps.sh package list")
    state = deps_state(root)
    for key, what in (("debs", "the .deb files differ"), ("deps_sha256", "the extracted prefix differs"),
                      ("deps_prefix", "the extraction location differs")):
        if stamp.get(key) != state[key]:
            raise CacheError(f"{root}: {what} from {stamp_path}")
    print(f"{root}: the stamped ubuntu-deps.sh prefix")


def snapshot_key(velox_source: Path) -> str:
    identity_path = velox_source.with_name(velox_source.name + ".identity.json")
    try:
        key = json.loads(identity_path.read_text())["inventory_sha256"]
    except (OSError, ValueError, KeyError, TypeError):
        raise CacheError(f"{identity_path} has no inventory_sha256; prepare the snapshot with prepare-velox.py velox")
    if not re.fullmatch(r"[0-9a-f]{64}", str(key)):
        raise CacheError(f"{identity_path}: inventory_sha256 {key!r} is not a sha256")
    return key


def read_index(entry: Path) -> list[dict]:
    path = entry / "index.json"
    if not path.is_file():
        return []
    try:
        return json.loads(path.read_text())["downloads"]
    except (ValueError, KeyError, TypeError):
        raise CacheError(f"{path} is unreadable; remove {entry}")


def parse_download(script: Path) -> tuple[str, str, list[str]]:
    """The local archive path, pinned sha256 and URLs of an ExternalProject download script."""
    text = script.read_text()
    file = re.search(r'file\("SHA256" "([^"]+)" actual_value\)', text)
    pinned = re.search(r"SHA256='([0-9a-f]{64})'", text)
    urls = re.findall(r"\[====\[(.*?)\]====\]", text)
    if not (file and pinned and urls):
        raise CacheError(f"{script}: no archive, SHA256 hash or URL; the download is not a pinned archive")
    return file.group(1), pinned.group(1), urls


def harvest(cache: Path, velox_source: Path, build: Path) -> None:
    entry = cache / snapshot_key(velox_source)
    entry.mkdir(parents=True, exist_ok=True)
    downloads = {item["variable"]: item for item in read_index(entry)}
    skipped = []
    for script in sorted(build.rglob("download-*.cmake")):
        name = script.name[len("download-"):-len(".cmake")]
        table = ARROW_DOWNLOADS if "arrow_ep-build" in script.parts else VELOX_DOWNLOADS
        variable = table.get(name)
        archive, pinned, urls = parse_download(script)
        if variable is None:
            skipped.append(f"{name} ({urls[0]})")
            continue
        if variable in downloads or not Path(archive).is_file():
            continue
        if sha256(Path(archive)) != pinned:
            raise CacheError(f"{archive}: sha256 differs from the {pinned} {script} pins")
        target = entry / variable / Path(archive).name
        target.parent.mkdir(exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as handle:
            shutil.copyfile(archive, handle.name)
        os.replace(handle.name, target)
        downloads[variable] = {"name": name, "variable": variable, "url": next(
            (url for url in urls if not url.startswith("file://")), urls[0]), "sha256": pinned,
            "file": target.relative_to(entry).as_posix(), "velox": table is VELOX_DOWNLOADS}
    with tempfile.NamedTemporaryFile("w", dir=entry, delete=False) as handle:
        json.dump({"velox_inventory_sha256": entry.name,
                   "downloads": sorted(downloads.values(), key=lambda item: item["variable"])}, handle, indent=2)
        handle.write("\n")
    os.replace(handle.name, entry / "index.json")
    print(f"{entry}: {len(downloads)} archives" +
          (f"; not cached (no override variable): {', '.join(skipped)}" if skipped else ""))


def environment(cache: Path, velox_source: Path) -> None:
    entry = cache / snapshot_key(velox_source)
    for item in read_index(entry):
        archive = entry / item["file"]
        if not archive.is_file() or sha256(archive) != item["sha256"]:
            raise CacheError(f"{archive}: missing, or its sha256 is not the {item['sha256']} "
                             f"{entry}/index.json records; remove {entry}")
        print(f"{item['variable']}_URL=file://{archive}")
        if item["velox"]:
            print(f"{item['variable']}_SHA256={item['sha256']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    groups = parser.add_subparsers(dest="group", required=True)
    deps = groups.add_parser("deps", help="stamp or check an ubuntu-deps.sh prefix")
    deps.add_argument("command", choices=("stamp", "check"))
    deps.add_argument("--root", type=Path, required=True, help="directory holding debs/ and deps/")
    downloads = groups.add_parser("downloads", help="harvest or use Velox's third-party archives")
    downloads.add_argument("command", choices=("harvest", "env"))
    downloads.add_argument("--cache", type=Path, required=True, help="persistent archive cache")
    downloads.add_argument("--velox-source", type=Path, required=True, help="snapshot of prepare-velox.py velox")
    downloads.add_argument("--build", type=Path, help="finished adapter-build tree (harvest)")
    args = parser.parse_args()
    try:
        if args.group == "deps":
            (deps_stamp if args.command == "stamp" else deps_check)(args.root)
        elif args.command == "harvest":
            if args.build is None:
                parser.error("harvest needs --build")
            harvest(args.cache.resolve(), args.velox_source, args.build)
        else:
            environment(args.cache.resolve(), args.velox_source)
    except CacheError as error:
        print(f"build-cache: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

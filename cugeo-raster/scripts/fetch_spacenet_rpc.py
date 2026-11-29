#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fetch one pinned SpaceNet P1BS TIFF/RPB pair once for offline RPC checks.

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import pathlib
import re
import subprocess
import tempfile


URL = (
    "https://spacenet-dataset.s3.amazonaws.com/AOIs/AOI_6_Atlanta/metadata/"
    "1030010003D22F00/058587060010_01_P001_PAN/"
    "09DEC22163621-P1BS-058587060010_01_P001.TIF"
)
SIZE = 1_894_248_023
ETAG = '"ffe993fe9dcc5c2faaf36a637e0d8d2d-226"'
SHA256 = "7f690191bc19dcb605ebcd8a53285d2af5fb7907792636ce7b844a191e4a7648"
RPB_URL = URL.removesuffix(".TIF") + ".RPB"
RPB_SHA256 = "bbcb6e799c75d970512d2eebcda71d79db4618768d472ecc9bfbad1b45564a60"


def _range(output: pathlib.Path, start: int, stop: int, directory: pathlib.Path) -> None:
    with tempfile.TemporaryDirectory(dir=directory) as temporary:
        part = pathlib.Path(temporary) / "range.bin"
        headers = pathlib.Path(temporary) / "headers.txt"
        command = [
            "curl", "-fsSL", "--retry", "3", "--max-time", "180",
            "--range", f"{start}-{stop}", "--dump-header", str(headers),
            "--output", str(part), URL,
        ]
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
        header = headers.read_text(encoding="latin-1")
        expected_range = f"bytes {start}-{stop}/{SIZE}"
        if not re.search(rf"(?im)^content-range:\s*{re.escape(expected_range)}\s*$", header):
            raise RuntimeError(f"HTTP response did not confirm byte range {expected_range}")
        if not re.search(rf"(?im)^etag:\s*{re.escape(ETAG)}\s*$", header):
            raise RuntimeError("S3 object ETag changed during download")
        if part.stat().st_size != stop - start + 1:
            raise RuntimeError(f"short S3 range {start}-{stop}")
        with part.open("rb") as source, output.open("r+b", buffering=0) as destination:
            destination.seek(start)
            while block := source.read(1024 * 1024):
                destination.write(block)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=pathlib.Path)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--chunk-mib", type=int, default=32)
    args = parser.parse_args()
    sidecar = args.output.with_suffix(".RPB")
    partial = args.output.with_suffix(args.output.suffix + ".partial")
    sidecar_partial = sidecar.with_suffix(".RPB.partial")
    if any(path.exists() for path in (args.output, sidecar, partial, sidecar_partial)):
        parser.error("TIFF, RPB, or partial file already exists")
    if not 1 <= args.jobs <= 16 or not 1 <= args.chunk_mib <= 128:
        parser.error("jobs must be 1..16 and chunk-mib must be 1..128")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    chunk = args.chunk_mib * 1024 * 1024
    ranges = [(start, min(start + chunk, SIZE) - 1) for start in range(0, SIZE, chunk)]
    try:
        with partial.open("wb") as target:
            target.truncate(SIZE)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as executor:
            futures = [executor.submit(_range, partial, start, stop, args.output.parent)
                       for start, stop in ranges]
            for index, future in enumerate(concurrent.futures.as_completed(futures), start=1):
                future.result()
                if index % 8 == 0 or index == len(ranges):
                    print(f"verified {index}/{len(ranges)} byte ranges", flush=True)
        digest = hashlib.sha256()
        with partial.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        value = digest.hexdigest()
        if value != SHA256:
            raise RuntimeError("source SHA-256 differs from the pinned scene")
        subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-time", "60",
                        "--output", str(sidecar_partial), RPB_URL], check=True)
        rpb_digest = hashlib.sha256(sidecar_partial.read_bytes()).hexdigest()
        if rpb_digest != RPB_SHA256:
            raise RuntimeError("RPC sidecar SHA-256 differs from the pinned scene")
        os.replace(partial, args.output)
        os.replace(sidecar_partial, sidecar)
    except BaseException:
        partial.unlink(missing_ok=True)
        sidecar_partial.unlink(missing_ok=True)
        raise
    print(json.dumps({"url": URL, "bytes": SIZE, "etag": ETAG,
                      "sha256": value, "path": str(args.output.resolve()),
                      "rpb_url": RPB_URL, "rpb_sha256": rpb_digest,
                      "rpb_path": str(sidecar.resolve())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

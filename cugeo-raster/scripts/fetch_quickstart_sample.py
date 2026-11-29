# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Download Rasterio's original RGB byte sample and verify its SHA-256."""

import argparse
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

URL = "https://raw.githubusercontent.com/rasterio/rasterio/1.4.4/tests/data/RGB.byte.tif"
SHA256 = "d7cbe932c7ed74a627706a9e9df99f706df3e5abc7d45a49e9d00677a6b09eb4"


def fetch(directory):
    path = Path(directory) / "RGB.byte.tif"
    data = path.read_bytes() if path.exists() else urlopen(URL, timeout=60).read()
    if sha256(data).hexdigest() != SHA256:
        raise ValueError("RGB.byte.tif SHA-256 mismatch")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(fetch(parser.parse_args().directory))

#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand production C component matrix; run under the shared GPU admission."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.generate_jpeg2000_components import verify

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("binary", type=Path)
args = parser.parse_args()
directory = ROOT / "tests/data/jpeg2000_components"
fixtures = verify(directory)
for fixture in fixtures:
    shape = fixture["structure"]
    command = [args.binary.resolve(), "--components",
               directory / fixture["artifact"]["path"],
               directory / fixture["oracle"]["pixels"]["path"],
               shape["width"], shape["height"], shape["components"], shape["sample_bits"]]
    if os.environ.get("CUGEO_RASTER_COMPONENTS_OLD_SDK") == "1" and shape["components"] == 9:
        command.append("--unsupported")
    subprocess.run(list(map(str, command)), cwd=ROOT, check=True, timeout=120)
print(f"PASS production C component sources={len(fixtures)}")

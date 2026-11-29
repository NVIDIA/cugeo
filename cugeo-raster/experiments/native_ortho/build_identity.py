# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Identify the live raster source dependency of an isolated experiment build."""
import hashlib
from pathlib import Path
import subprocess


def raster_sources(root):
    root = Path(root)
    files = [root / name for name in ('Cargo.toml', 'Cargo.lock', 'build.rs', 'VERSION')]
    for name in ('src', 'build_support', 'kernels', 'include', 'config'):
        files.extend(path for path in (root / name).rglob('*') if path.is_file())
    fixtures = subprocess.check_output(['git', '-C', str(root), 'ls-files', '-z', '--cached', '--others', '--exclude-standard', '--', 'tests'])
    files.extend(root / path.decode() for path in fixtures.split(b'\0') if path)
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(files)}


def source_identity(root):
    return {
        'head': subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip(),
        'source_sha256': raster_sources(root),
    }

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Content identities for immutable files and standalone experiment validation."""

import hashlib
import operator
import threading
from collections import OrderedDict
from pathlib import Path


class FileIdentities:
    """Capture versioned canonical files; caller keeps them immutable while live.

    Concurrent callers share captured identities. Replacements change identity.
    max_entries bounds retained digests, not file sizes or transient reads.
    No workload declarations, image staging or cache admission policy is implied.
    """

    def __init__(self, *, max_entries=128):
        self.max_entries = operator.index(max_entries)
        if self.max_entries < 0:
            raise ValueError("max_entries must be nonnegative")
        self._lock = threading.RLock()
        self._hashes = OrderedDict()

    def identity(self, path, expected=None):
        path = Path(path).resolve(strict=True)
        with self._lock:
            key = file_version(path)
            if key in self._hashes:
                digest = self._hashes[key]
                self._hashes.move_to_end(key)
            else:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if file_version(path) != key:
                    raise ValueError(f"Input changed during capture: {path}")
                if self.max_entries:
                    self._hashes[key] = digest
                    while len(self._hashes) > self.max_entries:
                        self._hashes.popitem(last=False)
        if expected is not None and digest != expected.lower():
            raise ValueError(f"Input identity changed: {path}")
        return digest

    def physical_receipt(self, paths):
        return [{"path": str(p), "sha256": self.identity(p)} for p in paths]


def file_version(path):
    """Canonical path, device/inode, length and nanosecond modification/change times.

    This versions immutable local files without reading their contents. It is
    not a content digest or permission to mutate an active resource.
    """
    path = Path(path).resolve(strict=True)
    stat = path.stat()
    return (
        path,
        stat.st_dev,
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
        stat.st_ctime_ns,
    )


def checked_inputs(configuration, resources=None):
    """Use caller-validated identities or validate a standalone invocation's files.

    Supplied owners expose identity(path, expected=None) and physical_receipt(paths).
    The caller validates declarations before supplying an owner. Imagery checksums
    belong to staging; LUT capture validates its own bytes separately.
    """
    if resources is None:
        resources = FileIdentities()
    for path, digest in configuration["geometry"]["resource_sha256"].items():
        resources.identity(path, digest)
    for name, digest in configuration["hashes"].items():
        if name not in ("source", "quality", "lut"):
            resources.identity(configuration["paths"][name], digest)
    return resources

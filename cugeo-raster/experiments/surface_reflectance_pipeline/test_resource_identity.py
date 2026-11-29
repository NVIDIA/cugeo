# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand CPU controls for immutable source identities and retained digests."""

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest
from resource_identity import FileIdentities, checked_inputs


def test_concurrent_identity_hits_avoid_content_reads(tmp_path):
    path = tmp_path / "input"
    raw = b"immutable resource"
    path.write_bytes(raw)
    expected = hashlib.sha256(raw).hexdigest()
    resources = FileIdentities(max_entries=1)
    with ThreadPoolExecutor(4) as workers:
        assert list(workers.map(resources.identity, [path] * 8)) == [expected] * 8
    with patch.object(
        type(path), "read_bytes", side_effect=AssertionError("source hit read")
    ):
        assert resources.identity(path, expected) == expected


def test_replacement_changes_identity_even_with_preserved_size_and_mtime(tmp_path):
    path = tmp_path / "input"
    path.write_bytes(b"old")
    resources = FileIdentities()
    expected = hashlib.sha256(b"old").hexdigest()
    assert resources.identity(path, expected) == expected
    stat = path.stat()
    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"new")
    os.utime(replacement, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    replacement.replace(path)
    with pytest.raises(ValueError):
        resources.identity(path, expected)
    assert resources.identity(path) == hashlib.sha256(b"new").hexdigest()


def test_supplied_resources_validate_every_declaration(tmp_path):
    path = tmp_path / "metadata"
    path.write_bytes(b"metadata")
    c = {"geometry": {"resource_sha256": {str(path): "0" * 64}}, "hashes": {}}
    with pytest.raises(ValueError):
        checked_inputs(c, FileIdentities())


def test_eviction_and_disabled_retention_recapture(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"a")
    b.write_bytes(b"b")
    for limit in (0, 1):
        resources = FileIdentities(max_entries=limit)
        resources.identity(a)
        resources.identity(b)
        expected = hashlib.sha256(b"a").hexdigest()
        assert resources.identity(a) == expected
        a.unlink()
        with pytest.raises(FileNotFoundError):
            resources.identity(a)
        a.write_bytes(b"a")
    with pytest.raises(ValueError):
        FileIdentities(max_entries=-1)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mandatory local source-only registration and independent key/budget controls.

Run from cugeo-raster with its Python project and PYTHONPATH=.:
python -m unittest discover -s experiments/surface_reflectance_pipeline -p test_prepared_tables.py
No CUDA runtime is mocked or initialized by these host component tests.
"""

from __future__ import annotations

import gc
import hashlib
import os
import tempfile
import unittest
import weakref
from collections import OrderedDict
from pathlib import Path

import numpy as np

from cugeo.raster import CugeoRasterError
from cugeo.raster.errors import ResourceLimitError
from prepared_tables import (
    TABLE_BYTES,
    PreparedSen2CorTables,
    _counters,
    _Entry,
    _Key,
    _Sources,
)
from python_tests.test_surface_reflectance_lut import fixture_bytes


class RegistrationTests(unittest.TestCase):
    def test_table_owner_requires_explicit_nondefault_stream_before_native_work(self):
        for stream, error in (
            (None, TypeError),
            (0, ValueError),
            (1, ValueError),
            (2, ValueError),
            (-1, ValueError),
            (True, TypeError),
        ):
            with self.subTest(stream=stream), self.assertRaises(error):
                PreparedSen2CorTables(stream=stream)

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.counts = _counters()
        self.owner = self.make_owner()
        self.sources = self.owner._sources

    def make_owner(self, byte_limit=1048576, record_limit=8):
        # Only host state is initialized; finalization must not drain CUDA.
        owner = PreparedSen2CorTables.__new__(PreparedSen2CorTables)
        owner._closed = True
        owner._counts = self.counts
        owner._sources = _Sources(byte_limit, record_limit)
        owner._retained = OrderedDict()
        owner._active = {}
        owner._retained_bytes = owner._active_bytes = 0
        return owner

    def table_storage(self, owner, token, band="B04", *, retained=True, pins=0):
        # NumPy storage models ownership only, without a CUDA array interface.
        source = owner._sources.get(token)
        key = _Key(source.digest, source.raw, band, 10, "S2B", 101, 0)
        entry = _Entry(key, retained, array=np.arange(6), pins=pins)
        (owner._retained if retained else owner._active)[key] = entry
        if retained:
            owner._retained_bytes += TABLE_BYTES
        else:
            owner._active_bytes += TABLE_BYTES
        return entry, weakref.ref(entry.array)

    def write(self, name, raw):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        return path, hashlib.sha256(raw).hexdigest()

    def test_snapshot_survives_path_replacement_with_same_length_and_mtime(self):
        old = fixture_bytes()
        path, digest = self.write("a/external.atm", old)
        stamp = path.stat()
        token = self.owner._register_source(path, digest)
        changed = bytearray(old)
        changed[-1] ^= 1
        path.write_bytes(changed)
        os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        self.assertEqual(self.sources.get(token).raw, old)
        with self.assertRaises(ValueError):
            self.owner._register_source(path, digest)
        new = self.owner._register_source(path, hashlib.sha256(changed).hexdigest())
        self.assertEqual(self.sources.get(new).raw, changed)
        self.assertNotEqual(self.sources.get(new).raw, self.sources.get(token).raw)
        self.assertEqual(self.counts["source_hashes"], 3)
        self.assertEqual(self.counts["source_verifications"], 2)

    def test_same_basename_distinct_content_and_alias_identity(self):
        a = fixture_bytes()
        b = bytearray(a)
        b[-1] ^= 1
        p, h = self.write("a/external.atm", a)
        q, j = self.write("b/external.atm", b)
        alias, k = self.write("alias.atm", a)
        first = self.sources.get(self.owner._register_source(p, h))
        second = self.sources.get(self.owner._register_source(q, j))
        duplicate = self.sources.get(self.owner._register_source(alias, k))
        self.assertNotEqual(first.raw, second.raw)
        self.assertIs(first.raw, duplicate.raw)
        self.assertEqual(self.sources.nbytes, len(a) + len(b))
        self.assertEqual(duplicate.name, "alias.atm")

    def test_digest_collision_requires_exact_bytes_and_semantic_identity(self):
        raw = fixture_bytes()
        other = raw[:-1] + bytes([raw[-1] ^ 1])
        base = _Key("forced-digest-collision", raw, "B04", 20, "S2B", 101, 0)
        variants = [
            _Key(base.digest, other, "B04", 20, "S2B", 101, 0),
            _Key(base.digest, raw, "B02", 20, "S2B", 101, 0),
            _Key(base.digest, raw, "B04", 60, "S2B", 101, 0),
            _Key(base.digest, raw, "B04", 20, "S2A", 101, 0),
            _Key(base.digest, raw, "B04", 20, "S2B", 102, 0),
            _Key(base.digest, raw, "B04", 20, "S2B", 101, 1),
        ]
        records = {base: "original"}
        for key in variants:
            with self.subTest(key=key):
                self.assertNotEqual(key, base)
                self.assertNotIn(key, records)
        self.assertEqual(hash(base), hash(variants[0]))
        same = _Key(base.digest, bytes(raw), "B04", 20, "S2B", 101, 0)
        self.assertEqual(records[same], "original")

    def test_budget_eviction_expired_tokens_and_real_source_release(self):
        raw = fixture_bytes()
        owner = self.make_owner(len(raw), 1)
        registry = owner._sources
        path, digest = self.write("old.atm", raw)
        token = owner._register_source(path, digest)
        reference = weakref.ref(registry.get(token))
        path, digest = self.write("new.atm", raw[:-1] + bytes([raw[-1] ^ 1]))
        replacement = owner._register_source(path, digest)
        gc.collect()
        self.assertIsNone(reference())
        with self.assertRaises(CugeoRasterError) as error:
            registry.get(token)
        self.assertEqual(error.exception.code, 1)
        self.assertEqual(registry.nbytes, len(raw))
        reference = weakref.ref(registry.get(replacement))
        registry.records.clear()
        gc.collect()
        self.assertIsNone(reference())
        self.assertEqual(registry.nbytes, 0)

    def test_pinned_capacity_failure_preserves_existing_source(self):
        raw = fixture_bytes()
        owner = self.make_owner(len(raw), 1)
        registry = owner._sources
        p, h = self.write("one.atm", raw)
        token = owner._register_source(p, h)
        source = registry.get(token)
        source.pins = 1
        q, j = self.write("two.atm", raw[:-1] + bytes([raw[-1] ^ 1]))
        with self.assertRaises(ResourceLimitError) as error:
            owner._register_source(q, j)
        self.assertEqual(error.exception.code, 8)
        self.assertIs(registry.get(token), source)
        self.assertEqual(registry.nbytes, len(raw))
        source.pins = 0
        owner._register_source(q, j)
        self.assertEqual(self.counts["source_evictions"], 1)

    def test_last_source_eviction_releases_dependent_tables_only(self):
        # README.md: source eviction retires idle tables holding its last bytes.
        raw = fixture_bytes()
        owner = self.make_owner(2 * len(raw), 3)
        first = owner._register_source(*self.write("first.atm", raw))
        second_raw = raw[:-1] + bytes([raw[-1] ^ 1])
        second = owner._register_source(*self.write("second.atm", second_raw))
        source_ref = weakref.ref(owner._sources.get(first))
        dependent = [
            self.table_storage(owner, first, band)[1] for band in ("B02", "B04")
        ]
        other = self.table_storage(owner, second)[1]
        third_raw = raw[:-1] + bytes([raw[-1] ^ 2])
        third = owner._register_source(*self.write("third.atm", third_raw))
        gc.collect()
        self.assertIsNone(source_ref())
        self.assertTrue(all(reference() is None for reference in dependent))
        np.testing.assert_array_equal(other(), np.arange(6))
        self.assertEqual(owner._sources.get(second).raw, second_raw)
        self.assertEqual(owner._sources.get(third).raw, third_raw)
        self.assertEqual(owner._sources.nbytes, len(second_raw) + len(third_raw))
        self.assertEqual(owner._retained_bytes, TABLE_BYTES)
        with self.assertRaises(CugeoRasterError) as error:
            owner._sources.get(first)
        self.assertEqual(error.exception.code, 1)

    def test_alias_eviction_preserves_shared_storage_and_pinned_table(self):
        # README.md: record capacity is separate from shared payload and pins.
        raw = fixture_bytes()
        owner = self.make_owner(2 * len(raw), 2)
        first = owner._register_source(*self.write("first.atm", raw))
        source_ref = weakref.ref(owner._sources.get(first))
        entry, storage_ref = self.table_storage(owner, first, pins=1)
        alias = owner._register_source(*self.write("alias.atm", raw))
        owner._sources.get(alias).pins = 1
        self.assertIs(owner._sources.get(alias).raw, entry.key.raw)
        other_raw = raw[:-1] + bytes([raw[-1] ^ 1])
        other = owner._register_source(*self.write("other.atm", other_raw))
        gc.collect()
        self.assertIsNone(source_ref())
        self.assertIs(owner._sources.get(alias).raw, entry.key.raw)
        np.testing.assert_array_equal(storage_ref(), np.arange(6))
        self.assertEqual(owner._sources.get(other).raw, other_raw)
        self.assertEqual(owner._sources.nbytes, len(raw) + len(other_raw))
        self.assertEqual(owner._retained_bytes, TABLE_BYTES)
        with self.assertRaises(CugeoRasterError) as error:
            owner._sources.get(first)
        self.assertEqual(error.exception.code, 1)

    def test_last_source_dependency_protection_and_eviction_after_release(self):
        # README.md: pinned/live tables prevent source eviction; exhaustion is 8.
        raw = fixture_bytes()
        replacement_raw = raw[:-1] + bytes([raw[-1] ^ 1])
        replacement_path = self.write("replacement.atm", replacement_raw)
        for retained in (True, False):
            with self.subTest(retained=retained):
                owner = self.make_owner(len(raw), 1)
                token = owner._register_source(*self.write("original.atm", raw))
                source_ref = weakref.ref(owner._sources.get(token))
                idle, idle_ref = self.table_storage(owner, token, "B02")
                live, live_ref = self.table_storage(
                    owner, token, retained=retained, pins=1
                )
                with self.assertRaises(ResourceLimitError) as error:
                    owner._register_source(*replacement_path)
                self.assertEqual(error.exception.code, 8)
                self.assertIs(owner._sources.get(token), source_ref())
                for reference in (idle_ref, live_ref):
                    np.testing.assert_array_equal(reference(), np.arange(6))
                # Release the independent host model's pin/live ownership.
                live.pins = 0
                if not retained:
                    owner._active.clear()
                    owner._active_bytes = 0
                    live.array = None
                replacement = owner._register_source(*replacement_path)
                gc.collect()
                self.assertIsNone(source_ref())
                self.assertIsNone(idle_ref())
                if retained:
                    self.assertIsNone(live_ref())
                self.assertEqual(owner._retained_bytes, 0)
                self.assertEqual(owner._sources.get(replacement).raw, replacement_raw)
                self.assertEqual(owner._sources.nbytes, len(replacement_raw))

    def test_invalid_files_manifest_and_cross_owner_tokens(self):
        for raw in (b"", fixture_bytes()[:-1], fixture_bytes() + b"\0", b"x" * 319489):
            path, digest = self.write("invalid.atm", raw)
            with self.assertRaises(CugeoRasterError) as error:
                self.owner._register_source(path, digest)
            self.assertEqual(error.exception.code, 1)
        path, digest = self.write("valid.atm", fixture_bytes())
        for expected in ("", "not-a-digest", "0" * 64):
            with self.assertRaises(ValueError):
                self.owner._register_source(path, expected)
        token = self.owner._register_source(path, digest)
        with self.assertRaises(CugeoRasterError) as error:
            self.make_owner()._sources.get(token)
        self.assertEqual(error.exception.code, 1)
        self.assertEqual(len(self.sources.records), 1)

    def test_record_capacity_independent_of_shared_payload(self):
        raw = fixture_bytes()
        owner = self.make_owner(len(raw), 2)
        registry = owner._sources
        p, h = self.write("one.atm", raw)
        tokens = [owner._register_source(p, h) for _ in range(12)]
        self.assertEqual(len(registry.records), 2)
        self.assertEqual(registry.nbytes, len(raw))
        for token in tokens[:-2]:
            with self.assertRaises(CugeoRasterError):
                registry.get(token)
        self.assertEqual(TABLE_BYTES, 8 * 8 * 8 * 2 * 7 * 6 * 4)


if __name__ == "__main__":
    unittest.main()

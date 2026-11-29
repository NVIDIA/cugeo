# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge GPU checks of ordinary iterator admission against GDAL 3.8.4 pixels."""

from cugeo.raster.windows import Window as _WindowValue

from contextlib import ExitStack
import dataclasses
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import types
from pathlib import Path
import unittest
import weakref
from unittest import mock

import numpy as np

from cugeo.raster import _core, errors
from cugeo.raster.io import open as raster_open
from cugeo.raster.cuda import Jpeg2000Pool, MemoryAdmission, MemoryResource
from cugeo.raster.io.jpeg2000 import _current_cuda_context


def geometric_windows(info, chip):
    """Enumerate tile-local coverage from dimensions, retaining first occurrences."""
    windows = {}
    for top in range(0, info.height, info.tile_height):
        bottom = min(top + info.tile_height, info.height)
        for left in range(0, info.width, info.tile_width):
            right = min(left + info.tile_width, info.width)
            for row in range(math.ceil((bottom - top) / chip)):
                y = min(top + row * chip, max(top, bottom - chip), info.height - chip)
                for column in range(math.ceil((right - left) / chip)):
                    x = min(left + column * chip, max(left, right - chip), info.width - chip)
                    windows[x, y, chip, chip] = None
    return list(windows)


def fixture_guard(path):
    manifest = json.loads((path.parent / "SOURCE_MANIFEST.json").read_text())
    records = [record for record in manifest["fixtures"]
               if record["artifact"]["path"] == path.name
               and record["oracle"].get("pixels", {}).get("path") == path.with_suffix(".oracle.bip").name]
    if len(records) != 1:
        raise AssertionError("fixture/oracle identity is absent or ambiguous")
    record = records[0]
    if record["oracle"]["producer"]["version"] != "GDAL 3.8.4":
        raise AssertionError("unexpected oracle producer")
    for artifact in (record["artifact"], record["oracle"]["pixels"]):
        if hashlib.sha256((path.parent / artifact["path"]).read_bytes()).hexdigest() != artifact["sha256"]:
            raise AssertionError("fixture/oracle hash mismatch")


def runtime_guard():
    from cugeo.raster.io import _chips
    expected = Path(os.environ.get("EXPECTED_READER_ROOT", Path(__file__).resolve().parents[1])).resolve()
    if not Path(_chips.__file__).resolve().is_relative_to(expected):
        raise AssertionError("wrong ordinary Python source")
    _core._lib()
    loaded = {line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
              if "/libnvjpeg2k.so" in line}
    if not loaded:
        raise AssertionError("nvJPEG2000 was not loaded")
    for path in loaded:
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != "de172ed669692c828c8b89abec5ca6520f448716a90fcfd63f41d16c374a5273":
            raise AssertionError("unexpected nvJPEG2000 runtime digest")


def default_initialization_busy_case():
    import cupy as cp
    test = unittest.TestCase()
    cp.cuda.runtime.free(0)
    runtime_guard()
    fixture = Path(__file__).resolve().parents[1] / "tests/data/jpeg2000/raw_u8_c4_tiled.j2k"
    fixture_guard(fixture)
    pixels = np.fromfile(fixture.with_suffix(".oracle.bip"), dtype=np.uint8).reshape(98, 130, 4)
    context = _current_cuda_context()
    native = 64 << 20
    with ExitStack() as owners:
        device = owners.enter_context(MemoryResource.cuda_async_pool(
            cuda_context=context, device_ordinal=0, capacity_bytes=native, record_capacity=256))
        pinned = owners.enter_context(MemoryResource.cuda_async_pool(
            cuda_context=context, device_ordinal=0, capacity_bytes=8 << 20,
            record_capacity=128, residency="pinned-host"))
        admission = owners.enter_context(MemoryAdmission(native + 4096, 16))
        holder = owners.enter_context(admission.try_admit(8192))
        Jpeg2000Pool.configure_default(context=context, device_resource=device,
                                      pinned_resource=pinned, admission=admission)
        try:
            with raster_open(fixture) as dataset:
                stream = cp.cuda.Stream(non_blocking=True)
                with stream:
                    output = cp.full((1, 4, 8, 8), 0xa5, dtype=cp.uint8)
                    stream.synchronize()
                    with mock.patch.object(dataset._source, "submit_many_device_into",
                                           side_effect=AssertionError("submitted while default admission is blocked")):
                        test.assertIsNone(dataset.submit_many((_WindowValue(0, 0, 8, 8),), out=output, stream=stream))
                        with mock.patch.object(cp, "empty", side_effect=AssertionError("allocated before default admission")):
                            test.assertIsNone(dataset.submit_many((_WindowValue(0, 0, 8, 8),), stream=stream))
                np.testing.assert_array_equal(output.get(), np.full(output.shape, 0xa5, np.uint8))
                test.assertEqual(admission.info().current_bytes, 8192)
                holder.close()
                with stream:
                    pending = dataset.submit_many((_WindowValue(0, 0, 8, 8),), out=output, stream=stream)
                test.assertIsNotNone(pending)
                try:
                    actual, receipt = pending.complete()
                    np.testing.assert_array_equal(actual.get(), pixels[None, :8, :8].transpose(0, 3, 1, 2))
                    test.assertEqual(receipt.native_capacity_bytes, native)
                finally:
                    pending.close()
                with stream:
                    allocated = dataset.submit_many((_WindowValue(0, 0, 8, 8),), stream=stream)
                test.assertIsNotNone(allocated)
                try:
                    actual, receipt = allocated.complete()
                    np.testing.assert_array_equal(actual.get(), pixels[None, :8, :8].transpose(0, 3, 1, 2))
                    test.assertEqual(receipt.native_capacity_bytes, native)
                    test.assertEqual(admission.info().current_bytes, native)
                finally:
                    allocated.close()
        finally:
            Jpeg2000Pool.shutdown_default()


@unittest.skipUnless(os.environ.get("CUGEO_RASTER_RUN_JPEG2000_BATCH_GPU") == "1",
                     "requires exclusive GPU admission and the nvjpeg2k build")
class IteratorBudgetTests(unittest.TestCase):
    def setUp(self):
        import cupy as cp
        self.cp = cp
        cp.cuda.runtime.free(0)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.context = _current_cuda_context()
        self.native = 64 << 20
        self.fixture = Path(__file__).resolve().parents[1] / "tests/data/jpeg2000/raw_u8_c4_tiled.j2k"
        self.pixels = np.fromfile(self.fixture.with_suffix(".oracle.bip"), dtype=np.uint8).reshape(98, 130, 4)
        fixture_guard(self.fixture)
        runtime_guard()
        self.dataset = self.stack.enter_context(raster_open(self.fixture))

    def pool(self, output_bytes=32768, *, configured=True, lanes="auto", records=16):
        device = self.stack.enter_context(MemoryResource.cuda_async_pool(
            cuda_context=self.context, device_ordinal=0, capacity_bytes=self.native, record_capacity=256))
        pinned = self.stack.enter_context(MemoryResource.cuda_async_pool(
            cuda_context=self.context, device_ordinal=0, capacity_bytes=8 << 20,
            record_capacity=128, residency="pinned-host"))
        admission = self.stack.enter_context(MemoryAdmission(self.native + output_bytes, records)) if configured else None
        pool = self.stack.enter_context(Jpeg2000Pool.create(
            context=self.context, device_resource=device, pinned_resource=pinned, admission=admission, decoder_lanes=lanes))
        return pool, admission

    def iterator(self, pool, **options):
        iterator = self.dataset.iter_chips(8, batch_size=5, jpeg2000_pool=pool, **options)
        self.addCleanup(iterator.close)
        return iterator

    def check_pixels(self, batch, layout="bsq", *, indexes=(1, 2, 3, 4)):
        self.assertGreater(len(batch.windows), 0)
        self.assertLessEqual(len(batch.windows), 5)
        expected = np.stack([self.pixels[y:y+h, x:x+w] for x, y, w, h in map(_WindowValue.flatten, batch.windows)])
        expected = expected[:, :, :, np.asarray(indexes) - 1].transpose(0, 3, 1, 2)
        np.testing.assert_array_equal(batch.data.get(), expected)

    def check_delivery(self, pool, **options):
        actual = []
        sizes = []
        iterator = self.iterator(pool, **options)
        for batch in iterator:
            self.check_pixels(batch, options.get("layout", "bsq"))
            actual.extend(window.flatten() for window in batch.windows)
            sizes.append(len(batch.windows))
        self.assertEqual(actual, geometric_windows(self.dataset._source.info, 8))
        return sizes

    def test_every_view_shares_its_whole_backing_through_final_delivery(self):
        pool, admission = self.pool(1 << 20)
        backings = {}
        actual = []
        saved = []
        for batch in self.iterator(pool, out_dtype="float64"):
            self.check_pixels(batch)
            memory = batch.data.data.mem
            key = id(memory)
            backing, windows = backings.setdefault(key, (memory, []))
            self.assertIs(memory, backing)
            windows.extend(batch.windows)
            actual.extend(window.flatten() for window in batch.windows)
            self.assertEqual(admission.info().current_bytes, self.native)
            self.assertGreaterEqual(batch.receipt.iterator_output_retained_bytes, memory.size)
            saved.append(batch)
        self.assertEqual(actual, geometric_windows(self.dataset._source.info, 8))
        for memory, windows in backings.values():
            self.assertEqual(len(windows) * 4 * 8 * 8 * 8, memory.size)
        self.assertEqual(admission.info().current_bytes, self.native)
        self.dataset.close()
        pool.close()
        for batch in saved:
            self.check_pixels(batch)

    def test_scalar_index_bip_keeps_stacked_axis_with_real_c1_fixture(self):
        path = self.fixture.parent / "geojp2_u8_c1.jp2"
        fixture_guard(path)
        expected = np.fromfile(path.with_suffix(".oracle.bip"), dtype=np.uint8).reshape(24, 32, 1)
        pool, admission = self.pool()
        with raster_open(path) as dataset:
            actual = []
            iterator = dataset.iter_chips(4, batch_size=5, indexes=1,  jpeg2000_pool=pool)
            try:
                for batch in iterator:
                    self.assertEqual(batch.data.shape, (len(batch.windows), 1, 4, 4))
                    pixels = np.stack([expected[y:y+h, x:x+w] for x, y, w, h in map(_WindowValue.flatten, batch.windows)])
                    np.testing.assert_array_equal(batch.data.get(), pixels.transpose(0, 3, 1, 2))
                    actual.extend(window.flatten() for window in batch.windows)
            finally:
                iterator.close()
            self.assertEqual(actual, geometric_windows(dataset._source.info, 4))
        self.assertEqual(admission.info().current_bytes, self.native)

    def test_full_delivery_sizes_do_not_depend_on_lane_policy(self):
        total = len(geometric_windows(self.dataset._source.info, 8))
        expected = [5] * (total // 5) + ([total % 5] if total % 5 else [])
        for lanes in (1, 2, "auto"):
            with self.subTest(lanes=lanes):
                pool, admission = self.pool(1 << 20, lanes=lanes)
                self.assertEqual(self.check_delivery(pool), expected)
                self.assertEqual(pool.info().device_resource.hard_capacity_bytes, self.native)
                self.assertEqual(admission.info().current_bytes, self.native)

    def test_product_geometry_provider_preserves_coverage_bounded_start_and_tile_tails(self):
        pool, admission = self.pool(512 << 20)
        stream = self.cp.cuda.Stream(non_blocking=True)
        with stream:
            output = self.cp.empty((1, 4, 8, 8), dtype=self.cp.uint8)
            _, template = self.dataset.read_many((_WindowValue(0, 0, 8, 8),), out=output, stream=stream,
                                                jpeg2000_pool=pool, return_receipt=True)
        np.testing.assert_array_equal(output.get(), self.pixels[None, :8, :8].transpose(0, 3, 1, 2))
        model = np.arange(10980 * 10980, dtype=np.uint8).reshape(10980, 10980)
        for tile in (256, 512, 1024, 10980):
            with self.subTest(tile=tile):
                info = dataclasses.replace(self.dataset._source.info, width=10980, height=10980,
                                           components=1, tile_width=tile, tile_height=tile,
                                           tiles_x=math.ceil(10980 / tile), tiles_y=math.ceil(10980 / tile))
                image = dataclasses.replace(self.dataset.metadata.images[0], width=10980, height=10980, bands=1)
                metadata = dataclasses.replace(self.dataset._metadata, images=(image,))
                expected_windows = geometric_windows(info, 256)
                submissions = []
                class ProviderPending:
                    def __init__(owner, output, receipt, stream, host):
                        owner.output, owner.receipt, owner.stream = output, receipt, stream
                        owner.host = host
                        owner.closed = False
                    def complete(owner):
                        owner.stream.synchronize()
                        result = owner.output, owner.receipt
                        owner.close()
                        return result
                    def close(owner):
                        owner.stream.synchronize()
                        owner.closed = True
                        owner.output = None
                        owner.host = None
                def provide(windows, *, out, stream, **options):
                    submissions.append(tuple(window.flatten() for window in windows))
                    host = np.empty(out.shape, dtype=np.uint8)
                    for index, window in enumerate(windows):
                        x, y, w, h = window.flatten()
                        rows = np.arange(y, y+h, dtype=np.uint32)[:, None]
                        columns = np.arange(x, x+w, dtype=np.uint32)
                        host[index, 0] = (rows * 10980 + columns) & 255
                    out.set(host, stream=stream)
                    receipt = dataclasses.replace(template, request_count=len(windows), output_bytes=host.nbytes)
                    return ProviderPending(out, receipt, stream, host)
                actual, sizes = [], []
                single_backing = None
                with mock.patch.object(self.dataset._source, "info", info), \
                        mock.patch.object(self.dataset, "_metadata", metadata), \
                        mock.patch.object(self.dataset, "submit_many", new=provide):
                    iterator = self.dataset.iter_chips(256, batch_size=128, jpeg2000_pool=pool)
                    try:
                        for batch in iterator:
                            if not actual and tile < 10980:
                                self.assertLess(sum(map(len, submissions)), len(expected_windows))
                            pixels = batch.data.get()
                            for data, (x, y, w, h) in zip(pixels, map(_WindowValue.flatten, batch.windows), strict=True):
                                np.testing.assert_array_equal(data[0], model[y:y+h, x:x+w])
                            if tile == 10980:
                                if single_backing is None:
                                    single_backing = batch.data.data.mem
                                self.assertIs(batch.data.data.mem, single_backing)
                                self.assertEqual(admission.info().current_bytes, self.native)
                                self.assertEqual(batch.receipt.iterator_output_retained_bytes, single_backing.size)
                            sizes.append(len(batch.windows))
                            actual.extend(window.flatten() for window in batch.windows)
                    finally:
                        iterator.close()
                self.assertEqual(actual, expected_windows)
                count = len(expected_windows)
                self.assertEqual(sizes, [128] * (count // 128) + ([count % 128] if count % 128 else []))
                self.assertEqual(admission.info().current_bytes, self.native)
                self.assertEqual(pool.info().device_resource.hard_capacity_bytes, self.native)

    def test_interleaved_idle_cache_retirement_preserves_live_bank_and_fixed_native(self):
        pool, admission = self.pool(1 << 20)
        stream = self.cp.cuda.Stream(non_blocking=True)
        path = self.fixture.parent / "geojp2_u16_c3.jp2"
        fixture_guard(path)
        expected = np.fromfile(path.with_suffix(".oracle.bip"), dtype="<u2").reshape(28, 40, 3)
        with raster_open(path) as other, stream:
            output = self.cp.empty((1, 3, 8, 8), dtype=self.cp.uint16)
            other.read_many((_WindowValue(0, 0, 8, 8),), out=output, stream=stream, jpeg2000_pool=pool)
        np.testing.assert_array_equal(output.get(), expected[None, :8, :8].transpose(0, 3, 1, 2))
        before = pool.info().device_resource.successful_frees
        iterator = self.iterator(pool)
        actual = []
        try:
            first = next(iterator)
            self.check_pixels(first)
            actual.extend(window.flatten() for window in first.windows)
            self.assertGreater(pool.info().device_resource.successful_frees, before,
                               "changing the idle source geometry did not exercise retirement")
            self.assertGreater(pool.info().pending_banks, 0, "no live other bank to preserve")
            retained = admission.info().current_bytes
            with mock.patch.object(Jpeg2000Pool, "trim", side_effect=AssertionError("trimmed shared live pool")):
                with stream:
                    direct = self.cp.empty((1, 4, 8, 8), dtype=self.cp.uint8)
                    self.dataset.read_many((_WindowValue(64, 48, 8, 8),), out=direct, stream=stream, jpeg2000_pool=pool)
                np.testing.assert_array_equal(direct.get(), self.pixels[None, 48:56, 64:72].transpose(0, 3, 1, 2))
                self.assertGreater(pool.info().pending_banks, 0)
                self.assertEqual(admission.info().current_bytes, retained)
                for batch in iterator:
                    self.check_pixels(batch)
                    actual.extend(window.flatten() for window in batch.windows)
        finally:
            iterator.close()
        self.assertEqual(actual, geometric_windows(self.dataset._source.info, 8))
        self.assertEqual(pool.info().device_resource.hard_capacity_bytes, self.native)
        self.assertEqual(admission.info().current_bytes, self.native)
        self.check_pixels(first)

    def test_busy_retry_preserves_windows_and_never_enters_capacity_fitting(self):
        pool, admission = self.pool(1 << 20)
        first = self.iterator(pool)
        held = next(first)
        submit = self.dataset.submit_many
        busy, accepted = set(), set()
        def observe(windows, **options):
            key = tuple(window.flatten() for window in windows)
            pending = submit(windows, **options)
            (busy if pending is None else accepted).add(key)
            self.assertEqual(pool.info().device_resource.hard_capacity_bytes, self.native)
            return pending
        try:
            with mock.patch.object(self.dataset, "submit_many", new=observe):
                sizes = self.check_delivery(pool)
            self.assertTrue(busy)
            self.assertTrue(busy.issubset(accepted), "Busy changed the retry windows")
            total = len(geometric_windows(self.dataset._source.info, 8))
            self.assertEqual(sizes, [5] * (total // 5) + ([total % 5] if total % 5 else []))
        finally:
            first.close()
        self.check_pixels(held)
        self.assertEqual(admission.info().current_bytes, self.native)

    def test_early_close_reports_cleanup_error_and_keeps_undrained_charge(self):
        from cugeo.raster.io import _chips
        pool, admission = self.pool(1 << 20)
        iterator = self.iterator(pool)
        first = next(iterator)
        self.check_pixels(first)
        cleanup = _chips._Jpeg2000ChipPending.close
        wrappers = []
        originals = []
        failure = errors.RasterIOError("injected early close failure", code=4)
        def observe(owner):
            wrappers.append(owner)
            if owner.pending is not None and not owner.pending.closed:
                pending = owner.pending
                originals.append((pending, pending.close))
                def fail():
                    raise failure
                pending.close = fail
            return cleanup(owner)
        try:
            with mock.patch.object(_chips._Jpeg2000ChipPending, "close", new=observe):
                with self.assertRaises(_core.CugeoRasterError) as caught:
                    iterator.close()
            self.assertIs(caught.exception, failure)
            self.assertTrue(originals, "no pending work remained at early close")
            self.assertEqual(admission.info().current_bytes, self.native)
            undrained = [owner for owner in wrappers if owner.pending is not None and not owner.pending.closed]
            self.assertEqual(len(undrained), len(originals))
            self.assertTrue(all(owner.lease is not None for owner in undrained))
        finally:
            for pending, close in originals:
                pending.close = close
            for owner in wrappers:
                owner.close()
        self.assertEqual(admission.info().current_bytes, self.native)
        self.assertEqual(pool.info().pending_banks, 0)
        self.check_pixels(first)

    def test_default_initialization_busy_is_async_none_before_any_output_work(self):
        environment = dict(os.environ)
        library = str(Path(__file__).resolve().parents[1])
        source = environment.get("EXPECTED_READER_ROOT", library)
        command = [sys.executable, "-c",
                   f"import sys; sys.path[0] = {source!r}; sys.path.append({library!r}); "
                   "from python_tests.test_jpeg2000_iterator_budget import default_initialization_busy_case; default_initialization_busy_case()"]
        result = subprocess.run(command, cwd=Path(__file__).resolve().parents[1], env=environment,
                                capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_transient_output_admission_retries_free_bytes_and_record(self):
        from cugeo.raster.io import _chips
        pool, admission = self.pool()
        admit = MemoryAdmission.try_admit
        allocate = _chips._allocate_batch_output
        allocations = []
        missed = []
        def transient(gate, requested, alignment_bytes=1):
            if not missed:
                facts = gate.info()
                self.assertGreaterEqual(facts.capacity_bytes - facts.current_bytes, requested)
                self.assertLess(facts.live_leases, facts.record_capacity)
                self.assertFalse(allocations)
                missed.append(requested)
                return None
            return admit(gate, requested, alignment_bytes)
        def output(*args, **kwargs):
            allocations.append(args[1][0])
            return allocate(*args, **kwargs)
        with mock.patch.object(MemoryAdmission, "try_admit", new=transient), \
                mock.patch.object(_chips, "_allocate_batch_output", new=output):
            iterator = self.iterator(pool)
            batch = next(iterator)
            self.check_pixels(batch)
            iterator.close()
        self.assertTrue(missed)
        self.assertEqual(admission.info().current_bytes, self.native)
        self.assertEqual(pool.info().device_resource.hard_capacity_bytes, self.native)

    def test_output_record_shortage_is_proven_before_allocation(self):
        from cugeo.raster.io import _chips
        pool, admission = self.pool()
        output_gate = self.stack.enter_context(MemoryAdmission(1024, 2))
        with output_gate.try_admit(16), output_gate.try_admit(16):
            with mock.patch.object(_chips, "MemoryAdmission", return_value=output_gate), \
                    mock.patch.object(self.dataset, "submit_many", side_effect=AssertionError("submitted")):
                with self.assertRaises(_core.CugeoRasterError) as caught:
                    next(self.iterator(pool))
            self.assertEqual(caught.exception.code, 8)
        self.assertEqual(admission.info().current_bytes, self.native)

    def test_resource_fitting_without_and_with_pending_keeps_fixed_native_capacity(self):
        for with_pending in (False, True):
            with self.subTest(with_pending=with_pending):
                pool, admission = self.pool(1 << 20)
                submit = self.dataset.submit_many
                refused = []
                smaller = []
                threshold = None
                def bounded(*args, **kwargs):
                    nonlocal threshold
                    count = len(args[0])
                    pending = pool.info().pending_banks
                    self.assertEqual(pool.info().device_resource.hard_capacity_bytes, self.native)
                    if threshold is None and (not with_pending or pending):
                        threshold = count
                    if threshold is not None and count >= threshold:
                        refused.append((count, pending))
                        failure = _core.CugeoRasterError("injected bounded provider capacity")
                        failure.code = 8
                        raise failure
                    owner = submit(*args, **kwargs)
                    if owner is not None and threshold is not None:
                        smaller.append(count)
                    return owner
                with mock.patch.object(self.dataset, "submit_many", new=bounded):
                    sizes = self.check_delivery(pool)
                self.assertTrue(refused)
                self.assertTrue(smaller)
                self.assertTrue(all(count < threshold for count in smaller))
                self.assertTrue(any(bool(pending) == with_pending for _, pending in refused))
                total = len(geometric_windows(self.dataset._source.info, 8))
                self.assertEqual(sizes, [5] * (total // 5) + ([total % 5] if total % 5 else []))
                self.assertEqual(admission.info().current_bytes, self.native)

    def test_nonmultiple_budget_keeps_full_deliveries_and_tail(self):
        for chips in (7, 13, 17):
            with self.subTest(output_chips=chips):
                pool, admission = self.pool(chips * 8 * 8 * 4)
                sizes = self.check_delivery(pool, memory_budget_bytes=chips * 8 * 8 * 4)
                total = len(geometric_windows(self.dataset._source.info, 8))
                self.assertEqual(sizes, [5] * (total // 5) + ([total % 5] if total % 5 else []))
                self.assertEqual(admission.info().current_bytes, self.native)
                self.assertEqual(pool.info().device_resource.hard_capacity_bytes, self.native)

    def test_failed_pending_close_keeps_lease_until_successful_retry(self):
        from cugeo.raster.io._chips import _Jpeg2000ChipPending
        pool, admission = self.pool()
        stream = self.cp.cuda.Stream(non_blocking=True)
        gate = self.stack.enter_context(MemoryAdmission(256, 2))
        with stream:
            output = self.cp.empty((1, 4, 8, 8), dtype=self.cp.uint8)
            pending = self.dataset.submit_many((_WindowValue(0, 0, 8, 8),), out=output, stream=stream,
                                               jpeg2000_pool=pool)
        lease = gate.try_admit(output.nbytes)
        self.assertIsNotNone(lease)
        owner = _Jpeg2000ChipPending(pending, lease)
        failure = _core.CugeoRasterError("injected pending close failure")
        failure.code = 4
        try:
            with mock.patch.object(pending, "close", side_effect=failure):
                with self.assertRaises(_core.CugeoRasterError) as caught:
                    owner.close()
            self.assertIs(caught.exception, failure)
            self.assertFalse(pending.closed)
            self.assertEqual(gate.info().current_bytes, output.nbytes)
            self.assertEqual(admission.info().current_bytes, self.native)
        finally:
            owner.close()
        self.assertTrue(pending.closed)
        self.assertEqual(gate.info().current_bytes, 0)
        self.assertEqual(admission.info().current_bytes, self.native)
        np.testing.assert_array_equal(output.get(), self.pixels[None, :8, :8].transpose(0, 3, 1, 2))

    def test_primary_completion_error_attempts_all_pending_and_retains_failed_drains(self):
        from cugeo.raster.io import _chips
        pool, admission = self.pool(1 << 20)
        submit = self.dataset.submit_many
        cleanup = _chips._Jpeg2000ChipPending.close
        primary = _core.CugeoRasterError("injected completion failure")
        primary.code = 6
        close_error = _core.CugeoRasterError("injected drain failure")
        close_error.code = 4
        native, wrappers, outputs = [], [], []
        def provide(*args, **kwargs):
            pending = submit(*args, **kwargs)
            if pending is not None:
                native.append((pending, pending.close, pending.complete))
                outputs.append(weakref.ref(kwargs["out"]))
                def complete():
                    raise primary
                def close():
                    raise close_error
                pending.complete, pending.close = complete, close
            return pending
        def observe(owner):
            wrappers.append(owner)
            return cleanup(owner)
        held = None
        try:
            with mock.patch.object(self.dataset, "submit_many", new=provide), \
                    mock.patch.object(_chips._Jpeg2000ChipPending, "close", new=observe):
                try:
                    next(self.iterator(pool))
                except _core.CugeoRasterError as error:
                    held = error
            self.assertIs(held, primary)
            self.assertTrue(held.__notes__)
            self.assertGreater(len(native), 1, "prefetch cleanup was not exercised")
            self.assertEqual({owner.pending for owner in wrappers}, {item[0] for item in native})
            self.assertTrue(all(not pending.closed for pending, _, _ in native))
            self.assertEqual(admission.info().current_bytes, self.native)
            self.assertTrue(all(owner.lease is not None for owner in wrappers))
        finally:
            for pending, close, complete in native:
                pending.close, pending.complete = close, complete
            for owner in wrappers:
                owner.close()
        self.assertEqual(admission.info().current_bytes, self.native)
        self.assertEqual(pool.info().pending_banks, 0)
        gc.collect()
        self.assertTrue(all(output() is None for output in outputs))
        self.assertIs(held, primary)

    def test_terminal_provider_error_releases_backings_while_exception_is_held(self):
        pool, admission = self.pool(1 << 20)
        submit = self.dataset.submit_many
        outputs = []
        failure = errors.RasterIOError("injected terminal provider error", code=4)
        def provide(*args, **kwargs):
            outputs.append(weakref.ref(kwargs["out"]))
            if len(outputs) > 1:
                raise failure
            return submit(*args, **kwargs)
        with mock.patch.object(self.dataset, "submit_many", new=provide):
            try:
                next(self.iterator(pool))
            except _core.CugeoRasterError as error:
                held = error
        self.assertIs(held, failure)
        self.assertEqual(admission.info().current_bytes, self.native)
        self.assertEqual(pool.info().pending_banks, 0)
        gc.collect()
        self.assertTrue(all(output() is None for output in outputs))

    def test_output_budget_is_independent_of_configured_native_admission(self):
        pool, admission = self.pool()
        for budget, expected in ((None, 1 << 30), (256, 256), (np.int64(1024), 1024)):
            with self.subTest(budget=budget):
                iterator = self.iterator(pool, memory_budget_bytes=budget)
                batch = next(iterator)
                self.check_pixels(batch)
                self.assertEqual(batch.receipt.iterator_budget_bytes, expected)
                self.assertEqual(batch.receipt.iterator_output_capacity_bytes, expected)
                self.assertLessEqual(batch.receipt.iterator_output_retained_bytes, expected)
                self.assertEqual(batch.receipt.native_capacity_bytes, self.native)
                self.assertEqual(admission.info().current_bytes, self.native)
                iterator.close()
                self.check_pixels(batch)

    def test_whole_backing_views_and_caller_only_exclusion(self):
        pool, admission = self.pool(65536)
        from cugeo.raster.io import _chips
        gate = self.stack.enter_context(MemoryAdmission(65536, 2))
        with mock.patch.object(_chips, "MemoryAdmission", return_value=gate):
            iterator = self.iterator(pool, memory_budget_bytes=65536)
            batch = next(iterator)
        self.check_pixels(batch)
        backing_bytes = batch.data.data.mem.size
        saved = batch.data[:1, :, :1, :1]
        expected = saved.get()
        self.assertGreater(backing_bytes, batch.data.nbytes)
        self.assertGreater(backing_bytes, saved.nbytes)
        self.assertGreaterEqual(gate.info().current_bytes, backing_bytes)
        self.assertEqual(gate.info().current_bytes, batch.receipt.iterator_output_retained_bytes)
        del batch
        gc.collect()
        self.assertGreaterEqual(gate.info().current_bytes, backing_bytes)
        iterator.close()
        self.assertEqual(admission.info().current_bytes, self.native)
        self.dataset.close()
        pool.close()
        admission.close()
        np.testing.assert_array_equal(saved.get(), expected)

    def test_local_envelope_does_not_change_native_capacity(self):
        pool, _ = self.pool(configured=False)
        for output in (256, 2048, 65536, (1 << 63) - 1 - self.native):
            with self.subTest(output=output):
                self.check_delivery(pool, memory_budget_bytes=output)
                self.assertEqual(pool.info().device_resource.hard_capacity_bytes, self.native)
                self.assertIsNone(pool.info().admission_capacity_bytes)
        iterator = self.iterator(pool)
        batch = next(iterator)
        self.assertEqual(batch.receipt.iterator_budget_bytes, 1 << 30)
        iterator.close()

    def test_tight_native_capacity_preserves_pixels_and_capacity(self):
        self.native = 16 << 20
        pool, admission = self.pool(1 << 20)
        self.check_delivery(pool)
        self.assertEqual(pool.info().device_resource.hard_capacity_bytes, self.native)
        self.assertEqual(admission.info().current_bytes, self.native)

    def test_no_output_fit_is_resource_and_invalid_numbers_are_separate(self):
        with self.assertRaisesRegex(TypeError, "jpeg2000_pool must be a Jpeg2000Pool"):
            next(self.iterator(object(), memory_budget_bytes=1))
        pool, _ = self.pool(configured=False)
        for budget in (1, 255):
            with self.subTest(budget=budget), self.assertRaises(_core.CugeoRasterError) as caught:
                next(self.iterator(pool, memory_budget_bytes=budget))
            self.assertEqual(caught.exception.code, 8)
        for budget, error in ((0, ValueError), (-1, ValueError), (1 << 64, ValueError),
                              (1.5, TypeError), ("4096", TypeError)):
            with self.subTest(budget=budget), self.assertRaises(error):
                next(self.iterator(pool, memory_budget_bytes=budget))

    def test_suspended_output_holder_does_not_charge_another_iterator(self):
        pool, admission = self.pool()
        first = self.iterator(pool, memory_budget_bytes=256)
        held = next(first)
        self.check_pixels(held)
        second = self.iterator(pool, memory_budget_bytes=256)
        other = next(second)
        self.check_pixels(other)
        for batch in (held, other):
            self.assertEqual(batch.receipt.iterator_output_retained_bytes, 256)
            self.assertEqual(batch.receipt.iterator_output_capacity_bytes, 256)
        self.assertEqual(admission.info().current_bytes, self.native)
        first.close()
        second.close()
        self.check_pixels(held)
        self.check_pixels(other)

    def test_order_hard_delivery_limit_and_bip_pixels(self):
        pool, _ = self.pool(1 << 20)
        for layout in ("bsq", "bip"):
            sizes = self.check_delivery(pool)
            self.assertTrue(all(count == 5 for count in sizes[:-1]))

    def test_omitted_pool_uses_immutable_native_context_default(self):
        with Jpeg2000Pool.lookup_default() as pool:
            native = pool.info().device_resource.hard_capacity_bytes
            self.assertEqual(native, np.iinfo(np.uintp).max)
            self.assertEqual(pool.info().pinned_resource.hard_capacity_bytes, 64 << 20)
            iterator = self.dataset.iter_chips(8, batch_size=5, memory_budget_bytes=65536)
            self.addCleanup(iterator.close)
            batch = next(iterator)
            self.check_pixels(batch)
            self.assertEqual(batch.receipt.native_capacity_bytes, native)
            self.assertGreater(pool.info().device_resource.current_bytes, 0)
            iterator.close()
            with Jpeg2000Pool.lookup_default() as same:
                self.assertEqual(same.info().device_resource.hard_capacity_bytes, native)
                self.assertEqual(same.info().device_resource.peak_bytes,
                                 pool.info().device_resource.peak_bytes)
            self.check_pixels(batch)

    def test_caller_stream_and_raw_stream_keep_pixels_and_admission(self):
        pool, admission = self.pool()
        stream = self.cp.cuda.Stream(non_blocking=True)
        for supplied in (stream, stream.ptr):
            with self.subTest(stream=type(supplied).__name__):
                iterator = self.iterator(pool, stream=supplied)
                batch = next(iterator)
                self.check_pixels(batch)
                iterator.close()
                self.assertEqual(admission.info().current_bytes, self.native)
                self.check_pixels(batch)

    def test_repeated_band_selection_fits_budget_for_selected_channels(self):
        pool, admission = self.pool()
        iterator = self.iterator(pool, indexes=(3, 1, 3), memory_budget_bytes=3 * 8 * 8)
        batch = next(iterator)
        self.assertEqual(len(batch.windows), 1)
        x, y, w, h = batch.windows[0].flatten()
        expected = self.pixels[y:y+h, x:x+w, :][:, :, [2, 0, 2]].transpose(2, 0, 1)
        np.testing.assert_array_equal(batch.data.get()[0], expected)
        self.assertEqual(batch.receipt.iterator_output_retained_bytes, expected.nbytes)
        self.assertEqual(admission.info().current_bytes, self.native)
        iterator.close()

    def test_interleaved_suspended_iterators_drain_own_pending_and_rollback_busy_output(self):
        pool, admission = self.pool(1 << 20)
        first = self.iterator(pool)
        held = next(first)
        self.check_pixels(held)
        submit = self.dataset.submit_many
        rolled_back = []
        def observe(*args, **kwargs):
            pending = submit(*args, **kwargs)
            if pending is None:
                rolled_back.append(weakref.ref(kwargs["out"]))
            return pending
        others = []
        with mock.patch.object(self.dataset, "submit_many", new=observe):
            for _ in range(3):
                iterator = self.iterator(pool)
                batch = next(iterator)
                self.check_pixels(batch)
                others.append((iterator, batch))
        self.assertTrue(rolled_back, "interleaving did not reach native Busy")
        self.assertTrue(all(owner() is None for owner in rolled_back),
                        "an unsubmitted Busy output is still retained")
        for iterator, batch in others:
            iterator.close()
            self.check_pixels(batch)
        first.close()
        self.assertEqual(admission.info().current_bytes, self.native)
        self.check_pixels(held)

    def test_busy_is_no_submission_and_other_thread_can_wait_for_availability(self):
        import threading
        from cugeo.raster.io.jpeg2000 import _CudaContext

        pool, admission = self.pool()
        stream = self.cp.cuda.Stream(non_blocking=True)
        windows = (_core.Window(0, 0, 8, 8),)
        with stream:
            outputs = [self.cp.empty((1, 4, 8, 8), dtype=self.cp.uint8) for _ in range(2)]
            untouched = self.cp.full((1, 4, 8, 8), 0xa5, dtype=self.cp.uint8)
        pending = []
        worker = None
        results, failures = [], []
        entered = threading.Event()
        library = _core._lib()
        native_wait = library.cugeo_raster_jpeg2000_batch_availability_wait_v1
        def observe_wait(*args):
            entered.set()
            return native_wait(*args)
        wait_observer = mock.patch.object(
            library, "cugeo_raster_jpeg2000_batch_availability_wait_v1", side_effect=observe_wait)
        wait_observer.start()
        self.addCleanup(wait_observer.stop)
        def read():
            try:
                with _CudaContext(self.context), stream:
                    results.append(self.dataset.read_many(
                        windows, out=untouched, stream=stream, jpeg2000_pool=pool))
            except BaseException as error:
                failures.append(error)
        try:
            with stream:
                for output in outputs:
                    pending.append(self.dataset.submit_many(
                        windows, out=output, stream=stream, jpeg2000_pool=pool))
                    self.assertIsNotNone(pending[-1])
                self.assertIsNone(self.dataset.submit_many(
                    windows, out=untouched, stream=stream, jpeg2000_pool=pool))
            np.testing.assert_array_equal(untouched.get(), np.full((1, 4, 8, 8), 0xa5, np.uint8))
            self.assertEqual(admission.info().current_bytes, self.native)
            self.assertEqual(pool.info().device_resource.hard_capacity_bytes, self.native)
            worker = threading.Thread(target=read)
            worker.start()
            self.assertTrue(entered.wait(30), "worker did not reach native availability wait")
        finally:
            for owner in pending:
                if owner is not None:
                    owner.close()
            if worker is not None:
                worker.join(30)
        self.assertFalse(worker.is_alive(), "availability wait did not finish after releases")
        self.assertFalse(failures, failures)
        self.assertEqual(len(results), 1)
        np.testing.assert_array_equal(results[0].get(), self.pixels[None, :8, :8].transpose(0, 3, 1, 2))

    def test_iterator_busy_without_own_pending_waits_and_rolls_back_before_retry(self):
        import threading
        from cugeo.raster.io.jpeg2000 import _CudaContext

        indexes = (4, 1, 3, 2)
        pool, admission = self.pool(1 << 20)
        stream = self.cp.cuda.Stream(non_blocking=True)
        pending, results, failures, rolled_back = [], [], [], []
        entered = threading.Event()
        library = _core._lib()
        native_wait = library.cugeo_raster_jpeg2000_batch_availability_wait_v1
        submit = self.dataset.submit_many
        def observe_wait(*args):
            entered.set()
            return native_wait(*args)
        def observe_submit(*args, **kwargs):
            owner = submit(*args, **kwargs)
            if owner is None:
                rolled_back.append(weakref.ref(kwargs["out"]))
            return owner
        def read():
            try:
                with _CudaContext(self.context):
                    iterator = self.dataset.iter_chips(8, batch_size=5, jpeg2000_pool=pool, indexes=indexes)
                    try:
                        results.append(next(iterator))
                    finally:
                        iterator.close()
            except BaseException as error:
                failures.append(error)
        worker = None
        with mock.patch.object(library, "cugeo_raster_jpeg2000_batch_availability_wait_v1", new=observe_wait), \
                mock.patch.object(self.dataset, "submit_many", new=observe_submit):
            try:
                with stream:
                    for _ in range(2):
                        output = self.cp.empty((1, 4, 8, 8), dtype=self.cp.uint8)
                        pending.append(submit((_WindowValue(0, 0, 8, 8),), out=output, stream=stream,
                                              jpeg2000_pool=pool))
                        self.assertIsNotNone(pending[-1])
                worker = threading.Thread(target=read)
                worker.start()
                self.assertTrue(entered.wait(30), "iterator did not reach native availability wait")
            finally:
                for owner in pending:
                    if owner is not None:
                        owner.close()
                if worker is not None:
                    worker.join(30)
        self.assertFalse(worker.is_alive(), "iterator wait did not finish after releases")
        self.assertFalse(failures, failures)
        self.assertEqual(len(results), 1)
        self.check_pixels(results[0], indexes=indexes)
        self.assertTrue(rolled_back)
        self.assertTrue(all(owner() is None for owner in rolled_back))
        self.assertEqual(admission.info().current_bytes, self.native)
        self.assertEqual(pool.info().pending_banks, 0)

    def test_prefetch_failure_drains_native_work_before_releasing_output(self):
        pool, admission = self.pool(1 << 20)
        calls = 0
        submit = self.dataset.submit_many
        failure = errors.RasterIOError("injected provider failure", code=4)
        def fail_second(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise failure
            return submit(*args, **kwargs)
        with mock.patch.object(self.dataset, "submit_many", side_effect=fail_second):
            with self.assertRaises(_core.CugeoRasterError) as caught:
                next(self.iterator(pool))
        self.assertIs(caught.exception, failure)
        self.assertEqual(pool.info().pending_banks, 0)
        self.assertEqual(admission.info().current_bytes, self.native)
        self.check_delivery(pool)


if __name__ == "__main__":
    unittest.main()

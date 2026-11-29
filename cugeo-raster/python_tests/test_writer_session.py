# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier real native writer ownership, lifecycle and independent reopen."""

import gc
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import cugeo.raster as raster


def geotiff_cast_cases():
    fixture = Path(__file__).resolve().parents[1] / "tests/data/geotiff_write_cast.json"
    cases = json.loads(fixture.read_text())["cases"]
    if not cases:
        raise ValueError("GeoTIFF write cast fixture is empty")
    for src_dtype, case in cases.items():
        if case["outputs"].keys() != cases.keys():
            raise ValueError(f"incomplete GeoTIFF write cast fixture for {src_dtype}")
        source = np.frombuffer(bytes.fromhex(case["input"]), dtype=np.dtype(src_dtype).newbyteorder("<"))
        for dst_dtype, output in case["outputs"].items():
            expected = np.frombuffer(bytes.fromhex(output), dtype=np.dtype(dst_dtype).newbyteorder("<"))
            yield source.astype(src_dtype, copy=False), expected.astype(dst_dtype, copy=False)


class TestWriterSession(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.path = self.root / "output.tif"
        self.creation = dict(driver="GTiff", width=7, height=5, count=1, dtype="uint16")

    def reopen(self, expected, *, exact=False, expected_mask=None):
        reference = os.environ.get("CUGEO_GDAL_REFERENCE_PYTHON")
        if not reference:
            self.fail("CUGEO_GDAL_REFERENCE_PYTHON must name the pinned GDAL 3.8.4 interpreter")
        observed = subprocess.run(
            ["uv", "run", "--offline", "--no-project", "--python", reference,
             "python", "-c", """
import io, sys
import numpy as np
from osgeo import gdal
assert gdal.VersionInfo('RELEASE_NAME') == '3.8.4'
gdal.UseExceptions()
dataset=gdal.Open(sys.argv[1])
assert dataset is not None
output = io.BytesIO()
np.save(output, dataset.ReadAsArray(), allow_pickle=False)
if len(sys.argv) > 2:
    np.save(output, dataset.GetRasterBand(1).GetMaskBand().ReadAsArray(), allow_pickle=False)
sys.stdout.buffer.write(output.getbuffer())
""", str(self.path), *([] if expected_mask is None else ["mask"])], capture_output=True, check=True,
        )
        output = io.BytesIO(observed.stdout)
        actual = np.load(output, allow_pickle=False)
        np.testing.assert_array_equal(actual, expected)
        if expected_mask is not None:
            np.testing.assert_array_equal(np.load(output, allow_pickle=False), expected_mask)
        if exact:
            self.assertEqual(actual.dtype, expected.dtype)
            self.assertEqual(actual.tobytes(), expected.tobytes())

    def private_descriptors(self):
        targets = set()
        for descriptor in Path("/proc/self/fd").iterdir():
            try:
                target = os.readlink(descriptor)
            except FileNotFoundError:
                continue
            if target.startswith(str(self.root) + "/.cugeo-raster-"):
                targets.add(target)
        return targets

    def test_device_capability_refusal_precedes_descriptor_access(self):
        class DeviceSource:
            @property
            def __cuda_array_interface__(self):
                raise AssertionError("CUDA descriptor must remain unobserved")

        self.path.write_bytes(b"old destination")
        creation = dict(self.creation, driver="COG", block_shape=(16, 16),
                        overview_factors=(2,), overview_resampling=raster.enums.Resampling.nearest)
        writer = raster.open(self.path, "w", **creation)
        self.addCleanup(writer.abort)
        with self.assertRaises(raster.UnsupportedError) as failure:
            writer.write(DeviceSource(), indexes=1)
        self.assertEqual(failure.exception.code, 2)
        self.assertFalse(writer.closed)
        self.assertIsNone(writer.receipt)
        self.assertEqual(self.path.read_bytes(), b"old destination")
        writer.abort()
        with self.assertRaises(raster.UnsupportedError) as failure:
            with raster.open(self.path, "w", **creation) as writer:
                writer.write(DeviceSource(), indexes=1)
        self.assertEqual(failure.exception.code, 2)
        self.assertEqual(self.path.read_bytes(), b"old destination")

    def test_relative_destination_stays_bound_to_creation_directory(self):
        (self.root / "other").mkdir()
        (self.root / "sub" / "deeper").mkdir(parents=True)
        (self.root / "alias").symlink_to("sub/deeper", target_is_directory=True)
        for name, parent in (("output.tif", self.root), ("./output.tif", self.root),
                             ("sub/../output.tif", self.root),
                             ("alias/../output.tif", self.root / "sub")):
            with self.subTest(path=name):
                self.path = parent / "output.tif"
                self.path.unlink(missing_ok=True)
                subprocess.run([sys.executable, "-c", """
import os, sys
import numpy as np
import cugeo.raster as raster
with raster.open(sys.argv[1], "w", driver="GTiff", width=7, height=5,
                 count=1, dtype="uint16") as writer:
    writer.write(np.arange(35, dtype=np.uint16).reshape(5, 7), indexes=1)
    os.chdir("other")
os.chdir("..")
try:
    raster.open(sys.argv[1] + "/.", "w", driver="GTiff", width=7, height=5,
                count=1, dtype="uint16")
except raster.CugeoRasterError as error:
    assert error.code == 4
else:
    raise AssertionError("trailing dot destination was accepted")
""", name], cwd=self.root, check=True, timeout=30)
                self.assertTrue(self.path.is_file())
                self.assertFalse((self.root / "other" / "output.tif").exists())
                self.reopen(np.arange(35, dtype=np.uint16).reshape(5, 7))

    def test_relative_destination_in_deep_creation_directories(self):
        for depth in (4060, 5000):
            with self.subTest(depth=depth):
                directory = self.root / str(depth)
                directory.mkdir()
                subprocess.run([sys.executable, "-c", """
import os, subprocess, sys
from pathlib import Path
import numpy as np
import cugeo.raster as raster

os.chdir(sys.argv[1])
root = os.open(".", os.O_RDONLY | os.O_DIRECTORY)
length = len(os.getcwdb())
depth = int(sys.argv[2])
while length < depth:
    name = "d" * min(60, depth - length - 1)
    if not name:
        break
    os.mkdir(name)
    os.chdir(name)
    length += len(name) + 1
leaf = os.open(".", os.O_RDONLY | os.O_DIRECTORY)
try:
    for driver in ("GTiff", "COG"):
        name = driver + "-relative-output-name-abcdefghijklmn.tif"
        creation = dict(driver=driver, width=7, height=5, count=1, dtype="uint16")
        if driver == "COG":
            creation.update(block_shape=(16, 16), overview_factors=(2,),
                            overview_resampling=raster.enums.Resampling.nearest)
        with raster.open(name, "w", **creation) as writer:
            writer.write(np.arange(35, dtype=np.uint16).reshape(5, 7), indexes=1)
            os.fchdir(root)
            if driver == "GTiff":
                writer.write_mask(np.where(np.arange(35).reshape(5, 7) % 3, 255, 0).astype(np.uint8))
        assert not Path(name).exists()
        assert os.stat(name, dir_fd=leaf).st_size > 0
        subprocess.run([os.environ["CUGEO_GDAL_REFERENCE_PYTHON"], "-c", '''
import sys
import numpy as np
from osgeo import gdal
assert gdal.VersionInfo("RELEASE_NAME") == "3.8.4"
gdal.UseExceptions()
dataset = gdal.Open(sys.argv[1])
np.testing.assert_array_equal(dataset.ReadAsArray(), np.arange(35, dtype=np.uint16).reshape(5, 7))
if sys.argv[2] == "GTiff":
    np.testing.assert_array_equal(dataset.GetRasterBand(1).GetMaskBand().ReadAsArray(),
                                  np.where(np.arange(35).reshape(5, 7) % 3, 255, 0).astype(np.uint8))
''', f"/proc/self/fd/{leaf}/{name}", driver], pass_fds=(leaf,), check=True)
        os.fchdir(leaf)
finally:
    os.fchdir(root)
    os.close(leaf)
    os.close(root)
""", str(directory), str(depth)], check=True, timeout=45)

    def test_relative_directory_descriptors_release_on_terminal_paths(self):
        subprocess.run([sys.executable, "-c", """
import os, sys
from pathlib import Path
import cugeo.raster as raster

os.chdir(sys.argv[1])
def directories():
    observed = set()
    for entry in Path("/proc/self/fd").iterdir():
        try:
            target = os.readlink(entry)
            if target.startswith(sys.argv[1]) and entry.is_dir():
                observed.add((entry.name, target))
        except FileNotFoundError:
            pass
    return observed

baseline = directories()
creation = dict(driver="GTiff", width=7, height=5, count=1, dtype="uint16")
for operation in ("close", "abort", "failed-close", "failed-create"):
    Path(operation).mkdir()
    target = operation + "/output.tif"
    if operation == "failed-create":
        Path(target + ".msk").write_bytes(b"sidecar")
    try:
        writer = raster.open(target, "w", **creation)
        if operation == "failed-close":
            Path(operation).rename("moved")
        (writer.abort if operation == "abort" else writer.close)()
    except raster.CugeoRasterError as error:
        assert error.code == {"failed-close": 4, "failed-create": 2}[operation]
    else:
        assert operation in ("close", "abort")
    assert directories() == baseline, (operation, directories())
""", str(self.root)], check=True, timeout=30)

    def test_abort_waits_for_pixel_preflight(self):
        self._interleave_mutation_and_terminal(mask=False)

    def test_close_waits_for_mask_preflight(self):
        self._interleave_mutation_and_terminal(mask=True)

    def _interleave_mutation_and_terminal(self, *, mask):
        """Exercise the serialized-call contract in include/cugeo/raster/raster.h."""
        entered, resume, contender = (threading.Event() for _ in range(3))

        class Source(np.ndarray):
            @property
            def dtype(self):
                entered.set()
                if not resume.wait(timeout=10):
                    raise TimeoutError("source preflight was not resumed")
                return super().dtype

        class ObservedLock(type(threading.RLock())):
            def __enter__(self):
                if self.acquire(blocking=False):
                    return True
                contender.set()
                return super().__enter__()

        self.path.write_bytes(b"prior destination")
        expected = np.arange(35, dtype=np.uint16).reshape(5, 7)
        validity = np.where(expected % 3, 255, 0).astype(np.uint8)
        writer = raster.open(self.path, "w", **self.creation)
        self.addCleanup(writer.abort)
        writer._lock = ObservedLock()
        if mask:
            writer.write(expected, indexes=1)

        def terminate():
            try:
                (writer.close if mask else writer.abort)()
            finally:
                contender.set()

        # A real lock's contention event schedules resumption without a timing assertion.
        with ThreadPoolExecutor(max_workers=2) as pool:
            mutation = (pool.submit(writer.write_mask, validity.view(Source)) if mask else
                        pool.submit(writer.write, expected.view(Source), indexes=1))
            try:
                self.assertTrue(entered.wait(timeout=10))
                terminal = pool.submit(terminate)
                self.assertTrue(contender.wait(timeout=10))
            finally:
                resume.set()
            mutation.result(timeout=10)
            terminal.result(timeout=10)
        if mask:
            self.assertTrue(writer.receipt.atomically_published)
            self.reopen(expected, expected_mask=validity)
        else:
            self.assertTrue(writer.closed)
            self.assertIsNone(writer.receipt)
            self.assertEqual(self.path.read_bytes(), b"prior destination")

    def test_concurrent_mutations_queries_and_repeated_close(self):
        expected = np.arange(35, dtype=np.uint16).reshape(5, 7)
        writer = raster.open(self.path, "w", **self.creation)
        self.addCleanup(writer.abort)
        start = threading.Barrier(4)

        def mutate():
            start.wait(timeout=10)
            writer.write(expected, indexes=1)

        def inspect():
            start.wait(timeout=10)
            self.assertEqual(writer.profile["width"], 7)
            self.assertEqual(writer.profile["height"], 5)
            self.assertGreater(writer.budget.resource_capacity_bytes, 0)
            self.assertIsNone(writer.receipt)

        with ThreadPoolExecutor(max_workers=4) as pool:
            pending = [pool.submit(operation) for operation in (mutate, mutate, inspect, inspect)]
            for result in pending:
                result.result(timeout=30)
            pending = [pool.submit(writer.close) for _ in range(4)]
            for result in pending:
                result.result(timeout=30)
        self.assertTrue(writer.receipt.atomically_published)
        self.reopen(expected)

    def test_fork_rejects_before_inherited_transaction_lock(self):
        subprocess.run([sys.executable, "-c", """
import os, signal, sys, threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cugeo.raster as raster

entered, resume = threading.Event(), threading.Event()
class Source(np.ndarray):
    @property
    def dtype(self):
        entered.set()
        if not resume.wait(timeout=15):
            raise TimeoutError("source preflight was not resumed")
        return super().dtype

writer = raster.open(sys.argv[1], "w", driver="GTiff", width=7, height=5,
                     count=1, dtype="uint16")
source = np.arange(35, dtype=np.uint16).reshape(5, 7).view(Source)
with ThreadPoolExecutor(max_workers=1) as pool:
    pending = pool.submit(writer.write, source, indexes=1)
    try:
        assert entered.wait(timeout=10)
        child = os.fork()
        if child == 0:
            signal.alarm(5)
            try:
                for operation in (lambda: writer.profile, lambda: writer.width,
                                  lambda: writer.budget, lambda: writer.receipt,
                                  writer.tags, writer.tag_namespaces,
                                  lambda: writer.write(source, indexes=1),
                                  lambda: writer.write_mask(np.ones((5, 7), np.uint8)),
                                  writer.close, writer.abort):
                    try:
                        operation()
                    except raster.CugeoRasterError as error:
                        assert error.code == 1
                    else:
                        raise AssertionError("inherited writer call succeeded")
            except BaseException:
                os._exit(1)
            os._exit(0)
        _, status = os.waitpid(child, 0)
        assert os.waitstatus_to_exitcode(status) == 0, status
    finally:
        resume.set()
    pending.result(timeout=10)
writer.close()
""", str(self.path)], check=True, timeout=40)
        self.reopen(np.arange(35, dtype=np.uint16).reshape(5, 7))

    def test_memoryview_retains_whole_buffer_and_unknown_capacity_refuses(self):
        class UnknownOwner:
            nbytes = 1 << 30
            def __init__(self, source):
                self.source = source
                self.__array_interface__ = source.__array_interface__
        for storage in (bytearray(4096), np.zeros(4096, np.uint8)):
            with self.subTest(owner=type(storage)):
                source = np.frombuffer(memoryview(storage)[100:300], np.uint16).reshape(10, 10)[:5, :7]
                source[:] = np.arange(35, dtype=np.uint16).reshape(5, 7)
                expected = source.copy()
                writer = raster.open(self.path, "w", **self.creation)
                self.addCleanup(writer.abort)
                writer.write(source, indexes=1)
                self.assertEqual(writer.budget.borrowed_host_backing_peak_bytes, 4096)
                unknown = np.asarray(UnknownOwner(source))
                with self.assertRaises(raster.UnsupportedError) as failure:
                    writer.write(unknown, indexes=1)
                self.assertEqual(failure.exception.code, 2)
                source[:] = 999
                writer.close()
                self.reopen(expected)

    def test_mapped_and_bytes_inputs_keep_real_whole_backing_facts(self):
        expected = np.arange(35, dtype=np.uint16).reshape(5, 7)
        raw = self.root / "source.raw"
        raw.write_bytes(expected.tobytes())
        np.save(self.root / "source.npy", expected)
        inputs = [(np.frombuffer(expected.tobytes(), np.uint16).reshape(5, 7), expected.nbytes),
                  (np.memmap(raw, dtype=np.uint16, mode="r", shape=(5, 7)), raw.stat().st_size),
                  (np.load(self.root / "source.npy", mmap_mode="r"), (self.root / "source.npy").stat().st_size)]
        for source, capacity in inputs:
            with self.subTest(owner=type(source), capacity=capacity):
                writer = raster.open(self.path, "w", **self.creation)
                self.addCleanup(writer.abort)
                writer.write(source, indexes=1)
                self.assertEqual(writer.budget.borrowed_host_backing_peak_bytes, capacity)
                writer.close()
                self.reopen(expected)

    def test_typed_profile_keywords_refuse_by_code(self):
        typed = raster.RasterWriteProfile(driver="GTiff", width=7, height=5,
                                          count=1, dtype="uint16", colorinterp=[raster.ColorInterp.gray])
        with self.assertRaises(ValueError) as failure:
            raster.open(self.path, "w", profile=typed, width=7)
        self.assertEqual(failure.exception.code, 1)
        self.assertFalse(self.path.exists())

    def test_copied_plain_profile_padded_input_and_repeated_full_replacement(self):
        plain = dict(self.creation, scales=[0.25], offsets=[-3.0], nodata=7.5)
        with raster.open(self.path, "w", **plain) as writer:
            plain["scales"][0] = 100.0
            profile = writer.profile
            profile["width"] = 100
            self.assertEqual(writer.width, 7)
            self.assertEqual(writer.profile["scales"], (0.25,))
            self.assertIsNone(writer.receipt)
            self.assertFalse(self.path.exists())
            backing = np.arange(6 * 12, dtype=np.uint16).reshape(6, 12)
            source = backing[:5, 2:9]
            expected = source.copy() + 100
            input_lifetime = weakref.ref(backing)
            self.assertIsNone(writer.write(source, indexes=1))
            source += 100
            self.assertIsNone(writer.write(source.reshape(1, 5, 7)))
            del backing, source
            gc.collect()
            self.assertIsNone(input_lifetime())
            self.assertFalse(self.path.exists())
            self.assertGreaterEqual(writer.budget.borrowed_host_backing_peak_bytes, 6 * 12 * 2)
        self.assertTrue(writer.closed)
        receipt = writer.receipt
        self.assertTrue(receipt.reopened and receipt.atomically_published)
        before = self.path.stat().st_mtime_ns
        self.assertIsNone(writer.close())
        self.assertIsNone(writer.abort())
        self.assertIs(writer.receipt, receipt)
        self.assertEqual(self.path.stat().st_mtime_ns, before)
        self.reopen(expected)
        with self.assertRaises(ValueError) as caught:
            writer.write(np.zeros((1, 5, 7), np.uint16))
        self.assertEqual(caught.exception.code, 1)

    def test_no_pixel_close_zero_and_fractional_integer_fill(self):
        for nodata, fill in ((None, 0), (7.5, 8), (7.0, 7)):
            with self.subTest(nodata=nodata):
                before = self.path.read_bytes() if self.path.exists() else None
                with raster.open(self.path, "w", **dict(self.creation, nodata=nodata)) as writer:
                    self.assertIsNone(writer.receipt)
                    self.assertEqual(self.path.read_bytes() if self.path.exists() else None, before)
                self.reopen(np.full((5, 7), fill, np.uint16))
                with raster.open(self.path) as reader:
                    self.assertEqual(reader.crs, None)
                    self.assertEqual(reader.nodata, nodata)

    def test_large_integer_numeric_metadata_is_marshaled_as_native_double(self):
        nodata = 2 ** 80
        for dtype in ("float32", "float64"):
            with self.subTest(dtype=dtype):
                with raster.open(self.path, "w", **dict(self.creation, dtype=dtype, nodata=nodata)):
                    pass
                self.reopen(np.full((5, 7), nodata, dtype=dtype))
                with raster.open(self.path) as reader:
                    self.assertEqual(reader.nodata, float(nodata))
        with self.assertRaises(TypeError):
            raster.open(self.path, "w", **dict(self.creation, nodata=True))

    def test_abort_exceptional_context_and_finalizer_preserve_old_destination(self):
        self.path.write_bytes(b"old target")
        writer = raster.open(self.path, "w", **self.creation)
        self.assertIsNone(writer.abort())
        self.assertIsNone(writer.abort())
        self.assertTrue(writer.closed)
        self.assertIsNone(writer.receipt)
        with self.assertRaises(ValueError) as caught:
            writer.close()
        self.assertEqual(caught.exception.code, 1)
        class BodyError(Exception):
            pass
        primary = BodyError("body failure")
        with self.assertRaises(BodyError) as caught:
            with raster.open(self.path, "w", **self.creation):
                raise primary
        self.assertIs(caught.exception, primary)
        self.assertEqual(self.path.read_bytes(), b"old target")
        before = self.private_descriptors()
        writer = raster.open(self.path, "w", **self.creation)
        retained = self.private_descriptors() - before
        self.assertTrue(retained)
        reference = weakref.ref(writer)
        del writer
        gc.collect()
        self.assertIsNone(reference())
        self.assertFalse(retained & self.private_descriptors())
        self.assertEqual(self.path.read_bytes(), b"old target")
        self.assertEqual(list(self.root.iterdir()), [self.path])

    def test_structured_terminal_failure_and_no_publication_retry(self):
        parent = self.root / "parent"
        parent.mkdir()
        self.path = parent / "old.tif"
        self.path.write_bytes(b"preserved")
        writer = raster.open(self.path, "w", **self.creation)
        moved = self.root / "moved"
        parent.rename(moved)
        errors = []
        for _ in range(2):
            with self.assertRaises(raster.CugeoRasterError) as caught:
                writer.close()
            self.assertEqual(caught.exception.code, 4)
            errors.append(str(caught.exception))
        self.assertEqual(errors[0], errors[1])
        with self.assertRaises(ValueError) as caught:
            writer.write(np.zeros((1, 5, 7), np.uint16))
        self.assertEqual(caught.exception.code, 1)
        with self.assertRaises(raster.CugeoRasterError) as caught:
            writer.close()
        self.assertEqual(caught.exception.code, 4)
        self.assertIsNone(writer.receipt)
        self.assertEqual((moved / "old.tif").read_bytes(), b"preserved")
        self.assertEqual(list(moved.iterdir()), [moved / "old.tif"])

    def test_external_companion_inspection_preserves_symlinks_and_permissions(self):
        subprocess.run([sys.executable, "-c", """
import os, sys
from pathlib import Path
import cugeo.raster as raster

root = Path(sys.argv[1])
root.chmod(0o755)
creation = dict(driver="GTiff", width=7, height=5, count=1, dtype="uint16")
raster.open(root / "warm.tif", "w", **creation).abort()
directory = root / "searchable"
directory.mkdir(mode=0o333)
directory.chmod(0o333)
target = directory / "output.tif"
target.write_bytes(b"prior destination")
creator_uid = os.geteuid()
try:
    if creator_uid == 0:
        os.seteuid(65534)
    try:
        descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    except PermissionError:
        pass
    else:
        os.close(descriptor)
        raise AssertionError("permission fixture allowed a directory read")
    for suffix in (".msk", ".MSK"):
        for dangling in (False, True):
            raster.open(target, "w", **creation).abort()
            companion = Path(str(target) + suffix)
            if dangling:
                companion.symlink_to("missing-mask")
            else:
                companion.write_bytes(b"unreadable companion")
                companion.chmod(0)
            try:
                raster.open(target, "w", **creation)
            except raster.UnsupportedError as error:
                assert error.code == 2
            else:
                raise AssertionError(f"external mask companion was accepted: {suffix}, dangling={dangling}")
            if dangling:
                assert companion.is_symlink()
                assert os.readlink(companion) == "missing-mask"
            else:
                companion.chmod(0o600)
                assert companion.read_bytes() == b"unreadable companion"
            companion.unlink()
finally:
    if os.geteuid() != creator_uid:
        os.seteuid(creator_uid)
    directory.chmod(0o700)
assert target.read_bytes() == b"prior destination"
""", str(self.root)], check=True, timeout=30)

    def test_sidecar_preflight_and_refusals_preserve_prior_staged_pixels(self):
        for suffix in (".msk", ".MSK"):
            sidecar = Path(str(self.path) + suffix)
            sidecar.write_bytes(b"companion")
            with self.assertRaises(raster.UnsupportedError) as caught:
                raster.open(self.path, "w", **self.creation)
            self.assertEqual(caught.exception.code, 2)
            self.assertEqual(sidecar.read_bytes(), b"companion")
            self.assertFalse(self.path.exists())
            sidecar.unlink()
        expected = np.arange(35, dtype=np.uint16).reshape(1, 5, 7)
        with raster.open(self.path, "w", **self.creation) as writer:
            writer.write(expected)
            for source in (expected.astype(np.uint32), expected[:, :4]):
                with self.assertRaises(raster.UnsupportedError) as caught:
                    writer.write(source)
                self.assertEqual(caught.exception.code, 2)
            with self.assertRaises(IndexError) as caught:
                writer.write(expected, indexes=[2])
            self.assertEqual(caught.exception.code, 1)
            with self.assertRaises(raster.UnsupportedError) as caught:
                writer.write(expected, window=raster.windows.Window(0.5, 0, 6, 5))
            self.assertEqual(caught.exception.code, 2)
            with self.assertRaises(ValueError) as caught:
                writer.write(expected, window=raster.windows.Window(1, 0, 7, 5))
            self.assertEqual(caught.exception.code, 1)
        self.reopen(expected[0])

    def test_gtiff_creation_dtype_matches_rasterio(self):
        for source, expected in geotiff_cast_cases():
            with self.subTest(source=source.dtype, target=expected.dtype):
                backing = np.empty((3, source.size * 2), dtype=source.dtype)
                view = backing[:, ::2]
                view[:] = source
                expected = np.broadcast_to(expected, view.shape)
                creation = dict(self.creation, width=view.shape[1], height=view.shape[0],
                                dtype=expected.dtype.name, rows_per_strip=1)
                self.path.write_bytes(b"prior output")
                with raster.open(self.path, "w", **creation) as writer:
                    with self.assertRaises(raster.UnsupportedError) as refused:
                        writer.write(view[:, :-1], 1)
                    self.assertEqual(refused.exception.code, 2)
                    writer.write(view, 1)
                    self.assertEqual(self.path.read_bytes(), b"prior output")
                self.reopen(expected, exact=True)
                self.assertEqual(writer.receipt.logical_bytes, expected.nbytes)
                self.assertEqual(writer.receipt.peak_host_staging_bytes, expected[0].nbytes)

                if (source.dtype.name, expected.dtype.name) == ("float64", "float32"):
                    with raster.open(self.path, "w", **creation) as writer:
                        writer.write(view.reshape(1, *view.shape))
                    self.reopen(expected, exact=True)

    def test_source_types_are_checked_by_the_existing_array_adapter(self):
        writer = raster.open(self.path, "w", **self.creation)
        try:
            for source in (None, object(), [[0] * 7] * 5, "pixels"):
                with self.subTest(source_type=type(source).__name__):
                    with self.assertRaises(TypeError):
                        writer.write(source, indexes=1)
                    self.assertFalse(self.path.exists())
                    self.assertFalse(writer.closed)
            with self.assertRaises(raster.UnsupportedError) as failure:
                writer.write(np.ma.array(np.zeros((1, 5, 7), np.uint16)))
            self.assertEqual(failure.exception.code, 2)
            expected = np.arange(35, dtype=np.uint16).reshape(5, 7)
            writer.write(expected, indexes=1)
            writer.close()
            self.reopen(expected)
        finally:
            writer.abort()

    def test_key_type_conflicts_defaults_color_names_and_modes(self):
        cases = [({"WIDTH": 7}, ValueError, 1), ({"unknown": True}, ValueError, 1),
                 ({"driver": "JP2"}, raster.UnsupportedError, 2),
                 ({"colorinterp": [raster.ColorInterp.sar_c]}, raster.UnsupportedError, 2),
                 ({"compress": "deflate", "compression": "deflate"}, ValueError, 1),
                 ({"nodata": float("inf")}, raster.UnsupportedError, 2)]
        for delta, kind, code in cases:
            with self.subTest(delta=delta):
                with self.assertRaises(kind) as caught:
                    raster.open(self.path, "w", **dict(self.creation, **delta))
                self.assertEqual(caught.exception.code, code)
                self.assertFalse(self.path.exists())
        with self.assertRaises(TypeError):
            raster.open(self.path, "w", **dict(self.creation, width=True))
        for mode in ("r+", "w+", "a", "a+"):
            with self.assertRaises(raster.UnsupportedError) as caught:
                raster.open(self.path, mode)
            self.assertEqual(caught.exception.code, 2)
        with self.assertRaises(ValueError):
            raster.open(self.path, "unknown")


if __name__ == "__main__":
    unittest.main()

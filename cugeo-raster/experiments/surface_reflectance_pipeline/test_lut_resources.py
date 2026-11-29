# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand host controls for borrowed-table cleanup, not CUDA qualification."""

from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
import unittest
from unittest.mock import patch

import numpy as np
import run as pipeline
from cugeo.raster import CugeoRasterError
from cugeo.raster._ffi.errors import ErrorCode
from lut_resources import LutResources
from operation import _Operation
import operation
from test_operation import Stream


class Tables:
    def __init__(self, stream):
        self.stream = stream.ptr
        self.queue = stream
        self.bound = True
        self.failure = None
        self.drift_on_failure = False
        self.sample_failure = True
        self.upload_bytes = 0
        self.uploaded = set()
        self.closed = False
        self.pins = set()
        self.leases = []
        self.ranges = []
        self._cp = SimpleNamespace(cuda=SimpleNamespace(nvtx=self))

    def _guard(self):
        if not self.bound:
            raise CugeoRasterError(
                "Injected context/thread drift", code=ErrorCode.INVALID_ARGUMENT
            )

    def fail(self, stage):
        if self.failure == stage:
            if self.drift_on_failure:
                self.bound = False
            raise CugeoRasterError("Injected " + stage, code=ErrorCode.IO_ERROR)

    def RangePush(self, name):
        self.ranges.append(name)

    def RangePop(self):
        self.fail("pop")
        self.ranges.pop()

    def register(self, path, digest):
        return digest

    def registered_sha256(self, token):
        return token

    def receipt(self):
        self._guard()
        if self.pins:
            self.fail("receipt")
        return {"upload_bytes": self.upload_bytes, "live_borrows": len(self.pins)}

    def borrow(self, token, *, band, resolution, spacecraft):
        self.fail("acquire")
        table = self

        class Lease:
            @property
            def provenance(self):
                table.fail("provenance")
                return "host-input"

            protocol_closed = False

            def __enter__(self):
                table._guard()
                table.fail("enter")
                return self

            def sample(self, *, out, **kwargs):
                table.queue.submit(*out)
                if table.sample_failure:
                    table.bound = False
                    raise CugeoRasterError(
                        "Injected partial sample", code=ErrorCode.IO_ERROR
                    )
                table.queue.synchronize()
                for array in out:
                    array.fill(1)
                return SimpleNamespace(fields=out)

            def close(self):
                table._guard()
                if table.queue.pending:
                    raise AssertionError("Lease released before completion")
                table.pins.discard(self)

            def __exit__(self, *args):
                self.close()
                self.protocol_closed = True

        lease = Lease()
        lease.band, lease.resolution, lease.spacecraft = band, resolution, spacecraft
        key = token, band, resolution, spacecraft
        if key not in self.uploaded:
            self.upload_bytes += 172032
            self.uploaded.add(key)
        self.leases.append(lease)
        self.pins.add(lease)
        return lease

    def close(self):
        self._guard()
        if self.pins:
            raise CugeoRasterError("Live borrows", code=ErrorCode.INVALID_ARGUMENT)
        self.closed = True


class BorrowContracts(unittest.TestCase):
    def fixture(self, sampling=False):
        stream = Stream()
        tables = Tables(stream)
        if sampling:
            from check_replay_sampling import sampling_resources

            consumer = SimpleNamespace(
                sample=lambda lease, kwargs, configuration: lease.sample(**kwargs)
            )
            resources = sampling_resources(tables, consumer)
        else:
            resources = LutResources(tables)
        config = {
            "paths": {"lut": "host-input"},
            "hashes": {"lut": "a" * 64},
            "calibration": {"band": "B04"},
            "resolution": 10,
            "spacecraft": "S2B",
        }
        resources.register((config,))
        return stream, tables, resources, config

    def test_restored_binding_retry_releases_table_and_context_protocol(self):
        for sampling in (False, True):
            with self.subTest(sampling=sampling):
                self.failed_sample(sampling)

    def failed_sample(self, sampling):
        stream, tables, resources, config = self.fixture(sampling)
        owner = _Operation(stream)
        error = None
        with patch.object(operation.cp, "empty", np.empty):
            try:
                with self.assertRaises(CugeoRasterError) as caught:
                    with owner:
                        pipeline.prepare_lut(
                            config,
                            (2, 3),
                            visibility=np.ones((1, 1)),
                            stream=stream,
                            geometry=SimpleNamespace(coordinates=lambda band: {}),
                            observed=pipeline.operations(),
                            lut_resources=resources,
                            operation=owner,
                        )
                error = caught.exception
                self.assertEqual(error.code, ErrorCode.IO_ERROR)
                self.assertEqual(error.cleanup_error.code, ErrorCode.INVALID_ARGUMENT)
                self.assertIs(error.cleanup_owner, owner)
                self.assertFalse(stream.pending)
                tables.bound = True
                owner.close()
                self.assertFalse(tables.receipt()["live_borrows"])
                self.assertTrue(all(lease.protocol_closed for lease in tables.leases))
                self.assertFalse(tables.closed, "Caller-owned tables were closed")
                tables.close()
                self.assertTrue(tables.closed)
            finally:
                tables.bound = True
                for lease in tables.leases:
                    lease.__exit__(None, None, None)
                owner.close()

    def test_acquisition_and_observation_failures_close_or_retain_for_retry(self):
        for stage in (
            "acquire",
            "enter",
            "receipt",
            "provenance",
            "uses",
            "uploads",
            "pop",
        ):
            for drift in (False, True):
                with self.subTest(stage=stage, drift=drift):
                    stream, tables, resources, config = self.fixture()
                    tables.failure, tables.drift_on_failure = stage, drift

                    class Observations(list):
                        def __init__(self, name):
                            self.name = name

                        def append(self, value):
                            tables.fail(self.name)
                            super().append(value)

                    owner = _Operation(stream)
                    try:
                        with self.assertRaises(CugeoRasterError) as caught:
                            with owner:
                                owner.enter_context(
                                    resources.borrow(
                                        config,
                                        observed={
                                            "lut_uses": Observations("uses"),
                                            "lut_uploads": Observations("uploads"),
                                        },
                                    )
                                )
                        self.assertEqual(caught.exception.code, ErrorCode.IO_ERROR)
                        if tables.pins:
                            self.assertEqual(
                                caught.exception.cleanup_error.code,
                                ErrorCode.INVALID_ARGUMENT,
                            )
                        tables.bound, tables.failure = True, None
                        owner.close()
                        self.assertFalse(tables.receipt()["live_borrows"])
                        self.assertFalse(tables.ranges)
                        self.assertTrue(
                            all(lease.protocol_closed for lease in tables.leases)
                        )
                        self.assertFalse(tables.closed)
                        tables.close()
                    finally:
                        tables.bound, tables.failure = True, None
                        owner.close()

    def test_observed_work_and_outputs_survive_borrow_and_table_close(self):
        for sampling in (False, True):
            with self.subTest(sampling=sampling):
                stream, tables, resources, config = self.fixture(sampling)
                tables.sample_failure = False
                outputs = []
                for uploaded in (172032, 0):
                    observed = pipeline.operations()
                    with (
                        _Operation(stream) as owner,
                        patch.object(operation.cp, "empty", np.empty),
                    ):
                        context = resources.borrow(config, observed=observed)
                        lease = owner.enter_context(context)
                        self.assertTrue(tables.receipt()["live_borrows"])
                        values = tuple(
                            owner.empty((2, 3), np.float32) for _ in range(6)
                        )
                        result = lease.sample(out=values, stream=stream.ptr)
                        self.assertTrue(
                            all(
                                actual is expected
                                for actual, expected in zip(
                                    result.fields, values, strict=True
                                )
                            )
                        )
                        outputs.extend(result.fields)
                        owner.release(context)
                        owner.completed()
                    self.assertFalse(tables.receipt()["live_borrows"])
                    self.assertFalse(tables.ranges)
                    self.assertEqual(
                        observed["lut_uses"],
                        [
                            {
                                "band": "B04",
                                "resolution": 10,
                                "spacecraft": "S2B",
                                "provenance": "host-input",
                                "uploaded_bytes": uploaded,
                            }
                        ],
                    )
                    self.assertEqual(
                        observed["lut_uploads"],
                        [{"bytes": uploaded, "provenance": "host-input"}]
                        if uploaded
                        else [],
                    )
                self.assertFalse(tables.closed)
                tables.close()
                for output in outputs:
                    np.testing.assert_array_equal(output, np.ones((2, 3), np.float32))

    def test_failed_observation_range_close_stays_on_its_creating_thread(self):
        stream, tables, resources, config = self.fixture()
        owner = _Operation(stream)
        tables.failure = "pop"
        try:
            with self.assertRaises(CugeoRasterError):
                with owner:
                    owner.enter_context(resources.borrow(config))
            tables.failure = None
            with ThreadPoolExecutor(max_workers=1) as threads:
                with self.assertRaises(CugeoRasterError) as caught:
                    threads.submit(owner.close).result()
            self.assertEqual(caught.exception.code, ErrorCode.INVALID_ARGUMENT)
            self.assertTrue(tables.ranges)
            owner.close()
            self.assertFalse(tables.ranges)
            self.assertFalse(tables.receipt()["live_borrows"])
        finally:
            tables.failure = None
            owner.close()

    def test_later_ddv_borrow_failure_preserves_both_leases_for_retry(self):
        stream, tables, resources, config = self.fixture()
        owner = _Operation(stream)
        observed = pipeline.operations()
        try:
            with self.assertRaises(CugeoRasterError) as caught:
                with owner:
                    owner.enter_context(
                        resources.borrow(
                            config, band="B04", resolution=20, observed=observed
                        )
                    )
                    tables.failure, tables.drift_on_failure = "enter", True
                    owner.enter_context(
                        resources.borrow(
                            config, band="B12", resolution=20, observed=observed
                        )
                    )
            self.assertEqual(caught.exception.code, ErrorCode.IO_ERROR)
            self.assertEqual(
                caught.exception.cleanup_error.code, ErrorCode.INVALID_ARGUMENT
            )
            self.assertTrue(all(not lease.protocol_closed for lease in tables.leases))
            tables.bound, tables.failure = True, None
            owner.close()
            self.assertFalse(tables.receipt()["live_borrows"])
            self.assertTrue(all(lease.protocol_closed for lease in tables.leases))
            self.assertEqual(
                observed["lut_uses"],
                [
                    {
                        "band": "B04",
                        "resolution": 20,
                        "spacecraft": "S2B",
                        "provenance": "host-input",
                        "uploaded_bytes": 172032,
                    }
                ],
            )
            self.assertFalse(tables.closed)
        finally:
            tables.bound, tables.failure = True, None
            owner.close()


if __name__ == "__main__":
    unittest.main()

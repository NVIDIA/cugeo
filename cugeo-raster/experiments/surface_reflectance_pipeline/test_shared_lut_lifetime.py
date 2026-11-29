# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand CUDA shared-table lifetime, budget and failed-drain controls.

Requires exclusive GPU admission and the matching source-only raster DSO.
Registered XDR comes from the independent synthetic fixture, not scene data.
"""

import gc
import hashlib
import json
import os
import threading
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace

import numpy as np
import pytest


class Tables:
    def __init__(self):
        self.entries = {}

    def source(self, path, digest, capture):
        return capture()

    def get(self, key, build):
        if key in self.entries:
            return self.entries[key], False
        shared = self.entries[key] = build()
        return shared, True


@pytest.fixture
def caller_pools(request, cupy_pool_devices):
    pools = []
    yield pools
    if not pools or request.session.testsfailed:
        return
    import cupy as cp

    cupy_pool_devices.add(cp.cuda.Device().id)
    gc.collect()
    for pool in pools:
        assert pool.used_bytes() == 0
        pool.free_all_blocks()
        assert pool.total_bytes() == 0
    pools.clear()
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()


@contextmanager
def owners(tmp_path, caller_pools, *, retained=0, max_sources=8):
    if not json.loads(os.environ.get("CUGEO_GPU_HELD", "[]")):
        pytest.skip("Requires explicit GPU admission and matching raster DSO")
    import cupy as cp
    from prepared_tables import TABLE_BYTES, PreparedSen2CorTables
    from python_tests.test_surface_reflectance_lut import fixture_bytes

    path = tmp_path / "external.atm"
    raw = fixture_bytes()
    path.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    streams = [cp.cuda.Stream(non_blocking=True) for _ in range(2)]
    pools = [cp.cuda.MemoryPool() for _ in streams]
    caller_pools.extend(pools)
    cache = Tables()
    with ExitStack() as scope:
        producer = scope.enter_context(PreparedSen2CorTables(
            stream=streams[0], memory_pool=pools[0], shared_tables=cache,
            retained_table_bytes=TABLE_BYTES,
        ))
        consumer = scope.enter_context(PreparedSen2CorTables(
            stream=streams[1], memory_pool=pools[1], shared_tables=cache,
            retained_table_bytes=retained * TABLE_BYTES, active_table_bytes=TABLE_BYTES,
            max_sources=max_sources,
        ))
        first, second = (owner.register(path, digest) for owner in (producer, consumer))
        with streams[0], producer.borrow(first, band="B04", resolution=10, spacecraft="S2B"):
            pass
        yield SimpleNamespace(cp=cp, producer=producer, consumer=consumer, token=second,
                              streams=streams, pools=pools, cache=cache, raw=raw,
                              table_bytes=TABLE_BYTES)


def test_shared_unretained_consumer_survives_producer_pool_reuse(tmp_path, caller_pools):
    from cugeo.raster import CugeoRasterError

    with owners(tmp_path, caller_pools) as r:
        cp = r.cp
        producer_stream, consumer_stream = r.streams
        producer_pool, consumer_pool = r.pools
        lease = r.consumer.borrow(r.token, band="B04", resolution=10, spacecraft="S2B")
        try:
            # Sample registered lattice nodes through the exposed borrowed array.
            # Native LUT sample() blocks, so this CUDA array consumer supplies pending use.
            with consumer_stream:
                output = cp.empty((8, 8, 6), cp.float32)
                cp.copyto(output, lease.table.reshape(8, 8, 8, 2, 7, 6)[:, :, 0, 0, 0, :])
            consumer_stream.synchronize()
            expected = np.frombuffer(r.raw, dtype=">f4").reshape(4, 8, 8, 104)[2, :, :, 2:8].astype(np.float32)
            expected[:, :, :3] *= 10
            np.testing.assert_array_equal(output.get(stream=consumer_stream), expected)
            with consumer_stream:
                zero = cp.zeros((1, 1), cp.float32)
                sampled = tuple(cp.empty((1, 1), cp.float32) for _ in range(6))
                lease.sample(visibility_km=cp.full((1, 1), 5, cp.float32),
                             solar_zenith_deg=zero, elevation_km=zero,
                             view_zenith_deg=zero, relative_azimuth_deg=zero,
                             out=sampled, stream=consumer_stream.ptr)
            for actual, wanted in zip(sampled, expected[0, 0], strict=True):
                np.testing.assert_array_equal(actual.get(stream=consumer_stream), [[wanted]])
            assert consumer_pool.used_bytes() == 0
            with producer_stream, cp.cuda.using_allocator(producer_pool.malloc):
                spare = cp.empty((r.table_bytes // 4,), cp.float32)
                spare.fill(-1024)
            producer_stream.synchronize()
            del spare
            producer_pool.set_limit(size=2 * r.table_bytes)
            assert producer_pool.total_bytes() == 2 * r.table_bytes
            entered, release, completed = (threading.Event() for _ in range(3))
            state = {}

            def gate(_):
                entered.set()
                state["released"] = release.wait(30)
                completed.set()

            churn = []
            try:
                with consumer_stream:
                    output.fill(-1)
                    consumer_stream.launch_host_func(gate, None)
                    assert entered.wait(10), "Consumer prerequisite did not enter"
                    cp.copyto(output, lease.table.reshape(8, 8, 8, 2, 7, 6)[:, :, 0, 0, 0, :])
                lease.close()
                del lease
                gc.collect()
                r.cache.entries.clear()
                r.producer.close()
                available = producer_pool.free_bytes() // r.table_bytes
                assert available > 0, "Producer has no reusable pool storage"
                with producer_stream, cp.cuda.using_allocator(producer_pool.malloc):
                    for _ in range(available):
                        array = cp.empty((r.table_bytes // 4,), cp.float32)
                        cp.cuda.runtime.memsetAsync(array.data.ptr, 0, array.nbytes, producer_stream.ptr)
                        churn.append(array)
                producer_stream.synchronize()
                assert churn, "Producer performed no storage reuse"
                assert producer_pool.used_bytes() == 2 * r.table_bytes
                assert not completed.is_set(), "Consumer completed before producer churn"
            finally:
                release.set()
                consumer_stream.synchronize()
            assert state.get("released"), "Consumer prerequisite watchdog expired"
            np.testing.assert_array_equal(output.get(stream=consumer_stream), expected)
            receipt = r.consumer.receipt()
            assert receipt["active_bytes"] == receipt["active_high_water_bytes"] == r.table_bytes
            assert receipt["retained_bytes"] == receipt["live_borrows"] == 0
            primary = LookupError("consumer body")
            primary.__cause__ = cause = ValueError("body cause")
            consumer_stream.begin_capture()
            try:
                with pytest.raises(LookupError) as failure, r.consumer:
                    raise primary
                assert failure.value is primary and primary.__cause__ is cause
                assert isinstance(primary.cleanup_error, CugeoRasterError)
                assert primary.cleanup_error.code == 2
                assert r.consumer.receipt()["active_bytes"] == r.table_bytes
                assert r.consumer.receipt()["poisoned"]
            finally:
                graph = consumer_stream.end_capture()
                del graph
            r.consumer.close()
            assert producer_pool.used_bytes() == len(churn) * r.table_bytes
            assert r.consumer.receipt()["active_bytes"] == 0
        finally:
            if "lease" in locals():
                lease.close()


@pytest.mark.parametrize("discard", ("active_budget", "source_retirement", "retained_eviction"))
def test_shared_discard_drain_refusal_preserves_payload_for_retry(tmp_path, discard, caller_pools):
    from cugeo.raster import CugeoRasterError

    with owners(tmp_path, caller_pools, retained=int(discard == "retained_eviction"), max_sources=1) as r:
        with r.consumer.borrow(r.token, band="B04", resolution=10, spacecraft="S2B"):
            pass
        stream = r.streams[1]
        stream.synchronize()
        replacement = tmp_path / "replacement.atm"
        raw = bytearray(r.raw)
        raw[-1] ^= 1
        replacement.write_bytes(raw)
        stream.begin_capture()
        try:
            with pytest.raises(CugeoRasterError) as failure:
                if discard == "source_retirement":
                    r.consumer.register(replacement, hashlib.sha256(raw).hexdigest())
                else:
                    r.consumer.borrow(r.token, band="B02", resolution=10, spacecraft="S2B")
            assert failure.value.code == 2
            receipt = r.consumer.receipt()
            assert receipt["poisoned"]
            kind = "retained" if discard == "retained_eviction" else "active"
            assert receipt[kind + "_bytes"] == receipt[kind + "_high_water_bytes"] == r.table_bytes
            assert receipt["source_records"] == 1
            assert receipt["live_borrows"] == 0
        finally:
            graph = stream.end_capture()
            del graph
        r.consumer.close()
        assert r.consumer.receipt()["active_bytes"] == r.consumer.receipt()["retained_bytes"] == 0

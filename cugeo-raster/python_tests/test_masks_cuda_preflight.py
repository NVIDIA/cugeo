# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand native cost-query/receipt parity and pre-write budget canaries."""
from cugeo.raster.windows import Window as RasterWindow

import os
import unittest

import numpy as np

from cugeo.raster import CugeoRasterError
from cugeo.raster.io import _masks_cuda as bridge


class MaskAllocationPreflightHost(unittest.TestCase):
    def test_future_device_payload_is_only_a_checked_coverage_lower_bound(self):
        import ctypes as ct
        from types import SimpleNamespace
        empty = bridge._BackingLedger()
        self.assertEqual(empty.allocation_lower_bound(6 << 20), 6 << 20)
        self.assertGreater(empty.allocation_lower_bound(6 << 20), 1)
        self.assertGreater(empty.allocation_lower_bound(1) + 4096, 4096)
        ledger = bridge._BackingLedger([bridge._Backing(1 << 20, 1 << 20, "cuda-range")])
        self.assertEqual(ledger.allocation_lower_bound(64 << 10), 1 << 20)
        pinned, host = 1024, 4096
        self.assertEqual(ledger.allocation_lower_bound(64 << 10) + pinned + host, 1053696)
        self.assertEqual(len(ledger.facts), 1)
        for requested in (-1, ct.c_size_t(-1).value + 1):
            with self.subTest(requested=requested), self.assertRaises(CugeoRasterError) as caught:
                ledger.allocation_lower_bound(requested)
            self.assertEqual(caught.exception.code, 8)
        def observe(base, size):
            array = SimpleNamespace(data=SimpleNamespace(mem=SimpleNamespace(ptr=base, size=size)))
            descriptor = SimpleNamespace(data=base, extent_bytes=64, width=64, height=1,
                bands=1, sample_type=1, row_stride_bytes=64, pixel_stride_bytes=1, band_stride_bytes=1)
            ledger.observe(array, descriptor)
        observe((1 << 20) + 128, 64 << 10)
        self.assertEqual(ledger.total + pinned + host, 1053696)
        observe(4 << 20, 64 << 10)
        self.assertEqual(ledger.total, 1114112)
        self.assertGreater(ledger.total + pinned + host, 1053696)
        self.assertGreater(ledger.allocation_lower_bound(0) + pinned + host, 1053696)
        self.assertGreater(empty.allocation_lower_bound(0) + ct.c_size_t(-1).value + 1,
                           ct.c_size_t(-1).value)

    def test_known_backing_coverage_mapping_and_checked_ranges_without_cuda(self):
        import ctypes as ct
        import itertools
        from types import SimpleNamespace
        cases = (
            ((100, 64), (100, 64)),
            ((100, 128), (120, 64)),
            ((120, 64), (100, 128)),
            ((100, 64), (132, 64)),
            ((100, 64), (200, 64)),
            ((100, 32), (164, 32), (260, 64)),
            ((100, 64), (164, 64)),
        )
        for regions in cases:
            covered = set().union(*(set(range(base, base + size)) for base, size in regions))
            for permutation in itertools.permutations(regions):
                facts = [bridge._Backing(base, size, "cupy" if i % 2 else "cuda-range")
                         for i, (base, size) in enumerate(permutation)]
                ledger = bridge._BackingLedger(facts)
                self.assertEqual(ledger.total, len(covered))
                for fact in facts:
                    base, end = ledger.components[ledger.mapping[fact]]
                    self.assertLessEqual(base, fact.base)
                    self.assertGreaterEqual(end, fact.end)
                    self.assertEqual(ledger.total - fact.capacity,
                        len(covered - set(range(fact.base, fact.end))))
                if regions == ((100, 64), (164, 64)):
                    self.assertEqual(len(ledger.components), 2)
        # Disjoint spans are a lower bound even when their capacities match.
        self.assertEqual(bridge._BackingLedger([
            bridge._Backing(100, 64, "cupy"), bridge._Backing(200, 64, "cupy")]).total, 128)
        limit = ct.c_size_t(-1).value
        for base, size, code in ((0, 64, 1), (-1, 64, 1), (100, 0, 1),
                                 (100, -1, 1), (limit, 1, 3), (1, limit, 3)):
            with self.subTest(base=base, size=size), self.assertRaises(CugeoRasterError) as caught:
                bridge._Backing(base, size, "cupy")
            self.assertEqual(caught.exception.code, code)
        descriptor = SimpleNamespace(data=120, extent_bytes=8, width=8, height=1,
            bands=1, sample_type=1, row_stride_bytes=8, pixel_stride_bytes=1, band_stride_bytes=1)
        array = SimpleNamespace(data=SimpleNamespace(mem=SimpleNamespace(ptr=100, size=64)))
        ledger = bridge._backing_ledger([(array, descriptor), (array, descriptor)])
        original = ledger.fact(array, descriptor)
        ledger.facts.add(bridge._Backing(90, 100, "cuda-range"))
        ledger._rebuild()
        self.assertEqual(ledger.total, 100)
        self.assertEqual(ledger.fact(array, descriptor), original)
        self.assertEqual(ledger.project([(array, descriptor)]).total, 64)
        self.assertEqual(ledger.additional_regions(original), 1)

    def test_allocating_profile_budget_policy_and_cancellation_before_cupy(self):
        import json
        from pathlib import Path
        import subprocess
        import sys
        import textwrap
        program = textwrap.dedent("""
            import ctypes as ct
            import importlib.abc
            import json
            from pathlib import Path
            import sys
            import numpy as np
            from cugeo.raster import io, CugeoRasterError, _core

            class NoCuPy(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path=None, target=None):
                    if fullname == 'cupy' or fullname.startswith('cupy.'):
                        raise AssertionError('preflight attempted to import CuPy')

            assert 'cupy' not in sys.modules
            sys.meta_path.insert(0, NoCuPy())
            root = Path('tests/data/tiff_cuda_masks')
            cases = json.loads((root / 'oracles.json').read_text())['cases']
            def pixels(name):
                row = cases[name]
                return np.stack([np.frombuffer(bytes.fromhex(plane), dtype=row['dtype'])
                    .reshape(row['shape'][1:]) for plane in row['pixels_hex']])

            features = _core.capabilities()
            cuda, nvtiff = features['cuda'], features['nvtiff']
            rows = dict(budget=[], cancellation=[], profile=[], host_budget=[])
            def refused(call, code):
                try:
                    call()
                except CugeoRasterError as error:
                    assert error.code == code, (error.code, code)
                else:
                    raise AssertionError('required refusal absent')

            for policy in (False, True):
                with io.open(root / 'all_valid.tif') as reader:
                    options = (dict(policy=io.ReadPolicy(memory_budget_bytes=1<<20))
                        if policy else dict(memory_budget_bytes=1<<20))
                    read = lambda: reader.read(out_shape=(3,1024,1024), **options)
                    if cuda:
                        code = 8 if nvtiff else 2
                        refused(read, code)
                    else:
                        actual = read()
                        expected = pixels('all_valid').repeat(256, axis=1).repeat(256, axis=2)
                        np.testing.assert_array_equal(actual, expected, strict=True)
                        # src/tiff/source_sampling.rs budgets decoded backing and the retained plan.
                        assert actual.nbytes > 1<<20
                        code = 0
                        for shape in (None, (3,8,8)):
                            tight = (dict(policy=io.ReadPolicy(memory_budget_bytes=1))
                                if policy else dict(memory_budget_bytes=1))
                            refused(lambda: reader.read(out_shape=shape, **tight), 8)
                            rows['host_budget'].append(8)
                    rows['budget'].append(code)

            for name in ('all_valid', 'internal_deflate_c3'):
                with io.open(root / (name + '.tif')) as reader:
                    for shape in (None, (3,8,8)):
                        with io.ReadCancellation() as cancel:
                            cancel.cancel()
                            try:
                                reader.read(out_shape=shape, cancellation=cancel, memory_budget_bytes=1<<20)
                            except CugeoRasterError as error:
                                if cuda:
                                    assert error.code == 4
                                else:
                                    assert isinstance(error, io.ReadBatchError)
                                    assert error.receipt.completion is io.ReadBatchCompletion.CANCELLED
                            else:
                                raise AssertionError('cancellation not observed')
                            rows['cancellation'].append(name)
                    if cuda:
                        if name != 'all_valid' or not nvtiff:
                            refused(lambda: reader.read(memory_budget_bytes=1<<20), 2)
                            rows['profile'].append(2)
                    else:
                        np.testing.assert_array_equal(reader.read(memory_budget_bytes=1<<20), pixels(name), strict=True)
                        rows['profile'].append(0)
            assert 'cupy' not in sys.modules
            if cuda:
                driver = ct.CDLL('libcuda.so.1')
                driver.cuCtxGetCurrent.argtypes = [ct.POINTER(ct.c_void_p)]
                context = ct.c_void_p()
                assert driver.cuCtxGetCurrent(ct.byref(context)) == 3 and not context.value
            print(json.dumps(dict(rows=rows, cuda=cuda, nvtiff=nvtiff)))
        """)
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
        report = json.loads(subprocess.check_output(["uv", "run", "--no-project", "--python",
            sys.executable, "python", "-c", program], text=True, env=environment,
            cwd=Path(__file__).resolve().parents[1]))
        code = (8 if report["nvtiff"] else 2) if report["cuda"] else 0
        self.assertEqual(report["rows"]["budget"], [code for _ in (False, True)])
        self.assertEqual(report["rows"]["cancellation"],
                         [name for name in ("all_valid", "internal_deflate_c3") for _ in (None, (3,8,8))])
        self.assertEqual(report["rows"]["profile"],
                         [2] if report["cuda"] and report["nvtiff"] else [2, 2] if report["cuda"] else [0, 0])
        self.assertEqual(report["rows"]["host_budget"], [] if report["cuda"] else
                         [8 for _ in (False, True) for _ in (None, (3,8,8))])


@unittest.skipUnless(os.environ.get("CUGEO_RASTER_RUN_MASKS_CUDA") == "1",
                     "on-demand CUDA mask preflight suite")
class MaskPreflightCuda(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cupy as cp
        cls.cp = cp
        if cp.cuda.runtime.getDeviceCount() == 0:
            raise RuntimeError("requested CUDA preflight suite has no device")
        cp.empty(1)

    def _buffer_refusal(self, function, backing, expected):
        with self.assertRaises(CugeoRasterError) as caught:
            function()
        self.assertEqual(caught.exception.code, 8)
        np.testing.assert_array_equal(self.cp.asnumpy(backing).view("uint8"), expected.view("uint8"))

    def test_query_constructor_receipt_and_exact_budget(self):
        cp = self.cp
        context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
        fixed = bridge.primitive_host_bytes()
        self.assertGreater(fixed, 0)
        raw = np.arange(18).reshape(3, 2, 3)
        validity = np.asarray([[[0,255,255],[255,0,255]],
                               [[255,0,255],[0,255,255]],
                               [[255,255,0],[255,255,0]]], dtype="uint8")
        coverage = np.asarray([[0,255,255],[255,255,0]], dtype="uint8")
        for dtype in ("uint8", "uint16", "float32"):
            for indexes in (None, [1, 2, 3], [3, 1, 3], 2, [2]):
                selected = list(range(3)) if indexes is None else [i-1 for i in
                    ([indexes] if isinstance(indexes, int) else indexes)]
                shape = (2, 3) if isinstance(indexes, int) else (len(selected), 2, 3)
                for mode, fills in ((0, ()), (1, (7,)), (1, (7,19,23)),
                                    (2, (7,)), (2, (7,19,23))):
                    with self.subTest(dtype=dtype,indexes=indexes,mode=mode,fills=fills), cp.cuda.Stream(non_blocking=True) as stream:
                        source = cp.asarray(raw, dtype=dtype)
                        masks = cp.asarray(validity[selected]) if mode == 1 else None
                        cover = cp.asarray(coverage) if mode == 2 else None
                        backing = cp.full(tuple(2*v for v in shape),93,dtype=dtype)
                        output = backing[tuple(slice(None,None,2) for _ in shape)]
                        arrays = [(source,bridge._descriptor(source,writable=False)[0]),
                                  (output,bridge._descriptor(output,writable=True)[0])]
                        for array in (masks,cover):
                            if array is not None:
                                arrays.append((array,bridge._descriptor(array,writable=False)[0]))
                        retained = bridge._options(context,stream,arrays,1<<28).retained_device_bytes
                        query = lambda budget: bridge.finish_host_bytes(source,masks,cover,output,
                            indexes=indexes,fills=fills,mode=mode,retained_device_bytes=retained,
                            memory_budget_bytes=budget)
                        charge = query(1<<28)
                        self.assertGreater(charge,fixed)
                        exact = retained+charge
                        self.assertEqual(query(exact),charge)
                        canary = np.full(backing.shape,93,dtype=dtype)
                        self._buffer_refusal(lambda:query(exact-1),backing,canary)
                        enqueue = lambda budget: bridge.finish_pixels(source,masks,cover,output,
                            indexes=indexes,fills=fills,mode=mode,stream=stream,context=context,
                            memory_budget_bytes=budget)
                        self._buffer_refusal(lambda:enqueue(exact-1),backing,canary)
                        execution = enqueue(exact)
                        try:
                            self.assertEqual(execution.explain()["retained_host_bytes"],charge)
                            execution.wait()
                            want = raw[selected].astype(dtype)
                            for position, band in enumerate(selected):
                                fill = fills[0 if len(fills)==1 else band] if fills else None
                                if mode == 1:
                                    want[position][validity[band]==0] = fill
                                elif mode == 2:
                                    want[position][coverage==0] = fill
                            canary[tuple(slice(None,None,2) for _ in shape)] = want.reshape(shape)
                            np.testing.assert_array_equal(cp.asnumpy(backing).view("uint8"),canary.view("uint8"))
                        finally:
                            execution.close()

    def test_larger_actual_record_charge_refuses_before_first_write(self):
        cp = self.cp
        context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
        with cp.cuda.Stream(non_blocking=True) as stream:
            source = cp.arange(18,dtype="uint16").reshape(3,2,3)
            small = cp.empty((2,3),dtype="uint16")
            charge = bridge.finish_host_bytes(source,None,None,small,indexes=1,
                retained_device_bytes=source.data.mem.size+small.data.mem.size,memory_budget_bytes=1<<28)
            indexes = [3,1,3,2,1]
            backing = cp.full((10,4,6),93,dtype="uint16")
            output = backing[::2,::2,::2]
            retained = source.data.mem.size+backing.data.mem.size
            larger = bridge.finish_host_bytes(source,None,None,output,indexes=indexes,
                retained_device_bytes=retained,memory_budget_bytes=1<<28)
            self.assertGreater(larger,charge)
            self._buffer_refusal(lambda:bridge.finish_pixels(source,None,None,output,indexes=indexes,
                stream=stream,context=context,memory_budget_bytes=retained+charge),backing,
                np.full(backing.shape,93,dtype="uint16"))

    def test_retained_native_storage_resources_and_complete_record_budget(self):
        import json
        from pathlib import Path
        import weakref
        import gc
        from cugeo.raster import io
        corpus = Path(__file__).resolve().parents[1] / "tests/data/dataset_masks"
        oracle = json.loads((corpus / "oracles.json").read_text())
        cp = self.cp
        context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
        control_bytes = bridge.storage_resource_host_bytes(1)
        self.assertGreater(control_bytes, 0)
        for stream in (0, 1, 2, cp.cuda.Stream(non_blocking=True)):
            value = getattr(stream, "ptr", stream)
            for name in ("internal_uncompressed", "internal_lsb", "shared_sidecar", "per_band_sidecar"):
                row = oracle[name]
                for band in range(row["shape"][0]):
                    with self.subTest(source=name, band=band, stream=value), cp.cuda.ExternalStream(value):
                        reader = io.open(corpus / (name + ".tif"))
                        geometry = bridge._read_geometry.request(RasterWindow(0, 0, 4, 4),
                            reader.metadata.images[0], None, boundless=False, fill_value=None)
                        plan = bridge._MaskPlan(reader._source._source, 0, geometry,
                            memory_budget_bytes=1 << 20)
                        reader.close()
                        self.assertIn(plan.admit_source(band), (2, 3))
                        backing = cp.full((8, 8), 93, dtype="uint8")
                        output = backing[::2, ::2]
                        need = plan.storage_requirements(band, output,
                            retained_device_bytes=backing.data.mem.size,
                            memory_budget_bytes=1 << 20)
                        raw_device = cp.empty(need.device_bytes, dtype="uint8")
                        raw_pinned = cp.cuda.alloc_pinned_memory(need.pinned_bytes)
                        device_extent = raw_device.data.mem.size
                        pinned_extent = raw_pinned.mem.size
                        bind = lambda data, pinned, budget: bridge._preallocated_storage_resource(
                            data, pinned=pinned, context=context, device_ordinal=cp.cuda.runtime.getDevice(),
                            record_capacity=1, memory_budget_bytes=budget)
                        self._buffer_refusal(lambda: bind(raw_device, False,
                            device_extent + control_bytes - 1), backing, np.full((8, 8), 93, dtype="uint8"))
                        device = bind(raw_device, False, device_extent + control_bytes)
                        pinned = bind(raw_pinned, True, pinned_extent + control_bytes)
                        device_owner = weakref.ref(raw_device)
                        del raw_device, raw_pinned
                        gc.collect()
                        exact = (backing.data.mem.size + device_extent + pinned_extent
                            + need.retained_host_bytes + 2 * control_bytes)
                        enqueue = lambda budget: plan.enqueue_storage(band, output,
                            device_resource=device, pinned_resource=pinned, stream=stream,
                            context=context, memory_budget_bytes=budget)
                        self._buffer_refusal(lambda: enqueue(exact - 1), backing,
                            np.full((8, 8), 93, dtype="uint8"))
                        self.assertEqual(device.info().allocation_requests, 0)
                        self.assertEqual(pinned.info().allocation_requests, 0)
                        execution = enqueue(exact)
                        plan.close()
                        for resource in (device, pinned):
                            with self.assertRaises(CugeoRasterError) as caught:
                                resource.close()
                            self.assertEqual(caught.exception.code, 3)
                        self.assertIsNotNone(device_owner())
                        execution.wait()
                        facts = execution.explain()
                        self.assertEqual(facts["retained_host_bytes"], need.retained_host_bytes + 2 * control_bytes)
                        self.assertEqual(facts["storage_resource_control_bytes"], 2 * control_bytes)
                        self.assertEqual(facts["retained_device_bytes"], backing.data.mem.size + device_extent)
                        self.assertEqual(facts["retained_pinned_host_bytes"], pinned_extent)
                        expected = np.full((8, 8), 93, dtype="uint8")
                        expected[::2, ::2] = np.asarray(row["band_masks"][band], dtype="uint8")
                        np.testing.assert_array_equal(cp.asnumpy(backing), expected)
                        execution.close()
                        device.close()
                        pinned.close()
                        gc.collect()
                        self.assertIsNone(device_owner())
                        device.close()
                        pinned.close()

    def test_public_bip_preallocated_refuses_early_close_and_retains_owner(self):
        import json
        from pathlib import Path
        import weakref
        import gc
        from cugeo.raster import io
        from cugeo.raster.cuda import CudaLayoutCopy, MemoryResource
        cp = self.cp
        context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
        corpus = Path(__file__).resolve().parents[1] / "tests/data/dataset_masks"
        oracle = json.loads((corpus / "oracles.json").read_text())["internal_uncompressed"]
        with cp.cuda.Stream(non_blocking=True) as stream:
            reader = io.open(corpus / "internal_uncompressed.tif")
            geometry = bridge._read_geometry.request(RasterWindow(0, 0, 4, 4),
                reader.metadata.images[0], None, boundless=False, fill_value=None)
            plan = bridge._MaskPlan(reader._source._source, 0, geometry,
                memory_budget_bytes=1 << 20)
            reader.close()
            output = cp.full((4, 4), 93, dtype="uint8")
            need = plan.storage_requirements(0, output,
                retained_device_bytes=output.data.mem.size, memory_budget_bytes=1 << 20)
            with CudaLayoutCopy((1, 1, need.device_bytes), np.uint8, context=context) as layout:
                allocation = layout.allocate_bip(row_pitch_alignment_bytes=1,
                    capacity_bytes=need.device_bytes)
            device_extent = allocation.info.capacity_bytes
            with self.assertRaises(ValueError):
                MemoryResource.preallocated(allocation, record_capacity=0, alignment_bytes=1)
            device = MemoryResource.preallocated(allocation, record_capacity=1, alignment_bytes=1)
            self.assertEqual(device.info().residency, "cuda-device")
            self.assertEqual(device._preallocated_extent_bytes, device_extent)
            with self.assertRaises(CugeoRasterError) as caught:
                allocation.close()
            self.assertEqual(caught.exception.code, 1)
            allocation_owner = weakref.ref(allocation)
            del allocation
            gc.collect()
            self.assertIsNotNone(allocation_owner())
            raw_pinned = cp.cuda.alloc_pinned_memory(need.pinned_bytes)
            pinned_extent = raw_pinned.mem.size
            controls = 2 * bridge.storage_resource_host_bytes(1)
            pinned = bridge._preallocated_storage_resource(raw_pinned, pinned=True,
                context=context, device_ordinal=cp.cuda.runtime.getDevice(), record_capacity=1,
                memory_budget_bytes=pinned_extent + controls // 2)
            del raw_pinned
            exact = output.data.mem.size + device_extent + pinned_extent + need.retained_host_bytes + controls
            execution = plan.enqueue_storage(0, output, device_resource=device,
                pinned_resource=pinned, stream=stream, context=context, memory_budget_bytes=exact)
            plan.close()
            with self.assertRaises(CugeoRasterError) as caught:
                device.close()
            self.assertEqual(caught.exception.code, 3)
            execution.wait()
            np.testing.assert_array_equal(cp.asnumpy(output), np.asarray(oracle["band_masks"][0], dtype="uint8"))
            execution.close()
            device.close()
            pinned.close()
            gc.collect()
            self.assertIsNone(allocation_owner())


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes
import json
import pathlib
import unittest
from unittest import mock

from tools.cugeo_proj_dev.evidence import shape_baseline, shape_corpus, shape_timing


ROOT = pathlib.Path(__file__).resolve().parents[1]


class TestGateDecision(unittest.TestCase):
    def test_median_ratio_at_limit_passes(self):
        decision = shape_timing.gate_decision([1.0, 1.0, 1.0], [1.05, 1.05, 1.05])
        self.assertTrue(decision["passed"])
        self.assertAlmostEqual(decision["median_ratio"], 1.05)

    def test_median_ratio_above_limit_fails(self):
        decision = shape_timing.gate_decision([1.0, 1.0, 1.0], [1.06, 1.06, 1.06])
        self.assertFalse(decision["passed"])

    def test_tail_ratio_does_not_gate(self):
        baseline = [1.0] * 21
        candidate = [1.0] * 20 + [10.0]
        decision = shape_timing.gate_decision(baseline, candidate)
        self.assertTrue(decision["passed"])
        self.assertGreater(decision["p97_5_ratio_reported_only"], 1.05)

    def test_unpaired_samples_are_rejected(self):
        with self.assertRaises(shape_corpus.ShapeBaselineError):
            shape_timing.gate_decision([1.0], [1.0, 1.0])


class TestPairedSamples(unittest.TestCase):
    def test_launch_order_alternates(self):
        order = []

        def run(name):
            def call():
                order.append(name)
                return 1.0

            return call

        baseline, candidate = shape_timing.paired_samples(
            run("a"), run("b"), warmups=2, samples=3
        )
        self.assertEqual(order, ["a", "b", "b", "a", "a", "b", "b", "a", "a", "b"])
        self.assertEqual(len(baseline), 3)
        self.assertEqual(len(candidate), 3)

    def test_warmups_are_recorded_by_side(self):
        values = {"a": iter([1.0, 3.0, 5.0]), "b": iter([2.0, 4.0, 6.0])}
        warmups = []
        baseline, candidate = shape_timing.paired_samples(
            lambda: next(values["a"]),
            lambda: next(values["b"]),
            warmups=2,
            samples=1,
            warmup_record=warmups,
        )
        self.assertEqual(warmups, [(1.0, 2.0), (3.0, 4.0)])
        self.assertEqual((baseline, candidate), ([5.0], [6.0]))

    def test_paired_ratio_quantiles_follow_the_pairs(self):
        baseline = [1.0, 2.0, 4.0, 8.0]
        candidate = [2.0, 2.0, 2.0, 2.0]
        quantiles = shape_timing._paired_ratio_quantiles(baseline, candidate)
        self.assertEqual(quantiles["p2_5"], 0.25)
        self.assertEqual(quantiles["p97_5"], 2.0)


class _FakeReadyTimer:
    """Device-ready timer whose chunk lasts ``repeats * per_call_ms``."""

    def __init__(self, per_call_ms):
        self.per_call_ms = per_call_ms
        self.runners = []
        self.repeats = 1
        self.spin_ms = 0.0
        self.spin_extensions = 0
        self.host_enqueue_ms = []

    def configure(self, repeats, spin_ms):
        self.repeats = repeats
        self.spin_ms = spin_ms

    def _sample(self):
        return self()

    def __call__(self):
        self.host_enqueue_ms.append(0.0)
        return self.repeats * self.per_call_ms


class TestDeviceReadyCalibration(unittest.TestCase):
    def test_a_chunk_exactly_at_the_target_selects_its_repeat(self):
        timers = (_FakeReadyTimer(0.125), _FakeReadyTimer(0.125))
        calibration = shape_timing.calibrate_device_ready(timers, target_ms=0.5, maximum=256)
        self.assertEqual(calibration["repeats"], 4)
        self.assertEqual(calibration["attempts"][-1]["faster_median_chunk_ms"], 0.5)

    def test_selects_the_first_power_of_two_reaching_the_target(self):
        timers = (_FakeReadyTimer(0.03), _FakeReadyTimer(0.05))
        calibration = shape_timing.calibrate_device_ready(timers, target_ms=0.5, maximum=256)
        self.assertEqual(calibration["repeats"], 32)
        self.assertEqual([attempt["repeats"] for attempt in calibration["attempts"]], [1, 2, 4, 8, 16, 32])

    def test_unresolved_chunks_fail_at_the_maximum(self):
        timers = (_FakeReadyTimer(0.0001), _FakeReadyTimer(0.0001))
        with self.assertRaises(shape_corpus.ShapeBaselineError):
            shape_timing.calibrate_device_ready(timers, target_ms=0.5, maximum=8)


class _Execution:
    def wait(self):
        return ()

    def close(self):
        pass


class _Runner:
    def enqueue(self, device, *, validity, stream):
        return _Execution()


class _FakeCuda:
    """Host-side stand-in for CuPy whose spin reports done from ``spin_done`` in order."""

    uint64 = int

    def __init__(self, spin_done):
        self.spin_done = iter(spin_done)
        self.spin_ns = []
        fake = self

        class Event:
            def __init__(self, disable_timing=False):
                self.disable_timing = disable_timing

            def record(self, stream):
                pass

            def synchronize(self):
                pass

            @property
            def done(self):
                assert self.disable_timing
                return next(fake.spin_done)

        class Cuda:
            pass

        self.cuda = Cuda()
        self.cuda.Event = Event
        self.cuda.get_elapsed_time = lambda start, stop: 1.0

    def RawKernel(self, source, name):
        return lambda grid, block, args, stream: self.spin_ns.append(args[0])


_GATE_SOURCE = r"""
extern "C" __global__ void shape_baseline_test_gate(unsigned long long flags, unsigned long long timeout_ns) {
  volatile int* flag = reinterpret_cast<volatile int*>(flags);
  unsigned long long start, now;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
  do {
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    if (now - start >= timeout_ns) { flag[1] = 1; return; }
  } while (flag[0] == 0);
}
"""


class _GatedCuda:
    """CuPy whose second and later spins wait behind a gate in mapped host memory.

    ``gate[0]`` releases the gate; the device sets ``gate[1]`` when the gate
    gave up after 30 s instead.
    """

    def __init__(self, cp, test):
        self.cp = cp
        pointer = cp.cuda.runtime.hostAlloc(8, cp.cuda.runtime.hostAllocMapped)
        test.addCleanup(cp.cuda.runtime.freeHost, pointer)
        self.gate = (ctypes.c_int * 2).from_address(pointer)
        self.gate[0] = self.gate[1] = 0
        self.pointer = pointer
        self.spin_ns = []
        self._gate = cp.RawKernel(_GATE_SOURCE, "shape_baseline_test_gate")

    def __getattr__(self, name):
        return getattr(self.cp, name)

    def RawKernel(self, source, name):
        spin = self.cp.RawKernel(source, name)

        def launch(grid, block, args, stream):
            if self.spin_ns:
                self._gate((1,), (1,), (self.cp.uint64(self.pointer), self.cp.uint64(30_000_000_000)), stream=stream)
            self.spin_ns.append(int(args[0]))
            spin(grid, block, args, stream=stream)

        return launch


class _SyncingRunner:
    """Runner whose enqueue completes the stream, so every spin ends before the query."""

    def enqueue(self, device, *, validity, stream):
        stream.synchronize()
        return _Execution()


class _GatedRunner(_SyncingRunner):
    """Completes the first spin before the query; holds the second behind the gate until ``wait``."""

    def __init__(self, cp):
        self.cp = cp
        self.calls = 0

    def enqueue(self, device, *, validity, stream):
        self.calls += 1
        if self.calls == 1:
            return super().enqueue(device, validity=validity, stream=stream)
        gate = self.cp.gate

        class Release(_Execution):
            def wait(self):
                gate[0] = 1
                return ()

        return Release()


def _ready_timer(cp, stream, runner, spin_ms):
    timer = shape_timing.DeviceReadyTimer(None, None, {}, stream, cp, validity=False)
    timer.runners = [runner]
    timer.configure(1, spin_ms)
    return timer


class TestDeviceReadySpinHostFake(unittest.TestCase):
    """Spin rejection against a host-side fake stream; runs on every host."""

    def test_an_early_ending_spin_is_rejected_and_retried_doubled(self):
        cp = _FakeCuda([True, False])
        timer = _ready_timer(cp, None, _Runner(), 1.0)
        self.assertEqual(timer(), 1.0)
        self.assertEqual(cp.spin_ns, [1_000_000, 2_000_000])
        self.assertEqual((timer.spin_extensions, timer.spin_ms), (1, 2.0))
        self.assertEqual(len(timer.host_enqueue_ms), 2)

    def test_a_spin_that_always_ends_early_raises(self):
        cp = _FakeCuda([True] * shape_timing.SPIN_RETRIES)
        timer = _ready_timer(cp, None, _Runner(), 1.0)
        with self.assertRaises(shape_corpus.ShapeBaselineError):
            timer()
        self.assertEqual(timer.spin_extensions, shape_timing.SPIN_RETRIES)


class TestDeviceReadySpinCuda(unittest.TestCase):
    """Spin rejection on a real CUDA stream; skipped without CuPy and a CUDA device.

    Completion order comes from stream synchronization and a device gate,
    not from host timing.
    """

    def setUp(self):
        try:
            import cupy as cp
        except ImportError:
            self.skipTest("CuPy is unavailable")
        try:
            cp.cuda.Device().use()
            cp.cuda.runtime.free(0)
        except Exception as error:
            self.skipTest(f"CUDA device is unavailable: {error}")
        self.cp = cp
        self.stream = cp.cuda.Stream(non_blocking=True)

    def test_an_early_ending_spin_is_rejected_and_retried_doubled(self):
        self._retry_once(_GatedCuda(self.cp, self))

    def test_the_gate_starts_closed_on_reused_host_memory(self):
        host_alloc = self.cp.cuda.runtime.hostAlloc

        def poisoned(size, flags):
            pointer = host_alloc(size, flags)
            ctypes.memset(pointer, 0x01, size)
            return pointer

        with mock.patch.object(self.cp.cuda.runtime, "hostAlloc", poisoned):
            cp = _GatedCuda(self.cp, self)
        self.assertEqual(list(cp.gate), [0, 0])
        self._retry_once(cp)

    def _retry_once(self, cp):
        timer = _ready_timer(cp, self.stream, _GatedRunner(cp), 5.0)
        self.assertGreaterEqual(timer(), 0.0)
        self.stream.synchronize()
        self.assertEqual(cp.spin_ns, [5_000_000, 10_000_000])
        self.assertEqual((timer.spin_extensions, timer.spin_ms), (1, 10.0))
        self.assertEqual(cp.gate[1], 0, "the gate timed out before its release")

    def test_a_spin_that_always_ends_before_the_query_raises(self):
        timer = _ready_timer(self.cp, self.stream, _SyncingRunner(), 5.0)
        with self.assertRaises(shape_corpus.ShapeBaselineError):
            timer()
        self.assertEqual(timer.spin_extensions, shape_timing.SPIN_RETRIES)


class TestTimedAttempt(unittest.TestCase):
    def test_a_single_repeat_records_spin_diagnostics(self):
        timers = (_FakeReadyTimer(0.25), _FakeReadyTimer(0.25))
        for timer in timers:
            timer.configure(1, 3.0)
            timer.spin_extensions = 2
        decision = shape_timing.timed_attempt(timers, warmup_pairs=1, samples_count=3, ready_repeats=1)
        self.assertEqual(decision["normalized_by_repeats"], 1)
        self.assertEqual(decision["host_enqueue_ms"], {"baseline": [0.0] * 4, "candidate": [0.0] * 4})
        self.assertEqual(decision["spin_extensions"], [2, 2])
        self.assertEqual(decision["final_spin_ms"], [3.0, 3.0])
        self.assertEqual([timer.host_enqueue_ms for timer in timers], [[], []])

    def test_samples_are_divided_by_the_repeats(self):
        timers = (_FakeReadyTimer(0.25), _FakeReadyTimer(0.5))
        for timer in timers:
            timer.configure(4, 3.0)
        decision = shape_timing.timed_attempt(timers, warmup_pairs=0, samples_count=2, ready_repeats=4)
        self.assertEqual((decision["baseline_raw_ms"], decision["candidate_raw_ms"]), ([0.25] * 2, [0.5] * 2))

    def test_timers_without_calibration_record_no_spin(self):
        decision = shape_timing.timed_attempt(
            (lambda: 1.0, lambda: 1.0), warmup_pairs=0, samples_count=1, ready_repeats=None
        )
        self.assertNotIn("host_enqueue_ms", decision)
        self.assertNotIn("normalized_by_repeats", decision)


class TestPlanning(unittest.TestCase):
    def test_planning_runs_with_the_requested_validity(self):
        for validity in (False, True):
            with mock.patch.object(shape_timing, "Runner") as runner, mock.patch.object(
                shape_timing, "_run_once"
            ) as run_once:
                shape_timing._planning_timer(None, None, {}, None, validity=validity)()
            self.assertEqual(run_once.call_args.kwargs["validity"], validity)
            runner.return_value.transformer.close.assert_called_once_with()

    def test_planning_boundary_distinguishes_validity(self):
        without = shape_timing.boundary_label(shape_timing.TimingPlan(boundary="planning", rows=1024))
        with_validity = shape_timing.boundary_label(
            shape_timing.TimingPlan(boundary="planning", rows=1024, validity=True)
        )
        self.assertEqual(without, "planning-wall-construct-first-execution-1024")
        self.assertEqual(with_validity, "planning-wall-construct-first-execution-1024-validity")

    def test_unknown_boundary_has_no_label(self):
        with self.assertRaises(shape_corpus.ShapeBaselineError):
            shape_timing.boundary_label(shape_timing.TimingPlan(boundary="kernel"))


class TestTimeOptions(unittest.TestCase):
    def test_boundaries_rows_and_pairs_parse(self):
        args = shape_baseline.build_parser().parse_args(
            ["time", "--rows", "1024", "--rows", "1048576", "--boundary", "device-ready",
             "--boundary", "caller", "--validity", "--warmup-pairs", "20", "--sample-pairs", "102"]
        )
        self.assertEqual(args.rows, [1024, 1048576])
        self.assertEqual(args.boundary, ["device-ready", "caller"])
        self.assertTrue(args.validity)
        self.assertEqual((args.warmup_pairs, args.sample_pairs), (20, 102))

    def test_unknown_boundary_is_rejected(self):
        with self.assertRaises(SystemExit):
            shape_baseline.build_parser().parse_args(["time", "--boundary", "kernel"])


class TestCompareRecords(unittest.TestCase):
    def _record(self, shape_id, output):
        return {"shape": {"id": shape_id}, "output_sha256": {"contiguous": output}}

    def test_identical_records_have_no_differences(self):
        record = {"shapes": [self._record("a", "1")]}
        self.assertEqual(shape_baseline.compare_records(record, record), [])

    def test_changed_output_and_missing_shape_are_reported(self):
        baseline = {"shapes": [self._record("a", "1"), self._record("b", "2")]}
        candidate = {"shapes": [self._record("a", "3")]}
        differences = shape_baseline.compare_records(baseline, candidate)
        self.assertEqual(
            [(item["shape"], item["field"]) for item in differences],
            [("a", "output_sha256"), ("b", "shape")],
        )

    def test_proj_identity_difference_is_reported_alone(self):
        baseline = {
            "side": {"proj_version": "9.4.0", "proj_database_version": "v11.004"},
            "shapes": [self._record("a", "1")],
        }
        candidate = {
            "side": {"proj_version": "9.8.1", "proj_database_version": "v11.004"},
            "shapes": [self._record("a", "2")],
        }
        differences = shape_baseline.compare_records(baseline, candidate)
        self.assertEqual([(item["shape"], item["field"]) for item in differences], [(None, "proj")])


class TestShapeInventory(unittest.TestCase):
    def test_crs_code_keeps_proj_strings(self):
        self.assertEqual(shape_corpus._crs_code("EPSG:4614 promoted to 3D"), "EPSG:4614")
        proj = "+proj=moll +lon_0=0 +R=6371007.180918474 +units=m +type=crs"
        self.assertEqual(shape_corpus._crs_code(proj), proj)

    def test_every_projection_profile_direction_has_a_shape(self):
        registry = json.loads((ROOT / "registry/operations.json").read_text())
        shapes = shape_corpus.projection_shapes(registry)
        expected = {
            (profile["id"], direction)
            for operation in registry["operations"]
            for profile in operation["profiles"]
            for direction in profile.get("directions", [])
        }
        self.assertEqual({(shape.profile, shape.direction) for shape in shapes}, expected)
        self.assertEqual(len({shape.id for shape in shapes}), len(shapes))


if __name__ == "__main__":
    unittest.main()

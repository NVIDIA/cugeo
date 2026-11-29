# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Paired baseline and candidate timing of one shape and its median-ratio gate."""

from __future__ import annotations

import dataclasses
import statistics
import time
from typing import Any, Callable, Sequence

from .shape_corpus import Shape, ShapeBaselineError, _input_digest, build_inputs
from .shape_execution import Runner, Side, _device_inputs, _run_once

TIMING_ROWS = 1 << 20
MEDIAN_RATIO_LIMIT = 1.05
WARMUP_PAIRS = 5
SAMPLE_PAIRS = 21
RETRY_SAMPLE_PAIRS = 51
HOST_TIMING_ROWS = 1 << 16
BOUNDARIES = ("adapter", "device-ready", "caller", "planning")
DEVICE_READY_TARGET_MS = 0.5
DEVICE_READY_MAX_REPEAT = 256
CALIBRATION_CHUNKS = 5
SPIN_MARGIN_MS = 0.5
SPIN_RETRIES = 6


def gate_decision(baseline_ms: Sequence[float], candidate_ms: Sequence[float]) -> dict[str, Any]:
    """Apply the median-ratio gate to paired samples."""

    if len(baseline_ms) != len(candidate_ms) or not baseline_ms:
        raise ShapeBaselineError("paired samples must be nonempty and equal in length")
    baseline_median = statistics.median(baseline_ms)
    candidate_median = statistics.median(candidate_ms)
    ratio = candidate_median / baseline_median if baseline_median > 0 else float("inf")
    ordered_b = sorted(baseline_ms)
    ordered_c = sorted(candidate_ms)
    index = min(len(ordered_b) - 1, int(0.975 * len(ordered_b)))
    tail = ordered_c[index] / ordered_b[index] if ordered_b[index] > 0 else float("inf")
    return {
        "pairs": len(baseline_ms),
        "baseline_median_ms": baseline_median,
        "candidate_median_ms": candidate_median,
        "median_ratio": ratio,
        "p97_5_ratio_reported_only": tail,
        "passed": ratio <= MEDIAN_RATIO_LIMIT,
    }


def paired_samples(
    run_baseline: Callable[[], float],
    run_candidate: Callable[[], float],
    *,
    warmups: int,
    samples: int,
    warmup_record: list[tuple[float, float]] | None = None,
) -> tuple[list[float], list[float]]:
    """Interleave paired runs, alternating which side runs first.

    Warmup timings are discarded unless ``warmup_record`` collects them as
    ``(baseline_ms, candidate_ms)`` pairs.
    """

    for index in range(warmups):
        if index % 2 == 0:
            pair = (run_baseline(), run_candidate())
        else:
            candidate_ms = run_candidate()
            pair = (run_baseline(), candidate_ms)
        if warmup_record is not None:
            warmup_record.append(pair)
    baseline: list[float] = []
    candidate: list[float] = []
    for index in range(samples):
        if index % 2 == 0:
            baseline.append(run_baseline())
            candidate.append(run_candidate())
        else:
            candidate.append(run_candidate())
            baseline.append(run_baseline())
    return baseline, candidate


def _device_timer(
    runner: Runner, device: dict[str, Any], stream: Any, cp: Any, *, validity: bool = False
) -> Callable[[], float]:
    start = cp.cuda.Event()
    stop = cp.cuda.Event()

    def run() -> float:
        start.record(stream)
        execution = runner.enqueue(device, validity=validity, stream=stream)
        stop.record(stream)
        execution.wait()
        execution.close()
        stop.synchronize()
        return cp.cuda.get_elapsed_time(start, stop)

    return run


_SPIN_SOURCE = r"""
extern "C" __global__ void shape_baseline_spin(unsigned long long nanoseconds) {
  unsigned long long start, now;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
  do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now)); } while (now - start < nanoseconds);
}
"""


class DeviceReadyTimer:
    """Time ``repeats`` enqueues that the device runs back to back.

    A spin kernel holds the stream while the host enqueues, so the event
    interval contains device work and device-side launch gaps only. Each repeat
    uses its own runner because one workspace admits one outstanding execution.
    A sample whose spin ended before the host finished enqueueing is discarded
    and repeated with a doubled spin; ``spin_extensions`` counts the discards.
    """

    def __init__(
        self, side: Side, shape: Shape, device: dict[str, Any], stream: Any, cp: Any, *, validity: bool
    ) -> None:
        self.side, self.shape, self.device, self.stream, self.cp = side, shape, device, stream, cp
        self.validity = validity
        self.runners: list[Runner] = []
        self.repeats = 1
        self.spin_ms = SPIN_MARGIN_MS
        self.host_enqueue_ms: list[float] = []
        self.spin_extensions = 0
        self._spin = cp.RawKernel(_SPIN_SOURCE, "shape_baseline_spin")
        self._start = cp.cuda.Event()
        self._stop = cp.cuda.Event()
        self._spun = cp.cuda.Event(disable_timing=True)

    def configure(self, repeats: int, spin_ms: float) -> None:
        while len(self.runners) < repeats:
            self.runners.append(Runner(self.side, self.shape))
        self.repeats = repeats
        self.spin_ms = spin_ms
        self.spin_extensions = 0

    def __call__(self) -> float:
        for _ in range(SPIN_RETRIES):
            elapsed = self._sample()
            if elapsed is not None:
                return elapsed
            self.spin_ms *= 2.0
            self.spin_extensions += 1
        raise ShapeBaselineError(
            f"host enqueue of {self.repeats} repeats outran a {self.spin_ms:.3f} ms spin"
        )

    def _sample(self) -> float | None:
        """Return the event interval, or ``None`` when the spin ended before the last enqueue."""

        nanoseconds = int(self.spin_ms * 1.0e6)
        self._spin((1,), (1,), (self.cp.uint64(nanoseconds),), stream=self.stream)
        self._spun.record(self.stream)
        self._start.record(self.stream)
        started = time.perf_counter_ns()
        executions = [
            runner.enqueue(self.device, validity=self.validity, stream=self.stream)
            for runner in self.runners[: self.repeats]
        ]
        self._stop.record(self.stream)
        self.host_enqueue_ms.append((time.perf_counter_ns() - started) / 1.0e6)
        outran = self._spun.done
        for execution in executions:
            execution.wait()
            execution.close()
        self._stop.synchronize()
        return None if outran else self.cp.cuda.get_elapsed_time(self._start, self._stop)


def calibrate_device_ready(
    timers: tuple[DeviceReadyTimer, DeviceReadyTimer], *, target_ms: float, maximum: int
) -> dict[str, Any]:
    """Pick the shared power-of-two repeat whose faster median chunk reaches ``target_ms``.

    Every attempted repeat, its spin and its chunk intervals are retained. A
    repeat count above ``maximum`` raises instead of publishing unresolved
    timings.
    """

    attempts = []
    repeats = 1
    while repeats <= maximum:
        for timer in timers:
            timer.configure(repeats, SPIN_MARGIN_MS)
            for runner in timer.runners[:repeats]:
                _run_once(runner, timer.device, validity=timer.validity, stream=timer.stream)
        host_ms = max(_measure_host_enqueue(timer) for timer in timers for _ in range(2))
        spin_ms = 2.0 * host_ms + SPIN_MARGIN_MS
        chunks: list[list[float]] = [[], []]
        for index in range(CALIBRATION_CHUNKS):
            for side_index in ((0, 1) if index % 2 == 0 else (1, 0)):
                timers[side_index].configure(repeats, spin_ms)
                chunks[side_index].append(timers[side_index]())
        faster = min(statistics.median(chunks[0]), statistics.median(chunks[1]))
        attempts.append(
            {
                "repeats": repeats,
                "spin_ms": spin_ms,
                "host_enqueue_ms": host_ms,
                "baseline_chunk_ms": chunks[0],
                "candidate_chunk_ms": chunks[1],
                "faster_median_chunk_ms": faster,
            }
        )
        if faster >= target_ms:
            return {"repeats": repeats, "spin_ms": spin_ms, "target_ms": target_ms, "attempts": attempts}
        repeats *= 2
    raise ShapeBaselineError(
        f"device-ready chunks stay below {target_ms} ms at the maximum repeat {maximum}: {attempts}"
    )


def _measure_host_enqueue(timer: DeviceReadyTimer) -> float:
    """Return the host milliseconds to enqueue the configured repeats while the device spins."""

    timer.configure(timer.repeats, 50.0)
    timer.host_enqueue_ms.clear()
    timer._sample()
    return timer.host_enqueue_ms[-1]


def _caller_timer(
    runner: Runner, host: dict[str, Any], stream: Any, cp: Any, *, validity: bool
) -> Callable[[], float]:
    """Wall time of host-to-device copies, the adapter transform, and device-to-host copies.

    Only the arrays the shape's enqueue reads are copied.
    """

    keys = ["x", "y"]
    if runner.shape.kind != "projection" and not (
        runner.shape.kind == "geocentric" and runner.shape.source not in ("EPSG:4979", "EPSG:4978")
    ):
        keys.append("z")
    if runner.shape.option("epoch_mode") == "per-row":
        keys.append("epoch")
    if validity:
        keys.append("valid")

    def run() -> float:
        started = time.perf_counter_ns()
        with stream:
            device = {key: cp.asarray(host[key]) for key in keys}
        execution = runner.enqueue(device, validity=validity, stream=stream)
        try:
            result = execution.wait()
            with stream:
                for value in result:
                    if isinstance(value, cp.ndarray):
                        value.get(stream=stream)
            stream.synchronize()
        finally:
            execution.close()
        return (time.perf_counter_ns() - started) / 1.0e6

    return run


def _planning_timer(
    side: Side, shape: Shape, device: dict[str, Any], stream: Any, *, validity: bool
) -> Callable[[], float]:
    """Wall time to construct a transformer and complete its first device execution."""

    def run() -> float:
        started = time.perf_counter_ns()
        runner = Runner(side, shape)
        try:
            _run_once(runner, device, validity=validity, stream=stream)
        finally:
            runner.transformer.close()
        return (time.perf_counter_ns() - started) / 1.0e6

    return run


def _host_timer(runner: Runner, host: dict[str, Any]) -> Callable[[], float]:
    def run() -> float:
        started = time.perf_counter_ns()
        runner.host_transform(host)
        return (time.perf_counter_ns() - started) / 1.0e6

    return run


@dataclasses.dataclass(frozen=True)
class TimingPlan:
    """One timed boundary at one row count, with its pair counts."""

    boundary: str = "adapter"
    rows: int = TIMING_ROWS
    validity: bool = False
    warmup_pairs: int = WARMUP_PAIRS
    sample_pairs: int = SAMPLE_PAIRS
    retry: bool = True


def _paired_ratio_quantiles(baseline_ms: Sequence[float], candidate_ms: Sequence[float]) -> dict[str, float]:
    ratios = sorted(c / b for b, c in zip(baseline_ms, candidate_ms) if b > 0)
    if not ratios:
        return {}

    def quantile(fraction: float) -> float:
        return ratios[min(len(ratios) - 1, int(fraction * len(ratios)))]

    return {"p2_5": quantile(0.025), "p25": quantile(0.25), "p50": quantile(0.5), "p75": quantile(0.75), "p97_5": quantile(0.975)}


_BOUNDARY_LABELS = {
    "adapter": "python-adapter-cuda-events",
    "device-ready": "device-ready-cuda-events",
    "caller": "caller-wall-h2d-transform-d2h",
    "planning": "planning-wall-construct-first-execution",
}


def boundary_label(plan: TimingPlan) -> str:
    """Name the measured boundary, row count and validity of a device timing plan."""

    if plan.boundary not in _BOUNDARY_LABELS:
        raise ShapeBaselineError(f"unknown boundary {plan.boundary}")
    return f"{_BOUNDARY_LABELS[plan.boundary]}-{plan.rows}{'-validity' if plan.validity else ''}"


def timed_attempt(
    timers: Sequence[Callable[[], float]], *, warmup_pairs: int, samples_count: int, ready_repeats: int | None
) -> dict[str, Any]:
    """Run one paired attempt and return its gate decision with its samples.

    ``ready_repeats`` is the calibrated repeat count of two device-ready
    timers: samples and warmups are divided by it, and each timer's host
    enqueue times, spin extensions and final spin are recorded, then its
    enqueue times are cleared. ``None`` records the samples as measured.
    """

    warmups: list[tuple[float, float]] = []
    samples = paired_samples(*timers, warmups=warmup_pairs, samples=samples_count, warmup_record=warmups)
    if ready_repeats is not None:
        samples = tuple([value / ready_repeats for value in side] for side in samples)
        warmups = [(b / ready_repeats, c / ready_repeats) for b, c in warmups]
    decision = gate_decision(*samples)
    decision["baseline_raw_ms"], decision["candidate_raw_ms"] = samples
    decision["warmup_raw_ms"] = warmups
    decision["paired_ratio"] = _paired_ratio_quantiles(*samples)
    if ready_repeats is not None:
        decision["normalized_by_repeats"] = ready_repeats
        decision["host_enqueue_ms"] = {
            "baseline": list(timers[0].host_enqueue_ms),
            "candidate": list(timers[1].host_enqueue_ms),
        }
        decision["spin_extensions"] = [timer.spin_extensions for timer in timers]
        decision["final_spin_ms"] = [timer.spin_ms for timer in timers]
        for timer in timers:
            timer.host_enqueue_ms.clear()
    return decision


def time_shape(
    baseline: Side,
    candidate: Side,
    shape: Shape,
    *,
    pyproj: Any,
    np: Any,
    cp: Any,
    host: bool,
    plan: TimingPlan | None = None,
) -> dict[str, Any]:
    plan = plan or TimingPlan()
    result: dict[str, Any] = {"shape": shape.id}
    try:
        baseline_runner = Runner(baseline, shape)
        baseline_runner.explain()
    except Exception as exc:  # noqa: BLE001
        result["skipped"] = f"baseline cannot execute: {type(exc).__name__}: {exc}"
        result["passed"] = True
        return result
    candidate_runner = Runner(candidate, shape)
    calibration = None
    if host:
        inputs = build_inputs(shape, HOST_TIMING_ROWS, fingerprint=False, pyproj=pyproj, np=np)
        timers = (_host_timer(baseline_runner, inputs), _host_timer(candidate_runner, inputs))
        result["boundary"] = f"host-transform-{HOST_TIMING_ROWS}"
    else:
        inputs = build_inputs(shape, plan.rows, fingerprint=False, pyproj=pyproj, np=np)
        if plan.validity:
            inputs["valid"][::7] = False
        stream = cp.cuda.Stream(non_blocking=True)
        result["boundary"] = boundary_label(plan)
        if plan.boundary == "caller":
            timers = (
                _caller_timer(baseline_runner, inputs, stream, cp, validity=plan.validity),
                _caller_timer(candidate_runner, inputs, stream, cp, validity=plan.validity),
            )
        else:
            device = _device_inputs(inputs, cp, strided=False)
            if plan.boundary == "adapter":
                timers = (
                    _device_timer(baseline_runner, device, stream, cp, validity=plan.validity),
                    _device_timer(candidate_runner, device, stream, cp, validity=plan.validity),
                )
            elif plan.boundary == "planning":
                timers = (
                    _planning_timer(baseline, shape, device, stream, validity=plan.validity),
                    _planning_timer(candidate, shape, device, stream, validity=plan.validity),
                )
            elif plan.boundary == "device-ready":
                ready = (
                    DeviceReadyTimer(baseline, shape, device, stream, cp, validity=plan.validity),
                    DeviceReadyTimer(candidate, shape, device, stream, cp, validity=plan.validity),
                )
                calibration = calibrate_device_ready(
                    ready, target_ms=DEVICE_READY_TARGET_MS, maximum=DEVICE_READY_MAX_REPEAT
                )
                for timer in ready:
                    timer.configure(calibration["repeats"], calibration["spin_ms"])
                    timer.host_enqueue_ms.clear()
                timers = ready
    result["input_sha256"] = _input_digest(inputs)
    if calibration is not None:
        result["calibration"] = calibration

    ready_repeats = None if calibration is None else calibration["repeats"]

    def attempt(samples_count: int) -> dict[str, Any]:
        return timed_attempt(
            timers, warmup_pairs=plan.warmup_pairs, samples_count=samples_count, ready_repeats=ready_repeats
        )

    attempts = [attempt(plan.sample_pairs)]
    if not attempts[0]["passed"] and plan.retry:
        attempts.append(attempt(RETRY_SAMPLE_PAIRS))
    result["attempts"] = attempts
    result["passed"] = attempts[-1]["passed"]
    return result

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand same-execution LUT sampling consumer for the source-only replay.

Iterate resident results with the qualification provider inside capture(),
then compare each result explicitly with ReplaySampling. The provider delegates
real borrowed-table calls on the bound current thread,
context/device and explicit stream. Queries are copied before sampling and all
six completed fields checked immediately afterward against original raw XDR.
Only bounded host snapshots live until a call returns; no arrays survive capture
exit. Validation copies/timing are overhead, not an uninstrumented performance
profile. Geometry is an observed function input, never expected physical truth.

DDV evidence compares both complete live table payloads against original XDR
and binds actual fresh wrapper inputs, including B04/20. Native search queries
remain unobserved; this checks retention correctness, not physical truth or
new numerical qualification of the native DDV search algorithm.
"""

from __future__ import annotations

import ctypes as ct
import gc
import time
import hashlib
import json
import os
import threading
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import numpy as np
from replay_sampling_oracle import (
    COORDINATES,
    FIELDS,
    Coverage,
    SampleComparison,
    TableIdentity,
    capture_sources,
    compare_payload,
    fingerprint,
    validate_payload_layout,
)


class _DlInfo(ct.Structure):
    _fields_ = [
        ("filename", ct.c_char_p),
        ("base", ct.c_void_p),
        ("symbol", ct.c_char_p),
        ("address", ct.c_void_p),
    ]


class NativeComponents:
    """Observe origins of used functions while their real caller retains the DSO.

    Lookup uses RTLD_NOLOAD: absent components fail without loading them. Each
    temporary loader reference is balanced immediately, before owner teardown.
    Callers name successful real operation boundaries and source identities;
    loader presence alone is not proof that an algorithm used a function.
    finish never permits an unused-route explanation to exempt a mandatory role.
    """

    def __init__(self, components):
        self.components = components
        self.used = {}
        self.loader = ct.CDLL(None)
        self.loader.dlopen.argtypes = [ct.c_char_p, ct.c_int]
        self.loader.dlopen.restype = ct.c_void_p
        self.loader.dlsym.argtypes = [ct.c_void_p, ct.c_char_p]
        self.loader.dlsym.restype = ct.c_void_p
        self.loader.dlclose.argtypes = [ct.c_void_p]
        self.loader.dlclose.restype = ct.c_int
        self.loader.dladdr.argtypes = [ct.c_void_p, ct.POINTER(_DlInfo)]
        self.loader.dladdr.restype = ct.c_int

    def observe(self, role, symbol, *, route, function=None):
        component = self.components[role]
        path = Path(component["path"]).resolve()
        handle = self.loader.dlopen(os.fsencode(path), os.RTLD_NOW | os.RTLD_NOLOAD)
        if not handle:
            raise ValueError("Used native component is not live: " + role)
        try:
            address = self.loader.dlsym(handle, symbol.encode())
            if not address:
                raise ValueError("Used native symbol is missing: " + symbol)
            if function is not None and ct.cast(function, ct.c_void_p).value != address:
                raise ValueError("Actual caller function differs from approved symbol")
            info = _DlInfo()
            if (
                not self.loader.dladdr(address, ct.byref(info))
                or Path(os.fsdecode(info.filename)).resolve() != path
            ):
                raise ValueError(
                    "Actual function origin differs from approved component"
                )
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if (
                digest != component["sha256"]
                or not component.get("source")
                or not route
            ):
                raise ValueError(
                    "Native component source/hash/route identity missing or changed"
                )
            record = self.used.setdefault(
                role,
                {
                    "path": str(path),
                    "sha256": digest,
                    "source": component["source"],
                    "symbols": {},
                },
            )
            evidence = record["symbols"].setdefault(
                symbol,
                {
                    "successful_operation_boundaries": 0,
                    "origin": str(path),
                    "routes": [],
                },
            )
            evidence["successful_operation_boundaries"] += 1
            if route not in evidence["routes"]:
                evidence["routes"].append(route)
        finally:
            if self.loader.dlclose(handle) != 0:
                raise RuntimeError("Cannot release observation-only loader reference")

    def finish(self, mandatory, *, unused=None):
        mandatory = set(mandatory)
        unused = {} if unused is None else unused
        if not mandatory or not mandatory <= self.used.keys():
            raise ValueError("Missing used mandatory native component")
        if set(unused) != self.components.keys() - self.used.keys():
            raise ValueError("Every unused optional component needs route evidence")
        if mandatory & unused.keys() or any(
            not isinstance(proof, dict)
            or not proof.get("route")
            or not proof.get("facts")
            for proof in unused.values()
        ):
            raise ValueError(
                "Unused route evidence is absent or exempts a mandatory role"
            )
        return {"used": dict(self.used), "unused": unused}


def _configuration_hash(configurations):
    return hashlib.sha256(
        json.dumps(configurations, sort_keys=True).encode()
    ).hexdigest()


class ReplaySampling:
    """One consumer for an explicit, finite ordered observation manifest.

    The existing runner owns resources, outputs and failure drain. This consumer
    owns a separate bounded immutable raw-source snapshot. No cross-thread/stream
    or asynchronous use is supported.
    Calling finish rejects an empty, partial or unconsumed workload. Source and
    input snapshots are never relabeled as a receipt from another execution.
    """

    def __init__(self, observations, *, tables, stream, output_demand):
        self.observations = tuple(observations)
        identities = [
            (o["product_id"], o["observation_index"]) for o in self.observations
        ]
        if not identities or len(set(identities)) != len(identities):
            raise ValueError("Nonempty distinct observation identities required")
        for observation in self.observations:
            if not observation["configurations"] or any(
                Path(c["paths"]["granule"]).name != observation["product_id"]
                for c in observation["configurations"]
            ):
                raise ValueError("Observation differs from original product identity")
        self.config_hashes = [
            _configuration_hash(o["configurations"]) for o in self.observations
        ]
        self.sources = capture_sources(self.observations)
        self.tables, self.stream, self.demand = tables, stream, output_demand
        self.binding = (
            os.getpid(),
            threading.get_ident(),
            tables.context,
            tables.device,
            stream.ptr,
        )
        if not stream.ptr or tables.stream != stream.ptr:
            raise ValueError("Explicit owner stream required")
        self.index = 0
        self.active = False
        self.coverage = None
        self.consumed = False

    def _bound(self):
        if self.binding != (
            os.getpid(),
            threading.get_ident(),
            self.tables.context,
            self.tables.device,
            self.stream.ptr,
        ):
            raise ValueError("Replay observation binding drift")
        self.tables._guard()

    def _host(self, value):
        return (
            value.get(stream=self.stream)
            if hasattr(value, "get")
            else np.asarray(value)
        )

    def _host_grid(self, value, shape):
        if len(shape) != 2 or not 0 < np.prod(shape) <= 4096:
            raise ValueError("Nonempty bounded observation grid required")
        if np.broadcast_shapes(np.shape(value), shape) != tuple(shape):
            raise ValueError("Observation field exceeds its query grid")
        return self._host(value)

    def _identity(self, lease, expected, source_name):
        if lease._owner is not self.tables or lease._closed:
            raise ValueError("Observed lease belongs to another owner or is closed")
        lease._require_open()
        if (lease.band, lease.resolution, lease.spacecraft) != (
            expected.band,
            expected.resolution,
            expected.spacecraft,
        ):
            raise ValueError("Live LUT metadata differs from requested semantic key")
        expected.verify(
            self.sources[expected.sha256], lease._entry.key, lease._source.raw
        )
        if (lease._entry.key.context, lease._entry.key.device) != self.binding[2:4]:
            raise ValueError("Observed table context/device differs")
        if lease._source.name != source_name:
            raise ValueError("Request-local source name differs from manifest")
        provenance = lease.provenance
        from cugeo.raster.extensions.sentinel2.surface_reflectance import Sen2CorLUT

        if provenance != Sen2CorLUT._provenance(
            source_name,
            expected.sha256,
            expected.spacecraft,
            expected.resolution,
        ):
            raise ValueError("Request-local table provenance differs")
        return provenance

    def _begin_sample(self, lease, kwargs, configuration):
        expected = TableIdentity.configuration(configuration)
        provenance = self._identity(
            lease, expected, Path(configuration["paths"]["lut"]).name
        )
        if kwargs["stream"] != self.stream.ptr:
            raise ValueError("Observed sampling stream differs")
        comparison = SampleComparison(
            expected,
            self.sources[expected.sha256],
            [
                self._host_grid(kwargs[name], kwargs["out"][0].shape)
                for name in COORDINATES
            ],
            kwargs["out"][0].shape,
        )
        return expected, provenance, comparison

    def _begin_ddv(self, local):
        configs = self.observations[self.index]["configurations"]
        swir = next(c for c in configs if c["calibration"]["band"] == "B12")
        keys = [
            TableIdentity.configuration(swir, band=band, resolution=20)
            for band in ("B04", "B12")
        ]
        kwargs = local["kwargs"]
        if kwargs["stream"] != self.stream.ptr:
            raise ValueError("Observed DDV stream differs")
        provenance = [
            self._identity(local[name], key, Path(swir["paths"]["lut"]).name)
            for name, key in zip(("red_lut", "swir_lut"), keys)
        ]
        payloads = []
        for name, key in zip(("red_lut", "swir_lut"), keys):
            table = local[name].table
            validate_payload_layout(table)
            payloads.append(
                compare_payload(key, self.sources[key.sha256], self._host(table))
            )
        inputs = list(local["args"]) + [kwargs[name] for name in COORDINATES[1:]]
        shape = kwargs["out"].shape
        if len(shape) != 2 or not 0 < np.prod(shape) <= 4096:
            raise ValueError("Nonempty bounded DDV wrapper grid required")
        evidence = []
        for value in inputs:
            array = np.broadcast_to(self._host_grid(value, shape), shape)
            evidence.append(
                {
                    "sha256": fingerprint(array),
                    "finite_values": int(np.isfinite(array).sum()),
                }
            )
        if not all(item["finite_values"] > 0 for item in evidence):
            raise ValueError("DDV wrapper observed no finite inputs")
        return {
            "keys": [asdict(key) for key in keys],
            "payloads": payloads,
            "provenance": provenance,
            "initial_km": kwargs["initial_km"],
            "pixel_size_m": kwargs["pixel_size_m"],
            "red_irradiance": kwargs["red_irradiance"],
            "swir_irradiance": kwargs["swir_irradiance"],
            "input_names": ["red_toa", "nir_toa", "swir_toa", *COORDINATES[1:]],
            "inputs": evidence,
            "pixels": int(np.prod(shape)),
            "guarantee": "complete independent live-payload comparison, exact-byte semantic identity and fresh wrapper inputs; internal search coefficients unobserved",
        }

    def sample(self, lease, kwargs, configuration):
        self._bound()
        if not self.active:
            raise ValueError("Sampling requires an active qualification scope")
        if configuration not in self.observations[self.index]["configurations"]:
            raise ValueError("Sample belongs to another observation request")
        identity, provenance, comparison = self._begin_sample(
            lease, kwargs, configuration
        )
        value = lease.sample(**kwargs)
        if value.band != identity.band or value.provenance != provenance:
            raise ValueError("Sample result request-local provenance differs")
        evidence = comparison.finish(
            [self._host_grid(getattr(value, name), comparison.shape) for name in FIELDS]
        )
        self.coverage.sample(identity, {**evidence, "provenance": provenance})
        return value

    def retrieve_visibility(self, *args, red_lut, swir_lut, **kwargs):
        self._bound()
        if not self.active:
            raise ValueError("DDV requires an active qualification scope")
        evidence = self._begin_ddv(
            dict(args=args, red_lut=red_lut, swir_lut=swir_lut, kwargs=kwargs)
        )
        result = self.tables.retrieve_visibility(
            *args, red_lut=red_lut, swir_lut=swir_lut, **kwargs
        )
        self.coverage.wrapper(evidence)
        return result

    @contextmanager
    def capture(self):
        if self.active or self.index >= len(self.observations):
            raise ValueError("Unused serial qualification scope required")
        self._bound()
        observation = self.observations[self.index]
        if (
            _configuration_hash(observation["configurations"])
            != self.config_hashes[self.index]
        ):
            raise ValueError("Observation configuration changed")
        self.coverage = Coverage(observation["configurations"])
        self.active, self.consumed = True, False
        try:
            yield
            if not self.consumed:
                raise ValueError("Observation capture was not consumed")
            self.index += 1
        finally:
            self.coverage = None
            self.active = False

    def __call__(self, configs, products, grids, receipt, *, stream, output_demand):
        from check_multigranule import inspect_outputs

        if (
            not self.active
            or self.consumed
            or stream is not self.stream
            or output_demand != self.demand
        ):
            raise ValueError("Consumer observation/demand/stream differs")
        self._bound()
        if _configuration_hash(configs) != self.config_hashes[self.index]:
            raise ValueError("Consumer configuration identity differs")
        if receipt["output_demand"] != asdict(self.demand):
            raise ValueError("Receipt demand differs")
        binding = receipt["prepared_tables"]["after"]
        if (binding["context"], binding["device"], binding["stream"]) != self.binding[
            2:
        ]:
            raise ValueError("Receipt context/device/stream differs")
        evidence = self.coverage.finish()
        for key, record in self.coverage.samples:
            band_receipt = receipt["band_receipts"][key.band]
            if (
                band_receipt["input"]
                != next(c for c in configs if c["calibration"]["band"] == key.band)
                or band_receipt["lut"] != record["provenance"]
            ):
                raise ValueError("Band receipt input/provenance differs")
        result = inspect_outputs(
            configs,
            products,
            grids,
            receipt,
            stream=stream,
            output_demand=output_demand,
        )
        self.consumed = True
        observation = self.observations[self.index]
        return {
            **result,
            "lut_sampling": {
                "product_id": observation["product_id"],
                "observation_index": observation["observation_index"],
                "request_sequence": self.index,
                "binding": list(self.binding),
                **evidence,
            },
        }

    def finish(self):
        if self.active or self.index == 0 or self.index != len(self.observations):
            raise ValueError("No complete replay-sampling workload executed")
        return {
            "observations_consumed": self.index,
            "oracle_source_bytes": sum(map(len, self.sources.values())),
            "internal_ddv_search_qualified": False,
            "full_surface_qualified": False,
        }


class SamplingLease:
    """Delegate a borrowed provider sample and compare its completed public fields."""

    def __init__(self, lease, consumer, configuration):
        self.context, self.consumer, self.configuration = lease, consumer, configuration
        self.lease = None

    def __enter__(self):
        self.lease = self.context.__enter__()
        return self

    def __exit__(self, *exception):
        return self.context.__exit__(*exception)

    def close(self):
        self.__exit__(None, None, None)

    def __getattr__(self, name):
        return getattr(self.lease, name)

    def sample(self, **kwargs):
        return self.consumer.sample(self.lease, kwargs, self.configuration)


class SamplingTables:
    """Delegate the caller table interface, checking DDV inputs before submission."""

    def __init__(self, tables, consumer):
        self.tables, self.consumer = tables, consumer

    def __getattr__(self, name):
        return getattr(self.tables, name)

    def retrieve_visibility(self, *args, red_lut, swir_lut, **kwargs):
        return self.consumer.retrieve_visibility(
            *args, red_lut=red_lut.lease, swir_lut=swir_lut.lease, **kwargs
        )


def sampling_resources(tables, consumer):
    from lut_resources import LutResources

    class SamplingResources(LutResources):
        def borrow(self, configuration, **kwargs):
            return SamplingLease(super().borrow(configuration, **kwargs), consumer, configuration)

    return SamplingResources(SamplingTables(tables, consumer))


def main():
    import argparse

    import cupy as cp
    from multigranule import load_observations, iter_multigranule
    from check_multigranule import result_record
    from contextlib import closing
    from prepared_tables import PreparedSen2CorTables
    from run import OutputDemand

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    for name in ("session-library", "inverse-library", "helper-library"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("CUGEO_GPU_HELD"):
        parser.error("Exclusive gpu_run admission required")
    if args.output.exists():
        parser.error("Fresh output required")
    os.environ["CUGEO_RASTER_LIBRARY"] = str(args.session_library.resolve())
    observations = load_observations(args.manifest)
    demand = OutputDemand(("bilinear",), ("surface",), False)
    stream = cp.cuda.Stream(non_blocking=True)
    with PreparedSen2CorTables(stream=stream) as tables:
        consumer = ReplaySampling(
            observations, tables=tables, stream=stream, output_demand=demand
        )
        resources = sampling_resources(tables, consumer)
        before = tables.receipt()
        records = []
        pool_baseline = cp.get_default_memory_pool().used_bytes()
        for observation in observations:
            with (
                consumer.capture(),
                closing(
                    iter_multigranule(
                        (observation,),
                        stream=stream,
                        lut_resources=resources,
                        output_demand=demand,
                        session_library=args.session_library,
                        inverse_library=args.inverse_library,
                        helper_library=args.helper_library,
                        correction="sequential",
                        ordering="ortho-first",
                    )
                ) as results,
            ):
                for output in results:
                    tick = time.monotonic()
                    try:
                        evidence = consumer(
                            output["configurations"],
                            output["products"],
                            output["grids"],
                            output["receipt"],
                            stream=stream,
                            output_demand=demand,
                        )
                        record = result_record(
                            output, evidence, time.monotonic() - tick
                        )
                    finally:
                        del output
                        gc.collect()
                    pool = cp.get_default_memory_pool()
                    record["caller_pool_used_bytes_after_release"] = pool.used_bytes()
                    record["caller_pool_reserved_bytes_after_release"] = (
                        pool.total_bytes()
                    )
                    records.append(record)
        result = {
            "observations": records,
            "prepared_tables": resources.receipt(before),
            "output_demand": asdict(demand),
            "caller_pool_used_bytes_before_workload": pool_baseline,
            "numerical_qualification": "independent raw-LUT comparisons; output integrity is supplementary",
        }
        result["sampling_workload"] = consumer.finish()
    result["prepared_tables"]["closed"] = tables.receipt()
    result["manifest_sha256"] = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    result["witness_source_sha256"] = {
        name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in (
            "check_replay_sampling.py",
            "multigranule.py",
            "check_multigranule.py",
            "replay_sampling_oracle.py",
            "prepared_table_oracle.py",
        )
    }
    result["libraries"] = {
        str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (args.session_library, args.inverse_library, args.helper_library)
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

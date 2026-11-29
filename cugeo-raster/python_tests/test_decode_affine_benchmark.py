# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import importlib.util
import pathlib
import unittest

from benchmarks.benchmark_decode_affine import (
    ALL_BACKENDS,
    SCHEMA_NAME,
    blank_packet,
    measured_packet,
)
from benchmarks.characterization.common import load_schema, validate_named


JSONSCHEMA_AVAILABLE = importlib.util.find_spec("jsonschema") is not None
ROOT = pathlib.Path(__file__).resolve().parents[1]


def identity():
    def library(name, version):
        return {
            "path": f"/opt/{name}.so",
            "sha256": "4" * 64,
            "version": version,
        }

    def native(name, version):
        return {
            "status": "used",
            "root": f"/opt/{name}",
            "header_path": f"/opt/{name}/include/version.h",
            "header_sha256": "5" * 64,
            "library": library(name, version),
        }
    return {
        "revision": "0" * 40,
        "dirty": False,
        "dirty_paths": [],
        "dirty_source_sha256": "1" * 64,
        "cargo_lock_sha256": "2" * 64,
        "benchmark_source_sha256": "3" * 64,
        "build": {
            "cargo_test_profile": {
                "name": "test", "opt_level": "0", "debug": "full",
                "debug_assertions": True, "overflow_checks": True,
            },
            "rust": {"cargo_version": "cargo 1.85.1", "rustc_version": "rustc 1.85.1"},
            "cuda_toolkit": {
                "status": "used", "root": "/opt/cuda", "version": "13.1.1",
                "version_manifest_path": "/opt/cuda/version.json",
                "version_manifest_sha256": "6" * 64,
                "compiler_path": "/opt/cuda/bin/nvcc", "compiler_sha256": "7" * 64,
                "compiler_version": "V13.1.115", "runtime": library("cudart", "13.1.80"),
            },
            "native_libraries": {
                "nvtiff": native("nvtiff", "0.8.0+82"),
                "nvimagecodec": native("nvimagecodec", "0.9.0"),
            },
            "optional_dependencies": {
                name: {"status": "not-applicable", "reason": "feature not enabled for DC0"}
                for name in ("cugeo_proj", "npp", "rmm")
            },
        },
        "features": ["cuda", "nvtiff", "nvimagecodec"],
        "compiled_sms": ["89"],
        "environment": {"gpu": "test"},
    }


def raw_packet(mode="warm", sample_seed=0, fingerprint_suffix=0):
    warm = mode == "warm"
    repetitions = 30 if warm else 0
    warmups = 5 if warm else 0
    values = lambda base: [base + sample_seed + index for index in range(repetitions)]
    measured = lambda clock, samples: {"clock": clock, "samples_ns": samples}
    fingerprint = lambda value: f"{value + fingerprint_suffix:016x}"
    return {
        "schema": "cugeo.raster.decode-affine-raw/v1",
        "backend": "nvtiff-prepared",
        "source_window": [0, 0, 1001, 1001],
        "shape": [1001, 1001, 3],
        "affine": [1.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        "interpolation": "nearest",
        "stream": {"explicit": True, "non_default": True, "count": 1},
        "ordering": {"mechanism": "same-caller-stream-and-completion-events", "host_wait_between_decode_and_affine": False},
        "reuse": {"decoder": True, "affine_plan": True, "source_allocation": True},
        "allocation": {"source_count": 1, "source_layout": "pitched-bip", "source_pitch_bytes": 6144, "source_extent_bytes": 6150144, "destination_pitch_bytes": 6144, "destination_extent_bytes": 6150144},
        "protocol": {"mode": mode, "warmups": warmups, "samples": repetitions, "validation_transfer_inside_timing": False},
        "stages": {
            "open_native_parse": measured("host-monotonic", [10 + sample_seed]),
            "codec_prepare": measured("host-monotonic", [20 + sample_seed]),
            "compressed_read_staging": {"clock": "unavailable", "samples_ns": [], "reason": "codec-owned read and staging"},
            "decode_submit": measured("host-monotonic", values(31)),
            "decode_device_complete": measured("cuda-events-same-stream", values(41)),
            "affine_prepare": measured("host-monotonic", [50 + sample_seed]),
            "affine_submit": measured("host-monotonic", values(61)),
            "affine_device_complete": measured("cuda-events-same-stream", values(71)),
            "warm_composition": measured("host-monotonic", values(101)),
            "cold_full_composition": measured("host-monotonic", [200 + sample_seed]),
        },
        "controller_scheduling": {"required": False, "measurement": "not-applicable", "boundary": None, "samples_ns": []},
        "correctness": {
            "decoded_pixels_exact": True, "output_pixels_exact": True, "status_exact": True,
            "validity_exact": True, "source_padding_exact": True, "destination_padding_exact": True,
            "validity_unused_bits_exact": True, "decoded_fnv1a64": fingerprint(1),
            "output_fnv1a64": fingerprint(2), "status_fnv1a64": fingerprint(3),
            "validity_fnv1a64": fingerprint(4),
        },
        "resources": {
            "cugeo_raster_h2d_bytes": 0, "cugeo_raster_d2h_bytes": 0, "cugeo_raster_d2d_bytes": 0,
            "codec_conversion_bytes": 0, "foreign_transfer_bytes": None,
            "encoded_file_bytes": 6018396, "compressed_bytes_read": None,
            "caller_allocation_count": 4, "caller_source_capacity_bytes": 6150144,
            "caller_destination_capacity_bytes": 6150144, "caller_status_capacity_bytes": 1002001,
            "caller_validity_capacity_bytes": 125251, "caller_capacity_high_water_bytes": 13427540,
            "validation_d2h_bytes_per_iteration": 13427540,
            "validation_iteration_count": 36 if warm else 1,
        },
        "child_receipts": {
            "codec": {
                "storage": "codec-file-io", "fallback": None,
                "allocator": {
                    "device": {"hard_capacity_bytes": 536870912},
                    "pinned": {"hard_capacity_bytes": 536870912},
                    "completion_retained_device_bytes": 1024,
                    "completion_retained_pinned_bytes": 2048,
                    "prepared_create_retained_device_bytes": 9000,
                    "prepared_create_retained_pinned_bytes": 3000,
                    "execution_start_retained_device_bytes": 5000,
                    "execution_start_retained_pinned_bytes": 10000,
                    "execution_transient_device_peak_bytes": 4096,
                    "execution_transient_pinned_peak_bytes": 8192,
                    "unknown_foreign_device_bytes": None,
                    "unknown_foreign_pinned_bytes": None,
                },
            },
            "affine": {"route": "bip-direct", "allocation_count": 0},
        },
    }


def raw_groups(count=2, cold_count=5):
    return [
        {
            "cold": [raw_packet("cold", group * 100 + index) for index in range(cold_count)],
            "warm": raw_packet("warm", group * 100),
        }
        for group in range(count)
    ]


class DecodeAffinePacketTest(unittest.TestCase):
    def measured(self):
        return measured_packet(raw_groups(), identity())

    def assert_schema_rejects(self, mutation):
        if not JSONSCHEMA_AVAILABLE:
            self.skipTest("jsonschema is not installed")
        import jsonschema

        packet = self.measured()
        mutation(packet)
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(packet, load_schema(SCHEMA_NAME))

    def test_schema_is_draft_2020_12_valid(self):
        if not JSONSCHEMA_AVAILABLE:
            self.skipTest("jsonschema is not installed")
        import jsonschema

        jsonschema.Draft202012Validator.check_schema(load_schema(SCHEMA_NAME))

    def test_measured_packet_retains_two_groups_and_resource_truth(self):
        groups = raw_groups()
        groups[1]["cold"][3]["child_receipts"]["codec"]["allocator"][
            "prepared_create_retained_device_bytes"
        ] = 12000
        packet = measured_packet(groups, identity())
        validate_named(packet, SCHEMA_NAME)
        self.assertEqual(packet["status"], "measured")
        self.assertEqual(len(packet["run_groups"]), 2)
        self.assertEqual(packet["run_groups"][0]["cold_owner_samples"], 5)
        self.assertEqual(packet["timings"]["warm_composition"]["summary_ns"]["count"], 60)
        self.assertEqual(len(packet["child_receipts"]["codec"]), 12)
        self.assertFalse(packet["resources"]["foreign_device_bytes"]["known"])
        self.assertIsNone(packet["resources"]["foreign_device_bytes"]["bytes"])
        self.assertTrue(packet["resources"]["custom_allocator"]["known"])
        self.assertEqual(packet["resources"]["custom_allocator"]["retained_device_high_water_bytes"], 12000)
        self.assertEqual(packet["resources"]["custom_allocator"]["retained_pinned_high_water_bytes"], 10000)
        self.assertEqual(packet["resources"]["caller_allocations"]["count"], 4)
        self.assertEqual(packet["resources"]["validation_iteration_count"], 82)
        self.assertEqual(packet["throughput"]["decoded_bytes_per_second"]["count"], 60)

    def test_aggregation_rejects_incomplete_protocol_and_fingerprint_drift(self):
        with self.assertRaisesRegex(ValueError, "five fresh-process"):
            measured_packet(raw_groups(cold_count=4), identity())
        with self.assertRaisesRegex(ValueError, "two complete"):
            measured_packet(raw_groups(count=1), identity())
        groups = raw_groups()
        groups[0]["warm"]["protocol"]["samples"] = 29
        groups[0]["warm"]["stages"]["decode_submit"]["samples_ns"].pop()
        with self.assertRaisesRegex(ValueError, "5/30"):
            measured_packet(groups, identity())
        groups = raw_groups()
        groups[1]["cold"][0]["correctness"]["decoded_fnv1a64"] = "f" * 16
        with self.assertRaisesRegex(ValueError, "different correctness"):
            measured_packet(groups, identity())
        groups = raw_groups()
        groups[1]["cold"][0]["child_receipts"]["codec"]["allocator"]["device"][
            "hard_capacity_bytes"
        ] -= 1
        with self.assertRaisesRegex(ValueError, "allocator caps"):
            measured_packet(groups, identity())

    def test_no_device_and_unavailable_packets_are_schema_valid(self):
        args = (5, 30, 5, 2, 180, identity())
        no_device = blank_packet("nvtiff-prepared", "no-device", "test has no device", *args)
        controller = blank_packet("nvimagecodec-tiff-prepared", "unavailable", "controller wait unmeasured", *args)
        jpeg2000 = blank_packet("nvimagecodec-jpeg2000-prepared", "unavailable", "prepared owner absent", *args)
        for packet in (no_device, controller, jpeg2000):
            validate_named(packet, SCHEMA_NAME)
        self.assertEqual(jpeg2000["workload"]["codec_family"], "jpeg2000")

    def test_packets_record_the_hash_of_the_licence_record_they_name(self):
        args = (5, 30, 5, 2, 180, identity())
        packets = [blank_packet(backend, "no-device", "test has no device", *args) for backend in ALL_BACKENDS]
        packets.append(self.measured())
        for packet in packets:
            record = packet["fixture"]["provenance"]["license_record"]
            with self.subTest(backend=packet["workload"]["backend"], status=packet["status"]):
                self.assertEqual(record["sha256"], hashlib.sha256((ROOT / record["path"]).read_bytes()).hexdigest())

    def test_schema_rejects_malformed_licence_record_hash(self):
        license_record = lambda packet: packet["fixture"]["provenance"]["license_record"]
        self.assert_schema_rejects(lambda packet: license_record(packet).__setitem__("sha256", "F" * 64))
        self.assert_schema_rejects(lambda packet: license_record(packet).__setitem__("sha256", "f" * 63))

    def test_schema_rejects_interstage_wait(self):
        self.assert_schema_rejects(lambda packet: packet["contract"].__setitem__("host_wait_between_decode_and_affine", True))

    def test_schema_rejects_false_exactness_and_bad_fingerprint(self):
        self.assert_schema_rejects(lambda packet: packet["correctness"].__setitem__("validity_exact", False))
        self.assert_schema_rejects(lambda packet: packet["correctness"]["fingerprints"].__setitem__("decoded", "bad"))

    def test_schema_rejects_default_or_implicit_stream(self):
        self.assert_schema_rejects(lambda packet: packet["contract"]["stream"].__setitem__("non_default", False))
        self.assert_schema_rejects(lambda packet: packet["contract"]["stream"].__setitem__("explicit", False))

    def test_schema_rejects_insufficient_groups_or_stage_samples(self):
        self.assert_schema_rejects(lambda packet: packet["run_groups"].pop())
        self.assert_schema_rejects(lambda packet: packet["timings"]["decode_submit"]["samples_ns"].pop())

    def test_schema_rejects_incoherent_known_unknown_memory(self):
        self.assert_schema_rejects(lambda packet: packet["resources"]["foreign_device_bytes"].__setitem__("bytes", 1))
        self.assert_schema_rejects(lambda packet: packet["resources"]["custom_allocator"].__setitem__("retained_device_high_water_bytes", None))
        self.assert_schema_rejects(lambda packet: packet["workload"]["memory_policy"].__setitem__("total_memory_ceiling_known", True))

    def test_schema_rejects_inexact_build_identity_or_fixture_notice(self):
        self.assert_schema_rejects(lambda packet: packet["identity"]["build"]["cargo_test_profile"].__setitem__("opt_level", "3"))
        self.assert_schema_rejects(lambda packet: packet["identity"]["build"]["optional_dependencies"]["rmm"].__setitem__("status", "used"))
        self.assert_schema_rejects(lambda packet: packet["fixture"]["provenance"].__setitem__("required_notice", "missing"))


if __name__ == "__main__":
    unittest.main()

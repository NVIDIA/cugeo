# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest
from unittest import mock

from tools import device_identity, qualify_native_profiles
from tools.cugeo_proj_dev.qualification import helmert_environment


LANE = {
    "compute_capability": "8.9",
    "driver_version": 13000,
    "runtime_version": 13010,
    "device_name": "Test GPU",
    "device_uuid": "2bf97bed-11b7-51da-2c17-94e1946f5b06",
    "multiprocessors": 142,
    "total_global_memory_bytes": 49_134_026_752,
}


def fake_cupy():
    device = type("Device", (), {"id": 0})()
    runtime = type(
        "Runtime",
        (),
        {
            "getDeviceProperties": staticmethod(
                lambda ordinal: {
                    "major": 8,
                    "minor": 9,
                    "name": b"Test GPU\0",
                    "uuid": bytes.fromhex("2bf97bed11b751da2c1794e1946f5b06"),
                    "multiProcessorCount": 142,
                    "totalGlobalMem": 49_134_026_752,
                }
            ),
            "driverGetVersion": staticmethod(lambda: 13000),
            "runtimeGetVersion": staticmethod(lambda: 13010),
        },
    )()
    return type(
        "CuPy",
        (),
        {
            "__version__": "14.0.1",
            "cuda": type(
                "Cuda",
                (),
                {"Device": staticmethod(lambda: device), "runtime": runtime},
            )(),
        },
    )()


class TestDeviceIdentity(unittest.TestCase):
    def test_uses_active_cupy_runtime_lane(self):
        self.assertEqual(device_identity.cuda_runtime_lane(fake_cupy()), LANE)

    def test_rejects_incomplete_device_properties(self):
        cp = fake_cupy()
        cp.cuda.runtime.getDeviceProperties = lambda ordinal: {"major": 8}
        with self.assertRaisesRegex(
            device_identity.DeviceIdentityError, "identity is unavailable"
        ):
            device_identity.cuda_runtime_lane(cp)

    def test_helmert_qualifier_uses_cupy_lane(self):
        cp = fake_cupy()
        pyproj = type(
            "PyProj",
            (),
            {
                "__version__": "3.7.2",
                "proj_version_str": "9.5.1",
                "datadir": type(
                    "DataDir", (), {"get_data_dir": staticmethod(lambda: ".")}
                )(),
                "database": type(
                    "Database",
                    (),
                    {"get_database_metadata": staticmethod(lambda key: "11.022")},
                )(),
            },
        )()
        cugeo_proj = type("CugeoProj", (), {"__version__": "0.1.0"})()
        with mock.patch.object(
            helmert_environment, "cuda_runtime_lane", return_value=LANE
        ) as lane:
            identity = helmert_environment._environment_identity(
                cp, pyproj, cugeo_proj
            )
        lane.assert_called_once_with(cp)
        self.assertEqual(identity["cuda"]["runtime_version"], 13010)

    def test_projection_qualifier_uses_cupy_lane(self):
        cp = fake_cupy()
        pyproj = type(
            "PyProj",
            (),
            {
                "__version__": "3.7.2",
                "proj_version_str": "9.5.1",
                "database": type(
                    "Database",
                    (),
                    {"get_database_metadata": staticmethod(lambda key: "11.022")},
                )(),
            },
        )()
        cugeo_proj = type("CugeoProj", (), {"__version__": "0.1.0"})()
        with mock.patch.object(
            qualify_native_profiles, "cuda_runtime_lane", return_value=LANE
        ) as lane:
            identity = qualify_native_profiles.environment_identity(
                cp, pyproj, cugeo_proj
            )
        lane.assert_called_once_with(cp)
        self.assertEqual(identity["cuda"]["runtime_version"], 13010)


if __name__ == "__main__":
    unittest.main()

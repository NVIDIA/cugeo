# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand CPU private physical refusal/array controls; C++17 compiler required."""

import ctypes as ct
import os
import subprocess
from pathlib import Path

import pytest
from physical.errors import (
    Sen2VMDeviceError,
    Sen2VMError,
    Sen2VMInputError,
    Sen2VMResourceLimitError,
    UnsupportedSen2VMFeatureError,
)
from physical.native import Error, Native, PhysicalResources


@pytest.fixture(scope="module")
def control(tmp_path_factory):
    source = (
        Path(__file__).parents[1]
        / "native_ortho/physical_native/terrain/control_adapter_cpu.cpp"
    )
    library = tmp_path_factory.mktemp("terrain-control") / "control.so"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-pthread",
            "-shared",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(source),
            "-o",
            str(library),
        ],
        check=True,
    )
    native = Native.__new__(Native)
    native.lib = ct.CDLL(str(library))
    for name, args in (("admit", [ct.c_size_t, ct.c_size_t]), ("status", [ct.c_int])):
        function = getattr(native.lib, "cugeo_local_physical_control_" + name)
        function.argtypes, function.restype = [*args, ct.POINTER(Error)], ct.c_int
    return native, library


def test_native_admission_has_retryable_resource_class(control):
    native, _ = control
    assert native.call("control_admit", 64, 64) is None
    with pytest.raises(Sen2VMResourceLimitError) as failure:
        native.call("control_admit", 64, 65)
    assert failure.value.status == 3
    assert isinstance(failure.value, Sen2VMError)
    assert not isinstance(failure.value, Sen2VMInputError)


@pytest.mark.parametrize(
    "status, expected",
    [
        (1, Sen2VMInputError),
        (2, UnsupportedSen2VMFeatureError),
        (4, Sen2VMDeviceError),
        (5, Sen2VMInputError),
    ],
)
def test_other_refusal_classes_unchanged(control, status, expected):
    native, _ = control
    with pytest.raises(expected) as failure:
        native.call("control_status", status)
    assert failure.value.status == status
    assert type(failure.value) is expected


def test_info_extent_and_explicit_operations(control):
    _, terrain_library = control
    library = os.environ.get("CUGEO_TEST_PHYSICAL_CPU_LIBRARY")
    if library is None:
        pytest.skip("requires the private CPU physical library")
    with PhysicalResources(library=library) as owner:
        assert len(owner.terrain_info()) == 9
        assert set(owner.terrain_info().values()) == {0}
        owner.clear_terrain()
        owner.evict_unused_terrain()
        canary = ct.c_size_t(-1).value
        output = (ct.c_size_t * 11)(*([canary] * 11))
        owner._native.call("resources_terrain_info", owner._owner, output)
        assert list(output) == [0] * 9 + [canary] * 2
        owner.enable_terrain(context=1, capacity_bytes=8, library=terrain_library)
        owner.evict_unused_terrain()
        owner.clear_terrain()
        assert owner.terrain_info() == dict(
            capacity_bytes=8,
            charged_live_bytes=0,
            charged_high_water_bytes=0,
            retained_device_bytes=0,
            retained_pinned_payload_bytes=0,
            tiles=0,
            tile_builds=0,
            tile_hits=0,
            tile_evictions=0,
        )

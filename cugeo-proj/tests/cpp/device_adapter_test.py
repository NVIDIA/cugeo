#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "cugeo_proj_cpp_device_adapter",
    ROOT / "experiments/cpp-device-utm/adapter.py",
)
assert SPEC is not None and SPEC.loader is not None
adapter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(adapter)


with tempfile.TemporaryDirectory(prefix="cugeo-proj-device-adapter-") as directory:
    temporary = Path(directory)
    input_x = temporary / "x.f64"
    input_y = temporary / "y.f64"
    input_x.write_bytes(struct.pack("<2d", 3.0, 3.0))
    input_y.write_bytes(struct.pack("<2d", 0.0, 1.0))
    request = {
        "schema": adapter.REQUEST_SCHEMA,
        "device_ordinal": 0,
        "row_count": 2,
        "operation": {
            "kind": "utm",
            "direction": "forward",
            "zone": 31,
            "hemisphere": "north",
        },
        "schedule": adapter.SCHEDULE,
        "rebase_origin": {"x": 500000.0, "y": 0.0},
        "inputs": {
            "x": {"path": str(input_x), "encoding": "raw-f64-le"},
            "y": {"path": str(input_y), "encoding": "raw-f64-le"},
        },
        "outputs": {
            "x": {"path": str(temporary / "x.f32"), "encoding": "raw-f32-le"},
            "y": {"path": str(temporary / "y.f32"), "encoding": "raw-f32-le"},
            "status": {"path": str(temporary / "status.u8"), "encoding": "raw-u8"},
        },
    }
    request_path = temporary / "request.json"
    request_path.write_text(json.dumps(request), encoding="utf-8")
    parsed = adapter.parse_request(request_path)
    assert parsed["request"]["operation"]["zone"] == 31

    fake_runner = temporary / "fake-runner.py"
    fake_runner.write_text(
        """#!/usr/bin/env python3
import json
from pathlib import Path
import struct
import sys
rows = int(sys.argv[4])
Path(sys.argv[7]).write_bytes(struct.pack('<' + 'f' * rows, *([0.0] * rows)))
Path(sys.argv[8]).write_bytes(struct.pack('<' + 'f' * rows, *([1.0] * rows)))
Path(sys.argv[9]).write_bytes(bytes([0] * rows))
print(json.dumps({
    'status': 'ok',
    'device_api_version': 4,
    'descriptor_identity': '00' * 32,
    'build': {'compiler': 'fake', 'toolkit': 'fake', 'architecture': 'sm_89', 'flags': 'test'},
    'device': {'ordinal': 0, 'name': 'fake', 'architecture': 'sm_89', 'driver_version': 0, 'runtime_version': 0},
    'timing': {'clock': 'cuda-event', 'source_unit': 'f32-milliseconds', 'actions': []},
    'comparison': {'packed_outputs_identical': True, 'intermediate_global_memory_bytes': rows * 17},
}))
""",
        encoding="utf-8",
    )
    fake_runner.chmod(0o755)
    fake_response = temporary / "fake-response.json"
    fake_process = subprocess.run(
        [sys.executable, str(Path(adapter.__file__)), str(fake_runner),
         str(request_path), str(fake_response)]
    )
    assert fake_process.returncode == 0
    response = json.loads(fake_response.read_text(encoding="utf-8"))
    assert response["schema"] == adapter.RESPONSE_SCHEMA
    assert response["status"] == "ok"
    assert response["comparison"]["packed_outputs_identical"] is True

    runner_skipped = False
    if len(sys.argv) == 2:
        response_path = temporary / "response.json"
        process = subprocess.run(
            [sys.executable, str(Path(adapter.__file__)), sys.argv[1],
             str(request_path), str(response_path)]
        )
        if process.returncode == 77:
            assert not response_path.exists()
            runner_skipped = True
        else:
            assert process.returncode == 0
            response = json.loads(response_path.read_text(encoding="utf-8"))
            assert response["schema"] == adapter.RESPONSE_SCHEMA
            assert response["status"] == "ok"
            assert response["comparison"]["packed_outputs_identical"] is True

    request["schedule"] = ["canonical"]
    request_path.write_text(json.dumps(request), encoding="utf-8")
    try:
        adapter.parse_request(request_path)
    except adapter.RequestError:
        pass
    else:
        raise AssertionError("adapter accepted a noncanonical schedule")

if runner_skipped:
    print("SKIP fused runner reported no usable CUDA device")
    sys.exit(77)

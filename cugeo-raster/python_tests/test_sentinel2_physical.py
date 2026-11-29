# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier optional-artifact isolation; authentic CUDA checks are on demand."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


_LOAD_OBSERVER_C = r'''
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>

__attribute__((constructor)) static void observe_load(void) {
    Dl_info image;
    const char *path = getenv("CUGEO_TEST_PHYSICAL_LOAD_EVENT");
    if (!path || !dladdr((void *)&observe_load, &image) || !image.dli_fname)
        _Exit(90);
    FILE *event = fopen(path, "ab");
    if (!event)
        _Exit(91);
    int written = fprintf(event, "%s\n", image.dli_fname);
    int closed = fclose(event);
    if (written <= 0 || closed != 0)
        _Exit(92);
}
'''

_LOAD_SCRIPT = '''
import json
import os
from pathlib import Path
import sys

event, artifact, product_path = map(Path, sys.argv[1:4])
mode = sys.argv[4]
assert mode in ("baseline", "premature", "restored")
artifact = artifact.resolve(strict=True)
stages = []

def events():
    observed = event.read_text().splitlines()
    assert all(Path(path).resolve(strict=True) == artifact for path in observed)
    return observed

def unloaded(stage):
    observed = events()
    if observed:
        print(json.dumps({"guard": "premature-load", "stage": stage, "events": observed}), flush=True)
        raise AssertionError("physical artifact loaded before explicit preparation")
    stages.append(stage)

unloaded("startup")
import cugeo.raster as raster
unloaded("raster-import")
from cugeo.raster.extensions.sentinel2 import PhysicalModel
from cugeo.raster._ffi.errors import CugeoRasterError
unloaded("physical-namespace")

def rejected_preparation():
    try:
        PhysicalModel({"product": "unused-product", "memory_budget_bytes": 1})
    except CugeoRasterError as error:
        assert error.code == 2, error.code
        return error.code
    raise AssertionError("incompatible artifact was accepted")

if mode == "premature":
    # Make an ordinary capability query activate the real public constructor.
    ordinary_capabilities = raster.diagnostics.capabilities
    def premature_capabilities():
        rejected_preparation()
        return ordinary_capabilities()
    raster.diagnostics.capabilities = premature_capabilities

available = raster.diagnostics.capabilities()
unloaded("capabilities")
selected = available["extensions"]["sentinel2"]
assert type(selected) is bool
with raster.open(product_path) as product:
    assert product.level == "L1B" and product.bands
    with product.open_band("B02") as band:
        assert band.metadata.georeference.transform is None
unloaded("ordinary-open")
code = rejected_preparation()
observed = events()
assert observed
print(json.dumps({"stages": stages, "selected": selected, "explicit_code": code,
                  "events": observed, "pid": os.getpid()}))
'''


class PhysicalOmissionTests(unittest.TestCase):
    def test_real_artifact_load_is_explicit_and_observer_rejects_premature_load(self):
        with tempfile.TemporaryDirectory(prefix="cugeo-physical-load-") as directory:
            directory = Path(directory)
            source = directory / "observer.c"
            source.write_text(_LOAD_OBSERVER_C)
            artifact = directory / "libcugeo_sentinel2_physical.so"
            command = [os.environ.get("CC", "cc"), "-std=c11", "-Wall", "-Wextra", "-Werror",
                       "-fPIC", "-shared", str(source), "-ldl", "-o", str(artifact)]
            build = subprocess.run(command, capture_output=True, text=True, timeout=60)
            self.assertEqual(build.returncode, 0, build.stdout + build.stderr)
            self.assertGreater(artifact.stat().st_size, 0)
            controls = []
            for mode in ("baseline", "premature", "restored"):
                with self.subTest(mode=mode):
                    event = directory / (mode + ".events")
                    with event.open("xb"):
                        pass
                    env = dict(os.environ, CUGEO_RASTER_SENTINEL2_PHYSICAL_LIBRARY=str(artifact),
                               CUGEO_TEST_PHYSICAL_LOAD_EVENT=str(event))
                    result = subprocess.run([sys.executable, "-c", _LOAD_SCRIPT, str(event), str(artifact),
                                             str(ROOT / "tests/data/sentinel2_safe/L1B_SYNTHETIC"), mode],
                                            env=env, capture_output=True, text=True, timeout=60)
                    if mode == "premature":
                        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                        report = json.loads(result.stdout)
                        self.assertEqual((report["guard"], report["stage"]), ("premature-load", "capabilities"))
                    else:
                        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                        report = json.loads(result.stdout)
                        self.assertEqual(report["explicit_code"], 2)
                    observed = event.read_text().splitlines()
                    self.assertTrue(observed)
                    self.assertEqual(report["events"], observed)
                    self.assertTrue(all(Path(path).resolve(strict=True) == artifact.resolve() for path in observed))
                    controls.append(dict(mode=mode, **report))
            self.assertEqual({control["mode"] for control in controls}, {"baseline", "premature", "restored"})
            print(json.dumps({"load_observer": controls, "compiler_command": command,
                              "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                              "artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest()}))

    def test_import_capabilities_and_missing_artifact(self):
        script = '''
import json
from pathlib import Path
import cugeo.raster as raster
from cugeo.raster.extensions.sentinel2 import PhysicalModel
from cugeo.raster.diagnostics import capabilities
from cugeo.raster._ffi.errors import CugeoRasterError
import sys
available=capabilities()
with raster.open(sys.argv[1]) as product:
    assert product.level == "L1B"
    assert product.bands
    with product.open_band("B02") as band:
        assert band.metadata.georeference.transform is None
try:
    PhysicalModel({"product":"absent-product"})
except CugeoRasterError as error:
    assert error.code == 2, error.code
else:
    raise AssertionError("omitted physical artifact was accepted")
maps=Path("/proc/self/maps").read_text()
assert "libcugeo_sentinel2_physical" not in maps and "liberfa" not in maps
print(json.dumps({"omitted":True}))
'''
        env = dict(os.environ, CUGEO_RASTER_SENTINEL2_PHYSICAL_LIBRARY="/unavailable/libcugeo_sentinel2_physical.so")
        result = subprocess.run([sys.executable, "-c", script, str(ROOT/"tests/data/sentinel2_safe/L1B_SYNTHETIC")], env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
        self.assertTrue(json.loads(result.stdout)["omitted"])

    def test_common_c_controls_initialize_outputs_on_failure(self):
        import ctypes as ct
        from cugeo.raster.extensions.sentinel2 import _physical
        from cugeo.raster._ffi.errors import error_record
        library, error = _physical._library(), error_record()
        output = ct.c_void_p(0x1234)
        code = library.cugeo_raster_sentinel2_physical_prepare(None,ct.byref(output),ct.byref(error))
        self.assertEqual(code,1)
        self.assertFalse(output)
        required, buffer = ct.c_size_t(99), ct.create_string_buffer(b"dirty")
        code = library.cugeo_raster_sentinel2_physical_inspect(None,buffer,len(buffer),ct.byref(required),ct.byref(error))
        self.assertEqual(code,1)
        self.assertEqual((required.value,buffer.value),(0,b""))
        complete = ct.c_uint32(99)
        code = library.cugeo_raster_sentinel2_physical_grid_query(None,ct.byref(complete),ct.byref(error))
        self.assertEqual(code,1)
        self.assertEqual(complete.value,0)
        fields = _physical._GridFields()
        fields.abi_size = ct.sizeof(fields)-1
        code = library.cugeo_raster_sentinel2_physical_grid_get_fields(None,ct.byref(fields),ct.byref(error))
        self.assertEqual(code,1)
        fields.abi_size,fields.reserved = ct.sizeof(fields),1
        code = library.cugeo_raster_sentinel2_physical_grid_get_fields(None,ct.byref(fields),ct.byref(error))
        self.assertEqual(code,1)


@unittest.skipUnless(os.environ.get("CUGEO_RASTER_PHYSICAL_HOST_MANIFEST"),
                     "SKIP host preparation requires authentic resources and a host-only artifact")
class PhysicalHostTests(unittest.TestCase):
    def test_constructor_inspect_omitted_device_and_close(self):
        packet = json.loads(Path(os.environ["CUGEO_RASTER_PHYSICAL_HOST_MANIFEST"]).read_text())
        script = '''
import hashlib,json,sys
from pathlib import Path
from cugeo.raster.extensions.sentinel2 import PhysicalModel
from cugeo.raster._ffi.errors import CugeoRasterError
packet=json.loads(Path(sys.argv[1]).read_text())
for record in packet["resources"]:
    with Path(record["path"]).open("rb") as source:
        assert hashlib.file_digest(source,"sha256").hexdigest() == record["sha256"]
model=PhysicalModel(packet["model"])
assert model.info["host_state_preparation"] and not model.info["device_producer"]
memory=model.info["memory"]
assert memory["scope"] == "model_preparation" and memory["opaque_resources_bytes"] is None
assert 0 < memory["known_retained_bytes"] <= memory["known_preparation_peak_bytes"] <= memory["limit_bytes"]
assert memory["inspection_capacity_bytes"] > 0
payload=memory["native_retained_bytes"]+memory["terrain_retained_bytes"]
payload+=memory["coordinate_creation"]["retained_bytes"]+memory["inspection_capacity_bytes"]
assert payload <= memory["known_retained_bytes"]
for budget,expected in ((0,1),(1,8)):
    try:
        PhysicalModel(dict(packet["model"],memory_budget_bytes=budget))
    except CugeoRasterError as error:
        assert error.code == expected,error.code
    else:
        raise AssertionError("physical preparation ignored its budget")
try:
    model.direct_grid("B02",shape=(2,2),offsets=(0.,0.),steps=(256.,256.))
except CugeoRasterError as error:
    assert error.code == 2,error.code
else:
    raise AssertionError("host artifact admitted a device producer")
model.close()
model.close()
try:
    model.info
except CugeoRasterError as error:
    assert error.code == 1,error.code
else:
    raise AssertionError("closed model remained usable")
'''
        env = dict(os.environ,CUGEO_RASTER_SENTINEL2_PHYSICAL_LIBRARY=packet["host_artifact"])
        result = subprocess.run([sys.executable,"-c",script,os.environ["CUGEO_RASTER_PHYSICAL_HOST_MANIFEST"]],env=env,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier export refusals at the linked PROJ boundary.

Interpose public exporters to inject malformed text or an independently
exported, different CRS and check typed capability/availability failures.
"""

import os
import subprocess
import sys

import pytest


@pytest.fixture(scope="module")
def faulty_exporter(tmp_path_factory):
    root = tmp_path_factory.mktemp("proj-export-fault")
    source = root / "export.c"
    source.write_text(r'''
#include <dlfcn.h>
#include <proj.h>
#include <stdlib.h>
#include <string.h>
typedef const char *(*wkt_exporter)(PJ_CONTEXT *, const PJ *, PJ_WKT_TYPE, const char *const *);
typedef const char *(*json_exporter)(PJ_CONTEXT *, const PJ *, const char *const *);
static char *lossy_wkt, *lossy_json;
int prepare_lossy_exports(void) {
    PJ_CONTEXT *ctx = proj_context_create();
    if (!ctx) return 0;
    int valid = 0;
    proj_context_set_enable_network(ctx, 0);
    PJ *crs = proj_create(ctx, "EPSG:3857");
    if (crs) {
        const char *wkt = ((wkt_exporter)dlsym(RTLD_NEXT, "proj_as_wkt"))(ctx, crs, PJ_WKT2_2019, NULL);
        if (wkt) lossy_wkt = strdup(wkt);
        const char *json = ((json_exporter)dlsym(RTLD_NEXT, "proj_as_projjson"))(ctx, crs, NULL);
        if (json) lossy_json = strdup(json);
        PJ *wkt_crs = lossy_wkt ? proj_create(ctx, lossy_wkt) : NULL;
        PJ *json_crs = lossy_json ? proj_create(ctx, lossy_json) : NULL;
        valid = wkt_crs && json_crs
            && proj_is_equivalent_to(crs, wkt_crs, PJ_COMP_EQUIVALENT)
            && proj_is_equivalent_to(crs, json_crs, PJ_COMP_EQUIVALENT);
        if (wkt_crs) proj_destroy(wkt_crs);
        if (json_crs) proj_destroy(json_crs);
        proj_destroy(crs);
    }
    proj_context_destroy(ctx);
    return valid;
}
const char *proj_as_wkt(PJ_CONTEXT *ctx, const PJ *obj, PJ_WKT_TYPE dialect, const char *const *opts) {
    const char *fault = getenv("CUGEO_TEST_BAD_EXPORT");
    if (fault) return strcmp(fault, "lossy") == 0 ? lossy_wkt : "invalid exported WKT";
    return ((wkt_exporter)dlsym(RTLD_NEXT, "proj_as_wkt"))(ctx, obj, dialect, opts);
}
const char *proj_as_projjson(PJ_CONTEXT *ctx, const PJ *obj, const char *const *opts) {
    const char *fault = getenv("CUGEO_TEST_BAD_EXPORT");
    if (fault) return strcmp(fault, "lossy") == 0 ? lossy_json : "{\"type\":\"GeographicCRS\"}";
    return ((json_exporter)dlsym(RTLD_NEXT, "proj_as_projjson"))(ctx, obj, opts);
}
''')
    library = root / "export.so"
    subprocess.run(["cc", "-shared", "-fPIC", "-o", str(library), str(source), "-ldl", "-lproj"], check=True)
    return library


@pytest.mark.parametrize("export", ("value.to_wkt('WKT2_2019')", "value.to_dict(projjson=True)"))
@pytest.mark.parametrize("missing_database", (False, True))
@pytest.mark.parametrize("fault", ("malformed", "lossy"))
def test_failed_export_is_unsupported_except_availability(faulty_exporter, tmp_path, export, missing_database, fault):
    code = '''
import ctypes, os, sys
from cugeo.proj import CRS, ProjError, UnsupportedError
value = CRS.from_epsg(4326)
if sys.argv[4] == "lossy":
    exporter = ctypes.CDLL(os.environ["LD_PRELOAD"])
    exporter.prepare_lossy_exports.argtypes = []
    exporter.prepare_lossy_exports.restype = ctypes.c_int
    assert exporter.prepare_lossy_exports() == 1
os.environ["CUGEO_TEST_BAD_EXPORT"] = sys.argv[4]
expected = UnsupportedError
if sys.argv[1] == "True":
    os.environ.update(PROJ_DATA=sys.argv[2], PROJ_LIB=sys.argv[2])
    expected = ProjError
try:
    eval(sys.argv[3])
except expected:
    pass
else:
    raise AssertionError("export did not report its contracted refusal")
'''
    subprocess.run([sys.executable, "-c", code, str(missing_database), str(tmp_path), export, fault],
                   env=os.environ | {"LD_PRELOAD": str(faulty_exporter)}, check=True)

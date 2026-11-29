// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::header_staging;
use cugeo_geometry_cuda::{raw, Client, ContextOptions, GeometryIdentity, HostGeometry, Provider};
use std::{
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
};

static NEXT_TEMP: AtomicU64 = AtomicU64::new(1);

struct TestLibrary {
    path: PathBuf,
    directory: PathBuf,
}

impl Drop for TestLibrary {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.directory);
    }
}

fn build_double(omit: Option<&str>) -> TestLibrary {
    let include = std::env::var_os("CUGEO_GEOMETRY_CUDA_TEST_INCLUDE")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../include"));
    let temp = std::env::temp_dir().join(format!(
        "cugeo_geometry_cuda-rust-geometry-info-{}-{}",
        std::process::id(),
        NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&temp).unwrap();
    if std::env::var_os("CUGEO_GEOMETRY_CUDA_TEST_INCLUDE").is_none() {
        header_staging::stage_contract_digest(
            &PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."),
            &temp,
        );
    }
    std::fs::write(
        temp.join("cuda.h"),
        "typedef struct CUctx_st *CUcontext;\ntypedef struct CUstream_st *CUstream;\n",
    )
    .unwrap();
    let source = temp.join("geometry_info.c");
    std::fs::write(
        &source,
        r#"
#include <cugeo/geometry/cuda/api.h>
const char* cugeo_geometry_cuda_contract_digest(void) { return CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST; }
#include <cugeo/geometry/cuda/cuda_interop.h>
#include <string.h>

static cugeo_geometry_cuda_geometry_desc retained;

cugeo_geometry_cuda_status cugeo_geometry_cuda_build_info(uint32_t requested, cugeo_geometry_cuda_build_info_t* out, cugeo_geometry_cuda_diagnostic* d) {
    (void)requested; (void)d;
    out->provider=CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
    out->profile=CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
    out->qualification=CUGEO_GEOMETRY_CUDA_IMPLEMENTED_UNQUALIFIED;
    out->implementation="geometry info host double";
    out->build_contract_json="{}";
    return CUGEO_GEOMETRY_CUDA_SUCCESS;
}
cugeo_geometry_cuda_status cugeo_geometry_cuda_capabilities(uint32_t p, cugeo_geometry_cuda_capability* out, uint64_t capacity,
                                uint64_t* count, cugeo_geometry_cuda_diagnostic* d) {
    (void)p; (void)out; (void)capacity; (void)d; *count=0; return CUGEO_GEOMETRY_CUDA_SUCCESS;
}
cugeo_geometry_cuda_status cugeo_geometry_cuda_context_create(const char* expected, const cugeo_geometry_cuda_context_options* options, cugeo_geometry_cuda_context** out,
                                  cugeo_geometry_cuda_diagnostic* d) {
    (void)expected; (void)options; (void)d; *out=(cugeo_geometry_cuda_context*)1; return CUGEO_GEOMETRY_CUDA_SUCCESS;
}
void cugeo_geometry_cuda_context_release(cugeo_geometry_cuda_context* value) { (void)value; }
cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_upload(cugeo_geometry_cuda_context* context, const cugeo_geometry_cuda_geometry_desc* input,
                                   cugeo_geometry_cuda_geometry** out, cugeo_geometry_cuda_diagnostic* d) {
    (void)d;
    if (context!=(cugeo_geometry_cuda_context*)1) return CUGEO_GEOMETRY_CUDA_WRONG_OWNER;
    retained=*input; *out=(cugeo_geometry_cuda_geometry*)2; return CUGEO_GEOMETRY_CUDA_SUCCESS;
}
#ifndef OMIT_GEOMETRY_IMPORT
cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_import_arrow_device(cugeo_geometry_cuda_context* context,
    const cugeo_geometry_cuda_cuda_geoarrow_desc* input,cugeo_geometry_cuda_geometry** out,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* d) {
    (void)stats; (void)d;
    if (context!=(cugeo_geometry_cuda_context*)1) return CUGEO_GEOMETRY_CUDA_WRONG_OWNER;
    memset(&retained,0,sizeof(retained));
    retained.identity=input->identity; retained.kind=CUGEO_GEOMETRY_CUDA_WKB;
    retained.rows=input->identity.hi==504 ? 0 : input->identity.hi==503 ? 2 : 1;
    *out=(cugeo_geometry_cuda_geometry*)2; return CUGEO_GEOMETRY_CUDA_SUCCESS;
}
#endif
void cugeo_geometry_cuda_geometry_release(cugeo_geometry_cuda_geometry* value) { (void)value; }
#ifndef OMIT_GEOMETRY_INFO
cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_get_info(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* geometry,
                                     cugeo_geometry_cuda_geometry_info* out, cugeo_geometry_cuda_diagnostic* d) {
    if (context!=(cugeo_geometry_cuda_context*)1 || geometry!=(cugeo_geometry_cuda_geometry*)2) return CUGEO_GEOMETRY_CUDA_WRONG_OWNER;
    if (retained.identity.hi==999) {
        strcpy(d->message,"geometry info failure");
        return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
    }
    out->provider=CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
    out->profile=CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
    out->kind=retained.kind;
    out->family_mask=retained.kind==CUGEO_GEOMETRY_CUDA_POINT ? CUGEO_GEOMETRY_CUDA_FAMILY_POINT : CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON;
    out->axes_mask=CUGEO_GEOMETRY_CUDA_AXES_MASK_XY;
    out->present_family_mask=out->family_mask;
    out->present_axes_mask=out->axes_mask;
    out->rows=retained.rows; out->parts=retained.parts; out->rings=retained.rings;
    out->vertices=retained.vertices; out->identity=retained.identity;
    if (retained.identity.lo==77) {
        out->allocation_evidence=CUGEO_GEOMETRY_CUDA_GEOMETRY_ALLOCATION_HOST_ALLOCATOR;
        out->owned_device_bytes=8192;
    } else {
        out->allocation_evidence=CUGEO_GEOMETRY_CUDA_GEOMETRY_ALLOCATION_PHYSICAL_PIN;
        out->owned_device_bytes=4096+retained.kind;
    }
    if (retained.kind==CUGEO_GEOMETRY_CUDA_WKB) {
        out->parts=out->rings=out->vertices=0;
        out->family_mask=CUGEO_GEOMETRY_CUDA_FAMILY_GEOMETRYCOLLECTION;
        out->wkb_payload_bytes=9;
        if (retained.identity.hi==501) {
            out->family_mask=CUGEO_GEOMETRY_CUDA_FAMILY_POINT;out->parts=out->vertices=1;out->wkb_payload_bytes=21;
        } else if (retained.identity.hi==503 || retained.identity.hi==504) {
            out->family_mask=0;out->wkb_payload_bytes=0;
            if (!retained.rows) out->axes_mask=0;
        }
        out->present_family_mask=out->family_mask;
        out->present_axes_mask=out->family_mask ? out->axes_mask : 0;
    }
    switch (retained.identity.hi) {
        case 101: out->axes_mask=0; break;
        case 102: out->axes_mask=1u<<31; break;
        case 103: out->parts=1; out->family_mask=CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON; break;
        case 104: out->parts=2; out->rings=1; out->family_mask=CUGEO_GEOMETRY_CUDA_FAMILY_POINT; break;
        case 105: case 106:
            out->axes_mask=0; out->family_mask=0; out->present_axes_mask=0; out->present_family_mask=0; break;
        case 107: out->allocation_evidence=0; break;
        case 108: out->allocation_evidence=99; break;
        case 109: out->allocation_evidence=CUGEO_GEOMETRY_CUDA_GEOMETRY_ALLOCATION_HOST_ALLOCATOR+1; break;
        case 110: out->allocation_evidence=CUGEO_GEOMETRY_CUDA_GEOMETRY_ALLOCATION_PHYSICAL_PIN|CUGEO_GEOMETRY_CUDA_GEOMETRY_ALLOCATION_HOST_ALLOCATOR; break;
        case 111: out->storage_facts=2; break;
        case 112: out->present_axes_mask=0; break;
        case 113: out->present_axes_mask=1u<<31; break;
        case 114: out->present_family_mask=CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON; break;
        case 201: out->struct_size=sizeof(*out)-1; break;
        case 202: out->provider=CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_OXIDE; break;
        case 203: out->rows++; break;
        case 204: out->reserved[0]=1; break;
        case 205: out->wkb_payload_bytes=1; break;
        case 551: out->empty_parts=1; break;
        case 552: out->family_mask=128; break;
        case 553: out->vertices=10; break;
        case 554: out->wkb_payload_bytes=UINT64_MAX; break;
        case 555: out->axes_mask=0; break;
        default: break;
    }
    return CUGEO_GEOMETRY_CUDA_SUCCESS;
}
#endif
void cugeo_geometry_cuda_index_release(cugeo_geometry_cuda_index* value) { (void)value; }
void cugeo_geometry_cuda_result_release(cugeo_geometry_cuda_result* value) { (void)value; }
cugeo_geometry_cuda_status cugeo_geometry_cuda_index_prepare(cugeo_geometry_cuda_context* c, cugeo_geometry_cuda_geometry* g, const cugeo_geometry_cuda_group_keys* k,
                                 cugeo_geometry_cuda_index** out, cugeo_geometry_cuda_stats* s, cugeo_geometry_cuda_diagnostic* d) {
    (void)c;(void)g;(void)k;(void)out;(void)s;(void)d; return CUGEO_GEOMETRY_CUDA_UNSUPPORTED;
}
cugeo_geometry_cuda_status cugeo_geometry_cuda_evaluate_pairs(cugeo_geometry_cuda_context* c, cugeo_geometry_cuda_geometry* p, cugeo_geometry_cuda_geometry* r,
                                  const cugeo_geometry_cuda_pairs_request* q, cugeo_geometry_cuda_result** out,
                                  cugeo_geometry_cuda_stats* s, cugeo_geometry_cuda_diagnostic* d) {
    (void)c;(void)p;(void)r;(void)q;(void)out;(void)s;(void)d; return CUGEO_GEOMETRY_CUDA_UNSUPPORTED;
}
cugeo_geometry_cuda_status cugeo_geometry_cuda_result_get_info(cugeo_geometry_cuda_result* r, cugeo_geometry_cuda_result_info* out, cugeo_geometry_cuda_diagnostic* d) {
    (void)r;(void)out;(void)d; return CUGEO_GEOMETRY_CUDA_UNSUPPORTED;
}
cugeo_geometry_cuda_status cugeo_geometry_cuda_result_copy_booleans_host(cugeo_geometry_cuda_result* r, uint8_t* v, uint8_t* n,
                                             uint64_t c, cugeo_geometry_cuda_diagnostic* d) {
    (void)r;(void)v;(void)n;(void)c;(void)d; return CUGEO_GEOMETRY_CUDA_UNSUPPORTED;
}
cugeo_geometry_cuda_status cugeo_geometry_cuda_result_copy_counts_host(cugeo_geometry_cuda_result* r, int64_t* k, uint8_t* n, int64_t* c,
                                           uint64_t z, cugeo_geometry_cuda_diagnostic* d) {
    (void)r;(void)k;(void)n;(void)c;(void)z;(void)d; return CUGEO_GEOMETRY_CUDA_UNSUPPORTED;
}
"#,
    )
    .unwrap();
    let mut code = std::fs::read_to_string(&source).unwrap();
    if omit == Some("cugeo_geometry_cuda_contract_digest") {
        code = code.replace(
            "const char* cugeo_geometry_cuda_contract_digest(void) { return CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST; }",
            "",
        );
    }
    if omit == Some("mismatched_contract") {
        code = code.replace(
            "return CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST;",
            "return \"different\";",
        );
        code = code.replacen("    (void)requested; (void)d;", "    __builtin_trap();", 1);
    }
    let mut directories = vec![include.join("cugeo/geometry/cuda")];
    while let Some(directory) = directories.pop() {
        for entry in std::fs::read_dir(directory).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                directories.push(path);
            } else if path.extension().is_some_and(|ext| ext == "h") {
                let header = std::fs::read_to_string(path).unwrap();
                for section in header.split("CUGEO_GEOMETRY_CUDA_API ").skip(1) {
                    let declaration = section.split(';').next().unwrap().trim();
                    if !(declaration.starts_with("cugeo_geometry_cuda_status ")
                        || declaration.starts_with("void "))
                    {
                        continue;
                    }
                    let name = declaration
                        .split('(')
                        .next()
                        .unwrap()
                        .split_whitespace()
                        .last()
                        .unwrap();
                    if !name.starts_with("cugeo_geometry_cuda_")
                        || omit == Some(name)
                        || code.contains(&format!("{name}("))
                    {
                        continue;
                    }
                    let body = if declaration.starts_with("void ") {
                        ""
                    } else {
                        "return CUGEO_GEOMETRY_CUDA_UNSUPPORTED;"
                    };
                    code.push_str(&format!("\n{declaration} {{ {body} }}\n"));
                }
            }
        }
    }
    std::fs::write(&source, code).unwrap();
    let library = temp.join("libgeometry_info.so");
    let mut command = Command::new("cc");
    command
        .args(["-std=c11", "-shared", "-fPIC", "-Werror"])
        .arg("-I")
        .arg(&include)
        .arg("-I")
        .arg(&temp)
        .arg(&source);
    if omit == Some("cugeo_geometry_cuda_geometry_get_info") {
        command.arg("-DOMIT_GEOMETRY_INFO");
    }
    if omit == Some("cugeo_geometry_cuda_geometry_import_arrow_device") {
        command.arg("-DOMIT_GEOMETRY_IMPORT");
    }
    let output = command.arg("-o").arg(&library).output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    TestLibrary {
        path: library,
        directory: temp,
    }
}

fn identity(hi: u64, lo: u64, srid: i32) -> GeometryIdentity {
    GeometryIdentity {
        hi,
        lo,
        assurance_hi: hi,
        assurance_lo: lo,
        assurance: 1,
        srid,
        srid_mode: cugeo_geometry_cuda::raw::SRID_UNIFORM,
    }
}

fn point_info(
    context: &cugeo_geometry_cuda::Context,
    identity: GeometryIdentity,
) -> cugeo_geometry_cuda::Result<cugeo_geometry_cuda::GeometryInfo> {
    context
        .upload(&HostGeometry::Points {
            coordinates: &[1.0, 2.0, 0.0, 0.0],
            states: &[2],
            dimensions: &[0],
            identity,
        })?
        .info()
}

fn region_info(
    context: &cugeo_geometry_cuda::Context,
    identity: GeometryIdentity,
) -> cugeo_geometry_cuda::Result<cugeo_geometry_cuda::GeometryInfo> {
    context
        .upload(&HostGeometry::Regions {
            coordinates: &[
                0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            states: &[2],
            dimensions: &[0],
            families: &[3],
            row_parts: &[0, 1],
            part_rings: &[0, 1],
            ring_coordinates: &[0, 4],
            identity,
        })?
        .info()
}

#[test]
fn geometry_info_reports_complete_owned_and_external_evidence() {
    let library = build_double(None);
    let client = unsafe { Client::load(&library.path, Provider::CudaCpp) }.unwrap();
    let context = client.context(ContextOptions::default()).unwrap();
    let point_identity = identity(10, 20, 4326);
    let points = context
        .upload(&HostGeometry::Points {
            coordinates: &[1.0, 2.0, 0.0, 0.0],
            states: &[2],
            dimensions: &[0],
            identity: point_identity,
        })
        .unwrap();
    let point_info = points.info().unwrap();
    assert_eq!(point_info.provider, raw::PROVIDER_CUDA_CPP);
    assert_eq!(point_info.profile, raw::PROFILE_POSTGIS);
    assert_eq!(point_info.kind, raw::POINT);
    assert_eq!(point_info.family_mask, raw::FAMILY_POINT);
    assert_eq!(point_info.axes_mask, raw::AXES_MASK_XY);
    assert_eq!(
        (point_info.present_family_mask, point_info.present_axes_mask),
        (raw::FAMILY_POINT, raw::AXES_MASK_XY)
    );
    assert_eq!(point_info.srid(), 4326);
    assert_eq!(
        (
            point_info.rows,
            point_info.parts,
            point_info.rings,
            point_info.vertices
        ),
        (1, 0, 0, 1)
    );
    assert_eq!(point_info.identity, point_identity);
    assert_eq!(
        point_info.allocation_evidence,
        raw::GEOMETRY_ALLOCATION_PHYSICAL_PIN
    );
    assert_eq!(point_info.owned_device_bytes, 4097);
    let borrowed = points.as_raw();
    assert_eq!(borrowed.as_ptr() as usize, 2);

    let region_identity = identity(30, 77, 3857);
    let regions = context
        .upload(&HostGeometry::Regions {
            coordinates: &[
                0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            states: &[2],
            dimensions: &[0],
            families: &[3],
            row_parts: &[0, 1],
            part_rings: &[0, 1],
            ring_coordinates: &[0, 4],
            identity: region_identity,
        })
        .unwrap();
    let region_info = regions.info().unwrap();
    assert_eq!(region_info.kind, raw::REGION);
    assert_eq!(region_info.family_mask, raw::FAMILY_POLYGON);
    assert_eq!(region_info.srid(), 3857);
    assert_eq!(
        (
            region_info.rows,
            region_info.parts,
            region_info.rings,
            region_info.vertices
        ),
        (1, 1, 1, 4)
    );
    assert_eq!(region_info.identity, region_identity);
    // Storage held through an application device allocator.
    assert_eq!(
        region_info.allocation_evidence,
        raw::GEOMETRY_ALLOCATION_HOST_ALLOCATOR
    );
    assert_eq!(region_info.owned_device_bytes, 8192);
}

#[test]
fn geometry_info_maps_diagnostics_and_load_rejects_a_missing_symbol() {
    let library = build_double(None);
    let client = unsafe { Client::load(&library.path, Provider::CudaCpp) }.unwrap();
    let context = client.context(ContextOptions::default()).unwrap();
    let geometry = context
        .upload(&HostGeometry::Points {
            coordinates: &[0.0; 4],
            states: &[2],
            dimensions: &[0],
            identity: identity(999, 1, 0),
        })
        .unwrap();
    let error = geometry.info().unwrap_err();
    assert_eq!(error.status, 3);
    assert_eq!(error.message, "geometry info failure");

    let missing = build_double(Some("cugeo_geometry_cuda_geometry_get_info"));
    let error = unsafe { Client::load(&missing.path, Provider::CudaCpp) }
        .err()
        .unwrap();
    assert_eq!(error.status, raw::UNSUPPORTED);
    assert!(error
        .message
        .contains("cugeo_geometry_cuda_geometry_get_info"));
}

#[test]
fn geometry_info_rejects_every_hostile_success_invariant_class() {
    let library = build_double(None);
    let client = unsafe { Client::load(&library.path, Provider::CudaCpp) }.unwrap();
    let context = client.context(ContextOptions::default()).unwrap();

    for hi in [
        101, 102, 103, 107, 109, 110, 111, 112, 113, 114, 201, 202, 203, 204, 205,
    ] {
        let error = point_info(&context, identity(hi, 1, 4326)).unwrap_err();
        assert_eq!(error.status, 3, "hostile point metadata case {hi}");
    }
    for (hi, lo) in [(104, 1), (108, 77)] {
        let error = region_info(&context, identity(hi, lo, 4326)).unwrap_err();
        assert_eq!(error.status, 3, "hostile region metadata case {hi}");
    }

    let zero_identity = identity(0, 0, 4326);
    assert_eq!(point_info(&context, zero_identity).unwrap_err().status, 3);
    let mut unknown_assurance = identity(301, 1, 4326);
    unknown_assurance.assurance = raw::ASSURANCE_INVALID + 1;
    assert_eq!(
        point_info(&context, unknown_assurance).unwrap_err().status,
        3
    );
    let mut unknown_mode = identity(303, 1, 0);
    unknown_mode.srid_mode = raw::SRID_PER_VALUE + 1;
    assert_eq!(point_info(&context, unknown_mode).unwrap_err().status, 3);
    let mut conflicting_labels = identity(304, 1, 4326);
    conflicting_labels.srid_mode = raw::SRID_PER_VALUE;
    assert_eq!(
        point_info(&context, conflicting_labels).unwrap_err().status,
        3
    );
    let mut mismatched_assurance = identity(302, 1, 4326);
    mismatched_assurance.assurance_hi += 1;
    assert_eq!(
        point_info(&context, mismatched_assurance)
            .unwrap_err()
            .status,
        3
    );
}

#[test]
fn geometry_info_accepts_canonical_empty_point_and_region_evidence() {
    let library = build_double(None);
    let client = unsafe { Client::load(&library.path, Provider::CudaCpp) }.unwrap();
    let context = client.context(ContextOptions::default()).unwrap();

    let empty_point = context
        .upload(&HostGeometry::Points {
            coordinates: &[],
            states: &[],
            dimensions: &[],
            identity: identity(105, 1, 4326),
        })
        .unwrap()
        .info()
        .unwrap();
    assert_eq!((empty_point.rows, empty_point.vertices), (0, 0));
    assert_eq!((empty_point.family_mask, empty_point.axes_mask), (0, 0));

    let empty_region = context
        .upload(&HostGeometry::Regions {
            coordinates: &[],
            states: &[],
            dimensions: &[],
            families: &[],
            row_parts: &[0],
            part_rings: &[0],
            ring_coordinates: &[0],
            identity: identity(106, 1, 4326),
        })
        .unwrap()
        .info()
        .unwrap();
    assert_eq!(
        (
            empty_region.rows,
            empty_region.parts,
            empty_region.rings,
            empty_region.vertices
        ),
        (0, 0, 0, 0)
    );
    assert_eq!((empty_region.family_mask, empty_region.axes_mask), (0, 0));
}

#[test]
fn geometry_info_accepts_unchecked_and_invalid_assurance() {
    let library = build_double(None);
    let client = unsafe { Client::load(&library.path, Provider::CudaCpp) }.unwrap();
    let context = client.context(ContextOptions::default()).unwrap();

    for (hi, tag) in [(401, raw::ASSURANCE_MISSING), (402, raw::ASSURANCE_INVALID)] {
        let mut unchecked = identity(hi, 1, 4326);
        unchecked.assurance = tag;
        unchecked.assurance_hi = 0;
        unchecked.assurance_lo = 0;
        assert_eq!(point_info(&context, unchecked).unwrap().identity, unchecked);
        assert_eq!(
            region_info(&context, unchecked).unwrap().identity,
            unchecked
        );
    }
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDA_TEST_LIBRARY; run tools/live_tests.py"]
fn installed_library_loads_the_complete_binding_without_a_context() {
    let library = std::env::var_os("CUGEO_GEOMETRY_CUDA_TEST_LIBRARY")
        .expect("CUGEO_GEOMETRY_CUDA_TEST_LIBRARY is required");
    let client = unsafe { Client::load(library, Provider::CudaCpp) }.unwrap();
    assert_eq!(client.build_info().provider, raw::PROVIDER_CUDA_CPP);
    assert_eq!(client.build_info().profile, raw::PROFILE_POSTGIS);
}

#[test]
fn load_requires_symbols_across_every_binding_api_group() {
    for symbol in [
        "cugeo_geometry_cuda_contract_digest",
        "cugeo_geometry_cuda_evaluate_dwithin_pairs",
        "cugeo_geometry_cuda_result_copy_selection_host",
        "cugeo_geometry_cuda_pair_cursor_next",
        "cugeo_geometry_cuda_execute_prepared_submit",
        "cugeo_geometry_cuda_result_borrow_rows_device",
        "cugeo_geometry_cuda_evaluate_pairing",
        "cugeo_geometry_cuda_execute_prepared",
        "cugeo_geometry_cuda_reduce_prepared_point_regions_device_submit",
        "cugeo_geometry_cuda_job_cancel",
        "cugeo_geometry_cuda_context_cuda_identity",
        "cugeo_geometry_cuda_context_get_memory_info",
        "cugeo_geometry_cuda_evaluate_point_region",
        "cugeo_geometry_cuda_geometry_import_arrow_device",
        "cugeo_geometry_cuda_geometry_decode_wkb_host",
    ] {
        let library = build_double(Some(symbol));
        let error = unsafe { Client::load(&library.path, Provider::CudaCpp) }
            .err()
            .unwrap();
        assert_eq!(error.status, raw::UNSUPPORTED, "{symbol}");
        assert!(error.message.contains(symbol), "{}", error.message);
    }
}

#[test]
fn geometry_info_accepts_wkb_and_rejects_hostile_wkb_evidence() {
    let library = build_double(None);
    let client = unsafe { Client::load(&library.path, Provider::CudaCpp) }.unwrap();
    let context = client.context(ContextOptions::default()).unwrap();
    // The trusted fake's import boundary acquires a provider-chosen handle;
    // only the real binding's metadata validation is exercised, not import execution.
    let acquire = |hi| unsafe {
        context.import_arrow_device(
            &raw::ArrowSchema::default(),
            &raw::ArrowDeviceArray::default(),
            raw::ANY,
            identity(hi, 1, 4326),
        )
    };
    for (hi, rows, family, payload) in [
        (501, 1, raw::FAMILY_POINT, 21),
        (502, 1, raw::FAMILY_GEOMETRYCOLLECTION, 9),
        (503, 2, 0, 0),
        (504, 0, 0, 0),
    ] {
        let (geometry, _) = acquire(hi).unwrap();
        let info = geometry.info().unwrap();
        assert_eq!(
            (info.kind, info.rows, info.family_mask),
            (raw::WKB, rows, family)
        );
        assert_eq!(info.wkb_payload_bytes, payload);
        assert_eq!(info.identity, identity(hi, 1, 4326));
    }
    for hi in [551, 552, 553, 554, 555] {
        assert_eq!(
            acquire(hi).err().unwrap().status,
            3,
            "hostile WKB metadata {hi}"
        );
    }
}

#[test]
fn load_rejects_contract_mismatch_before_descriptor_discovery() {
    let library = build_double(Some("mismatched_contract"));
    let error = unsafe { Client::load(&library.path, Provider::CudaCpp) }
        .err()
        .expect("mismatched contract must be rejected");
    assert_eq!(error.status, raw::UNSUPPORTED);
}

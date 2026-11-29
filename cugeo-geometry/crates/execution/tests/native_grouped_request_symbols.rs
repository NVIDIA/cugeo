// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

#[path = "../src/data/c_abi/build_component_schemas.rs"]
mod build_component_schemas;
use build_component_schemas::BUILD_COMPONENT_SCHEMA_IDENTITIES;

use cugeo_geometry_execution::failure::RefusalClass;
use cugeo_geometry_execution::{
    data::c_abi::CugeoGeometryCudfDigest256,
    grouped_request::GroupedRequestLimits,
    native_grouped_request::{
        NativeGroupedRequestRuntime, NativeGroupedResources, NativeGroupedRuntimeConfig,
    },
    source::LocalFileCatalog,
};
use cugeo_geometry_plan::{DataType, ValueType};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{path::PathBuf, process::Command};

fn c_type_digest(value: &ValueType) -> String {
    #[derive(Serialize)]
    struct Envelope<'a> {
        domain: &'static str,
        value: &'a ValueType,
    }

    Sha256::digest(
        serde_json::to_vec(&Envelope {
            domain: "spatial-execution/value-type",
            value,
        })
        .unwrap(),
    )
    .iter()
    .map(|byte| format!("0x{byte:02x}"))
    .collect::<Vec<_>>()
    .join(",")
}

fn compile_fake_dso(tag: &str) -> PathBuf {
    let directory = std::env::temp_dir().join(format!(
        "cugeo-geometry-cudf-grouped-request-symbols-{tag}-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&directory).unwrap();
    let source = directory.join("fake.c");
    let source_text = r#"
#include <cugeo/geometry/cudf/api.h>
#include <cugeo/geometry/cuda/api.h>
#include <string.h>
#include <stdlib.h>

#ifndef OMIT_SPATIAL_CONTRACT
const char* cugeo_geometry_cudf_spatial_contract_digest(void) {
#if defined(NULL_SPATIAL_CONTRACT)
  return NULL;
#elif defined(WRONG_SPATIAL_CONTRACT)
  return "0000000000000000000000000000000000000000000000000000000000000000";
#else
  return CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST;
#endif
}
#endif

static cugeo_geometry_cudf_build_component components[CUGEO_GEOMETRY_CUDF_MAX_BUILD_COMPONENTS];
/* 0 = valid SDK records; 1 = ten records only; 2 = wrong provider name;
 * 3 = empty profile version; 4 = zero provider digest; 5 = non-UTF-8
 * libcudf version; 6 = nonzero component reserved word; 7 = records of the
 * incorrect exact struct size; 8-10 = invalid schema identities;
 * 11 = wrong exported public-contract digest. */
static int identity_mode;
void fake_set_identity_mode(int mode) { identity_mode = mode; }
/* Each call below fails with the status its fake_set_*_status chose. */
static cugeo_geometry_cudf_status identity_status, reserve_status, staging_status;
void fake_set_identity_status(int32_t s) { identity_status=(cugeo_geometry_cudf_status)s; }
void fake_set_reserve_status(int32_t s) { reserve_status=(cugeo_geometry_cudf_status)s; }
void fake_set_staging_status(int32_t s) { staging_status=(cugeo_geometry_cudf_status)s; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_get_build_identity(const uint8_t* expected, uint64_t length, cugeo_geometry_cudf_build_identity_info* out, cugeo_geometry_cudf_diagnostic* d) {
  if(expected==NULL || length!=64) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  if(memcmp(expected,CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST,64)!=0) return CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH;
  memcpy(out->contract_digest,CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST,64);
  if(identity_mode==11) out->contract_digest[63]^=1;
#if defined(OMIT_SPATIAL_CONTRACT) || defined(NULL_SPATIAL_CONTRACT) || defined(WRONG_SPATIAL_CONTRACT) || defined(OMIT_FILEGDB_OPEN) || defined(OMIT_KML_OPEN) || defined(OMIT_OSM_PBF_OPEN)
  abort();
#endif
  if(identity_status!=CUGEO_GEOMETRY_CUDF_SUCCESS){d->status=identity_status;return identity_status;}
  static const uint8_t provider[]="fake-provider",profile[]="fake-profile",pname[]="cuda-provider",fname[]="cuda-profile",wrong[]="cuda-providex",bad[]="\xff";
  static const char* const names[CUGEO_GEOMETRY_CUDF_BUILD_SOURCE_CLOSURE]={"libcudf","rmm","cccl","cuda-runtime","cuda-toolkit","cugeo-geometry-cuda","compiler-abi","architecture","patch-manifest","source-closure"};
  static const char* const versions[CUGEO_GEOMETRY_CUDF_BUILD_SOURCE_CLOSURE]={"26.12.0","26.12.0","3.6.0.0","13.1.115","13.1.115","0.1.0","@SCHEMA7@","@SCHEMA8@","@SCHEMA9@","@SCHEMA10@"};
  for(uint32_t i=0;i<CUGEO_GEOMETRY_CUDF_MAX_BUILD_COMPONENTS;++i){
    memset(&components[i],0,sizeof components[i]);
    components[i].struct_size=sizeof(cugeo_geometry_cudf_build_component);
    components[i].component_kind=i+1;memset(components[i].identity.bytes,(int)(i+1),32);
    if(i<CUGEO_GEOMETRY_CUDF_BUILD_SOURCE_CLOSURE){components[i].name=(cugeo_geometry_cudf_bytes){(const uint8_t*)names[i],strlen(names[i])};components[i].version=(cugeo_geometry_cudf_bytes){(const uint8_t*)versions[i],strlen(versions[i])};}
  }
  if(identity_mode==8) components[6].version=(cugeo_geometry_cudf_bytes){0,0};
  if(identity_mode==9) components[7].version=(cugeo_geometry_cudf_bytes){(const uint8_t*)"unknown",7};
  if(identity_mode==10) components[8].version=(cugeo_geometry_cudf_bytes){(const uint8_t*)versions[9],strlen(versions[9])};
  if(identity_mode==5) components[0].version=(cugeo_geometry_cudf_bytes){bad,1};
  if(identity_mode==6) components[2].reserved[1]=7;
  if(identity_mode==7) for(uint32_t i=0;i<CUGEO_GEOMETRY_CUDF_MAX_BUILD_COMPONENTS;++i) components[i].struct_size-=1;
  components[CUGEO_GEOMETRY_CUDF_BUILD_CUDA_PROVIDER-1].name=(cugeo_geometry_cudf_bytes){identity_mode==2?wrong:pname,sizeof(pname)-1};components[CUGEO_GEOMETRY_CUDF_BUILD_CUDA_PROVIDER-1].version=(cugeo_geometry_cudf_bytes){provider,13};
  components[CUGEO_GEOMETRY_CUDF_BUILD_CUDA_PROFILE-1].name=(cugeo_geometry_cudf_bytes){fname,sizeof(fname)-1};components[CUGEO_GEOMETRY_CUDF_BUILD_CUDA_PROFILE-1].version=(cugeo_geometry_cudf_bytes){profile,identity_mode==3?0u:12u};
  if(identity_mode==4) memset(components[CUGEO_GEOMETRY_CUDF_BUILD_CUDA_PROVIDER-1].identity.bytes,0,32);
  out->component_count=identity_mode==1?CUGEO_GEOMETRY_CUDF_BUILD_SOURCE_CLOSURE:CUGEO_GEOMETRY_CUDF_MAX_BUILD_COMPONENTS;out->components=components;
  memset(out->complete_backend_digest.bytes, 0x5a, 32); d->status = CUGEO_GEOMETRY_CUDF_SUCCESS; return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
/* The policy setter stores the policy, or fails with the status
 * fake_set_policy_status chose; device 0's reserve is 8192 bytes until
 * fake_set_reserve changes it, and its free bytes 0 until
 * fake_set_device_free does. */
static uint32_t reserve_policy = 99;
static cugeo_geometry_cudf_status policy_status = CUGEO_GEOMETRY_CUDF_SUCCESS;
static uint64_t device_reserve = 8192u;
uint32_t fake_reserve_policy(void) { return reserve_policy; }
void fake_set_policy_status(int32_t s) { policy_status=(cugeo_geometry_cudf_status)s; }
void fake_set_reserve(uint64_t r) { device_reserve=r; }
static uint64_t device_free;
void fake_set_device_free(uint64_t f) { device_free=f; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_device_free_get(int32_t o, uint64_t* f, cugeo_geometry_cudf_diagnostic* d) { *f=o==0?device_free:0u;d->status=CUGEO_GEOMETRY_CUDF_SUCCESS;return CUGEO_GEOMETRY_CUDF_SUCCESS; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_device_reserve_policy_set(uint32_t p, cugeo_geometry_cudf_diagnostic* d) { if(policy_status!=CUGEO_GEOMETRY_CUDF_SUCCESS){d->status=policy_status;return policy_status;} reserve_policy=p;d->status=CUGEO_GEOMETRY_CUDF_SUCCESS;return CUGEO_GEOMETRY_CUDF_SUCCESS; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_device_reserve_release(int32_t o, uint64_t* r, cugeo_geometry_cudf_diagnostic* d) { *r=o==0?4096u:0u;d->status=CUGEO_GEOMETRY_CUDF_SUCCESS;return CUGEO_GEOMETRY_CUDF_SUCCESS; }
static cugeo_geometry_cudf_status trim_status;
static uint64_t io_pinned_cached_bytes = 12288u;
uint64_t fake_io_pinned_cached_bytes(void) { return io_pinned_cached_bytes; }
void fake_set_io_pinned_cached_bytes(uint64_t bytes) { io_pinned_cached_bytes = bytes; }
static int live_contexts;
void fake_set_trim_status(int32_t s) { trim_status=(cugeo_geometry_cudf_status)s; }
#ifndef OMIT_IO_TRIM
cugeo_geometry_cudf_status cugeo_geometry_cudf_io_pinned_cache_trim(int32_t o, uint64_t* r, cugeo_geometry_cudf_diagnostic* d) { const char* s=getenv("FAKE_IO_TRIM_STATUS");cugeo_geometry_cudf_status status=s?(cugeo_geometry_cudf_status)atoi(s):trim_status;if(live_contexts)status=CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH;(void)o;*r=0;if(status==CUGEO_GEOMETRY_CUDF_SUCCESS){*r=io_pinned_cached_bytes;io_pinned_cached_bytes=0;}d->status=status;return status; }
#endif
cugeo_geometry_cudf_status cugeo_geometry_cudf_device_reserve_get(int32_t o, uint64_t* r, cugeo_geometry_cudf_diagnostic* d) { if(reserve_status!=CUGEO_GEOMETRY_CUDF_SUCCESS){*r=0;d->status=reserve_status;return reserve_status;} *r=o==0?device_reserve:0u;d->status=CUGEO_GEOMETRY_CUDF_SUCCESS;return CUGEO_GEOMETRY_CUDF_SUCCESS; }
static uint64_t pool_size = UINT64_MAX;
uint64_t fake_pool_size(void) { return pool_size; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_pinned_host_pool_size_set(uint64_t b, cugeo_geometry_cudf_diagnostic* d) { pool_size=b;d->status=CUGEO_GEOMETRY_CUDF_SUCCESS;return CUGEO_GEOMETRY_CUDF_SUCCESS; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_pinned_host_staging_get(cugeo_geometry_cudf_pinned_host_staging_info* o, cugeo_geometry_cudf_diagnostic* d) { if(staging_status!=CUGEO_GEOMETRY_CUDF_SUCCESS){d->status=staging_status;return staging_status;} if(o->struct_size!=sizeof *o){d->status=CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;} o->wrapped=1;o->pageable_permitted=1;o->default_pool_unreserved=0;o->pinned_allocations=5;o->pageable_allocations=3;o->pageable_live=1;o->pageable_retained=0;o->host_allocation_failures=2;d->status=CUGEO_GEOMETRY_CUDF_SUCCESS;return CUGEO_GEOMETRY_CUDF_SUCCESS; }
static cugeo_geometry_cudf_status producer_status;
static cugeo_geometry_cudf_context* created_context;
static cugeo_geometry_cudf_context* producer_context;
static uint64_t producer_stream;
uintptr_t fake_created_context(void) { return (uintptr_t)created_context; }
uintptr_t fake_producer_context(void) { return (uintptr_t)producer_context; }
uint64_t fake_producer_stream(void) { return producer_stream; }
void fake_set_producer_status(int32_t s) { producer_status=(cugeo_geometry_cudf_status)s; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_context_bind_input_stream(cugeo_geometry_cudf_context* c, uint32_t b, cugeo_geometry_cudf_diagnostic* d) { (void)c;(void)b;d->status=CUGEO_GEOMETRY_CUDF_SUCCESS;return CUGEO_GEOMETRY_CUDF_SUCCESS; }
#ifndef OMIT_CUDF_PRODUCER
cugeo_geometry_cudf_status cugeo_geometry_cudf_context_order_cudf_producer(cugeo_geometry_cudf_context* c, uint64_t s, cugeo_geometry_cudf_diagnostic* d) { producer_context=c;producer_stream=s;d->status=producer_status;return producer_status; }
#endif
static cugeo_geometry_cudf_context_desc saved_context;
static int live_contexts;
cugeo_geometry_cudf_status cugeo_geometry_cudf_context_create(const cugeo_geometry_cudf_context_desc* a, cugeo_geometry_cudf_context** b, cugeo_geometry_cudf_diagnostic* d) { saved_context=*a;*b=(cugeo_geometry_cudf_context*)1;created_context=*b;++live_contexts;d->status=CUGEO_GEOMETRY_CUDF_SUCCESS;return CUGEO_GEOMETRY_CUDF_SUCCESS; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_context_get_info(cugeo_geometry_cudf_context* a, cugeo_geometry_cudf_context_info* b, cugeo_geometry_cudf_diagnostic* d) { (void)a;b->device_ordinal=saved_context.device_ordinal;b->maximum_rows=saved_context.maximum_rows;b->process_id=saved_context.process_id;b->pinned_host_policy=saved_context.pinned_host_policy;b->input_device_bytes=saved_context.input_device_bytes;b->spatial_device_bytes=saved_context.spatial_device_bytes;b->relational_device_bytes=saved_context.relational_device_bytes;b->export_device_bytes=saved_context.export_device_bytes;b->composite_device_bytes=saved_context.composite_device_bytes;b->pinned_host_bytes=saved_context.pinned_host_bytes;b->device_memory_limit_bytes=saved_context.device_memory_limit_bytes;b->cuda_context=1;b->execution_stream=2;b->context_identity.hi=3;b->context_identity.lo=4;b->complete_backend_digest=saved_context.complete_backend_digest;d->status=CUGEO_GEOMETRY_CUDF_SUCCESS;return CUGEO_GEOMETRY_CUDF_SUCCESS; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_context_get_device_memory(cugeo_geometry_cudf_context* a, cugeo_geometry_cudf_device_memory_info* b, cugeo_geometry_cudf_diagnostic* d) { (void)a;b->available_bytes=UINT64_MAX;d->status=CUGEO_GEOMETRY_CUDF_SUCCESS;return CUGEO_GEOMETRY_CUDF_SUCCESS; }
/* A reservation records its request and the input sources opened before
 * it, and reports fake_set_reservation's outcome with a target of
 * min(request, 8 GiB), or fails with its status after filling a REFUSED
 * record. */
static int sources_opened;
static uint32_t reservation_outcome = CUGEO_GEOMETRY_CUDF_DEVICE_RESERVATION_RESERVED;
static cugeo_geometry_cudf_status reservation_status;
static uint64_t reservation_requested;
static int reservations;
static int sources_opened_at_reservation = -1;
void fake_set_reservation(uint32_t outcome, int32_t s) { reservation_outcome=outcome;reservation_status=(cugeo_geometry_cudf_status)s; }
uint64_t fake_reservation_requested(void) { return reservation_requested; }
int32_t fake_reservations(void) { return reservations; }
int32_t fake_sources_opened(void) { return sources_opened; }
int32_t fake_sources_opened_at_reservation(void) { return sources_opened_at_reservation; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_device_reserve_grow(cugeo_geometry_cudf_context* c, uint64_t bytes, cugeo_geometry_cudf_device_reservation* o, cugeo_geometry_cudf_diagnostic* d) { (void)c;++reservations;sources_opened_at_reservation=sources_opened;reservation_requested=bytes;o->requested_bytes=bytes;o->target_bytes=bytes<(8ull<<30)?bytes:(8ull<<30);o->reserve_before_bytes=4096u;o->reserve_after_bytes=o->target_bytes;o->elapsed_ns=1500000u;o->outcome=reservation_status==CUGEO_GEOMETRY_CUDF_SUCCESS?reservation_outcome:CUGEO_GEOMETRY_CUDF_DEVICE_RESERVATION_REFUSED;o->cuda_status=reservation_outcome==CUGEO_GEOMETRY_CUDF_DEVICE_RESERVATION_REFUSED?2:0;d->status=reservation_status;return reservation_status; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_context_borrow_cugeo_geometry_cuda(cugeo_geometry_cudf_context* a, cugeo_geometry_cuda_context** b, cugeo_geometry_cudf_diagnostic* d) { (void)a;*b=0;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_context_decode_wkb_device(cugeo_geometry_cudf_context* a,const void* b,cugeo_geometry_cudf_decode_options o,cugeo_geometry_cudf_decode_rejections* r,void** c,void* i,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)b;(void)o;(void)r;(void)i;*c=0;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
void cugeo_geometry_cudf_spatial_geometry_release(void* a) { (void)a; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_geoparquet_write(cugeo_geometry_cudf_context* a,const cugeo_geometry_cudf_geoparquet_write_desc* b,cugeo_geometry_cudf_geoparquet_write_info* c,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)b;(void)c;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_scan_wkb_dimensions(cugeo_geometry_cudf_table* a,uint64_t b,uint32_t* c,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)b;*c=0;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
void cugeo_geometry_cudf_context_release(cugeo_geometry_cudf_context* a) { (void)a;--live_contexts; }
/* A program, its table and its result complete only after
 * fake_set_executes(1): one Int64 column of three rows, and a result echoing
 * the identities its execution asked for. */
static int executes;
void fake_set_executes(int e) { executes=e; }
static cugeo_geometry_cudf_digest256 program_seal, program_contract;
static cugeo_geometry_cudf_program_field output_field;
static cugeo_geometry_cudf_result_contract_identity result_contract;
static cugeo_geometry_cudf_identity result_version, result_owner, row_domain_version, row_domain_owner;
cugeo_geometry_cudf_status cugeo_geometry_cudf_program_compile_records(cugeo_geometry_cudf_context* a,const cugeo_geometry_cudf_program_desc* b,cugeo_geometry_cudf_program** c,cugeo_geometry_cudf_diagnostic* d) { (void)a;*c=0;if(!executes){d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;} program_seal=b->physical_program_seal;program_contract=b->result_contract_digest;output_field=b->fields[b->boundaries[b->boundary_count-1].field_offset];*c=(cugeo_geometry_cudf_program*)5;d->status=CUGEO_GEOMETRY_CUDF_SUCCESS;return CUGEO_GEOMETRY_CUDF_SUCCESS; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_program_get_info(cugeo_geometry_cudf_program* a,cugeo_geometry_cudf_program_info* b,cugeo_geometry_cudf_diagnostic* d) { (void)a;if(!executes){d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;} b->program_identity.hi=1;b->program_identity.lo=2;b->physical_program_seal=program_seal;b->result_contract_digest=program_contract;memset(b->bound_backend_digest.bytes,0x5a,32);d->status=CUGEO_GEOMETRY_CUDF_SUCCESS;return CUGEO_GEOMETRY_CUDF_SUCCESS; }
void cugeo_geometry_cudf_program_retain(cugeo_geometry_cudf_program* a) { (void)a; }
void cugeo_geometry_cudf_program_release(cugeo_geometry_cudf_program* a) { (void)a; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_external_owner_create(const cugeo_geometry_cudf_external_owner_desc* a,cugeo_geometry_cudf_external_owner** b,cugeo_geometry_cudf_diagnostic* d) { (void)a;*b=0;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_create_alias_owner(cugeo_geometry_cudf_table* a,cugeo_geometry_cudf_external_owner** b,cugeo_geometry_cudf_diagnostic* d) { (void)a;*b=0;if(!executes){d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;} *b=(cugeo_geometry_cudf_external_owner*)8;d->status=CUGEO_GEOMETRY_CUDF_SUCCESS;return CUGEO_GEOMETRY_CUDF_SUCCESS; }
void cugeo_geometry_cudf_external_owner_release(cugeo_geometry_cudf_external_owner* a) { (void)a; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_import_arrow(cugeo_geometry_cudf_context* c,const cugeo_geometry_cudf_arrow_table_import_desc* a,cugeo_geometry_cudf_table** b,cugeo_geometry_cudf_diagnostic* d) { (void)c;(void)a;*b=0;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_import_arrow_begin(cugeo_geometry_cudf_context* c,const cugeo_geometry_cudf_arrow_import_begin_desc* a,cugeo_geometry_cudf_arrow_import** b,cugeo_geometry_cudf_diagnostic* d) { (void)c;(void)a;*b=0;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_import_arrow_append(cugeo_geometry_cudf_arrow_import* a,const void* b,const cugeo_geometry_cudf_cuda_access* c,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)b;(void)c;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_import_arrow_finish(cugeo_geometry_cudf_arrow_import* a,cugeo_geometry_cudf_table** b,cugeo_geometry_cudf_diagnostic* d) { (void)a;*b=0;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
void cugeo_geometry_cudf_arrow_import_release(cugeo_geometry_cudf_arrow_import* a) { (void)a; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_select_source_columns(cugeo_geometry_cudf_table* a,const uint64_t* o,uint64_t n,const cugeo_geometry_cudf_parquet_row_range* r,cugeo_geometry_cudf_table** b,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)o;(void)n;(void)r;*b=0;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
#ifndef OMIT_GEOMETRY_SOURCE
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_geometry_source(cugeo_geometry_cudf_table* a,const uint64_t* o,uint64_t n,cugeo_geometry_cudf_table** b,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)o;(void)n;*b=0;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
#endif
#ifndef OMIT_GEOMETRY_EXPORT
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_export_geometry_arrow(cugeo_geometry_cudf_table* a,uint64_t o,void* s,void* r,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)o;(void)s;(void)r;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
#endif
#ifndef OMIT_GEOMETRY_VALIDATE
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_validate_geometry_occurrences(cugeo_geometry_cudf_table* a,const cugeo_geometry_cudf_table_info* e,uint64_t o,const void* s,const void* m,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)e;(void)o;(void)s;(void)m;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
#endif
#ifndef OMIT_GEOMETRY_GATHER
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_gather_geometry(cugeo_geometry_cudf_table* a,const cugeo_geometry_cudf_table_info* e,const void* s,const void* m,cugeo_geometry_cudf_table** b,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)e;(void)s;(void)m;*b=0;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
#endif
#ifndef OMIT_GEOMETRY_FACTORIZE
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_factorize_geometry(cugeo_geometry_cudf_table* a,const uint64_t* o,uint64_t n,cugeo_geometry_cudf_table** b,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)o;(void)n;*b=0;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
#endif
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_select_source_columns_zero_rows(cugeo_geometry_cudf_table* a,const uint64_t* o,uint64_t n,cugeo_geometry_cudf_table** b,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)o;(void)n;*b=0;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_get_source_column_info(cugeo_geometry_cudf_table* a,uint64_t o,cugeo_geometry_cudf_parquet_column_info* b,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)o;(void)b;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_get_source_geometry(cugeo_geometry_cudf_table* a,uint64_t o,cugeo_geometry_cudf_source_geometry_info* b,void** g,void* i,void* r,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)o;(void)b;(void)i;(void)r;*g=0;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_import(cugeo_geometry_cudf_context* a,const cugeo_geometry_cudf_table_desc* b,cugeo_geometry_cudf_table** c,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)b;*c=0;if(!executes){d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;} *c=(cugeo_geometry_cudf_table*)9;d->status=CUGEO_GEOMETRY_CUDF_SUCCESS;return CUGEO_GEOMETRY_CUDF_SUCCESS; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_import_provider_spatial(cugeo_geometry_cudf_context* a,const cugeo_geometry_cudf_provider_spatial_table_desc* b,cugeo_geometry_cudf_table** c,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)b;*c=0;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_parquet_source_open(cugeo_geometry_cudf_context* a,const cugeo_geometry_cudf_parquet_source_desc* b,cugeo_geometry_cudf_parquet_source** c,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)b;++sources_opened;*c=(cugeo_geometry_cudf_parquet_source*)2;d->status=CUGEO_GEOMETRY_CUDF_SUCCESS;return CUGEO_GEOMETRY_CUDF_SUCCESS; }
void cugeo_geometry_cudf_parquet_source_retain(cugeo_geometry_cudf_parquet_source* a) { (void)a; }
void cugeo_geometry_cudf_parquet_source_release(cugeo_geometry_cudf_parquet_source* a) { (void)a; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_prepared_geometry_create(cugeo_geometry_cudf_context* a,const cugeo_geometry_cudf_prepared_geometry_desc* b,cugeo_geometry_cudf_prepared_geometry** c,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)b;*c=0;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
void cugeo_geometry_cudf_prepared_geometry_release(cugeo_geometry_cudf_prepared_geometry* a) { (void)a; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_prepared_geometry_get_info(cugeo_geometry_cudf_prepared_geometry* a,cugeo_geometry_cudf_prepared_geometry_info* b,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)b;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_prepared_geometry_check_source(cugeo_geometry_cudf_prepared_geometry* a,cugeo_geometry_cudf_diagnostic* d) { (void)a;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_prepared_geometry_evict_index(cugeo_geometry_cudf_prepared_geometry* a,uint64_t* b,cugeo_geometry_cudf_diagnostic* d) { (void)a;*b=0;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
static int column_label_mode;
void fake_set_column_label_mode(int m) { column_label_mode=m; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_parquet_source_get_info(cugeo_geometry_cudf_parquet_source* a,cugeo_geometry_cudf_parquet_source_info* b,cugeo_geometry_cudf_diagnostic* d) { (void)a;b->row_count=column_label_mode==3?0:3;b->column_count=4;d->status=CUGEO_GEOMETRY_CUDF_SUCCESS;return CUGEO_GEOMETRY_CUDF_SUCCESS; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_parquet_source_get_file_stamp(cugeo_geometry_cudf_parquet_source* a,uint64_t o,cugeo_geometry_cudf_file_stamp* b,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)o;(void)b;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_parquet_source_get_column_info(cugeo_geometry_cudf_parquet_source* a,uint64_t o,cugeo_geometry_cudf_parquet_column_info* b,cugeo_geometry_cudf_diagnostic* d) {
  static const uint8_t geom[]="geom",key[]="key",name[]="name",tip[]="tip",wkb[]="WKB";
  static const uint8_t binary_nullable[32]={@BINARY_NULLABLE@};
  static const uint8_t int64_nonnullable[32]={@INT64_NONNULL@};
  static const uint8_t text_nullable[32]={@TEXT_NULLABLE@};
  static const uint8_t decimal_nonnullable[32]={@DECIMAL_NONNULL@};
  (void)a;b->ordinal=o;
  if(o==0){b->source_type=CUGEO_GEOMETRY_CUDF_SOURCE_BINARY;b->logical_type=CUGEO_GEOMETRY_CUDF_TYPE_BINARY;b->nullable=1;b->is_geometry=1;b->name=(cugeo_geometry_cudf_bytes){geom,4};b->geometry_encoding=(cugeo_geometry_cudf_bytes){wkb,3};b->geometry_edges=CUGEO_GEOMETRY_CUDF_GEOMETRY_EDGES_PLANAR;b->geometry_crs_state=CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NULL;memcpy(b->type_digest.bytes,binary_nullable,32);}
  else if(o==1){b->source_type=CUGEO_GEOMETRY_CUDF_SOURCE_INT64;b->logical_type=CUGEO_GEOMETRY_CUDF_TYPE_INT64;b->name=(cugeo_geometry_cudf_bytes){key,3};memcpy(b->type_digest.bytes,int64_nonnullable,32);}
  else if(o==2){b->source_type=CUGEO_GEOMETRY_CUDF_SOURCE_TEXT;b->logical_type=CUGEO_GEOMETRY_CUDF_TYPE_TEXT;b->nullable=1;b->name=(cugeo_geometry_cudf_bytes){name,4};memcpy(b->type_digest.bytes,text_nullable,32);}
  else if(o==3){b->source_type=CUGEO_GEOMETRY_CUDF_SOURCE_DECIMAL;b->logical_type=CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL;b->decimal_precision=15;b->decimal_scale=5;b->name=(cugeo_geometry_cudf_bytes){tip,3};memcpy(b->type_digest.bytes,decimal_nonnullable,32);}
  else{return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;}
  static const uint8_t label[]="a_column_label_that_is_longer_than_postgresql_allows_in_a_single_sql_identifier";
  if(column_label_mode==1 && o==2) b->name=(cugeo_geometry_cudf_bytes){key,3};
  if(column_label_mode==2 && o==1) b->name=(cugeo_geometry_cudf_bytes){label,sizeof(label)-1};
  d->status=CUGEO_GEOMETRY_CUDF_SUCCESS;return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_parquet_source_read(cugeo_geometry_cudf_parquet_source* a,const cugeo_geometry_cudf_parquet_projection* b,cugeo_geometry_cudf_table** c,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)b;*c=0;if(!executes){d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;} *c=(cugeo_geometry_cudf_table*)6;d->status=CUGEO_GEOMETRY_CUDF_SUCCESS;return CUGEO_GEOMETRY_CUDF_SUCCESS; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_parquet_source_read_filtered(cugeo_geometry_cudf_parquet_source* a,const cugeo_geometry_cudf_parquet_projection* b,const cugeo_geometry_cudf_parquet_row_filter* f,cugeo_geometry_cudf_table** c,cugeo_geometry_cudf_parquet_filtered_read_info* i,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)b;(void)f;(void)i;*c=0;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_parquet_source_read_rows(cugeo_geometry_cudf_parquet_source* a,const cugeo_geometry_cudf_parquet_projection* b,const cugeo_geometry_cudf_parquet_row_range* r,cugeo_geometry_cudf_table** c,cugeo_geometry_cudf_parquet_range_read_info* i,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)b;(void)r;(void)i;*c=0;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_parquet_source_plan_scan(cugeo_geometry_cudf_parquet_source* a,const cugeo_geometry_cudf_parquet_projection* b,const cugeo_geometry_cudf_parquet_scan_request* r,cugeo_geometry_cudf_parquet_row_range* o,uint64_t n,cugeo_geometry_cudf_parquet_scan_plan_info* i,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)b;(void)r;(void)o;(void)n;if(!executes){d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;} i->source_row_count=3;i->row_groups_total=1;i->estimated_bytes=24;i->chunk_count=0;d->status=CUGEO_GEOMETRY_CUDF_SUCCESS;return CUGEO_GEOMETRY_CUDF_SUCCESS; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_shapefile_source_open(cugeo_geometry_cudf_context* a,const cugeo_geometry_cudf_shapefile_source_desc* b,cugeo_geometry_cudf_shapefile_source** c,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)b;++sources_opened;*c=(cugeo_geometry_cudf_shapefile_source*)3;d->status=CUGEO_GEOMETRY_CUDF_SUCCESS;return CUGEO_GEOMETRY_CUDF_SUCCESS; }
void cugeo_geometry_cudf_shapefile_source_release(cugeo_geometry_cudf_shapefile_source* a) { (void)a; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_shapefile_source_get_info(cugeo_geometry_cudf_shapefile_source* a,cugeo_geometry_cudf_shapefile_source_info* b,cugeo_geometry_cudf_diagnostic* d) { (void)a;b->record_count=6;b->column_count=2;b->shape_type=5;b->codepage=CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_UTF8;d->status=CUGEO_GEOMETRY_CUDF_SUCCESS;return CUGEO_GEOMETRY_CUDF_SUCCESS; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_shapefile_source_get_column_info(cugeo_geometry_cudf_shapefile_source* a,uint64_t o,cugeo_geometry_cudf_parquet_column_info* b,cugeo_geometry_cudf_diagnostic* d) {
  static const uint8_t geometry[]="geometry",name[]="NAME",shp[]="Shapefile";
  static const uint8_t binary_nullable[32]={@BINARY_NULLABLE@};
  static const uint8_t text_nullable[32]={@TEXT_NULLABLE@};
  (void)a;b->ordinal=o;b->nullable=1;
  if(o==0){b->source_type=CUGEO_GEOMETRY_CUDF_SOURCE_TEXT;b->logical_type=CUGEO_GEOMETRY_CUDF_TYPE_TEXT;b->name=(cugeo_geometry_cudf_bytes){name,4};memcpy(b->type_digest.bytes,text_nullable,32);}
  else if(o==1){b->source_type=CUGEO_GEOMETRY_CUDF_SOURCE_BINARY;b->logical_type=CUGEO_GEOMETRY_CUDF_TYPE_BINARY;b->is_geometry=1;b->geometry_family_mask=CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON|CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON;b->name=(cugeo_geometry_cudf_bytes){geometry,8};b->geometry_encoding=(cugeo_geometry_cudf_bytes){shp,9};memcpy(b->type_digest.bytes,binary_nullable,32);}
  else{return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;}
  d->status=CUGEO_GEOMETRY_CUDF_SUCCESS;return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_shapefile_source_read(cugeo_geometry_cudf_shapefile_source* a,const cugeo_geometry_cudf_parquet_projection* b,cugeo_geometry_cudf_table** c,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)b;*c=0;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_shapefile_source_decode_geometry(cugeo_geometry_cudf_shapefile_source* a,uint32_t k,const void* i,cugeo_geometry_cudf_decode_options o,cugeo_geometry_cudf_decode_rejections* r,void** g,void* n,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)k;(void)i;(void)o;(void)r;(void)n;*g=0;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_flatgeobuf_source_open(cugeo_geometry_cudf_context* a,const cugeo_geometry_cudf_flatgeobuf_source_desc* b,cugeo_geometry_cudf_flatgeobuf_source** c,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)b;++sources_opened;*c=(cugeo_geometry_cudf_flatgeobuf_source*)4;d->status=CUGEO_GEOMETRY_CUDF_SUCCESS;return CUGEO_GEOMETRY_CUDF_SUCCESS; }
void cugeo_geometry_cudf_flatgeobuf_source_release(cugeo_geometry_cudf_flatgeobuf_source* a) { (void)a; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_flatgeobuf_source_get_info(cugeo_geometry_cudf_flatgeobuf_source* a,cugeo_geometry_cudf_flatgeobuf_source_info* b,cugeo_geometry_cudf_diagnostic* d) { (void)a;b->features_count=9;b->column_count=2;b->geometry_type=6;b->index_node_size=16;b->srid=4326;b->flags=CUGEO_GEOMETRY_CUDF_FLATGEOBUF_INDEXED;d->status=CUGEO_GEOMETRY_CUDF_SUCCESS;return CUGEO_GEOMETRY_CUDF_SUCCESS; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_flatgeobuf_source_get_column_info(cugeo_geometry_cudf_flatgeobuf_source* a,uint64_t o,cugeo_geometry_cudf_parquet_column_info* b,cugeo_geometry_cudf_diagnostic* d) {
  static const uint8_t geometry[]="geometry",id[]="id",fgb[]="FlatGeobuf";
  static const uint8_t binary_nullable[32]={@BINARY_NULLABLE@};
  static const uint8_t int32_nullable[32]={@INT32_NULLABLE@};
  (void)a;b->ordinal=o;b->nullable=1;
  if(o==0){b->source_type=CUGEO_GEOMETRY_CUDF_SOURCE_INT32;b->logical_type=CUGEO_GEOMETRY_CUDF_TYPE_INT32;b->name=(cugeo_geometry_cudf_bytes){id,2};memcpy(b->type_digest.bytes,int32_nullable,32);}
  else if(o==1){b->source_type=CUGEO_GEOMETRY_CUDF_SOURCE_BINARY;b->logical_type=CUGEO_GEOMETRY_CUDF_TYPE_BINARY;b->is_geometry=1;b->bbox_prunable=1;b->geometry_family_mask=CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON;b->name=(cugeo_geometry_cudf_bytes){geometry,8};b->geometry_encoding=(cugeo_geometry_cudf_bytes){fgb,10};memcpy(b->type_digest.bytes,binary_nullable,32);}
  else{return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;}
  d->status=CUGEO_GEOMETRY_CUDF_SUCCESS;return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_flatgeobuf_source_read(cugeo_geometry_cudf_flatgeobuf_source* a,const cugeo_geometry_cudf_parquet_projection* b,const cugeo_geometry_cudf_flatgeobuf_selection* s,uint32_t k,uint32_t f,const void* i,cugeo_geometry_cudf_decode_options o,cugeo_geometry_cudf_decode_rejections* r,cugeo_geometry_cudf_table** c,void** g,void* n,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)b;(void)s;(void)k;(void)f;(void)i;(void)o;(void)r;(void)n;*c=0;if(g)*g=0;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_csv_source_open(cugeo_geometry_cudf_context* a,const cugeo_geometry_cudf_csv_source_desc* b,cugeo_geometry_cudf_csv_source** c,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)b;*c=0;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
void cugeo_geometry_cudf_csv_source_release(cugeo_geometry_cudf_csv_source* a) { (void)a; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_csv_source_get_info(cugeo_geometry_cudf_csv_source* a,cugeo_geometry_cudf_csv_source_info* b,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)b;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_csv_source_get_column_info(cugeo_geometry_cudf_csv_source* a,uint64_t o,cugeo_geometry_cudf_parquet_column_info* b,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)o;(void)b;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_csv_source_read(cugeo_geometry_cudf_csv_source* a,const cugeo_geometry_cudf_parquet_projection* b,cugeo_geometry_cudf_table** c,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)b;*c=0;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_csv_source_decode_geometry(cugeo_geometry_cudf_csv_source* a,uint32_t k,uint32_t f,const void* i,cugeo_geometry_cudf_decode_options o,cugeo_geometry_cudf_decode_rejections* x,void** g,void* n,cugeo_geometry_cudf_csv_geometry_report* r,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)k;(void)f;(void)i;(void)o;(void)x;(void)n;(void)r;*g=0;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
/* GeoJSON: the handle encodes what was opened. A path holding "missing"
 * fails the open; one holding "geometryless" opens a source reporting no
 * columns, one holding "wide" a source reporting more columns than a
 * FieldId addresses, one holding "misreported" a FeatureCollection
 * source reporting the sequence format, and one holding "misordered" a
 * source reporting its geometry column before a property column. Opens and releases are counted, and a release after
 * every context is gone is recorded. */
static int geojson_live,geojson_released_without_context;
int fake_geojson_live(void) { return geojson_live; }
int fake_geojson_released_without_context(void) { return geojson_released_without_context; }
static int path_has(cugeo_geometry_cudf_bytes p,const char* s) {
  size_t n=strlen(s);
  for(size_t i=0;i+n<=p.size;++i) if(memcmp(p.data+i,s,n)==0) return 1;
  return 0;
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_geojson_source_open(cugeo_geometry_cudf_context* a,const cugeo_geometry_cudf_geojson_source_desc* b,cugeo_geometry_cudf_geojson_source** c,cugeo_geometry_cudf_diagnostic* d) {
  (void)a;*c=0;
  if(path_has(b->path,"missing")){d->status=CUGEO_GEOMETRY_CUDF_IO_ERROR;return CUGEO_GEOMETRY_CUDF_IO_ERROR;}
  if(b->staging!=CUGEO_GEOMETRY_CUDF_GEOJSON_STAGING_AUTO){d->status=CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;}
  uintptr_t handle=path_has(b->path,"geometryless")?7u:path_has(b->path,"wide")?8u:path_has(b->path,"misreported")?9u:path_has(b->path,"misordered")?10u:b->format==CUGEO_GEOMETRY_CUDF_GEOJSON_FEATURE_COLLECTION?5u:b->format==CUGEO_GEOMETRY_CUDF_GEOJSON_SEQUENCE?6u:0u;
  if(handle==0){d->status=CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;}
  ++geojson_live;++sources_opened;*c=(cugeo_geometry_cudf_geojson_source*)handle;d->status=CUGEO_GEOMETRY_CUDF_SUCCESS;return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
void cugeo_geometry_cudf_geojson_source_release(cugeo_geometry_cudf_geojson_source* a) { (void)a;--geojson_live;if(live_contexts==0) geojson_released_without_context=1; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_geojson_source_get_info(cugeo_geometry_cudf_geojson_source* a,cugeo_geometry_cudf_geojson_source_info* b,cugeo_geometry_cudf_diagnostic* d) {
  uintptr_t h=(uintptr_t)a;
  b->format=h==6||h==9?CUGEO_GEOMETRY_CUDF_GEOJSON_SEQUENCE:CUGEO_GEOMETRY_CUDF_GEOJSON_FEATURE_COLLECTION;
  b->feature_count=h==5?7u:h==6?4u:0u;b->column_count=h==7?0u:h==8?(uint64_t)UINT32_MAX+1u:2u;
  d->status=CUGEO_GEOMETRY_CUDF_SUCCESS;return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_geojson_source_get_column_info(cugeo_geometry_cudf_geojson_source* a,uint64_t o,cugeo_geometry_cudf_parquet_column_info* b,cugeo_geometry_cudf_diagnostic* d) {
  static const uint8_t geometry[]="geometry",name[]="name",id[]="id",geojson[]="GeoJSON";
  static const uint8_t binary_nullable[32]={@BINARY_NULLABLE@};
  static const uint8_t text_nullable[32]={@TEXT_NULLABLE@};
  static const uint8_t int64_nullable[32]={@INT64_NULLABLE@};
  uintptr_t h=(uintptr_t)a;
  b->ordinal=o;b->nullable=1;
  if((h>6&&h!=10)||o>1){d->status=CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;}
  if((o==0&&h==5)||(o==1&&h==10)){b->source_type=CUGEO_GEOMETRY_CUDF_SOURCE_TEXT;b->logical_type=CUGEO_GEOMETRY_CUDF_TYPE_TEXT;b->name=(cugeo_geometry_cudf_bytes){name,4};memcpy(b->type_digest.bytes,text_nullable,32);}
  else if(o==0&&h!=10){b->source_type=CUGEO_GEOMETRY_CUDF_SOURCE_INT64;b->logical_type=CUGEO_GEOMETRY_CUDF_TYPE_INT64;b->name=(cugeo_geometry_cudf_bytes){id,2};memcpy(b->type_digest.bytes,int64_nullable,32);}
  else{b->source_type=CUGEO_GEOMETRY_CUDF_SOURCE_BINARY;b->logical_type=CUGEO_GEOMETRY_CUDF_TYPE_BINARY;b->is_geometry=1;b->geometry_srid=4326;b->geometry_axes=(1u<<CUGEO_GEOMETRY_CUDA_XY)|(1u<<CUGEO_GEOMETRY_CUDA_XYZ);b->name=(cugeo_geometry_cudf_bytes){geometry,8};b->geometry_encoding=(cugeo_geometry_cudf_bytes){geojson,7};memcpy(b->type_digest.bytes,binary_nullable,32);}
  d->status=CUGEO_GEOMETRY_CUDF_SUCCESS;return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_geojson_source_read(cugeo_geometry_cudf_geojson_source* a,const cugeo_geometry_cudf_parquet_projection* b,cugeo_geometry_cudf_table** c,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)b;*c=0;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_geojson_source_decode_geometry(cugeo_geometry_cudf_geojson_source* a,uint32_t k,const void* i,cugeo_geometry_cudf_decode_options o,cugeo_geometry_cudf_decode_rejections* r,void** g,void* n,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)k;(void)i;(void)n;*g=0;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
#ifndef OMIT_FILEGDB_OPEN
cugeo_geometry_cudf_status cugeo_geometry_cudf_filegdb_source_open(cugeo_geometry_cudf_context* a,const cugeo_geometry_cudf_filegdb_source_desc* b,cugeo_geometry_cudf_filegdb_source** c,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)b;*c=0;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
#endif
void cugeo_geometry_cudf_filegdb_source_release(cugeo_geometry_cudf_filegdb_source* a) { (void)a; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_filegdb_source_get_info(cugeo_geometry_cudf_filegdb_source* a,cugeo_geometry_cudf_filegdb_source_info* b,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)b;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_filegdb_source_get_column_info(cugeo_geometry_cudf_filegdb_source* a,uint64_t o,cugeo_geometry_cudf_parquet_column_info* b,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)o;(void)b;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_filegdb_source_read(cugeo_geometry_cudf_filegdb_source* a,const cugeo_geometry_cudf_parquet_projection* b,const cugeo_geometry_cudf_filegdb_selection* s,uint32_t k,const void* i,cugeo_geometry_cudf_decode_options o,cugeo_geometry_cudf_decode_rejections* r,cugeo_geometry_cudf_table** t,void** g,void* n,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)b;(void)s;(void)k;(void)i;(void)o;(void)r;(void)n;if(t)*t=0;if(g)*g=0;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
#ifndef OMIT_KML_OPEN
cugeo_geometry_cudf_status cugeo_geometry_cudf_kml_source_open(cugeo_geometry_cudf_context* a,const cugeo_geometry_cudf_kml_source_desc* b,cugeo_geometry_cudf_kml_source** c,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)b;*c=0;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
#endif
void cugeo_geometry_cudf_kml_source_release(cugeo_geometry_cudf_kml_source* a) { (void)a; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_kml_source_get_info(cugeo_geometry_cudf_kml_source* a,cugeo_geometry_cudf_kml_source_info* b,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)b;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_kml_source_get_column_info(cugeo_geometry_cudf_kml_source* a,uint64_t o,cugeo_geometry_cudf_parquet_column_info* b,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)o;(void)b;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_kml_source_read(cugeo_geometry_cudf_kml_source* a,const cugeo_geometry_cudf_parquet_projection* b,const cugeo_geometry_cudf_parquet_row_range* s,uint32_t k,const void* i,cugeo_geometry_cudf_decode_options o,cugeo_geometry_cudf_decode_rejections* r,cugeo_geometry_cudf_table** t,void** g,void* n,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)b;(void)s;(void)k;(void)i;(void)o;(void)r;(void)n;if(t)*t=0;if(g)*g=0;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
#ifndef OMIT_GEOPACKAGE_OPEN
cugeo_geometry_cudf_status cugeo_geometry_cudf_geopackage_source_open(cugeo_geometry_cudf_context* a,const cugeo_geometry_cudf_geopackage_source_desc* b,cugeo_geometry_cudf_geopackage_source** c,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)b;*c=0;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
#endif
void cugeo_geometry_cudf_geopackage_source_release(cugeo_geometry_cudf_geopackage_source* a) { (void)a; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_geopackage_source_get_info(cugeo_geometry_cudf_geopackage_source* a,cugeo_geometry_cudf_geopackage_source_info* b,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)b;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_geopackage_source_get_column_info(cugeo_geometry_cudf_geopackage_source* a,uint64_t o,cugeo_geometry_cudf_parquet_column_info* b,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)o;(void)b;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_geopackage_source_read(cugeo_geometry_cudf_geopackage_source* a,const cugeo_geometry_cudf_parquet_projection* b,const cugeo_geometry_cudf_parquet_row_range* s,uint32_t k,const void* i,cugeo_geometry_cudf_decode_options o,cugeo_geometry_cudf_decode_rejections* r,cugeo_geometry_cudf_table** t,void** g,void* n,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)b;(void)s;(void)k;(void)i;(void)o;(void)r;(void)n;if(t)*t=0;if(g)*g=0;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
#ifndef OMIT_OSM_PBF_OPEN
cugeo_geometry_cudf_status cugeo_geometry_cudf_osm_pbf_source_open(cugeo_geometry_cudf_context* a,const cugeo_geometry_cudf_osm_pbf_source_desc* b,cugeo_geometry_cudf_osm_pbf_source** c,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)b;*c=0;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
#endif
void cugeo_geometry_cudf_osm_pbf_source_release(cugeo_geometry_cudf_osm_pbf_source* a) { (void)a; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_osm_pbf_source_get_info(cugeo_geometry_cudf_osm_pbf_source* a,cugeo_geometry_cudf_osm_pbf_source_info* b,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)b;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_osm_pbf_source_get_column_info(cugeo_geometry_cudf_osm_pbf_source* a,uint64_t o,cugeo_geometry_cudf_parquet_column_info* b,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)o;(void)b;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_osm_pbf_source_read(cugeo_geometry_cudf_osm_pbf_source* a,const cugeo_geometry_cudf_parquet_projection* b,const cugeo_geometry_cudf_parquet_row_range* s,uint32_t k,const void* i,cugeo_geometry_cudf_decode_options o,cugeo_geometry_cudf_decode_rejections* r,cugeo_geometry_cudf_table** t,void** g,void* n,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)b;(void)s;(void)k;(void)i;(void)o;(void)r;(void)n;if(t)*t=0;if(g)*g=0;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_copy_source_rows_host(cugeo_geometry_cudf_table* a,uint64_t* r,uint64_t n,uint64_t* c,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)r;(void)n;*c=0;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_get_info(cugeo_geometry_cudf_table* a,cugeo_geometry_cudf_table_info* b,cugeo_geometry_cudf_diagnostic* d) { (void)a;if(!executes){d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;} b->row_count=3;b->column_count=1;b->table_version=(cugeo_geometry_cudf_identity){1,1};b->table_owner=(cugeo_geometry_cudf_identity){1,2};b->row_domain_version=(cugeo_geometry_cudf_identity){1,3};b->row_domain_owner=(cugeo_geometry_cudf_identity){1,4};d->status=CUGEO_GEOMETRY_CUDF_SUCCESS;return CUGEO_GEOMETRY_CUDF_SUCCESS; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_get_column_info(cugeo_geometry_cudf_table* a,uint64_t o,cugeo_geometry_cudf_table_column_info* b,cugeo_geometry_cudf_diagnostic* d) {
  static const uint8_t key[]="key",int64_nonnull[32]={@INT64_NONNULL@};
  (void)a;if(!executes||o!=0){d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;}
  b->ordinal=o;b->field_id=1;b->source_type=CUGEO_GEOMETRY_CUDF_SOURCE_INT64;b->logical_type=CUGEO_GEOMETRY_CUDF_TYPE_INT64;b->name=(cugeo_geometry_cudf_bytes){key,3};memcpy(b->type_digest.bytes,int64_nonnull,32);d->status=CUGEO_GEOMETRY_CUDF_SUCCESS;return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_borrow_column_cuda(cugeo_geometry_cudf_table* a,uint64_t o,cugeo_geometry_cudf_table_cuda_column_view* b,cugeo_geometry_cudf_diagnostic* d) {
  static const uint8_t key[]="key",int64_nonnull[32]={@INT64_NONNULL@};
  (void)a;if(!executes||o!=0){d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;}
  b->ordinal=o;b->source_type=CUGEO_GEOMETRY_CUDF_SOURCE_INT64;b->logical_type=CUGEO_GEOMETRY_CUDF_TYPE_INT64;b->name=(cugeo_geometry_cudf_bytes){key,3};memcpy(b->type_digest.bytes,int64_nonnull,32);b->row_count=3;b->cuda.cuda_context=1;b->cuda.device_ordinal=saved_context.device_ordinal;b->cuda.producer_kind=CUGEO_GEOMETRY_CUDF_PRODUCER_CUDA_STREAM;b->cuda.producer_handle=2;b->cuda.context_identity=(cugeo_geometry_cudf_identity){3,4};b->cuda.producer_identity=(cugeo_geometry_cudf_identity){1,5};d->status=CUGEO_GEOMETRY_CUDF_SUCCESS;return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_release_column_storage(cugeo_geometry_cudf_table* a,uint64_t o,uint64_t* b,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)o;*b=0;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
void cugeo_geometry_cudf_table_retain(cugeo_geometry_cudf_table* a) { (void)a; }
void cugeo_geometry_cudf_table_release(cugeo_geometry_cudf_table* a) { (void)a; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_execute(cugeo_geometry_cudf_context* a,cugeo_geometry_cudf_program* b,const cugeo_geometry_cudf_execute_desc* c,cugeo_geometry_cudf_result** e,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)b;*e=0;if(!executes){d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;} result_contract=c->result_contract;result_version=c->result_version;result_owner=c->result_owner;row_domain_version=c->result_row_domain_version;row_domain_owner=c->result_row_domain_owner;*e=(cugeo_geometry_cudf_result*)7;d->status=CUGEO_GEOMETRY_CUDF_SUCCESS;return CUGEO_GEOMETRY_CUDF_SUCCESS; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_execute_streamed(cugeo_geometry_cudf_context* a,cugeo_geometry_cudf_program* b,const cugeo_geometry_cudf_execute_desc* c,const cugeo_geometry_cudf_table_chunk_stream* s,const cugeo_geometry_cudf_table_partition_stream* p,uint64_t n,cugeo_geometry_cudf_result** e,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)b;(void)c;(void)s;(void)p;(void)n;*e=0;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_execute_result_stream(cugeo_geometry_cudf_context* a,cugeo_geometry_cudf_program* b,const cugeo_geometry_cudf_execute_desc* c,uint64_t l,cugeo_geometry_cudf_result_stream** e,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)b;(void)c;(void)l;*e=0;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_result_stream_next(cugeo_geometry_cudf_result_stream* a,cugeo_geometry_cudf_result** b,cugeo_geometry_cudf_diagnostic* d) { (void)a;*b=0;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
void cugeo_geometry_cudf_result_stream_release(cugeo_geometry_cudf_result_stream* a) { (void)a; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_result_stream_export_arrow_schema(cugeo_geometry_cudf_result_stream* a,const cugeo_geometry_cudf_arrow_export_options* o,struct ArrowSchema* b,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)o;b->release=0;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_result_get_info(cugeo_geometry_cudf_result* a,cugeo_geometry_cudf_result_info* b,cugeo_geometry_cudf_diagnostic* d) { (void)a;if(!executes){d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;} b->shape=CUGEO_GEOMETRY_CUDF_SHAPE_RELATION;b->residency=CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;b->row_count=3;b->column_count=1;b->retained_device_bytes=24;b->contract=result_contract;b->result_version=result_version;b->result_owner=result_owner;b->row_domain_version=row_domain_version;b->row_domain_owner=row_domain_owner;d->status=CUGEO_GEOMETRY_CUDF_SUCCESS;return CUGEO_GEOMETRY_CUDF_SUCCESS; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_result_get_host_layout(cugeo_geometry_cudf_result* a,cugeo_geometry_cudf_host_table_layout* b,cugeo_geometry_cudf_diagnostic* d) {
  static const uint8_t key[]="key";
  (void)a;if(!executes||b->column_count!=1){d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;}
  b->shape=CUGEO_GEOMETRY_CUDF_SHAPE_RELATION;b->row_count=3;
  cugeo_geometry_cudf_host_column_layout* c=b->columns;c->field_id=output_field.field_id;c->logical_type=output_field.logical_type;c->layout=CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;c->field_name=(cugeo_geometry_cudf_bytes){key,3};c->row_count=3;c->values_bytes=24;c->type_digest=output_field.type_digest;c->nullable=output_field.nullable;
  d->status=CUGEO_GEOMETRY_CUDF_SUCCESS;return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_result_to_host(cugeo_geometry_cudf_result* a,cugeo_geometry_cudf_mutable_host_table_desc* b,cugeo_geometry_cudf_diagnostic* d) {
  static const int64_t values[]={1,2,3};
  (void)a;if(!executes||b->column_count!=1||b->columns[0].values_bytes!=sizeof values){d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;}
  memcpy(b->columns[0].values,values,sizeof values);d->status=CUGEO_GEOMETRY_CUDF_SUCCESS;return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_result_export_arrow_device(cugeo_geometry_cudf_result* a,const cugeo_geometry_cudf_cuda_consumer* b,const cugeo_geometry_cudf_arrow_export_options* o,struct ArrowSchema* c,struct ArrowDeviceArray* e,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)b;(void)o;(void)c;(void)e;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
cugeo_geometry_cudf_status cugeo_geometry_cudf_result_export_arrow_schema(cugeo_geometry_cudf_result* a,const cugeo_geometry_cudf_arrow_export_options* o,struct ArrowSchema* c,cugeo_geometry_cudf_diagnostic* d) { (void)a;(void)o;(void)c;d->status=CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL;return CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL; }
void cugeo_geometry_cudf_result_release(cugeo_geometry_cudf_result* a) { (void)a; }
cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_decode_wkb_device(cugeo_geometry_cuda_context* a,const void* b,cugeo_geometry_cuda_geometry** c,cugeo_geometry_cuda_stats* s,cugeo_geometry_cuda_diagnostic* d) { (void)a;(void)b;(void)s;*c=0;d->status=CUGEO_GEOMETRY_CUDA_UNSUPPORTED;return CUGEO_GEOMETRY_CUDA_UNSUPPORTED; }
cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_get_info(cugeo_geometry_cuda_context* a,cugeo_geometry_cuda_geometry* b,cugeo_geometry_cuda_geometry_info* c,cugeo_geometry_cuda_diagnostic* d) { (void)a;(void)b;(void)c;d->status=CUGEO_GEOMETRY_CUDA_UNSUPPORTED;return CUGEO_GEOMETRY_CUDA_UNSUPPORTED; }
void cugeo_geometry_cuda_geometry_release(cugeo_geometry_cuda_geometry* a) { (void)a; }
"#
    .replace("@BINARY_NULLABLE@", &c_type_digest(&ValueType::binary(true)))
    .replace("@INT64_NONNULL@", &c_type_digest(&ValueType::int64(false)))
    .replace("@INT64_NULLABLE@", &c_type_digest(&ValueType::int64(true)))
    .replace("@TEXT_NULLABLE@", &c_type_digest(&ValueType::text(true)))
    .replace("@INT32_NULLABLE@", &c_type_digest(&ValueType::int32(true)))
    .replace(
        "@DECIMAL_NONNULL@",
        &c_type_digest(&ValueType::decimal(15, 5, false)),
    );
    let source_text = if tag == "cli-trim" {
        source_text
            .replace(
                "static uint64_t device_free;",
                "static uint64_t device_free=24ull<<30;",
            )
            .replace("static int executes;", "static int executes=1;")
    } else {
        source_text
    };
    let mut source_text = source_text;
    for (index, identity) in BUILD_COMPONENT_SCHEMA_IDENTITIES.iter().enumerate() {
        source_text = source_text.replace(
            &format!("@SCHEMA{}@", index + 7),
            std::str::from_utf8(identity).unwrap(),
        );
    }
    std::fs::write(&source, source_text).unwrap();
    let output = directory.join("fake.so");
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let sdk = manifest.join("../../backends/cuda");
    let header = directory.join("cugeo/geometry/cuda/contract_digest.h");
    let staged = Command::new("cmake")
        .arg(format!("-DSOURCE_ROOT={}", sdk.display()))
        .arg(format!("-DOUTPUT_HEADER={}", header.display()))
        .arg("-P")
        .arg(sdk.join("cmake/ContractDigest.cmake"))
        .output()
        .unwrap();
    let protocol = String::from_utf8_lossy(&staged.stderr);
    let digest = protocol
        .strip_prefix("CONTRACT_DIGEST=")
        .and_then(|s| s.strip_suffix('\n'));
    assert!(
        staged.status.success()
            && staged.stdout.is_empty()
            && header.is_file()
            && digest.is_some_and(|s| s.len() == 64
                && s.bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))),
        "{}",
        String::from_utf8_lossy(&staged.stderr)
    );
    let cudf_root = if tag == "wrong-cugeo_geometry_cudf-contract" {
        let root = directory.join("divergent");
        std::fs::create_dir_all(root.join("include/cugeo/geometry/cudf")).unwrap();
        let header = manifest.join("../../backends/cudf/include/cugeo/geometry/cudf/api.h");
        let mut bytes = std::fs::read(header).unwrap();
        bytes.extend_from_slice(b"\n/* divergent public contract */\n");
        std::fs::write(root.join("include/cugeo/geometry/cudf/api.h"), bytes).unwrap();
        root
    } else {
        manifest.join("../../backends/cudf")
    };
    let staged = Command::new("cmake")
        .arg(format!("-DSOURCE_ROOT={}", cudf_root.display()))
        .arg("-DCONTRACT=cugeo-geometry-cudf")
        .arg(format!(
            "-DOUTPUT_HEADER={}/cugeo/geometry/cudf/contract_digest.h",
            directory.display()
        ))
        .arg("-P")
        .arg(sdk.join("cmake/ContractDigest.cmake"))
        .output()
        .unwrap();
    assert!(
        staged.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&staged.stdout),
        String::from_utf8_lossy(&staged.stderr)
    );
    let compiled = Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()))
        .args((tag == "without-spatial-contract").then_some("-DOMIT_SPATIAL_CONTRACT"))
        .args((tag == "null-spatial-contract").then_some("-DNULL_SPATIAL_CONTRACT"))
        .args((tag == "wrong-spatial-contract").then_some("-DWRONG_SPATIAL_CONTRACT"))
        .args((tag == "without-cudf-producer").then_some("-DOMIT_CUDF_PRODUCER"))
        .args((tag == "without-geometry-source").then_some("-DOMIT_GEOMETRY_SOURCE"))
        .args((tag == "without-geometry-export").then_some("-DOMIT_GEOMETRY_EXPORT"))
        .args((tag == "without-geometry-validate").then_some("-DOMIT_GEOMETRY_VALIDATE"))
        .args((tag == "without-geometry-gather").then_some("-DOMIT_GEOMETRY_GATHER"))
        .args((tag == "without-geometry-factorize").then_some("-DOMIT_GEOMETRY_FACTORIZE"))
        .args((tag == "without-io-trim").then_some("-DOMIT_IO_TRIM"))
        .args((tag == "without-filegdb-open").then_some("-DOMIT_FILEGDB_OPEN"))
        .args((tag == "without-kml-open").then_some("-DOMIT_KML_OPEN"))
        .args((tag == "without-geopackage-open").then_some("-DOMIT_GEOPACKAGE_OPEN"))
        .args((tag == "without-osm-pbf-open").then_some("-DOMIT_OSM_PBF_OPEN"))
        .args(["-std=c11", "-shared", "-fPIC", "-I"])
        .arg(manifest.join("../../backends/cudf/include"))
        .args(["-I"])
        .arg(manifest.join("../../backends/cuda/include"))
        .args(["-I"])
        .arg(&directory)
        .arg(&source)
        .arg("-o")
        .arg(&output)
        .output()
        .unwrap();
    assert!(
        compiled.status.success(),
        "{}",
        String::from_utf8_lossy(&compiled.stderr)
    );
    output
}

#[test]
fn bootstrap_trim_requires_the_symbol_and_valid_identity_and_preserves_errors() {
    use cugeo_geometry_execution::{
        data::c_abi::{CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL},
        query_cli::NativeQueryBootstrap,
    };
    let library = compile_fake_dso("without-io-trim");
    let bootstrap = NativeQueryBootstrap {
        library: library.clone(),
        expected_backend_digest: Some(CugeoGeometryCudfDigest256 { bytes: [0x5a; 32] }),
        #[cfg(feature = "test-device-allocator")]
        device_allocator_library: None,
    };
    let error = bootstrap.trim_io_pinned_cache(0).unwrap_err();
    assert_eq!(
        error.native_failure().unwrap().operation(),
        "cugeo_geometry_cudf_io_pinned_cache_trim"
    );
    assert_eq!(error.native_status(), None);
    let bootstrap = NativeQueryBootstrap {
        library: compile_fake_dso("io-trim"),
        ..bootstrap
    };
    // SAFETY: these are the C control signatures compiled above.
    let image = unsafe { libloading::Library::new(&bootstrap.library) }.unwrap();
    let set_trim =
        unsafe { image.get::<unsafe extern "C" fn(i32)>(b"fake_set_trim_status\0") }.unwrap();
    let set_mode =
        unsafe { image.get::<unsafe extern "C" fn(i32)>(b"fake_set_identity_mode\0") }.unwrap();
    let set_identity =
        unsafe { image.get::<unsafe extern "C" fn(i32)>(b"fake_set_identity_status\0") }.unwrap();
    let policy =
        unsafe { image.get::<unsafe extern "C" fn() -> u32>(b"fake_reserve_policy\0") }.unwrap();
    let pool = unsafe { image.get::<unsafe extern "C" fn() -> u64>(b"fake_pool_size\0") }.unwrap();
    let cached =
        unsafe { image.get::<unsafe extern "C" fn() -> u64>(b"fake_io_pinned_cached_bytes\0") }
            .unwrap();
    let refill =
        unsafe { image.get::<unsafe extern "C" fn(u64)>(b"fake_set_io_pinned_cached_bytes\0") }
            .unwrap();
    // SAFETY: plain accessors over static test state.
    assert_eq!(unsafe { cached() }, 12288);
    assert_eq!(bootstrap.trim_io_pinned_cache(2).unwrap(), 12288);
    // SAFETY: as above.
    assert_eq!(unsafe { cached() }, 0);
    // SAFETY: plain accessors over static test state.
    assert_eq!(unsafe { (policy(), pool()) }, (99, u64::MAX));
    // SAFETY: plain setters over static test state.
    unsafe { set_trim(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH) };
    assert_eq!(
        bootstrap
            .trim_io_pinned_cache(0)
            .unwrap_err()
            .native_status(),
        Some(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH)
    );
    // SAFETY: plain setters over static test state.
    unsafe {
        set_trim(0);
        refill(4096);
    }
    let wrong_pin = NativeQueryBootstrap {
        expected_backend_digest: Some(CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] }),
        ..bootstrap.clone()
    };
    let error = wrong_pin.trim_io_pinned_cache(0).unwrap_err();
    assert_eq!(
        error.native_failure().unwrap().operation(),
        "cugeo_geometry_cudf_get_build_identity"
    );
    assert_eq!(error.native_status(), None);
    // SAFETY: plain accessor over static test state.
    assert_eq!(unsafe { cached() }, 4096);
    // SAFETY: as above.
    unsafe { set_mode(1) };
    assert_eq!(
        bootstrap
            .trim_io_pinned_cache(0)
            .unwrap_err()
            .native_status(),
        None
    );
    // SAFETY: plain accessor over static test state.
    assert_eq!(unsafe { cached() }, 4096);
    // SAFETY: as above.
    unsafe {
        set_mode(0);
        set_identity(CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL);
    }
    assert_eq!(
        bootstrap
            .trim_io_pinned_cache(0)
            .unwrap_err()
            .native_status(),
        Some(CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL)
    );
    // SAFETY: plain accessor over static test state.
    assert_eq!(unsafe { cached() }, 4096);
    // SAFETY: as above.
    unsafe {
        set_identity(0);
        set_trim(0);
    }
    assert_eq!(bootstrap.trim_io_pinned_cache(0).unwrap(), 4096);
    // SAFETY: plain accessor over static test state.
    assert_eq!(unsafe { cached() }, 0);
    std::fs::remove_dir_all(library.parent().unwrap()).unwrap();
    std::fs::remove_dir_all(bootstrap.library.parent().unwrap()).unwrap();
}

#[test]
fn geometry_query_keeps_primary_errors_and_reports_trim_failures_after_native_work() {
    use cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH;
    const TEST: &str =
        "geometry_query_keeps_primary_errors_and_reports_trim_failures_after_native_work";
    if !in_fake_driver_child(TEST) {
        return;
    }
    let device = FakeDevice::open("cli-trim");
    let directory = device.library.parent().unwrap();
    let sql = directory.join("query.sql");
    std::fs::write(&sql, "SELECT key FROM t").unwrap();
    let run = |query: &std::path::Path, trim_status: i32, output_fails: bool| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_cugeo-geometry-query"));
        command
            .env("LD_PRELOAD", directory.join("fake-cuda.so"))
            .env("CUGEO_GEOMETRY_CUDF_LIBRARY", &device.library)
            .env_remove("CUGEO_GEOMETRY_CUDF_EXPECTED_BACKEND_DIGEST")
            .env("FAKE_IO_TRIM_STATUS", trim_status.to_string())
            .arg("--sql")
            .arg(query)
            .args(["--table", "t=/data/t.parquet"]);
        if output_fails {
            command.stdout(
                std::fs::File::options()
                    .write(true)
                    .open("/dev/full")
                    .unwrap(),
            );
        }
        command.output().unwrap()
    };
    let successful = run(&sql, 0, false);
    assert!(
        successful.status.success(),
        "{}",
        String::from_utf8_lossy(&successful.stderr)
    );
    assert_eq!(
        String::from_utf8(successful.stdout).unwrap(),
        "key\n1\n2\n3\n"
    );
    let trim_only = run(&sql, CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, false);
    assert_eq!(trim_only.status.code(), Some(4));
    let record: serde_json::Value = serde_json::from_slice(&trim_only.stderr).unwrap();
    assert_eq!(
        record["native_status"],
        CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH
    );
    let both = run(&sql, CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, true);
    assert_eq!(both.status.code(), Some(6));
    let records = String::from_utf8(both.stderr)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(records.len(), 2);
    assert_eq!(
        records[0]["query_cleanup_error"]["native_status"],
        CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH
    );
    assert_eq!(records[1]["kind"], "output");
    std::fs::write(&sql, "SELECT absent FROM t").unwrap();
    let query = run(&sql, CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, false);
    assert_eq!(query.status.code(), Some(5));
    let records = String::from_utf8(query.stderr)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(records.len(), 2);
    assert_eq!(records[1]["kind"], "query");
    let input = run(
        &directory.join("missing.sql"),
        CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
        false,
    );
    assert_eq!(input.status.code(), Some(3));
    let record: serde_json::Value = serde_json::from_slice(&input.stderr).unwrap();
    assert_eq!(record["kind"], "input");
    let help = Command::new(env!("CARGO_BIN_EXE_cugeo-geometry-query"))
        .arg("--help")
        .env("CUGEO_GEOMETRY_CUDF_LIBRARY", "/absent.so")
        .output()
        .unwrap();
    assert!(help.status.success() && help.stderr.is_empty());
}

#[test]
fn producer_handoff_symbol_is_required() {
    let library = compile_fake_dso("without-cudf-producer");
    let config = NativeGroupedRuntimeConfig::new(NativeGroupedResources::phase4_development());
    // SAFETY: this deliberately incomplete test DSO has the public ABI.
    let error = match unsafe { NativeGroupedRequestRuntime::load(&library, config) } {
        Ok(_) => panic!("image without the required producer handoff was accepted"),
        Err(error) => error,
    };
    assert_eq!(
        error.operation(),
        "cugeo_geometry_cudf_context_order_cudf_producer"
    );
    assert_eq!(error.status(), None);
    std::fs::remove_dir_all(library.parent().unwrap()).unwrap();
}

#[test]
fn geometry_selection_symbols_are_required() {
    for (tag, symbol) in [
        (
            "without-geometry-validate",
            "cugeo_geometry_cudf_table_validate_geometry_occurrences",
        ),
        (
            "without-geometry-gather",
            "cugeo_geometry_cudf_table_gather_geometry",
        ),
        (
            "without-geometry-source",
            "cugeo_geometry_cudf_table_geometry_source",
        ),
        (
            "without-geometry-export",
            "cugeo_geometry_cudf_table_export_geometry_arrow",
        ),
        (
            "without-geometry-factorize",
            "cugeo_geometry_cudf_table_factorize_geometry",
        ),
    ] {
        let library = compile_fake_dso(tag);
        let config = NativeGroupedRuntimeConfig::new(NativeGroupedResources::phase4_development());
        // SAFETY: this deliberately incomplete test DSO has the public ABI.
        let error = match unsafe { NativeGroupedRequestRuntime::load(&library, config) } {
            Ok(_) => panic!("image without the required geometry selection symbol was accepted"),
            Err(error) => error,
        };
        assert_eq!(error.operation(), symbol);
        assert_eq!(error.status(), None);
        std::fs::remove_dir_all(library.parent().unwrap()).unwrap();
    }
}

#[test]
fn session_producer_handoff_preserves_native_input_load_errors() {
    use cugeo_geometry_execution::{
        data::c_abi::{
            CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
            CUGEO_GEOMETRY_CUDF_PRODUCER_MISMATCH,
        },
        file_query::{FileQueryStage, RejectionLayer},
        query_cli::{LocalFileQueryError, QuerySession, SessionMemory},
    };
    const TEST: &str = "session_producer_handoff_preserves_native_input_load_errors";
    if !in_fake_driver_child(TEST) {
        return;
    }
    let device = FakeDevice::open("producer-errors");
    device.set(24 * GIB, 0);
    // SAFETY: this test DSO exports the setter with the declared signature.
    let set_status = unsafe {
        device
            ._image
            .get::<unsafe extern "C" fn(i32)>(b"fake_set_producer_status\0")
    }
    .unwrap();
    // SAFETY: these test-only getters have the signatures exported by this DSO.
    let (created_context, producer_context, producer_stream) = unsafe {
        (
            device
                ._image
                .get::<unsafe extern "C" fn() -> usize>(b"fake_created_context\0")
                .unwrap(),
            device
                ._image
                .get::<unsafe extern "C" fn() -> usize>(b"fake_producer_context\0")
                .unwrap(),
            device
                ._image
                .get::<unsafe extern "C" fn() -> u64>(b"fake_producer_stream\0")
                .unwrap(),
        )
    };
    const FAKE_STREAM: u64 = 0x579a_4bc2_31d0_8ef6;
    let forwarded = || {
        // SAFETY: the getters read only the fake's recorded opaque arguments.
        unsafe {
            assert_ne!(created_context(), 0);
            assert_eq!(
                producer_context(),
                created_context(),
                "producer handoff context"
            );
            assert_eq!(producer_stream(), FAKE_STREAM, "producer handoff stream");
        }
    };
    let mut session = QuerySession::new(device.bootstrap(), 0, SessionMemory::default()).unwrap();
    for status in [
        CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
        CUGEO_GEOMETRY_CUDF_PRODUCER_MISMATCH,
        CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
    ] {
        // SAFETY: the fake accepts the opaque stream without accessing CUDA.
        let failure = unsafe {
            set_status(status);
            session.order_cudf_producer(FAKE_STREAM)
        }
        .unwrap_err();
        forwarded();
        match failure {
            LocalFileQueryError::Failed(error) => {
                assert_eq!(error.stage(), FileQueryStage::InputLoad);
                assert_eq!(error.layer(), RejectionLayer::Native);
                assert_eq!(error.native_status(), Some(status));
            }
            other => panic!("expected native input-load error, got {other:?}"),
        }
    }
    // SAFETY: the fake accepts the opaque stream without accessing CUDA.
    unsafe {
        set_status(0);
        session.order_cudf_producer(FAKE_STREAM)
    }
    .unwrap();
    forwarded();
    session.close();
    // SAFETY: session closure is checked before any native stream access.
    assert!(matches!(
        unsafe { session.order_cudf_producer(0) },
        Err(LocalFileQueryError::SessionClosed)
    ));
}

#[test]
fn exact_image_loader_resolves_the_complete_request_symbol_surface() {
    for (tag, symbol) in [
        (
            "without-filegdb-open",
            "cugeo_geometry_cudf_filegdb_source_open",
        ),
        ("without-kml-open", "cugeo_geometry_cudf_kml_source_open"),
        (
            "without-geopackage-open",
            "cugeo_geometry_cudf_geopackage_source_open",
        ),
        (
            "without-osm-pbf-open",
            "cugeo_geometry_cudf_osm_pbf_source_open",
        ),
    ] {
        let missing = compile_fake_dso(tag);
        // SAFETY: this image omits one required export and aborts if identity discovery runs.
        let error = match unsafe {
            NativeGroupedRequestRuntime::load(
                &missing,
                NativeGroupedRuntimeConfig::new(NativeGroupedResources::phase4_development()),
            )
        } {
            Ok(_) => panic!("an image missing {symbol} loaded"),
            Err(error) => error,
        };
        assert_eq!((error.operation(), error.status()), (symbol, None), "{tag}");
        std::fs::remove_dir_all(missing.parent().unwrap()).unwrap();
    }
    let library = compile_fake_dso("surface");
    {
        use cugeo_geometry_execution::data::c_abi::{
            CugeoGeometryCudfContext, CugeoGeometryCudfDecodeRejections,
            CugeoGeometryCudfDiagnostic, CugeoGeometryCudfFilegdbSelection,
            CugeoGeometryCudfFilegdbSource, CugeoGeometryCudfFilegdbSourceDesc,
            CugeoGeometryCudfParquetProjection, CugeoGeometryCudfTable,
            CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL,
        };
        use std::{ffi::c_void, ptr};
        // SAFETY: the test compiled the selected image against the public header.
        let image = unsafe { libloading::Library::new(&library) }.unwrap();
        type Open = unsafe extern "C" fn(
            *mut CugeoGeometryCudfContext,
            *const CugeoGeometryCudfFilegdbSourceDesc,
            *mut *mut CugeoGeometryCudfFilegdbSource,
            *mut CugeoGeometryCudfDiagnostic,
        ) -> i32;
        type Read = unsafe extern "C" fn(
            *mut CugeoGeometryCudfFilegdbSource,
            *const CugeoGeometryCudfParquetProjection,
            *const CugeoGeometryCudfFilegdbSelection,
            u32,
            *const c_void,
            u32,
            *mut CugeoGeometryCudfDecodeRejections,
            *mut *mut CugeoGeometryCudfTable,
            *mut *mut c_void,
            *mut c_void,
            *mut CugeoGeometryCudfDiagnostic,
        ) -> i32;
        // SAFETY: both types match the header declarations used to compile this image.
        let open =
            unsafe { image.get::<Open>(b"cugeo_geometry_cudf_filegdb_source_open\0") }.unwrap();
        let read =
            unsafe { image.get::<Read>(b"cugeo_geometry_cudf_filegdb_source_read\0") }.unwrap();
        let mut diagnostic = CugeoGeometryCudfDiagnostic::new();
        let mut source = ptr::NonNull::<CugeoGeometryCudfFilegdbSource>::dangling().as_ptr();
        // SAFETY: this non-operational witness never accesses the opaque context or source.
        let status = unsafe {
            open(
                ptr::null_mut(),
                &CugeoGeometryCudfFilegdbSourceDesc::new(),
                &mut source,
                &mut diagnostic,
            )
        };
        assert_eq!(
            (status, diagnostic.status),
            (
                CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL,
                CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL
            )
        );
        assert!(source.is_null());
        let mut table = ptr::NonNull::<CugeoGeometryCudfTable>::dangling().as_ptr();
        let mut geometry = ptr::NonNull::<c_void>::dangling().as_ptr();
        let mut info = [0xa5u8; 16];
        // SAFETY: inputs match the public signature; the witness only clears handle outputs.
        let status = unsafe {
            read(
                source,
                &CugeoGeometryCudfParquetProjection::new(),
                &CugeoGeometryCudfFilegdbSelection::new(),
                0,
                ptr::null(),
                0,
                ptr::null_mut(),
                &mut table,
                &mut geometry,
                info.as_mut_ptr().cast(),
                &mut diagnostic,
            )
        };
        assert_eq!(
            (status, diagnostic.status),
            (
                CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL,
                CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL
            )
        );
        assert!(table.is_null() && geometry.is_null());
        assert_eq!(info, [0xa5; 16]);
    }
    let mut config = NativeGroupedRuntimeConfig::new(NativeGroupedResources::phase4_development());
    config.expected_backend_digest = Some(CugeoGeometryCudfDigest256 { bytes: [0x5a; 32] });
    // SAFETY: this test compiled every frozen current C ABI symbol into the selected DSO.
    let mut runtime = unsafe { NativeGroupedRequestRuntime::load(&library, config) }.unwrap();
    assert_eq!(
        runtime.complete_backend_digest(),
        CugeoGeometryCudfDigest256 { bytes: [0x5a; 32] }
    );
    let sdk = runtime.spatial_identity();
    assert_eq!(sdk.provider, b"fake-provider");
    assert_eq!(sdk.profile, b"fake-profile");
    assert_eq!(
        sdk.component_digest,
        CugeoGeometryCudfDigest256 { bytes: [11; 32] }
    );
    assert_eq!(
        sdk.qualification_digest,
        CugeoGeometryCudfDigest256 { bytes: [12; 32] }
    );
    let mut files = LocalFileCatalog::new();
    files
        .insert_file("features", "/data/features.parquet")
        .unwrap();
    let discovered = runtime
        .discover_local_file_catalog(
            cugeo_geometry_execution::file_query::sql_source_assignments(&files).unwrap(),
            GroupedRequestLimits::default(),
        )
        .unwrap();
    assert_eq!(discovered.declarations().len(), 1);
    assert_eq!(discovered.bound_catalog().len(), 1);
    assert_eq!(
        discovered.declarations()[0]
            .fields
            .iter()
            .map(|column| column.value_type.clone())
            .collect::<Vec<_>>(),
        [
            ValueType::binary(true),
            ValueType::int64(false),
            ValueType::text(true),
            ValueType::decimal(15, 5, false),
        ]
    );
    assert!(matches!(
        discovered.declarations()[0].fields[0].value_type.data,
        DataType::Binary
    ));

    let (installed, records) = cugeo_geometry_execution::file_query::install_sql_sources(
        &discovered,
        cugeo_geometry_sql::SqlCatalog::default(),
    )
    .unwrap();
    assert_eq!(
        installed.tables[0].declaration,
        discovered.declarations()[0]
    );
    assert_eq!(
        records[0].columns.len(),
        discovered.declarations()[0].fields.len()
    );
    let error = cugeo_geometry_execution::file_query::install_sql_sources(&discovered, installed)
        .expect_err("duplicate namespace fails");
    assert_eq!(
        error.stage(),
        cugeo_geometry_execution::file_query::FileQueryStage::InputLoad
    );

    // Metadata ABI seam: neutral declarations preserve labels SQL rejects.
    // Native source/lease cleanup is exercised by query_session_live.
    // SAFETY: the test compiled this trusted image from the source above.
    let image = unsafe { libloading::Library::new(&library) }.unwrap();
    // SAFETY: this test built the setter with the exact signature below.
    let labels =
        unsafe { image.get::<unsafe extern "C" fn(i32)>(b"fake_set_column_label_mode\0") }.unwrap();
    for mode in [1, 2, 3] {
        // SAFETY: the function belongs to this test DSO.
        unsafe { labels(mode) };
        let neutral = runtime
            .discover_local_file_catalog(
                cugeo_geometry_execution::file_query::sql_source_assignments(&files).unwrap(),
                GroupedRequestLimits::default(),
            )
            .unwrap();
        let fields = &neutral.declarations()[0].fields;
        assert_eq!(
            fields.iter().map(|field| field.id.0).collect::<Vec<_>>(),
            [0, 1, 2, 3]
        );
        if mode == 1 {
            assert_eq!(fields[1].name, fields[2].name);
        }
        if mode == 2 {
            assert!(fields[1].name.len() > 63);
        }
        let input = cugeo_geometry_execution::data::InputId::try_new("features").unwrap();
        assert_eq!(
            neutral
                .bound_catalog()
                .get(&input)
                .map(|source| source.row_count()),
            Some(Some(if mode == 3 { 0 } else { 3 }))
        );
        assert_eq!(
            cugeo_geometry_execution::file_query::install_sql_sources(
                &neutral,
                cugeo_geometry_sql::SqlCatalog::default()
            )
            .is_ok(),
            mode == 3
        );
    }
    // SAFETY: as above; later metadata cases use the default declarations.
    unsafe { labels(0) };

    // A .shp path is discovered through the Shapefile source: its geometry
    // column is Binary (decoded by ST_GeomFromWKB) with a family hint.
    let mut shapefiles = LocalFileCatalog::new();
    shapefiles
        .insert_file("parcels", "/data/parcels.shp")
        .unwrap();
    let discovered = runtime
        .discover_local_file_catalog(
            cugeo_geometry_execution::file_query::sql_source_assignments(&shapefiles).unwrap(),
            GroupedRequestLimits::default(),
        )
        .unwrap();
    assert_eq!(discovered.declarations().len(), 1);
    assert_eq!(
        discovered.declarations()[0]
            .fields
            .iter()
            .map(|column| (column.name.clone(), column.value_type.clone()))
            .collect::<Vec<_>>(),
        [
            ("NAME".to_owned(), ValueType::text(true)),
            ("geometry".to_owned(), ValueType::binary(true)),
        ]
    );
    // A Shapefile's live-row count is not known at discovery.
    let parcels = cugeo_geometry_execution::source::FileRelation::new("parcels").unwrap();
    assert_eq!(
        discovered
            .bound_catalog()
            .get(&cugeo_geometry_execution::data::InputId::try_new(parcels.name()).unwrap())
            .map(|source| source.row_count()),
        Some(None)
    );

    // A .fgb path is discovered through the FlatGeobuf source: its geometry
    // column is Binary (decoded by ST_GeomFromWKB) and the header count is
    // the relation's row count.
    let mut flatgeobufs = LocalFileCatalog::new();
    flatgeobufs
        .insert_file("parcels", "/data/parcels.FGB")
        .unwrap();
    let discovered = runtime
        .discover_local_file_catalog(
            cugeo_geometry_execution::file_query::sql_source_assignments(&flatgeobufs).unwrap(),
            GroupedRequestLimits::default(),
        )
        .unwrap();
    assert_eq!(discovered.declarations().len(), 1);
    assert_eq!(
        discovered.declarations()[0]
            .fields
            .iter()
            .map(|column| (column.name.clone(), column.value_type.clone()))
            .collect::<Vec<_>>(),
        [
            ("id".to_owned(), ValueType::int32(true)),
            ("geometry".to_owned(), ValueType::binary(true)),
        ]
    );
    let parcels = cugeo_geometry_execution::source::FileRelation::new("parcels").unwrap();
    assert_eq!(
        discovered
            .bound_catalog()
            .get(&cugeo_geometry_execution::data::InputId::try_new(parcels.name()).unwrap())
            .map(|source| source.row_count()),
        Some(Some(9))
    );

    let mut mismatch =
        NativeGroupedRuntimeConfig::new(NativeGroupedResources::phase4_development());
    mismatch.expected_backend_digest = Some(CugeoGeometryCudfDigest256 { bytes: [0; 32] });
    // SAFETY: same complete fake current C ABI DSO; the independent digest pin must reject it.
    let error = match unsafe { NativeGroupedRequestRuntime::load(&library, mismatch) } {
        Ok(_) => panic!("mismatched exact-image digest was accepted"),
        Err(error) => error,
    };
    assert_eq!(error.operation(), "cugeo_geometry_cudf_get_build_identity");

    std::fs::remove_dir_all(library.parent().unwrap()).unwrap();
}

/// GeoJSON documents are discovered through the native GeoJSON source,
/// opened as the format their catalog entry names, with the reader's
/// columns, Feature count and SRID; a failed open, a source whose last
/// column is not its geometry (no columns, or a property after the geometry),
/// more columns than a FieldId addresses or another format than the one
/// opened is an error, never an empty schema. Every opened source is released
/// once, before the context that opened it.
#[test]
fn geojson_documents_are_discovered_through_the_native_geojson_source() {
    use cugeo_geometry_execution::source::FileRelation;
    let library = compile_fake_dso("geojson");
    // SAFETY: the fake DSO exports these accessors with these signatures.
    let image = unsafe { libloading::Library::new(&library) }.unwrap();
    let live_sources =
        unsafe { image.get::<unsafe extern "C" fn() -> i32>(b"fake_geojson_live\0") }.unwrap();
    let released_without_context = unsafe {
        image.get::<unsafe extern "C" fn() -> i32>(b"fake_geojson_released_without_context\0")
    }
    .unwrap();
    let mut config = NativeGroupedRuntimeConfig::new(NativeGroupedResources::phase4_development());
    config.expected_backend_digest = Some(CugeoGeometryCudfDigest256 { bytes: [0x5a; 32] });
    // SAFETY: this test compiled every frozen current C ABI symbol into the selected DSO.
    let mut runtime = unsafe { NativeGroupedRequestRuntime::load(&library, config) }.unwrap();
    let discover = |runtime: &mut NativeGroupedRequestRuntime, path: &str| {
        let mut files = LocalFileCatalog::new();
        files.insert_file("features", path).unwrap();
        runtime.discover_local_file_catalog(
            cugeo_geometry_execution::file_query::sql_source_assignments(&files).unwrap(),
            GroupedRequestLimits::default(),
        )
    };
    let mut geometry =
        cugeo_geometry_plan::GeometryType::planar(cugeo_geometry_plan::Family::all());
    geometry.axes = [
        cugeo_geometry_plan::Axes::XY,
        cugeo_geometry_plan::Axes::XYZ,
    ]
    .into();
    geometry
        .properties
        .iter_mut()
        .find(|property| property.id == "spatial:crs")
        .unwrap()
        .value = cugeo_geometry_plan::PropertyState::Uniform(Some(
        cugeo_geometry_plan::PropertyValue::Crs(cugeo_geometry_plan::Crs::Opaque {
            producer: "postgis:srid".into(),
            identity: "4326".into(),
        }),
    ));
    let geometry = ValueType {
        data: DataType::Geometry(geometry),
        nullable: true,
    };
    let features = FileRelation::new("features").unwrap();
    for (path, first, rows) in [
        ("/data/features.geojson", ("name", ValueType::text(true)), 7),
        ("/data/features.geojsonl", ("id", ValueType::int64(true)), 4),
    ] {
        let discovered = discover(&mut runtime, path).unwrap();
        assert_eq!(
            discovered.declarations()[0]
                .fields
                .iter()
                .map(|column| (column.name.as_str(), column.value_type.clone()))
                .collect::<Vec<_>>(),
            [first, ("geometry", geometry.clone())],
            "{path}"
        );
        assert_eq!(
            discovered
                .bound_catalog()
                .get(&cugeo_geometry_execution::data::InputId::try_new(features.name()).unwrap())
                .map(|source| source.row_count()),
            Some(Some(rows)),
            "{path}"
        );
        let geometry = ("features".to_owned(), "geometry".to_owned());
        assert_eq!(
            discovered.geometry_srids().iter().collect::<Vec<_>>(),
            [(&geometry, &4326)],
            "{path}"
        );
        // The reader decides each Feature's family at decode: no declaration.
        assert!(discovered.geometry_hints().is_empty(), "{path}");
        assert_eq!(discovered.bound_catalog().len(), 1, "{path}");
    }

    let missing = match discover(&mut runtime, "/data/missing.geojson") {
        Ok(_) => panic!("a failed GeoJSON open produced a schema"),
        Err(error) => error,
    };
    assert_eq!(
        (missing.operation(), missing.status()),
        (
            "cugeo_geometry_cudf_geojson_source_open",
            Some(cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_IO_ERROR)
        )
    );
    for path in [
        "/data/geometryless.geojson",
        "/data/wide.geojson",
        "/data/misreported.geojson",
        "/data/misordered.geojson",
    ] {
        let error = match discover(&mut runtime, path) {
            Ok(_) => panic!("{path}: discovery produced a schema"),
            Err(error) => error,
        };
        assert_eq!(
            (error.operation(), error.status()),
            ("discover GeoJSON schema", None),
            "{path}"
        );
        assert!(!error.is_capability_gap(), "{path}");
    }
    // Each discovery released its context and, first, every source it opened.
    // SAFETY: the accessors read statics of the loaded fake image.
    assert_eq!(unsafe { live_sources() }, 0);
    assert_eq!(unsafe { released_without_context() }, 0);

    drop(runtime);
    drop(image);
    std::fs::remove_dir_all(library.parent().unwrap()).unwrap();
}

#[test]
fn the_retain_reserve_opt_in_sets_the_process_policy_and_reserve_and_staging_calls_reach_the_image()
{
    use cugeo_geometry_execution::native_grouped_request::{
        DeviceReservePolicy, PinnedHostStaging,
    };
    let library = compile_fake_dso("reserve");
    // SAFETY: the fake DSO defines this accessor with this signature.
    let image = unsafe { libloading::Library::new(&library) }.unwrap();
    // SAFETY: as above.
    let policy =
        unsafe { image.get::<unsafe extern "C" fn() -> u32>(b"fake_reserve_policy\0") }.unwrap();
    let config = |reserve| {
        let mut config =
            NativeGroupedRuntimeConfig::new(NativeGroupedResources::phase4_development());
        config.expected_backend_digest = Some(CugeoGeometryCudfDigest256 { bytes: [0x5a; 32] });
        config.device_reserve = reserve;
        config
    };
    // A preloaded image reports the reserve without a runtime, for sizing.
    // SAFETY: this test compiled every frozen current C ABI symbol into the selected DSO.
    let preloaded = unsafe { NativeGroupedRequestRuntime::preload(&library) }.unwrap();
    assert_eq!(preloaded.device_reserve_bytes(0).unwrap(), 8192);
    assert_eq!(preloaded.device_reserve_bytes(1).unwrap(), 0);
    // The process's pinned host staging, field for field.
    assert_eq!(
        preloaded.pinned_host_staging().unwrap(),
        PinnedHostStaging {
            wrapped: true,
            pageable_permitted: true,
            default_pool_unreserved: false,
            pinned_allocations: 5,
            pageable_allocations: 3,
            pageable_live: 1,
            pageable_retained: 0,
            host_allocation_failures: 2,
        }
    );
    // The default leaves the backend's policy untouched.
    // SAFETY: as above.
    let runtime = unsafe {
        NativeGroupedRequestRuntime::load(&library, config(DeviceReservePolicy::Release))
    }
    .unwrap();
    // SAFETY: the accessor reads a static of the loaded fake.
    assert_eq!(unsafe { policy() }, 99);
    assert_eq!(runtime.release_device_reserve(0).unwrap(), 4096);
    assert_eq!(runtime.release_device_reserve(1).unwrap(), 0);
    drop(runtime);
    // SAFETY: as above.
    let runtime =
        unsafe { NativeGroupedRequestRuntime::load(&library, config(DeviceReservePolicy::Retain)) }
            .unwrap();
    // SAFETY: as above.
    assert_eq!(unsafe { policy() }, 1);
    drop(runtime);
    // A process owner's choice at any other time reaches the image both ways
    // once the bootstrap's pin is accepted; a rejected pin sets nothing.
    let bootstrap = |pin: u8| cugeo_geometry_execution::query_cli::NativeQueryBootstrap {
        library: library.clone(),
        expected_backend_digest: Some(CugeoGeometryCudfDigest256 { bytes: [pin; 32] }),
        #[cfg(feature = "test-device-allocator")]
        device_allocator_library: None,
    };
    let set = |pin: u8, policy| {
        let (image, _) = cugeo_geometry_execution::query_cli::accepted_image(&bootstrap(pin))?;
        Ok::<_, cugeo_geometry_execution::query_cli::LocalFileQueryError>(
            image.set_device_reserve_policy(policy),
        )
    };
    set(0x5a, DeviceReservePolicy::Release).unwrap().unwrap();
    // SAFETY: as above.
    assert_eq!(unsafe { policy() }, 0);
    set(0x5a, DeviceReservePolicy::Retain).unwrap().unwrap();
    // SAFETY: as above.
    assert_eq!(unsafe { policy() }, 1);
    assert!(set(0x5b, DeviceReservePolicy::Release).is_err());
    // SAFETY: as above.
    assert_eq!(unsafe { policy() }, 1);
    // A native refusal of the policy keeps its status, as a CPU-only image's.
    // SAFETY: the fake DSO defines this setter with this signature.
    let refuse =
        unsafe { image.get::<unsafe extern "C" fn(i32)>(b"fake_set_policy_status\0") }.unwrap();
    // SAFETY: the setter writes a static of the loaded fake.
    unsafe { refuse(cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL) };
    let refused = set(0x5a, DeviceReservePolicy::Release)
        .unwrap()
        .unwrap_err();
    assert_eq!(
        (refused.operation(), refused.status()),
        (
            "cugeo_geometry_cudf_device_reserve_policy_set",
            Some(cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL)
        )
    );
    // SAFETY: as above.
    assert_eq!(unsafe { policy() }, 1);
    drop(image);
    std::fs::remove_dir_all(library.parent().unwrap()).unwrap();
}

const GIB: u64 = 1 << 30;

/// Reruns the calling test, `name`, as a child that loads a fake CUDA driver
/// as `libcuda.so.1` before sizing loads the driver; the free memory the
/// sizing reads, and with it each budget, is then exact. True in the child,
/// which runs the body; the parent returns after the child passes.
fn in_fake_driver_child(name: &str) -> bool {
    const CHILD: &str = "SPATIAL_EXECUTION_FAKE_CUDA_DRIVER";
    if std::env::var_os(CHILD).is_some() {
        return true;
    }
    let output = Command::new(std::env::current_exe().unwrap())
        .args([name, "--exact", "--nocapture", "--test-threads=1"])
        .env(CHILD, "1")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && stdout.contains("test result: ok. 1 passed"),
        "child failed: {}\n{stdout}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    false
}

/// The fake CUDA driver and fake image of a child process: device 0 is a
/// 64 GiB device whose free memory, as the image reports it, and pool reserve
/// the test sets. Drop every session before the device.
struct FakeDevice {
    library: PathBuf,
    set_device_free: unsafe extern "C" fn(u64),
    set_reserve: unsafe extern "C" fn(u64),
    set_executes: unsafe extern "C" fn(i32),
    _drivers: [libloading::Library; 2],
    _image: libloading::Library,
}

impl FakeDevice {
    const TOTAL: u64 = 64 * GIB;

    fn open(tag: &str) -> Self {
        let library = compile_fake_dso(tag);
        let driver_source = library.with_file_name("cuda.c");
        std::fs::write(
            &driver_source,
            r#"
#include <stddef.h>
static size_t device_total;
void fake_set_device_total(size_t t) { device_total=t; }
int cuInit(unsigned f) { (void)f;return 0; }
int cuDeviceGet(int* d, int o) { *d=o;return o==0?0:101; }
int cuDevicePrimaryCtxRetain(void** c, int d) { (void)d;*c=(void*)1;return 0; }
int cuDevicePrimaryCtxRelease_v2(int d) { (void)d;return 0; }
int cuDeviceTotalMem_v2(size_t* t, int d) { (void)d;*t=device_total;return 0; }
"#,
        )
        .unwrap();
        let driver_path = library.with_file_name("fake-cuda.so");
        let compiled = Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()))
            .args(["-std=c11", "-shared", "-fPIC", "-Wl,-soname,libcuda.so.1"])
            .arg(&driver_source)
            .arg("-o")
            .arg(&driver_path)
            .output()
            .unwrap();
        assert!(
            compiled.status.success(),
            "{}",
            String::from_utf8_lossy(&compiled.stderr)
        );
        // SAFETY: the fake driver has no initializers. Loaded first in this
        // process, it is the object every later load of `libcuda.so.1` returns.
        let first = unsafe { libloading::Library::new(&driver_path) }.unwrap();
        // SAFETY: as above.
        let driver = unsafe { libloading::Library::new("libcuda.so.1") }.unwrap();
        // SAFETY: the fake driver defines this setter with this signature.
        let set_device_total =
            *unsafe { driver.get::<unsafe extern "C" fn(usize)>(b"fake_set_device_total\0") }
                .expect("libcuda.so.1 is the fake driver");
        // SAFETY: the setter writes a static of the loaded fake.
        unsafe { set_device_total(Self::TOTAL as usize) };
        // SAFETY: the fake DSO defines this setter with this signature.
        let image = unsafe { libloading::Library::new(&library) }.unwrap();
        // SAFETY: as above.
        let set_device_free =
            *unsafe { image.get::<unsafe extern "C" fn(u64)>(b"fake_set_device_free\0") }.unwrap();
        // SAFETY: as above.
        let set_reserve =
            *unsafe { image.get::<unsafe extern "C" fn(u64)>(b"fake_set_reserve\0") }.unwrap();
        // SAFETY: as above.
        let set_executes =
            *unsafe { image.get::<unsafe extern "C" fn(i32)>(b"fake_set_executes\0") }.unwrap();
        Self {
            library,
            set_device_free,
            set_reserve,
            set_executes,
            _drivers: [first, driver],
            _image: image,
        }
    }

    /// `free` bytes free on the device, and a pool reserve of `reserve`.
    fn set(&self, free: u64, reserve: u64) {
        // SAFETY: the setters write statics of the loaded fakes.
        unsafe {
            (self.set_device_free)(free);
            (self.set_reserve)(reserve);
        }
    }

    /// Whether the fake image compiles and runs a program.
    fn set_executes(&self, executes: bool) {
        // SAFETY: the setter writes a static of the loaded fake.
        unsafe { (self.set_executes)(i32::from(executes)) }
    }

    fn bootstrap(&self) -> cugeo_geometry_execution::query_cli::NativeQueryBootstrap {
        cugeo_geometry_execution::query_cli::NativeQueryBootstrap {
            library: self.library.clone(),
            expected_backend_digest: Some(CugeoGeometryCudfDigest256 { bytes: [0x5a; 32] }),
            #[cfg(feature = "test-device-allocator")]
            device_allocator_library: None,
        }
    }
}

impl Drop for FakeDevice {
    fn drop(&mut self) {
        std::fs::remove_dir_all(self.library.parent().unwrap()).unwrap();
    }
}

/// The catalog of the one-column query these tests run.
fn sized_query_catalog() -> LocalFileCatalog {
    let mut catalog = LocalFileCatalog::new();
    catalog.insert_file("t", "/data/t.parquet").unwrap();
    catalog
}

/// Runs one query on `session`, which must fail where the fake image cannot
/// compile a program, after sizing, and returns the envelopes it was sized to.
fn sized_budget(
    session: &mut cugeo_geometry_execution::query_cli::QuerySession,
    catalog: &LocalFileCatalog,
) -> NativeGroupedResources {
    use cugeo_geometry_execution::{
        data::c_abi::CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL,
        file_query::{FileQueryStage, ResultGeometryEncoding},
        query_cli::LocalFileQueryError,
    };
    match session.execute("SELECT key FROM t", catalog, ResultGeometryEncoding::Ewkb) {
        Err(LocalFileQueryError::Failed(error)) => assert_eq!(
            (error.stage(), error.native_status()),
            (
                FileQueryStage::ProgramCompilation,
                Some(CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL)
            )
        ),
        Err(other) => panic!("expected the fake image's compile refusal, got {other:?}"),
        Ok(_) => panic!("the fake image compiled a program"),
    }
    session.query_resources().unwrap()
}

/// Runs one query on `session`, which the fake image completes, and returns
/// the envelopes it ran under.
fn completed_budget(
    session: &mut cugeo_geometry_execution::query_cli::QuerySession,
    catalog: &LocalFileCatalog,
) -> NativeGroupedResources {
    let result = session
        .execute(
            "SELECT key FROM t",
            catalog,
            cugeo_geometry_execution::file_query::ResultGeometryEncoding::Ewkb,
        )
        .unwrap_or_else(|error| panic!("the fake image completes the query: {error:?}"));
    assert_eq!(result.info().row_count, 3);
    drop(result);
    session.query_resources().unwrap()
}

/// Every budget a session sizes from the device's free memory counts the
/// process pool's reserve as free, also when the device has none free: a
/// capped session's context budget, sized when the session opens its
/// context, and an uncapped session's per-query budget, in a new context and
/// again in a reused one. The fake driver makes the free memory, and with it
/// each budget, exact.
#[test]
fn session_budgets_count_the_pool_reserve_as_free_device_memory() {
    use cugeo_geometry_execution::query_cli::{QuerySession, SessionMemory};
    const TEST: &str = "session_budgets_count_the_pool_reserve_as_free_device_memory";
    if !in_fake_driver_child(TEST) {
        return;
    }
    let device = FakeDevice::open("budgets");
    let bootstrap = device.bootstrap();
    let catalog = sized_query_catalog();
    let capped = || {
        QuerySession::new(
            bootstrap.clone(),
            0,
            SessionMemory {
                device_memory_limit_bytes: 1 << 40,
                device_allocator: None,
                device_reserve: None,
            },
        )
        .unwrap()
    };
    let uncapped = || QuerySession::new(bootstrap.clone(), 0, SessionMemory::default()).unwrap();
    let budget = |session: &mut QuerySession| sized_budget(session, &catalog).input_device_bytes;
    // A 64 GiB device: each budget is the free memory less an eighth of that.
    device.set(24 * GIB, 0);
    let mut reused = uncapped();
    let free = [budget(&mut capped()), budget(&mut reused)];
    device.set(16 * GIB, 0);
    let used = [budget(&mut capped()), budget(&mut uncapped())];
    device.set(16 * GIB, 8 * GIB);
    let reserved = [
        budget(&mut capped()),
        budget(&mut uncapped()),
        budget(&mut reused),
    ];
    device.set(0, 24 * GIB);
    let reserve_only = [budget(&mut capped()), budget(&mut uncapped())];
    assert_eq!(free, [16 * GIB; 2], "capped, uncapped");
    assert_eq!(used, [8 * GIB; 2], "capped, uncapped");
    assert_eq!(reserved, [16 * GIB; 3], "capped, uncapped, reused uncapped");
    assert_eq!(reserve_only, [16 * GIB; 2], "capped, uncapped");
}

/// A session's `device_reserve` reaches `cugeo_geometry_cudf_device_reserve_grow` once its
/// context opens, `Limit` as `u64::MAX`, and the session reports the record;
/// without it nothing is requested. A failed call and an outcome the
/// bindings do not know leave no reservation, and the query runs on to the
/// fake image's compile refusal either way.
#[test]
fn a_session_reserves_the_device_pool_on_request_when_its_context_opens() {
    use cugeo_geometry_execution::{
        data::c_abi::{
            CUGEO_GEOMETRY_CUDF_DEVICE_RESERVATION_RESERVED, CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
        },
        native_grouped_request::{DeviceReservation, DeviceReservationOutcome},
        query_cli::{DeviceReserveRequest, QuerySession, SessionMemory},
    };
    const TEST: &str = "a_session_reserves_the_device_pool_on_request_when_its_context_opens";
    if !in_fake_driver_child(TEST) {
        return;
    }
    let device = FakeDevice::open("reservation");
    device.set(24 * GIB, 0);
    // SAFETY: the fake DSO defines these with these signatures.
    let image = unsafe { libloading::Library::new(&device.library) }.unwrap();
    // SAFETY: as above.
    let set_reservation =
        *unsafe { image.get::<unsafe extern "C" fn(u32, i32)>(b"fake_set_reservation\0") }.unwrap();
    // SAFETY: as above.
    let requested =
        *unsafe { image.get::<unsafe extern "C" fn() -> u64>(b"fake_reservation_requested\0") }
            .unwrap();
    // SAFETY: as above.
    let reservations =
        *unsafe { image.get::<unsafe extern "C" fn() -> i32>(b"fake_reservations\0") }.unwrap();
    let catalog = sized_query_catalog();
    let bootstrap = device.bootstrap();
    let session = |device_reserve| {
        QuerySession::new(
            bootstrap.clone(),
            0,
            SessionMemory {
                device_reserve,
                ..SessionMemory::default()
            },
        )
        .unwrap()
    };

    let mut plain = session(None);
    sized_budget(&mut plain, &catalog);
    // SAFETY: the accessors read statics of the loaded fake.
    assert_eq!(unsafe { reservations() }, 0);
    assert_eq!(plain.device_reservation(), None);

    let mut limit = session(Some(DeviceReserveRequest::Limit));
    assert_eq!(limit.device_reservation(), None, "before the context opens");
    let opened = reserved_before_any_input(&image);
    sized_budget(&mut limit, &catalog);
    // SAFETY: as above.
    assert_eq!(unsafe { (reservations(), requested()) }, (1, u64::MAX));
    opened.check("the session");
    assert_eq!(
        limit.device_reservation(),
        Some(DeviceReservation {
            outcome: DeviceReservationOutcome::Reserved,
            requested_bytes: u64::MAX,
            target_bytes: 8 * GIB,
            reserve_before_bytes: 4096,
            reserve_after_bytes: 8 * GIB,
            elapsed_ns: 1_500_000,
            cuda_status: 0,
        })
    );
    sized_budget(&mut limit, &catalog);
    // SAFETY: as above.
    assert_eq!(
        unsafe { reservations() },
        1,
        "once per context, not per query"
    );

    let mut bytes = session(Some(DeviceReserveRequest::Bytes(3 * GIB)));
    sized_budget(&mut bytes, &catalog);
    // SAFETY: as above.
    assert_eq!(unsafe { requested() }, 3 * GIB);
    assert_eq!(
        bytes.device_reservation().map(|r| r.target_bytes),
        Some(3 * GIB)
    );

    // SAFETY: the setter writes statics of the loaded fake.
    unsafe {
        set_reservation(
            CUGEO_GEOMETRY_CUDF_DEVICE_RESERVATION_RESERVED,
            CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
        )
    };
    let mut failed = session(Some(DeviceReserveRequest::Limit));
    sized_budget(&mut failed, &catalog);
    assert_eq!(failed.device_reservation(), None, "a failed call");

    // SAFETY: as above.
    unsafe { set_reservation(99, 0) };
    let mut unknown = session(Some(DeviceReserveRequest::Limit));
    sized_budget(&mut unknown, &catalog);
    assert_eq!(unknown.device_reservation(), None, "an unknown outcome");
}

/// The fake image's count of input sources opened, read when a reservation is
/// to be checked against it.
struct SourcesOpened<'image> {
    opened: libloading::Symbol<'image, unsafe extern "C" fn() -> i32>,
    at_reservation: libloading::Symbol<'image, unsafe extern "C" fn() -> i32>,
    before: i32,
}

/// The sources opened so far, so that `check` finds the next reservation made
/// before any further source opened, and a source opened after it.
fn reserved_before_any_input(image: &libloading::Library) -> SourcesOpened<'_> {
    // SAFETY: the fake DSO defines these with these signatures.
    let opened =
        unsafe { image.get::<unsafe extern "C" fn() -> i32>(b"fake_sources_opened\0") }.unwrap();
    // SAFETY: as above.
    let at_reservation = unsafe {
        image.get::<unsafe extern "C" fn() -> i32>(b"fake_sources_opened_at_reservation\0")
    }
    .unwrap();
    // SAFETY: the accessor reads a static of the loaded fake.
    let before = unsafe { opened() };
    SourcesOpened {
        opened,
        at_reservation,
        before,
    }
}

impl SourcesOpened<'_> {
    fn check(&self, path: &str) {
        // SAFETY: the accessors read statics of the loaded fake.
        let (at_reservation, opened) = unsafe { ((self.at_reservation)(), (self.opened)()) };
        assert_eq!(
            at_reservation, self.before,
            "{path} reserves before it opens an input"
        );
        assert!(
            opened > self.before,
            "{path} opened its input after the reservation"
        );
    }
}

/// `cugeo-geometry-query --device-reserve`: the process owner's query reserves once its
/// context opens, before it opens any input, and runs on to the fake image's
/// compile refusal.
#[test]
fn geometry_query_reserves_the_device_pool_before_it_opens_an_input() {
    use cugeo_geometry_execution::{
        data::c_abi::CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL,
        file_query::FileQueryStage,
        planning::physical::select::{SelectOptions, UniqueKeys},
        query_cli::{
            execute_local_file_query_with_options, DeviceReserveRequest, LocalFileQueryError,
            LocalFileQueryRequest,
        },
    };
    const TEST: &str = "geometry_query_reserves_the_device_pool_before_it_opens_an_input";
    if !in_fake_driver_child(TEST) {
        return;
    }
    let device = FakeDevice::open("cugeo-geometry-query-reservation");
    device.set(24 * GIB, 0);
    // SAFETY: the fake DSO defines these with these signatures.
    let image = unsafe { libloading::Library::new(&device.library) }.unwrap();
    // SAFETY: as above.
    let requested =
        *unsafe { image.get::<unsafe extern "C" fn() -> u64>(b"fake_reservation_requested\0") }
            .unwrap();
    let request = LocalFileQueryRequest {
        sql: "SELECT key FROM t".to_owned(),
        sql_path: PathBuf::from("query.sql"),
        file_catalog: sized_query_catalog(),
    };
    let opened = reserved_before_any_input(&image);
    match execute_local_file_query_with_options(
        &request,
        &device.bootstrap(),
        &[],
        SelectOptions::default(),
        &UniqueKeys::new(),
        0,
        Some(DeviceReserveRequest::Bytes(3 * GIB)),
    ) {
        Err(LocalFileQueryError::Failed(error)) => assert_eq!(
            (error.stage(), error.native_status()),
            (
                FileQueryStage::ProgramCompilation,
                Some(CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL)
            )
        ),
        other => panic!("expected the fake image's compile refusal, got {other:?}"),
    }
    // SAFETY: the accessor reads a static of the loaded fake.
    assert_eq!(unsafe { requested() }, 3 * GIB);
    opened.check("cugeo-geometry-query");
}

/// One reused session of each kind, through a drop in the device's free memory
/// and its recovery: the unlimited session sizes every query from the free
/// memory at that query, and the limited one keeps the budget it was sized to
/// when it opened its context, whatever the free memory does. The fake image
/// completes each query, so a budget kept after a successful query shows too.
#[test]
fn a_reused_unlimited_session_follows_free_memory_and_a_limited_one_keeps_its_budget() {
    use cugeo_geometry_execution::query_cli::{QuerySession, SessionMemory};
    const TEST: &str =
        "a_reused_unlimited_session_follows_free_memory_and_a_limited_one_keeps_its_budget";
    const LIMIT: u64 = 4 * GIB;
    if !in_fake_driver_child(TEST) {
        return;
    }
    let device = FakeDevice::open("follows-free");
    device.set_executes(true);
    let bootstrap = device.bootstrap();
    let catalog = sized_query_catalog();
    let mut unlimited = QuerySession::new(bootstrap.clone(), 0, SessionMemory::default()).unwrap();
    let mut limited = QuerySession::new(
        bootstrap,
        0,
        SessionMemory {
            device_memory_limit_bytes: LIMIT,
            device_allocator: None,
            device_reserve: None,
        },
    )
    .unwrap();
    let mut state = |free: u64| {
        device.set(free, 0);
        (
            completed_budget(&mut unlimited, &catalog),
            completed_budget(&mut limited, &catalog),
        )
    };
    // On the 64 GiB device the headroom is 8 GiB, shrinking to half of what is
    // free below 16 GiB: 24 GiB free sizes 16 GiB, and 6 GiB sizes 3 GiB, under
    // the limit, so a limited session that sized again would show it.
    let states = [state(24 * GIB), state(6 * GIB), state(24 * GIB)];
    // Input, spatial, relational, export and composite.
    let envelopes = |resources: NativeGroupedResources| {
        [
            resources.input_device_bytes,
            resources.spatial_device_bytes,
            resources.relational_device_bytes,
            resources.export_device_bytes,
            resources.composite_device_bytes,
        ]
    };
    assert_eq!(
        states.map(|(unlimited, _)| envelopes(unlimited)),
        [16, 3, 16].map(|gib| [gib * GIB; 5]),
        "unlimited, before, during, after"
    );
    assert_eq!(
        states.map(|(_, limited)| envelopes(limited)),
        [[LIMIT; 5]; 3],
        "limited, before, during, after"
    );
    for (unlimited, limited) in states {
        assert_eq!(unlimited.device_memory_limit_bytes, 0);
        assert_eq!(limited.device_memory_limit_bytes, LIMIT);
    }
}

/// An unlimited session that finds no free device memory to size a query
/// refuses it as its device resource limit, by code, naming what its live
/// results retain; the same session runs a query once free memory returns.
#[test]
fn a_query_sized_from_no_free_device_memory_is_a_device_resource_limit() {
    use cugeo_geometry_execution::{
        file_query::ResultGeometryEncoding,
        query_cli::{ExhaustedMemory, LocalFileQueryError, QuerySession, SessionMemory},
    };
    const TEST: &str = "a_query_sized_from_no_free_device_memory_is_a_device_resource_limit";
    const MIB: u64 = 1 << 20;
    if !in_fake_driver_child(TEST) {
        return;
    }
    let device = FakeDevice::open("no-free-memory");
    device.set_executes(true);
    let catalog = sized_query_catalog();
    let mut session = QuerySession::new(device.bootstrap(), 0, SessionMemory::default()).unwrap();
    device.set(24 * GIB, 0);
    let held = session
        .execute("SELECT key FROM t", &catalog, ResultGeometryEncoding::Ewkb)
        .unwrap_or_else(|error| panic!("the fake image completes the query: {error:?}"));
    let retained = session.retained_device_bytes();
    assert_eq!(retained, (24, 1));

    device.set(MIB, 0);
    let refused = session
        .execute("SELECT key FROM t", &catalog, ResultGeometryEncoding::Ewkb)
        .err()
        .expect("no device memory is free to size the query");
    match &refused {
        LocalFileQueryError::ResourceLimit {
            error,
            memory:
                ExhaustedMemory::Device {
                    retained_device_bytes,
                    retained_results,
                },
        } => {
            assert!(
                matches!(**error, LocalFileQueryError::QuerySizing(_)),
                "{error:?}"
            );
            assert_eq!((*retained_device_bytes, *retained_results), retained);
        }
        other => panic!("expected a device resource limit, got {other:?}"),
    }
    assert_eq!(
        (
            refused.stage_failure().is_none(),
            refused.layer(),
            refused.native_status(),
            refused.refusal_class(),
            refused.sqlstate(),
            refused.exhausts_device_memory(),
            refused.exhausts_host_memory(),
        ),
        (
            true,
            None,
            None,
            Some(RefusalClass::ResourceLimit),
            Some("53200"),
            true,
            false,
        ),
        "{refused:?}"
    );

    drop(held);
    device.set(24 * GIB, 0);
    assert_eq!(
        completed_budget(&mut session, &catalog).input_device_bytes,
        16 * GIB
    );
}

/// A native failure outside any query stage keeps its status, where a
/// session opens its context (the pool reserve its budget counts), where a
/// reused context sizes a query (the reserve again, whose exhaustion is the
/// session's resource limit, and the envelopes the sizing sets), and where
/// it samples pinned host staging. A check Rust makes has no status.
#[test]
fn a_session_keeps_the_native_status_of_failures_outside_a_query_stage() {
    use cugeo_geometry_execution::{
        data::c_abi::{CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED, CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL},
        file_query::{FileQueryStage, RejectionLayer, ResultGeometryEncoding},
        geoparquet_write::GeoParquetWriteRequest,
        query_cli::{write_local_geoparquet, LocalFileQueryError, QuerySession, SessionMemory},
    };
    const TEST: &str = "a_session_keeps_the_native_status_of_failures_outside_a_query_stage";
    if !in_fake_driver_child(TEST) {
        return;
    }
    let device = FakeDevice::open("outside-stage");
    // SAFETY: the fake DSO defines these setters with this signature.
    let image = unsafe { libloading::Library::new(&device.library) }.unwrap();
    let setter = |name: &[u8]| {
        // SAFETY: as above.
        *unsafe { image.get::<unsafe extern "C" fn(i32)>(name) }.unwrap()
    };
    let (fail_reserve, fail_staging) = (
        setter(b"fake_set_reserve_status\0"),
        setter(b"fake_set_staging_status\0"),
    );
    let catalog = sized_query_catalog();
    let session = || QuerySession::new(device.bootstrap(), 0, SessionMemory::default()).unwrap();
    let execute = |session: &mut QuerySession| {
        session
            .execute("SELECT key FROM t", &catalog, ResultGeometryEncoding::Ewkb)
            .err()
            .expect("the fake image compiles no program")
    };
    let outside_stage = |error: &LocalFileQueryError| {
        (
            error.stage_failure().is_none(),
            error.native_failure().map(|native| native.operation()),
            error.native_status(),
            error.refusal_class(),
        )
    };
    device.set(24 * GIB, 0);
    let mut reused = session();
    sized_budget(&mut reused, &catalog);

    // SAFETY: the setters write statics of the loaded fake.
    unsafe { fail_reserve(CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED) };
    let opening = execute(&mut session());
    assert!(
        matches!(opening, LocalFileQueryError::Native(_)),
        "{opening:?}"
    );
    let sizing = execute(&mut reused);
    assert!(
        matches!(
            &sizing,
            LocalFileQueryError::ResourceLimit { error, .. }
                if matches!(**error, LocalFileQueryError::QuerySizing(_))
        ),
        "{sizing:?}"
    );
    for error in [&opening, &sizing] {
        assert_eq!(
            outside_stage(error),
            (
                true,
                Some("cugeo_geometry_cudf_device_reserve_get"),
                Some(CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED),
                Some(RefusalClass::ResourceLimit)
            ),
            "{error:?}"
        );
    }
    // SAFETY: as above.
    unsafe { fail_reserve(0) };

    // Envelopes beyond the context's, sized from more memory than the
    // context was, are refused in Rust.
    device.set(FakeDevice::TOTAL, 8 * GIB);
    let beyond = execute(&mut reused);
    assert!(
        matches!(beyond, LocalFileQueryError::QuerySizing(_)),
        "{beyond:?}"
    );
    assert_eq!(
        outside_stage(&beyond),
        (true, Some("set query resources"), None, None)
    );
    device.set(24 * GIB, 0);
    sized_budget(&mut reused, &catalog);

    // SAFETY: as above.
    unsafe { fail_staging(CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL) };
    let staging = reused
        .pinned_host_staging()
        .expect("the session has run a query")
        .unwrap_err();
    assert_eq!(
        (staging.operation(), staging.status()),
        (
            "cugeo_geometry_cudf_pinned_host_staging_get",
            Some(CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL)
        )
    );
    // SAFETY: as above.
    unsafe { fail_staging(0) };

    // The GeoParquet write: a request its Rust plan refuses fails in the
    // planner layer before any native call of the write, and a native
    // failure of the write keeps its status at Execution.
    let directory = device.library.parent().unwrap();
    let write = |geometry: &str| {
        let request = GeoParquetWriteRequest::new(
            directory.join("t.parquet"),
            directory.join("written.parquet"),
            geometry,
        );
        match write_local_geoparquet(&request, &device.bootstrap()) {
            Err(LocalFileQueryError::Failed(error)) => (
                error.stage(),
                error.layer(),
                error.native_status(),
                error.refusal_class(),
            ),
            other => panic!("expected a stage failure of the write, got {other:?}"),
        }
    };
    assert_eq!(
        write("absent"),
        (
            FileQueryStage::PhysicalLowering,
            RejectionLayer::Planner,
            None,
            None
        )
    );
    assert_eq!(
        write("geom"),
        (
            FileQueryStage::Execution,
            RejectionLayer::Native,
            Some(CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL),
            None
        )
    );
}

/// The process owner's choice reaches the image as libcudf's pinned pool
/// size; any other configuration leaves the image's default alone.
#[test]
fn the_process_owner_asks_the_image_for_the_query_pinned_pool_size() {
    let library = compile_fake_dso("pool-size");
    // SAFETY: the fake DSO defines this accessor with this signature.
    let image = unsafe { libloading::Library::new(&library) }.unwrap();
    // SAFETY: as above.
    let pool_size =
        unsafe { image.get::<unsafe extern "C" fn() -> u64>(b"fake_pool_size\0") }.unwrap();
    let mut config = NativeGroupedRuntimeConfig::new(NativeGroupedResources::phase4_development());
    config.expected_backend_digest = Some(CugeoGeometryCudfDigest256 { bytes: [0x5a; 32] });
    // SAFETY: this test compiled every frozen current C ABI symbol into the selected DSO.
    drop(unsafe { NativeGroupedRequestRuntime::load(&library, config.clone()) }.unwrap());
    // SAFETY: the accessor reads a static of the loaded fake.
    assert_eq!(unsafe { pool_size() }, u64::MAX);
    config.set_process_owner();
    // SAFETY: as above.
    drop(unsafe { NativeGroupedRequestRuntime::load(&library, config) }.unwrap());
    // SAFETY: as above.
    assert_eq!(
        unsafe { pool_size() },
        cugeo_geometry_execution::query_cli::QUERY_PINNED_POOL_BYTES
    );
    drop(image);
    std::fs::remove_dir_all(library.parent().unwrap()).unwrap();
}

#[test]
fn a_replaced_image_at_a_loaded_path_is_rejected_not_silently_reused() {
    let library = compile_fake_dso("replaced");
    let config = || {
        let mut config =
            NativeGroupedRuntimeConfig::new(NativeGroupedResources::phase4_development());
        config.expected_backend_digest = Some(CugeoGeometryCudfDigest256 { bytes: [0x5a; 32] });
        config
    };
    // SAFETY: this test compiled every frozen current C ABI symbol into the selected DSO.
    drop(unsafe { NativeGroupedRequestRuntime::load(&library, config()) }.unwrap());
    // SAFETY: the same unchanged DSO; the process cache reuses the loaded image.
    drop(unsafe { NativeGroupedRequestRuntime::load(&library, config()) }.unwrap());

    // Replace the file the way an installer or rebuild does (a new inode). The
    // loaded image stays resident and dlopen of the path would return it, so
    // the loader must refuse instead of running the old image.
    let replacement = library.with_file_name("replacement.so");
    std::fs::copy(&library, &replacement).unwrap();
    std::fs::rename(&replacement, &library).unwrap();
    // SAFETY: a byte-identical copy of the same fake current C ABI DSO.
    let error = match unsafe { NativeGroupedRequestRuntime::load(&library, config()) } {
        Ok(_) => panic!("a replaced image at a loaded path was accepted"),
        Err(error) => error,
    };
    assert_eq!(error.operation(), "load libcugeo_geometry_cudf");
    assert!(error.to_string().contains("restart the process"), "{error}");

    std::fs::remove_dir_all(library.parent().unwrap()).unwrap();
}

#[test]
fn loader_checks_spatial_contract_before_record_discovery() {
    for tag in [
        "without-spatial-contract",
        "null-spatial-contract",
        "wrong-spatial-contract",
    ] {
        let library = compile_fake_dso(tag);
        // SAFETY: the test DSO supplies the scalar variants and current records.
        let error = match unsafe {
            NativeGroupedRequestRuntime::load(
                &library,
                NativeGroupedRuntimeConfig::new(NativeGroupedResources::phase4_development()),
            )
        } {
            Ok(_) => panic!("accepted {tag}"),
            Err(error) => error,
        };
        assert_eq!(
            error.operation(),
            "cugeo_geometry_cudf_spatial_contract_digest",
            "{tag}"
        );
        std::fs::remove_dir_all(library.parent().unwrap()).unwrap();
    }
    let library = compile_fake_dso("matching-spatial-contract");
    // SAFETY: the test DSO supplies matching scalar and current records.
    assert!(unsafe {
        NativeGroupedRequestRuntime::load(
            &library,
            NativeGroupedRuntimeConfig::new(NativeGroupedResources::phase4_development()),
        )
    }
    .is_ok());
    std::fs::remove_dir_all(library.parent().unwrap()).unwrap();
}

#[test]
fn loader_rejects_an_image_without_valid_cuda_sdk_records() {
    let library = compile_fake_dso("identity");
    // SAFETY: the fake DSO exports this setter with exactly this signature.
    let image = unsafe { libloading::Library::new(&library) }.unwrap();
    let set_mode =
        unsafe { image.get::<unsafe extern "C" fn(i32)>(b"fake_set_identity_mode\0") }.unwrap();
    let load = || {
        let mut config =
            NativeGroupedRuntimeConfig::new(NativeGroupedResources::phase4_development());
        config.expected_backend_digest = Some(CugeoGeometryCudfDigest256 { bytes: [0x5a; 32] });
        // SAFETY: this test compiled every frozen current C ABI symbol into the selected DSO.
        unsafe { NativeGroupedRequestRuntime::load(&library, config) }
    };
    for (mode, expected) in [
        (1, "build components"),
        (2, "cuda-provider record"),
        (3, "build component version"),
        (4, "build component digest"),
        (5, "build component version"),
        (6, "build component"),
        (7, "build component"),
        (8, "build component version"),
        (9, "build component schema identity"),
        (10, "build component schema identity"),
        (11, "different public contract"),
    ] {
        // SAFETY: plain C setter over static storage in the loaded fake image.
        unsafe { set_mode(mode) };
        let error = match load() {
            Ok(_) => panic!("identity mode {mode} was accepted"),
            Err(error) => error,
        };
        assert_eq!(
            error.operation(),
            "cugeo_geometry_cudf_get_build_identity",
            "mode {mode}"
        );
        assert!(error.to_string().contains(expected), "mode {mode}: {error}");
    }
    // SAFETY: as above.
    unsafe { set_mode(0) };
    assert!(load().is_ok());
    drop(image);
    std::fs::remove_dir_all(library.parent().unwrap()).unwrap();
}

#[test]
fn a_preloaded_image_reports_its_owned_build_identity_and_the_bootstrap_pin_applies() {
    use cugeo_geometry_execution::{
        data::c_abi::{
            CUGEO_GEOMETRY_CUDF_BUILD_CCCL, CUGEO_GEOMETRY_CUDF_BUILD_CUDA_PROFILE,
            CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL,
        },
        native_grouped_request::digest_hex,
        query_cli::{native_build_identity, LocalFileQueryError, NativeQueryBootstrap},
    };
    let library = compile_fake_dso("build-identity");
    // SAFETY: the fake DSO exports this setter with exactly this signature.
    let image = unsafe { libloading::Library::new(&library) }.unwrap();
    let set_mode =
        unsafe { image.get::<unsafe extern "C" fn(i32)>(b"fake_set_identity_mode\0") }.unwrap();
    // SAFETY: this test compiled every frozen current C ABI symbol into the selected DSO.
    let preloaded = unsafe { NativeGroupedRequestRuntime::preload(&library) }.unwrap();
    let identity = preloaded.build_identity().unwrap();

    assert_eq!(
        identity.complete_backend_digest,
        CugeoGeometryCudfDigest256 { bytes: [0x5a; 32] }
    );
    assert_eq!(
        identity
            .components
            .iter()
            .map(|component| (
                component.kind,
                component.name.as_str(),
                component.version.as_str()
            ))
            .collect::<Vec<_>>(),
        [
            (1, "libcudf", "26.12.0"),
            (2, "rmm", "26.12.0"),
            (3, "cccl", "3.6.0.0"),
            (4, "cuda-runtime", "13.1.115"),
            (5, "cuda-toolkit", "13.1.115"),
            (6, "cugeo-geometry-cuda", "0.1.0"),
            (
                7,
                "compiler-abi",
                std::str::from_utf8(BUILD_COMPONENT_SCHEMA_IDENTITIES[0]).unwrap()
            ),
            (
                8,
                "architecture",
                std::str::from_utf8(BUILD_COMPONENT_SCHEMA_IDENTITIES[1]).unwrap()
            ),
            (
                9,
                "patch-manifest",
                std::str::from_utf8(BUILD_COMPONENT_SCHEMA_IDENTITIES[2]).unwrap()
            ),
            (
                10,
                "source-closure",
                std::str::from_utf8(BUILD_COMPONENT_SCHEMA_IDENTITIES[3]).unwrap()
            ),
            (11, "cuda-provider", "fake-provider"),
            (12, "cuda-profile", "fake-profile"),
        ]
    );
    for component in &identity.components {
        assert_eq!(
            component.identity.bytes, [component.kind as u8; 32],
            "{}",
            component.name
        );
    }
    assert_eq!(
        identity
            .component(CUGEO_GEOMETRY_CUDF_BUILD_CCCL)
            .unwrap()
            .name,
        "cccl"
    );
    // The JSON form carries every field, digests as lowercase hexadecimal.
    let json = serde_json::to_value(&identity).unwrap();
    assert_eq!(json["complete_backend_digest"], "5a".repeat(32));
    assert_eq!(
        json["components"][CUGEO_GEOMETRY_CUDF_BUILD_CUDA_PROFILE as usize - 1],
        serde_json::json!({
            "kind": 12, "name": "cuda-profile", "version": "fake-profile",
            "identity": "0c".repeat(32),
        })
    );
    assert_eq!(
        digest_hex(&identity.complete_backend_digest),
        "5a".repeat(32)
    );

    // The process bootstrap reads the same identity and enforces its pin.
    let bootstrap = |pin: Option<u8>| NativeQueryBootstrap {
        library: library.clone(),
        expected_backend_digest: pin.map(|byte| CugeoGeometryCudfDigest256 { bytes: [byte; 32] }),
        #[cfg(feature = "test-device-allocator")]
        device_allocator_library: None,
    };
    assert_eq!(native_build_identity(&bootstrap(None)).unwrap(), identity);
    assert_eq!(
        native_build_identity(&bootstrap(Some(0x5a))).unwrap(),
        identity
    );
    let mismatch = native_build_identity(&bootstrap(Some(0x5b))).unwrap_err();
    let LocalFileQueryError::Native(detail) = &mismatch else {
        panic!("a pin mismatch is a native bootstrap failure: {mismatch:?}");
    };
    assert_eq!(
        (detail.operation(), detail.status()),
        ("backend digest pin", None),
        "a check Rust makes has no status"
    );
    assert_eq!(
        mismatch.to_string(),
        format!(
            "native bootstrap failed: the loaded image's complete backend digest {} does not \
             match CUGEO_GEOMETRY_CUDF_EXPECTED_BACKEND_DIGEST {}",
            "5a".repeat(32),
            "5b".repeat(32)
        )
    );
    let missing = NativeQueryBootstrap {
        library: library.with_file_name("absent.so"),
        ..bootstrap(None)
    };
    let error = native_build_identity(&missing).unwrap_err();
    let LocalFileQueryError::Native(detail) = &error else {
        panic!("an image that does not load is a native bootstrap failure: {error:?}");
    };
    assert!(detail.to_string().contains("absent.so"), "{error}");

    // The image's own failure to report its identity keeps its status.
    // SAFETY: the fake DSO exports this setter with exactly this signature.
    let fail_identity =
        unsafe { image.get::<unsafe extern "C" fn(i32)>(b"fake_set_identity_status\0") }.unwrap();
    // SAFETY: plain C setter over static storage in the loaded fake image.
    unsafe { fail_identity(CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL) };
    let error = native_build_identity(&bootstrap(None)).unwrap_err();
    assert_eq!(
        (error.native_status(), error.refusal_class()),
        (Some(CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL), None),
        "{error:?}"
    );
    assert!(
        matches!(&error, LocalFileQueryError::Native(native)
            if native.operation() == "cugeo_geometry_cudf_get_build_identity"),
        "{error:?}"
    );
    // SAFETY: as above.
    unsafe { fail_identity(0) };

    // Identities that break the ABI contract or lack the SDK records surface
    // as errors; none is reported partially.
    for (mode, expected) in [
        (1, "build components"),
        (2, "cuda-provider record"),
        (3, "build component version"),
        (4, "build component digest"),
        (5, "build component version"),
        (6, "build component"),
        (7, "build component"),
    ] {
        // SAFETY: plain C setter over static storage in the loaded fake image.
        unsafe { set_mode(mode) };
        let error = preloaded.build_identity().unwrap_err();
        assert_eq!(
            error.operation(),
            "cugeo_geometry_cudf_get_build_identity",
            "mode {mode}"
        );
        assert!(error.to_string().contains(expected), "mode {mode}: {error}");
    }
    // SAFETY: as above.
    unsafe { set_mode(0) };
    assert_eq!(preloaded.build_identity().unwrap(), identity);
    drop(image);
    std::fs::remove_dir_all(library.parent().unwrap()).unwrap();
}

#[test]
fn each_image_checks_the_public_contract_before_discovery_records() {
    use cugeo_geometry_execution::data::c_abi::{
        CugeoGeometryCudfGetBuildIdentity, CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST,
        CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
    };
    let matching = compile_fake_dso("matching-cugeo_geometry_cudf-contract");
    let first = unsafe { NativeGroupedRequestRuntime::preload(&matching) }.unwrap();
    first.build_identity().unwrap();
    let divergent = compile_fake_dso("wrong-cugeo_geometry_cudf-contract");
    let image = unsafe { libloading::Library::new(&divergent) }.unwrap();
    let get = unsafe {
        image.get::<CugeoGeometryCudfGetBuildIdentity>(b"cugeo_geometry_cudf_get_build_identity\0")
    }
    .unwrap();
    let status = unsafe {
        get(
            CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST.as_ptr(),
            64,
            1usize as *mut _,
            1usize as *mut _,
        )
    };
    assert_eq!(status, CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
    let error = match unsafe { NativeGroupedRequestRuntime::preload(&divergent) } {
        Ok(_) => panic!("divergent contract accepted"),
        Err(error) => error,
    };
    assert_eq!(error.status(), Some(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH));
    first.build_identity().unwrap();
}

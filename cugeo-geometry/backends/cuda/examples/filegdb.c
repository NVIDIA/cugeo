// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/* Independent raw-format models: Point unsigned4,8 on origin0/scale10,
 * NULL with ignored spans, and typed EMPTY. The measured MultiPoint uses
 * signed first-byte delta0x42=-2. Format and arithmetic authority:
 * https://github.com/rouault/dump_gdbtable/wiki/FGDB-Spec#geometry-field-type--7
 * https://github.com/OSGeo/gdal/blob/v3.12.4/ogr/ogrsf_frmts/openfilegdb/filegdbtable.cpp */
#include "cugeo/geometry/cuda/api.h"
#include "cugeo/geometry/cuda/cuda_interop.h"
#ifdef __cplusplus
#include "cugeo/geometry/cuda/filegdb.hpp"
#endif
#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void expect(int condition,const char* message) {
    if (!condition) { fprintf(stderr,"FAIL %s\n",message); exit(1); }
}
static void driver(CUresult status) { expect(status==CUDA_SUCCESS,"CUDA driver call"); }
static void sdk(cugeo_geometry_cuda_status status,cugeo_geometry_cuda_diagnostic* d) {
    if (status) { fprintf(stderr,"FAIL SDK %d: %s\n",(int)status,d->message); exit(1); }
}
static CUdeviceptr upload(const void* host,size_t bytes) {
    CUdeviceptr device=0; driver(cuMemAlloc(&device,bytes)); driver(cuMemcpyHtoD(device,host,bytes)); return device;
}
static cugeo_geometry_cuda_memory_info memory(cugeo_geometry_cuda_context* context,cugeo_geometry_cuda_diagnostic* d) {
    cugeo_geometry_cuda_memory_info result=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_memory_info);
    sdk(cugeo_geometry_cuda_context_get_memory_info(context,&result,d),d); return result;
}
static cugeo_geometry_cuda_geometry* decode(cugeo_geometry_cuda_context* c,const cugeo_geometry_cuda_cuda_filegdb_desc* in,cugeo_geometry_cuda_diagnostic* d) {
#ifdef __cplusplus
    cugeo::geometry::cuda::context borrowed(c);
    auto geometry=cugeo::geometry::cuda::decode_filegdb(borrowed,*in);
    borrowed.release();
    return geometry.release();
#else
    cugeo_geometry_cuda_geometry* geometry=NULL;
    sdk(cugeo_geometry_cuda_geometry_decode_filegdb_device(c,in,&geometry,NULL,d),d); return geometry;
#endif
}
#include "filegdb_admission.h"
int main(void) {
    cugeo_geometry_cuda_diagnostic diagnostic=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    cugeo_geometry_cuda_context_options options=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_context_options);
    options.provider=CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP; options.profile=CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
    options.owned_device_bytes=512ull<<20; options.host_output_bytes=1ull<<20;
    options.output_rows=1024; options.point_tile=3; options.work_per_launch=7;
    cugeo_geometry_cuda_context* context=NULL;
    sdk(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options,&context,&diagnostic),&diagnostic);
    cugeo_geometry_cuda_cuda_filegdb_desc input=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_filegdb_desc);
    sdk(cugeo_geometry_cuda_context_cuda_identity(context,&input.cuda_context,&input.device_ordinal,&diagnostic),&diagnostic);
    driver(cuCtxPushCurrent(input.cuda_context));
    CUstream stream=NULL; driver(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING));
    input.producer_stream=stream; input.kind=CUGEO_GEOMETRY_CUDA_ANY; input.geometry_type=1; input.allowed_axes=CUGEO_GEOMETRY_CUDA_XYZM;
    input.identity.hi=1; input.identity.lo=2; input.identity.srid=4326;
    input.source_srid=4326;
    for (unsigned i=0;i<4;++i) input.scale[i]=10;
    admission(context,input,&diagnostic);
    const unsigned char points[]={1,4,8,1,0,0};
    const uint64_t offsets[]={0,UINT64_MAX,3},lengths[]={3,UINT64_MAX,3};
    const unsigned char validity=0xa2;
    CUdeviceptr data=upload(points,sizeof(points)),off=upload(offsets,sizeof(offsets)),len=upload(lengths,sizeof(lengths));
    CUdeviceptr bits=upload(&validity,1),statuses=0; driver(cuMemAlloc(&statuses,3)); driver(cuMemsetD8Async(statuses,255,3,stream));
    input.rows=3; input.data=(const uint8_t*)data; input.data_bytes=sizeof(points);
    input.offsets=(const uint64_t*)off; input.lengths=(const uint64_t*)len; input.span_bytes=sizeof(offsets);
    input.validity_encoding=CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ARROW_BITMAP; input.validity=(const uint8_t*)bits; input.validity_bytes=1; input.validity_bit_offset=5;
    input.row_status=(cugeo_geometry_cuda_filegdb_row_status*)statuses; input.row_status_bytes=3;
    cugeo_geometry_cuda_memory_info before=memory(context,&diagnostic);
    /* Pageable uploads can return before the default stream DMA completes. */
    driver(cuStreamSynchronize(NULL));
    cugeo_geometry_cuda_geometry* geometry=decode(context,&input,&diagnostic);
    cugeo_geometry_cuda_geometry_info info=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
    sdk(cugeo_geometry_cuda_geometry_get_info(context,geometry,&info,&diagnostic),&diagnostic);
    expect(info.kind==CUGEO_GEOMETRY_CUDA_POINT && info.rows==3 && info.identity.srid==4326 &&
           info.family_mask==CUGEO_GEOMETRY_CUDA_FAMILY_POINT && info.axes_mask==CUGEO_GEOMETRY_CUDA_AXES_MASK_XY,"Point metadata/CRS");
    cugeo_geometry_cuda_cuda_geometry_desc storage=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_desc);
    cugeo_geometry_cuda_device_lease* lease=NULL;
    sdk(cugeo_geometry_cuda_geometry_borrow_storage_device(geometry,stream,&storage,&lease,&diagnostic),&diagnostic);
    cugeo_geometry_cuda_geometry_release(geometry); geometry=NULL;
    driver(cuStreamSynchronize(stream));
    unsigned char states[3]={0},dimensions[3]={0},row_status[3]={255,255,255}; double xy[12]={0};
    driver(cuMemcpyDtoH(states,(CUdeviceptr)storage.geometry.states,3));
    driver(cuMemcpyDtoH(dimensions,(CUdeviceptr)storage.geometry.dimensions,3));
    driver(cuMemcpyDtoH(xy,(CUdeviceptr)storage.geometry.coordinates,sizeof(xy)));
    driver(cuMemcpyDtoH(row_status,statuses,3));
    expect(states[0]==CUGEO_GEOMETRY_CUDA_NONEMPTY && states[1]==CUGEO_GEOMETRY_CUDA_NULL && states[2]==CUGEO_GEOMETRY_CUDA_EMPTY,"row association/NULL/EMPTY");
    expect(dimensions[0]==CUGEO_GEOMETRY_CUDA_XY && dimensions[1]==CUGEO_GEOMETRY_CUDA_XY && dimensions[2]==CUGEO_GEOMETRY_CUDA_XY &&
           storage.family_mask==CUGEO_GEOMETRY_CUDA_FAMILY_POINT && storage.axes_mask==CUGEO_GEOMETRY_CUDA_AXES_MASK_XY,"offset bitmap dimensions/masks");
    const double expected[]={0x1.3333333333333p-2,0x1.6666666666666p-1};
    expect(!memcmp(xy,expected,sizeof(expected)),"Point exact division");
    expect(!row_status[0] && !row_status[1] && !row_status[2],"row status codes");
    sdk(cugeo_geometry_cuda_device_lease_release(lease,&diagnostic),&diagnostic);
    expect(memory(context,&diagnostic).owned_device_bytes==before.owned_device_bytes,"released decode ownership");
    struct { cugeo_geometry_cuda_cuda_filegdb_desc descriptor; uint64_t extension; } sized={input,0};
    const uint32_t unequal_sizes[]={0,sizeof(input)-1,sizeof(sized)};
    for (unsigned i=0;i<sizeof(unequal_sizes)/sizeof(unequal_sizes[0]);++i) {
        sized.descriptor.struct_size=unequal_sizes[i];
        cugeo_geometry_cuda_geometry* rejected=(cugeo_geometry_cuda_geometry*)(uintptr_t)1;
        const cugeo_geometry_cuda_status status=cugeo_geometry_cuda_geometry_decode_filegdb_device(context,&sized.descriptor,&rejected,NULL,&diagnostic);
        const int output_clear=rejected==NULL;
        if (status==CUGEO_GEOMETRY_CUDA_SUCCESS) cugeo_geometry_cuda_geometry_release(rejected);
        expect(status==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && output_clear,"unequal FileGDB descriptor size clears output");
    }
    cugeo_geometry_cuda_geometry* failed=(cugeo_geometry_cuda_geometry*)(uintptr_t)1;
    input.reserved[0]=1;
    expect(cugeo_geometry_cuda_geometry_decode_filegdb_device(context,&input,&failed,NULL,&diagnostic)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !failed,
           "descriptor refusal clears output"); input.reserved[0]=0;
    input.source_srid=3857;
    expect(cugeo_geometry_cuda_geometry_decode_filegdb_device(context,&input,&failed,NULL,&diagnostic)==CUGEO_GEOMETRY_CUDA_CRS_MISMATCH && !failed,
           "source CRS disagreement"); input.source_srid=4326;
    const unsigned char failure_bytes[][2]={{0x1f,0x01},{0x01,0x1f}};
    const cugeo_geometry_cuda_status failure_classes[]={CUGEO_GEOMETRY_CUDA_UNSUPPORTED,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR};
    const cugeo_geometry_cuda_filegdb_row_status failure_codes[][2]={
        {CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_UNSUPPORTED_TYPE,CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_TRUNCATED},
        {CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_TRUNCATED,CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_UNSUPPORTED_TYPE}};
    const uint64_t failure_offsets[]={0,1},failure_lengths[]={1,1};
    driver(cuMemcpyHtoD(off,failure_offsets,sizeof(failure_offsets)));
    driver(cuMemcpyHtoD(len,failure_lengths,sizeof(failure_lengths)));
    cugeo_geometry_cuda_cuda_filegdb_desc invalid=input;
    invalid.rows=2; invalid.data_bytes=2; invalid.span_bytes=16; invalid.row_status_bytes=2;
    invalid.validity_encoding=CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID;
    invalid.validity=NULL; invalid.validity_bytes=0; invalid.validity_bit_offset=0;
    for (unsigned mode=0;mode<2;++mode) {
      invalid.flags=mode ? CUGEO_GEOMETRY_CUDA_FILEGDB_ADMIT_REJECTED : 0;
      for (unsigned i=0;i<sizeof(failure_bytes)/sizeof(failure_bytes[0]);++i) {
        driver(cuMemcpyHtoD(data,failure_bytes[i],sizeof(failure_bytes[i])));
        driver(cuStreamSynchronize(NULL));
        driver(cuMemsetD8Async(statuses,255,2,stream));
        failed=(cugeo_geometry_cuda_geometry*)(uintptr_t)1;
        const cugeo_geometry_cuda_status status=cugeo_geometry_cuda_geometry_decode_filegdb_device(context,&invalid,&failed,NULL,&diagnostic);
        const int output_clear=failed==NULL;
        if (status==CUGEO_GEOMETRY_CUDA_SUCCESS) cugeo_geometry_cuda_geometry_release(failed);
        driver(cuMemcpyDtoH(row_status,statuses,2));
        expect(row_status[0]==failure_codes[i][0] && row_status[1]==failure_codes[i][1],"both failing row codes published");
        const unsigned failed_row=mode && i==1 ? 1 : 0;
        expect(strstr(diagnostic.message,failed_row ? "row 1:" : "row 0:")!=NULL,"lowest fatal row diagnostic");
        expect(status==(mode ? CUGEO_GEOMETRY_CUDA_UNSUPPORTED : failure_classes[i]) && output_clear,"fatal row coded refusal in either order");
        expect(memory(context,&diagnostic).owned_device_bytes==before.owned_device_bytes,"failing rows release ownership");
      }
    }
    invalid.flags=0;
    const unsigned char point_zm[]={0x0b,4,8,2,3};
    const uint64_t zero_offset=0,point_zm_length=sizeof(point_zm);
    driver(cuMemcpyHtoD(data,point_zm,sizeof(point_zm)));
    driver(cuMemcpyHtoD(off,&zero_offset,8)); driver(cuMemcpyHtoD(len,&point_zm_length,8));
    driver(cuStreamSynchronize(NULL)); driver(cuMemsetD8Async(statuses,255,1,stream));
    invalid.rows=1; invalid.data_bytes=sizeof(point_zm); invalid.span_bytes=8; invalid.row_status_bytes=1;
    invalid.allowed_axes=CUGEO_GEOMETRY_CUDA_XYZ; failed=(cugeo_geometry_cuda_geometry*)(uintptr_t)1;
    const cugeo_geometry_cuda_status axes_status=cugeo_geometry_cuda_geometry_decode_filegdb_device(context,&invalid,&failed,NULL,&diagnostic);
    const int axes_output_clear=failed==NULL;
    if (axes_status==CUGEO_GEOMETRY_CUDA_SUCCESS) cugeo_geometry_cuda_geometry_release(failed);
    driver(cuMemcpyDtoH(row_status,statuses,1));
    expect(axes_status==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && axes_output_clear && row_status[0]==CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_AXES,
           "XYZ admission refuses encoded ZM");
    expect(memory(context,&diagnostic).owned_device_bytes==before.owned_device_bytes,"axes refusal releases ownership");
    const unsigned char measured[]={28,1,1,2,0,0,1,2,66};
    driver(cuMemFree(data)); data=upload(measured,sizeof(measured));
    const uint64_t zero=0,nine=sizeof(measured);
    driver(cuMemcpyHtoD(off,&zero,8)); driver(cuMemcpyHtoD(len,&nine,8));
    driver(cuStreamSynchronize(NULL));
    input.data=(const uint8_t*)data; input.data_bytes=sizeof(measured); input.rows=1; input.span_bytes=8;
    input.validity_encoding=CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID; input.validity=NULL; input.validity_bytes=0; input.validity_bit_offset=0;
    input.row_status_bytes=1; input.geometry_type=4;
    for (unsigned i=0;i<4;++i) input.scale[i]=1;
    input.origin[3]=-256; input.scale[3]=8;
    geometry=decode(context,&input,&diagnostic);
    memset(&storage,0,sizeof(storage)); storage.struct_size=sizeof(storage); lease=NULL;
    sdk(cugeo_geometry_cuda_geometry_borrow_storage_device(geometry,stream,&storage,&lease,&diagnostic),&diagnostic);
    driver(cuStreamSynchronize(stream));
    driver(cuMemcpyDtoH(xy,(CUdeviceptr)storage.geometry.coordinates,32));
    expect(storage.geometry.kind==CUGEO_GEOMETRY_CUDA_REGION && storage.geometry.parts==1 && storage.geometry.rings==1 &&
           xy[0]==1 && xy[1]==2 && xy[3]==-256.25 && storage.axes_mask==CUGEO_GEOMETRY_CUDA_AXES_MASK_XYM,"single-point measured delta0x42");
    sdk(cugeo_geometry_cuda_device_lease_release(lease,&diagnostic),&diagnostic); cugeo_geometry_cuda_geometry_release(geometry);
    expect(memory(context,&diagnostic).owned_device_bytes==before.owned_device_bytes,"measured decode ownership");
    cugeo_geometry_cuda_context* limited=NULL;
    options.owned_device_bytes=65536;
    sdk(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options,&limited,&diagnostic),&diagnostic);
    failed=(cugeo_geometry_cuda_geometry*)(uintptr_t)1;
    input.flags=CUGEO_GEOMETRY_CUDA_FILEGDB_ADMIT_REJECTED;
    expect(cugeo_geometry_cuda_geometry_decode_filegdb_device(limited,&input,&failed,NULL,&diagnostic)==CUGEO_GEOMETRY_CUDA_CAPACITY && !failed,
           "resource refusal clears output");
    expect(memory(limited,&diagnostic).owned_device_bytes==0,"resource refusal rollback");
    cugeo_geometry_cuda_context_release(limited);
    input.row_status=(cugeo_geometry_cuda_filegdb_row_status*)data;
    expect(cugeo_geometry_cuda_geometry_decode_filegdb_device(context,&input,&failed,NULL,&diagnostic)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !failed,
           "row status cannot overwrite input bytes");
    input.row_status=(cugeo_geometry_cuda_filegdb_row_status*)statuses;
    const uint64_t outside_length=sizeof(measured)+1;
    driver(cuMemcpyHtoD(len,&outside_length,8));
    driver(cuStreamSynchronize(NULL));
    expect(cugeo_geometry_cuda_geometry_decode_filegdb_device(context,&input,&failed,NULL,&diagnostic)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !failed,
           "present row stays within its declared field bytes");
    driver(cuMemcpyDtoH(row_status,statuses,1));
    expect(row_status[0]==CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_BOUNDS,"typed row bounds status");
    input.flags=0;
    const uint64_t short_length=1;
    driver(cuMemcpyHtoD(len,&short_length,8));
    driver(cuStreamSynchronize(NULL));
    expect(cugeo_geometry_cuda_geometry_decode_filegdb_device(context,&input,&failed,NULL,&diagnostic)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !failed,
           "truncated geometry fails the whole call");
    driver(cuMemcpyDtoH(row_status,statuses,1));
    expect(row_status[0]==CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_TRUNCATED,"typed malformed row status");
    input.rows=0; input.span_bytes=0; input.offsets=NULL; input.lengths=NULL;
    input.data=NULL; input.data_bytes=0; input.row_status=NULL; input.row_status_bytes=0;
    for (unsigned mode=0;mode<2;++mode) {
        input.flags=mode ? CUGEO_GEOMETRY_CUDA_FILEGDB_ADMIT_REJECTED : 0;
        geometry=decode(context,&input,&diagnostic);
        memset(&info,0,sizeof(info)); info.struct_size=sizeof(info);
        sdk(cugeo_geometry_cuda_geometry_get_info(context,geometry,&info,&diagnostic),&diagnostic);
        expect(!info.rows && !info.parts && !info.rings && !info.vertices &&
               info.family_mask==CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT && info.axes_mask==CUGEO_GEOMETRY_CUDA_AXES_MASK_XY,"zero-row declared family");
        cugeo_geometry_cuda_geometry_release(geometry);
        expect(memory(context,&diagnostic).owned_device_bytes==before.owned_device_bytes,"zero-row ownership");
    }
    driver(cuMemFree(data)); driver(cuMemFree(off)); driver(cuMemFree(len)); driver(cuMemFree(bits)); driver(cuMemFree(statuses));
    driver(cuStreamDestroy(stream)); CUcontext prior=NULL; driver(cuCtxPopCurrent(&prior));
    cugeo_geometry_cuda_context_release(context); puts("PASS FileGDB public models, states, status, CRS and leases"); return 0;
}

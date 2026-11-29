// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/* Tier: every merge. Installed C11/C++17 consumers of both completion modes;
 * expected Point bytes and effective labels are retained PostGIS captures. */
#include <cugeo/geometry/cuda/api.h>
#include <cugeo/geometry/cuda/cuda_interop.h>
#ifdef __cplusplus
#include <cugeo/geometry/cuda/api.hpp>
#endif
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
typedef struct { const char *name, *input, *expected; int32_t srid; } SridRecord;
#include "../../io/wkb_srid_records.hpp"
#define REQUIRE(x) do { if (!(x)) { fprintf(stderr,"failed: %s\n",#x); return 1; } } while (0)

int main(void) {
    const size_t rows = sizeof(srid_records)/sizeof(srid_records[0]);
    double coordinates[4 * sizeof(srid_records)/sizeof(srid_records[0])];
    uint8_t states[sizeof(srid_records)/sizeof(srid_records[0])];
    uint8_t dimensions[sizeof(srid_records)/sizeof(srid_records[0])];
    int32_t* labels=NULL;
    const size_t label_bytes=rows*sizeof(int32_t);
    cugeo_geometry_cuda_diagnostic diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    cugeo_geometry_cuda_context_options options = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_context_options);
    cugeo_geometry_cuda_context* context = NULL;
    cugeo_geometry_cuda_geometry* geometry = NULL;
    options.profile=CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS; options.owned_device_bytes=64ull<<20;
    options.host_output_bytes=8ull<<20; options.output_rows=4096;
    options.point_tile=128; options.work_per_launch=1024;
    REQUIRE(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options,&context,&diagnostic)==CUGEO_GEOMETRY_CUDA_SUCCESS);
    CUcontext cuda_context=NULL; int32_t ordinal=-1;
    REQUIRE(cugeo_geometry_cuda_context_cuda_identity(context,&cuda_context,&ordinal,&diagnostic)==CUGEO_GEOMETRY_CUDA_SUCCESS);
    REQUIRE(cuCtxPushCurrent(cuda_context)==CUDA_SUCCESS);
    CUstream stream=NULL; CUdeviceptr device_labels=0, outcome=0;
    REQUIRE(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING)==CUDA_SUCCESS);
    REQUIRE(cuMemAlloc(&device_labels,label_bytes)==CUDA_SUCCESS);
    REQUIRE(cuMemAlloc(&outcome,8*CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_WORDS)==CUDA_SUCCESS);
    REQUIRE(cuMemAllocHost((void**)&labels,label_bytes)==CUDA_SUCCESS);
    for (size_t i=0;i<rows;++i) {
        coordinates[4*i]=1; coordinates[4*i+1]=2; coordinates[4*i+2]=coordinates[4*i+3]=0;
        states[i]=CUGEO_GEOMETRY_CUDA_NONEMPTY; dimensions[i]=CUGEO_GEOMETRY_CUDA_XY; labels[i]=srid_records[i].srid;
    }
    cugeo_geometry_cuda_geometry_desc input=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_desc);
    input.kind=CUGEO_GEOMETRY_CUDA_POINT; input.rows=rows; input.vertices=rows; input.coordinate_stride_bytes=32;
    input.coordinates=coordinates; input.coordinates_bytes=sizeof(coordinates);
    input.states=states; input.states_bytes=sizeof(states); input.dimensions=dimensions; input.dimensions_bytes=sizeof(dimensions);
    input.identity.hi=1; input.identity.lo=2; input.identity.srid=0;
    REQUIRE(cugeo_geometry_cuda_geometry_upload(context,&input,&geometry,&diagnostic)==CUGEO_GEOMETRY_CUDA_SUCCESS);
    for (unsigned ordered=0;ordered<2;++ordered) {
#ifdef __cplusplus
        auto request=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_export_desc>();
#else
        cugeo_geometry_cuda_cuda_geometry_export_desc request=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_export_desc);
#endif
        struct ArrowSchema schema={0}; struct ArrowDeviceArray array={0};
        cugeo_geometry_cuda_geometry_export_info info=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_export_info);
        request.encoding=CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB; request.flags=CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB;
        request.row_count=rows; request.effective_srids=(const int32_t*)(uintptr_t)device_labels;
        request.effective_srids_bytes=label_bytes;
        REQUIRE(cuMemcpyHtoDAsync(device_labels,labels,label_bytes,stream)==CUDA_SUCCESS);
        if (ordered) { request.stream=stream; request.outcome=(uint64_t*)(uintptr_t)outcome; }
        else REQUIRE(cuStreamSynchronize(stream)==CUDA_SUCCESS);
        REQUIRE(cugeo_geometry_cuda_geometry_export_arrow_device(context,geometry,&request,&schema,&array,&info,NULL,&diagnostic)==CUGEO_GEOMETRY_CUDA_SUCCESS);
        REQUIRE(schema.metadata==NULL && strcmp(schema.format,"Z")==0);
        REQUIRE(cuStreamSynchronize(stream)==CUDA_SUCCESS);
        uint64_t words[CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_WORDS]={0};
        if (ordered) {
            REQUIRE(cuMemcpyDtoH(words,outcome,sizeof(words))==CUDA_SUCCESS);
            REQUIRE(words[CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_FAILURE]==0);
        }
        int64_t offsets[1+sizeof(srid_records)/sizeof(srid_records[0])];
        unsigned char payload[32*sizeof(srid_records)/sizeof(srid_records[0])];
        REQUIRE(cuMemcpyDtoH(offsets,(CUdeviceptr)(uintptr_t)array.array.buffers[1],sizeof(offsets))==CUDA_SUCCESS);
        REQUIRE(offsets[0]==0 && offsets[rows]>0 && (size_t)offsets[rows]<=sizeof(payload));
        REQUIRE(cuMemcpyDtoH(payload,(CUdeviceptr)(uintptr_t)array.array.buffers[2],(size_t)offsets[rows])==CUDA_SUCCESS);
        for (size_t i=0;i<rows;++i) {
            const char* expected=srid_records[i].expected;
            REQUIRE(offsets[i+1]-offsets[i]==(int64_t)(strlen(expected)/2));
            for (size_t j=0;j<strlen(expected)/2;++j) {
                char pair[3]={expected[2*j],expected[2*j+1],0};
                REQUIRE(payload[(size_t)offsets[i]+j]==(unsigned char)strtoul(pair,NULL,16));
            }
        }
        REQUIRE((uint64_t)offsets[rows]==(ordered ? words[CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_PAYLOAD_BYTES] : info.payload_bytes));
        schema.release(&schema); array.array.release(&array.array);
    }
    cugeo_geometry_cuda_geometry_release(geometry);
    REQUIRE(cuMemFree(device_labels)==CUDA_SUCCESS && cuMemFree(outcome)==CUDA_SUCCESS);
    REQUIRE(cuMemFreeHost(labels)==CUDA_SUCCESS);
    REQUIRE(cuStreamDestroy(stream)==CUDA_SUCCESS);
    CUcontext prior=NULL; REQUIRE(cuCtxPopCurrent(&prior)==CUDA_SUCCESS);
    cugeo_geometry_cuda_context_release(context);
    puts("PASS installed mixed effective SRIDs, both modes");
    return 0;
}

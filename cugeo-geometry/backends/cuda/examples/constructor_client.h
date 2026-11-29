// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_GEOMETRY_CUDA_CONSTRUCTOR_CLIENT_H
#define CUGEO_GEOMETRY_CUDA_CONSTRUCTOR_CLIENT_H
#include "cugeo/geometry/cuda/cuda_interop.h"
static int constructor_client(cugeo_geometry_cuda_context* context) {
    cugeo_geometry_cuda_diagnostic d=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    cugeo_geometry_cuda_cuda_geometry_construct_desc request=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_construct_desc);
    request.identity.lo=1;request.rows=1;
    request.operation=CUGEO_GEOMETRY_CUDA_GEOMETRY_CONSTRUCT_POINT;
    CUcontext previous=NULL;CUstream stream=NULL;
    if (cugeo_geometry_cuda_context_cuda_identity(context,&request.cuda_context,&request.device_ordinal,&d)) return 1;
    if (cuCtxPushCurrent(request.cuda_context)) return 1;
    if (cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING)) {
        cuCtxPopCurrent(&previous);
        return 1;
    }
    request.producer_stream=stream;
    CUdeviceptr coordinates=0,maps=0;
    const double xy[2]={1,2};
    const uint64_t rows[2]={0,0};const uint32_t sources[2]={0,1};
    int failed=cuMemAlloc(&coordinates,sizeof(xy)) || cuMemAlloc(&maps,sizeof(rows)+sizeof(sources));
    if (!failed) failed=cuMemcpyHtoDAsync(coordinates,xy,sizeof(xy),stream) ||
        cuMemcpyHtoDAsync(maps,rows,sizeof(rows),stream) ||
        cuMemcpyHtoDAsync(maps+sizeof(rows),sources,sizeof(sources),stream);
    for (int i=0;i<2;++i) {
        cugeo_geometry_cuda_cuda_float64_column_desc column=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_float64_column_desc);
        column.length=1;column.values_bytes=8;column.values=(const double*)(uintptr_t)(coordinates+8*i);
        request.ordinates[i]=column;
    }
    cugeo_geometry_cuda_geometry* geometry=NULL;cugeo_geometry_cuda_geometry* decoded=NULL;cugeo_geometry_cuda_geometry* gathered=NULL;
    if (!failed) failed=cugeo_geometry_cuda_geometry_construct_device(context,&request,&geometry,NULL,&d);
    const double point[4]={1,2,0,0};const uint8_t state=CUGEO_GEOMETRY_CUDA_NONEMPTY,dimension=CUGEO_GEOMETRY_CUDA_XY;
    cugeo_geometry_cuda_geometry_desc input=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_desc);
    input.kind=CUGEO_GEOMETRY_CUDA_POINT;input.rows=input.vertices=1;input.coordinate_stride_bytes=32;
    input.coordinates=point;input.coordinates_bytes=sizeof(point);input.states=&state;input.states_bytes=1;
    input.dimensions=&dimension;input.dimensions_bytes=1;input.identity.lo=2;
    if (!failed) failed=cugeo_geometry_cuda_geometry_upload(context,&input,&decoded,&d);
    cugeo_geometry_cuda_geometry* handles[2]={geometry,decoded};
    cugeo_geometry_cuda_cuda_geometry_gather_desc gather=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_gather_desc);
    gather.count=2;gather.rows=(const uint64_t*)(uintptr_t)maps;gather.rows_bytes=sizeof(rows);
    gather.source_of=(const uint32_t*)(uintptr_t)(maps+sizeof(rows));gather.source_of_bytes=sizeof(sources);
    gather.identity.lo=3;gather.cuda_context=request.cuda_context;gather.device_ordinal=request.device_ordinal;
    gather.producer_stream=stream;
    if (!failed) failed=cugeo_geometry_cuda_geometry_gather_device(context,handles,2,&gather,&gathered,NULL,&d);
    cugeo_geometry_cuda_geometry_release(geometry);cugeo_geometry_cuda_geometry_release(decoded);
    cugeo_geometry_cuda_geometry_info info=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
    if (!failed) failed=cugeo_geometry_cuda_geometry_get_info(context,gathered,&info,&d) || info.kind!=CUGEO_GEOMETRY_CUDA_WKB || info.rows!=2;
    input.identity.lo=4;input.identity.srid=4326;
    cugeo_geometry_cuda_geometry* geography=NULL;
    if (!failed) failed=cugeo_geometry_cuda_geometry_upload(context,&input,&geography,&d);
    cugeo_geometry_cuda_cuda_distance_pairs_desc distance=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_distance_pairs_desc);
    distance.operation=CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DISTANCE;distance.count=1;
    distance.values=(void*)(uintptr_t)coordinates;distance.values_bytes=8;
    distance.valid=(uint8_t*)(uintptr_t)(coordinates+8);distance.valid_bytes=1;
    distance.cuda_context=request.cuda_context;distance.device_ordinal=request.device_ordinal;
    distance.producer_stream=stream;
    for (uint32_t mode=CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHERE;mode<=CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHEROID;++mode) {
        distance.distance_mode=mode;
        if (!failed) failed=cugeo_geometry_cuda_measure_distance_pairs_device(context,geography,geography,&distance,NULL,&d);
        double meters=1;uint8_t present=0;
        if (!failed) failed=cuMemcpyDtoHAsync(&meters,coordinates,8,stream) ||
            cuMemcpyDtoHAsync(&present,coordinates+8,1,stream) || cuStreamSynchronize(stream);
        if (!failed) failed=!present || meters!=0;
    }
    cugeo_geometry_cuda_geometry_release(geography);
    cugeo_geometry_cuda_geometry_release(gathered);
    if (coordinates) failed=cuMemFree(coordinates) || failed;
    if (maps) failed=cuMemFree(maps) || failed;
    const CUresult destroyed=cuStreamDestroy(stream),popped=cuCtxPopCurrent(&previous);
    return failed || destroyed || popped;
}
#endif

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "constructor_client.h"
#include "sample_data.h"
#include <stdio.h>
#include <stdlib.h>
static void checked(cugeo_geometry_cuda_status s,const cugeo_geometry_cuda_diagnostic* d) {
    if (s) { fprintf(stderr,"cugeo-geometry-cuda error %d: %s\n",s,d->message); exit(1); }
}
int main(void) {
    sample_data data; cugeo_geometry_cuda_context* context=NULL; cugeo_geometry_cuda_geometry *points=NULL,*regions=NULL; cugeo_geometry_cuda_result* result=NULL;
    cugeo_geometry_cuda_diagnostic d=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic); cugeo_geometry_cuda_context_options options=sample_options();
    cugeo_geometry_cuda_pairs_request request=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_pairs_request);
    uint8_t values[7],valid[7]; const uint8_t expected_values[7]={1,1,0,0,0,1,0},expected_valid[7]={1,1,1,0,1,1,0};
    sample_initialize(&data); checked(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options,&context,&d),&d);
    if (constructor_client(context)) return 3;
    checked(cugeo_geometry_cuda_geometry_upload(context,&data.point_desc,&points,&d),&d);
    checked(cugeo_geometry_cuda_geometry_upload(context,&data.region_desc,&regions,&d),&d);
    request.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS; request.targets=data.targets; request.target_count=7;
    checked(cugeo_geometry_cuda_evaluate_pairs(context,points,regions,&request,&result,NULL,&d),&d);
    cugeo_geometry_cuda_geometry_release(points); cugeo_geometry_cuda_geometry_release(regions); cugeo_geometry_cuda_context_release(context);
    checked(cugeo_geometry_cuda_result_copy_booleans_host(result,values,valid,7,&d),&d);
    if (memcmp(valid,expected_valid,7)) return 2;
    for (int i=0;i<7;++i) if (valid[i] && values[i]!=expected_values[i]) return 2;
    cugeo_geometry_cuda_result_release(result); puts("direct C11 Intersects: seven expected nullable results"); return 0;
}

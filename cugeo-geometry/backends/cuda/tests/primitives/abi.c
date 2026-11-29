// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "bridge.h"
#include <stddef.h>
#include <limits.h>
_Static_assert(sizeof(cugeo_geometry_cuda_primitive_context)==40,"C11 context layout");
_Static_assert(sizeof(cugeo_geometry_cuda_primitive_request)==96,"C11 request layout");
_Static_assert(offsetof(cugeo_geometry_cuda_primitive_request,first)==88,"C11 sequence first offset");
_Static_assert(sizeof(cugeo_geometry_cuda_checked_sum)==16,"C11 checked scalar layout");
_Static_assert(offsetof(cugeo_geometry_cuda_primitive_context,stream)==32,"C11 stream offset");
int primitive_c_abi_host_test(void) {
    cugeo_geometry_cuda_primitive_context context={sizeof(context),CUGEO_GEOMETRY_CUDA_PRIMITIVE_ABI,0,0,0,(void*)(uintptr_t)1,0};
    cugeo_geometry_cuda_primitive_request request={0};
    cugeo_geometry_cuda_primitive_requirements required={0};
    request.struct_size=sizeof(request); request.operation=CUGEO_GEOMETRY_CUDA_PRIMITIVE_SCAN_U64;
    if(cugeo_geometry_cuda_primitive_query(&context,&request,&required)!=CUGEO_GEOMETRY_CUDA_PRIMITIVE_PROVIDER) return 1;
    context.provider=CUGEO_GEOMETRY_CUDA_PRIMITIVE_CPP_PROVIDER;
    request.count=UINT64_MAX;
    if(cugeo_geometry_cuda_primitive_query(&context,&request,&required)!=CUGEO_GEOMETRY_CUDA_PRIMITIVE_CAPACITY) return 2;
    request.struct_size=0;
    if(cugeo_geometry_cuda_primitive_query(&context,&request,&required)!=CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID) return 3;
    return 0;
}

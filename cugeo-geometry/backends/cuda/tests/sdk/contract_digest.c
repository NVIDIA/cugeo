// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cuda/api.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define EXPECT(value) do { if (!(value)) { fprintf(stderr, "line %d: %s\n", __LINE__, #value); return 1; } } while (0)

int main(void) {
    const char* contract=cugeo_geometry_cuda_contract_digest();
    EXPECT(contract && strcmp(contract,CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST)==0);
    char wrong[sizeof(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST)];
    memcpy(wrong,CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,sizeof(wrong));
    wrong[0]=wrong[0]=='0' ? '1' : '0';
    cugeo_geometry_cuda_context* context=(cugeo_geometry_cuda_context*)(uintptr_t)1;
    EXPECT(cugeo_geometry_cuda_context_create(wrong,NULL,&context,NULL)==CUGEO_GEOMETRY_CUDA_UNSUPPORTED && !context);
    const long page=sysconf(_SC_PAGESIZE);
    EXPECT(page>0);
    void* inaccessible=mmap(NULL,(size_t)page,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    EXPECT(inaccessible!=MAP_FAILED);
    context=(cugeo_geometry_cuda_context*)(uintptr_t)1;
    EXPECT(cugeo_geometry_cuda_context_create(wrong,inaccessible,&context,inaccessible)==CUGEO_GEOMETRY_CUDA_UNSUPPORTED && !context);
    context=(cugeo_geometry_cuda_context*)(uintptr_t)1;
    EXPECT(cugeo_geometry_cuda_context_create(NULL,inaccessible,&context,inaccessible)==CUGEO_GEOMETRY_CUDA_UNSUPPORTED && !context);
    EXPECT(munmap(inaccessible,(size_t)page)==0);
    cugeo_geometry_cuda_context_options options=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_context_options);
    cugeo_geometry_cuda_diagnostic diagnostic=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    diagnostic.status=CUGEO_GEOMETRY_CUDA_CANCELLED;
    EXPECT(cugeo_geometry_cuda_context_create(wrong,&options,&context,&diagnostic)==CUGEO_GEOMETRY_CUDA_UNSUPPORTED && !context);
    EXPECT(diagnostic.status==CUGEO_GEOMETRY_CUDA_CANCELLED);
    options.struct_size=sizeof(options)-1;
    EXPECT(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options,&context,&diagnostic)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !context);
    struct { cugeo_geometry_cuda_build_info_t info; uint64_t extension; } extended={0};
    extended.info.struct_size=sizeof(extended);
    EXPECT(cugeo_geometry_cuda_build_info(CUGEO_GEOMETRY_CUDA_PROVIDER_DEFAULT,&extended.info,&diagnostic)==CUGEO_GEOMETRY_CUDA_SUCCESS);
    EXPECT(extended.info.struct_size==sizeof(extended) && !extended.extension);
    extended.extension=1;
    EXPECT(cugeo_geometry_cuda_build_info(CUGEO_GEOMETRY_CUDA_PROVIDER_DEFAULT,&extended.info,&diagnostic)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR);
    extended.extension=0;
    extended.info.struct_size=sizeof(extended.info)-1;
    EXPECT(cugeo_geometry_cuda_build_info(CUGEO_GEOMETRY_CUDA_PROVIDER_DEFAULT,&extended.info,&diagnostic)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR);
    extended.info.struct_size=sizeof(extended.info);
    extended.info.reserved[0]=1;
    EXPECT(cugeo_geometry_cuda_build_info(CUGEO_GEOMETRY_CUDA_PROVIDER_DEFAULT,&extended.info,&diagnostic)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR);
    uint64_t count=0;
    EXPECT(cugeo_geometry_cuda_capabilities(CUGEO_GEOMETRY_CUDA_PROVIDER_DEFAULT,NULL,0,&count,&diagnostic)==CUGEO_GEOMETRY_CUDA_SUCCESS && count>0);
    EXPECT(count<=(SIZE_MAX-8)/sizeof(cugeo_geometry_cuda_capability));
    cugeo_geometry_cuda_capability* caps=calloc(1,(size_t)count*sizeof(*caps)+8);
    EXPECT(caps);
    for (uint64_t i=0;i<count;++i) caps[i].struct_size=sizeof(*caps);
    const uint64_t capacity=count;
    EXPECT(cugeo_geometry_cuda_capabilities(CUGEO_GEOMETRY_CUDA_PROVIDER_DEFAULT,caps,capacity-1,&count,&diagnostic)==CUGEO_GEOMETRY_CUDA_CAPACITY);
    caps[capacity-1].struct_size=sizeof(*caps)+8;
    EXPECT(cugeo_geometry_cuda_capabilities(CUGEO_GEOMETRY_CUDA_PROVIDER_DEFAULT,caps,capacity,&count,&diagnostic)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR);
    caps[capacity-1].struct_size=sizeof(*caps);
    caps[0].struct_size=sizeof(*caps)-1;
    EXPECT(cugeo_geometry_cuda_capabilities(CUGEO_GEOMETRY_CUDA_PROVIDER_DEFAULT,caps,capacity,&count,&diagnostic)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR);
    caps[0].struct_size=sizeof(*caps);
    EXPECT(cugeo_geometry_cuda_capabilities(CUGEO_GEOMETRY_CUDA_PROVIDER_DEFAULT,caps,capacity,&count,&diagnostic)==CUGEO_GEOMETRY_CUDA_SUCCESS && count==capacity);
    free(caps);
    options= (cugeo_geometry_cuda_context_options) CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_context_options);
    options.provider=CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
    options.profile=CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
    options.owned_device_bytes=UINT64_C(512)*1024*1024;
    options.host_output_bytes=1024*1024;
    options.output_rows=1024;
    options.point_tile=128;
    options.work_per_launch=128;
    EXPECT(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options,&context,&diagnostic)==CUGEO_GEOMETRY_CUDA_SUCCESS && context);
    cugeo_geometry_cuda_context_release(context);
    puts("contract identity precedes descriptor access; size, extension and array bounds hold");
    return 0;
}

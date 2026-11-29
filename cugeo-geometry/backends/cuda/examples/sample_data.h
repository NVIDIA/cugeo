// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_GEOMETRY_CUDA_EXAMPLE_SAMPLE_DATA_H
#define CUGEO_GEOMETRY_CUDA_EXAMPLE_SAMPLE_DATA_H
#include "cugeo/geometry/cuda/api.h"
#include <string.h>
typedef struct {
    double points[28],coordinates[40];
    uint8_t point_states[7],point_dimensions[7],states[2],dimensions[2],families[2],key_validity[2];
    uint64_t row_parts[3],part_rings[3],ring_coordinates[3],targets[7];
    int64_t keys[2];
    cugeo_geometry_cuda_geometry_desc point_desc,region_desc;
} sample_data;
static cugeo_geometry_cuda_context_options sample_options(void) {
    cugeo_geometry_cuda_context_options o=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_context_options);
    o.provider=CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP; o.profile=CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
    o.owned_device_bytes=UINT64_C(512)*1024*1024;
    o.host_output_bytes=1024*1024; o.output_rows=1024; o.point_tile=128; o.work_per_launch=128; return o;
}
static void sample_initialize(sample_data* s) {
    static const double p[28]={1,1,0,0, 0,0,0,0, 9,9,0,0, 0,0,0,0, 0,0,0,0, 2.5,2.5,0,0, 1,1,0,0};
    static const double z[40]={0,0,0,0, 2,0,0,0, 2,2,0,0, 0,2,0,0, 0,0,0,0,
                              1,1,0,0, 3,1,0,0, 3,3,0,0, 1,3,0,0, 1,1,0,0};
    uint64_t i; memset(s,0,sizeof(*s)); memcpy(s->points,p,sizeof(p)); memcpy(s->coordinates,z,sizeof(z));
    for (i=0;i<7;++i) s->point_states[i]=2;
    s->point_states[3]=0; s->point_states[4]=1;
    s->states[0]=s->states[1]=2; s->families[0]=3; s->families[1]=6;
    s->row_parts[1]=s->part_rings[1]=1; s->row_parts[2]=s->part_rings[2]=2;
    s->ring_coordinates[1]=5; s->ring_coordinates[2]=10;
    s->targets[5]=1; s->targets[6]=UINT64_MAX; s->keys[0]=7; s->key_validity[0]=1;
    s->point_desc.struct_size=sizeof(s->point_desc);
    s->point_desc.kind=CUGEO_GEOMETRY_CUDA_POINT; s->point_desc.rows=s->point_desc.vertices=7; s->point_desc.coordinate_stride_bytes=32;
    s->point_desc.coordinates=s->points; s->point_desc.states=s->point_states; s->point_desc.dimensions=s->point_dimensions;
    s->point_desc.coordinates_bytes=sizeof(s->points); s->point_desc.states_bytes=s->point_desc.dimensions_bytes=7;
    s->point_desc.identity.hi=s->point_desc.identity.assurance_hi=1; s->point_desc.identity.assurance=1; s->point_desc.identity.srid=4326;
    s->region_desc.struct_size=sizeof(s->region_desc);
    s->region_desc.kind=CUGEO_GEOMETRY_CUDA_REGION; s->region_desc.rows=s->region_desc.parts=s->region_desc.rings=2; s->region_desc.vertices=10;
    s->region_desc.coordinate_stride_bytes=32; s->region_desc.coordinates=s->coordinates;
    s->region_desc.states=s->states; s->region_desc.dimensions=s->dimensions; s->region_desc.families=s->families;
    s->region_desc.row_parts=s->row_parts; s->region_desc.part_rings=s->part_rings; s->region_desc.ring_coordinates=s->ring_coordinates;
    s->region_desc.coordinates_bytes=sizeof(s->coordinates); s->region_desc.states_bytes=s->region_desc.dimensions_bytes=s->region_desc.families_bytes=2;
    s->region_desc.row_parts_bytes=s->region_desc.part_rings_bytes=s->region_desc.ring_coordinates_bytes=24;
    s->region_desc.identity.hi=s->region_desc.identity.assurance_hi=2; s->region_desc.identity.assurance=1; s->region_desc.identity.srid=4326;
}
#endif

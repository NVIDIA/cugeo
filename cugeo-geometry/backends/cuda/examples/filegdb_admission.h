// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "filegdb_fixture.h"
#include <math.h>

static void rejection_codes(cugeo_geometry_cuda_context* context,cugeo_geometry_cuda_cuda_filegdb_desc input,cugeo_geometry_cuda_diagnostic* d) {
    /* Format-invalid input models: widths, prefix lengths, delta overflow,
     * cardinality and closure follow the FileGDB decoding contract. */
    const struct { const char* raw; size_t bytes; uint32_t family; cugeo_geometry_cuda_filegdb_row_status code; } cases[]={
        {"\x01",1,1,CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_TRUNCATED},
        {"\x01\x80\x80\x80\x80\x80\x80\x80\x80\x80\x02\x00",12,1,CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_VARINT_OVERFLOW},
        {"\x01\x80\x00\x00",4,1,CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_OVERLONG},
        {"\x03\x02\x00",3,5,CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_COUNTS},
        {"\x7f",1,1,CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_TYPE},
        {"\x09\x01\x01\x01",4,1,CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_AXES},
        {"\x08\x02\x00\x00\x00\x00\xbf\xff\xff\xff\xff\xff\xff\xff\xff\x01\x00\x01\x00",19,4,CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_COORDINATE_OVERFLOW},
        {"\x01\x03\x01",3,1,CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_NONFINITE},
        {"\x01\x00\x01",3,1,CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_POINT_EMPTY},
        {"\x03\x02\x02\x00\x00\x00\x00\x01",8,5,CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_CARDINALITY},
        {"\x01\x01\x01\x00",4,1,CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_TRAILING},
        {"\x05\x04\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x01",15,6,CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_CLOSURE},
        {"\x1f",1,1,CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_UNSUPPORTED_TYPE},
        {"\x81\x80\x80\x80\x01",5,1,CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_UNSUPPORTED_ENCODING}
    };
    size_t capacity=0;
    for (unsigned i=0;i<sizeof(cases)/sizeof(cases[0]);++i)
        if (cases[i].bytes>capacity) capacity=cases[i].bytes;
    CUdeviceptr data=0; driver(cuMemAlloc(&data,capacity));
    const uint64_t zero=0;
    CUdeviceptr off=upload(&zero,8),len=upload(&zero,8),statuses=upload("\xff",1);
    input.rows=1; input.span_bytes=8; input.offsets=(const uint64_t*)off; input.lengths=(const uint64_t*)len;
    input.row_status=(cugeo_geometry_cuda_filegdb_row_status*)statuses; input.row_status_bytes=1; input.allowed_axes=CUGEO_GEOMETRY_CUDA_XY;
    const uint64_t baseline=memory(context,d).owned_device_bytes;
    for (unsigned i=0;i<sizeof(cases)/sizeof(cases[0]);++i) {
        const uint64_t size=cases[i].bytes;
        driver(cuMemcpyHtoD(data,cases[i].raw,size));
        driver(cuMemcpyHtoD(len,&size,8)); driver(cuStreamSynchronize(NULL));
        input.geometry_type=cases[i].family; input.data=(const uint8_t*)data; input.data_bytes=size;
        input.scale[0]=cases[i].code==CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_NONFINITE ? 0x1p-1074 : 1;
        for (unsigned mode=0;mode<2;++mode) {
            input.flags=mode ? CUGEO_GEOMETRY_CUDA_FILEGDB_ADMIT_REJECTED : 0;
            cugeo_geometry_cuda_geometry* geometry=(cugeo_geometry_cuda_geometry*)(uintptr_t)1;
            const cugeo_geometry_cuda_status status=cugeo_geometry_cuda_geometry_decode_filegdb_device(context,&input,&geometry,NULL,d);
            const int unsupported=cases[i].code>=CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_UNSUPPORTED_TYPE;
            const cugeo_geometry_cuda_status want=unsupported ? CUGEO_GEOMETRY_CUDA_UNSUPPORTED : mode ? CUGEO_GEOMETRY_CUDA_SUCCESS : CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
            expect(status==want,"strict/admitted typed outcome for each row rejection");
            unsigned char code=255; driver(cuMemcpyDtoH(&code,statuses,1));
            expect(code==cases[i].code,"final rejection code is never lost");
            if (status==CUGEO_GEOMETRY_CUDA_SUCCESS) {
                cugeo_geometry_cuda_cuda_geometry_desc storage=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_desc);
                cugeo_geometry_cuda_device_lease* lease=NULL;
                sdk(cugeo_geometry_cuda_geometry_borrow_storage_device(geometry,input.producer_stream,&storage,&lease,d),d);
                driver(cuStreamSynchronize(input.producer_stream));
                unsigned char state=255; driver(cuMemcpyDtoH(&state,(CUdeviceptr)storage.geometry.states,1));
                expect(state==CUGEO_GEOMETRY_CUDA_NULL,"recoverable rejected geometry is a marked NULL placeholder");
                sdk(cugeo_geometry_cuda_device_lease_release(lease,d),d); cugeo_geometry_cuda_geometry_release(geometry);
            } else expect(!geometry,"fatal rejection publishes no handle");
            expect(memory(context,d).owned_device_bytes==baseline,"each rejection path retires ownership");
        }
    }
    driver(cuMemFree(data)); driver(cuMemFree(off)); driver(cuMemFree(len)); driver(cuMemFree(statuses));
}

static void admission(cugeo_geometry_cuda_context* context,cugeo_geometry_cuda_cuda_filegdb_desc input,cugeo_geometry_cuda_diagnostic* d) {
    rejection_codes(context,input,d);
    const uint64_t baseline=memory(context,d).owned_device_bytes;
    size_t capacity=sizeof(fg_point_data)+1+sizeof(fg_point_empty);
    if (sizeof(fg_polygon_data)+1+sizeof(fg_polygon_empty)>capacity)
        capacity=sizeof(fg_polygon_data)+1+sizeof(fg_polygon_empty);
    unsigned char* host=(unsigned char*)malloc(capacity);
    expect(host!=NULL,"host fixture allocation");
    const size_t coordinate_bytes=2*sizeof(fg_polygon_coordinates)>5*32 ? 2*sizeof(fg_polygon_coordinates) : 5*32;
    double* coordinates=(double*)malloc(coordinate_bytes);
    expect(coordinates!=NULL,"host coordinate allocation");
    CUdeviceptr data=0,off=0,len=0,bits=0,statuses=0;
    driver(cuMemAlloc(&data,capacity)); driver(cuMemAlloc(&off,5*8)); driver(cuMemAlloc(&len,5*8));
    driver(cuMemAlloc(&bits,1)); driver(cuMemAlloc(&statuses,6));
    for (unsigned polygon=0;polygon<2;++polygon) {
        const unsigned char* raw=polygon ? fg_polygon_data : fg_point_data;
        const size_t bytes=polygon ? sizeof(fg_polygon_data) : sizeof(fg_point_data);
        const unsigned char* empty=polygon ? fg_polygon_empty : fg_point_empty;
        const size_t empty_bytes=polygon ? sizeof(fg_polygon_empty) : sizeof(fg_point_empty);
        const double* expected=polygon ? fg_polygon_coordinates : fg_point_coordinates;
        const uint64_t vertices=(polygon ? sizeof(fg_polygon_coordinates) : sizeof(fg_point_coordinates))/32;
        const uint64_t parts=polygon ? sizeof(fg_polygon_parts)/8-1 : 0;
        const uint64_t rings=polygon ? sizeof(fg_polygon_rings)/8-1 : 0;
        memcpy(host,raw,bytes); host[bytes]=polygon ? 5 : 1; memcpy(host+bytes+1,empty,empty_bytes);
        const uint64_t offsets[]={0,bytes,UINT64_MAX,bytes+1,0};
        const uint64_t lengths[]={bytes,1,UINT64_MAX,empty_bytes,bytes};
        const unsigned char validity=0x1b;
        driver(cuMemcpyHtoD(data,host,bytes+1+empty_bytes));
        driver(cuMemcpyHtoD(off,offsets,sizeof(offsets))); driver(cuMemcpyHtoD(len,lengths,sizeof(lengths)));
        driver(cuMemcpyHtoD(bits,&validity,1)); driver(cuMemsetD8(statuses,255,6));
        driver(cuStreamSynchronize(NULL));
        input.flags=CUGEO_GEOMETRY_CUDA_FILEGDB_ADMIT_REJECTED; input.geometry_type=polygon ? 6 : 1;
        input.source_srid=input.identity.srid=polygon ? 3857 : 4326;
        input.kind=CUGEO_GEOMETRY_CUDA_ANY; input.rows=5; input.allowed_axes=CUGEO_GEOMETRY_CUDA_XY;
        input.data=(const uint8_t*)data; input.data_bytes=bytes+1+empty_bytes;
        input.offsets=(const uint64_t*)off; input.lengths=(const uint64_t*)len; input.span_bytes=sizeof(offsets);
        input.validity_encoding=CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ARROW_BITMAP;
        input.validity=(const uint8_t*)bits; input.validity_bytes=1; input.validity_bit_offset=0;
        input.row_status=(cugeo_geometry_cuda_filegdb_row_status*)statuses; input.row_status_bytes=6;
        memcpy(input.origin,polygon ? fg_polygon_origin : fg_point_origin,sizeof(input.origin));
        memcpy(input.scale,polygon ? fg_polygon_scale : fg_point_scale,sizeof(input.scale));
        driver(cuStreamSynchronize(NULL));
        cugeo_geometry_cuda_geometry* geometry=decode(context,&input,d);
        cugeo_geometry_cuda_cuda_geometry_desc storage=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_desc);
        cugeo_geometry_cuda_device_lease* lease=NULL;
        sdk(cugeo_geometry_cuda_geometry_borrow_storage_device(geometry,input.producer_stream,&storage,&lease,d),d);
        cugeo_geometry_cuda_geometry_release(geometry);
        driver(cuStreamSynchronize(input.producer_stream));
        unsigned char states[5],dimensions[5],codes[5];
        driver(cuMemcpyDtoH(states,(CUdeviceptr)storage.geometry.states,5));
        driver(cuMemcpyDtoH(dimensions,(CUdeviceptr)storage.geometry.dimensions,5));
        driver(cuMemcpyDtoH(codes,statuses,5));
        const unsigned char want_states[]={CUGEO_GEOMETRY_CUDA_NONEMPTY,CUGEO_GEOMETRY_CUDA_NULL,CUGEO_GEOMETRY_CUDA_NULL,CUGEO_GEOMETRY_CUDA_EMPTY,CUGEO_GEOMETRY_CUDA_NONEMPTY};
        const unsigned char want_codes[]={0,CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_TRUNCATED,0,0,0};
        expect(!memcmp(states,want_states,5) && !memcmp(codes,want_codes,5),"admitted positions, genuine NULL and rejection statuses");
        for (unsigned row=0;row<5;++row) expect(dimensions[row]==CUGEO_GEOMETRY_CUDA_XY,"admitted row axes");
        const cugeo_geometry_cuda_geometry_desc* g=&storage.geometry;
        expect(g->identity.srid==input.source_srid,"admitted source CRS identity");
        expect(g->rows==5 && g->vertices==(polygon ? 2*vertices : 5),"admitted geometry row/vertex extent");
        if (polygon) {
            uint64_t row_parts[6];
            unsigned char families[5];
            driver(cuMemcpyDtoH(row_parts,(CUdeviceptr)g->row_parts,sizeof(row_parts)));
            driver(cuMemcpyDtoH(families,(CUdeviceptr)g->families,5));
            const uint64_t want[]={0,parts,parts,parts,parts,2*parts};
            expect(!memcmp(row_parts,want,sizeof(want)) && g->parts==2*parts && g->rings==2*rings,"admitted polygon row association");
            expect(families[0]==6 && families[3]==6 && families[4]==6,"admitted polygon families");
            uint64_t part_rings[2*(sizeof(fg_polygon_parts)/8-1)+1];
            uint64_t ring_coordinates[2*(sizeof(fg_polygon_rings)/8-1)+1];
            driver(cuMemcpyDtoH(part_rings,(CUdeviceptr)g->part_rings,sizeof(part_rings)));
            driver(cuMemcpyDtoH(ring_coordinates,(CUdeviceptr)g->ring_coordinates,sizeof(ring_coordinates)));
            for (uint64_t i=0;i<=2*parts;++i) {
                expect(part_rings[i]==fg_polygon_parts[i%parts]+(i/parts)*rings,"retained GDAL shell/hole membership");
            }
            for (uint64_t i=0;i<=2*rings;++i) {
                expect(ring_coordinates[i]==fg_polygon_rings[i%rings]+(i/rings)*vertices,"retained GDAL ring boundaries");
            }
        }
        driver(cuMemcpyDtoH(coordinates,(CUdeviceptr)g->coordinates,g->vertices*32));
        for (unsigned copy=0;copy<2;++copy) {
            const uint64_t start=polygon ? copy*vertices : copy*4;
            for (uint64_t v=0;v<vertices;++v) {
                const double* coordinate=coordinates+4*(start+v);
                for (unsigned axis=0;axis<4;++axis)
                    expect(fabs(coordinate[axis]-expected[4*v+axis])<=0x1p-40,"retained GDAL geometry values after parent release");
            }
        }
        sdk(cugeo_geometry_cuda_device_lease_release(lease,d),d);
        expect(memory(context,d).owned_device_bytes==baseline,"admitted geometry retirement");
        cugeo_geometry_cuda_geometry* failed=(cugeo_geometry_cuda_geometry*)(uintptr_t)1;
        input.flags=0; input.row_status_bytes=5;
        expect(cugeo_geometry_cuda_geometry_decode_filegdb_device(context,&input,&failed,NULL,d)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !failed,"strict malformed-row refusal");
        input.flags=CUGEO_GEOMETRY_CUDA_FILEGDB_ADMIT_REJECTED;
        for (unsigned fault=0;fault<4;++fault) {
            cugeo_geometry_cuda_cuda_filegdb_desc bad=input;
            if (fault==0) { bad.row_status=NULL; bad.row_status_bytes=0; }
            if (fault==1) bad.row_status_bytes=4;
            if (fault==2) bad.flags|=2;
            if (fault==3) bad.scale[0]=0;
            failed=(cugeo_geometry_cuda_geometry*)(uintptr_t)1;
            expect(cugeo_geometry_cuda_geometry_decode_filegdb_device(context,&bad,&failed,NULL,d)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !failed,"admission descriptor refusal clears output");
        }
        expect(memory(context,d).owned_device_bytes==baseline,"admission failures retire ownership");
    }
    driver(cuMemFree(data)); driver(cuMemFree(off)); driver(cuMemFree(len)); driver(cuMemFree(bits)); driver(cuMemFree(statuses));
    free(coordinates); free(host);
}

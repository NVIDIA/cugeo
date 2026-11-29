// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cuda/api.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "cugeo/geometry/cuda/arrow_c_device.h"
#include "sample_data.h"
#include <cuda_runtime.h>
#include <cmath>
#include <cstring>
#include <string>
#include <iostream>
#include <stdexcept>
#include <vector>

static void cuda_checked(cudaError_t status) { if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status)); }
static void expect(bool value,const char* message) { if (!value) throw std::runtime_error(message); }
struct DeviceBuffers {
    std::vector<void*> pointers;
    ~DeviceBuffers() { for (auto pointer:pointers) cudaFree(pointer); }
    template<class T> T* copy(const T* host,uint64_t count,cudaStream_t stream) {
        T* device=nullptr; cuda_checked(cudaMalloc(&device,count*sizeof(T))); pointers.push_back(device);
        cuda_checked(cudaMemcpyAsync(device,host,count*sizeof(T),cudaMemcpyHostToDevice,stream)); return device;
    }
};
__global__ void produce(double* x) {
    const auto begin=clock64(); while (clock64()-begin<1000000) __nanosleep(1000);
    x[0]=1.0; // A pending producer update must be visible at import.
}
__global__ void consume(cugeo_geometry_cuda_cuda_result_view view,uint8_t* output) {
    const auto begin=clock64(); while (clock64()-begin<2000000) __nanosleep(1000);
    for (uint64_t i=0;i<view.length;++i) { output[2*i]=static_cast<const uint8_t*>(view.values)[i]; output[2*i+1]=view.validity[i]; }
}
// Minimal Arrow C Device producer: geoarrow.point is struct<x,y>;
// geoarrow.polygon is list<list<struct<x,y>>> with int32 offsets.
struct GeoArrowColumn {
    std::string metadata; ArrowSchema x{},y{},coords{},rings{},top{}; ArrowArray ax{},ay{},acoords{},arings{},atop{};
    ArrowSchema* coord_schemas[2]{&x,&y}; ArrowArray* coord_arrays[2]{&ax,&ay};
    ArrowSchema* ring_schema[1]{&coords}; ArrowArray* ring_array[1]{&acoords};
    ArrowSchema* top_schema[1]{&rings}; ArrowArray* top_array[1]{&arings};
    const void* bx[2]{}; const void* by[2]{}; const void* bcoords[1]{}; const void* brings[2]{}; const void* btop[2]{};
    ArrowDeviceArray device{}; CUevent ready=nullptr;
    GeoArrowColumn(const char* extension,const double* dx,const double* dy,int64_t vertices,int32_t ordinal) {
        auto put=[&](const std::string& text) { const int32_t n=static_cast<int32_t>(text.size()); metadata.append(reinterpret_cast<const char*>(&n),4); metadata+=text; };
        const int32_t entries=1; metadata.append(reinterpret_cast<const char*>(&entries),4); put("ARROW:extension:name"); put(extension);
        auto release_schema=[](ArrowSchema* v) { v->release=nullptr; }; auto release_array=[](ArrowArray* v) { v->release=nullptr; };
        for (auto* v:{&x,&y,&coords,&rings,&top}) v->release=release_schema;
        for (auto* v:{&ax,&ay,&acoords,&arings,&atop}) v->release=release_array;
        x.format=y.format="g"; x.name="x"; y.name="y"; bx[1]=dx; by[1]=dy;
        ax.length=ay.length=vertices; ax.n_buffers=ay.n_buffers=2; ax.buffers=bx; ay.buffers=by;
        coords.format="+s"; coords.n_children=2; coords.children=coord_schemas;
        acoords.length=vertices; acoords.n_buffers=1; acoords.buffers=bcoords; acoords.n_children=2; acoords.children=coord_arrays;
        device.device_type=ARROW_DEVICE_CUDA; device.device_id=ordinal;
    }
    // Point rows; validity is an Arrow bitmap, or null when every row is valid.
    void points(const uint8_t* validity,int64_t null_count) {
        bcoords[0]=validity; acoords.null_count=null_count; coords.name="geometry"; coords.flags=ARROW_FLAG_NULLABLE;
        coords.metadata=metadata.data(); device.array=acoords;
    }
    void polygons(const int32_t* row_rings,const int32_t* ring_vertices,int64_t rows,int64_t ring_count) {
        coords.name="vertices"; rings.format="+l"; rings.name="rings"; rings.n_children=1; rings.children=ring_schema;
        brings[1]=ring_vertices; arings.length=ring_count; arings.n_buffers=2; arings.buffers=brings; arings.n_children=1; arings.children=ring_array;
        top.format="+l"; top.name="geometry"; top.flags=ARROW_FLAG_NULLABLE; top.metadata=metadata.data(); top.n_children=1; top.children=top_schema;
        btop[1]=row_rings; atop.length=rows; atop.n_buffers=2; atop.buffers=btop; atop.n_children=1; atop.children=top_array; device.array=atop;
    }
    const ArrowSchema* schema() const { return device.array.children==top_array?&top:&coords; }
    // The producer's pending work is published through Arrow's sync_event.
    void record(cudaStream_t producer) {
        if (!ready) cuda_checked(cudaEventCreateWithFlags(reinterpret_cast<cudaEvent_t*>(&ready),cudaEventDisableTiming));
        cuda_checked(cudaEventRecord(reinterpret_cast<cudaEvent_t>(ready),producer)); device.sync_event=&ready;
    }
    ~GeoArrowColumn() { if (ready) cudaEventDestroy(reinterpret_cast<cudaEvent_t>(ready)); }
    cugeo_geometry_cuda_status import(cugeo_geometry_cuda_context* context,uint32_t kind,cugeo_geometry_cuda_geometry_identity identity,cugeo_geometry_cuda_geometry** out,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* diagnostic) const {
        auto desc=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geoarrow_desc>(); desc.kind=kind; desc.schema=schema(); desc.array=&device; desc.identity=identity;
        return cugeo_geometry_cuda_geometry_import_arrow_device(context,&desc,out,stats,diagnostic);
    }
};
int main() {
    try {
        cuda_checked(cudaSetDevice(0)); cudaStream_t producer=nullptr,consumer=nullptr;
        cuda_checked(cudaStreamCreateWithFlags(&producer,cudaStreamNonBlocking)); cuda_checked(cudaStreamCreateWithFlags(&consumer,cudaStreamNonBlocking));
        sample_data data; sample_initialize(&data);
        // Split the sample's x,y,z,m vertices into Arrow x/y children. Row 3 is
        // NULL (validity bit clear) and row 4 EMPTY (all-NaN ordinates).
        double px[7],py[7],rx[10],ry[10];
        for (int i=0;i<7;++i) { px[i]=data.points[4*i]; py[i]=data.points[4*i+1]; }
        for (int i=0;i<10;++i) { rx[i]=data.coordinates[4*i]; ry[i]=data.coordinates[4*i+1]; }
        px[4]=py[4]=std::nan(""); px[0]=99;
        const uint8_t point_validity[1]={0x77}; const int32_t row_rings[3]={0,1,2},ring_vertices[3]={0,5,10};
        DeviceBuffers allocations;
        auto* dpx=allocations.copy(px,7,producer); auto* dpy=allocations.copy(py,7,producer); auto* dvalid=allocations.copy(point_validity,1,producer);
        auto* drx=allocations.copy(rx,10,producer); auto* dry=allocations.copy(ry,10,producer);
        auto* drow_rings=allocations.copy(row_rings,3,producer); auto* dring_vertices=allocations.copy(ring_vertices,3,producer);
        produce<<<1,1,0,producer>>>(dpx); cuda_checked(cudaGetLastError());
        auto context=cugeo::geometry::cuda::create_context(sample_options()); auto diagnostic=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
        CUcontext cuda_context=nullptr; int32_t ordinal=-1;
        cugeo::geometry::cuda::check(cugeo_geometry_cuda_context_cuda_identity(context.get(),&cuda_context,&ordinal,&diagnostic),diagnostic);
        GeoArrowColumn point_column("geoarrow.point",dpx,dpy,7,ordinal); point_column.points(dvalid,1); point_column.record(producer);
        GeoArrowColumn region_column("geoarrow.polygon",drx,dry,10,ordinal); region_column.polygons(drow_rings,dring_vertices,2,2); region_column.record(producer);
        cugeo_geometry_cuda_geometry* raw=nullptr; auto stats=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
        cugeo::geometry::cuda::check(point_column.import(context.get(),CUGEO_GEOMETRY_CUDA_POINT,data.point_desc.identity,&raw,&stats,&diagnostic),diagnostic);
        cugeo::geometry::cuda::geometry points(raw); expect(stats.h2d_bytes==0,"point import staged geometry through the host");
        auto states_view=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_row_state_view>();cugeo_geometry_cuda_device_lease* states_lease=nullptr;
        cugeo::geometry::cuda::check(cugeo_geometry_cuda_geometry_borrow_row_states_device(points.get(),reinterpret_cast<CUstream>(consumer),&states_view,&states_lease,&diagnostic),diagnostic);
        expect(states_view.kind==CUGEO_GEOMETRY_CUDA_POINT && states_view.encoding==CUGEO_GEOMETRY_CUDA_GEOMETRY_ROW_STATE_U8 && states_view.length==7,"imported geometry state view mismatch");
        uint8_t point_states[7]{};cuda_checked(cudaMemcpyAsync(point_states,states_view.states,7,cudaMemcpyDeviceToHost,consumer));
        cugeo::geometry::cuda::check(cugeo_geometry_cuda_device_lease_release(states_lease,&diagnostic),diagnostic);
        expect(!std::memcmp(point_states,data.point_states,7),"geometry state consumer received incorrect bytes");
        cugeo::geometry::cuda::check(region_column.import(context.get(),CUGEO_GEOMETRY_CUDA_REGION,data.region_desc.identity,&raw,&stats,&diagnostic),diagnostic);
        cugeo::geometry::cuda::geometry regions(raw); expect(stats.h2d_bytes==0,"region import staged geometry through the host");
        // Device content failures are reported at import without publishing a
        // handle or exporting coordinates/offset arrays to the host.
        regions.reset(); const int32_t invalid_offset=INT32_MAX;
        cuda_checked(cudaMemcpyAsync(dring_vertices+1,&invalid_offset,4,cudaMemcpyHostToDevice,producer)); region_column.record(producer);
        expect(region_column.import(context.get(),CUGEO_GEOMETRY_CUDA_REGION,data.region_desc.identity,&raw,nullptr,&diagnostic)!=CUGEO_GEOMETRY_CUDA_SUCCESS && !raw,"invalid device offsets accepted");
        cuda_checked(cudaMemcpyAsync(dring_vertices+1,ring_vertices+1,4,cudaMemcpyHostToDevice,producer)); region_column.record(producer);
        cuda_checked(cudaStreamSynchronize(producer));
        GeoArrowColumn host_column("geoarrow.polygon",rx,ry,10,ordinal); host_column.polygons(drow_rings,dring_vertices,2,2);
        expect(host_column.import(context.get(),CUGEO_GEOMETRY_CUDA_REGION,data.region_desc.identity,&raw,nullptr,&diagnostic)!=CUGEO_GEOMETRY_CUDA_SUCCESS && !raw,"host geometry pointer accepted as device");
        cugeo::geometry::cuda::check(region_column.import(context.get(),CUGEO_GEOMETRY_CUDA_REGION,data.region_desc.identity,&raw,nullptr,&diagnostic),diagnostic); regions.reset(raw);
        auto predicate_request=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_region_request>();
        predicate_request.operation=CUGEO_GEOMETRY_CUDA_COVERS; predicate_request.operand_order=CUGEO_GEOMETRY_CUDA_REGION_POINT;
        predicate_request.targets=data.targets; predicate_request.target_count=7;
        auto covered=cugeo::geometry::cuda::evaluate_point_region(context,points,regions,predicate_request);
        uint8_t covered_values[7]{},covered_valid[7]{};
        cugeo::geometry::cuda::check(cugeo_geometry_cuda_result_copy_booleans_host(covered.get(),covered_values,covered_valid,7,&diagnostic),diagnostic);
        const uint8_t expected_values[7]={1,1,0,0,0,1,0},expected_valid[7]={1,1,1,0,1,1,0};
        expect(!std::memcmp(covered_valid,expected_valid,7),"imported region Covers point validity mismatch");
        for (unsigned i=0;i<7;++i) expect(!covered_valid[i] || covered_values[i]==expected_values[i],"imported region Covers point mismatch");
        covered.reset();
        auto request=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_pairs_request>(); request.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS; request.targets=data.targets; request.target_count=7;
        auto job=cugeo::geometry::cuda::submit_pairs(context,points,regions,request);
        points.reset(); regions.reset(); // Job retains its geometry through completion.
        auto result=cugeo::geometry::cuda::wait(job); job.reset();
        auto view=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_result_view>(); cugeo_geometry_cuda_device_lease* lease=nullptr;
        cugeo::geometry::cuda::check(cugeo_geometry_cuda_result_borrow_device(result.get(),reinterpret_cast<CUstream>(consumer),&view,&lease,&diagnostic),diagnostic);
        uint8_t empty[14]={}; auto* output=allocations.copy(empty,14,consumer);
        consume<<<1,1,0,consumer>>>(view,output); cuda_checked(cudaGetLastError());
        // The lease alone owns the result while real consumer work is pending.
        points.reset(); regions.reset(); result.reset(); context.reset();
        cugeo::geometry::cuda::check(cugeo_geometry_cuda_device_lease_release(lease,&diagnostic),diagnostic);
        uint8_t actual[14]; cuda_checked(cudaMemcpy(actual,output,14,cudaMemcpyDeviceToHost));
        const uint8_t expected[14]={1,1,1,1,0,1,0,0,0,1,1,1,0,0};
        expect(!std::memcmp(actual,expected,14),"device consumer received incorrect nullable result");
        cuda_checked(cudaStreamDestroy(producer)); cuda_checked(cudaStreamDestroy(consumer));
        std::cout<<"device GeoArrow producer -> import -> Intersects -> leased consumer: seven expected results\n";
    } catch (const std::exception& error) { std::cerr<<error.what()<<'\n'; return 1; }
}

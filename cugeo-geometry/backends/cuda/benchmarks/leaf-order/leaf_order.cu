// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Leaf-order measurement of the prepared bounds tree; README.md states the
// workloads, the checks and the output.
#include "runtime/query_internal.h"
#include "geometry/tree_bounds.cuh"
#include "../prepared-restoration/arrow_ipc.hpp"
#include "workloads.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using cugeo_geometry_cuda::geometry::Box;

namespace leaf_order {
void expect(bool value,const std::string& why) { if (!value) throw std::runtime_error(why); }
void cuda(cudaError_t status) { if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status)); }
double now_ms() { return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

cugeo_geometry_cuda_rt_zones view(const Regions& z) {
    return {z.xy.data(),z.row_parts.data(),z.part_rings.data(),z.ring_coordinates.data(),z.states.data(),
            z.families.data(),z.dimensions.data(),z.ids.data(),z.valid.data(),z.states.size(),z.part_rings.size()-1,
            z.ring_coordinates.size()-1,z.xy.size()/4,{8,0,8,0,1,4326}};
}

// WKB Polygon and MultiPolygon rows of the first Binary column of an Arrow IPC
// file; NULL rows are NULL regions and rows without rings are EMPTY.
Regions wkb_file(const std::string& path,uint64_t seed) {
    std::ifstream in(path,std::ios::binary);
    expect(bool(in),"cannot open "+path);
    const auto size=std::filesystem::file_size(path);
    std::vector<uint64_t> words((size+7)/8);
    in.read(reinterpret_cast<char*>(words.data()),std::streamsize(size));
    const auto columns=ipc::read(reinterpret_cast<const uint8_t*>(words.data()),size);
    expect(!columns.empty() && columns[0].type.kind==ipc::Binary,"the first column is not Binary");
    const auto& c=columns[0];
    const auto* bytes=static_cast<const uint8_t*>(c.values);
    Regions z; z.name="wkb-file"; z.seed=seed;
    for (uint64_t row=0;row<c.length;++row) {
        z.open_row();
        if (c.validity && !((c.validity[row/8]>>(row%8))&1)) { z.close_row(3,0); continue; }
        const uint8_t* p=bytes+c.offsets[row]; const uint8_t* end=bytes+c.offsets[row+1];
        auto take=[&](void* out,size_t n) { expect(size_t(end-p)>=n,"truncated WKB"); std::memcpy(out,p,n); p+=n; };
        bool little=true;
        auto u32=[&] { uint8_t b[4]; take(b,4); uint32_t v=0; for (int k=0;k<4;++k) v|=uint32_t(b[little ? k : 3-k])<<(8*k); return v; };
        auto f64=[&] { uint8_t b[8]; take(b,8); if (!little) std::reverse(b,b+8); double v; std::memcpy(&v,b,8); return v; };
        auto header=[&] { uint8_t order; take(&order,1); little=order==1; return u32(); };
        auto polygon=[&] {
            const auto rings=u32();
            for (uint32_t r=0;r<rings;++r) {
                const auto n=u32();
                for (uint32_t k=0;k<n;++k) { const double x=f64(); z.vertex(x,f64()); }
                z.close_ring();
            }
            if (rings) z.close_part();
            return rings>0;
        };
        const auto type=header();
        bool present=false;
        if (type==3) present=polygon();
        else if (type==6) {
            const auto parts=u32();
            for (uint32_t k=0;k<parts;++k) { expect(header()==3,"MultiPolygon part is not a Polygon"); present|=polygon(); }
        } else throw std::runtime_error("WKB type "+std::to_string(type)+" is not a 2D Polygon or MultiPolygon");
        z.close_row(uint8_t(type),present ? 2 : 1);
    }
    return z;
}

// Point traversal of match_step: a node is visited when its box is tested;
// an overlapping internal node descends, an overlapping leaf is met.
__global__ void walk(const double* xy,uint64_t n,const Box* tree,const Box* bounds,const uint64_t* order,
                     uint64_t leaves,Box* boxes,unsigned long long* totals) {
    unsigned long long visits=0,met=0;
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=uint64_t(gridDim.x)*blockDim.x) {
        const auto box=cugeo_geometry_cuda::geometry::point_box(xy[4*i],xy[4*i+1]);
        if (boxes) boxes[i]=box;
        for (uint64_t node=1;node;) {
            ++visits;
            if (!cugeo_geometry_cuda::geometry::overlaps(box,cugeo_geometry_cuda::geometry::tree_box(tree,bounds,order,leaves,node))) node=cugeo_geometry_cuda::geometry::next_node(node);
            else if (node<leaves) node*=2;
            else { ++met; node=cugeo_geometry_cuda::geometry::next_node(node); }
        }
    }
    atomicAdd(totals,visits); atomicAdd(totals+1,met);
}

template<class T> std::vector<T> fetch(const T* device,uint64_t n) {
    std::vector<T> host(n); if (n) cuda(cudaMemcpy(host.data(),device,n*sizeof(T),cudaMemcpyDeviceToHost)); return host;
}

// Independent host model of the same walk over the downloaded tree, with an
// explicit stack.
void host_walk(const std::vector<Box>& boxes,const std::vector<Box>& tree,const std::vector<Box>& bounds,
               const std::vector<uint64_t>& order,uint64_t leaves,unsigned long long* totals) {
    auto meets=[](Box a,Box b) {
        return a.xmin<=a.xmax && a.ymin<=a.ymax && b.xmin<=b.xmax && b.ymin<=b.ymax &&
               a.xmin<=b.xmax && a.xmax>=b.xmin && a.ymin<=b.ymax && a.ymax>=b.ymin;
    };
    std::vector<uint64_t> stack;
    for (const auto& q:boxes) {
        stack.assign(1,1);
        while (!stack.empty()) {
            const auto node=stack.back(); stack.pop_back(); ++totals[0];
            Box b{INFINITY,INFINITY,-INFINITY,-INFINITY};
            if (node<leaves) b=tree[node];
            else if (order[node-leaves]!=UINT64_MAX) b=bounds[order[node-leaves]];
            if (!meets(q,b)) continue;
            if (node<leaves) { stack.push_back(2*node+1); stack.push_back(2*node); }
            else ++totals[1];
        }
    }
}

std::string list(const std::vector<double>& v) {
    std::ostringstream s; s<<'[';
    for (size_t i=0;i<v.size();++i) s<<(i ? "," : "")<<v[i];
    return s.str()+']';
}

struct Settings { uint64_t runs=3,prepare_runs=5,check_points=65536; };

void measure(const Regions& z,const Settings& settings) {
    size_t free=0,total=0; cuda(cudaMemGetInfo(&free,&total));
    const cugeo_geometry_cuda_rt_options options{uint64_t(free)/10*9,uint64_t{1}<<20,uint64_t{1}<<16};
    const auto zones=view(z);
    cugeo_geometry_cuda_rt_query_session* session=nullptr;
    std::vector<double> prepare_ms,index_ms;
    for (uint64_t run=0;run<=settings.prepare_runs;++run) {
        if (session) { cugeo_geometry_cuda_rt_release_zones(session); session=nullptr; }
        cugeo_geometry_cuda_rt_query_stats stats{};
        const double begin=now_ms();
        if (cugeo_geometry_cuda_rt_prepare_zones(&zones,&options,&session,&stats)) throw std::runtime_error(cugeo_geometry_cuda_rt_query_error());
        if (run) { prepare_ms.push_back(now_ms()-begin); index_ms.push_back(stats.index_ms); }
    }
    const auto leaves=session->n;
    std::cout<<"{\"data\":\""<<z.name<<"\",\"seed\":"<<z.seed<<",\"data_digest\":\""<<std::hex<<digest(z)<<std::dec
             <<"\",\"rows\":"<<z.states.size()<<",\"vertices\":"<<z.xy.size()/4
             <<",\"leaves\":"<<leaves<<",\"prepare_ms\":"<<list(prepare_ms)<<",\"index_ms\":"<<list(index_ms)<<"}"<<std::endl;
    const auto tree=fetch(session->tree,leaves),bounds=fetch(session->bounds,z.states.size());
    const auto order=fetch(session->order,leaves);
    const uint64_t present=std::count(z.states.begin(),z.states.end(),uint8_t(2));
    unsigned long long* totals=nullptr; cuda(cudaMalloc(&totals,16));
    std::vector<int64_t> ids(z.states.size()+1),counts(z.states.size()+1); std::vector<uint8_t> valid(z.states.size()+1);
    for (const bool dense:{false,true}) for (const bool in:{true,false}) {
        const uint64_t count=dense ? 4*present : std::max<uint64_t>(present/4,16384);
        const auto p=queries(z,in,count,z.seed*4+2*dense+in);
        double* xy=nullptr; Box* boxes=nullptr;
        cuda(cudaMalloc(&xy,p.xy.size()*8)); cuda(cudaMalloc(&boxes,count*sizeof(Box)));
        cuda(cudaMemcpy(xy,p.xy.data(),p.xy.size()*8,cudaMemcpyHostToDevice));
        const auto checked=std::min(count,settings.check_points);
        unsigned long long device[2]{},sample[2]{},host[2]{};
        cuda(cudaMemset(totals,0,16));
        walk<<<1024,128>>>(xy,checked,session->tree,session->bounds,session->order,leaves,boxes,totals);
        cuda(cudaGetLastError()); cuda(cudaMemcpy(sample,totals,16,cudaMemcpyDeviceToHost));
        cuda(cudaMemset(totals,0,16));
        walk<<<1024,128>>>(xy,count,session->tree,session->bounds,session->order,leaves,nullptr,totals);
        cuda(cudaGetLastError()); cuda(cudaMemcpy(device,totals,16,cudaMemcpyDeviceToHost));
        host_walk(fetch(boxes,checked),tree,bounds,order,leaves,host);
        expect(checked && host[0]==sample[0] && host[1]==sample[1],"host model and device walk differ on "+z.name);
        cuda(cudaFree(xy)); cuda(cudaFree(boxes));
        const cugeo_geometry_cuda_rt_points points{p.xy.data(),p.states.data(),p.dimensions.data(),count,{8,0,8,0,1,4326}};
        std::vector<double> wall_ms,matching_ms; uint64_t digest=0;
        for (uint64_t run=0;run<=settings.runs;++run) {
            cugeo_geometry_cuda_rt_query_stats stats{};
            const double begin=now_ms();
            if (cugeo_geometry_cuda_rt_execute_counts(session,&points,&zones.identity,&options,ids.data(),valid.data(),counts.data(),
                                        ids.size(),&stats)) throw std::runtime_error(cugeo_geometry_cuda_rt_query_error());
            const double wall=now_ms()-begin;
            expect(stats.candidate_pairs==device[1],"product candidate pairs differ from the device walk on "+z.name);
            uint64_t h=1469598103934665603ull;
            auto mix=[&](const void* data,size_t n) { for (size_t k=0;k<n;++k) h=(h^static_cast<const uint8_t*>(data)[k])*1099511628211ull; };
            mix(&stats.output_count,8); mix(ids.data(),8*stats.output_count); mix(valid.data(),stats.output_count);
            mix(counts.data(),8*stats.output_count);
            expect(!run || h==digest,"repeated query rows differ on "+z.name);
            digest=h;
            if (run) { wall_ms.push_back(wall); matching_ms.push_back(stats.matching_ms); }
        }
        std::cout<<"{\"data\":\""<<z.name<<"\",\"queries\":\""<<(dense ? "dense" : "sparse")<<'-'<<(in ? "in" : "out")
                 <<"\",\"points\":"<<count<<",\"visits_per_query\":"<<double(device[0])/double(count)
                 <<",\"leaves_per_query\":"<<double(device[1])/double(count)<<",\"visits\":"<<device[0]
                 <<",\"leaves_met\":"<<device[1]<<",\"host_checked_points\":"<<checked<<",\"rows_digest\":\""<<std::hex<<digest
                 <<std::dec<<"\",\"query_ms\":"<<list(wall_ms)<<",\"matching_ms\":"<<list(matching_ms)<<"}"<<std::endl;
    }
    cuda(cudaFree(totals)); cugeo_geometry_cuda_rt_release_zones(session);
}
}

int main(int argc,char** argv) {
    try {
        leaf_order::Settings settings;
        std::vector<uint64_t> sizes{100000,1000000};
        uint64_t seed=1685;
        std::vector<std::string> files;
        for (int i=1;i<argc;++i) {
            const std::string a=argv[i];
            auto value=[&] { leaf_order::expect(i+1<argc,a+" needs a value"); return std::string(argv[++i]); };
            if (a=="--runs") settings.runs=std::stoull(value());
            else if (a=="--prepare-runs") settings.prepare_runs=std::stoull(value());
            else if (a=="--file") files.push_back(value());
            else if (a=="--seed") seed=std::stoull(value());
            else if (a=="--smoke") { sizes={3000,40000}; settings.runs=1; settings.prepare_runs=1; }
            else throw std::runtime_error("usage: leaf_order [--runs N] [--prepare-runs N] [--seed S] [--smoke] [--file ARROW]...");
        }
        leaf_order::cuda(cudaSetDevice(0));
        cudaDeviceProp prop{}; leaf_order::cuda(cudaGetDeviceProperties(&prop,0));
        std::cout<<"CTEST_FULL_OUTPUT\n{\"device\":\""<<prop.name<<"\",\"sm\":"<<prop.major*10+prop.minor
                 <<",\"runs\":"<<settings.runs<<",\"prepare_runs\":"<<settings.prepare_runs
                 <<",\"point_tile\":1048576,\"work_per_launch\":65536}"<<std::endl;
        // Synthetic set k takes seed + k and file j takes seed + 6 + j, so no
        // set's data depends on the other arguments.
        for (size_t j=0;j<files.size();++j) leaf_order::measure(leaf_order::wkb_file(files[j],seed+6+j),settings);
        uint64_t k=0;
        for (const char* shape:{"uniform","clustered","skewed"})
            for (auto rows:sizes) leaf_order::measure(leaf_order::synthetic(shape,rows,seed+k++),settings);
        std::cout<<"{\"passed\":true}"<<std::endl;
        return 0;
    } catch (const std::exception& error) { std::cerr<<error.what()<<'\n'; return 1; }
}

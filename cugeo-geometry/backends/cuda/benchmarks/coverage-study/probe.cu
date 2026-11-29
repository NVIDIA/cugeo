// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "runtime/query_internal.h"
#include "preparation/device_input.h"
#include "device/region_pair_device.cuh"
#include "geometry/point_region_coverage.cuh"
#include "io/wkb_decode.h"
#include "cugeo/geometry/cuda/cuda_interop/common.h"
#include "work.cuh"
#include "coverage_work.cuh"
#include "host_trace.h"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <vector>

using sx::check;
using cugeo_geometry_cuda::geometry::Box;
using cugeo_geometry_cuda::geometry::RegionView;
using cugeo_geometry_cuda::geometry::xy;
namespace engine = cugeo_geometry_cuda::geometry::coverage_work;

struct Refusal : std::runtime_error { using std::runtime_error::runtime_error; };

void require(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
void ok(int status) { check(static_cast<cudaError_t>(status)); }

struct Stream {
    cudaStream_t value{};
    Stream() { check(STUDY_CALL("initialization",cudaStreamCreateWithFlags,&value,cudaStreamNonBlocking)); }
    ~Stream() {
        STUDY_CALL("teardown_wait",cudaStreamSynchronize,value);
        STUDY_CALL("teardown",cudaStreamDestroy,value);
    }
};
struct Buffers {
    cudaStream_t stream;
    std::vector<void*> owned;
    explicit Buffers(cudaStream_t s) : stream(s) {}
    ~Buffers() {
        STUDY_CALL("teardown_wait",cudaStreamSynchronize,stream);
        for (auto p : owned) STUDY_CALL("teardown_enqueue",cudaFreeAsync,p,stream);
        STUDY_CALL("teardown_wait",cudaStreamSynchronize,stream);
    }
    template<class T> T* get(uint64_t n) {
        T* p = nullptr;
        check(STUDY_CALL("allocation",cudaMallocAsync,&p,std::max<uint64_t>(1,sx::mul(n,sizeof(T))),stream));
        owned.push_back(p);
        return p;
    }
    template<class T> T* put(const std::vector<T>& v) {
        auto* p = get<T>(v.size());
        if (!v.empty()) check(STUDY_CALL("copy_enqueue",cudaMemcpyAsync,p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice,stream));
        return p;
    }
    template<class T> std::vector<T> read(const T* p, uint64_t n) {
        std::vector<T> v(n);
        if (n) check(STUDY_CALL("readback_enqueue",cudaMemcpyAsync,v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost,stream));
        check(STUDY_CALL("readback_wait",cudaStreamSynchronize,stream));
        return v;
    }
};

struct Input {
    std::vector<uint8_t> payload, validity;
    std::vector<int64_t> offsets{0}, keys;
    explicit Input(const char* path) {
        std::ifstream file(path);
        require(bool(file), "missing WKB TSV input");
        std::string line;
        while (std::getline(file,line)) {
            std::istringstream row(line);
            int64_t key; std::string hex, extra;
            require(bool(row >> key >> hex) && !(row >> extra), "expected key and WKB hex (or NULL)");
            const auto i = keys.size();
            keys.push_back(key);
            if (i%8==0) validity.push_back(0);
            if (hex != "NULL") {
                require(hex.size()%2==0, "odd WKB hex length");
                validity[i/8] |= uint8_t(1u<<(i%8));
                for (size_t j=0;j<hex.size();j+=2) {
                    auto digit=[](char c) -> unsigned {
                        if (c>='0' && c<='9') return c-'0';
                        if (c>='a' && c<='f') return c-'a'+10;
                        if (c>='A' && c<='F') return c-'A'+10;
                        throw std::runtime_error("invalid WKB hex");
                    };
                    payload.push_back(uint8_t(16*digit(hex[j])+digit(hex[j+1])));
                }
            }
            offsets.push_back(int64_t(payload.size()));
        }
        require(file.eof() && !keys.empty(), "empty or unreadable input");
    }
    Input(const Input& input,uint64_t first,uint64_t count) {
        require(first<=input.keys.size() && count<=input.keys.size()-first,"input slice outside source");
        const auto origin=input.offsets[first];
        payload.assign(input.payload.begin()+origin,input.payload.begin()+input.offsets[first+count]);
        validity.resize((count+7)/8);
        for (uint64_t i=0;i<count;++i) {
            keys.push_back(input.keys[first+i]);
            offsets.push_back(input.offsets[first+i+1]-origin);
            if (input.validity[(first+i)/8] & (1u<<((first+i)%8))) validity[i/8]|=1u<<(i%8);
        }
    }
};

cugeo_geometry_cuda_rt_query_session* prepare(const Input& in, Buffers& b, cugeo_geometry_cuda_rt_query_stats& stats,bool coverage,int32_t srid=0,uint32_t assurance=CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID,bool areal=false) {
    const auto rows=in.keys.size();
    auto* payload=b.put(in.payload); auto* offsets=b.put(in.offsets); auto* valid=b.put(in.validity);
    auto* keys=b.put(in.keys); std::vector<uint8_t> key_valid(rows,1); auto* kv=b.put(key_valid);
    auto* counts=b.get<cugeo_geometry_cuda_cpp_wkb_counts>(rows+1);
    auto* facts=b.get<cugeo_geometry_cuda_cpp_wkb_status>(1); auto* status=b.get<uint8_t>(rows);
    uint64_t scan_bytes=0, failure_bytes=0, launches=0, calls=0;
    ok(STUDY_CALL("wkb_scratch",cugeo_geometry_cuda_cpp_wkb_scan_scratch,rows+1,&scan_bytes,b.stream));
    ok(STUDY_CALL("wkb_scratch",cugeo_geometry_cuda_cpp_wkb_failure_scratch,rows,&failure_bytes,b.stream));
    auto* scratch=b.get<uint8_t>(std::max(scan_bytes,failure_bytes));
    ok(STUDY_CALL("wkb_submit",cugeo_geometry_cuda_cpp_wkb_status_init,facts,b.stream,&launches));
    ok(STUDY_CALL("wkb_submit",cugeo_geometry_cuda_cpp_wkb_scan_rows,payload,in.payload.size(),offsets,8,valid,0,rows,coverage ? CUGEO_GEOMETRY_CUDA_REGION : CUGEO_GEOMETRY_CUDA_ANY,srid,
        CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY,counts,facts,status,nullptr,b.stream,&launches));
    ok(STUDY_CALL("wkb_submit",cugeo_geometry_cuda_cpp_wkb_exclusive_scan,counts,rows+1,scratch,scan_bytes,b.stream,&calls));
    const auto n=b.read(counts+rows,1)[0];
    auto* coordinates=b.get<double>(sx::mul(n.vertices,4));
    auto* states=b.get<uint8_t>(rows); auto* dimensions=b.get<uint8_t>(rows); auto* families=b.get<uint8_t>(rows);
    auto* rp=b.get<uint64_t>(rows+1); auto* pr=b.get<uint64_t>(n.parts+1);
    auto* rc=b.get<uint64_t>(n.rings+1); auto* sources=b.get<uint64_t>(n.rings);
    ok(STUDY_CALL("wkb_submit",cugeo_geometry_cuda_cpp_wkb_decode_regions,payload,in.payload.size(),offsets,8,rows,counts,coordinates,states,
        dimensions,families,rp,pr,n.parts,rc,n.rings,n.vertices,sources,status,1,3,b.stream,&launches));
    auto* failures=b.get<cugeo_geometry_cuda_cpp_wkb_failures>(1);
    ok(STUDY_CALL("wkb_submit",cugeo_geometry_cuda_cpp_wkb_summarize_failures,payload,offsets,8,status,rows,failures,scratch,failure_bytes,b.stream,&calls));
    require(!b.read(failures,1)[0].failed_rows,"WKB decode failed");
    const auto host_families=b.read(families,rows), host_states=b.read(states,rows);
    if (areal)
        for (uint64_t i=0;i<rows;++i)
            if (host_states[i]!=CUGEO_GEOMETRY_CUDA_NULL && host_families[i]!=3 && host_families[i]!=6)
                throw Refusal("relation replay requires Polygon/MultiPolygon source rows");
    if (!coverage)
        for (const auto family : host_families)
            if (family==4 || family==5)
                throw Refusal("replay preparation refuses MultiPoint/MultiLineString input; SDK upload families are 1,2,3,6");
    for (uint64_t i=0;coverage && i<rows;++i)
        require(host_states[i]!=CUGEO_GEOMETRY_CUDA_NONEMPTY || host_families[i]==3 || host_families[i]==6,
                "coverage study requires polygonal rows");
    cugeo_geometry_cuda_rt_zones zones{coordinates,rp,pr,rc,states,families,dimensions,keys,kv,rows,n.parts,n.rings,n.vertices,
        {1,2,1,2,assurance,srid}};
    uint64_t free=0,total=0,d2d=0; check(STUDY_CALL("memory_query",cudaMemGetInfo,&free,&total));
    cugeo_geometry_cuda_rt_options options{free,4096,128};
    cugeo_geometry_cuda_rt_query_session* result=nullptr;
    const int code=STUDY_CALL("preparation",cugeo_geometry_cuda::preparation::prepare_device,&zones,&options,b.stream,nullptr,&result,&stats,&d2d,nullptr);
    if (code) throw std::runtime_error(cugeo_geometry_cuda_rt_query_error());
    return result;
}

struct Verdict {
    uint64_t vertex_lookups, cell_lookups, edge_product, ray_edges, segment_tests;
    int certificate, replay;
};

__device__ uint64_t vertices(const RegionView& z,uint64_t row) {
    return z.ring_coordinates[z.part_rings[z.row_parts[row+1]]] -
           z.ring_coordinates[z.part_rings[z.row_parts[row]]];
}

__device__ bool interior(const cugeo_geometry_cuda_prepared_view& v,uint64_t a,uint64_t b,uint64_t& lookups) {
    const auto& z=v.regions;
    const auto begin=z.ring_coordinates[z.part_rings[z.row_parts[a]]];
    const auto end=z.ring_coordinates[z.part_rings[z.row_parts[a+1]]];
    const auto box=static_cast<const Box*>(v.bounds)[b];
    for (auto i=begin;i<end;++i) {
        ++lookups;
        if (cugeo_geometry_cuda::geometry::coverage_location(v.coverage,b,box,xy(z,i,0),xy(z,i,1))==2) return true;
    }
    return false;
}

__device__ bool outside(const cugeo_geometry_cuda_prepared_view& v,uint64_t a,uint64_t b,uint64_t& lookups) {
    using namespace cugeo_geometry_cuda::geometry;
    if (!v.coverage.grids) return false;
    const auto grid=v.coverage.grids[b];
    if (!grid.gx) return false;
    const auto boxes=static_cast<const Box*>(v.bounds);
    const auto envelope=boxes[b], probe=boxes[a];
    const double xl=fmax(double(probe.xmin),double(envelope.xmin));
    const double xh=fmin(double(probe.xmax),double(envelope.xmax));
    const double yl=fmax(double(probe.ymin),double(envelope.ymin));
    const double yh=fmin(double(probe.ymax),double(envelope.ymax));
    const double txl=__dmul_rd(__dsub_rd(xl,double(envelope.xmin)),double(grid.sx));
    const double txh=__dmul_ru(__dsub_ru(xh,double(envelope.xmin)),double(grid.sx));
    const double tyl=__dmul_rd(__dsub_rd(yl,double(envelope.ymin)),double(grid.sy));
    const double tyh=__dmul_ru(__dsub_ru(yh,double(envelope.ymin)),double(grid.sy));
    if (!(txl>=0 && tyl>=0 && txh<double(grid.gx) && tyh<double(grid.gy))) return false;
    for (uint64_t j=uint64_t(tyl);j<=uint64_t(tyh);++j) {
        for (uint64_t i=uint64_t(txl);i<=uint64_t(txh);++i) {
            // Consult the sole lookup at a cell centre; require it maps back
            // to that cell, so rounding cannot substitute a neighbour's proof.
            const double x=double(envelope.xmin)+(double(i)+.5)/double(grid.sx);
            const double y=double(envelope.ymin)+(double(j)+.5)/double(grid.sy);
            ++lookups;
            if (coverage_cell(grid,envelope,x,y)!=j*grid.gx+i ||
                coverage_location(v.coverage,b,envelope,x,y)!=0) return false;
        }
    }
    return true;
}

struct Replay {
    uint64_t ray_edges,segment_tests;
    int hit,status;
};

__device__ Replay measure(const cugeo_geometry_cuda_prepared_view& view,const engine::Side& side,
    const uint8_t* in_band,const Box* shells,cugeo_geometry_cuda_region_pair_candidate pair,
    unsigned lane,coverage_study::Work* lane_work) {
    const auto tid=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    lane_work[tid]={};
    Replay result{};
    const auto& z=view.regions;
    const auto a=pair.left,c=pair.right;
    if (z.states[a]==CUGEO_GEOMETRY_CUDA_NULL || z.states[c]==CUGEO_GEOMETRY_CUDA_NULL) result.status=2;
    else if (z.states[a]==CUGEO_GEOMETRY_CUDA_EMPTY || z.states[c]==CUGEO_GEOMETRY_CUDA_EMPTY) {}
    else if (!in_band[a] || !in_band[c]) result.status=4;
    else if (cugeo_geometry_cuda::geometry::overlaps(shells[a],shells[c])) {
        auto support=engine::OrientationSupport::supported;
        result.hit=engine::intersects(side,a,side,c,lane,support,engine::Stage::whole);
        if (support!=engine::OrientationSupport::supported) result.status=5;
    }
    result.ray_edges=lane_work[tid].ray_edges;
    result.segment_tests=lane_work[tid].segment_tests;
    for (unsigned delta=16;delta;delta>>=1) {
        result.ray_edges+=__shfl_down_sync(0xffffffffu,result.ray_edges,delta);
        result.segment_tests+=__shfl_down_sync(0xffffffffu,result.segment_tests,delta);
    }
    return result;
}

__global__ void classify(cugeo_geometry_cuda_prepared_view view,engine::Topology topology,
    const uint8_t* in_band,const Box* shells,const cugeo_geometry_cuda_region_pair_candidate* pairs,
    uint64_t count,bool reversed,Verdict* out,coverage_study::Work* lane_work) {
    const unsigned lane=threadIdx.x&31;
    const auto tid=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const auto warps=uint64_t(gridDim.x)*blockDim.x/32;
    const engine::Side side{view.regions,topology,static_cast<const Box*>(view.bounds)};
    for (uint64_t p=tid/32;p<count;p+=warps) {
        auto pair=pairs[p];
        if (reversed) { const auto saved=pair.left; pair.left=pair.right; pair.right=saved; }
        Verdict v{}; v.certificate=-1;
        if (lane==0) {
            const auto a=vertices(view.regions,pair.left),b=vertices(view.regions,pair.right);
            const auto& z=view.regions;
            const auto ar=z.part_rings[z.row_parts[pair.left+1]]-z.part_rings[z.row_parts[pair.left]];
            const auto br=z.part_rings[z.row_parts[pair.right+1]]-z.part_rings[z.row_parts[pair.right]];
            v.edge_product=(a-ar)*(b-br);
            const bool left_small=a<=b;
            const auto small=left_small?pair.left:pair.right,large=left_small?pair.right:pair.left;
            if (interior(view,small,large,v.vertex_lookups)) v.certificate=1;
            else if (outside(view,small,large,v.cell_lookups) || outside(view,large,small,v.cell_lookups))
                v.certificate=0;
        }
        const auto measured=measure(view,side,in_band,shells,pair,lane,lane_work);
        const auto rays=measured.ray_edges,segments=measured.segment_tests;
        if (lane==0) {
            v.ray_edges=rays; v.segment_tests=segments;
            v.replay=measured.status==0 ? measured.hit : -1;
            out[p]=v;
        }
    }
}

__global__ void replay_pairs(cugeo_geometry_cuda_prepared_view view,engine::Topology topology,
    const uint8_t* in_band,const Box* shells,const cugeo_geometry_cuda_region_pair_candidate* pairs,
    uint64_t count,Replay* out,coverage_study::Work* lane_work) {
    const auto tid=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const unsigned lane=threadIdx.x&31;
    const auto warps=uint64_t(gridDim.x)*blockDim.x/32;
    const engine::Side side{view.regions,topology,static_cast<const Box*>(view.bounds)};
    for (uint64_t p=tid/32;p<count;p+=warps) {
        const auto result=measure(view,side,in_band,shells,pairs[p],lane,lane_work);
        if (lane==0) out[p]=result;
    }
}

struct SuppliedPair { int64_t left,right; int expected; };
std::vector<SuppliedPair> read_pairs(const char* path,bool oracle) {
    std::ifstream file(path); std::string line;
    require(bool(file),"missing supplied pairs or oracle");
    std::vector<SuppliedPair> result;
    int columns=0;
    while (std::getline(file,line)) {
        std::istringstream row(line); SuppliedPair p{}; std::string extra;
        require(bool(row>>p.left>>p.right),"invalid supplied pair identity");
        row>>std::ws;
        const bool has_answer=!row.eof();
        p.expected=-1;
        if (has_answer) require(bool(row>>p.expected) && (p.expected==0 || p.expected==1),"invalid supplied Boolean");
        require(!(row>>extra),"extra supplied pair column");
        const int n=has_answer ? 3 : 2;
        require((!columns || columns==n) && (!oracle || has_answer),"inconsistent supplied pair columns");
        columns=n; result.push_back(p);
    }
    require(file.eof() && !result.empty(),"empty or unreadable supplied pairs");
    return result;
}

int supplied_replay(const Input& input,const cugeo_geometry_cuda_prepared_view& v,const cugeo_geometry_cuda_region_pair_topology& t,
    Buffers& b,uint64_t page,const char* pairs_path,const char* oracle_path,const char* output_path) {
    auto requested=read_pairs(pairs_path,false);
    if (oracle_path) {
        require(requested[0].expected<0,"inline and separate oracles are mutually exclusive");
        const auto oracle=read_pairs(oracle_path,true);
        require(oracle.size()==requested.size(),"supplied oracle occurrence count differs");
        for (size_t i=0;i<requested.size();++i) {
            require(requested[i].left==oracle[i].left && requested[i].right==oracle[i].right,
                    "supplied oracle occurrence identity differs");
            requested[i].expected=oracle[i].expected;
        }
    }
    std::map<int64_t,uint64_t> rows;
    for (uint64_t i=0;i<input.keys.size();++i)
        require(rows.emplace(input.keys[i],i).second,"duplicate source occurrence ID");
    std::vector<cugeo_geometry_cuda_region_pair_candidate> mapped;
    for (const auto& pair : requested) {
        const auto a=rows.find(pair.left),c=rows.find(pair.right);
        require(a!=rows.end() && c!=rows.end(),"supplied pair has missing source occurrence ID");
        mapped.push_back({a->second,c->second});
    }
    const auto capacity=std::min<uint64_t>(page,mapped.size());
    auto* pairs=b.get<cugeo_geometry_cuda_region_pair_candidate>(capacity);
    auto* answers=b.get<Replay>(capacity);
    auto* flags=b.get<uint8_t>(cugeo_geometry_cuda_region_pair_flag_bytes(capacity));
    auto* control=b.get<cugeo_geometry_cuda_region_pair_control>(1);
    cugeo_geometry_cuda_region_pair_work work{};
    int device=0; cudaDeviceProp prop{}; check(cudaGetDevice(&device)); check(cudaGetDeviceProperties(&prop,device));
    const unsigned blocks=std::max(1,prop.multiProcessorCount*2);
    auto* lanes=b.get<coverage_study::Work>(uint64_t(blocks)*128);
    check(cudaMemcpyToSymbolAsync(coverage_study::lanes,&lanes,sizeof lanes,0,cudaMemcpyHostToDevice,b.stream));
    const engine::Topology topology{static_cast<const Box*>(t.blocks),static_cast<const Box*>(t.superblocks),
        static_cast<const Box*>(t.hyperblocks),t.ring_starts,static_cast<const Box*>(v.part_bounds),static_cast<const Box*>(v.part_superblocks)};
    const cugeo_geometry_cuda_region_pair_predicate predicate{CUGEO_GEOMETRY_CUDA_INTERSECTS,0,0};
    std::ofstream output(output_path); require(bool(output),"cannot open replay output");
    output<<"occurrence\tleft\tright\tintersects\treplay\treplay_ray_edges\treplay_segment_tests\treplay_status\n";
    uint64_t measured=0,graded=0;
    for (uint64_t begin=0;begin<mapped.size();begin+=capacity) {
        const auto n=std::min<uint64_t>(capacity,mapped.size()-begin);
        check(cudaMemcpyAsync(pairs,mapped.data()+begin,n*sizeof(*pairs),cudaMemcpyHostToDevice,b.stream));
        replay_pairs<<<blocks,128,0,b.stream>>>(v,topology,t.in_band,static_cast<const Box*>(t.shells),pairs,n,answers,lanes);
        check(cudaGetLastError());
        const auto result=b.read(answers,n);
        std::vector<cugeo_geometry_cuda_region_pair_candidate> accepted;
        for (uint64_t i=0;i<n;++i) if (!result[i].status) accepted.push_back(mapped[begin+i]);
        std::vector<uint8_t> exact;
        if (!accepted.empty()) {
            check(cudaMemcpyAsync(pairs,accepted.data(),accepted.size()*sizeof(*pairs),cudaMemcpyHostToDevice,b.stream));
            ok(cugeo_geometry_cuda_cpp_region_pair_reset(control,b.stream));
            ok(cugeo_geometry_cuda_cpp_region_pair_flags(&v,&t,&v,&t,predicate,pairs,accepted.size(),flags,nullptr,0,control,&work,b.stream));
            exact=b.read(flags,accepted.size());
            const auto finished=b.read(control,1)[0];
            require(!finished.error && !finished.candidate_fault,"supplied production refinement refused");
        }
        uint64_t j=0;
        for (uint64_t i=0;i<n;++i) {
            const auto& r=result[i]; const auto& p=requested[begin+i];
            if (!r.status) {
                require(r.hit==exact[j++],"supplied instrumented replay differs from production");
                if (p.expected>=0) { require(r.hit==p.expected,"supplied PostGIS oracle mismatch"); ++graded; }
                ++measured;
            }
            output<<begin+i<<'\t'<<p.left<<'\t'<<p.right<<'\t'<<(r.status ? -1 : r.hit)<<'\t'<<(r.status ? -1 : r.hit)<<'\t';
            if (r.status) output<<"-1\t-1";
            else output<<r.ray_edges<<'\t'<<r.segment_tests;
            output<<'\t'<<r.status<<'\n';
        }
    }
    output.close(); require(bool(output),"replay output write failed");
    std::cout<<"gpu="<<prop.name<<" supplied_pairs="<<requested.size()<<" measured="<<measured<<" oracle_pairs="<<graded
             <<" unknown="<<requested.size()-measured<<"\n";
    return measured==requested.size() ? 0 : 2;
}

cugeo_geometry_cuda_region_pair_topology prepare_topology(const cugeo_geometry_cuda_prepared_view& v,Buffers& b,bool relation=false) {
    cugeo_geometry_cuda_region_pair_topology t{};
    t.blocks=b.get<Box>(cugeo_geometry_cuda_cpp_region_pair_block_count(&v));
    t.superblocks=b.get<Box>(cugeo_geometry_cuda_cpp_region_pair_superblock_count(&v));
    t.hyperblocks=b.get<Box>(cugeo_geometry_cuda_cpp_region_pair_hyperblock_count(&v));
    t.ring_starts=b.get<uint32_t>((v.regions.vertices+31)/32);
    t.in_band=b.get<uint8_t>(v.regions.rows); t.shells=b.get<Box>(v.regions.rows);
    if (relation) {
        t.ring_sides=b.get<uint8_t>(v.regions.rings);
        t.chunk_lowest=b.get<uint64_t>(cugeo_geometry_cuda_cpp_region_pair_chunk_count(&v));
        t.lone_segments=b.get<uint32_t>(cugeo_geometry_cuda_cpp_region_pair_block_count(&v));
        t.lone_stopped=b.get<uint8_t>(v.regions.rows+1);
    }
    cugeo_geometry_cuda_region_pair_work work{};
    ok(STUDY_CALL("topology_submit",cugeo_geometry_cuda_cpp_region_pair_topology,&v,&t,&work,b.stream));
    return t;
}

#include "point_replay.cuh"
#include "relate_replay.cuh"

uint64_t natural_argument(const char* value) {
    const std::string text(value);
    require(!text.empty() && std::all_of(text.begin(),text.end(),[](char c) { return c>='0' && c<='9'; }),
            "expected unsigned integer argument");
    return std::stoull(text);
}

int probe_run(int argc,char** argv) {
    try {
        int32_t srid=0;
        uint32_t operation=CUGEO_GEOMETRY_CUDA_INTERSECTS;
        bool point_predicate=false,relate_predicate=false;
        uint64_t left_rows=0;
        uint32_t assurance=CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
        const char* batch_path=nullptr;
        while (argc>=3 && (std::string(argv[1])=="--srid" || std::string(argv[1])=="--point-predicate" ||
               std::string(argv[1])=="--relate-predicate" || std::string(argv[1])=="--left-rows" ||
               std::string(argv[1])=="--relate-batches" || std::string(argv[1])=="--assurance")) {
            if (std::string(argv[1])=="--srid") {
                const auto value=natural_argument(argv[2]);
                require(value<=INT32_MAX,"invalid declared SRID");
                srid=static_cast<int32_t>(value);
            } else if (std::string(argv[1])=="--left-rows") {
                left_rows=natural_argument(argv[2]); require(left_rows>0,"left source split must be positive");
            } else if (std::string(argv[1])=="--relate-batches") {
                batch_path=argv[2];
            } else if (std::string(argv[1])=="--assurance") {
                const std::string name(argv[2]);
                require(name=="valid" || name=="unchecked","unknown relation assurance");
                assurance=name=="valid" ? CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID : CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;
            } else if (std::string(argv[1])=="--relate-predicate") {
                const std::string name(argv[2]);
                require(name=="within" || name=="contains" || name=="covers" || name=="coveredby" || name=="touches",
                        "unknown areal relation predicate");
                operation=name=="within" ? CUGEO_GEOMETRY_CUDA_WITHIN : name=="contains" ? CUGEO_GEOMETRY_CUDA_CONTAINS :
                    name=="covers" ? CUGEO_GEOMETRY_CUDA_COVERS : name=="coveredby" ? CUGEO_GEOMETRY_CUDA_COVERED_BY : CUGEO_GEOMETRY_CUDA_TOUCHES;
                relate_predicate=true;
            } else {
                const std::string name(argv[2]);
                require(name=="intersects" || name=="within" || name=="coveredby" || name=="touches",
                        "unknown Point predicate");
                operation=name=="within" ? CUGEO_GEOMETRY_CUDA_WITHIN : name=="coveredby" ? CUGEO_GEOMETRY_CUDA_COVERED_BY :
                    name=="touches" ? CUGEO_GEOMETRY_CUDA_TOUCHES : CUGEO_GEOMETRY_CUDA_INTERSECTS;
                point_predicate=true;
            }
            argc-=2; argv+=2;
        }
        require(argc>=5 && argc<=8,"usage: probe ROWS.tsv OUTPUT.tsv lt|lt-swapped PAGE_ROWS [ORACLE.tsv [--require-paths]]; or ROWS.tsv OUTPUT.tsv replay PAGE_ROWS SUPPLIED.tsv [ORACLE.tsv]; or --relate-predicate PREDICATE ROWS.tsv OUTPUT.tsv relate-replay PAGE_ROWS PAIRS.tsv INTERSECTS.tsv PREDICATE.tsv");
        const Input input(argv[1]); const std::string relation(argv[3]);
        if (relation=="relate-replay") {
            require(argc==8 && relate_predicate && !point_predicate,"relate-replay requires predicate, pairs and two separate oracles");
            Stream stream; Buffers b(stream.value);
            return relate_study::replay(input,b,left_rows,natural_argument(argv[4]),srid,operation,assurance,
                argv[5],argv[6],argv[7],batch_path,argv[2]);
        }
        require(!relate_predicate && !left_rows && !batch_path && assurance==CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID,
                "relation options require relate-replay mode");
        require(argc<=7,"extra arguments");
        if (relation=="point-replay") {
            require(argc==7,"point-replay requires pair oracle and POINT_ROWS split");
            Stream stream; Buffers b(stream.value);
            return point_replay(input,b,natural_argument(argv[6]),natural_argument(argv[4]),srid,operation,argv[5],argv[2]);
        }
        require(!point_predicate,"Point predicate requires point-replay mode");
        const bool replay=relation=="replay";
        require(replay || relation=="lt" || relation=="lt-swapped","unknown key relation");
        require(!replay || argc>=6,"replay requires supplied pairs");
        require(replay || argc!=7 || std::string(argv[6])=="--require-paths","unknown oracle option");
        const auto page=natural_argument(argv[4]); require(page>0,"page must be positive");
        Stream stream; Buffers b(stream.value); cugeo_geometry_cuda_rt_query_stats stats{};
        std::unique_ptr<cugeo_geometry_cuda_rt_query_session,decltype(&cugeo_geometry_cuda_rt_release_zones)> session(prepare(input,b,stats,!replay,srid),cugeo_geometry_cuda_rt_release_zones);
        cugeo_geometry_cuda_prepared_view v{}; v.struct_size=sizeof(v); v.abi_version=1;
        require(!cugeo_geometry_cuda_cpp_get_prepared_view(session.get(),&v),"missing prepared view");
        const auto t=prepare_topology(v,b);
        cugeo_geometry_cuda_region_pair_work work{};
        if (replay) return supplied_replay(input,v,t,b,page,argv[5],argc==7 ? argv[6] : nullptr,argv[2]);
        auto* control=b.get<cugeo_geometry_cuda_region_pair_control>(1);
        ok(cugeo_geometry_cuda_cpp_region_pair_reset(control,b.stream));
        const auto rows=v.regions.rows;
        auto* offsets=b.get<uint64_t>(rows+1); check(cudaMemsetAsync(offsets,0,8,b.stream));
        const auto key=CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_STRICT_ASCENDING;
        const cugeo_geometry_cuda_region_pair_predicate predicate{CUGEO_GEOMETRY_CUDA_INTERSECTS,0,0};
        size_t scratch_bytes=0;
        ok(cugeo_geometry_cuda_cpp_region_pair_count(&v,&t,&v,&t,0,rows,key,predicate,offsets,nullptr,&scratch_bytes,control,&work,b.stream));
        auto* scratch=b.get<uint8_t>(scratch_bytes);
        ok(cugeo_geometry_cuda_cpp_region_pair_count(&v,&t,&v,&t,0,rows,key,predicate,offsets,scratch,&scratch_bytes,control,&work,b.stream));
        const auto counts=b.read(control,1)[0];
        uint64_t coverage_cells=0,coverage_words=0;
        if (v.coverage.grids) {
            for (const auto& grid : b.read(v.coverage.grids,rows)) {
                const auto cells=uint64_t(grid.gx)*grid.gy;
                coverage_cells+=cells;
                if (cells) coverage_words=std::max(coverage_words,uint64_t(grid.word)+(cells+15)/16);
            }
        }
        const auto capacity=std::max<uint64_t>(page,counts.widest_row);
        auto* pairs=b.get<cugeo_geometry_cuda_region_pair_candidate>(capacity);
        auto* flags=b.get<uint8_t>(cugeo_geometry_cuda_region_pair_flag_bytes(capacity));
        auto* verdicts=b.get<Verdict>(capacity);
        int device=0; cudaDeviceProp prop{}; check(cudaGetDevice(&device)); check(cudaGetDeviceProperties(&prop,device));
        const unsigned blocks=argc==7 ? 1 : std::max(1,prop.multiProcessorCount*2);
        auto* lanes=b.get<coverage_study::Work>(uint64_t(blocks)*128);
        check(cudaMemcpyToSymbolAsync(coverage_study::lanes,&lanes,sizeof lanes,0,cudaMemcpyHostToDevice,b.stream));
        const engine::Topology topology{static_cast<const Box*>(t.blocks),static_cast<const Box*>(t.superblocks),
            static_cast<const Box*>(t.hyperblocks),t.ring_starts,static_cast<const Box*>(v.part_bounds),static_cast<const Box*>(v.part_superblocks)};
        std::map<std::pair<uint64_t,uint64_t>,int> oracle;
        if (argc>=6) {
            std::ifstream file(argv[5]); std::string line;
            require(bool(file),"missing oracle");
            while (std::getline(file,line)) {
                std::istringstream row(line); uint64_t l,r; int hit; std::string extra;
                require(bool(row>>l>>r>>hit) && !(row>>extra) && l<rows && r<rows &&
                        (hit==0 || hit==1) && oracle.emplace(std::make_pair(l,r),hit).second,"invalid oracle row");
            }
            require(file.eof() && !oracle.empty(),"empty or malformed oracle");
        }
        std::ofstream output(argv[2]); require(bool(output),"cannot open pair output");
        output<<"left\tright\tcertificate\tintersects\tvertex_lookups\tcell_lookups\tedge_product_estimate\treplay_ray_edges\treplay_segment_tests\treplay\n";
        uint64_t total=0,decided=0,true_certificates=0,false_certificates=0,ray_work=0,segment_work=0;
        bool wrapped=false;
        for (uint64_t begin=0;begin<rows;) {
            ok(cugeo_geometry_cuda_cpp_region_pair_plan(offsets,rows,begin,capacity,control,b.stream));
            const auto batch=b.read(control,1)[0]; require(batch.batch_end>begin,"candidate plan made no progress");
            const auto n=batch.batch_candidates;
            if (n) {
                wrapped=wrapped || n>uint64_t(blocks)*4;
                ok(cugeo_geometry_cuda_cpp_region_pair_fill(&v,&t,&v,&t,0,begin,batch.batch_end,key,predicate,offsets,pairs,control,b.stream));
                ok(cugeo_geometry_cuda_cpp_region_pair_flags(&v,&t,&v,&t,predicate,pairs,n,flags,nullptr,0,control,&work,b.stream));
                classify<<<blocks,128,0,b.stream>>>(v,topology,t.in_band,static_cast<const Box*>(t.shells),pairs,n,
                                                   relation=="lt-swapped",verdicts,lanes);
                check(cudaGetLastError());
                const auto h=b.read(pairs,n); const auto f=b.read(flags,n); const auto answers=b.read(verdicts,n);
                const auto finished=b.read(control,1)[0];
                require(!finished.error && !finished.candidate_fault,"refinement or enumeration refused");
                for (uint64_t i=0;i<n;++i) {
                    const auto a=h[i].left,c=h[i].right; const auto& d=answers[i];
                    require(d.replay<0 || d.replay==f[i],"instrumented replay differs from production");
                    require(d.certificate<0 || d.certificate==f[i],"certificate differs from exact refinement");
                    if (argc>=6) {
                        auto it=oracle.find({a,c});
                        require(it!=oracle.end() && it->second==f[i] && (d.certificate<0 || d.certificate==it->second),"PostGIS oracle mismatch");
                        oracle.erase(it);
                    }
                    output<<a<<'\t'<<c<<'\t'<<d.certificate<<'\t'<<unsigned(f[i])<<'\t'<<d.vertex_lookups<<'\t'<<d.cell_lookups
                        <<'\t'<<d.edge_product<<'\t'<<d.ray_edges<<'\t'<<d.segment_tests<<'\t'<<d.replay<<'\n';
                    ++total; decided+=d.certificate>=0;
                    true_certificates+=d.certificate==1; false_certificates+=d.certificate==0;
                    ray_work+=d.ray_edges; segment_work+=d.segment_tests;
                }
            }
            begin=batch.batch_end;
        }
        require(total && total==counts.total_candidates,"empty or incomplete candidate enumeration");
        require(argc<6 || oracle.empty(),"oracle pairs were not enumerated");
        require(argc!=7 || (wrapped && true_certificates && false_certificates && ray_work && segment_work),
                "smoke oracle did not exercise both certificates and refinement counters");
        output.close(); require(bool(output),"pair output write failed");
        std::cout<<"gpu="<<prop.name<<" rows="<<rows<<" refined_pairs="<<total<<" decided="<<decided
                 <<" coverage_rows="<<session->coverage_rows<<" coverage_cells="<<coverage_cells
                 <<" coverage_logical_bytes="<<(v.coverage.grids ? rows*sizeof(cugeo_geometry_cuda::geometry::CoverageGrid)+coverage_words*4 : 0)
                 <<" retained_bytes="<<stats.retained_bytes<<"\n";
        return 0;
    } catch (const Refusal& e) { std::cerr<<e.what()<<'\n'; return 2; }
      catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}

// `--serve` answers one request per stdin line: tab-separated arguments of one run. The reply is one line,
// the status probe_run returns, a tab and the run's single stdout line. The process initializes CUDA once;
// stderr is shared and each request builds its own stream and buffers.
int serve() {
    std::string line;
    while (std::getline(std::cin,line)) {
        std::vector<std::string> words{"probe"};
        for (size_t begin=0,end;;begin=end+1) {
            end=line.find('\t',begin);
            words.push_back(line.substr(begin,end==std::string::npos ? end : end-begin));
            if (end==std::string::npos) break;
        }
        std::vector<char*> arguments;
        for (auto& word:words) arguments.push_back(word.data());
        std::ostringstream captured;
        auto* const console=std::cout.rdbuf(captured.rdbuf());
        const int status=probe_run(int(arguments.size()),arguments.data());
        std::cout.rdbuf(console);
        auto text=captured.str();
        if (!text.empty() && text.back()=='\n') text.pop_back();
        if (text.find('\n')!=std::string::npos) { std::cerr<<"request wrote more than one stdout line\n"; return 1; }
        std::cout<<status<<'\t'<<text<<'\n'<<std::flush;
    }
    return 0;
}

int main(int argc,char** argv) { return argc==2 && std::string(argv[1])=="--serve" ? serve() : probe_run(argc,argv); }

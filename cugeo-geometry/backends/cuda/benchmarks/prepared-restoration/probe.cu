// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Measures exact prepared-index restoration against read/decode/rebuild of the
// same immutable source (README.md in this directory). Commands:
//   fixture DIR REGIONS POINTS  source tables, owner record and artifacts
//   check DIR                   result rows of every path and domain, rejections
//   sample DIR PATH CACHE N     one process: its first open, then N-1 later ones
//   bench DIR ROUNDS N CACHES   interleaved fresh `sample` processes and medians
//   smoke DIR                   fixture 400 3000, then check
//   benchmark DIR REGIONS POINTS ROUNDS N CACHES
//                               fixture, then bench, with the whole output kept
//                               by ctest (CTEST_FULL_OUTPUT)
#include "runtime/query_internal.h"
#include "preparation/device_input.h"
#include "preparation/group_order.h"
#include "preparation/xy_projection.cuh"
#include <chrono>
#include <map>
#include <memory>
#include <string>
using cugeo_geometry_cuda::geometry::Box;
using cugeo_geometry_cuda::geometry::EdgeBounds;
using cugeo_geometry_cuda::geometry::edge_block_size;
using cugeo_geometry_cuda::runtime::point_region_y_minimum_part_edges;
using cugeo_geometry_cuda::runtime::power2;
using cugeo_geometry_cuda::runtime::reserve;
using sx::Failure;
using sx::add;
using sx::check;
using sx::layout_bytes;
using sx::mul;
using Clock=std::chrono::steady_clock;
static double elapsed(Clock::time_point t) { return std::chrono::duration<double,std::milli>(Clock::now()-t).count(); }
#include "cugeo/geometry/cuda/api.h"
#include "io/wkb_decode.h"
#include "restoration.cuh"
#include <algorithm>
#include <cmath>
#include <functional>
#include <set>
#include <cstdio>
#include <fcntl.h>
#include <iostream>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

namespace probe {
using restoration::Digest; using restoration::host_digest; using restoration::mix;
[[noreturn]] void fail(const std::string& why) { throw std::runtime_error(why); }
void expect(bool ok,const std::string& why) { if (!ok) fail("expectation failed: "+why); }

// Little-endian ISO WKB rows with an Arrow validity bitmap.
struct Wkb {
    std::vector<uint8_t> bytes,validity; std::vector<int32_t> offsets{0}; uint64_t rows=0,nulls=0;
    template<class T> void put(T v) { const auto* p=reinterpret_cast<const uint8_t*>(&v); bytes.insert(bytes.end(),p,p+sizeof v); }
    void end(bool present) {
        if (rows%8==0) validity.push_back(0);
        if (present) validity[rows/8]|=uint8_t(1u<<(rows%8)); else ++nulls;
        ++rows; offsets.push_back(int32_t(bytes.size()));
        if (bytes.size()>uint64_t(INT32_MAX)) fail("fixture exceeds int32 Binary offsets");
    }
    void header(uint32_t type) { put<uint8_t>(1); put<uint32_t>(type); }
    void ring(const std::vector<double>& xy) {
        put<uint32_t>(uint32_t(xy.size()/2+1)); for (auto v : xy) put(v); put(xy[0]); put(xy[1]);
    }
};
double unit(uint64_t seed) { return double(mix(seed)>>11)*0x1.0p-53; }
std::vector<double> star(double cx,double cy,double outer,double inner,unsigned vertices,uint64_t seed) {
    std::vector<double> xy;
    for (unsigned k=0;k<vertices;++k) {
        const double angle=2*M_PI*(k+0.3*unit(seed+k))/vertices,r=(k%2 ? inner : outer)*(0.85+0.15*unit(seed+97*k));
        xy.push_back(cx+r*std::cos(angle)); xy.push_back(cy+r*std::sin(angle));
    }
    return xy;
}
std::vector<double> square(double cx,double cy,double half,bool clockwise) {
    std::vector<double> xy{cx-half,cy-half,cx+half,cy-half,cx+half,cy+half,cx-half,cy+half};
    if (clockwise) { std::swap(xy[2],xy[6]); std::swap(xy[3],xy[7]); }
    return xy;
}

// Regions: irregular star polygons on a jittered grid with overlapping
// neighbours (one of 400 vertices per 1009 rows), squares with holes,
// two-part MultiPolygons, NULL and EMPTY rows, duplicated rows; keys signed,
// NULL or duplicated.
void regions(uint64_t count,Wkb& wkb,std::vector<int64_t>& keys,std::vector<uint8_t>& key_valid,std::vector<double>& anchors) {
    const auto side=uint64_t(std::ceil(std::sqrt(double(count))));
    std::vector<uint8_t> previous; bool previous_present=false;
    for (uint64_t i=0;i<count;++i) {
        const double cx=10.0*double(i%side)+1.37*unit(3*i),cy=10.0*double(i/side)+1.37*unit(3*i+1);
        const auto start=wkb.bytes.size();
        bool present=true;
        if (i%97==0) present=false;
        else if (i%13==4) { present=previous_present; wkb.bytes.insert(wkb.bytes.end(),previous.begin(),previous.end()); }
        else if (i%89==1) { wkb.header(3); wkb.put<uint32_t>(0); }
        else if (i%7==2) { wkb.header(3); wkb.put<uint32_t>(2); wkb.ring(square(cx,cy,6.5,false)); wkb.ring(square(cx,cy,2.25,true)); }
        else if (i%11==3) {
            wkb.header(6); wkb.put<uint32_t>(2);
            for (int part=0;part<2;++part) { wkb.header(3); wkb.put<uint32_t>(1); wkb.ring(star(cx+(part ? 3.5 : -3.5),cy,3.0,1.2,6+unsigned(i%9),i*7+part)); }
        } else {
            const auto xy=star(cx,cy,6.0+3.0*unit(5*i),2.0+2.0*unit(5*i+1),i%1009==6 ? 400 : 5+unsigned(mix(i)%36),i);
            wkb.header(3); wkb.put<uint32_t>(1); wkb.ring(xy); anchors.push_back(xy[0]); anchors.push_back(xy[1]);
        }
        wkb.end(present); previous.assign(wkb.bytes.begin()+start,wkb.bytes.end()); previous_present=present;
        if (i%13==4) { keys.push_back(keys.back()); key_valid.push_back(key_valid.back()); continue; }
        keys.push_back(i%31==5 ? 0 : i%2 ? 3*int64_t(i) : -3*int64_t(i)); key_valid.push_back(i%31!=5);
    }
}
// Points: uniform over the region extent, polygon vertices, repeats of the
// last nonempty point, NULL and EMPTY.
void points(uint64_t count,uint64_t region_count,const std::vector<double>& anchors,Wkb& wkb) {
    const double extent=10.0*std::ceil(std::sqrt(double(region_count)))+10.0;
    double x=0,y=0;
    for (uint64_t j=0;j<count;++j) {
        if (j%101==0) { wkb.end(false); continue; }
        wkb.header(1);
        if (j%103==1) { wkb.put(double(NAN)); wkb.put(double(NAN)); wkb.end(true); continue; }
        if (j%17==2 && j) {}
        else if (j%29==3 && !anchors.empty()) { const auto k=mix(j)%(anchors.size()/2); x=anchors[2*k]; y=anchors[2*k+1]; }
        else { x=-10+extent*unit(7*j); y=-10+extent*unit(7*j+1); }
        wkb.put(x); wkb.put(y); wkb.end(true);
    }
}

// Pinned host staging, grown on demand; files land at 4 KiB boundaries.
struct Staging {
    uint8_t* data=nullptr; uint64_t capacity=0; double allocate_ms=0;
    ~Staging() { if (data) cudaFreeHost(data); }
    void ensure(uint64_t bytes) {
        if (bytes<=capacity) return;
        const auto begin=Clock::now();
        if (data) check(cudaFreeHost(data));
        data=nullptr; capacity=0;
        check(cudaHostAlloc(reinterpret_cast<void**>(&data),bytes,cudaHostAllocDefault)); capacity=bytes;
        allocate_ms+=elapsed(begin);
    }
};
struct Span { const uint8_t* data; uint64_t size; };
uint64_t file_bytes(const std::string& path) { struct stat s{}; if (stat(path.c_str(),&s)) fail("missing "+path); return uint64_t(s.st_size); }
// Resident page cache pages of `path`, from mincore over a read-only mapping.
uint64_t resident_pages(const std::string& path) {
    const auto size=file_bytes(path); if (!size) return 0;
    const int fd=open(path.c_str(),O_RDONLY); if (fd<0) fail("open "+path);
    void* map=mmap(nullptr,size,PROT_READ,MAP_SHARED,fd,0); close(fd);
    if (map==MAP_FAILED) fail("mmap "+path);
    const auto page=uint64_t(sysconf(_SC_PAGESIZE)); std::vector<unsigned char> resident((size+page-1)/page);
    const int status=mincore(map,size,resident.data()); munmap(map,size);
    if (status) fail("mincore "+path);
    uint64_t count=0; for (auto r : resident) count+=r&1;
    return count;
}
// Cold: write back and drop the file's cached pages; warm: read it once.
// Returns the pages still or already resident, which the caller checks.
// DONTNEED skips a page another task holds at that instant, so a drop that
// leaves pages resident is retried a bounded number of times.
uint64_t set_cache(const std::string& path,bool cold) {
    const int fd=open(path.c_str(),O_RDONLY); if (fd<0) fail("open "+path);
    uint64_t resident=0;
    if (cold) {
        fdatasync(fd);
        for (int attempt=0;attempt<4 && (attempt==0 || resident);++attempt) {
            posix_fadvise(fd,0,0,POSIX_FADV_DONTNEED); resident=resident_pages(path);
        }
    } else {
        std::vector<char> block(1<<20); while (read(fd,block.data(),block.size())>0) {}
        resident=resident_pages(path);
    }
    close(fd);
    return resident;
}
std::vector<Span> read_files(const std::vector<std::string>& paths,Staging& staging,uint64_t tail,uint64_t* total) {
    std::vector<uint64_t> sizes; uint64_t bytes=0;
    for (auto& p : paths) { sizes.push_back(file_bytes(p)); bytes+=(sizes.back()+4095)/4096*4096; }
    staging.ensure(bytes+tail); *total=0;
    std::vector<Span> spans; uint64_t at=0;
    for (size_t i=0;i<paths.size();++i) {
        const int fd=open(paths[i].c_str(),O_RDONLY); if (fd<0) fail("open "+paths[i]);
        uint64_t done=0;
        while (done<sizes[i]) {
            const auto n=read(fd,staging.data+at+done,std::min<uint64_t>(sizes[i]-done,64ull<<20));
            if (n<=0) { close(fd); fail("read "+paths[i]); }
            done+=uint64_t(n);
        }
        close(fd); spans.push_back({staging.data+at,sizes[i]}); at+=(sizes[i]+4095)/4096*4096; *total+=sizes[i];
    }
    return spans;
}
const std::vector<std::string> kIndexSections{"bounds","tree","order","group_keys","group_valid","codes","edges",
    "edge_superblocks","part_bounds","part_superblocks","coverage_grids","coverage_cells"};
const std::vector<std::string> kGeometrySections{"coordinates","row_parts","part_rings","ring_coordinates","states",
    "families","dimensions","ids","id_valid"};
std::vector<std::string> artifact_files(const std::string& dir) {
    std::vector<std::string> files{dir+"/binding.arrow"};
    auto add=[&](const std::vector<std::string>& names) {
        for (auto& n : names) if (access((dir+"/"+n+".arrow").c_str(),R_OK)==0) files.push_back(dir+"/"+n+".arrow");
    };
    add(kIndexSections); if (dir.size()>6 && dir.substr(dir.size()-6)=="/image") add(kGeometrySections);
    return files;
}
// Malformed Arrow bytes are corrupt artifacts: code 1.
template<class F> auto parsed(F f) { try { return f(); } catch (const ipc::Malformed& e) { throw Failure(1,e.what()); } }
restoration::Artifact parse_artifact(const std::vector<std::string>& files,const std::vector<Span>& spans) {
    return parsed([&] {
        restoration::Artifact a; a.binding=restoration::parse_binding(spans[0].data,spans[0].size);
        for (size_t i=1;i<files.size();++i) {
            auto columns=ipc::read(spans[i].data,spans[i].size);
            if (columns.size()!=1) throw Failure(1,"section file must hold one column");
            a.columns[columns[0].name]=columns[0];
        }
        return a;
    });
}

// One ordered row domain of the immutable source: all rows, or a selection.
struct Domain { std::string name; std::vector<uint32_t> rows; bool all=true; };
std::vector<Domain> domains(uint64_t count) {
    Domain full{"full"},reordered{"reordered",{},false},selected{"selected",{},false};
    for (uint64_t r=count;r-->0;) reordered.rows.push_back(uint32_t(r));
    for (uint64_t r=0;r<count;++r) if (r%3!=1) selected.rows.push_back(uint32_t(r));
    std::stable_sort(selected.rows.begin(),selected.rows.end(),[](uint32_t x,uint32_t y) { return mix(x)<mix(y); });
    return {full,reordered,selected};
}
cugeo_geometry_cuda_rt_identity identity(const Digest& source,const Domain& domain) {
    const auto selection=domain.all ? Digest{} : host_digest(domain.rows.data(),domain.rows.size()*4,0x726f7773ull);
    return {source.a^mix(selection.a),source.b^mix(selection.b^1),0,0,0,0};
}
// Host view of the source table in one domain; gathered when selected.
struct Source {
    const uint8_t* payload; uint64_t payload_bytes,rows; const int32_t* offsets; const uint8_t* validity;
    const int64_t* keys; std::vector<uint8_t> key_valid;
    std::vector<uint8_t> gathered_payload,gathered_validity; std::vector<int32_t> gathered_offsets; std::vector<int64_t> gathered_keys;
};
Source source_of(const Span& file,const Domain& domain) {
    const auto columns=parsed([&] { return ipc::read(file.data,file.size); });
    if (columns.size()!=2 || columns[0].name!="key" || !(columns[0].type==restoration::I64) || columns[1].name!="geometry" ||
        columns[1].type.kind!=ipc::Binary) fail("regions table schema mismatch");
    auto& key=columns[0]; auto& geometry=columns[1];
    auto bit=[](const uint8_t* bits,uint64_t r) { return !bits || ((bits[r/8]>>(r%8))&1); };
    Source s{static_cast<const uint8_t*>(geometry.values),geometry.value_bytes,geometry.length,geometry.offsets,geometry.validity,
             static_cast<const int64_t*>(key.values),{}};
    if (domain.all) {
        s.key_valid.resize(s.rows); for (uint64_t r=0;r<s.rows;++r) s.key_valid[r]=bit(key.validity,r);
        return s;
    }
    s.gathered_offsets.push_back(0); s.gathered_validity.assign((domain.rows.size()+7)/8,0);
    for (size_t i=0;i<domain.rows.size();++i) {
        const auto r=domain.rows[i];
        s.gathered_payload.insert(s.gathered_payload.end(),s.payload+s.offsets[r],s.payload+s.offsets[r+1]);
        s.gathered_offsets.push_back(int32_t(s.gathered_payload.size()));
        if (bit(geometry.validity,r)) s.gathered_validity[i/8]|=uint8_t(1u<<(i%8));
        s.gathered_keys.push_back(s.keys[r]); s.key_valid.push_back(bit(key.validity,r));
    }
    s.payload=s.gathered_payload.data(); s.payload_bytes=s.gathered_payload.size(); s.rows=domain.rows.size();
    s.offsets=s.gathered_offsets.data(); s.validity=s.gathered_validity.data(); s.keys=s.gathered_keys.data();
    return s;
}

uint64_t free_bytes() { size_t free=0,total=0; check(cudaMemGetInfo(&free,&total)); return free; }
// The production WKB decoder (src/io/wkb_decode.h) over the uploaded source,
// in the provider's call order; keys and their validity uploaded beside it.
struct Uploaded { sx::DeviceArena input,scratch,output; restoration::Decoded decoded; double upload=0,decode=0; uint64_t bytes() const {
    return input.physical_bytes()+scratch.physical_bytes()+output.physical_bytes(); } };
void decode(const Source& s,Staging& staging,uint64_t tail_at,cudaStream_t stream,Uploaded& u) {
    auto begin=Clock::now();
    const auto rows=s.rows,validity_bytes=s.validity ? (rows+7)/8 : 0;
    reserve(u.input,layout_bytes({s.payload_bytes,mul(rows+1,4),validity_bytes,mul(rows,8),rows}),free_bytes());
    auto* payload=u.input.allocate<uint8_t>(s.payload_bytes); auto* offsets=u.input.allocate<int32_t>(rows+1);
    auto* validity=u.input.allocate<uint8_t>(validity_bytes); auto* keys=u.input.allocate<int64_t>(rows); auto* key_valid=u.input.allocate<uint8_t>(rows);
    std::memcpy(staging.data+tail_at,s.key_valid.data(),rows);
    auto h2d=[&](void* to,const void* from,uint64_t bytes) { if (bytes) check(cudaMemcpyAsync(to,from,bytes,cudaMemcpyHostToDevice,stream)); };
    h2d(payload,s.payload,s.payload_bytes); h2d(offsets,s.offsets,mul(rows+1,4)); h2d(validity,s.validity,validity_bytes);
    h2d(keys,s.keys,mul(rows,8)); h2d(key_valid,staging.data+tail_at,rows);
    check(cudaStreamSynchronize(stream)); u.upload=elapsed(begin); begin=Clock::now();
    uint64_t scan_bytes=0,reduce_bytes=0,launches=0,calls=0;
    auto ok=[](int status,const char* what) { if (status) fail(what); };
    ok(cugeo_geometry_cuda_cpp_wkb_scan_scratch(rows+1,&scan_bytes,stream),"WKB scan scratch");
    ok(cugeo_geometry_cuda_cpp_wkb_failure_scratch(rows,&reduce_bytes,stream),"WKB failure scratch");
    reserve(u.scratch,layout_bytes({mul(rows+1,sizeof(cugeo_geometry_cuda_cpp_wkb_counts))+sizeof(cugeo_geometry_cuda_cpp_wkb_status),scan_bytes,
        sizeof(cugeo_geometry_cuda_cpp_wkb_failures),reduce_bytes,rows}),free_bytes());
    auto* counts=u.scratch.allocate<uint8_t>(mul(rows+1,sizeof(cugeo_geometry_cuda_cpp_wkb_counts))+sizeof(cugeo_geometry_cuda_cpp_wkb_status));
    auto* scan=u.scratch.allocate<uint8_t>(scan_bytes); auto* failures=u.scratch.allocate<cugeo_geometry_cuda_cpp_wkb_failures>(1);
    auto* reduce=u.scratch.allocate<uint8_t>(reduce_bytes); auto* row_status=u.scratch.allocate<uint8_t>(rows);
    auto* count_rows=reinterpret_cast<cugeo_geometry_cuda_cpp_wkb_counts*>(counts);
    auto* status=reinterpret_cast<cugeo_geometry_cuda_cpp_wkb_status*>(counts+mul(rows+1,sizeof(cugeo_geometry_cuda_cpp_wkb_counts)));
    ok(cugeo_geometry_cuda_cpp_wkb_status_init(status,stream,&launches),"WKB status init");
    ok(cugeo_geometry_cuda_cpp_wkb_scan_rows(payload,s.payload_bytes,offsets,4,s.validity ? validity : nullptr,0,rows,CUGEO_GEOMETRY_CUDA_REGION,0,0,
        count_rows,status,row_status,nullptr,stream,&launches),"WKB structural scan");
    ok(cugeo_geometry_cuda_cpp_wkb_exclusive_scan(count_rows,rows+1,scan,scan_bytes,stream,&calls),"WKB prefix scan");
    cugeo_geometry_cuda_cpp_wkb_counts totals{};
    check(cudaMemcpyAsync(&totals,count_rows+rows,sizeof totals,cudaMemcpyDeviceToHost,stream)); check(cudaStreamSynchronize(stream));
    reserve(u.output,layout_bytes({mul(totals.vertices,32),rows,rows,rows,mul(rows+1,8),mul(totals.parts+1,8),mul(totals.rings+1,8),mul(totals.rings,8)}),free_bytes());
    auto& d=u.decoded; d.rows=rows; d.parts=totals.parts; d.rings=totals.rings; d.vertices=totals.vertices;
    auto* coordinates=u.output.allocate<double>(mul(totals.vertices,4)); auto* states=u.output.allocate<uint8_t>(rows);
    auto* dimensions=u.output.allocate<uint8_t>(rows); auto* families=u.output.allocate<uint8_t>(rows);
    auto* row_parts=u.output.allocate<uint64_t>(rows+1); auto* part_rings=u.output.allocate<uint64_t>(totals.parts+1);
    auto* ring_coordinates=u.output.allocate<uint64_t>(totals.rings+1); auto* ring_sources=u.output.allocate<uint64_t>(totals.rings);
    ok(cugeo_geometry_cuda_cpp_wkb_decode_regions(payload,s.payload_bytes,offsets,4,rows,count_rows,coordinates,states,dimensions,families,
        row_parts,part_rings,totals.parts,ring_coordinates,totals.rings,totals.vertices,ring_sources,row_status,0,3,stream,&launches),"WKB decode");
    ok(cugeo_geometry_cuda_cpp_wkb_summarize_failures(payload,offsets,4,row_status,rows,failures,reduce,reduce_bytes,stream,&calls),"WKB failure summary");
    cugeo_geometry_cuda_cpp_wkb_failures failed{};
    check(cudaMemcpyAsync(&failed,failures,sizeof failed,cudaMemcpyDeviceToHost,stream)); check(cudaStreamSynchronize(stream));
    if (failed.failed_rows) fail("source WKB rows failed to decode");
    d.coordinates=coordinates; d.row_parts=row_parts; d.part_rings=part_rings; d.ring_coordinates=ring_coordinates;
    d.states=states; d.families=families; d.dimensions=dimensions; d.ids=keys; d.id_valid=key_valid;
    u.decode=elapsed(begin);
}
// The provider's preparation of decoded geometry (cuda_cpp.cpp index_prepare):
// host key sampling, then the private device-input preparation.
cugeo_geometry_cuda_rt_query_session* rebuild(const restoration::Decoded& d,const Source& s,const cugeo_geometry_cuda_rt_identity& id,cudaStream_t stream,cugeo_geometry_cuda_rt_query_stats& stats) {
    bool increasing=true;
    for (uint64_t i=0;i<std::min<uint64_t>(s.rows,cugeo_geometry_cuda_group_dictionary::sample_rows) && increasing;++i)
        increasing=cugeo_geometry_cuda::preparation::increasing_key(s.keys,s.key_valid.data(),i);
    const bool sample=s.rows>=cugeo_geometry_cuda_group_dictionary::minimum_rows;
    const auto dictionary=sample ? cugeo_geometry_cuda_group_dictionary::sample(s.keys,s.key_valid.data(),s.rows) : cugeo_geometry_cuda_group_dictionary::Dictionary{};
    const cugeo_geometry_cuda_rt_zones zones{d.coordinates,d.row_parts,d.part_rings,d.ring_coordinates,d.states,d.families,d.dimensions,d.ids,d.id_valid,
                         d.rows,d.parts,d.rings,d.vertices,id};
    const cugeo_geometry_cuda_rt_options options{free_bytes(),4096,128};
    cugeo_geometry_cuda_rt_query_session* session=nullptr; uint64_t d2d=0;
    const auto status=cugeo_geometry_cuda::preparation::prepare_device(&zones,&options,stream,nullptr,&session,&stats,&d2d,sample ? &dictionary : nullptr,increasing);
    if (status) throw Failure(status,cugeo_geometry_cuda_rt_query_error());
    return session;
}

// Query Points, decoded on the host from points.arrow and uploaded once.
struct Points { sx::DeviceArena arena; cugeo_geometry_cuda_rt_points view{}; };
void load_points(const std::string& path,Points& p,cudaStream_t stream) {
    Staging staging; uint64_t total=0; const auto spans=read_files({path},staging,0,&total);
    const auto columns=parsed([&] { return ipc::read(spans[0].data,spans[0].size); });
    if (columns.size()!=1 || columns[0].name!="geometry" || columns[0].type.kind!=ipc::Binary) fail("points table schema mismatch");
    const auto& g=columns[0]; const auto rows=g.length;
    std::vector<double> xy(mul(rows,4),0.); std::vector<uint8_t> states(rows,0),dims(rows,0);
    for (uint64_t r=0;r<rows;++r) {
        if (g.validity && !((g.validity[r/8]>>(r%8))&1)) continue;
        const auto* w=static_cast<const uint8_t*>(g.values)+g.offsets[r];
        uint32_t type; std::memcpy(&type,w+1,4);
        if (g.offsets[r+1]-g.offsets[r]!=21 || w[0]!=1 || type!=1) fail("points must be little-endian XY WKB Points");
        std::memcpy(&xy[4*r],w+5,16); states[r]=std::isnan(xy[4*r]) && std::isnan(xy[4*r+1]) ? 1 : 2;
        if (states[r]==1) xy[4*r]=xy[4*r+1]=0;
    }
    reserve(p.arena,layout_bytes({mul(rows,32),rows,rows}),free_bytes());
    auto* c=p.arena.allocate<double>(mul(rows,4)); auto* s=p.arena.allocate<uint8_t>(rows); auto* dm=p.arena.allocate<uint8_t>(rows);
    check(cudaMemcpyAsync(c,xy.data(),mul(rows,32),cudaMemcpyHostToDevice,stream));
    check(cudaMemcpyAsync(s,states.data(),rows,cudaMemcpyHostToDevice,stream));
    check(cudaMemcpyAsync(dm,dims.data(),rows,cudaMemcpyHostToDevice,stream)); check(cudaStreamSynchronize(stream));
    p.view={c,s,dm,rows,{0,0,0,0,0,0}};
}
// Grouped ST_Intersects counts by region key; rows sorted by (NULL first, key).
struct Row { uint8_t valid; int64_t key; int64_t count; bool operator<(const Row& o) const { return std::tie(valid,key,count)<std::tie(o.valid,o.key,o.count); } };
std::vector<Row> query(cugeo_geometry_cuda_rt_query_session* session,const Points& p,const cugeo_geometry_cuda_rt_identity& id,cudaStream_t stream,double* ms) {
    const auto begin=Clock::now(); const auto capacity=session->z.rows+1;
    sx::DeviceArena out; reserve(out,layout_bytes({mul(capacity,8),capacity,mul(capacity,8),8}),free_bytes());
    auto* ids=out.allocate<int64_t>(capacity); auto* valid=out.allocate<uint8_t>(capacity); auto* counts=out.allocate<int64_t>(capacity);
    auto* count=out.allocate<uint64_t>(1);
    const cugeo_geometry_cuda_rt_options options{free_bytes(),4096,128}; cugeo_geometry_cuda_rt_query_stats stats{}; uint64_t d2d=0;
    const auto status=cugeo_geometry_cuda_rt_execute_counts_stream(session,&p.view,&id,&options,stream,nullptr,ids,valid,counts,count,capacity,&stats,&d2d);
    if (status) throw Failure(status,cugeo_geometry_cuda_rt_query_error());
    uint64_t n=0; check(cudaMemcpyAsync(&n,count,8,cudaMemcpyDeviceToHost,stream)); check(cudaStreamSynchronize(stream));
    std::vector<int64_t> k(n),c(n); std::vector<uint8_t> v(n);
    if (n) {
        check(cudaMemcpyAsync(k.data(),ids,n*8,cudaMemcpyDeviceToHost,stream)); check(cudaMemcpyAsync(v.data(),valid,n,cudaMemcpyDeviceToHost,stream));
        check(cudaMemcpyAsync(c.data(),counts,n*8,cudaMemcpyDeviceToHost,stream));
    }
    check(cudaStreamSynchronize(stream));
    std::vector<Row> rows; for (uint64_t i=0;i<n;++i) rows.push_back({v[i],v[i] ? k[i] : 0,c[i]});
    std::sort(rows.begin(),rows.end()); *ms=elapsed(begin);
    return rows;
}
Digest rows_digest(const std::vector<Row>& rows) {
    std::vector<int64_t> flat; for (auto& r : rows) { flat.push_back(r.valid); flat.push_back(r.key); flat.push_back(r.count); }
    return host_digest(flat.data(),flat.size()*8,0x726573ull);
}

struct Fixture {
    std::string dir; Digest source; uint64_t regions=0;
    explicit Fixture(const std::string& d):dir(d) {
        Staging staging; uint64_t total=0; const auto spans=read_files({d+"/source/owner.arrow"},staging,0,&total);
        const auto owner=parsed([&] { return restoration::parse_binding(spans[0].data,spans[0].size); });
        source=owner.at("source"); regions=owner.at("regions").a;
    }
    std::string artifact(const std::string& domain,const char* kind) const { return dir+"/artifacts/"+domain+"/"+kind; }
};
struct Context {
    cudaStream_t stream=nullptr;
    Context() { check(cudaSetDevice(0)); check(cudaFree(nullptr)); check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)); }
    ~Context() { if (stream) cudaStreamDestroy(stream); }
};
void make_dirs(const std::string& path) {
    for (auto at=path.find('/',1);at!=std::string::npos;at=path.find('/',at+1)) mkdir(path.substr(0,at).c_str(),0755);
    mkdir(path.c_str(),0755);
}

void fixture(const std::string& dir,uint64_t region_count,uint64_t point_count) {
    Wkb region_wkb,point_wkb; std::vector<int64_t> keys; std::vector<uint8_t> key_valid; std::vector<double> anchors;
    regions(region_count,region_wkb,keys,key_valid,anchors); points(point_count,region_count,anchors,point_wkb);
    std::vector<uint8_t> key_bits((region_count+7)/8,0); uint64_t key_nulls=0;
    for (uint64_t r=0;r<region_count;++r) { if (key_valid[r]) key_bits[r/8]|=uint8_t(1u<<(r%8)); else ++key_nulls; }
    make_dirs(dir+"/source");
    const auto table=ipc::write({{"key",restoration::I64,true,region_count,key_nulls,0,keys.data(),nullptr,key_bits.data()},
        {"geometry",{ipc::Binary,0},true,region_count,region_wkb.nulls,region_wkb.bytes.size(),region_wkb.bytes.data(),region_wkb.offsets.data(),region_wkb.validity.data()}});
    restoration::write_file(dir+"/source/regions.arrow",table);
    restoration::write_file(dir+"/source/points.arrow",ipc::write({{"geometry",{ipc::Binary,0},true,point_count,point_wkb.nulls,
        point_wkb.bytes.size(),point_wkb.bytes.data(),point_wkb.offsets.data(),point_wkb.validity.data()}}));
    const auto source=host_digest(table.data(),table.size(),0x736f75726365ull);
    restoration::write_file(dir+"/source/owner.arrow",restoration::binding_file({{"source",source},{"regions",{region_count,0}},{"points",{point_count,0}}}));
    Context context; Fixture f(dir); Staging staging; uint64_t total=0;
    const auto spans=read_files({dir+"/source/regions.arrow"},staging,region_count,&total);
    for (auto& domain : domains(region_count)) {
        const auto s=source_of(spans[0],domain); Uploaded u; decode(s,staging,(total+4095)/4096*4096,context.stream,u);
        cugeo_geometry_cuda_rt_query_stats stats{}; std::unique_ptr<cugeo_geometry_cuda_rt_query_session,void(*)(cugeo_geometry_cuda_rt_query_session*)> session(
            rebuild(u.decoded,s,identity(f.source,domain),context.stream,stats),cugeo_geometry_cuda_rt_release_zones);
        const auto index=f.artifact(domain.name,"index"),image=f.artifact(domain.name,"image");
        make_dirs(index); make_dirs(image);
        restoration::export_session(*session,index,image,free_bytes(),context.stream);
        std::printf("FIXTURE domain=%s rows=%lu retained=%lu\n",domain.name.c_str(),u.decoded.rows,stats.retained_bytes);
    }
}

enum class Path { Rebuild, Index, Image };
const char* name(Path p) { return p==Path::Rebuild ? "rebuild" : p==Path::Index ? "index" : "image"; }
Path path_of(const std::string& text) {
    if (text=="rebuild") return Path::Rebuild; if (text=="index") return Path::Index; if (text=="image") return Path::Image;
    fail("unknown path "+text);
}
// One path from files to a published session. `artifact` names the domain
// whose artifact is read (the source domain by default); `tamper` edits the
// read bytes before parsing.
struct Run {
    Path path; const Domain* domain; cugeo_geometry_cuda_rt_identity expected; const Domain* artifact=nullptr;
    std::function<void(const std::vector<std::string>&,std::vector<Span>&)> tamper;
};
struct Sample {
    std::map<std::string,double> ms; uint64_t bytes_read=0,retained=0,owned_peak=0,pinned=0; double query=0; std::vector<Row> rows;
};
std::vector<std::string> files_of(const Fixture& f,const Run& r) {
    std::vector<std::string> files;
    if (r.path!=Path::Image) files.push_back(f.dir+"/source/regions.arrow");
    if (r.path!=Path::Rebuild)
        for (auto& file : artifact_files(f.artifact((r.artifact ? r.artifact : r.domain)->name,r.path==Path::Index ? "index" : "image")))
            files.push_back(file);
    return files;
}
Sample run(const Fixture& f,const Run& r,Staging& staging,const Points* points,cudaStream_t stream) {
    Sample out; const auto begin=Clock::now(); const auto staged=staging.allocate_ms;
    const auto files=files_of(f,r); const bool from_source=r.path!=Path::Image;
    auto t=Clock::now();
    auto spans=read_files(files,staging,from_source ? f.regions : 0,&out.bytes_read);
    out.ms["read"]=elapsed(t); out.ms["stage"]=staging.allocate_ms-staged;
    if (r.tamper) r.tamper(files,spans);
    uint64_t tail=0; for (auto& span : spans) tail+=(span.size+4095)/4096*4096;
    t=Clock::now();
    Source s{}; if (from_source) s=source_of(spans[0],*r.domain);
    restoration::Artifact artifact;
    if (r.path!=Path::Rebuild)
        artifact=parse_artifact({files.begin()+from_source,files.end()},{spans.begin()+from_source,spans.end()});
    out.ms["parse"]=elapsed(t);
    cugeo_geometry_cuda_rt_query_session* published=nullptr;
    {
        Uploaded u;
        if (from_source) { decode(s,staging,tail,stream,u); out.ms["upload"]=u.upload; out.ms["decode"]=u.decode; }
        if (r.path==Path::Rebuild) {
            t=Clock::now(); cugeo_geometry_cuda_rt_query_stats stats{};
            published=rebuild(u.decoded,s,r.expected,stream,stats); out.ms["build"]=elapsed(t);
            out.owned_peak=u.bytes()+stats.planned_peak-stats.runtime_baseline;
        } else {
            restoration::Phases phases;
            published=restoration::restore(artifact,r.expected,r.path==Path::Index ? &u.decoded : nullptr,free_bytes(),stream,phases);
            out.ms["fill"]=phases.fill; out.ms["bind"]=phases.bind; out.ms["verify"]=phases.verify;
            out.owned_peak=u.bytes()+published->arena.physical_bytes()+phases.digest_bytes;
        }
    }
    out.ms["total"]=elapsed(begin);
    std::unique_ptr<cugeo_geometry_cuda_rt_query_session,void(*)(cugeo_geometry_cuda_rt_query_session*)> session(published,cugeo_geometry_cuda_rt_release_zones);
    out.retained=session->arena.physical_bytes()+session->point_region_y_arena.physical_bytes(); out.pinned=staging.capacity;
    if (points) out.rows=query(session.get(),*points,r.expected,stream,&out.query);
    return out;
}

void write_rows(const std::string& path,const std::vector<Row>& rows) {
    std::string json="[";
    for (size_t i=0;i<rows.size();++i)
        json+=std::string(i ? "," : "")+"{\"key\":"+(rows[i].valid ? std::to_string(rows[i].key) : "null")+",\"count\":"+std::to_string(rows[i].count)+"}";
    json+="]\n"; restoration::write_file(path,std::vector<uint8_t>(json.begin(),json.end()));
}
// Edits the value bytes of the column of the read file named `file`.
void tamper_values(const std::vector<std::string>& files,std::vector<Span>& spans,const std::string& file,
                   const std::function<void(const ipc::Column&,uint8_t*)>& edit) {
    for (size_t i=0;i<files.size();++i)
        if (files[i].size()>=file.size() && files[i].compare(files[i].size()-file.size(),file.size(),file)==0) {
            const auto columns=ipc::read(spans[i].data,spans[i].size);
            return edit(columns.back(),const_cast<uint8_t*>(static_cast<const uint8_t*>(columns.back().values)));
        }
    fail("no read file "+file);
}
// Rewrites the read binding.arrow with `edit` applied; with `redigest`, also
// its own digest, as an artifact written that way would hold.
auto rebind(std::function<void(restoration::Binding&)> edit,bool redigest) {
    return [edit,redigest](const std::vector<std::string>& files,std::vector<Span>& spans) {
        for (size_t i=0;i<files.size();++i)
            if (files[i].find("/binding.arrow")!=std::string::npos) {
                auto binding=restoration::parse_binding(spans[i].data,spans[i].size); edit(binding);
                if (redigest) binding["binding"]=restoration::binding_digest(binding);
                const auto bytes=restoration::binding_file(binding);
                expect(bytes.size()==spans[i].size,"a rewritten binding keeps its size");
                std::memcpy(const_cast<uint8_t*>(spans[i].data),bytes.data(),bytes.size()); return;
            }
        fail("no read binding.arrow");
    };
}
// The Arrow reader's refusals of files outside the subset it reads.
int arrow_rejections() {
    std::vector<uint64_t> values(1003,0);
    const auto valid=ipc::write({{"v",restoration::U64,false,values.size(),0,0,values.data()}});
    std::vector<uint64_t> aligned((valid.size()+15)/8,0);
    auto parse=[&](const std::vector<uint8_t>& bytes,size_t shift) {
        auto* base=reinterpret_cast<uint8_t*>(aligned.data())+shift; std::memcpy(base,bytes.data(),bytes.size());
        return ipc::read(base,bytes.size());
    };
    expect(parse(valid,0).at(0).length==values.size(),"the unaltered file parses");
    // Batch and field node lengths of 2^61 eight-byte values: their byte count wraps to zero.
    auto overflowing=valid; int32_t footer=0; std::memcpy(&footer,overflowing.data()+overflowing.size()-10,4);
    const ipc::View f{overflowing.data()+overflowing.size()-10-footer,size_t(footer)};
    const auto block_at=f.ref(f.deref(0),3)+4; const auto offset=f.get<int64_t>(block_at); const auto metadata=f.get<int32_t>(block_at+8);
    int patched=0;
    for (int64_t at=offset;at+8<=offset+metadata;at+=8) {
        int64_t v; std::memcpy(&v,overflowing.data()+at,8);
        if (v==int64_t(values.size())) { v=int64_t(1)<<61; std::memcpy(overflowing.data()+at,&v,8); ++patched; }
    }
    expect(patched==2,"the batch and its field node hold the length");
    const std::pair<const char*,std::function<void()>> cases[]{
        {"arrow-big-endian",[&] { parse(ipc::write({{"v",restoration::U64,false,values.size(),0,0,values.data()}},ipc::Big),0); }},
        {"arrow-misaligned-buffer",[&] { parse(valid,1); }},
        {"arrow-overflowing-length",[&] { parse(overflowing,0); }},
    };
    int rejected=0;
    for (auto& [what,read] : cases) {
        try { read(); }
        catch (const ipc::Malformed& e) { std::printf("REJECT %s malformed %s\n",what,e.what()); ++rejected; continue; }
        fail(std::string(what)+": the Arrow reader accepted it");
    }
    return rejected;
}

void check(const std::string& dir) {
    Context context; Fixture f(dir); Points points; load_points(dir+"/source/points.arrow",points,context.stream); Staging staging;
    const auto all=domains(f.regions); const auto &full=all[0],&reordered=all[1];
    make_dirs(dir+"/rows");
    for (auto& domain : all) {
        Digest reference{};
        for (auto path : {Path::Rebuild,Path::Index,Path::Image}) {
            const auto sample=run(f,{path,&domain,identity(f.source,domain)},staging,&points,context.stream);
            const auto digest=rows_digest(sample.rows);
            if (path==Path::Rebuild) reference=digest;
            expect(digest==reference,std::string("restored rows equal rebuilt rows: ")+domain.name+" "+name(path));
            write_rows(dir+"/rows/"+domain.name+"-"+name(path)+".json",sample.rows);
            std::printf("ROWS domain=%s path=%s rows=%zu\n",domain.name.c_str(),name(path),sample.rows.size());
        }
    }
    int rejections=0;
    auto rejects=[&](const char* what,int code,Run r) {
        try { run(f,r,staging,nullptr,context.stream); }
        catch (const Failure& e) {
            expect(e.code==code,std::string(what)+": refusal code "+std::to_string(e.code)+" ("+e.what()+")");
            std::printf("REJECT %s code=%d %s\n",what,e.code,e.what()); ++rejections; return;
        }
        fail(std::string(what)+": restoration published");
    };
    const auto own=identity(f.source,full);
    auto flip=[](const char* file) {
        return [file](const std::vector<std::string>& files,std::vector<Span>& spans) {
            tamper_values(files,spans,file,[](const ipc::Column& c,uint8_t* v) { v[c.value_bytes/2]^=1; });
        };
    };
    rejects("corrupt-index-section",1,{Path::Index,&full,own,nullptr,flip("/bounds.arrow")});
    rejects("corrupt-image-geometry",1,{Path::Image,&full,own,nullptr,flip("/coordinates.arrow")});
    rejects("truncated-section",1,{Path::Image,&full,own,nullptr,[](const std::vector<std::string>& files,std::vector<Span>& spans) {
        for (size_t i=0;i<files.size();++i) if (files[i].find("/order.arrow")!=std::string::npos) spans[i].size-=1; }});
    rejects("layout-mismatch",6,{Path::Image,&full,own,nullptr,rebind([](restoration::Binding& b) { b.at("layout").a^=1; },true)});
    rejects("corrupt-binding-coverage",1,{Path::Image,&full,own,nullptr,rebind([](restoration::Binding& b) { b.at("coverage").a^=1; },false)});
    rejects("corrupt-binding-coverage-rows",1,{Path::Index,&full,own,nullptr,rebind([](restoration::Binding& b) { b.at("coverage_rows").a^=1; },false)});
    rejects("oversized-shape",1,{Path::Image,&full,own,nullptr,rebind([](restoration::Binding& b) { b.at("rows").a=uint64_t(1)<<40; },true)});
    rejects("overflowing-shape",1,{Path::Image,&full,own,nullptr,rebind([](restoration::Binding& b) { b.at("vertices").a=uint64_t(1)<<62; },true)});
    rejects("index-for-reordered-identity",6,{Path::Index,&reordered,identity(f.source,reordered),&full});
    rejects("index-over-reordered-rows",6,{Path::Index,&reordered,own,&full});
    rejects("image-for-reordered-identity",6,{Path::Image,&full,identity(f.source,reordered)});
    rejects("changed-key",6,{Path::Index,&full,own,nullptr,[](const std::vector<std::string>& files,std::vector<Span>& spans) {
        const auto columns=ipc::read(spans[0].data,spans[0].size); (void)files;
        const_cast<int64_t*>(static_cast<const int64_t*>(columns[0].values))[2]+=1; }});
    rejects("changed-interior-vertex",6,{Path::Index,&full,own,nullptr,[](const std::vector<std::string>&,std::vector<Span>& spans) {
        const auto columns=ipc::read(spans[0].data,spans[0].size); const auto& g=columns[1];
        for (uint64_t r=0;r<g.length;++r) {
            auto* w=const_cast<uint8_t*>(static_cast<const uint8_t*>(g.values))+g.offsets[r];
            uint32_t type=0,rings=0,count=0;
            if (g.offsets[r+1]-g.offsets[r]<13) continue;
            std::memcpy(&type,w+1,4); std::memcpy(&rings,w+5,4); std::memcpy(&count,w+9,4);
            if (type!=3 || rings!=1) continue;
            auto* xy=reinterpret_cast<double*>(w+13);
            double lo[2]{INFINITY,INFINITY},hi[2]{-INFINITY,-INFINITY};
            for (uint32_t k=0;k<count;++k) for (int a=0;a<2;++a) { lo[a]=std::min(lo[a],xy[2*k+a]); hi[a]=std::max(hi[a],xy[2*k+a]); }
            for (uint32_t k=1;k+1<count;++k)
                if (xy[2*k]>lo[0] && xy[2*k]<hi[0] && xy[2*k+1]>lo[1] && xy[2*k+1]<hi[1]) {
                    xy[2*k]=std::nextafter(xy[2*k],(lo[0]+hi[0])/2); return;
                }
        }
        fail("no interior vertex to move");
    }});
    {
        // Proof clients lower the part Y directory's admission floor
        // (src/runtime/query.cu) so the fixture's 400-vertex part builds one.
        const auto floor=point_region_y_minimum_part_edges; point_region_y_minimum_part_edges=0;
        struct Floor { uint64_t value; ~Floor() { point_region_y_minimum_part_edges=value; } } restore_floor{floor};
        uint64_t total=0; const auto spans=read_files({dir+"/source/regions.arrow"},staging,f.regions,&total);
        const auto s=source_of(spans[0],full); Uploaded u; decode(s,staging,(total+4095)/4096*4096,context.stream,u);
        cugeo_geometry_cuda_rt_query_stats stats{};
        std::unique_ptr<cugeo_geometry_cuda_rt_query_session,void(*)(cugeo_geometry_cuda_rt_query_session*)> session(rebuild(u.decoded,s,own,context.stream,stats),cugeo_geometry_cuda_rt_release_zones);
        expect(session->point_region_y.entries!=nullptr,"the lowered floor builds a part Y directory");
        try { restoration::export_session(*session,dir+"/rows",dir+"/rows",free_bytes(),context.stream); fail("Y directory session exported"); }
        catch (const Failure& e) {
            expect(e.code==5,"Y directory export refusal is unsupported (5)");
            std::printf("REJECT y-directory-export code=%d %s\n",e.code,e.what()); ++rejections;
        }
    }
    rejections+=arrow_rejections();
    std::printf("CHECK PASS rows=%zu rejections=%d\n",all.size()*3,rejections);
}

void print_sample(const char* path,const char* cache,unsigned index,const Sample& s,uint64_t resident,uint64_t used) {
    rusage usage{}; getrusage(RUSAGE_SELF,&usage);
    std::printf("SAMPLE path=%s cache=%s first=%d",path,cache,index==0);
    for (auto& [field,ms] : s.ms) std::printf(" %s=%.3f",field.c_str(),ms);
    const auto d=rows_digest(s.rows);
    std::printf(" query=%.3f bytes_read=%lu retained=%lu owned_peak=%lu pinned=%lu device_used=%lu maxrss_kb=%ld resident_pages=%lu rows=%zu rows_digest=%016llx%016llx\n",
                s.query,s.bytes_read,s.retained,s.owned_peak,s.pinned,used,usage.ru_maxrss,resident,s.rows.size(),d.a,d.b);
    std::fflush(stdout);
}
// One fresh process: its first open of `path`, then later opens, each after
// setting the page cache of every file it reads.
void sample(const std::string& dir,Path path,const std::string& cache,unsigned count) {
    if (cache!="cold" && cache!="warm") fail("cache is cold or warm");
    Context context; Fixture f(dir); Points points; load_points(dir+"/source/points.arrow",points,context.stream); Staging staging;
    const auto all=domains(f.regions); const Run r{path,&all[0],identity(f.source,all[0])};
    for (unsigned k=0;k<count;++k) {
        uint64_t resident=0,pages=0;
        for (auto& file : files_of(f,r)) {
            resident+=set_cache(file,cache=="cold");
            pages+=(file_bytes(file)+uint64_t(sysconf(_SC_PAGESIZE))-1)/uint64_t(sysconf(_SC_PAGESIZE));
        }
        if (cache=="cold" ? resident!=0 : resident!=pages) fail("page cache state not reached: "+std::to_string(resident)+" of "+std::to_string(pages)+" pages resident");
        const auto s=run(f,r,staging,&points,context.stream);
        size_t free=0,total=0; check(cudaMemGetInfo(&free,&total));
        print_sample(name(path),cache.c_str(),k,s,resident,total-free);
    }
}
std::map<std::string,std::string> fields(const std::string& line) {
    std::map<std::string,std::string> out; size_t at=0;
    while ((at=line.find(' ',at))!=std::string::npos) {
        const auto end=line.find(' ',at+1),eq=line.find('=',at);
        if (eq<end) out[line.substr(at+1,eq-at-1)]=line.substr(eq+1,end==std::string::npos ? std::string::npos : end-eq-1);
        at=end;
    }
    return out;
}
// Fresh `sample` processes, path order rotated every round; then the median
// and range of every phase per path, cache state and first/later open.
void bench(const std::string& self,const std::string& dir,unsigned rounds,unsigned count,const std::string& caches) {
    const Path order[3]{Path::Rebuild,Path::Index,Path::Image};
    std::map<std::string,std::vector<double>> values; std::set<std::string> digests;
    for (size_t at=0;at<caches.size();) {
        const auto end=std::min(caches.find(',',at),caches.size()); const auto cache=caches.substr(at,end-at); at=end+1;
        for (unsigned round=0;round<rounds;++round)
            for (unsigned i=0;i<3;++i) {
                const auto* path=name(order[(i+round)%3]);
                const auto command="'"+self+"' sample '"+dir+"' "+path+" "+cache+" "+std::to_string(count);
                FILE* child=popen(command.c_str(),"r"); if (!child) fail("spawn sample");
                char line[4096]; unsigned samples=0;
                while (std::fgets(line,sizeof line,child)) {
                    std::fputs(line,stdout);
                    if (std::strncmp(line,"SAMPLE ",7)) continue;
                    std::string text(line); text.erase(text.find_last_not_of("\n")+1); auto f=fields(text); ++samples;
                    digests.insert(f.at("rows_digest"));
                    const auto key=std::string(path)+" "+cache+" "+(f.at("first")=="1" ? "first" : "later");
                    for (auto& [field,value] : f)
                        if (field!="path" && field!="cache" && field!="first" && field!="rows_digest") values[key+" "+field].push_back(std::stod(value));
                }
                const int status=pclose(child);
                if (status || samples!=count) fail("sample process failed: "+command);
            }
    }
    if (digests.size()!=1) fail("result rows differ between samples or paths");
    for (auto& [key,v] : values) {
        std::sort(v.begin(),v.end());
        std::printf("SUMMARY %s median=%.3f min=%.3f max=%.3f n=%zu\n",key.c_str(),v[v.size()/2],v.front(),v.back(),v.size());
    }
    std::printf("BENCH PASS rows_digest=%s\n",digests.begin()->c_str());
}
}

int main(int argc,char** argv) {
    try {
        const std::vector<std::string> a(argv,argv+argc);
        auto number=[&](size_t i) { return std::stoull(a.at(i)); };
        if (a.size()==5 && a[1]=="fixture") probe::fixture(a[2],number(3),number(4));
        else if (a.size()==3 && a[1]=="check") probe::check(a[2]);
        else if (a.size()==6 && a[1]=="sample") probe::sample(a[2],probe::path_of(a[3]),a[4],unsigned(number(5)));
        else if ((a.size()==6 && a[1]=="bench") || (a.size()==8 && a[1]=="benchmark")) {
            char self[4096]{}; if (readlink("/proc/self/exe",self,sizeof self-1)<=0) probe::fail("readlink /proc/self/exe");
            const size_t at=a[1]=="bench" ? 3 : 5;
            if (a[1]=="benchmark") { std::printf("CTEST_FULL_OUTPUT\n"); std::fflush(stdout); probe::fixture(a[2],number(3),number(4)); }
            probe::bench(self,a[2],unsigned(number(at)),unsigned(number(at+1)),a[at+2]);
        }
        else if (a.size()==3 && a[1]=="smoke") { probe::fixture(a[2],400,3000); probe::check(a[2]); }
        else { std::fprintf(stderr,"usage: see the header of probe.cu\n"); return 2; }
        return 0;
    } catch (const sx::Failure& e) {
        std::fprintf(stderr,"FAIL code=%d %s\n",e.code,e.what()); return 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr,"FAIL %s\n",e.what()); return 1;
    }
}

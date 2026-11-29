// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// Export and exact restoration of the C++ provider's prepared region session
// (cugeo_geometry_cuda_rt_query_session in src/runtime/query_internal.h, whose code the
// including program links from the SDK's query objects). Experimental: no SDK
// interface reads these artifacts.
//
// A session is a list of sections. Geometry sections hold the prepared
// geometry (two-slot XY, topology, row metadata, group keys); index sections
// hold everything preparation derives from them. An artifact directory holds
// one Arrow IPC file per persisted section, with one typed column, and
// binding.arrow: named 128-bit values for the session shape, the identity,
// the layout fingerprint, the digest of every section, and `binding`, the
// digest of every other value with its name.
//
// An index artifact persists the index sections. It restores over geometry
// decoded from the source only when the prepared geometry sections filled
// from it reproduce the recorded digests: the XY bits, topology, states,
// families, keys and row order the index was built from. An image persists
// every section and restores without the source once its identity matches the
// caller's. Before it publishes, every restoration checks the binding's own
// digest, the layout fingerprint, the identity, the shape against every
// persisted section's type and length, and every section's digest. It throws
// sx::Failure with code 6 for an artifact of another layout or source and 1
// for corrupt or malformed bytes, a shape included, before it reserves device
// memory for that shape; nothing is published on failure. Export throws 5 for
// a session this experiment does not persist (a part Y directory or
// selected-row lineage).
//
// A digest is the sum, modulo 2^64 per lane, of a bijective mix of every
// 8-byte word with its position and section: any single changed word changes
// it. It detects corruption and mismatch, not deliberate forgery.
#include "arrow_ipc.hpp"
#include <cub/device/device_reduce.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <fstream>
#include <map>
#include <type_traits>

namespace restoration {
struct Digest {
    unsigned long long a=0,b=0;
    bool operator==(const Digest& o) const { return a==o.a && b==o.b; }
};
__host__ __device__ inline uint64_t mix(uint64_t x) {
    x^=x>>30; x*=0xbf58476d1ce4e5b9ull; x^=x>>27; x*=0x94d049bb133111ebull; return x^(x>>31);
}
struct Add { __host__ __device__ Digest operator()(const Digest& x,const Digest& y) const { return {x.a+y.a,x.b+y.b}; } };
struct Word {
    const uint8_t* p; uint64_t bytes,salt;
    __host__ __device__ Digest operator()(uint64_t i) const {
        const uint64_t at=8*i,n=bytes-at<8 ? bytes-at : 8;
        uint64_t w=0;
        if (n==8 && !(reinterpret_cast<uintptr_t>(p+at)&7)) w=*reinterpret_cast<const uint64_t*>(p+at);
        else for (uint64_t k=0;k<n;++k) w|=uint64_t(p[at+k])<<(8*k);
        const auto position=mix(salt*0x9e3779b97f4a7c15ull+i);
        return {mix(w^position),mix(w+mix(position^0xd6e8feb86659fd93ull))};
    }
};
inline Digest host_digest(const void* p,uint64_t bytes,uint64_t salt) {
    Digest d; const Word word{static_cast<const uint8_t*>(p),bytes,salt};
    for (uint64_t i=0;i<(bytes+7)/8;++i) d=Add{}(d,word(i));
    return d;
}

// Device digests of up to `slots` spans of at most `max_bytes`, read back together.
class Digester {
    sx::DeviceArena arena_; Digest* out_=nullptr; void* temp_=nullptr; size_t temp_bytes_=0; uint64_t slots_;
    static auto words(const void* p,uint64_t bytes,uint64_t salt) {
        return thrust::make_transform_iterator(thrust::counting_iterator<uint64_t>(0),Word{static_cast<const uint8_t*>(p),bytes,salt});
    }
public:
    Digester(uint64_t max_bytes,uint64_t slots,uint64_t cap,cudaStream_t stream):slots_(slots) {
        check(cub::DeviceReduce::Reduce(nullptr,temp_bytes_,words(nullptr,max_bytes,0),static_cast<Digest*>(nullptr),
                                        (max_bytes+7)/8,Add{},Digest{},stream));
        reserve(arena_,layout_bytes({mul(slots,sizeof(Digest)),temp_bytes_}),cap);
        out_=arena_.allocate<Digest>(slots); temp_=arena_.allocate<uint8_t>(temp_bytes_);
    }
    uint64_t bytes() const { return arena_.physical_bytes(); }
    void run(uint64_t slot,const void* p,uint64_t bytes,uint64_t salt,cudaStream_t stream) {
        if (slot>=slots_) throw Failure(3,"digest slot out of range");
        if (!bytes) { check(cudaMemsetAsync(out_+slot,0,sizeof(Digest),stream)); return; }
        auto temp=temp_bytes_;
        check(cub::DeviceReduce::Reduce(temp_,temp,words(p,bytes,salt),out_+slot,(bytes+7)/8,Add{},Digest{},stream));
    }
    std::vector<Digest> read(uint64_t count,cudaStream_t stream) {
        std::vector<Digest> host(count);
        check(cudaMemcpyAsync(host.data(),out_,count*sizeof(Digest),cudaMemcpyDeviceToHost,stream));
        check(cudaStreamSynchronize(stream));
        return host;
    }
};

enum Part : uint8_t { Geometry, Index };
struct Section {
    std::string name; Part part; ipc::Type type; uint64_t count; uint8_t* data;
    uint64_t bytes() const { return mul(count,type.width()); }
};
struct Shape { uint64_t rows=0,parts=0,rings=0,vertices=0,groups=0,coverage=0,coverage_words=0,coverage_rows=0; };

const ipc::Type F64{ipc::Float,2},U64{ipc::Int,64},I64{ipc::Int,64,true},U8{ipc::Int,8},U32{ipc::Int,32},
                BOX{ipc::FixedList,4},EDGE{ipc::FixedList,3},GRID{ipc::FixedBinary,16};
static_assert(sizeof(Box)==16 && sizeof(EdgeBounds)==12 && sizeof(cugeo_geometry_cuda::geometry::CoverageGrid)==16,
              "persisted section element layout changed");

// Lists the sections of `s` for `shape`. With `arena`, first allocates each
// section in it and points `s` at the allocation. The tree's unused slot zero
// is allocated but never persisted.
inline std::vector<Section> sections(cugeo_geometry_cuda_rt_query_session& s,const Shape& shape,sx::DeviceArena* arena) {
    const auto n=power2(std::max<uint64_t>(shape.rows,1));
    const auto edge_blocks=add(shape.vertices,edge_block_size-1)/edge_block_size;
    std::vector<Section> out;
    auto add_section=[&](const char* name,Part part,ipc::Type type,uint64_t count,auto& field,uint64_t lead=0) {
        using Pointer=std::remove_reference_t<decltype(field)>;
        if (arena) field=reinterpret_cast<Pointer>(arena->allocate<uint8_t>(mul(add(count,lead),type.width())));
        auto* base=reinterpret_cast<uint8_t*>(const_cast<void*>(static_cast<const void*>(field)));
        out.push_back({name,part,type,count,base ? base+lead*type.width() : nullptr});
    };
    auto& z=s.z;
    add_section("coordinates",Geometry,F64,mul(shape.vertices,2),z.coordinates);
    add_section("row_parts",Geometry,U64,add(shape.rows,1),z.row_parts);
    add_section("part_rings",Geometry,U64,add(shape.parts,1),z.part_rings);
    add_section("ring_coordinates",Geometry,U64,add(shape.rings,1),z.ring_coordinates);
    add_section("states",Geometry,U8,shape.rows,z.states);
    add_section("families",Geometry,U8,shape.rows,z.families);
    add_section("dimensions",Geometry,U8,shape.rows,z.dimensions);
    add_section("ids",Geometry,I64,shape.rows,z.ids);
    add_section("id_valid",Geometry,U8,shape.rows,z.id_valid);
    add_section("bounds",Index,BOX,shape.rows,s.bounds);
    add_section("tree",Index,BOX,n-1,s.tree,1);
    add_section("order",Index,U64,n,s.order);
    add_section("group_keys",Index,I64,shape.groups,s.group_keys);
    add_section("group_valid",Index,U8,shape.groups,s.group_valid);
    add_section("codes",Index,U64,shape.rows,s.codes);
    add_section("edges",Index,EDGE,edge_blocks,s.edges);
    add_section("edge_superblocks",Index,EDGE,add(edge_blocks,31)/32,s.edge_superblocks);
    add_section("part_bounds",Index,BOX,shape.parts,s.part_bounds);
    add_section("part_superblocks",Index,BOX,add(shape.parts,31)/32,s.part_superblocks);
    if (shape.coverage) {
        add_section("coverage_grids",Index,GRID,shape.rows,s.coverage.grids);
        add_section("coverage_cells",Index,U32,shape.coverage_words,s.coverage.cells);
    }
    return out;
}
inline uint64_t arena_bytes(const Shape& shape) {
    cugeo_geometry_cuda_rt_query_session probe; uint64_t total=0;
    for (auto& section : sections(probe,shape,nullptr))
        total=add(total,sx::round_up(add(section.bytes(),section.name=="tree" ? sizeof(Box) : 0),256));
    return total;
}

// The layout fingerprint names the preparation sources this build compiled.
inline Digest layout() {
    const std::string text=CUGEO_GEOMETRY_CUDA_RESTORATION_LAYOUT;
    return host_digest(text.data(),text.size(),0x6c61796f7574ull);
}
inline Digest identity_value(const cugeo_geometry_cuda_rt_identity& i) { return {i.hi,i.lo}; }

// binding.arrow: name (Utf8), a (UInt64), b (UInt64).
using Binding=std::map<std::string,Digest>;
inline std::vector<uint8_t> binding_file(const Binding& binding) {
    std::string names; std::vector<int32_t> offsets{0}; std::vector<uint64_t> a,b;
    for (auto& [name,value] : binding) { names+=name; offsets.push_back(int32_t(names.size())); a.push_back(value.a); b.push_back(value.b); }
    const auto rows=a.size();
    return ipc::write({{"name",{ipc::Utf8,0},false,rows,0,names.size(),names.data(),offsets.data()},
                       {"a",U64,false,rows,0,0,a.data()},{"b",U64,false,rows,0,0,b.data()}});
}
inline Binding parse_binding(const uint8_t* data,uint64_t size) {
    const auto columns=ipc::read(data,size);
    if (columns.size()!=3 || columns[0].name!="name" || !(columns[0].type==ipc::Type{ipc::Utf8,0}) ||
        columns[1].name!="a" || !(columns[1].type==U64) || columns[2].name!="b" || !(columns[2].type==U64))
        throw Failure(1,"binding table schema mismatch");
    Binding binding; const auto* text=static_cast<const char*>(columns[0].values);
    for (uint64_t r=0;r<columns[0].length;++r)
        binding[std::string(text+columns[0].offsets[r],columns[0].offsets[r+1]-columns[0].offsets[r])]=
            {static_cast<const uint64_t*>(columns[1].values)[r],static_cast<const uint64_t*>(columns[2].values)[r]};
    return binding;
}
// The digest of every value of `binding` but `binding` itself, with its name.
inline Digest binding_digest(const Binding& binding) {
    std::vector<uint8_t> bytes;
    for (auto& [name,value] : binding) {
        if (name=="binding") continue;
        bytes.insert(bytes.end(),name.begin(),name.end()); bytes.push_back(0);
        for (auto word : {value.a,value.b}) for (int k=0;k<8;++k) bytes.push_back(uint8_t(word>>(8*k)));
    }
    return host_digest(bytes.data(),bytes.size(),0x62696e64696e67ull);
}
inline uint64_t scalar(const Binding& binding,const std::string& name) {
    const auto found=binding.find(name);
    if (found==binding.end()) throw Failure(1,"binding value missing");
    return found->second.a;
}

inline void write_file(const std::string& path,const std::vector<uint8_t>& bytes) {
    std::ofstream file(path,std::ios::binary|std::ios::trunc);
    file.write(reinterpret_cast<const char*>(bytes.data()),std::streamsize(bytes.size()));
    if (!file.flush()) throw Failure(3,"artifact write failed");
}

// Writes the index artifact and the image of a prepared session.
inline void export_session(cugeo_geometry_cuda_rt_query_session& s,const std::string& index_dir,const std::string& image_dir,uint64_t cap,cudaStream_t stream) {
    if (s.point_region_y.entries || s.source_rows) throw Failure(5,"sessions with a part Y directory or selected-row lineage are not persisted");
    Shape shape{s.z.rows,s.z.parts,s.z.rings,s.z.vertices,s.groups,s.coverage.grids!=nullptr,0,s.coverage_rows};
    if (shape.coverage) {
        std::vector<cugeo_geometry_cuda::geometry::CoverageGrid> grids(shape.rows);
        check(cudaMemcpyAsync(grids.data(),s.coverage.grids,mul(shape.rows,sizeof(grids[0])),cudaMemcpyDeviceToHost,stream));
        check(cudaStreamSynchronize(stream));
        for (auto& g : grids) if (g.gx) shape.coverage_words=std::max<uint64_t>(shape.coverage_words,g.word+(uint64_t(g.gx)*g.gy+15)/16);
    }
    const auto list=sections(s,shape,nullptr);
    uint64_t largest=0; for (auto& section : list) largest=std::max(largest,section.bytes());
    Digester digester(largest,list.size(),cap,stream);
    for (size_t i=0;i<list.size();++i) digester.run(i,list[i].data,list[i].bytes(),i,stream);
    const auto digests=digester.read(list.size(),stream);
    Binding binding{{"layout",layout()},{"identity",identity_value(s.z.identity)},
        {"assurance",{s.z.identity.assurance_hi,s.z.identity.assurance_lo}},
        {"assurance_srid",{s.z.identity.assurance,uint64_t(uint32_t(s.z.identity.srid))}},
        {"rows",{shape.rows,0}},{"parts",{shape.parts,0}},{"rings",{shape.rings,0}},{"vertices",{shape.vertices,0}},
        {"groups",{shape.groups,0}},{"coverage",{shape.coverage,0}},{"coverage_words",{shape.coverage_words,0}},
        {"coverage_rows",{shape.coverage_rows,0}}};
    for (size_t i=0;i<list.size();++i) binding["digest:"+list[i].name]=digests[i];
    binding["binding"]=binding_digest(binding);
    for (auto& section : list) {
        std::vector<uint8_t> host(section.bytes());
        if (!host.empty()) check(cudaMemcpyAsync(host.data(),section.data,host.size(),cudaMemcpyDeviceToHost,stream));
        check(cudaStreamSynchronize(stream));
        const auto file=ipc::write({{section.name,section.type,false,section.count,0,0,host.data()}});
        write_file(image_dir+"/"+section.name+".arrow",file);
        if (section.part==Index) write_file(index_dir+"/"+section.name+".arrow",file);
    }
    const auto file=binding_file(binding);
    write_file(index_dir+"/binding.arrow",file); write_file(image_dir+"/binding.arrow",file);
}

// Persisted sections of one artifact, parsed from files the caller keeps alive.
struct Artifact {
    Binding binding;
    std::map<std::string,ipc::Column> columns;
};
// Prepared geometry decoded from the source: four-slot coordinates and the
// group keys of its ordered rows, all device-resident.
struct Decoded {
    const double* coordinates=nullptr;
    const uint64_t *row_parts=nullptr,*part_rings=nullptr,*ring_coordinates=nullptr;
    const uint8_t *states=nullptr,*families=nullptr,*dimensions=nullptr;
    const int64_t* ids=nullptr; const uint8_t* id_valid=nullptr;
    uint64_t rows=0,parts=0,rings=0,vertices=0;
};
struct Phases { double fill=0,bind=0,verify=0; uint64_t digest_bytes=0; };

// Restores `artifact` as a published session whose identity is `expected`:
// over `decoded` for an index artifact, from the persisted geometry sections
// for an image (decoded null).
inline cugeo_geometry_cuda_rt_query_session* restore(const Artifact& artifact,const cugeo_geometry_cuda_rt_identity& expected,const Decoded* decoded,
                                 uint64_t cap,cudaStream_t stream,Phases& phases) {
    const auto& binding=artifact.binding;
    if (!(binding.count("binding") && binding.at("binding")==binding_digest(binding))) throw Failure(1,"artifact binding corrupt");
    if (!(binding.count("layout") && binding.at("layout")==layout())) throw Failure(6,"artifact from another preparation layout");
    const cugeo_geometry_cuda_rt_identity identity{scalar(binding,"identity"),binding.at("identity").b,scalar(binding,"assurance"),
        binding.at("assurance").b,uint32_t(scalar(binding,"assurance_srid")),int32_t(uint32_t(binding.at("assurance_srid").b))};
    if (std::memcmp(&identity,&expected,sizeof identity)) throw Failure(6,"artifact identity differs from the expected source domain");
    const Shape shape{scalar(binding,"rows"),scalar(binding,"parts"),scalar(binding,"rings"),scalar(binding,"vertices"),
        scalar(binding,"groups"),scalar(binding,"coverage"),scalar(binding,"coverage_words"),scalar(binding,"coverage_rows")};
    if (shape.groups>shape.rows || shape.coverage>1) throw Failure(1,"artifact shape out of range");
    if (decoded && (decoded->rows!=shape.rows || decoded->parts!=shape.parts || decoded->rings!=shape.rings || decoded->vertices!=shape.vertices))
        throw Failure(6,"decoded geometry shape differs from the artifact");
    // Only size arithmetic throws here: an overflowing count is corrupt.
    std::vector<Section> planned; uint64_t arena=0,largest=0;
    try {
        cugeo_geometry_cuda_rt_query_session probe; planned=sections(probe,shape,nullptr);
        for (auto& section : planned) largest=std::max(largest,section.bytes());
        arena=arena_bytes(shape);
    } catch (const Failure&) { throw Failure(1,"artifact shape out of range"); }
    std::vector<const ipc::Column*> persisted;
    for (auto& section : planned) {
        if (!binding.count("digest:"+section.name)) throw Failure(1,"artifact lacks a section digest");
        if (decoded && section.part==Geometry) { persisted.push_back(nullptr); continue; }
        const auto found=artifact.columns.find(section.name);
        if (found==artifact.columns.end() || !(found->second.type==section.type) || found->second.length!=section.count || found->second.null_count)
            throw Failure(1,"artifact section missing or of another type or length");
        persisted.push_back(&found->second);
    }
    auto begin=Clock::now();
    auto session=std::make_unique<cugeo_geometry_cuda_rt_query_session>();
    struct Drained { cudaStream_t stream; ~Drained() { cudaStreamSynchronize(stream); } } drained{stream};
    reserve(session->arena,arena,cap);
    const auto list=sections(*session,shape,&session->arena);
    for (size_t i=0;i<list.size();++i)
        if (persisted[i] && list[i].bytes())
            check(cudaMemcpyAsync(list[i].data,persisted[i]->values,list[i].bytes(),cudaMemcpyHostToDevice,stream));
    auto& z=session->z;
    z.rows=shape.rows; z.parts=shape.parts; z.rings=shape.rings; z.vertices=shape.vertices;
    z.coordinate_stride=2; z.identity=identity;
    session->n=power2(std::max<uint64_t>(shape.rows,1)); session->groups=shape.groups;
    session->coverage_rows=shape.coverage_rows;
    check(cuCtxGetCurrent(&session->context));
    if (decoded) {
        cugeo_geometry_cuda::preparation::project_device_xy(const_cast<double*>(z.coordinates),decoded->coordinates,shape.vertices,stream,[] {},[] {});
        auto copy=[&](const void* to,const void* from,uint64_t bytes) {
            if (bytes) check(cudaMemcpyAsync(const_cast<void*>(to),from,bytes,cudaMemcpyDeviceToDevice,stream));
        };
        copy(z.row_parts,decoded->row_parts,mul(shape.rows+1,8)); copy(z.part_rings,decoded->part_rings,mul(shape.parts+1,8));
        copy(z.ring_coordinates,decoded->ring_coordinates,mul(shape.rings+1,8));
        copy(z.states,decoded->states,shape.rows); copy(z.families,decoded->families,shape.rows);
        copy(z.dimensions,decoded->dimensions,shape.rows); copy(z.ids,decoded->ids,mul(shape.rows,8));
        copy(z.id_valid,decoded->id_valid,shape.rows);
    }
    check(cudaStreamSynchronize(stream)); phases.fill=elapsed(begin);
    Digester digester(largest,list.size(),cap,stream); phases.digest_bytes=digester.bytes();
    auto compare=[&](Part part,int code,const char* why) {
        uint64_t count=0;
        for (size_t i=0;i<list.size();++i) if (list[i].part==part) digester.run(count++,list[i].data,list[i].bytes(),i,stream);
        const auto digests=digester.read(count,stream);
        count=0;
        for (auto& section : list)
            if (section.part==part && !(digests[count++]==binding.at("digest:"+section.name))) throw Failure(code,why);
    };
    begin=Clock::now();
    compare(Geometry,decoded ? 6 : 1,decoded ? "decoded geometry, keys or row order differ from the indexed source"
                                             : "image geometry section corrupt");
    phases.bind=elapsed(begin); begin=Clock::now();
    compare(Index,1,"index section corrupt");
    phases.verify=elapsed(begin);
    return session.release();
}
}

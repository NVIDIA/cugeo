// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "geography_wkb_fixture.hpp"
#include "cugeo_geometry_cuda_test_support/lease.hpp"
#include <algorithm>

using namespace geography_wkb_fixture;
namespace wire=wkb_result_fixture;
namespace {
struct Capture { const char *name,*input,*result;int srid; };
#include "geography_wkb_records.hpp"
size_t checked_rows=0,assertions=0;
void require(bool ok,const std::string& why) { ++assertions;expect(ok,why); }
// Re-encode the independent logical tree to vary input storage, retaining
// the captured geometry and expected canonical EWKB answer.
Bytes encoded(wire::Tree t,unsigned mode,bool tagged,unsigned depth=0,int nested=-1) {
    const bool little=mode==0 || (mode==2 && (depth&1));
    const bool with_srid=depth ? nested>=0 : tagged;
    if (depth && nested>=0) t.srid=uint32_t(nested);
    if (t.family<=3) return bytes(wire::encode(t,little,mode==2,with_srid));
    auto members=std::move(t.members);t.members.clear();
    auto out=bytes(wire::encode(t,little,mode==2,with_srid));
    const auto count=out.size()-4;
    for (unsigned i=0;i<4;++i) out[count+i]=uint8_t(uint32_t(members.size())>>(8*(little ? i : 3-i)));
    for (const auto& member:members) {
        const auto next=encoded(member,mode,tagged,depth+1,nested);
        out.insert(out.end(),next.begin(),next.end());
    }
    return out;
}
struct Snapshot {
    Bytes payload,states,dimensions,families;
    std::vector<int64_t> offsets;
    std::vector<uint64_t> claims;
    bool operator==(const Snapshot& other) const {
        return payload==other.payload && states==other.states && dimensions==other.dimensions &&
            families==other.families && offsets==other.offsets && claims==other.claims;
    }
};
Snapshot snapshot(Fixture& f,cugeo_geometry_cuda_geometry* g) {
    auto desc=descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();desc.geometry=descriptor<cugeo_geometry_cuda_geometry_desc>();
    cugeo::geometry::cuda::test_support::OwnedLease lease;
    check(cugeo_geometry_cuda_geometry_borrow_storage_device(g,reinterpret_cast<CUstream>(f.stream),&desc,lease.out(),&f.diagnostic),f.diagnostic);
    cuda(cudaStreamSynchronize(f.stream),"ordered WKB storage read");
    const auto& v=desc.geometry;
    require(v.kind==CUGEO_GEOMETRY_CUDA_WKB,"geography construction retains WKB transport");
    return {download<uint8_t>(v.wkb_payload,v.wkb_payload_bytes),download<uint8_t>(v.states,v.states_bytes),
        download<uint8_t>(v.dimensions,v.dimensions_bytes),download<uint8_t>(v.families,v.families_bytes),
        download<int64_t>(v.wkb_offsets,v.wkb_offsets_bytes/8),download<uint64_t>(v.wkb_nan_points,v.wkb_nan_points_bytes/8)};
}
void captured(Fixture& f,int srid,unsigned mode) {
    WkbColumn data;std::vector<std::optional<std::string>> expected;
    Bytes wanted;
    for (const auto& row:captures) if (row.srid==srid) {
        const auto tree=wire::decode(row.input),answer=wire::decode(row.result);
        Bytes input;
        if (tree) {
            input=mode ? encoded(*tree,mode,srid!=0) : bytes(row.input);
            const auto normalized=encoded(*answer,mode,srid!=0);
            wanted.insert(wanted.end(),normalized.begin(),normalized.end());
        }
        data.append(input,tree);
        expected.push_back(row.result ? std::make_optional(std::string(row.result)) : std::nullopt);
    }
    require(!expected.empty(),"frozen WKB capture selection is nonempty");
    auto input=data.make(f,srid);const auto original=snapshot(f,input.value);
    auto output=normalize(f,input.value,srid ? srid : 4326);
    require(snapshot(f,input.value)==original,"geography preserves all immutable input fields");
    const auto result=snapshot(f,output.value);
    require(result.payload==wanted && result.offsets==original.offsets && result.states==original.states &&
        result.dimensions==original.dimensions && result.families==original.families && result.claims==original.claims,
        "exact stored WKB bytes, axes, NULL/EMPTY, member/ring order and root width");
    auto map=device_copy(std::vector<uint64_t>{uint64_t(expected.size()-1),0,0,UINT64_MAX});
    auto request=descriptor<cugeo_geometry_cuda_cuda_geometry_gather_desc>();request.count=4;
    request.rows=static_cast<const uint64_t*>(map.pointer);request.rows_bytes=32;request.identity.srid=srid;
    request.cuda_context=f.native;request.device_ordinal=f.ordinal;request.producer_stream=reinterpret_cast<CUstream>(f.stream);
    Geometry selected;
    check(cugeo_geometry_cuda_geometry_gather_device(f.context,&input.value,1,&request,&selected.value,nullptr,&f.diagnostic),f.diagnostic);
    auto demanded=normalize(f,selected.value,srid ? srid : 4326,[&] { selected=Geometry{}; });
    input=Geometry{};
    require(exported(f,output.value,expected.size())==expected,"owned WKB output matches complete frozen native EWKB after source release");
    require(exported(f,demanded.value,4)==std::vector<std::optional<std::string>>{
        expected.back(),expected.front(),expected.front(),std::nullopt},"effective demand, reordered aliases and absent occurrence");
    checked_rows+=expected.size();
}
void special(Fixture& f) {
    const Capture *nad=nullptr,*wgs=nullptr;
    for (const auto& row:captures) {
        if (std::string(row.name)=="line-zm/nad83") nad=&row;
        if (std::string(row.name)=="line-zm/wgs84") wgs=&row;
    }
    require(nad && wgs,"stored retargeting rows exist");
    WkbColumn relabeled;relabeled.append(bytes(nad->input),wire::decode(nad->input));
    auto nad_source=relabeled.make(f,4269);auto wgs_result=normalize(f,nad_source.value,4326);
    require(exported(f,wgs_result.value,1)==std::vector<std::optional<std::string>>{wgs->result},
        "existing root SRID word follows caller target identity");
    auto tree=wire::decode(captures[0].input);
    require(tree && tree->family==7 && !tree->members.empty(),"authored nested case exists");
    WkbColumn nested;nested.append(encoded(*tree,2,false,0,7654321),tree);
    auto source=nested.make(f,0);auto output=normalize(f,source.value,4326);
    const auto answer=wire::decode(captures[0].result);
    require(snapshot(f,output.value).payload==encoded(*answer,2,false,0,7654321),"member SRID words and mixed endian storage stay encoded");
    WkbColumn point;
    wire::Tree logical{1,3,0,{{{0x7ff800000000a123ull,0xfff800000000b456ull,0x8000000000000000ull,0x7ff800000000c789ull}}},{}};
    point.append(bytes(wire::encode(logical,true,false,false)),logical);
    point.states[0]=CUGEO_GEOMETRY_CUDA_NONEMPTY;point.vertices=1;point.claims={0};
    auto claimed=point.make(f,0);auto cast=normalize(f,claimed.value,4326);
    const auto raw=snapshot(f,cast.value);
    require(raw.payload==point.payload && raw.claims==point.claims && raw.states==point.states,
        "true NaN Point claims and all IEEE extra-ordinate bits remain occupied and exact");
    WkbColumn deep;
    Bytes input;
    for (unsigned i=0;i<65536;++i) {
        const auto prefix=bytes(i&1 ? "010700000001000000" : "000000000700000001");
        input.insert(input.end(),prefix.begin(),prefix.end());
    }
    const auto leaf=bytes("01010000000000000000a066400000000000c05640");
    input.insert(input.end(),leaf.begin(),leaf.end());
    deep.payload=input;deep.offsets.push_back(input.size());deep.states={CUGEO_GEOMETRY_CUDA_NONEMPTY};deep.dimensions={CUGEO_GEOMETRY_CUDA_XY};
    deep.families={7};deep.parts=deep.vertices=1;deep.family_mask=64;deep.axes_mask=1;
    auto chain=deep.make(f,0);auto folded=normalize(f,chain.value,4326);
    auto want=input;
    const auto folded_leaf=bytes("010100000000000000006066c00000000000405640");
    std::copy(folded_leaf.begin(),folded_leaf.end(),want.end()-folded_leaf.size());
    require(snapshot(f,folded.value).payload==want,"depth 65536 transforms original leaf without recursive storage");
    WkbColumn empty;
    auto zero=empty.make(f,0);auto zero_cast=normalize(f,zero.value,4326);
    require(exported(f,zero_cast.value,0).empty(),"zero-row WKB geography");
    WkbColumn nulls;nulls.append({},std::nullopt);
    auto null=nulls.make(f,0);auto null_cast=normalize(f,null.value,4326);
    require(exported(f,null_cast.value,1)==std::vector<std::optional<std::string>>{std::nullopt},"all-NULL WKB geography");
}
}
int main() {
    try {
        Fixture f;
        const auto baseline=cugeo::geometry::cuda::test_support::memory(f.context).owned_device_bytes;
        for (int srid:{0,4326,4269}) for (unsigned mode=0;mode<3;++mode) captured(f,srid,mode);
        special(f);
        require(cugeo::geometry::cuda::test_support::memory(f.context).owned_device_bytes==baseline,"all WKB cast outputs/leases retire to accounted baseline");
        std::cout<<"WKB geography: "<<checked_rows<<" frozen row comparisons, "<<assertions<<" assertions\n";
    } catch (const std::exception& e) { std::cerr<<e.what()<<'\n';return 1; }
}

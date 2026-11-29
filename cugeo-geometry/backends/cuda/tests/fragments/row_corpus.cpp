// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cuda/api.hpp"
#include "../classification/fixture_identity.hpp"
#include "../../examples/sample_data.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <vector>
using namespace cugeo::geometry::cuda;
namespace {
void expect(bool value,const std::string& message) { if (!value) throw std::runtime_error(message); }
template<class T> T read(std::istream& in) { T value{}; in.read(reinterpret_cast<char*>(&value),sizeof(value)); expect(bool(in),"truncated row fixture"); return value; }
template<class T> std::vector<T> array(std::istream& in,uint64_t n) {
    expect(n<10000000,"unreasonable row fixture extent"); std::vector<T> values(n);
    for (auto& value:values) value=read<T>(in); return values;
}
// The pairs of `path` (tools/point_region_exact_fixture.py) whose exact
// membership differs from the stored answer, by "<dataset>:<query>": each
// (left, right) pair with its exact membership.
using Divergences=std::map<std::string,std::vector<std::pair<std::pair<uint64_t,uint64_t>,bool>>>;
Divergences load_divergences(const char* path) {
    std::ifstream in(path); expect(bool(in),std::string("cannot open ")+path); Divergences out;
    for (std::string line; std::getline(in,line);) {
        std::istringstream fields(line); std::string corpus,key,pair; int stored=-1,exact=-1;
        expect(bool(fields>>corpus),"malformed divergence "+line);
        if (corpus.find("postgis-rows.bin")==std::string::npos) continue;
        expect(bool(fields>>key>>pair>>stored>>exact),"malformed divergence "+line);
        const auto comma=pair.find(','); expect(comma!=std::string::npos && stored==!exact,"malformed divergence "+line);
        out[key].push_back({{std::stoull(pair.substr(0,comma)),std::stoull(pair.substr(comma+1))},exact==1});
    }
    expect(!out.empty(),"no row-corpus divergence in the divergence file");
    return out;
}
struct GeometryData {
    cugeo_geometry_cuda_geometry_desc descriptor=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_desc>();
    std::vector<uint8_t> states,dimensions,families;
    std::vector<uint64_t> row_parts,part_rings,ring_coordinates;
    std::vector<double> coordinates;
    GeometryData(std::istream& in,bool point,int32_t srid,uint64_t version) {
        auto& d=descriptor; d.rows=read<uint64_t>(in); d.parts=read<uint64_t>(in); d.rings=read<uint64_t>(in); d.vertices=read<uint64_t>(in);
        d.kind=point ? CUGEO_GEOMETRY_CUDA_POINT : CUGEO_GEOMETRY_CUDA_REGION; d.coordinate_stride_bytes=32; d.identity={version,0,version,0,CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID,srid};
        states=array<uint8_t>(in,d.rows); dimensions=array<uint8_t>(in,d.rows);
        if (!point) {
            families=array<uint8_t>(in,d.rows); row_parts=array<uint64_t>(in,d.rows+1); part_rings=array<uint64_t>(in,d.parts+1); ring_coordinates=array<uint64_t>(in,d.rings+1);
            d.families=families.data(); d.families_bytes=families.size(); d.row_parts=row_parts.data(); d.row_parts_bytes=row_parts.size()*8;
            d.part_rings=part_rings.data(); d.part_rings_bytes=part_rings.size()*8; d.ring_coordinates=ring_coordinates.data(); d.ring_coordinates_bytes=ring_coordinates.size()*8;
        }
        coordinates=array<double>(in,d.vertices*4); d.coordinates=coordinates.data(); d.coordinates_bytes=coordinates.size()*8;
        d.states=states.data(); d.states_bytes=states.size(); d.dimensions=dimensions.data(); d.dimensions_bytes=dimensions.size();
    }
};
}
int main(int argc,char** argv) {
    try {
        expect(argc==3,"usage: row_corpus fixture.bin divergences.tsv"); std::ifstream in(argv[1],std::ios::binary);
        auto divergences=load_divergences(argv[2]);
        cugeo_geometry_cuda_fixture::read_header(in, cugeo_geometry_cuda_fixture::Kind::rows); const auto cases=read<uint64_t>(in);
        expect(cases>0,"row fixture declares no comparison datasets");
        auto options=sample_options(); options.point_tile=7; options.work_per_launch=11; options.host_output_bytes=8ull<<20; options.output_rows=100000;
        auto c=create_context(options); uint64_t verified=0,pair_rows=0,selection_rows=0,batches=0;
        for (uint64_t id=0;id<cases;++id) {
            const auto name_size=read<uint32_t>(in); expect(name_size<10000,"unreasonable case name"); std::string name(name_size,' '); in.read(name.data(),name_size);
            const auto psrid=read<int32_t>(in),zsrid=read<int32_t>(in); GeometryData pd(in,true,psrid,id*2+1),zd(in,false,zsrid,id*2+2);
            auto p=upload(c,pd.descriptor),z=upload(c,zd.descriptor);
            std::vector<uint8_t> valid(zd.descriptor.rows); std::vector<int64_t> keys(zd.descriptor.rows);
            for (uint64_t row=0;row<zd.descriptor.rows;++row) { valid[row]=read<uint8_t>(in); keys[row]=read<int64_t>(in); }
            auto k=descriptor<cugeo_geometry_cuda_group_keys>(); k.rows=keys.size(); k.values=keys.data(); k.validity=valid.data(); k.version_hi=id+1;
            auto index=prepare(c,z,k); const auto metadata=info(index); const auto count=read<uint64_t>(in);
            expect(count>0,"row fixture dataset declares no comparison domains");
            for (uint64_t query=0;query<count;++query) {
                auto r=descriptor<cugeo_geometry_cuda_prepared_request>(); r.operation=read<uint32_t>(in); r.operand_order=read<uint32_t>(in);
                r.left_offset=read<uint64_t>(in); r.left_count=read<uint64_t>(in); const auto exists_count=read<uint64_t>(in),not_count=read<uint64_t>(in),pair_count=read<uint64_t>(in);
                std::array<std::vector<uint64_t>,2> expected{array<uint64_t>(in,exists_count),array<uint64_t>(in,not_count)};
                std::vector<std::pair<uint64_t,uint64_t>> expected_pairs(pair_count);
                for (auto& pair:expected_pairs) { pair.first=read<uint64_t>(in); pair.second=read<uint64_t>(in); }
                // A query with divergent pairs expects the exact pair bag, its
                // left rows as EXISTS and the rest of the domain as NOT EXISTS.
                const auto divergent=divergences.find(name+":"+std::to_string(query));
                if (divergent!=divergences.end()) {
                    std::set<std::pair<uint64_t,uint64_t>> pairs(expected_pairs.begin(),expected_pairs.end());
                    for (const auto& [pair,exact]:divergent->second) {
                        expect(pairs.count(pair)!=exact,name+" query "+std::to_string(query)+" divergence does not match the stored pairs");
                        if (exact) pairs.insert(pair); else pairs.erase(pair);
                    }
                    expected_pairs.assign(pairs.begin(),pairs.end());
                    std::set<uint64_t> lefts; for (const auto& pair:pairs) lefts.insert(pair.first);
                    expected[0].assign(lefts.begin(),lefts.end()); expected[1].clear();
                    for (uint64_t row=r.left_offset;row<r.left_offset+r.left_count;++row) if (!lefts.count(row)) expected[1].push_back(row);
                    divergences.erase(divergent);
                }
                r.expected_region_identity=metadata.region_identity; r.expected_key_version_hi=metadata.key_version_hi; r.expected_key_version_lo=metadata.key_version_lo;
                const auto label=name+" query="+std::to_string(query)+" op="+std::to_string(r.operation)+" order="+std::to_string(r.operand_order);
                for (uint32_t consumer=CUGEO_GEOMETRY_CUDA_EXISTS;consumer<=CUGEO_GEOMETRY_CUDA_NOT_EXISTS;++consumer) {
                    r.consumer=consumer; auto out=execute_prepared(c,p,index,r); auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); std::vector<uint64_t> rows(info(out).length);
                    check(cugeo_geometry_cuda_result_copy_selection_host(out.get(),rows.data(),rows.size(),&d),d);
                    expect(rows==expected[consumer-CUGEO_GEOMETRY_CUDA_EXISTS],label+" selection mismatch"); selection_rows+=rows.size();
                }
                r.consumer=CUGEO_GEOMETRY_CUDA_EMIT_PAIRS; auto cursor=create_cursor(c,p,index,r); std::vector<std::pair<uint64_t,uint64_t>> actual;
                const uint64_t capacity=query%3==0 ? 1 : query%3==1 ? 7 : 64;
                do {
                    auto out=next(cursor,capacity); const auto n=info(out).length; std::vector<uint64_t> left(n),right(n); auto d=descriptor<cugeo_geometry_cuda_diagnostic>();
                    check(cugeo_geometry_cuda_result_copy_pairs_host(out.get(),left.data(),right.data(),n,&d),d);
                    for (uint64_t row=0;row<n;++row) actual.emplace_back(left[row],right[row]); ++batches;
                    expect(batches<1000000,"cursor made no bounded progress");
                } while (info(cursor).state==CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE);
                expect(info(cursor).state==CUGEO_GEOMETRY_CUDA_CURSOR_DONE,label+" cursor did not complete");
                std::sort(actual.begin(),actual.end()); expect(actual==expected_pairs,label+" pair row-ID bag mismatch");
                ++verified; pair_rows+=actual.size();
            }
        }
        expect(in.peek()==std::char_traits<char>::eof(),"trailing row fixture bytes");
        expect(divergences.empty(),"divergence of no stored query: "+(divergences.empty() ? std::string() : divergences.begin()->first));
        std::cout<<"{\"datasets\":"<<cases<<",\"operation_order_domains\":"<<verified<<",\"selection_rows\":"<<selection_rows
                 <<",\"pair_rows\":"<<pair_rows<<",\"batches\":"<<batches<<",\"accepted_rejections\":0}\n";
    } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}

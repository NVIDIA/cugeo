// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "relate_observed.h"
#include "relate_source_identity.h"
#include <cstring>

namespace relate_study {

std::vector<SuppliedPair> oracle(const char* path,const std::vector<SuppliedPair>& requested) {
    std::ifstream file(path); std::string line;
    require(bool(file),"missing relation oracle");
    std::vector<SuppliedPair> answer;
    while (std::getline(file,line)) {
        std::istringstream row(line); SuppliedPair p{}; std::string extra;
        require(bool(row>>p.left>>p.right>>p.expected) && !(row>>extra) && p.expected>=-1 && p.expected<=1,
                "invalid relation oracle row");
        const auto i=answer.size();
        require(i<requested.size() && p.left==requested[i].left && p.right==requested[i].right,
                "relation oracle occurrence identity differs");
        answer.push_back(p);
    }
    require(file.eof() && answer.size()==requested.size(),"relation oracle occurrence count differs");
    return answer;
}

std::vector<uint64_t> batches(const char* path,uint64_t page,uint64_t count) {
    std::vector<uint64_t> ends;
    if (path) {
        std::ifstream file(path); std::string line;
        require(bool(file),"missing relation batch boundaries");
        while (std::getline(file,line)) {
            require(!line.empty() && std::all_of(line.begin(),line.end(),[](char c){return c>='0' && c<='9';}),
                    "invalid relation batch boundary");
            const auto end=std::stoull(line);
            require(end>(ends.empty()?0:ends.back()) && end<=count && end-(ends.empty()?0:ends.back())<=page,
                    "relation batch boundary outside range or capacity");
            ends.push_back(end);
        }
        require(file.eof() && !ends.empty() && ends.back()==count,"incomplete relation batch boundaries");
    } else {
        for (uint64_t begin=0;begin<count;) { begin+=std::min(page,count-begin); ends.push_back(begin); }
    }
    return ends;
}

void validate(const Counts& counts) {
    const auto* c=counts.value;
    require(c[shell_tests]==1 && c[shell_rejected]<=1 && c[rectangle_tests]<=1 && c[rectangle_settled]<=c[rectangle_tests] &&
            c[plans]+c[shell_rejected]+c[rectangle_settled]==1 && c[whole_plans]<=c[plans] && c[finalized]==1 && c[refused]<=1,
            "relation admission/final event accounting differs");
    require(c[claimed]==c[planned_items] && c[claimed]==c[executed]+c[skipped] &&
            (!c[plans] || c[planned_items]>0) &&
            (c[whole_plans] ? c[planned_items]==1 : c[planned_items]==c[holder_items]+c[held_items]),
            "relation item range accounting differs");
    if (!c[executed])
        for (unsigned i=ray_edges;i<field_count;++i) require(c[i]==0,"relation work without an executed item");
}

int replay(const Input& input,Buffers& b,uint64_t split,uint64_t page,int32_t srid,uint32_t operation,
           uint32_t assurance,const char* pairs_path,const char* intersects_path,const char* predicate_path,
           const char* batch_path,const char* output_path) {
    require(page>0 && (!split || split<input.keys.size()),"invalid relation capacity or source split");
    const auto requested=read_pairs(pairs_path,false);
    require(requested.front().expected==-1,"relation replay requires separate Intersects and predicate oracles");
    const auto intersection=oracle(intersects_path,requested), predicate=oracle(predicate_path,requested);
    const auto ends=batches(batch_path,page,requested.size());
    std::map<int64_t,uint64_t> rows;
    for (uint64_t i=0;i<input.keys.size();++i) require(rows.emplace(input.keys[i],i).second,"duplicate source occurrence ID");
    std::vector<cugeo_geometry_cuda_region_pair_candidate> mapped;
    for (const auto& p:requested) {
        const auto a=rows.find(p.left),c=rows.find(p.right);
        require(a!=rows.end() && c!=rows.end(),"relation pair has missing source occurrence ID");
        require(!split || (a->second<split && c->second>=split),"relation pair has reversed source roles");
        mapped.push_back({a->second,split ? c->second-split : c->second});
    }
    Input left_input(input,0,split ? split : input.keys.size());
    Input right_input(input,split,split ? input.keys.size()-split : input.keys.size());
    cugeo_geometry_cuda_rt_query_stats left_stats{},right_stats{};
    auto release=[](cugeo_geometry_cuda_rt_query_session* session) {
        STUDY_CALL("preparation_teardown",cugeo_geometry_cuda_rt_release_zones,session);
    };
    using Session=std::unique_ptr<cugeo_geometry_cuda_rt_query_session,decltype(release)>;
    Session left_session(prepare(left_input,b,left_stats,false,srid,assurance,true),release);
    Session right_session(nullptr,release);
    if (split) right_session.reset(prepare(right_input,b,right_stats,false,srid,assurance,true));
    cugeo_geometry_cuda_prepared_view left{}; left.struct_size=sizeof(left); left.abi_version=1;
    require(!STUDY_CALL("prepared_view",cugeo_geometry_cuda_cpp_get_prepared_view,left_session.get(),&left),"missing left prepared view");
    auto right=left;
    if (split) require(!STUDY_CALL("prepared_view",cugeo_geometry_cuda_cpp_get_prepared_view,right_session.get(),&right),"missing right prepared view");
    const auto lt=prepare_topology(left,b,true),rt=split ? prepare_topology(right,b,true) : lt;
    const auto left_states=b.read(left.regions.states,left.regions.rows),right_states=b.read(right.regions.states,right.regions.rows);
    std::vector<uint64_t> left_sources(left.regions.rows),right_sources(right.regions.rows);
    for (uint64_t i=0;i<left_sources.size();++i) left_sources[i]=i;
    for (uint64_t i=0;i<right_sources.size();++i) right_sources[i]=i;
    if (left.source_rows) left_sources=b.read(left.source_rows,left.regions.rows);
    if (right.source_rows) right_sources=b.read(right.source_rows,right.regions.rows);
    const auto left_band=b.read(lt.in_band,left.regions.rows),right_band=b.read(rt.in_band,right.regions.rows);
    const uint64_t capacity=std::min<uint64_t>(page,requested.size());
    size_t bytes=0; ok(STUDY_CALL("relation_scratch",cugeo_geometry_cuda_cpp_region_pair_relate_bytes,capacity,&bytes));
    auto* scratch=b.get<uint8_t>(bytes); auto* pairs=b.get<cugeo_geometry_cuda_region_pair_candidate>(capacity);
    auto* flags=b.get<uint8_t>(cugeo_geometry_cuda_region_pair_flag_bytes(capacity)); auto* observed=b.get<Counts>(capacity);
    auto* control=b.get<cugeo_geometry_cuda_region_pair_control>(1);
    uint64_t lane_count=0; ok(STUDY_CALL("launch_policy",cugeo_geometry_cuda_study_relate_lane_count,&lane_count));
    auto* lane_work=b.get<Counts>(lane_count);
    std::ofstream out(output_path); require(bool(out),"cannot open relation replay output");
    out<<"occurrence\tbatch\tbatch_begin\tbatch_end\tleft\tright\tintersects\tpredicate\treplay\treplay_status\tgrid\tcount_grid\tfinal_grid\tlimit\tvariant\towner_error\terror_left\terror_right\tshipped_error_left\tshipped_error_right";
#define RELATE_STUDY_HEADER(name) out<<"\t" #name;
    RELATE_STUDY_FIELDS(RELATE_STUDY_HEADER)
#undef RELATE_STUDY_HEADER
    out<<'\n';
    uint64_t begin=0,batch=0,unknown=0;
    for (auto end:ends) {
        const auto n=end-begin;
        check(STUDY_CALL("copy_enqueue",cudaMemcpyAsync,pairs,mapped.data()+begin,n*sizeof(*pairs),cudaMemcpyHostToDevice,b.stream));
        ok(STUDY_CALL("control_submit",cugeo_geometry_cuda_cpp_region_pair_reset,control,b.stream));
        cugeo_geometry_cuda_region_pair_work shipped_work{},observed_work{};
        const cugeo_geometry_cuda_region_pair_predicate intersects{CUGEO_GEOMETRY_CUDA_INTERSECTS,0,0};
        ok(STUDY_CALL("intersects_submit",cugeo_geometry_cuda_cpp_region_pair_flags,&left,&lt,&right,&rt,intersects,pairs,n,flags,nullptr,0,control,&shipped_work,b.stream));
        const auto intersection_flags=b.read(flags,n);
        for (uint64_t i=0;i<n;++i) {
            const auto m=mapped[begin+i];
            if (intersection[begin+i].expected>=0 && left_band[m.left] && right_band[m.right])
                require(intersection_flags[i]==intersection[begin+i].expected,"shipped Intersects oracle mismatch");
        }
        ok(STUDY_CALL("control_submit",cugeo_geometry_cuda_cpp_region_pair_reset,control,b.stream));
        ok(STUDY_CALL("relation_submit",cugeo_geometry_cuda_cpp_region_pair_relate,&left,&lt,&right,&rt,operation,pairs,n,flags,scratch,bytes,control,&shipped_work,b.stream));
        const auto shipped=b.read(flags,n); const auto shipped_control=b.read(control,1)[0];
        ok(STUDY_CALL("control_submit",cugeo_geometry_cuda_cpp_region_pair_reset,control,b.stream));
        check(STUDY_CALL("clear_enqueue",cudaMemsetAsync,observed,0,n*sizeof(*observed),b.stream));
        Launch launch{};
        ok(STUDY_CALL("observed_relation_submit",cugeo_geometry_cuda_study_region_pair_relate,&left,&lt,&right,&rt,operation,pairs,n,flags,scratch,bytes,control,&observed_work,b.stream,
            nullptr,nullptr,nullptr,observed,&lane_work,&launch));
        const auto actual=b.read(flags,n); const auto counts=b.read(observed,n); const auto finished=b.read(control,1)[0];
        require(actual==shipped,"observed relation flags differ from shipped owner");
        require(finished.error==shipped_control.error && finished.candidate_fault==shipped_control.candidate_fault,
                "observed relation control differs from shipped owner");
        auto normalized=finished,shipped_normalized=shipped_control;
        if (finished.error==CUGEO_GEOMETRY_CUDA_REGION_PAIR_UNSUPPORTED_NUMERIC) {
            auto diagnosed=[&](const cugeo_geometry_cuda_region_pair_control& c) {
                for (uint64_t i=0;i<n;++i) {
                    const auto m=mapped[begin+i];
                    if (counts[i].value[refused] && c.error_left==left_sources[m.left] && c.error_right==right_sources[m.right])
                        return true;
                }
                return false;
            };
            require(diagnosed(finished) && diagnosed(shipped_control),"relation refusal source lineage differs");
            normalized.error_left=normalized.error_right=shipped_normalized.error_left=shipped_normalized.error_right=0;
        }
        require(std::memcmp(&normalized,&shipped_normalized,sizeof(normalized))==0,"observed relation full control differs");
        require(!finished.candidate_fault && (finished.error==CUGEO_GEOMETRY_CUDA_REGION_PAIR_OK || finished.error==CUGEO_GEOMETRY_CUDA_REGION_PAIR_UNSUPPORTED_NUMERIC),
                "unknown relation control status");
        require(launch.grid && launch.limit && launch.variant>=1 && launch.variant<=2,"missing relation launch policy");
        for (uint64_t i=0;i<n;++i) {
            const auto index=begin+i; const auto& p=requested[index]; const auto m=mapped[index];
            validate(counts[i]);
            const bool null=left_states[m.left]==CUGEO_GEOMETRY_CUDA_NULL || right_states[m.right]==CUGEO_GEOMETRY_CUDA_NULL;
            const int status=null ? 2 : counts[i].value[refused] ? 5 : 0;
            if (status) ++unknown;
            require((intersection[index].expected==-1)==null && (predicate[index].expected==-1)==null,
                    "NULL oracle status differs");
            if (!status) require(actual[i]==predicate[index].expected,"relation PostGIS predicate oracle mismatch");
            out<<index<<'\t'<<batch<<'\t'<<begin<<'\t'<<end<<'\t'<<p.left<<'\t'<<p.right<<'\t'
               <<intersection[index].expected<<'\t'<<predicate[index].expected<<'\t'<<(status ? -1 : int(actual[i]))<<'\t'<<status
               <<'\t'<<launch.grid<<'\t'<<launch.count_grid<<'\t'<<launch.final_grid<<'\t'<<launch.limit<<'\t'<<launch.variant
               <<'\t'<<finished.error<<'\t'<<finished.error_left<<'\t'<<finished.error_right
               <<'\t'<<shipped_control.error_left<<'\t'<<shipped_control.error_right;
            for (auto c:counts[i].value) { out<<'\t'; if (status) out<<-1; else out<<c; }
            out<<'\n';
        }
        begin=end; ++batch;
    }
    out.close(); require(bool(out),"relation replay output write failed");
    int device=0; cudaDeviceProp prop{};
    check(STUDY_CALL("device_query",cudaGetDevice,&device));
    check(STUDY_CALL("device_query",cudaGetDeviceProperties,&prop,device));
    std::cout<<"gpu="<<prop.name<<" relation_pairs="<<requested.size()<<" left_rows="<<left.regions.rows<<" right_rows="<<right.regions.rows
             <<" shared_topology="<<!split<<" batches="<<batch<<" unknown="<<unknown
             <<" assurance="<<assurance<<" policy=instrumented-residency source_sha256="<<RELATE_STUDY_SOURCE_SHA256<<'\n';
    return unknown ? 2 : 0;
}
}

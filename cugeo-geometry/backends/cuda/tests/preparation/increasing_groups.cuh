// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstring>
#include <limits>

namespace increasing_proof {
using Key=std::pair<bool,int64_t>;
enum class Keys { Increasing, Duplicate, Decrease, Null, RepeatedTail };
enum class Geometry { Mixed, Absent, Nan, Infinity };

struct Fixture {
    sx::DeviceArena owner;
    cugeo_geometry_cuda_rt_zones zones{};
    std::vector<int64_t> keys;
    std::vector<uint8_t> valid;
    std::vector<double> points;
    std::vector<uint8_t> point_states,dimensions;
    std::map<Key,uint64_t> codes;
    std::map<Key,int64_t> counts;

    Fixture(uint64_t rows,Keys pattern,Geometry geometry,cudaStream_t stream)
        :keys(rows),valid(rows,1),points(rows*4),point_states(rows,2),dimensions(rows) {
        std::vector<double> coordinates;
        std::vector<uint64_t> row_parts{0},part_rings{0},ring_coordinates{0};
        std::vector<uint8_t> states(rows),families(rows,3),axes(rows,3);
        for (uint64_t row=0;row<rows;++row) {
            keys[row]=row==0 ? INT64_MIN : row+1==rows ? INT64_MAX : int64_t(row)*17-4096;
            if (pattern==Keys::RepeatedTail && row>=128) keys[row]=int64_t(127)*17-4096;
            if (row+1==rows && rows>1) {
                if (pattern==Keys::Duplicate) keys[row]=keys[row-1];
                if (pattern==Keys::Decrease) keys[row]=INT64_MIN;
                if (pattern==Keys::Null) valid[row]=0;
            }
            states[row]=geometry==Geometry::Absent ? uint8_t(row%2) :
                row%11==3 ? 0 : row%11==4 ? 1 : 2;
            const double x=double(rows-1-row)*3;
            points[4*row]=x+.5;points[4*row+1]=.5;
            if (states[row]==2) {
                const double xy[10]={x==0 ? -0.0 : x,-0.0,x+1,0,x+1,1,x,1,x,0};
                for (unsigned vertex=0;vertex<5;++vertex) {
                    coordinates.push_back(xy[2*vertex]);coordinates.push_back(xy[2*vertex+1]);
                    coordinates.push_back(std::numeric_limits<double>::quiet_NaN());
                    coordinates.push_back(INFINITY);
                }
                part_rings.push_back(ring_coordinates.size());
                ring_coordinates.push_back(coordinates.size()/4);
                ++counts[Key{valid[row]!=0,valid[row] ? keys[row] : 0}];
            }
            row_parts.push_back(part_rings.size()-1);
            codes.emplace(Key{valid[row]!=0,valid[row] ? keys[row] : 0},0);
        }
        uint64_t code=0;for (auto& entry:codes) entry.second=code++;
        if (!coordinates.empty()) {
            if (geometry==Geometry::Nan) coordinates[0]=std::numeric_limits<double>::quiet_NaN();
            if (geometry==Geometry::Infinity) coordinates[0]=INFINITY;
        }
        zones.rows=rows;zones.parts=part_rings.size()-1;zones.rings=ring_coordinates.size()-1;
        zones.vertices=coordinates.size()/4;zones.identity={2,0,2,0,1,4326};
        owner.reserve(layout_bytes({coordinates.size()*8,row_parts.size()*8,part_rings.size()*8,
            ring_coordinates.size()*8,rows,rows,rows,rows*8,rows}),64ull<<20,0);
        RunContext context;context.stream=stream;RunScope scope(context);Drain drain;cugeo_geometry_cuda_rt_query_stats stats{};
        #define INPUT(field,type,source) {auto* data=owner.allocate<type>(source.size());upload(data,source.data(),source.size(),stats);zones.field=data;}
        INPUT(coordinates,double,coordinates);INPUT(row_parts,uint64_t,row_parts);
        INPUT(part_rings,uint64_t,part_rings);INPUT(ring_coordinates,uint64_t,ring_coordinates);
        INPUT(states,uint8_t,states);INPUT(families,uint8_t,families);INPUT(dimensions,uint8_t,axes);
        INPUT(ids,int64_t,keys);INPUT(id_valid,uint8_t,valid);
        #undef INPUT
    }

    void verify(const cugeo_geometry_cuda_rt_query_session& session,cudaStream_t stream) const {
        proof::expect(session.groups==codes.size(),"increasing proposal changed the complete group domain");
        std::vector<uint64_t> actual_codes(zones.rows);
        std::vector<int64_t> actual_keys(session.groups);
        std::vector<uint8_t> actual_valid(session.groups);
        if (zones.rows) check(cudaMemcpyAsync(actual_codes.data(),session.codes,zones.rows*8,cudaMemcpyDeviceToHost,stream));
        if (session.groups) {
            check(cudaMemcpyAsync(actual_keys.data(),session.group_keys,session.groups*8,cudaMemcpyDeviceToHost,stream));
            check(cudaMemcpyAsync(actual_valid.data(),session.group_valid,session.groups,cudaMemcpyDeviceToHost,stream));
        }
        check(cudaStreamSynchronize(stream));
        for (const auto& entry:codes) {
            const auto code=entry.second;
            proof::expect(actual_valid[code]==entry.first.first &&
                (!actual_valid[code] || actual_keys[code]==entry.first.second),
                "increasing proposal changed signed keys, NULL grouping or key order");
        }
        for (uint64_t row=0;row<zones.rows;++row)
            proof::expect(actual_codes[row]==codes.at(Key{valid[row]!=0,valid[row] ? keys[row] : 0}),
                "increasing group codes differ from the original-row map oracle");
    }

    void verify_counts(cugeo_geometry_cuda_rt_query_session* session,const cugeo_geometry_cuda_rt_options& options) const {
        const cugeo_geometry_cuda_rt_points probes{points.data(),point_states.data(),dimensions.data(),zones.rows,{1,0,1,0,1,4326}};
        std::vector<int64_t> actual_keys(zones.rows+1),actual_counts(zones.rows+1);
        std::vector<uint8_t> actual_valid(zones.rows+1);
        cugeo_geometry_cuda_rt_query_stats stats{};
        preparation_test::SanitizerBudget budget;
        const auto status=cugeo_geometry_cuda_rt_execute_counts(session,&probes,&zones.identity,&options,actual_keys.data(),
            actual_valid.data(),actual_counts.data(),zones.rows+1,&stats);
        budget.finish();
        if (status) throw std::runtime_error(cugeo_geometry_cuda_rt_query_error());
        auto remaining=counts;
        for (uint64_t row=0;row<stats.output_count;++row) {
            const Key key{actual_valid[row]!=0,actual_valid[row] ? actual_keys[row] : 0};
            const auto found=remaining.find(key);
            proof::expect(found!=remaining.end() && found->second==actual_counts[row],
                "increasing grouping changed a complete count row or multiplicity");
            remaining.erase(found);
        }
        proof::expect(remaining.empty(),"increasing grouping lost a complete count row");
    }
};

void one(uint64_t rows,Keys keys,Geometry geometry,cudaStream_t stream) {
    Fixture fixture(rows,keys,geometry,stream);
    const cugeo_geometry_cuda_rt_options options{preparation_test::memory_cap_with_headroom(2ull<<30),128,32768};
    for (bool proposal:{true,false}) {
        cugeo_geometry_cuda_rt_query_session* raw=nullptr;cugeo_geometry_cuda_rt_query_stats stats{};uint64_t copied=0;
        preparation_test::SanitizerBudget budget;
        preparation_test::GroupingTrace trace;
        const auto status=cugeo_geometry_cuda::preparation::prepare_device(&fixture.zones,&options,stream,nullptr,
            &raw,&stats,&copied,nullptr,proposal);
        const auto observed=trace.finish();
        budget.finish();
        std::unique_ptr<cugeo_geometry_cuda_rt_query_session,decltype(&cugeo_geometry_cuda_rt_release_zones)> session(raw,cugeo_geometry_cuda_rt_release_zones);
        const bool invalid=geometry==Geometry::Nan || geometry==Geometry::Infinity;
        const bool increasing=proposal && rows>1 && keys==Keys::Increasing && !invalid;
        proof::expect(observed.increasing()==increasing,
            "increasing strategy incidence differs from the complete key and geometry proof");
        if (invalid) {
            proof::expect(status==1 && !raw,"key-order proposal bypassed invalid XY validation");
            continue;
        }
        if (status) throw std::runtime_error(cugeo_geometry_cuda_rt_query_error());
        proof::expect(session!=nullptr,"increasing-key preparation did not publish a session");
        fixture.verify(*session,stream);
        using Strategy=preparation_test::GroupingStrategy;
        const auto expected=rows==0 ? Strategy::Empty : rows==1 ? Strategy::Singleton :
            increasing ? Strategy::Increasing : Strategy::Generic;
        proof::expect(observed.strategy()==expected,
            "rejected or unproposed increasing keys did not retain generic grouping");
        if (rows<=257) fixture.verify_counts(session.get(),options);
    }
}

void grid_stride(cudaStream_t stream) {
    constexpr uint64_t rows=32769;
    Fixture fixture(rows,Keys::Increasing,Geometry::Absent,stream);
    sx::DeviceArena output;
    output.reserve(layout_bytes({rows*8,rows*8,rows}),64ull<<20,0);
    cugeo_geometry_cuda_rt_query_session session{};
    session.groups=rows;
    session.codes=output.allocate<uint64_t>(rows);
    session.group_keys=output.allocate<int64_t>(rows);
    session.group_valid=output.allocate<uint8_t>(rows);
    RunContext context;context.stream=stream;RunScope scope(context);Drain drain;
    cugeo_geometry_cuda::preparation::increasing_groups<<<1,128,0,stream>>>(fixture.zones.ids,rows,
        session.codes,session.group_keys,session.group_valid);
    check(cudaGetLastError());
    fixture.verify(session,stream);
}

void run(cudaStream_t stream) {
    grid_stride(stream);
    const uint8_t absent=0;
    proof::expect(!cugeo_geometry_cuda::preparation::increasing_key(nullptr,&absent,0),"NULL proposal recognition read its payload");
    for (uint64_t rows:{0ull,1ull,17ull,257ull})
        for (auto keys:{Keys::Increasing,Keys::Duplicate,Keys::Decrease,Keys::Null})
            one(rows,keys,Geometry::Mixed,stream);
    for (uint64_t rows:{257ull,32769ull})
        for (auto keys:{Keys::Increasing,Keys::Duplicate,Keys::Decrease,Keys::Null})
            one(rows,keys,Geometry::Absent,stream);
    for (uint64_t rows:{257ull,32769ull})
        for (auto geometry:{Geometry::Mixed,Geometry::Absent}) one(rows,Keys::RepeatedTail,geometry,stream);
    for (auto geometry:{Geometry::Nan,Geometry::Infinity})
        for (auto keys:{Keys::Increasing,Keys::RepeatedTail}) one(257,keys,geometry,stream);
}
}

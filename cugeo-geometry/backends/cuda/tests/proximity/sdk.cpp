// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cuda/api.hpp"
#include "../../examples/sample_data.h"
#include "../sdk/row_ordinal_index.hpp"
#include "providers/point_region_continuation.hpp"
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <iostream>
#include <utility>
#include <vector>
using namespace cugeo::geometry::cuda;
using Pair=std::pair<uint64_t,uint64_t>;
struct DrainMetrics { uint64_t launches=0,d2h_bytes=0,scalar_reads=0,candidates=0,refinements=0,matches=0,nexts=0,max_next_launches=0; };
void expect(bool value,const char* why) { if (!value) throw std::runtime_error(why); }
cugeo_geometry_cuda_radius_desc scalar(double value,bool valid=true) {
    auto r=descriptor<cugeo_geometry_cuda_radius_desc>(); r.mode=CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR; r.count=1; r.scalar_value=value; r.scalar_validity=valid; return r;
}

void explicit_pairs_contracts() {
    struct Column {
        std::vector<double> coordinates;
        std::vector<uint8_t> states,dimensions,families;
        std::vector<uint64_t> rows,parts,rings;
        cugeo_geometry_cuda_geometry_desc desc;
        Column(uint64_t n,bool region,bool origin,bool left,uint64_t version):desc(descriptor<cugeo_geometry_cuda_geometry_desc>()) {
            rows.push_back(0);parts.push_back(0);rings.push_back(0);
            for(uint64_t i=0;i<n;++i) {
                states.push_back(i%11==(left ? 1u:3u) ? CUGEO_GEOMETRY_CUDA_NULL:
                                 i%13==(left ? 2u:4u) ? CUGEO_GEOMETRY_CUDA_EMPTY:CUGEO_GEOMETRY_CUDA_NONEMPTY);
                dimensions.push_back(CUGEO_GEOMETRY_CUDA_XY);
                if(region) {
                    families.push_back(3);
                    if(states.back()==CUGEO_GEOMETRY_CUDA_NONEMPTY) {
                        coordinates.insert(coordinates.end(),{3,4,0,0,4,4,0,0,4,5,0,0,3,5,0,0,3,4,0,0});
                        rings.push_back(coordinates.size()/4);parts.push_back(rings.size()-1);
                    }
                    rows.push_back(parts.size()-1);
                } else coordinates.insert(coordinates.end(),{origin ? 0.:3.,origin ? 0.:4.,0,0});
            }
            desc.kind=region ? CUGEO_GEOMETRY_CUDA_REGION:CUGEO_GEOMETRY_CUDA_POINT;desc.rows=n;
            desc.vertices=coordinates.size()/4;desc.coordinate_stride_bytes=32;
            desc.coordinates=coordinates.data();desc.coordinates_bytes=coordinates.size()*8;
            desc.states=states.data();desc.dimensions=dimensions.data();desc.states_bytes=desc.dimensions_bytes=n;
            desc.identity.hi=desc.identity.assurance_hi=version;
            desc.identity.assurance=CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;desc.identity.srid=4326;
            if(region) {
                desc.parts=parts.size()-1;desc.rings=rings.size()-1;desc.families=families.data();desc.families_bytes=n;
                desc.row_parts=rows.data();desc.part_rings=parts.data();desc.ring_coordinates=rings.data();
                desc.row_parts_bytes=rows.size()*8;desc.part_rings_bytes=parts.size()*8;desc.ring_coordinates_bytes=rings.size()*8;
            }
        }
    };
    uint64_t observations=0,version=900;
    for(uint64_t tile:{31ull,129ull}) {
        auto options=sample_options();options.point_tile=tile;options.work_per_launch=1;options.output_rows=4096;
        auto c=create_context(options);
        for(unsigned shape=0;shape<3;++shape)for(uint32_t mode:{uint32_t(CUGEO_GEOMETRY_CUDA_PAIR_ALIGNED),uint32_t(CUGEO_GEOMETRY_CUDA_PAIR_INDEXED),
                                                              uint32_t(CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_LEFT),uint32_t(CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_RIGHT)}) {
            for(uint64_t n:{0ull,1ull,31ull,32ull,33ull,127ull,129ull,257ull}) {
                const bool reverse=shape==2;
                Column left(mode==CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_LEFT ? 1:n,reverse,!reverse,true,++version);
                Column right(mode==CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_RIGHT ? 1:n,shape==1,reverse,false,++version);
                auto a=upload(c,left.desc),b=upload(c,right.desc);
                std::vector<uint64_t> lm(n),rm(n);
                std::vector<double> radii(n);
                std::vector<uint8_t> radius_valid(n,1);
                for(uint64_t i=0;i<n;++i) {
                    lm[i]=mode==CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_LEFT ? 0:i;
                    rm[i]=mode==CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_RIGHT ? 0:i;
                    if(mode==CUGEO_GEOMETRY_CUDA_PAIR_INDEXED) {
                        lm[i]=i%17==0 ? UINT64_MAX:(7*i+3)%n;
                        rm[i]=i%19==0 ? UINT64_MAX:(11*i+5)%n;
                    }
                    switch(i%7) {
                        case 0:radii[i]=std::nextafter(5.,0.);break;
                        case 1:radii[i]=5.;break;
                        case 2:radii[i]=std::nextafter(5.,INFINITY);break;
                        case 3:radii[i]=INFINITY;break;
                        case 4:radii[i]=NAN;break;
                        case 5:radii[i]=-0.;break;
                        default:radii[i]=-1.;radius_valid[i]=0;break;
                    }
                }
                auto request=descriptor<cugeo_geometry_cuda_dwithin_pairs_request>();request.mode=mode;request.pair_count=n;
                if(mode==CUGEO_GEOMETRY_CUDA_PAIR_INDEXED) {
                    request.left_indices=lm.data();request.right_indices=rm.data();
                    request.left_indices_bytes=request.right_indices_bytes=n*8;
                }
                auto verify=[&](cugeo_geometry_cuda_radius_desc radius) {
                    request.radius=radius;auto d=descriptor<cugeo_geometry_cuda_diagnostic>();auto stats=descriptor<cugeo_geometry_cuda_stats>();
                    cugeo_geometry_cuda_result* raw=nullptr;
                    check(cugeo_geometry_cuda_evaluate_dwithin_pairs(c.get(),a.get(),b.get(),&request,&raw,&stats,&d),d);
                    result out(raw);expect(info(out).length==n,"explicit DWithin declared row length");
                    std::vector<uint8_t> values(n),valid(n);
                    check(cugeo_geometry_cuda_result_copy_booleans_host(out.get(),values.data(),valid.data(),n,&d),d);
                    uint64_t candidates=0,matches=0;
                    for(uint64_t i=0;i<n;++i) {
                        const auto li=lm[i],ri=rm[i];const bool column=radius.mode==CUGEO_GEOMETRY_CUDA_RADIUS_PER_PAIR;
                        const bool present=li!=UINT64_MAX && ri!=UINT64_MAX && left.states[li]!=CUGEO_GEOMETRY_CUDA_NULL &&
                            right.states[ri]!=CUGEO_GEOMETRY_CUDA_NULL && (column ? radius_valid[i]:radius.scalar_validity);
                        expect(valid[i]==present,"explicit DWithin strict NULL occurrence");
                        if(present) {
                            const bool nonempty=left.states[li]!=CUGEO_GEOMETRY_CUDA_EMPTY && right.states[ri]!=CUGEO_GEOMETRY_CUDA_EMPTY;
                            // (0,0) to (3,4), or to [3,4] x [4,5], has exact distance 5.
                            const bool expected=nonempty &&
                                (column ? radii[i]:radius.scalar_value)>=5.;
                            expect(values[i]==expected,"explicit DWithin analytical occurrence and exact threshold");
                            candidates+=nonempty;matches+=expected;
                        }
                        ++observations;
                    }
                    expect(stats.candidate_pairs==candidates && stats.matched_pairs==matches,
                           "explicit DWithin public counters match analytical occurrences");
                };
                auto radius=descriptor<cugeo_geometry_cuda_radius_desc>();radius.mode=CUGEO_GEOMETRY_CUDA_RADIUS_PER_PAIR;radius.count=n;
                radius.host_values=radii.data();radius.host_validity=radius_valid.data();
                radius.host_values_bytes=n*8;radius.host_validity_bytes=n;verify(radius);
                if(n==33)for(double value:{0.,5.,double(INFINITY)})verify(scalar(value));
                if(n==33)verify(scalar(-1.,false));
            }
        }
    }
    expect(observations!=0,"explicit analytical DWithin compared no rows");
}
cugeo_geometry_cuda_prepared_request cursor_request(const cugeo::geometry::cuda::index& index,uint32_t order,uint64_t count,double radius=0,bool valid=true) {
    const auto metadata=info(index); auto r=descriptor<cugeo_geometry_cuda_prepared_request>();
    r.operation=CUGEO_GEOMETRY_CUDA_DWITHIN; r.operand_order=order; r.consumer=CUGEO_GEOMETRY_CUDA_EMIT_PAIRS; r.left_count=count;
    r.expected_region_identity=metadata.region_identity; r.expected_key_version_hi=metadata.key_version_hi;
    r.expected_key_version_lo=metadata.key_version_lo; r.radius=scalar(radius,valid); return r;
}
std::vector<Pair> drain(pair_cursor& cursor,uint64_t capacity=1,uint64_t* candidates=nullptr,DrainMetrics* metrics=nullptr) {
    std::vector<Pair> pairs; uint64_t calls=0;
    do {
        auto d=descriptor<cugeo_geometry_cuda_diagnostic>();auto s=descriptor<cugeo_geometry_cuda_stats>();cugeo_geometry_cuda_result* raw=nullptr;
        check(cugeo_geometry_cuda_pair_cursor_next(cursor.get(),capacity,&raw,&s,&d),d);result batch(raw);const auto n=info(batch).length;
        if(candidates)*candidates+=s.candidate_pairs;
        if(metrics){metrics->launches+=s.kernel_launches;metrics->d2h_bytes+=s.d2h_bytes;metrics->scalar_reads+=s.scalar_reads;
            metrics->candidates+=s.candidate_pairs;metrics->refinements+=s.refinement_pairs;metrics->matches+=s.matched_pairs;
            ++metrics->nexts;metrics->max_next_launches=std::max<uint64_t>(metrics->max_next_launches,s.kernel_launches);}
        std::vector<uint64_t> left(n),right(n);
        check(cugeo_geometry_cuda_result_copy_pairs_host(batch.get(),left.data(),right.data(),n,&d),d);
        for(uint64_t i=0;i<n;++i)pairs.emplace_back(left[i],right[i]);
        expect(++calls<1000,"DWithin cursor failed to terminate");
    } while(info(cursor).state!=CUGEO_GEOMETRY_CUDA_CURSOR_DONE);
    std::sort(pairs.begin(),pairs.end()); return pairs;
}
// A saw-tooth ring: 2*teeth edges zigzag between y=-1 and y=+1 as x runs from
// -1 to 1, then the ring closes through (1,2) and (-1,2). Every zigzag edge
// spans y=0, so a Point at (0,0) -- above the zigzag's valley vertex at x=0,
// hence inside -- keeps every membership edge in its Y band: prepared edge
// block pruning cannot shorten the walk. A Point group's walk charges about two
// work units per 32-edge block, so two rings of 2^17 teeth cost about 2^15 units
// per operand order and need continuation launches even at the 8,192-unit cap.
void append_long_saw(std::vector<double>& coordinates,uint64_t teeth,double shift) {
    const auto vertex=[&](double x,double y){coordinates.insert(coordinates.end(),{x+shift,y,0.,0.});};
    for(uint64_t i=0;i<=2*teeth;++i)vertex(-1.+double(i)/double(teeth),i%2?1.:-1.);
    vertex(1.,2.);vertex(-1.,2.);vertex(-1.,-1.);
}
struct LongRingOutcome { std::vector<Pair> forward,reverse;DrainMetrics forward_metrics,reverse_metrics; };
LongRingOutcome run_long_ring(uint64_t work_per_launch,bool exercise_cancel) {
    constexpr uint64_t teeth=uint64_t{1}<<17,vertices=2*teeth+4;
    auto options=sample_options();options.work_per_launch=work_per_launch;options.point_tile=1;options.output_rows=1;
    auto c=create_context(options);
    const double point_coordinates[4]={0.,0.,0.,0.};const uint8_t point_state[1]={CUGEO_GEOMETRY_CUDA_NONEMPTY},point_dimension[1]={0};
    auto pd=descriptor<cugeo_geometry_cuda_geometry_desc>();pd.kind=CUGEO_GEOMETRY_CUDA_POINT;pd.rows=pd.vertices=1;pd.coordinate_stride_bytes=32;
    pd.coordinates=point_coordinates;pd.coordinates_bytes=sizeof(point_coordinates);pd.states=point_state;pd.states_bytes=1;
    pd.dimensions=point_dimension;pd.dimensions_bytes=1;pd.identity.hi=pd.identity.assurance_hi=81;pd.identity.assurance=1;pd.identity.srid=4326;
    std::vector<double> region_coordinates;region_coordinates.reserve(2*vertices*4);
    append_long_saw(region_coordinates,teeth,0.);append_long_saw(region_coordinates,teeth,0.);
    const uint8_t region_states[2]={CUGEO_GEOMETRY_CUDA_NONEMPTY,CUGEO_GEOMETRY_CUDA_NONEMPTY},region_dimensions[2]={0,0},families[2]={3,3},validity[2]={1,1};
    const uint64_t row_parts[3]={0,1,2},part_rings[3]={0,1,2},ring_coordinates[3]={0,vertices,2*vertices};
    const int64_t key_values[2]={41,42};
    auto rd=descriptor<cugeo_geometry_cuda_geometry_desc>();rd.kind=CUGEO_GEOMETRY_CUDA_REGION;rd.rows=rd.parts=rd.rings=2;rd.vertices=2*vertices;rd.coordinate_stride_bytes=32;
    rd.coordinates=region_coordinates.data();rd.coordinates_bytes=region_coordinates.size()*8;rd.states=region_states;rd.states_bytes=2;
    rd.dimensions=region_dimensions;rd.dimensions_bytes=2;rd.families=families;rd.families_bytes=2;rd.row_parts=row_parts;rd.row_parts_bytes=sizeof(row_parts);
    rd.part_rings=part_rings;rd.part_rings_bytes=sizeof(part_rings);rd.ring_coordinates=ring_coordinates;rd.ring_coordinates_bytes=sizeof(ring_coordinates);
    rd.identity.hi=rd.identity.assurance_hi=82;rd.identity.assurance=1;rd.identity.srid=4326;
    auto points=upload(c,pd),regions=upload(c,rd);auto keys=descriptor<cugeo_geometry_cuda_group_keys>();keys.values=key_values;keys.validity=validity;keys.rows=2;keys.version_hi=83;
    auto index=prepare(c,regions,keys);
    LongRingOutcome outcome;
    auto forward=create_cursor(c,points,index,cursor_request(index,CUGEO_GEOMETRY_CUDA_POINT_REGION,1));
    outcome.forward=drain(forward,1,nullptr,&outcome.forward_metrics);
    auto reverse=create_cursor(c,points,index,cursor_request(index,CUGEO_GEOMETRY_CUDA_REGION_POINT,2));
    outcome.reverse=drain(reverse,1,nullptr,&outcome.reverse_metrics);
    expect(outcome.forward_metrics.launches>2 && outcome.reverse_metrics.launches>2,"long-ring case did not exercise continuation");
    expect(outcome.forward_metrics.d2h_bytes>0 && outcome.forward_metrics.scalar_reads>0 && outcome.reverse_metrics.d2h_bytes>0 && outcome.reverse_metrics.scalar_reads>0,
        "long-ring continuation did not report control reads");
    if(exercise_cancel) {
        // A next runs until its page is full or the domain completes, so an
        // ACTIVE cursor is cancelled before its first page is published.
        auto cancelled=create_cursor(c,points,index,cursor_request(index,CUGEO_GEOMETRY_CUDA_POINT_REGION,1));
        auto d=descriptor<cugeo_geometry_cuda_diagnostic>();cugeo_geometry_cuda_result* page=nullptr;
        expect(info(cancelled).state==CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE,"long-ring cursor did not start ACTIVE");
        check(cugeo_geometry_cuda_pair_cursor_cancel(cancelled.get(),&d),d);page=reinterpret_cast<cugeo_geometry_cuda_result*>(1);
        expect(cugeo_geometry_cuda_pair_cursor_next(cancelled.get(),1,&page,nullptr,&d)==CUGEO_GEOMETRY_CUDA_CANCELLED && !page,"long-ring cancellation published a page");
    }
    return outcome;
}
bool same_logical(const DrainMetrics& left,const DrainMetrics& right) {
    return left.candidates==right.candidates && left.refinements==right.refinements && left.matches==right.matches;
}
void long_ring_cursor_contracts() {
    const auto work1=run_long_ring(1,true),work2=run_long_ring(2,false),work128=run_long_ring(128,false);
    const auto work8192=run_long_ring(8192,false);
    const auto admission_max=run_long_ring(UINT64_MAX/(32ull*32ull),false);
    const std::vector<Pair> forward_expected{{0,0},{0,1}},reverse_expected{{0,0},{1,0}};
    const LongRingOutcome* outcomes[]={&work1,&work2,&work128,&work8192,&admission_max};
    for(const auto* outcome:outcomes) {
        expect(outcome->forward==forward_expected,"long-ring capacity-one forward DWithin bag");
        expect(outcome->reverse==reverse_expected,"long-ring capacity-one reverse DWithin bag");
        expect(same_logical(outcome->forward_metrics,work1.forward_metrics),"long-ring forward logical telemetry changed with work quantum");
        expect(same_logical(outcome->reverse_metrics,work1.reverse_metrics),"long-ring reverse logical telemetry changed with work quantum");
        // Persistent-lane cursors read progress once per adaptive launch
        // batch: every ACTIVE next reads at least once and at least once per
        // 64 launches; a page ends only when full or complete.
        for(const auto* m:{&outcome->forward_metrics,&outcome->reverse_metrics}) {
            expect(m->scalar_reads>=m->nexts,"long-ring next without a progress read");
            expect(m->launches<=cugeo_geometry_cuda::cuda_cpp::kPointRegionMaxLaunchesPerCheckpoint*m->scalar_reads,
                "long-ring launches exceed 64 per progress read");
        }
    }
    // Each launch debits at most the work quantum per lane
    // (contracts/query-fragments.md), so a smaller quantum needs more launches
    // for the same long ring.
    expect(work1.forward_metrics.launches>work2.forward_metrics.launches &&
        work2.forward_metrics.launches>work128.forward_metrics.launches,
        "long-ring forward step launches do not follow the work quantum");
    expect(work1.reverse_metrics.launches>work2.reverse_metrics.launches &&
        work2.reverse_metrics.launches>work128.reverse_metrics.launches,
        "long-ring reverse step launches do not follow the work quantum");
    std::cout<<"DWithin quantum step launches: effective-64="<<work1.forward_metrics.launches
        <<" effective-128="<<work2.forward_metrics.launches<<" effective-8192="<<work128.forward_metrics.launches
        <<" capped-8192="<<work8192.forward_metrics.launches<<" maximum-admitted="<<admission_max.forward_metrics.launches
        <<" (control reads "<<work1.forward_metrics.scalar_reads<<'/'<<work128.forward_metrics.scalar_reads<<")\n";
}
void adversarial_index_matches_exact(const context& c) {
    constexpr double radius=.0045;
    std::vector<double> point_coordinates;
    const auto point=[&](double x,double y){point_coordinates.insert(point_coordinates.end(),{x,y,0.,0.});};
    std::vector<double> region_coordinates;
    const auto square=[&](double xmin,double ymin,double xmax,double ymax) {
        const double vertices[5][2]={{xmin,ymin},{xmax,ymin},{xmax,ymax},{xmin,ymax},{xmin,ymin}};
        for(const auto& xy:vertices)region_coordinates.insert(region_coordinates.end(),{xy[0],xy[1],0.,0.});
    };
    const double xmin=.10000000000000003,ymin=.20000000000000004;
    const double xmax=.30000000000000004,ymax=.40000000000000008;
    square(xmin,ymin,xmax,ymax);
    square(10.000000000000002,-1e-12,10.000000000000004,1e-12);
    const double translated=1e12+.1;square(translated,translated,translated+.25,translated+.25);
    square(-5.100000000000001,-3.3000000000000003,-4.900000000000001,-3.1000000000000001);
    point(.2,.3);
    point(std::nextafter(xmax+radius,-INFINITY),.3);
    point(std::nextafter(xmax+radius,INFINITY),.3);
    point(10.000000000000004,2e-12);
    point(translated+.25+radius,translated+.125);
    point(-5.1-radius,-3.2);
    point(100.,-100.);
    point(DBL_MAX,0.); // Outside the finite-bounds policy: retain exact fallback.

    const uint64_t point_rows=point_coordinates.size()/4,region_rows=region_coordinates.size()/20;
    std::vector<uint8_t> point_states(point_rows,CUGEO_GEOMETRY_CUDA_NONEMPTY),point_dimensions(point_rows);
    std::vector<uint8_t> region_states(region_rows,CUGEO_GEOMETRY_CUDA_NONEMPTY),region_dimensions(region_rows),families(region_rows,3);
    std::vector<uint64_t> row_parts(region_rows+1),part_rings(region_rows+1),ring_coordinates(region_rows+1);
    for(uint64_t i=0;i<=region_rows;++i){row_parts[i]=part_rings[i]=i;ring_coordinates[i]=5*i;}
    auto pd=descriptor<cugeo_geometry_cuda_geometry_desc>();pd.kind=CUGEO_GEOMETRY_CUDA_POINT;pd.rows=pd.vertices=point_rows;pd.coordinate_stride_bytes=32;
    pd.coordinates=point_coordinates.data();pd.coordinates_bytes=point_coordinates.size()*8;pd.states=point_states.data();pd.states_bytes=point_states.size();
    pd.dimensions=point_dimensions.data();pd.dimensions_bytes=point_dimensions.size();pd.identity.hi=pd.identity.assurance_hi=31;pd.identity.assurance=1;pd.identity.srid=4326;
    auto rd=descriptor<cugeo_geometry_cuda_geometry_desc>();rd.kind=CUGEO_GEOMETRY_CUDA_REGION;rd.rows=rd.parts=rd.rings=region_rows;rd.vertices=region_coordinates.size()/4;rd.coordinate_stride_bytes=32;
    rd.coordinates=region_coordinates.data();rd.coordinates_bytes=region_coordinates.size()*8;rd.states=region_states.data();rd.states_bytes=region_states.size();
    rd.dimensions=region_dimensions.data();rd.dimensions_bytes=region_dimensions.size();rd.families=families.data();rd.families_bytes=families.size();
    rd.row_parts=row_parts.data();rd.row_parts_bytes=row_parts.size()*8;rd.part_rings=part_rings.data();rd.part_rings_bytes=part_rings.size()*8;
    rd.ring_coordinates=ring_coordinates.data();rd.ring_coordinates_bytes=ring_coordinates.size()*8;rd.identity.hi=rd.identity.assurance_hi=32;rd.identity.assurance=1;rd.identity.srid=4326;
    auto points=upload(c,pd),regions=upload(c,rd);
    std::vector<uint64_t> left,right;
    for(uint64_t p=0;p<point_rows;++p)for(uint64_t r=0;r<region_rows;++r){left.push_back(p);right.push_back(r);}
    auto exact_request=descriptor<cugeo_geometry_cuda_dwithin_pairs_request>();exact_request.mode=CUGEO_GEOMETRY_CUDA_PAIR_INDEXED;exact_request.pair_count=left.size();
    exact_request.left_indices=left.data();exact_request.right_indices=right.data();exact_request.left_indices_bytes=exact_request.right_indices_bytes=left.size()*8;
    exact_request.radius=scalar(radius);auto exact=evaluate_dwithin_pairs(c,points,regions,exact_request);
    std::vector<uint8_t> values(left.size()),validity(left.size());auto diagnostic=descriptor<cugeo_geometry_cuda_diagnostic>();
    check(cugeo_geometry_cuda_result_copy_booleans_host(exact.get(),values.data(),validity.data(),values.size(),&diagnostic),diagnostic);
    std::vector<Pair> expected;
    for(size_t i=0;i<values.size();++i){expect(validity[i]==1,"adversarial exact pair unexpectedly NULL");if(values[i])expected.emplace_back(left[i],right[i]);}
    auto prepared=row_ordinal_index::prepare(c,regions);auto cursor=create_cursor(c,points,prepared,cursor_request(prepared,CUGEO_GEOMETRY_CUDA_POINT_REGION,point_rows,radius));
    uint64_t candidates=0;const auto actual=drain(cursor,left.size(),&candidates);
    expect(actual==expected,"general indexed DWithin dropped an exact-evaluator TRUE pair");
    expect(candidates<left.size(),"general indexed DWithin did not prune any Cartesian candidates");
}
// A region index mixing Point rows (family 1, one single-vertex ring) with a
// Polygon, and the index of a Point column: a Point row's distance is the
// Point/Point distance to its vertex.
// Coordinates sit at least 0.05 from the radius, so the pairs follow from
// the planar distances alone.
void mixed_point_rows(const context& c) {
    constexpr double radius=.35;
    const double point_coordinates[16]={1.,1.3,0.,0., 5.,5.,0.,0., .6,.2,0.,0., 3.,3.,0.,0.};
    const uint8_t point_states[4]={CUGEO_GEOMETRY_CUDA_NONEMPTY,CUGEO_GEOMETRY_CUDA_NONEMPTY,CUGEO_GEOMETRY_CUDA_NONEMPTY,CUGEO_GEOMETRY_CUDA_NONEMPTY},point_dimensions[4]={};
    const double region_coordinates[28]={1.,1.,0.,0., 0.,0.,0.,0., .5,0.,0.,0., .5,.5,0.,0., 0.,.5,0.,0., 0.,0.,0.,0., 5.,5.,0.,0.};
    const uint8_t region_states[3]={CUGEO_GEOMETRY_CUDA_NONEMPTY,CUGEO_GEOMETRY_CUDA_NONEMPTY,CUGEO_GEOMETRY_CUDA_NONEMPTY},region_dimensions[3]={},families[3]={1,3,1};
    const uint64_t row_parts[4]={0,1,2,3},part_rings[4]={0,1,2,3},ring_coordinates[4]={0,1,6,7};
    auto pd=descriptor<cugeo_geometry_cuda_geometry_desc>();pd.kind=CUGEO_GEOMETRY_CUDA_POINT;pd.rows=pd.vertices=4;pd.coordinate_stride_bytes=32;
    pd.coordinates=point_coordinates;pd.coordinates_bytes=sizeof(point_coordinates);pd.states=point_states;pd.states_bytes=4;
    pd.dimensions=point_dimensions;pd.dimensions_bytes=4;pd.identity.hi=pd.identity.assurance_hi=91;pd.identity.assurance=1;pd.identity.srid=4326;
    auto rd=descriptor<cugeo_geometry_cuda_geometry_desc>();rd.kind=CUGEO_GEOMETRY_CUDA_REGION;rd.rows=rd.parts=rd.rings=3;rd.vertices=7;rd.coordinate_stride_bytes=32;
    rd.coordinates=region_coordinates;rd.coordinates_bytes=sizeof(region_coordinates);rd.states=region_states;rd.states_bytes=3;
    rd.dimensions=region_dimensions;rd.dimensions_bytes=3;rd.families=families;rd.families_bytes=3;rd.row_parts=row_parts;rd.row_parts_bytes=sizeof(row_parts);
    rd.part_rings=part_rings;rd.part_rings_bytes=sizeof(part_rings);rd.ring_coordinates=ring_coordinates;rd.ring_coordinates_bytes=sizeof(ring_coordinates);
    rd.identity.hi=rd.identity.assurance_hi=92;rd.identity.assurance=1;rd.identity.srid=4326;
    auto points=upload(c,pd),regions=upload(c,rd);
    const std::vector<Pair> expected{{0,0},{1,2},{2,1}};
    std::vector<uint64_t> left,right;
    for(uint64_t p=0;p<4;++p)for(uint64_t r=0;r<3;++r){left.push_back(p);right.push_back(r);}
    auto pairs=descriptor<cugeo_geometry_cuda_dwithin_pairs_request>();pairs.mode=CUGEO_GEOMETRY_CUDA_PAIR_INDEXED;pairs.pair_count=left.size();
    pairs.left_indices=left.data();pairs.right_indices=right.data();pairs.left_indices_bytes=pairs.right_indices_bytes=left.size()*8;
    pairs.radius=scalar(radius);auto exact=evaluate_dwithin_pairs(c,points,regions,pairs);
    std::vector<uint8_t> values(left.size()),valid(left.size());auto diagnostic=descriptor<cugeo_geometry_cuda_diagnostic>();
    check(cugeo_geometry_cuda_result_copy_booleans_host(exact.get(),values.data(),valid.data(),values.size(),&diagnostic),diagnostic);
    std::vector<Pair> evaluated;
    for(size_t i=0;i<values.size();++i){expect(valid[i]==1,"mixed-row DWithin pair unexpectedly NULL");if(values[i])evaluated.emplace_back(left[i],right[i]);}
    expect(evaluated==expected,"mixed-row DWithin pairs");
    auto index=row_ordinal_index::prepare(c,regions);
    auto forward=create_cursor(c,points,index,cursor_request(index,CUGEO_GEOMETRY_CUDA_POINT_REGION,4,radius));
    expect(drain(forward,2)==expected,"mixed-row DWithin cursor pair bag");
    auto reverse_expected=expected;for(auto& pair:reverse_expected)std::swap(pair.first,pair.second);std::sort(reverse_expected.begin(),reverse_expected.end());
    auto reverse=create_cursor(c,points,index,cursor_request(index,CUGEO_GEOMETRY_CUDA_REGION_POINT,3,radius));
    expect(drain(reverse,2)==reverse_expected,"mixed-row reverse DWithin cursor pair bag");
    // A Point column's index holds its rows as single-vertex region rows.
    const double vertex_coordinates[8]={1.,1.,0.,0., 5.,5.,0.,0.};
    auto vd=pd;vd.rows=vd.vertices=2;vd.coordinates=vertex_coordinates;vd.coordinates_bytes=sizeof(vertex_coordinates);
    vd.states_bytes=vd.dimensions_bytes=2;vd.identity.hi=vd.identity.assurance_hi=94;
    auto vertices=upload(c,vd);
    auto vertex_index=row_ordinal_index::prepare(c,vertices);
    auto vertex_cursor=create_cursor(c,points,vertex_index,cursor_request(vertex_index,CUGEO_GEOMETRY_CUDA_POINT_REGION,4,radius));
    expect(drain(vertex_cursor,2)==std::vector<Pair>{{0,0},{1,1}},"Point-index DWithin cursor pair bag");
    pd.identity.srid=3857;auto foreign=upload(c,pd);auto request=cursor_request(index,CUGEO_GEOMETRY_CUDA_POINT_REGION,4,radius);cugeo_geometry_cuda_pair_cursor* raw=nullptr;
    expect(cugeo_geometry_cuda_pair_cursor_create(c.get(),foreign.get(),index.get(),&request,&raw,nullptr,&diagnostic)==CUGEO_GEOMETRY_CUDA_CRS_MISMATCH && !raw &&
        !std::strcmp(diagnostic.message,"LWGEOM_dwithin: Operation on mixed SRID geometries (Point, 3857) != (Point, 4326)"),
        "mixed-row DWithin CRS diagnostic names the Point row");
}
int main(int argc,char** argv) {
 try {
    const bool explicit_only=argc==2 && !std::strcmp(argv[1],"--explicit");
    expect(argc==1 || explicit_only,"unknown proximity SDK arguments");
    explicit_pairs_contracts();
    if(explicit_only) {std::cout<<"explicit DWithin analytical rows pass\n";return 0;}
    sample_data data; sample_initialize(&data); auto options=sample_options(); options.work_per_launch=1; options.point_tile=3;
    auto c=create_context(options); auto p=upload(c,data.point_desc),z=upload(c,data.region_desc);
    auto keys=descriptor<cugeo_geometry_cuda_group_keys>(); keys.values=data.keys; keys.validity=data.key_validity; keys.rows=2; keys.version_hi=9;
    auto index=prepare(c,z,keys);
    const std::vector<Pair> expected{{0,0},{0,1},{1,0},{5,1},{6,0},{6,1}};
    auto forward=create_cursor(c,p,index,cursor_request(index,CUGEO_GEOMETRY_CUDA_POINT_REGION,7));
    expect(drain(forward,1)==expected,"capacity-one sparse DWithin pair bag");
    auto reverse_expected=expected; for(auto& pair:reverse_expected)std::swap(pair.first,pair.second); std::sort(reverse_expected.begin(),reverse_expected.end());
    auto reverse=create_cursor(c,p,index,cursor_request(index,CUGEO_GEOMETRY_CUDA_REGION_POINT,2));
    expect(drain(reverse,1)==reverse_expected,"reverse-orientation DWithin row IDs");
    std::vector<Pair> dense; for(uint64_t point:{0ull,1ull,2ull,5ull,6ull})for(uint64_t region=0;region<2;++region)dense.emplace_back(point,region);
    auto all=create_cursor(c,p,index,cursor_request(index,CUGEO_GEOMETRY_CUDA_POINT_REGION,7,double(FLT_MAX)));
    expect(drain(all,2)==dense,"dense edge-radius DWithin pair bag");
    auto null_radius=create_cursor(c,p,index,cursor_request(index,CUGEO_GEOMETRY_CUDA_POINT_REGION,7,-1,false));
    expect(info(null_radius).state==CUGEO_GEOMETRY_CUDA_CURSOR_DONE,"NULL radius cursor must publish DONE at creation");
    expect(drain(null_radius).empty() && info(null_radius).state==CUGEO_GEOMETRY_CUDA_CURSOR_DONE,"NULL radius strict empty bag");
    const auto null_receipt=telemetry(null_radius);
    expect(null_receipt.requested_pair_capacity==0 && null_receipt.effective_pair_capacity==0,
        "NULL radius cursor recorded an unallocated page");

    auto zero_desc=data.point_desc; zero_desc.rows=zero_desc.vertices=zero_desc.coordinates_bytes=zero_desc.states_bytes=zero_desc.dimensions_bytes=0;
    zero_desc.coordinates=nullptr; zero_desc.states=nullptr; zero_desc.dimensions=nullptr; auto zero=upload(c,zero_desc);
    auto empty=create_cursor(c,zero,index,cursor_request(index,CUGEO_GEOMETRY_CUDA_POINT_REGION,0));
    expect(info(empty).state==CUGEO_GEOMETRY_CUDA_CURSOR_DONE,"zero-row cursor must publish DONE at creation");
    expect(drain(empty).empty() && info(empty).state==CUGEO_GEOMETRY_CUDA_CURSOR_DONE,"zero-row cursor");
    const auto empty_receipt=telemetry(empty);
    expect(empty_receipt.requested_pair_capacity==0 && empty_receipt.effective_pair_capacity==0,
        "zero-row cursor recorded an unallocated page");

    auto diagnostic=descriptor<cugeo_geometry_cuda_diagnostic>(); cugeo_geometry_cuda_pair_cursor* raw=nullptr;
    data.point_desc.identity.srid=3857; auto foreign=upload(c,data.point_desc);
    auto bad=cursor_request(index,CUGEO_GEOMETRY_CUDA_POINT_REGION,7,-1);
    expect(cugeo_geometry_cuda_pair_cursor_create(c.get(),foreign.get(),index.get(),&bad,&raw,nullptr,&diagnostic)==CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS && !raw &&
        !std::strcmp(diagnostic.message,"Tolerance cannot be less than zero\n"),"negative radius must precede CRS");
    bad.radius=scalar(0);
    expect(cugeo_geometry_cuda_pair_cursor_create(c.get(),foreign.get(),index.get(),&bad,&raw,nullptr,&diagnostic)==CUGEO_GEOMETRY_CUDA_CRS_MISMATCH && !raw,"DWithin cursor CRS guard");
    bad.radius=descriptor<cugeo_geometry_cuda_radius_desc>(); bad.radius.mode=CUGEO_GEOMETRY_CUDA_RADIUS_PER_PAIR;
    expect(cugeo_geometry_cuda_pair_cursor_create(c.get(),p.get(),index.get(),&bad,&raw,nullptr,&diagnostic)==CUGEO_GEOMETRY_CUDA_UNSUPPORTED && !raw,"per-pair cursor radius rejected");
    std::fill(std::begin(data.point_states),std::end(data.point_states),uint8_t(CUGEO_GEOMETRY_CUDA_NULL)); auto nulls=upload(c,data.point_desc);
    auto strict=cursor_request(index,CUGEO_GEOMETRY_CUDA_POINT_REGION,7,-1); auto null_rows=create_cursor(c,nulls,index,strict);
    expect(drain(null_rows).empty(),"NULL rows must suppress radius and CRS errors");
    std::fill(std::begin(data.point_states),std::end(data.point_states),uint8_t(CUGEO_GEOMETRY_CUDA_EMPTY)); auto typed_empty=upload(c,data.point_desc);
    expect(cugeo_geometry_cuda_pair_cursor_create(c.get(),typed_empty.get(),index.get(),&strict,&raw,nullptr,&diagnostic)==CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS && !raw,
        "typed empty must retain negative-radius precedence");
    strict.radius=scalar(0);
    expect(cugeo_geometry_cuda_pair_cursor_create(c.get(),typed_empty.get(),index.get(),&strict,&raw,nullptr,&diagnostic)==CUGEO_GEOMETRY_CUDA_CRS_MISMATCH && !raw,
        "typed empty must retain CRS validation");
    strict.radius=scalar(-1,false); auto null_threshold=create_cursor(c,typed_empty,index,strict);
    expect(drain(null_threshold).empty(),"NULL radius must suppress typed-empty guards");

    adversarial_index_matches_exact(c);
    mixed_point_rows(c);
    long_ring_cursor_contracts();

    auto cancelled=create_cursor(c,p,index,cursor_request(index,CUGEO_GEOMETRY_CUDA_POINT_REGION,7));
    check(cugeo_geometry_cuda_pair_cursor_cancel(cancelled.get(),&diagnostic),diagnostic); cugeo_geometry_cuda_result* none=reinterpret_cast<cugeo_geometry_cuda_result*>(1);
    expect(cugeo_geometry_cuda_pair_cursor_next(cancelled.get(),1,&none,nullptr,&diagnostic)==CUGEO_GEOMETRY_CUDA_CANCELLED && !none,"cancelled cursor published a batch");

    auto tight_options=options; tight_options.output_rows=1; auto tight=create_context(tight_options);
    sample_initialize(&data); auto tp=upload(tight,data.point_desc),tz=upload(tight,data.region_desc); auto ti=prepare(tight,tz,keys);
    auto retry=create_cursor(tight,tp,ti,cursor_request(ti,CUGEO_GEOMETRY_CUDA_POINT_REGION,7)); const auto before=info(retry);
    none=reinterpret_cast<cugeo_geometry_cuda_result*>(1);
    expect(cugeo_geometry_cuda_pair_cursor_next(retry.get(),2,&none,nullptr,&diagnostic)==CUGEO_GEOMETRY_CUDA_CAPACITY && !none,"oversized pair batch not rejected");
    expect(info(retry).state==before.state && info(retry).emitted_rows==before.emitted_rows,"capacity retry advanced cursor");
    expect(drain(retry,1)==expected,"capacity retry lost or duplicated a pending hit");
    std::cout<<"DWithin cursor sparse/dense/capacity-one/orientation/zero/edge/strictness/cancel/retry/general-index/mixed-rows/long-ring pass\n";
 } catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}

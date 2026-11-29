// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "src/device/geographic_rows.cuh"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace rows = cugeo_geometry_cuda::geometry::geographic_rows;
namespace ell = cugeo_geometry_cuda::geometry::spheroid_arc;
namespace arc = cugeo_geometry_cuda::geometry::spherical_arc;
using arc::LonLat;

struct Case { LonLat a,b,c,d; int sphere; double below,above; };
struct Output {
    double lower,upper,minimum_lower,minimum_upper;
    uint64_t distance_flags,minimum_proved,decisions[6],comparisons[6];
};

__device__ uint64_t flags(rows::Measure r) {
    return r.inside_radius | uint64_t(r.unresolved)<<1 | uint64_t(r.invalid)<<2 |
           uint64_t(r.antipodal)<<3 | uint64_t(r.topology_unresolved)<<4;
}

__global__ void evaluate(const Case* cases,Output* out,unsigned count,bool meridian) {
    const unsigned task=blockIdx.x*blockDim.x+threadIdx.x,i=task/32,variant=task%32;
    if (i>=count) return;
    Case c=cases[i];
    if (variant&1) { const auto p=c.a; c.a=c.b; c.b=p; }
    if (variant&2) { const auto p=c.c; c.c=c.d; c.d=p; }
    if (variant&4) { const auto p=c.a,q=c.b; c.a=c.c; c.b=c.d; c.c=p; c.d=q; }
    LonLat* points[]={&c.a,&c.b,&c.c,&c.d};
    for (auto p:points) {
        if (variant&8) p->lat=-p->lat;
        if (variant&16) p->lon=meridian ? -p->lon : p->lon<=0 ? p->lon+180 : p->lon-180;
    }
    const auto mode=c.sphere ? ell::Mode::sphere : ell::Mode::spheroid;
    const auto proof=arc::arc_arc(c.a,c.b,c.c,c.d);
    const auto distance=rows::Metric{bool(c.sphere),false,0.}(c.a,c.b,c.c,c.d);
    out[task].lower=distance.lower; out[task].upper=distance.upper;
    out[task].distance_flags=flags(distance);
    const auto minimum=ell::minimum(c.a,c.b,c.c,c.d,proof,mode);
    out[task].minimum_lower=minimum.lower; out[task].minimum_upper=minimum.upper;
    out[task].minimum_proved=minimum.topology==arc::State::disjoint &&
        minimum.numerical==ell::Numerical::complete && !minimum.inverse_assumption;
    const double radii[]={0.,c.below,c.above,1.,c.below*.25,c.above*2.};
    for (unsigned j=0;j<6;++j) {
        out[task].decisions[j]=flags(rows::Metric{bool(c.sphere),true,radii[j]}(c.a,c.b,c.c,c.d));
        const auto comparison=ell::reduce(ell::within(c.a,c.b,c.c,c.d,proof,radii[j],mode),{},radii[j]);
        out[task].comparisons[j]=uint64_t(comparison.decision) | uint64_t(comparison.guard)<<32;
    }
}

__global__ void guards(uint64_t* out) {
    const unsigned i=threadIdx.x;
    if (i>=4) return;
    const rows::Metric metric{bool(i&1),bool(i&2),0.};
    out[i]=flags(metric({-20.,0.},{20.,0.},{-10.,0.},{10.,0.}));
    out[i+4]=flags(metric({0.,0.},{180.,0.},{-10.,0x1p-1074},{10.,0x1p-1074}));
    out[i+8]=flags(metric({NAN,0.},{20.,0.},{-10.,0x1p-1074},{10.,0x1p-1074}));
    out[i+12]=flags(metric({-20.,0.},{20.,0.},{0.,-1.},{0.,1.}));
    out[i+16]=flags(metric({180.,-20.},{-180.,20.},{-180.,-10.},{180.,10.}));
}

void check(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void require(bool condition,const std::string& label) {
    if (!condition) throw std::runtime_error(label);
}

int main(int argc,char** argv) {
    try {
        const std::string option=argc>2 ? argv[2] : "";
        require(argc==2 || (argc==3 && option=="--corrupt") || (argc==4 && option=="--meridian"),
                "fixture [--corrupt | --meridian outside-fixture]");
        std::vector<Case> cases;
        std::vector<std::string> names;
        std::vector<bool> certified;
        auto read=[&](const char* path,bool certificate) {
            std::ifstream input(path);
            std::string line;
            const size_t first=cases.size();
            while (std::getline(input,line)) {
                std::istringstream fields(line);
                std::string name,token;
                Case c{};
                require(bool(fields>>name),"missing case name");
                double* coordinates[]={&c.a.lon,&c.a.lat,&c.b.lon,&c.b.lat,&c.c.lon,&c.c.lat,&c.d.lon,&c.d.lat};
                for (auto value:coordinates) {
                    require(bool(fields>>token),"missing ordinate");
                    char* end;
                    *value=std::strtod(token.c_str(),&end);
                    require(end==token.c_str()+token.size(),"malformed ordinate");
                }
                require(bool(fields>>c.sphere) && (c.sphere==0 || c.sphere==1),"invalid metric");
                for (auto value:{&c.below,&c.above}) {
                    require(bool(fields>>token),"missing radius");
                    char* end;
                    *value=std::strtod(token.c_str(),&end);
                    require(end==token.c_str()+token.size(),"malformed radius");
                }
                require(!(fields>>token) && c.below>0 && std::nextafter(c.below,INFINITY)==c.above,"invalid adjacent radii");
                cases.push_back(c); names.push_back(name); certified.push_back(certificate);
            }
            require(input.eof() && cases.size()>first,"missing or empty rational fixture");
        };
        read(argv[1],true);
        if (option=="--meridian") read(argv[3],false);
        if (option=="--corrupt") cases.front().below=1.;
        Case* device_cases;
        Output* device_output;
        uint64_t* device_guards;
        std::vector<Output> output(cases.size()*32);
        uint64_t guard_output[20];
        cudaStream_t stream;
        check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        check(cudaMalloc(&device_cases,cases.size()*sizeof(Case)));
        check(cudaMalloc(&device_output,output.size()*sizeof(Output)));
        check(cudaMalloc(&device_guards,sizeof(guard_output)));
        check(cudaMemcpyAsync(device_cases,cases.data(),cases.size()*sizeof(Case),cudaMemcpyHostToDevice,stream));
        evaluate<<<cases.size(),32,0,stream>>>(device_cases,device_output,cases.size(),option=="--meridian");
        check(cudaGetLastError());
        guards<<<1,32,0,stream>>>(device_guards);
        check(cudaGetLastError());
        check(cudaMemcpyAsync(output.data(),device_output,output.size()*sizeof(Output),cudaMemcpyDeviceToHost,stream));
        check(cudaMemcpyAsync(guard_output,device_guards,sizeof(guard_output),cudaMemcpyDeviceToHost,stream));
        check(cudaStreamSynchronize(stream));
        check(cudaFree(device_guards)); check(cudaFree(device_output)); check(cudaFree(device_cases));
        check(cudaStreamDestroy(stream));
        size_t refusals=0;
        for (unsigned i=0;i<output.size();++i) {
            const auto c=cases[i/32];
            const auto& o=output[i];
            // Each minimum lies in (below, above]: every radius of evaluate() is at most below or at least above.
            const bool expected[]={false,false,true,1.>=c.above,false,true};
            const auto label=names[i/32]+" mode "+std::to_string(c.sphere)+" variant "+std::to_string(i%32);
            if (certified[i/32]) {
                // contracts/distance-pairs.md: positive axis Distance and exact inclusive radii.
                require(o.distance_flags==0 && o.lower>0 && o.lower<=c.above && o.upper>=c.below &&
                        o.upper-o.lower<=ell::tolerance,
                        label+": production Distance");
                require(o.minimum_proved && o.minimum_lower>0 && o.minimum_lower<=c.above &&
                        o.minimum_upper>=c.below,label+": unassisted atomic minimum");
                for (unsigned j=0;j<6;++j) {
                    require(o.decisions[j]==uint64_t(expected[j]),label+": production radius "+std::to_string(j));
                    require(o.comparisons[j]==uint64_t(expected[j] ? ell::Within::within : ell::Within::outside),
                            label+": atomic radius "+std::to_string(j));
                }
                continue;
            }
            // contracts/distance-pairs.md: outside a certificate, an answer is exact or a typed refusal.
            const double slack=c.sphere ? 1e-6 : 0.;
            const bool distance_refused=(o.distance_flags&18) || (!c.sphere && !(o.upper-o.lower<=ell::tolerance));
            require(!(o.distance_flags&12) &&
                    (distance_refused || (o.lower<=c.above+slack && o.upper>=c.below-slack)),
                    label+": production Distance outside the certificate");
            refusals+=distance_refused;
            require(!o.minimum_proved || (o.minimum_lower<=c.above && o.minimum_upper>=c.below),
                    label+": atomic minimum outside the certificate");
            for (unsigned j=0;j<6;++j) {
                const bool refused=o.decisions[j]==2 || o.decisions[j]==18;
                require(refused || o.decisions[j]==uint64_t(expected[j]),
                        label+": production radius "+std::to_string(j)+" outside the certificate");
                require(o.comparisons[j]==uint64_t(ell::Within::refine) ||
                        o.comparisons[j]==uint64_t(expected[j] ? ell::Within::within : ell::Within::outside),
                        label+": atomic radius "+std::to_string(j)+" outside the certificate");
                refusals+=refused+(o.comparisons[j]==uint64_t(ell::Within::refine));
            }
        }
        for (unsigned i=0;i<4;++i) {
            require((guard_output[i]&1) && (guard_output[i+12]&1),"overlap or crossing");
            require(guard_output[i+4]&8,"true antipodal guard");
            require(guard_output[i+8]&4,"invalid coordinate guard");
            require(guard_output[i+16]==1,"same-meridian overlap");
        }
        std::printf("PASS %zu rational metric rows (%zu certified), %zu transformed minima, %zu radius comparisons, "
                    "%zu typed refusals outside the certificate, 20 guards\n",
                    cases.size(),size_t(std::count(certified.begin(),certified.end(),true)),output.size(),
                    output.size()*12,refusals);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr,"FAIL %s\n",e.what());
        return 1;
    }
}

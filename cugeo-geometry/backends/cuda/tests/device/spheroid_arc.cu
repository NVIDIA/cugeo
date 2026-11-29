// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "src/geometry/spheroid_arc.cuh"

#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ell = cugeo_geometry_cuda::geometry::spheroid_arc;
namespace sphere = cugeo_geometry_cuda::geometry::spherical_arc;
using sphere::LonLat;
using sphere::State;

namespace {
#include "tests/geometry/fixtures/spheroid-arcs/mode_expected.hpp"

struct Row { LonLat a,b,c,d; double expected; };
struct Output { ell::Result variants[8], wrapper, wide; };
struct WideInverse {
    __device__ ell::detail::Sample operator()(LonLat a,LonLat b,double requested_error) const {
        auto sample=ell::detail::PointInverse{ell::Mode::spheroid}(a,b,requested_error);
        sample.distance.lo=fmax(0.,sample.distance.lo-.001);
        sample.distance.hi+=.001;
        return sample;
    }
};
struct InvalidEnvelope {
    __device__ ell::detail::Sample operator()(LonLat,LonLat,double) const { return {{1.,0.},false}; }
};

constexpr unsigned comparisons_per_row = 10;
__global__ void compare(const Row* rows,Output* outputs,unsigned count) {
    const unsigned task=blockDim.x*blockIdx.x+threadIdx.x;
    const unsigned i=task/comparisons_per_row,j=task%comparisons_per_row;
    if (i>=count) return;
    const Row row=rows[i];
    const State known=row.expected==0 ? State::intersects : State::disjoint;
    if (j==8) {
        outputs[i].wrapper=ell::arc_arc(row.a,row.b,row.c,row.d);
        return;
    }
    if (j==9) {
        outputs[i].wide=ell::minimum(row.a,row.b,row.c,row.d,
            sphere::Closest{known,0.,row.a,row.c},ell::Mode::spheroid,WideInverse{});
        return;
    }
    LonLat a=j&1 ? row.b : row.a,b=j&1 ? row.a : row.b;
    LonLat c=j&2 ? row.d : row.c,d=j&2 ? row.c : row.d;
    if (j&4) { const auto x=a,y=b; a=c; b=d; c=x; d=y; }
    auto proof=sphere::arc_arc(a,b,c,d);
    outputs[i].variants[j]=ell::minimum(a,b,c,d,proof);
}

struct MeridianAngle { double lo,hi; };
struct Special {
    ell::Result distances[12];
    MeridianAngle meridian_angles[4];
};

__global__ void modes(Special* special) {
    auto& outputs=special->distances;
    const LonLat p{0.,60.},a{-20.,0.},b{20.,0.};
    const LonLat start[]={{13.,-20.},{13.,80.},{-180.,-75.},{13.,-0x1p-1074}};
    const LonLat end[]={{13.,17.},{-167.,75.},{0.,-80.},{13.,0x1p-1074}};
    for (unsigned i=0;i<4;++i) {
        auto arc=sphere::detail::arc(sphere::detail::position(start[i]),sphere::detail::position(end[i]));
        const auto theta=ell::detail::frame(arc).theta;
        special->meridian_angles[i]={theta.lo,theta.hi};
    }
    outputs[0]=ell::point_arc(p,a,b,ell::Mode::sphere);
    outputs[1]=ell::point_arc(p,a,b);
    outputs[2]=ell::point_arc({0.,1.},a,b);
    outputs[3]=ell::point_arc({1.,0.},{0.,0.},{2.,0.});
    outputs[4]=ell::point_arc({0.,1.},{0.,0.},{180.,0.});
    outputs[5]=ell::point_arc({NAN,0.},a,b);
    outputs[6]=ell::minimum(p,p,{-20.,1.},{20.,2.},{State::unresolved,NAN,{},{}});
    outputs[7]=ell::arc_arc({0.,0.},{40.,0.},{0.,.001},{40.,.001},ell::Mode::sphere);
    outputs[8]=ell::point_arc({180.,60.},{160.,0.},{-160.,0.},ell::Mode::sphere);
    outputs[9]=ell::arc_arc({0.,0.},{0.,0.},{180.,0.},{180.,0.});
    outputs[10]=ell::minimum(p,p,a,b,{State::disjoint,0.,p,a},ell::Mode::spheroid,InvalidEnvelope{});
    outputs[11]=ell::arc_arc({0.,0.},{.0001,0.},{.0002,0.},{.0003,0.});
}

void checked(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void require(bool condition,const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

int run(const char* path,bool corrupt) {
    std::ifstream input(path);
    std::vector<Row> rows;
    std::vector<std::string> names;
    std::string name;
    Row row;
    while (input>>name>>row.a.lon>>row.a.lat>>row.b.lon>>row.b.lat
                      >>row.c.lon>>row.c.lat>>row.d.lon>>row.d.lat>>row.expected) {
        names.push_back(name); rows.push_back(row);
    }
    require(input.eof() && !rows.empty(),"missing, empty or malformed independent fixture");
    if (corrupt) rows.front().expected+=1.;
    const ell::Result unwritten{State::disjoint,ell::Numerical::precision,NAN,NAN,0,false};
    Output initial{};
    std::fill_n(initial.variants,8,unwritten);
    initial.wrapper=initial.wide=unwritten;
    std::vector<Output> output(rows.size(),initial);
    Special modes_output{};
    std::fill_n(modes_output.distances,12,unwritten);
    for (auto& angle : modes_output.meridian_angles) angle={NAN,NAN};
    Row* device_rows=nullptr;
    Output* device_outputs=nullptr;
    Special* device_modes=nullptr;
    cudaStream_t stream;
    checked(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    checked(cudaMalloc(&device_rows,rows.size()*sizeof(Row)));
    checked(cudaMalloc(&device_outputs,rows.size()*sizeof(Output)));
    checked(cudaMalloc(&device_modes,sizeof(Special)));
    checked(cudaMemcpyAsync(device_outputs,output.data(),output.size()*sizeof(Output),cudaMemcpyHostToDevice,stream));
    checked(cudaMemcpyAsync(device_modes,&modes_output,sizeof(modes_output),cudaMemcpyHostToDevice,stream));
    checked(cudaMemcpyAsync(device_rows,rows.data(),rows.size()*sizeof(Row),cudaMemcpyHostToDevice,stream));
    compare<<<(rows.size()*comparisons_per_row+31)/32,32,0,stream>>>(device_rows,device_outputs,rows.size());
    checked(cudaGetLastError());
    modes<<<1,1,0,stream>>>(device_modes);
    checked(cudaGetLastError());
    const auto& special=modes_output.distances;
    checked(cudaMemcpyAsync(output.data(),device_outputs,output.size()*sizeof(Output),cudaMemcpyDeviceToHost,stream));
    checked(cudaMemcpyAsync(&modes_output,device_modes,sizeof(modes_output),cudaMemcpyDeviceToHost,stream));
    checked(cudaStreamSynchronize(stream));
    checked(cudaFree(device_modes));
    checked(cudaFree(device_outputs));
    checked(cudaFree(device_rows));
    checked(cudaStreamDestroy(stream));
    unsigned long long samples=0,maximum_samples=0;
    double maximum_width=0.;
    unsigned wrappers=0,uncertainties=0;
    unsigned failures=0;
    auto check=[&](bool condition,const std::string& message) {
        if (!condition) { ++failures; std::fprintf(stderr,"FAIL %s\n",message.c_str()); }
    };
    for (size_t i=0;i<rows.size();++i) {
        for (unsigned j=0;j<8;++j) {
            const auto r=output[i].variants[j];
            const auto label=names[i]+" permutation "+std::to_string(j);
            std::printf("%s %.17g %.17g %llu %u %u\n",label.c_str(),r.lower,r.upper,r.samples,
                        static_cast<unsigned>(r.topology),static_cast<unsigned>(r.numerical));
            check(r.numerical==ell::Numerical::complete,label+": precision target");
            check(!r.inverse_assumption,label+": certified WGS84 Point samples");
            // contracts/spheroid-arcs.md: distance enclosure and independent oracle uncertainty.
            check(r.lower>=0 && r.upper>=r.lower && r.upper-r.lower<=ell::tolerance,label+": interval width");
            check(r.lower<=rows[i].expected+oracle_uncertainty && r.upper>=rows[i].expected-oracle_uncertainty,label+": independent minimum");
            if (rows[i].expected==0)
                check(r.lower==0 && r.upper==0 && !std::signbit(r.upper),label+": topology zero");
            samples+=r.samples; maximum_samples=std::max(maximum_samples,r.samples);
            maximum_width=std::max(maximum_width,r.upper-r.lower);
        }
        const auto wrapper=output[i].wrapper;
        check(wrapper.topology==(rows[i].expected==0 ? State::intersects : State::disjoint),
              names[i]+": unassisted topology");
        if (wrapper.topology==State::disjoint || wrapper.topology==State::intersects) {
            check(wrapper.numerical==ell::Numerical::complete,names[i]+": wrapper precision");
            check(!wrapper.inverse_assumption,names[i]+": wrapper Point certificate");
            check(wrapper.lower<=rows[i].expected+oracle_uncertainty && wrapper.upper>=rows[i].expected-oracle_uncertainty,names[i]+": wrapper minimum");
            ++wrappers;
        } else check(std::isnan(wrapper.lower) && std::isnan(wrapper.upper),names[i]+": unresolved topology");
        const auto wide=output[i].wide;
        if (wide.numerical==ell::Numerical::precision) {
            check(wide.lower<=rows[i].expected+oracle_uncertainty && wide.upper>=rows[i].expected-oracle_uncertainty,names[i]+": uncertainty enclosure");
            ++uncertainties;
        }
    }
    const long double radians=std::acos(-1.L)/180.L;
    const long double degrees[]={37.L,25.L,25.L,2.L*0x1p-1074L};
    for (unsigned i=0;i<4;++i) {
        const auto range=modes_output.meridian_angles[i];
        const long double expected=degrees[i]*radians;
        check(range.lo<=expected && range.hi>=expected && range.hi-range.lo<=1e-13,
              "meridian angular extent "+std::to_string(i));
    }
    require(uncertainties!=0,"wide inverse envelope did not reach precision handling");
    const double spherical=6378137.*(1-1/(3*298.257223563))*std::acos(-1.)/3;
    const double expected[]={spherical,meridian_sixty,meridian_one,0.};
    for (unsigned i=0;i<4;++i)
        require(special[i].numerical==ell::Numerical::complete && special[i].lower<=expected[i]+oracle_uncertainty &&
                special[i].upper>=expected[i]-oracle_uncertainty,"mode, latitude or axis-order minimum");
    require(special[4].topology==State::antipodal && special[5].topology==State::invalid &&
            special[6].topology==State::unresolved,"preserved topology states");
    const double more_expected[]={spherical/60000,spherical,half_meridian};
    for (unsigned i=0;i<3;++i)
        require(special[i+7].numerical==ell::Numerical::complete && special[i+7].lower<=more_expected[i]+oracle_uncertainty &&
                special[i+7].upper>=more_expected[i]-oracle_uncertainty,"sphere arc, dateline or cut-locus minimum");
    require(special[10].numerical==ell::Numerical::precision && special[10].lower==0 &&
            std::isinf(special[10].upper),"invalid inverse envelope must preserve uncertainty");
    require(!special[0].inverse_assumption && !special[1].inverse_assumption,
            "axis minima use unconditional meridian bounds in both modes");
    require(special[11].numerical==ell::Numerical::complete && !special[11].inverse_assumption &&
            special[11].lower>0,"short chord-only disjoint arcs record no inverse assumption");
    std::printf("%s %zu rows, %zu permutations, %u wrappers, %u wide-envelope cases; samples %llu max %llu; width %.9g m\n",
                failures ? "FAIL" : "PASS",
                rows.size(),rows.size()*8,wrappers,uncertainties,samples,maximum_samples,maximum_width);
    require(failures==0,std::to_string(failures)+" failed comparisons");
    return 0;
}
} // namespace

int main(int argc,char** argv) {
    try {
        require(argc==2 || (argc==3 && std::string(argv[2])=="--corrupt"),"fixture [--corrupt]");
        return run(argv[1],argc==3);
    } catch (const std::exception& error) {
        std::fprintf(stderr,"FAIL %s\n",error.what());
        return 1;
    }
}

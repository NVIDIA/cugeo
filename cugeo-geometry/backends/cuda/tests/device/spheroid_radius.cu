// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "src/geometry/spheroid_arc.cuh"

#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace ell = cugeo_geometry_cuda::geometry::spheroid_arc;
namespace sphere = cugeo_geometry_cuda::geometry::spherical_arc;
using sphere::LonLat;
using sphere::State;

namespace {
struct Atom { LonLat a,b,c,d; };
struct RadiusRow {
    const char* name;
    Atom atoms[2];
    unsigned count;
    double radius;
    bool truth;
    ell::Within fine;
    bool require_refine;
    State topology;
};
#include "tests/geometry/fixtures/spheroid-radius/cases.hpp"
constexpr unsigned count=sizeof(radius_rows)/sizeof(RadiusRow);
struct Output { ell::Comparison fine[8],coarse[8],left_identity[8],right_identity[8]; };
using Guards=std::array<ell::Comparison,27>;

struct EquatorRadius {
    static constexpr bool available=true;
    __device__ ell::detail::Bound operator()(double,double y,double radius) const {
        using namespace cugeo_geometry_cuda::geography::threshold;
        const Ball angle=degree_radians(add(exact(3.),multiply(exact(2.),exact(y))));
        const Ball delta=subtract(multiply(exact(6378137.),angle),exact(radius));
        return {lower(delta),__dadd_ru(__dadd_ru(delta.center.hi,delta.center.lo),delta.error)};
    }
};

struct ContradictoryRadius {
    static constexpr bool available=true;
    __device__ ell::detail::Bound operator()(double x,double y,double radius) const {
        return y==0. ? EquatorRadius{}(x,y,radius) : ell::detail::Bound{1e9,1e9};
    }
};

// Euclidean distance from (v*s,0) to (3*v*w/8,D): d²=D²+v²*(s-3*w/8)².
// Here w=2^-20 rad, D=2^20 m and v²=4e13 m²/rad². Its unique interior
// minimum is D; speed v<6400000 and (d²)''=8e13<8*1.061e13.
struct InteriorMetric {
    static constexpr double radius=0x1p20, width=0x1p-20;
    __device__ ell::detail::Bound operator()(double,double y,double r) const {
        using namespace cugeo_geometry_cuda::geography::threshold;
        const Ball offset=multiply(exact(width),subtract(exact(y),exact(.375)));
        const Ball distance=square_root(add(square(exact(radius)),multiply(exact(4e13),square(offset))));
        const Ball delta=subtract(distance,exact(r));
        return {lower(delta),__dadd_ru(__dadd_ru(delta.center.hi,delta.center.lo),delta.error)};
    }
};
struct Certificates {
    ell::Comparison atom,unions[4];
    bool interior_excluded,interior_consistent;
    unsigned interior_samples;
    double interior_lower,interior_upper;
};
__global__ void certificates(Certificates* output) {
    const LonLat origin{0.,0.},a{3.,0.},b{3.+0x1p-30,0.};
    const double radius=0x1.46219e3b78926p+18;
    const auto proof=sphere::arc_arc(origin,origin,a,b);
    const auto atom=ell::within(origin,origin,a,b,proof,radius,ell::Mode::spheroid,
                              ell::detail::GeometricInverse{},0.,ContradictoryRadius{});
    const auto within=ell::within(origin,origin,origin,origin,
                                 {State::intersects,0.,origin,origin},radius);
    const auto outside=ell::classify({State::disjoint,ell::Numerical::complete,
                                     radius+1.,radius+2.,0,false},radius);
    output->atom=atom;
    output->unions[0]=ell::reduce(atom,within,radius);
    output->unions[1]=ell::reduce(within,atom,radius);
    output->unions[2]=ell::reduce(atom,outside,radius);
    output->unions[3]=ell::reduce(outside,atom,radius);
    InteriorMetric metric;
    const ell::detail::Bound broad{InteriorMetric::radius-1.,InteriorMetric::radius+1.};
    const ell::detail::Cell cell{broad,broad,broad,broad};
    const double penalty=ell::detail::corner_penalty(0.,InteriorMetric::width);
    const auto residual=ell::detail::residual_corners(cell,{0.,0.},{0.,1.},InteriorMetric::radius,penalty,metric);
    output->interior_excluded=ell::detail::excludes_radius(residual.least_lower,InteriorMetric::radius,penalty);
    output->interior_consistent=residual.consistent;
    output->interior_samples=residual.samples;
    output->interior_lower=residual.least_lower;
    output->interior_upper=residual.least_upper;
}

struct CertifiedInverse {
    __device__ ell::detail::Sample operator()(LonLat a,LonLat b,double error) const {
        if (a.lon==b.lon) {
            const double low=fmin(a.lat,b.lat),high=fmax(a.lat,b.lat);
            for (const auto& certificate:meridian_certificates)
                if (low==certificate.a && high==certificate.b)
                    return {{fmax(0.,__dsub_rd(certificate.lower,error)),
                             __dadd_ru(certificate.upper,error)},false};
        }
        return ell::detail::GeometricInverse{}(a,b,error);
    }
};
struct AssumedZero {
    __device__ ell::detail::Sample operator()(LonLat,LonLat,double) const { return {{0.,0.},true}; }
};
struct InvalidMeridian {
    __device__ ell::detail::Sample operator()(LonLat a,LonLat b,double error) const {
        if (a.lon==0 && b.lon==0) return {{1.,0.},false};
        return CertifiedInverse{}(a,b,error);
    }
};

struct OverstatedMeridian {
    __device__ ell::detail::Sample operator()(LonLat a,LonLat b,double error) const {
        auto sample=CertifiedInverse{}(a,b,error);
        if (a.lon==0 && b.lon==0) {
            sample.distance.lo+=.01;
            sample.distance.hi+=.01;
        }
        return sample;
    }
};

__device__ Atom permute(Atom row,unsigned j) {
    if (j&1) { const auto p=row.a; row.a=row.b; row.b=p; }
    if (j&2) { const auto p=row.c; row.c=row.d; row.d=p; }
    if (j&4) { const auto a=row.a,b=row.b; row.a=row.c; row.b=row.d; row.c=a; row.d=b; }
    return row;
}
__global__ void compare(const RadiusRow* rows,Output* output) {
    const unsigned i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i>=count) return;
    const auto row=rows[i];
    for (unsigned j=0;j<8;++j) {
        for (unsigned coarse=0;coarse<2;++coarse) {
            ell::Comparison combined{};
            for (unsigned k=0;k<row.count;++k) {
                const auto atom=permute(row.atoms[j&1 ? row.count-1-k : k],j);
                auto proof=sphere::arc_arc(atom.a,atom.b,atom.c,atom.d);
                proof.state=row.topology;
                const auto r=ell::within(atom.a,atom.b,atom.c,atom.d,proof,row.radius,
                                         ell::Mode::spheroid,CertifiedInverse{},coarse ? .001 : 0.);
                combined=ell::reduce(combined,r,row.radius);
            }
            (coarse ? output[i].coarse[j] : output[i].fine[j])=combined;
            if (!coarse) {
                output[i].left_identity[j]=ell::reduce(ell::Comparison{},combined,row.radius);
                output[i].right_identity[j]=ell::reduce(combined,ell::Comparison{},row.radius);
            }
        }
    }
}
__global__ void boundaries(ell::Comparison* output) {
    const LonLat p{1.,.002},a{.997,0.},b{1.003,0.};
    const auto proof=sphere::Closest{State::disjoint,0.,p,{1.,0.}};
    double radius=0.;
    for (const auto& certificate:meridian_certificates)
        if (certificate.a==0 && certificate.b==p.lat) radius=certificate.lower;
    output[0]=ell::within(p,p,a,b,proof,-1.);
    output[1]=ell::within(p,p,a,b,proof,NAN);
    output[2]=ell::within(p,p,a,b,proof,INFINITY);
    output[3]=ell::within(p,p,a,b,proof,222.,ell::Mode::spheroid,CertifiedInverse{},-1.);
    output[4]=ell::within(p,p,a,b,{State::invalid,NAN,{},{}},222.);
    output[5]=ell::within(p,p,{.997,1.},{1.003,2.},{State::unresolved,NAN,{},{}},222.);
    output[6]=ell::within(p,p,a,b,{State::antipodal,NAN,{},{}},222.);
    output[7]=ell::within(p,p,a,b,proof,radius,ell::Mode::spheroid,AssumedZero{},0.);
    output[8]=ell::within(p,p,a,b,proof,radius,ell::Mode::spheroid,InvalidMeridian{},0.);
    const auto zero=ell::within(a,b,p,p,{State::intersects,0.,p,p},0.);
    const auto numeric=ell::classify({State::disjoint,ell::Numerical::precision,0.,2.,0,false},0.);
    const auto outside=ell::classify({State::disjoint,ell::Numerical::complete,2.,3.,0,false},1.);
    output[9]=ell::reduce(zero,numeric,0.);
    output[10]=ell::reduce(numeric,outside,1.);
    output[11]=ell::reduce(outside,numeric,1.);
    output[12]=ell::classify({State::disjoint,ell::Numerical::complete,1.,1.,0,false},1.);
    output[13]=ell::classify({State::disjoint,ell::Numerical::complete,1.,2.,0,false},1.);
    output[14]=ell::within(p,p,a,b,proof,radius,ell::Mode::spheroid,
                            ell::detail::PointInverse{ell::Mode::spheroid},0.);
    const LonLat tiny{0.,1e-6},left{-.0001,0.},right{.0001,0.};
    const auto disjoint=sphere::Closest{State::disjoint,0.,tiny,{0.,0.}};
    output[15]=ell::within(tiny,tiny,left,right,disjoint,.2,ell::Mode::sphere);
    output[16]=ell::within(tiny,tiny,left,right,disjoint,.05,ell::Mode::sphere);
    output[17]=ell::reduce(ell::Comparison{},ell::Comparison{},0.);
    const auto native=radius_rows[0].atoms[0];
    double floor=0.;
    for (const auto& certificate:meridian_certificates)
        if (certificate.a==native.a.lat && certificate.b==native.c.lat) floor=certificate.lower;
    output[18]=ell::within(native.a,native.b,native.c,native.d,
        {State::disjoint,0.,native.a,native.c},floor,ell::Mode::spheroid,OverstatedMeridian{},0.);
    const LonLat origin{0.,0.},far{.143281,0.},near{.001,0.};
    const auto collinear=sphere::Closest{State::disjoint,0.,origin,near};
    output[19]=ell::within(origin,origin,far,near,collinear,15950.,ell::Mode::spheroid,AssumedZero{},0.);
    output[20]=ell::within(origin,origin,far,near,collinear,15950.,ell::Mode::spheroid,
                            ell::detail::PointInverse{ell::Mode::spheroid},0.);
    const LonLat eq_near{3.,0.},eq_far{5.,0.};
    const auto equator=sphere::arc_arc(origin,origin,eq_near,eq_far);
    const double below=0x1.46219e3b78925p+18,above=0x1.46219e3b78926p+18;
    output[21]=ell::within(origin,origin,eq_near,eq_far,equator,below,ell::Mode::spheroid,
                           ell::detail::CertifiedPointInverse{},1e-9);
    output[22]=ell::within(origin,origin,eq_near,eq_far,equator,below,ell::Mode::spheroid,
                           ell::detail::CertifiedPointInverse{},1e-9,EquatorRadius{});
    output[23]=ell::within(origin,origin,eq_near,eq_far,equator,above,ell::Mode::spheroid,
                           ell::detail::CertifiedPointInverse{},1e-9,EquatorRadius{});
    output[24]=ell::reduce(output[22],ell::Comparison{},below);
    output[25]=ell::reduce(output[22],output[21],below);
    output[26]=ell::classify(output[22].bounds,above);
}
void checked(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void require(bool condition,const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}
void check_certificates() {
    Certificates* device=nullptr;
    Certificates output;
    checked(cudaMalloc(&device,sizeof(Certificates)));
    checked(cudaMemset(device,0,sizeof(Certificates)));
    certificates<<<1,1>>>(device);
    checked(cudaGetLastError());
    checked(cudaMemcpy(&output,device,sizeof(output),cudaMemcpyDeviceToHost));
    checked(cudaFree(device));
    const auto atom=output.atom;
    require(atom.guard==ell::Guard::none && atom.bounds.topology==State::disjoint &&
            atom.bounds.numerical==ell::Numerical::precision && atom.decision==ell::Within::refine &&
            atom.bounds.lower==0. && std::isinf(atom.bounds.upper) && atom.bounds.excluded_radius<0.,
            "contradictory corner invalidates the atom before using another residual");
    for (unsigned i=0;i<4;++i)
        require(output.unions[i].decision==(i<2 ? ell::Within::within : ell::Within::refine),
                "union absorbs a contradictory atom only with a certified within");
    require(output.interior_consistent && output.interior_samples>0 && output.interior_lower>0. &&
            output.interior_upper>0.,"interior metric has certified positive corner residuals");
    require(!output.interior_excluded,"strict cell certificate retains the known interior minimum at the radius");
    std::printf("PASS contradictory atom, four unions, interior metric residual [%.17g,%.17g]\n",
                output.interior_lower,output.interior_upper);
}
int run(bool corrupt) {
    check_certificates();
    RadiusRow* rows=nullptr;
    Output* results=nullptr;
    ell::Comparison* special=nullptr;
    cudaStream_t stream;
    checked(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    checked(cudaMalloc(&rows,sizeof(radius_rows)));
    checked(cudaMalloc(&results,count*sizeof(Output)));
    checked(cudaMalloc(&special,sizeof(Guards)));
    checked(cudaMemsetAsync(results,0,count*sizeof(Output),stream));
    checked(cudaMemsetAsync(special,0,sizeof(Guards),stream));
    checked(cudaMemcpyAsync(rows,radius_rows,sizeof(radius_rows),cudaMemcpyHostToDevice,stream));
    compare<<<(count+31)/32,32,0,stream>>>(rows,results);
    checked(cudaGetLastError());
    boundaries<<<1,1,0,stream>>>(special);
    checked(cudaGetLastError());
    std::array<Output,count> output;
    Guards guards;
    checked(cudaMemcpyAsync(output.data(),results,sizeof(output),cudaMemcpyDeviceToHost,stream));
    checked(cudaMemcpyAsync(guards.data(),special,sizeof(guards),cudaMemcpyDeviceToHost,stream));
    checked(cudaStreamSynchronize(stream));
    checked(cudaFree(special)); checked(cudaFree(results)); checked(cudaFree(rows));
    checked(cudaStreamDestroy(stream));
    unsigned refined=0,decided=0,improved=0;
    unsigned long long samples=0,max_samples=0;
    for (unsigned i=0;i<count;++i) for (unsigned j=0;j<8;++j) {
        const auto row=radius_rows[i];
        const auto fine=output[i].fine[j],coarse=output[i].coarse[j];
        const std::string label=std::string(row.name)+" permutation "+std::to_string(j);
        std::printf("%s %u %.17g %.17g %llu coarse %u\n",label.c_str(),unsigned(fine.decision),
                    fine.bounds.lower,fine.bounds.upper,fine.bounds.samples,unsigned(coarse.decision));
        require(fine.guard==ell::Guard::none && fine.bounds.topology==row.topology,label+": category");
        require(!fine.bounds.inverse_assumption,label+": certified bounds");
        for (const auto identity:{output[i].left_identity[j],output[i].right_identity[j]}) {
            require(identity.decision==fine.decision && identity.guard==fine.guard &&
                    identity.bounds.topology==fine.bounds.topology &&
                    identity.bounds.numerical==fine.bounds.numerical &&
                    identity.bounds.lower==fine.bounds.lower && identity.bounds.upper==fine.bounds.upper &&
                    identity.bounds.samples==fine.bounds.samples &&
                    identity.bounds.inverse_assumption==fine.bounds.inverse_assumption,label+": EMPTY identity");
        }
        require(fine.decision==row.fine || row.fine==ell::Within::refine,label+": expected verdict");
        for (auto r:{fine,coarse}) {
            if (r.decision==ell::Within::within)
                require(row.truth && r.bounds.upper<=row.radius,label+": certified feasible upper");
            if (r.decision==ell::Within::outside)
                require(!row.truth && r.bounds.lower>row.radius,label+": strict global lower");
        }
        if (corrupt && i==0) require(fine.decision==ell::Within::within,"corrupt radius control");
        if (row.require_refine)
            require(fine.decision==ell::Within::refine,label+": required numerical uncertainty");
        refined+=fine.decision==ell::Within::refine;
        decided+=fine.decision!=ell::Within::refine;
        improved+=coarse.decision==ell::Within::refine && fine.decision!=ell::Within::refine;
        samples+=fine.bounds.samples; max_samples=std::max(max_samples,fine.bounds.samples);
    }
    for (unsigned i=0;i<3;++i) require(guards[i].guard==ell::Guard::radius,"radius guard category");
    require(guards[3].guard==ell::Guard::precision_target,"precision target guard category");
    for (unsigned i=4;i<7;++i) require(guards[i].decision==ell::Within::refine &&
        guards[i].bounds.numerical==ell::Numerical::unavailable,"unavailable topology remains typed");
    for (unsigned i:{7u,8u,14u}) require(guards[i].decision==ell::Within::refine,"uncertified/invalid inverse must refine");
    for (unsigned i:{19u,20u}) require(guards[i].decision==ell::Within::within &&
        !guards[i].bounds.inverse_assumption,"discard assumed inverse on a decidable geometry");
    require(guards[17].decision==ell::Within::outside && std::isinf(guards[17].bounds.lower) &&
        std::isinf(guards[17].bounds.upper) && guards[17].bounds.samples==0,"empty union is outside");
    require(guards[18].decision==ell::Within::refine && guards[18].bounds.lower==0 &&
        std::isinf(guards[18].bounds.upper),"inconsistent root bounds fail closed");
    require(guards[8].bounds.lower==0 && std::isinf(guards[8].bounds.upper),"invalid meridian envelope fails closed");
    require(guards[9].decision==ell::Within::within,"certified zero absorbs numeric refine");
    require(guards[10].decision==ell::Within::refine && guards[11].decision==ell::Within::refine,
            "deterministic reduction retains uncertain atom");
    require(guards[12].decision==ell::Within::within && guards[13].decision==ell::Within::refine,
            "inclusive feasible upper and strict lower at equality");
    require(guards[15].decision==ell::Within::within && guards[16].decision==ell::Within::outside,
            "same private radius interface serves the spherical metric");
    require(guards[21].decision==ell::Within::refine,"absolute bounds overlap the lower adjacent equatorial radius");
    require(guards[22].decision==ell::Within::outside &&
            guards[22].bounds.lower==0x1.46219e3b78925p+18,
            "positive residual certifies the lower adjacent equatorial radius");
    require(guards[23].decision==ell::Within::within,"upper adjacent equatorial radius contains a witness");
    require(guards[24].decision==ell::Within::outside && guards[25].decision==ell::Within::refine,
            "strict radius certificates compose only when every atom is outside");
    require(guards[26].decision==ell::Within::within,"a certificate excludes only radii at or below its threshold");
    require(refined && decided && improved,"exercise decisions, uncertainty and Point precision refinement");
    std::printf("PASS %u rows, %u permutations; %u decided, %u refine, %u coarse-to-fine; samples %llu max %llu\n",
                count,count*8,decided,refined,improved,samples,max_samples);
    return 0;
}
}
int main(int argc,char** argv) {
    try {
        if (argc==2 && std::string(argv[1])=="--certificates") { check_certificates(); return 0; }
        return run(argc==2 && std::string(argv[1])=="--corrupt");
    }
    catch (const std::exception& e) { std::fprintf(stderr,"FAIL %s\n",e.what()); return 1; }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "src/geometry/spherical_arc.cuh"

#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using namespace cugeo_geometry_cuda::geometry::spherical_arc;

namespace {

struct FrozenCase {
    const char* name;
    bool point;
    LonLat positions[4];
    double meters, reverse_meters;
    State state;
    double model_angle;
    bool topology_only, allow_unresolved;
};

#include "geography-arcs/cases.hpp"

struct Input { bool point; LonLat positions[4]; };
struct Output { Closest forward, reverse, reversed_endpoints; };

__global__ void compare(const Input* inputs, Output* outputs, unsigned n) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    const auto& in=inputs[i];
    const auto a=in.positions[0], b=in.positions[1], c=in.positions[2], d=in.positions[3];
    Output out;
    if (in.point) {
        out.forward=point_arc(a,c,d);
        out.reverse=arc_arc(c,d,a,a);
        out.reversed_endpoints=point_arc(a,d,c);
    } else {
        out.forward=arc_arc(a,b,c,d);
        out.reverse=arc_arc(c,d,a,b);
        out.reversed_endpoints=arc_arc(b,a,d,c);
    }
    outputs[i]=out;
}

void checked(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

double separation(LonLat a, LonLat b) {
    constexpr double rad=0x1.1df46a2529d39p-6;
    const double dl=(b.lon-a.lon)*rad, x=a.lat*rad, y=b.lat*rad;
    return std::atan2(std::hypot(std::cos(y)*std::sin(dl),
        std::cos(x)*std::sin(y)-std::sin(x)*std::cos(y)*std::cos(dl)),
        std::sin(x)*std::sin(y)+std::cos(x)*std::cos(y)*std::cos(dl));
}

bool on_arc(LonLat p, LonLat a, LonLat b) {
    // Triangle equality is only a test of approximate constructed witnesses;
    // it makes no topology decision in the primitive or the oracle.
    return std::abs(separation(a,p)+separation(p,b)-separation(a,b))<=2e-13;
}

int run(bool corrupt) {
    constexpr double radius=6378137.0*(1-1/(3*298.257223563));
    constexpr double tolerance=1e-6;
    std::vector<Input> inputs;
    for (const auto& c : frozen_cases) {
        Input in{c.point,{}};
        std::copy(std::begin(c.positions),std::end(c.positions),in.positions);
        inputs.push_back(in);
    }
    const size_t frozen=inputs.size();
    if (!frozen) throw std::runtime_error("empty frozen corpus");
    const std::array<LonLat,4> invalid={LonLat{NAN,0},LonLat{0,INFINITY},LonLat{181,0},LonLat{0,-91}};
    for (auto p : invalid) inputs.push_back({true,{p,p,{0,0},{20,0}}});
    for (auto p : invalid) inputs.push_back({false,{{0,0},{20,0},p,{30,0}}});
    cudaStream_t stream;
    checked(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    Input* device_inputs=nullptr;
    Output* device_outputs=nullptr;
    checked(cudaMallocAsync(&device_inputs,inputs.size()*sizeof(Input),stream));
    checked(cudaMallocAsync(&device_outputs,inputs.size()*sizeof(Output),stream));
    checked(cudaMemcpyAsync(device_inputs,inputs.data(),inputs.size()*sizeof(Input),cudaMemcpyHostToDevice,stream));
    compare<<<(inputs.size()+127)/128,128,0,stream>>>(device_inputs,device_outputs,inputs.size());
    checked(cudaGetLastError());
    std::vector<Output> outputs(inputs.size());
    checked(cudaMemcpyAsync(outputs.data(),device_outputs,outputs.size()*sizeof(Output),cudaMemcpyDeviceToHost,stream));
    checked(cudaFreeAsync(device_inputs,stream));
    checked(cudaFreeAsync(device_outputs,stream));
    checked(cudaStreamSynchronize(stream));
    checked(cudaStreamDestroy(stream));

    int failures=0;
    size_t positive=0, zero=0, ambiguous=0, model_metrics=0, model_topology=0;
    double maximum=0, witness_maximum=0, defect_maximum=0;
    std::string worst;
    for (size_t i=0;i<frozen;++i) {
        const auto& c=frozen_cases[i];
        const auto& output=outputs[i];
        const Closest results[]={output.forward,output.reverse,output.reversed_endpoints};
        for (int order=0;order<3;++order) {
            const auto& r=results[order];
            auto fail=[&](const char* reason) {
                std::fprintf(stderr,"%s order=%d %s state=%d expected=%d angle=%.17g native=%.17g\n",
                    c.name,order,reason,int(r.state),int(c.state),r.angle,c.meters);
                ++failures;
            };
            if (r.state!=c.state && !(c.allow_unresolved && r.state==State::unresolved)) {
                fail("classification"); continue;
            }
            if (r.state==State::unresolved || r.state==State::antipodal) {
                if (std::isfinite(r.angle)) fail("ambiguous arc published metric");
                ++ambiguous;
                continue;
            }
            if (c.topology_only) {
                ++model_topology;
                if (!std::isfinite(r.angle) || (r.state==State::intersects ? r.angle!=0 : !(r.angle>0)))
                    fail("model topology metric");
                if (r.state==State::intersects) ++zero; else ++positive;
                continue;
            }
            const double native=order==1 ? c.reverse_meters : c.meters;
            const double expected=(c.model_angle ? radius*c.model_angle : native)+(corrupt && i==0 ? 1 : 0);
            const double residual=std::abs(radius*r.angle-expected);
            if (!std::isfinite(r.angle)||residual>tolerance) fail("spherical distance");
            if (c.model_angle) {
                ++model_metrics;
                defect_maximum=std::max(defect_maximum,std::abs(radius*r.angle-native));
            } else if (residual>maximum) { maximum=residual; worst=c.name; }
            if (r.state==State::intersects) {
                if (r.angle!=0) fail("topology zero");
                ++zero;
                continue;
            } else {
                if (!(r.angle>0)) fail("disjoint distance is not positive");
                ++positive;
            }
            const auto* p=c.positions;
            const LonLat l=order==1 ? r.right : r.left, rr=order==1 ? r.left : r.right;
            if (!on_arc(l,p[0],p[1]) || !on_arc(rr,p[2],p[3])) fail("witness operand ownership");
            const double witness_error=radius*std::abs(separation(r.left,r.right)-r.angle);
            witness_maximum=std::max(witness_maximum,witness_error);
            if (!std::isfinite(witness_error)||witness_error>tolerance) fail("witness separation");
        }
    }
    for (size_t i=frozen;i<inputs.size();++i) {
        const Closest results[]={outputs[i].forward,outputs[i].reverse,outputs[i].reversed_endpoints};
        for (const auto& r : results) {
            if (r.state!=State::invalid || std::isfinite(r.angle)) {
                std::fprintf(stderr,"invalid input published result\n");
                ++failures;
            }
        }
    }
    cudaDeviceProp device{};
    checked(cudaGetDeviceProperties(&device,0));
    std::printf("%s: frozen=%zu evaluations=%zu positive=%zu zero=%zu ambiguous=%zu invalid=%zu failures=%d\n",
        device.name,frozen,3*inputs.size(),positive,zero,ambiguous,3*(inputs.size()-frozen),failures);
    std::printf("max native spherical residual %.17g m (%s); max witness residual %.17g m\n",
        maximum,worst.c_str(),witness_maximum);
    std::printf("independent metric evaluations=%zu; max native divergence %.17g m\n",
        model_metrics,defect_maximum);
    std::printf("independent topology evaluations resolved=%zu\n",model_topology);
    return failures ? 1 : 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc>2 || (argc==2 && std::string(argv[1])!="--corrupt-expected"))
            throw std::runtime_error("usage: spherical_arc [--corrupt-expected]");
        return run(argc==2);
    } catch (const std::exception& e) {
        std::fprintf(stderr,"spherical arc test: %s\n",e.what());
        return 1;
    }
}

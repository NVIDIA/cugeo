// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "../../src/geometry/region_region.cuh"
#include "cugeo_geometry_cuda_test_support/sdk.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace rr = cugeo_geometry_cuda::geometry::region_region;
using cugeo::geometry::cuda::test_support::Device;
namespace {
void check(bool value, const char* message) { if (!value) throw std::runtime_error(message); }
void cuda_check(cudaError_t value) { check(value == cudaSuccess, cudaGetErrorString(value)); }
struct Point { int64_t x, y; };
struct Probe { uint64_t ring; double x, y; int location, winding; bool moderate, binary64_model = false; };
struct Verdict { int binary64, binary64_supported, limited, limited_winding, refused, refused_winding; };

// Independent lattice model: every binary64 test input is an exact common
// power-of-two scaling of these integers. Determinants fit signed __int128.
int model(const std::vector<Point>& ring, Point p, bool winding_rule) {
    int winding = 0;
    for (size_t k = 1; k < ring.size(); ++k) {
        const Point a = ring[k-1], b = ring[k];
        const __int128 side = __int128(b.x-a.x)*(p.y-a.y)-__int128(b.y-a.y)*(p.x-a.x);
        if (side == 0 && p.x >= std::min(a.x,b.x) && p.x <= std::max(a.x,b.x) &&
            p.y >= std::min(a.y,b.y) && p.y <= std::max(a.y,b.y)) return 1;
        if (a.y <= p.y && p.y < b.y && side > 0) ++winding;
        if (b.y <= p.y && p.y < a.y && side < 0) --winding;
    }
    return (winding_rule ? winding != 0 : (winding & 1) != 0) ? 2 : 0;
}
__global__ void classify(cugeo_geometry_cuda::geometry::RegionView view, const Probe* probes, uint64_t count, Verdict* out) {
    for (uint64_t i = uint64_t(blockIdx.x)*blockDim.x+threadIdx.x; i < count;
         i += uint64_t(blockDim.x)*gridDim.x) {
        const Probe p = probes[i];
        rr::OrientationSupport s = rr::OrientationSupport::supported;
        out[i].binary64 = int(rr::classify_ring<false,true>(view,p.ring,p.x,p.y,s));
        out[i].binary64_supported = int(s == rr::OrientationSupport::supported);
        s = rr::OrientationSupport::supported;
        out[i].limited = int(rr::classify_ring(view,p.ring,p.x,p.y,s));
        out[i].refused = int(s != rr::OrientationSupport::supported);
        s = rr::OrientationSupport::supported;
        out[i].limited_winding = int(rr::classify_ring<true>(view,p.ring,p.x,p.y,s));
        out[i].refused_winding = int(s != rr::OrientationSupport::supported);
    }
}
__global__ void rounded_nonfinite(cugeo_geometry_cuda::geometry::RegionView view, const Probe* probes,
                                  uint64_t count, int* out) {
    const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    rr::OrientationSupport s{};
    out[i] = int(rr::classify_ring<false,true>(view, probes[i].ring, probes[i].x, probes[i].y, s));
}
void nonfinite_model() {
    const std::vector<Point> ring{{0,0},{4,2},{0,4},{0,0}};
    std::vector<double> xy;
    for (Point p : ring) { xy.push_back(double(p.x)); xy.push_back(double(p.y)); }
    const uint64_t offsets[]{0, ring.size()};
    std::vector<Probe> probes;
    for (double x : {-INFINITY, INFINITY}) {
        for (int y : {-1,0,1,2,3,4,5}) {
            bool odd = false;
            // At negative infinite X an edge crosses only if neither endpoint
            // lies on the ray: inf*0 yields NaN in GDAL's scalar intersection.
            for (size_t k = 1; k < ring.size(); ++k)
                if (x < 0 && ((ring[k-1].y < y && y < ring[k].y) ||
                              (ring[k].y < y && y < ring[k-1].y))) odd = !odd;
            probes.push_back({0,x,double(y),odd ? 2 : 0,0,false});
        }
    }
    for (double y : {-INFINITY, INFINITY})
        for (double x : {-double(INFINITY), 0.0, double(INFINITY)}) probes.push_back({0,x,y,0,0,false});
    Device coordinates(xy.size()*8), rings(sizeof(offsets)), input(probes.size()*sizeof(Probe)), output(probes.size()*sizeof(int));
    cuda_check(cudaMemcpy(coordinates.pointer,xy.data(),xy.size()*8,cudaMemcpyHostToDevice));
    cuda_check(cudaMemcpy(rings.pointer,offsets,sizeof(offsets),cudaMemcpyHostToDevice));
    cuda_check(cudaMemcpy(input.pointer,probes.data(),probes.size()*sizeof(Probe),cudaMemcpyHostToDevice));
    cugeo_geometry_cuda::geometry::RegionView view;
    view.coordinates = static_cast<double*>(coordinates.pointer);
    view.ring_coordinates = static_cast<uint64_t*>(rings.pointer); view.coordinate_stride = 2;
    rounded_nonfinite<<<1,64>>>(view,static_cast<Probe*>(input.pointer),probes.size(),static_cast<int*>(output.pointer));
    cuda_check(cudaGetLastError());
    std::vector<int> got(probes.size());
    cuda_check(cudaMemcpy(got.data(),output.pointer,got.size()*sizeof(int),cudaMemcpyDeviceToHost));
    for (size_t k=0;k<got.size();++k) check(got[k]==probes[k].location,"nonfinite probe independent crossing model");
    std::cout << "PASS nonfinite crossing model " << probes.size() << '\n';
}
}
int main() {
    try {
        nonfinite_model();
        std::vector<double> xy;
        std::vector<uint64_t> offsets{0};
        std::vector<Probe> probes;
        const std::vector<std::vector<Point>> shapes{
            {},
            {{0,0},{4,0},{0,4},{0,0}},
            {{0,0},{4,0},{4,4},{0,4},{0,0}},
            {{0,0},{4,0},{4,4},{0,4},{0,0},{4,0},{4,4},{0,4},{0,0}},
            {{0,0},{4,0},{4,0},{4,4},{0,4},{0,0}},
        };
        const std::array<Point,9> queries{{{1,1},{2,2},{4,4},{0,0},{3,1},{5,1},{-1,1},{2,0},{1,3}}};
        for (int exponent : {-1074,-1022,-600,-540,-512,-500,0,500,510,540,1000,1021}) {
            for (auto shape : shapes) {
                for (int reverse = 0; reverse < 2; ++reverse) {
                    if (reverse) std::reverse(shape.begin(),shape.end());
                    const auto ring = offsets.size()-1;
                    for (const auto p : shape) {
                        xy.push_back(std::ldexp(double(p.x),exponent));
                        xy.push_back(std::ldexp(double(p.y),exponent));
                    }
                    offsets.push_back(xy.size()/2);
                    for (const auto p : queries)
                        probes.push_back({ring,std::ldexp(double(p.x),exponent),std::ldexp(double(p.y),exponent),
                            model(shape,p,false),model(shape,p,true),exponent==0,exponent==-500 || exponent==0 || exponent==500});
                }
            }
        }
        check(!probes.empty(),"empty classifier model");
        for (double v : xy) check(std::isfinite(v),"nonfinite model ordinate");
        Device coordinates(xy.size()*sizeof(double)), rings(offsets.size()*8),
            input(probes.size()*sizeof(Probe)), output(probes.size()*sizeof(Verdict));
        cuda_check(cudaMemcpy(coordinates.pointer,xy.data(),xy.size()*8,cudaMemcpyHostToDevice));
        cuda_check(cudaMemcpy(rings.pointer,offsets.data(),offsets.size()*8,cudaMemcpyHostToDevice));
        cuda_check(cudaMemcpy(input.pointer,probes.data(),probes.size()*sizeof(Probe),cudaMemcpyHostToDevice));
        cugeo_geometry_cuda::geometry::RegionView view;
        view.coordinates = static_cast<double*>(coordinates.pointer);
        view.ring_coordinates = static_cast<uint64_t*>(rings.pointer);
        view.coordinate_stride = 2;
        classify<<<2,128>>>(view,static_cast<Probe*>(input.pointer),probes.size(),static_cast<Verdict*>(output.pointer));
        cuda_check(cudaGetLastError());
        std::vector<Verdict> got(probes.size());
        cuda_check(cudaMemcpy(got.data(),output.pointer,got.size()*sizeof(Verdict),cudaMemcpyDeviceToHost));
        uint64_t supported=0,refused=0,binary64_checked=0;
        for (size_t i=0;i<probes.size();++i) {
            check(got[i].binary64_supported,"binary64 probe strategy refused input");
            if (probes[i].binary64_model) {
                check(got[i].binary64==probes[i].location,"binary64 strategy independent moderate lattice model");
                ++binary64_checked;
            }
            if (!got[i].refused) {
                check(got[i].limited==probes[i].location,"default classifier changed supported answer"); ++supported;
            } else ++refused;
            if (!got[i].refused_winding)
                check(got[i].limited_winding==probes[i].winding,"default winding changed supported answer");
            if (probes[i].moderate) check(!got[i].refused && !got[i].refused_winding,"in-range classifier declined");
        }
        check(supported!=0 && refused!=0 && binary64_checked!=0,"model missed a classifier strategy");
        std::cout << "PASS independent finite ring probes " << probes.size() << " supported " << supported
                  << " range-refused " << refused << " binary64 model " << binary64_checked << '\n';
    } catch (const std::exception& e) { std::cerr << "FAIL " << e.what() << '\n'; return 1; }
}

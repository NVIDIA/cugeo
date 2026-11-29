// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "src/geometry/spheroid_arc.cuh"
#include "tests/geometry/fixtures/geography-arcs/axis_limit.hpp"
#include "tests/geometry/fixtures/spheroid-radius/oblique.hpp"
#include "tests/geometry/fixtures/geography-arc-thresholds/opposite.hpp"
#include <cuda_runtime.h>
#include <iterator>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <utility>
#include <vector>

namespace ell = cugeo_geometry_cuda::geometry::spheroid_arc;
namespace sphere = cugeo_geometry_cuda::geometry::spherical_arc;
using sphere::LonLat;

struct Row { LonLat points[4]; double radius; bool axis_limit, opposite=false, expected=false; };
struct Check { ell::Comparison comparison; bool extent; ell::Result distance; };
constexpr LonLat original[] = {{-30,20},{-10,25},{10,0},{20,10}};

// WGS84's metric M(phi)^2*dphi^2 + N(phi)^2*cos(phi)^2*dlambda^2 is invariant
// under longitude rotation and phi -> -phi. These isometries also map minor
// great circles to minor great circles, so the sealed minimum and radii apply.
LonLat transform(LonLat p, unsigned variant) {
    if (variant) {
        p.lon += 170;
        if (p.lon > 180) p.lon -= 360;
    }
    if (variant == 2) p.lat = -p.lat;
    return p;
}

// Each thread compares an independent shape pair with one radius.
__global__ void compare(const Row* rows, Check* output, unsigned count) {
    const unsigned i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto& p = rows[i].points;
    const auto proof = sphere::arc_arc(p[0],p[1],p[2],p[3]);
    const auto comparison = ell::within(p[0],p[1],p[2],p[3],proof,rows[i].radius);
    bool extent = true;
    if (rows[i].axis_limit) {
        const unsigned start = sphere::detail::same(p[0],p[1]) ? 2 : 0;
        const auto arc = sphere::detail::arc(sphere::detail::position(p[start]),
                                            sphere::detail::position(p[start+1]));
        const auto theta = ell::detail::frame(arc).theta;
        // These endpoints miss antipodes by less than 1e-300 radians.
        extent = theta.lo > 3.1415926535897 && theta.lo <= 0x1.921fb54442d18p+1 &&
            theta.hi >= 0x1.921fb54442d19p+1;
    }
    const auto distance = rows[i].opposite ? ell::minimum(p[0],p[1],p[2],p[3],proof) : comparison.bounds;
    output[i] = {comparison, extent, distance};
}

void checked(cudaError_t status) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(status));
    std::exit(2);
}

int main(int argc,char** argv) {
    const bool axis_only = argc==2 && std::string_view(argv[1])=="--axis-limit";
    const bool opposite_only = argc==2 && std::string_view(argv[1])=="--opposite";
    if (argc!=1 && !axis_only && !opposite_only) return 2;
    std::vector<Row> rows;
    if (!axis_only && !opposite_only) {
        for (unsigned variant = 0; variant < 3; ++variant) {
            for (double radius : oblique_radii) {
                Row row{};
                for (unsigned j = 0; j < std::size(original); ++j)
                    row.points[j] = transform(original[j],variant);
                row.radius = radius;
                row.expected=radius==oblique_radii[1];
                rows.push_back(row);
            }
        }
    }
    if (!opposite_only) {
        const LonLat point{axis_limit_points[0][0],axis_limit_points[0][1]};
        for (unsigned order = 0; order < 2; ++order) {
            const LonLat first{axis_limit_points[order+1][0],axis_limit_points[order+1][1]};
            const LonLat last{axis_limit_points[2-order][0],axis_limit_points[2-order][1]};
            for (double radius : axis_limit_radii)
                rows.push_back({{point,point,first,last},radius,true,false,radius==axis_limit_radii[1]});
            for (double radius : axis_limit_radii)
                rows.push_back({{first,last,point,point},radius,true,false,radius==axis_limit_radii[1]});
        }
    }
    if (!axis_only) {
        for (double gap : opposite_gaps) {
            for (unsigned order=0;order<4;++order) {
                LonLat a{0.,0.},b{gap,gap},p{180.,0.};
                if (order&1) std::swap(a,b);
                for (unsigned i=0;i<std::size(opposite_radii);++i) {
                    Row row{{p,p,a,b},opposite_radii[i],false,true,i>=2};
                    if (order&2) { row.points[0]=a; row.points[1]=b; row.points[2]=row.points[3]=p; }
                    rows.push_back(row);
                }
            }
        }
    }
    const unsigned count=rows.size();
    Row* device_rows;
    Check* device_output;
    cudaStream_t stream;
    checked(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    checked(cudaMalloc(&device_rows,count*sizeof(Row)));
    checked(cudaMalloc(&device_output,count*sizeof(Check)));
    checked(cudaMemsetAsync(device_output,0,count*sizeof(Check),stream));
    checked(cudaMemcpyAsync(device_rows,rows.data(),count*sizeof(Row),cudaMemcpyHostToDevice,stream));
    compare<<<(count+31)/32,32,0,stream>>>(device_rows,device_output,count);
    checked(cudaGetLastError());
    std::vector<Check> output(count);
    checked(cudaMemcpyAsync(output.data(),device_output,count*sizeof(Check),cudaMemcpyDeviceToHost,stream));
    checked(cudaStreamSynchronize(stream));
    checked(cudaFree(device_output));
    checked(cudaFree(device_rows));
    checked(cudaStreamDestroy(stream));
    unsigned failures = 0;
    for (unsigned i = 0; i < count; ++i) {
        const auto r = output[i].comparison;
        const auto expected = rows[i].expected ? ell::Within::within : ell::Within::outside;
        const auto distance=output[i].distance;
        const bool enclosed = !rows[i].opposite ||
            (distance.topology==sphere::State::disjoint && distance.numerical==ell::Numerical::complete &&
             !distance.inverse_assumption && distance.lower<=opposite_radii[1] &&
             distance.upper>=opposite_radii[2] && distance.upper-distance.lower<=ell::tolerance);
        const bool pass = r.decision == expected && r.guard == ell::Guard::none &&
            r.bounds.topology == sphere::State::disjoint && !r.bounds.inverse_assumption && output[i].extent && enclosed;
        failures += !pass;
        std::printf("%s row %u radius %.17g decision %u expected %u bounds [%.17g,%.17g] distance [%.17g,%.17g]\n",
            pass ? "PASS" : "FAIL",i,rows[i].radius,
            unsigned(r.decision),unsigned(expected),r.bounds.lower,r.bounds.upper,distance.lower,distance.upper);
    }
    std::printf("%u shape comparisons, %u failures\n",count,failures);
    return failures != 0;
}

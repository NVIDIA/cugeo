// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Host-only workload generator of the leaf-order measurement; README.md states
// the region and point sets. Every random draw is its own statement and the
// draws use no standard distribution, so a seed gives the same draw sequence
// under every conforming compiler and standard library. The data also depend on
// floating-point contraction, which the target turns off, and on the math
// library's cos, sin, log and pow; digest() is the check that two builds
// generated the same data.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace leaf_order {

struct Regions {
    std::string name;
    uint64_t seed=0;
    std::vector<double> xy;
    std::vector<uint64_t> row_parts{0},part_rings{0},ring_coordinates{0};
    std::vector<uint8_t> states,families,dimensions,valid;
    std::vector<int64_t> ids;
    std::vector<double> envelopes;
    double extent[4]{INFINITY,INFINITY,-INFINITY,-INFINITY};
    void vertex(double x,double y) {
        xy.insert(xy.end(),{x,y,0,0});
        auto* e=&envelopes[envelopes.size()-4];
        e[0]=std::min(e[0],x); e[1]=std::min(e[1],y); e[2]=std::max(e[2],x); e[3]=std::max(e[3],y);
    }
    void open_row() { envelopes.insert(envelopes.end(),{INFINITY,INFINITY,-INFINITY,-INFINITY}); }
    void close_ring() { ring_coordinates.push_back(xy.size()/4); }
    void close_part() { part_rings.push_back(ring_coordinates.size()-1); }
    void close_row(uint8_t family,uint8_t state) {
        row_parts.push_back(part_rings.size()-1); families.push_back(family); states.push_back(state);
        dimensions.push_back(0); valid.push_back(1); ids.push_back(int64_t(ids.size()));
        const auto* e=&envelopes[envelopes.size()-4];
        if (e[0]<=e[2]) for (int k=0;k<4;++k) extent[k]=k<2 ? std::min(extent[k],e[k]) : std::max(extent[k],e[k]);
    }
};

struct Points { std::vector<double> xy; std::vector<uint8_t> states,dimensions; };

// Uniform in [0, 1) from the top 53 bits of one draw.
inline double unit(std::mt19937_64& random) { return double(random()>>11)*0x1p-53; }

// Normal with mean 0 and standard deviation `sd`, by Box-Muller from two draws.
inline double normal(std::mt19937_64& random,double sd) {
    const double radius=unit(random);
    const double turn=unit(random);
    return sd*std::sqrt(-2*std::log(1-radius))*std::cos(2*M_PI*turn);
}

// An octagon with jittered vertex radii, counterclockwise and closed.
inline void octagon(Regions& z,double cx,double cy,double radius,std::mt19937_64& random) {
    const double turn=unit(random);
    z.open_row();
    for (int k=0;k<8;++k) {
        const double angle=2*M_PI*(k+turn)/8;
        const double r=radius*(0.7+0.3*unit(random));
        z.vertex(cx+r*std::cos(angle),cy+r*std::sin(angle));
    }
    z.vertex(z.xy[z.xy.size()-32],z.xy[z.xy.size()-31]);
    z.close_ring(); z.close_part(); z.close_row(3,2);
}

// Region sets in a 1000 x 1000 square. uniform: centres uniform, radii near
// the mean spacing, so regions cover the square about once. clustered: 64
// Gaussian clusters of standard deviation 20. skewed: centre density falling
// as x^(-2/3) and Pareto(1.5) radii, so a few large regions overlap many small.
inline Regions synthetic(const std::string& shape,uint64_t rows,uint64_t seed) {
    Regions z; z.name=shape+"-"+std::to_string(rows); z.seed=seed;
    std::mt19937_64 random(seed);
    const double spacing=1000/std::sqrt(double(rows));
    std::vector<double> clusters;
    for (int k=0;k<128;++k) clusters.push_back(100+800*unit(random));
    for (uint64_t i=0;i<rows;++i) {
        if (shape=="uniform") {
            const double x=1000*unit(random);
            const double y=1000*unit(random);
            const double radius=0.6*spacing*(0.5+unit(random));
            octagon(z,x,y,radius,random);
        } else if (shape=="clustered") {
            const auto k=2*(random()%64);
            const double x=clusters[k]+normal(random,20);
            const double y=clusters[k+1]+normal(random,20);
            const double radius=0.3*spacing*(0.5+unit(random));
            octagon(z,x,y,radius,random);
        } else if (shape=="skewed") {
            const double u=unit(random);
            const double y=1000*unit(random);
            const double tail=1-unit(random);
            octagon(z,1000*u*u*u,y,std::min(250.,0.2*spacing*std::pow(tail,-1/1.5)),random);
        } else throw std::runtime_error("unknown region shape "+shape);
    }
    return z;
}

// in: uniform inside the envelope of a uniformly chosen nonempty region, so
// queries follow the regions' density; out: uniform over the union extent.
inline Points queries(const Regions& z,bool in,uint64_t count,uint64_t seed) {
    std::mt19937_64 random(seed);
    std::vector<uint64_t> present;
    for (uint64_t r=0;r<z.states.size();++r) if (z.states[r]==2) present.push_back(r);
    Points p; p.states.assign(count,2); p.dimensions.assign(count,0);
    for (uint64_t i=0;i<count;++i) {
        const double* e=z.extent;
        if (in) {
            const auto row=present[random()%present.size()];
            e=&z.envelopes[4*row];
        }
        const double x=e[0]+(e[2]-e[0])*unit(random);
        const double y=e[1]+(e[3]-e[1])*unit(random);
        p.xy.insert(p.xy.end(),{x,y,0,0});
    }
    return p;
}

// FNV-1a over the region set's coordinates, offsets and row states, so two
// builds can show they generated the same data.
inline uint64_t digest(const Regions& z) {
    uint64_t h=1469598103934665603ull;
    auto mix=[&](const void* data,size_t n) { for (size_t k=0;k<n;++k) h=(h^static_cast<const uint8_t*>(data)[k])*1099511628211ull; };
    mix(z.xy.data(),8*z.xy.size()); mix(z.row_parts.data(),8*z.row_parts.size());
    mix(z.part_rings.data(),8*z.part_rings.size()); mix(z.ring_coordinates.data(),8*z.ring_coordinates.size());
    mix(z.states.data(),z.states.size());
    return h;
}

}  // namespace leaf_order

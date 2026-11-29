// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "geography_wkb_fixture.hpp"
#include "../geometry/fixtures/spheroid-radius/oblique.hpp"
#include "../geometry/fixtures/spheroid-radius/polar.hpp"

#include <array>
#include <map>

namespace {
using namespace geography_wkb_fixture;

struct Pair {
    uint64_t left, right;
    std::array<std::optional<double>,2> meters;
};

struct Threshold { uint64_t left, right; double radius; bool within; };

struct Corpus {
    WkbColumn geometries;
    std::vector<Pair> pairs;
    std::vector<Threshold> thresholds;
};

Corpus read(const char* path) {
    std::ifstream input(path);
    std::map<std::string,uint64_t> names;
    Corpus corpus;
    for (std::string line; std::getline(input,line);) {
        if (line.empty() || line[0]=='#') continue;
        const auto fields=split(line);
        if (fields.size()==3 && fields[0]=="shape") {
            expect(names.emplace(fields[1],corpus.geometries.states.size()).second,"duplicate geometry case");
            const char* hex=fields[2]=="NULL" ? nullptr : fields[2].c_str();
            corpus.geometries.append(hex ? bytes(hex) : Bytes{},wire::decode(hex));
        } else if (fields.size()==5 && fields[0]=="radius") {
            expect(fields[4]=="0" || fields[4]=="1","malformed geography predicate");
            corpus.thresholds.push_back({names.at(fields[1]),names.at(fields[2]),number(fields[3]),fields[4]=="1"});
        } else {
            expect(fields.size()==5 && fields[0]=="pair","malformed geography pair");
            Pair pair{names.at(fields[1]),names.at(fields[2]),{}};
            for (unsigned mode=0; mode<2; ++mode)
                if (fields[3+mode]!="NULL") pair.meters[mode]=number(fields[3+mode]);
            corpus.pairs.push_back(pair);
        }
    }
    expect(input.eof() && !corpus.pairs.empty(),"missing frozen geography family pairs");
    expect(!corpus.thresholds.empty(),"missing mathematical adjacent-radius cases");
    return corpus;
}

void compare(Fixture& f, cugeo_geometry_cuda_geometry* geometry, const Corpus& corpus, unsigned mode) {
    Pairs request;
    request.distance_mode=mode ? CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHEROID : CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHERE;
    request.left_rows.emplace();
    request.right_rows.emplace();
    for (const auto& pair : corpus.pairs) {
        request.left_rows->push_back(pair.left);
        request.right_rows->push_back(pair.right);
    }
    request.count=corpus.pairs.size();
    const auto distance=f.run(geometry,geometry,request);
    expect(distance.status==CUGEO_GEOMETRY_CUDA_SUCCESS,distance.message);
    for (size_t i=0; i<corpus.pairs.size(); ++i) {
        const auto expected=corpus.pairs[i].meters[mode];
        expect(bool(distance.valid[i])==expected.has_value(),"geography Distance state at pair "+std::to_string(i));
        if (expected)
            expect(std::abs(distance.distances[i]-*expected) <= (mode ? 32e-6 : 1e-6),
                   "geography Distance at pair "+std::to_string(i));
    }

    const std::array<double,8> radii={0.,15950.,250000.,21000000.,-1.,NAN,INFINITY,0.};
    request.operation=CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN;
    request.left_rows->clear();
    request.right_rows->clear();
    request.radii.emplace();
    request.radii_valid.emplace();
    for (const auto& pair : corpus.pairs)
        for (size_t r=0; r<radii.size(); ++r) {
            request.left_rows->push_back(pair.left);
            request.right_rows->push_back(pair.right);
            request.radii->push_back(radii[r]);
            request.radii_valid->push_back(r+1!=radii.size());
        }
    request.count=request.radii->size();
    const auto within=f.run(geometry,geometry,request);
    expect(within.status==CUGEO_GEOMETRY_CUDA_SUCCESS,within.message);
    for (size_t i=0; i<request.count; ++i) {
        const auto& pair=corpus.pairs[i/radii.size()];
        const auto r=i%radii.size();
        const auto expected=pair.meters[mode];
        const bool present=corpus.geometries.states[pair.left]!=CUGEO_GEOMETRY_CUDA_NULL &&
            corpus.geometries.states[pair.right]!=CUGEO_GEOMETRY_CUDA_NULL && r+1!=radii.size();
        expect(bool(within.valid[i])==present,"geography DWithin state at occurrence "+std::to_string(i));
        if (present)
            expect(bool(within.booleans[i])==(expected && *expected<=radii[r]),
                   "geography DWithin at occurrence "+std::to_string(i));
    }
    if (mode) {
        Pairs witness;
        witness.operation=CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN;
        witness.distance_mode=request.distance_mode;
        witness.count=1;
        for (const auto& threshold : corpus.thresholds) {
            witness.left_row=threshold.left;
            witness.right_row=threshold.right;
            witness.radius=threshold.radius;
            const auto result=f.run(geometry,geometry,witness);
            expect(result.status==CUGEO_GEOMETRY_CUDA_SUCCESS,result.message);
            expect(result.valid[0] && bool(result.booleans[0])==threshold.within,
                   "mathematical WGS84 membership across adjacent witness radii");
        }
    }
    std::cout << corpus.pairs.size() << " WGS84 family distances and " << request.count
              << " radius cases in " << (mode ? "ellipsoid" : "sphere") << " mode\n";
}

// Every family pair in sphere, spheroid and NULL mode bytes interleaved in
// one per-pair call, graded by the frozen observations of each mode; the call
// costs the same launches and reads as one uniform-mode call.
void per_pair_modes(Fixture& f, cugeo_geometry_cuda_geometry* geometry, const Corpus& corpus) {
    const std::array<std::uint8_t,3> modes={CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHERE,CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHEROID,0};
    Pairs request;
    request.distance_mode=CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_PER_PAIR;
    request.left_rows.emplace();
    request.right_rows.emplace();
    request.modes.emplace();
    for (size_t p=0; p<corpus.pairs.size(); ++p)
        for (size_t m=0; m<modes.size(); ++m) {
            request.left_rows->push_back(corpus.pairs[p].left);
            request.right_rows->push_back(corpus.pairs[p].right);
            request.modes->push_back(modes[(p+m)%modes.size()]);
        }
    request.count=request.modes->size();
    const auto distance=f.run(geometry,geometry,request);
    expect(distance.status==CUGEO_GEOMETRY_CUDA_SUCCESS,distance.message);
    uint64_t valid=0;
    for (size_t i=0; i<request.count; ++i) {
        const auto mode=(*request.modes)[i];
        const auto expected=mode ? corpus.pairs[i/modes.size()].meters[mode-1] : std::nullopt;
        valid+=expected.has_value();
        expect(bool(distance.valid[i])==expected.has_value(),"per-pair Distance state at occurrence "+std::to_string(i));
        if (expected)
            expect(std::abs(distance.distances[i]-*expected) <= (mode==CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHEROID ? 32e-6 : 1e-6),
                   "per-pair Distance at occurrence "+std::to_string(i));
    }
    expect(distance.stats.matched_pairs==valid,"per-pair Distance valid pair count");
    Pairs uniform=request;
    uniform.distance_mode=CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHEROID;
    uniform.modes.reset();
    const auto single=f.run(geometry,geometry,uniform);
    expect(single.status==CUGEO_GEOMETRY_CUDA_SUCCESS,single.message);
    expect(distance.stats.kernel_launches==single.stats.kernel_launches &&
               distance.stats.scalar_reads==single.stats.scalar_reads,
           "a mixed-mode call costs one uniform call's launches and reads");

    const std::array<double,7> radii={0.,15950.,250000.,21000000.,-1.,NAN,INFINITY};
    request.operation=CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN;
    request.left_rows->clear();
    request.right_rows->clear();
    request.modes->clear();
    request.radii.emplace();
    for (size_t p=0; p<corpus.pairs.size(); ++p)
        for (size_t r=0; r<radii.size(); ++r) {
            request.left_rows->push_back(corpus.pairs[p].left);
            request.right_rows->push_back(corpus.pairs[p].right);
            request.radii->push_back(radii[r]);
            request.modes->push_back(modes[(p+r)%modes.size()]);
        }
    request.count=request.radii->size();
    const auto within=f.run(geometry,geometry,request);
    expect(within.status==CUGEO_GEOMETRY_CUDA_SUCCESS,within.message);
    valid=0;
    for (size_t i=0; i<request.count; ++i) {
        const auto& pair=corpus.pairs[i/radii.size()];
        const auto mode=(*request.modes)[i];
        const bool present=mode && corpus.geometries.states[pair.left]!=CUGEO_GEOMETRY_CUDA_NULL &&
            corpus.geometries.states[pair.right]!=CUGEO_GEOMETRY_CUDA_NULL;
        valid+=present;
        expect(bool(within.valid[i])==present,"per-pair DWithin state at occurrence "+std::to_string(i));
        if (present) {
            const auto expected=pair.meters[mode-1];
            expect(bool(within.booleans[i])==(expected && *expected<=(*request.radii)[i]),
                   "per-pair DWithin at occurrence "+std::to_string(i));
        }
    }
    expect(within.stats.matched_pairs==valid,"per-pair DWithin valid pair count");
    std::cout << corpus.pairs.size() << " WGS84 family pairs in per-pair modes, "
              << request.count << " radius cases\n";
}

void hemisphere_guards(Fixture& fixture, const char* path) {
    std::ifstream input(path);
    size_t count = 0;
    for (std::string line; std::getline(input, line);) {
        const auto fields = split(line);
        expect(fields.size() == 7, "malformed geography hemisphere case");
        auto make_wkb = [&](const std::string& hex) {
            WkbColumn column;
            column.append(bytes(hex), wire::decode(hex.c_str()));
            return column.make(fixture, 4326);
        };
        for (bool encoded : {false, true}) {
            auto point = encoded ? make_wkb(fields[3]) : fixture.decode({fields[1]});
            auto polygon = encoded ? make_wkb(fields[4]) : fixture.decode({fields[2]});
            for (unsigned mode = 0; mode < 2; ++mode) {
                for (auto [a, b] : {std::pair{point.value, polygon.value}, std::pair{polygon.value, point.value}}) {
                    Pairs request;
                    request.count = 1;
                    request.distance_mode = mode ? CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHEROID : CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHERE;
                    const auto& expected = fields[5 + mode];
                    const auto distance = fixture.run(a, b, request);
                    request.operation = CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN;
                    const auto within = fixture.run(a, b, request);
                    if (expected == "REFINE") {
                        expect(distance.status == CUGEO_GEOMETRY_CUDA_DISTANCE_EVALUATION_FAILED &&
                               within.status == CUGEO_GEOMETRY_CUDA_DISTANCE_EVALUATION_FAILED,
                               fields[0] + ": unresolved hemisphere must preserve a possible zero minimum");
                        if (encoded) {
                            const wire::Tree collection{7, 0, 4326, {},
                                {*wire::decode(fields[4].c_str()), *wire::decode(fields[3].c_str())}};
                            const auto mixed = make_wkb(wire::encode(collection, true, false));
                            const auto lhs = a == point.value ? a : mixed.value;
                            const auto rhs = b == point.value ? b : mixed.value;
                            request.operation = CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DISTANCE;
                            const auto zero = fixture.run(lhs, rhs, request);
                            request.operation = CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN;
                            const auto match = fixture.run(lhs, rhs, request);
                            expect(zero.status == CUGEO_GEOMETRY_CUDA_SUCCESS && zero.valid[0] &&
                                   zero.distances[0] == 0. && match.status == CUGEO_GEOMETRY_CUDA_SUCCESS &&
                                   match.valid[0] && match.booleans[0],
                                   fields[0] + ": shared point certifies zero for the collection");
                        }
                    } else {
                        const double meters = number(expected);
                        expect(distance.status == CUGEO_GEOMETRY_CUDA_SUCCESS && distance.valid[0] &&
                               std::fabs(distance.distances[0] - meters) <= (mode ? 32e-6 : 1e-6),
                               fields[0] + ": hemisphere distance " + distance.message);
                        expect(within.status == CUGEO_GEOMETRY_CUDA_SUCCESS && within.valid[0] &&
                               bool(within.booleans[0]) == (meters == 0.), fields[0] + ": hemisphere membership");
                        if (meters == 0.) expect(distance.distances[0] == 0., fields[0] + ": topology zero");
                    }
                    ++count;
                }
            }
        }
    }
    expect(input.eof() && count != 0, "missing geography hemisphere controls");
    std::cout << count << " WGS84 hemisphere pairs in both storage layouts\n";
}

void adjacent_radii_match(Fixture& fixture, bool use_wkb, const char* const (&wkt)[2],
                          const char* const (&wkb)[2], const double (&radii)[2]) {
    WkbColumn column;
    if (use_wkb)
        for (const auto* hex : wkb) column.append(bytes(hex), wire::decode(hex));
    const auto geometry = use_wkb ? column.make(fixture,4326) : fixture.decode({wkt[0],wkt[1]});
    Pairs request;
    request.count = 4;
    request.operation = CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN;
    request.distance_mode = CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHEROID;
    request.left_rows = std::vector<uint64_t>{0, 0, 1, 1};
    request.right_rows = std::vector<uint64_t>{1, 1, 0, 0};
    request.radii = std::vector<double>{radii[0], radii[1], radii[0], radii[1]};
    const auto result = fixture.run(geometry.value, geometry.value, request);
    expect(result.status == CUGEO_GEOMETRY_CUDA_SUCCESS, result.message);
    for (unsigned row = 0; row < request.count; ++row)
        expect(result.valid[row] && bool(result.booleans[row]) == (row % 2 == 1),
               "adjacent spheroid radius at row " + std::to_string(row));
}

}

int main(int argc, char** argv) {
    try {
        if (argc == 2) {
            const std::string mode = argv[1];
            Fixture fixture;
            if (mode=="--oblique-packed" || mode=="--oblique-wkb") {
                adjacent_radii_match(fixture, mode=="--oblique-wkb", oblique_wkt, oblique_wkb, oblique_radii);
            } else {
                expect(mode=="--polar-packed" || mode=="--polar-wkb","expected an adjacent-radius storage mode");
                adjacent_radii_match(fixture, mode=="--polar-wkb", polar_wkt, polar_wkb, polar_radii);
            }
            return 0;
        }
        expect(argc==3,"expected geography family and hemisphere fixtures");
        const auto corpus=read(argv[1]);
        Fixture fixture;
        const auto geometry=corpus.geometries.make(fixture,4326);
        for (unsigned mode=0; mode<2; ++mode) compare(fixture,geometry.value,corpus,mode);
        per_pair_modes(fixture,geometry.value,corpus);
        hemisphere_guards(fixture, argv[2]);
        return 0;
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}

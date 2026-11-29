// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Power-of-two scaling preserves determinant signs while ordinates stay
// normal, reaching exponents outside the expansion predicate's window.

#include "src/geometry/midpoint_predicates.cuh"
#include "src/geometry/region_relate.cuh"

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

// Eight ordinates: orient reads the first six as a, b, c; sum_of_products
// reads (a1, a2, b1, b2, c1, c2, d1, d2); midpoint::orient reads
// (p, q, a, b).
struct Triple {
    double v[8];
};

struct Signs {
    int unbounded;
    int orient;           // region_region::orient; 2 when unsupported
    int finite;           // region_region::orient_finite
    int finite_inline;    // register-only finite orientation
    int expansion;        // 2 when the expansion declines
    int sum_of_products;  // 2 when unsupported
    int midpoint;         // 2 when unsupported
};

using cugeo_geometry_cuda::geometry::region_region::OrientationSupport;

__global__ void evaluate(const Triple* triples, uint64_t count, Signs* signs) {
    const uint64_t index = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const double* v = triples[index].v;
    signs[index].unbounded =
        cugeo_geometry_cuda::geometry::orient_unbounded(v[0], v[1], v[2], v[3], v[4], v[5]);
    const auto orientation =
        cugeo_geometry_cuda::geometry::region_region::orient(v[0], v[1], v[2], v[3], v[4], v[5]);
    signs[index].orient =
        orientation.support == OrientationSupport::supported ? orientation.sign : 2;
    signs[index].finite =
        cugeo_geometry_cuda::geometry::region_region::orient_finite(v[0], v[1], v[2], v[3], v[4], v[5]);
    signs[index].finite_inline =
        cugeo_geometry_cuda::geometry::region_region::orient_finite_inline(v[0], v[1], v[2], v[3], v[4], v[5]);
    const auto expansion = cugeo_geometry_cuda::geometry::region_region::detail::orient_exact(
        v[0], v[1], v[2], v[3], v[4], v[5]);
    signs[index].expansion =
        expansion.support == OrientationSupport::supported ? expansion.sign : 2;
    const auto sum = cugeo_geometry_cuda::geometry::region_relate::sum_of_products(v[0], v[1], v[2], v[3],
                                                                     v[4], v[5], v[6], v[7]);
    signs[index].sum_of_products = sum.support == OrientationSupport::supported ? sum.sign : 2;
    bool supported = true;
    const int side = cugeo_geometry_cuda::geometry::midpoint::orient(v[0], v[1], v[2], v[3], v[4], v[5],
                                                       v[6], v[7], supported);
    signs[index].midpoint = supported ? side : 2;
}

void expect(bool condition, const std::string& message) {
    if (condition) return;
    std::fprintf(stderr, "FAILED: %s\n", message.c_str());
    std::exit(1);
}

void cuda(cudaError_t status, const char* operation) {
    expect(status == cudaSuccess,
           std::string(operation) + ": " + cudaGetErrorString(status));
}

std::vector<Signs> run(const std::vector<Triple>& triples) {
    Triple* device_triples = nullptr;
    Signs* device_signs = nullptr;
    cuda(cudaMalloc(&device_triples, triples.size() * sizeof(Triple)), "malloc");
    cuda(cudaMalloc(&device_signs, triples.size() * sizeof(Signs)), "malloc");
    cuda(cudaMemcpy(device_triples, triples.data(), triples.size() * sizeof(Triple),
                    cudaMemcpyHostToDevice),
         "upload");
    evaluate<<<unsigned((triples.size() + 127) / 128), 128>>>(
        device_triples, triples.size(), device_signs);
    cuda(cudaGetLastError(), "launch");
    std::vector<Signs> signs(triples.size());
    cuda(cudaMemcpy(signs.data(), device_signs, signs.size() * sizeof(Signs),
                    cudaMemcpyDeviceToHost),
         "download");
    cuda(cudaFree(device_triples), "free");
    cuda(cudaFree(device_signs), "free");
    return signs;
}

uint64_t state = 0x2545f4914f6cdd1dull;
uint64_t next() {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}
double unit() { return double(next() >> 11) * 0x1.0p-53 * 2.0 - 1.0; }

// Moderate-scale triples the expansion always answers: random, exactly
// collinear (integer multiples of one direction) and one ulp off collinear.
Triple moderate() {
    Triple t{};
    const auto kind = next() % 3;
    if (kind == 0) {
        for (double& value : t.v) value = unit() * 1e3;
    } else {
        const double dx = unit(), dy = unit(), ox = unit() * 7, oy = unit() * 7;
        for (int point = 0; point < 3; ++point) {
            const double step = double(int64_t(next() % 11) - 5);
            t.v[2 * point] = ox + step * dx;
            t.v[2 * point + 1] = oy + step * dy;
        }
        if (kind == 2) {
            const int at = int(next() % 6);
            t.v[at] = std::nextafter(t.v[at], next() % 2 ? INFINITY : -INFINITY);
        }
    }
    return t;
}


enum class Predicate { orient, sum_of_products, midpoint };

struct Witness {
    Triple record;
    Predicate predicate;
    int expected;
};

int pick(const Signs& signs, Predicate predicate) {
    if (predicate == Predicate::orient) return signs.orient;
    if (predicate == Predicate::sum_of_products) return signs.sum_of_products;
    return signs.midpoint;
}

int sign_beyond(double value, double bound) {
    return value > bound ? 1 : (value < -bound ? -1 : 0);
}

int unguarded(const Triple& t, Predicate predicate) {
    const double* v = t.v;
    if (predicate == Predicate::orient) {
        const double left = (v[0] - v[4]) * (v[3] - v[5]);
        const double right = (v[1] - v[5]) * (v[2] - v[4]);
        return sign_beyond(left - right,
                           3.3306690738754716e-16 * (std::fabs(left) + std::fabs(right)));
    }
    if (predicate == Predicate::sum_of_products) {
        const double left = (v[0] - v[1]) * (v[2] - v[3]);
        const double right = (v[4] - v[5]) * (v[6] - v[7]);
        return sign_beyond(left + right,
                           3.3306690738754716e-16 * (std::fabs(left) + std::fabs(right)));
    }
    const double dx = v[2] - v[0], dy = v[3] - v[1];
    const double la = dx * (v[5] - v[1]), ra = dy * (v[4] - v[0]);
    const double lb = dx * (v[7] - v[1]), rb = dy * (v[6] - v[0]);
    return sign_beyond((la - ra) + (lb - rb), 6.7e-16 * (std::fabs(la) + std::fabs(ra) +
                                                         std::fabs(lb) + std::fabs(rb)));
}

// orient(a, b, c) = (ax - cx)(by - cy) + (cy - ay)(bx - cx).
Triple as_sum_of_products(const Triple& t) {
    const double* v = t.v;
    return {{v[0], v[4], v[3], v[5], v[5], v[1], v[2], v[4]}};
}

// 2 orient(c -> a, m) for the segment b .. b' (b' = b, or b nudged by a few
// ulps), which is orient(a, b, c) when b' = b.
Triple as_midpoint(const Triple& t, bool nudge = false) {
    const double* v = t.v;
    double bx = v[2], by = v[3];
    if (nudge) {
        for (int step = int(next() % 9) - 4; step != 0; step += step > 0 ? -1 : 1)
            bx = std::nextafter(bx, step > 0 ? INFINITY : -INFINITY);
        for (int step = int(next() % 9) - 4; step != 0; step += step > 0 ? -1 : 1)
            by = std::nextafter(by, step > 0 ? INFINITY : -INFINITY);
    }
    return {{v[4], v[5], v[0], v[1], v[2], v[3], bx, by}};
}

double magnitude(int exponent) {
    return std::ldexp(1.0 + double(next() >> 11) * 0x1.0p-53, exponent) *
           (next() % 2 ? 1.0 : -1.0);
}

// c up to 2^40 times larger than the offsets a - c and b - c of about
// 2^-510, b - c nearly parallel to a - c, b nudged a few ulps.
Triple underflow_triple() {
    const int e = -516 + int(next() % 11);
    const double cx = magnitude(e + 1 + int(next() % 40));
    const double cy = magnitude(e + 1 + int(next() % 40));
    const double dx = magnitude(e), dy = magnitude(e);
    const double k = 0.3 + 2.7 * double(next() >> 11) * 0x1.0p-53;
    double by = cy + dy * k;
    for (int step = int(next() % 7) - 3; step != 0; step += step > 0 ? -1 : 1)
        by = std::nextafter(by, step > 0 ? INFINITY : -INFINITY);
    const double p[6] = {cx + dx, cy + dy, cx + dx * k, by, cx, cy};
    const int rotation = 2 * int(next() % 3);
    Triple t{};
    for (int index = 0; index < 6; ++index) t.v[index] = p[(index + rotation) % 6];
    return t;
}

}  // namespace

int main() {
    // 1. Agreement with the expansion inside its window.
    std::vector<Triple> base;
    for (int index = 0; index < 20000; ++index) base.push_back(moderate());
    const auto reference = run(base);
    int collinear = 0;
    for (size_t index = 0; index < base.size(); ++index) {
        expect(reference[index].expansion != 2, "moderate triple is in the expansion window");
        expect(reference[index].unbounded == reference[index].expansion &&
                   reference[index].orient == reference[index].expansion &&
                   reference[index].finite == reference[index].expansion &&
                   reference[index].finite_inline == reference[index].expansion,
               "unbounded sign equals the expansion sign, triple " + std::to_string(index));
        collinear += reference[index].expansion == 0;
    }
    expect(collinear > 2000, "fixture has exactly collinear triples");

    // 2. Scale invariance out to both range ends, where the expansion declines.
    int declined = 0;
    for (int exponent : {-1000, -900, -700, -470, -450, 440, 460, 600, 900, 1010}) {
        std::vector<Triple> scaled;
        std::vector<int> expected;
        for (size_t index = 0; index < base.size(); ++index) {
            Triple t = base[index];
            bool exact = true;
            for (double& value : t.v) {
                const double moved = std::ldexp(value, exponent);
                exact = exact && std::isfinite(moved) &&
                        (moved == 0.0 || std::fabs(moved) >= DBL_MIN) &&
                        std::ldexp(moved, -exponent) == value;
                value = moved;
            }
            if (!exact) continue;
            scaled.push_back(t);
            expected.push_back(reference[index].expansion);
        }
        expect(scaled.size() > base.size() / 2, "most triples scale exactly");
        const auto signs = run(scaled);
        for (size_t index = 0; index < scaled.size(); ++index) {
            expect(signs[index].unbounded == expected[index] &&
                       signs[index].finite == expected[index] &&
                       signs[index].finite_inline == expected[index] &&
                       (signs[index].orient == expected[index] || signs[index].orient == 2),
                   "sign is invariant under scaling by 2^" + std::to_string(exponent));
            declined += signs[index].expansion == 2;
        }
    }
    expect(declined > 20000, "scaled fixture reaches the expansion's refusals");

    // 3. Witnesses at the range ends. With D = (ax - cx)(by - cy) -
    // (ay - cy)(bx - cx), each expected sign is derived by hand.
    const double M = DBL_MAX, tiny = 0x1.0p-1074;
    const std::vector<Triple> witnesses{
        // On y = x at 1e149: D = 0 (the expansion declines).
        {{1e149, 1e149, 2e149, 2e149, 4e149, 4e149}},
        // a = (p, p), c = (q, q), b = (r, r + u): D = (p - q) u < 0.
        {{1e149, 1e149, 3e149, std::nextafter(3e149, INFINITY), 2e149, 2e149}},
        // Differences overflow binary64: D = 2M * M > 0.
        {{M, 0, 0, M, -M, 0}},
        // On y = x from the smallest subnormal to 2^1000: D = 0.
        {{0, 0, tiny, tiny, 0x1.0p1000, 0x1.0p1000}},
        // c = (t, 2t) off that line: D = (-t)(2^1000 - 2t) + 2t(2^1000 - t)
        // = t 2^1000 > 0.
        {{0, 0, 0x1.0p1000, 0x1.0p1000, tiny, 2 * tiny}},
        // D = t^2 = 2^-2148 > 0, far below the subnormal range.
        {{tiny, 0, 0, tiny, 0, 0}},
        // c = 0: D = 2^1000 2^-1000 - 2^-1074 2^1000 = 1 - 2^-74 > 0, terms
        // 2^-74 and 1 from ordinates 2^2074 apart.
        {{0x1.0p1000, tiny, 0x1.0p1000, 0x1.0p-1000, 0, 0}},
    };
    const std::vector<int> expected{0, -1, 1, 0, 1, 1, 1};
    const auto signs = run(witnesses);
    for (size_t index = 0; index < witnesses.size(); ++index)
        expect(signs[index].unbounded == expected[index] &&
                   signs[index].finite == expected[index] &&
                   signs[index].finite_inline == expected[index] &&
                   (signs[index].orient == expected[index] || signs[index].orient == 2),
               "range-end witness " + std::to_string(index));
    expect(signs[0].expansion == 2 && signs[2].expansion == 2 && signs[3].expansion == 2,
           "witnesses 0, 2 and 3 are outside the expansion window");

    // Subnormal products invalidate relative-error bounds; exact rational
    // witnesses require the guarded sign or refusal, never a wrong sign.
    const Triple first{{0x1.5dc7b3bc404cap-510, 0x1.63c429a702030p-512, 0x1.7a90cb13d8bc6p-510,
                        0x1.049cdb9a1faddp-511, 0x1.48b42a40cc094p-510, 0x1.d53d34faa16bbp-513}};
    const Triple second{{-0x1.45c8528cc78c2p-515, -0x1.b4e1091d5a7e4p-515,
                         -0x1.26976d81b8118p-514, -0x1.8b0d2d36bbac4p-514,
                         0x1.37fdcb370c654p-574, -0x1.a550b1d23b321p-568}};
    const std::vector<Witness> underflow{
        {first, Predicate::orient, 1},
        {second, Predicate::orient, -1},
        {as_sum_of_products(first), Predicate::sum_of_products, 1},
        {as_sum_of_products(second), Predicate::sum_of_products, -1},
        {as_midpoint(first), Predicate::midpoint, 1},
        {as_midpoint(second), Predicate::midpoint, -1},
        {{{0x1.0954789d701b8p-511, 0x1.746c4f7242446p-512, -0x1.107a273ae6f5dp-514,
           0x1.6f681a23dae93p-516, 0x1.6f681a23dae93p-516, -0x1.fe3132954f6eap-514,
           0x1.d42e3e3b87464p-512, 0x1.746c4f7242446p-512}},
         Predicate::sum_of_products, 1},
        {{{0x1.84cfa4ee2173bp-507, 0x1.b89477c065262p-517, 0x1.8501c2be91882p-507,
           0x1.0016e0ce3eb46p-518, 0x1.843f5fd140549p-507, 0x1.4f1180147656fp-515,
           0x1.843f5fd140546p-507, 0x1.4f1180147656dp-515}},
         Predicate::midpoint, -1},
        {{{-0x1.6bde91482b537p-512, 0x1.7d3dd67dcf655p-508, -0x1.9e9781047aec3p-512,
           0x1.796ca91f60f6ep-508, -0x1.93b5032c353e3p-512, 0x1.7a3e5b6f15f98p-508,
           -0x1.93b5032c353e7p-512, 0x1.7a3e5b6f15f97p-508}},
         Predicate::midpoint, -1},
    };
    std::vector<Triple> underflow_records;
    for (const auto& witness : underflow) underflow_records.push_back(witness.record);
    const auto underflow_signs = run(underflow_records);
    for (size_t index = 0; index < underflow.size(); ++index) {
        const auto& witness = underflow[index];
        expect(unguarded(witness.record, witness.predicate) == -witness.expected,
               "underflow witness " + std::to_string(index) + " defeats the unguarded filter");
        const int got = pick(underflow_signs[index], witness.predicate);
        expect(got == witness.expected || got == 2,
               "underflow witness " + std::to_string(index));
    }
    expect(underflow_signs[0].unbounded == 1 && underflow_signs[1].unbounded == -1 &&
               underflow_signs[0].finite == 1 && underflow_signs[1].finite == -1 &&
               underflow_signs[0].finite_inline == 1 && underflow_signs[1].finite_inline == -1,
           "orient_unbounded and orient_finite on the underflow triples");

    // A determinant of 2^-1040 remains nonzero despite subnormal products;
    // an absolute-error bound can decide beyond the expansion's window.
    const double s = 0x1.0p-520;
    const Triple clear_triples[] = {
        {{s, 0, 0, s, 0, 0}},
        {{s, 0x1.0p-30 * s, 0x1.0p-30 * s, s, 0x1.0p-30 * s, 0x1.0p-30 * s}},
        {{0, s, s, 0, 0, 0}},
    };
    const int clear_signs[] = {1, 1, -1};
    std::vector<Triple> clear;
    for (const Triple& t : clear_triples) {
        clear.push_back(t);
        clear.push_back(as_sum_of_products(t));
    }
    const auto clear_result = run(clear);
    for (size_t index = 0; index < 3; ++index) {
        const auto& o = clear_result[2 * index];
        const auto& p = clear_result[2 * index + 1];
        expect(o.orient == clear_signs[index] && o.expansion == clear_signs[index] &&
                   o.finite == clear_signs[index] && o.finite_inline == clear_signs[index] &&
                   p.sum_of_products == clear_signs[index],
               "subnormal products away from collinear are decided, triple " +
                   std::to_string(index));
    }

    // Scaling by 2^600 moves these products into the normal range without
    // changing the exact sign; finite orientation must not refuse.
    std::vector<Triple> small, large;
    std::vector<Predicate> kinds;
    for (int index = 0; index < 30000; ++index) {
        const Triple t = underflow_triple();
        for (const Triple& record : {t, as_sum_of_products(t), as_midpoint(t, true)}) {
            Triple scaled = record;
            bool exact = true;
            for (double& value : scaled.v) {
                value = std::ldexp(value, 600);
                exact = exact && (value == 0.0 || std::fabs(value) >= DBL_MIN) &&
                        std::ldexp(value, -600) == record.v[&value - scaled.v];
            }
            expect(exact, "underflow record scales exactly");
            small.push_back(record);
            large.push_back(scaled);
        }
        kinds.insert(kinds.end(),
                     {Predicate::orient, Predicate::sum_of_products, Predicate::midpoint});
    }
    const auto small_signs = run(small);
    const auto large_signs = run(large);
    int unguarded_wrong = 0, refused = 0;
    for (size_t index = 0; index < small.size(); ++index) {
        const int expected = pick(large_signs[index], kinds[index]);
        expect(expected != 2, "the scaled record is decided");
        if (kinds[index] == Predicate::orient) {
            expect(large_signs[index].expansion == expected, "scaled sign is the expansion's");
            expect(small_signs[index].finite == expected && small_signs[index].finite_inline == expected,
                   "orient_finite on underflow record " + std::to_string(index));
        }
        const int got = pick(small_signs[index], kinds[index]);
        refused += got == 2;
        expect(got == expected || got == 2,
               "underflow record " + std::to_string(index) + " keeps its scaled sign");
        const int filter = unguarded(small[index], kinds[index]);
        unguarded_wrong += filter != 0 && filter != expected;
    }
    std::printf(
        "unbounded orientation: %zu moderate, %d declined by the expansion, %zu witnesses, "
        "%zu underflow records (%d wrong under the unguarded filters, %d refused)\n",
        base.size(), declined, witnesses.size() + underflow.size(), small.size(),
        unguarded_wrong, refused);
    return 0;
}

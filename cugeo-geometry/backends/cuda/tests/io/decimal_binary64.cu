// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The shared decimal parser (src/io/text/decimal.cuh) against the host C
// library's strtod, bit for bit: grammar, the fast path, the exact
// shared-memory path (forced on every token as well), overflow detection
// without conversion, and a large deterministic random corpus. Usage:
//   cugeo_geometry_cuda_decimal_binary64 [random_tokens]   (default 400000)
#include "../../src/io/text/decimal.cuh"

#include <cuda_runtime.h>
#include <cerrno>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace cugeo_geometry_cuda::text;

namespace {
void cuda_ok(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Result {
    uint64_t end;
    int64_t scientific;
    uint64_t value;  // parse_binary64
    uint64_t exact;  // parse_exact, forced
    uint64_t fast;   // parse_fast (valid when fast_ok)
    uint64_t lemire; // Eisel-Lemire alone (valid when lemire_ok)
    uint64_t clinger;
    uint8_t valid, zero, negative, fast_ok, overflows, value_ok, exact_ok, clinger_ok, lemire_ok;
};

constexpr unsigned block = 32;
__global__ void __launch_bounds__(block) parse_tokens(const uint8_t* chars, const uint64_t* offsets, uint64_t count,
                                                      Result* out) {
    __shared__ ExactWorkspace workspace[block];
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(blockDim.x) * gridDim.x) {
        const uint64_t begin = offsets[i], end = offsets[i + 1];
        const DecimalToken t = scan_decimal(chars, begin, end);
        Result r{};
        r.end = t.end - begin;
        r.scientific = t.scientific;
        r.valid = t.valid;
        r.zero = t.zero;
        r.negative = t.negative;
        if (t.valid) {
            double value = 0, exact = 0, fast = 0, clinger = 0, lemire = 0;
            r.value_ok = parse_binary64(chars, begin, t, workspace[threadIdx.x], value);
            r.exact_ok = parse_exact(chars, begin, t.end, t, workspace[threadIdx.x], exact);
            r.fast_ok = parse_fast(chars, begin, t.end, fast);
            const detail::Significand v = detail::load_significand(chars, begin, t.end);
            r.clinger_ok = detail::parse_clinger(v, clinger);
            r.lemire_ok = detail::parse_eisel_lemire(v, lemire);
            r.value = uint64_t(__double_as_longlong(value));
            r.exact = uint64_t(__double_as_longlong(exact));
            r.fast = uint64_t(__double_as_longlong(fast));
            r.lemire = uint64_t(__double_as_longlong(lemire));
            r.clinger = uint64_t(__double_as_longlong(clinger));
            r.overflows = decimal_overflows(chars, begin, t);
        }
        out[i] = r;
    }
}

uint64_t bits(double value) {
    uint64_t out;
    std::memcpy(&out, &value, 8);
    return out;
}
double from_bits(uint64_t value) {
    double out;
    std::memcpy(&out, &value, 8);
    return out;
}

struct Corpus {
    std::vector<std::string> tokens;
    std::vector<int> expect_valid;  // 1 valid, 0 invalid, -1 unspecified (must agree with strtod)
    uint64_t written = 0;           // the hand-written tokens, before the generated ones
    void add(std::string token, int valid = 1) {
        tokens.push_back(std::move(token));
        expect_valid.push_back(valid);
    }
};

// Exact decimal expansion of a dyadic long double (glibc prints exactly),
// trimmed of trailing zeros, in scientific form.
std::string exact_decimal(long double value) {
    std::vector<char> buffer(1200);
    std::snprintf(buffer.data(), buffer.size(), "%.1100Le", value);
    std::string text(buffer.data());
    const auto e = text.find('e');
    std::string mantissa = text.substr(0, e), exponent = text.substr(e);
    while (!mantissa.empty() && mantissa.back() == '0') mantissa.pop_back();
    if (!mantissa.empty() && mantissa.back() == '.') mantissa.pop_back();
    return mantissa + exponent;
}
// The decimal string one unit away in its last digit (up or down).
std::string nudge(std::string token, bool up) {
    const auto e = token.find('e');
    auto last = (e == std::string::npos ? token.size() : e) - 1;
    for (auto i = last;; --i) {
        char& c = token[i];
        if (c < '0' || c > '9') {
            if (i == 0) break;
            continue;
        }
        if (up) {
            if (c != '9') { ++c; return token; }
            c = '0';
        } else {
            if (c != '0') { --c; return token; }
            c = '9';
        }
        if (i == 0) break;
    }
    return token;  // saturated; still a valid token
}

void build(Corpus& c, uint64_t random_tokens) {
    // Grammar.
    for (const char* t : {"0", "-0", "+0", "0.", ".0", "-.0", "+.5", "5.", "1e5", "1E5", "1e+5", "1e-5", "1.5e-0",
                          "00012", "-000.000", "0e0", "123456789", "1.25", "-2.5", ".5e1", "5.e1", "1e0000000000000000000000001",
                          "1e-0000000000000000000000001"})
        c.add(t);
    for (const char* t : {"", "+", "-", ".", "+.", "-.", "e5", ".e5", "1e", "1e+", "1e-", "1.2.3", "1..2", "--1",
                          "+-1", "1-2", "1+", "1e2e3", "1e2.5", "1e+-2", "e", "1ee5", "1.e", "1.5e+", ".-5"})
        c.add(t, 0);
    // Exact-bits and extreme-exponent tokens.
    for (const char* t : {"1.234567890123456789", "9007199254740993", "2.2250738585072014e-308", "4.9406564584124654e-324",
                          "1.7976931348623157e308", "0.1000000000000000055511151231257827021181583404541015625",
                          "1.00000000000000011102230246251565404236316680908203125",
                          "1.00000000000000011102230246251565404236316680908203126",
                          "2.4703282292062327208828439643411068618252990130716e-324", "1000000000000000128",
                          "1e1000000", "-1e1000000", "1e-1000000", "-1e-1000000", "0e1000000", "-0e1000000",
                          "0e-1000000", "-0e-1000000"})
        c.add(t);
    c.add("1." + std::string(767, '0') + "1");
    c.add("1." + std::string(800, '0') + "1");
    c.add(std::string(900, '9'));
    c.add("0." + std::string(400, '0') + "1e400");
    c.add(std::string(1, '1') + std::string(1000, '0') + "e-1000");
    c.add("." + std::string(1000, '0') + "123e1001");
    // Subnormal, normal and overflow boundaries.
    for (const char* t : {"4.9e-324", "5e-324", "2e-324", "2.4703282292062327e-324", "2.4703282292062328e-324",
                          "2.470328229206232720882778e-324", "2.4703282292062327208828439643e-324",
                          "1e-323", "2.2250738585072009e-308", "2.2250738585072011e-308", "2.2250738585072012e-308",
                          "2.225073858507201136057409796709131975934819546351645648e-308", "1e-320", "3e-324",
                          "7.4109846876186982e-324", "1.7976931348623158e308", "1.7976931348623159e308",
                          "1.797693134862315807e308", "1.797693134862315808e308", "1.8e308", "1e309", "-1e309",
                          "179769313486231580793728971405303415079934132710037826936173778980444968292764750946649017977587207096330286416692887910946555547851940402630657488671505820681908902000708383676273854845817711531764475730270069855571366959622842914819860834936475292719074168444365510704342711559699508093042880177904174497791",
                          "179769313486231580793728971405303415079934132710037826936173778980444968292764750946649017977587207096330286416692887910946555547851940402630657488671505820681908902000708383676273854845817711531764475730270069855571366959622842914819860834936475292719074168444365510704342711559699508093042880177904174497792",
                          "179769313486231580793728971405303415079934132710037826936173778980444968292764750946649017977587207096330286416692887910946555547851940402630657488671505820681908902000708383676273854845817711531764475730270069855571366959622842914819860834936475292719074168444365510704342711559699508093042880177904174497792.000000000000000000001",
                          "17976931348623158079372897140530341507993413271003782693617377898044496829276475094664901797758720709633028641669288791094655554785194040263065748867150582068190890200070838367627385484581771153176447573027006985099187669e90",
                          "9007199254740992", "9007199254740993", "9007199254740994", "9007199254740995",
                          "18014398509481985", "1e22", "1e23", "9.999999999999999e22", "8.98846567431158e307",
                          "4503599627370496.5", "4503599627370497.5", "123456789012345678901234567890",
                          "0.000000000000000000000000000000000000000000001", "3.0000000000000000000000000001e-300"})
        c.add(t);
    c.written = c.tokens.size();
    // Halfway cases (and one unit either side in the last digit) of random
    // doubles across the whole range, subnormals included.
    std::mt19937_64 rng(20260929);
    for (int i = 0; i < 4000; ++i) {
        uint64_t b = rng() & 0x7fefffffffffffffull;
        if (i % 4 == 0) b &= 0x000fffffffffffffull;  // subnormal
        const double d = from_bits(b), n = std::nextafter(d, INFINITY);
        const long double mid = (static_cast<long double>(d) + static_cast<long double>(n)) / 2;
        std::string token = exact_decimal(mid);
        if (rng() & 1) token = "-" + token;
        c.add(nudge(token, true));
        c.add(nudge(token, false));
        c.add(std::move(token));
    }
    // Round trips of random doubles at 15, 16 and 17 significant digits, and
    // shortest-ish forms.
    for (int i = 0; i < 20000; ++i) {
        uint64_t b = rng() & 0x7fefffffffffffffull;
        if (i % 8 == 0) b &= 0x000fffffffffffffull;
        if (rng() & 1) b |= 1ull << 63;
        char buffer[64];
        std::snprintf(buffer, sizeof buffer, "%.*g", 15 + int(i % 3), from_bits(b));
        c.add(buffer);
        std::snprintf(buffer, sizeof buffer, "%.*e", int(rng() % 25), from_bits(b));
        c.add(buffer);
    }
    for (int i = 0; i < 60000; ++i) {
        const double base_x = i % 2 ? -122.4194155 : 2.3522219, base_y = i % 2 ? 37.7749295 : 48.856614;
        const double jitter = double(int64_t(rng() % 2000001) - 1000000) * 1e-7;
        const double value = (i % 4 < 2 ? base_x : base_y) + jitter + (i % 3 ? 1e-15 * double(rng() % 7) : 0.0);
        char buffer[40];
        for (int precision = 15; precision <= 17; ++precision) {
            std::snprintf(buffer, sizeof buffer, "%.*g", precision, value);
            if (std::strtod(buffer, nullptr) == value) break;
        }
        c.add(buffer);
    }
    // Random tokens: 1..45 random digits, a random decimal point,
    // a random sign and an exponent in [-340, 310]; plus plain decimals of
    // ordinary geographic magnitude.
    const char* digits = "0123456789";
    for (uint64_t i = 0; i < random_tokens; ++i) {
        const int count = 1 + int(rng() % 45);
        std::string d;
        for (int k = 0; k < count; ++k) d.push_back(digits[rng() % 10]);
        const int point = int(rng() % (count + 1));
        std::string mantissa = point == 0 ? "." + d : point == count ? d + "." : d.substr(0, point) + "." + d.substr(point);
        if (rng() & 1) mantissa = (rng() & 1 ? "-" : "+") + mantissa;
        if (i % 4 == 3) {
            c.add(mantissa);
            continue;
        }
        const int exponent = int(rng() % 651) - 340;
        c.add(mantissa + (rng() & 1 ? "e" : "E") + (exponent < 0 ? "-" : rng() & 1 ? "+" : "") +
              std::to_string(exponent < 0 ? -exponent : exponent));
    }
}
}  // namespace

// [random tokens [stride]]: with a stride, every hand-written token and
// every stride-th generated one.
int main(int argc, char** argv) {
    try {
        const uint64_t random_tokens = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 400000;
        const uint64_t stride = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1;
        if (stride == 0) throw std::runtime_error("stride must be positive");
        cuda_ok(cudaSetDevice(0));
        Corpus corpus;
        build(corpus, random_tokens);
        if (stride > 1) {
            Corpus sampled;
            for (uint64_t i = 0; i < corpus.tokens.size(); ++i)
                if (i < corpus.written || (i - corpus.written) % stride == 0)
                    sampled.add(std::move(corpus.tokens[i]), corpus.expect_valid[i]);
            corpus = std::move(sampled);
        }
        const uint64_t count = corpus.tokens.size();
        std::vector<uint64_t> offsets(count + 1);
        std::string chars;
        for (uint64_t i = 0; i < count; ++i) {
            offsets[i] = chars.size();
            chars += corpus.tokens[i];
        }
        offsets[count] = chars.size();
        uint8_t* d_chars = nullptr;
        uint64_t* d_offsets = nullptr;
        Result* d_results = nullptr;
        // Exact-size allocations so memcheck sees any read past the corpus.
        cuda_ok(cudaMalloc(&d_chars, chars.size()));
        cuda_ok(cudaMalloc(&d_offsets, offsets.size() * 8));
        cuda_ok(cudaMalloc(&d_results, count * sizeof(Result)));
        cuda_ok(cudaMemcpy(d_chars, chars.data(), chars.size(), cudaMemcpyHostToDevice));
        cuda_ok(cudaMemcpy(d_offsets, offsets.data(), offsets.size() * 8, cudaMemcpyHostToDevice));
        const uint64_t grid = std::min<uint64_t>((count + block - 1) / block, 65535);
        parse_tokens<<<unsigned(grid), block>>>(d_chars, d_offsets, count, d_results);
        cuda_ok(cudaGetLastError());
        std::vector<Result> results(count);
        cuda_ok(cudaMemcpy(results.data(), d_results, count * sizeof(Result), cudaMemcpyDeviceToHost));
        cudaFree(d_chars);
        cudaFree(d_offsets);
        cudaFree(d_results);

        uint64_t failures = 0, valid = 0, fast = 0, clinger = 0, lemire = 0, overflow = 0, subnormal = 0;
        auto fail = [&](uint64_t i, const char* what, uint64_t got, uint64_t want) {
            if (++failures <= 20) {
                const std::string& t = corpus.tokens[i];
                std::fprintf(stderr, "token %" PRIu64 " \"%.80s%s\": %s got %016" PRIx64 " want %016" PRIx64 "\n", i,
                             t.c_str(), t.size() > 80 ? "..." : "", what, got, want);
            }
        };
        for (uint64_t i = 0; i < count; ++i) {
            const std::string& token = corpus.tokens[i];
            const Result& r = results[i];
            const auto* bytes = reinterpret_cast<const uint8_t*>(token.data());
            const DecimalToken host = scan_decimal(bytes, 0, token.size());
            if (host.valid != bool(r.valid) || host.end != r.end || (host.valid && host.scientific != r.scientific))
                fail(i, "host/device scan", r.valid, host.valid);
            if (corpus.expect_valid[i] >= 0 && bool(r.valid) != bool(corpus.expect_valid[i]))
                fail(i, "grammar", r.valid, uint64_t(corpus.expect_valid[i]));
            if (!r.valid) continue;
            ++valid;
            if (r.end != token.size()) fail(i, "token end", r.end, token.size());
            char* stop = nullptr;
            errno = 0;
            const double expected = std::strtod(token.c_str(), &stop);
            if (stop != token.c_str() + token.size()) fail(i, "strtod consumed", uint64_t(stop - token.c_str()), token.size());
            const uint64_t want = bits(expected);
            if (!r.value_ok || r.value != want) fail(i, "parse_binary64", r.value, want);
            if (!r.exact_ok || r.exact != want) fail(i, "parse_exact", r.exact, want);
            if (r.lemire_ok) {
                ++lemire;
                if (r.lemire != want) fail(i, "eisel_lemire", r.lemire, want);
            }
            if (r.clinger_ok) {
                ++clinger;
                if (r.clinger != want) fail(i, "clinger", r.clinger, want);
            }
            if (r.fast_ok) {
                ++fast;
                if (r.fast != want) fail(i, "parse_fast", r.fast, want);
            }
            if (bool(r.overflows) != std::isinf(expected)) fail(i, "decimal_overflows", r.overflows, std::isinf(expected));
            if (bool(r.negative) != (token[0] == '-')) fail(i, "sign", r.negative, token[0] == '-');
            overflow += std::isinf(expected);
            subnormal += std::fpclassify(expected) == FP_SUBNORMAL;
        }
        std::printf("decimal_binary64: %" PRIu64 " tokens, %" PRIu64 " valid (%" PRIu64 " fast path: %" PRIu64
                    " Clinger, %" PRIu64 " Eisel-Lemire; %" PRIu64 " overflow, %" PRIu64 " subnormal), %" PRIu64
                    " failures\n",
                    count, valid, fast, clinger, lemire, overflow, subnormal, failures);
        return failures ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "decimal_binary64: %s\n", e.what());
        return 1;
    }
}

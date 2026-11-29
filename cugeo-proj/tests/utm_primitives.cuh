// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Merge tier. Independent rational rounding cells and the private conditional
// pre-round bound supplement the operation's runtime-PROJ micrometre contract.
#pragma once
#include <cstring>
#include <limits>

struct PrimitiveControl {
  const char* name;
  unsigned kind;
  bool diagnostic;
  double a, b, expected, second, tail, second_tail;
};
struct DotControl { unsigned node; double a, b, nh, nl, dh, dl; };
#include "fixtures/utm_primitives.cuh"

struct PrimitiveResult {
  double value, second, native_value;
  d::angle_pair angle;
  bool refined;
};

__global__ void primitive_rows(const PrimitiveControl* input, PrimitiveResult* output,
                                std::size_t count) {
  const auto i = std::size_t(blockIdx.x)*blockDim.x + threadIdx.x;
  if (i >= count) return;
  const auto c = input[i];
  PrimitiveResult r{};
  if (c.kind == 0) {
    d::precise_sincos(c.a, &r.value, &r.second);
  } else if (c.kind == 1) {
    r.value = d::inverse_hypot(c.a, c.b);
    r.native_value = hypot(c.a, c.b);
  } else if (c.kind == 2) {
    r.value = d::latitude_atan2(c.a, c.b);
    r.refined = d::latitude_angle(c.a, c.b, &r.angle);
  } else if (c.kind == 7) {
    r.refined = d::node_sincos(d::expand_node(d::reduce_quadrant(c.a)), &r.value, &r.second);
  } else if (c.kind == 8) {
    d::series_sincos(d::reduce_quadrant(c.a), &r.value, &r.second);
  } else if (c.kind == 9) {
    d::precise_sincos(c.a, &r.value, &r.second, false);
  } else if (c.kind == 3) r.value = d::latitude_denominator_ok(c.a);
  else if (c.kind == 4) r.value = d::latitude_head_ok(c.a);
  else if (c.kind == 5) r.value = d::latitude_tail_ok(c.a);
  else if (c.kind == 6) r.value = d::latitude_result_ok(c.a);
  output[i] = r;
}

static bool primitive_equal(double a, double b) {
  return (std::isnan(a) && std::isnan(b)) || std::memcmp(&a, &b, sizeof(a)) == 0;
}

static bool within_ulps(double a, double b, long long bound) {
  if (std::isnan(a) || std::isnan(b)) return std::isnan(a) && std::isnan(b);
  long long x, y;
  std::memcpy(&x, &a, sizeof(a));
  std::memcpy(&y, &b, sizeof(b));
  x = x < 0 ? std::numeric_limits<long long>::min() - x : x;
  y = y < 0 ? std::numeric_limits<long long>::min() - y : y;
  return x - y <= bound && y - x <= bound;
}

// precise_sincos rounds to nearest within utm_sincos_limit; beyond it CUDA
// sincos holds its documented 2 ulp.
static bool sincos_matches(const PrimitiveControl& c, const PrimitiveResult& r) {
  if (std::abs(c.a) <= d::utm_sincos_limit)
    return primitive_equal(r.value, c.expected) && primitive_equal(r.second, c.second);
  return within_ulps(r.value, c.expected, 2) && within_ulps(r.second, c.second, 2);
}

// node_sincos decides, correctly, every control the oracle places beyond
// three interval half-widths of a rounding boundary, and none within a quarter
// of its error bound; tail is 1 where it must decide.
static bool node_matches(const PrimitiveControl& c, const PrimitiveResult& r) {
  const bool decided = c.tail != 0;
  return r.refined == decided &&
         (!decided || (primitive_equal(r.value, c.expected) && primitive_equal(r.second, c.second)));
}

// |value - (head + tail)| within bound ulps of the exact value head + tail.
static bool within_exact_ulps(double value, double head, double tail, long double bound) {
  const long double exact = (long double)head + tail;
  if (exact == 0) return value == 0;
  const long double ulp = std::ldexp(1.0L, std::max(std::ilogb(exact) - 52, -1074));
  return std::abs((long double)value - exact) <= bound*ulp;
}

__global__ void dot_rows(const DotControl* input, d::angle_pair* output, std::size_t count) {
  const auto i = std::size_t(blockIdx.x)*blockDim.x + threadIdx.x;
  if (i >= count) return;
  const auto c = input[i];
  output[2*i] = d::angle_dot(c.a, c.b, d::utm_angle_nodes[c.node], true);
  output[2*i + 1] = d::angle_dot(c.a, c.b, d::utm_angle_nodes[c.node], false);
}

static bool bounded_pair(d::angle_pair actual, double hi, double lo, long double bound) {
  const long double error = (long double)(actual.hi - hi) + (long double)actual.lo - (long double)lo;
  return std::abs(error) + 0x1p-104L < bound &&
         std::abs(actual.lo) <= 0x1p-53*std::abs(actual.hi) + 0x1p-1074;
}

static void run_dot_pairs() {
  const auto count = sizeof(dot_controls)/sizeof(dot_controls[0]);
  if (!count) throw std::runtime_error("empty dot controls");
  DotControl* input;
  d::angle_pair* output;
  std::vector<d::angle_pair> results(2*count);
  check(cudaMalloc(&input, sizeof(dot_controls)));
  check(cudaMalloc(&output, 2*count*sizeof(d::angle_pair)));
  check(cudaMemcpy(input, dot_controls, sizeof(dot_controls), cudaMemcpyHostToDevice));
  dot_rows<<<(count + 127)/128, 128>>>(input, output, count);
  check(cudaGetLastError());
  check(cudaMemcpy(results.data(), output, 2*count*sizeof(d::angle_pair), cudaMemcpyDeviceToHost));
  check(cudaFree(output));
  check(cudaFree(input));
  for (std::size_t i = 0; i < count; ++i) {
    const auto& c = dot_controls[i];
    if (!bounded_pair(results[2*i], c.nh, c.nl, 0x1p-99L) ||
        !bounded_pair(results[2*i+1], c.dh, c.dl, 0x1p-99L))
      throw std::runtime_error("compensated dot enclosure or nonoverlap failed");
  }
  std::printf("DOT PAIRS compared=%zu\n", 2*count);
}

static void run_primitives(bool diagnostics) {
  run_dot_pairs();
  const auto count = sizeof(primitive_controls)/sizeof(primitive_controls[0]);
  if (!count) throw std::runtime_error("empty primitive controls");
  PrimitiveControl* input;
  PrimitiveResult* output;
  std::vector<PrimitiveResult> results(count);
  check(cudaMalloc(&input, sizeof(primitive_controls)));
  check(cudaMalloc(&output, count*sizeof(PrimitiveResult)));
  check(cudaMemcpy(input, primitive_controls, sizeof(primitive_controls), cudaMemcpyHostToDevice));
  primitive_rows<<<(count + 127)/128, 128>>>(input, output, count);
  check(cudaGetLastError());
  check(cudaMemcpy(results.data(), output, count*sizeof(PrimitiveResult), cudaMemcpyDeviceToHost));
  check(cudaFree(output));
  check(cudaFree(input));
  std::size_t compared = 0, refined = 0, diagnostic_failures = 0, failures = 0;
  for (std::size_t i = 0; i < count; ++i) {
    const auto& c = primitive_controls[i];
    const auto& r = results[i];
    // Kind 8 is series_sincos, correctly rounded beyond 2^-57 relative of a
    // rounding boundary; kind 9 is precise_sincos's estimate, documented
    // within 1.5 ulp, and within 0.51 ulp for the output taken from cos r:
    // the cosine where b, the quadrant's parity, is 0, else the sine.
    bool ok = c.kind == 0   ? sincos_matches(c, r)
              : c.kind == 7 ? node_matches(c, r)
              : c.kind == 8 ? primitive_equal(r.value, c.expected) && primitive_equal(r.second, c.second)
              : c.kind == 9 ? within_exact_ulps(r.value, c.expected, c.tail, c.b != 0 ? 0.51L : 1.5L) &&
                                  within_exact_ulps(r.second, c.second, c.second_tail, c.b != 0 ? 1.5L : 0.51L)
                            : primitive_equal(r.value, c.expected);
    if (c.diagnostic) {
      if (!ok) {
        ++diagnostic_failures;
        std::printf("DIAGNOSTIC %s observed=%a mathematical=%a native=%a\n",
                    c.name, r.value, c.expected, r.native_value);
      }
      if (!primitive_equal(r.value, r.native_value))
        throw std::runtime_error("original-argument native fallback changed");
      continue;
    }
    ++compared;
    if (c.kind == 2) {
      // Admission depends only on exact reversible normalization of the inputs.
      bool admitted = std::isfinite(c.a) && std::isfinite(c.b) && c.a != 0 && c.b != 0;
      if (admitted) {
        int exponent;
        std::frexp(std::max(std::abs(c.a), std::abs(c.b)), &exponent);
        const double minor = std::min(std::abs(c.a), std::abs(c.b));
        const double scaled = std::scalbn(minor, -exponent);
        admitted = std::isnormal(scaled) && std::scalbn(scaled, exponent) == minor;
      }
      ok = ok && r.refined == admitted;
      if (r.refined) {
        ++refined;
        // Sterbenz subtraction keeps the large-word cancellation exact; the
        // oracle's second word leaves <2^-104 rad enclosure uncertainty.
        ok = ok && bounded_pair(r.angle, c.second, c.tail, 0x1p-66L);
      }
    }
    if (!ok) {
      ++failures;
      std::fprintf(stderr, "primitive %zu %s kind=%u input=%a,%a observed=%a expected=%a refined=%d pair=%a,%a\n",
                   i, c.name, c.kind, c.a, c.b, r.value, c.expected, r.refined, r.angle.hi, r.angle.lo);
    }
  }
  std::printf("PRIMITIVES compared=%zu refined=%zu failures=%zu native-mathematical-diagnostics=%zu total=%zu\n",
              compared, refined, failures, diagnostic_failures, count);
  if (!compared || !refined || failures || (diagnostics && diagnostic_failures))
    throw std::runtime_error("primitive oracle disagreements");
}

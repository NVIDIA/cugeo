// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The exact numeric value tiers (stage_exact_number.cuh, 38 digits, and
// stage_exact_wide.cuh, 154 digits) against PostgreSQL 17, on the host and
// on the GPU: + - * / %, < and =, and float8 over the operand pairs of
// fixtures/exact_wide/exact_wide_pg17.tsv (random pairs of up to 154 digits
// at random display scales, and hand-picked carries and limits; regenerate
// with fixtures/exact_wide/generate.py).

#include "stage_plan/stage_exact_wide.cuh"

#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace exact = cugeo::geometry::cudf::detail::stage::exact;

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool ok, std::string const& what) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    if (g_failures < 40) std::fprintf(stderr, "FAIL %s\n", what.c_str());
  }
}

constexpr int kOps = 5;  // + - * / %
constexpr int kText = 1400;  // a quotient's scale is at most 1000

struct Result final {
  exact::Status status;
  char text[kText];
};

__host__ __device__ exact::Status apply(int op, exact::WideNumber const& a,
                                        exact::WideNumber const& b, exact::WideNumber& out) {
  switch (op) {
    case 0: return exact::add(a, b, false, out);
    case 1: return exact::add(a, b, true, out);
    case 2: return exact::multiply(a, b, out);
    case 3: return exact::divide(a, b, out);
    default: return exact::modulo(a, b, out);
  }
}

__host__ __device__ exact::Status apply(int op, exact::Number const& a, exact::Number const& b,
                                        exact::Number& out) {
  switch (op) {
    case 0: return exact::add(a, b, false, out);
    case 1: return exact::add(a, b, true, out);
    case 2: return exact::multiply(a, b, out);
    case 3: return exact::divide(a, b, out);
    default: return exact::modulo(a, b, out);
  }
}

template <typename Value>
__host__ __device__ void evaluate(Value const& a, Value const& b, int op, Result& out) {
  Value value{};
  out.status = apply(op, a, b, value);
  out.text[0] = '\0';
  if (out.status != exact::Status::kOk) return;
  auto const size = exact::text_size(value);
  if (size >= kText) {
    out.status = exact::Status::kMalformed;
    return;
  }
  exact::write_text(value, out.text);
  out.text[size] = '\0';
}

struct Operands final {
  exact::WideNumber a, b;
  int order;     // compare(a, b)
  bool convert;  // to_double(a) converted on the device
  double value;
};

__global__ void device_cases(Operands const* cases, int count, Result* results, int* orders,
                             bool* converted, double* values) {
  auto const i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= count) return;
  for (int op = 0; op < kOps; ++op) evaluate(cases[i].a, cases[i].b, op, results[i * kOps + op]);
  orders[i] = exact::compare(cases[i].a, cases[i].b);
  converted[i] = exact::to_double(cases[i].a, values[i]);
}

std::vector<std::string> split(std::string const& line) {
  std::vector<std::string> fields;
  std::size_t start = 0;
  while (true) {
    auto const tab = line.find('\t', start);
    fields.push_back(line.substr(start, tab - start));
    if (tab == std::string::npos) break;
    start = tab + 1;
  }
  return fields;
}

// Coefficient digits of PostgreSQL text (sign, point and leading zeros
// dropped).
int coefficient_digits(std::string const& text) {
  std::string digits;
  for (auto c : text) {
    if (c >= '0' && c <= '9') digits.push_back(c);
  }
  auto const first = digits.find_first_not_of('0');
  return first == std::string::npos ? 1 : static_cast<int>(digits.size() - first);
}

// The expected outcome of an op: PostgreSQL's text, its error, or kOverflow
// past `capacity` digits.
void expect(std::string const& name, std::string const& want, int capacity, Result const& got) {
  if (want.rfind("ERROR: division by zero", 0) == 0) {
    check(got.status == exact::Status::kDivisionByZero, name + " division by zero");
  } else if (coefficient_digits(want) > capacity) {
    check(got.status == exact::Status::kOverflow, name + " overflow past capacity: " + want);
  } else {
    check(got.status == exact::Status::kOk && want == got.text,
          name + " want " + want + " got " + got.text);
  }
}

bool fits_narrow(std::string const& text) { return coefficient_digits(text) <= exact::kMaxDigits; }

// A value's full order key: the two leading columns and the tail bytes
// (stage_numeric_keys.hpp).
struct FullKey final {
  exact::Key key;
  std::string tail;
};

FullKey full_key(exact::WideNumber const& value) {
  char digits[exact::kWideDigits + 1];
  int length = 0, start = 0, end = 0;
  auto const key = exact::key(value, digits, length, start, end);
  std::string tail(static_cast<std::size_t>(exact::tail_size(value, start, end)), '\0');
  exact::write_tail(value, digits, start, end, tail.data());
  return {key, tail};
}

// The keys' order as a lexicographic (INT32, DECIMAL128, bytes) sort sees it.
int key_order(FullKey const& x, FullKey const& y) {
  if (x.key.high != y.key.high) return x.key.high < y.key.high ? -1 : 1;
  if (x.key.low != y.key.low) return x.key.low < y.key.low ? -1 : 1;
  auto const order = x.tail.compare(y.tail);
  return order < 0 ? -1 : (order > 0 ? 1 : 0);
}

int sign_of(int value) { return value < 0 ? -1 : (value > 0 ? 1 : 0); }

// Knuth division against its definition: n = q * d + r with r < d, over
// operands built from 32-bit digits that steer qhat's corrections (top
// digits 0x7fffffff / 0x80000000 / 0xffffffff, zero runs, one-digit
// divisors).
void division_property(int rounds) {
  std::uint64_t state = 0x9e3779b97f4a7c15ull;
  auto next = [&state] {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
  };
  auto digit = [&next]() -> std::uint64_t {
    static constexpr std::uint64_t kPicks[] = {0, 1, 0x7fffffffull, 0x80000000ull, 0xffffffffull,
                                               0xfffffffeull};
    auto const pick = next() % 9;
    return pick < 6 ? kPicks[pick] : (next() & 0xffffffffull);
  };
  auto limbs_of = [&](auto& out, int digits32) {
    out = {};
    for (int i = 0; i < digits32; ++i) {
      out.w[i / 2] |= digit() << (32 * (i % 2));
    }
  };
  for (int round = 0; round < rounds; ++round) {
    exact::Limbs<16> n{};
    exact::Limbs<8> d{};
    limbs_of(n, 1 + static_cast<int>(next() % 32));
    limbs_of(d, 1 + static_cast<int>(next() % 16));
    if (exact::limbs::zero(d)) continue;
    exact::Limbs<16> q{};
    exact::Limbs<8> r{};
    exact::limbs::divide(n, d, q, r);
    exact::Limbs<24> product{}, wide_q{}, wide_d{}, wide_r{}, wide_n{};
    exact::limbs::resize(q, wide_q);
    exact::limbs::resize(d, wide_d);
    exact::limbs::resize(r, wide_r);
    exact::limbs::resize(n, wide_n);
    auto const exact_product = exact::limbs::multiply(wide_q, wide_d, product);
    auto const exact_sum = exact::limbs::add(product, wide_r);
    check(exact_product && exact_sum && exact::limbs::compare(product, wide_n) == 0 &&
              exact::limbs::compare(r, d) < 0,
          "Knuth division round " + std::to_string(round));
  }
}

}

int main(int argc, char** argv) {
  std::string const path = argc > 1 ? argv[1] : CUGEO_GEOMETRY_CUDF_EXACT_WIDE_FIXTURE;
  std::ifstream in(path);
  if (!in) {
    std::fprintf(stderr, "cannot read %s\n", path.c_str());
    return 2;
  }
  std::vector<std::vector<std::string>> rows;
  std::vector<Operands> cases;
  for (std::string line; std::getline(in, line);) {
    if (line.empty() || line[0] == '#') continue;
    auto fields = split(line);
    if (fields.size() != 10) {
      std::fprintf(stderr, "bad fixture line\n");
      return 2;
    }
    Operands operands{};
    auto const& a = fields[0];
    auto const& b = fields[1];
    if (exact::parse(a.data(), a.data() + a.size(), operands.a) != exact::Status::kOk ||
        exact::parse(b.data(), b.data() + b.size(), operands.b) != exact::Status::kOk) {
      std::fprintf(stderr, "fixture operand beyond the wide tier\n");
      return 2;
    }
    cases.push_back(operands);
    rows.push_back(std::move(fields));
  }
  auto const count = static_cast<int>(cases.size());

  // Host: the 38-digit tier reads exactly the text whose coefficient fits
  // it, and refuses the rest (never a wrapped coefficient).
  auto narrow_parse = [](std::string const& text) {
    auto const digits = coefficient_digits(text);
    exact::Number narrow{};
    exact::WideNumber wide{};
    auto const status = exact::parse(text.data(), text.data() + text.size(), narrow);
    if (digits > exact::kMaxDigits) {
      check(status == exact::Status::kOverflow, "narrow parse overflow: " + text);
    } else {
      check(status == exact::Status::kOk &&
                exact::parse(text.data(), text.data() + text.size(), wide) ==
                    exact::Status::kOk &&
                exact::compare(exact::widen(narrow), wide) == 0 &&
                exact::widen(narrow).scale == wide.scale,
            "narrow parse: " + text);
    }
  };
  for (std::string const text :
       {"340282366920938463463374607431768211456", "400000000000000000280000000000000000049",
        "-340282366920938463463374607431768211457", "99999999999999999999999999999999999999.9",
        "34028236692093846346337460743176821145.6", "99999999999999999999999999999999999999",
        "0.99999999999999999999999999999999999999", "0000000000000000000000000000000000000001"}) {
    narrow_parse(text);
  }
  for (auto const& row : rows) {
    narrow_parse(row[0]);
    narrow_parse(row[1]);
  }

  // Host: both tiers.
  for (int i = 0; i < count; ++i) {
    auto const& row = rows[static_cast<std::size_t>(i)];
    auto const& c = cases[static_cast<std::size_t>(i)];
    exact::Number a{}, b{};
    auto const narrow = fits_narrow(row[0]) && fits_narrow(row[1]) &&
                        exact::parse(row[0].data(), row[0].data() + row[0].size(), a) ==
                            exact::Status::kOk &&
                        exact::parse(row[1].data(), row[1].data() + row[1].size(), b) ==
                            exact::Status::kOk;
    for (int op = 0; op < kOps; ++op) {
      auto const name = "case " + std::to_string(i) + " op " + std::to_string(op);
      Result wide{};
      evaluate(c.a, c.b, op, wide);
      expect("host wide " + name, row[static_cast<std::size_t>(2 + op)], exact::kWideDigits,
             wide);
      if (narrow) {
        Result result{};
        evaluate(a, b, op, result);
        expect("host narrow " + name, row[static_cast<std::size_t>(2 + op)], exact::kMaxDigits,
               result);
      }
    }
    auto const order = exact::compare(c.a, c.b);
    check((order < 0) == (row[7] == "true"), "host lt case " + std::to_string(i));
    check((order == 0) == (row[8] == "true"), "host eq case " + std::to_string(i));
    if (narrow) check(exact::compare(a, b) == order, "host narrow compare " + std::to_string(i));
    double value = 0.0;
    auto const want = std::strtod(row[9].c_str(), nullptr);
    if (exact::to_double(c.a, value)) {
      check(value == want, "host float8 case " + std::to_string(i) + " want " + row[9]);
    } else {
      // Left to the host fallback (strtod of the text, correctly rounded).
      check(std::strtod(row[0].c_str(), nullptr) == want, "strtod case " + std::to_string(i));
    }
    if (narrow && exact::to_double(a, value)) {
      check(value == want, "host narrow float8 case " + std::to_string(i));
    }
  }

  division_property(200000);

  // Order keys: their lexicographic order is the value order, whatever the
  // tier, sign or scale; a value that fits 38 digits has the 38-digit
  // tier's key and an empty tail ("~" when negative).
  std::vector<exact::WideNumber> all;
  for (auto const& c : cases) {
    all.push_back(c.a);
    all.push_back(c.b);
  }
  for (std::size_t i = 0; i < all.size(); ++i) {
    auto const x = full_key(all[i]);
    for (auto const j : {i + 1, i + 2, i + 7, all.size() - 1 - i}) {
      if (j >= all.size()) continue;
      auto const y = full_key(all[j]);
      check(key_order(x, y) == sign_of(exact::compare(all[i], all[j])),
            "key order " + std::to_string(i) + " " + std::to_string(j));
    }
    char digits[exact::kWideDigits + 1];
    auto const length = exact::decimal_digits(all[i].magnitude, digits);
    exact::u128 magnitude = 0;
    if (length <= exact::kMaxDigits && exact::limbs::narrow(all[i].magnitude, magnitude)) {
      auto const narrow = exact::key(exact::make(magnitude, all[i].scale, all[i].negative));
      check(narrow.high == x.key.high && narrow.low == x.key.low &&
                x.tail == (all[i].negative ? "~" : ""),
            "narrow key " + std::to_string(i));
    }
  }

  // Device: the wide tier.
  Operands* d_cases = nullptr;
  Result* d_results = nullptr;
  int* d_orders = nullptr;
  bool* d_converted = nullptr;
  double* d_values = nullptr;
  auto ok = [](cudaError_t e) {
    if (e != cudaSuccess) {
      std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e));
      std::exit(1);
    }
  };
  ok(cudaMalloc(&d_cases, sizeof(Operands) * cases.size()));
  ok(cudaMalloc(&d_results, sizeof(Result) * cases.size() * kOps));
  ok(cudaMalloc(&d_orders, sizeof(int) * cases.size()));
  ok(cudaMalloc(&d_converted, sizeof(bool) * cases.size()));
  ok(cudaMalloc(&d_values, sizeof(double) * cases.size()));
  ok(cudaMemcpy(d_cases, cases.data(), sizeof(Operands) * cases.size(), cudaMemcpyHostToDevice));
  device_cases<<<(count + 63) / 64, 64>>>(d_cases, count, d_results, d_orders, d_converted,
                                          d_values);
  ok(cudaGetLastError());
  ok(cudaDeviceSynchronize());
  std::vector<Result> results(cases.size() * kOps);
  std::vector<int> orders(cases.size());
  std::vector<char> converted(cases.size());
  std::vector<double> values(cases.size());
  ok(cudaMemcpy(results.data(), d_results, sizeof(Result) * results.size(),
                cudaMemcpyDeviceToHost));
  ok(cudaMemcpy(orders.data(), d_orders, sizeof(int) * orders.size(), cudaMemcpyDeviceToHost));
  ok(cudaMemcpy(converted.data(), d_converted, sizeof(bool) * converted.size(),
                cudaMemcpyDeviceToHost));
  ok(cudaMemcpy(values.data(), d_values, sizeof(double) * values.size(), cudaMemcpyDeviceToHost));
  for (int i = 0; i < count; ++i) {
    auto const& row = rows[static_cast<std::size_t>(i)];
    for (int op = 0; op < kOps; ++op) {
      expect("device wide case " + std::to_string(i) + " op " + std::to_string(op),
             row[static_cast<std::size_t>(2 + op)], exact::kWideDigits,
             results[static_cast<std::size_t>(i * kOps + op)]);
    }
    check((orders[static_cast<std::size_t>(i)] < 0) == (row[7] == "true"),
          "device lt case " + std::to_string(i));
    check((orders[static_cast<std::size_t>(i)] == 0) == (row[8] == "true"),
          "device eq case " + std::to_string(i));
    if (converted[static_cast<std::size_t>(i)] != 0) {
      check(values[static_cast<std::size_t>(i)] == std::strtod(row[9].c_str(), nullptr),
            "device float8 case " + std::to_string(i));
    }
  }
  cudaFree(d_cases);
  cudaFree(d_results);
  cudaFree(d_orders);
  cudaFree(d_converted);
  cudaFree(d_values);
  if (g_failures != 0) {
    std::fprintf(stderr, "%d of %d checks failed\n", g_failures, g_checks);
    return 1;
  }
  std::printf("exact wide numbers vs PostgreSQL 17 (%d cases): %d checks PASS\n", count,
              g_checks);
  return 0;
}

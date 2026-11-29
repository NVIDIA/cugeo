// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#include "stage_plan/stage_arithmetic.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "postgres_float8_accum.cuh"
#include "stage_plan/float64_total_order.cuh"

#include <cudf/utilities/bit.hpp>

#include <cuda_runtime_api.h>

#include <cstdint>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

constexpr int kThreads = static_cast<int>(kFloat8BlockThreads);

enum : std::uint32_t { kOverflow = 0, kUnderflow = 1, kZeroDivide = 2 };

// The smallest rank * 4 + kind wins: its complement is the largest. In
// row-error mode the row is marked instead.
__device__ void report(Float8Program const& program, ::cudf::size_type row, std::uint32_t rank,
                       std::uint32_t kind) {
  if (program.row_errors != nullptr) {
    program.row_errors[row] = 1;
    return;
  }
  atomicMax(&program.status->error_inverse, ~(rank * 4u + kind));
}

struct Tables final {
  Float8Instruction const* code;
  Float8Input const* inputs;
  Float8Constant const* constants;
};

__device__ bool truth(double value, bool valid) { return valid && value != 0.0; }

__device__ int compare(double a, double b) {
  auto const left = float64_order_key(a);
  auto const right = float64_order_key(b);
  return left < right ? -1 : (left > right ? 1 : 0);
}

// A thread's stack in local memory.
template <std::uint32_t Capacity>
struct LocalStack final {
  double values[Capacity];
  bool valids[Capacity];
  __device__ double& value(std::uint32_t i) { return values[i]; }
  __device__ bool& valid(std::uint32_t i) { return valids[i]; }
};

// A thread's stack in the program's spill buffer; entry-major, so a warp's
// accesses to one entry are coalesced.
struct SpilledStack final {
  double* values;
  bool* valids;
  std::uint32_t stride;
  __device__ double& value(std::uint32_t i) {
    return values[static_cast<std::size_t>(i) * stride];
  }
  __device__ bool& valid(std::uint32_t i) { return valids[static_cast<std::size_t>(i) * stride]; }
};

template <typename Stack>
__device__ void interpret(Float8Program const& program, Tables const& tables,
                          ::cudf::size_type row, Stack& stack, double& result,
                          bool& result_valid) {
  std::uint32_t top = 0;  // entries on the stack
  std::uint32_t pc = 0;
  while (pc < program.code_size) {
    auto const instruction = tables.code[pc++];
    switch (instruction.code) {
      case Float8Code::kInput: {
        auto const& input = tables.inputs[instruction.arg];
        auto const at = input.scalar ? 0 : row;
        bool present = input.scalar ? *input.scalar_valid
                                    : (input.mask == nullptr ||
                                       ::cudf::bit_is_set(input.mask, input.offset + row));
        double x = 0.0;
        if (present) {
          x = input.boolean ? (static_cast<bool const*>(input.values)[at] ? 1.0 : 0.0)
                            : static_cast<double const*>(input.values)[at];
        }
        stack.value(top) = x;
        stack.valid(top) = present;
        ++top;
        break;
      }
      case Float8Code::kConstant: {
        auto const& constant = tables.constants[instruction.arg];
        stack.value(top) = constant.value;
        stack.valid(top) = constant.valid;
        ++top;
        break;
      }
      case Float8Code::kPick:
        stack.value(top) = stack.value(top - 1 - instruction.arg);
        stack.valid(top) = stack.valid(top - 1 - instruction.arg);
        ++top;
        break;
      case Float8Code::kNip:
        stack.value(top - 2) = stack.value(top - 1);
        stack.valid(top - 2) = stack.valid(top - 1);
        --top;
        break;
      case Float8Code::kNot:
        stack.value(top - 1) = stack.value(top - 1) != 0.0 ? 0.0 : 1.0;
        break;
      case Float8Code::kFloor:
        // dfloor: floor(3) of the value; never raises.
        stack.value(top - 1) = floor(stack.value(top - 1));
        break;
      case Float8Code::kIsNull:
        stack.value(top - 1) = stack.valid(top - 1) ? 0.0 : 1.0;
        stack.valid(top - 1) = true;
        break;
      case Float8Code::kJumpUnlessTrue:
        --top;
        if (!truth(stack.value(top), stack.valid(top))) pc = instruction.arg;
        break;
      case Float8Code::kJump:
        pc = instruction.arg;
        break;
      case Float8Code::kJumpIfFalse:
        if (stack.valid(top - 1) && stack.value(top - 1) == 0.0) pc = instruction.arg;
        break;
      case Float8Code::kJumpIfTrue:
        if (stack.valid(top - 1) && stack.value(top - 1) != 0.0) pc = instruction.arg;
        break;
      case Float8Code::kRequireValid:
        if (!stack.valid(top - 1) &&
            (program.row_errors == nullptr || program.row_errors[row] == 0)) {
          atomicOr(&program.status->internal, 1u);
        }
        break;
      default: {
        // Binary nodes: pop b, a; push the result.
        --top;
        auto const a = stack.value(top - 1);
        auto const b = stack.value(top);
        auto const a_valid = stack.valid(top - 1);
        auto const b_valid = stack.valid(top);
        auto present = a_valid && b_valid;
        double out = 0.0;
        switch (instruction.code) {
          // PostgreSQL float.c: float8pl / float8mi / float8mul / float8div raise 22003
          // through float_overflow_error / float_underflow_error under
          // exactly these tests; NULL operands are never evaluated (strict).
          case Float8Code::kAdd:
          case Float8Code::kSubtract:
            out = instruction.code == Float8Code::kAdd ? float8_add(a, b) : float8_sub(a, b);
            if (present && isinf(out) && !isinf(a) && !isinf(b)) {
              report(program, row, instruction.arg, kOverflow);
            }
            break;
          case Float8Code::kMultiply:
            out = float8_mul(a, b);
            if (present && isinf(out) && !isinf(a) && !isinf(b)) {
              report(program, row, instruction.arg, kOverflow);
            }
            if (present && out == 0.0 && a != 0.0 && b != 0.0) {
              report(program, row, instruction.arg, kUnderflow);
            }
            break;
          case Float8Code::kCheckedDivide:
            // float8div: a zero divisor raises unless the dividend is NaN.
            if (present && b == 0.0 && !isnan(a)) {
              report(program, row, instruction.arg, kZeroDivide);
              break;
            }
            [[fallthrough]];
          case Float8Code::kDivide:
            out = float8_div(a, b);
            if (present && isinf(out) && !isinf(a)) {
              report(program, row, instruction.arg, kOverflow);
            }
            if (present && out == 0.0 && a != 0.0 && !isinf(b)) {
              report(program, row, instruction.arg, kUnderflow);
            }
            break;
          case Float8Code::kNullIf:
            // float8eq: NaN equals NaN, -0 equals +0. A NULL second operand
            // never equals, so the first is returned.
            out = a;
            present = a_valid && !(b_valid && compare(a, b) == 0);
            break;
          case Float8Code::kEqual:
            out = compare(a, b) == 0 ? 1.0 : 0.0;
            break;
          case Float8Code::kLess:
            out = compare(a, b) < 0 ? 1.0 : 0.0;
            break;
          case Float8Code::kLessEqual:
            out = compare(a, b) <= 0 ? 1.0 : 0.0;
            break;
          case Float8Code::kGreatest:
          case Float8Code::kLeast: {
            // ExecEvalMinMax: a NULL operand is skipped, and only a strictly
            // greater (lesser) later operand replaces the earlier, so the
            // earliest of equal operands keeps its own bits (-0 beside +0).
            auto const order = compare(b, a);
            auto const later =
                !a_valid ||
                (b_valid && (instruction.code == Float8Code::kGreatest ? order > 0 : order < 0));
            out = later ? b : a;
            present = later ? b_valid : a_valid;
            break;
          }
          case Float8Code::kAnd:
            // FALSE dominates NULL.
            if ((a_valid && a == 0.0) || (b_valid && b == 0.0)) {
              out = 0.0;
              present = true;
            } else {
              out = 1.0;
            }
            break;
          case Float8Code::kOr:
            // TRUE dominates NULL.
            if ((a_valid && a != 0.0) || (b_valid && b != 0.0)) {
              out = 1.0;
              present = true;
            } else {
              out = 0.0;
            }
            break;
          default:
            break;
        }
        stack.value(top - 1) = present ? out : 0.0;
        stack.valid(top - 1) = present;
        break;
      }
    }
  }
  result = stack.value(0);
  result_valid = stack.valid(0);
}

// Evaluates row `index` (if below program.rows) and publishes its warp's
// mask word. The rows of a warp are one aligned mask word, so every lane must
// call this for the same warp-aligned base (callers' loop bounds are
// warp-uniform).
template <typename Stack>
__device__ void run_row(Float8Program const& program, Tables const& tables, std::int64_t index,
                        Stack& stack) {
  auto const active = index < program.rows;
  auto const row = static_cast<::cudf::size_type>(index);
  double result = 0.0;
  bool present = false;
  if (active) {
    interpret(program, tables, row, stack, result, present);
    if (program.boolean) {
      static_cast<bool*>(program.out)[row] = present && result != 0.0;
    } else {
      static_cast<double*>(program.out)[row] = present ? result : 0.0;
    }
  }
  auto const valid_bits = __ballot_sync(0xffffffffu, active && present);
  auto const active_bits = __ballot_sync(0xffffffffu, active);
  if ((threadIdx.x % 32) == 0 && active) {
    program.mask[row / 32] = valid_bits;
    auto const nulls = __popc(active_bits & ~valid_bits);
    if (nulls != 0) atomicAdd(&program.status->nulls, static_cast<unsigned long long>(nulls));
  }
}

// The program is a __grid_constant__ parameter: its inline tables are read
// in place from the constant bank, the same instruction by every thread.
__device__ Tables tables_of(Float8Program const& program) {
  return program.code != nullptr
             ? Tables{program.code, program.inputs, program.constants}
             : Tables{program.inline_code, program.inline_inputs, program.inline_constants};
}

// One row per thread, the stack in local memory.
template <std::uint32_t Capacity>
__global__ void __launch_bounds__(kThreads)
    run_program(__grid_constant__ Float8Program const program) {
  LocalStack<Capacity> stack;
  run_row(program, tables_of(program), static_cast<std::int64_t>(blockIdx.x) * kThreads + threadIdx.x,
          stack);
}

// The grid strides over the rows, each thread's stack in the spill buffer.
__global__ void __launch_bounds__(kThreads)
    run_spilled_program(__grid_constant__ Float8Program const program) {
  auto const thread = blockIdx.x * kThreads + threadIdx.x;
  SpilledStack stack{program.spill_values + thread, program.spill_valid + thread,
                     program.spill_threads};
  auto const tables = tables_of(program);
  for (std::int64_t base = 0; base < program.rows; base += program.spill_threads) {
    run_row(program, tables, base + thread, stack);
  }
}

}

void launch_float8_program(Float8Program const& program, ::cuda::stream_ref stream) {
  if (program.rows == 0) return;
  auto const blocks = static_cast<unsigned>((static_cast<std::int64_t>(program.rows) + kThreads - 1) /
                                            kThreads);
  if (program.spill_threads != 0) {
    run_spilled_program<<<program.spill_threads / kThreads, kThreads, 0, stream.get()>>>(program);
  } else if (program.depth <= 8) {
    run_program<8><<<blocks, kThreads, 0, stream.get()>>>(program);
  } else {
    static_assert(kFloat8LocalDepth == 32);
    run_program<kFloat8LocalDepth><<<blocks, kThreads, 0, stream.get()>>>(program);
  }
  require_cuda(cudaGetLastError(), "Float64 expression program launch");
}

}

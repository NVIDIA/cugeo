// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Unselected CASE arms and operands skipped by AND/OR must not raise row errors.

#include "stage_plan/stage_plan.hpp"
#include "stage_plan/stage_qual_order.hpp"
#include "stage_plan/stage_values.hpp"

#include <cudf/types.hpp>
#include <cuda/stream_ref>

#include <cstddef>
#include <cstdint>
#include <span>

namespace cugeo::geometry::cudf::detail::stage {

// Whether `expression` is evaluated as the root of a program: a call of the
// program vocabulary whose subtree does Float64 work (arithmetic or a Float64
// comparison), over a relation whose fields that carry rejected rows or hold
// GeometryCollection rows the guarded nodes read (stage_guarded_eval.hpp).
[[nodiscard]] bool float8_program_root(StagePlan const& plan, std::size_t expression,
                                       FieldFacts facts);

// Whether `expression` is a call of the program vocabulary: one a program
// evaluates itself when it is not guarded (arithmetic, NULLIF, CASE, AND / OR
// / NOT, and comparisons and IS NULL over Float64 or Boolean operands). A
// program skips such a node on the rows an enclosing AND / OR or CASE of the
// same program decides, so its own errors need no row selection there.
[[nodiscard]] bool float8_program_vocabulary(StagePlan const& plan, std::size_t expression);

// Evaluates a program root (float8_program_root) over `relation`.
[[nodiscard]] Column evaluate_float8_program(Env& env, std::size_t expression,
                                             Frame const& relation);

// --- device program (shared with stage_arithmetic.cu) ---------------------

enum class Float8Code : std::uint8_t {
  kInput,           // push inputs[arg] at the row
  kConstant,        // push constants[arg]
  kAdd,             // pop b, a; push a + b; arg = error rank
  kSubtract,        // pop b, a; push a - b; arg = error rank
  kMultiply,        // pop b, a; push a * b; arg = error rank
  kDivide,          // pop b, a; push a / b; arg = error rank
  kNullIf,          // pop b, a; push NULLIF(a, b)
  kEqual,           // pop b, a; push a = b (total order)
  kLess,            // pop b, a; push a < b
  kLessEqual,       // pop b, a; push a <= b
  kAnd,             // pop b, a; push a AND b (three-valued)
  kOr,              // pop b, a; push a OR b
  kNot,             // pop a; push NOT a
  kIsNull,          // pop a; push a IS NULL
  kPick,            // push a copy of the entry `arg` below the top
  kNip,             // drop the entry below the top
  kJumpUnlessTrue,  // pop c; continue at `arg` unless c IS TRUE
  kJump,            // continue at `arg`
  kJumpIfFalse,     // peek c; continue at `arg` if c IS FALSE (keeping it)
  kJumpIfTrue,      // peek c; continue at `arg` if c IS TRUE (keeping it)
  kRequireValid,    // a CASE proved non-NULL: a NULL top is an internal failure
  kCheckedDivide,   // pop b, a; push a / b, raising division by zero; arg = error rank
  kFloor,           // pop a; push floor(a)
  kGreatest,        // pop b, a; push GREATEST(a, b): b where a IS NULL or b > a, else a
  kLeast,           // pop b, a; push LEAST(a, b): b where a IS NULL or b < a, else a
};

struct Float8Instruction final {
  Float8Code code;
  std::uint32_t arg;
};

// One program input: a column (`values` at `offset`, `mask` may be null) or
// a device scalar (`values` and `scalar_valid` point at its storage).
struct Float8Input final {
  void const* values;
  ::cudf::bitmask_type const* mask;
  bool const* scalar_valid;
  ::cudf::size_type offset;
  bool boolean;  // BOOL8 storage (else FLOAT64)
  bool scalar;
};

struct Float8Constant final {
  double value;  // a Boolean is 0.0 / 1.0
  bool valid;
};

// What the kernel reports, read back once per program; zero-initialized.
// `error_inverse` is the bitwise NOT of the smallest rank * 4 + kind (0
// overflow, 1 underflow, 2 division by zero) any row raised, or 0 if none.
struct Float8Status final {
  std::uint32_t error_inverse;
  std::uint32_t internal;
  unsigned long long nulls;
};

// Tables up to these sizes travel inline in the kernel parameter (no
// upload); larger ones are uploaded and referenced by pointer.
inline constexpr std::uint32_t kFloat8InlineCode = 256;
inline constexpr std::uint32_t kFloat8InlineConstants = 64;
inline constexpr std::uint32_t kFloat8InlineInputs = 32;

struct Float8Program final {
  // The three tables uploaded, or all null when the inline tables hold them.
  Float8Instruction const* code;
  Float8Input const* inputs;
  Float8Constant const* constants;
  std::uint32_t code_size;
  std::uint32_t depth;  // the deepest stack the code reaches
  ::cudf::size_type rows;
  bool boolean;  // BOOL8 output (else FLOAT64)
  void* out;
  ::cudf::bitmask_type* mask;
  Float8Status* status;
  // Row-error mode (Env::row_errors): a raising row sets its byte here
  // instead of reporting in `status`. Null otherwise.
  std::uint8_t* row_errors;
  // A program deeper than kFloat8LocalDepth keeps its stack in device
  // memory: `spill_threads` threads (a multiple of the block size) stride
  // over the rows, thread t's entry i at spill_values[i * spill_threads + t].
  // Zero (and null pointers) for a program whose stack fits in registers
  // and local memory.
  double* spill_values;
  bool* spill_valid;
  std::uint32_t spill_threads;
  Float8Instruction inline_code[kFloat8InlineCode];
  Float8Constant inline_constants[kFloat8InlineConstants];
  Float8Input inline_inputs[kFloat8InlineInputs];
};

// The deepest stack a program keeps per thread (in local memory); deeper
// programs spill their stack to a device buffer (Float8Program::spill_*).
inline constexpr std::uint32_t kFloat8LocalDepth = 32;

// Threads per block of the program kernels.
inline constexpr std::uint32_t kFloat8BlockThreads = 256;

// Runs `program` over its rows on `stream` (stage_arithmetic.cu).
void launch_float8_program(Float8Program const& program, ::cuda::stream_ref stream);

}

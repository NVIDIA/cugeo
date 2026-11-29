// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Host half of the Float64 expression programs (stage_arithmetic.hpp).

#include "stage_plan/stage_arithmetic.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "stage_plan/stage_guarded_eval.hpp"
#include "stage_plan/stage_row_errors.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <rmm/device_buffer.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <bit>
#include <cstring>
#include <map>
#include <memory>
#include <new>
#include <span>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

bool float8_or_boolean(ValueType const& type) noexcept {
  return type.logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 || type.logical == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN;
}

bool arithmetic(Expr const& expression) noexcept {
  auto const call = expression.call;
  if (call == Call::kMultiply) return expression.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64;
  switch (call) {
    case Call::kAdd:
    case Call::kSubtract:
    case Call::kDivide:
    case Call::kCheckedDivide:
    case Call::kFloor:
    case Call::kNullIf:
    case Call::kCaseWhen:
      return true;
    default:
      return false;
  }
}

bool min_max(Call call) noexcept { return call == Call::kGreatest || call == Call::kLeast; }

bool comparison(Call call) noexcept {
  return call == Call::kEqual || call == Call::kNotDistinct || call == Call::kLessThan ||
         call == Call::kLessEqual || call == Call::kInList;
}

// A call the program evaluates itself (others are leaves): a node of the
// program vocabulary that is not guarded (stage_guarded_eval.hpp: one whose
// lazy operand holds a raising call is evaluated by its own row selection).
bool in_program(StagePlan const& plan, std::size_t index, FieldFacts facts) {
  return float8_program_vocabulary(plan, index) && !guarded(plan, index, facts);
}

}

// Every consumer of a Float64 or Boolean value that can sit between an
// arithmetic node and a CASE arm is here, so a leaf never holds arithmetic
// (checked in compile()) unless it is guarded.
bool float8_program_vocabulary(StagePlan const& plan, std::size_t index) {
  auto const& expression = plan.expressions()[index];
  if (expression.kind != ExprKind::kCall) return false;
  if (arithmetic(expression)) return true;
  auto const operand = [&]() -> ValueType const& {
    return plan.expressions()[plan.call_arguments(expression)[0]].type;
  };
  switch (expression.call) {
    case Call::kAnd:
    case Call::kOr:
    case Call::kNot:
      return true;
    case Call::kEqual:
    case Call::kNotDistinct:
    case Call::kLessThan:
    case Call::kLessEqual:
    case Call::kInList:
    case Call::kIsNull:
      return float8_or_boolean(operand());
    case Call::kToFloat64:
      return operand().logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64;
    case Call::kGreatest:
    case Call::kLeast:
      return expression.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64;
    default:
      return false;
  }
}

namespace {

bool float8_work(StagePlan const& plan, std::size_t index, FieldFacts facts) {
  auto const& expression = plan.expressions()[index];
  if (!in_program(plan, index, facts)) return false;
  auto const arguments = plan.call_arguments(expression);
  if (arithmetic(expression) || min_max(expression.call)) return true;
  if (comparison(expression.call) &&
      plan.expressions()[arguments[0]].type.logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64) {
    return true;
  }
  return std::any_of(arguments.begin(), arguments.end(),
                     [&](std::size_t argument) { return float8_work(plan, argument, facts); });
}

bool holds_arithmetic(StagePlan const& plan, std::size_t index, FieldFacts facts) {
  auto const& expression = plan.expressions()[index];
  // Geometry, exact values and guarded nodes evaluate scalar operands as separate roots.
  if (!float8_or_boolean(expression.type) || expression.kind != ExprKind::kCall ||
      guarded(plan, index, facts)) return false;
  if (arithmetic(expression)) return true;
  auto const arguments = plan.call_arguments(expression);
  return std::any_of(arguments.begin(), arguments.end(),
                     [&](std::size_t argument) {
                       return holds_arithmetic(plan, argument, facts);
                     });
}

class Compiler final {
 public:
  Compiler(Env& env, Frame const& relation)
      : env_(env), relation_(relation), facts_(field_facts(env, relation)) {}

  void compile(std::size_t index) {
    auto const& expression = env_.plan.expressions()[index];
    if (expression.kind == ExprKind::kLiteral && float8_or_boolean(expression.type)) {
      constant(expression);
      return;
    }
    if (!in_program(env_.plan, index, facts_)) {
      leaf(index);
      return;
    }
    auto const arguments = env_.plan.call_arguments(expression);
    switch (expression.call) {
      case Call::kAdd:
        binary(arguments, Float8Code::kAdd, true);
        return;
      case Call::kSubtract:
        binary(arguments, Float8Code::kSubtract, true);
        return;
      case Call::kMultiply:
        binary(arguments, Float8Code::kMultiply, true);
        return;
      case Call::kDivide:
        binary(arguments, Float8Code::kDivide, true);
        return;
      case Call::kCheckedDivide:
        binary(arguments, Float8Code::kCheckedDivide, true);
        return;
      case Call::kFloor:
        compile(arguments[0]);
        emit(Float8Code::kFloor, 0, 0);
        return;
      case Call::kNullIf:
        binary(arguments, Float8Code::kNullIf, false);
        return;
      case Call::kEqual:
        binary(arguments, Float8Code::kEqual, false);
        return;
      case Call::kNotDistinct:
        not_distinct(arguments);
        return;
      case Call::kLessThan:
        binary(arguments, Float8Code::kLess, false);
        return;
      case Call::kLessEqual:
        binary(arguments, Float8Code::kLessEqual, false);
        return;
      case Call::kAnd:
        connective(arguments, Float8Code::kAnd, Float8Code::kJumpIfFalse);
        return;
      case Call::kOr:
        connective(arguments, Float8Code::kOr, Float8Code::kJumpIfTrue);
        return;
      case Call::kNot:
        compile(arguments[0]);
        emit(Float8Code::kNot, 0, 0);
        return;
      case Call::kIsNull:
        compile(arguments[0]);
        emit(Float8Code::kIsNull, 0, 0);
        return;
      case Call::kToFloat64:
        compile(arguments[0]);
        return;
      case Call::kInList:
        in_list(arguments);
        return;
      case Call::kCaseWhen:
        case_when(expression, arguments);
        return;
      case Call::kGreatest:
      case Call::kLeast:
        // A left fold: every operand is evaluated, earlier ones first.
        compile(arguments[0]);
        for (auto const argument : arguments.subspan(1)) {
          compile(argument);
          emit(expression.call == Call::kGreatest ? Float8Code::kGreatest : Float8Code::kLeast,
               0, -1);
        }
        return;
      default:
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Float64 program call");
    }
  }

  // Runs the program over the relation and raises its first error.
  Column run(ValueType const& type) {
    auto const rows = relation_.rows;
    auto const boolean = type.logical == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN;
    auto output = ::cudf::make_fixed_width_column(
        ::cudf::data_type{boolean ? ::cudf::type_id::BOOL8 : ::cudf::type_id::FLOAT64}, rows,
        ::cudf::mask_state::UNALLOCATED, env_.stream, env_.mr);
    if (rows == 0) return owned(std::move(output));
    rmm::device_buffer status_word{sizeof(Float8Status), env_.stream, env_.mr};
    require_cuda(cudaMemsetAsync(status_word.data(), 0, sizeof(Float8Status), env_.stream.get()),
                 "Float64 program status");
    rmm::device_buffer mask{::cudf::bitmask_allocation_size_bytes(rows), env_.stream, env_.mr};
    auto program = std::make_unique<Float8Program>();
    program->code_size = static_cast<std::uint32_t>(code_.size());
    program->depth = static_cast<std::uint32_t>(depth_);
    program->rows = rows;
    program->boolean = boolean;
    program->out = output->mutable_view().head();
    program->mask = static_cast<::cudf::bitmask_type*>(mask.data());
    program->status = static_cast<Float8Status*>(status_word.data());
    program->row_errors = env_.row_errors;
    auto const tables = upload(*program);
    auto const spill = spill_stack(*program);
    launch_float8_program(*program, env_.stream);
    Float8Status status{};
    require_cuda(cudaMemcpyAsync(&status, status_word.data(), sizeof(status),
                                 cudaMemcpyDeviceToHost, env_.stream.get()),
                 "Float64 program status read");
    require_cuda(cudaStreamSynchronize(env_.stream.get()), "Float64 program complete");
    if (status.error_inverse != 0) {
      auto const kind = ~status.error_inverse & 3u;
      if (kind == 2) throw StatusError(CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO, "division by zero");
      throw StatusError(CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE,
                        kind == 0 ? "value out of range: overflow" : "value out of range: underflow");
    }
    // searched_float64_guarded_nonnull: the binder proved the ELSE arm is
    // non-NULL wherever it is selected; a NULL there means that proof broke.
    if (status.internal != 0) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                        "a CASE the planner proved non-NULL produced NULL");
    }
    if (status.nulls != 0) {
      output->set_null_mask(std::move(mask), static_cast<::cudf::size_type>(status.nulls));
    }
    return owned(std::move(output));
  }

 private:
  static Column owned(std::unique_ptr<::cudf::column> column) {
    Column value;
    value.kind = Column::Kind::kValue;
    value.owned = std::shared_ptr<::cudf::column>(column.release());
    value.view = value.owned->view();
    return value;
  }

  // A program deeper than kFloat8LocalDepth gets a device stack for as many
  // threads as the device keeps resident (fewer for few rows), capped so the
  // buffer stays near kSpillBytes. If even that cannot be allocated, the
  // grid halves down to one block, so only real exhaustion fails.
  rmm::device_buffer spill_stack(Float8Program& program) {
    if (depth_ <= kFloat8LocalDepth) return rmm::device_buffer{0, env_.stream, env_.mr};
    constexpr std::size_t kSpillBytes = std::size_t{256} << 20;
    constexpr std::size_t kBlock = kFloat8BlockThreads;
    auto const entry = sizeof(double) + sizeof(bool);
    int device = 0;
    int processors = 0;
    int per_processor = 0;
    require_cuda(cudaGetDevice(&device), "Float64 program device");
    require_cuda(cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device),
                 "Float64 program device");
    require_cuda(cudaDeviceGetAttribute(&per_processor, cudaDevAttrMaxThreadsPerMultiProcessor,
                                        device),
                 "Float64 program device");
    auto const resident = static_cast<std::size_t>(processors) * static_cast<std::size_t>(per_processor);
    auto const needed = (static_cast<std::size_t>(program.rows) + kBlock - 1) / kBlock * kBlock;
    auto const affordable = kSpillBytes / (depth_ * entry) / kBlock * kBlock;
    auto threads = std::max(kBlock, std::min({resident, needed, affordable}));
    for (;;) {
      try {
        rmm::device_buffer buffer{depth_ * threads * entry, env_.stream, env_.mr};
        auto* values = static_cast<double*>(buffer.data());
        program.spill_values = values;
        program.spill_valid = reinterpret_cast<bool*>(values + depth_ * threads);
        program.spill_threads = static_cast<std::uint32_t>(threads);
        return buffer;
      } catch (std::bad_alloc const&) {
        if (threads == kBlock) throw;
        threads = std::max(kBlock, threads / 2 / kBlock * kBlock);
      }
    }
  }

  // Copies the tables into the program's inline arrays, or uploads them when
  // any exceeds its inline capacity (the returned buffer keeps them).
  rmm::device_buffer upload(Float8Program& program) {
    if (code_.size() <= kFloat8InlineCode && constants_.size() <= kFloat8InlineConstants &&
        inputs_.size() <= kFloat8InlineInputs) {
      std::copy(code_.begin(), code_.end(), program.inline_code);
      std::copy(constants_.begin(), constants_.end(), program.inline_constants);
      std::copy(inputs_.begin(), inputs_.end(), program.inline_inputs);
      return rmm::device_buffer{0, env_.stream, env_.mr};
    }
    auto const align = [](std::size_t bytes) { return (bytes + 15) / 16 * 16; };
    auto const constants_at = align(code_.size() * sizeof(Float8Instruction));
    auto const inputs_at = constants_at + align(constants_.size() * sizeof(Float8Constant));
    auto const bytes = inputs_at + inputs_.size() * sizeof(Float8Input);
    std::vector<std::byte> host(bytes);
    std::memcpy(host.data(), code_.data(), code_.size() * sizeof(Float8Instruction));
    std::memcpy(host.data() + constants_at, constants_.data(),
                constants_.size() * sizeof(Float8Constant));
    std::memcpy(host.data() + inputs_at, inputs_.data(), inputs_.size() * sizeof(Float8Input));
    rmm::device_buffer device{bytes, env_.stream, env_.mr};
    require_cuda(cudaMemcpyAsync(device.data(), host.data(), bytes, cudaMemcpyHostToDevice,
                                 env_.stream.get()),
                 "Float64 program upload");
    auto const* base = static_cast<std::byte const*>(device.data());
    program.code = reinterpret_cast<Float8Instruction const*>(base);
    program.constants = reinterpret_cast<Float8Constant const*>(base + constants_at);
    program.inputs = reinterpret_cast<Float8Input const*>(base + inputs_at);
    return device;
  }

  std::uint32_t next_rank() { return rank_++; }

  // `delta`: the stack entries the instruction adds (negative: removes).
  void emit(Float8Code code, std::uint32_t arg, int delta) {
    code_.push_back(Float8Instruction{code, arg});
    stack_ = static_cast<std::size_t>(static_cast<std::ptrdiff_t>(stack_) + delta);
    depth_ = std::max(depth_, stack_);
  }

  // A raising node takes its error rank after its arguments' (post-order).
  void binary(std::span<std::size_t const> arguments, Float8Code code, bool raises) {
    compile(arguments[0]);
    compile(arguments[1]);
    emit(code, raises ? next_rank() : 0, -1);
  }

  // a IS NOT DISTINCT FROM b as (a = b) IS TRUE OR (a IS NULL AND b IS
  // NULL), never NULL: both operands are evaluated once and copied.
  void not_distinct(std::span<std::size_t const> arguments) {
    compile(arguments[0]);
    compile(arguments[1]);                // a b
    emit(Float8Code::kPick, 1, 1);
    emit(Float8Code::kPick, 1, 1);        // a b a b
    emit(Float8Code::kEqual, 0, -1);      // a b eq
    emit(Float8Code::kPick, 0, 1);
    emit(Float8Code::kIsNull, 0, 0);
    emit(Float8Code::kNot, 0, 0);         // a b eq present
    emit(Float8Code::kAnd, 0, -1);        // a b (eq IS TRUE)
    emit(Float8Code::kPick, 2, 1);
    emit(Float8Code::kIsNull, 0, 0);      // a b t (a IS NULL)
    emit(Float8Code::kPick, 2, 1);
    emit(Float8Code::kIsNull, 0, 0);      // a b t an (b IS NULL)
    emit(Float8Code::kAnd, 0, -1);
    emit(Float8Code::kOr, 0, -1);         // a b result
    emit(Float8Code::kNip, 0, -1);
    emit(Float8Code::kNip, 0, -1);        // result
  }

  // a AND b / a OR b, the right operand skipped once the left decides the
  // result (FALSE for AND, TRUE for OR), as PostgreSQL does.
  void connective(std::span<std::size_t const> arguments, Float8Code code, Float8Code skip) {
    compile(arguments[0]);
    auto const to_end = code_.size();
    emit(skip, 0, 0);
    compile(arguments[1]);
    emit(code, 0, -1);
    code_[to_end].arg = static_cast<std::uint32_t>(code_.size());
  }

  // x IN (a, b, ...) = x = a OR x = b OR ... (SQL three-valued); x is
  // evaluated once.
  void in_list(std::span<std::size_t const> arguments) {
    compile(arguments[0]);
    for (std::size_t i = 1; i < arguments.size(); ++i) {
      emit(Float8Code::kPick, i == 1 ? 0 : 1, 1);
      compile(arguments[i]);
      emit(Float8Code::kEqual, 0, -1);
      if (i > 1) emit(Float8Code::kOr, 0, -1);
    }
    emit(Float8Code::kNip, 0, -1);
  }

  // The condition runs wherever the CASE is; each row then runs one arm.
  void case_when(Expr const& expression, std::span<std::size_t const> arguments) {
    compile(arguments[0]);
    auto const to_else = code_.size();
    emit(Float8Code::kJumpUnlessTrue, 0, -1);
    auto const before = stack_;
    compile(arguments[1]);
    auto const to_end = code_.size();
    emit(Float8Code::kJump, 0, 0);
    code_[to_else].arg = static_cast<std::uint32_t>(code_.size());
    stack_ = before;
    compile(arguments[2]);
    code_[to_end].arg = static_cast<std::uint32_t>(code_.size());
    if (!expression.type.nullable) emit(Float8Code::kRequireValid, 0, 0);
  }

  void constant(Expr const& expression) {
    auto const& op = env_.plan.operation(expression.op_index);
    auto const valid = op.value_valid != 0;
    double value = 0.0;
    if (valid) {
      value = expression.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN
                  ? (op.value_bits != 0 ? 1.0 : 0.0)
                  : std::bit_cast<double>(op.value_bits);
    }
    emit(Float8Code::kConstant, static_cast<std::uint32_t>(constants_.size()), 1);
    constants_.push_back(Float8Constant{value, valid});
  }

  // Any other value: evaluated now (eagerly, over every row) and read per
  // row by the program. Each distinct expression is evaluated once.
  void leaf(std::size_t index) {
    auto const known = leaves_.find(index);
    if (known != leaves_.end()) {
      emit(Float8Code::kInput, known->second, 1);
      return;
    }
    auto const& expression = env_.plan.expressions()[index];
    if (!float8_or_boolean(expression.type) ||
        (holds_arithmetic(env_.plan, index, facts_) &&
         !guarded(env_.plan, index, facts_))) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Float64 program leaf");
    }
    auto const value = evaluate(env_, index, relation_);
    auto const boolean = expression.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN;
    auto const storage = boolean ? ::cudf::type_id::BOOL8 : ::cudf::type_id::FLOAT64;
    Float8Input input{};
    input.boolean = boolean;
    switch (value.kind) {
      case Column::Kind::kScalar: {
        if (value.scalar->type().id() != storage) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Float64 program scalar leaf type");
        }
        input.scalar = true;
        input.scalar_valid = value.scalar->validity_data();
        input.values = boolean
                           ? static_cast<void const*>(
                                 static_cast<::cudf::numeric_scalar<bool> const&>(*value.scalar)
                                     .data())
                           : static_cast<void const*>(
                                 static_cast<::cudf::numeric_scalar<double> const&>(*value.scalar)
                                     .data());
        scalars_.push_back(value.scalar);
        break;
      }
      case Column::Kind::kValue: {
        std::shared_ptr<::cudf::column> keep;
        auto const view = as_column(env_, value, relation_.rows, keep);
        if (view.type().id() != storage || view.size() != relation_.rows) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Float64 program leaf column");
        }
        input.offset = view.offset();
        input.mask = view.nullable() ? view.null_mask() : nullptr;
        input.values = boolean ? static_cast<void const*>(view.data<bool>())
                               : static_cast<void const*>(view.data<double>());
        columns_.push_back(keep != nullptr ? keep : value.owned);
        held_.push_back(value);
        break;
      }
      case Column::Kind::kDeferred:
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Float64 program deferred leaf");
      case Column::Kind::kGeometry:
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Float64 program geometry leaf");
    }
    auto const slot = static_cast<std::uint32_t>(inputs_.size());
    inputs_.push_back(input);
    leaves_.emplace(index, slot);
    emit(Float8Code::kInput, slot, 1);
  }

  Env& env_;
  Frame const& relation_;
  FieldFacts facts_;
  std::vector<Float8Instruction> code_;
  std::vector<Float8Constant> constants_;
  std::vector<Float8Input> inputs_;
  std::map<std::size_t, std::uint32_t> leaves_;
  // Storage the inputs point into, alive until the program completes.
  std::vector<std::shared_ptr<::cudf::column>> columns_;
  std::vector<std::shared_ptr<::cudf::scalar>> scalars_;
  std::vector<Column> held_;
  std::uint32_t rank_{};
  std::size_t stack_{};
  std::size_t depth_{};
};

}

bool float8_program_root(StagePlan const& plan, std::size_t expression,
                         FieldFacts facts) {
  return float8_work(plan, expression, facts);
}

Column evaluate_float8_program(Env& env, std::size_t expression, Frame const& relation) {
  Compiler compiler{env, relation};
  compiler.compile(expression);
  return compiler.run(env.plan.expressions()[expression].type);
}

}

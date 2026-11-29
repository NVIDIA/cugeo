// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Host side of stage_guarded_eval.hpp: selecting the rows a lazy operand is
// evaluated over, evaluating it over that subset of the relation, and
// scattering its values back to their rows.

#include "stage_plan/stage_guarded_eval.hpp"

#include "cudf_compat.hpp"
#include "spatial_status.hpp"
#include "stage_plan/stage_arithmetic.hpp"
#include "stage_plan/stage_call_contracts.hpp"
#include "stage_plan/stage_carried_geometry.hpp"
#include "stage_plan/stage_device_columns.hpp"
#include "stage_plan/stage_geometry_rows.hpp"
#include "stage_plan/stage_row_errors.hpp"
#include "stage_plan/stage_values_internal.hpp"

#include <cudf/aggregation.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/replace.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/unary.hpp>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {

using namespace values_internal;

namespace {

// `targets` with `values` placed at the rows `selected` (BOOL8, no NULLs)
// marks; each of `values` has one row per selected row.
std::vector<std::unique_ptr<::cudf::column>> spread(Env& env, ::cudf::table_view values,
                                                  ::cudf::column_view selected,
                                                  ::cudf::table_view targets) {
  auto const positions = row_positions(env, targets.num_rows());
  auto const map = cudf_compat::apply_retention_mask(
      ::cudf::table_view{{positions->view()}}, selected, env.stream, env.mr);
  return ::cudf::scatter(values, map->view().column(0), targets, env.stream, env.mr)->release();
}

std::unique_ptr<::cudf::column> spread(Env& env, ::cudf::column_view values,
                                     ::cudf::column_view selected, ::cudf::column_view target) {
  auto columns =
      spread(env, ::cudf::table_view{{values}}, selected, ::cudf::table_view{{target}});
  return std::move(columns.front());
}

std::unique_ptr<::cudf::column> replaced_nulls(Env& env, ::cudf::column_view value, bool with) {
  return ::cudf::replace_nulls(value, ::cudf::numeric_scalar<bool>(with, true, env.stream, env.mr),
                             env.stream, env.mr);
}

std::unique_ptr<::cudf::column> negated(Env& env, ::cudf::column_view value) {
  return ::cudf::unary_operation(value, ::cudf::unary_operator::NOT, env.stream, env.mr);
}

::cudf::size_type selected_rows(Env& env, ::cudf::column_view selected) {
  if (selected.size() == 0) return 0;
  ++env.guarded_reads;
  auto const count = ::cudf::reduce(selected,
      *::cudf::make_sum_aggregation<::cudf::reduce_aggregation>(),
      ::cudf::data_type{::cudf::type_id::INT64}, env.stream, env.mr);
  return static_cast<::cudf::size_type>(
      static_cast<::cudf::numeric_scalar<std::int64_t> const&>(*count).value(env.stream));
}

// `operand` evaluated over the rows `selected` (BOOL8, no NULLs) marks: the
// subset's frame, the value over its rows, and the rows it was evaluated
// over (`selected`, BOOL8 per relation row); nullopt when no row is
// selected. A row whose CASE condition raised selects neither arm; arm
// errors are spread back into the relation's sink.
struct Evaluated final {
  Frame frame;
  Column value;
  std::shared_ptr<::cudf::column> unraised;
  ::cudf::column_view selected;
};

template <typename Evaluate>
std::optional<Evaluated> evaluate_subset_with(Env& env, std::size_t operand, Frame const& relation,
                                             ::cudf::column_view selected, Evaluate evaluate_value) {
  ++env.guarded_evaluations;
  Evaluated out;
  if (env.row_errors != nullptr) {
    out.unraised = without_row_errors(env, selected);
    selected = out.unraised->view();
  }
  out.selected = selected;
  auto const rows = selected_rows(env, selected);
  if (rows == 0) return std::nullopt;
  auto const whole = rows == relation.rows;
  out.frame = whole ? relation : filter_expression_rows(env, operand, relation, selected);
  auto const run = [&] { return evaluate_value(out.frame); };
  if (auto* const marks = env.row_errors; marks == nullptr || whole) {
    out.value = run();
  } else {
    RowErrorSink sink{env, out.frame.rows};
    out.value = run();
    spread_row_errors(env, row_error_marks(env, out.frame.rows), selected, marks);
  }
  return out;
}

std::optional<Evaluated> evaluate_subset(Env& env, std::size_t operand, Frame const& relation,
                                         ::cudf::column_view selected) {
  return evaluate_subset_with(env, operand, relation, selected, [&](Frame const& frame) {
    return evaluate(env, operand, frame);
  });
}

// evaluate_subset's value as a column of the subset's rows.
struct Subset final {
  std::shared_ptr<::cudf::column> keep;
  Column value;
  ::cudf::column_view view;
  ::cudf::size_type rows;
  std::shared_ptr<::cudf::column> unraised;
  ::cudf::column_view selected;
};

std::optional<Subset> evaluate_over(Env& env, std::size_t operand, Frame const& relation,
                                    ::cudf::column_view selected) {
  auto evaluated = evaluate_subset(env, operand, relation, selected);
  if (!evaluated.has_value()) return std::nullopt;
  Subset subset;
  subset.value = std::move(evaluated->value);
  subset.rows = evaluated->frame.rows;
  subset.view = as_column(env, subset.value, subset.rows, subset.keep);
  subset.unraised = std::move(evaluated->unraised);
  subset.selected = evaluated->selected;
  return subset;
}

Column captured_operand(Env& env, std::size_t expression, Frame const& relation,
                        bool filtering);

std::unique_ptr<::cudf::column> decisive(Env& env, Column const& value,
                                      ::cudf::column_view view, bool conjunction,
                                      bool filtering) {
  auto result = conjunction
                    ? negated(env, replaced_nulls(env, view, !filtering)->view())
                    : replaced_nulls(env, view, false);
  if (value.errors != nullptr) {
    auto const clean = ::cudf::binary_operation(
        value.errors->view(), ::cudf::numeric_scalar<std::int64_t>(0, true, env.stream),
        ::cudf::binary_operator::EQUAL, ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream,
        env.mr);
    result = ::cudf::binary_operation(result->view(), clean->view(),
                                    ::cudf::binary_operator::LOGICAL_AND,
                                    result->type(), env.stream, env.mr);
  }
  return result;
}

Column combine(Env& env, Column left, std::size_t right_expression,
                Frame const& relation, bool conjunction, bool filtering) {
  auto const boolean = ::cudf::data_type{::cudf::type_id::BOOL8};
  ColumnPtr keep_left;
  auto const l = as_column(env, left, relation.rows, keep_left);
  auto const left_decides = decisive(env, left, l, conjunction, filtering);
  auto const selected = negated(env, left_decides->view());
  Column right;
  {
    RowErrorPause const pause{env};
    auto const rows = selected_rows(env, selected->view());
    if (rows == 0) {
      right = value_column(all_null_column(env, boolean, relation.rows));
    } else if (rows == relation.rows) {
      right = captured_operand(env, right_expression, relation, filtering);
    } else {
      auto const subset = filter_expression_rows(env, right_expression, relation, selected->view());
      right = captured_operand(env, right_expression, subset, filtering);
      ColumnPtr keep;
      auto const view = as_column(env, right, subset.rows, keep);
      auto const target = all_null_column(env, boolean, relation.rows);
      auto placed = value_column(spread(env, view, selected->view(), target->view()));
      if (right.errors != nullptr) {
        auto const zero = constant_column(::cudf::data_type{::cudf::type_id::INT64}, 0,
                                          relation.rows, env.stream, env.mr);
        placed.errors = spread(env, right.errors->view(), selected->view(), zero->view());
        placed.error_list = right.error_list;
      }
      right = std::move(placed);
    }
  }
  ColumnPtr keep_right;
  auto const r = as_column(env, right, relation.rows, keep_right);
  auto const right_decides = decisive(env, right, r, conjunction, filtering);
  auto const decided = ::cudf::binary_operation(
      left_decides->view(), right_decides->view(), ::cudf::binary_operator::LOGICAL_OR,
      boolean, env.stream, env.mr);
  for (auto* operand : {&left, &right}) {
    if (operand->errors == nullptr) continue;
    ::cudf::numeric_scalar<std::int64_t> const zero{0, true, env.stream};
    operand->errors = ::cudf::copy_if_else(zero, operand->errors->view(), decided->view(),
                                         env.stream, env.mr);
    (void)consume_column_errors(env, *operand);
  }
  return value_column(::cudf::binary_operation(
      l, r, conjunction ? ::cudf::binary_operator::NULL_LOGICAL_AND
                        : ::cudf::binary_operator::NULL_LOGICAL_OR,
      boolean, env.stream, env.mr));
}

Column evaluate_connective(Env& env, Expr const& value, Frame const& relation,
                             bool filtering = false) {
  auto const arguments = env.plan.call_arguments(value);
  auto first = arguments[0], second = arguments[1];
  auto const facts = field_facts(env, relation);
  if (can_raise(env.plan, first, facts) && !can_raise(env.plan, second, facts)) {
    std::swap(first, second);
  }
  return combine(env, captured_operand(env, first, relation, filtering),
                  second, relation, value.call == Call::kAnd, filtering);
}

Column captured_operand(Env& env, std::size_t expression, Frame const& relation,
                         bool filtering) {
  return defer_column_errors(
      env, relation,
      [expression, filtering](Env& env, Frame const& rows) {
        auto const& value = env.plan.expressions()[expression];
        if (filtering && value.kind == ExprKind::kCall &&
            (value.call == Call::kAnd || value.call == Call::kOr)) {
          return evaluate_connective(env, value, rows, true);
        }
        return evaluate(env, expression, rows);
      });
}

// A geometry CASE arm or COALESCE operand: its column over `frame`, the
// rows it was evaluated over (BOOL8 per relation row), and the geometry row
// of each of them in order (UINT64; CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW for a NULL
// constant), mapped while `frame`, which aligns the column, is alive; with
// `presence`, also whether each of them is not SQL NULL (BOOL8, no NULLs; an
// EMPTY geometry is a value).
struct GeometryArm final {
  Column value;
  std::unique_ptr<::cudf::column> rows;
  std::unique_ptr<::cudf::column> present;
  std::shared_ptr<::cudf::column> unraised;
  ::cudf::column_view selected;
};

GeometryArm geometry_arm(Env& env, Column value, Frame const& frame, bool presence) {
  GeometryArm arm;
  arm.value = std::move(value);
  if (arm.value.kind != Column::Kind::kGeometry) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "geometry operand type");
  }
  auto const& geometry = arm.value.geometry;
  if (geometry.unavailable) {
    not_executable(
        "a geometry CASE or COALESCE operand is unavailable (streamed rows not kept past a "
        "stage breaker)");
  }
  auto const boolean = ::cudf::data_type{::cudf::type_id::BOOL8};
  if (geometry.constant || geometry.null_constant) {
    arm.rows = constant_column(::cudf::data_type{::cudf::type_id::UINT64},
                               geometry.null_constant ? CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW
                                                      : geometry.constant_row,
                               frame.rows, env.stream, env.mr);
    if (presence) {
      auto const present = !geometry.null_constant &&
                           !geometry_row_null(env, geometry, geometry.constant_row);
      arm.present = constant_column(boolean, present, frame.rows, env.stream, env.mr);
    }
  } else {
    arm.rows = device_rows(env, frame, geometry);
    if (presence) {
      auto const aligned =
          align_to_relation(env, frame, geometry, present_rows(env, geometry));
      std::shared_ptr<::cudf::column> keep;
      arm.present = std::make_unique<::cudf::column>(
          as_column(env, aligned, frame.rows, keep), env.stream, env.mr);
    }
  }
  return arm;
}

// `operand` as a GeometryArm over the rows `selected` (BOOL8, no NULLs)
// marks (evaluate_subset); nullopt when no row is selected.
std::optional<GeometryArm> evaluate_geometry_over(Env& env, std::size_t operand,
                                                  Frame const& relation,
                                                  ::cudf::column_view selected,
                                                  bool presence = false) {
  auto evaluated = evaluate_subset(env, operand, relation, selected);
  if (!evaluated.has_value()) return std::nullopt;
  auto arm = geometry_arm(env, std::move(evaluated->value), evaluated->frame, presence);
  arm.unraised = std::move(evaluated->unraised);
  arm.selected = evaluated->selected;
  return arm;
}

// `arm`, evaluated with presence over every relation row, kept at the rows
// `selected` (BOOL8, no NULLs) marks; nullopt when no row is selected.
std::optional<GeometryArm> retained(Env& env, GeometryArm arm, ::cudf::column_view selected) {
  auto kept = cudf_compat::apply_retention_mask(
      ::cudf::table_view{{arm.rows->view(), arm.present->view()}}, selected, env.stream, env.mr);
  if (kept->num_rows() == 0) return std::nullopt;
  auto columns = kept->release();
  arm.rows = std::move(columns[0]);
  arm.present = std::move(columns[1]);
  arm.selected = selected;
  return arm;
}

// The geometry row each relation row takes, placed arm by arm and gathered
// once into owned positional geometry (stage_geometry_rows.hpp). A row no
// arm places is NULL. Arms of one layout keep it; Point and region arms of
// differing layouts gather into the region layout, and with any WKB arm, all
// gather into WKB. When no placed arm selects a non-NULL row, the result is
// a NULL constant carrying fresh ids. Every relation's result is kept as one
// fresh lineage slot, so the pages a breaker concatenates agree whatever rows
// each selects. Selected labels are preserved by the gather.
// Each placed arm's column must outlive gather(). Each row's source is kept
// only once arms of two sources are placed.
class GeometrySelection final {
 public:
  GeometrySelection(Env& env, ::cudf::size_type rows, char const* operation)
      : operation_(operation),
        rows_(all_null_column(env, ::cudf::data_type{::cudf::type_id::UINT64}, rows)) {}

  // Places `arm`'s rows (one per row arm.selected marks, in order) at those
  // relation rows; with `only_present`, only where it is present. A later
  // placement at the same row replaces an earlier one.
  void place(Env& env, GeometryArm const& arm, bool only_present) {
    auto const& geometry = arm.value.geometry;
    std::uint32_t source = 0;
    if (!geometry.null_constant) {
      if (geometry.kind != CUGEO_GEOMETRY_CUDA_POINT && geometry.kind != CUGEO_GEOMETRY_CUDA_REGION &&
          geometry.kind != CUGEO_GEOMETRY_CUDA_WKB) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, std::string(operation_) + " geometry layout");
      }
      auto const arm_rows = arm.rows->view();
      auto const identity = geometry_identity(env, geometry);
      auto const lead = lead_ != nullptr ? geometry_identity(env, *lead_) : identity;
      if ((lead_ == nullptr || identity.srid != lead.srid ||
            identity.srid_mode != lead.srid_mode) &&
          !has_geometry_row(env, geometry, &arm_rows)) {
        return;
      }
      if (lead_ == nullptr) lead_ = &geometry;
      unconstrained_labels_ = unconstrained_labels_ || geometry.unconstrained_labels;
      region_layout_ = region_layout_ || geometry.kind != lead_->kind;
      wkb_layout_ = wkb_layout_ || geometry.kind == CUGEO_GEOMETRY_CUDA_WKB;
      auto const found = std::find(sources_.begin(), sources_.end(), geometry.handle);
      source = static_cast<std::uint32_t>(found - sources_.begin());
      if (found == sources_.end()) sources_.push_back(geometry.handle);
    }
    auto arm_rows = arm.rows->view();
    std::unique_ptr<rmm::device_buffer> mask;
    if (only_present) {
      auto [bits, nulls] = ::cudf::bools_to_mask(arm.present->view(), env.stream, env.mr);
      mask = std::move(bits);
      arm_rows = ::cudf::column_view(arm_rows.type(), arm_rows.size(), arm_rows.head(),
                                   static_cast<::cudf::bitmask_type const*>(mask->data()), nulls);
    }
    if (arm_rows.size() == rows_->size()) {
      rows_ = std::make_unique<::cudf::column>(arm_rows, env.stream, env.mr);
      if (sources_.size() >= 2) {
        source_of_ = constant_column(::cudf::data_type{::cudf::type_id::UINT32}, source,
                                     rows_->size(), env.stream, env.mr);
      }
      return;
    }
    if (sources_.size() < 2) {
      rows_ = spread(env, arm_rows, arm.selected, rows_->view());
      return;
    }
    // Every row placed before a second source holds the first source's row.
    if (source_of_ == nullptr) {
      source_of_ = constant_column(::cudf::data_type{::cudf::type_id::UINT32}, 0, rows_->size(),
                                   env.stream, env.mr);
    }
    auto const sources = constant_column(::cudf::data_type{::cudf::type_id::UINT32}, source,
                                         arm_rows.size(), env.stream, env.mr);
    auto placed = spread(env, ::cudf::table_view{{arm_rows, sources->view()}}, arm.selected,
                         ::cudf::table_view{{rows_->view(), source_of_->view()}});
    rows_ = std::move(placed[0]);
    source_of_ = std::move(placed[1]);
  }

  // The relation rows no arm has placed.
  [[nodiscard]] ::cudf::size_type unplaced() const { return rows_->null_count(); }

  // Whether each relation row is unplaced (BOOL8, no NULLs).
  [[nodiscard]] std::unique_ptr<::cudf::column> unplaced_rows(Env& env) const {
    return ::cudf::is_null(rows_->view(), env.stream, env.mr);
  }

  [[nodiscard]] Column gather(Env& env, Frame const& relation) {
    if (lead_ == nullptr) return positional_null_geometry(env, relation.rows);
    if (rows_->null_count() != 0) {
      rows_ = ::cudf::replace_nulls(
          rows_->view(),
          ::cudf::numeric_scalar<std::uint64_t>(CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW, true, env.stream, env.mr),
          env.stream, env.mr);
    }
    rows_->set_null_mask(rmm::device_buffer{0, env.stream, env.mr}, 0);
    auto const refusal = std::string("a geometry ") + operation_ +
                         " selects rows of different SRIDs into one geometry column";
    auto const identity = gathered_identity(env,sources_,derived_identity(env,*lead_),
                                             refusal.c_str(), unconstrained_labels_);
    std::optional<::cudf::column_view> source_of;
    if (source_of_ != nullptr) source_of = source_of_->view();
    auto gathered = gather_geometry_rows(env, sources_, rows_->view(),
                                         source_of ? &*source_of : nullptr, identity,
                                         region_layout_ && !wkb_layout_);
    auto const info = inspected_geometry(
        env, gathered.get(), (std::string("inspect geometry ") + operation_ + " rows").c_str());
    auto result = publish_positional_geometry(env, std::move(gathered), info, identity, relation.rows);
    result.geometry.unconstrained_labels = unconstrained_labels_;
    return result;
  }

 private:
  char const* operation_;
  std::vector<cugeo_geometry_cuda_geometry*> sources_;
  GeometryColumn const* lead_ = nullptr;
  bool unconstrained_labels_ = false;
  bool region_layout_ = false;
  bool wkb_layout_ = false;
  std::unique_ptr<::cudf::column> rows_;       // UINT64 gather row; NULL where unplaced
  std::unique_ptr<::cudf::column> source_of_;  // UINT32 index into sources_; null for one source
};

// A searched CASE over geometry arms: each relation row takes the geometry
// row its condition selects (GeometrySelection).
Column evaluate_geometry_case(Env& env, std::size_t condition_expression,
                              std::size_t then_expression, std::size_t else_expression,
                              Frame const& relation) {
  auto const condition = evaluate(env, condition_expression, relation);
  std::shared_ptr<::cudf::column> keep_condition;
  auto const c = as_column(env, condition, relation.rows, keep_condition);
  auto const taken = replaced_nulls(env, c, false);
  auto const others = negated(env, taken->view());
  auto const then_arm = evaluate_geometry_over(env, then_expression, relation, taken->view());
  auto const else_arm = evaluate_geometry_over(env, else_expression, relation, others->view());
  GeometrySelection selection(env, relation.rows, "CASE");
  if (then_arm.has_value()) selection.place(env, *then_arm, false);
  if (else_arm.has_value()) selection.place(env, *else_arm, false);
  return selection.gather(env, relation);
}

// COALESCE over geometry operands: each row takes the geometry row of the
// first operand present there (GeometrySelection). The first operand, and
// each later one that cannot raise (stage_qual_order.hpp), is evaluated over
// every row; one that can raise only over the rows every earlier one leaves
// NULL. In row-error mode every operand is restricted to rows without a
// prior error. No
// operand is evaluated once no row is NULL. Only the evaluated operands'
// columns are kept until the gather.
Column evaluate_geometry_coalesce(Env& env, std::span<std::size_t const> operands,
                                  Frame const& relation) {
  auto const facts = field_facts(env, relation);
  GeometrySelection selection(env, relation.rows, "COALESCE");
  std::vector<GeometryArm> evaluated;
  evaluated.reserve(operands.size());
  for (std::size_t i = 0; i < operands.size() && selection.unplaced() != 0; ++i) {
    auto const operand = operands[i];
    auto const pending = selection.unplaced_rows(env);
    auto arm = [&]() -> std::optional<GeometryArm> {
      if (env.row_errors != nullptr || (i != 0 && can_raise(env.plan, operand, facts))) {
        return evaluate_geometry_over(env, operand, relation, pending->view(), true);
      }
      auto whole = geometry_arm(env, evaluate(env, operand, relation), relation, true);
      if (i != 0) return retained(env, std::move(whole), pending->view());
      whole.selected = pending->view();
      return whole;
    }();
    // Every row left NULL is one a call raised on.
    if (!arm.has_value()) break;
    auto& placed = evaluated.emplace_back(std::move(*arm));
    selection.place(env, placed, true);
    placed.rows.reset();
    placed.present.reset();
  }
  return selection.gather(env, relation);
}

Column evaluate_case(Env& env, Expr const& value, Frame const& relation) {
  auto const arguments = env.plan.call_arguments(value);
  if (value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY) {
    return evaluate_geometry_case(env, arguments[0], arguments[1], arguments[2], relation);
  }
  auto const condition = evaluate(env, arguments[0], relation);
  std::shared_ptr<::cudf::column> keep_condition;
  auto const c = as_column(env, condition, relation.rows, keep_condition);
  auto const taken = replaced_nulls(env, c, false);
  auto const others = negated(env, taken->view());
  auto const then_arm = evaluate_over(env, arguments[1], relation, taken->view());
  auto const else_arm = evaluate_over(env, arguments[2], relation, others->view());
  auto const type = physical_type(value.type);
  std::unique_ptr<::cudf::column> result = all_null_column(env, type, relation.rows);
  for (auto const* arm : {&then_arm, &else_arm}) {
    if (!arm->has_value()) continue;
    if ((*arm)->view.type() != type) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "CASE arm type");
    }
    if ((*arm)->rows == relation.rows) {
      result = std::make_unique<::cudf::column>((*arm)->view, env.stream, env.mr);
      continue;
    }
    result = spread(env, (*arm)->view, (*arm)->selected, result->view());
  }
  if (result->null_count() == 0) {
    result->set_null_mask(rmm::device_buffer{0, env.stream, env.mr}, 0);
  } else if (!value.type.nullable && !nulls_only_on_marked_rows(env, result->view())) {
    // searched_float64_guarded_nonnull: the binder proved the CASE non-NULL.
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "a CASE the planner proved non-NULL produced NULL");
  }
  return value_column(std::move(result));
}

// COALESCE: each operand fills the rows every earlier one leaves NULL;
// none is evaluated once no row is NULL. An operand that cannot raise
// (stage_qual_order.hpp), and any while every row is NULL, is evaluated over
// every row; one that can raise only over the NULL rows. In row-error mode
// every operand is restricted to rows without a prior error.
Column evaluate_coalesce(Env& env, Expr const& value, Frame const& relation) {
  auto const operands = env.plan.call_arguments(value);
  if (value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY) {
    return evaluate_geometry_coalesce(env, operands, relation);
  }
  auto const facts = field_facts(env, relation);
  auto const type = physical_type(value.type);
  std::unique_ptr<::cudf::column> result = all_null_column(env, type, relation.rows);
  for (auto const operand : operands) {
    auto const nulls = result->null_count();
    if (nulls == 0) break;
    if (env.row_errors == nullptr &&
        (nulls == relation.rows || !can_raise(env.plan, operand, facts))) {
      auto const operand_value = evaluate(env, operand, relation);
      std::shared_ptr<::cudf::column> keep;
      auto const view = as_column(env, operand_value, relation.rows, keep);
      if (view.type() != type) throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "COALESCE operand type");
      result = nulls == relation.rows
                   ? std::make_unique<::cudf::column>(view, env.stream, env.mr)
                   : ::cudf::replace_nulls(result->view(), view, env.stream, env.mr);
      continue;
    }
    auto const pending = ::cudf::is_null(result->view(), env.stream, env.mr);
    auto const subset = evaluate_over(env, operand, relation, pending->view());
    // Every row left NULL is one a call raised on.
    if (!subset.has_value()) break;
    if (subset->view.type() != type) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "COALESCE operand type");
    }
    result = subset->rows == relation.rows
                 ? std::make_unique<::cudf::column>(subset->view, env.stream, env.mr)
                 : spread(env, subset->view, subset->selected, result->view());
  }
  if (result->null_count() == 0) {
    result->set_null_mask(rmm::device_buffer{0, env.stream, env.mr}, 0);
  } else if (!value.type.nullable && !nulls_only_on_marked_rows(env, result->view())) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "a COALESCE the planner proved non-NULL produced NULL");
  }
  return value_column(std::move(result));
}

// Whether `expression`, evaluated where an enclosing AND / OR or CASE of a
// Float64 program decides some rows, holds a raising call that would still
// be evaluated on those rows: a call of the program vocabulary is skipped
// there by the program itself, so only its operands count; any other call is
// a program leaf, evaluated over every row, so any raising call under it
// counts.
bool exposed_raise(StagePlan const& plan, std::size_t expression, FieldFacts facts) {
  auto const& value = plan.expressions()[expression];
  if (value.kind != ExprKind::kCall) return can_raise(plan, expression, facts);
  if (guarded_connective(plan, expression, facts)) return true;
  if (!float8_program_vocabulary(plan, expression)) return can_raise(plan, expression, facts);
  auto const arguments = plan.call_arguments(value);
  return std::any_of(arguments.begin(), arguments.end(), [&](std::size_t argument) {
    return exposed_raise(plan, argument, facts);
  });
}

// geography_metric over rows no earlier call of a row-error replay marked;
// constant radius and mode are non-NULL. One SDK call measures every row in
// its own mode: a mode column becomes per-pair mode bytes, and a NULL mode
// or radius makes its pair NULL there without evaluating it. Rows are
// selected on the host only where a NULL mode or radius decides a row whose
// operand or radius could raise, and to attribute a call-wide error to the
// rows whose arguments are all present.
Column metric_rows(Env& env, std::size_t index, Frame const& relation) {
  auto const& expression = env.plan.expressions()[index];
  auto const arguments = env.plan.call_arguments(expression);
  auto const dwithin = expression.call == Call::kDWithin;
  auto const operation = dwithin ? CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN : CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DISTANCE;
  auto const mode_argument = dwithin ? 3u : 2u;
  auto const type = ::cudf::data_type{dwithin ? ::cudf::type_id::BOOL8 : ::cudf::type_id::FLOAT64};
  std::optional<std::uint32_t> constant_mode = CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHEROID;
  if (arguments.size() > mode_argument) {
    auto const constant = host_constant(env, arguments[mode_argument]);
    constant_mode = constant.has_value()
                        ? std::optional<std::uint32_t>{constant->bits != 0
                                                           ? CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHEROID
                                                           : CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHERE}
                        : std::nullopt;
  }
  auto const constant_radius = dwithin ? host_constant(env, arguments[2]) : std::nullopt;
  std::function<Column(Frame const&, int)> measure;
  // The rows of `frame` where `present` (BOOL8, no NULLs) holds, measured
  // alone; NULL elsewhere. Selections nest at most twice: a NULL mode, then a
  // NULL radius.
  auto const selected = [&](Frame const& frame, ::cudf::column_view present, int selections) {
    auto part = evaluate_subset_with(env, index, frame, present, [&](Frame const& rows) {
      return measure(rows, selections + 1);
    });
    auto result = all_null_column(env, type, frame.rows);
    if (part.has_value()) {
      std::shared_ptr<::cudf::column> keep;
      auto const values = as_column(env, part->value, part->frame.rows, keep);
      result = spread(env, values, part->selected, result->view());
    }
    return value_column(std::move(result));
  };
  measure = [&](Frame const& frame, int selections) -> Column {
    auto const facts = field_facts(env, frame);
    auto const may_select = selections < 2;
    auto const operands_raise =
        can_raise(env.plan, arguments[0], facts) || can_raise(env.plan, arguments[1], facts);
    std::optional<Column> mode_value, radius_value;
    std::shared_ptr<::cudf::column> keep_mode, keep_radius;
    std::optional<::cudf::column_view> modes, radii;
    if (!constant_mode.has_value()) {
      mode_value = evaluate(env, arguments[mode_argument], frame);
      modes = as_column(env, *mode_value, frame.rows, keep_mode);
      auto const radius_raises = dwithin && !constant_radius.has_value() &&
                                 can_raise(env.plan, arguments[2], facts);
      if (may_select && modes->has_nulls() && (operands_raise || radius_raises)) {
        auto const present = ::cudf::is_valid(*modes, env.stream, env.mr);
        return selected(frame, present->view(), selections);
      }
    }
    if (dwithin && !constant_radius.has_value()) {
      radius_value = evaluate(env, arguments[2], frame);
      radii = as_column(env, *radius_value, frame.rows, keep_radius);
      if (may_select && radii->has_nulls() && operands_raise) {
        auto const present = ::cudf::is_valid(*radii, env.stream, env.mr);
        return selected(frame, present->view(), selections);
      }
    }
    auto const left = evaluate(env, arguments[0], frame);
    auto const right = evaluate(env, arguments[1], frame);
    auto const radius = constant_radius.has_value()
                            ? std::optional<double>{std::bit_cast<double>(constant_radius->bits)}
                            : std::nullopt;
    std::vector<std::unique_ptr<::cudf::column>> keep_radii;
    auto const radius_columns = radii.has_value()
                                    ? std::optional<DistanceRadii>{distance_radii(env, *radii, keep_radii)}
                                    : std::nullopt;
    // Radii and modes are frame columns, so a row subset of spatial_value_errors
    // reads its own.
    auto input = frame;
    auto const extra_at = input.columns.size();
    auto const add = [&](::cudf::column_view view) {
      Column column;
      column.view = view;
      input.columns.push_back(std::move(column));
    };
    if (radius_columns.has_value()) {
      add(radius_columns->values);
      add(radius_columns->valid);
    }
    if (modes.has_value()) add(*modes);
    auto const call = [&](Frame const& rows, GeometryColumn const& a, GeometryColumn const& b) {
      auto at = extra_at;
      std::optional<DistanceRadii> subset_radii;
      if (radius_columns.has_value()) {
        subset_radii = DistanceRadii{rows.columns[at].view, rows.columns[at + 1].view};
        at += 2;
      }
      auto const subset_modes = modes.has_value() ? rows.columns[at].view : ::cudf::column_view{};
      return distance_pairs(env, operation, a, b, radius, rows, nullptr, subset_radii,
                            modes.has_value() ? std::uint32_t{CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_PER_PAIR}
                                              : *constant_mode,
                            modes.has_value() ? &subset_modes : nullptr);
    };
    auto const absent_mode = modes.has_value() && modes->has_nulls();
    auto const absent_radius = radii.has_value() && radii->has_nulls();
    if (!may_select || (!absent_mode && !absent_radius)) {
      return spatial_value_errors(env, expression.call, true, left.geometry, right.geometry, input,
                                  call, [&](::cudf::column_view valid) {
                                    return strict_placeholder(env, type, valid);
                                  });
    }
    try {
      return call(input, left.geometry, right.geometry);
    } catch (StatusError const& error) {
      if (error.status() != CUGEO_GEOMETRY_CUDF_MIXED_SRID && error.status() != CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS) throw;
    }
    auto present = ::cudf::is_valid(absent_mode ? *modes : *radii, env.stream, env.mr);
    if (absent_mode && absent_radius) {
      auto const radius_present = ::cudf::is_valid(*radii, env.stream, env.mr);
      present = ::cudf::binary_operation(present->view(), radius_present->view(),
                                       ::cudf::binary_operator::LOGICAL_AND,
                                       ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream, env.mr);
    }
    return selected(frame, present->view(), selections);
  };
  return measure(relation, 0);
}

}

Column geography_metric(Env& env, std::size_t index, Frame const& relation) {
  auto const& expression = env.plan.expressions()[index];
  auto const arguments = env.plan.call_arguments(expression);
  auto const dwithin = expression.call == Call::kDWithin;
  auto const mode_argument = dwithin ? 3u : 2u;
  auto const type = ::cudf::data_type{dwithin ? ::cudf::type_id::BOOL8 : ::cudf::type_id::FLOAT64};
  auto const null_constant = [&](std::size_t argument) {
    auto const constant = host_constant(env, argument);
    return constant.has_value() && !constant->valid;
  };
  if ((dwithin && null_constant(arguments[2])) ||
      (arguments.size() > mode_argument && null_constant(arguments[mode_argument]))) {
    return value_column(all_null_column(env, type, relation.rows));
  }
  if (env.row_errors == nullptr) return metric_rows(env, index, relation);
  // A row an earlier call of this replay marked reaches no provider: a
  // capability refusal there would not be absorbed with the row.
  auto const every = ::cudf::make_column_from_scalar(
      ::cudf::numeric_scalar<bool>(true, true, env.stream, env.mr), relation.rows, env.stream,
      env.mr);
  auto part = evaluate_subset_with(env, index, relation, every->view(), [&](Frame const& rows) {
    return metric_rows(env, index, rows);
  });
  auto result = all_null_column(env, type, relation.rows);
  if (part.has_value()) {
    std::shared_ptr<::cudf::column> keep;
    auto const values = as_column(env, part->value, part->frame.rows, keep);
    result = spread(env, values, part->selected, result->view());
  }
  return value_column(std::move(result));
}

Column evaluate_selected_rows(Env& env,Frame const& relation,::cudf::column_view selected,
                               std::function<Column(Frame const&)> const& evaluate) {
  auto subset=filter_relation(env,relation,selected);
  Column value;
  if (auto* outer=env.row_errors;outer!=nullptr) {
    RowErrorSink sink{env,subset.rows};
    value=evaluate(subset);
    spread_row_errors(env,row_error_marks(env,subset.rows),selected,outer);
  } else value=evaluate(subset);
  if (value.kind==Column::Kind::kGeometry) {
    auto arm=geometry_arm(env,std::move(value),subset,false);
    arm.selected=selected;
    GeometrySelection placement(env,relation.rows,"spatial evaluation");
    placement.place(env,arm,false);
    return placement.gather(env,relation);
  }
  std::shared_ptr<::cudf::column> keep;
  auto const rows=as_column(env,value,subset.rows,keep);
  auto empty=all_null_column(env,rows.type(),relation.rows);
  return value_column(spread(env,rows,selected,empty->view()));
}

bool guarded_connective(StagePlan const& plan, std::size_t expression,
                        FieldFacts facts) {
  auto const& value = plan.expressions()[expression];
  return value.kind == ExprKind::kCall &&
         (value.call == Call::kAnd || value.call == Call::kOr) &&
         can_raise(plan, expression, facts);
}

bool guarded_case(StagePlan const& plan, std::size_t expression, FieldFacts facts) {
  auto const& value = plan.expressions()[expression];
  if (value.kind != ExprKind::kCall || value.call != Call::kCaseWhen) return false;
  // A Float64 program holds only Float64 and Boolean values.
  if (value.type.logical != CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 && value.type.logical != CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN) {
    return true;
  }
  auto const arguments = plan.call_arguments(value);
  return exposed_raise(plan, arguments[1], facts) ||
         exposed_raise(plan, arguments[2], facts);
}

bool guarded_coalesce(StagePlan const& plan, std::size_t expression) {
  auto const& value = plan.expressions()[expression];
  return value.kind == ExprKind::kCall && value.call == Call::kCoalesce;
}

bool guarded(StagePlan const& plan, std::size_t expression, FieldFacts facts) {
  return guarded_connective(plan, expression, facts) ||
         guarded_case(plan, expression, facts) || guarded_coalesce(plan, expression);
}

Column evaluate_guarded(Env& env, std::size_t expression, Frame const& relation) {
  auto const& value = env.plan.expressions()[expression];
  auto const facts = field_facts(env, relation);
  if (guarded_case(env.plan, expression, facts)) return evaluate_case(env, value, relation);
  if (guarded_coalesce(env.plan, expression)) return evaluate_coalesce(env, value, relation);
  if (guarded_connective(env.plan, expression, facts)) {
    return evaluate_connective(env, value, relation);
  }
  throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "guarded evaluation of an unguarded expression");
}

bool evaluated_qualification(Env const& env, std::size_t owner, std::size_t expression) {
  if (owner >= env.qualifications.size() || !env.qualifications[owner].value_or(false)) return false;
  auto const& quals = env.plan.relations()[owner].parameter_quals;
  return std::find(quals.begin(), quals.end(), expression) != quals.end();
}

Column qual_mask(Env& env, std::size_t condition, Frame const& relation, std::size_t owner) {
  if (owner < env.qualifications.size() && env.qualifications[owner].has_value()) {
    std::vector<std::size_t> conjuncts;
    and_chain(env.plan, condition, conjuncts);
    return qual_mask(env, conjuncts, relation, owner);
  }
  if (!can_raise(env.plan, condition, field_facts(env, relation))) {
    return evaluate(env, condition, relation);
  }
  auto value = captured_operand(env, condition, relation, true);
  return consume_column_errors(env, std::move(value));
}

namespace {
Column evaluate_quals(Env& env, std::span<std::size_t const> conjuncts,
                       Frame const& relation) {
  if (conjuncts.size() == 1) return captured_operand(env, conjuncts.front(), relation, true);
  auto const prefix = std::vector<std::size_t>(conjuncts.begin(), conjuncts.end() - 1);
  auto left = defer_column_errors(
      env, relation,
      [prefix](Env& env, Frame const& rows) { return evaluate_quals(env, prefix, rows); });
  return combine(env, std::move(left), conjuncts.back(), relation, true, true);
}
}

Column qual_mask(Env& env, std::span<std::size_t const> conjuncts, Frame const& relation,
                   std::size_t owner) {
  if (owner < env.qualifications.size() && env.qualifications[owner] == false) {
    Column value;
    value.kind = Column::Kind::kScalar;
    value.scalar = env.valid_scalar(::cudf::data_type{::cudf::type_id::BOOL8}, 0);
    return value;
  }
  auto pending = std::vector<std::size_t>(conjuncts.begin(), conjuncts.end());
  std::erase_if(pending, [&](auto item) { return evaluated_qualification(env, owner, item); });
  auto const facts = field_facts(env, relation);
  std::stable_partition(pending.begin(), pending.end(), [&](auto item) {
    return !can_raise(env.plan, item, facts);
  });
  conjuncts = pending;
  if (conjuncts.empty()) {
    Column value;
    value.kind = Column::Kind::kScalar;
    value.scalar = env.valid_scalar(::cudf::data_type{::cudf::type_id::BOOL8}, 1);
    return value;
  }
  if (conjuncts.size() == 1) return qual_mask(env, conjuncts.front(), relation);
  auto const items = std::vector<std::size_t>(conjuncts.begin(), conjuncts.end());
  auto value = defer_column_errors(
      env, relation,
      [items](Env& env, Frame const& rows) { return evaluate_quals(env, items, rows); });
  return consume_column_errors(env, std::move(value));
}

}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Host side of stage_row_errors.hpp.

#include "stage_plan/stage_row_errors.hpp"

#include "checked.hpp"
#include "cuda_failure.hpp"
#include "cudf_compat.hpp"
#include "stage_plan/stage_carried_geometry.hpp"
#include "stage_plan/stage_runtime.hpp"
#include "stage_plan/stage_values_internal.hpp"
#include "status_classes.hpp"
#include "table_validity_kernels.hpp"
#include "wkb_record_errors.hpp"

#include <cudf/aggregation.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reduction.hpp>
#include <cudf/search.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/transform.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/unary.hpp>

#include <cuda_runtime_api.h>
#include <rmm/device_buffer.hpp>
#include <cugeo/geometry/cuda/cuda_interop.h>
#include <cugeo/geometry/cudf_interop/runtime/stream.hpp>

#include <algorithm>
#include <cstddef>
#include <exception>
#include <map>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {

bool is_row_error(StatusError const& error) noexcept {
  return status_is_row_error(error.status()) || error.row_rejection();
}

void RowErrorScope::record(StatusError const& error) {
  if (!first_.has_value()) first_ = error;
}

void RowErrorScope::decide(RowErrorScope* outer) {
  auto held = std::exchange(first_, std::nullopt);
  if (!held.has_value()) return;
  if (outer != nullptr) {
    outer->record(*held);
    return;
  }
  throw *held;
}

std::vector<std::uint32_t> rejection_marks(Env& env, std::span<RejectionField const> fields) {
  if (fields.empty()) return {};
  for (auto const& field : fields)
    if (field.encoding != CUGEO_GEOMETRY_CUDF_REJECTION_WKB_RECORDS && field.encoding != CUGEO_GEOMETRY_CUDF_REJECTION_NATIVE_STATUS)
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "unknown geometry rejection encoding");
  std::vector<DeviceRejectionMarks> host(fields.size());
  std::vector<std::uint32_t> result(fields.size());
  rmm::device_buffer device(host.size() * sizeof(DeviceRejectionMarks), env.stream, env.mr);
  require_cuda(cudaMemsetAsync(device.data(), 0, device.size(), env.stream.get()), "rejection mark summary clear");
  for (std::size_t i = 0; i < fields.size(); ++i) {
    auto const status = launch_rejection_marks_kernel(fields[i].marks.data<std::uint8_t>(),
        fields[i].marks.size(), fields[i].encoding, static_cast<DeviceRejectionMarks*>(device.data()) + i, env.stream);
    if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) throw StatusError(status, "rejection mark summary");
  }
  require_cuda(cudaMemcpyAsync(host.data(), device.data(), device.size(), cudaMemcpyDeviceToHost,
                               env.stream.get()), "rejection mark summaries");
  require_cuda(cudaStreamSynchronize(env.stream.get()), "rejection mark summaries");
  if (auto* hooks = stage_runtime_test_hooks(); hooks && hooks->rejection_feedback)
    hooks->rejection_feedback(fields.size());
  for (std::size_t i = 0; i < host.size(); ++i) {
    if (host[i].invalid) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "unknown geometry rejection status");
    result[i] = host[i].present;
  }
  return result;
}

std::shared_ptr<RejectedRows const> rejected_rows(Env& env, ::cudf::column_view row_ids,
                                                  ::cudf::column_view rejected, StatusError error,
                                                  cugeo_geometry_cudf_rejection_encoding encoding, bool binary,
                                                  std::uint32_t present) {
  if (encoding > CUGEO_GEOMETRY_CUDF_REJECTION_NATIVE_STATUS)
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "unknown geometry rejection encoding");
  auto const wkb_records = encoding == CUGEO_GEOMETRY_CUDF_REJECTION_WKB_RECORDS && binary;
  auto uniform = [&] {
    auto const is_rejected = ::cudf::binary_operation(
        rejected, ::cudf::numeric_scalar<std::uint8_t>(0, true, env.stream),
        ::cudf::binary_operator::NOT_EQUAL, ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream,
        env.mr);
    auto ids = cudf_compat::apply_retention_mask(::cudf::table_view{{row_ids}}, is_rejected->view(),
                                                 env.stream, env.mr)
                   ->release();
    auto result = std::make_shared<RejectedRows>();
    if (ids.front()->size() != 0) {
      error.mark_row_rejection();
      result->entries.push_back(
          {std::shared_ptr<::cudf::column>(std::move(ids.front())), std::move(error)});
    }
    return result;
  };
  if (encoding == CUGEO_GEOMETRY_CUDF_REJECTION_UNIFORM) return uniform();
  if (encoding == CUGEO_GEOMETRY_CUDF_REJECTION_WKB_RECORDS && !binary) return uniform();
  std::vector<std::uint8_t> values;
  for (std::uint8_t mark = 1; mark < 32; ++mark)
    if ((present & (std::uint32_t{1} << mark)) != 0) values.push_back(mark);
  auto const order = [wkb_records](std::uint8_t mark) {
    if (!wkb_records) return 0;
    return mark < CUGEO_GEOMETRY_CUDA_WKB_ROW_FIRST_FAILURE ? 2 : postgis_rejects_wkb(mark) ? 0 : 1;
  };
  std::sort(values.begin(), values.end(), [&](std::uint8_t a, std::uint8_t b) {
    return std::pair{order(a), a} < std::pair{order(b), b};
  });
  error.mark_row_rejection();
  auto result = std::make_shared<RejectedRows>();
  for (auto const mark : values) {
    auto const is_mark = ::cudf::binary_operation(
        rejected, ::cudf::numeric_scalar<std::uint8_t>(mark, true, env.stream),
        ::cudf::binary_operator::EQUAL, ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream, env.mr);
    auto ids = cudf_compat::apply_retention_mask(::cudf::table_view{{row_ids}}, is_mark->view(),
                                                 env.stream, env.mr)
                   ->release();
    auto entry_error = error;
    if (encoding == CUGEO_GEOMETRY_CUDF_REJECTION_NATIVE_STATUS) {
      entry_error = StatusError(static_cast<cugeo_geometry_cudf_status>(mark),
          std::string(error.what()) + ": native geometry status " + std::to_string(mark),
          CUGEO_GEOMETRY_CUDF_REASON_INPUT_ROW_REJECTED);
      entry_error.mark_row_rejection();
    } else if (wkb_records && mark >= CUGEO_GEOMETRY_CUDA_WKB_ROW_FIRST_FAILURE) {
      entry_error = wkb_record_error(mark, CUGEO_GEOMETRY_CUDF_REASON_INPUT_ROW_REJECTED);
      entry_error.mark_row_rejection();
    }
    result->entries.push_back(
        {std::shared_ptr<::cudf::column>(std::move(ids.front())), std::move(entry_error)});
  }
  return result;
}

namespace {

bool carries_rejected_rows(void const* relation, std::size_t field) {
  auto const& columns = static_cast<Frame const*>(relation)->columns;
  return field < columns.size() &&
         (columns[field].errors != nullptr ||
          (columns[field].kind == Column::Kind::kGeometry &&
           columns[field].geometry.rejected != nullptr));
}

std::uint32_t geometry_families(void const* relation, std::size_t field) {
  auto const& columns = static_cast<Frame const*>(relation)->columns;
  if (field >= columns.size() || columns[field].kind != Column::Kind::kGeometry) return 0;
  return columns[field].geometry.family_mask;
}

std::optional<std::int32_t> observed_srid(void const* relation, std::size_t field,
                                         void* context) {
  auto const& columns = static_cast<Frame const*>(relation)->columns;
  if (field >= columns.size() || columns[field].kind != Column::Kind::kGeometry)
    return std::nullopt;
  auto const& geometry = columns[field].geometry;
  if (geometry.unavailable || geometry.null_constant || geometry.handle == nullptr)
    return std::nullopt;
  auto const identity = geometry_identity(*static_cast<Env*>(context), geometry);
  if (identity.srid_mode != CUGEO_GEOMETRY_CUDA_SRID_UNIFORM) return std::nullopt;
  return identity.srid;
}

// The ids of `relation`'s lineage slot that align `geometry`, which carries
// a rejection: a frame op that keeps such a column keeps them
// (aligns_through_ids), so a frame without them is an invariant break.
::cudf::column_view rejection_ids(Frame const& relation, GeometryColumn const& geometry) {
  auto const& ids = geometry_ids(relation, geometry);
  if (ids == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "rejected rows in a frame without their ids");
  }
  return ids->view();
}

// BOOL8 per row of `relation`: whether `entry`, which `geometry` carries,
// holds the row's id in the lineage slot that aligns `geometry`.
std::unique_ptr<::cudf::column> rejected_at(Env& env, Frame const& relation,
                                          GeometryColumn const& geometry,
                                          RejectedRows::Entry const& entry) {
  return ::cudf::contains(entry.ids->view(), rejection_ids(relation, geometry), env.stream,
                        env.mr);
}

// The fields `expression` reads: `decoded`, in expression order, those it
// reads as typed Geometry or only as geom_from_wkb's operand, and `other`,
// the Binary fields it reads any other way.
struct FieldReads final {
  std::vector<std::size_t> decoded;
  std::vector<std::size_t> other;
};
FieldReads field_reads(StagePlan const& plan, std::size_t expression) {
  auto const add = [](std::vector<std::size_t>& fields, std::size_t field) {
    if (std::find(fields.begin(), fields.end(), field) == fields.end()) fields.push_back(field);
  };
  FieldReads reads;
  std::vector<std::size_t> pending{expression};
  while (!pending.empty()) {
    auto const& value = plan.expressions()[pending.back()];
    pending.pop_back();
    if (value.kind == ExprKind::kField) {
      add(value.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY ? reads.decoded : reads.other,
          value.field_ordinal);
      continue;
    }
    if (value.kind != ExprKind::kCall) continue;
    auto const arguments = plan.call_arguments(value);
    if (value.call == Call::kGeomFromWkb &&
        plan.expressions()[arguments[0]].kind == ExprKind::kField) {
      add(reads.decoded, plan.expressions()[arguments[0]].field_ordinal);
      continue;
    }
    pending.insert(pending.end(), arguments.rbegin(), arguments.rend());
  }
  std::erase_if(reads.decoded, [&](std::size_t field) {
    return std::find(reads.other.begin(), reads.other.end(), field) != reads.other.end();
  });
  return reads;
}

}

FieldFacts field_facts(Env& env, Frame const& relation) noexcept {
  return {&relation, &carries_rejected_rows, &geometry_families, &env, &observed_srid};
}

Frame filter_expression_rows(Env& env, std::size_t expression, Frame const& relation,
                              ::cudf::column_view selected) {
  std::vector<bool> required(relation.columns.size());
  auto const retain = [&](std::size_t operand) {
    auto const reads = field_reads(env.plan, operand);
    for (auto const* fields : {&reads.decoded, &reads.other}) {
      for (auto const field : *fields) required.at(field) = true;
    }
  };
  retain(expression);
  Frame needed = relation;
  for (std::size_t field = 0; field < needed.columns.size(); ++field) {
    if (!required[field]) needed.columns[field] = Column{};
  }
  // A sliced scalar frame need not carry row ids; a transient column carries
  // its cardinality without changing lineage or retaining unread payload.
  auto const cardinality = needed.row_ids == nullptr;
  if (cardinality) {
    needed.columns.push_back(values_internal::value_column(row_positions(env, relation.rows)));
  }
  auto result = filter_relation(env, needed, selected);
  if (cardinality) result.columns.pop_back();
  return result;
}

bool has_deferred_errors(Frame const& relation) noexcept {
  if (relation.row_errors != nullptr) return true;
  for (std::size_t i = 0; i < relation.columns.size(); ++i) {
    if (carries_rejected_rows(&relation, i)) return true;
  }
  return false;
}

void raise_rejected_rows(Env& env, Frame const& relation, GeometryColumn const& geometry) {
  if (geometry.rejected == nullptr || relation.rows == 0) return;
  for (auto const& entry : geometry.rejected->entries) {
    if (any_marked(env, rejected_at(env, relation, geometry, entry)->view())) throw entry.error;
  }
}

Column consume_rejected_rows(Env& env, Frame const& relation, Column value) {
  if (value.geometry.rejected == nullptr) return value;
  if (env.row_errors == nullptr) {
    raise_rejected_rows(env, relation, value.geometry);
  } else if (relation.rows != 0) {
    for (auto const& entry : value.geometry.rejected->entries) {
      (void)mark_rows(env, rejected_at(env, relation, value.geometry, entry)->view());
    }
  }
  value.geometry.rejected.reset();
  return value;
}

std::shared_ptr<RejectedRows const> merged_rejections(
    std::span<GeometryColumn const* const> parts) {
  std::vector<std::shared_ptr<RejectedRows const>> distinct;
  for (auto const* part : parts) {
    if (part->rejected != nullptr &&
        std::find(distinct.begin(), distinct.end(), part->rejected) == distinct.end()) {
      distinct.push_back(part->rejected);
    }
  }
  if (distinct.size() <= 1) return distinct.empty() ? nullptr : distinct.front();
  auto merged = std::make_shared<RejectedRows>();
  for (auto const& rows : distinct) {
    merged->entries.insert(merged->entries.end(), rows->entries.begin(), rows->entries.end());
  }
  return merged;
}

std::shared_ptr<RejectedRows const> constant_rejections(Env& env, Frame const& constant,
                                                        GeometryColumn const& geometry,
                                                        Frame const& rows) {
  if (geometry.rejected == nullptr || constant.rows != 1) return nullptr;
  auto result = std::make_shared<RejectedRows>();
  for (auto const& entry : geometry.rejected->entries) {
    if (any_marked(env, rejected_at(env, constant, geometry, entry)->view())) {
      result->entries.push_back({rows.row_ids, entry.error});
    }
  }
  return result->entries.empty() ? nullptr : result;
}

void compact_rejections(Env& env, Frame& frame) {
  for (auto& column : frame.columns) {
    if (column.kind != Column::Kind::kGeometry) continue;
    auto& geometry = column.geometry;
    if (geometry.rejected == nullptr || geometry.unavailable) continue;
    if (frame.rows == 0) {
      geometry.rejected.reset();
      continue;
    }
    auto const ids = rejection_ids(frame, geometry);
    auto compacted = std::make_shared<RejectedRows>();
    auto changed = false;
    for (auto const& entry : geometry.rejected->entries) {
      auto const held = ::cudf::contains(ids, entry.ids->view(), env.stream, env.mr);
      auto kept = cudf_compat::apply_retention_mask(::cudf::table_view{{entry.ids->view()}},
                                                    held->view(), env.stream, env.mr)
                      ->release();
      if (kept.front()->size() == entry.ids->size()) {
        compacted->entries.push_back(entry);
        continue;
      }
      changed = true;
      if (kept.front()->size() == 0) continue;
      compacted->entries.push_back(
          {std::shared_ptr<::cudf::column>(std::move(kept.front())), entry.error});
    }
    if (!changed) continue;
    geometry.rejected = compacted->entries.empty() ? nullptr : std::move(compacted);
  }
}

bool reads_rejected_rows(StagePlan const& plan, std::size_t expression,
                         Frame const& relation) {
  auto const reads = field_reads(plan, expression);
  auto const carries = [&](std::size_t field) { return carries_rejected_rows(&relation, field); };
  return std::any_of(reads.decoded.begin(), reads.decoded.end(), carries) ||
         std::any_of(reads.other.begin(), reads.other.end(), carries);
}

RejectedOperands take_rejected_operands(Env& env, std::size_t expression, Frame const& relation,
                                        bool evaluated) {
  RejectedOperands out;
  out.frame = relation;
  for (auto const field : field_reads(env.plan, expression).decoded) {
    if (!carries_rejected_rows(&relation, field)) continue;
    auto& geometry = out.frame.columns[field].geometry;
    if (evaluated && relation.rows != 0) {
      for (auto const& entry : geometry.rejected->entries) {
        auto hit = rejected_at(env, relation, geometry, entry);
        if (!any_marked(env, hit->view())) continue;
        if (!out.error.has_value()) out.error = entry.error;
        out.rows = out.rows == nullptr
                       ? std::move(hit)
                       : ::cudf::binary_operation(out.rows->view(), hit->view(),
                                                ::cudf::binary_operator::LOGICAL_OR,
                                                ::cudf::data_type{::cudf::type_id::BOOL8},
                                                env.stream, env.mr);
      }
    }
    geometry.rejected.reset();
  }
  return out;
}

namespace {

// `step` run once more in row-error mode over `rows` rows, after its first
// run raised `first`; `marked` sees its frame while the sink holds the
// marks. A row error it raises again rethrows `first`.
Frame rerun_marking(Env& env, ::cudf::size_type rows, std::exception_ptr const& first,
                    std::function<Frame()> const& step,
                    std::function<void(Frame&)> const& marked) {
  try {
    RowErrorSink sink{env, rows};
    auto frame = step();
    if (marked) marked(frame);
    return frame;
  } catch (StatusError const& error) {
    if (!is_row_error(error)) throw;
    std::rethrow_exception(first);
  }
}

}

bool any_marked(Env& env, ::cudf::column_view marks) {
  if (marks.size() == 0) return false;
  auto const any = ::cudf::reduce(marks, *::cudf::make_any_aggregation<::cudf::reduce_aggregation>(),
                                ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream, env.mr);
  return any->is_valid(env.stream) &&
         static_cast<::cudf::numeric_scalar<bool> const&>(*any).value(env.stream);
}

namespace {

// BOOL8: `op` (EQUAL or NOT_EQUAL) of each Frame::row_errors entry and 0.
std::unique_ptr<::cudf::column> compare_to_zero(Env& env, ::cudf::column_view index,
                                              ::cudf::binary_operator op) {
  ::cudf::numeric_scalar<std::int64_t> const zero{0, true, env.stream, env.mr};
  return ::cudf::binary_operation(index, zero, op, ::cudf::data_type{::cudf::type_id::BOOL8},
                                env.stream, env.mr);
}

// Frame::row_errors of `rows` rows, none marked.
std::unique_ptr<::cudf::column> unnamed_rows(Env& env, ::cudf::size_type rows) {
  auto index = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::INT64}, rows,
                                         ::cudf::mask_state::UNALLOCATED, env.stream, env.mr);
  if (rows != 0) {
    require_cuda(cudaMemsetAsync(index->mutable_view().head(), 0,
                                 static_cast<std::size_t>(rows) * sizeof(std::int64_t),
                                 env.stream.get()),
                 "clear row error names");
  }
  return index;
}

constexpr std::int64_t kPositionMask = (std::int64_t{1} << kRowErrorNameShift) - 1;

// Per row of `raised` (BOOL8): `k << 32` plus the row's position among the
// rows `raised` marks (its row in RowErrorName::rows), where marked.
std::unique_ptr<::cudf::column> named_positions(Env& env, ::cudf::column_view raised,
                                              std::size_t k) {
  auto const counts =
      ::cudf::cast(raised, ::cudf::data_type{::cudf::type_id::INT64}, env.stream, env.mr);
  auto const ordinal = ::cudf::scan(counts->view(),
                                  *::cudf::make_sum_aggregation<::cudf::scan_aggregation>(),
                                  ::cudf::scan_type::INCLUSIVE, ::cudf::null_policy::EXCLUDE,
                                  env.stream, env.mr);
  ::cudf::numeric_scalar<std::int64_t> const base{
      (static_cast<std::int64_t>(k) << kRowErrorNameShift) - 1, true, env.stream, env.mr};
  return ::cudf::binary_operation(ordinal->view(), base, ::cudf::binary_operator::ADD,
                                ::cudf::data_type{::cudf::type_id::INT64}, env.stream, env.mr);
}

// Positional names from owned witnesses, with the captured error as fallback
// for a sink mark that has no witness.
void name_row_errors(Env& env, ::cudf::size_type rows, ::cudf::column_view marks,
                     DeferredRowErrors& deferred, Frame& frame) {
  auto index = unnamed_rows(env, rows);
  auto list = std::make_shared<std::vector<RowErrorName>>();
  auto const name = [&](::cudf::column_view raised, RowErrorName const& error) {
    auto const unnamed = compare_to_zero(env, index->view(), ::cudf::binary_operator::EQUAL);
    auto const named =
        ::cudf::binary_operation(raised, unnamed->view(), ::cudf::binary_operator::LOGICAL_AND,
                               ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream, env.mr);
    if (!any_marked(env, named->view())) return;
    list->push_back(error);
    if (error.rows == nullptr) {
      ::cudf::numeric_scalar<std::int64_t> const k{
          static_cast<std::int64_t>(list->size()) << kRowErrorNameShift, true, env.stream, env.mr};
      index = ::cudf::copy_if_else(k, index->view(), named->view(), env.stream, env.mr);
      return;
    }
    auto const positions = named_positions(env, raised, list->size());
    index = ::cudf::copy_if_else(positions->view(), index->view(), named->view(), env.stream,
                               env.mr);
  };
  for (auto const& entry : deferred.entries) name(entry.marks->view(), entry.name);
  name(marks, RowErrorName{*deferred.first, nullptr, nullptr});
  frame.row_errors = std::move(index);
  frame.row_error_list = std::move(list);
}

// Raises the error `name` gives its row `position`: the deferred item over
// that input row alone, outside row-error mode and enclosing deferrals.
[[noreturn]] void raise_named(Env& env, RowErrorName const& name, std::int64_t position) {
  if (name.rows != nullptr) {
    if (position < 0 || position >= name.rows->rows) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "row-error mark names no input row");
    }
    RowErrorPause const raise{env};
    struct Outside final {
      Env& env;
      DeferredRowErrors* deferred;
      ~Outside() { env.deferred_row_errors = deferred; }
    } const outside{env, std::exchange(env.deferred_row_errors, nullptr)};
    auto const row = static_cast<::cudf::size_type>(position);
    (void)name.evaluate(env, slice_relation(env, *name.rows, row, row + 1));
  }
  throw name.error;
}

// How many rows `marks` (BOOL8 of 0 and 1, no NULLs, one entry per row)
// marks TRUE: one reduction and one host read.
std::int64_t marked_rows(Env& env, ::cudf::column_view marks) {
  if (marks.size() == 0) return 0;
  auto const sum = ::cudf::reduce(marks, *::cudf::make_sum_aggregation<::cudf::reduce_aggregation>(),
                                ::cudf::data_type{::cudf::type_id::INT64}, env.stream, env.mr);
  return static_cast<::cudf::numeric_scalar<std::int64_t> const&>(*sum).value(env.stream);
}

}

Frame defer_row_errors(Env& env, ::cudf::size_type rows, std::function<Frame()> const& step) {
  std::exception_ptr first;
  std::optional<StatusError> error;
  try {
    return step();
  } catch (StatusError const& raised) {
    if (!is_row_error(raised)) throw;
    error = raised;
    first = std::current_exception();
  }
  DeferredRowErrors deferred;
  deferred.first = &*error;
  struct Collect final {
    Env& env;
    DeferredRowErrors* enclosing;
    ~Collect() { env.deferred_row_errors = enclosing; }
  } const collect{env, std::exchange(env.deferred_row_errors, &deferred)};
  return rerun_marking(env, rows, first, step, [&](Frame& frame) {
    if (frame.rows != rows) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "deferred row errors changed the row count");
    }
    name_row_errors(env, rows, row_error_marks(env, rows), deferred, frame);
  });
}

Column deferred_value(Env& env, Frame const& input, RowEvaluation evaluate) {
  auto* const deferred = env.deferred_row_errors;
  if (deferred == nullptr || env.row_errors == nullptr) return evaluate(env, input);
  std::unique_ptr<::cudf::column> marks;
  std::int64_t raised_rows{};
  auto value = [&] {
    RowErrorSink const own{env, input.rows};
    auto out = evaluate(env, input);
    auto const raised = row_error_marks(env, input.rows);
    raised_rows = marked_rows(env, raised);
    if (raised_rows != 0) marks = std::make_unique<::cudf::column>(raised, env.stream, env.mr);
    return out;
  }();
  if (marks == nullptr) return value;
  auto marked = raised_rows == input.rows ? input : filter_relation(env, input, marks->view());
  marked.row_errors = nullptr;
  marked.row_error_list = nullptr;
  auto rows = std::make_shared<Frame const>(own_relation(env, marked, kNone));
  (void)mark_rows(env, marks->view());
  deferred->entries.push_back(
      {std::move(marks), {*deferred->first, std::move(rows), std::move(evaluate)}});
  return value;
}

Column with_column_error(Env& env, Column value, ::cudf::column_view marks, StatusError error) {
  if (!any_marked(env, marks)) return value;
  if (!is_row_error(error) || value.errors != nullptr)
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "known column error contract");
  DeferredRowErrors deferred;
  deferred.first = &error;
  Frame frame;
  name_row_errors(env, marks.size(), marks, deferred, frame);
  value.errors = std::move(frame.row_errors);
  value.error_list = std::move(frame.row_error_list);
  return value;
}

Frame keep_winners(Env& env, Frame kept, bool passes) {
  if (kept.row_errors == nullptr || passes) return kept;
  auto const index = std::exchange(kept.row_errors, nullptr);
  auto const list = std::exchange(kept.row_error_list, nullptr);
  if (list == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "row-error marks without their errors");
  }
  auto const marked = compare_to_zero(env, index->view(), ::cudf::binary_operator::NOT_EQUAL);
  if (!any_marked(env, marked->view())) return kept;
  auto const named = cudf_compat::apply_retention_mask(::cudf::table_view{{index->view()}},
                                                       marked->view(), env.stream, env.mr);
  auto const first = ::cudf::get_element(named->view().column(0), 0, env.stream, env.mr);
  auto const code =
      static_cast<::cudf::numeric_scalar<std::int64_t> const&>(*first).value(env.stream);
  auto const k = code >> kRowErrorNameShift;
  if (k < 1 || static_cast<std::size_t>(k) > list->size()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "row-error mark names no error");
  }
  raise_named(env, (*list)[static_cast<std::size_t>(k) - 1], code & kPositionMask);
}

void concatenate_row_errors(Env& env, std::vector<Frame> const& parts, Frame& result) {
  auto const marked = std::any_of(parts.begin(), parts.end(),
                                  [](Frame const& part) { return part.row_errors != nullptr; });
  if (!marked) return;
  auto list = std::make_shared<std::vector<RowErrorName>>();
  std::vector<std::unique_ptr<::cudf::column>> owned;
  std::vector<::cudf::column_view> indexes;
  for (auto const& part : parts) {
    if (part.row_errors == nullptr) {
      owned.push_back(unnamed_rows(env, part.rows));
      indexes.push_back(owned.back()->view());
      continue;
    }
    auto const offset = static_cast<std::int64_t>(list->size());
    list->insert(list->end(), part.row_error_list->begin(), part.row_error_list->end());
    if (offset == 0) {
      indexes.push_back(part.row_errors->view());
      continue;
    }
    ::cudf::numeric_scalar<std::int64_t> const shift{offset << kRowErrorNameShift, true, env.stream,
                                                    env.mr};
    auto const shifted =
        ::cudf::binary_operation(part.row_errors->view(), shift, ::cudf::binary_operator::ADD,
                               ::cudf::data_type{::cudf::type_id::INT64}, env.stream, env.mr);
    auto const named =
        compare_to_zero(env, part.row_errors->view(), ::cudf::binary_operator::NOT_EQUAL);
    owned.push_back(::cudf::copy_if_else(shifted->view(), part.row_errors->view(), named->view(),
                                       env.stream, env.mr));
    indexes.push_back(owned.back()->view());
  }
  result.row_errors =
      std::shared_ptr<::cudf::column>(::cudf::concatenate(indexes, env.stream, env.mr).release());
  result.row_error_list = std::move(list);
}

void compact_row_errors(Env& env, Frame& frame) {
  struct Channel {
    std::shared_ptr<::cudf::column>* index;
    std::shared_ptr<std::vector<RowErrorName> const>* names;
    std::shared_ptr<std::vector<RowErrorName>> compacted;
    std::unique_ptr<::cudf::column> output;
  };
  struct Witness {
    std::size_t channel, name, offset;
    ::cudf::size_type count;
  };
  std::vector<Channel> channels;
  auto const add = [&](auto& index, auto& names) {
    if (index != nullptr && names != nullptr) channels.push_back({&index, &names, {}, {}});
  };
  add(frame.row_errors, frame.row_error_list);
  for (auto& column : frame.columns) add(column.errors, column.error_list);
  if (channels.empty()) return;
  if (frame.rows == 0) {
    for (auto& channel : channels) {
      channel.index->reset();
      channel.names->reset();
    }
    return;
  }
  auto const rows = static_cast<std::size_t>(frame.rows);
  std::vector<std::int64_t> host, maps;
  auto const bytes_for = [](std::size_t words) {
    std::size_t bytes{};
    if (!checked_mul(words, sizeof(std::int64_t), bytes))
      throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "row-error staging bytes");
    return bytes;
  };
  std::size_t code_words{};
  if (!checked_mul(rows, channels.size(), code_words) || code_words > host.max_size())
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "row-error staging rows");
  host.resize(code_words);
  std::vector<Witness> witnesses;
  rmm::device_buffer downloaded{bytes_for(code_words), env.stream, env.mr};
  rmm::device_buffer uploaded{0, env.stream, env.mr};
  cugeo::geometry::cudf_interop::wait_on_unwind const drain{env.stream};
  for (std::size_t c = 0; c < channels.size(); ++c) {
    require_cuda(cudaMemcpyAsync(static_cast<std::int64_t*>(downloaded.data()) + c * rows,
                                 (*channels[c].index)->view().data<std::int64_t>(),
                                 bytes_for(rows), cudaMemcpyDeviceToDevice,
                                 env.stream.get()),
                 "pack row error names");
  }
  require_cuda(cudaMemcpyAsync(host.data(), downloaded.data(), downloaded.size(),
                               cudaMemcpyDeviceToHost, env.stream.get()), "read row error names");
  require_cuda(cudaStreamSynchronize(env.stream.get()), "read row error names");
  auto retained = false;
  for (std::size_t c = 0; c < channels.size(); ++c) {
    auto& channel = channels[c];
    std::span<std::int64_t> codes{host.data() + c * rows, rows};
    auto const& list = **channel.names;
    // The list's 1-based k -> the positions its rows name, ascending and distinct.
    std::map<std::int64_t, std::vector<std::int64_t>> used;
    for (auto const code : codes) {
      if (code == 0) continue;
      auto const k = code >> kRowErrorNameShift;
      if (k < 1 || static_cast<std::size_t>(k) > list.size()) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "row-error mark names no error");
      }
      used[k].push_back(code & kPositionMask);
    }
    if (used.empty()) continue;
    auto& compacted = channel.compacted;
    compacted = std::make_shared<std::vector<RowErrorName>>();
    std::map<std::int64_t, std::int64_t> renamed;
    for (auto& [k, positions] : used) {
      std::sort(positions.begin(), positions.end());
      positions.erase(std::unique(positions.begin(), positions.end()), positions.end());
      auto name = list[static_cast<std::size_t>(k) - 1];
      if (name.rows != nullptr) {
        if (positions.back() >= name.rows->rows)
          throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "row-error witness position");
        if (positions.size() > maps.max_size() - maps.size())
          throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "row-error witness maps");
        witnesses.push_back({c, compacted->size(), maps.size(),
                             static_cast<::cudf::size_type>(positions.size())});
        maps.insert(maps.end(), positions.begin(), positions.end());
      }
      compacted->push_back(std::move(name));
      renamed[k] = static_cast<std::int64_t>(compacted->size());
    }
    for (auto& code : codes) {
      if (code == 0) continue;
      auto const k = code >> kRowErrorNameShift;
      auto const& positions = used[k];
      auto const position = static_cast<std::int64_t>(
          std::lower_bound(positions.begin(), positions.end(), code & kPositionMask) -
          positions.begin());
      code = (renamed[k] << kRowErrorNameShift) |
             (list[static_cast<std::size_t>(k) - 1].rows != nullptr ? position : 0);
    }
    retained = true;
  }
  if (retained) {
    if (maps.size() > host.max_size() - host.size())
      throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "row-error staging rows");
    host.insert(host.end(), maps.begin(), maps.end());
    uploaded.resize(bytes_for(host.size()), env.stream);
    require_cuda(cudaMemcpyAsync(uploaded.data(), host.data(), uploaded.size(),
                                 cudaMemcpyHostToDevice, env.stream.get()), "write row error names");
    for (auto const& witness : witnesses) {
      auto& name = (*channels[witness.channel].compacted)[witness.name];
      ::cudf::column_view const map{::cudf::data_type{::cudf::type_id::INT64}, witness.count,
          static_cast<std::int64_t const*>(uploaded.data()) + code_words + witness.offset,
          nullptr, 0};
      name.rows = std::make_shared<Frame const>(
          own_relation(env, gather_relation(env, *name.rows, map), kNone));
    }
    for (std::size_t c = 0; c < channels.size(); ++c) {
      auto& channel = channels[c];
      if (channel.compacted == nullptr) continue;
      channel.output = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::INT64}, frame.rows,
                                                 ::cudf::mask_state::UNALLOCATED, env.stream, env.mr);
      require_cuda(cudaMemcpyAsync(channel.output->mutable_view().head(),
                                   static_cast<std::int64_t const*>(uploaded.data()) + c * rows,
                                   bytes_for(rows), cudaMemcpyDeviceToDevice, env.stream.get()),
                   "unpack row error names");
    }
    require_cuda(cudaStreamSynchronize(env.stream.get()), "write row error names");
  }
  for (auto& channel : channels) {
    *channel.index = std::move(channel.output);
    *channel.names = std::move(channel.compacted);
  }
}

// At least one byte: Env::row_errors is null outside row-error mode, and a
// frame of no rows is in it too.
RowErrorSink::RowErrorSink(Env& env, ::cudf::size_type rows)
    : env_(env),
      enclosing_(env.row_errors),
      marks_(::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::BOOL8}, std::max(rows, 1),
                                       ::cudf::mask_state::UNALLOCATED, env.stream, env.mr)) {
  require_cuda(cudaMemsetAsync(marks_->mutable_view().head(), 0,
                               static_cast<std::size_t>(marks_->size()), env.stream.get()),
               "clear row errors");
  env.row_errors = marks_->mutable_view().head<std::uint8_t>();
}

RowErrorSink::~RowErrorSink() { env_.row_errors = enclosing_; }

RowErrorPause::RowErrorPause(Env& env) noexcept : env_(env), enclosing_(env.row_errors) {
  env.row_errors = nullptr;
}

RowErrorPause::~RowErrorPause() { env_.row_errors = enclosing_; }

::cudf::column_view row_error_marks(Env const& env, ::cudf::size_type rows) {
  if (env.row_errors == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "row errors outside row-error mode");
  }
  return ::cudf::column_view{::cudf::data_type{::cudf::type_id::BOOL8}, rows, env.row_errors, nullptr,
                           0};
}

namespace {

std::unique_ptr<::cudf::column> unmarked(Env& env, ::cudf::size_type rows) {
  return ::cudf::unary_operation(row_error_marks(env, rows), ::cudf::unary_operator::NOT, env.stream,
                               env.mr);
}

// `keep` AND NOT `marks` (both BOOL8 over the same rows).
std::unique_ptr<::cudf::column> keep_unmarked(Env& env, ::cudf::column_view keep,
                                            ::cudf::column_view marks) {
  auto const clean = ::cudf::unary_operation(marks, ::cudf::unary_operator::NOT, env.stream, env.mr);
  return ::cudf::binary_operation(keep, clean->view(), ::cudf::binary_operator::NULL_LOGICAL_AND,
                                ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream, env.mr);
}

}

std::unique_ptr<::cudf::column> without_row_errors(Env& env, ::cudf::column_view keep) {
  return keep_unmarked(env, keep, row_error_marks(env, keep.size()));
}

bool nulls_only_on_marked_rows(Env& env, ::cudf::column_view value) {
  if (value.null_count() == 0) return true;
  if (env.row_errors == nullptr) return false;
  auto const nulls = ::cudf::is_null(value, env.stream, env.mr);
  return !any_marked(env, without_row_errors(env, nulls->view())->view());
}

Column null_row_errors(Env& env, Column value, ::cudf::size_type rows) {
  if (value.kind != Column::Kind::kValue || value.lazy != nullptr || value.view.size() != rows ||
      rows == 0) {
    return value;
  }
  auto const clean = unmarked(env, rows);
  auto [valid, invalid] = ::cudf::bools_to_mask(clean->view(), env.stream, env.mr);
  ::cudf::column_view const marked{clean->type(), rows, clean->view().head(),
                                 static_cast<::cudf::bitmask_type const*>(valid->data()), invalid};
  auto [mask, nulls] =
      ::cudf::bitmask_and(::cudf::table_view{{value.view, marked}}, env.stream, env.mr);
  auto owned = std::make_shared<::cudf::column>(value.view, env.stream, env.mr);
  owned->set_null_mask(std::move(mask), nulls);
  Column result;
  result.kind = Column::Kind::kValue;
  result.owned = std::move(owned);
  result.view = result.owned->view();
  return result;
}

void mark_every_row(Env& env, ::cudf::size_type rows) {
  (void)row_error_marks(env, rows);
  require_cuda(cudaMemsetAsync(env.row_errors, 1, static_cast<std::size_t>(rows),
                               env.stream.get()),
               "mark row errors");
}

bool mark_rows(Env& env, ::cudf::column_view marks) {
  (void)row_error_marks(env, marks.size());
  if (!any_marked(env, marks)) return false;
  add_row_marks(env, marks);
  return true;
}

void add_row_marks(Env& env, ::cudf::column_view marks) {
  auto const rows = marks.size();
  auto const sink = row_error_marks(env, rows);
  auto const marked =
      ::cudf::binary_operation(sink, marks, ::cudf::binary_operator::LOGICAL_OR,
                             ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream, env.mr);
  require_cuda(cudaMemcpyAsync(env.row_errors, marked->view().head(),
                               static_cast<std::size_t>(rows), cudaMemcpyDeviceToDevice,
                               env.stream.get()),
               "mark row errors");
}

void spread_row_errors(Env& env, ::cudf::column_view marks, ::cudf::column_view selected,
                       std::uint8_t* frame_marks) {
  auto const rows = selected.size();
  auto const positions = row_positions(env, rows);
  auto const map = cudf_compat::apply_retention_mask(::cudf::table_view{{positions->view()}},
                                                     selected, env.stream, env.mr);
  ::cudf::column_view const target{::cudf::data_type{::cudf::type_id::BOOL8}, rows, frame_marks,
                                 nullptr, 0};
  auto spread = ::cudf::scatter(::cudf::table_view{{marks}}, map->view().column(0),
                              ::cudf::table_view{{target}}, env.stream, env.mr);
  require_cuda(cudaMemcpyAsync(frame_marks, spread->view().column(0).head(),
                               static_cast<std::size_t>(rows), cudaMemcpyDeviceToDevice,
                               env.stream.get()),
               "spread row errors");
}

}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns accumulating and merging the generic AGGREGATE state (see
// stage_aggregate.hpp): each frame's per-group states, their exact merge into
// the running state, the exact Float64 side tables and the ORDERED fold into
// the carried state (stage_ordered_groups.hpp).
// Does not own finalization (stage_aggregate_finish.cpp) or the key merge of
// partial states (stage_key_merge.cpp).

#include "stage_plan/stage_aggregate.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "cudf_compat.hpp"
#include "device_memory_router.hpp"
#include "exact_aggregate_arithmetic.hpp"
#include "grouped_spatial_average_kernels.hpp"
#include "stage_plan/stage_device_columns.hpp"
#include "stage_plan/stage_exact_float8.hpp"
#include "stage_plan/stage_exact_sums.hpp"
#include "stage_plan/stage_keyless_reductions.hpp"
#include "stage_plan/stage_fused.hpp"
#include "stage_plan/stage_ordered_float8.hpp"
#include "stage_plan/stage_runtime.hpp"
#include "stage_plan/stage_row_errors.hpp"
#include "stage_plan/stage_geometry_aggregate.hpp"
#include "stage_plan/stage_hull_span.hpp"
#include "stage_plan/stage_hull_members_rule.hpp"
#include "stage_plan/stage_hull_vertices.hpp"
#include "stage_plan/stage_values_internal.hpp"

#include <cudf/aggregation.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/groupby.hpp>
#include <cudf/hashing.hpp>
#include <cudf/reduction.hpp>
#include <cudf/replace.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/sorting.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/strings/utilities.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/error.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <utility>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

using ColumnPtr = std::unique_ptr<::cudf::column>;

struct ReclaimSuffix final {
  std::optional<std::size_t>& slot;
  std::optional<std::size_t> saved;
  ReclaimSuffix(std::optional<std::size_t>& value, std::size_t from)
      : slot(value), saved(std::exchange(value, from)) {}
  ~ReclaimSuffix() { slot = saved; }
};

::cudf::column_view as_int64(::cudf::column_view view) {
  return {::cudf::data_type{::cudf::type_id::INT64}, view.size(), view.head<void>(),
          view.null_mask(), view.null_count(), view.offset()};
}

bool exact_sum(ValueType const& argument) {
  return argument.logical == CUGEO_GEOMETRY_CUDF_TYPE_INT32 || argument.logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64 ||
         argument.logical == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL || argument.logical == CUGEO_GEOMETRY_CUDF_TYPE_DURATION;
}

// The libcudf scale of an exact SUM state over `argument`: 0, or a Decimal's
// own scale, which its column carries.
std::int32_t summand_scale(::cudf::column_view argument, ValueType const& type) {
  if (type.logical != CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL) return 0;
  auto const scale = -static_cast<std::int32_t>(type.scale);
  if (argument.type().scale() != scale) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "exact aggregate summand scale");
  }
  return scale;
}

// Where a frame's state column comes from among its group-by results: one
// result as it is, an INT64 SUM widened to DECIMAL128, or the INT64 SUMs of
// two limbs (sum_limbs) combined to DECIMAL128 (limb_total).
struct Source final {
  enum class Form : std::uint8_t { kResult, kWidened, kLimbs };
  Form form;
  std::int32_t scale{};
};

// PostgreSQL timestamp_mi day field: trunc(d / 86400 s), as INT64. Its
// magnitude is below 2^27, so a group's INT64 SUM of it over a frame's rows
// is exact.
ColumnPtr whole_days(Env& env, ::cudf::column_view duration) {
  auto const day = env.valid_scalar(::cudf::data_type{::cudf::type_id::INT64}, kMicrosecondsPerDay);
  return binary_with_scalar(env, as_int64(duration), *day, false, ::cudf::binary_operator::DIV,
                            ::cudf::data_type{::cudf::type_id::INT64});
}

ColumnPtr zero_nulls(Env& env, ColumnPtr column) {
  if (!column->nullable() || column->null_count() == 0) return column;
  std::shared_ptr<::cudf::scalar> zero;
  auto const type = column->type();
  switch (type.id()) {
    case ::cudf::type_id::INT64:
    case ::cudf::type_id::FLOAT64:
    case ::cudf::type_id::DECIMAL128:
      zero = env.valid_scalar(type, 0);
      break;
    default:
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "aggregate state zero");
  }
  return ::cudf::replace_nulls(column->view(), *zero, env.stream, env.mr);
}

std::unique_ptr<::cudf::groupby_aggregation> merge_aggregation(
    std::uint8_t merge) {
  switch (merge) {
    case 0: return ::cudf::make_sum_aggregation<::cudf::groupby_aggregation>();
    case 1: return ::cudf::make_min_aggregation<::cudf::groupby_aggregation>();
    case 2: return ::cudf::make_max_aggregation<::cudf::groupby_aggregation>();
    default: throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "aggregate state merge");
  }
}

// A keyless aggregate's one group over `rows` input rows: the INT32 key 0 and
// one column of one row per request, as a hash group-by over a constant key
// gives them. COUNT(*) is `rows` and COUNT(x) the non-NULL rows of x, both
// known on the host. SUM request i is valid_sum into `sum_types[i]` (its
// values' type where that is EMPTY or absent), never NULL, as zero_nulls
// leaves the group-by's. MIN and MAX are
// in the values' type, NULL when no value is non-NULL (known from the null
// count): valid_extreme or, for text, text_extremes (all text states
// together) on the device, or a libcudf reduction for Float64.
std::vector<ColumnPtr> keyless_group(
    Env& env, ::cudf::size_type rows,
    std::vector<::cudf::groupby::aggregation_request> const& requests,
    std::vector<::cudf::data_type> const& sum_types = {}) {
  auto const count = [&](::cudf::size_type n) {
    return constant_column(::cudf::data_type{::cudf::type_id::INT64}, static_cast<std::uint64_t>(n),
                           1, env.stream, env.mr);
  };
  std::vector<ColumnPtr> columns;
  columns.reserve(requests.size() + 1);
  columns.push_back(
      constant_column(::cudf::data_type{::cudf::type_id::INT32}, 0, 1, env.stream, env.mr));
  std::vector<std::size_t> text_slots;
  std::vector<::cudf::column_view> texts;
  std::vector<bool> text_maximum;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    auto const& request = requests[i];
    auto const kind = request.aggregations.front()->kind;
    auto const values = request.values;
    switch (kind) {
      case ::cudf::aggregation::COUNT_ALL:
        columns.push_back(count(rows));
        continue;
      case ::cudf::aggregation::COUNT_VALID:
        columns.push_back(count(values.size() - values.null_count()));
        continue;
      case ::cudf::aggregation::SUM:
        columns.push_back(valid_sum(
            values,
            i < sum_types.size() && sum_types[i].id() != ::cudf::type_id::EMPTY ? sum_types[i]
                                                                               : values.type(),
            env.stream, env.mr));
        continue;
      case ::cudf::aggregation::MIN:
      case ::cudf::aggregation::MAX: {
        if (values.null_count() == values.size()) {
          columns.push_back(values_internal::all_null_column(env, values.type(), 1));
          continue;
        }
        auto const maximum = kind == ::cudf::aggregation::MAX;
        auto column = valid_extreme(values, maximum, env.stream, env.mr);
        if (column == nullptr && values.type().id() == ::cudf::type_id::STRING) {
          text_slots.push_back(columns.size());
          texts.push_back(values);
          text_maximum.push_back(maximum);
        } else if (column == nullptr) {
          auto const reduction = maximum
                                     ? ::cudf::make_max_aggregation<::cudf::reduce_aggregation>()
                                     : ::cudf::make_min_aggregation<::cudf::reduce_aggregation>();
          auto const value = ::cudf::reduce(values, *reduction, values.type(), env.stream, env.mr);
          column = broadcast_scalar(*value, true, 1, env.stream, env.mr);
          if (column == nullptr) {
            column = ::cudf::make_column_from_scalar(*value, 1, env.stream, env.mr);
          }
        }
        columns.push_back(std::move(column));
        continue;
      }
      default:
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "keyless aggregate reduction");
    }
  }
  if (!texts.empty()) {
    auto extremes = text_extremes(texts, text_maximum, env.stream, env.mr);
    for (std::size_t j = 0; j < extremes.size(); ++j) {
      columns[text_slots[j]] = std::move(extremes[j]);
    }
  }
  return columns;
}

}

namespace {

// Device bytes a finish batch needs per stored byte: the rows taken, their
// merge (the hash groupby) and the finalized columns.
constexpr std::uint64_t kFinishWorking = 4;

bool profile_enabled() noexcept {
  auto const* value = std::getenv("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE");
  return value != nullptr && value[0] == '1' && value[1] == '\0';
}

// The aggregate's profile line (CUGEO_GEOMETRY_CUDF_QUERY_PROFILE=1): `rows` accumulated,
// the spool counters (Env::Hulls), its merging spools' among them, and
// `result_rows` handed on.
void print_finish_profile(Env& env, std::uint64_t rows,
                          std::chrono::steady_clock::time_point started, int result_rows) {
  if (!profile_enabled()) return;
  settle_hull_spans(env);
  auto const& hull = env.hull;
  auto const ms = [](std::uint64_t ns) { return static_cast<double>(ns) / 1e6; };
  std::fprintf(stderr,
               "{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"aggregate\",\"rows\":%llu,"
               "\"finish_ms\":%.3f,\"partition_bits\":%llu,\"spilled_rows\":%llu,"
               "\"spilled_bytes\":%llu,\"finish_ranges\":%llu,\"finish_narrowings\":%llu,"
               "\"parted_finishes\":%llu,\"splits\":%llu,"
               "\"abandoned_reductions\":%llu,\"room_retries\":%llu,\"group_splits\":%llu,"
               "\"area_splits\":%llu,\"failed_spills\":%llu,\"merge_batched_reductions\":%llu,"
               "\"merge_reduction_batches\":%llu,\"merge_skipped_reductions\":%llu,"
               "\"merge_max_reduced_bytes\":%llu,\"label_mapped\":%llu,"
               "\"label_lookups\":%llu,\"label_tuples\":%llu,\"label_indexed\":%llu,"
               "\"label_levels_built\":%llu,\"label_host_reads\":%llu,"
               "\"label_unresident\":%llu,"
               "\"fold_ms\":%.3f,\"route_ms\":%.3f,\"relieve_ms\":%.3f,\"reduce_ms\":%.3f,"
               "\"split_ms\":%.3f,\"spill_ms\":%.3f,\"read_ms\":%.3f,\"read_bytes\":%llu,"
               "\"result_rows\":%d}\n",
               static_cast<unsigned long long>(rows),
               std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                         started)
                   .count(),
               static_cast<unsigned long long>(hull.partition_bits),
               static_cast<unsigned long long>(hull.spilled_rows),
               static_cast<unsigned long long>(hull.spilled_bytes),
               static_cast<unsigned long long>(hull.finish_ranges),
               static_cast<unsigned long long>(hull.finish_narrowings),
               static_cast<unsigned long long>(hull.parted_finishes),
               static_cast<unsigned long long>(hull.splits),
               static_cast<unsigned long long>(hull.abandoned_reductions),
               static_cast<unsigned long long>(hull.room_retries),
               static_cast<unsigned long long>(hull.group_splits),
               static_cast<unsigned long long>(hull.area_splits),
               static_cast<unsigned long long>(hull.failed_spills),
               static_cast<unsigned long long>(hull.merge_batched_reductions),
               static_cast<unsigned long long>(hull.merge_reduction_batches),
               static_cast<unsigned long long>(hull.merge_skipped_reductions),
               static_cast<unsigned long long>(hull.merge_max_reduced_bytes),
               static_cast<unsigned long long>(hull.label_mapped),
               static_cast<unsigned long long>(hull.label_lookups),
               static_cast<unsigned long long>(hull.label_tuples),
               static_cast<unsigned long long>(hull.label_indexed),
               static_cast<unsigned long long>(hull.label_levels_built),
               static_cast<unsigned long long>(hull.label_host_reads),
               static_cast<unsigned long long>(hull.label_unresident), ms(hull.fold_ns),
               ms(hull.route_ns), ms(hull.relieve_ns), ms(hull.reduce_ns), ms(hull.split_ns),
               ms(hull.spill_ns), ms(hull.read_ns),
               static_cast<unsigned long long>(hull.read_bytes), result_rows);
  std::fflush(stderr);
}

}

void injected_aggregate_step_failure() {
  auto* hooks = stage_runtime_test_hooks();
  if (hooks == nullptr) return;
  ++hooks->aggregate_steps;
  auto const fail = [&] {
    if (hooks->aggregate_fail_limit) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "injected aggregate step failure");
    }
    throw rmm::out_of_memory{"injected aggregate step failure"};
  };
  if (hooks->aggregate_fail_from != 0 && hooks->aggregate_steps >= hooks->aggregate_fail_from) {
    fail();
  }
  if (hooks->aggregate_fail_steps == 0) return;
  --hooks->aggregate_fail_steps;
  fail();
}

namespace {

// Seeds the part hash (SpoolSet::Step::part_bits) apart from the spools'
// (::cudf::DEFAULT_HASH_SEED).
constexpr std::uint32_t kPartSeed = 0x9e3779b9U;

// The rows of a table by part: a row's part is the low `bits` bits of the
// murmurhash3 of its first `keys` columns under kPartSeed. `rows` holds the
// row indices sorted by part (stably, so a part keeps the table's order),
// `parts` the parts that hold a row, ascending, and `starts` where each of
// their rows begin in `rows`, then the row count.
struct PartOrder final {
  std::unique_ptr<::cudf::column> rows;
  std::vector<std::uint32_t> parts;
  std::vector<::cudf::size_type> starts{0};
};

// The PartOrder of `table`, hashed and sorted once: one host read of the
// parts present and their starts. An empty take (no columns) or an empty
// table has no part.
PartOrder part_order(Env& env, ::cudf::table_view table, ::cudf::size_type keys, std::uint32_t bits) {
  PartOrder order;
  if (table.num_columns() == 0 || table.num_rows() == 0) return order;
  std::vector<::cudf::size_type> key_columns(static_cast<std::size_t>(keys));
  std::iota(key_columns.begin(), key_columns.end(), 0);
  auto const hashes =
      ::cudf::hashing::murmurhash3_x86_32(table.select(key_columns), kPartSeed, env.stream, env.mr);
  auto const type = ::cudf::data_type{::cudf::type_id::UINT32};
  ::cudf::numeric_scalar<std::uint32_t> const mask{
      static_cast<std::uint32_t>((std::uint64_t{1} << bits) - 1), true, env.stream, env.mr};
  auto const parts = ::cudf::binary_operation(hashes->view(), mask,
                                            ::cudf::binary_operator::BITWISE_AND, type, env.stream,
                                            env.mr);
  auto const indices = ::cudf::sequence(
      table.num_rows(), ::cudf::numeric_scalar<::cudf::size_type>(0, true, env.stream), env.stream,
      env.mr);
  auto sorted = ::cudf::stable_sort_by_key(::cudf::table_view{{indices->view(), parts->view()}},
                                         ::cudf::table_view{{parts->view()}}, {}, {}, env.stream,
                                         env.mr)
                    ->release();
  auto const sorted_parts = ::cudf::table_view{{sorted[1]->view()}};
  auto const present = ::cudf::unique(sorted_parts, {0}, ::cudf::duplicate_keep_option::KEEP_FIRST,
                                    ::cudf::null_equality::EQUAL, env.stream, env.mr);
  auto const at = cudf_compat::ascending_lower_bound(sorted_parts, present->view(),
                                                     ::cudf::null_order::AFTER, env.stream, env.mr);
  auto const count = static_cast<std::size_t>(present->num_rows());
  order.parts.resize(count);
  order.starts.resize(count + 1);
  require_cuda(cudaMemcpyAsync(order.parts.data(), present->get_column(0).view().head(),
                               count * sizeof(std::uint32_t), cudaMemcpyDeviceToHost,
                               env.stream.get()),
               "finish part order");
  require_cuda(cudaMemcpyAsync(order.starts.data(), at->view().head(),
                               count * sizeof(::cudf::size_type), cudaMemcpyDeviceToHost,
                               env.stream.get()),
               "finish part order");
  require_cuda(cudaStreamSynchronize(env.stream.get()), "finish part order");
  order.starts[count] = table.num_rows();
  order.rows = std::move(sorted[0]);
  return order;
}

// The rows of `table` in `part` of its `order`, in the table's order; an
// empty table for an empty take (no columns).
std::unique_ptr<::cudf::table> part_rows(Env& env, ::cudf::table_view table, PartOrder const& order,
                                       std::uint32_t part) {
  if (table.num_columns() == 0) return std::make_unique<::cudf::table>();
  auto const at = std::lower_bound(order.parts.begin(), order.parts.end(), part);
  if (at == order.parts.end() || *at != part) return ::cudf::empty_like(table);
  auto const i = static_cast<std::size_t>(at - order.parts.begin());
  auto const map = ::cudf::slice(order.rows->view(), {order.starts[i], order.starts[i + 1]})[0];
  return ::cudf::gather(table, map, ::cudf::out_of_bounds_policy::DONT_CHECK, env.stream, env.mr);
}

// The groups among `rows`: the distinct values of its first `keys` columns,
// equal as the merge's grouping compares them; 0 for an empty take (no
// columns), and none when counting them runs out of device memory.
std::optional<std::uint64_t> key_groups(Env& env, ::cudf::table_view rows, ::cudf::size_type keys) {
  if (rows.num_columns() < keys || rows.num_rows() == 0) return 0;
  std::vector<::cudf::size_type> key_columns(static_cast<std::size_t>(keys));
  std::iota(key_columns.begin(), key_columns.end(), 0);
  try {
    auto const distinct = ::cudf::distinct(rows.select(key_columns), key_columns,
                                         ::cudf::duplicate_keep_option::KEEP_ANY,
                                         ::cudf::null_equality::EQUAL, ::cudf::nan_equality::ALL_EQUAL,
                                         env.stream, env.mr);
    return static_cast<std::uint64_t>(distinct->num_rows());
  } catch (rmm::out_of_memory const&) {
    return std::nullopt;
  }
}

// The test hooks' injected out-of-memory in a finish step of at least
// StageRuntimeTestHooks::aggregate_finish_groups groups among `rows`.
void injected_finish_failure(Env& env, ::cudf::table_view rows, ::cudf::size_type keys) {
  auto const* hooks = stage_runtime_test_hooks();
  if (hooks == nullptr || hooks->aggregate_finish_groups == 0) return;
  auto const groups = keys == 0 ? 1 : key_groups(env, rows, keys).value_or(0);
  if (groups < hooks->aggregate_finish_groups) return;
  if (hooks->aggregate_fail_limit) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "injected aggregate finish failure");
  }
  throw rmm::out_of_memory{"injected aggregate finish failure"};
}

// The spatial SDK's refusal past its capacity (with_room's other trigger).
bool out_of_memory(StatusError const& error) noexcept {
  return error.status() == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
}

std::unique_ptr<::cudf::table> regrouped(Env& env, ::cudf::table_view rows, ::cudf::size_type keys,
                                       std::vector<::cudf::groupby::aggregation_request> requests,
                                       bool stateless) {
  std::vector<::cudf::column_view> key_views;
  for (::cudf::size_type i = 0; i < keys; ++i) key_views.push_back(rows.column(i));
  if (stateless) {
    // The groups come from the keys alone.
    requests.resize(1);
    requests.front().values = key_views.front();
    requests.front().aggregations.push_back(
        ::cudf::make_count_aggregation<::cudf::groupby_aggregation>(::cudf::null_policy::INCLUDE));
  }
  ::cudf::groupby::groupby grouping{::cudf::table_view{key_views}, ::cudf::null_policy::INCLUDE};
  auto [group_keys, results] = grouping.aggregate(requests, env.stream, env.mr);
  auto columns = group_keys->release();
  if (!stateless) {
    for (auto& result : results) columns.push_back(std::move(result.results.front()));
  }
  return std::make_unique<::cudf::table>(std::move(columns));
}

// The rows of ranges [first, last) of each of `spools`, the first merged to
// one row per merge key and owned. Unless keep() is called, every spool gets
// its rows back, last spool first, also when taking them fails.
class TakenSpools final {
 public:
  TakenSpools(Env& env, std::vector<MergingSpool*> spools, std::size_t first, std::size_t last,
              KeyedSpool::Batch batch)
      : spools_(std::move(spools)) {
    taken_.reserve(spools_.size());
    try {
      for (std::size_t i = 0; i < spools_.size(); ++i) {
        taken_.push_back(spools_[i]->finish(env, first, last, batch, i == 0));
      }
      taken_.front().own(env);
    } catch (...) {
      give_back();
      throw;
    }
  }
  ~TakenSpools() {
    if (!kept_) give_back();
  }
  TakenSpools(TakenSpools const&) = delete;
  TakenSpools& operator=(TakenSpools const&) = delete;

  [[nodiscard]] MergingSpool::Finished& front() noexcept { return taken_.front(); }
  // The rows of every spool after the first.
  [[nodiscard]] std::vector<::cudf::table_view> rest() const {
    std::vector<::cudf::table_view> views;
    for (std::size_t i = 1; i < taken_.size(); ++i) views.push_back(taken_[i].view());
    return views;
  }
  void keep() noexcept { kept_ = true; }

 private:
  void give_back() noexcept {
    for (std::size_t i = taken_.size(); i-- > 0;) spools_[i]->restore(std::move(taken_[i]));
  }

  std::vector<MergingSpool*> spools_;
  std::vector<MergingSpool::Finished> taken_;
  bool kept_{};
};

}

Frame concatenate_parts(Env& env, std::vector<Frame>& parts) {
  if (parts.size() == 1) {
    auto result = std::move(parts.front());
    parts.clear();
    if (result.row_ids == nullptr) {
      result.row_ids = dense_row_ids(env, 0, result.rows);
      result.dense_first = 0;
    }
    return result;
  }
  if (auto* hooks = stage_runtime_test_hooks();
      hooks != nullptr && hooks->finish_concat_failures != 0) {
    --hooks->finish_concat_failures;
    throw rmm::out_of_memory{"injected finish concatenation failure"};
  }
  auto const values = std::all_of(parts.begin(), parts.end(), [&](Frame const& part) {
    return part.lineage.empty() && part.row_errors == nullptr &&
           part.columns.size() == parts.front().columns.size() &&
           std::all_of(part.columns.begin(), part.columns.end(), [](Column const& column) {
             return column.kind == Column::Kind::kValue;
           });
  });
  Frame result;
  if (!values) {
    for (auto& part : parts) {
      if (part.row_ids == nullptr) part.row_ids = dense_row_ids(env, 0, part.rows);
    }
    result = concatenate(env, parts, CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED);
  } else {
    for (auto const& part : parts) {
      if (part.rows > frame_row_bound() - result.rows) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED, "stage frame concatenation rows");
      }
      result.rows += part.rows;
    }
    for (auto& part : parts) part.row_ids.reset();
    for (std::size_t c = 0; c < parts.front().columns.size(); ++c) {
      std::vector<Column> held;
      std::vector<::cudf::column_view> views;
      for (auto const& part : parts) {
        held.push_back(resolved(env, part.columns[c]));
        views.push_back(held.back().view);
      }
      Column column;
      column.owned = std::shared_ptr<::cudf::column>(
          ::cudf::concatenate(views, env.stream, env.mr).release());
      column.view = column.owned->view();
      for (auto& part : parts) part.columns[c] = Column{};
      result.columns.push_back(std::move(column));
    }
  }
  parts.clear();
  result.row_ids = dense_row_ids(env, 0, result.rows);
  result.dense_first = 0;
  return result;
}

AggregateState::AggregateState(StagePlan const& plan, std::size_t relation,
                               std::vector<bool> const& labelled)
    : plan_(plan), relation_(relation), own_({}, kFinishWorking) {
  auto const& value = plan.relations()[relation];
  keyless_ = value.item_count == 0;
  auto const implementation = plan.stages()[value.stage].implementation;
  // Which collections keep only their hull candidates: the generic
  // AGGREGATE's under its hull-members strategy; a fused stage's wherever
  // every read is an ST_ConvexHull of it.
  std::vector<bool> hull_reduced(value.aggregate_count, false);
  if (implementation != CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE) {
    for (std::size_t i = 0; i < value.aggregate_count; ++i) {
      hull_reduced[i] = plan.aggregates()[value.first_aggregate + i].collect_hull;
    }
  } else if (plan.strategy(value.stage).strategy == Strategy::kHullMembers) {
    hull_reduced = hull_member_collects(plan, value.stage).reduced;
  }
  using Merge = StateColumn::Merge;
  auto const any_ordered = [&] {
    for (std::size_t i = 0; i < value.aggregate_count; ++i) {
      if (plan.aggregates()[value.first_aggregate + i].ordered) return true;
    }
    return false;
  }();
  labelled_.assign(value.item_count, false);
  std::vector<::cudf::data_type> label_types;
  for (std::size_t i = 0; i < labelled.size() && i < value.item_count && !any_ordered; ++i) {
    auto const& type = plan.expressions()[plan.items()[value.first_item + i]].type;
    if (!labelled[i] || type.logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 ||
        type.logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC) {
      continue;
    }
    labelled_[i] = true;
    label_types.push_back(physical_type(type));
  }
  if (!label_types.empty()) dictionary_ = std::make_unique<KeyDictionary>(label_types);
  auto const add_side = [&](std::uint8_t merge) {
    auto const slot = side_merge_.size();
    side_merge_.push_back(merge);
    side_held_.push_back(false);
    side_labels_.emplace_back();
    return slot;
  };
  auto const add_exact = [&](std::size_t aggregate, std::uint8_t merge) {
    exact_slot_.resize(aggregate + 1, kNoExact);
    exact_slot_[aggregate] = add_side(merge);
  };
  std::size_t ordered_aggregates = 0;
  for (std::size_t i = 0; i < value.aggregate_count; ++i) {
    auto const& spec = plan.aggregates()[value.first_aggregate + i];
    first_state_.push_back(states_.size());
    switch (spec.kind) {
      case AggregateKind::kCountRows:
      case AggregateKind::kCountValid:
        states_.push_back({Merge::kSum, true});
        break;
      case AggregateKind::kSum:
      case AggregateKind::kAverage:
        if (spec.ordered) {
          ordered_ = true;
          ordered_slot_.resize(i + 1, kNoExact);
          ordered_slot_[i] = ordered_aggregates++;
          for (int column = 0; column < 3; ++column) states_.push_back({Merge::kCarry});
          break;
        }
        if (spec.argument.logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 ||
            spec.argument.logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC) {
          states_.push_back({Merge::kSum, true});  // count; the sum is exact_[slot]
          add_exact(i, 0);
          break;
        }
        states_.push_back({Merge::kSum});  // sum (of the low parts when wide)
        if (wide_decimal(spec.argument)) states_.push_back({Merge::kSum});  // high parts
        states_.push_back({Merge::kSum, true});  // count
        if (spec.kind == AggregateKind::kAverage &&
            spec.argument.logical == CUGEO_GEOMETRY_CUDF_TYPE_DURATION) {
          states_.push_back({Merge::kSum});  // whole days
        }
        break;
      case AggregateKind::kMin:
      case AggregateKind::kMax: {
        auto const maximum = spec.kind == AggregateKind::kMax;
        if (spec.argument.logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC) {
          add_exact(i, maximum ? 2 : 1);  // the extreme is exact_[slot] only
          break;
        }
        states_.push_back({maximum ? Merge::kMax : Merge::kMin});
        break;
      }
      case AggregateKind::kCollect:
        add_exact(i, hull_reduced[i] ? kHull : kKeep);
        if (hull_reduced[i]) {
          complete_slot_.resize(i + 1, kNoExact);
          complete_slot_[i] = add_side(kKeep);
        }
        if (spec.collect_planar) {
          states_.push_back({Merge::kMin});
          states_.push_back({Merge::kMax});
        }
        if (!spec.collect_bounds) {
          break;
        }
        // The box, then the members' SRIDs by MAX and by MIN.
        for (auto const merge :
             {Merge::kMin, Merge::kMin, Merge::kMax, Merge::kMax, Merge::kMax, Merge::kMin}) {
          states_.push_back({merge});
        }
        break;
      case AggregateKind::kUnion:
        add_exact(i, kKeep);  // the members are exact_[slot] only
        break;
    }
  }
  exact_slot_.resize(value.aggregate_count, kNoExact);
  complete_slot_.resize(value.aggregate_count, kNoExact);
  ordered_slot_.resize(value.aggregate_count, kNoExact);
  families_.resize(value.aggregate_count);
  key_scale_.assign(keyless_ ? 0 : value.item_count, kNoExact);
  for (std::size_t i = 0; i < key_scale_.size(); ++i) {
    if (plan.expressions()[plan.items()[value.first_item + i]].type.logical ==
        CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC) {
      key_scale_[i] = states_.size();
      states_.push_back({Merge::kMax});
    }
  }
  if (ordered_) carried_.emplace(ordered_aggregates);
  auto spools = make_spools(state_keys());
  swap_spools(spools);
}

AggregateState::Spools AggregateState::make_spools(std::size_t keys) {
  Spools out{std::make_unique<MergingSpool>(
                 keys, [this](Env& env, ::cudf::table_view rows) { return merged(env, rows); },
                 true),
             {},
             SpoolSet({}, kFinishWorking)};
  for (std::size_t slot = 0; slot < side_merge_.size(); ++slot) {
    out.exact.push_back(std::make_unique<MergingSpool>(
        keys,
        [this, slot](Env& env, ::cudf::table_view rows) { return merged_digits(env, slot, rows); },
        false, side_merge_[slot] == kHull));
  }
  std::vector<KeyedSpool*> spools;
  if (!ordered_) {
    spools.push_back(&out.groups->spool());
    for (auto& side : out.exact) spools.push_back(&side->spool());
  }
  out.set = SpoolSet(std::move(spools), kFinishWorking,
                     [this](Env& env, std::size_t first, std::size_t last) {
                       reduce_ranges(env, first, last);
                     });
  return out;
}

void AggregateState::swap_spools(Spools& spools) noexcept {
  std::swap(groups_, spools.groups);
  std::swap(exact_, spools.exact);
  std::swap(own_, spools.set);
}

std::vector<KeyedSpool*> AggregateState::spools() {
  std::vector<KeyedSpool*> out;
  if (ordered_) return out;
  out.push_back(&groups_->spool());
  for (auto& side : exact_) out.push_back(&side->spool());
  return out;
}

std::vector<MergingSpool*> AggregateState::merging_spools() const {
  std::vector<MergingSpool*> out{groups_.get()};
  for (auto const& side : exact_) out.push_back(side.get());
  return out;
}

std::vector<MergingSpool*> AggregateState::merged_sides() const {
  std::vector<MergingSpool*> out;
  for (std::size_t slot = 0; slot < exact_.size(); ++slot) {
    if (side_merge_[slot] != kKeep) out.push_back(exact_[slot].get());
  }
  return out;
}

std::uint64_t AggregateState::side_rows() const noexcept {
  std::uint64_t rows = 0;
  for (auto const& side : exact_) rows += side->spool().rows();
  return rows;
}

void AggregateState::reduce_ranges(Env& env, std::size_t first, std::size_t last) {
  if (ordered_) return;
  groups_->merge_ranges(env, first, last);
  for (auto* side : merged_sides()) side->merge_ranges(env, first, last);
}

std::uint64_t AggregateState::spill_at_least(Env& env, std::uint64_t bytes) {
  return own_.spill_at_least(env, bytes);
}

std::uint64_t AggregateState::spill_while_borrowed(Env& env, std::uint64_t bytes) {
  return !ordered_ && reclaim_from_.has_value()
             ? own_.spill_at_least(env, bytes, *reclaim_from_) : 0;
}

AggregateState::Chunk AggregateState::chunk(Env& env, Frame const& input) const {
  (void)keep_winners(env, input, false);
  injected_aggregate_step_failure();
  if (auto const* hooks = stage_runtime_test_hooks();
      hooks != nullptr && hooks->aggregate_group_rows != 0 &&
      static_cast<std::uint64_t>(input.rows) > hooks->aggregate_group_rows) {
    throw rmm::out_of_memory{"injected aggregate group-by failure"};
  }
  auto const& value = plan_.relations()[relation_];
  auto const rows = input.rows;
  Chunk out;
  out.digits.resize(exact_.size());
  out.families.resize(value.aggregate_count);
  std::vector<::cudf::column_view> key_scales;
  if (!keyless_) {
    group_keys(env, input, out, key_scales);
  } else if (ordered_ || !exact_.empty()) {
    // The key of every frame row: the ORDERED fold labels rows by it, and the
    // side tables' rows carry it.
    out.keep.push_back(std::shared_ptr<::cudf::column>(
        constant_column(::cudf::data_type{::cudf::type_id::INT32}, 0, rows, env.stream, env.mr)
            .release()));
    out.keys.push_back(out.keep.back()->view());
  }
  // COUNT(*) reads no value; a keyless reduction counts the frame's rows.
  auto const all_rows = keyless_ ? ::cudf::column_view{} : out.keys.front();

  std::vector<::cudf::groupby::aggregation_request> requests;
  // Each state column's source among the group-by results, in state order.
  std::vector<Source> sources;
  sources.reserve(states_.size());
  // A keyless frame's exact SUMs reduce straight into DECIMAL128 (per request).
  std::vector<::cudf::data_type> sum_types;
  auto add_request = [&](::cudf::column_view values,
                         std::unique_ptr<::cudf::groupby_aggregation> aggregation) {
    ::cudf::groupby::aggregation_request next;
    next.values = values;
    next.aggregations.push_back(std::move(aggregation));
    requests.push_back(std::move(next));
  };
  auto request = [&](::cudf::column_view values,
                     std::unique_ptr<::cudf::groupby_aggregation> aggregation) {
    add_request(values, std::move(aggregation));
    sources.push_back({Source::Form::kResult});
  };
  // An exact SUM state (DECIMAL128 at libcudf scale `scale`). Keyless: one
  // reduction of `values` widened to DECIMAL128 (no atomics to avoid).
  // Grouped, from INT64 group-by sums: of `values` itself (INT32, or INT64
  // below 2^32 in magnitude) when `widen`, else of its limbs (sum_limbs).
  auto exact_request = [&](::cudf::column_view values, std::int32_t scale, bool widen) {
    if (keyless_) {
      add_request(values, ::cudf::make_sum_aggregation<::cudf::groupby_aggregation>());
      sum_types.resize(requests.size());
      sum_types.back() = ::cudf::data_type{::cudf::type_id::DECIMAL128, scale};
      sources.push_back({Source::Form::kResult});
      return;
    }
    if (widen) {
      add_request(values, ::cudf::make_sum_aggregation<::cudf::groupby_aggregation>());
      sources.push_back({Source::Form::kWidened, scale});
      return;
    }
    if (auto* hooks = stage_runtime_test_hooks(); hooks != nullptr) ++hooks->aggregate_limb_splits;
    auto [high, low] = sum_limbs(values, env.stream, env.mr);
    for (auto* limb : {&high, &low}) {
      out.keep.push_back(std::shared_ptr<::cudf::column>(limb->release()));
      add_request(out.keep.back()->view(),
                  ::cudf::make_sum_aggregation<::cudf::groupby_aggregation>());
    }
    sources.push_back({Source::Form::kLimbs, scale});
  };
  for (std::size_t i = 0; i < value.aggregate_count; ++i) {
    auto const& spec = plan_.aggregates()[value.first_aggregate + i];
    if (spec.ordered) continue;  // folded into the carried state (fold_ordered)
    if (spec.kind == AggregateKind::kCollect && spec.collect_bounds) {
      auto const argument = evaluate(env, spec.expression, input);
      auto bounds = geometry_bound_keys(env, input, argument);
      out.families[i] = argument.geometry.family_mask;
      // MIN XMin, MIN YMin, MAX XMax, MAX YMax, then MAX and MIN SRID.
      std::array<::cudf::column_view, 6> views;
      for (std::size_t k = 0; k < bounds.keys.size() + 2; ++k) {
        std::shared_ptr<::cudf::column> hold;
        auto const view =
            as_column(env, k < bounds.keys.size() ? bounds.keys[k] : bounds.srids, rows, hold);
        if (hold) out.keep.push_back(hold);
        views[k] = view;
        request(view, k < 2 || k > bounds.keys.size()
                          ? ::cudf::make_min_aggregation<::cudf::groupby_aggregation>()
                          : ::cudf::make_max_aggregation<::cudf::groupby_aggregation>());
      }
      auto absent_box = ::cudf::is_null(views[0], env.stream, env.mr);
      auto present = ::cudf::is_valid(views[4], env.stream, env.mr);
      auto empty_mask = ::cudf::binary_operation(absent_box->view(), present->view(),
                                               ::cudf::binary_operator::LOGICAL_AND,
                                               ::cudf::data_type{::cudf::type_id::BOOL8},
                                               env.stream, env.mr);
      auto empty_rows = filter_relation(env, input, empty_mask->view());
      if (empty_rows.rows != 0) {
        auto members = geometry_members(env, empty_rows, evaluate(env, spec.expression, empty_rows));
        std::vector<std::unique_ptr<::cudf::column>> columns;
        columns.push_back(std::move(members.wkb));
        columns.push_back(std::move(members.srid));
        auto selected = std::make_unique<::cudf::table>(std::move(columns));
        if (empty_rows.rows != rows) {
          auto nulls = values_internal::all_null_column(
              env, ::cudf::data_type{::cudf::type_id::STRING}, rows);
          auto labels = values_internal::all_null_column(
              env, ::cudf::data_type{::cudf::type_id::INT32}, rows);
          selected = ::cudf::boolean_mask_scatter(selected->view(),
                                               ::cudf::table_view{{nulls->view(), labels->view()}},
                                               empty_mask->view(), env.stream, env.mr);
        }
        out.digits[exact_slot_[i]] = std::move(selected);
      }
      continue;
    }
    if (spec.kind == AggregateKind::kUnion || spec.kind == AggregateKind::kCollect) {
      auto const argument = evaluate(env, spec.expression, input);
      out.families[i] = argument.geometry.family_mask;
      auto slot = exact_slot_[i];
      std::optional<HullMemberPoints> points;
      if (side_merge_[slot] == kHull) {
        points = hull_member_points(env, input, argument, spec.collect_planar);
      }
      std::unique_ptr<::cudf::table> rows;
      std::unique_ptr<::cudf::column> dimensions;
      if (points.has_value()) {
        if (out.labels.empty()) out.labels.resize(exact_.size());
        out.labels[slot] = points->labels;
        rows = std::move(points->rows);
        dimensions = std::move(points->dimensions);
      } else {
        auto members = geometry_members(env, input, argument, spec.collect_planar);
        if (side_merge_[slot] == kHull) slot = complete_slot_[i];
        dimensions = std::move(members.dimensions);
        std::vector<std::unique_ptr<::cudf::column>> columns;
        columns.push_back(std::move(members.wkb));
        columns.push_back(std::move(members.srid));
        rows = std::make_unique<::cudf::table>(std::move(columns));
      }
      if (spec.collect_planar) {
        if (!points.has_value()) {
          auto const wkb = rows->view().column(0);
          dimensions->set_null_mask(::cudf::copy_bitmask(wkb, env.stream, env.mr), wkb.null_count());
        }
        out.keep.push_back(std::shared_ptr<::cudf::column>(dimensions.release()));
        request(out.keep.back()->view(), ::cudf::make_min_aggregation<::cudf::groupby_aggregation>());
        request(out.keep.back()->view(), ::cudf::make_max_aggregation<::cudf::groupby_aggregation>());
      }
      out.digits[slot] = std::move(rows);
      continue;
    }
    if (spec.kind == AggregateKind::kCountRows) {
      request(all_rows, ::cudf::make_count_aggregation<::cudf::groupby_aggregation>(
                            ::cudf::null_policy::INCLUDE));
      continue;
    }
    auto const column = spec.kind == AggregateKind::kCountValid
                            ? count_argument(env, spec.expression, input)
                            : evaluate(env, spec.expression, input);
    std::shared_ptr<::cudf::column> hold;
    auto const argument = as_column(env, column, rows, hold);
    if (hold) out.keep.push_back(hold);
    switch (spec.kind) {
      case AggregateKind::kCountValid:
        request(argument, ::cudf::make_count_aggregation<::cudf::groupby_aggregation>(
                              ::cudf::null_policy::EXCLUDE));
        break;
      case AggregateKind::kSum:
      case AggregateKind::kAverage:
        if (wide_decimal(spec.argument)) {
          auto [low, high] = split_coefficients(argument, env.stream, env.mr);
          for (auto* part : {&low, &high}) {
            exact_request((*part)->view(), (*part)->type().scale(), false);
            // A keyless request reads the part itself; grouped ones read its limbs.
            if (keyless_) out.keep.push_back(std::shared_ptr<::cudf::column>(part->release()));
            part->reset();
          }
          request(argument, ::cudf::make_count_aggregation<::cudf::groupby_aggregation>(
                                ::cudf::null_policy::EXCLUDE));
        } else if (spec.argument.logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC) {
          request(argument, ::cudf::make_count_aggregation<::cudf::groupby_aggregation>(
                                ::cudf::null_policy::EXCLUDE));
          out.digits[exact_slot_[i]] = numeric_sum_rows(argument, env.stream, env.mr);
        } else if (exact_sum(spec.argument)) {
          exact_request(argument, summand_scale(argument, spec.argument),
                        spec.argument.logical == CUGEO_GEOMETRY_CUDF_TYPE_INT32);
          request(argument, ::cudf::make_count_aggregation<::cudf::groupby_aggregation>(
                                ::cudf::null_policy::EXCLUDE));
          if (spec.kind == AggregateKind::kAverage &&
              spec.argument.logical == CUGEO_GEOMETRY_CUDF_TYPE_DURATION) {
            out.keep.push_back(
                std::shared_ptr<::cudf::column>(whole_days(env, argument).release()));
            exact_request(out.keep.back()->view(), 0, true);
          }
        } else {
          request(argument, ::cudf::make_count_aggregation<::cudf::groupby_aggregation>(
                                ::cudf::null_policy::EXCLUDE));
          out.digits[exact_slot_[i]] = exact_float8_digit_rows(argument, env.stream, env.mr);
        }
        break;
      case AggregateKind::kMin:
      case AggregateKind::kMax: {
        if (spec.argument.logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC) {
          out.digits[exact_slot_[i]] = numeric_extreme_rows(argument, env.stream, env.mr);
          break;
        }
        auto source = argument;
        if (spec.argument.logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64) {
          out.keep.push_back(std::shared_ptr<::cudf::column>(float64_keys(env, argument).release()));
          source = out.keep.back()->view();
        }
        request(source, spec.kind == AggregateKind::kMin
                            ? ::cudf::make_min_aggregation<::cudf::groupby_aggregation>()
                            : ::cudf::make_max_aggregation<::cudf::groupby_aggregation>());
        break;
      }
      case AggregateKind::kCountRows:
      case AggregateKind::kCollect:
      case AggregateKind::kUnion:
        break;
    }
  }
  for (auto const& scales : key_scales) {
    request(scales, ::cudf::make_max_aggregation<::cudf::groupby_aggregation>());
  }
  auto const carried = static_cast<std::size_t>(
      std::count_if(states_.begin(), states_.end(), [](StateColumn const& state) {
        return state.merge == StateColumn::Merge::kCarry;
      }));
  if (sources.size() + carried != states_.size()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "aggregate state layout");
  }
  if (auto* hooks = stage_runtime_test_hooks(); hooks != nullptr && !keyless_) {
    for (auto const& next : requests) {
      if (next.aggregations.front()->kind != ::cudf::aggregation::SUM) continue;
      ++hooks->aggregate_frame_sums;
      if (next.values.type().id() == ::cudf::type_id::DECIMAL128) {
        ++hooks->aggregate_frame_decimal128_sums;
      }
    }
  }
  if (requests.empty()) {
    // Only ORDERED, CollectGeometry or UnionGeometry aggregates: the groups
    // come from the keys alone.
    request(all_rows, ::cudf::make_count_aggregation<::cudf::groupby_aggregation>(
                          ::cudf::null_policy::INCLUDE));
  }
  std::vector<ColumnPtr> columns;
  std::vector<ColumnPtr> results;
  if (keyless_) {
    results = keyless_group(env, rows, requests, sum_types);
    columns.push_back(std::move(results.front()));
    results.erase(results.begin());
  } else {
    auto [group_keys, grouped] = releasing_routed_on_throw([&] {
      ::cudf::groupby::groupby grouping{::cudf::table_view{out.keys}, ::cudf::null_policy::INCLUDE};
      return grouping.aggregate(requests, env.stream, env.mr);
    });
    columns = group_keys->release();
    results.reserve(grouped.size());
    for (auto& result : grouped) results.push_back(std::move(result.results.front()));
  }
  std::size_t next_result = 0;
  std::size_t next_source = 0;
  for (std::size_t i = 0; i < states_.size(); ++i) {
    if (states_[i].merge == StateColumn::Merge::kCarry) continue;
    auto const source = sources[next_source++];
    auto column = std::move(results[next_result++]);
    if (source.form == Source::Form::kWidened) {
      column = limb_total({}, column->view(), source.scale, env.stream, env.mr);
    } else if (source.form == Source::Form::kLimbs) {
      auto const low = std::move(results[next_result++]);
      column = limb_total(column->view(), low->view(), source.scale, env.stream, env.mr);
    }
    if (states_[i].count && column->type().id() == ::cudf::type_id::INT32) {
      // cudf counts are size_type; the state is SQL Int64. Never cast a
      // MIN/MAX(int4) extreme: its result type is the input type.
      column = ::cudf::cast(column->view(), ::cudf::data_type{::cudf::type_id::INT64},
                          env.stream, env.mr);
    }
    if (states_[i].merge == StateColumn::Merge::kSum) {
      column = zero_nulls(env, std::move(column));
    }
    columns.push_back(std::move(column));
  }
  out.states = std::make_unique<::cudf::table>(std::move(columns));
  for (auto& digits : out.digits) {
    if (digits == nullptr) continue;
    std::vector<::cudf::column_view> side(out.keys.begin(), out.keys.end());
    std::unique_ptr<::cudf::table> tiled;
    if (digits->num_rows() != rows && rows != 0) {
      // A wide NUMERIC SUM/AVG's planes (numeric_sum_rows): the keys once
      // per plane.
      std::vector<::cudf::table_view> copies(
          static_cast<std::size_t>(digits->num_rows() / rows), ::cudf::table_view{out.keys});
      tiled = ::cudf::concatenate(copies, env.stream, env.mr);
      side.clear();
      for (auto const& column : tiled->view()) side.push_back(column);
    }
    for (auto const& column : digits->view()) side.push_back(column);
    digits = digit_rows(env, ::cudf::table_view{side});
  }
  if (!ordered_) {
    out.keys.clear();
    out.keep.clear();
  }
  return out;
}

void AggregateState::accumulate(Env& env, Frame const& input) {
  auto const bytes = accumulate(env, input, own_);
  // An ORDERED state's side tables stay one range (it finishes at once).
  if (!ordered_) own_.relieve(env, bytes);
}

std::uint64_t AggregateState::accumulate(Env& env, Frame const& input, SpoolSet& set) {
  if (input.rows == 0) return 0;
  bool folded = false;
  auto const partly = [](char const* what) {
    return StatusError(CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED,
                       std::string{"aggregate frame folded in part: "} + what);
  };
  try {
    auto const bytes = fold(env, input, set, folded);
    rows_ += static_cast<std::uint64_t>(input.rows);
    return bytes;
  } catch (values_internal::DemandFailure const& failure) {
    if (folded) {
      try {
        std::rethrow_exception(failure.cause);
      } catch (rmm::out_of_memory const& error) {
        throw values_internal::DemandFailure{std::make_exception_ptr(partly(error.what()))};
      } catch (StatusError const& error) {
        if (out_of_memory(error)) {
          throw values_internal::DemandFailure{std::make_exception_ptr(partly(error.what()))};
        }
        throw failure;
      } catch (...) {
        throw failure;
      }
    }
    throw;
  } catch (rmm::out_of_memory const& error) {
    if (folded) throw partly(error.what());
    throw;
  } catch (StatusError const& error) {
    // CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED is retried as an exhaustion, so a partial fold
    // must not surface as it; any other status propagates as it is
    // (CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE is PostgreSQL's value out of range, 22003).
    if (folded && out_of_memory(error)) throw partly(error.what());
    throw;
  }
}

std::uint64_t AggregateState::fold(Env& env, Frame const& input, SpoolSet& set, bool& folded) {
  if (input.rows == 0) return 0;
  std::optional<Chunk> part;
  try {
    part = set.with_room(env, [&] { return chunk(env, input); });
  } catch (KeyDictionary::Unresident const&) {
    unlabel(env, set);
    return fold(env, input, set, folded);
  } catch (rmm::out_of_memory const&) {
    if (input.rows < 2) throw;
  } catch (StatusError const& error) {
    if (!out_of_memory(error) || input.rows < 2) throw;
  }
  if (part) {
    // A commit that runs out of device memory leaves the state as it was:
    // the part is dropped and the frame folds in halves instead.
    try {
      auto const bytes = commit(env, *part, set, &input);
      folded = true;
      return bytes;
    } catch (rmm::out_of_memory const&) {
      if (input.rows < 2) throw;
    } catch (StatusError const& error) {
      if (!out_of_memory(error) || input.rows < 2) throw;
    }
    part.reset();
  }
  // Nothing more spills: the halves group apart, the first held (and free
  // to spill) before the second is grouped.
  ++env.hull.group_splits;
  auto const half = input.rows / 2;
  auto bytes = fold(env, slice_relation(env, input, 0, half), set, folded);
  bytes += fold(env, slice_relation(env, input, half, input.rows), set, folded);
  return bytes;
}

std::uint64_t AggregateState::commit(Env& env, Chunk& part, SpoolSet& set,
                                     Frame const* input) {
  if (ordered_ && input == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "ordered aggregate commit without its rows");
  }
  std::uint64_t bytes = 0;
  if (!ordered_) {
    bytes = part.states->alloc_size();
    for (auto const& digits : part.digits) bytes += digits != nullptr ? digits->alloc_size() : 0;
  }
  // Which side tables the part adds to (the commit moves its rows away).
  std::vector<bool> adds(exact_.size());
  for (std::size_t slot = 0; slot < exact_.size(); ++slot) adds[slot] = part.digits[slot] != nullptr;
  for (std::size_t slot = 0; slot < part.labels.size(); ++slot) side_labels_[slot].observe(part.labels[slot]);
  set.with_room(env, [&] {
    injected_aggregate_step_failure();
    auto groups = groups_->spool().stage(env, *part.states);
    std::vector<KeyedSpool::Staged> sides(exact_.size());
    for (std::size_t slot = 0; slot < exact_.size(); ++slot) {
      if (part.digits[slot] == nullptr) continue;
      injected_aggregate_step_failure();
      sides[slot] = exact_[slot]->spool().stage(env, *part.digits[slot]);
    }
    std::optional<OrderedGroups::Update> update;
    if (ordered_) update.emplace(fold_ordered(env, *input, part));
    // Every spool's rows are routed and the ORDERED values folded: from here
    // on nothing allocates. The carried state's write is the one step left
    // that can fail (a launch error), so it runs first.
    if (update) carried_->write(env, *update);
    groups_->spool().hold(std::move(groups), std::move(part.states));
    for (std::size_t slot = 0; slot < exact_.size(); ++slot) {
      if (part.digits[slot] == nullptr) continue;
      exact_[slot]->spool().hold(std::move(sides[slot]), std::move(part.digits[slot]));
    }
    if (update) carried_->install(std::move(*update));
  });
  for (std::size_t i = 0; i < part.families.size(); ++i) families_[i] |= part.families[i];
  for (std::size_t slot = 0; slot < exact_.size(); ++slot) {
    if (adds[slot]) side_held_[slot] = true;
  }
  groups_->merge_due(env);
  for (auto* side : merged_sides()) side->merge_due(env);
  return bytes;
}

std::unique_ptr<::cudf::table> AggregateState::digit_rows(Env& env, ::cudf::table_view digits) const {
  auto const key_count = key_columns();
  auto owned = digits.column(key_count).null_count() != 0
                   ? ::cudf::drop_nulls(digits, {key_count}, env.stream, env.mr)
                   : std::make_unique<::cudf::table>(digits, env.stream, env.mr);
  if (owned->num_rows() == 0) return nullptr;
  // No row is NULL any more; a hull member's x column must not be nullable
  // (PointRowGeometry).
  owned->get_column(key_count).set_null_mask(rmm::device_buffer{}, 0);
  return owned;
}

OrderedGroups::Update AggregateState::fold_ordered(Env& env, Frame const& input,
                                                   Chunk const& part) const {
  auto const key_count = key_columns();
  std::vector<::cudf::column_view> group_keys;
  for (::cudf::size_type i = 0; i < key_count; ++i) {
    group_keys.push_back(part.states->view().column(i));
  }
  auto update = carried_->prepare(env, ::cudf::table_view{group_keys});
  // Each frame row's frame group: its keys match exactly one group row (NULL
  // keys equal, as in the group-by).
  injected_aggregate_step_failure();
  auto const labels = equal_row_labels(env, ::cudf::table_view{part.keys},
                                       ::cudf::table_view{group_keys},
                                       "ordered aggregate group labels");
  auto const& value = plan_.relations()[relation_];
  for (std::size_t i = 0; i < value.aggregate_count; ++i) {
    auto const& spec = plan_.aggregates()[value.first_aggregate + i];
    if (!spec.ordered) continue;
    auto const column = evaluate(env, spec.expression, input);
    std::shared_ptr<::cudf::column> hold;
    auto const values = as_column(env, column, input.rows, hold);
    auto const slot = ordered_slot_[i];
    injected_aggregate_step_failure();
    if (fold_ordered_float8(labels->view(), values, update.scratch(slot, 0),
                            update.scratch(slot, 1), update.scratch(slot, 2), env.stream,
                            env.mr)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE, "value out of range: overflow");
    }
  }
  return update;
}

std::unique_ptr<::cudf::table> AggregateState::merged(Env& env, ::cudf::table_view rows) const {
  // Exact merge: fold each state column of a group's rows.
  if (auto* hooks = stage_runtime_test_hooks(); hooks != nullptr) ++hooks->aggregate_state_merges;
  auto const key_count = key_columns();
  std::vector<::cudf::groupby::aggregation_request> merges;
  auto column = key_count;
  for (auto const& state : states_) {
    if (state.merge == StateColumn::Merge::kCarry) continue;
    ::cudf::groupby::aggregation_request next;
    next.values = rows.column(column++);
    next.aggregations.push_back(merge_aggregation(static_cast<std::uint8_t>(state.merge)));
    merges.push_back(std::move(next));
  }
  if (keyless_ && rows.num_rows() != 0) {
    return std::make_unique<::cudf::table>(keyless_group(env, rows.num_rows(), merges));
  }
  auto const stateless = merges.empty();
  return regrouped(env, rows, key_count, std::move(merges), stateless);
}

std::unique_ptr<::cudf::table> AggregateState::merged_digits(Env& env, std::size_t slot,
                                                           ::cudf::table_view rows) const {
  // Folds every column after the bin of each (keys, bin).
  if (side_merge_[slot] == kKeep) return std::make_unique<::cudf::table>(rows, env.stream, env.mr);
  if (side_merge_[slot] == kHull) {
    return reduced_point_hull_rows(env, relation_, rows, static_cast<std::size_t>(key_columns()),
                                   side_labels_[slot].srid);
  }
  auto const key_count = key_columns();
  std::vector<::cudf::groupby::aggregation_request> merges;
  for (auto column = key_count + 1; column < rows.num_columns(); ++column) {
    ::cudf::groupby::aggregation_request next;
    next.values = rows.column(column);
    next.aggregations.push_back(merge_aggregation(side_merge_[slot]));
    merges.push_back(std::move(next));
  }
  return regrouped(env, rows, key_count + 1, std::move(merges), false);
}

std::shared_ptr<::cudf::column> AggregateState::key_labels(Env& env, Frame const& input) const {
  auto const& value = plan_.relations()[relation_];
  std::vector<Column> keys;
  for (std::size_t i = 0; i < value.item_count; ++i) {
    if (!labelled_[i]) continue;
    // A field is read as the frame holds it, its row errors raised as
    // evaluate() raises them: a join page's lazy gather of its build input
    // stays one, which the dictionary labels by its map.
    auto const expression = plan_.items()[value.first_item + i];
    auto const& key = plan_.expressions()[expression];
    if (key.kind != ExprKind::kField ||
        input.columns.at(key.field_ordinal).kind == Column::Kind::kDeferred) {
      keys.push_back(evaluate(env, expression, input));
      continue;
    }
    keys.push_back(consume_rejected_rows(
        env, input, consume_column_errors(env, input.columns.at(key.field_ordinal))));
  }
  return dictionary_->labels(env, keys, input.rows);
}

void AggregateState::group_keys(Env& env, Frame const& input, Chunk& out,
                                std::vector<::cudf::column_view>& scales) const {
  auto const& value = plan_.relations()[relation_];
  if (dictionary_ != nullptr) {
    out.keep.push_back(key_labels(env, input));
    out.keys.push_back(out.keep.back()->view());
  }
  for (std::size_t i = 0; i < value.item_count; ++i) {
    if (labelled_[i]) continue;
    auto const expression = plan_.items()[value.first_item + i];
    auto const column = evaluate(env, expression, input);
    std::shared_ptr<::cudf::column> hold;
    auto view = as_column(env, column, input.rows, hold);
    if (hold) out.keep.push_back(hold);
    switch (plan_.expressions()[expression].type.logical) {
      case CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64:
        out.keep.push_back(std::shared_ptr<::cudf::column>(float64_keys(env, view).release()));
        view = out.keep.back()->view();
        break;
      case CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC: {
        auto [keys, display] = numeric_group_keys(view, env.stream, env.mr);
        out.keep.push_back(std::shared_ptr<::cudf::column>(display.release()));
        scales.push_back(out.keep.back()->view());
        out.keep.push_back(std::shared_ptr<::cudf::column>(keys.release()));
        view = out.keep.back()->view();
        break;
      }
      default:
        break;
    }
    out.keys.push_back(view);
  }
}

void AggregateState::unlabel(Env& env, SpoolSet& set) {
  if (&set != &own_) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "aggregate labelled keys in another spool set");
  }
  auto const labelled = labelled_;
  auto const& value = plan_.relations()[relation_];
  std::vector<KeyedSpool*> const old = spools();
  SpoolSet held_set(old, kFinishWorking);
  auto held = set.with_room(env, [&] {
    auto made = make_spools(value.item_count);
    auto* hooks = stage_runtime_test_hooks();
    if (hooks != nullptr && hooks->unlabel_failures != 0) {
      --hooks->unlabel_failures;
      throw rmm::out_of_memory{"injected aggregate key move failure"};
    }
    dictionary_->collapse(env);
    return made;
  });
  // Nothing below fails before rows move: `held` takes the labelled spools,
  // whose KeyedSpools `old` and `held_set` keep pointing to.
  ++env.hull.label_unresident;
  auto const dictionary = std::move(dictionary_);
  std::fill(labelled_.begin(), labelled_.end(), false);
  swap_spools(held);
  std::vector<MergingSpool*> const fresh = merging_spools();
  // Each step runs with room: the new state spills, then the held ranges
  // from `range` on.
  std::size_t range = 0;
  auto const roomy = [&](auto&& step) {
    for (bool spilled = false;; spilled = true) {
      try {
        return own_.with_room(env, step);
      } catch (rmm::out_of_memory const&) {
        if (spilled || held_set.spill_at_least(env, std::numeric_limits<std::uint64_t>::max(),
                                               range) == 0) {
          throw;
        }
      } catch (StatusError const& error) {
        if (!out_of_memory(error) || spilled ||
            held_set.spill_at_least(env, std::numeric_limits<std::uint64_t>::max(), range) == 0) {
          throw;
        }
      }
    }
  };
  // `rows` in the labelled layout (the label, the other keys, then the
  // rest) with every key by value in key order; `rows` moves in only once
  // the gather of the labelled values is made.
  auto const by_value = [&](std::unique_ptr<::cudf::table>& rows) {
    std::vector<::cudf::column_view> values;
    for (std::size_t k = 0; k < dictionary->keys(); ++k) {
      values.push_back(dictionary->values(k).view);
    }
    auto gathered = cudf_compat::gather(::cudf::table_view{values}, rows->view().column(0),
                                        ::cudf::out_of_bounds_policy::DONT_CHECK,
                                        ::cudf::negative_index_policy::NOT_ALLOWED, env.stream,
                                        env.mr, env.mr)
                        ->release();
    auto columns = rows->release();
    rows.reset();
    std::vector<std::unique_ptr<::cudf::column>> out;
    std::size_t position = 1;
    std::size_t next = 0;
    for (auto const by_label : labelled) {
      out.push_back(by_label ? std::move(gathered[next++]) : std::move(columns[position++]));
    }
    for (; position < columns.size(); ++position) out.push_back(std::move(columns[position]));
    return std::make_unique<::cudf::table>(std::move(out));
  };
  try {
    for (; range < old.front()->ranges(); ++range) {
      for (std::size_t s = 0; s < old.size(); ++s) {
        for (bool more = true; more;) {
          auto rows = roomy([&] {
            return old[s]->take(env, range, range + 1,
                                {std::numeric_limits<std::uint64_t>::max(),
                                 hull_range_limit(env, kFinishWorking)},
                                more);
          });
          if (rows == nullptr) break;
          auto valued = roomy([&] { return by_value(rows); });
          // A table added to the running state holds one row per group.
          if (s == 0) valued = roomy([&] { return merged(env, valued->view()); });
          auto const bytes = valued->alloc_size();
          roomy([&] { fresh[s]->spool().add(env, std::move(valued)); });
          own_.relieve(env, bytes);
        }
      }
    }
  } catch (rmm::out_of_memory const& error) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED,
                      std::string{"aggregate keys taken by value in part: "} + error.what());
  } catch (StatusError const& error) {
    if (!out_of_memory(error)) throw;
    throw StatusError(CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED,
                      std::string{"aggregate keys taken by value in part: "} + error.what());
  }
}

Frame AggregateState::finish(Env& env, PartStage const& each) {
  merge_counts(env);
  if (ordered_) {
    auto result = finish_ordered(env);
    return each ? own_.with_room(env, [&] { return each(result); }) : result;
  }
  auto const started = std::chrono::steady_clock::now();
  std::vector<Frame> parts;
  std::uint64_t before = 0;  // rows of the parts before this one
  for (std::size_t first = 0; first < own_.ranges();) {
    auto [part, last] = finish_next(env, first);
    if (each) {
      part.row_ids = dense_row_ids(env, before, part.rows);
      part.dense_first = before;
      before += static_cast<std::uint64_t>(part.rows);
      ReclaimSuffix suffix{reclaim_from_, last};
      part = own_.with_room(env, [&] { return each(part); }, last);
    }
    part.row_ids.reset();  // dense again once concatenated
    parts.push_back(std::move(part));
    env.hull.held_parts = std::max<std::uint64_t>(env.hull.held_parts, parts.size());
    first = last;
  }
  auto result = concatenate_parts(env, parts);
  print_finish_profile(env, rows_, started, result.rows);
  return result;
}

void AggregateState::finish_into(Env& env, PartFold const& fold) {
  merge_counts(env);
  if (ordered_) {
    auto const part = finish(env);
    own_.with_room(env, [&] { fold(part); });
    return;
  }
  auto const started = std::chrono::steady_clock::now();
  std::uint64_t before = 0;  // rows of the parts before this one
  for (std::size_t first = 0; first < own_.ranges();) {
    auto [part, last] = finish_next(env, first);
    part.row_ids = dense_row_ids(env, before, part.rows);
    part.dense_first = before;
    before += static_cast<std::uint64_t>(part.rows);
    ReclaimSuffix suffix{reclaim_from_, last};
    own_.with_room(env, [&] { fold(part); }, last);
    first = last;
  }
  print_finish_profile(env, rows_, started, 0);
}

Frame AggregateState::finish_ordered(Env& env) {
  // The spools' rows go back unless the state is finalized, and the carried
  // state is only read, so a failure retries on the returned pool reserve.
  auto result = own_.with_room(env, [&] {
    KeyedSpool::Batch const everything{std::numeric_limits<std::uint64_t>::max(),
                                       std::numeric_limits<std::uint64_t>::max()};
    TakenSpools taken{env, merging_spools(), 0, 1, everything};
    injected_aggregate_step_failure();
    auto const exact = taken.rest();
    auto const merged = taken.front().view();
    auto const key_count = key_columns();
    // The carried columns of the merged groups, at their ids, and the groups
    // in the finalized layout: the keys, then every state, carried ones
    // included.
    std::vector<std::unique_ptr<::cudf::column>> carried;
    std::vector<::cudf::column_view> layout;
    if (merged.num_columns() != 0) {
      for (::cudf::size_type i = 0; i < key_count; ++i) layout.push_back(merged.column(i));
      injected_aggregate_step_failure();
      auto const ids = carried_->ids(env, ::cudf::table_view{layout});
      injected_aggregate_step_failure();
      auto const& value = plan_.relations()[relation_];
      for (std::size_t i = 0; i < value.aggregate_count; ++i) {
        if (ordered_slot_[i] == kNoExact) continue;
        for (int c = 0; c < 3; ++c) {
          carried.push_back(carried_->gather(env, ids->view(), ordered_slot_[i], c));
        }
      }
      auto column = key_count;
      std::size_t next_carried = 0;
      for (auto const& state : states_) {
        layout.push_back(state.merge == StateColumn::Merge::kCarry
                             ? carried[next_carried++]->view()
                             : merged.column(column++));
      }
    }
    auto finalized = finalize(env, ::cudf::table_view{layout}, exact, [&] {
      if (layout.empty()) return taken.front().release();
      auto columns = taken.front().release()->release();
      std::vector<std::unique_ptr<::cudf::column>> full;
      full.reserve(layout.size());
      for (::cudf::size_type i = 0; i < key_count; ++i) full.push_back(std::move(columns[i]));
      auto column = static_cast<std::size_t>(key_count);
      std::size_t next_carried = 0;
      for (auto const& state : states_) {
        full.push_back(state.merge == StateColumn::Merge::kCarry
                           ? std::move(carried[next_carried++])
                           : std::move(columns[column++]));
      }
      return std::make_unique<::cudf::table>(std::move(full));
    });
    taken.keep();
    return finalized;
  });
  carried_->clear();
  return result;
}

std::pair<Frame, std::size_t> AggregateState::finish_next(Env& env, std::size_t first) {
  auto next = own_.finish_next(env, first,
                               [&](std::size_t from, SpoolSet::Step const& step,
                                   std::optional<std::uint64_t>& groups) {
                                 return finish(env, from, step.last, step.batch, own_,
                                               step.part_bits, &groups);
                               });
  if (own_.ranges() > 1) ++env.hull.finish_ranges;
  return next;
}

Frame AggregateState::finish(Env& env, std::size_t first, std::size_t last,
                             KeyedSpool::Batch batch, SpoolSet& set, std::uint32_t part_bits,
                             std::optional<std::uint64_t>* groups) {
  if (ordered_) throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "ordered aggregate range finish");
  merge_counts(env);
  // The batch's rows go back to their spools unless it is finalized, so a
  // failure retries after spilling the ranges from `last` on.
  return set.with_room(
      env,
      [&] {
        auto const keys = static_cast<::cudf::size_type>(state_keys());
        // Counted only once finalizing failed, after its working set is
        // freed, and while it has not taken `rows` (released).
        bool released = false;
        auto const counted = [&](::cudf::table_view rows, auto&& finalizing) {
          released = false;
          try {
            injected_finish_failure(env, rows, keys);
            return finalizing();
          } catch (...) {
            if (groups != nullptr) {
              *groups = keys == 0  ? std::optional<std::uint64_t>{1}
                        : released ? std::nullopt
                                   : key_groups(env, rows, keys);
            }
            throw;
          }
        };
        if (part_bits == 0) {
          TakenSpools taken{env, merging_spools(), first, last, batch};
          ReclaimSuffix suffix{reclaim_from_, last};
          injected_aggregate_step_failure();
          auto result = counted(taken.front().view(), [&] {
            return finalize(env, taken.front().view(), taken.rest(),
                            [&] {
                              released = true;
                              return taken.front().release();
                            });
          });
          taken.keep();
          return result;
        }
        // The range is taken once and each table hashed and ordered by part
        // once; each part present in any table is finalized from its rows.
        // The take is kept once the parts are concatenated, so a failure up
        // to then gives the rows back. `taken` outlives `parts`: the parts
        // are freed before the rows return.
        TakenSpools taken{env, merging_spools(), first, last, batch};
        ReclaimSuffix suffix{reclaim_from_, last};
        auto const front_order = part_order(env, taken.front().view(), keys, part_bits);
        std::vector<PartOrder> side_orders;
        auto const sides = taken.rest();
        std::vector<std::uint32_t> present = front_order.parts;
        for (auto const& side : sides) {
          side_orders.push_back(part_order(env, side, keys, part_bits));
          present.insert(present.end(), side_orders.back().parts.begin(),
                         side_orders.back().parts.end());
        }
        std::sort(present.begin(), present.end());
        present.erase(std::unique(present.begin(), present.end()), present.end());
        // An empty range still finalizes one empty part, which gives the
        // result its columns.
        if (present.empty()) present.push_back(0);
        std::vector<Frame> parts;
        for (auto const part : present) {
          auto rows = part_rows(env, taken.front().view(), front_order, part);
          std::vector<std::unique_ptr<::cudf::table>> rest;
          std::vector<::cudf::table_view> views;
          for (std::size_t i = 0; i < side_orders.size(); ++i) {
            rest.push_back(part_rows(env, sides[i], side_orders[i], part));
            views.push_back(rest.back()->view());
          }
          injected_aggregate_step_failure();
          auto const view = rows->view();
          auto result = counted(view, [&] {
            return finalize(env, view, views, [&] {
              released = true;
              return std::move(rows);
            });
          });
          result.row_ids.reset();
          parts.push_back(std::move(result));
        }
        auto result = concatenate_parts(env, parts);
        taken.keep();
        ++env.hull.parted_finishes;
        return result;
      },
      last);
}

}

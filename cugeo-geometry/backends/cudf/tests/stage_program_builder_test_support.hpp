// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns the shared checks of the CPU-only stage-program builder tests
// (stage_program_builder*_test.cpp): the failure counter and CHECK, the
// PV / StagePlan / schema accept and reject drivers, the stream contract
// admission of a streamed input (admit_stream), the hostile-descriptor
// copy and plan lookups, and the declarations of the test groups each file
// defines. It does not own any test program.

#include "api_boundary.hpp"
#include "program_execution_schema.hpp"
#include "program_records.hpp"
#include "stage_plan/stage_plan.hpp"
#include "stage_plan/stage_roles.hpp"
#include "stage_program_builder.hpp"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <memory_resource>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cugeo::geometry::cudf::test::stage_builder_test {

namespace sb = cugeo::geometry::cudf::test::stage_builder;
namespace st = cugeo::geometry::cudf::detail::stage;
using cugeo::geometry::cudf::detail::StatusError;

inline int failures = 0;

#define CHECK(condition)                                                        \
  do {                                                                          \
    if (!(condition)) {                                                         \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__,     \
                   #condition);                                                 \
      ++failures;                                                               \
    }                                                                           \
  } while (false)

struct Outcome {
  cugeo_geometry_cudf_status status{CUGEO_GEOMETRY_CUDF_SUCCESS};
  std::string message;
};

template <class F>
Outcome run(F&& action) {
  try {
    action();
    return {};
  } catch (StatusError const& error) {
    return {error.status(), error.what()};
  } catch (std::exception const& error) {
    return {-1, error.what()};
  }
}

inline void report(char const* program, char const* check, Outcome const& outcome) {
  std::printf("%-28s %-28s status=%d %s\n", program, check, outcome.status,
              outcome.message.c_str());
}

// PV, the execution schema and the binding schema must accept;
// returns the StagePlan when it constructs.
inline std::optional<st::StagePlan> accept(char const* name, cugeo_geometry_cudf_program_desc const& descriptor) {
  auto* resource = std::pmr::get_default_resource();
  auto const pv = run([&] {
    (void)cugeo::geometry::cudf::detail::validate_program_records(descriptor, resource);
  });
  report(name, "validate_program_records", pv);
  CHECK(pv.status == CUGEO_GEOMETRY_CUDF_SUCCESS);
  // validate_native_value_types is not run: it is routed-only (it pairs
  // operation i with boundary i) and cugeo_geometry_cudf_program_create skips it for stage
  // programs.
  auto const execution = run([&] {
    cugeo::geometry::cudf::detail::ProgramExecutionSchema schema(resource, descriptor);
    if (schema.result().operation_index + 1 != descriptor.operation_count) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "result operation index");
    }
  });
  report(name, "ProgramExecutionSchema", execution);
  CHECK(execution.status == CUGEO_GEOMETRY_CUDF_SUCCESS);
  auto const binding = run([&] {
    cugeo::geometry::cudf::detail::ProgramBindingSchema schema(resource, descriptor);
    auto const reads = std::any_of(descriptor.operations, descriptor.operations + descriptor.operation_count,
        [](auto const& operation) { return operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_READ; });
    if (reads && schema.reads().empty()) throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "no Reads");
  });
  report(name, "ProgramBindingSchema", binding);
  CHECK(binding.status == CUGEO_GEOMETRY_CUDF_SUCCESS);
  std::optional<st::StagePlan> plan;
  auto const staged = run([&] { plan.emplace(descriptor); });
  report(name, "StagePlan", staged);
  CHECK(staged.status == CUGEO_GEOMETRY_CUDF_SUCCESS);
  return plan;
}

// The stream contract admission (check_stage_executable) of `plan`, built
// from `descriptor`, when input `streamed` (if any) is the streamed input.
inline Outcome admit_stream(cugeo_geometry_cudf_program_desc const& descriptor, st::StagePlan const& plan,
                            char const* streamed) {
  return run([&] {
    cugeo::geometry::cudf::detail::ProgramBindingSchema schema(std::pmr::get_default_resource(),
                                                      descriptor);
    std::vector<std::size_t> slots;
    if (streamed != nullptr) {
      auto const id = std::string_view{streamed};
      for (std::size_t slot = 0; slot < schema.inputs().size(); ++slot) {
        auto const name = schema.text(schema.inputs()[slot].input_id);
        if (std::string_view{reinterpret_cast<char const*>(name.data()), name.size()} == id) {
          slots.push_back(slot);
        }
      }
      if (slots.empty()) throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "no such input");
    }
    st::check_stage_executable(plan, schema, slots, false);
  });
}

// StagePlan must reject with CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE (naming `reason` when
// given); PV's verdict is reported.
inline void reject(char const* name, cugeo_geometry_cudf_program_desc const& descriptor,
            std::optional<cugeo_geometry_cudf_status> expected_pv = CUGEO_GEOMETRY_CUDF_SUCCESS,
            char const* reason = nullptr) {
  auto const pv = run([&] {
    (void)cugeo::geometry::cudf::detail::validate_program_records(
        descriptor, std::pmr::get_default_resource());
  });
  report(name, "validate_program_records", pv);
  if (expected_pv.has_value()) CHECK(pv.status == *expected_pv);
  auto const staged = run([&] { st::StagePlan plan(descriptor); });
  report(name, "StagePlan (negative)", staged);
  CHECK(staged.status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE);
  if (reason != nullptr) CHECK(staged.message.find(reason) != std::string::npos);
}

// A mutable copy of a finished descriptor (hostile-descriptor tests).
struct Hostile final {
  explicit Hostile(cugeo_geometry_cudf_program_desc const& base)
      : descriptor(base),
        operations(base.operations, base.operations + base.operation_count),
        references(base.references, base.references + base.reference_count),
        stages(base.stages, base.stages + base.stage_count),
        boundaries(base.boundaries, base.boundaries + base.boundary_count),
        semantics(base.semantics, base.semantics + base.semantic_count) {
    point();
  }
  void point() {
    descriptor.operations = operations.data();
    descriptor.operation_count = operations.size();
    descriptor.references = references.data();
    descriptor.reference_count = references.size();
    descriptor.stages = stages.data();
    descriptor.stage_count = stages.size();
    descriptor.boundaries = boundaries.data();
    descriptor.boundary_count = boundaries.size();
    descriptor.semantics = semantics.data();
    descriptor.semantic_count = semantics.size();
  }
  // Appends `count` copies of operation `source` (which has no references)
  // to the end of its stage, each with its own copy of its records, keeping
  // PV's canonical partition (positions, record and reference cursors).
  void pad_stage(std::size_t source, std::uint64_t count, std::uint64_t first_subject) {
    auto const pad = operations[source];
    auto const stage = pad.stage_id;
    auto const end = static_cast<std::size_t>(stages[stage].operation_offset +
                                              stages[stage].operation_count);
    auto const& last = operations[end - 1];
    auto const record_at = last.semantic_offset + last.semantic_count;
    auto const reference_at = last.reference_offset + last.reference_count;
    auto const width = pad.semantic_count;
    std::vector<cugeo_geometry_cudf_semantic_record> records;
    std::vector<cugeo_geometry_cudf_program_operation> added(count, pad);
    for (std::uint64_t i = 0; i < count; ++i) {
      records.insert(records.end(), semantics.begin() + static_cast<std::ptrdiff_t>(pad.semantic_offset),
                     semantics.begin() + static_cast<std::ptrdiff_t>(pad.semantic_offset + width));
      added[i].subject_id = first_subject + i;
      added[i].operation_index = stages[stage].operation_count + i;
      added[i].semantic_offset = record_at + i * width;
      added[i].reference_offset = reference_at;
    }
    auto const shift = count * width;
    for (std::size_t i = end; i < operations.size(); ++i) operations[i].semantic_offset += shift;
    for (std::size_t b = stage + 1; b < boundaries.size(); ++b) {
      boundaries[b].semantic_offset += shift;
    }
    for (std::size_t s = stage + 1; s < stages.size(); ++s) stages[s].operation_offset += count;
    stages[stage].operation_count += count;
    semantics.insert(semantics.begin() + static_cast<std::ptrdiff_t>(record_at), records.begin(),
                     records.end());
    operations.insert(operations.begin() + static_cast<std::ptrdiff_t>(end), added.begin(),
                      added.end());
    point();
  }
  // The index of the only operation named `name`.
  std::size_t op(std::string_view name) const {
    std::optional<std::size_t> found;
    for (std::size_t i = 0; i < operations.size(); ++i) {
      auto const& value = operations[i].semantic_name;
      if (std::string_view{reinterpret_cast<char const*>(value.data),
                           static_cast<std::size_t>(value.size)} == name) {
        CHECK(!found.has_value());
        found = i;
      }
    }
    CHECK(found.has_value());
    return found.value_or(0);
  }
  cugeo_geometry_cudf_program_desc descriptor;
  std::vector<cugeo_geometry_cudf_program_operation> operations;
  std::vector<cugeo_geometry_cudf_program_reference> references;
  std::vector<cugeo_geometry_cudf_program_stage> stages;
  std::vector<cugeo_geometry_cudf_program_boundary> boundaries;
  std::vector<cugeo_geometry_cudf_semantic_record> semantics;
};

// Plan relation index of a builder relation id (not the Result).
inline std::size_t rel(st::StagePlan const& plan, std::uint64_t id) {
  auto const relations = plan.relations();
  for (std::size_t i = 0; i < relations.size(); ++i) {
    if (relations[i].relation_id == id && relations[i].kind != st::RelKind::kResult) return i;
  }
  ++failures;
  std::fprintf(stderr, "relation %llu not in plan\n", static_cast<unsigned long long>(id));
  return 0;
}

inline bool has_input(st::StagePlan const& plan, std::size_t stage, std::size_t producer) {
  auto const& inputs = plan.stages()[stage].inputs;
  return std::find(inputs.begin(), inputs.end(), producer) != inputs.end();
}

inline std::vector<std::uint64_t> decodes(st::StagePlan const& plan, std::size_t read,
                                   std::size_t ordinal) {
  auto const span = plan.decode_occurrences(read, ordinal);
  return {span.begin(), span.end()};
}

// Test groups (stage_program_builder_join_test.cpp,
// stage_program_builder_region_test.cpp, stage_program_builder_knn_test.cpp).
void ordered_average_input_order();
void ordered_average_over_knn();
void knn_distance_value_binding();
void dwithin_distance_value_binding();
void spatial_joins();
void left_join_on_constant_right_field();
void region_reduction_strategies();
void region_point_count_strategies();
void knn_group_bound_plans();
void fused_segments();
void limit_row_error_join_scopes();

}

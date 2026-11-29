// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the C entry of the tier-0 native admission oracle
// (crates/cases/src/lib.rs, tests/cases/stage_admission_oracle.rs): the
// CPU-only checks cugeo-geometry-cudf runs on a program descriptor before any
// device work, for one choice of streamed and partitioned inputs; the shape
// in which a program's result streams; the Read fields StagePlan proves
// emptiness-only; the relations in a LIMIT's row-error scope or whose
// items wait for the rows a TopK keeps; and each stage's bound demand terms
// and chosen strategy.
// Does not own: any of those checks (backends/cudf/src: PV in
// program_validation*.cpp, the Read binding schema in program_copy.cpp,
// StagePlan in stage_plan/stage_plan*.cpp, the stream contract in
// stage_plan/stage_roles.cpp).

#include "api_boundary.hpp"
#include "program_records.hpp"
#include "stage_plan/stage_plan.hpp"
#include "stage_plan/stage_roles.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory_resource>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

using cugeo::geometry::cudf::detail::ProgramBindingSchema;
using cugeo::geometry::cudf::detail::StatusError;
namespace stage = cugeo::geometry::cudf::detail::stage;

// The binding slot of the Read whose relation ID is `read`.
std::size_t slot_of(ProgramBindingSchema const& schema, std::uint64_t read) {
  auto const slot = schema.find_read_input(read);
  if (!slot) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "the program has no such Read");
  return *slot;
}

void copy_message(std::string_view text, char* message, std::size_t capacity) {
  if (message == nullptr || capacity == 0) return;
  auto const size = std::min(text.size(), capacity - 1);
  std::memcpy(message, text.data(), size);
  message[size] = '\0';
}

}  // namespace

// Runs, in the executor's order, native PV (validate_program_records), the
// Read binding schema, StagePlan and check_stage_executable with the table
// the `streamed_count` Reads `streamed` bind streamed, under both forward-only
// and rewindable delivery. For each of the `partitioned_count` Reads
// `partitioned`, binding `owners[i]` supplies its partitioned table. Reads
// are relation IDs. Returns CUGEO_GEOMETRY_CUDF_SUCCESS, or the refusal's status with
// "<check>: <message>" in `message`.
extern "C" int spatial_cases_stage_admission(cugeo_geometry_cudf_program_desc const* descriptor,
                                             std::uint64_t const* streamed,
                                             std::size_t streamed_count,
                                             std::uint64_t const* partitioned,
                                             std::size_t const* owners,
                                             std::size_t partitioned_count, char* message,
                                             std::size_t capacity) noexcept {
  char const* check = "PV";
  try {
    auto* resource = std::pmr::get_default_resource();
    (void)cugeo::geometry::cudf::detail::validate_program_records(*descriptor, resource);
    check = "ProgramBindingSchema";
    ProgramBindingSchema const schema(resource, *descriptor);
    check = "StagePlan";
    stage::StagePlan const plan(*descriptor);
    check = "stream contract";
    std::vector<std::size_t> streamed_slots;
    for (std::size_t i = 0; i < streamed_count; ++i) {
      streamed_slots.push_back(slot_of(schema, streamed[i]));
    }
    std::vector<std::size_t> partitioned_slots;
    for (std::size_t i = 0; i < partitioned_count; ++i) {
      partitioned_slots.push_back(slot_of(schema, partitioned[i]));
    }
    for (bool const rewindable : {false, true}) {
      stage::check_stage_executable(plan, schema, streamed_slots, rewindable, partitioned_slots,
                                    std::span<std::size_t const>(owners, partitioned_count));
    }
    copy_message("", message, capacity);
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  } catch (StatusError const& error) {
    copy_message(std::string{check} + ": " + error.what(), message, capacity);
    return error.status();
  } catch (std::exception const& error) {
    copy_message(std::string{check} + ": " + error.what(), message, capacity);
    return -1;
  }
}

// Runs native PV, the Read binding schema, StagePlan and
// result_stream_shape over complete inputs. Returns CUGEO_GEOMETRY_CUDF_SUCCESS with
// `*shape` 0 (pages), 1 (sorted) or -1 (a shape this probe does not know),
// or the refusal's status with "<check>: <message>" in `message`.
extern "C" int spatial_cases_result_stream(cugeo_geometry_cudf_program_desc const* descriptor, int* shape,
                                           char* message, std::size_t capacity) noexcept {
  char const* check = "PV";
  try {
    auto* resource = std::pmr::get_default_resource();
    (void)cugeo::geometry::cudf::detail::validate_program_records(*descriptor, resource);
    check = "ProgramBindingSchema";
    ProgramBindingSchema const schema(resource, *descriptor);
    check = "StagePlan";
    stage::StagePlan const plan(*descriptor);
    check = "result stream";
    switch (stage::result_stream_shape(plan, schema)) {
      case stage::ResultStreamShape::kPaged: *shape = 0; break;
      case stage::ResultStreamShape::kSorted: *shape = 1; break;
      default: *shape = -1; break;
    }
    copy_message("", message, capacity);
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  } catch (StatusError const& error) {
    copy_message(std::string{check} + ": " + error.what(), message, capacity);
    return error.status();
  } catch (std::exception const& error) {
    copy_message(std::string{check} + ": " + error.what(), message, capacity);
    return -1;
  }
}

// Writes one line "<input>\t<source column>" per Read field StagePlan proves
// emptiness-only (StagePlan::read_field_emptiness), Reads in descriptor
// order. Returns CUGEO_GEOMETRY_CUDF_SUCCESS, or the refusal's status with its message;
// CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED when the lines do not fit `capacity`.
extern "C" int spatial_cases_wkb_fields(cugeo_geometry_cudf_program_desc const* descriptor, int form,
                                              char* lines, std::size_t capacity) noexcept {
  try {
    auto* resource = std::pmr::get_default_resource();
    (void)cugeo::geometry::cudf::detail::validate_program_records(*descriptor, resource);
    ProgramBindingSchema const schema(resource, *descriptor);
    stage::StagePlan const plan(*descriptor);
    std::string text;
    auto const str = [](std::span<std::uint8_t const> bytes) {
      return std::string(bytes.begin(), bytes.end());
    };
    for (std::size_t r = 0; r < plan.reads().size(); ++r) {
      auto const relation = plan.reads()[r];
      auto const& read = schema.reads()[r];
      auto const sources = schema.fields_for_input(read.input_index);
      auto const mappings = schema.fields_for_read(r);
      for (std::size_t i = 0; i < mappings.size(); ++i) {
        if (!(form == 0 ? plan.read_field_emptiness(relation, i)
                        : plan.read_field_program_decoded(relation, i))) continue;
        text += str(schema.text(schema.inputs()[read.input_index].input_id)) + '\t' +
                str(schema.text(sources[mappings[i].source_field_offset].name)) + '\n';
      }
    }
    if (text.size() >= capacity) {
      copy_message("emptiness field list exceeds the buffer", lines, capacity);
      return CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
    }
    copy_message(text, lines, capacity);
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  } catch (StatusError const& error) {
    copy_message(error.what(), lines, capacity);
    return error.status();
  } catch (std::exception const& error) {
    copy_message(error.what(), lines, capacity);
    return -1;
  }
}

// Writes the facts native StagePlan records for the stages' strategies and
// expressions, in stage order: "<stage>\tkeyed\t<ascending|descending|unequal>"
// for a SPATIAL_JOIN with the keyed self-pairs fact
// (SpatialJoinRegion::keyed), and "<stage>\toverlap_areas\t<count>" for a
// stage that evaluates that many ST_Area(ST_Intersection(a, b)) calls
// without writing the intersection (Expr::overlap_area). Returns
// CUGEO_GEOMETRY_CUDF_SUCCESS, or the refusal's status with its message;
// CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED when the lines do not fit `capacity`.
extern "C" int spatial_cases_stage_facts(cugeo_geometry_cudf_program_desc const* descriptor, char* lines,
                                         std::size_t capacity) noexcept {
  try {
    (void)cugeo::geometry::cudf::detail::validate_program_records(*descriptor,
                                                         std::pmr::get_default_resource());
    stage::StagePlan const plan(*descriptor);
    std::vector<std::size_t> overlaps(plan.stages().size(), 0);
    for (auto const& expression : plan.expressions()) {
      if (expression.overlap_area) ++overlaps[plan.relations()[expression.relation].stage];
    }
    std::string text;
    for (std::size_t s = 0; s < overlaps.size(); ++s) {
      auto const index = std::to_string(s);
      if (plan.stages()[s].implementation == CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN) {
        using Orientation = stage::SpatialJoinRegion::KeyedSelfPairs::Orientation;
        if (auto const& keyed = plan.spatial_join(s).keyed) {
          text += index + "\tkeyed\t" +
                  (keyed->orientation == Orientation::kAscending    ? "ascending"
                   : keyed->orientation == Orientation::kDescending ? "descending"
                                                                    : "unequal") +
                  '\n';
        }
      }
      if (overlaps[s] != 0) text += index + "\toverlap_areas\t" + std::to_string(overlaps[s]) + '\n';
    }
    if (text.size() >= capacity) {
      copy_message("stage fact list exceeds the buffer", lines, capacity);
      return CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
    }
    copy_message(text, lines, capacity);
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  } catch (StatusError const& error) {
    copy_message(error.what(), lines, capacity);
    return error.status();
  } catch (std::exception const& error) {
    copy_message(error.what(), lines, capacity);
    return -1;
  }
}

// Writes, per relation in plan order: a line "deferred:<items>\t<winners>"
// when its row errors wait for the rows a TopK or a LIMIT over a Sort keeps
// (Relation::row_error_winners), items listing a Project's deferred item
// ordinals, comma-separated, and empty for a Read that keeps the rows a
// decode rejected for them, and winners that TopK's or LIMIT's plan
// relation index; a line "passes\t<limit>" for a TopK or LIMIT whose marks
// a LIMIT above decides (Relation::row_error_decider), limit that LIMIT's
// plan relation index; and a line "<kind>\t<limit>" when it is in a LIMIT's
// row-error scope (Relation::row_error_limit), kind read, filter, project,
// join, limit or other, and limit the deciding LIMIT's plan relation index.
// Returns CUGEO_GEOMETRY_CUDF_SUCCESS, or the refusal's status with its message;
// CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED when the lines do not fit `capacity`.
extern "C" int spatial_cases_row_error_scopes(cugeo_geometry_cudf_program_desc const* descriptor, char* lines,
                                              std::size_t capacity) noexcept {
  try {
    (void)cugeo::geometry::cudf::detail::validate_program_records(*descriptor,
                                                         std::pmr::get_default_resource());
    stage::StagePlan const plan(*descriptor);
    std::string text;
    for (auto const& relation : plan.relations()) {
      if (relation.row_error_winners != stage::kNone) {
        std::string items;
        for (std::size_t i = 0; i < relation.item_count; ++i) {
          if (!plan.deferred_item(relation.first_item + i)) continue;
          if (!items.empty()) items += ',';
          items += std::to_string(i);
        }
        text += "deferred:" + items + '\t' + std::to_string(relation.row_error_winners) + '\n';
      }
      if (relation.row_error_decider != stage::kNone) {
        text += "passes\t" + std::to_string(relation.row_error_decider) + '\n';
      }
      if (relation.row_error_limit == stage::kNone) continue;
      char const* kind = "other";
      switch (relation.kind) {
        case stage::RelKind::kRead: kind = "read"; break;
        case stage::RelKind::kFilter: kind = "filter"; break;
        case stage::RelKind::kProject: kind = "project"; break;
        case stage::RelKind::kJoin: kind = "join"; break;
        case stage::RelKind::kLimit: kind = "limit"; break;
        default: break;
      }
      text += std::string{kind} + '\t' + std::to_string(relation.row_error_limit) + '\n';
    }
    if (text.size() >= capacity) {
      copy_message("row-error scope list exceeds the buffer", lines, capacity);
      return CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
    }
    copy_message(text, lines, capacity);
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  } catch (StatusError const& error) {
    copy_message(error.what(), lines, capacity);
    return error.status();
  } catch (std::exception const& error) {
    copy_message(error.what(), lines, capacity);
    return -1;
  }
}

// Writes one line per stage, in stage order:
// "<implementation>\t<kinds>\t<strategy>\t<declined>\t<segments>", where
// kinds lists the kind (REDUCE, BOUND, VALUE) of each demand term PV bound to
// the stage, in record order, comma-separated, declined each row that
// declined it as "<strategy>:<reason>", ';'-separated, and segments the
// labels of the fused chains that run or end in the stage
// (StagePlan::segment_labels), comma-separated; an empty list is "-". Returns
// CUGEO_GEOMETRY_CUDF_SUCCESS, or the refusal's status with its message;
// CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED when the lines do not fit `capacity`.
extern "C" int spatial_cases_stage_strategies(cugeo_geometry_cudf_program_desc const* descriptor, char* lines,
                                              std::size_t capacity) noexcept {
  try {
    (void)cugeo::geometry::cudf::detail::validate_program_records(*descriptor,
                                                         std::pmr::get_default_resource());
    stage::StagePlan const plan(*descriptor);
    std::string text;
    for (auto const& value : plan.stages()) {
      text += stage::implementation_name(value.implementation);
      text += '\t';
      auto const terms = plan.demands(value.index);
      for (std::size_t i = 0; i < terms.size(); ++i) {
        if (i != 0) text += ',';
        text += terms[i].kind == CUGEO_GEOMETRY_CUDF_DEMAND_REDUCE  ? "REDUCE"
                : terms[i].kind == CUGEO_GEOMETRY_CUDF_DEMAND_BOUND ? "BOUND"
                                                      : "VALUE";
      }
      if (terms.empty()) text += '-';
      auto const& chosen = plan.strategy(value.index);
      text += '\t';
      text += stage::strategy_name(chosen.strategy);
      text += '\t';
      for (std::size_t i = 0; i < chosen.declined.size(); ++i) {
        if (i != 0) text += ';';
        text += std::string{stage::strategy_name(chosen.declined[i].strategy)} + ':' +
                chosen.declined[i].reason;
      }
      if (chosen.declined.empty()) text += '-';
      text += '\t';
      auto const labels = plan.segment_labels(value.index);
      for (std::size_t i = 0; i < labels.size(); ++i) {
        if (i != 0) text += ',';
        text += labels[i];
      }
      if (labels.empty()) text += '-';
      text += '\n';
    }
    if (text.size() >= capacity) {
      copy_message("stage strategy list exceeds the buffer", lines, capacity);
      return CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
    }
    copy_message(text, lines, capacity);
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  } catch (StatusError const& error) {
    copy_message(error.what(), lines, capacity);
    return error.status();
  } catch (std::exception const& error) {
    copy_message(error.what(), lines, capacity);
    return -1;
  }
}

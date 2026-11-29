// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_binding.hpp"

#include "api_boundary.hpp"

#include <algorithm>
#include <string>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

bool insert_occurrence(ExactWkbDecodeOccurrences& set, std::uint64_t id) {
  if (set.contains(id)) return true;
  if (set.count >= set.ids.size()) return false;
  set.ids[set.count++] = id;
  return true;
}

std::optional<ExactWkbDecodeOccurrences> occurrence_set(
    std::span<std::uint64_t const> ids, std::size_t read_relation) {
  ExactWkbDecodeOccurrences result;
  for (auto const id : ids) {
    if (!insert_occurrence(result, id)) {
      throw StatusError(
          CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
          "stage program not executable: Read relation " +
              std::to_string(read_relation) + " decodes one column through more than " +
              std::to_string(kMaxEquivalentWkbDecodeOccurrences) +
              " geom_from_wkb occurrences");
    }
  }
  if (result.count == 0) return std::nullopt;
  std::sort(result.ids.begin(), result.ids.begin() + result.count);
  return result;
}

}

StageBinder::StageBinder(cugeo_geometry_cudf_program const& program, StagePlan const& plan,
                         std::pmr::memory_resource* resource)
    : plan_(plan), schema_(resource, program.descriptor()) {
  if (&plan.descriptor() != &program.descriptor()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage binder plan identity");
  }
  // The derived Read schema and the plan agree Read by Read, output id by
  // output id (Read op order is both the binding and the plan Read order).
  if (schema_.reads().size() != plan.reads().size()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage binder Read inventory");
  }
  for (std::size_t read = 0; read < schema_.reads().size(); ++read) {
    auto const relation = plan.reads()[read];
    auto const fields = plan.fields_of(relation);
    auto const mappings = schema_.fields_for_read(read);
    if (schema_.reads()[read].relation_id != plan.relations()[relation].relation_id ||
        mappings.size() != fields.size()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage binder Read relation");
    }
    for (std::size_t ordinal = 0; ordinal < fields.size(); ++ordinal) {
      if (mappings[ordinal].output_field_id != fields[ordinal].id) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage binder Read field");
      }
    }
  }
  hook_.state = this;
  hook_.bind = [](void const* state, cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_program* bound,
                  cugeo_geometry_cudf_execute_desc const& descriptor,
                  std::pmr::memory_resource* memory,
                  BindingNativeOps const& native_ops) {
    return static_cast<StageBinder const*>(state)->bind(context, bound, descriptor,
                                                        memory, native_ops);
  };
}

WkbFieldDemand StageBinder::read_mapping_demand(std::size_t read_index,
                                               std::size_t mapping_index) const {
  if (read_index >= plan_.reads().size()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage binder Read index");
  }
  auto const relation = plan_.reads()[read_index];
  if (plan_.read_field_decoded(relation, mapping_index)) {
    auto const occurrences =
        occurrence_set(plan_.decode_occurrences(relation, mapping_index), relation);
    if (!occurrences.has_value()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage binder decode occurrences");
    }
    std::optional<std::int32_t> srid;
    for (auto const& expression : plan_.expressions()) {
      if (expression.occurrence == occurrences->ids.front()) {
        if (expression.wkb_explicit_srid) srid = expression.wkb_srid;
        break;
      }
    }
    return {WkbFieldUse::decoded, *occurrences, srid,
            plan_.read_field_point_xy(relation, mapping_index)};
  }
  if (plan_.read_field_emptiness(relation, mapping_index) ||
      plan_.read_field_collection_member(relation, mapping_index)) {
    // Read raw as well: the WKB serves both.
    if (plan_.read_field_raw(relation, mapping_index)) {
      return {WkbFieldUse::raw, {}};
    }
    auto const occurrences =
        occurrence_set(plan_.decode_occurrences(relation, mapping_index), relation);
    if (!occurrences.has_value()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage binder decode occurrences");
    }
    std::optional<std::int32_t> srid;
    for (auto const& expression : plan_.expressions()) {
      if (expression.occurrence == occurrences->ids.front()) {
        if (expression.wkb_explicit_srid) srid = expression.wkb_srid;
        break;
      }
    }
    return {WkbFieldUse::prefer_wkb, *occurrences, srid};
  }
  if (!plan_.decode_occurrences(relation, mapping_index).empty()) {
    return {WkbFieldUse::raw, {}};
  }
  return {plan_.field_live(relation, mapping_index) ? WkbFieldUse::raw
                                                    : WkbFieldUse::unread,
          {}};
}

std::unique_ptr<ProgramTableBinding> StageBinder::bind(
    cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_program* program,
    cugeo_geometry_cudf_execute_desc const& descriptor, std::pmr::memory_resource* resource,
    BindingNativeOps const& native_ops) const {
  if (program == nullptr || &program->descriptor() != &plan_.descriptor()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage binder program identity");
  }
  WkbDecodeProof const proof{
      this, [](void const* state, std::size_t read_index, std::size_t mapping_index) {
        return static_cast<StageBinder const*>(state)->read_mapping_demand(
            read_index, mapping_index);
      }};
  auto binding = bind_program_tables(context, program, descriptor, resource, native_ops,
                                     schema_, proof);
  auto const inputs = binding->inputs();
  if (binding->has_geometry_occurrences()) {
    auto const selected = std::count_if(inputs.begin(), inputs.end(),
        [](auto const& input) { return input.geometry_occurrences != nullptr; });
    if (inputs.size() != 2 || selected != 2)
      throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "geometry occurrences require two paired inputs");
    auto const& left = *inputs[0].geometry_occurrences;
    auto const& right = *inputs[1].geometry_occurrences;
    if (left.row_count != right.row_count)
      throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, "paired geometry occurrence lengths");
    if (left.row_domain_owner.hi != right.row_domain_owner.hi ||
        left.row_domain_owner.lo != right.row_domain_owner.lo ||
        left.row_domain_version.hi != right.row_domain_version.hi ||
        left.row_domain_version.lo != right.row_domain_version.lo)
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, "paired geometry occurrence domain");
    std::optional<std::uint32_t> result_type;
    std::optional<std::size_t> result_expression;
    for (std::size_t index = 0; index < plan_.relations().size(); ++index) {
      auto const& relation = plan_.relations()[index];
      switch (relation.kind) {
        case RelKind::kRead: case RelKind::kProject: case RelKind::kSort: break;
        case RelKind::kWindow:
          if (relation.window_count != 1 || relation.item_count || relation.sort_count ||
              plan_.windows()[relation.first_window].kind != WindowKind::kRowNumber ||
              plan_.relations()[relation.input].kind != RelKind::kRead ||
              plan_.relations()[relation.input].field_count != 1)
            throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "geometry occurrences require ordered source ranks");
          break;
        case RelKind::kJoin: {
          auto ranked = [&](std::size_t side) {
            auto const& value = plan_.relations()[side];
            if (value.field_count != 2) return false;
            if (value.kind == RelKind::kWindow) return true;
            if (value.kind != RelKind::kProject || value.item_count != 2 ||
                plan_.relations()[value.input].kind != RelKind::kWindow) return false;
            auto const& rank = plan_.expressions()[plan_.items()[value.first_item + 1]];
            return rank.kind == ExprKind::kField && rank.field_ordinal == 1;
          };
          if (relation.condition == kNone || relation.right_constant || relation.left_join ||
              relation.semi_join || relation.anti_join || !ranked(relation.input) || !ranked(relation.right))
            throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "geometry occurrences require paired rank equality");
          auto const& condition = plan_.expressions()[relation.condition];
          if (condition.kind != ExprKind::kCall || condition.call != Call::kEqual)
            throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "geometry occurrences require matching source ranks");
          auto const arguments = plan_.call_arguments(condition);
          if (arguments.size() != 2 ||
              plan_.expressions()[arguments[0]].kind != ExprKind::kField ||
              plan_.expressions()[arguments[1]].kind != ExprKind::kField ||
              !((plan_.expressions()[arguments[0]].field_ordinal == 1 &&
                 plan_.expressions()[arguments[1]].field_ordinal == 3) ||
                (plan_.expressions()[arguments[0]].field_ordinal == 3 &&
                 plan_.expressions()[arguments[1]].field_ordinal == 1)))
            throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "geometry occurrences require matching source ranks");
          break;
        }
        case RelKind::kResult:
          if (relation.field_count != 1)
            throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "geometry occurrences require one result");
          result_type = plan_.fields_of(index)[0].type.logical;
          if (auto const& projection = plan_.relations()[relation.input];
              projection.kind == RelKind::kProject && projection.item_count == 1)
            result_expression = plan_.items()[projection.first_item];
          break;
        default:
          throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "geometry occurrences require whole paired projection");
      }
    }
    std::size_t operations{};
    for (auto const& expression : plan_.expressions()) {
      if (expression.kind != ExprKind::kCall) continue;
      auto const arguments = plan_.arguments().subspan(expression.first_argument,
                                                       expression.argument_count);
      bool geometry_argument = false;
      for (auto argument : arguments)
        geometry_argument |= plan_.expressions()[argument].type.logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY;
      auto const paired = expression.call == Call::kIntersects || expression.call == Call::kDistance;
      if (geometry_argument && !paired)
        throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "geometry occurrences require paired Intersects or Distance");
      if (paired) {
        if (expression.constant || arguments.size() != 2 ||
            plan_.expressions()[arguments[0]].constant || plan_.expressions()[arguments[1]].constant ||
            plan_.expressions()[arguments[0]].kind != ExprKind::kField ||
            plan_.expressions()[arguments[1]].kind != ExprKind::kField ||
            plan_.expressions()[arguments[0]].field_ordinal != 0 ||
            plan_.expressions()[arguments[1]].field_ordinal != 2)
          throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "geometry occurrences require per-row operands");
        auto const expected = expression.call == Call::kIntersects ? CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN : CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64;
        if (result_type != expected)
          throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "geometry occurrences require the paired result type");
        if (expression.call == Call::kDistance &&
            result_expression != static_cast<std::size_t>(&expression - plan_.expressions().data()))
          throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "geometry occurrences require the Distance result");
        ++operations;
      }
    }
    if (operations != 1)
      throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "geometry occurrences require one paired operation");
    for (std::size_t read = 0; read < inputs.size(); ++read) {
      std::size_t geometries{};
      for (auto const& field : binding->fields_for_read(read)) {
        if (field.fulfillment == BoundFieldFulfillment::unread) continue;
        if (field.kind != BoundFieldKind::geometry)
          throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "geometry occurrences do not select ordinary fields");
        ++geometries;
      }
      if (geometries != 1)
        throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "geometry occurrences require one geometry per input");
    }
  }
  return binding;
}

}

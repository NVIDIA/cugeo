// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "stage_plan/stage_values.hpp"

#include <cstdint>
#include <initializer_list>
#include <optional>
#include <utility>

namespace cugeo::geometry::cudf::detail::stage::values_internal {

// The SDK's description of `handle`; raises the mapped SDK status, naming
// `subject`, on inspection failure.
[[nodiscard]] cugeo_geometry_cuda_geometry_info inspected_geometry(Env& env, cugeo_geometry_cuda_geometry* handle,
                                                     char const* subject);

// One byte per row of `geometry`'s handle, nonzero at the rows `relation`
// reads (a constant reads its constant_row alone): a derivation reads only
// those, so a row the relation filtered out, or another row of a constant's
// handle, is never refused. Empty when the relation reads every row in
// order, or when a constant's handle holds its constant_row alone.
// Uses env.stream and env.mr; keep the mask through the SDK call.
[[nodiscard]] std::unique_ptr<::cudf::column> selected_rows(
    Env& env, Frame const& relation, GeometryColumn const& geometry);

// Adopts a successful SDK output with one row per source handle row in the
// same order, caller-supplied identity (source SRID) and kind/family facts.
// Preserves source's NULL/constant state, alignment and carried
// IDs, and owns the output past breakers. Releases derived on failure;
// the caller supplies complete facts or conservative pending bounds.
[[nodiscard]] Column publish_row_preserving_geometry(
    Column const& source, CarriedGeometry::Owned derived,
    cugeo_geometry_cuda_geometry_identity const& identity, cugeo_geometry_cuda_geometry_info const& info);

// The key of the geometry `expression` computes, with call parameters
// `variant`, from `operands` (one or two), or nullopt unless every operand is
// a non-NULL constant whose handle the execution keeps: a streamed chunk's
// borrowed handle is released with its chunk.
[[nodiscard]] std::optional<ConstantGeometryKey> constant_geometry_key(
    Expr const& expression, std::uint64_t variant,
    std::initializer_list<GeometryColumn const*> operands);

// The geometry this execution computed for `key`, or null.
[[nodiscard]] ConstantGeometry const* computed_constant(Env& env, ConstantGeometryKey const& key);

// Records `value`, computed from `operands` (the operands `key` was made
// from), as the geometry of `key` for the rest of the execution.
void remember_constant(Env& env, ConstantGeometryKey const& key, Column const& value,
                       std::initializer_list<GeometryColumn const*> operands,
                       std::shared_ptr<::cudf::column const> contacts = {});

// Ids for `rows` positional rows (UINT64 0..rows-1 above env.positional_ids,
// which advances past them): unique within the execution, held by no frame.
[[nodiscard]] std::shared_ptr<::cudf::column> fresh_positional_ids(Env& env,
                                                                 ::cudf::size_type rows);

// Adopts a successful SDK output, inspected as `info`, whose row i is relation
// row i of a relation of `rows` rows (GeometryColumn::positional): fresh ids,
// the kind and families `info` reports and caller-supplied identity. Owns the
// output past breakers. CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE when `info` does not hold
// `rows` rows; releases `geometry` on failure.
[[nodiscard]] Column publish_positional_geometry(Env& env, CarriedGeometry::Owned geometry,
                                                 cugeo_geometry_cuda_geometry_info const& info,
                                                 cugeo_geometry_cuda_geometry_identity const& identity,
                                                 ::cudf::size_type rows);

// publish_positional_geometry of `geometry` (owned, `rows` rows, labelled 0)
// with each row labelled by `labels` (INT32, `rows` long, NULL exactly where
// the row is NULL): one uniform SRID when the labels agree (0 without any),
// else per value. The labels are observed, not declared
// (GeometryColumn::unconstrained_labels). `identity` supplies the version.
// Releases `geometry` on failure.
[[nodiscard]] Column publish_labelled_geometry(Env& env, CarriedGeometry::Owned geometry,
                                               cugeo_geometry_cuda_geometry_identity identity,
                                               ::cudf::column_view labels, ::cudf::size_type rows);

// The first row where `low` and `high` (INT32, equal length, NULL together)
// differ, as (low, high); none when every row agrees. One comparison, one
// first-row search and a host read; two scalar reads only when they differ.
[[nodiscard]] std::optional<std::pair<std::int32_t, std::int32_t>> differing_labels(
    Env& env, ::cudf::column_view low, ::cudf::column_view high);

// Row constant_row of the non-NULL constant `geometry` for each row of a
// relation of `rows` rows, gathered once into owned positional geometry
// (publish_positional_geometry) with a fresh identity of its SRID. For a
// value the plan says varies by row, held as one row on this page.
[[nodiscard]] Column positional_constant_geometry(Env& env, GeometryColumn const& geometry,
                                                  ::cudf::size_type rows);

// A NULL constant geometry for a relation of `rows` rows, carrying fresh ids
// and no geometry (pending_null_ids), so a frame keeping it has the lineage of
// a positional result.
[[nodiscard]] Column positional_null_geometry(Env& env, ::cudf::size_type rows);

}

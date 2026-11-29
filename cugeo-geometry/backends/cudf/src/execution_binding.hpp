// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "program_records.hpp"
#include "table_records.hpp"
#include "verified_geometry.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <memory_resource>
#include <optional>
#include <span>
#include <vector>

namespace cugeo::geometry::cudf::detail {

enum class BoundFieldKind : std::uint8_t {
  ordinary = 1,
  geometry = 2,
};

enum class BoundFieldFulfillment : std::uint8_t {
  direct = 1,
  source_adapter_wkb_decode = 2,
  // A Binary field its Read never reads, bound to the decoded geometry the
  // input carries in its place: the Read publishes no value for it.
  unread = 3,
};

inline constexpr std::size_t kMaxEquivalentWkbDecodeOccurrences = 8;

struct ExactWkbDecodeOccurrences final {
  std::array<std::uint64_t, kMaxEquivalentWkbDecodeOccurrences> ids{};
  std::size_t count{};

  [[nodiscard]] std::span<std::uint64_t const> occurrences() const noexcept {
    return {ids.data(), count};
  }

  [[nodiscard]] bool contains(std::uint64_t occurrence_id) const noexcept;
};

struct BindingNativeOps final {
  bool (*ordinary_coherent)(void const* native_state, std::size_t ordinal,
                            ColumnPreflight const& metadata) noexcept;
  bool (*geometry_evidence)(void const* native_state, std::size_t ordinal,
                            VerifiedGeometryFacts* output) noexcept;
};

// One binding input: the table one Read binds (two Reads of one source may
// bind one table, each in its own slot) and that Read's relation ID.
struct BoundInputSlot final {
  cugeo_geometry_cudf_table* table{};
  std::uint64_t rows{};
  std::uint64_t read_id{};
  cugeo_geometry_cudf_geometry_occurrences const* geometry_occurrences{};
};

struct BoundFieldMapping final {
  BoundFieldKind kind{};
  std::size_t table_field_ordinal{};
  std::uint32_t table_field_id{};
  std::uint32_t output_field_id{};
  BoundFieldFulfillment fulfillment{BoundFieldFulfillment::direct};
  std::uint64_t fulfillment_occurrence_id{};
  std::uint32_t geometry_family_mask{};
  std::uint32_t geometry_axes{};
  std::int32_t geometry_srid{};
  std::array<std::uint64_t, kMaxEquivalentWkbDecodeOccurrences>
      fulfillment_occurrence_ids{};
  std::size_t fulfillment_occurrence_count{};
  std::uint32_t wkb_declared_family_mask{};

  [[nodiscard]] bool fulfills_occurrence(
      std::uint64_t occurrence_id) const noexcept;
};

struct BoundRead final {
  std::uint64_t relation_id{};
  std::size_t input_index{};
  std::size_t field_offset{};
  std::size_t field_count{};
};

// How one Read mapping of a Binary source field uses its value.
enum class WkbFieldUse : std::uint8_t {
  unread = 1,   // nothing reads it: bound to whichever form the input carries
  raw = 2,      // read as Binary: needs the WKB column
  decoded = 3,  // read only through exact geom_from_wkb decodes
  // Prefer WKB for in-program decoding or header reads; a source that only
  // carries decoded geometry fulfils these exact geom_from_wkb occurrences.
  prefer_wkb = 4,
};

struct WkbFieldDemand final {
  WkbFieldUse use{WkbFieldUse::raw};
  // The decodes a source adapter's sidecar fulfils (decoded and prefer_wkb).
  ExactWkbDecodeOccurrences occurrences{};
  // Explicit requested label; unary decode takes its labels from records.
  std::optional<std::int32_t> srid{};
  bool point_xy{};
};

// Which form of a Binary source field each Read mapping needs. A binding asks
// once per Read mapping of a Binary field; an input whose Reads need both
// forms must carry both (a Binary column and the geometry decoded from it,
// sharing the field id). Stage programs use the StagePlan's READ-stage proof
// and field liveness (stage_plan/stage_binding.hpp).
struct WkbDecodeProof final {
  void const* state{};
  WkbFieldDemand (*read_mapping)(void const* state, std::size_t read_index,
                                 std::size_t mapping_index){};
};

class ProgramTableBinding final {
 public:
  ProgramTableBinding(ProgramTableBinding const&) = delete;
  ProgramTableBinding& operator=(ProgramTableBinding const&) = delete;
  ProgramTableBinding(ProgramTableBinding&&) = delete;
  ProgramTableBinding& operator=(ProgramTableBinding&&) = delete;
  ~ProgramTableBinding() noexcept;

  [[nodiscard]] cugeo_geometry_cudf_program* program() const noexcept { return program_; }
  [[nodiscard]] bool has_geometry_occurrences() const noexcept { return !occurrences_.empty(); }
  // Releases the retained input tables and forgets the slots, Reads and
  // field mappings that name them; the program stays retained. For a binding
  // whose execution is retired and whose result copied what it needed.
  void release_tables() noexcept;
  [[nodiscard]] std::span<BoundInputSlot const> inputs() const noexcept {
    return inputs_;
  }
  [[nodiscard]] std::span<BoundRead const> reads() const noexcept { return reads_; }
  [[nodiscard]] std::span<BoundFieldMapping const> fields_for_read(
      std::size_t read_index) const noexcept;

 private:
  friend std::unique_ptr<ProgramTableBinding> bind_program_tables(
      cugeo_geometry_cudf_context*, cugeo_geometry_cudf_program*, cugeo_geometry_cudf_execute_desc const&,
      std::pmr::memory_resource*, BindingNativeOps const&,
      ProgramBindingSchema const&, WkbDecodeProof const&);
  friend std::unique_ptr<ProgramTableBinding> retain_program_binding(
      cugeo_geometry_cudf_program*, std::pmr::memory_resource*);

  explicit ProgramTableBinding(std::pmr::memory_resource* resource)
      : inputs_(resource), retained_tables_(resource), reads_(resource),
        fields_(resource), occurrence_owners_(resource), occurrences_(resource) {}

  cugeo_geometry_cudf_program* program_{};
  std::pmr::vector<BoundInputSlot> inputs_;
  std::pmr::vector<cugeo_geometry_cudf_table*> retained_tables_;
  std::pmr::vector<BoundRead> reads_;
  std::pmr::vector<BoundFieldMapping> fields_;
  std::pmr::vector<cugeo_geometry_cudf_external_owner*> occurrence_owners_;
  std::pmr::vector<cugeo_geometry_cudf_geometry_occurrences> occurrences_;
  bool owns_retains_{};
};

// Builds a retained immutable binding in canonical program-input order against
// an explicit Read schema (describing `program`'s Reads in descriptor order)
// and decode proof. The operation is CPU-only and performs no device query,
// allocation, wait, or work submission. `native_ops` is a narrow evidence seam
// for hostile CPU tests.
[[nodiscard]] std::unique_ptr<ProgramTableBinding> bind_program_tables(
    cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_program* program,
    cugeo_geometry_cudf_execute_desc const& descriptor, std::pmr::memory_resource* resource,
    BindingNativeOps const& native_ops, ProgramBindingSchema const& schema,
    WkbDecodeProof const& proof);

// A binding of no input that retains `program` alone, for a result that
// reads no input table: its columns are copies or CugeoGeometryCuda geometry
// exports, as a whole result's are once release_tables() drops its inputs
// (a result stream's batches, which outlive the execution). CPU-only.
[[nodiscard]] std::unique_ptr<ProgramTableBinding> retain_program_binding(
    cugeo_geometry_cudf_program* program, std::pmr::memory_resource* resource);

}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "native_context_state.hpp"
#include "logical_type_contract.hpp"
#include "native_table_admission.hpp"
#include "table_materialization_ops.hpp"
#include "table_validation.hpp"
#include "source_metadata.hpp"

#include <cudf/column/column_view.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <rmm/device_buffer.hpp>

#include <cugeo/geometry/cuda/cuda_interop.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail {

// The libcudf type of a canonical Decimal of `precision` (1 to 38), whose
// width is decimal_value_bytes (logical_type_contract.hpp).
constexpr ::cudf::type_id decimal_type_id(std::int32_t precision) noexcept {
  return decimal_value_bytes(precision) == 16 ? ::cudf::type_id::DECIMAL128
                                              : ::cudf::type_id::DECIMAL64;
}

struct NativeDeviceAllocationEvidence final {
  std::uintptr_t allocation_base{};
  std::uint64_t allocation_bytes{};
  std::uintptr_t owner_key{};
};

struct NativeOrdinaryField final {
  std::uint32_t field_id{};
  std::uint32_t logical_type{};
  bool nullable{};
  std::uint64_t null_count{};
  ::cudf::column_view view;
  NativeDeviceAllocationEvidence values_allocation{};
  NativeDeviceAllocationEvidence validity_allocation{};
  NativeDeviceAllocationEvidence text_offsets_allocation{};
  NativeDeviceAllocationEvidence text_chars_allocation{};
  // Set once release_parquet_column freed this column's device storage; the
  // view is then an all-null EMPTY placeholder and no allocation evidence
  // remains.
  bool storage_released{};
  // A registered source column with no device storage: an opaque column,
  // such as a decimal of precision above 38. Its view is the same
  // placeholder.
  bool unrepresented{};
  // A source column stored solely as canonical SDK geometry (SourceGeometry).
  // Its view is the same placeholder; an ordinary column selection exports ISO WKB.
  bool decoded{};
};

// The rows of a provider geometry field whose decode admitted a malformed
// record as a NULL row (cugeo_geometry_cudf_provider_geometry_sidecar_desc::rejected): a
// UINT8 view over the table's copy, nonzero for a rejected row, interpreted
// under encoding with its status and diagnostic context.
struct GeometryRejections final {
  ::cudf::column_view rows;
  cugeo_geometry_cudf_status status{CUGEO_GEOMETRY_CUDF_SUCCESS};
  cugeo_geometry_cudf_rejection_encoding encoding{CUGEO_GEOMETRY_CUDF_REJECTION_UNIFORM};
  std::string message;
};

// A source column's original geometry, owned by CugeoGeometryCuda rather than the
// input envelope. A WKB decode has its actual report; direct adoption and
// gather have no decode report. Holds one
// reference to the geometry.
class SourceGeometry final {
 public:
  SourceGeometry(std::size_t ordinal, cugeo_geometry_cuda_geometry* geometry, cugeo_geometry_cuda_geometry_info const& info,
                 std::optional<cugeo_geometry_cuda_cuda_wkb_decode_report> report, std::uint32_t kind,
                 std::uint32_t flags, std::int32_t srid,
                 std::optional<bool> nonempty_multipolygon = std::nullopt) noexcept
      : ordinal_{ordinal},
        geometry_{geometry},
        info_{info},
        report_{report},
        kind_{kind},
        flags_{flags},
        srid_{srid},
        nonempty_multipolygon_{nonempty_multipolygon} {}
  SourceGeometry(SourceGeometry const&) = delete;
  SourceGeometry& operator=(SourceGeometry const&) = delete;
  SourceGeometry(SourceGeometry&& other) noexcept
      : ordinal_{other.ordinal_},
        geometry_{std::exchange(other.geometry_, nullptr)},
        info_{other.info_},
        report_{other.report_},
        kind_{other.kind_},
        flags_{other.flags_},
        srid_{other.srid_},
        nonempty_multipolygon_{other.nonempty_multipolygon_} {}
  SourceGeometry& operator=(SourceGeometry&&) = delete;
  ~SourceGeometry() {
    if (geometry_ != nullptr) cugeo_geometry_cuda_geometry_release(geometry_);
  }

  [[nodiscard]] std::size_t ordinal() const noexcept { return ordinal_; }
  [[nodiscard]] cugeo_geometry_cuda_geometry* geometry() const noexcept { return geometry_; }
  [[nodiscard]] cugeo_geometry_cuda_geometry_info const& info() const noexcept { return info_; }
  [[nodiscard]] std::optional<cugeo_geometry_cuda_cuda_wkb_decode_report> const& report() const noexcept {
    return report_;
  }
  [[nodiscard]] std::uint32_t kind() const noexcept { return kind_; }
  [[nodiscard]] std::uint32_t flags() const noexcept { return flags_; }
  [[nodiscard]] std::int32_t srid() const noexcept { return srid_; }
  // A storage fact, independent of declared families and axes. Only absence
  // of a nonempty MultiPolygon is preserved by a proper subset.
  [[nodiscard]] std::optional<bool> nonempty_multipolygon() const noexcept {
    return nonempty_multipolygon_;
  }
  void seal_nonempty_multipolygon(bool value) noexcept { nonempty_multipolygon_ = value; }
  [[nodiscard]] bool needs_multipolygon_fact() const noexcept {
    constexpr auto polygonal = CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON;
    constexpr auto supported = CUGEO_GEOMETRY_CUDA_FAMILY_POINT | CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING | polygonal;
    return info_.rows != 0 && info_.axes_mask == CUGEO_GEOMETRY_CUDA_AXES_MASK_XY &&
           (info_.family_mask & ~supported) == 0 &&
           (info_.family_mask & CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING) != 0 &&
           (info_.family_mask & CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON) != 0;
  }
  // Keeps the reference unreleased, for a table whose pending work may
  // still read the geometry.
  void abandon() noexcept { geometry_ = nullptr; }

 private:
  std::size_t ordinal_;
  cugeo_geometry_cuda_geometry* geometry_;
  cugeo_geometry_cuda_geometry_info info_;
  std::optional<cugeo_geometry_cuda_cuda_wkb_decode_report> report_;
  std::uint32_t kind_;
  std::uint32_t flags_;
  std::int32_t srid_;
  std::optional<bool> nonempty_multipolygon_;
};

// Seal exceptional mixed-column storage facts with one readback across all
// unsealed columns. Non-eager sources retain either verdict without refusal.
void seal_source_geometry_facts(NativeContextState&, std::span<SourceGeometry>);
// Count NULLs and seal any missing storage facts in the same readback.
[[nodiscard]] std::vector<std::uint64_t> geometry_null_counts(
    NativeContextState&, std::span<SourceGeometry>, ::cudf::size_type rows);

// Additional device storage a source table owns besides its Parquet columns
// or borrowed producer buffers: normalized and copied columns and owned buffers (validity masks,
// rebased offsets, unpacked values). owned_bytes is their total, charged to
// the context input envelope. geometries are the decoded columns, charged to
// CugeoGeometryCuda.
struct SourceTableStorage final {
  std::vector<std::unique_ptr<::cudf::column>> columns;
  std::vector<rmm::device_buffer> buffers;
  std::vector<SourceGeometry> geometries;
  std::uint64_t owned_bytes{};
};

// Retains the native file's private member-preserving WKB transport. Decode
// failure throws before any bytes can be published as an ISO value column.
// `chars_bytes` bounds the payload; flags select declared or record SRIDs;
// `record_labels` holds them per value.
[[nodiscard]] SourceGeometry retain_source_geometry(
    NativeContextState&, std::size_t ordinal, ::cudf::column_view,
    std::int64_t chars_bytes, std::int32_t srid, std::uint32_t family_mask,
    std::uint32_t axes, ::cuda::stream_ref, std::uint32_t decode_flags = 0,
    bool record_labels = false);

constexpr bool source_geometry_families_valid(std::uint32_t mask) noexcept {
  return (mask & ~(CUGEO_GEOMETRY_CUDF_FAMILY_POINT | CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON)) == 0;
}

struct NativeMaterializationEvidence final {
  std::uint64_t owned_device_bytes{};
  std::uint64_t charged_device_bytes{};
  std::uint64_t owned_value_bytes{};
  std::uint64_t owned_validity_bytes{};
  std::uint64_t ordinary_fields{};
};

struct NativeMaterializationRetirementTelemetry final {
  std::uint64_t quarantined_states{};
  std::uint64_t stream_retirement_errors{};
  std::uint64_t primary_context_errors{};
};

[[nodiscard]] NativeMaterializationRetirementTelemetry
native_materialization_retirement_telemetry() noexcept;
void reset_native_materialization_retirement_telemetry() noexcept;

class NativeTableState final {
 public:
  NativeTableState(NativeTableState const&) = delete;
  NativeTableState& operator=(NativeTableState const&) = delete;
  NativeTableState(NativeTableState&&) = delete;
  NativeTableState& operator=(NativeTableState&&) = delete;
  ~NativeTableState() noexcept;

  [[nodiscard]] ::cudf::table_view const& table_view() const noexcept {
    return *table_view_;
  }
  [[nodiscard]] std::vector<NativeOrdinaryField> const& fields() const noexcept {
    return fields_;
  }
  [[nodiscard]] NativeMaterializationEvidence evidence() const noexcept {
    return evidence_;
  }
  [[nodiscard]] NativeTableAdmission const& admission() const noexcept {
    return *admission_;
  }
  [[nodiscard]] std::span<VerifiedGeometryField const>
  verified_geometries() const noexcept {
    return admission_ == nullptr
             ? std::span<VerifiedGeometryField const>{}
             : admission_->verified_geometries();
  }
  // The rejections of verified_geometries()[ordinal], or null when its
  // decode admitted no row.
  [[nodiscard]] GeometryRejections const* geometry_rejections(
      std::size_t ordinal) const noexcept {
    return ordinal < geometry_rejections_.size() &&
                   geometry_rejections_[ordinal].status != CUGEO_GEOMETRY_CUDF_SUCCESS
               ? &geometry_rejections_[ordinal]
               : nullptr;
  }
  [[nodiscard]] SourceTableMetadata const* source_metadata() const noexcept {
    return source_metadata_ ? &*source_metadata_ : nullptr;
  }
  // The decoded geometry of source column `ordinal`, or null when the
  // column keeps its values (NativeOrdinaryField::decoded).
  [[nodiscard]] SourceGeometry const* source_geometry(std::size_t ordinal) const noexcept;
  // Frees the device storage of one Binary column of an adopted Parquet table
  // and returns its bytes to the context input envelope. The caller proves
  // that nothing else can observe the table (it holds the only reference)
  // and that every consumer of the column has completed. Returns the freed
  // bytes.
  std::uint64_t release_parquet_column(std::size_t ordinal);
  // Catastrophic stream retirement failed. Preserve every CUDA dependency and
  // external lifetime instead of running destructors against in-flight work.
  void quarantine_pending_work() noexcept;
  std::vector<std::uint8_t>& stage_host_bytes(std::size_t size);
  DeviceValidationStatus& stage_validation_status();

 private:
  friend std::unique_ptr<NativeTableState> materialize_native_table(
      std::unique_ptr<NativeTableAdmission>, TableMaterializationOps const&);
  friend std::unique_ptr<NativeTableState> adopt_parquet_table(
      NativeContextState&, std::unique_ptr<::cudf::table>,
      SourceTableMetadata, std::vector<NativeOrdinaryField>, std::vector<SourceGeometry>);
  friend std::unique_ptr<NativeTableState> adopt_source_table(
      NativeContextState&, ::cudf::size_type, SourceTableMetadata,
      std::vector<NativeOrdinaryField>, SourceTableStorage);

  struct OwnedBuffer final {
    MaterializedBuffer value{};
    TableMaterializationOps const* ops{};
    ::cuda::stream_ref stream;

    OwnedBuffer(MaterializedBuffer buffer, TableMaterializationOps const& selected,
                ::cuda::stream_ref selected_stream) noexcept
        : value(buffer), ops(&selected), stream(selected_stream) {}
    OwnedBuffer(OwnedBuffer const&) = delete;
    OwnedBuffer& operator=(OwnedBuffer const&) = delete;
    OwnedBuffer(OwnedBuffer&& other) noexcept
        : value(other.value), ops(other.ops), stream(other.stream) {
      other.value = {};
    }
    OwnedBuffer& operator=(OwnedBuffer&&) = delete;
    ~OwnedBuffer() noexcept {
      if (value.owner != nullptr) ops->destroy(&value, stream);
    }
    void abandon() noexcept { value = {}; }
  };

  NativeTableState(NativeContextState& context,
                   std::unique_ptr<NativeTableAdmission> admission,
                   TableMaterializationOps const& ops,
                   ::cuda::stream_ref stream) noexcept
      : context_(&context), admission_(std::move(admission)), ops_(&ops),
        stream_(stream) {}
  NativeTableState(NativeContextState& context, ::cuda::stream_ref stream) noexcept
      : context_(&context), ops_(&real_table_materialization_ops()),
        stream_(stream) {}

  NativeContextState* context_{};
  // Declared before buffers: after the destructor body clears views and
  // buffers, admission retires producer evidence and the combined reservation.
  std::unique_ptr<NativeTableAdmission> admission_;
  std::unique_ptr<persistent_input_reservation> owned_input_reservation_;
  TableMaterializationOps const* ops_{};
  ::cuda::stream_ref stream_;
  std::vector<OwnedBuffer> buffers_;
  std::vector<std::unique_ptr<std::vector<std::uint8_t>>> host_staging_;
  std::vector<std::unique_ptr<DeviceValidationStatus>> validation_staging_;
  std::vector<NativeOrdinaryField> fields_;
  std::vector<GeometryRejections> geometry_rejections_;
  std::unique_ptr<::cudf::table> owned_table_;
  SourceTableStorage owned_storage_;
  std::optional<SourceTableMetadata> source_metadata_;
  std::optional<::cudf::table_view> table_view_;
  NativeMaterializationEvidence evidence_{};
  bool requires_stream_retirement_{};
};

[[nodiscard]] std::unique_ptr<NativeTableState> materialize_native_table(
    std::unique_ptr<NativeTableAdmission> prepared_admission,
    TableMaterializationOps const& ops = real_table_materialization_ops());
[[nodiscard]] std::unique_ptr<NativeTableState> adopt_parquet_table(
    NativeContextState&, std::unique_ptr<::cudf::table>, SourceTableMetadata,
    std::vector<NativeOrdinaryField>, std::vector<SourceGeometry> = {});
// A charge of `bytes` (nonzero) owned device bytes to the context input
// envelope, held until the reservation is destroyed: CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, or
// CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED when the coordinator could not record it, naming
// `subject`, when refused.
[[nodiscard]] persistent_input_reservation admit_owned_input(NativeContextState&,
                                                             std::uint64_t bytes,
                                                             char const* subject);
// A registered source table (cugeo_geometry_cudf_table_import_arrow) or a selection of one
// (cugeo_geometry_cudf_table_select_source_columns) of `rows` rows: `fields` (one per
// metadata column, in order) view `storage` and borrowed memory the caller
// keeps live through the table's storage owners. storage.owned_bytes is
// admitted to the context input envelope (CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED or
// CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED when refused). Every device write into the storage
// must be complete.
[[nodiscard]] std::unique_ptr<NativeTableState> adopt_source_table(
    NativeContextState&, ::cudf::size_type rows, SourceTableMetadata,
    std::vector<NativeOrdinaryField>, SourceTableStorage);

// A table copied from `preflight` on the context's resource (copy_table) that
// owns `state`, which it destroys at its last release. When the copy fails,
// `state` is destroyed before the error propagates.
[[nodiscard]] cugeo_geometry_cudf_table* copy_native_table(cugeo_geometry_cudf_context* context,
                                             TablePreflight const& preflight,
                                             std::unique_ptr<NativeTableState> state);

}

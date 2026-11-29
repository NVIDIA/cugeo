// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Provider orchestration of the plan-then-emit text geometry readers (WKT and
// GeoJSON columns): descriptor checks, one planning scratch allocation, one
// host read of the planning packet, then emission into provider-owned
// storage.
#include "cuda_cpp_internal.hpp"

#include "../geometry/region_layout.h"
#include "../io/geojson_read.h"
#include "../io/wkt_read.h"

#include <cstddef>
#include <cstdio>

namespace cugeo_geometry_cuda::cuda_cpp {
namespace {

struct ProducerEvent {
    CUevent value = nullptr;
    ProducerEvent() { driver(cuEventCreate(&value, CU_EVENT_DISABLE_TIMING)); }
    ~ProducerEvent() {
        if (value) cuEventDestroy(value);
    }
};

// Shared row-status meanings (text_reader.h: WKT numbering).
const char* shared_reason(unsigned status) {
    switch (status) {
    case CUGEO_GEOMETRY_CUDA_WKT_ROW_INVALID_NUMBER: return "invalid decimal ordinate";
    case CUGEO_GEOMETRY_CUDA_WKT_ROW_CARDINALITY: return "too few or too many coordinates for its family";
    case CUGEO_GEOMETRY_CUDA_WKT_ROW_UNCLOSED_RING: return "polygon ring is not XY-closed";
    case CUGEO_GEOMETRY_CUDA_WKT_ROW_NONFINITE: return "ordinate overflows binary64";
    case CUGEO_GEOMETRY_CUDA_WKT_ROW_GEOMETRY_COLLECTION: return "unsupported geometry family GeometryCollection";
    case CUGEO_GEOMETRY_CUDA_WKT_ROW_BAD_OFFSETS: return "row offsets outside the character buffer";
    case CUGEO_GEOMETRY_CUDA_WKT_ROW_UNSUPPORTED_FAMILY: return "geometry family not admitted by the requested kind";
    default: return "rejected row";
    }
}

struct WktFormat {
    using Desc = cugeo_geometry_cuda_cuda_wkt_column_desc;
    static constexpr const char* name = "WKT";
    static constexpr uint32_t offsets_int64 = CUGEO_GEOMETRY_CUDA_WKT_OFFSETS_INT64, invalid_as_null = CUGEO_GEOMETRY_CUDA_WKT_INVALID_AS_NULL,
                              admit_rejected = CUGEO_GEOMETRY_CUDA_WKT_ADMIT_REJECTED, row_spans = 0;
    static int ready() { return cugeo_geometry_cuda_cpp_wkt_ready(); }
    // A row without an EWKT SRID inherits the caller's binding: any SRID.
    static void check_identity(const cugeo_geometry_cuda_geometry_identity&) {}
    static int plan(const uint8_t* chars, uint64_t chars_bytes, const void* offsets, uint32_t width,
                    const uint8_t* validity, uint64_t bit_offset, uint64_t rows, int32_t srid, uint32_t kind,
                    uint8_t* row_status, uint32_t* row_info, cugeo_geometry_cuda_cpp_text_counts* counts,
                    cugeo_geometry_cuda_cpp_text_status* status, void* scratch, uint64_t scratch_bytes, void* stream,
                    uint64_t* launches, uint32_t flags) {
        return cugeo_geometry_cuda_cpp_wkt_plan_rows(chars, chars_bytes, offsets, width, validity, bit_offset, rows, srid, kind,
                                       row_status, row_info, counts, status, scratch, scratch_bytes, stream, launches, flags);
    }
    template <class... A>
    static int emit(A... args) { return cugeo_geometry_cuda_cpp_wkt_emit(args...); }
    static const char* reason(unsigned status) {
        switch (status) {
        case CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED: return "malformed WKT";
        case CUGEO_GEOMETRY_CUDA_WKT_ROW_DIMENSION: return "inconsistent ordinate count";
        case CUGEO_GEOMETRY_CUDA_WKT_ROW_SRID_MISMATCH: return "EWKT SRID differs from the column SRID";
        default: return shared_reason(status);
        }
    }
    static cugeo_geometry_cuda_status failure(unsigned status) {
        switch (status) {
        case CUGEO_GEOMETRY_CUDA_WKT_ROW_GEOMETRY_COLLECTION:
        case CUGEO_GEOMETRY_CUDA_WKT_ROW_UNSUPPORTED_FAMILY: return CUGEO_GEOMETRY_CUDA_UNSUPPORTED;
        case CUGEO_GEOMETRY_CUDA_WKT_ROW_SRID_MISMATCH: return CUGEO_GEOMETRY_CUDA_CRS_MISMATCH;
        default: return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
        }
    }
};

struct GeoJsonFormat {
    using Desc = cugeo_geometry_cuda_cuda_geojson_column_desc;
    static constexpr const char* name = "GeoJSON";
    static constexpr uint32_t offsets_int64 = CUGEO_GEOMETRY_CUDA_GEOJSON_OFFSETS_INT64,
                              invalid_as_null = CUGEO_GEOMETRY_CUDA_GEOJSON_INVALID_AS_NULL, admit_rejected = 0,
                              row_spans = CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_SPANS;
    static int ready() { return cugeo_geometry_cuda_cpp_geojson_ready(); }
    // RFC 7946: GeoJSON coordinates are OGC CRS84 (SRID 4326) whether or not
    // a legacy "crs" member names it; no other binding exists.
    static void check_identity(const cugeo_geometry_cuda_geometry_identity& identity) {
        require(identity.srid == 4326, CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,
                "GeoJSON is OGC CRS84 (RFC 7946): identity.srid must be 4326");
    }
    static int plan(const uint8_t* chars, uint64_t chars_bytes, const void* offsets, uint32_t width,
                    const uint8_t* validity, uint64_t bit_offset, uint64_t rows, int32_t srid, uint32_t kind,
                    uint8_t* row_status, uint32_t* row_info, cugeo_geometry_cuda_cpp_text_counts* counts,
                    cugeo_geometry_cuda_cpp_text_status* status, void* scratch, uint64_t scratch_bytes, void* stream,
                    uint64_t* launches, uint32_t flags) {
        return cugeo_geometry_cuda_cpp_geojson_plan_rows(chars, chars_bytes, offsets, width, validity, bit_offset, rows, srid,
                                           kind, row_status, row_info, counts, status, scratch, scratch_bytes, stream,
                                           launches, flags);
    }
    template <class... A>
    static int emit(A... args) { return cugeo_geometry_cuda_cpp_geojson_emit(args...); }
    static const char* reason(unsigned status) {
        switch (status) {
        case CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED: return "not a GeoJSON geometry object (JSON syntax or coordinates structure)";
        case CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_DIMENSION: return "position with other than 2 or 3 numbers, or mixed dimensions";
        case CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_CRS: return "legacy crs member other than OGC CRS84";
        case CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_TYPE: return "missing or unknown geometry type";
        case CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_NESTING: return "JSON nesting deeper than 128 levels";
        case CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_DUPLICATE_MEMBER: return "duplicate type, coordinates or crs member";
        default: return shared_reason(status);
        }
    }
    static cugeo_geometry_cuda_status failure(unsigned status) {
        switch (status) {
        case CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_GEOMETRY_COLLECTION:
        case CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_UNSUPPORTED_FAMILY: return CUGEO_GEOMETRY_CUDA_UNSUPPORTED;
        case CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_CRS: return CUGEO_GEOMETRY_CUDA_CRS_MISMATCH;
        default: return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
        }
    }
};

// The diagnostic of a call that fails on the packed failure slot.
template <class Format>
void describe(uint64_t packed_complement, uint64_t rejected_rows, char* message, size_t bytes) {
    const uint64_t packed = ~packed_complement;
    std::snprintf(message, bytes, "invalid %s row %llu: %s (%llu rejected rows)", Format::name,
                  static_cast<unsigned long long>(packed >> 8), Format::reason(unsigned(packed & 0xff)),
                  static_cast<unsigned long long>(rejected_rows));
}

template <class Format>
[[noreturn]] void reject(uint64_t packed_complement, uint64_t rejected_rows) {
    char message[224];
    describe<Format>(packed_complement, rejected_rows, message, sizeof(message));
    throw Failure(Format::failure(unsigned(~packed_complement & 0xff)), message);
}

template <class Format>
void decode(Context* c, const typename Format::Desc* input, void** out, cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* d) {
    char message[160];
    Scope scope(c);
    std::snprintf(message, sizeof(message), "unsupported %s decode kind", Format::name);
    require(input->kind == CUGEO_GEOMETRY_CUDA_POINT || input->kind == CUGEO_GEOMETRY_CUDA_REGION || input->kind == CUGEO_GEOMETRY_CUDA_ANY,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, message);
    std::snprintf(message, sizeof(message), "%s reader readiness/local-memory check failed", Format::name);
    launched(Format::ready(), message);
    require(input->device_ordinal == c->options.device_ordinal && input->cuda_context == c->context,
            CUGEO_GEOMETRY_CUDA_WRONG_OWNER, "text column context/device mismatch");
    stream_owner(c, input->producer_stream);
    assurance(input->identity);
        require(input->identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_UNIFORM,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "this descriptor supplies one uniform SRID and no per-value label span");
    Format::check_identity(input->identity);
    const bool spans = (input->flags & Format::row_spans) != 0;
    const uint32_t width = spans ? 16 : (input->flags & Format::offsets_int64) ? 8 : 4;
    const uint64_t rows = input->rows;
    // Packed failure slots hold row << 8; the counts scan has an int tile count.
    require(rows < (uint64_t(1) << 56) && rows < CUGEO_GEOMETRY_CUDA_CPP_TEXT_SCAN_COUNT_LIMIT, CUGEO_GEOMETRY_CUDA_CAPACITY,
            "text row count exceeds the reader's prefix-scan domain");
    if (spans) {
        require(!(input->flags & Format::offsets_int64) &&
                    input->validity_encoding == CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "row spans take neither int64 offsets nor a validity bitmap");
        require(input->offsets_bytes == mul(rows, 16), CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "row-span array span/extent mismatch");
        require(!rows || (input->offsets && reinterpret_cast<uintptr_t>(input->offsets) % 8 == 0),
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "missing or misaligned row spans");
        if (rows) device_span(c, input->offsets, input->offsets_bytes);
    } else {
        require(input->offsets_bytes == mul(add(rows, 1), width), CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "text offsets span/extent mismatch");
        require(input->offsets && reinterpret_cast<uintptr_t>(input->offsets) % width == 0, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing or misaligned text offsets");
        device_span(c, input->offsets, input->offsets_bytes);
    }
    require(!input->chars_bytes || input->chars, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "missing text character buffer");
    if (input->chars_bytes) device_span(c, input->chars, input->chars_bytes);
    if (input->validity_encoding == CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID) {
        require(!input->validity && !input->validity_bytes && !input->validity_bit_offset, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "all-valid text column has bitmap state");
    } else {
        require(input->validity_encoding == CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ARROW_BITMAP, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "unsupported text validity encoding");
        const auto needed = rows ? add(add(input->validity_bit_offset, rows), 7) / 8 : 0;
        require((!needed || input->validity) && input->validity_bytes >= needed &&
                    (!input->validity_bytes || input->validity),
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "text validity bitmap span/extent mismatch");
        if (input->validity_bytes) device_span(c, input->validity, input->validity_bytes);
    }
    if (input->row_status) {
        require(input->row_status_bytes == rows, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "row-status span/extent mismatch");
        if (rows) device_span(c, input->row_status, rows);
    } else {
        require(!input->row_status_bytes, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "row-status extent without a span");
    }

    ProducerEvent ready;
    driver(cuEventRecord(ready.value, input->producer_stream));
    driver(cuStreamWaitEvent(static_cast<CUstream>(c->stream), ready.value, 0));
    stats->runtime_baseline = driver_memory().residency();
    AllocationPlan allocation(c, stats);

    // Planning scratch, one allocation: [counts rows+1 | status | row info
    // | row status (when the caller has none) | CUB scan temp | exact-pass
    // compaction]. counts[rows] (the scanned totals) and status are
    // contiguous: the whole planning packet is one device-to-host read.
    uint64_t scan_bytes = 0, exact_bytes = 0;
    launched(cugeo_geometry_cuda_cpp_text_scan_scratch(add(rows, 1), &scan_bytes, c->stream), "text planning scratch query failed");
    launched(cugeo_geometry_cuda_cpp_text_plan_scratch(rows, &exact_bytes, c->stream), "text planning scratch query failed");
    Layout scratch_layout;
    const auto counts_bytes = mul(add(rows, 1), sizeof(cugeo_geometry_cuda_cpp_text_counts));
    const auto counts_offset = scratch_layout.slot(add(counts_bytes, sizeof(cugeo_geometry_cuda_cpp_text_status)));
    const auto status_offset = counts_offset + counts_bytes;
    const auto info_offset = scratch_layout.slot(mul(rows, 4));
    const auto row_status_offset = input->row_status ? 0 : scratch_layout.slot(rows);
    const auto scan_offset = scratch_layout.slot(scan_bytes);
    const auto exact_offset = scratch_layout.slot(exact_bytes);
    const auto empty_offset = scratch_layout.slot(sizeof(uint64_t));
    Buffer scratch(c, scratch_layout.bytes);
    auto* counts = at<cugeo_geometry_cuda_cpp_text_counts>(scratch, counts_offset);
    auto* status = at<cugeo_geometry_cuda_cpp_text_status>(scratch, status_offset);
    auto* row_status = input->row_status ? input->row_status : at<uint8_t>(scratch, row_status_offset);
    auto* row_info = at<uint32_t>(scratch, info_offset);
    struct {
        cugeo_geometry_cuda_cpp_text_counts totals;
        cugeo_geometry_cuda_cpp_text_status status;
    } packet{};
    static_assert(sizeof(packet) == sizeof(cugeo_geometry_cuda_cpp_text_counts) + sizeof(cugeo_geometry_cuda_cpp_text_status),
                  "planning packet must be the contiguous totals+status tail");
    constexpr uint64_t packet_bytes = sizeof(cugeo_geometry_cuda_cpp_text_counts) + offsetof(cugeo_geometry_cuda_cpp_text_status, refusal_error);
    {
        // Every asynchronous operation here references scratch (and the
        // caller's row-status span): retire the stream before unwinding.
        Drain plan_drain{c};
        driver(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(status), 0, sizeof(*status),
                               static_cast<CUstream>(c->stream)));
        launched(Format::plan(input->chars, input->chars_bytes, input->offsets, width, input->validity,
                              input->validity_bit_offset, rows, input->identity.srid, input->kind, row_status,
                              row_info, counts, status, at<uint8_t>(scratch, exact_offset), exact_bytes, c->stream,
                              &stats->kernel_launches, input->flags),
                 "text planning launch failed");
        launched(cugeo_geometry_cuda_cpp_text_exclusive_scan(counts, add(rows, 1), at<uint8_t>(scratch, scan_offset), scan_bytes,
                                               c->stream, &stats->primitive_calls),
                 "text prefix scan failed");
        download(c, &packet, counts + rows, packet_bytes);
        synchronize(c);
    }
    stats->d2h_bytes = packet_bytes;
    stats->scalar_reads = 1;
    // A present row whose offsets leave the buffer is a descriptor defect,
    // not row data: it fails even when rejected rows are admitted as NULL.
    if (packet.status.offset_error) reject<Format>(packet.status.offset_error, packet.status.rejected_rows);
    // A rejected row is emitted as NULL, an XY row of no family, so the column
    // decodes as it does with that row's validity cleared. Under
    // admit_rejected only malformed rows are; a refusal fails as it fails that
    // column.
    const bool admit = (input->flags & Format::admit_rejected) != 0;
    if (admit && packet.status.row_error) {
        {
            Drain refusal_drain{c};
            download(c, &packet.status.refusal_error, &status->refusal_error, 2 * sizeof(uint64_t));
            refusal_drain.retire();
        }
        stats->d2h_bytes = add(stats->d2h_bytes, 2 * sizeof(uint64_t));
        stats->scalar_reads = add(stats->scalar_reads, 1);
        if (packet.status.refusal_error) reject<Format>(packet.status.refusal_error, packet.status.refusal_rows);
    }
    if (packet.status.row_error && !admit && !(input->flags & Format::invalid_as_null))
        reject<Format>(packet.status.row_error, packet.status.rejected_rows);

    const uint32_t family_mask = packet.status.family_mask;
    const bool points = (family_mask & CUGEO_GEOMETRY_CUDA_FAMILY_POINT) != 0;
    const bool regions = (family_mask & ~uint32_t(CUGEO_GEOMETRY_CUDA_FAMILY_POINT)) != 0;
    // Planning admitted only the requested kind's families.
    require(!(input->kind == CUGEO_GEOMETRY_CUDA_POINT && regions) && !(input->kind == CUGEO_GEOMETRY_CUDA_REGION && points),
            CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, "text planning admitted a family outside the requested kind");
    // A CUGEO_GEOMETRY_CUDA_ANY column mixing Points with regions is laid out as regions,
    // each Point row one part of one single-vertex sequence with family 1,
    // as the WKB decoder lays it out.
    const uint32_t kind = input->kind == CUGEO_GEOMETRY_CUDA_ANY ? (regions ? CUGEO_GEOMETRY_CUDA_REGION : CUGEO_GEOMETRY_CUDA_POINT) : input->kind;
    const bool region = kind == CUGEO_GEOMETRY_CUDA_REGION;
    const uint64_t parts = region ? packet.totals.parts : 0, rings = region ? packet.totals.rings : 0,
                   vertices = region ? packet.totals.vertices : rows;

    auto geometry = std::make_unique<Geometry>();
    geometry->kind = kind;
    // Public family bits are 1 << (WKB family - 1), the planning mask.
    // Without a present row the kind's default, as for WKB decode: the
    // descriptor declares no family.
    const uint8_t default_family = region ? 3 : 1;
    geometry->family_mask = family_mask ? family_mask : 1u << (default_family - 1);
    geometry->axes_mask = packet.status.axes_mask;  // the union of the emitted rows' dimensions
    geometry->present_family_mask = family_mask;
    geometry->present_axes_mask = family_mask ? packet.status.present_axes_mask : 0u;
    geometry->present_point_axes_mask = packet.status.present_point_axes_mask;
    geometry->allocation_evidence = c->owned_evidence();
    geometry->rows = rows;
    geometry->parts = parts;
    geometry->rings = rings;
    geometry->vertices = vertices;
    geometry->identity = input->identity;
    Layout layout;
    const auto co = layout.slot(mul(vertices, 32)), st = layout.slot(rows), di = layout.slot(rows);
    uint64_t fa = 0, row_parts = 0, part_rings = 0, ring_coordinates = 0;
    if (region) {
        fa = layout.slot(rows);
        row_parts = layout.slot(mul(add(rows, 1), 8));
        part_rings = layout.slot(mul(add(parts, 1), 8));
        ring_coordinates = layout.slot(mul(add(rings, 1), 8));
    }
    geometry->buffer = std::make_unique<Buffer>(c, layout.bytes);
    auto& output = *geometry->buffer;
    // Emission scratch: the declined-slot bitmap (half a byte per vertex),
    // the compacted exact-slot list bounded by planning, and CUB temp.
    uint64_t emit_bytes = 0;
    launched(cugeo_geometry_cuda_cpp_text_emit_scratch(vertices, packet.status.exact_slots, &emit_bytes, c->stream),
             "text emission scratch query failed");
    Buffer emit_scratch(c, emit_bytes);
    {
        Drain emit_drain{c};
        launched(Format::emit(input->chars, input->chars_bytes, input->offsets, width, rows,
                              static_cast<const uint32_t*>(row_info), static_cast<const cugeo_geometry_cuda_cpp_text_counts*>(counts),
                              kind, at<double>(output, co), vertices, at<uint8_t>(output, st), at<uint8_t>(output, di),
                              region ? at<uint8_t>(output, fa) : nullptr,
                              cugeo_geometry_cuda::geometry::null_family(family_mask, default_family),
                              region ? at<uint64_t>(output, row_parts) : nullptr,
                              region ? at<uint64_t>(output, part_rings) : nullptr, parts,
                              region ? at<uint64_t>(output, ring_coordinates) : nullptr, rings,
                              packet.status.exact_slots, static_cast<void*>(at<uint8_t>(emit_scratch, 0)), emit_bytes,
                              static_cast<void*>(c->stream), &stats->kernel_launches),
                 "text emission launch failed");
        if (region) {
            count_empty_parts(c, at<uint64_t>(output, part_rings), parts, at<uint64_t>(scratch, empty_offset), stats);
            read_empty_parts(c, &geometry->empty_parts, at<uint64_t>(scratch, empty_offset), parts, stats);
        }
        synchronize(c);
    }
    if (region)
        geometry->zones = {at<double>(output, co), at<uint64_t>(output, row_parts), at<uint64_t>(output, part_rings),
                           at<uint64_t>(output, ring_coordinates), at<uint8_t>(output, st), at<uint8_t>(output, fa),
                           at<uint8_t>(output, di), nullptr, nullptr, rows, parts, rings, vertices,
                           identity(input->identity)};
    else
        geometry->points = {at<double>(output, co), at<uint8_t>(output, st), at<uint8_t>(output, di), rows,
                            identity(input->identity)};
    stats->retained_bytes = geometry->buffer->bytes;
    stats->scratch_bytes = pin_bytes({&scratch, &emit_scratch});
    stats->context_owned_device_bytes = c->owned - reclaimable_bytes({&scratch, &emit_scratch});
    stats->observed_peak = driver_memory().residency();
    if (admit && packet.status.row_error && d)
        describe<Format>(packet.status.row_error, packet.status.rejected_rows, d->message, sizeof(d->message));
    *out = geometry.release();
}

}  // namespace

cugeo_geometry_cuda_status geometry_decode_wkt(void* context, const cugeo_geometry_cuda_cuda_wkt_column_desc* input, void** out,
                                 cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* d) noexcept {
    return guarded(d, [&] { decode<WktFormat>(static_cast<Context*>(context), input, out, stats, d); });
}
cugeo_geometry_cuda_status geometry_decode_geojson(void* context, const cugeo_geometry_cuda_cuda_geojson_column_desc* input, void** out,
                                     cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* d) noexcept {
    return guarded(d, [&] { decode<GeoJsonFormat>(static_cast<Context*>(context), input, out, stats, d); });
}

}  // namespace cugeo_geometry_cuda::cuda_cpp

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_GEOMETRY_CUDA_PRIVATE_PROVIDER_H
#define CUGEO_GEOMETRY_CUDA_PRIVATE_PROVIDER_H
#include "cugeo/geometry/cuda/api.h"
#include "cugeo/geometry/cuda/cuda_interop.h"

/* Factories own resource destruction; exceptions must not cross this table.
 * Borrow/acquire outputs are private leases. The SDK owns even a lease left
 * by a failing entry or whose successful view it rejects, and releases it
 * under the context lock without publishing a public view/lease.
 * Failed release retains the lease and borrowed resource; the SDK retries
 * once at the last reference and destroys the resource and releases its
 * context reference only after a successful release. Provider state is
 * opaque to the envelope and other backends. */
#ifdef __cplusplus
extern "C" {
#endif
enum { CUGEO_GEOMETRY_CUDA_PRIVATE_GEOMETRY=1, CUGEO_GEOMETRY_CUDA_PRIVATE_INDEX=2, CUGEO_GEOMETRY_CUDA_PRIVATE_RESULT=3 };
/* Device buffers of one geometry export, all inside the provider result the
 * export returns. The public envelope assembles the Arrow C structures from
 * this view. validity is null when null_count is zero; a stream-ordered
 * export has null_count UINT64_MAX (unknown on the host), always a validity
 * bitmap, and ready, the CUevent that completes with its device work, which
 * the result owns (null for a blocking export). GeoArrow uses depth list
 * levels whose offsets[k] hold lengths[k]+1 entries of offset_width bytes
 * (lengths[0] is rows, lengths[k] the element count of level k), then
 * ordinates[0..ordinate_count) of coordinates doubles. WKB uses offsets[0]
 * (rows+1 entries) and payload. BBOX uses ordinates[0..3] of rows doubles. */
typedef struct {
    uint32_t encoding, family, dimension, offset_width;
    uint32_t depth, ordinate_count;
    uint64_t rows, null_count;
    const uint8_t* validity;
    const void* offsets[3];
    uint64_t lengths[3];
    const double* ordinates[4];
    uint64_t coordinates;
    const uint8_t* payload;
    uint64_t payload_bytes;
    void* ready;
} cugeo_geometry_cuda_provider_geometry_export;
typedef struct cugeo_geometry_cuda_provider_table {
    uint32_t struct_size, provider, reserved;
    const char* name;
    cugeo_geometry_cuda_status (*context_create)(const cugeo_geometry_cuda_context_options*, void**, cugeo_geometry_cuda_diagnostic*);
    void (*context_destroy)(void*);
    void (*resource_destroy)(void* context, uint32_t kind, void* resource);
    cugeo_geometry_cuda_status (*geometry_upload)(void*, const cugeo_geometry_cuda_geometry_desc*, void**, cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*index_prepare)(void*, void*, const cugeo_geometry_cuda_group_keys*, void**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*evaluate_pairs)(void*, void*, void*, const cugeo_geometry_cuda_pairs_request*, void* cancel, void**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*result_info)(void*, void*, cugeo_geometry_cuda_result_info*, cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*result_copy)(void*, void*, uint32_t, void*, uint8_t*, void*, uint64_t, cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*context_identity)(void*, void**, int32_t*, cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*result_borrow)(void*, void*, CUstream, cugeo_geometry_cuda_cuda_result_view*, void**, cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*lease_release)(void*, void*, cugeo_geometry_cuda_diagnostic*);
    void* (*cancel_create)(void);
    void (*cancel_request)(void*);
    void (*cancel_destroy)(void*);
    uint64_t (*cancel_progress)(void*);
    cugeo_geometry_cuda_status (*host_reserve)(void*, uint64_t, cugeo_geometry_cuda_diagnostic*);
    void (*host_release)(void*, uint64_t);
    cugeo_geometry_cuda_status (*memory_info)(void*, cugeo_geometry_cuda_memory_info*, cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*evaluate_point_region)(void*, void*, void*, const cugeo_geometry_cuda_point_region_request*, void**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*evaluate_pairing)(void*, void*, void*, const cugeo_geometry_cuda_pairing_request*, void**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*index_info)(void*, void*, cugeo_geometry_cuda_index_info*, cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*execute_prepared)(void*, void*, void*, const cugeo_geometry_cuda_prepared_request*, void* cancel, void**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*cursor_create)(void*,void*,void*,const cugeo_geometry_cuda_prepared_request*,void* cancel,void**,uint32_t* state,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    void (*cursor_destroy)(void*,void*);
    cugeo_geometry_cuda_status (*cursor_next)(void*,void*,uint64_t,void**,uint32_t* state,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*evaluate_dwithin_pairs)(void*,void*,void*,const cugeo_geometry_cuda_dwithin_pairs_request*,void* cancel,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*geometry_info)(void*,void*,cugeo_geometry_cuda_geometry_info*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*geometry_row_states_view)(void*,void*,cugeo_geometry_cuda_cuda_geometry_row_state_view*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*geometry_row_states_acquire)(void*,void*,CUstream,void**,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*geometry_decode_wkb)(void*,const cugeo_geometry_cuda_cuda_wkb_column_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*filter_literal_region_intersects)(void*,void*,void*,const cugeo_geometry_cuda_literal_region_intersects_request*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*index_prepare_selected)(void*,void*,void*,const cugeo_geometry_cuda_group_keys*,void**,cugeo_geometry_cuda_selected_index_telemetry*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*point_metric_cursor_create)(void*,void*,void*,const cugeo_geometry_cuda_point_metric_filter_request*,void*,void**,uint32_t*,cugeo_geometry_cuda_point_metric_cursor_telemetry*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    void (*point_metric_cursor_destroy)(void*,void*);
    cugeo_geometry_cuda_status (*point_metric_cursor_next)(void*,void*,uint64_t,void**,uint32_t*,cugeo_geometry_cuda_point_metric_cursor_telemetry*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*gather_point_coordinates_device)(void*,void*,const cugeo_geometry_cuda_cuda_row_selection_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*point_pair_metric_cursor_create)(void*,void*,void*,const cugeo_geometry_cuda_point_pair_metric_request*,void*,void**,uint32_t*,cugeo_geometry_cuda_point_pair_metric_cursor_telemetry*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    void (*point_pair_metric_cursor_destroy)(void*,void*);
    cugeo_geometry_cuda_status (*point_pair_metric_cursor_next)(void*,void*,uint64_t,void**,uint32_t*,cugeo_geometry_cuda_point_pair_metric_cursor_telemetry*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*region_pair_cursor_create)(void*,void*,void*,const cugeo_geometry_cuda_region_pair_request*,void*,void**,uint32_t*,cugeo_geometry_cuda_region_pair_cursor_telemetry*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    void (*region_pair_cursor_destroy)(void*,void*);
    cugeo_geometry_cuda_status (*region_pair_cursor_next)(void*,void*,uint64_t,void**,uint32_t*,cugeo_geometry_cuda_region_pair_cursor_telemetry*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*measure_region_pair_areas_device)(void*,void*,void*,const cugeo_geometry_cuda_cuda_region_pair_selection_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*result_copy_region_pair_areas)(void*,void*,uint64_t*,uint64_t*,double*,double*,double*,uint8_t*,uint8_t*,uint8_t*,uint64_t,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*result_borrow_region_pair_areas)(void*,void*,CUstream,cugeo_geometry_cuda_cuda_region_pair_area_result_view*,void**,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*grouped_point_hull_areas_device)(void*,void*,const cugeo_geometry_cuda_cuda_grouped_point_rows_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*point_region_nearest_cursor_create)(void*,void*,void*,const cugeo_geometry_cuda_point_region_nearest_request*,void*,void**,uint32_t*,cugeo_geometry_cuda_point_region_nearest_cursor_telemetry*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    void (*point_region_nearest_cursor_destroy)(void*,void*);
    cugeo_geometry_cuda_status (*point_region_nearest_cursor_next)(void*,void*,uint64_t,void**,uint32_t*,cugeo_geometry_cuda_point_region_nearest_cursor_telemetry*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*result_copy_point_region_nearest_pairs)(void*,void*,uint64_t*,uint64_t*,double*,uint64_t,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*result_borrow_point_region_nearest_pairs)(void*,void*,CUstream,cugeo_geometry_cuda_cuda_point_region_nearest_result_view*,void**,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*point_region_nearest_cursor_create_selected_device)(void*,void*,void*,const cugeo_geometry_cuda_point_region_nearest_request*,const cugeo_geometry_cuda_cuda_row_selection_desc*,void*,void**,uint32_t*,cugeo_geometry_cuda_point_region_nearest_cursor_telemetry*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*point_region_knn_bound_cursor_create)(void*,void*,void*,const cugeo_geometry_cuda_point_region_knn_bound_request*,const cugeo_geometry_cuda_cuda_row_selection_desc*,void*,void**,uint32_t*,cugeo_geometry_cuda_point_region_knn_bound_cursor_telemetry*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    void (*point_region_knn_bound_cursor_destroy)(void*,void*);
    cugeo_geometry_cuda_status (*point_region_knn_bound_cursor_next)(void*,void*,uint64_t,void**,uint32_t*,cugeo_geometry_cuda_point_region_knn_bound_cursor_telemetry*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*result_copy_point_region_knn_bound)(void*,void*,uint64_t*,double*,uint64_t,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*result_borrow_point_region_knn_bound)(void*,void*,CUstream,cugeo_geometry_cuda_cuda_point_region_knn_bound_result_view*,void**,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*reduce_prepared_point_regions)(void*,void*,void*,const cugeo_geometry_cuda_cuda_point_region_reduction_desc*,void*,void**,cugeo_geometry_cuda_point_region_reduction_telemetry*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*result_copy_point_region_reductions)(void*,void*,uint64_t*,int64_t*,uint64_t*,uint8_t*,uint64_t,uint64_t,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*result_borrow_point_region_reductions)(void*,void*,CUstream,cugeo_geometry_cuda_cuda_point_region_reduction_result_view*,void**,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*count_scalar_region_points)(void*,void*,void*,const cugeo_geometry_cuda_scalar_region_point_count_request*,uint64_t*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*classify_prepared_point_regions)(void*,void*,void*,const cugeo_geometry_cuda_cuda_point_region_classification_desc*,void*,void**,cugeo_geometry_cuda_point_region_reduction_telemetry*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*result_borrow_point_region_classifications)(void*,void*,CUstream,cugeo_geometry_cuda_cuda_point_region_classification_result_view*,void**,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*evaluate_scalar_region_points)(void*,void*,void*,const cugeo_geometry_cuda_scalar_region_point_count_request*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*region_selection_create_device)(void*,void*,const cugeo_geometry_cuda_cuda_row_selection_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*grouped_point_hull_vertices_device)(void*,void*,const cugeo_geometry_cuda_cuda_grouped_point_rows_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*geometry_gather_device)(void*,void* const*,uint32_t,const cugeo_geometry_cuda_cuda_geometry_gather_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*geometry_storage_view)(void*,void*,cugeo_geometry_cuda_cuda_geometry_desc*,cugeo_geometry_cuda_diagnostic*);
    void (*cursor_point_order)(void*,void*,uint64_t* pages,uint64_t* declines);
    cugeo_geometry_cuda_status (*geometry_fill)(void*,const cugeo_geometry_cuda_cuda_geometry_desc*,cugeo_geometry_cuda_geometry_fill_fn,void*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*point_grid_prepare)(void*,void*,const cugeo_geometry_cuda_point_grid_request*,void**,cugeo_geometry_cuda_point_grid_info*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    void (*point_grid_destroy)(void*,void*);
    cugeo_geometry_cuda_status (*point_dwithin_join_cursor_create)(void*,void*,void*,const cugeo_geometry_cuda_point_dwithin_join_request*,void*,void**,uint32_t*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    void (*point_dwithin_join_cursor_destroy)(void*,void*);
    cugeo_geometry_cuda_status (*point_dwithin_join_cursor_next)(void*,void*,uint64_t,void**,uint32_t*,cugeo_geometry_cuda_point_dwithin_join_cursor_info*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*geometry_import_arrow)(void*,const cugeo_geometry_cuda_cuda_geoarrow_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*geometry_decode_wkt)(void*,const cugeo_geometry_cuda_cuda_wkt_column_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*geometry_decode_shapefile)(void*,const cugeo_geometry_cuda_cuda_shapefile_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*geometry_export_arrow)(void*,void*,const cugeo_geometry_cuda_cuda_geometry_export_desc*,void**,cugeo_geometry_cuda_provider_geometry_export*,cugeo_geometry_cuda_geometry_export_info*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*geometry_decode_wkb_host)(void*,const cugeo_geometry_cuda_wkb_host_column_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*geometry_decode_flatgeobuf)(void*,const cugeo_geometry_cuda_cuda_flatgeobuf_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*decimal_parse_binary64)(void*,const cugeo_geometry_cuda_cuda_decimal_column_desc*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*csv_structure)(void*,const cugeo_geometry_cuda_cuda_csv_structure_desc*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*geometry_decode_geojson)(void*,const cugeo_geometry_cuda_cuda_geojson_column_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*geojson_frame)(void*,const cugeo_geometry_cuda_cuda_geojson_frame_desc*,cugeo_geometry_cuda_geojson_frame_report*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*geometry_wkb_states)(void*,const cugeo_geometry_cuda_cuda_wkb_column_desc*,const cugeo_geometry_cuda_cuda_wkb_states_desc*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*geometry_measure_device)(void*,void*,const cugeo_geometry_cuda_cuda_geometry_measure_desc*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*geometry_derive_device)(void*,void*,const cugeo_geometry_cuda_cuda_geometry_derive_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*measure_distance_pairs_device)(void*,void*,void*,const cugeo_geometry_cuda_cuda_distance_pairs_desc*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*geometry_overlay_device)(void*,void*,void*,const cugeo_geometry_cuda_cuda_geometry_overlay_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*evaluate_pairing_device)(void*,void*,void*,const cugeo_geometry_cuda_cuda_pairing_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*evaluate_region_pairs_device)(void*,void*,void*,const cugeo_geometry_cuda_cuda_region_pairs_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    /* The status and message of a stream-ordered call's failure word. */
    cugeo_geometry_cuda_status (*stream_failure_status)(uint64_t,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*geometry_decode_filegdb)(void*,const cugeo_geometry_cuda_cuda_filegdb_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*geometry_construct_device)(void*,const cugeo_geometry_cuda_cuda_geometry_construct_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*geometry_make_valid_device)(void*,void*,const cugeo_geometry_cuda_cuda_geometry_make_valid_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*geometry_collection_extract_device)(void*,void*,const cugeo_geometry_cuda_cuda_geometry_collection_extract_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*evaluate_selected_region_pairs_device)(void*,void*,void*,cugeo_geometry_cuda_operation,const cugeo_geometry_cuda_cuda_region_pair_selection_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*geometry_relabel_device)(void*,void*,const cugeo_geometry_cuda_cuda_geometry_relabel_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*geometry_union_groups_device)(void*,void*,const cugeo_geometry_cuda_cuda_geometry_union_groups_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*geometry_to_geography_device)(void*,void*,const cugeo_geometry_cuda_cuda_geometry_relabel_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*evaluate_selected_relate_device)(void*,void*,void*,const cugeo_geometry_cuda_relate_request*,const cugeo_geometry_cuda_cuda_region_pair_selection_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*geometry_collect_groups_device)(void*,void*,const cugeo_geometry_cuda_cuda_geometry_collect_groups_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
    cugeo_geometry_cuda_status (*geometry_make_line_device)(void*,void*,void*,const cugeo_geometry_cuda_cuda_geometry_make_line_desc*,void**,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*);
} cugeo_geometry_cuda_provider_table;
__attribute__((visibility("hidden")))
const cugeo_geometry_cuda_provider_table* cugeo_geometry_cuda_cpp_provider_factory(void);
/* Nonzero when selection sets no flag outside admitted and zero reserved0 and
 * reserved1; a gather rejects any other selection with CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR.
 * The public gather admits CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT and
 * CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT (and refuses the two together); the private WKB
 * gather admits no flag. */
static inline int cugeo_geometry_cuda_gather_flags_admitted(
    const cugeo_geometry_cuda_cuda_geometry_gather_desc* selection, uint32_t admitted) {
    return !(selection->flags & ~admitted) && !selection->reserved0 && !selection->reserved1;
}
/* Whole-handle layout from the root-family authority. The private CUGEO_GEOMETRY_CUDA_ANY
 * result denotes no present root, so the operation selects its required layout.
 * This does not admit a demanded family or examine an evaluation domain. */
static inline cugeo_geometry_cuda_geometry_kind cugeo_geometry_cuda_geometry_operand_kind(cugeo_geometry_cuda_geometry_kind kind,
                                                              cugeo_geometry_cuda_family_mask families) {
    return kind == CUGEO_GEOMETRY_CUDA_WKB ? (!families ? CUGEO_GEOMETRY_CUDA_ANY :
        (families & ~CUGEO_GEOMETRY_CUDA_FAMILY_POINT) ? CUGEO_GEOMETRY_CUDA_REGION : CUGEO_GEOMETRY_CUDA_POINT) : kind;
}
#ifdef __cplusplus
}
#endif
#endif

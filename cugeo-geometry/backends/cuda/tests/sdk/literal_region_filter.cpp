// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cuda/api.h"

#include <array>
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

void expect(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template <class T>
T descriptor() {
    T value{};
    value.struct_size = sizeof(value);

    return value;
}

void check(cugeo_geometry_cuda_status status, cugeo_geometry_cuda_diagnostic const& diagnostic) {
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS)
        throw std::runtime_error(std::to_string(status) + ": " + diagnostic.message);
}

struct GeometryOwner {
    cugeo_geometry_cuda_geometry* value{};
    ~GeometryOwner() { cugeo_geometry_cuda_geometry_release(value); }
};
struct ResultOwner {
    cugeo_geometry_cuda_result* value{};
    ~ResultOwner() { cugeo_geometry_cuda_result_release(value); }
};
struct ContextOwner {
    cugeo_geometry_cuda_context* value{};
    ~ContextOwner() { cugeo_geometry_cuda_context_release(value); }
};
struct IndexOwner {
    cugeo_geometry_cuda_index* value{};
    ~IndexOwner() { cugeo_geometry_cuda_index_release(value); }
};
struct CursorOwner {
    cugeo_geometry_cuda_pair_cursor* value{};
    ~CursorOwner() { cugeo_geometry_cuda_pair_cursor_release(value); }
};

cugeo_geometry_cuda_geometry_desc point_descriptor(
    std::uint64_t rows, double const* coordinates,
    std::uint8_t const* states, std::uint8_t const* dimensions,
    std::uint64_t identity) {
    auto result = descriptor<cugeo_geometry_cuda_geometry_desc>();
    result.kind = CUGEO_GEOMETRY_CUDA_POINT;
    result.rows = result.vertices = rows;
    result.coordinate_stride_bytes = 4 * sizeof(double);
    result.coordinates_bytes = rows * 4 * sizeof(double);
    result.states_bytes = result.dimensions_bytes = rows;
    result.coordinates = coordinates;
    result.states = states;
    result.dimensions = dimensions;
    result.identity.hi = result.identity.assurance_hi = identity;
    result.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
    result.identity.srid = 3857;
    return result;
}

cugeo_geometry_cuda_geometry_desc region_descriptor(
    std::uint64_t rows, std::uint64_t parts, std::uint64_t rings,
    std::uint64_t vertices, double const* coordinates,
    std::uint8_t const* states, std::uint8_t const* families,
    std::uint8_t const* dimensions, std::uint64_t const* row_parts,
    std::uint64_t const* part_rings, std::uint64_t const* ring_coordinates,
    std::uint64_t identity) {
    auto result = descriptor<cugeo_geometry_cuda_geometry_desc>();
    result.kind = CUGEO_GEOMETRY_CUDA_REGION;
    result.rows = rows;
    result.parts = parts;
    result.rings = rings;
    result.vertices = vertices;
    result.coordinate_stride_bytes = 4 * sizeof(double);
    result.coordinates_bytes = vertices * 4 * sizeof(double);
    result.states_bytes = result.dimensions_bytes = result.families_bytes = rows;
    result.row_parts_bytes = (rows + 1) * sizeof(std::uint64_t);
    result.part_rings_bytes = (parts + 1) * sizeof(std::uint64_t);
    result.ring_coordinates_bytes = (rings + 1) * sizeof(std::uint64_t);
    result.coordinates = coordinates;
    result.states = states;
    result.families = families;
    result.dimensions = dimensions;
    result.row_parts = row_parts;
    result.part_rings = part_rings;
    result.ring_coordinates = ring_coordinates;
    result.identity.hi = result.identity.assurance_hi = identity;
    result.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
    result.identity.srid = 3857;
    return result;
}

}  // namespace

int main() try {
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto options = descriptor<cugeo_geometry_cuda_context_options>();
    options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
    options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
    options.owned_device_bytes = UINT64_C(256) * 1024 * 1024;

    options.host_output_bytes = 1024 * 1024;
    options.output_rows = 1024;
    options.point_tile = 128;
    options.work_per_launch = 128;
    ContextOwner context;
    check(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options, &context.value, &diagnostic), diagnostic);

    constexpr std::array<double, 20> literal_coordinates{
        0,0,0,0, 10,0,0,0, 10,10,0,0, 0,10,0,0, 0,0,0,0};
    constexpr std::array<std::uint8_t, 1> literal_states{CUGEO_GEOMETRY_CUDA_NONEMPTY};
    constexpr std::array<std::uint8_t, 1> literal_families{3};
    constexpr std::array<std::uint8_t, 1> literal_dimensions{CUGEO_GEOMETRY_CUDA_XY};
    constexpr std::array<std::uint64_t, 2> literal_offsets{0,1};
    constexpr std::array<std::uint64_t, 2> literal_vertices{0,5};
    auto literal_desc = region_descriptor(
        1, 1, 1, 5, literal_coordinates.data(), literal_states.data(),
        literal_families.data(), literal_dimensions.data(), literal_offsets.data(),
        literal_offsets.data(), literal_vertices.data(), 101);
    GeometryOwner literal;
    check(cugeo_geometry_cuda_geometry_upload(context.value, &literal_desc, &literal.value,
                                &diagnostic), diagnostic);

    constexpr std::array<double, 60> row_coordinates{
        8,8,0,0, 12,8,0,0, 12,12,0,0, 8,12,0,0, 8,8,0,0,
        20,20,0,0, 21,20,0,0, 21,21,0,0, 20,21,0,0, 20,20,0,0,
        2,2,0,0, 4,2,0,0, 4,4,0,0, 2,4,0,0, 2,2,0,0};
    constexpr std::array<std::uint8_t, 5> row_states{
        CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_EMPTY};
    constexpr std::array<std::uint8_t, 5> row_families{3,3,3,3,3};
    constexpr std::array<std::uint8_t, 5> row_dimensions{CUGEO_GEOMETRY_CUDA_XY,CUGEO_GEOMETRY_CUDA_XY,CUGEO_GEOMETRY_CUDA_XY,CUGEO_GEOMETRY_CUDA_XY,CUGEO_GEOMETRY_CUDA_XY};
    constexpr std::array<std::uint64_t, 6> row_parts{0,1,2,3,3,3};
    constexpr std::array<std::uint64_t, 4> part_rings{0,1,2,3};
    constexpr std::array<std::uint64_t, 4> ring_coordinates{0,5,10,15};
    auto rows_desc = region_descriptor(
        5, 3, 3, 15, row_coordinates.data(), row_states.data(),
        row_families.data(), row_dimensions.data(), row_parts.data(),
        part_rings.data(), ring_coordinates.data(), 202);
    GeometryOwner rows;
    check(cugeo_geometry_cuda_geometry_upload(context.value, &rows_desc, &rows.value,
                                &diagnostic), diagnostic);

    auto request = descriptor<cugeo_geometry_cuda_literal_region_intersects_request>();
    request.row_count = 5;
    ResultOwner result;
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    check(cugeo_geometry_cuda_filter_literal_region_intersects(
              context.value, literal.value, rows.value, &request, &result.value,
              &stats, &diagnostic), diagnostic);
    auto info = descriptor<cugeo_geometry_cuda_result_info>();
    check(cugeo_geometry_cuda_result_get_info(result.value, &info, &diagnostic), diagnostic);
    expect(info.kind == CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS && info.length == 5,
           "literal filter result metadata");
    std::array<std::uint8_t, 5> values{}, validity{};
    check(cugeo_geometry_cuda_result_copy_booleans_host(result.value, values.data(),
                                          validity.data(), values.size(),
                                          &diagnostic), diagnostic);
    expect(values == std::array<std::uint8_t, 5>{1,0,1,0,0},
           "literal filter values");
    expect(validity == std::array<std::uint8_t, 5>{1,1,1,1,1},
           "literal filter validity");
    expect(stats.candidate_pairs == 5 && stats.refinement_pairs == 3 &&
               stats.matched_pairs == 2 && stats.output_count == 5,
           "literal filter telemetry");

    auto grouping = descriptor<cugeo_geometry_cuda_group_keys>();
    grouping.form = CUGEO_GEOMETRY_CUDA_GROUP_KEYS_ROW_ORDINALS;
    grouping.rows = 5;
    auto rows_info = descriptor<cugeo_geometry_cuda_geometry_info>();
    check(cugeo_geometry_cuda_geometry_get_info(context.value, rows.value, &rows_info, &diagnostic), diagnostic);

    cugeo_geometry_cuda_index* rejected = reinterpret_cast<cugeo_geometry_cuda_index*>(1);
    expect(cugeo_geometry_cuda_index_prepare_selected(
               context.value, rows.value, nullptr, &grouping, &rejected,
               nullptr, nullptr, &diagnostic) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
               rejected == nullptr,
           "null mask must be rejected before provider dispatch");

    constexpr std::array<double, 20> nullable_point_coordinates{
        9,9,0,0, 20.5,20.5,0,0, 3,3,0,0, 0,0,0,0, 0,0,0,0};
    constexpr std::array<std::uint8_t, 5> nullable_point_states{
        CUGEO_GEOMETRY_CUDA_NONEMPTY,CUGEO_GEOMETRY_CUDA_NONEMPTY,CUGEO_GEOMETRY_CUDA_NONEMPTY,CUGEO_GEOMETRY_CUDA_NULL,CUGEO_GEOMETRY_CUDA_EMPTY};
    constexpr std::array<std::uint8_t, 5> nullable_point_dimensions{
        CUGEO_GEOMETRY_CUDA_XY,CUGEO_GEOMETRY_CUDA_XY,CUGEO_GEOMETRY_CUDA_XY,CUGEO_GEOMETRY_CUDA_XY,CUGEO_GEOMETRY_CUDA_XY};
    auto nullable_points_desc=point_descriptor(
        5,nullable_point_coordinates.data(),nullable_point_states.data(),
        nullable_point_dimensions.data(),202);
    GeometryOwner nullable_points;
    check(cugeo_geometry_cuda_geometry_upload(context.value,&nullable_points_desc,
                                &nullable_points.value,&diagnostic),diagnostic);
    constexpr std::array<std::uint64_t,5> nullable_targets{0,0,0,0,0};
    auto nullable_request=descriptor<cugeo_geometry_cuda_point_region_request>();
    nullable_request.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS;
    nullable_request.operand_order=CUGEO_GEOMETRY_CUDA_POINT_REGION;
    nullable_request.targets=nullable_targets.data();
    nullable_request.target_count=nullable_targets.size();
    ResultOwner nullable_mask;
    check(cugeo_geometry_cuda_evaluate_point_region(
              context.value,nullable_points.value,rows.value,&nullable_request,
              &nullable_mask.value,nullptr,&diagnostic),diagnostic);
    expect(cugeo_geometry_cuda_index_prepare_selected(
               context.value,rows.value,nullable_mask.value,&grouping,&rejected,
               nullptr,nullptr,&diagnostic)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
               rejected==nullptr,
           "nullable Boolean result must not be accepted as a selection mask");

    auto selected_telemetry=descriptor<cugeo_geometry_cuda_selected_index_telemetry>();
    auto selected_stats=descriptor<cugeo_geometry_cuda_stats>();
    IndexOwner selected;
    check(cugeo_geometry_cuda_index_prepare_selected(
              context.value,rows.value,result.value,&grouping,&selected.value,
              &selected_telemetry,&selected_stats,&diagnostic),diagnostic);
    auto selected_info=descriptor<cugeo_geometry_cuda_index_info>();
    check(cugeo_geometry_cuda_index_get_info(selected.value,&selected_info,&diagnostic),diagnostic);
    expect(selected_info.rows==2 && selected_info.groups==2 &&
               selected_info.preparation_count==1 &&
               selected_info.key_version_hi==rows_info.identity.hi &&
               selected_info.key_version_lo==rows_info.identity.lo,
           "noncontiguous mask index metadata");
    expect(selected_telemetry.input_rows==5 &&
               selected_telemetry.selected_rows==2 &&
               selected_telemetry.selected_parts==2 &&
               selected_telemetry.selected_rings==2 &&
               selected_telemetry.selected_vertices==10 &&
               selected_telemetry.selection_items==5 &&
               selected_telemetry.index_preparation_count==1 &&
               selected_telemetry.retained_index_bytes==
                   selected_info.retained_device_bytes,
           "selected index telemetry");
    expect(selected_stats.output_count==2 && selected_stats.candidate_pairs==5 &&
               selected_stats.matched_pairs==2,
           "selected index standard stats");

    constexpr std::array<double,20> huge_coordinates{
        -100,-100,0,0, 100,-100,0,0, 100,100,0,0,
        -100,100,0,0, -100,-100,0,0};
    auto huge_desc=region_descriptor(
        1,1,1,5,huge_coordinates.data(),literal_states.data(),
        literal_families.data(),literal_dimensions.data(),literal_offsets.data(),
        literal_offsets.data(),literal_vertices.data(),303);
    GeometryOwner huge;
    check(cugeo_geometry_cuda_geometry_upload(context.value,&huge_desc,&huge.value,&diagnostic),
          diagnostic);
    auto all_rows_desc=region_descriptor(
        3,3,3,15,row_coordinates.data(),row_states.data(),row_families.data(),
        row_dimensions.data(),row_parts.data(),part_rings.data(),
        ring_coordinates.data(),202);
    GeometryOwner all_rows;
    check(cugeo_geometry_cuda_geometry_upload(context.value,&all_rows_desc,&all_rows.value,
                                &diagnostic),diagnostic);
    auto all_request=descriptor<cugeo_geometry_cuda_literal_region_intersects_request>();
    all_request.row_count=3;
    ResultOwner all_mask;
    check(cugeo_geometry_cuda_filter_literal_region_intersects(
              context.value,huge.value,all_rows.value,&all_request,&all_mask.value,
              nullptr,&diagnostic),diagnostic);
    auto all_grouping=descriptor<cugeo_geometry_cuda_group_keys>();
    all_grouping.form=CUGEO_GEOMETRY_CUDA_GROUP_KEYS_ROW_ORDINALS;
    all_grouping.rows=3;
    IndexOwner all_index;
    auto all_telemetry=descriptor<cugeo_geometry_cuda_selected_index_telemetry>();
    check(cugeo_geometry_cuda_index_prepare_selected(
              context.value,all_rows.value,all_mask.value,&all_grouping,
              &all_index.value,&all_telemetry,nullptr,&diagnostic),diagnostic);
    auto all_info=descriptor<cugeo_geometry_cuda_index_info>();
    check(cugeo_geometry_cuda_index_get_info(all_index.value,&all_info,&diagnostic),diagnostic);
    expect(all_info.rows==3 && all_info.preparation_count==1 &&
               all_telemetry.input_rows==3 && all_telemetry.selected_rows==3,
           "all-selected index extent");

    constexpr std::array<double,20> far_coordinates{
        100,100,0,0, 110,100,0,0, 110,110,0,0,
        100,110,0,0, 100,100,0,0};
    auto far_desc=region_descriptor(
        1,1,1,5,far_coordinates.data(),literal_states.data(),
        literal_families.data(),literal_dimensions.data(),literal_offsets.data(),
        literal_offsets.data(),literal_vertices.data(),404);
    GeometryOwner far;
    check(cugeo_geometry_cuda_geometry_upload(context.value,&far_desc,&far.value,&diagnostic),
          diagnostic);
    ResultOwner zero_mask;
    check(cugeo_geometry_cuda_filter_literal_region_intersects(
              context.value,far.value,rows.value,&request,&zero_mask.value,
              nullptr,&diagnostic),diagnostic);
    IndexOwner zero_index;
    auto zero_telemetry=descriptor<cugeo_geometry_cuda_selected_index_telemetry>();
    check(cugeo_geometry_cuda_index_prepare_selected(
              context.value,rows.value,zero_mask.value,&grouping,
              &zero_index.value,&zero_telemetry,nullptr,&diagnostic),diagnostic);
    auto zero_info=descriptor<cugeo_geometry_cuda_index_info>();
    check(cugeo_geometry_cuda_index_get_info(zero_index.value,&zero_info,&diagnostic),diagnostic);
    expect(zero_info.rows==0 && zero_info.groups==0 &&
               zero_info.preparation_count==1 &&
               zero_telemetry.input_rows==5 &&
               zero_telemetry.selected_rows==0,
           "empty selection index extent");
    cugeo_geometry_cuda_index_release(zero_index.value); zero_index.value=nullptr;
    cugeo_geometry_cuda_index_release(all_index.value); all_index.value=nullptr;

    cugeo_geometry_cuda_result_release(result.value); result.value=nullptr;
    cugeo_geometry_cuda_geometry_release(rows.value); rows.value=nullptr;
    constexpr std::array<double,8> query_coordinates{
        9,9,0,0, 3,3,0,0};
    constexpr std::array<std::uint8_t,2> query_states{
        CUGEO_GEOMETRY_CUDA_NONEMPTY,CUGEO_GEOMETRY_CUDA_NONEMPTY};
    constexpr std::array<std::uint8_t,2> query_dimensions{CUGEO_GEOMETRY_CUDA_XY,CUGEO_GEOMETRY_CUDA_XY};
    auto points_desc=point_descriptor(
        2,query_coordinates.data(),query_states.data(),query_dimensions.data(),202);
    GeometryOwner points;
    check(cugeo_geometry_cuda_geometry_upload(context.value,&points_desc,&points.value,
                                &diagnostic),diagnostic);
    auto pair_request=descriptor<cugeo_geometry_cuda_prepared_request>();
    pair_request.operation=CUGEO_GEOMETRY_CUDA_WITHIN;
    pair_request.operand_order=CUGEO_GEOMETRY_CUDA_POINT_REGION;
    pair_request.consumer=CUGEO_GEOMETRY_CUDA_EMIT_PAIRS;
    pair_request.left_count=2;
    pair_request.expected_region_identity=selected_info.region_identity;
    pair_request.expected_key_version_hi=selected_info.key_version_hi;
    pair_request.expected_key_version_lo=selected_info.key_version_lo;
    CursorOwner cursor;
    check(cugeo_geometry_cuda_pair_cursor_create(
              context.value,points.value,selected.value,&pair_request,&cursor.value,
              nullptr,&diagnostic),diagnostic);
    std::vector<std::pair<std::uint64_t,std::uint64_t>> pairs;
    for (unsigned step=0;step<16;++step) {
        ResultOwner batch;
        check(cugeo_geometry_cuda_pair_cursor_next(cursor.value,2,&batch.value,nullptr,
                                     &diagnostic),diagnostic);
        auto batch_info=descriptor<cugeo_geometry_cuda_result_info>();
        check(cugeo_geometry_cuda_result_get_info(batch.value,&batch_info,&diagnostic),diagnostic);
        std::vector<std::uint64_t> left(batch_info.length),right(batch_info.length);
        check(cugeo_geometry_cuda_result_copy_pairs_host(batch.value,left.data(),right.data(),
                                           batch_info.length,&diagnostic),diagnostic);
        for (std::size_t i=0;i<left.size();++i) pairs.emplace_back(left[i],right[i]);
        auto cursor_info=descriptor<cugeo_geometry_cuda_pair_cursor_info>();
        check(cugeo_geometry_cuda_pair_cursor_get_info(cursor.value,&cursor_info,&diagnostic),
              diagnostic);
        if (cursor_info.state==CUGEO_GEOMETRY_CUDA_CURSOR_DONE) break;
        expect(step<15,"selected index cursor did not terminate");
    }
    std::sort(pairs.begin(),pairs.end());
    expect(pairs==std::vector<std::pair<std::uint64_t,std::uint64_t>>{{0,0},{1,2}},
           "selected index lost original source-row lineage after input release");

    rows_desc.identity.srid = 4326;
    GeometryOwner wrong_crs;
    check(cugeo_geometry_cuda_geometry_upload(context.value, &rows_desc, &wrong_crs.value,
                                &diagnostic), diagnostic);
    result.value = reinterpret_cast<cugeo_geometry_cuda_result*>(1);
    expect(cugeo_geometry_cuda_filter_literal_region_intersects(
               context.value, literal.value, wrong_crs.value, &request,
               &result.value, nullptr, &diagnostic) == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH &&
               result.value == nullptr,
           "present-row CRS mismatch must reject the complete mask");

    std::cout << "public literal region Intersects filter bridge passes\n";
    return 0;
} catch (std::exception const& error) {
    std::cerr << error.what() << '\n';
    return 1;
}

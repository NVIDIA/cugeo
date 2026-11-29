// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "point_region_reduction_fixture.hpp"
#include "case_selection.hpp"

namespace point_region_reduction_fixture {

void differential_and_overflow() {
    Fixture fixture;
    Inputs inputs;
    CUDA(cudaSetDevice(0));
    cudaStream_t producer = nullptr, consumer = nullptr;
    CUDA(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
    CUDA(cudaStreamCreateWithFlags(&consumer, cudaStreamNonBlocking));
    auto owner = create_context(options());
    auto points = upload(owner, fixture.points);
    auto regions = upload(owner, fixture.regions);

    Device first_values(sizeof(inputs.first_values));
    Device second_values(sizeof(inputs.second_values));
    Device count_valid(sizeof(inputs.count_valid));
    Device first_valid(sizeof(inputs.first_valid_bitmap));
    Device second_valid(sizeof(inputs.second_valid));
    CUDA(cudaMemcpyAsync(first_values.pointer, inputs.first_values.data(),
                         sizeof(inputs.first_values), cudaMemcpyHostToDevice,
                         producer));
    CUDA(cudaMemcpyAsync(second_values.pointer, inputs.second_values.data(),
                         sizeof(inputs.second_values), cudaMemcpyHostToDevice,
                         producer));
    CUDA(cudaMemcpyAsync(count_valid.pointer, inputs.count_valid.data(),
                         sizeof(inputs.count_valid), cudaMemcpyHostToDevice,
                         producer));
    CUDA(cudaMemcpyAsync(first_valid.pointer, inputs.first_valid_bitmap.data(),
                         sizeof(inputs.first_valid_bitmap),
                         cudaMemcpyHostToDevice, producer));
    CUDA(cudaMemcpyAsync(second_valid.pointer, inputs.second_valid.data(),
                         sizeof(inputs.second_valid), cudaMemcpyHostToDevice,
                         producer));

    const std::array<std::array<uint64_t, 3>, 2> orders = {
        std::array<uint64_t, 3>{0, 1, 2},
        std::array<uint64_t, 3>{2, 0, 1}};
    for (uint64_t call = 0; call < orders.size(); ++call) {
        auto prepared =
            prepare(owner, regions, fixture.grouping(41 + call * 10, call));
        const auto first = call ? 2 : 0;
        const auto count = call ? 4 : Fixture::point_count;
        const auto specs = accumulators(orders[call], first_values,
                                        second_values, count_valid, first_valid,
                                        second_valid);
        auto request = reduction_request(owner, points, prepared, specs,
                                         producer, first, count);
        const auto pairs = pair_bag(owner, points, prepared, request.spatial);
        const auto expected = aggregate(pairs, inputs, orders[call]);
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        cugeo_geometry_cuda_point_region_reduction_telemetry telemetry =
            descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();
        cugeo_geometry_cuda_result* output = nullptr;
        if (!call) {
            check(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
                      owner.get(), points.get(), prepared.get(), &request,
                      &output, &telemetry, nullptr, &diagnostic),
                  diagnostic);
        } else {
            cugeo_geometry_cuda_job* raw_job = nullptr;
            check(cugeo_geometry_cuda_reduce_prepared_point_regions_device_submit(
                      owner.get(), points.get(), prepared.get(), &request,
                      &raw_job, &diagnostic),
                  diagnostic);
            job pending(raw_job);
            check(cugeo_geometry_cuda_job_wait(pending.get(), UINT64_MAX, &diagnostic),
                  diagnostic);
            check(cugeo_geometry_cuda_job_get_point_region_reduction_telemetry(
                      pending.get(), &telemetry, &diagnostic),
                  diagnostic);
            check(cugeo_geometry_cuda_job_get_result(pending.get(), &output, &diagnostic),
                  diagnostic);
        }
        EXPECT(telemetry.first_point == first &&
               telemetry.point_count == count);
        verify(output, expected, telemetry, consumer);

        // Phase one deliberately admits only the complete physical region
        // domain. A left-sliced Region-to-Point orientation is rejected before
        // provider traversal instead of risking shifted source lineage.
        request.spatial.operand_order = CUGEO_GEOMETRY_CUDA_REGION_POINT;
        request.spatial.left_offset = 1;
        request.spatial.left_count = 2;
        output = reinterpret_cast<cugeo_geometry_cuda_result*>(1);
        EXPECT(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
                   owner.get(), points.get(), prepared.get(), &request, &output,
                   &telemetry, nullptr, &diagnostic) == CUGEO_GEOMETRY_CUDA_UNSUPPORTED &&
               !output);
    }

    // DWithin uses the same pair-cursor evaluator and prepared proximity
    // metadata, but reduces matches directly into physical-region rows.
    // Differential comparison includes overlapping/duplicate-key physical
    // regions, boundary points, NULL/EMPTY inputs, and sliced Point domains.
    {
        auto prepared = prepare(owner, regions, fixture.grouping(71, false));
        const auto specs = accumulators(orders[0], first_values, second_values,
                                        count_valid, first_valid, second_valid);
        auto request = reduction_request(owner, points, prepared, specs,
                                         producer, 1, 7);
        request.spatial.operation = CUGEO_GEOMETRY_CUDA_DWITHIN;
        request.spatial.radius = descriptor<cugeo_geometry_cuda_radius_desc>();
        request.spatial.radius.mode = CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR;
        request.spatial.radius.scalar_validity = 1;
        request.spatial.radius.scalar_value = 0.5;
        request.spatial.radius.count = 1;
        const auto pairs = pair_bag(owner, points, prepared, request.spatial);
        const auto expected = aggregate(pairs, inputs, orders[0]);
        auto telemetry = descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();
        auto reduction_stats = descriptor<cugeo_geometry_cuda_stats>();
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        cugeo_geometry_cuda_result* output = nullptr;
        check(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
                  owner.get(), points.get(), prepared.get(), &request,
                  &output, &telemetry, &reduction_stats, &diagnostic),
              diagnostic);
        // Contract fields and layout relations
        // (contracts/prepared-point-region-reduction.md, "Telemetry and
        // checks").
        EXPECT(telemetry.first_point == 1 && telemetry.point_count == 7 &&
               telemetry.admitted_point_tile_rows == 7 &&
               telemetry.point_tiles == 1 &&
               telemetry.adaptive_state_logical_bytes != 0 &&
               telemetry.exact_match_pairs == pairs.size());
        verify(output, expected, telemetry, consumer,
               CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_POINT_GROUPS);

        // The dataframe COUNT(*) consumer uses one implicit all-valid COUNT
        // accumulator. Exercise that exact result shape through the borrowed
        // device view so initialization and stream publication are covered
        // independently of the multi-accumulator differential above.
        auto all_valid_count =
            descriptor<cugeo_geometry_cuda_cuda_point_region_accumulator_desc>();
        all_valid_count.kind = CUGEO_GEOMETRY_CUDA_POINT_REGION_COUNT_VALID;
        all_valid_count.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID;
        auto count_request = request;
        count_request.accumulators = &all_valid_count;
        count_request.accumulator_count = 1;
        count_request.accumulators_bytes = sizeof(all_valid_count);
        count_request.producer_stream = reinterpret_cast<CUstream>(consumer);
        cugeo_geometry_cuda_result* raw_count_output = nullptr;
        auto count_telemetry =
            descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();
        check(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
                  owner.get(), points.get(), prepared.get(), &count_request,
                  &raw_count_output, &count_telemetry, nullptr, &diagnostic),
              diagnostic);
        result count_output(raw_count_output);
        auto count_view =
            descriptor<cugeo_geometry_cuda_cuda_point_region_reduction_result_view>();
        cugeo_geometry_cuda_device_lease* count_lease = nullptr;
        check(cugeo_geometry_cuda_result_borrow_point_region_reductions_device(
                  count_output.get(), reinterpret_cast<CUstream>(consumer),
                  &count_view, &count_lease, &diagnostic),
              diagnostic);
        EXPECT(count_lease && count_view.length == Fixture::region_count &&
               count_view.accumulator_count == 1);
        std::vector<uint64_t> count_rows(Fixture::region_count);
        std::vector<int64_t> count_values(Fixture::region_count);
        CUDA(cudaMemcpyAsync(count_rows.data(), count_view.region_rows,
                             count_rows.size() * sizeof(uint64_t),
                             cudaMemcpyDeviceToHost, consumer));
        CUDA(cudaMemcpyAsync(count_values.data(), count_view.values,
                             count_values.size() * sizeof(int64_t),
                             cudaMemcpyDeviceToHost, consumer));
        CUDA(cudaStreamSynchronize(consumer));
        check(cugeo_geometry_cuda_device_lease_release(count_lease, &diagnostic),
              diagnostic);
        std::vector<int64_t> expected_counts(Fixture::region_count);
        for (const auto& [point, region] : pairs) {
            (void)point;
            ++expected_counts[region];
        }
        for (uint64_t region = 0; region < Fixture::region_count; ++region)
            EXPECT(count_rows[region] == region);
        EXPECT(count_values == expected_counts);

        // A NULL radius produces one valid zero count per physical region and
        // performs no exact traversal. This is still a successful reduction,
        // not a fallback to pair materialization.
        request.spatial.radius.scalar_validity = 0;
        telemetry = descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();
        output = nullptr;
        check(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
                  owner.get(), points.get(), prepared.get(), &request,
                  &output, &telemetry, nullptr, &diagnostic),
              diagnostic);
        result null_radius(output);
        std::array<uint64_t, Fixture::region_count> rows{};
        std::array<int64_t, 3 * Fixture::region_count> values{};
        std::array<uint64_t, 3 * Fixture::region_count> counts{};
        std::array<uint8_t, 3 * Fixture::region_count> validity{};
        check(cugeo_geometry_cuda_result_copy_point_region_reductions_host(
                  null_radius.get(), rows.data(), values.data(), counts.data(),
                  validity.data(), 3, rows.size(), &diagnostic),
              diagnostic);
        EXPECT(std::all_of(values.begin(), values.end(),
                           [](int64_t value) { return value == 0; }));
        EXPECT(std::all_of(counts.begin(), counts.end(),
                           [](uint64_t value) { return value == 0; }));
        for (uint64_t region = 0; region < Fixture::region_count; ++region) {
            EXPECT(rows[region] == region);
            EXPECT(validity[region] == 1);
        }
        EXPECT(telemetry.completed_point_rows == 7 &&
               telemetry.candidate_pairs == 0 &&
               telemetry.exact_match_pairs == 0 &&
               telemetry.aggregate_updates == 0);

        request.spatial.radius.scalar_validity = 1;
        request.spatial.radius.scalar_value = -0.5;
        output = reinterpret_cast<cugeo_geometry_cuda_result*>(1);
        EXPECT(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
                   owner.get(), points.get(), prepared.get(), &request,
                   &output, &telemetry, nullptr, &diagnostic) ==
                   CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS &&
               !output);
        request.spatial.radius.scalar_value =
            -std::numeric_limits<double>::infinity();
        output = reinterpret_cast<cugeo_geometry_cuda_result*>(1);
        EXPECT(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
                   owner.get(), points.get(), prepared.get(), &request,
                   &output, &telemetry, nullptr, &diagnostic) ==
                   CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS &&
               !output);
        request.spatial.radius.scalar_value =
            std::numeric_limits<double>::infinity();
        output = reinterpret_cast<cugeo_geometry_cuda_result*>(1);
        EXPECT(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
                   owner.get(), points.get(), prepared.get(), &request,
                   &output, &telemetry, nullptr, &diagnostic) ==
                   CUGEO_GEOMETRY_CUDA_UNSUPPORTED &&
               !output);

        auto foreign_desc = fixture.points;
        foreign_desc.identity =
            {711, 712, 711, 712, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 3857};
        auto foreign_points = upload(owner, foreign_desc);
        auto foreign_request = reduction_request(
            owner, foreign_points, prepared, specs, producer, 1, 7);
        foreign_request.spatial.operation = CUGEO_GEOMETRY_CUDA_DWITHIN;
        foreign_request.spatial.radius = descriptor<cugeo_geometry_cuda_radius_desc>();
        foreign_request.spatial.radius.mode = CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR;
        foreign_request.spatial.radius.scalar_validity = 1;
        foreign_request.spatial.radius.scalar_value = -0.5;
        foreign_request.spatial.radius.count = 1;
        output = reinterpret_cast<cugeo_geometry_cuda_result*>(1);
        EXPECT(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
                   owner.get(), foreign_points.get(), prepared.get(),
                   &foreign_request, &output, &telemetry, nullptr,
                   &diagnostic) == CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS &&
               !output);
        foreign_request.spatial.radius.scalar_value =
            -std::numeric_limits<double>::infinity();
        output = reinterpret_cast<cugeo_geometry_cuda_result*>(1);
        EXPECT(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
                   owner.get(), foreign_points.get(), prepared.get(),
                   &foreign_request, &output, &telemetry, nullptr,
                   &diagnostic) == CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS &&
               !output);
        foreign_request.spatial.radius.scalar_value =
            std::numeric_limits<double>::quiet_NaN();
        output = reinterpret_cast<cugeo_geometry_cuda_result*>(1);
        EXPECT(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
                   owner.get(), foreign_points.get(), prepared.get(),
                   &foreign_request, &output, &telemetry, nullptr,
                   &diagnostic) == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH &&
               !output);
        foreign_request.spatial.radius.scalar_value =
            std::numeric_limits<double>::infinity();
        output = reinterpret_cast<cugeo_geometry_cuda_result*>(1);
        EXPECT(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
                   owner.get(), foreign_points.get(), prepared.get(),
                   &foreign_request, &output, &telemetry, nullptr,
                   &diagnostic) == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH &&
               !output);
        foreign_request.spatial.radius.scalar_value = 0.5;

        auto xyz_desc = fixture.points;
        fixture.point_dimensions[0] = 1;
        xyz_desc.identity =
            {721, 722, 721, 722, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 4326};
        auto xyz_points = upload(owner, xyz_desc);
        auto xyz_request = reduction_request(owner, xyz_points, prepared,
                                             specs, producer, 1, 7);
        xyz_request.spatial.operation = CUGEO_GEOMETRY_CUDA_DWITHIN;
        xyz_request.spatial.radius = foreign_request.spatial.radius;
        output = reinterpret_cast<cugeo_geometry_cuda_result*>(1);
        EXPECT(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
                   owner.get(), xyz_points.get(), prepared.get(), &xyz_request,
                   &output, &telemetry, nullptr, &diagnostic) ==
                   CUGEO_GEOMETRY_CUDA_UNSUPPORTED &&
               !output);

        // Dimensionality is an execution-capability check, not semantic
        // preflight. An empty declared Point slice and a scalar NULL radius
        // evaluate no pairs, so both succeed with zero updates even when the
        // carrier relation contains XYZ rows.
        xyz_request.spatial.left_offset = 0;
        xyz_request.spatial.left_count = 0;
        output = nullptr;
        check(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
                  owner.get(), xyz_points.get(), prepared.get(), &xyz_request,
                  &output, &telemetry, nullptr, &diagnostic),
              diagnostic);
        result empty_xyz_slice(output);
        EXPECT(info(empty_xyz_slice).length == Fixture::region_count);

        xyz_request.spatial.left_count = Fixture::point_count;
        xyz_request.spatial.radius.scalar_validity = 0;
        xyz_request.spatial.radius.scalar_value = -0.5;
        output = nullptr;
        check(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
                  owner.get(), xyz_points.get(), prepared.get(), &xyz_request,
                  &output, &telemetry, nullptr, &diagnostic),
              diagnostic);
        result null_xyz_radius(output);
        EXPECT(info(null_xyz_radius).length == Fixture::region_count);

        // Semantic errors retain their canonical precedence over the XY-only
        // execution admission check.
        xyz_request.spatial.radius.scalar_validity = 1;
        output = reinterpret_cast<cugeo_geometry_cuda_result*>(1);
        EXPECT(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
                   owner.get(), xyz_points.get(), prepared.get(), &xyz_request,
                   &output, &telemetry, nullptr, &diagnostic) ==
                   CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS &&
               !output);

        auto foreign_xyz_desc = xyz_desc;
        foreign_xyz_desc.identity =
            {731, 732, 731, 732, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 3857};
        auto foreign_xyz_points = upload(owner, foreign_xyz_desc);
        auto foreign_xyz_request = reduction_request(
            owner, foreign_xyz_points, prepared, specs, producer, 0,
            Fixture::point_count);
        foreign_xyz_request.spatial.operation = CUGEO_GEOMETRY_CUDA_DWITHIN;
        foreign_xyz_request.spatial.radius = foreign_request.spatial.radius;
        output = reinterpret_cast<cugeo_geometry_cuda_result*>(1);
        EXPECT(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
                   owner.get(), foreign_xyz_points.get(), prepared.get(),
                   &foreign_xyz_request, &output, &telemetry, nullptr,
                   &diagnostic) == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH &&
               !output);
        fixture.point_dimensions[0] = 0;
    }

    auto prepared = prepare(owner, regions, fixture.grouping(91, false));
    std::array<int64_t, Fixture::point_count> overflow_values{};
    overflow_values[0] = INT64_MAX;
    overflow_values[1] = 1;
    CUDA(cudaMemcpyAsync(first_values.pointer, overflow_values.data(),
                         sizeof(overflow_values), cudaMemcpyHostToDevice,
                         producer));
    auto sum = descriptor<cugeo_geometry_cuda_cuda_point_region_accumulator_desc>();
    sum.kind = CUGEO_GEOMETRY_CUDA_POINT_REGION_SUM_VALID_I64;
    sum.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID;
    sum.values = static_cast<const int64_t*>(first_values.pointer);
    sum.values_bytes = sizeof(overflow_values);
    std::array<cugeo_geometry_cuda_cuda_point_region_accumulator_desc, 3> overflow_specs =
        {sum, sum, sum};
    auto overflow_request = reduction_request(owner, points, prepared,
                                              overflow_specs, producer);
    overflow_request.accumulator_count = 1;
    overflow_request.accumulators_bytes = sizeof(sum);
    auto telemetry = descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_result* output = reinterpret_cast<cugeo_geometry_cuda_result*>(1);
    EXPECT(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
               owner.get(), points.get(), prepared.get(), &overflow_request,
               &output, &telemetry, nullptr, &diagnostic) == CUGEO_GEOMETRY_CUDA_CAPACITY &&
           !output);
    EXPECT(telemetry.decline_reason ==
           CUGEO_GEOMETRY_CUDA_POINT_REGION_REDUCTION_DECLINE_SIGNED_SUM_OVERFLOW);

    // Prepared semantic errors retain precedence over conservative aggregate
    // admission. The same overflowing column must report mixed CRS first.
    auto foreign_desc = fixture.points;
    foreign_desc.identity = {701, 702, 701, 702, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 3857};
    auto foreign_points = upload(owner, foreign_desc);
    auto mismatch_request = reduction_request(
        owner, foreign_points, prepared, overflow_specs, producer);
    mismatch_request.accumulator_count = 1;
    mismatch_request.accumulators_bytes = sizeof(sum);
    telemetry = descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();
    output = reinterpret_cast<cugeo_geometry_cuda_result*>(1);
    EXPECT(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
               owner.get(), foreign_points.get(), prepared.get(),
               &mismatch_request, &output, &telemetry, nullptr, &diagnostic) ==
               CUGEO_GEOMETRY_CUDA_CRS_MISMATCH &&
           !output);
    EXPECT(telemetry.decline_reason ==
           CUGEO_GEOMETRY_CUDA_POINT_REGION_REDUCTION_DECLINE_NONE);

    // -2^63 is representable and must not be mistaken for overflow.
    overflow_values.fill(0);
    overflow_values[0] = INT64_MIN;
    std::array<uint8_t, Fixture::point_count> only_first{};
    only_first[0] = 1;
    CUDA(cudaMemcpyAsync(first_values.pointer, overflow_values.data(),
                         sizeof(overflow_values), cudaMemcpyHostToDevice,
                         producer));
    CUDA(cudaMemcpyAsync(second_valid.pointer, only_first.data(),
                         sizeof(only_first), cudaMemcpyHostToDevice, producer));
    sum.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_U8;
    sum.validity = static_cast<const uint8_t*>(second_valid.pointer);
    sum.validity_bytes = only_first.size();
    overflow_specs[0] = sum;
    overflow_request.accumulators = overflow_specs.data();
    telemetry = descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();
    output = nullptr;
    check(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
              owner.get(), points.get(), prepared.get(), &overflow_request,
              &output, &telemetry, nullptr, &diagnostic),
          diagnostic);
    EXPECT(output);
    cugeo_geometry_cuda_result_release(output);

    auto count_spec = descriptor<cugeo_geometry_cuda_cuda_point_region_accumulator_desc>();
    count_spec.kind = CUGEO_GEOMETRY_CUDA_POINT_REGION_COUNT_VALID;
    count_spec.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_U8;
    count_spec.validity = static_cast<const uint8_t*>(count_valid.pointer);
    count_spec.validity_bytes = Fixture::point_count;
    overflow_specs[0] = overflow_specs[1] = overflow_specs[2] = count_spec;

    // A selected prepared index remains dense in physical-region space while
    // publishing original source-row lineage. Select duplicate-key source rows
    // 0 and 3, then prove both the dense results and lineage. The preparation
    // contract separately covers selected-only XY evidence from a mixed-axis
    // source relation before this public provider composition.
    Fixture selected_fixture;
    selected_fixture.region_states[4] = CUGEO_GEOMETRY_CUDA_EMPTY;
    selected_fixture.regions.identity =
        {801, 802, 801, 802, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 4326};
    auto selected_regions = upload(owner, selected_fixture.regions);
    auto selected_grouping = selected_fixture.grouping(501, true);

    Fixture sparse_literal_fixture;
    const auto sparse_literal_desc =
        one_region(sparse_literal_fixture, -0.5, 0.5, 901);
    auto sparse_literal = upload(owner, sparse_literal_desc);
    auto selection_request =
        descriptor<cugeo_geometry_cuda_literal_region_intersects_request>();
    selection_request.row_count = Fixture::region_count;
    auto sparse_mask = filter_literal_region_intersects(
        owner, sparse_literal, selected_regions, selection_request);
    auto selected_index_telemetry =
        descriptor<cugeo_geometry_cuda_selected_index_telemetry>();
    auto selected_index_stats = descriptor<cugeo_geometry_cuda_stats>();
    cugeo_geometry_cuda_index* raw_selected = nullptr;
    check(cugeo_geometry_cuda_index_prepare_selected(
              owner.get(), selected_regions.get(), sparse_mask.get(),
              &selected_grouping, &raw_selected, &selected_index_telemetry,
              &selected_index_stats, &diagnostic),
          diagnostic);
    index selected_index(raw_selected);
    EXPECT(info(selected_index).rows == 2);

    auto selected_request = reduction_request(
        owner, points, selected_index, overflow_specs, producer);
    selected_request.spatial.operation = CUGEO_GEOMETRY_CUDA_DWITHIN;
    selected_request.spatial.radius = descriptor<cugeo_geometry_cuda_radius_desc>();
    selected_request.spatial.radius.mode = CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR;
    selected_request.spatial.radius.scalar_validity = 1;
    selected_request.spatial.radius.scalar_value = 0.0;
    selected_request.spatial.radius.count = 1;
    selected_request.accumulator_count = 1;
    selected_request.accumulators_bytes = sizeof(count_spec);
    telemetry = descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();
    output = nullptr;
    check(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
              owner.get(), points.get(), selected_index.get(),
              &selected_request, &output, &telemetry, nullptr, &diagnostic),
          diagnostic);
    result selected_output(output);
    std::array<uint64_t, 2> selected_rows{};
    std::array<int64_t, 2> selected_values{};
    std::array<uint64_t, 2> selected_counts{};
    std::array<uint8_t, 2> selected_validity{};
    check(cugeo_geometry_cuda_result_copy_point_region_reductions_host(
              selected_output.get(), selected_rows.data(),
              selected_values.data(), selected_counts.data(),
              selected_validity.data(), 1, selected_rows.size(), &diagnostic),
          diagnostic);
    EXPECT((selected_rows == std::array<uint64_t, 2>{0, 3}));
    EXPECT((selected_values == std::array<int64_t, 2>{3, 3}));
    EXPECT((selected_counts == std::array<uint64_t, 2>{3, 3}));
    EXPECT((selected_validity == std::array<uint8_t, 2>{1, 1}));
    EXPECT(telemetry.region_count == 2 && telemetry.kernel_launches > 0);

    // An all-false selection is a reusable zero-region index. An otherwise
    // overflowing SUM is irrelevant because the pair domain has no cells: no
    // bound pass, traversal, or custom kernel runs.
    Fixture far_literal_fixture;
    const auto far_literal_desc =
        one_region(far_literal_fixture, 100.0, 101.0, 1001);
    auto far_literal = upload(owner, far_literal_desc);
    auto zero_mask = filter_literal_region_intersects(
        owner, far_literal, selected_regions, selection_request);
    cugeo_geometry_cuda_index* raw_zero = nullptr;
    check(cugeo_geometry_cuda_index_prepare_selected(
              owner.get(), selected_regions.get(), zero_mask.get(),
              &selected_grouping, &raw_zero, &selected_index_telemetry,
              &selected_index_stats, &diagnostic),
          diagnostic);
    index zero_index(raw_zero);
    EXPECT(info(zero_index).rows == 0);
    overflow_values.fill(0);
    overflow_values[0] = INT64_MAX;
    overflow_values[1] = 1;
    CUDA(cudaMemcpyAsync(first_values.pointer, overflow_values.data(),
                         sizeof(overflow_values), cudaMemcpyHostToDevice,
                         producer));
    auto zero_sum = descriptor<cugeo_geometry_cuda_cuda_point_region_accumulator_desc>();
    zero_sum.kind = CUGEO_GEOMETRY_CUDA_POINT_REGION_SUM_VALID_I64;
    zero_sum.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID;
    zero_sum.values = static_cast<const int64_t*>(first_values.pointer);
    zero_sum.values_bytes = sizeof(overflow_values);
    overflow_specs[0] = overflow_specs[1] = overflow_specs[2] = zero_sum;
    auto zero_xyz_desc = fixture.points;
    fixture.point_dimensions[0] = CUGEO_GEOMETRY_CUDA_XYZ;
    zero_xyz_desc.identity =
        {811, 812, 811, 812, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 4326};
    auto zero_xyz_points = upload(owner, zero_xyz_desc);
    fixture.point_dimensions[0] = 0;
    auto zero_request = reduction_request(owner, zero_xyz_points, zero_index,
                                          overflow_specs, producer);
    zero_request.spatial.operation = CUGEO_GEOMETRY_CUDA_DWITHIN;
    zero_request.spatial.radius = descriptor<cugeo_geometry_cuda_radius_desc>();
    zero_request.spatial.radius.mode = CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR;
    zero_request.spatial.radius.scalar_validity = 1;
    zero_request.spatial.radius.scalar_value = 0.0;
    zero_request.spatial.radius.count = 1;
    zero_request.accumulator_count = 1;
    zero_request.accumulators_bytes = sizeof(zero_sum);
    telemetry = descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();
    output = nullptr;
    check(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
              owner.get(), zero_xyz_points.get(), zero_index.get(),
              &zero_request, &output, &telemetry, nullptr, &diagnostic),
          diagnostic);
    result zero_output(output);
    EXPECT(info(zero_output).length == 0);
    EXPECT(telemetry.branch == CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_NONE &&
           telemetry.fallback_reason == CUGEO_GEOMETRY_CUDA_POINT_REGION_FALLBACK_NONE &&
           telemetry.region_count == 0 && telemetry.kernel_launches == 0 &&
           telemetry.overflow_reduction_passes == 0 &&
           telemetry.candidate_pairs == 0 && telemetry.exact_match_pairs == 0 &&
           telemetry.completed_point_rows == Fixture::point_count);
    check(cugeo_geometry_cuda_result_copy_point_region_reductions_host(
              zero_output.get(), nullptr, nullptr, nullptr, nullptr, 1, 0,
              &diagnostic),
          diagnostic);

    // A valid scalar radius is still unevaluated when either complete operand
    // domain is NULL. In particular, NULL suppresses both the XYZ/profile
    // admission and a conservative SUM bound that would otherwise decline.
    // Optional proximity metadata must not be retained for this zero-state
    // result.
    Fixture null_fixture;
    null_fixture.point_states.fill(CUGEO_GEOMETRY_CUDA_NULL);
    null_fixture.point_dimensions.fill(CUGEO_GEOMETRY_CUDA_XYZ);
    null_fixture.point_xy.fill(std::numeric_limits<double>::quiet_NaN());
    null_fixture.region_states.fill(CUGEO_GEOMETRY_CUDA_NULL);
    null_fixture.region_dimensions.fill(CUGEO_GEOMETRY_CUDA_XYZ);
    null_fixture.row_parts.fill(0);
    null_fixture.regions.parts = 0;
    null_fixture.regions.rings = 0;
    null_fixture.regions.vertices = 0;
    null_fixture.regions.coordinates = nullptr;
    null_fixture.regions.coordinates_bytes = 0;
    null_fixture.part_rings[0] = 0;
    null_fixture.ring_coordinates[0] = 0;
    null_fixture.regions.part_rings_bytes = sizeof(uint64_t);
    null_fixture.regions.ring_coordinates_bytes = sizeof(uint64_t);
    null_fixture.points.identity =
        {1201, 1202, 1201, 1202, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 4326};
    null_fixture.regions.identity =
        {1211, 1212, 1211, 1212, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 4326};
    auto null_points = upload(owner, null_fixture.points);
    auto null_regions = upload(owner, null_fixture.regions);
    auto null_index =
        prepare(owner, null_regions, null_fixture.grouping(1201, false));
    const auto null_index_before = info(null_index);
    auto null_request = reduction_request(owner, null_points, null_index,
                                          overflow_specs, producer);
    null_request.spatial.operation = CUGEO_GEOMETRY_CUDA_DWITHIN;
    null_request.spatial.radius = descriptor<cugeo_geometry_cuda_radius_desc>();
    null_request.spatial.radius.mode = CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR;
    null_request.spatial.radius.scalar_validity = 1;
    null_request.spatial.radius.scalar_value = 0.5;
    null_request.spatial.radius.count = 1;
    null_request.accumulator_count = 1;
    null_request.accumulators_bytes = sizeof(zero_sum);
    telemetry = descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();
    auto null_stats = descriptor<cugeo_geometry_cuda_stats>();
    output = nullptr;
    check(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
              owner.get(), null_points.get(), null_index.get(), &null_request,
              &output, &telemetry, &null_stats, &diagnostic),
          diagnostic);
    result null_output(output);
    std::array<uint64_t, Fixture::region_count> null_rows{};
    std::array<int64_t, Fixture::region_count> null_values{};
    std::array<uint64_t, Fixture::region_count> null_counts{};
    std::array<uint8_t, Fixture::region_count> null_validity{};
    check(cugeo_geometry_cuda_result_copy_point_region_reductions_host(
              null_output.get(), null_rows.data(), null_values.data(),
              null_counts.data(), null_validity.data(), 1, null_rows.size(),
              &diagnostic),
          diagnostic);
    EXPECT(std::all_of(null_values.begin(), null_values.end(),
                       [](int64_t value) { return value == 0; }));
    EXPECT(std::all_of(null_counts.begin(), null_counts.end(),
                       [](uint64_t value) { return value == 0; }));
    EXPECT(std::all_of(null_validity.begin(), null_validity.end(),
                       [](uint8_t value) { return value == 0; }));
    EXPECT(telemetry.completed_point_rows == Fixture::point_count &&
           telemetry.overflow_reduction_passes == 0 &&
           telemetry.candidate_pairs == 0 &&
           telemetry.exact_match_pairs == 0 &&
           telemetry.scalar_reads == null_stats.scalar_reads &&
           telemetry.physical_workspace_peak_bytes ==
               null_stats.scratch_bytes &&
           telemetry.logical_workspace_peak_bytes <=
               telemetry.physical_workspace_peak_bytes &&
           info(null_index).retained_device_bytes ==
               null_index_before.retained_device_bytes);

    auto empty_desc = fixture.points;
    empty_desc.rows = empty_desc.vertices = 0;
    empty_desc.coordinates = nullptr;
    empty_desc.coordinates_bytes = 0;
    empty_desc.states = empty_desc.dimensions = nullptr;
    empty_desc.states_bytes = empty_desc.dimensions_bytes = 0;
    auto empty_points = upload(owner, empty_desc);
    count_spec.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID;
    count_spec.validity = nullptr;
    count_spec.validity_bytes = 0;
    overflow_specs[0] = overflow_specs[1] = overflow_specs[2] = count_spec;
    auto empty_request = reduction_request(owner, empty_points, prepared,
                                           overflow_specs, producer, 0, 0);
    empty_request.accumulator_count = 1;
    empty_request.accumulators_bytes = sizeof(count_spec);
    output = nullptr;
    check(cugeo_geometry_cuda_reduce_prepared_point_regions_device(
              owner.get(), empty_points.get(), prepared.get(), &empty_request,
              &output, &telemetry, nullptr, &diagnostic),
          diagnostic);
    result empty_result(output);
    std::array<uint64_t, Fixture::region_count> rows{};
    std::array<int64_t, Fixture::region_count> zero_values{};
    std::array<uint64_t, Fixture::region_count> zero_counts{};
    std::array<uint8_t, Fixture::region_count> valid{};
    check(cugeo_geometry_cuda_result_copy_point_region_reductions_host(
              empty_result.get(), rows.data(), zero_values.data(),
              zero_counts.data(), valid.data(), 1, rows.size(), &diagnostic),
          diagnostic);
    EXPECT(std::all_of(zero_values.begin(), zero_values.end(),
                       [](int64_t value) { return value == 0; }));
    EXPECT(std::all_of(zero_counts.begin(), zero_counts.end(),
                       [](uint64_t value) { return value == 0; }));
    EXPECT(std::all_of(valid.begin(), valid.end(),
                       [](uint8_t value) { return value == 1; }));

    CUDA(cudaStreamDestroy(consumer));
    CUDA(cudaStreamDestroy(producer));
}

}  // namespace point_region_reduction_fixture

using namespace point_region_reduction_fixture;

int main(int argc, char** argv) {
    // Optional test-name arguments run only those cases, so sanitizer gates
    // can cover the small fixtures without the long-traversal ones. An
    // unknown name fails (tests/sdk/case_selection.hpp).
    const cugeo::geometry::cuda::test::Case cases[] = {
        {"differential_and_overflow", differential_and_overflow},
        {"multi_bundle_and_progress_cancellation",
         multi_bundle_and_progress_cancellation},
        {"adaptive_proximity_tile_capacity_admission",
         adaptive_proximity_tile_capacity_admission},
        {"topology_boundary_holes_multipart",
         topology_boundary_holes_multipart},
        {"group_mid_ring_continuation", group_mid_ring_continuation},
        {"persistent_lanes_below_points_oracle",
         persistent_lanes_below_points_oracle},
        {"group_reducer_and_pair_cursor_differential",
         group_reducer_and_pair_cursor_differential},
        {"morton_cursor_strategy_snapshot", morton_cursor_strategy_snapshot},
        {"morton_capacity_decline_retries", morton_capacity_decline_retries},
        {"optional_proximity_decline_after_sum_admission",
         optional_proximity_decline_after_sum_admission},
        {"cancellation", cancellation},
        {"order_decline_dwithin_oracle", order_decline_dwithin_oracle},
        {"wide_lane_state_capacity_fallback",
         wide_lane_state_capacity_fallback},
    };
    // Needs the allocation fault tracer; runs only when named.
    const std::string opt_in = "wide_lane_state_capacity_fallback";
    std::vector<char*> args(argv, argv + argc);
    if (argc < 2)
        for (const auto& entry : cases)
            if (entry.first != opt_in)
                args.push_back(const_cast<char*>(entry.first));
    try {
        cugeo::geometry::cuda::test::run_selected_cases(static_cast<int>(args.size()),
                                              args.data(), cases);
        std::cout << "prepared point-region reduction matches pair-bag "
                     "semantics, declines overflow, and cancels cleanly\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

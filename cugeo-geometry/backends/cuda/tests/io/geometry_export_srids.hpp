// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// Tier: every merge. Independent input/byte models cover local label mapping,
// both completion modes and offset widths. Uninitialized NULL-row labels are
// intentional: initcheck guards the descriptor's no-read contract.
namespace {
void effective_srid_exports(cugeo_geometry_cuda_context* context) {
    uint64_t version = 12000, checked = 0;
    for (uint32_t family = 1; family <= 6; ++family) {
        for (uint32_t dim = CUGEO_GEOMETRY_CUDA_XY; dim <= CUGEO_GEOMETRY_CUDA_XYZM; ++dim) {
            auto rows = rows_of(family);
            rows.push_back(rows.front());
            // Cross the export pass's 256-lane block boundary with mixed states.
            if (family == 1 && dim == CUGEO_GEOMETRY_CUDA_XY) {
                const auto pattern = rows;
                while (rows.size() < 513) rows.push_back(pattern[rows.size() % pattern.size()]);
            }
            const int32_t choices[] = {0, 999999, 4326, -1, INT32_MIN, INT32_MAX, 3857, 123456};
            std::vector<int32_t> labels;
            for (size_t i = 0; i < rows.size(); ++i) labels.push_back(choices[i % std::size(choices)]);
            Options options; options.family = family; options.dimension = dim;
            auto column = build(rows, options);
            Column storage;
            int32_t* device = nullptr;
            cuda(cudaMalloc(&device, labels.size() * sizeof(int32_t)));
            storage.device.push_back(device);
            // Every present row is written on the producer; NULL slots stay unread.
            for (size_t i = 0; i < rows.size(); ++i)
                if (rows[i].valid)
                    cuda(cudaMemcpyAsync(device + i, labels.data() + i, 4, cudaMemcpyHostToDevice, storage.stream));
            cuda(cudaStreamSynchronize(storage.stream));
            for (const int32_t uniform : {0, 3857}) {
                auto* geometry = import_arrow(context, column->schema, &column->device_array, CUGEO_GEOMETRY_CUDA_ANY, ++version, uniform);
                for (const auto range : {std::pair<uint64_t, uint64_t>{0, rows.size()}, {1, rows.size() - 2}, {rows.size(), 0}}) {
                    const auto [first, count] = range;
                    uint64_t nulls = 0;
                    for (uint64_t i = 0; i < count; ++i) nulls += !rows[first + i].valid;
                    // A subrange's labels are local, independently of first_row.
                    for (uint64_t i = 0; i < count; ++i)
                        if (rows[first + i].valid)
                            cuda(cudaMemcpyAsync(device + i, labels.data() + i, 4, cudaMemcpyHostToDevice, storage.stream));
                    cuda(cudaStreamSynchronize(storage.stream));
                    for (const uint32_t format : {0u, uint32_t(CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_INT32_OFFSETS),
                                                 uint32_t(CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_BIG_ENDIAN),
                                                 uint32_t(CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_INT32_OFFSETS |
                                                          CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_BIG_ENDIAN)}) {
                        const auto flags = uint32_t(CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB) | format;
                        std::vector<std::vector<uint8_t>> expected;
                        for (uint64_t i = 0; i < count; ++i)
                            expected.push_back(reference_wkb(rows[first + i], family, dim, true, labels[i],
                                                             flags & CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_BIG_ENDIAN));
                        auto blocking = try_export(context, geometry, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, flags,
                                                   first, count, 0, device, count * 4);
                        check(blocking->status, cugeo_geometry_cuda_diagnostic{});
                        expect(blocking->schema.metadata == nullptr, "per-row EWKB has no uniform CRS metadata");
                        expect_rows(wkb_rows(*blocking), expected, "effective SRID blocking");
                        StreamWords words;
                        // The write after this queued hold must precede the export's reads.
                        if (checked == 0) {
                            static const int32_t poison = 1234;
                            for (uint64_t i = 0; i < count; ++i)
                                if (rows[first + i].valid)
                                    cuda(cudaMemcpyAsync(device + i, &poison, 4, cudaMemcpyHostToDevice, storage.stream));
                            cuda(cudaLaunchHostFunc(storage.stream, hold_stream, nullptr));
                        }
                        for (uint64_t i = 0; i < count; ++i)
                            if (rows[first + i].valid)
                                cuda(cudaMemcpyAsync(device + i, labels.data() + i, 4, cudaMemcpyHostToDevice, storage.stream));
                        auto ordered = ordered_export(context, geometry, flags, count, storage.stream, words.outcome(),
                                                      CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, first, device, count * 4);
                        check(ordered->status, cugeo_geometry_cuda_diagnostic{});
                        expect(ordered->stats.scalar_reads == 0 && ordered->stats.d2h_bytes == 0,
                               "stream-ordered effective labels require no host readback");
                        Column consumer;
                        cuda(cudaStreamWaitEvent(consumer.stream, *static_cast<cudaEvent_t*>(ordered->array.sync_event), 0));
                        const auto outcome = words.read(consumer.stream);
                        expect(outcome[1] == 0, "effective SRID stream outcome");
                        expect_rows(ordered_rows(*ordered, nulls, outcome[3]), expected, "effective SRID stream-ordered");
                        ++checked;
                    }
                }
                cugeo_geometry_cuda_geometry_release(geometry);
            }
        }
    }
    for (const auto operation : {CUGEO_GEOMETRY_CUDA_GEOMETRY_CONSTRUCT_ENVELOPE, CUGEO_GEOMETRY_CUDA_GEOMETRY_CONSTRUCT_POINT}) {
        const bool is_point = operation == CUGEO_GEOMETRY_CUDA_GEOMETRY_CONSTRUCT_POINT;
        const auto envelope = [](double x, double y) {
            return Row{true, {{{xy(x, y), xy(x, y + 2), xy(x + 2, y + 2), xy(x + 2, y), xy(x, y)}}}};
        };
        const auto row = [&](double x, double y) { return is_point ? point(x, y) : envelope(x, y); };
        const std::vector<Row> rows{row(1, 2), row(3, 4), Row{false, {}}, row(1, 2)};
        Column storage;
        cugeo_geometry_cuda_cuda_geometry_construct_desc request = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_construct_desc);
        request.operation = operation; request.rows = rows.size();
        request.identity = identity(++version); request.producer_stream = storage.stream;
        cugeo_geometry_cuda_diagnostic diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
        check(cugeo_geometry_cuda_context_cuda_identity(context, &request.cuda_context, &request.device_ordinal, &diagnostic), diagnostic);
        request.selected = static_cast<const uint8_t*>(storage.upload(std::vector<uint8_t>{1, 1, 0, 1}));
        request.selected_bytes = rows.size();
        const std::vector<double> ordinates[]{{1, 3, 0, 1}, {2, 4, 0, 2}, {3, 5, 0, 3}, {4, 6, 0, 4}};
        for (unsigned axis = 0; axis < (is_point ? 2u : 4u); ++axis) {
            auto& column = request.ordinates[axis];
            column = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_float64_column_desc);
            column.length = rows.size(); column.values_bytes = rows.size() * sizeof(double);
            column.values = static_cast<const double*>(storage.upload(ordinates[axis]));
        }
        cugeo_geometry_cuda_geometry* geometry = nullptr;
        check(cugeo_geometry_cuda_geometry_construct_device(context, &request, &geometry, nullptr, &diagnostic), diagnostic);
        int32_t* device = nullptr;
        cuda(cudaMalloc(&device, rows.size() * sizeof(int32_t))); storage.device.push_back(device);
        const int32_t labels[]{4326, 3857, 0, -1};
        for (const auto& [first, count] : {std::pair<uint64_t, uint64_t>{0, rows.size()}, {1, 2}, {rows.size(), 0}}) {
            uint64_t nulls = 0;
            for (uint64_t i = 0; i < count; ++i) {
                nulls += !rows[first + i].valid;
                if (rows[first + i].valid)
                    cuda(cudaMemcpyAsync(device + i, labels + i, 4, cudaMemcpyHostToDevice, storage.stream));
            }
            cuda(cudaStreamSynchronize(storage.stream));
            for (const uint32_t endian : {0u, uint32_t(CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_BIG_ENDIAN)}) {
                const auto flags = uint32_t(CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB) | endian;
                std::vector<std::vector<uint8_t>> expected;
                for (uint64_t i = 0; i < count; ++i)
                    expected.push_back(reference_wkb(rows[first + i], is_point ? 1 : 3, CUGEO_GEOMETRY_CUDA_XY, true, labels[i], endian));
                auto blocking = try_export(context, geometry, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, flags,
                                           first, count, 0, device, count * 4);
                check(blocking->status, diagnostic);
                expect_rows(wkb_rows(*blocking), expected, "constructed WKB effective SRIDs blocking");
                StreamWords words;
                auto ordered = ordered_export(context, geometry, flags, count, storage.stream, words.outcome(),
                                              CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, first, device, count * 4);
                check(ordered->status, diagnostic);
                const auto outcome = words.read(storage.stream);
                expect(outcome[1] == 0, "constructed WKB effective SRID outcome");
                expect_rows(ordered_rows(*ordered, nulls, outcome[3]), expected,
                            "constructed WKB effective SRIDs stream-ordered");
                ++checked;
            }
        }
        for (const bool failed : {false, true}) {
            StreamWords extraction, words;
            cugeo_geometry_cuda_cuda_geometry_collection_extract_desc extract = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_collection_extract_desc);
            extract.family = is_point ? 1 : 3; extract.count = failed ? 1 : rows.size();
            extract.identity = request.identity; extract.cuda_context = request.cuda_context;
            extract.device_ordinal = request.device_ordinal; extract.producer_stream = storage.stream;
            extract.failure = extraction.failure();
            if (failed) {
                extract.rows = static_cast<const uint64_t*>(storage.upload(std::vector<uint64_t>{rows.size()}));
                extract.rows_bytes = 8;
            }
            for (size_t i = 0; i < rows.size(); ++i)
                if (rows[i].valid)
                    cuda(cudaMemcpyAsync(device + i, labels + i, 4, cudaMemcpyHostToDevice, storage.stream));
            cugeo_geometry_cuda_geometry* pending = nullptr;
            check(cugeo_geometry_cuda_geometry_collection_extract_device(context, geometry, &extract, &pending, nullptr, &diagnostic), diagnostic);
            auto ordered = ordered_export(context, pending, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB, extract.count,
                                          storage.stream, words.outcome(), CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB,
                                          0, device, extract.count * 4);
            check(ordered->status, diagnostic);
            cugeo_geometry_cuda_geometry_release(pending);
            const auto outcome = words.read(storage.stream), input = extraction.read(storage.stream);
            expect(outcome[1] == input[0] && (outcome[1] != 0) == failed, "pending stored labels preserve failure");
            if (failed)
                expect(cugeo_geometry_cuda_stream_failure_status(outcome[1], &diagnostic) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                       "pending stored label failure remains a descriptor error");
            else {
                std::vector<std::vector<uint8_t>> expected;
                for (size_t i = 0; i < rows.size(); ++i)
                    expected.push_back(reference_wkb(rows[i], is_point ? 1 : 3, CUGEO_GEOMETRY_CUDA_XY, true, labels[i]));
                const auto nulls = std::count_if(rows.begin(), rows.end(), [](const Row& row) { return !row.valid; });
                expect_rows(ordered_rows(*ordered, nulls, outcome[3]), expected, "pending stored effective labels");
            }
        }
        cugeo_geometry_cuda_geometry_release(geometry);
    }
    auto column = build({point(1, 2)}, Options{});
    auto* geometry = import_arrow(context, column->schema, &column->device_array, CUGEO_GEOMETRY_CUDA_POINT, ++version);
    Column storage;
    const auto* device = static_cast<const int32_t*>(storage.upload(std::vector<int32_t>(8, 4326)));
    storage.wait_host();
    struct Bad { const int32_t* data; uint64_t bytes, count; uint32_t encoding, flags; };
    const Bad bad[] = {
        {nullptr, 4, 1, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB},
        {device, 0, 1, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB},
        {device, 8, 1, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB},
        {reinterpret_cast<const int32_t*>(reinterpret_cast<uintptr_t>(device) + 1), 4, 1,
         CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB},
        {device, 4, 1, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, 0},
        {device, 4, 1, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW, 0},
        {device, 4, 1, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_ORDER_KEY, 0},
        {device, 4, 0, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB},
        {device + 8, 4, 1, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB},
    };
    for (const auto& b : bad) {
        const auto result = try_export(context, geometry, b.encoding, b.flags, 0, b.count, 0, b.data, b.bytes);
        expect(result->status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !result->schema.release && !result->array.array.release,
               "invalid effective SRID descriptor leaves released roots");
    }
    const int32_t host_label = 4326;
    expect(try_export(context, geometry, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB,
                      0, 1, 0, &host_label, 4)->status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "host SRID span refused");
    int32_t* managed = nullptr;
    cuda(cudaMallocManaged(&managed, 4));
    expect(try_export(context, geometry, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB,
                      0, 1, 0, managed, 4)->status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "managed labels refused");
    cuda(cudaFree(managed));
    CUcontext prior = nullptr, foreign = nullptr;
    expect(cuCtxGetCurrent(&prior) == CUDA_SUCCESS && cuCtxCreate(&foreign, nullptr, 0, 0) == CUDA_SUCCESS,
           "create label context");
    CUdeviceptr other = 0;
    expect(cuMemAlloc(&other, 4) == CUDA_SUCCESS && cuCtxSetCurrent(prior) == CUDA_SUCCESS, "foreign label storage");
    expect(try_export(context, geometry, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB,
                      0, 1, 0, reinterpret_cast<const int32_t*>(other), 4)->status == CUGEO_GEOMETRY_CUDA_WRONG_OWNER,
           "foreign-context labels refused");
    expect(cuCtxSetCurrent(foreign) == CUDA_SUCCESS && cuMemFree(other) == CUDA_SUCCESS &&
           cuCtxDestroy(foreign) == CUDA_SUCCESS && cuCtxSetCurrent(prior) == CUDA_SUCCESS, "release label context");
    cugeo_geometry_cuda_cuda_geometry_export_desc old = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_export_desc);
    old.encoding = CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB; old.row_count = 1;
    ArrowSchema schema{}; ArrowDeviceArray array{};
    cugeo_geometry_cuda_diagnostic diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    old.struct_size = 80;
    expect(cugeo_geometry_cuda_geometry_export_arrow_device(context, geometry, &old, &schema, &array, nullptr, nullptr,
                                              &diagnostic) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "old export size refused");
    cugeo_geometry_cuda_context* wrong = nullptr;
    cugeo_geometry_cuda_context_options options = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_context_options);
    expect(cugeo_geometry_cuda_context_create("wrong", &options, &wrong, &diagnostic) == CUGEO_GEOMETRY_CUDA_UNSUPPORTED && !wrong,
           "wrong export contract refused");
    cugeo_geometry_cuda_geometry_release(geometry);
    std::cout << "effective SRID exports PASS: " << checked << " range/identity/format cases, both modes\n";
}
void point_export_allocations(uint64_t count) {
    uint64_t cap = 1024ull << 20, blocking_peak = 0, checked = 0;
    bool exact_allocation = true;
    Column inputs;
    const auto* coordinates = static_cast<const double*>(inputs.upload(std::vector<double>{1, 2}));
    for (const bool bounded : {false, true}) {
        cugeo_geometry_cuda_context_options options = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_context_options);
        options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS; options.owned_device_bytes = cap;
        options.host_output_bytes = 16ull << 20; options.output_rows = 4096;
        options.point_tile = 128; options.work_per_launch = 1024;
        cugeo_geometry_cuda_context* context = nullptr;
        cugeo_geometry_cuda_diagnostic diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
        check(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST, &options, &context, &diagnostic), diagnostic);
        cugeo_geometry_cuda_cuda_geometry_construct_desc request = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_construct_desc);
        request.operation = CUGEO_GEOMETRY_CUDA_GEOMETRY_CONSTRUCT_POINT; request.rows = count;
        request.producer_stream = inputs.stream;
        check(cugeo_geometry_cuda_context_cuda_identity(context, &request.cuda_context, &request.device_ordinal, &diagnostic), diagnostic);
        for (unsigned axis = 0; axis < 2; ++axis) {
            request.ordinates[axis] = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_float64_column_desc);
            request.ordinates[axis].length = 1; request.ordinates[axis].values_bytes = sizeof(double);
            request.ordinates[axis].values = coordinates + axis;
        }
        cugeo_geometry_cuda_geometry* geometry = nullptr;
        check(cugeo_geometry_cuda_geometry_construct_device(context, &request, &geometry, nullptr, &diagnostic), diagnostic);
        for (const uint32_t flags : {0u, uint32_t(CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB),
                                    uint32_t(CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_BIG_ENDIAN),
                                    uint32_t(CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB | CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_BIG_ENDIAN)}) {
            const auto record = reference_wkb(point(1, 2), 1, CUGEO_GEOMETRY_CUDA_XY, flags & CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB,
                                              0, flags & CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_BIG_ENDIAN);
            const auto verify = [&](const Export& output, uint64_t bytes) {
                expect(bytes == count * record.size(), "uniform Point payload size from input model");
                const auto offsets = download<int64_t>(output.array.array.buffers[1], count + 1);
                const auto payload = download<uint8_t>(output.array.array.buffers[2], bytes);
                const auto validity = output.array.array.buffers[0] ?
                    download<uint8_t>(output.array.array.buffers[0], (count + 7) / 8) : std::vector<uint8_t>{};
                expect(offsets.back() == int64_t(bytes), "uniform Point final offset");
                bool matches = true;
                for (uint64_t i = 0; i < count; ++i)
                    matches &= offsets[i] == int64_t(i * record.size()) &&
                               (validity.empty() || (validity[i / 8] & (1u << (i % 8)))) &&
                               std::equal(record.begin(), record.end(), payload.begin() + i * record.size());
                expect(matches, "uniform Point bytes, offsets and validity match independent input model");
            };
            auto blocking = try_export(context, geometry, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, flags, 0, count);
            check(blocking->status, diagnostic); verify(*blocking, blocking->info.payload_bytes);
            const auto allocation = blocking->info.allocation_bytes;
            cugeo_geometry_cuda_memory_info memory = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_memory_info);
            check(cugeo_geometry_cuda_context_get_memory_info(context, &memory, &diagnostic), diagnostic);
            if (!bounded && checked == 0) blocking_peak = memory.owned_device_peak_bytes;
            blocking.reset();
            StreamWords words;
            auto ordered = ordered_export(context, geometry, flags, count, inputs.stream, words.outcome());
            check(ordered->status, diagnostic);
            const auto outcome = words.read(inputs.stream);
            expect(outcome[1] == 0 && outcome[2] == 0, "uniform Point ordered outcome");
            verify(*ordered, outcome[3]);
            std::cout << "Point allocation rows=" << count << " flags=" << flags << " cap=" << cap
                      << " blocking=" << allocation << " ordered=" << ordered->info.allocation_bytes
                      << " payload=" << outcome[3] << " blocking_peak=" << blocking_peak << '\n';
            exact_allocation &= ordered->info.allocation_bytes <= allocation;
            if (bounded) {
                StreamWords rejected_words;
                auto rejected = ordered_export(context, geometry, flags, count, inputs.stream, rejected_words.outcome());
                expect(rejected->status == CUGEO_GEOMETRY_CUDA_CAPACITY, "live Point result exhausts the established context cap");
                verify(*ordered, outcome[3]);
                ordered.reset();
                auto retry = ordered_export(context, geometry, flags, count, inputs.stream, words.outcome());
                check(retry->status, diagnostic);
                const auto restored = words.read(inputs.stream);
                expect(restored[1] == 0 && restored[2] == 0, "Point same-cap retry outcome");
                verify(*retry, restored[3]);
            }
            ++checked;
        }
        cugeo_geometry_cuda_geometry_release(geometry); cugeo_geometry_cuda_context_release(context);
        cap = blocking_peak;
    }
    // A uniform present Point has the exact modeled size in both modes (geometry_export.h).
    expect(exact_allocation, "Point ordered output exceeds exact blocking allocation");
    std::cout << "Point allocation PASS: " << checked << " format/context cases\n";
}
void effective_srid_lifetime() {
    cugeo_geometry_cuda_context_options options = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_context_options);
    options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS; options.owned_device_bytes = 64ull << 20;
    options.host_output_bytes = 8ull << 20; options.output_rows = 4096;
    options.point_tile = 128; options.work_per_launch = 1024;
    cugeo_geometry_cuda_diagnostic diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    for (const bool ordered : {false, true}) {
        cugeo_geometry_cuda_context* context = nullptr;
        check(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST, &options, &context, &diagnostic), diagnostic);
        auto column = build({point(1, 2), empty_point()}, Options{});
        auto* geometry = import_arrow(context, column->schema, &column->device_array, CUGEO_GEOMETRY_CUDA_POINT, 14000);
        Column storage;
        const auto* labels = static_cast<const int32_t*>(storage.upload(std::vector<int32_t>{4326, 3857}));
        StreamWords words;
        std::unique_ptr<Export> output;
        if (ordered)
            output = ordered_export(context, geometry, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB, 2, storage.stream,
                                    words.outcome(), CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, 0, labels, 8);
        else {
            storage.wait_host();
            output = try_export(context, geometry, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB,
                                0, 2, 0, labels, 8);
        }
        check(output->status, diagnostic);
        cugeo_geometry_cuda_geometry_release(geometry); cugeo_geometry_cuda_context_release(context);
        const auto outcome = words.read(storage.stream);
        cuda(cudaFree(storage.device.back())); storage.device.pop_back();
        const std::vector<std::vector<uint8_t>> expected{
            reference_wkb(point(1, 2), 1, CUGEO_GEOMETRY_CUDA_XY, true, 4326),
            reference_wkb(empty_point(), 1, CUGEO_GEOMETRY_CUDA_XY, true, 3857)};
        expect_rows(ordered ? ordered_rows(*output, 0, outcome[3]) : wkb_rows(*output), expected,
                    "effective labels after input, geometry and parent context release");
        output->schema.release(&output->schema);
    }
    std::cout << "effective SRID lifetime PASS\n";
}
}

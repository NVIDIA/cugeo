// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Public ABI of the device decimal parser: cugeo_geometry_cuda_decimal_parse_binary64_device.
// Every VALID row must be bit-identical to host strtod (17-digit shortest
// round-trip coordinates, random precisions, exponents, subnormals, the
// overflow boundary and round-half-even ties), with whitespace trimming,
// NULL rows under a sliced validity bitmap, int32 and int64 offsets, typed
// rejections, ADMIT_REJECTED, validation-only calls, the host report and
// the refusal of outputs that overlap an input and the acceptance of empty
// spans.
// Argument: random corpus size (default 200000).
#include "cugeo/geometry/cuda/api.h"
#include "cugeo/geometry/cuda/cuda_interop.h"

#include <cuda_runtime.h>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void expect(bool value, const std::string& message) {
    if (!value) throw std::runtime_error(message);
}
void cuda(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Column {
    std::vector<std::string> text;
    std::vector<bool> valid;  // empty: all valid
};

// Inputs and poisoned outputs written on the parse's producer stream: a
// pageable cudaMemcpy may return before its DMA lands, cudaMemset of device
// memory is asynchronous, and the legacy stream orders neither before a
// non-blocking producer stream.
struct Device {
    uint8_t* chars = nullptr;
    void* offsets = nullptr;
    uint8_t* validity = nullptr;
    double* values = nullptr;
    uint8_t* status = nullptr;
    uint64_t rows = 0, chars_bytes = 0, validity_bytes = 0, bit_offset = 0;
    bool wide = false;
    Device(const Column& column, bool wide_offsets, uint64_t validity_bit_offset, cudaStream_t stream)
        : rows(column.text.size()), bit_offset(validity_bit_offset), wide(wide_offsets) {
        std::string all = "prefix";  // sliced: offsets[0] != 0
        std::vector<int64_t> host(rows + 1);
        for (uint64_t i = 0; i < rows; ++i) {
            host[i] = int64_t(all.size());
            all += column.text[i];
        }
        host[rows] = int64_t(all.size());
        chars_bytes = all.size();
        cuda(cudaMalloc(&chars, chars_bytes));
        cuda(cudaMemcpyAsync(chars, all.data(), chars_bytes, cudaMemcpyHostToDevice, stream));
        if (wide) {
            cuda(cudaMalloc(&offsets, (rows + 1) * 8));
            cuda(cudaMemcpyAsync(offsets, host.data(), (rows + 1) * 8, cudaMemcpyHostToDevice, stream));
        } else {
            std::vector<int32_t> narrow(host.begin(), host.end());
            cuda(cudaMalloc(&offsets, (rows + 1) * 4));
            cuda(cudaMemcpyAsync(offsets, narrow.data(), (rows + 1) * 4, cudaMemcpyHostToDevice, stream));
        }
        if (!column.valid.empty()) {
            validity_bytes = (bit_offset + rows + 7) / 8;
            std::vector<uint8_t> bits(validity_bytes, 0);
            for (uint64_t i = 0; i < rows; ++i)
                if (column.valid[i]) bits[(bit_offset + i) / 8] |= uint8_t(1u << ((bit_offset + i) % 8));
            cuda(cudaMalloc(&validity, validity_bytes));
            cuda(cudaMemcpyAsync(validity, bits.data(), validity_bytes, cudaMemcpyHostToDevice, stream));
        }
        if (rows) {
            cuda(cudaMalloc(&values, rows * 8));
            cuda(cudaMemsetAsync(values, 0x5a, rows * 8, stream));
            cuda(cudaMalloc(&status, rows));
            cuda(cudaMemsetAsync(status, 0x5a, rows, stream));
        }
    }
    ~Device() {
        cudaFree(chars);
        cudaFree(offsets);
        if (validity) cudaFree(validity);
        if (values) cudaFree(values);
        if (status) cudaFree(status);
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};

struct Harness {
    cugeo_geometry_cuda_context* context = nullptr;
    cudaStream_t stream = nullptr;
    CUcontext cuda_context = nullptr;
    int32_t ordinal = 0;
    Harness() {
        cugeo_geometry_cuda_context_options options = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_context_options);
        options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
        options.owned_device_bytes = 1ull << 30;

        options.host_output_bytes = 16ull << 20;
        options.output_rows = 1024;
        options.point_tile = 128;
        options.work_per_launch = 1024;
        cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
        if (cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options, &context, &d)) throw std::runtime_error(d.message);
        if (cugeo_geometry_cuda_context_cuda_identity(context, &cuda_context, &ordinal, &d)) throw std::runtime_error(d.message);
        cuda(cudaSetDevice(ordinal));
        cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    }
    ~Harness() {
        cudaStreamDestroy(stream);
        cugeo_geometry_cuda_context_release(context);
    }
    cugeo_geometry_cuda_cuda_decimal_column_desc describe(const Device& device, uint32_t flags = 0, bool with_values = true,
                                            bool with_status = true) const {
        cugeo_geometry_cuda_cuda_decimal_column_desc input = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_decimal_column_desc);
        input.flags = flags | (device.wide ? CUGEO_GEOMETRY_CUDA_DECIMAL_OFFSETS_INT64 : 0);
        input.rows = device.rows;
        input.chars = device.chars;
        input.chars_bytes = device.chars_bytes;
        input.offsets = device.offsets;
        input.offsets_bytes = (device.rows + 1) * (device.wide ? 8 : 4);
        if (device.validity) {
            input.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ARROW_BITMAP;
            input.validity = device.validity;
            input.validity_bytes = device.validity_bytes;
            input.validity_bit_offset = device.bit_offset;
        }
        if (with_values && device.rows) {
            input.values = device.values;
            input.values_bytes = device.rows * 8;
        }
        if (with_status && device.rows) {
            input.row_status = device.status;
            input.row_status_bytes = device.rows;
        }
        input.cuda_context = cuda_context;
        input.device_ordinal = ordinal;
        input.producer_stream = stream;
        return input;
    }
    cugeo_geometry_cuda_status parse(const cugeo_geometry_cuda_cuda_decimal_column_desc& input, cugeo_geometry_cuda_cuda_decimal_parse_report* report,
                       std::string* message = nullptr) const {
        auto copy = input;
        copy.report = report;
        cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
        cugeo_geometry_cuda_stats stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        const auto status = cugeo_geometry_cuda_decimal_parse_binary64_device(context, &copy, &stats, &d);
        if (message) *message = d.message;
        return status;
    }
};

std::vector<double> read_values(const Device& device) {
    std::vector<double> out(device.rows);
    if (device.rows) cuda(cudaMemcpy(out.data(), device.values, device.rows * 8, cudaMemcpyDeviceToHost));
    return out;
}
std::vector<uint8_t> read_status(const Device& device) {
    std::vector<uint8_t> out(device.rows);
    if (device.rows) cuda(cudaMemcpy(out.data(), device.status, device.rows, cudaMemcpyDeviceToHost));
    return out;
}
uint64_t bits(double value) {
    uint64_t out;
    std::memcpy(&out, &value, 8);
    return out;
}

// Host oracle: the status the ABI must report and, for VALID, strtod's value.
uint8_t oracle(const std::string& text, bool present, double& value) {
    value = 0.0;
    if (!present) return CUGEO_GEOMETRY_CUDA_DECIMAL_ROW_NULL;
    auto space = [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r'; };
    size_t begin = 0, end = text.size();
    while (begin < end && space(text[begin])) ++begin;
    while (end > begin && space(text[end - 1])) --end;
    const std::string token = text.substr(begin, end - begin);
    // Grammar: [+-]? ( D+ ( '.' D* )? | '.' D+ ) ( [eE] [+-]? D+ )?
    size_t p = 0;
    if (p < token.size() && (token[p] == '+' || token[p] == '-')) ++p;
    size_t digits = 0;
    while (p < token.size() && std::isdigit(static_cast<unsigned char>(token[p]))) { ++p; ++digits; }
    if (p < token.size() && token[p] == '.') {
        ++p;
        while (p < token.size() && std::isdigit(static_cast<unsigned char>(token[p]))) { ++p; ++digits; }
    }
    if (!digits) return CUGEO_GEOMETRY_CUDA_DECIMAL_ROW_INVALID_NUMBER;
    if (p < token.size() && (token[p] == 'e' || token[p] == 'E')) {
        ++p;
        if (p < token.size() && (token[p] == '+' || token[p] == '-')) ++p;
        const size_t exponent = p;
        while (p < token.size() && std::isdigit(static_cast<unsigned char>(token[p]))) ++p;
        if (p == exponent) return CUGEO_GEOMETRY_CUDA_DECIMAL_ROW_INVALID_NUMBER;
    }
    if (p != token.size()) return CUGEO_GEOMETRY_CUDA_DECIMAL_ROW_INVALID_NUMBER;
    value = std::strtod(token.c_str(), nullptr);
    if (std::isinf(value)) {
        value = 0.0;
        return CUGEO_GEOMETRY_CUDA_DECIMAL_ROW_NONFINITE;
    }
    return CUGEO_GEOMETRY_CUDA_DECIMAL_ROW_VALID;
}

std::string format(const char* spec, double value) {
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), spec, value);
    return buffer;
}

Column corpus(uint64_t count, std::mt19937_64& random) {
    Column column;
    auto add = [&](std::string text, bool present = true) {
        column.text.push_back(std::move(text));
        column.valid.push_back(present);
    };
    // Edge cases first.
    for (const char* text :
         {"0", "-0", "+0", "0.0", ".5", "5.", "-.5", "1e5", "1E+5", "1e-5", "12345678901234567890123456789",
          "9007199254740993", "9007199254740993.0000000000000000001", "2.2250738585072011e-308",
          "2.2250738585072012e-308", "4.9406564584124654e-324", "2.4703282292062327e-324",
          "2.4703282292062328e-324", "1e-400", "-1e-400", "1.7976931348623157e308", "1.7976931348623158e308",
          "1.7976931348623159e308", "179769313486231580793728971405303415079934132710037826936173778980444968292764750946649017977587207096330286416692887910946555547851940402630657488671505820681908902000708383676273854845817711531764475730270069855571366959622842914819860834936475292719074168444365510704342711559699508093042880177904174497791",
          "1e309", "-1e309", "1e99999999999999999999", "0.1", "0.2", "0.3", "-122.41941550000001",
          "37.774929499999999", "  12.5  ", "\t-3.25\r", "\n7\n", "\v\f8\r\n"})
        add(text);
    for (const char* text : {"", "   ", "nan", "NaN", "inf", "-Infinity", "1e", "e5", "--1", "+-1", "1,5",
                             "0x1p3", "1.2.3", "1 2", "1e+", ".", "-", "1d5", "١٢"})
        add(text);
    add("garbage but NULL", false);
    add("", false);
    std::uniform_real_distribution<double> lon(-180.0, 180.0), lat(-90.0, 90.0);
    std::uniform_int_distribution<int> precision(1, 17), exponent(-330, 310), which(0, 9);
    std::uniform_int_distribution<uint64_t> raw;
    for (uint64_t i = 0; i < count; ++i) {
        switch (which(random)) {
        case 0: case 1: case 2:
            add(format("%.17g", lon(random)));  // 17-digit shortest round-trip coordinates
            break;
        case 3: case 4:
            add(format("%.17g", lat(random)));
            break;
        case 5: {
            char spec[16];
            std::snprintf(spec, sizeof(spec), "%%.%de", precision(random) - 1);
            add(format(spec, std::ldexp(1.0 + double(raw(random) % 1000000) / 1e6, exponent(random) * 3)));
            break;
        }
        case 6: {
            double value;
            uint64_t word = raw(random) & 0x7fefffffffffffffull;
            std::memcpy(&value, &word, 8);
            add(format(i & 1 ? "%.17g" : "%.25e", value));
            break;
        }
        case 7:
            // Near-halfway: the exact midpoint of two adjacent doubles.
            add(format("%.40g", std::nextafter(lon(random), 1e9)) + "0000000000001");
            break;
        case 8:
            add(format("%.17g", lon(random)), (raw(random) & 3) != 0);
            break;
        default:
            add(std::to_string(int64_t(raw(random) >> (raw(random) % 64))));
            break;
        }
    }
    return column;
}

void check_column(const Harness& harness, const Column& column, bool wide, uint64_t bit_offset) {
    Device device(column, wide, bit_offset, harness.stream);
    cugeo_geometry_cuda_cuda_decimal_parse_report report = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_decimal_parse_report);
    std::string message;
    // Rejected rows: without ADMIT_REJECTED the call fails naming the lowest.
    uint64_t expected_failures = 0, first_failure = UINT64_MAX;
    uint8_t first_status = 0;
    std::vector<uint8_t> expected_status(device.rows);
    std::vector<double> expected_value(device.rows);
    for (uint64_t i = 0; i < device.rows; ++i) {
        expected_status[i] = oracle(column.text[i], column.valid.empty() || column.valid[i], expected_value[i]);
        if (expected_status[i] >= CUGEO_GEOMETRY_CUDA_DECIMAL_ROW_FIRST_FAILURE) {
            ++expected_failures;
            if (first_failure == UINT64_MAX) {
                first_failure = i;
                first_status = expected_status[i];
            }
        }
    }
    const auto input = harness.describe(device);
    const auto strict = harness.parse(input, &report, &message);
    if (expected_failures) {
        expect(strict == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "a rejected row must fail the strict parse");
        expect(message.find("invalid decimal row " + std::to_string(first_failure) + ":") == 0,
               "diagnostic names the lowest rejected row: " + message);
    } else {
        expect(strict == CUGEO_GEOMETRY_CUDA_SUCCESS, "clean column parses: " + message);
    }
    expect(report.row_statuses_final == 1 && report.failed_rows == expected_failures &&
               report.first_failure_row == (expected_failures ? first_failure : 0) &&
               report.first_failure_status == first_status,
           "strict report");
    // ADMIT_REJECTED succeeds with every status and value final.
    expect(harness.parse(harness.describe(device, CUGEO_GEOMETRY_CUDA_DECIMAL_ADMIT_REJECTED), &report, &message) == CUGEO_GEOMETRY_CUDA_SUCCESS,
           "ADMIT_REJECTED parse: " + message);
    expect(report.failed_rows == expected_failures, "admitted report");
    const auto statuses = read_status(device);
    const auto values = read_values(device);
    uint64_t exact_mismatch = 0;
    for (uint64_t i = 0; i < device.rows; ++i) {
        if (statuses[i] != expected_status[i]) {
            throw std::runtime_error("row " + std::to_string(i) + " '" + column.text[i] + "' status " +
                                     std::to_string(statuses[i]) + " expected " + std::to_string(expected_status[i]));
        }
        if (bits(values[i]) != bits(expected_value[i])) {
            ++exact_mismatch;
            std::fprintf(stderr, "row %" PRIu64 " '%s': %a vs strtod %a\n", i, column.text[i].c_str(), values[i],
                         expected_value[i]);
        }
    }
    expect(!exact_mismatch, "values must be bit-identical to strtod");
    // Validation only: no values, no row status; the report still decides.
    expect(harness.parse(harness.describe(device, CUGEO_GEOMETRY_CUDA_DECIMAL_ADMIT_REJECTED, false, false), &report, &message) ==
               CUGEO_GEOMETRY_CUDA_SUCCESS,
           "validation-only parse: " + message);
    expect(report.failed_rows == expected_failures && report.first_failure_status == first_status,
           "validation-only report");
}

void check_descriptors(const Harness& harness) {
    Column column;
    column.text = {"1.5", "2.5"};
    Device device(column, false, 0, harness.stream);
    auto input = harness.describe(device);
    cugeo_geometry_cuda_cuda_decimal_parse_report report = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_decimal_parse_report);
    auto bad = input;
    bad.flags |= 1u << 7;
    expect(harness.parse(bad, &report) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "unknown flag");
    bad = input;
    bad.values_bytes = 8;
    expect(harness.parse(bad, &report) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "values extent");
    bad = input;
    bad.offsets_bytes = 8;
    expect(harness.parse(bad, &report) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "offsets extent");
    bad = input;
    bad.reserved[2] = 1;
    expect(harness.parse(bad, &report) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "reserved");
    bad = input;
    bad.producer_stream = nullptr;
    expect(harness.parse(bad, &report) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "default stream");
    // Offsets outside the characters always fail, ADMIT_REJECTED or not.
    std::vector<int32_t> broken{6, 9, 9999};  // row 0 is "1.5"; row 1 ends past the buffer
    void* offsets = nullptr;
    cuda(cudaMalloc(&offsets, 12));
    cuda(cudaMemcpyAsync(offsets, broken.data(), 12, cudaMemcpyHostToDevice, harness.stream));
    bad = harness.describe(device, CUGEO_GEOMETRY_CUDA_DECIMAL_ADMIT_REJECTED);
    bad.offsets = offsets;
    std::string message;
    const auto broken_status = harness.parse(bad, &report, &message);
    expect(broken_status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && message.find("invalid decimal row 1: row offsets") == 0 && report.row_statuses_final == 1 &&
               report.first_failure_status == CUGEO_GEOMETRY_CUDA_DECIMAL_ROW_BAD_OFFSETS,
           "bad offsets: " + message);
    cudaFree(offsets);
    // Zero rows.
    Column empty;
    Device none(empty, true, 0, harness.stream);
    expect(harness.parse(harness.describe(none), &report) == CUGEO_GEOMETRY_CUDA_SUCCESS && report.failed_rows == 0, "empty column");
}

// values and row_status must not overlap the chars, offsets or validity
// (cugeo_geometry_cuda_cuda_decimal_column_desc): an output sharing one byte (one aligned
// double for values) with an input at either end is CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR; an
// output adjacent to it on either side is accepted and holds the oracle's
// values and statuses.
void check_overlaps(const Harness& harness) {
    const std::vector<std::string> text{"1.5", " -2.25", "7"};
    const std::vector<bool> present{true, true, false};
    std::string chars;
    std::vector<int32_t> offsets{0};
    for (const auto& t : text) {
        chars += t;
        offsets.push_back(int32_t(chars.size()));
    }
    const uint64_t rows = text.size();
    const uint8_t bitmap = 0x3;
    std::vector<double> want_values(rows);
    std::vector<uint8_t> want_status(rows);
    for (uint64_t i = 0; i < rows; ++i) want_status[i] = oracle(text[i], present[i], want_values[i]);
    // Inputs sit 256 bytes apart in one allocation, so an output adjacent to
    // one input never reaches another.
    struct Input {
        const char* name;
        uint64_t at, bytes;
    };
    const Input inputs[] = {{"chars", 256, chars.size()}, {"offsets", 512, offsets.size() * 4}, {"validity", 768, 1}};
    uint8_t* arena = nullptr;
    cuda(cudaMalloc(&arena, 1024));
    cuda(cudaMemcpyAsync(arena + inputs[0].at, chars.data(), inputs[0].bytes, cudaMemcpyHostToDevice, harness.stream));
    cuda(cudaMemcpyAsync(arena + inputs[1].at, offsets.data(), inputs[1].bytes, cudaMemcpyHostToDevice,
                         harness.stream));
    cuda(cudaMemcpyAsync(arena + inputs[2].at, &bitmap, 1, cudaMemcpyHostToDevice, harness.stream));
    cuda(cudaStreamSynchronize(harness.stream));
    double* values = nullptr;
    uint8_t* status = nullptr;
    cuda(cudaMalloc(&values, rows * 8));
    cuda(cudaMalloc(&status, rows));
    for (unsigned output = 0; output < 2; ++output)
        for (const auto& in : inputs) {
            const uint64_t width = output ? 1 : 8, bytes = rows * width, end = in.at + in.bytes;
            const struct {
                uint64_t start;
                bool overlaps;
            } placements[] = {{(end - 1) / width * width, true},
                              {in.at + width - bytes, true},
                              {(end + width - 1) / width * width, false},
                              {in.at - bytes, false}};
            for (const auto& p : placements) {
                const std::string what = std::string("overlap ") + (output ? "row_status " : "values ") + in.name +
                                         " at " + std::to_string(p.start);
                cugeo_geometry_cuda_cuda_decimal_column_desc input = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_decimal_column_desc);
                input.rows = rows;
                input.chars = arena + inputs[0].at;
                input.chars_bytes = inputs[0].bytes;
                input.offsets = arena + inputs[1].at;
                input.offsets_bytes = inputs[1].bytes;
                input.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ARROW_BITMAP;
                input.validity = arena + inputs[2].at;
                input.validity_bytes = inputs[2].bytes;
                input.values = output ? values : reinterpret_cast<double*>(arena + p.start);
                input.values_bytes = rows * 8;
                input.row_status = output ? arena + p.start : status;
                input.row_status_bytes = rows;
                input.cuda_context = harness.cuda_context;
                input.device_ordinal = harness.ordinal;
                input.producer_stream = harness.stream;
                cugeo_geometry_cuda_cuda_decimal_parse_report report = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_decimal_parse_report);
                std::string message;
                const auto result = harness.parse(input, &report, &message);
                if (p.overlaps) {
                    expect(result == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, what + ": status " + std::to_string(result) + " " + message);
                    continue;
                }
                expect(result == CUGEO_GEOMETRY_CUDA_SUCCESS, what + ": status " + std::to_string(result) + " " + message);
                std::vector<double> got_values(rows);
                std::vector<uint8_t> got_status(rows);
                cuda(cudaMemcpy(got_values.data(), input.values, rows * 8, cudaMemcpyDeviceToHost));
                cuda(cudaMemcpy(got_status.data(), input.row_status, rows, cudaMemcpyDeviceToHost));
                expect(got_status == want_status, what + ": row status");
                for (uint64_t i = 0; i < rows; ++i)
                    expect(bits(got_values[i]) == bits(want_values[i]), what + ": value of row " + std::to_string(i));
            }
        }
    cuda(cudaFree(status));
    cuda(cudaFree(values));
    cuda(cudaFree(arena));
}

// A zero-byte span shares no byte with any span. An all-NULL column's empty
// chars whose pointer lies inside an output, and a zero-row column's empty
// output whose pointer lies in the chars, offsets or validity, are accepted.
void check_empty_spans(const Harness& harness) {
    uint8_t* arena = nullptr;
    cuda(cudaMalloc(&arena, 1024));
    cuda(cudaMemsetAsync(arena, 0, 1024, harness.stream));
    cuda(cudaStreamSynchronize(harness.stream));
    double null_value = 0;
    const uint8_t null_status = oracle("", false, null_value);
    const auto run = [&](const std::string& what, uint64_t rows, const uint8_t* chars, uint64_t chars_bytes,
                         uint64_t offsets_bytes, uint64_t validity_bytes, bool status_output, uint8_t* span) {
        double* values = nullptr;
        uint8_t* status = nullptr;
        if (rows) {
            cuda(cudaMalloc(&values, rows * 8));
            cuda(cudaMalloc(&status, rows));
        }
        cugeo_geometry_cuda_cuda_decimal_column_desc input = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_decimal_column_desc);
        input.rows = rows;
        input.chars = chars;
        input.chars_bytes = chars_bytes;
        input.offsets = arena + 512;
        input.offsets_bytes = offsets_bytes;
        input.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ARROW_BITMAP;
        input.validity = arena + 768;
        input.validity_bytes = validity_bytes;
        input.values = status_output ? values : reinterpret_cast<double*>(span);
        input.values_bytes = rows * 8;
        input.row_status = status_output ? span : status;
        input.row_status_bytes = rows;
        input.cuda_context = harness.cuda_context;
        input.device_ordinal = harness.ordinal;
        input.producer_stream = harness.stream;
        cugeo_geometry_cuda_cuda_decimal_parse_report report = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_decimal_parse_report);
        std::string message;
        const auto result = harness.parse(input, &report, &message);
        expect(result == CUGEO_GEOMETRY_CUDA_SUCCESS, what + ": status " + std::to_string(result) + " " + message);
        if (rows) {
            std::vector<double> got_values(rows);
            std::vector<uint8_t> got_status(rows);
            cuda(cudaMemcpy(got_values.data(), input.values, rows * 8, cudaMemcpyDeviceToHost));
            cuda(cudaMemcpy(got_status.data(), input.row_status, rows, cudaMemcpyDeviceToHost));
            expect(got_status == std::vector<uint8_t>(rows, null_status), what + ": row status");
            for (uint64_t i = 0; i < rows; ++i)
                expect(bits(got_values[i]) == bits(null_value), what + ": value of row " + std::to_string(i));
        }
        cuda(cudaFree(status));
        cuda(cudaFree(values));
    };
    const char* names[] = {"values", "row_status"};
    for (unsigned output = 0; output < 2; ++output)
        run(std::string("empty chars inside ") + names[output], 3, arena + 1, 0, 16, 1, output, arena);
    struct Input {
        const char* name;
        uint64_t at, bytes;
    };
    const Input inputs[] = {{"chars", 256, 16}, {"offsets", 512, 4}, {"validity", 768, 8}};
    for (unsigned output = 0; output < 2; ++output)
        for (const auto& in : inputs)
            for (const uint64_t at : {in.at, in.at + (output ? 1 : 8)}) {
                if (at >= in.at + in.bytes) continue;
                run(std::string("empty ") + names[output] + " inside " + in.name + " at " + std::to_string(at), 0,
                    arena + 256, 16, 4, 8, output, arena + at);
            }
    cuda(cudaFree(arena));
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const uint64_t count = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 200000;
        Harness harness;
        std::mt19937_64 random(0x5eedc5f);
        const Column column = corpus(count, random);
        check_column(harness, column, false, 0);
        check_column(harness, column, true, 5);
        // A clean all-valid column succeeds strictly.
        Column clean;
        for (uint64_t i = 0; i < count / 4 + 1; ++i) clean.text.push_back(format("%.17g", double(i) * 0.1 - 90.0));
        check_column(harness, clean, false, 0);
        check_descriptors(harness);
        check_overlaps(harness);
        check_empty_spans(harness);
        std::cout << "decimal parse: " << column.text.size() << " rows bit-identical to strtod\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "decimal parse test failed: " << error.what() << '\n';
        return 1;
    }
}

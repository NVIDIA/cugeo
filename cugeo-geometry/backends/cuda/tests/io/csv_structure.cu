// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Public ABI of the CSV record-structure scan: cugeo_geometry_cuda_csv_structure_device.
// Fixed cases (quoted delimiters and line feeds, doubled and literal quotes,
// CRLF, blank records, a missing final line feed, short and long records, an
// unterminated quote, text after a closing quote, a carriage-return record,
// other delimiter/quote bytes, descriptor refusals), then random inputs over
// a small alphabet compared with a sequential host reference, then a large
// well-formed input. Argument: random case count (default 3000).
#include "cugeo/geometry/cuda/api.h"
#include "cugeo/geometry/cuda/cuda_interop.h"

#include <cuda_runtime.h>
#include <charconv>
#include <cstdint>
#include <iostream>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
void expect(bool value, const std::string& message) {
    if (!value) throw std::runtime_error(message);
}
void cuda(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Verdict {
    uint32_t status = CUGEO_GEOMETRY_CUDA_CSV_STRUCTURE_OK;
    uint64_t records = 0, fields = 0, bad_records = 0, first_bad_record = 0, first_bad_fields = 0,
             first_bad_byte = 0;
};
std::string show(const Verdict& v) {
    return "status " + std::to_string(v.status) + " records " + std::to_string(v.records) + " fields " +
           std::to_string(v.fields) + " bad " + std::to_string(v.bad_records) + " first record " +
           std::to_string(v.first_bad_record) + " first fields " + std::to_string(v.first_bad_fields) +
           " first byte " + std::to_string(v.first_bad_byte);
}
bool operator==(const Verdict& a, const Verdict& b) {
    return a.status == b.status && a.records == b.records && a.fields == b.fields && a.bad_records == b.bad_records &&
           a.first_bad_record == b.first_bad_record && a.first_bad_fields == b.first_bad_fields &&
           a.first_bad_byte == b.first_bad_byte;
}

// Sequential reference of the documented rules.
Verdict reference(const std::string& s, char delimiter = ',', char quote = '"') {
    enum { START, UNQUOTED, QUOTED, PENDING } state = START;
    struct Record {
        uint64_t begin, end, fields;
    };
    std::vector<Record> records;
    uint64_t begin = 0, separators = 0, malformed = UINT64_MAX, opening = UINT64_MAX;
    const uint64_t n = s.size();
    const auto end_record = [&](uint64_t end) {
        records.push_back({begin, end, separators + 1});
        begin = end + 1;
        separators = 0;
        state = START;
    };
    for (uint64_t i = 0; i < n; ++i) {
        const char c = s[i];
        const bool next_quote = i + 1 < n && s[i + 1] == quote;
        switch (state) {
        case START:
        case UNQUOTED:
            if (c == quote && state == START) {
                state = QUOTED;
                opening = i;
            } else if (c == delimiter) {
                ++separators;
                state = START;
            } else if (c == '\n') {
                end_record(i);
            } else {
                state = UNQUOTED;
            }
            break;
        case QUOTED:
            if (c == quote) {
                if (i && s[i - 1] == '\n' && next_quote && malformed == UINT64_MAX) malformed = i;
                state = PENDING;
            }
            break;
        case PENDING:
            if (c == quote) {
                state = QUOTED;
            } else if (c == delimiter) {
                ++separators;
                state = START;
            } else if (c == '\n') {
                end_record(i);
            } else {
                if (!(c == '\r' && i + 1 < n && s[i + 1] == '\n') && malformed == UINT64_MAX) malformed = i;
                state = UNQUOTED;
            }
            break;
        }
    }
    const bool unterminated = state == QUOTED;
    if (begin < n) records.push_back({begin, n, separators + 1});
    const auto blank = [&](const Record& r) { return r.end == r.begin || (s[r.begin] == '\r' && r.end - r.begin == 1); };
    const auto carriage = [&](const Record& r) { return r.end > r.begin + 1 && s[r.begin] == '\r'; };
    Verdict v;
    uint64_t failure = UINT64_MAX;
    const auto consider = [&](uint64_t byte, uint32_t status) {
        if (byte < failure) {
            failure = byte;
            v.status = status;
        }
    };
    const Record* header = nullptr;
    for (uint64_t k = 0; k < records.size(); ++k) {
        const auto& r = records[k];
        if (unterminated && k + 1 == records.size()) continue;
        if (carriage(r)) {
            consider(r.begin, CUGEO_GEOMETRY_CUDA_CSV_STRUCTURE_CARRIAGE_RETURN);
            continue;
        }
        if (blank(r)) continue;
        ++v.records;
        if (!header) {
            header = &r;
            v.fields = r.fields;
        } else if (r.fields != header->fields) {
            ++v.bad_records;
            consider(r.begin, CUGEO_GEOMETRY_CUDA_CSV_STRUCTURE_FIELD_COUNT);
        }
    }
    if (malformed != UINT64_MAX) consider(malformed, CUGEO_GEOMETRY_CUDA_CSV_STRUCTURE_MALFORMED_QUOTE);
    if (unterminated) consider(opening, CUGEO_GEOMETRY_CUDA_CSV_STRUCTURE_UNTERMINATED_QUOTE);
    if (v.status != CUGEO_GEOMETRY_CUDA_CSV_STRUCTURE_OK) {
        v.first_bad_byte = failure;
        for (const auto& r : records) {
            if (r.end >= failure) {
                if (v.status == CUGEO_GEOMETRY_CUDA_CSV_STRUCTURE_FIELD_COUNT) v.first_bad_fields = r.fields;
                break;
            }
            v.first_bad_record += !blank(r) && !carriage(r);
        }
    }
    return v;
}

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
    cugeo_geometry_cuda_cuda_csv_structure_desc describe(const uint8_t* chars, uint64_t bytes, char delimiter, char quote) const {
        cugeo_geometry_cuda_cuda_csv_structure_desc input = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_csv_structure_desc);
        input.delimiter = uint8_t(delimiter);
        input.quote = uint8_t(quote);
        input.chars = chars;
        input.chars_bytes = bytes;
        input.cuda_context = cuda_context;
        input.device_ordinal = ordinal;
        input.producer_stream = stream;
        return input;
    }
    cugeo_geometry_cuda_status run(cugeo_geometry_cuda_cuda_csv_structure_desc input, Verdict& out, cugeo_geometry_cuda_stats* stats = nullptr,
                     std::string* message = nullptr) const {
        cugeo_geometry_cuda_cuda_csv_structure_report report = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_csv_structure_report);
        report.first_bad_byte = 777;  // stale values must be cleared
        input.report = &report;
        cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
        cugeo_geometry_cuda_stats local = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        const auto status = cugeo_geometry_cuda_csv_structure_device(context, &input, stats ? stats : &local, &d);
        if (message) *message = d.message;
        out.status = report.status;
        out.records = report.records;
        out.fields = report.fields;
        out.bad_records = report.bad_records;
        out.first_bad_record = report.first_bad_record;
        out.first_bad_fields = report.first_bad_fields;
        out.first_bad_byte = report.first_bad_byte;
        return status;
    }
    Verdict scan(const std::string& text, char delimiter = ',', char quote = '"', cugeo_geometry_cuda_stats* stats = nullptr) const {
        uint8_t* chars = nullptr;
        // Exactly sized, so a read past the end is a memcheck error. Uploaded
        // on the producer stream: a pageable cudaMemcpy may return before its
        // DMA lands, and the legacy stream does not order a non-blocking one.
        if (!text.empty()) {
            cuda(cudaMalloc(&chars, text.size()));
            cuda(cudaMemcpyAsync(chars, text.data(), text.size(), cudaMemcpyHostToDevice, stream));
        }
        Verdict v;
        std::string message;
        const auto status = run(describe(chars, text.size(), delimiter, quote), v, stats, &message);
        if (chars) cudaFree(chars);
        expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS, "CSV structure call failed: " + message);
        return v;
    }
};

void check(const Harness& h, const std::string& text, const Verdict& expected, char delimiter = ',',
           char quote = '"') {
    const Verdict observed = h.scan(text, delimiter, quote);
    const Verdict model = reference(text, delimiter, quote);
    expect(model == expected, "reference disagrees with the stated case for [" + text + "]: " + show(model));
    expect(observed == expected, "device disagrees for [" + text + "]: " + show(observed) + " expected " +
                                     show(expected));
}
Verdict ok(uint64_t records, uint64_t fields) {
    Verdict v;
    v.records = records;
    v.fields = fields;
    return v;
}
Verdict bad(uint32_t status, uint64_t records, uint64_t fields, uint64_t bad_records, uint64_t record,
            uint64_t record_fields, uint64_t byte) {
    Verdict v{status, records, fields, bad_records, record, record_fields, byte};
    return v;
}

void fixed_cases(const Harness& h) {
    check(h, "", ok(0, 0));
    check(h, "a,b\n1,2\n", ok(2, 2));
    check(h, "a,b\n1,2", ok(2, 2));                                // no final line feed
    check(h, "a,b\r\n1,2\r\n3,4", ok(3, 2));                        // CRLF
    check(h, "a,b\n\"x,y\",\"line\nfeed\"\n", ok(2, 2));           // quoted delimiter and line feed
    check(h, "a,b\n\"say \"\"hi\"\"\",2\n", ok(2, 2));             // doubled quotes
    check(h, "a,b\nab\"c,d\"e\n", ok(2, 2));                        // literal mid-field quotes
    check(h, "a,b\n\"x\"\r\n1,2\r\n", bad(CUGEO_GEOMETRY_CUDA_CSV_STRUCTURE_FIELD_COUNT, 3, 2, 1, 1, 1, 4));
    check(h, "\n\r\na,b\n\n1,2\r\n\r\n3,4\n", ok(3, 2));            // blank records
    check(h, "only\nx\n\"y\"\n", ok(3, 1));                         // one column
    check(h, "a,b,c\n1,2\n3,4,5\n", bad(CUGEO_GEOMETRY_CUDA_CSV_STRUCTURE_FIELD_COUNT, 3, 3, 1, 1, 2, 6));   // short
    check(h, "a,b\n1,2\n3,4,5\n6,7,8,9\n", bad(CUGEO_GEOMETRY_CUDA_CSV_STRUCTURE_FIELD_COUNT, 4, 2, 2, 2, 3, 8));  // long
    check(h, "a,b\n1,2\n\"open,3\n4,5\n", bad(CUGEO_GEOMETRY_CUDA_CSV_STRUCTURE_UNTERMINATED_QUOTE, 2, 2, 0, 2, 0, 8));
    check(h, "a,b\n\"ab\"x,2\n", bad(CUGEO_GEOMETRY_CUDA_CSV_STRUCTURE_MALFORMED_QUOTE, 2, 2, 0, 1, 0, 8));
    check(h, "a,b\n\"x\n\"\"y\",2\n", bad(CUGEO_GEOMETRY_CUDA_CSV_STRUCTURE_MALFORMED_QUOTE, 2, 2, 0, 1, 0, 7));
    check(h, "a,b\n\rq,2\n1,2\n", bad(CUGEO_GEOMETRY_CUDA_CSV_STRUCTURE_CARRIAGE_RETURN, 2, 2, 0, 1, 0, 4));
    check(h, "a;b\n'x;y';'it''s'\n", ok(2, 2), ';', '\'');
    check(h, "a\tb\n1\t2\t3\n", bad(CUGEO_GEOMETRY_CUDA_CSV_STRUCTURE_FIELD_COUNT, 2, 2, 1, 1, 3, 4), '\t');

    // Descriptor refusals: no report, equal or line-end delimiter/quote,
    // flags, wrong context ordinal.
    uint8_t* chars = nullptr;
    cuda(cudaMalloc(&chars, 4));
    cuda(cudaMemcpyAsync(chars, "a,b\n", 4, cudaMemcpyHostToDevice, h.stream));
    Verdict ignored;
    {
        auto input = h.describe(chars, 4, ',', '"');
        cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
        expect(cugeo_geometry_cuda_csv_structure_device(h.context, &input, nullptr, &d) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "missing report");
    }
    expect(h.run(h.describe(chars, 4, ',', ','), ignored) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "equal delimiter and quote");
    expect(h.run(h.describe(chars, 4, '\n', '"'), ignored) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "line-feed delimiter");
    expect(h.run(h.describe(chars, 4, ',', '\r'), ignored) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "carriage-return quote");
    {
        auto input = h.describe(chars, 4, ',', '"');
        input.flags = 1;
        expect(h.run(input, ignored) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "unknown flags");
        input = h.describe(chars, 4, ',', '"');
        input.device_ordinal += 1;
        expect(h.run(input, ignored) == CUGEO_GEOMETRY_CUDA_WRONG_OWNER, "wrong device ordinal");
        input = h.describe(nullptr, 4, ',', '"');
        expect(h.run(input, ignored) != CUGEO_GEOMETRY_CUDA_SUCCESS, "missing bytes");
    }
    cudaFree(chars);
}

// Every case is generated; share `share` of `shares` scans the cases i with
// i % shares == share.
// Returns the number of cases scanned.
uint64_t random_cases(const Harness& h, uint64_t count, uint64_t share = 0, uint64_t shares = 1) {
    std::mt19937_64 random(0xc5f5eed);
    uint64_t scanned = 0;
    const char alphabet[] = {'a', 'b', ',', ',', '"', '"', '\n', '\n', '\r', ' '};
    for (uint64_t i = 0; i < count; ++i) {
        std::string text;
        const uint64_t length = random() % 48;
        for (uint64_t j = 0; j < length; ++j) text += alphabet[random() % sizeof(alphabet)];
        if (i % shares != share) continue;
        ++scanned;
        const Verdict expected = reference(text), observed = h.scan(text);
        expect(observed == expected, "random case " + std::to_string(i) + " [" + text + "]: " + show(observed) +
                                         " expected " + show(expected));
    }
    // Structured random tables: mostly well-formed, some with one damaged record.
    for (uint64_t i = 0; i < count / 4 + 1; ++i) {
        const uint64_t columns = 1 + random() % 5, rows = random() % 40;
        std::string text;
        for (uint64_t r = 0; r <= rows; ++r) {
            const uint64_t fields = (random() % 16 == 0) ? 1 + random() % 6 : columns;
            for (uint64_t f = 0; f < fields; ++f) {
                if (f) text += ',';
                switch (random() % 4) {
                case 0: text += "v" + std::to_string(r); break;
                case 1: text += "\"q,\"\"" + std::to_string(f) + "\n\""; break;
                case 2: text += "x\"y"; break;
                default: break;
                }
            }
            text += random() % 3 ? "\n" : "\r\n";
            if (random() % 10 == 0) text += "\n";
        }
        if (i % shares != share) continue;
        ++scanned;
        const Verdict expected = reference(text), observed = h.scan(text);
        expect(observed == expected, "table case " + std::to_string(i) + ": " + show(observed) + " expected " +
                                         show(expected));
    }
    return scanned;
}

// The whole of `text` as a decimal integer, else nullopt.
std::optional<uint64_t> whole_number(std::string_view text) {
    uint64_t value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size()) return std::nullopt;
    return value;
}

void large_case(const Harness& h, uint64_t rows) {
    std::string text = "id,name,wkt\n";
    for (uint64_t r = 0; r < rows; ++r)
        text += std::to_string(r) + ",\"n, " + std::to_string(r) + "\",\"POINT (" + std::to_string(r) + " 1)\"\n";
    cugeo_geometry_cuda_stats stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
    const Verdict observed = h.scan(text, ',', '"', &stats);
    expect(observed == ok(rows + 1, 3), "large input: " + show(observed));
    text[text.size() / 2] = ',';  // one record gains or keeps a field; the reference decides
    const Verdict damaged = h.scan(text), expected = reference(text);
    expect(damaged == expected, "large damaged input: " + show(damaged) + " expected " + show(expected));
    std::cout << "csv structure: " << text.size() << " bytes, " << stats.kernel_launches << " launches, "
              << stats.scratch_bytes << " scratch bytes\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        // [count [share/shares]]: with a share, the fixed and large cases run
        // in share 0 only.
        const char* const usage = "usage: csv_structure [count [share/shares]]";
        expect(argc <= 3, usage);
        const auto count = argc > 1 ? whole_number(argv[1]) : std::optional<uint64_t>(3000);
        expect(count && *count > 0, usage);
        uint64_t share = 0, shares = 1;
        if (argc > 2) {
            const std::string_view selector = argv[2];
            const auto slash = selector.find('/');
            const auto first = whole_number(selector.substr(0, slash));
            const auto second = slash == std::string_view::npos ? std::nullopt
                                                                : whole_number(selector.substr(slash + 1));
            expect(first && second && *first < *second, usage);
            share = *first;
            shares = *second;
        }
        Harness harness;
        if (share == 0) fixed_cases(harness);
        expect(random_cases(harness, *count, share, shares) > 0,
               "share " + std::to_string(share) + "/" + std::to_string(shares) + " selects no case");
        if (share == 0) large_case(harness, *count * 200);
        std::cout << "csv structure: fixed, " << *count << " random and large cases match the reference\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "csv structure test failed: " << error.what() << '\n';
        return 1;
    }
}

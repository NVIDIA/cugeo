// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "csv_structure.h"
#include "text/scan_primitives.cuh"
#include <cub/block/block_reduce.cuh>
#include <cub/device/device_segmented_reduce.cuh>
#include <cub/device/device_select.cuh>
#include <cuda/functional>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <cuda_runtime.h>
#include <atomic>

namespace {
using namespace cugeo_geometry_cuda::text;

constexpr unsigned block = 256;
inline unsigned blocks(uint64_t items, uint64_t cap = 65535) {
    const uint64_t b = (items + block - 1) / block;
    return static_cast<unsigned>(b > cap ? cap : b ? b : 1);
}
constexpr uint64_t align256(uint64_t n) { return (n + 255) & ~uint64_t(255); }
// Scan scratch is sized for one chunk; larger inputs chain chunks by carry.
inline uint64_t scan_chunk(uint64_t bytes) { return bytes < scan_chunk_limit ? bytes : scan_chunk_limit; }

__host__ __device__ __forceinline__ uint8_t before(const uint8_t* state, uint64_t i) {
    return i ? state[i - 1] : uint8_t(CSV_FIELD_START);
}
// A line feed outside a quoted field ends a record.
struct RecordEnd {
    const uint8_t* chars;
    const uint8_t* state;
    __host__ __device__ bool operator()(uint64_t i) const {
        return chars[i] == '\n' && before(state, i) != CSV_QUOTED;
    }
};
// A delimiter outside a quoted field separates two fields.
struct Separator {
    const uint8_t* chars;
    const uint8_t* state;
    uint8_t delimiter;
    __host__ __device__ uint64_t operator()(uint64_t i) const {
        return chars[i] == delimiter && before(state, i) != CSV_QUOTED;
    }
};
struct RecordBegin {
    const uint64_t* ends;
    __host__ __device__ uint64_t operator()(uint64_t k) const { return k ? ends[k - 1] + 1 : 0; }
};

// Per byte: record ends are counted, malformed quoting and the last opening
// quote are recorded. Bytes after a closing quote other than the delimiter,
// a line feed, a quote or a CRLF are malformed; so is a doubled quote whose
// first quote follows a line feed inside a quoted field (libcudf's row
// splitter closes the field there while its field splitter does not).
__global__ void __launch_bounds__(block) classify_bytes(const uint8_t* chars, uint64_t bytes, const uint8_t* state,
                                                        uint8_t delimiter, uint8_t quote,
                                                        cugeo_geometry_cuda_cpp_csv_structure_status* status) {
    using Reduce = cub::BlockReduce<unsigned long long, block>;
    __shared__ typename Reduce::TempStorage storage;
    unsigned long long ends = 0, opening = 0;
    for (uint64_t i = uint64_t(blockIdx.x) * block + threadIdx.x; i < bytes; i += uint64_t(gridDim.x) * block) {
        const uint8_t c = chars[i], pre = before(state, i);
        const bool end = c == '\n' && pre != CSV_QUOTED;
        ends += end;
        if (i + 1 == bytes && !end) ++ends;  // the last record has no line feed
        const bool next_is = i + 1 < bytes;
        bool malformed = false;
        if (pre == CSV_QUOTE_PENDING)
            malformed = !(c == quote || c == delimiter || c == '\n' ||
                          (c == '\r' && next_is && chars[i + 1] == '\n'));
        else if (pre == CSV_QUOTED && c == quote && i && chars[i - 1] == '\n' && next_is && chars[i + 1] == quote)
            malformed = true;
        if (malformed)
            atomicMax(reinterpret_cast<unsigned long long*>(&status->malformed_quote), ~(unsigned long long)i);
        if (pre == CSV_FIELD_START && c == quote && i + 1 > opening) opening = i + 1;
    }
    const unsigned long long total = Reduce(storage).Sum(ends);
    __syncthreads();
    const unsigned long long last = Reduce(storage).Reduce(opening, cuda::maximum<>{});
    if (threadIdx.x == 0) {
        if (total) atomicAdd(reinterpret_cast<unsigned long long*>(&status->record_count), total);
        if (last) atomicMax(reinterpret_cast<unsigned long long*>(&status->opening_quote), last);
    }
}

__global__ void final_state(const uint8_t* carry, cugeo_geometry_cuda_cpp_csv_structure_status* status) {
    status->final_state = *carry;
}

// The record open at the end of the input (no final line feed) ends there.
__global__ void close_last(uint64_t bytes, uint64_t records, const uint64_t* selected, uint64_t* ends) {
    if (*selected + 1 == records) ends[records - 1] = bytes;
}

struct Record {
    uint64_t begin, end;
    bool blank, carriage, skipped;
};
__device__ __forceinline__ Record record(const uint8_t* chars, const uint64_t* ends, uint64_t records, uint64_t k,
                                         const cugeo_geometry_cuda_cpp_csv_structure_status* status) {
    Record r;
    r.begin = k ? ends[k - 1] + 1 : 0;
    r.end = ends[k];
    // libcudf's skip_blank_lines drops a record whose first byte is a line
    // feed or a carriage return; only "\r" alone is really blank.
    const bool cr = r.end > r.begin && chars[r.begin] == '\r';
    r.blank = r.end == r.begin || (cr && r.end - r.begin == 1);
    r.carriage = cr && r.end - r.begin > 1;
    // The record still open in a quoted field at the end is reported as
    // UNTERMINATED_QUOTE, not compared.
    r.skipped = status->final_state == CSV_QUOTED && k + 1 == records;
    return r;
}

// The first non-blank record (stored complemented, so atomicMax keeps the
// lowest index) is the header every other record is compared with.
__global__ void __launch_bounds__(block) find_header(const uint8_t* chars, const uint64_t* ends, uint64_t records,
                                                     cugeo_geometry_cuda_cpp_csv_structure_status* status) {
    for (uint64_t k = uint64_t(blockIdx.x) * block + threadIdx.x; k < records; k += uint64_t(gridDim.x) * block) {
        const Record r = record(chars, ends, records, k, status);
        if (!r.blank && !r.carriage && !r.skipped)
            atomicMax(reinterpret_cast<unsigned long long*>(&status->header_record), ~(unsigned long long)k);
    }
}

__global__ void __launch_bounds__(block) compare_records(const uint8_t* chars, const uint64_t* ends,
                                                         const uint64_t* separators, uint64_t records,
                                                         cugeo_geometry_cuda_cpp_csv_structure_status* status) {
    using Reduce = cub::BlockReduce<unsigned long long, block>;
    __shared__ typename Reduce::TempStorage storage;
    const uint64_t header_complement = status->header_record;
    const uint64_t header = ~header_complement;
    unsigned long long present = 0, bad = 0;
    for (uint64_t k = uint64_t(blockIdx.x) * block + threadIdx.x; k < records; k += uint64_t(gridDim.x) * block) {
        const Record r = record(chars, ends, records, k, status);
        if (r.skipped) continue;
        if (r.carriage)
            atomicMax(reinterpret_cast<unsigned long long*>(&status->carriage_record), ~(unsigned long long)r.begin);
        if (r.blank || r.carriage || !header_complement) continue;
        ++present;
        const uint64_t fields = separators[k] + 1;
        if (k == header) status->header_fields = fields;
        if (fields != separators[header] + 1) {
            ++bad;
            atomicMax(reinterpret_cast<unsigned long long*>(&status->field_count), ~(unsigned long long)r.begin);
        }
    }
    const unsigned long long p = Reduce(storage).Sum(present);
    __syncthreads();
    const unsigned long long b = Reduce(storage).Sum(bad);
    if (threadIdx.x == 0) {
        if (p) atomicAdd(reinterpret_cast<unsigned long long*>(&status->records), p);
        if (b) atomicAdd(reinterpret_cast<unsigned long long*>(&status->bad_records), b);
    }
}

// The record holding byte: the first record whose end is at or after it.
__global__ void locate_record(const uint64_t* ends, const uint64_t* separators, uint64_t records, uint64_t byte,
                              cugeo_geometry_cuda_cpp_csv_location* location) {
    uint64_t low = 0, high = records;
    while (low < high) {
        const uint64_t mid = low + (high - low) / 2;
        if (ends[mid] < byte) low = mid + 1;
        else high = mid;
    }
    if (low >= records) low = records - 1;
    location->record = low;
    location->record_start = low ? ends[low - 1] + 1 : 0;
    location->nonblank_before = 0;
    location->fields = separators[low] + 1;
}
__global__ void __launch_bounds__(block) count_before(const uint8_t* chars, const uint64_t* ends, uint64_t records,
                                                      const cugeo_geometry_cuda_cpp_csv_structure_status* status,
                                                      cugeo_geometry_cuda_cpp_csv_location* location) {
    using Reduce = cub::BlockReduce<unsigned long long, block>;
    __shared__ typename Reduce::TempStorage storage;
    const uint64_t target = location->record;
    unsigned long long count = 0;
    for (uint64_t k = uint64_t(blockIdx.x) * block + threadIdx.x; k < target; k += uint64_t(gridDim.x) * block) {
        const Record r = record(chars, ends, records, k, status);
        count += !r.blank && !r.carriage;
    }
    const unsigned long long total = Reduce(storage).Sum(count);
    if (threadIdx.x == 0 && total)
        atomicAdd(reinterpret_cast<unsigned long long*>(&location->nonblank_before), total);
}

// Scan scratch: [carry | state bytes | scan temp]. Record scratch, sized
// once the record count is known: [ends | separators | selected | select
// temp | segmented-sum temp]. Everything is 256-byte aligned.
struct ScanScratch {
    uint64_t carry, state, scan, scan_bytes, bytes;
};
struct RecordScratch {
    uint64_t ends, separators, selected, select, select_bytes, sum, sum_bytes, bytes;
};
cudaError_t scan_layout(uint64_t bytes, ScanScratch& out, cudaStream_t s) {
    size_t scan = 0;
    const uint64_t chunk = scan_chunk(bytes);
    if (const auto e = quote_state<CsvFields>(nullptr, scan, nullptr, chunk ? chunk : 1, nullptr, nullptr, s))
        return e;
    out.carry = 0;
    out.state = 256;
    out.scan = out.state + align256(bytes);
    out.scan_bytes = scan;
    out.bytes = out.scan + align256(scan);
    return cudaSuccess;
}
cudaError_t record_layout(uint64_t bytes, uint64_t records, RecordScratch& out, cudaStream_t s) {
    size_t select = 0, sum = 0;
    const auto flags = thrust::make_transform_iterator(thrust::counting_iterator<uint64_t>(0), RecordEnd{});
    if (const auto e = cub::DeviceSelect::Flagged(nullptr, select, thrust::counting_iterator<uint64_t>(0), flags,
                                                  static_cast<uint64_t*>(nullptr), static_cast<uint64_t*>(nullptr),
                                                  int64_t(bytes ? bytes : 1), s))
        return e;
    const auto values = thrust::make_transform_iterator(thrust::counting_iterator<uint64_t>(0), Separator{});
    const auto begins = thrust::make_transform_iterator(thrust::counting_iterator<uint64_t>(0), RecordBegin{});
    if (const auto e = cub::DeviceSegmentedReduce::Sum(nullptr, sum, values, static_cast<uint64_t*>(nullptr),
                                                       int64_t(records ? records : 1), begins,
                                                       static_cast<const uint64_t*>(nullptr), s))
        return e;
    out.ends = 0;
    out.separators = align256(records * 8);
    out.selected = out.separators + align256(records * 8);
    out.select = out.selected + 256;
    out.select_bytes = select;
    out.sum = out.select + align256(select);
    out.sum_bytes = sum;
    out.bytes = out.sum + align256(sum);
    return cudaSuccess;
}

}  // namespace

extern "C" int cugeo_geometry_cuda_cpp_csv_structure_ready() {
    static std::atomic<int> ready[128];
    int device = 0;
    if (const auto e = cudaGetDevice(&device)) return e;
    const bool cacheable = device >= 0 && device < 128;
    if (cacheable && ready[device].load(std::memory_order_acquire)) return 0;
    const void* kernels[] = {reinterpret_cast<const void*>(classify_bytes), reinterpret_cast<const void*>(find_header),
                             reinterpret_cast<const void*>(compare_records),
                             reinterpret_cast<const void*>(locate_record),
                             reinterpret_cast<const void*>(count_before)};
    for (const void* kernel : kernels) {
        cudaFuncAttributes attributes{};
        if (const auto e = cudaFuncGetAttributes(&attributes, kernel)) return e;
        if (attributes.localSizeBytes) return cudaErrorInvalidConfiguration;
    }
    if (cacheable) ready[device].store(1, std::memory_order_release);
    return 0;
}

extern "C" int cugeo_geometry_cuda_cpp_csv_scan_scratch(uint64_t bytes, uint64_t* scratch_bytes, void* stream) {
    if (!scratch_bytes || bytes > (UINT64_MAX >> 4)) return cudaErrorInvalidValue;
    ScanScratch layout;
    if (const auto e = scan_layout(bytes, layout, static_cast<cudaStream_t>(stream))) return e;
    *scratch_bytes = layout.bytes;
    return 0;
}

extern "C" int cugeo_geometry_cuda_cpp_csv_scan(const uint8_t* chars, uint64_t bytes, uint8_t delimiter, uint8_t quote,
                                  cugeo_geometry_cuda_cpp_csv_structure_status* status, void* scratch, uint64_t scratch_bytes,
                                  void* stream, uint64_t* launches, uint64_t* primitive_calls) {
    const auto s = static_cast<cudaStream_t>(stream);
    if (!status || !bytes || !chars) return cudaErrorInvalidValue;
    ScanScratch layout;
    if (const auto e = scan_layout(bytes, layout, s)) return e;
    if (!scratch || scratch_bytes < layout.bytes) return cudaErrorInvalidValue;
    auto* base = static_cast<uint8_t*>(scratch);
    auto* carry = base + layout.carry;
    auto* state = base + layout.state;
    const CsvFields machine{delimiter, quote};
    if (const auto e = cudaMemsetAsync(carry, CSV_FIELD_START, 1, s)) return e;
    for (uint64_t begin = 0; begin < bytes; begin += scan_chunk_limit) {
        const uint64_t count = bytes - begin < scan_chunk_limit ? bytes - begin : scan_chunk_limit;
        size_t temp = layout.scan_bytes;
        if (const auto e = quote_state<CsvFields>(base + layout.scan, temp, chars + begin, count, carry,
                                                  state + begin, s, machine))
            return e;
        if (primitive_calls) ++*primitive_calls;
    }
    classify_bytes<<<blocks(bytes), block, 0, s>>>(chars, bytes, state, delimiter, quote, status);
    final_state<<<1, 1, 0, s>>>(carry, status);
    if (launches) *launches += 2;
    return cudaGetLastError();
}

extern "C" int cugeo_geometry_cuda_cpp_csv_records_scratch(uint64_t bytes, uint64_t records, uint64_t* scratch_bytes,
                                             void* stream) {
    if (!scratch_bytes || bytes > (UINT64_MAX >> 4) || records > bytes + 1) return cudaErrorInvalidValue;
    RecordScratch layout;
    if (const auto e = record_layout(bytes, records, layout, static_cast<cudaStream_t>(stream))) return e;
    *scratch_bytes = layout.bytes;
    return 0;
}

extern "C" int cugeo_geometry_cuda_cpp_csv_records(const uint8_t* chars, uint64_t bytes, uint8_t delimiter, const void* scan_scratch,
                                     uint64_t records, cugeo_geometry_cuda_cpp_csv_structure_status* status, void* scratch,
                                     uint64_t scratch_bytes, void* stream, uint64_t* launches,
                                     uint64_t* primitive_calls) {
    const auto s = static_cast<cudaStream_t>(stream);
    if (!status || !chars || !scan_scratch || !bytes || !records || records > bytes + 1) return cudaErrorInvalidValue;
    RecordScratch layout;
    if (const auto e = record_layout(bytes, records, layout, s)) return e;
    if (!scratch || scratch_bytes < layout.bytes) return cudaErrorInvalidValue;
    ScanScratch scan;
    if (const auto e = scan_layout(bytes, scan, s)) return e;
    const auto* state = static_cast<const uint8_t*>(scan_scratch) + scan.state;
    auto* base = static_cast<uint8_t*>(scratch);
    auto* ends = reinterpret_cast<uint64_t*>(base + layout.ends);
    auto* separators = reinterpret_cast<uint64_t*>(base + layout.separators);
    auto* selected = reinterpret_cast<uint64_t*>(base + layout.selected);
    // The line-fed record ends, then the record open at the end of the input.
    const auto flags = thrust::make_transform_iterator(thrust::counting_iterator<uint64_t>(0), RecordEnd{chars, state});
    size_t select = layout.select_bytes;
    if (const auto e = cub::DeviceSelect::Flagged(base + layout.select, select, thrust::counting_iterator<uint64_t>(0),
                                                  flags, ends, selected, int64_t(bytes), s))
        return e;
    if (primitive_calls) ++*primitive_calls;
    close_last<<<1, 1, 0, s>>>(bytes, records, selected, ends);
    if (launches) ++*launches;
    if (const auto e = cudaGetLastError()) return e;
    const auto values =
        thrust::make_transform_iterator(thrust::counting_iterator<uint64_t>(0), Separator{chars, state, delimiter});
    const auto begins = thrust::make_transform_iterator(thrust::counting_iterator<uint64_t>(0), RecordBegin{ends});
    size_t sum = layout.sum_bytes;
    if (const auto e = cub::DeviceSegmentedReduce::Sum(base + layout.sum, sum, values, separators, int64_t(records),
                                                       begins, static_cast<const uint64_t*>(ends), s))
        return e;
    if (primitive_calls) ++*primitive_calls;
    find_header<<<blocks(records), block, 0, s>>>(chars, ends, records, status);
    compare_records<<<blocks(records), block, 0, s>>>(chars, ends, separators, records, status);
    if (launches) *launches += 2;
    return cudaGetLastError();
}

extern "C" int cugeo_geometry_cuda_cpp_csv_locate(const uint8_t* chars, uint64_t bytes, uint64_t records, uint64_t byte,
                                    const cugeo_geometry_cuda_cpp_csv_structure_status* status, cugeo_geometry_cuda_cpp_csv_location* location,
                                    const void* scratch, uint64_t scratch_bytes, void* stream, uint64_t* launches) {
    const auto s = static_cast<cudaStream_t>(stream);
    if (!status || !location || !records || byte >= bytes || records > bytes + 1) return cudaErrorInvalidValue;
    RecordScratch layout;
    if (const auto e = record_layout(bytes, records, layout, s)) return e;
    if (!scratch || scratch_bytes < layout.bytes) return cudaErrorInvalidValue;
    const auto* base = static_cast<const uint8_t*>(scratch);
    const auto* ends = reinterpret_cast<const uint64_t*>(base + layout.ends);
    const auto* separators = reinterpret_cast<const uint64_t*>(base + layout.separators);
    locate_record<<<1, 1, 0, s>>>(ends, separators, records, byte, location);
    count_before<<<blocks(records), block, 0, s>>>(chars, ends, records, status, location);
    if (launches) *launches += 2;
    return cudaGetLastError();
}

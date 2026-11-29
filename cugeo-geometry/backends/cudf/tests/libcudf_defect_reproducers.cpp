// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// libcudf-only reproducers for the libcudf defects the cugeo-geometry-velox cuDF patch
// series (backends/velox/patches/manifest.json) and cugeo-geometry-cudf's
// patches/ and initcheck ctests work around. Driven by
// tests/libcudf_defect_check.py, which decides whether each defect is present.
#include "cudf_compat.hpp"
#include "cugeo/geometry/cudf/arrow_c_abi.h"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/contiguous_split.hpp>
#include <cudf/copying.hpp>
#include <cudf/interop.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reduction.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/transform.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/span.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/mr/callback_memory_resource.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cuda_runtime_api.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
constexpr unsigned char kGuardByte = 0xA5;
constexpr size_t kGuard = 256;
std::atomic<size_t> guardViolations{0};

void check(bool value, const std::string& message) {
  if (!value) throw std::runtime_error(message);
}
void runtime(cudaError_t status) { check(status == cudaSuccess, cudaGetErrorString(status)); }

void* guardedAllocate(size_t bytes, ::cuda::stream_ref stream, void*) {
  void* pointer = nullptr;
  runtime(cudaMalloc(&pointer, bytes + kGuard));
  runtime(cudaMemsetAsync(static_cast<unsigned char*>(pointer) + bytes, kGuardByte, kGuard, stream.get()));
  return pointer;
}
void guardedDeallocate(void* pointer, size_t bytes, ::cuda::stream_ref stream, void*) {
  unsigned char guard[kGuard];
  if (cudaStreamSynchronize(stream.get()) != cudaSuccess ||
      cudaMemcpy(guard, static_cast<unsigned char*>(pointer) + bytes, kGuard, cudaMemcpyDeviceToHost) !=
        cudaSuccess) {
    ++guardViolations;
  } else {
    for (auto byte : guard)
      if (byte != kGuardByte) {
        ++guardViolations;
        break;
      }
  }
  cudaFree(pointer);
}

// Installs a resource as the current device resource for its lifetime, so a
// throwing case never leaves a destroyed resource installed.
class CurrentResource {
 public:
  explicit CurrentResource(::cuda::mr::any_resource<::cuda::mr::device_accessible> resource)
    : previous_(rmm::mr::set_current_device_resource(std::move(resource))) {}
  ~CurrentResource() { rmm::mr::set_current_device_resource(std::move(previous_)); }
  CurrentResource(const CurrentResource&) = delete;
  CurrentResource& operator=(const CurrentResource&) = delete;

 private:
  ::cuda::mr::any_resource<::cuda::mr::device_accessible> previous_;
};

struct ArrowFixture {
  ArrowSchema schema{};
  ArrowArray array{};
  std::vector<const void*> buffers;
  ArrowFixture(const char* format, int64_t length, int64_t offset, int64_t nulls, std::vector<const void*> owned)
    : buffers(std::move(owned)) {
    schema.format = format;
    schema.flags = ARROW_FLAG_NULLABLE;
    schema.release = [](ArrowSchema* value) { value->release = nullptr; };
    array.length = length;
    array.offset = offset;
    array.null_count = nulls;
    array.n_buffers = static_cast<int64_t>(buffers.size());
    array.buffers = buffers.data();
    array.release = [](ArrowArray* value) { value->release = nullptr; };
  }
};

bool bit(const void* bytes, int64_t index) { return (static_cast<const uint8_t*>(bytes)[index / 8] >> (index % 8)) & 1; }
std::vector<uint8_t> packed(int64_t bits, const std::function<bool(int64_t)>& set) {
  std::vector<uint8_t> out((bits + 7) / 8, 0);
  for (int64_t i = 0; i < bits; ++i)
    if (set(i)) out[i / 8] |= uint8_t(1u << (i % 8));
  return out;
}
// The mask words that hold the column's rows; padding past them is unspecified.
std::vector<uint8_t> logicalMask(const ::cudf::column_view& view, ::cuda::stream_ref stream) {
  std::vector<uint8_t> out(size_t(::cudf::num_bitmask_words(view.offset() + view.size())) * sizeof(::cudf::bitmask_type));
  if (view.nullable())
    runtime(cudaMemcpyAsync(out.data(), view.null_mask(), out.size(), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  return out;
}

// cudf-26.12-arrow-mask-initialization. A slice spans
// ceil((offset % 8 + length) / 8) packed bytes. from_arrow_host copies them
// into num_bitmask_words(length) words for BOOL8 data and into
// bitmask_allocation_size_bytes(length) bytes for validity, so the copy
// overruns whenever the first exceeds the second: BOOL8 at length 32, offset
// 1; validity at length 512, offset 1, or length 510, offset 3.
bool arrowSliceBounds(::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  bool failed = false;
  for (int64_t rows : {1, 31, 32, 33, 510, 511, 512, 513})
    for (int64_t offset : {0, 1, 3, 7, 9}) {
      const auto bits = rows + offset;
      auto values = packed(bits, [](int64_t i) { return i % 3 == 1; });
      auto valid = packed(bits, [](int64_t i) { return i % 5 != 2; });
      int64_t nulls = 0;
      for (int64_t i = offset; i < bits; ++i) nulls += !bit(valid.data(), i);
      std::vector<int32_t> ints(bits);
      for (int64_t i = 0; i < bits; ++i) ints[i] = int32_t(i * 7);
      ArrowFixture booleans("b", rows, offset, nulls, {valid.data(), values.data()});
      ArrowFixture fixed("i", rows, offset, nulls, {valid.data(), ints.data()});
      try {
        auto column = ::cudf::from_arrow_column(&booleans.schema, &booleans.array, stream, mr);
        auto integers = ::cudf::from_arrow_column(&fixed.schema, &fixed.array, stream, mr);
        std::vector<uint8_t> data(rows);
        runtime(cudaMemcpyAsync(data.data(), column->view().data<bool>(), rows, cudaMemcpyDeviceToHost, stream.get()));
        auto mask = logicalMask(column->view(), stream);
        auto intMask = logicalMask(integers->view(), stream);
        check(column->size() == rows && column->null_count() == nulls, "Arrow slice row and null counts");
        check(integers->null_count() == nulls, "Arrow fixed-width slice null count");
        for (int64_t i = 0; i < rows; ++i) {
          const bool isValid = bit(valid.data(), i + offset);
          check(bit(mask.data(), i) == isValid && bit(intMask.data(), i) == isValid, "Arrow slice validity");
          if (isValid) check(data[i] == bit(values.data(), i + offset), "Arrow boolean slice value");
        }
      } catch (const ::cudf::cuda_error& error) {
        std::cout << "rows " << rows << " offset " << offset << ": " << error.what() << '\n';
        failed = true;
      }
    }
  return failed;
}

// libcudf before 26.10.00 constructs the minimum and maximum scalars as raw
// pointers, so a refused allocation for the second leaks the first. Budgets in
// steps of the 256-byte allocation alignment refuse each allocation in turn; a
// run that succeeds must return 1 and 3.
bool minmaxAllocationFailure(::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  auto input = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::INT64}, 3, ::cudf::mask_state::UNALLOCATED,
                                         stream, mr);
  const int64_t values[]{1, 2, 3};
  runtime(cudaMemcpyAsync(input->mutable_view().data<int64_t>(), values, sizeof(values), cudaMemcpyHostToDevice,
                          stream.get()));
  stream.sync();
  using Any = ::cuda::mr::any_resource<::cuda::mr::device_accessible>;
  bool leaked = false;
  for (size_t budget : {0, 256, 512, 768, 1024}) {
    rmm::mr::statistics_resource_adaptor stats{Any{rmm::mr::cuda_memory_resource{}}};
    rmm::mr::limiting_resource_adaptor limiter{Any{stats}, budget, 256};
    try {
      auto result = ::cudf::minmax(input->view(), stream, rmm::device_async_resource_ref{limiter});
      const auto& minimum = dynamic_cast<const ::cudf::numeric_scalar<int64_t>&>(*result.first);
      const auto& maximum = dynamic_cast<const ::cudf::numeric_scalar<int64_t>&>(*result.second);
      check(minimum.value(stream) == 1 && maximum.value(stream) == 3, "minmax values");
    } catch (const std::bad_alloc&) {
      stream.sync();
      if (stats.get_allocations_counter().value != 0) {
        std::cout << "budget " << budget << ": " << stats.get_allocations_counter().value << " allocation(s), "
                  << stats.get_bytes_counter().value << " byte(s) live after the refused minmax\n";
        leaked = true;
      }
    }
  }
  return leaked;
}

// cudf-26.12-mask-copy-padding. copy_bitmask(mask, 0, n) copies
// bitmask_allocation_size_bytes(n) bytes, past the num_bitmask_words(n) words
// bools_to_mask writes, and to_arrow_host exports the padded size of
// bools_to_mask for BOOL8 data.
void copyBitmask(::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  constexpr int32_t rows = 33;
  auto bools = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::BOOL8}, rows, ::cudf::mask_state::UNALLOCATED,
                                         stream, mr);
  std::vector<uint8_t> host(rows);
  for (int32_t i = 0; i < rows; ++i) host[i] = i % 4 != 3;
  runtime(cudaMemcpyAsync(bools->mutable_view().data<bool>(), host.data(), rows, cudaMemcpyHostToDevice, stream.get()));
  auto mask = ::cudf::bools_to_mask(bools->view(), stream, mr);
  auto source = static_cast<const ::cudf::bitmask_type*>(mask.first->data());
  for (int32_t begin : {0, 3}) {
    auto copy = ::cudf::copy_bitmask(source, begin, rows, stream, mr);
    std::vector<uint8_t> bytes(size_t(::cudf::num_bitmask_words(rows - begin)) * sizeof(::cudf::bitmask_type));
    runtime(cudaMemcpyAsync(bytes.data(), copy.data(), bytes.size(), cudaMemcpyDeviceToHost, stream.get()));
    stream.sync();
    for (int32_t i = begin; i < rows; ++i) check(bit(bytes.data(), i - begin) == bool(host[i]), "copied mask bit");
  }
  auto exported = ::cudf::to_arrow_host(bools->view(), stream, mr);
  for (int32_t i = 0; i < rows; ++i)
    check(bit(exported->array.buffers[1], i) == bool(host[i]), "exported BOOL8 value");
}

// cudf-26.12-arrow-null-payload-export. to_arrow_host copies the payload
// under NULL rows, which no producer wrote, to the host.
void toArrowHostNullPayload(::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  for (int32_t rows : {1, 33})
    for (int32_t offset : {0, 5}) {
      const auto total = rows + offset;
      auto column = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::FLOAT64}, total,
                                              ::cudf::mask_state::UNINITIALIZED, stream, mr);
      std::vector<::cudf::bitmask_type> mask(::cudf::num_bitmask_words(total), 0);
      std::vector<double> values(total);
      int32_t nulls = 0;
      for (int32_t i = 0; i < total; ++i) {
        values[i] = 1.25 + i;
        if (i % 3 != 1) {
          mask[i / 32] |= ::cudf::bitmask_type{1} << (i % 32);
          runtime(cudaMemcpyAsync(column->mutable_view().data<double>() + i, &values[i], sizeof(double),
                                  cudaMemcpyHostToDevice, stream.get()));
        } else if (i >= offset) {
          ++nulls;
        }
      }
      runtime(cudaMemcpyAsync(column->mutable_view().null_mask(), mask.data(), mask.size() * sizeof(::cudf::bitmask_type),
                              cudaMemcpyHostToDevice, stream.get()));
      stream.sync();
      ::cudf::column_view slice(column->type(), rows, column->view().data<double>(), column->view().null_mask(), nulls,
                              offset);
      auto exported = ::cudf::to_arrow_host(slice, stream, mr);
      const auto& array = exported->array;
      check(array.length == rows && array.null_count == nulls, "exported row and null counts");
      const auto* data = static_cast<const double*>(array.buffers[1]);
      for (int32_t i = 0; i < rows; ++i) {
        const bool valid = (i + offset) % 3 != 1;
        check((array.buffers[0] == nullptr || bit(array.buffers[0], i)) == valid, "exported validity");
        if (valid) check(data[i] == values[i + offset], "exported valid value");
      }
    }
}

// A nullable INT32 column of `rows` rows whose valid rows hold `base + row`
// and whose NULL rows (row % 3 == 1) hold zero when `zeroNullPayload` and no
// initialized payload otherwise.
std::unique_ptr<::cudf::column> nullablePayload(int32_t rows, int32_t base, bool zeroNullPayload,
                                              ::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  auto column = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::INT32}, rows,
                                          ::cudf::mask_state::UNINITIALIZED, stream, mr);
  if (zeroNullPayload)
    runtime(cudaMemsetAsync(column->mutable_view().data<int32_t>(), 0, size_t(rows) * sizeof(int32_t), stream.get()));
  std::vector<::cudf::bitmask_type> mask(::cudf::num_bitmask_words(rows), 0);
  int32_t nulls = 0;
  for (int32_t i = 0; i < rows; ++i) {
    if (i % 3 != 1) {
      const int32_t value = base + i;
      mask[i / 32] |= ::cudf::bitmask_type{1} << (i % 32);
      runtime(cudaMemcpyAsync(column->mutable_view().data<int32_t>() + i, &value, sizeof(value),
                              cudaMemcpyHostToDevice, stream.get()));
    } else {
      ++nulls;
    }
  }
  runtime(cudaMemcpyAsync(column->mutable_view().null_mask(), mask.data(), mask.size() * sizeof(::cudf::bitmask_type),
                          cudaMemcpyHostToDevice, stream.get()));
  column->set_null_count(nulls);
  stream.sync();
  return column;
}

// fused_concatenate_kernel copies the payload under NULL rows, which no
// producer wrote, from each input to the output. The output payload is not
// read back, so every report is the kernel's own read.
void concatenateNullPayload(::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  auto first = nullablePayload(70, 100, false, stream, mr);
  auto second = nullablePayload(37, 1000, false, stream, mr);
  auto joined = ::cudf::concatenate(std::vector<::cudf::column_view>{first->view(), second->view()}, stream, mr);
  stream.sync();
  check(joined->size() == 107, "concatenated rows");
  check(joined->null_count() == 23 + 12, "concatenated null count");
}

// The valid-scalar reader receives unwritten NULL payloads. The invalid-scalar
// copy contract uses initialized physical storage and retains logical NULLs.
// Storage types also exercise chrono and decimal columns without interpreting
// their representation as a different logical type.
template <typename T>
void scalarReplaceNulls(::cudf::data_type type, bool replacementValid, ::cuda::stream_ref stream,
                        rmm::device_async_resource_ref mr) {
  enum class Validity { AllNull, Mixed, AllValid };
  struct Case {
    ::cudf::size_type rows, offset;
    Validity validity;
  };
  const auto cases = replacementValid
      ? std::vector<Case>{{0, 0, Validity::AllNull}, {1, 0, Validity::AllNull}, {7, 3, Validity::Mixed},
                          {7, 3, Validity::AllNull}, {7, 3, Validity::AllValid}}
      : std::vector<Case>{{7, 3, Validity::Mixed}, {7, 3, Validity::AllNull}};
  for (const auto& test : cases) {
    const auto total = test.rows + test.offset;
    auto input = ::cudf::make_fixed_width_column(type, total, ::cudf::mask_state::ALL_NULL, stream, mr);
    std::vector<::cudf::bitmask_type> mask(::cudf::num_bitmask_words(total), 0);
    std::vector<T> values(total);
    auto valid = [&](::cudf::size_type row) {
      return test.validity == Validity::AllValid || (test.validity == Validity::Mixed && row % 3 != 1);
    };
    ::cudf::size_type nulls = 0;
    for (::cudf::size_type row = 0; row < total; ++row) {
      values[row] = T(row % 2);
      if (valid(row)) {
        mask[row / 32] |= ::cudf::bitmask_type{1} << (row % 32);
      } else if (row >= test.offset) {
        ++nulls;
      }
      if (valid(row) || !replacementValid)
        runtime(cudaMemcpyAsync(input->mutable_view().template data<T>() + row, &values[row], sizeof(T),
                                cudaMemcpyHostToDevice, stream.get()));
    }
    if (total != 0)
      runtime(cudaMemcpyAsync(input->mutable_view().null_mask(), mask.data(), mask.size() * sizeof(::cudf::bitmask_type),
                              cudaMemcpyHostToDevice, stream.get()));
    auto replacementData = ::cudf::make_fixed_width_column(type, 1, ::cudf::mask_state::UNALLOCATED, stream, mr);
    const T replacementValue = T{1};
    runtime(cudaMemcpyAsync(replacementData->mutable_view().template data<T>(), &replacementValue, sizeof(T),
                            cudaMemcpyHostToDevice, stream.get()));
    auto replacement = ::cudf::get_element(replacementData->view(), 0, stream, mr);
    replacement->set_valid_async(replacementValid, stream);
    ::cudf::column_view slice(type, test.rows, input->view().template data<T>(), input->view().null_mask(), nulls,
                            test.offset);
    auto result = ::cudf::replace_nulls(slice, *replacement, stream, mr);
    stream.sync();
    input.reset();
    replacement.reset();
    replacementData.reset();
    check(result->type() == type && result->size() == test.rows, "scalar replacement type and rows");
    check(result->null_count() == (replacementValid ? 0 : nulls), "scalar replacement null count");
    const auto output = result->view();
    const auto outputMask = logicalMask(output, stream);
    std::vector<T> got(test.rows);
    for (::cudf::size_type row = 0; row < test.rows; ++row) {
      const bool expectedValid = valid(row + test.offset) || replacementValid;
      check((!output.nullable() || bit(outputMask.data(), row)) == expectedValid, "scalar replacement validity");
      if (expectedValid)
        runtime(cudaMemcpyAsync(&got[row], output.template data<T>() + row, sizeof(T), cudaMemcpyDeviceToHost,
                                stream.get()));
    }
    stream.sync();
    for (::cudf::size_type row = 0; row < test.rows; ++row)
      if (valid(row + test.offset) || replacementValid)
        check(got[row] == (valid(row + test.offset) ? values[row + test.offset] : replacementValue),
              "scalar replacement value");
  }
}

void scalarReplaceNulls(bool replacementValid, ::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  scalarReplaceNulls<uint8_t>(::cudf::data_type{::cudf::type_id::BOOL8}, replacementValid, stream, mr);
  scalarReplaceNulls<int16_t>(::cudf::data_type{::cudf::type_id::INT16}, replacementValid, stream, mr);
  scalarReplaceNulls<int32_t>(::cudf::data_type{::cudf::type_id::INT32}, replacementValid, stream, mr);
  scalarReplaceNulls<int64_t>(::cudf::data_type{::cudf::type_id::INT64}, replacementValid, stream, mr);
  scalarReplaceNulls<float>(::cudf::data_type{::cudf::type_id::FLOAT32}, replacementValid, stream, mr);
  scalarReplaceNulls<double>(::cudf::data_type{::cudf::type_id::FLOAT64}, replacementValid, stream, mr);
  scalarReplaceNulls<int32_t>(::cudf::data_type{::cudf::type_id::TIMESTAMP_DAYS}, replacementValid, stream, mr);
  scalarReplaceNulls<int64_t>(::cudf::data_type{::cudf::type_id::TIMESTAMP_NANOSECONDS}, replacementValid, stream, mr);
  scalarReplaceNulls<int64_t>(::cudf::data_type{::cudf::type_id::DURATION_NANOSECONDS}, replacementValid, stream, mr);
  scalarReplaceNulls<int32_t>(::cudf::data_type{::cudf::type_id::DECIMAL32, -2}, replacementValid, stream, mr);
  scalarReplaceNulls<int64_t>(::cudf::data_type{::cudf::type_id::DECIMAL64, -2}, replacementValid, stream, mr);
  scalarReplaceNulls<__int128_t>(::cudf::data_type{::cudf::type_id::DECIMAL128, -2}, replacementValid, stream, mr);
}

// The validity of a gathered nullable column is built by valid_if_n_kernel
// over the gather map; a map length that is not a multiple of the block size
// leaves inactive threads in its last block. The payload under NULL rows is
// initialized, so only the validity path is observed.
void gatherNullableBitmask(::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  constexpr int32_t rows = 300;
  auto source = nullablePayload(rows, 5, true, stream, mr);
  for (int32_t mapRows : {1, 33, 255, 257}) {
    std::vector<int32_t> map(mapRows);
    for (int32_t i = 0; i < mapRows; ++i) map[i] = (i * 7) % rows;
    auto device = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::INT32}, mapRows,
                                            ::cudf::mask_state::UNALLOCATED, stream, mr);
    runtime(cudaMemcpyAsync(device->mutable_view().data<int32_t>(), map.data(), mapRows * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream.get()));
    auto gathered = ::cudf::gather(::cudf::table_view({source->view()}), device->view(),
                                 ::cudf::out_of_bounds_policy::DONT_CHECK, stream, mr);
    auto valid = logicalMask(gathered->view().column(0), stream);
    for (int32_t i = 0; i < mapRows; ++i) {
      check(bit(valid.data(), i) == (map[i] % 3 != 1), "gathered validity");
      if (map[i] % 3 != 1) {
        int32_t value = 0;
        runtime(cudaMemcpyAsync(&value, gathered->view().column(0).data<int32_t>() + i, sizeof(value),
                                cudaMemcpyDeviceToHost, stream.get()));
        stream.sync();
        check(value == 5 + map[i], "gathered value");
      }
    }
  }
}

constexpr int32_t kParquetRows = 2000;
bool parquetValid(int32_t row) { return row % 7 != 3; }
int32_t parquetValue(int32_t row) { return row * 11; }

// Fixture for parquet-read, written outside the sanitizer run so that writer
// reports do not mix with reader reports.
void parquetWrite(const std::string& path, ::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  std::vector<int32_t> values(kParquetRows);
  std::vector<::cudf::bitmask_type> mask(::cudf::num_bitmask_words(kParquetRows), 0);
  int32_t nulls = 0;
  for (int32_t i = 0; i < kParquetRows; ++i) {
    values[i] = parquetValue(i);
    if (parquetValid(i)) mask[i / 32] |= ::cudf::bitmask_type{1} << (i % 32);
    else ++nulls;
  }
  auto column = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::INT32}, kParquetRows,
                                          ::cudf::mask_state::UNINITIALIZED, stream, mr);
  runtime(cudaMemcpyAsync(column->mutable_view().data<int32_t>(), values.data(), kParquetRows * sizeof(int32_t),
                          cudaMemcpyHostToDevice, stream.get()));
  runtime(cudaMemcpyAsync(column->mutable_view().null_mask(), mask.data(), mask.size() * sizeof(::cudf::bitmask_type),
                          cudaMemcpyHostToDevice, stream.get()));
  column->set_null_count(nulls);
  auto table = ::cudf::table_view({column->view(), column->view()});
  ::cudf::io::write_parquet(::cudf::io::parquet_writer_options::builder(::cudf::io::sink_info(path), table)
                            .compression(::cudf::io::compression_type::NONE)
                            .row_group_size_rows(500)
                            .max_page_size_rows(100)
                            .build(),
                          stream);
}

// cudf-26.12-parquet-scan-initialization and
// cudf-26.12-parquet-page-descriptor-initialization: the page-offset
// exclusive scan in decode_page_headers_impl reads an input reduce_by_key
// never writes, and sort_pages gathers PageInfo member by member before the
// descriptors are copied to the host with their padding.
void parquetRead(const std::string& path, ::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  auto read = ::cudf::io::read_parquet(::cudf::io::parquet_reader_options::builder(::cudf::io::source_info(path)).build(),
                                     stream, mr);
  check(read.tbl->num_columns() == 2 && read.tbl->num_rows() == kParquetRows, "Parquet round-trip shape");
  std::vector<int32_t> expected;
  for (int32_t i = 0; i < kParquetRows; ++i)
    if (parquetValid(i)) expected.push_back(parquetValue(i));
  for (const auto& out : read.tbl->view()) {
    auto valid = logicalMask(out, stream);
    check(out.null_count() == kParquetRows - int32_t(expected.size()), "Parquet round-trip null count");
    for (int32_t i = 0; i < kParquetRows; ++i) check(bit(valid.data(), i) == parquetValid(i), "Parquet round-trip validity");
    auto keep = ::cudf::is_valid(out, stream, mr);
    auto kept =
      cugeo::geometry::cudf::detail::cudf_compat::apply_retention_mask(::cudf::table_view({out}), keep->view(), stream, mr);
    std::vector<int32_t> got(kept->num_rows());
    runtime(cudaMemcpyAsync(got.data(), kept->view().column(0).data<int32_t>(), got.size() * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, stream.get()));
    stream.sync();
    check(got == expected, "Parquet round-trip values");
  }
}
template <class T>
T splitValue(const T* device, ::cuda::stream_ref stream) {
  T value{};
  runtime(cudaMemcpyAsync(&value, device, sizeof(T), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  return value;
}

void checkSplitRows(::cudf::table_view table, int partition, ::cuda::stream_ref stream) {
  const int rows = partition < 2 ? 1 : 0;
  check(table.num_columns() == 2 && table.num_rows() == rows, "split partition shape");
  const auto strings = table.column(0);
  const auto counts = table.column(1);
  check(strings.type().id() == ::cudf::type_id::STRING && strings.size() == rows, "split string type and rows");
  check(counts.type().id() == ::cudf::type_id::INT64 && counts.size() == rows, "split count type and rows");
  if (rows == 0) return;
  const auto valid = logicalMask(strings, stream);
  const bool present = !strings.nullable() || bit(valid.data(), strings.offset());
  check(present == (partition == 1), "split string validity");
  if (present) {
    const auto offsets = ::cudf::strings_column_view(strings).offsets();
    check(offsets.type().id() == ::cudf::type_id::INT32, "split string offset type");
    const auto* base = offsets.head<int32_t>() + strings.offset();
    const auto first = splitValue(base, stream);
    const auto last = splitValue(base + 1, stream);
    check(first >= 0 && last - first == 1, "split string length");
    check(splitValue(strings.head<char>() + first, stream) == 'a', "split string value");
  }
  const auto countMask = logicalMask(counts, stream);
  check(!counts.nullable() || bit(countMask.data(), counts.offset()), "split count validity");
  check(splitValue(counts.data<int64_t>(), stream) == (partition == 0 ? 7 : 3), "split count value");
}

// Keep this diagnostic copy distinguishable from semantic scalar reads in
// sanitizer backtraces. The bytes have no oracle value beyond valid payloads.
[[gnu::noinline]] void contiguousSplitPackedCopy(const rmm::device_buffer& buffer, ::cuda::stream_ref stream) {
  std::vector<unsigned char> staging(buffer.size());
  if (!staging.empty()) {
    runtime(cudaMemcpyAsync(staging.data(), buffer.data(), buffer.size(), cudaMemcpyDeviceToHost, stream.get()));
    stream.sync();
  }
}

void contiguousSplit(rmm::device_async_resource_ref mr) {
  rmm::cuda_stream owned(rmm::cuda_stream::flags::non_blocking);
  const ::cuda::stream_ref stream{owned.value()};
  const std::array<int32_t, 3> offsets{0, 0, 1};
  const std::array<int64_t, 2> counts{7, 3};
  const char character = 'a';
  std::vector<::cudf::bitmask_type> mask(::cudf::bitmask_allocation_size_bytes(2) / sizeof(::cudf::bitmask_type), 0);
  mask[0] = 2;
  auto off = ::cudf::make_fixed_width_column(::cudf::data_type{::cudf::type_id::INT32}, 3,
                                           ::cudf::mask_state::UNALLOCATED, stream, mr);
  rmm::device_buffer chars{1, stream, mr};
  rmm::device_buffer validity{mask.size() * sizeof(::cudf::bitmask_type), stream, mr};
  runtime(cudaMemcpyAsync(off->mutable_view().data<int32_t>(), offsets.data(), sizeof(offsets),
                          cudaMemcpyHostToDevice, stream.get()));
  runtime(cudaMemcpyAsync(chars.data(), &character, 1, cudaMemcpyHostToDevice, stream.get()));
  runtime(cudaMemcpyAsync(validity.data(), mask.data(), validity.size(), cudaMemcpyHostToDevice, stream.get()));
  auto strings = ::cudf::make_strings_column(2, std::move(off), std::move(chars), 1, std::move(validity));
  auto count = ::cudf::make_fixed_width_column(::cudf::data_type{::cudf::type_id::INT64}, 2,
                                             ::cudf::mask_state::UNALLOCATED, stream, mr);
  runtime(cudaMemcpyAsync(count->mutable_view().data<int64_t>(), counts.data(), sizeof(counts),
                          cudaMemcpyHostToDevice, stream.get()));
  std::vector<std::unique_ptr<::cudf::column>> columns;
  columns.push_back(std::move(strings));
  columns.push_back(std::move(count));
  ::cudf::table input(std::move(columns));
  stream.sync();
  // Repeated endpoints retain typed empty partitions while exercising the
  // provider's batched metadata copy with only two input rows.
  std::vector<::cudf::size_type> boundaries(255, 2);
  boundaries[0] = 1;
  auto partitions = ::cudf::contiguous_split(input.view(), boundaries, stream, mr);
  check(partitions.size() == boundaries.size() + 1, "split partition count");
  for (size_t i = 0; i < partitions.size(); ++i) {
    const auto& part = partitions[i];
    check(part.data.gpu_data != nullptr, "split packed buffer owner");
    contiguousSplitPackedCopy(*part.data.gpu_data, stream);
    checkSplitRows(part.table, int(i), stream);
    checkSplitRows(::cudf::unpack(part.data), int(i), stream);
  }
  stream.sync();
}

}

int main(int argc, char** argv) {
  const std::string name = argc > 1 ? argv[1] : "";
  const bool withFile = name == "parquet-write" || name == "parquet-read";
  const bool known = name == "arrow-slice-bounds" || name == "minmax-allocation-failure" || name == "copy-bitmask" ||
                     name == "to-arrow-host-null-payload" || name == "concatenate-null-payload" ||
                     name == "scalar-replace-null-payload" || name == "scalar-replace-null-scalar" ||
                     name == "gather-nullable-bitmask" || name == "contiguous-split" || withFile;
  if (!known || argc != (withFile ? 3 : 2)) {
    std::cerr << "usage: " << argv[0]
              << " arrow-slice-bounds | minmax-allocation-failure | copy-bitmask | to-arrow-host-null-payload |"
                 " concatenate-null-payload | scalar-replace-null-payload | scalar-replace-null-scalar |"
                 " gather-nullable-bitmask | contiguous-split |"
                 " parquet-write <file> | parquet-read <file>\n";
    return 2;
  }
  try {
    // libcudf's default stream: on it libcudf issues host copies through
    // cudaMemcpyAsync rather than cudaMemcpyBatchAsync, whose writes initcheck
    // 2026.3 intermittently does not record.
    const ::cuda::stream_ref stream = ::cudf::get_default_stream();
    if (name == "arrow-slice-bounds") {
      rmm::mr::callback_memory_resource guarded(guardedAllocate, guardedDeallocate);
      bool failed = false;
      {
        CurrentResource current(guarded);
        failed = arrowSliceBounds(stream, guarded);
      }
      stream.sync();
      std::cout << "arrow-slice-bounds: defect " << (failed || guardViolations != 0 ? "observed" : "absent") << '\n';
      return 0;
    }
    rmm::mr::cuda_memory_resource plain;
    if (name == "minmax-allocation-failure") {
      const bool leaked = minmaxAllocationFailure(stream, plain);
      std::cout << "minmax-allocation-failure: defect " << (leaked ? "observed" : "absent") << '\n';
      return 0;
    }
    if (name == "contiguous-split") contiguousSplit(plain);
    if (name == "copy-bitmask") copyBitmask(stream, plain);
    if (name == "to-arrow-host-null-payload") toArrowHostNullPayload(stream, plain);
    if (name == "concatenate-null-payload") concatenateNullPayload(stream, plain);
    if (name == "scalar-replace-null-payload") scalarReplaceNulls(true, stream, plain);
    if (name == "scalar-replace-null-scalar") scalarReplaceNulls(false, stream, plain);
    if (name == "gather-nullable-bitmask") gatherNullableBitmask(stream, plain);
    if (name == "parquet-write") parquetWrite(argv[2], stream, plain);
    if (name == "parquet-read") parquetRead(argv[2], stream, plain);
    stream.sync();
    std::cout << name << ": PASS\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << name << ": FAIL: " << error.what() << '\n';
    return 1;
  }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Incremental Arrow source registration through the C ABI
// (cugeo_geometry_cudf_table_import_arrow_begin, _append, _finish, cugeo_geometry_cudf_arrow_import_release):
// the appended batches' rows in append order, from host and CUDA memory; an
// import of no batch as a table of no rows; begin's refusals with no import
// published; the FAILED state, which repeats its failure's status and
// message and frees the import's batches, after a device type change, a CUDA
// batch with no access, a batch of another schema, a row limit refusal made
// before any buffer is read and an input envelope refusal; the FINISHED
// state; wide decimals, decimal128 and decimal256 of precision 38, as
// DECIMAL128 across batches, a decimal256 value outside 128 bits failing the
// import; an exhausted heap, on which an append's failure is saved and a
// failed import's failure repeated without allocating; the release of an
// abandoned import, which returns its device memory and envelope charge; and
// the device peak of a registration of several columns, which stays within
// the bytes of the normalized batches plus one concatenated column and 1 MiB;
// and a finish whose call fails after it built its table, which publishes
// none.
// Expected values are written by hand from the Arrow C data interface
// specification.
#include "arrow_import_test_support.hpp"
#include "support/failing_pop_context.hpp"
#include "support/refusing_heap.hpp"

#include <cuda_runtime_api.h>

#include <cstdint>
#include <cstring>
#include <deque>
#include <iostream>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

// Row `row` of column `column` of batch `batch` of the Int64 batches.
std::int64_t value(int batch, int column, std::int64_t row) {
  return std::int64_t{batch} * 1'000'000'000 + std::int64_t{column} * 10'000'000 + row;
}

// Batch `index` of `columns` non-nullable Int64 columns named c0, c1, ... of
// `rows` rows, in host or CUDA memory: row r of column c holds
// value(index, c, r). Owns every pointer it hands out.
class Batch final {
 public:
  Batch(int index, int columns, std::int64_t rows, bool cuda) : cuda_{cuda} {
    names_.reserve(static_cast<std::size_t>(columns));
    schemas_.resize(static_cast<std::size_t>(columns));
    arrays_.resize(static_cast<std::size_t>(columns));
    for (int column = 0; column < columns; ++column) {
      auto const at = static_cast<std::size_t>(column);
      names_.push_back("c" + std::to_string(column));
      auto& schema = schemas_[at];
      schema.format = "l";
      schema.name = names_.back().c_str();
      schema.release = release_schema;
      schema_pointers_.push_back(&schema);
      std::vector<std::int64_t> values(static_cast<std::size_t>(rows));
      for (std::int64_t row = 0; row < rows; ++row)
        values[static_cast<std::size_t>(row)] = value(index, column, row);
      auto& pointers = pointers_.emplace_back();
      pointers.push_back(nullptr);
      pointers.push_back(place(values));
      auto& array = arrays_[at];
      array.length = rows;
      array.n_buffers = 2;
      array.buffers = pointers.data();
      array.release = release_array;
      array_pointers_.push_back(&array);
    }
    root_schema_.format = "+s";
    root_schema_.name = "";
    root_schema_.n_children = columns;
    root_schema_.children = schema_pointers_.data();
    root_schema_.release = release_schema;
    auto& root = device_.array;
    root.length = rows;
    root.n_buffers = 1;
    root.buffers = root_buffers_;
    root.n_children = columns;
    root.children = array_pointers_.data();
    root.release = release_array;
    device_.device_id = cuda ? 0 : -1;
    device_.device_type = cuda ? ARROW_DEVICE_CUDA : ARROW_DEVICE_CPU;
    if (cuda) expect(cudaDeviceSynchronize() == cudaSuccess, "uploads complete");
  }
  Batch(Batch const&) = delete;
  Batch& operator=(Batch const&) = delete;
  ~Batch() {
    for (auto* pointer : device_buffers_) cudaFree(pointer);
  }

  ArrowSchema const* schema() const { return &root_schema_; }
  ArrowDeviceArray const* batch() const { return &device_; }
  // Points every column's values at `pointer`, which the caller owns.
  void point_values_at(void const* pointer) {
    for (auto& pointers : pointers_) pointers[1] = pointer;
  }
  // Device bytes the batch holds.
  std::uint64_t device_bytes() const { return device_bytes_; }

 private:
  void const* place(std::vector<std::int64_t> const& values) {
    auto const size = values.size() * sizeof(std::int64_t);
    if (size == 0) return nullptr;
    if (!cuda_) return host_.emplace_back(values).data();
    void* device = nullptr;
    expect(cudaMalloc(&device, size) == cudaSuccess, "device buffer");
    expect(cudaMemcpy(device, values.data(), size, cudaMemcpyHostToDevice) == cudaSuccess,
           "upload buffer");
    device_buffers_.push_back(device);
    device_bytes_ += size;
    return device;
  }

  bool cuda_;
  std::vector<std::string> names_;
  std::vector<ArrowSchema> schemas_;
  std::vector<ArrowSchema*> schema_pointers_;
  std::vector<ArrowArray> arrays_;
  std::vector<ArrowArray*> array_pointers_;
  std::deque<std::vector<void const*>> pointers_;
  std::deque<std::vector<std::int64_t>> host_;
  std::vector<void*> device_buffers_;
  std::uint64_t device_bytes_{};
  ArrowSchema root_schema_{};
  void const* root_buffers_[1]{};
  ArrowDeviceArray device_{};
};

// `value` as `width` bytes of little-endian two's complement.
std::vector<std::uint8_t> extended(__int128_t value, int width) {
  std::vector<std::uint8_t> out(static_cast<std::size_t>(width), value < 0 ? 0xff : 0);
  std::memcpy(out.data(), &value, sizeof(value));
  return out;
}

// A batch of one nullable decimal column "d" of `format` whose row r holds
// the bytes `slots[r]`, NULL unless `present[r]`. Owns every pointer it
// hands out.
class DecimalBatch final {
 public:
  DecimalBatch(std::string format, std::vector<std::vector<std::uint8_t>> const& slots,
               std::vector<bool> const& present, bool cuda)
      : format_{std::move(format)}, cuda_{cuda} {
    std::vector<std::uint8_t> values;
    std::vector<std::uint8_t> validity((slots.size() + 7) / 8, 0);
    std::int64_t nulls{};
    for (std::size_t row = 0; row < slots.size(); ++row) {
      values.insert(values.end(), slots[row].begin(), slots[row].end());
      if (present[row])
        validity[row / 8] = static_cast<std::uint8_t>(validity[row / 8] | (1u << (row % 8)));
      else
        ++nulls;
    }
    buffers_[0] = place(validity);
    buffers_[1] = place(values);
    schema_.format = format_.c_str();
    schema_.name = "d";
    schema_.flags = ARROW_FLAG_NULLABLE;
    schema_.release = release_schema;
    schema_pointer_ = &schema_;
    root_schema_.format = "+s";
    root_schema_.name = "";
    root_schema_.n_children = 1;
    root_schema_.children = &schema_pointer_;
    root_schema_.release = release_schema;
    array_.length = static_cast<std::int64_t>(slots.size());
    array_.null_count = nulls;
    array_.n_buffers = 2;
    array_.buffers = buffers_;
    array_.release = release_array;
    array_pointer_ = &array_;
    auto& root = device_.array;
    root.length = static_cast<std::int64_t>(slots.size());
    root.n_buffers = 1;
    root.buffers = root_buffers_;
    root.n_children = 1;
    root.children = &array_pointer_;
    root.release = release_array;
    device_.device_id = cuda ? 0 : -1;
    device_.device_type = cuda ? ARROW_DEVICE_CUDA : ARROW_DEVICE_CPU;
    if (cuda) expect(cudaDeviceSynchronize() == cudaSuccess, "uploads complete");
  }
  DecimalBatch(DecimalBatch const&) = delete;
  DecimalBatch& operator=(DecimalBatch const&) = delete;
  ~DecimalBatch() {
    for (auto* pointer : device_buffers_) cudaFree(pointer);
  }

  ArrowSchema const* schema() const { return &root_schema_; }
  ArrowDeviceArray const* batch() const { return &device_; }

 private:
  void const* place(std::vector<std::uint8_t> const& buffer) {
    if (buffer.empty()) return nullptr;
    if (!cuda_) return host_.emplace_back(buffer).data();
    void* device = nullptr;
    expect(cudaMalloc(&device, buffer.size()) == cudaSuccess, "device buffer");
    expect(cudaMemcpy(device, buffer.data(), buffer.size(), cudaMemcpyHostToDevice) == cudaSuccess,
           "upload buffer");
    device_buffers_.push_back(device);
    return device;
  }

  std::string format_;
  bool cuda_;
  std::deque<std::vector<std::uint8_t>> host_;
  std::vector<void*> device_buffers_;
  void const* buffers_[2]{};
  ArrowSchema schema_{};
  ArrowSchema* schema_pointer_{};
  ArrowArray array_{};
  ArrowArray* array_pointer_{};
  ArrowSchema root_schema_{};
  void const* root_buffers_[1]{};
  ArrowDeviceArray device_{};
};

cugeo_geometry_cudf_cuda_access ready() {
  auto access = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_cuda_access);
  access.device_ordinal = 0;
  access.producer_kind = CUGEO_GEOMETRY_CUDF_PRODUCER_READY;
  return access;
}

// An open import of `schema`; released with this object.
struct Import final {
  Import(cugeo_geometry_cudf_context* context, ArrowSchema const* schema) {
    auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_arrow_import_begin_desc);
    descriptor.schema = schema;
    descriptor.input_id = bytes("arrow");
    descriptor.row_domain_name = bytes("arrow-rows");
    auto diag = diagnostic();
    require(cugeo_geometry_cudf_table_import_arrow_begin(context, &descriptor, &value, &diag), diag, "begin");
  }
  Import(Import const&) = delete;
  Import& operator=(Import const&) = delete;
  ~Import() { release(); }
  void release() {
    cugeo_geometry_cudf_arrow_import_release(value);
    value = nullptr;
  }

  // The status and message of appending `batch`.
  std::pair<cugeo_geometry_cudf_status, std::string> append(ArrowDeviceArray const* batch) {
    auto const access = ready();
    auto const cuda = batch->device_type == ARROW_DEVICE_CUDA;
    auto diag = diagnostic();
    auto const status =
        cugeo_geometry_cudf_table_import_arrow_append(value, batch, cuda ? &access : nullptr, &diag);
    return {status, diag.message};
  }
  std::pair<cugeo_geometry_cudf_status, std::string> append(Batch const& batch) {
    return append(batch.batch());
  }
  void append_ok(Batch const& batch, std::string const& label) {
    append_ok(batch.batch(), label);
  }
  void append_ok(ArrowDeviceArray const* batch, std::string const& label) {
    auto const [status, message] = append(batch);
    expect(status == CUGEO_GEOMETRY_CUDF_SUCCESS,
           label + ": append: status " + std::to_string(status) + ": " + message);
  }
  // The status and message of finishing, and the table it published.
  std::pair<cugeo_geometry_cudf_status, std::string> finish(cugeo_geometry_cudf_table** table) {
    auto diag = diagnostic();
    auto const status = cugeo_geometry_cudf_table_import_arrow_finish(value, table, &diag);
    return {status, diag.message};
  }
  cugeo_geometry_cudf_table* finish_ok(std::string const& label) {
    cugeo_geometry_cudf_table* table = nullptr;
    auto const [status, message] = finish(&table);
    expect(status == CUGEO_GEOMETRY_CUDF_SUCCESS,
           label + ": finish: status " + std::to_string(status) + ": " + message);
    expect(table != nullptr, label + ": finish publishes a table");
    return table;
  }

  cugeo_geometry_cudf_arrow_import* value{};
};

std::uint64_t row_count(cugeo_geometry_cudf_table* table) {
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_table_get_info(table, &info, &diag), diag, "table info");
  return info.row_count;
}

cugeo_geometry_cudf_device_memory_info device_memory(cugeo_geometry_cudf_context* context) {
  auto memory = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_device_memory_info);
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_context_get_device_memory(context, &memory, &diag), diag, "device memory");
  return memory;
}

// Column `column` of `table` holds, in order, value(b, column, r) for each
// batch b of `rows` (its row count) and each of its rows r.
void check_values(cugeo_geometry_cudf_table* table, int column, std::vector<std::int64_t> const& rows,
                  std::string const& label) {
  auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_table_borrow_column_cuda(table, static_cast<std::uint64_t>(column), &view, &diag),
          diag, label + ": borrow");
  std::vector<std::int64_t> expected;
  for (std::size_t batch = 0; batch < rows.size(); ++batch)
    for (std::int64_t row = 0; row < rows[batch]; ++row)
      expected.push_back(value(static_cast<int>(batch), column, row));
  expect(view.row_count == expected.size(), label + ": the batches' rows");
  expect(view.validity.encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID, label + ": no NULL, no bitmap");
  expect(download<std::int64_t>(view.values, expected.size(), producer_stream(view)) == expected,
         label + ": the batches' values in append order");
}

// Host and CUDA batches of 3, 0 and 5 rows register as their rows in append
// order, each batch freed once its append returns; begin and finish with no
// append publish a table of no rows.
void appended_rows(cugeo_geometry_cudf_context* context) {
  std::vector<std::int64_t> const rows{3, 0, 5};
  for (auto const cuda : {false, true}) {
    auto const label = std::string{cuda ? "CUDA" : "host"} + " batches of 3, 0 and 5 rows";
    Batch const schema{0, 2, 0, false};
    Import import{context, schema.schema()};
    for (std::size_t at = 0; at < rows.size(); ++at) {
      Batch const batch{static_cast<int>(at), 2, rows[at], cuda};
      import.append_ok(batch, label);
    }
    auto* table = import.finish_ok(label);
    expect(row_count(table) == 8, label + ": 8 rows");
    for (int column = 0; column < 2; ++column)
      check_values(table, column, rows, label + " column " + std::to_string(column));
    cugeo_geometry_cudf_table_release(table);
  }
  Batch const schema{0, 2, 0, false};
  Import import{context, schema.schema()};
  auto* table = import.finish_ok("an import of no batch");
  expect(row_count(table) == 0, "an import of no batch publishes a table of no rows");
  cugeo_geometry_cudf_table_release(table);
}

// begin refuses a null schema, a geometry declaration of an unknown encoding
// and a nonzero reserved field, and publishes no import.
void begin_refusals(cugeo_geometry_cudf_context* context) {
  Batch const schema{0, 1, 0, false};
  auto declaration = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_arrow_geometry_declaration);
  declaration.column_name = bytes("c0");
  declaration.encoding = static_cast<cugeo_geometry_cudf_arrow_geometry_encoding>(99);
  struct Case final {
    std::string label;
    cugeo_geometry_cudf_arrow_import_begin_desc descriptor;
    cugeo_geometry_cudf_status status;
  };
  auto base = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_arrow_import_begin_desc);
  base.schema = schema.schema();
  auto no_schema = base;
  no_schema.schema = nullptr;
  auto unknown_encoding = base;
  unknown_encoding.geometry_count = 1;
  unknown_encoding.geometries = &declaration;
  auto reserved = base;
  reserved.reserved[2] = 1;
  for (auto const& [label, descriptor, status] :
       {Case{"a null schema", no_schema, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT},
        Case{"an unknown geometry encoding", unknown_encoding, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT},
        Case{"a nonzero reserved field", reserved, CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO}}) {
    auto* import = reinterpret_cast<cugeo_geometry_cudf_arrow_import*>(std::uintptr_t{1});
    auto diag = diagnostic();
    auto const refused = cugeo_geometry_cudf_table_import_arrow_begin(context, &descriptor, &import, &diag);
    expect(refused == status, label + ": status " + std::to_string(refused) + ", not " +
                                  std::to_string(status) + ": " + diag.message);
    expect(import == nullptr, label + ": begin publishes no import");
  }
}

// After a failed append, every later append and finish returns the failure's
// status and message; release frees the import.
void expect_failed(Import& import, Batch const& next, cugeo_geometry_cudf_status status,
                   std::string const& message, std::string const& label) {
  auto const [again, again_message] = import.append(next);
  expect(again == status && again_message == message,
         label + ": a later append repeats the failure: status " + std::to_string(again) +
             ": " + again_message);
  cugeo_geometry_cudf_table* table = nullptr;
  auto const [finished, finished_message] = import.finish(&table);
  expect(finished == status && finished_message == message && table == nullptr,
         label + ": finish repeats the failure: status " + std::to_string(finished) + ": " +
             finished_message);
}

// A CUDA batch after host batches, a host batch after CUDA batches, a CUDA
// batch with no access and a batch of another schema fail the import.
void failed_imports(cugeo_geometry_cudf_context* context) {
  Batch const host{0, 1, 4, false};
  Batch const cuda{1, 1, 4, true};
  Batch const wide{2, 2, 4, false};
  struct Case final {
    std::string label;
    Batch const* first;
    Batch const* failing;
    cugeo_geometry_cudf_status status;
  };
  for (auto const& [label, first, failing, status] :
       {Case{"a CUDA batch after a host batch", &host, &cuda, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT},
        Case{"a host batch after a CUDA batch", &cuda, &host, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT},
        Case{"a batch of two columns in an import of one", &host, &wide, CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH}}) {
    Import import{context, host.schema()};
    import.append_ok(*first, label);
    auto const [failed, message] = import.append(*failing);
    expect(failed == status, label + ": status " + std::to_string(failed) + ", not " +
                                 std::to_string(status) + ": " + message);
    expect_failed(import, *first, failed, message, label);
  }
  std::string const label = "a CUDA batch with no access";
  Import import{context, host.schema()};
  auto diag = diagnostic();
  auto const failed = cugeo_geometry_cudf_table_import_arrow_append(import.value, cuda.batch(), nullptr, &diag);
  expect(failed == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
         label + ": status " + std::to_string(failed) + ": " + diag.message);
  expect_failed(import, cuda, failed, diag.message, label);
}

// A finished import refuses append and finish with CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
// its table stays usable.
void finished_import(cugeo_geometry_cudf_context* context) {
  Batch const batch{0, 1, 4, false};
  Import import{context, batch.schema()};
  import.append_ok(batch, "a finished import");
  auto* table = import.finish_ok("a finished import");
  auto const [appended, append_message] = import.append(batch);
  expect(appended == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
         "append after finish: status " + std::to_string(appended) + ": " + append_message);
  cugeo_geometry_cudf_table* again = nullptr;
  auto const [finished, finish_message] = import.finish(&again);
  expect(finished == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT && again == nullptr,
         "finish after finish: status " + std::to_string(finished) + ": " + finish_message);
  import.release();
  check_values(table, 0, {4}, "a finished import's table after release");
  cugeo_geometry_cudf_table_release(table);
}

// api.h: failed finish publishes no table, returns its storage, and repeats
// its status. Successful host/CUDA finishes preserve both batches after the
// caller releases every batch and import, including both payload columns.
void finish_publication_failures() {
  for (auto const pop : {failing_pop, mismatched_pop}) {
    FailingPopContext context{pop};
    auto const baseline = device_memory(context.value).used_bytes;
    for (auto const cuda : {false, true}) {
      Batch const schema{0, 2, 0, false};
      std::deque<Import> imports;
      cugeo_geometry_cudf_table* table = nullptr;
      publication_failures(context, cuda ? "the CUDA finish" : "the host finish", expect, [&] {
        auto const at = g_pops_before_failure.exchange(0);
        auto& import = imports.emplace_back(context.value, schema.schema());
        for (int batch = 0; batch < 2; ++batch) {
          Batch const input{batch, 2, 4, cuda};
          import.append_ok(input, "an import to finish");
        }
        g_pops_before_failure = at;
        auto diag = diagnostic();
        auto const status = cugeo_geometry_cudf_table_import_arrow_finish(import.value, &table, &diag);
        expect(diag.status == status, "finish diagnostic status");
        if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
          expect(status == (pop == mismatched_pop ? CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH : CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE),
                 "finish typed context finalization error");
          expect(device_memory(context.value).used_bytes == baseline, "failed finish returns device storage");
          cugeo_geometry_cudf_table* again = nullptr;
          expect(cugeo_geometry_cudf_table_import_arrow_finish(import.value, &again, &diag) == status &&
                     diag.status == status && again == nullptr,
                 "failed finish repeats its status without publication");
          Batch const retry{0, 2, 4, cuda};
          expect(import.append(retry).first == status, "append repeats the failed finish status");
        }
        return Publication{status, table != nullptr};
      }, [&] {
        imports.clear();
        for (int column = 0; column < 2; ++column)
          check_values(table, column, {4, 4}, "finished publication after import release");
        cugeo_geometry_cudf_table_release(table);
        expect(device_memory(context.value).used_bytes == baseline, "finish returns all device storage");
      });
    }
  }
}

// Decimals of precision 38 appended batch by batch register as DECIMAL128 at
// their scale, from decimal128 and from decimal256 narrowed on append, host
// and CUDA: the batches' values in append order, the largest and smallest of
// precision 38 among them, and a NULL slot that reads as 0 and, in
// decimal256, holds 2**128, which no present value may. A batch whose
// present decimal256 value is 2**128 fails the import with
// CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE, naming its column, and the failure repeats.
void wide_decimals(cugeo_geometry_cudf_context* context) {
  __int128_t limit = 1;
  for (int digit = 0; digit < 38; ++digit) limit *= 10;
  limit -= 1;
  auto const large = __int128_t{1} << 68;
  for (auto const width : {16, 32}) {
    auto const format = std::string{"d:38,2"} + (width == 32 ? ",256" : "");
    auto beyond = extended(0, width);
    if (width == 32) beyond[16] = 1;  // 2**128: fits no DECIMAL128
    auto const slot = [&](__int128_t value) { return extended(value, width); };
    for (auto const cuda : {false, true}) {
      auto const label = "incremental " + format + (cuda ? " (CUDA)" : " (host)");
      DecimalBatch const schema{format, {}, {}, false};
      Import import{context, schema.schema()};
      {
        DecimalBatch const first{format, {slot(limit), beyond, slot(-limit)}, {true, false, true},
                                 cuda};
        import.append_ok(first.batch(), label + " batch 0");
      }
      {
        DecimalBatch const second{format, {slot(large), slot(-1)}, {true, true}, cuda};
        import.append_ok(second.batch(), label + " batch 1");
      }
      auto* table = import.finish_ok(label);
      auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
      auto diag = diagnostic();
      require(cugeo_geometry_cudf_table_borrow_column_cuda(table, 0, &view, &diag), diag, label + ": borrow");
      expect(view.row_count == 5 && view.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL &&
                 view.decimal_precision == 38 && view.decimal_scale == 2 &&
                 view.values_bytes == 5 * sizeof(__int128_t),
             label + ": DECIMAL128(38, 2) of 5 rows");
      expect(download<__int128_t>(view.values, 5, producer_stream(view)) ==
                 std::vector<__int128_t>{limit, 0, -limit, large, -1},
             label + ": the batches' values in append order, the NULL slot 0");
      expect(view.validity.encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0,
             label + ": a bitmap of its NULL");
      auto const bits = download<std::uint8_t>(view.validity.data, view.validity.byte_length,
                                               producer_stream(view));
      for (std::uint64_t row = 0; row < 5; ++row) {
        auto const bit = view.validity.bit_offset + row;
        expect(((bits[bit / 8] >> (bit % 8)) & 1) == (row == 1 ? 0 : 1),
               label + ": row " + std::to_string(row) + " validity");
      }
      cugeo_geometry_cudf_table_release(table);
      if (width != 32) continue;
      Import failing{context, schema.schema()};
      DecimalBatch const first{format, {slot(limit)}, {true}, cuda};
      failing.append_ok(first.batch(), label + ": the batch before the one out of range");
      DecimalBatch const outside{format, {slot(1), beyond}, {true, true}, cuda};
      auto const [status, message] = failing.append(outside.batch());
      expect(status == CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE &&
                 message.find("\"d\"") != std::string::npos &&
                 message.find("does not fit DECIMAL128") != std::string::npos,
             label + ": a present value of 2**128 is out of range: status " +
                 std::to_string(status) + ": " + message);
      auto const [again, again_message] = failing.append(first.batch());
      expect(again == status && again_message == message,
             label + ": a later append repeats the failure");
      cugeo_geometry_cudf_table* none = nullptr;
      auto const [finished, finished_message] = failing.finish(&none);
      expect(finished == status && finished_message == message && none == nullptr,
             label + ": finish repeats the failure");
    }
  }
}

// A batch that takes the import past the context's 1000 rows is refused
// with CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED before any buffer is read: its values sit on an
// unreadable page.
// With the heap refusing every allocation, an append fails the import with
// CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED, and saving that failure and repeating it allocate
// nothing; once the heap serves again, append and finish repeat it. An import
// failed with CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT repeats that status and message on an
// exhausted heap. A context of its own: an import's retirement on an
// exhausted heap may quarantine its context.
void exhausted_heap() {
  Context context;
  Batch const host{0, 1, 4, false};
  Batch const cuda{1, 1, 4, true};
  {
    std::string const label = "an append on an exhausted heap";
    Import import{context.value, host.schema()};
    import.append_ok(host, label);
    auto failed = diagnostic();
    auto repeated = diagnostic();
    cugeo_geometry_cudf_status status{};
    cugeo_geometry_cudf_status again{};
    {
      cugeo::geometry::cudf::test::RefusingHeap const refusing;
      status = cugeo_geometry_cudf_table_import_arrow_append(import.value, host.batch(), nullptr, &failed);
      again = cugeo_geometry_cudf_table_import_arrow_append(import.value, host.batch(), nullptr, &repeated);
    }
    std::string const message = failed.message;
    expect(status == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED,
           label + ": status " + std::to_string(status) + ": " + message);
    expect(again == status && std::string{repeated.message} == message,
           label + ": a later append on the exhausted heap repeats the failure: status " +
               std::to_string(again) + ": " + repeated.message);
    expect_failed(import, host, status, message, label);
  }
  std::string const label = "a failed import on an exhausted heap";
  Import import{context.value, host.schema()};
  auto failed = diagnostic();
  auto const status = cugeo_geometry_cudf_table_import_arrow_append(import.value, cuda.batch(), nullptr, &failed);
  std::string const message = failed.message;
  expect(status == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
         label + ": status " + std::to_string(status) + ": " + message);
  auto appended = diagnostic();
  auto finished = diagnostic();
  cugeo_geometry_cudf_status append_status{};
  cugeo_geometry_cudf_status finish_status{};
  cugeo_geometry_cudf_table* table = nullptr;
  {
    cugeo::geometry::cudf::test::RefusingHeap const refusing;
    append_status = cugeo_geometry_cudf_table_import_arrow_append(import.value, host.batch(), nullptr, &appended);
    finish_status = cugeo_geometry_cudf_table_import_arrow_finish(import.value, &table, &finished);
  }
  expect(append_status == status && std::string{appended.message} == message,
         label + ": append repeats the failure: status " + std::to_string(append_status) + ": " +
             appended.message);
  expect(finish_status == status && std::string{finished.message} == message && table == nullptr,
         label + ": finish repeats the failure: status " + std::to_string(finish_status) + ": " +
             finished.message);
}

void row_limit() {
  Context context{64 * kMiB, 1000};
  auto const page = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
  void* unreadable = ::mmap(nullptr, page, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  expect(unreadable != MAP_FAILED, "map an unreadable page");
  Batch const first{0, 1, 600, false};
  Batch second{1, 1, 600, false};
  second.point_values_at(unreadable);
  Import import{context.value, first.schema()};
  import.append_ok(first, "600 rows of 1000");
  auto const [status, message] = import.append(second);
  expect(status == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
         "1200 rows of 1000: status " + std::to_string(status) + ": " + message);
  expect_failed(import, first, status, message, "1200 rows of 1000");
  import.release();
  ::munmap(unreadable, page);
}

// The input envelope holds three batches' storage: a fourth append is
// refused with CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, and the failed import's charge is
// returned, as is an abandoned import's on release, with its device memory.
void envelope_charges() {
  constexpr std::int64_t kRows = 1024;
  constexpr std::uint64_t kBatchBytes = kRows * sizeof(std::int64_t);
  Context context{3 * kBatchBytes + 512};
  auto const baseline = device_memory(context.value).used_bytes;
  {
    Batch const schema{0, 1, 0, false};
    Import import{context.value, schema.schema()};
    std::deque<Batch> batches;
    for (int at = 0; at < 4; ++at) batches.emplace_back(at, 1, kRows, false);
    for (int at = 0; at < 3; ++at) import.append_ok(batches[static_cast<std::size_t>(at)],
                                                    "three batches of three");
    auto const [status, message] = import.append(batches[3]);
    expect(status == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
           "four batches of three: status " + std::to_string(status) + ": " + message);
    expect(device_memory(context.value).used_bytes == baseline,
           "a failed import frees its batches");
  }
  {
    Batch const schema{0, 1, 0, false};
    Import import{context.value, schema.schema()};
    for (int at = 0; at < 2; ++at) import.append_ok(Batch{at, 1, kRows, false}, "an abandoned import");
    expect(device_memory(context.value).used_bytes >= baseline + 2 * kBatchBytes,
           "an open import holds its batches");
    import.release();
    expect(device_memory(context.value).used_bytes == baseline,
           "a released import frees its batches");
  }
  Batch const schema{0, 1, 0, false};
  Import import{context.value, schema.schema()};
  for (int at = 0; at < 3; ++at) import.append_ok(Batch{at, 1, kRows, false}, "after release");
  auto* table = import.finish_ok("three batches after a failed and an abandoned import");
  check_values(table, 0, {kRows, kRows, kRows}, "three batches after release");
  cugeo_geometry_cudf_table_release(table);
}

// Eight CUDA batches of four Int64 columns, each freed once its append
// returns, register within an input envelope of the table and 1 MiB: the
// context's device peak is at most the normalized batches plus one
// concatenated column and 1 MiB, and a producer of the batches holds one
// batch beside it, below the table twice over that a producer holding every
// batch beside the table needs.
void device_peak() {
  constexpr int kColumns = 4;
  constexpr int kBatches = 8;
  constexpr std::int64_t kRows = 64 * 1024;
  constexpr std::uint64_t kTable =
      std::uint64_t{kColumns} * kBatches * kRows * sizeof(std::int64_t);
  constexpr std::uint64_t kSlack = kMiB;
  constexpr std::uint64_t kLimit = kTable + kTable / kColumns + kSlack;
  Context context{kTable + kSlack};
  auto const baseline = device_memory(context.value).used_bytes;
  Batch const schema{0, kColumns, 0, false};
  Import import{context.value, schema.schema()};
  std::uint64_t batch_bytes{};
  std::vector<std::int64_t> rows;
  for (int at = 0; at < kBatches; ++at) {
    Batch const batch{at, kColumns, kRows, true};
    batch_bytes = batch.device_bytes();
    import.append_ok(batch, "eight CUDA batches");
    rows.push_back(kRows);
  }
  auto* table = import.finish_ok("eight CUDA batches");
  auto const memory = device_memory(context.value);
  auto const peak = memory.peak_bytes - baseline;
  std::cout << "live_arrow_incremental_import_test: " << kBatches << " CUDA batches of "
            << batch_bytes << " bytes, a table of " << kTable << " bytes: context device peak "
            << peak << " bytes, " << peak + batch_bytes << " with the producer's batch\n";
  for (int column = 0; column < kColumns; ++column)
    check_values(table, column, rows, "eight CUDA batches column " + std::to_string(column));
  cugeo_geometry_cudf_table_release(table);
  expect(peak <= kLimit, "the context's device peak " + std::to_string(peak) +
                             " is within the normalized batches, one column and slack, " +
                             std::to_string(kLimit));
  expect(peak + batch_bytes < 2 * kTable,
         "the peak with one producer batch is below the table twice over");
}

}

// With no argument, every case but finish_publication_failures; with that
// argument, that case only.
int main(int argc, char** argv) {
  auto const publication =
      argc == 2 && std::string_view{argv[1]} == "finish_publication_failures";
  if (argc != 1 && !publication) {
    std::cerr << "usage: live_arrow_incremental_import_test [finish_publication_failures]\n";
    return 2;
  }
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::cerr << "live_arrow_incremental_import_test: no CUDA device\n";
    return 1;
  }
  expect(cudaSetDevice(0) == cudaSuccess && cudaFree(nullptr) == cudaSuccess, "CUDA runtime");
  if (publication) {
    finish_publication_failures();
    std::cout << "live_arrow_incremental_import_test finish_publication_failures: " << g_checks
              << " checks passed\n";
    return 0;
  }
  {
    Context context;
    appended_rows(context.value);
    begin_refusals(context.value);
    failed_imports(context.value);
    finished_import(context.value);
    wide_decimals(context.value);
  }
  exhausted_heap();
  row_limit();
  envelope_charges();
  device_peak();
  std::cout << "live_arrow_incremental_import_test: " << g_checks << " checks passed\n";
  return 0;
}

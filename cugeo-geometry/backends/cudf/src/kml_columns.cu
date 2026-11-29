// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "kml_columns.hpp"
#include "kml_markup.cuh"
#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "text_offsets.hpp"

#include <cub/device/device_reduce.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/convert/convert_floats.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/strings/strip.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>
#include <thrust/copy.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/scan.h>
#include <algorithm>
#include <limits>

namespace cugeo::geometry::cudf::detail::kml {
namespace {
template<class F> void each(std::uint64_t rows, ::cuda::stream_ref stream,
                            rmm::device_async_resource_ref resource, F fn) {
  thrust::for_each_n(rmm::exec_policy_nosync(stream, resource), thrust::make_counting_iterator(std::uint64_t{}), rows, fn);
  require_cuda(cudaGetLastError(), "KML device pass");
}
void download(void* out, void const* in, std::uint64_t bytes, ::cuda::stream_ref stream) {
  if (bytes) require_cuda(cudaMemcpyAsync(out, in, bytes, cudaMemcpyDeviceToHost, stream.get()), "KML metadata download");
  require_cuda(cudaStreamSynchronize(stream.get()), "KML device pass retire");
}
struct Select {
  Node const* nodes; std::uint32_t layer;
  __device__ bool operator()(std::uint32_t i) const {
    return nodes[i].element == Element::placemark && nodes[i].layer == layer;
  }
};
struct ValidateUtf8 {
  std::uint8_t const* bytes;
  std::uint64_t size;
  unsigned long long* error;
  __device__ void operator()(std::uint64_t at) const {
    auto c = bytes[at];
    bool invalid = c < 32 && c != 9 && c != 10 && c != 13;
    if (c >= 128) {
      auto lead = at;
      while ((bytes[lead] & 0xc0) == 0x80 && lead && at - lead < 3) --lead;
      auto first = bytes[lead];
      unsigned length = first >= 0xc2 && first <= 0xdf ? 2 : first >= 0xe0 && first <= 0xef ? 3 :
          first >= 0xf0 && first <= 0xf4 ? 4 : 0;
      invalid |= !length || at - lead >= length || length > size - lead;
      if (!invalid && lead == at) {
        std::uint32_t scalar = first & (length == 2 ? 31 : length == 3 ? 15 : 7);
        for (unsigned i = 1; i < length; ++i) {
          invalid |= (bytes[lead + i] & 0xc0) != 0x80;
          scalar = (scalar << 6) | (bytes[lead + i] & 63);
        }
        invalid |= (length == 2 && scalar < 128) || (length == 3 && scalar < 0x800) ||
            (length == 4 && scalar < 0x10000) || (scalar >= 0xd800 && scalar <= 0xdfff) ||
            scalar > 0x10ffff || scalar == 0xfffe || scalar == 0xffff;
      }
    }
    if (invalid) atomicMin(error, static_cast<unsigned long long>(at));
  }
};
struct Observe {
  std::uint8_t const* bytes; Node const* nodes; std::uint32_t const* rows; unsigned* summary; Work work;
  __device__ void operator()(std::uint64_t row) const {
    auto p = rows[row]; bool z{}, error{}; unsigned root = nodes[p].next;
    for (auto j = p + 1; j < nodes[p].next; ++j) {
      if (nodes[j].parent == p && geometry(nodes[j].element) && root == nodes[p].next) root = j;
    }
    if (root != nodes[p].next) {
      work.add(each_coordinate(nodes, root, [&](std::uint32_t j, Element holder) {
        (void)coordinate_count(bytes, nodes[j].text, z, error, holder == Element::point);
        return true;
      }));
      if (nodes[root].element != Element::unsupported) atomicOr(summary, 1u << (family(nodes, root) - 1));
    }
    atomicOr(summary + 1, z ? CUGEO_GEOMETRY_CUDF_AXES_XYZ : CUGEO_GEOMETRY_CUDF_AXES_XY);
  }
};
struct TextSpan { Span value; bool valid; };
__device__ TextSpan field_span(Node const* nodes, std::uint32_t placemark, std::uint32_t field) {
  if (field == 0) return {nodes[placemark].id, nodes[placemark].id.begin != 0};
  TextSpan span{};
  for (auto j = placemark + 1; j < nodes[placemark].next; ++j) {
    auto parent = nodes[j].parent;
    auto grandparent = nodes[parent].parent;
    bool owned = parent == placemark || (nodes[grandparent].element == Element::extended_data &&
        nodes[grandparent].parent == placemark);
    if (owned && nodes[j].field == field) span = {nodes[j].text, true};
  }
  return span;
}
struct TextCount {
  std::uint8_t const* bytes; Node const* nodes; std::uint32_t const* rows; std::uint64_t count;
  std::uint32_t field; std::int64_t* lengths; unsigned* mask; unsigned long long* error;
  __device__ void operator()(std::uint64_t row) const {
    lengths[row] = 0; if (row == count) return;
    auto span = field_span(nodes, rows[row], field);
    if (!span.valid) return;
    FieldText reader{TextReader{bytes, span.value.begin, span.value.end}};
    reader.text.attribute = field == 0; reader.text.markup = field == 2;
    for (int c = reader.get(); c != -1; c = reader.get()) ++lengths[row];
    if (reader.error) atomicMin(error, static_cast<unsigned long long>(row));
    atomicOr(mask + row / 32, 1u << (row % 32));
  }
};
struct TextWrite {
  std::uint8_t const* bytes; Node const* nodes; std::uint32_t const* rows; std::uint64_t count;
  std::uint32_t field; std::int64_t const* offsets; std::int32_t* narrow; char* chars;
  __device__ void operator()(std::uint64_t row) const {
    if (narrow) narrow[row] = static_cast<std::int32_t>(offsets[row]);
    if (row == count) return;
    auto span = field_span(nodes, rows[row], field); if (!span.valid) return;
    FieldText reader{TextReader{bytes, span.value.begin, span.value.end}};
    reader.text.attribute = field == 0; reader.text.markup = field == 2;
    auto at = offsets[row];
    for (int c = reader.get(); c != -1; c = reader.get()) chars[at++] = static_cast<char>(c);
  }
};
struct NullBits {
  unsigned const* mask; std::uint64_t count;
  __device__ unsigned long long operator()(std::uint64_t word) const {
    auto bits = count - word * 32;
    if (bits > 32) bits = 32;
    auto valid = mask[word] & (bits == 32 ? ~0u : (1u << bits) - 1);
    return bits - __popc(valid);
  }
};
struct ColumnSummary {
  std::int64_t total;
  unsigned long long null_count, failed;
};
struct PendingColumn {
  rmm::device_uvector<std::int64_t> offsets;
  rmm::device_buffer mask;
  PendingColumn(std::uint64_t count, ::cuda::stream_ref stream, rmm::device_async_resource_ref resource)
      : offsets(count + 1, stream, resource),
        mask(::cudf::create_null_mask(count, ::cudf::mask_state::ALL_NULL, stream, resource)) {}
};
__device__ std::int64_t integer(char const* text, std::uint64_t begin, std::uint64_t end, bool narrow) {
  while (begin < end && whitespace(text[begin])) ++begin;
  bool negative = begin < end && text[begin] == '-';
  if (begin < end && (text[begin] == '-' || text[begin] == '+')) ++begin;
  auto limit = narrow ? std::uint64_t{0x7fffffff} : std::uint64_t{0x7fffffffffffffff};
  limit += negative;
  std::uint64_t value{};
  while (begin < end && text[begin] >= '0' && text[begin] <= '9') {
    auto digit = unsigned(text[begin++] - '0');
    value = value > (limit - digit) / 10 ? limit : value * 10 + digit;
  }
  if (!negative) return static_cast<std::int64_t>(value);
  return value == (std::uint64_t{1} << 63) ? ::cuda::std::numeric_limits<std::int64_t>::min() : -static_cast<std::int64_t>(value);
}
__device__ bool word(char const* text, std::uint64_t begin, std::uint64_t end, char const* wanted) {
  while (begin < end && whitespace(text[begin])) ++begin;
  while (end > begin && whitespace(text[end - 1])) --end;
  while (begin < end && *wanted) {
    unsigned c = text[begin++]; if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    if (c != unsigned(*wanted++)) return false;
  }
  return begin == end && !*wanted;
}
struct ScalarConvert {
  char const* text; std::int64_t const* offsets; std::uint32_t type; void* values;
  __device__ void operator()(std::uint64_t row) const {
    auto begin = static_cast<std::uint64_t>(offsets[row]), end = static_cast<std::uint64_t>(offsets[row + 1]);
    if (type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN) {
      static_cast<bool*>(values)[row] = word(text, begin, end, "true") || word(text, begin, end, "yes") || integer(text, begin, end, false) != 0;
    } else if (type == CUGEO_GEOMETRY_CUDF_TYPE_INT32) static_cast<std::int32_t*>(values)[row] = static_cast<std::int32_t>(integer(text, begin, end, true));
    else static_cast<std::int64_t*>(values)[row] = integer(text, begin, end, false);
  }
};
struct WkbCount {
  std::uint8_t const* bytes; Node const* nodes; std::uint32_t const* rows; std::uint64_t count;
  std::uint64_t* lengths; unsigned* mask; unsigned long long* error;
  std::uint8_t* rejected; Work work;
  std::uint8_t* output{}; std::uint64_t const* offsets{};
  __device__ void operator()(std::uint64_t row) const {
    if (row == count) { if (lengths) lengths[row] = 0; return; }
    if (!lengths && rejected[row]) return;
    if (lengths) rejected[row] = 0;
    auto p = rows[row]; auto root = nodes[p].next;
    for (auto j = p + 1; j < nodes[p].next; ++j)
      if (nodes[j].parent == p && geometry(nodes[j].element)) { root = j; break; }
    if (lengths) lengths[row] = 0;
    if (root == nodes[p].next) return;
    auto f = family(nodes, root);
    if (f == 7) { atomicMin(error + 1, (static_cast<unsigned long long>(row) << 1) | 1); return; }
    bool z{}, invalid{}, text_error{};
    work.add(each_coordinate(nodes, root, [&](std::uint32_t j, Element holder) {
      TextReader text{bytes, nodes[j].text.begin, nodes[j].text.end};
      while (text.get() != -1) {}
      text_error = text.error;
      if (!text_error) (void)coordinate_count(bytes, nodes[j].text, z, invalid, holder == Element::point);
      return !text_error;
    }));
    if (text_error) { atomicMin(error + 2, static_cast<unsigned long long>(row) << 1); return; }
    WkbWriter writer{output ? output + offsets[row] : nullptr};
    if (f < 4) primitive(writer, bytes, nodes, root, z);
    else {
      std::uint32_t parts{};
      for (auto j = root + 1; j < nodes[root].next; ++j) if (nodes[j].parent == root && geometry(nodes[j].element)) ++parts;
      writer.header(f, z); writer.word(parts);
      for (auto j = root + 1; j < nodes[root].next; ++j)
        if (nodes[j].parent == root && geometry(nodes[j].element)) primitive(writer, bytes, nodes, j, z);
    }
    if (invalid || writer.error) { rejected[row] = 1; atomicMin(error, static_cast<unsigned long long>(row) << 1); return; }
    if (lengths) lengths[row] = writer.size;
    if (mask) atomicOr(mask + row / 32, 1u << (row % 32));
  }
};
struct RejectionCodes {
  std::uint8_t* conversion;
  std::uint8_t const* wkb;
  __device__ void operator()(std::uint64_t row) const {
    conversion[row] = conversion[row] ? CUGEO_GEOMETRY_CUDF_IO_ERROR :
        wkb && wkb[row] ? CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH : CUGEO_GEOMETRY_CUDF_SUCCESS;
  }
};
}
void validate_xml(std::uint8_t const* bytes, std::uint64_t size, ::cuda::stream_ref stream,
                  rmm::device_async_resource_ref resource) {
  rmm::device_buffer validation{sizeof(unsigned long long), stream, resource};
  require_cuda(cudaMemsetAsync(validation.data(), 255, validation.size(), stream.get()), "KML Unicode status clear");
  each(size, stream, resource, ValidateUtf8{bytes, size, static_cast<unsigned long long*>(validation.data())});
  unsigned long long bad_utf8{};
  download(&bad_utf8, validation.data(), sizeof(bad_utf8), stream);
  if (bad_utf8 != ~0ull) throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "KML invalid XML character at byte " + std::to_string(bad_utf8));
}
Features features(rmm::device_buffer storage, std::uint32_t node_count, std::uint32_t layer, std::uint8_t const* bytes,
                   ::cuda::stream_ref stream, rmm::device_async_resource_ref resource) {
  Features out{std::move(storage), rmm::device_buffer{node_count * sizeof(std::uint32_t), stream, resource}, {}};
  auto* nodes = static_cast<Node const*>(out.nodes.data()); auto* rows = static_cast<std::uint32_t*>(out.rows.data());
  auto begin = thrust::make_counting_iterator(std::uint32_t{});
  auto end = thrust::copy_if(rmm::exec_policy(stream, resource), begin, begin + node_count, rows, Select{nodes, layer});
  out.info.rows = end - rows;
  if (out.info.rows > std::uint64_t(std::numeric_limits<::cudf::size_type>::max() - 1))
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "KML feature rows exceed libcudf extent");
  rmm::device_buffer summary{2 * sizeof(unsigned), stream, resource};
  require_cuda(cudaMemsetAsync(summary.data(), 0, summary.size(), stream.get()), "KML survey clear");
  each(out.info.rows, stream, resource, Observe{bytes, nodes, rows, static_cast<unsigned*>(summary.data()), Work{work_meter}});
  unsigned observed[2]{}; download(observed, summary.data(), sizeof(observed), stream);
  out.info.families = observed[0]; out.info.axes = observed[1] ? observed[1] : CUGEO_GEOMETRY_CUDF_AXES_XY;
  return out;
}
std::vector<std::unique_ptr<::cudf::column>> columns(std::uint8_t const* bytes, Features const& features,
    std::uint64_t first, std::uint64_t count, std::span<ColumnRequest const> requests,
    ::cuda::stream_ref stream, rmm::device_async_resource_ref resource) {
  std::vector<std::unique_ptr<::cudf::column>> result;
  if (requests.empty()) return result;
  result.reserve(requests.size());
  auto nodes = static_cast<Node const*>(features.nodes.data());
  auto rows = static_cast<std::uint32_t const*>(features.rows.data()) + first;
  std::vector<PendingColumn> pending;
  pending.reserve(requests.size());
  std::vector<ColumnSummary> summaries(requests.size());
  rmm::device_uvector<ColumnSummary> device_summaries(requests.size(), stream, resource);
  rmm::device_uvector<std::int64_t> lengths(count + 1, stream, resource);
  std::size_t scratch_bytes{};
  auto nulls = thrust::make_transform_iterator(thrust::make_counting_iterator(std::uint64_t{}), NullBits{nullptr, count});
  auto words = (count + 31) / 32;
  require_cuda(cub::DeviceReduce::Sum(nullptr, scratch_bytes, nulls, &device_summaries.data()->null_count,
      words, stream.get()), "KML null count workspace");
  rmm::device_buffer scratch{scratch_bytes, stream, resource};
  try {
    for (std::size_t i = 0; i < requests.size(); ++i) {
      pending.emplace_back(count, stream, resource);
      auto& state = pending.back();
      auto* summary = device_summaries.data() + i;
      require_cuda(cudaMemsetAsync(&summary->failed, 255, sizeof(summary->failed), stream.get()), "KML text status clear");
      each(count + 1, stream, resource, TextCount{bytes, nodes, rows, count, requests[i].field, lengths.data(),
          static_cast<unsigned*>(state.mask.data()), &summary->failed});
      thrust::exclusive_scan(rmm::exec_policy_nosync(stream, resource), lengths.begin(), lengths.end(), state.offsets.begin());
      require_cuda(cudaGetLastError(), "KML text offsets scan");
      require_cuda(cudaMemcpyAsync(&summary->total, state.offsets.data() + count, sizeof(summary->total),
          cudaMemcpyDeviceToDevice, stream.get()), "KML text extent collect");
      auto counts = thrust::make_transform_iterator(thrust::make_counting_iterator(std::uint64_t{}),
          NullBits{static_cast<unsigned const*>(state.mask.data()), count});
      require_cuda(cub::DeviceReduce::Sum(scratch.data(), scratch_bytes, counts, &summary->null_count,
          words, stream.get()), "KML null count reduction");
    }
    download(summaries.data(), device_summaries.data(), device_summaries.size() * sizeof(ColumnSummary), stream);
    for (std::size_t i = 0; i < requests.size(); ++i) {
      auto const& summary = summaries[i];
      if (summary.failed != ~0ull) throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR,
          "KML invalid scalar XML text at feature " + std::to_string(first + summary.failed));
      if (summary.total < 0) throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "KML text extent overflow");
      auto& offsets = pending[i].offsets;
      auto& mask = pending[i].mask;
      auto total = summary.total;
      auto null_count = static_cast<::cudf::size_type>(summary.null_count);
      auto field = requests[i].field, type = requests[i].type;
      auto child = text_offsets_column(offsets, total, stream, resource);
      auto wide = child.narrow ? offsets.data() : child.column->view().data<std::int64_t>();
      rmm::device_buffer chars{static_cast<std::size_t>(total), stream, resource};
      each(count + 1, stream, resource, TextWrite{bytes, nodes, rows, count, field, wide, child.narrow, static_cast<char*>(chars.data())});
      if (type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT || type == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64) {
        auto text = ::cudf::make_strings_column(count, std::move(child.column), std::move(chars), null_count, std::move(mask));
        if (type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT) { result.push_back(std::move(text)); continue; }
        auto spaces = ::cudf::string_scalar(" \t\r\n", true, stream, resource);
        auto trimmed = ::cudf::strings::strip(::cudf::strings_column_view(text->view()), ::cudf::strings::side_type::BOTH, spaces, stream, resource);
        trimmed->set_null_mask(std::move(*text->release().null_mask), null_count);
        result.push_back(::cudf::strings::to_floats(::cudf::strings_column_view(trimmed->view()), ::cudf::data_type{::cudf::type_id::FLOAT64}, stream, resource));
        continue;
      }
      auto storage = type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN ? ::cudf::type_id::BOOL8 : type == CUGEO_GEOMETRY_CUDF_TYPE_INT32 ? ::cudf::type_id::INT32 : ::cudf::type_id::INT64;
      auto output = ::cudf::make_fixed_width_column(::cudf::data_type{storage}, count, ::cudf::mask_state::UNALLOCATED, stream, resource);
      each(count, stream, resource, ScalarConvert{static_cast<char const*>(chars.data()), wide, type, output->mutable_view().head<void>()});
      output->set_null_mask(std::move(mask), null_count);
      result.push_back(std::move(output));
    }
    return result;
  } catch (...) {
    require_cuda(cudaStreamSynchronize(stream.get()), "KML failed column batch retire");
    throw;
  }
}
Wkb wkb(std::uint8_t const* bytes, Features const& features, std::uint64_t first, std::uint64_t count,
         ::cuda::stream_ref stream, rmm::device_async_resource_ref resource, bool admit) {
  auto nodes = static_cast<Node const*>(features.nodes.data());
  auto rows = static_cast<std::uint32_t const*>(features.rows.data()) + first;
  rmm::device_uvector<std::uint64_t> lengths(count + 1, stream, resource);
  Wkb out{rmm::device_buffer{(count + 1) * 8, stream, resource}, rmm::device_buffer{0, stream, resource},
          ::cudf::create_null_mask(count, ::cudf::mask_state::ALL_NULL, stream, resource),
          rmm::device_buffer{count, stream, resource}};
  rmm::device_buffer error{3 * sizeof(unsigned long long), stream, resource};
  require_cuda(cudaMemsetAsync(error.data(), 255, error.size(), stream.get()), "KML geometry status clear");
  each(count + 1, stream, resource, WkbCount{bytes, nodes, rows, count, lengths.data(),
      static_cast<unsigned*>(out.validity.data()), static_cast<unsigned long long*>(error.data()),
      static_cast<std::uint8_t*>(out.rejected.data()), Work{work_meter}});
  auto offsets = static_cast<std::uint64_t*>(out.offsets.data());
  thrust::exclusive_scan(rmm::exec_policy_nosync(stream, resource), lengths.begin(), lengths.end(), offsets);
  require_cuda(cudaGetLastError(), "KML geometry offsets scan");
  std::uint64_t total{}; unsigned long long failures[3]{};
  require_cuda(cudaMemcpyAsync(&total, offsets + count, 8, cudaMemcpyDeviceToHost, stream.get()), "KML geometry size download");
  download(failures, error.data(), sizeof(failures), stream);
  if (failures[2] != ~0ull) throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR,
      "KML invalid coordinate XML text at feature " + std::to_string(first + (failures[2] >> 1)));
  auto failed = admit ? failures[1] : std::min(failures[0], failures[1]);
  if (failed != ~0ull) throw StatusError(failed & 1 ? CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE : CUGEO_GEOMETRY_CUDF_IO_ERROR,
      "KML geometry at feature " + std::to_string(first + (failed >> 1)) + (failed & 1 ? " requires unsupported collection or geometry capability" : " has invalid coordinates"));
  out.chars = rmm::device_buffer{total, stream, resource};
  each(count, stream, resource, WkbCount{bytes, nodes, rows, count, nullptr, nullptr,
      static_cast<unsigned long long*>(error.data()), static_cast<std::uint8_t*>(out.rejected.data()), Work{},
      static_cast<std::uint8_t*>(out.chars.data()), offsets});
  return out;
}
void rejection_codes(rmm::device_buffer& conversion, std::uint8_t const* wkb,
                     ::cuda::stream_ref stream, rmm::device_async_resource_ref resource) {
  each(conversion.size(), stream, resource,
       RejectionCodes{static_cast<std::uint8_t*>(conversion.data()), wkb});
}
}

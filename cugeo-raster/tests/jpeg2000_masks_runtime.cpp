// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// On-demand public C++ source/codec/mask qualification against GDAL fixtures.
#include <cugeo/raster/jpeg2000.hpp>
#include <cugeo/raster/dataset.hpp>
#include <cuda.h>
#include <cuda_runtime.h>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace jp2 = cugeo::raster::io::jpeg2000;

static void require(bool condition, const char *message) {
  if (!condition) throw std::runtime_error(message);
}

static void checked(cudaError_t status) {
  require(status == cudaSuccess, cudaGetErrorString(status));
}

struct Buffer {
  explicit Buffer(size_t size) : bytes(size) { checked(cudaMalloc(&data, bytes)); }
  ~Buffer() { if (data != nullptr && cudaFree(data) != cudaSuccess) std::abort(); }
  void *data = nullptr;
  size_t bytes;
};

static std::vector<unsigned char> load(const std::string &path, size_t bytes) {
  std::ifstream file(path, std::ios::binary);
  require(file.good(), "independent GDAL fixture is required");
  std::vector<unsigned char> result((std::istreambuf_iterator<char>(file)), {});
  require(result.size() == bytes, "independent GDAL fixture extent");
  return result;
}

static cugeo_raster_native_raster_v1 view(void *pointer, size_t bytes,
                                         size_t width, size_t height, size_t bands,
                                         size_t row, size_t pixel, size_t band) {
  cugeo_raster_native_raster_v1 value{};
  value.abi_size = sizeof(value);
  value.sample_type = CUGEO_RASTER_SAMPLE_UINT8;
  value.residency = CUGEO_RASTER_RESIDENCY_CUDA_DEVICE;
  value.data = pointer; value.extent_bytes = bytes;
  value.width = width; value.height = height; value.bands = bands;
  value.row_stride_bytes = row; value.pixel_stride_bytes = pixel;
  value.band_stride_bytes = band;
  return value;
}

static void qualify(const std::string &name, bool cropped, uintptr_t context,
                    uintptr_t stream) {
  const std::string base = "tests/data/jpeg2000_masks/" + name;
  auto source = jp2::source::open(base + ".jp2");
  const auto cold_records = source.record_cost();
  require(cold_records.source_identity == 0 && cold_records.source_payload_bytes == 0,
          "source query must not materialize a compressed snapshot");
  const auto info = source.image_info();
  require(info.dtype == CUGEO_RASTER_UINT8 && info.components == 3,
          "fixture sample schema");
  const size_t x = cropped ? 3 : 0, y = cropped ? 2 : 0;
  const size_t width = cropped ? 11 : info.width, height = cropped ? 7 : info.height;
  cugeo_raster_read_geometry_request geometry{};
  geometry.abi_size = sizeof(geometry);
  geometry.image_width = info.width; geometry.image_height = info.height;
  geometry.window[0] = x; geometry.window[1] = y;
  geometry.window[2] = width; geometry.window[3] = height;
  const std::array<size_t, 3> bands{2, 0, 2};
  std::array<cugeo_raster_mask_sample_spec, 3> specs{};
  for (size_t i = 0; i < bands.size(); ++i) {
    const auto fact = source.mask_source(bands[i]);
    require(fact.mask_flags == (name == "native_nodata" ? 8U : 1U), "native mask flags");
    specs[i] = source.mask_sample_spec(geometry, bands[i]);
  }
  const auto roi = specs[0].grid.source_window;
  const auto coverage = source.coverage_sample_spec(geometry);
  require(coverage.source.mask_flags == 0 && coverage.source.has_nodata == 0,
          "geometric coverage must not claim source validity");
  require(specs[0].grid.has_source != 0, "required native decode ROI");
  auto decoded = std::make_shared<Buffer>(roi.width * roi.height * info.components);
  const size_t row_stride = width * 2 + 3, plane_stride = row_stride * height + 5;
  auto output = std::make_shared<Buffer>(plane_stride * bands.size());
  auto combined = std::make_shared<Buffer>(row_stride * height);
  auto finished = std::make_shared<Buffer>(plane_stride * bands.size());
  const auto selected_stream = reinterpret_cast<cudaStream_t>(stream);
  checked(cudaMemsetAsync(output->data, 93, output->bytes, selected_stream));
  checked(cudaMemsetAsync(combined->data, 93, combined->bytes, selected_stream));
  checked(cudaMemsetAsync(finished->data, 93, finished->bytes, selected_stream));
  auto mask_view = view(output->data, output->bytes, width, height, bands.size(),
                        row_stride, 2, plane_stride);
  cugeo_raster_mask_cuda_options options{};
  options.abi_size = sizeof(options); options.context = context; options.stream = stream;
  options.memory_budget_bytes = 64U << 20;
  options.retained_device_bytes = decoded->bytes + output->bytes + combined->bytes + finished->bytes;
  source.admit_masks_cuda(geometry, bands.size(), false, mask_view, options);
  auto invalid = mask_view; invalid.width -= 1;
  bool rejected = false;
  try { source.admit_masks_cuda(geometry, bands.size(), false, invalid, options); }
  catch (const cugeo::raster::error &error) {
    rejected = error.code() == cugeo::raster::error_code::invalid_argument;
  }
  require(rejected, "invalid mask output must fail before codec submission");
  jp2::prepare_options preparation(cugeo::raster::cuda_context_ref(context),
                                   cugeo::raster::cuda_stream_ref(stream), 1U << 20);
  auto decoder = jp2::prepared::create(source, preparation);
  const auto records = decoder.record_cost(source);
  const auto source_records = source.record_cost();
  require(source_records.source_identity == records.source_identity &&
          source_records.source_payload_bytes == records.source_payload_bytes &&
          source_records.prepared_payload_bytes == 0 && source_records.execution_payload_bytes == 0,
          "source query must report the retained native snapshot without lane records");
  require(records.source_identity != 0 && records.source_payload_bytes != 0 &&
          records.prepared_payload_bytes != 0 && records.execution_payload_bytes != 0 &&
          records.plan_identity == 0 && records.plan_payload_bytes == 0 &&
          records.sampling_plan_identity == 0 && records.sampling_plan_payload_bytes == 0,
          "direct native record-cost scope");
  const jp2::selection selected(0, cugeo::raster::window(roi.x, roi.y, roi.width, roi.height));
  {
    auto other = jp2::source::open(base + ".jp2");
    auto other_decoder = jp2::prepared::create(other, preparation);
    bool source_rejected = false, records_rejected = false;
    try { (void)decoder.mask_sample_spec(other, selected, 0); }
    catch (const cugeo::raster::error &error) {
      source_rejected = error.code() == cugeo::raster::error_code::invalid_argument;
    }
    try { (void)decoder.record_cost(other); }
    catch (const cugeo::raster::error &error) {
      records_rejected = error.code() == cugeo::raster::error_code::invalid_argument;
    }
    require(source_rejected && records_rejected,
            "identical path and dimensions do not identify a retained source snapshot");
  }
  for (size_t i = 0; i < bands.size(); ++i) {
    specs[i] = decoder.mask_sample_spec(source, selected, bands[i]);
  }
  cugeo_raster_raster raw{};
  raw.abi_size = sizeof(raw); raw.dtype = CUGEO_RASTER_UINT8;
  raw.data = decoded->data; raw.extent_bytes = decoded->bytes;
  raw.width = roi.width; raw.height = roi.height; raw.bands = info.components;
  raw.row_stride_bytes = roi.width * info.components;
  raw.pixel_stride_bytes = info.components; raw.band_stride_bytes = 1;
  cugeo::raster::resource_lease raw_lease;
  raw_lease.retain(decoded);
  auto pixels = decoder.enqueue(selected, raw,
      cugeo::raster::cuda_stream_ref(stream), true, std::move(raw_lease));
  require(pixels.has_value(), "real codec submission");
  source.close(); decoder.close();
  const auto decoded_view = view(decoded->data, decoded->bytes, roi.width, roi.height,
                                  info.components, raw.row_stride_bytes, 3, 1);
  std::vector<cugeo::raster::mask_cuda_execution> work;
  for (size_t i = 0; i < bands.size(); ++i) {
    auto plane = view(static_cast<unsigned char *>(output->data) + i * plane_stride,
                      output->bytes - i * plane_stride, width, height, 1,
                      row_stride, 2, 1);
    cugeo::raster::resource_lease lease;
    lease.retain(decoded); lease.retain(output);
    work.push_back(cugeo::raster::mask_cuda_execution::sample(
        specs[i], specs[i].source.kind == CUGEO_RASTER_MASK_NODATA ? &decoded_view : nullptr,
        plane, options, std::move(lease)));
  }
  auto union_view = view(combined->data, combined->bytes, width, height, 1, row_stride, 2, 1);
  cugeo::raster::resource_lease union_lease;
  union_lease.retain(output); union_lease.retain(combined);
  auto any = cugeo::raster::mask_cuda_execution::any_valid(
      mask_view, union_view, options, std::move(union_lease));
  const std::array<uint32_t, 3> selected_bands{3, 1, 3};
  const double fill = 7;
  cugeo_raster_mask_pixel_finish_spec finish_spec{};
  finish_spec.abi_size = sizeof(finish_spec); finish_spec.mode = 1;
  finish_spec.indexes = selected_bands.data(); finish_spec.index_count = selected_bands.size();
  finish_spec.fills = &fill; finish_spec.fill_count = 1;
  const auto finish_view = view(finished->data, finished->bytes, width, height,
                                bands.size(), row_stride, 2, plane_stride);
  cugeo::raster::resource_lease finish_lease;
  finish_lease.retain(decoded); finish_lease.retain(output); finish_lease.retain(finished);
  auto finishing = cugeo::raster::mask_cuda_execution::finish_pixels(
      finish_spec, decoded_view, &mask_view, nullptr, finish_view, options,
      std::move(finish_lease));
  const auto output_address = output->data, combined_address = combined->data;
  const auto decoded_address = decoded->data;
  const auto finished_address = finished->data;
  const size_t output_bytes = output->bytes, combined_bytes = combined->bytes;
  const size_t decoded_bytes = decoded->bytes;
  const size_t finished_bytes = finished->bytes;
  std::weak_ptr<Buffer> decoded_alive = decoded, output_alive = output, combined_alive = combined;
  std::weak_ptr<Buffer> finished_alive = finished;
  decoded.reset(); output.reset(); combined.reset(); finished.reset();
  require(!decoded_alive.expired() && !output_alive.expired() && !combined_alive.expired() && !finished_alive.expired(),
          "pending executions retain all caller backing allocations");
  any.wait();
  finishing.wait();
  std::vector<unsigned char> actual(output_bytes), union_actual(combined_bytes), raw_actual(decoded_bytes);
  std::vector<unsigned char> finished_actual(finished_bytes), finished_expected(finished_bytes, 93);
  checked(cudaMemcpy(actual.data(), output_address, actual.size(), cudaMemcpyDeviceToHost));
  checked(cudaMemcpy(union_actual.data(), combined_address, union_actual.size(), cudaMemcpyDeviceToHost));
  checked(cudaMemcpy(raw_actual.data(), decoded_address, raw_actual.size(), cudaMemcpyDeviceToHost));
  checked(cudaMemcpy(finished_actual.data(), finished_address, finished_actual.size(), cudaMemcpyDeviceToHost));
  const auto expected_pixels = load(base + ".pixels.bip", info.width * info.height * info.components);
  const auto expected_masks = load(base + ".masks.chw", info.width * info.height * info.components);
  for (size_t r = 0; r < roi.height; ++r) for (size_t c = 0; c < roi.width; ++c)
    for (size_t b = 0; b < info.components; ++b)
      require(raw_actual[(r * roi.width + c) * info.components + b] ==
              expected_pixels[((r + roi.y) * info.width + c + roi.x) * info.components + b],
              "original source pixels differ from independent GDAL decode");
  for (size_t r = 0; r < height; ++r) for (size_t c = 0; c < width; ++c) {
    bool valid = false;
    for (size_t b = 0; b < bands.size(); ++b) {
      const auto expected = expected_masks[(bands[b] * info.height + y + r) * info.width + x + c];
      require(actual[b * plane_stride + r * row_stride + c * 2] == expected,
              "selected mask differs from independent GDAL source mask");
      const auto original = expected_pixels[((y + r) * info.width + x + c) * info.components + bands[b]];
      finished_expected[b * plane_stride + r * row_stride + c * 2] = expected == 0 ? 7 : original;
      valid = valid || expected != 0;
    }
    require(union_actual[r * row_stride + c * 2] == (valid ? 255 : 0),
            "dataset validity must combine selected masks after sampling");
  }
  require(finished_actual == finished_expected,
          "finished selected pixels and padding differ from original samples and independent masks");
  finishing.close();
  any.close();
  for (auto &execution : work) { execution.wait(); execution.close(); }
  pixels->wait(); pixels->close();
  require(decoded_alive.expired() && output_alive.expired() && combined_alive.expired() && finished_alive.expired(),
          "completed owners release all caller backing allocations");
}

static void qualify_destination_window(uintptr_t context, uintptr_t stream) {
  auto source = jp2::source::open("tests/data/jpeg2000_masks/native_nodata.jp2");
  jp2::prepare_options decoder_options(cugeo::raster::cuda_context_ref(context),
                                      cugeo::raster::cuda_stream_ref(stream), 1U << 20);
  cugeo_raster_jpeg2000_window_options options{};
  options.abi_size = sizeof(options);
  options.decoder = decoder_options.native();
  options.interpolation = CUGEO_RASTER_NEAREST;
  options.geometry.abi_size = sizeof(options.geometry);
  options.geometry.image_width = 32; options.geometry.image_height = 16;
  options.geometry.window[2] = 32; options.geometry.window[3] = 16;
  options.geometry.output_width = 31; options.geometry.output_height = 16;
  cugeo_raster_window window{};
  window.abi_size = sizeof(window);
  window.x = 9; window.y = 4; window.width = 10; window.height = 7;
  auto refusal_options = options;
  refusal_options.decoder.max_compressed_bytes = 1;
  for (bool stale_size : {false, true}) {
    auto bad = window;
    if (stale_size) bad.abi_size = sizeof(bad) - 1;
    else bad.reserved = 1;
    jp2::affine_prepare_receipt receipt{};
    receipt.abi_size = sizeof(receipt);
    auto *handle = reinterpret_cast<cugeo_raster_jpeg2000_affine_prepared *>(uintptr_t{1});
    cugeo_raster_error error{}; error.abi_size = sizeof(error);
    const auto code = cugeo_raster_jpeg2000_window_prepare_device(source.native_handle(),
        &refusal_options, &bad, &handle, &receipt, &error);
    require(code == CUGEO_RASTER_INVALID_ARGUMENT && handle == nullptr &&
            receipt.decode_required == 0 && receipt.destination_window.width == 0,
            "invalid destination-window schema clears outputs before codec preparation");
    require(source.record_cost().source_identity == 0,
            "invalid window does not populate source snapshot");
  }
  jp2::affine_prepare_receipt stale{};
  std::memset(&stale, 93, sizeof(stale));
  stale.abi_size = static_cast<uint32_t>(sizeof(stale) - sizeof(window));
  const auto saved = stale;
  auto *stale_handle = reinterpret_cast<cugeo_raster_jpeg2000_affine_prepared *>(uintptr_t{1});
  cugeo_raster_error stale_error{}; stale_error.abi_size = sizeof(stale_error);
  require(cugeo_raster_jpeg2000_window_prepare_device(source.native_handle(), &refusal_options,
      &window, &stale_handle, &stale, &stale_error) == CUGEO_RASTER_INVALID_ARGUMENT &&
      stale_handle == nullptr && std::memcmp(&stale, &saved, sizeof(stale)) == 0,
      "stale receipt layout refuses without overwriting its payload");
  jp2::affine_prepare_receipt prepared_receipt{};
  auto prepared = jp2::affine_prepared::create_window(source, options, &prepared_receipt, &window);
  window.x = 0;
  require(prepared_receipt.destination_window.x == 9 &&
          prepared.receipt().destination_window.y == 4 &&
          prepared_receipt.destination_window.width == 10 &&
          prepared_receipt.destination_window.height == 7,
          "preparation copies the actual global destination rectangle");
  require(prepared_receipt.sampling.geometry.output_width == 31 &&
          prepared_receipt.sampling.geometry.output_height == 16,
          "local output must retain original global normalized geometry");
  const auto spec = prepared.mask_sample_spec(source, 0);
  require(spec.sampling.destination_origin[0] == 9 &&
          spec.sampling.destination_origin[1] == 4 &&
          spec.sampling.output_width == 10 && spec.sampling.output_height == 7,
          "native mask projection retains global origin and local extent");
  auto decoded = std::make_shared<Buffer>(prepared_receipt.scratch.extent_bytes);
  auto sampled = std::make_shared<Buffer>(57 * 7 + 13);
  auto status = std::make_shared<Buffer>(10 * 7 + 5);
  auto mask = std::make_shared<Buffer>(23 * 7 + 5);
  for (const auto &buffer : {decoded, sampled, status, mask})
    checked(cudaMemsetAsync(buffer->data, 93, buffer->bytes, reinterpret_cast<cudaStream_t>(stream)));
  cugeo_raster_decode_sampling_io io{};
  io.abi_size = sizeof(io);
  io.decode_scratch = prepared_receipt.scratch;
  io.decode_scratch.data = decoded->data;
  io.destination = prepared_receipt.scratch;
  io.destination.data = sampled->data; io.destination.extent_bytes = sampled->bytes;
  io.destination.width = 10; io.destination.height = 7;
  io.destination.row_stride_bytes = 57; io.destination.pixel_stride_bytes = 5;
  io.destination.band_stride_bytes = 1;
  io.status = static_cast<uint8_t *>(status->data); io.status_bytes = status->bytes;
  cugeo::raster::resource_lease decode_lease;
  decode_lease.retain(decoded); decode_lease.retain(sampled); decode_lease.retain(status);
  auto execution = prepared.enqueue(io, cugeo::raster::cuda_stream_ref(stream), true, std::move(decode_lease));
  require(execution.has_value(), "required destination-window decode");
  auto raw = view(decoded->data, decoded->bytes, io.decode_scratch.width, io.decode_scratch.height,
                  1, io.decode_scratch.row_stride_bytes, io.decode_scratch.pixel_stride_bytes, 1);
  auto mask_view = view(mask->data, mask->bytes, 10, 7, 1, 23, 2, 1);
  cugeo_raster_mask_cuda_options mask_options{};
  mask_options.abi_size = sizeof(mask_options);
  mask_options.context = context; mask_options.stream = stream;
  mask_options.memory_budget_bytes = 1U << 25;
  mask_options.retained_device_bytes = decoded->bytes + sampled->bytes + status->bytes + mask->bytes;
  cugeo::raster::resource_lease mask_lease;
  mask_lease.retain(decoded); mask_lease.retain(mask);
  auto mask_execution = cugeo::raster::mask_cuda_execution::sample(
      spec, &raw, mask_view, mask_options, std::move(mask_lease));
  prepared.close(); source.close();
  const auto sampled_address = sampled->data, mask_address = mask->data;
  const auto sampled_bytes = sampled->bytes, mask_bytes = mask->bytes;
  const std::weak_ptr<Buffer> sampled_alive = sampled, mask_alive = mask;
  decoded.reset(); sampled.reset(); status.reset(); mask.reset();
  require(!sampled_alive.expired() && !mask_alive.expired(),
          "window operations retain released caller arrays");
  mask_execution.wait();
  const auto receipt = execution->wait();
  require(receipt.destination_window.x == 9 && receipt.destination_window.y == 4 &&
          receipt.destination_window.width == 10 && receipt.destination_window.height == 7 &&
          receipt.sampling.geometry.output_width == 31,
          "execution reports actual local extent and original global geometry");
  std::vector<unsigned char> actual(sampled_bytes), actual_mask(mask_bytes);
  checked(cudaMemcpy(actual.data(), sampled_address, actual.size(), cudaMemcpyDeviceToHost));
  checked(cudaMemcpy(actual_mask.data(), mask_address, actual_mask.size(), cudaMemcpyDeviceToHost));
  const auto original = load("tests/data/jpeg2000_masks/native_nodata.pixels.bip", 32 * 16 * 3);
  const auto original_masks = load("tests/data/jpeg2000_masks/native_nodata.masks.chw", 32 * 16 * 3);
  std::vector<unsigned char> wanted(sampled_bytes, 93), wanted_mask(mask_bytes, 93);
  for (size_t row = 0; row < 7; ++row) for (size_t col = 0; col < 10; ++col) {
    const auto x = static_cast<size_t>(std::floor((static_cast<double>(9 + col) + 0.5) * (32.0 / 31.0)));
    const auto y = 4 + row;
    for (size_t band = 0; band < 3; ++band)
      wanted[row * 57 + col * 5 + band] = original[(y * 32 + x) * 3 + band];
    wanted_mask[row * 23 + col * 2] = original_masks[y * 32 + x];
  }
  require(actual == wanted && actual_mask == wanted_mask,
          "native destination-window samples, masks and complete canaries match independent GDAL bytes");
  mask_execution.close(); execution->close();
  require(sampled_alive.expired() && mask_alive.expired(),
          "completed window operations release caller arrays");
}

int main() {
  try {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
      std::cout << "SKIP public JPEG2000 C++ masks require a CUDA device\n";
      return 77;
    }
    checked(cudaSetDevice(0));
    CUcontext context = nullptr;
    require(cuCtxGetCurrent(&context) == CUDA_SUCCESS && context, "current CUDA context");
    cudaStream_t stream = nullptr;
    checked(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    size_t cases = 0;
    for (uintptr_t selected : {uintptr_t{0}, uintptr_t{2}, reinterpret_cast<uintptr_t>(stream)})
      for (const char *name : {"allvalid_u8", "native_nodata", "gml_grid"})
        for (bool cropped : {false, true}) {
          qualify(name, cropped, reinterpret_cast<uintptr_t>(context), selected);
          ++cases;
        }
    size_t window_cases = 0;
    for (uintptr_t selected : {uintptr_t{0}, uintptr_t{1}, uintptr_t{2}, reinterpret_cast<uintptr_t>(stream)}) {
      qualify_destination_window(reinterpret_cast<uintptr_t>(context), selected);
      ++window_cases;
    }
    std::cout << "PASS C++ native destination windows: " << window_cases << " stream rows\n";
    checked(cudaStreamDestroy(stream));
    std::cout << "PASS public C++ JP2 codec/masks: " << cases << " source/ROI/stream rows, original and filled selected pixels, padded masks, OR, preflight and early caller/source/decoder release\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

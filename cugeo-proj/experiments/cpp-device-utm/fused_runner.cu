// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/proj/cuda_driver.hpp>
#include <cugeo/proj/experimental/device/transform.cuh>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace device = cugeo::proj::experimental::device_v1;

#ifndef CUGEO_PROJ_EXPERIMENT_CUDA_COMPILER
#define CUGEO_PROJ_EXPERIMENT_CUDA_COMPILER "unrecorded"
#endif
#ifndef CUGEO_PROJ_EXPERIMENT_CUDA_TOOLKIT
#define CUGEO_PROJ_EXPERIMENT_CUDA_TOOLKIT "unrecorded"
#endif
#ifndef CUGEO_PROJ_EXPERIMENT_CUDA_ARCH
#define CUGEO_PROJ_EXPERIMENT_CUDA_ARCH "unrecorded"
#endif
#ifndef CUGEO_PROJ_EXPERIMENT_CUDA_FLAGS
#define CUGEO_PROJ_EXPERIMENT_CUDA_FLAGS "unrecorded"
#endif

namespace {

struct packed_result final {
  float x;
  float y;
  std::uint8_t status;
};

void check(cudaError_t value, const char* operation) {
  if (value != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(value));
  }
}

template <typename T>
class device_allocation final {
 public:
  explicit device_allocation(std::size_t count) : count_(count) {
    if (count != 0) {
      check(cudaMalloc(&data_, count * sizeof(T)), "cudaMalloc");
    }
  }
  ~device_allocation() { cudaFree(data_); }
  device_allocation(const device_allocation&) = delete;
  device_allocation& operator=(const device_allocation&) = delete;
  [[nodiscard]] T* get() const noexcept { return data_; }
  [[nodiscard]] std::size_t bytes() const noexcept { return count_ * sizeof(T); }

 private:
  T* data_ = nullptr;
  std::size_t count_ = 0;
};

class stream_owner final {
 public:
  stream_owner() { check(cudaStreamCreateWithFlags(&value_, cudaStreamNonBlocking),
                         "cudaStreamCreateWithFlags"); }
  ~stream_owner() { cudaStreamDestroy(value_); }
  [[nodiscard]] cudaStream_t get() const noexcept { return value_; }

 private:
  cudaStream_t value_ = nullptr;
};

class event_owner final {
 public:
  event_owner() { check(cudaEventCreate(&value_), "cudaEventCreate"); }
  ~event_owner() { cudaEventDestroy(value_); }
  [[nodiscard]] cudaEvent_t get() const noexcept { return value_; }

 private:
  cudaEvent_t value_ = nullptr;
};

template <typename T>
std::vector<T> read_exact(const std::string& path, std::size_t count) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input) throw std::runtime_error("cannot open input file: " + path);
  const auto expected = count * sizeof(T);
  if (input.tellg() != static_cast<std::streamoff>(expected)) {
    throw std::runtime_error("input file has the wrong byte count: " + path);
  }
  input.seekg(0);
  std::vector<T> result(count);
  input.read(reinterpret_cast<char*>(result.data()),
             static_cast<std::streamsize>(expected));
  if (!input) throw std::runtime_error("cannot read input file: " + path);
  return result;
}

template <typename T>
void write_all(const std::string& path, const std::vector<T>& values) {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  if (!output) throw std::runtime_error("cannot open output file: " + path);
  output.write(reinterpret_cast<const char*>(values.data()),
               static_cast<std::streamsize>(values.size() * sizeof(T)));
  if (!output) throw std::runtime_error("cannot write output file: " + path);
}

__global__ void pack_kernel(const double* x, const double* y,
                            const std::uint8_t* status, float origin_x,
                            float origin_y, packed_result* output,
                            std::size_t count) {
  const auto row = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= count) return;
  const auto row_status = status[row];
  output[row].status = row_status;
  if (row_status == CUGEO_PROJ_ROW_OK) {
    output[row].x = static_cast<float>(x[row] - static_cast<double>(origin_x));
    output[row].y = static_cast<float>(y[row] - static_cast<double>(origin_y));
  } else {
    output[row].x = NAN;
    output[row].y = NAN;
  }
}

template <device::direction Direction>
__global__ void fused_kernel(device::utm_plan<Direction> plan, const double* x,
                             const double* y, float origin_x, float origin_y,
                             packed_result* output, std::size_t count) {
  const auto row = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= count) return;
  const auto transformed = device::transform(plan, {x[row], y[row]});
  output[row].status = static_cast<std::uint8_t>(transformed.status);
  if (transformed.status == device::row_status::ok) {
    output[row].x = static_cast<float>(
        transformed.coordinate.x - static_cast<double>(origin_x));
    output[row].y = static_cast<float>(
        transformed.coordinate.y - static_cast<double>(origin_y));
  } else {
    output[row].x = NAN;
    output[row].y = NAN;
  }
}

float elapsed(cudaEvent_t start, cudaEvent_t stop) {
  float milliseconds = 0.0F;
  check(cudaEventElapsedTime(&milliseconds, start, stop),
        "cudaEventElapsedTime");
  return milliseconds;
}

std::string identity_hex(const std::uint8_t* identity) {
  std::ostringstream output;
  output << std::hex << std::setfill('0');
  for (std::size_t index = 0; index < 32; ++index) {
    output << std::setw(2) << static_cast<unsigned>(identity[index]);
  }
  return output.str();
}

std::string json_escape(std::string_view value) {
  std::string result;
  for (const char character : value) {
    if (character == '\\' || character == '"') result.push_back('\\');
    if (character == '\n') {
      result += "\\n";
    } else {
      result.push_back(character);
    }
  }
  return result;
}

template <device::direction Direction>
int run(int zone, bool south, std::size_t count, const std::string& input_x_path,
        const std::string& input_y_path, const std::string& output_x_path,
        const std::string& output_y_path, const std::string& output_status_path,
        float origin_x, float origin_y) {
  const auto input_x = read_exact<double>(input_x_path, count);
  const auto input_y = read_exact<double>(input_y_path, count);
  const auto target_epsg = static_cast<std::uint32_t>((south ? 32700 : 32600) + zone);
  auto selected = Direction == device::direction::forward
                      ? cugeo::proj::plan::from_epsg(4326, target_epsg)
                      : cugeo::proj::plan::from_epsg(target_epsg, 4326);
  const auto direct_plan = device::utm_plan<Direction>::from(selected.ref());

  CUcontext context = nullptr;
  if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || context == nullptr) {
    throw std::runtime_error("CUDA did not provide a current context");
  }
  auto prepared = selected.prepare(cugeo::proj::context_ref(context));
  auto workspace = prepared.make_workspace(count);
  stream_owner stream;
  event_owner start;
  event_owner stop;

  device_allocation<double> d_input_x(count);
  device_allocation<double> d_input_y(count);
  device_allocation<double> d_projected_x(count);
  device_allocation<double> d_projected_y(count);
  device_allocation<std::uint8_t> d_status(count);
  device_allocation<packed_result> d_bulk(count);
  device_allocation<packed_result> d_fused(count);
  check(cudaMemcpyAsync(d_input_x.get(), input_x.data(), d_input_x.bytes(),
                        cudaMemcpyHostToDevice, stream.get()),
        "cudaMemcpyAsync(input x)");
  check(cudaMemcpyAsync(d_input_y.get(), input_y.data(), d_input_y.bytes(),
                        cudaMemcpyHostToDevice, stream.get()),
        "cudaMemcpyAsync(input y)");
  check(cudaStreamSynchronize(stream.get()), "cudaStreamSynchronize(inputs)");

  const cugeo::proj::device_transform_io io{
      cugeo::proj::device_input_buffer(d_input_x.get(), d_input_x.bytes(), 0,
                                   sizeof(double), count),
      cugeo::proj::device_input_buffer(d_input_y.get(), d_input_y.bytes(), 0,
                                   sizeof(double), count),
      cugeo::proj::device_output_buffer(d_projected_x.get(), d_projected_x.bytes(), 0,
                                    sizeof(double), count),
      cugeo::proj::device_output_buffer(d_projected_y.get(), d_projected_y.bytes(), 0,
                                    sizeof(double), count),
      {}, {},
      cugeo::proj::status_buffer(
          reinterpret_cast<cugeo::proj::row_status*>(d_status.get()), d_status.bytes(),
          0, sizeof(std::uint8_t), count),
      {}};

  const auto blocks = static_cast<unsigned>((count + 255) / 256);
  auto run_bulk = [&] {
    check(cudaEventRecord(start.get(), stream.get()), "cudaEventRecord(bulk start)");
    auto execution = prepared.enqueue(
        workspace, io,
        cugeo::proj::stream_ref(reinterpret_cast<CUstream>(stream.get())));
    if (count != 0) {
      pack_kernel<<<blocks, 256, 0, stream.get()>>>(
          d_projected_x.get(), d_projected_y.get(), d_status.get(), origin_x,
          origin_y, d_bulk.get(), count);
      check(cudaGetLastError(), "bulk pack launch");
    }
    check(cudaEventRecord(stop.get(), stream.get()), "cudaEventRecord(bulk stop)");
    check(cudaEventSynchronize(stop.get()), "cudaEventSynchronize(bulk)");
    execution.wait();
    return elapsed(start.get(), stop.get());
  };
  auto run_fused = [&] {
    check(cudaEventRecord(start.get(), stream.get()), "cudaEventRecord(fused start)");
    if (count != 0) {
      fused_kernel<<<blocks, 256, 0, stream.get()>>>(
          direct_plan, d_input_x.get(), d_input_y.get(), origin_x, origin_y,
          d_fused.get(), count);
      check(cudaGetLastError(), "fused transform launch");
    }
    check(cudaEventRecord(stop.get(), stream.get()), "cudaEventRecord(fused stop)");
    check(cudaEventSynchronize(stop.get()), "cudaEventSynchronize(fused)");
    return elapsed(start.get(), stop.get());
  };

  constexpr std::array<const char*, 4> phases{
      "first_call", "warmup", "canonical", "canonical"};
  std::array<float, 4> bulk_times{};
  std::array<float, 4> fused_times{};
  for (std::size_t index = 0; index < phases.size(); ++index) {
    if (index % 2 == 0) {
      bulk_times[index] = run_bulk();
      fused_times[index] = run_fused();
    } else {
      fused_times[index] = run_fused();
      bulk_times[index] = run_bulk();
    }
  }

  std::vector<packed_result> bulk(count);
  std::vector<packed_result> fused(count);
  check(cudaMemcpy(bulk.data(), d_bulk.get(), d_bulk.bytes(), cudaMemcpyDeviceToHost),
        "cudaMemcpy(bulk output)");
  check(cudaMemcpy(fused.data(), d_fused.get(), d_fused.bytes(),
                   cudaMemcpyDeviceToHost),
        "cudaMemcpy(fused output)");
  for (std::size_t row = 0; row < count; ++row) {
    if (bulk[row].status != fused[row].status) {
      throw std::runtime_error("bulk and fused status differ at row " +
                               std::to_string(row));
    }
    if (bulk[row].status == CUGEO_PROJ_ROW_OK) {
      if (std::bit_cast<std::uint32_t>(bulk[row].x) !=
              std::bit_cast<std::uint32_t>(fused[row].x) ||
          std::bit_cast<std::uint32_t>(bulk[row].y) !=
              std::bit_cast<std::uint32_t>(fused[row].y)) {
        throw std::runtime_error("bulk and fused packed output differ at row " +
                                 std::to_string(row));
      }
    } else if (!std::isnan(bulk[row].x) || !std::isnan(bulk[row].y) ||
               !std::isnan(fused[row].x) || !std::isnan(fused[row].y)) {
      throw std::runtime_error("failed bulk or fused row is not NaN");
    }
  }

  std::vector<float> output_x(count);
  std::vector<float> output_y(count);
  std::vector<std::uint8_t> output_status(count);
  for (std::size_t row = 0; row < count; ++row) {
    output_x[row] = fused[row].x;
    output_y[row] = fused[row].y;
    output_status[row] = fused[row].status;
  }
  write_all(output_x_path, output_x);
  write_all(output_y_path, output_y);
  write_all(output_status_path, output_status);

  cudaDeviceProp properties{};
  int ordinal = 0;
  check(cudaGetDevice(&ordinal), "cudaGetDevice");
  check(cudaGetDeviceProperties(&properties, ordinal), "cudaGetDeviceProperties");
  int driver = 0;
  int runtime = 0;
  check(cudaDriverGetVersion(&driver), "cudaDriverGetVersion");
  check(cudaRuntimeGetVersion(&runtime), "cudaRuntimeGetVersion");

  std::cout << "{\"status\":\"ok\",\"device_api_version\":"
            << CUGEO_PROJ_DEVICE_UTM_API_VERSION << ",\"descriptor_identity\":\""
            << identity_hex(direct_plan.descriptor().identity_sha256)
            << "\",\"build\":{\"compiler\":\""
            << json_escape(CUGEO_PROJ_EXPERIMENT_CUDA_COMPILER)
            << "\",\"toolkit\":\""
            << json_escape(CUGEO_PROJ_EXPERIMENT_CUDA_TOOLKIT)
            << "\",\"architecture\":\""
            << json_escape(CUGEO_PROJ_EXPERIMENT_CUDA_ARCH)
            << "\",\"flags\":\"" << json_escape(CUGEO_PROJ_EXPERIMENT_CUDA_FLAGS)
            << "\"}"
            << ",\"device\":{\"ordinal\":" << ordinal << ",\"name\":\""
            << json_escape(properties.name) << "\",\"architecture\":\"sm_"
            << properties.major << properties.minor << "\",\"driver_version\":"
            << driver << ",\"runtime_version\":" << runtime
            << "},\"timing\":{\"clock\":\"cuda-event\",\"source_unit\":"
               "\"f32-milliseconds\",\"actions\":[";
  for (std::size_t index = 0; index < phases.size(); ++index) {
    if (index != 0) std::cout << ',';
    std::cout << "{\"ordinal\":" << index << ",\"phase\":\"" << phases[index]
              << "\",\"sample_index\":";
    if (index < 2) std::cout << "null";
    else std::cout << index - 2;
    std::cout << ",\"bulk_duration_ns\":"
              << static_cast<std::uint64_t>(std::llround(bulk_times[index] * 1.0e6))
              << ",\"fused_duration_ns\":"
              << static_cast<std::uint64_t>(std::llround(fused_times[index] * 1.0e6))
              << '}';
  }
  std::cout << "]},\"comparison\":{\"packed_outputs_identical\":true,"
               "\"intermediate_global_memory_bytes\":"
            << count * (2 * sizeof(double) + sizeof(std::uint8_t)) << "}}\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 12) {
    std::cerr << "usage: " << argv[0]
              << " DIRECTION ZONE HEMISPHERE ROWS IN_X IN_Y OUT_X OUT_Y OUT_STATUS ORIGIN_X ORIGIN_Y\n";
    return 2;
  }
  try {
    const auto device_result = cudaSetDevice(0);
    if (device_result == cudaErrorNoDevice ||
        device_result == cudaErrorInsufficientDriver) {
      return 77;
    }
    check(device_result, "cudaSetDevice");
    check(cudaFree(nullptr), "CUDA context initialization");
    const std::string direction = argv[1];
    const int zone = std::stoi(argv[2]);
    const bool south = std::string(argv[3]) == "south";
    const auto count = static_cast<std::size_t>(std::stoull(argv[4]));
    const float origin_x = std::stof(argv[10]);
    const float origin_y = std::stof(argv[11]);
    if (zone < 1 || zone > 60) throw std::invalid_argument("zone is outside [1, 60]");
    if (std::string(argv[3]) != "north" && !south) {
      throw std::invalid_argument("hemisphere must be north or south");
    }
    if (direction == "forward") {
      return run<device::direction::forward>(zone, south, count, argv[5], argv[6],
                                             argv[7], argv[8], argv[9], origin_x,
                                             origin_y);
    }
    if (direction == "inverse") {
      return run<device::direction::inverse>(zone, south, count, argv[5], argv[6],
                                             argv[7], argv[8], argv[9], origin_x,
                                             origin_y);
    }
    throw std::invalid_argument("direction must be forward or inverse");
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

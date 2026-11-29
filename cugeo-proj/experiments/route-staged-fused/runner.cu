// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Interleaved timing of one prepared route through staged batch execution
// (cugeo_proj_route_enqueue) and through one fused kernel that calls the
// experimental device route function per row. Both read the same input rows
// and write identical output layouts; outputs, statuses, causes and validity
// are compared exactly with each other and against the PROJ host path.
//
// Usage: runner REQUEST.txt RESPONSE.json
// The request is one `key value` pair per line; measure.py writes it.

#include "cugeo/proj/resolution.h"
#include <cugeo/proj/experimental/device/route.cuh>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace device = cugeo::proj::experimental::device_v1;

constexpr unsigned kThreads = 256;
constexpr int kSpinRetries = 6;
constexpr double kMaximumErrorMetres = 1e-6;
constexpr double kMetresPerDegree = 6378137.0 * 0.017453292519943296;

[[noreturn]] void fail(const std::string &message) {
  std::fprintf(stderr, "route-staged-fused: %s\n", message.c_str());
  std::exit(1);
}

void check_cuda(cudaError_t result, const char *operation) {
  if (result != cudaSuccess)
    fail(std::string(operation) + ": " + cudaGetErrorString(result));
}

cugeo_proj_error new_error() {
  cugeo_proj_error error{};
  error.abi_size = sizeof(error);
  return error;
}

void check(cugeo_proj_error_code result, const cugeo_proj_error &error,
           const char *operation) {
  if (result != CUGEO_PROJ_SUCCESS)
    fail(std::string(operation) + ": " + error.message);
}

std::map<std::string, std::string> read_request(const char *path) {
  std::ifstream in(path);
  if (!in) fail(std::string("read request ") + path);
  std::map<std::string, std::string> request;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    const size_t space = line.find(' ');
    request[line.substr(0, space)] =
        space == std::string::npos ? "" : line.substr(space + 1);
  }
  return request;
}

const std::string &field(const std::map<std::string, std::string> &request,
                         const char *key) {
  const auto found = request.find(key);
  if (found == request.end()) fail(std::string("request lacks ") + key);
  return found->second;
}

std::vector<size_t> split_sizes(const std::string &text) {
  std::vector<size_t> values;
  std::stringstream stream(text);
  std::string item;
  while (std::getline(stream, item, ',')) values.push_back(std::stoull(item));
  return values;
}

std::vector<std::string> split_words(const std::string &text) {
  std::vector<std::string> values;
  std::stringstream stream(text);
  std::string item;
  while (std::getline(stream, item, ',')) values.push_back(item);
  return values;
}

// Corpus file: u64 count, then x, y, z as f64[count], present as u8[count],
// and the oracle order as u64[count].
struct Corpus {
  size_t n = 0;
  std::vector<double> x, y, z;
  std::vector<uint8_t> present;
  std::vector<uint64_t> oracle_order;
};

Corpus read_corpus(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) fail("read corpus " + path);
  Corpus corpus;
  uint64_t n = 0;
  in.read(reinterpret_cast<char *>(&n), 8);
  corpus.n = n;
  corpus.x.resize(n);
  corpus.y.resize(n);
  corpus.z.resize(n);
  corpus.present.resize(n);
  corpus.oracle_order.resize(n);
  in.read(reinterpret_cast<char *>(corpus.x.data()), n * 8);
  in.read(reinterpret_cast<char *>(corpus.y.data()), n * 8);
  in.read(reinterpret_cast<char *>(corpus.z.data()), n * 8);
  in.read(reinterpret_cast<char *>(corpus.present.data()), n);
  in.read(reinterpret_cast<char *>(corpus.oracle_order.data()), n * 8);
  if (!in) fail("truncated corpus " + path);
  return corpus;
}

std::vector<uint8_t> pack_bits(const std::vector<uint8_t> &present) {
  std::vector<uint8_t> bytes((present.size() + 31) / 32 * 4, 0);
  for (size_t row = 0; row < present.size(); ++row)
    if (present[row]) bytes[row / 8] |= uint8_t(1u << (row % 8));
  return bytes;
}

struct Result {
  std::vector<double> x, y, z;
  std::vector<uint8_t> status, cause, bits;
};

bool valid_bit(const std::vector<uint8_t> &bits, size_t row) {
  return (bits[row / 8] >> (row % 8)) & 1;
}

cugeo_proj_buffer buffer(void *data, size_t n) {
  return {sizeof(cugeo_proj_buffer), 0, data, n * 8, 0, 8, n};
}

cugeo_proj_status_buffer status_buffer(uint8_t *data, size_t n) {
  return {sizeof(cugeo_proj_status_buffer), 0, data, n, 0, 1, n};
}

// The PROJ host path over the corpus in oracle order, scattered back to
// corpus order.
Result host_oracle(const cugeo_proj_resolution *resolution, uint32_t axis_order,
                   const Corpus &corpus, double *seconds) {
  const size_t n = corpus.n;
  cugeo_proj_error error = new_error();
  cugeo_proj_host_transform *transform = nullptr;
  check(cugeo_proj_host_transform_create(resolution, axis_order, 0, 0, nullptr,  &transform,
                                         &error),
        error, "host transform");
  std::vector<double> x(n), y(n), z(n), ox(n), oy(n), oz(n);
  std::vector<uint8_t> present(n), status(n), cause(n);
  for (size_t k = 0; k < n; ++k) {
    const size_t row = corpus.oracle_order[k];
    x[k] = corpus.x[row];
    y[k] = corpus.y[row];
    z[k] = corpus.z[row];
    present[k] = corpus.present[row];
  }
  std::vector<uint8_t> input_bits = pack_bits(present);
  std::vector<uint8_t> output_bits(input_bits.size(), 0);
  cugeo_proj_bitmap input{sizeof(cugeo_proj_bitmap), 0, input_bits.data(),
                          input_bits.size(), 0, n};
  cugeo_proj_bitmap output{sizeof(cugeo_proj_bitmap), 0, output_bits.data(),
                           output_bits.size(), 0, n};
  cugeo_proj_status_buffer causes = status_buffer(cause.data(), n);
  cugeo_proj_transform_io_3d io{sizeof(io),          0,
                                buffer(x.data(), n), buffer(y.data(), n),
                                buffer(z.data(), n), buffer(ox.data(), n),
                                buffer(oy.data(), n), buffer(oz.data(), n),
                                &input,              &output,
                                status_buffer(status.data(), n), &causes};
  const auto started = std::chrono::steady_clock::now();
  check(cugeo_proj_host_transform_3d(transform, &io, 0, 0, nullptr,  &error), error,
        "host transform rows");
  *seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                           started)
                 .count();
  cugeo_proj_host_transform_release(transform);
  Result result{std::vector<double>(n), std::vector<double>(n),
                std::vector<double>(n), std::vector<uint8_t>(n),
                std::vector<uint8_t>(n), std::vector<uint8_t>(input_bits.size())};
  for (size_t k = 0; k < n; ++k) {
    const size_t row = corpus.oracle_order[k];
    result.x[row] = ox[k];
    result.y[row] = oy[k];
    result.z[row] = oz[k];
    result.status[row] = status[k];
    result.cause[row] = cause[k];
    if (valid_bit(output_bits, k)) result.bits[row / 8] |= uint8_t(1u << (row % 8));
  }
  return result;
}

// Contiguous structure-of-arrays rows with bit offset 0. Output validity
// spans whole 32-bit words.
struct Io {
  const double *x, *y, *z;
  double *out_x, *out_y, *out_z;
  const uint8_t *input_bits;
  uint32_t *output_bits;
  uint8_t *status, *cause;
};

// One thread per row: load, every route step, store and validity in one
// launch. A warp writes the validity word of its 32 rows; a partial last word
// keeps the bits past the row count.
__global__ void fused_route_kernel(device::route_view route, Io io,
                                   size_t count) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const bool active = i < count;
  bool valid = false;
  if (active) {
    const bool present = (io.input_bits[i / 8] >> (i % 8)) & 1;
    const device::result3d result =
        device::transform(route, {io.x[i], io.y[i], io.z[i]}, present);
    io.out_x[i] = result.coordinate.x;
    io.out_y[i] = result.coordinate.y;
    io.out_z[i] = result.coordinate.z;
    io.status[i] = static_cast<uint8_t>(result.status);
    io.cause[i] = result.failure;
    valid = result.output_valid != 0;
  }
  const unsigned values = __ballot_sync(0xffffffffu, valid);
  const unsigned lanes = __ballot_sync(0xffffffffu, active);
  if ((threadIdx.x % 32) == 0 && lanes != 0) {
    uint32_t *word = io.output_bits + i / 32;
    if (lanes == 0xffffffffu) {
      *word = values;
    } else {
      atomicAnd(word, ~lanes);
      atomicOr(word, values & lanes);
    }
  }
}

__global__ void spin_kernel(unsigned long long nanoseconds) {
  unsigned long long start, now;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
  do {
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
  } while (now - start < nanoseconds);
}

struct DeviceInput {
  size_t n = 0;
  double *x = nullptr, *y = nullptr, *z = nullptr;
  uint8_t *bits = nullptr;
  size_t bits_bytes = 0;

  DeviceInput(const Corpus &corpus, cudaStream_t stream) : n(corpus.n) {
    const std::vector<uint8_t> host_bits = pack_bits(corpus.present);
    bits_bytes = host_bits.size();
    check_cuda(cudaMalloc(&x, n * 8), "allocate x");
    check_cuda(cudaMalloc(&y, n * 8), "allocate y");
    check_cuda(cudaMalloc(&z, n * 8), "allocate z");
    check_cuda(cudaMalloc(&bits, bits_bytes), "allocate input bits");
    check_cuda(cudaMemcpyAsync(x, corpus.x.data(), n * 8, cudaMemcpyHostToDevice, stream), "upload x");
    check_cuda(cudaMemcpyAsync(y, corpus.y.data(), n * 8, cudaMemcpyHostToDevice, stream), "upload y");
    check_cuda(cudaMemcpyAsync(z, corpus.z.data(), n * 8, cudaMemcpyHostToDevice, stream), "upload z");
    check_cuda(cudaMemcpyAsync(bits, host_bits.data(), bits_bytes, cudaMemcpyHostToDevice, stream), "upload bits");
    check_cuda(cudaStreamSynchronize(stream), "synchronize upload");
  }
  ~DeviceInput() {
    cudaFree(x);
    cudaFree(y);
    cudaFree(z);
    cudaFree(bits);
  }
};

// One output set. Every set has the same layout; `reset` fills ordinates
// with 0xff and validity with 0xa5 so stale values cannot pass a comparison.
struct DeviceOutput {
  size_t n = 0;
  double *x = nullptr, *y = nullptr, *z = nullptr;
  uint8_t *status = nullptr, *cause = nullptr, *bits = nullptr;
  size_t bits_bytes = 0;

  DeviceOutput(size_t rows, size_t validity_bytes) : n(rows), bits_bytes(validity_bytes) {
    check_cuda(cudaMalloc(&x, n * 8), "allocate out x");
    check_cuda(cudaMalloc(&y, n * 8), "allocate out y");
    check_cuda(cudaMalloc(&z, n * 8), "allocate out z");
    check_cuda(cudaMalloc(&status, n), "allocate status");
    check_cuda(cudaMalloc(&cause, n), "allocate cause");
    check_cuda(cudaMalloc(&bits, bits_bytes), "allocate output bits");
  }
  ~DeviceOutput() {
    cudaFree(x);
    cudaFree(y);
    cudaFree(z);
    cudaFree(status);
    cudaFree(cause);
    cudaFree(bits);
  }
  void reset(cudaStream_t stream) {
    for (double *p : {x, y, z}) check_cuda(cudaMemsetAsync(p, 0xff, n * 8, stream), "clear ordinates");
    check_cuda(cudaMemsetAsync(status, 0xff, n, stream), "clear status");
    check_cuda(cudaMemsetAsync(cause, 0xff, n, stream), "clear cause");
    check_cuda(cudaMemsetAsync(bits, 0xa5, bits_bytes, stream), "clear bits");
    check_cuda(cudaStreamSynchronize(stream), "synchronize clear");
  }
  Result read(size_t count, cudaStream_t stream) const {
    Result r{std::vector<double>(count), std::vector<double>(count),
             std::vector<double>(count), std::vector<uint8_t>(count),
             std::vector<uint8_t>(count), std::vector<uint8_t>(bits_bytes)};
    check_cuda(cudaMemcpyAsync(r.x.data(), x, count * 8, cudaMemcpyDeviceToHost, stream), "read x");
    check_cuda(cudaMemcpyAsync(r.y.data(), y, count * 8, cudaMemcpyDeviceToHost, stream), "read y");
    check_cuda(cudaMemcpyAsync(r.z.data(), z, count * 8, cudaMemcpyDeviceToHost, stream), "read z");
    check_cuda(cudaMemcpyAsync(r.status.data(), status, count, cudaMemcpyDeviceToHost, stream), "read status");
    check_cuda(cudaMemcpyAsync(r.cause.data(), cause, count, cudaMemcpyDeviceToHost, stream), "read cause");
    check_cuda(cudaMemcpyAsync(r.bits.data(), bits, bits_bytes, cudaMemcpyDeviceToHost, stream), "read bits");
    check_cuda(cudaStreamSynchronize(stream), "synchronize read");
    return r;
  }
};

enum class Kind { Staged, Fused };

const char *kind_name(Kind kind) { return kind == Kind::Staged ? "staged" : "fused"; }

// One timed implementation with its own output set. The staged side keeps
// one workspace per repeat, because a workspace admits one outstanding
// execution.
struct Side {
  Kind kind;
  DeviceOutput *output;
  std::vector<cugeo_proj_route_workspace *> workspaces;
};

struct Context {
  cudaStream_t stream;
  cugeo_proj_route_prepared *prepared;
  device::route_view view;
  const DeviceInput *input;
  size_t count;
};

cugeo_proj_transform_io_3d staged_io(const Context &c, DeviceOutput &out,
                                     cugeo_proj_bitmap &input_bitmap,
                                     cugeo_proj_bitmap &output_bitmap,
                                     cugeo_proj_status_buffer &causes) {
  const size_t n = c.count;
  input_bitmap = {sizeof(cugeo_proj_bitmap), 0, c.input->bits, c.input->bits_bytes, 0, n};
  output_bitmap = {sizeof(cugeo_proj_bitmap), 0, out.bits, out.bits_bytes, 0, n};
  causes = status_buffer(out.cause, n);
  return {sizeof(cugeo_proj_transform_io_3d), 0,
          buffer(c.input->x, n), buffer(c.input->y, n), buffer(c.input->z, n),
          buffer(out.x, n), buffer(out.y, n), buffer(out.z, n),
          &input_bitmap, &output_bitmap, status_buffer(out.status, n), &causes};
}

void ensure_workspaces(const Context &c, Side &side, size_t repeats) {
  cugeo_proj_error error = new_error();
  while (side.kind == Kind::Staged && side.workspaces.size() < repeats) {
    cugeo_proj_route_workspace *workspace = nullptr;
    check(cugeo_proj_route_workspace_create(c.prepared, c.count, 0, 0, nullptr,  &workspace, &error),
          error, "create workspace");
    side.workspaces.push_back(workspace);
  }
}

void release_workspaces(Side &side) {
  for (cugeo_proj_route_workspace *w : side.workspaces) cugeo_proj_route_workspace_release(w);
  side.workspaces.clear();
}

// Enqueue `repeats` executions on the stream; staged executions are returned
// for release after the stop event.
void enqueue(const Context &c, Side &side, size_t repeats,
             std::vector<cugeo_proj_route_execution *> &executions) {
  if (side.kind == Kind::Fused) {
    Io io{c.input->x, c.input->y, c.input->z, side.output->x, side.output->y,
          side.output->z, c.input->bits,
          reinterpret_cast<uint32_t *>(side.output->bits), side.output->status,
          side.output->cause};
    const unsigned blocks = static_cast<unsigned>((c.count + kThreads - 1) / kThreads);
    for (size_t r = 0; r < repeats; ++r)
      fused_route_kernel<<<blocks, kThreads, 0, c.stream>>>(c.view, io, c.count);
    check_cuda(cudaGetLastError(), "launch fused kernel");
    return;
  }
  cugeo_proj_bitmap input_bitmap, output_bitmap;
  cugeo_proj_status_buffer causes;
  const cugeo_proj_transform_io_3d io =
      staged_io(c, *side.output, input_bitmap, output_bitmap, causes);
  cugeo_proj_error error = new_error();
  for (size_t r = 0; r < repeats; ++r) {
    cugeo_proj_route_execution *execution = nullptr;
    check(cugeo_proj_route_enqueue(c.prepared, side.workspaces[r], &io,
                                   reinterpret_cast<uintptr_t>(c.stream),
                                   &execution, &error),
          error, "enqueue route");
    executions.push_back(execution);
  }
}

void finish(std::vector<cugeo_proj_route_execution *> &executions) {
  for (cugeo_proj_route_execution *execution : executions)
    cugeo_proj_route_execution_release(execution);
  executions.clear();
}

void run_once(const Context &c, Side &side) {
  std::vector<cugeo_proj_route_execution *> executions;
  enqueue(c, side, 1, executions);
  finish(executions);
  check_cuda(cudaStreamSynchronize(c.stream), "synchronize run");
}

struct Timer {
  cudaEvent_t start, stop, spun;
  Timer() {
    check_cuda(cudaEventCreate(&start), "event");
    check_cuda(cudaEventCreate(&stop), "event");
    check_cuda(cudaEventCreateWithFlags(&spun, cudaEventDisableTiming), "event");
  }
  ~Timer() {
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaEventDestroy(spun);
  }
};

struct Sample {
  double ms = 0.0;
  double host_enqueue_ms = 0.0;
  int spin_extensions = 0;
};

// device-ready: a spin kernel holds the stream while the host enqueues, so
// the events cover device work and device-side launch gaps only. A sample
// whose spin ended before the last enqueue is discarded and repeated with a
// doubled spin. enqueue: the events bracket the host enqueue calls with no
// spin, so host enqueue cost shows wherever it exceeds device time.
Sample time_side(const Context &c, Side &side, size_t repeats, bool device_ready,
                 double &spin_ms, Timer &timer) {
  Sample sample;
  for (int attempt = 0; attempt < kSpinRetries; ++attempt) {
    std::vector<cugeo_proj_route_execution *> executions;
    if (device_ready) {
      spin_kernel<<<1, 1, 0, c.stream>>>(
          static_cast<unsigned long long>(spin_ms * 1.0e6));
      check_cuda(cudaEventRecord(timer.spun, c.stream), "record spun");
    }
    check_cuda(cudaEventRecord(timer.start, c.stream), "record start");
    const auto started = std::chrono::steady_clock::now();
    enqueue(c, side, repeats, executions);
    check_cuda(cudaEventRecord(timer.stop, c.stream), "record stop");
    sample.host_enqueue_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started)
            .count();
    const bool outran = device_ready && cudaEventQuery(timer.spun) == cudaSuccess;
    finish(executions);
    check_cuda(cudaEventSynchronize(timer.stop), "synchronize stop");
    if (outran) {
      // A host blocked for the whole spin waited on a full launch queue; a
      // longer spin cannot help.
      if (sample.host_enqueue_ms >= 0.9 * spin_ms)
        fail("the launch queue filled behind the spin at " + std::to_string(repeats) +
             " repeats; lower maximum_repeats");
      spin_ms *= 2.0;
      ++sample.spin_extensions;
      continue;
    }
    float ms = 0.0f;
    check_cuda(cudaEventElapsedTime(&ms, timer.start, timer.stop), "elapsed");
    sample.ms = ms;
    return sample;
  }
  fail("host enqueue of " + std::to_string(repeats) + " repeats (" +
       std::to_string(sample.host_enqueue_ms) + " ms) outran the spin " +
       std::to_string(kSpinRetries) + " times, last " + std::to_string(spin_ms / 2) + " ms");
}

double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  const size_t n = values.size();
  return n % 2 ? values[n / 2] : 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

std::string json_numbers(const std::vector<double> &values) {
  std::string out = "[";
  char item[64];
  for (size_t k = 0; k < values.size(); ++k) {
    std::snprintf(item, sizeof(item), "%s%.9g", k ? "," : "", values[k]);
    out += item;
  }
  return out + "]";
}

std::string json_string(const std::string &text) {
  std::string out = "\"";
  for (char ch : text) {
    if (ch == '"' || ch == '\\') {
      out += '\\';
      out += ch;
    } else if (static_cast<unsigned char>(ch) < 0x20) {
      char escaped[8];
      std::snprintf(escaped, sizeof(escaped), "\\u%04x", ch);
      out += escaped;
    } else {
      out += ch;
    }
  }
  return out + "\"";
}

bool same_bits(double a, double b) {
  uint64_t x, y;
  std::memcpy(&x, &a, 8);
  std::memcpy(&y, &b, 8);
  return x == y;
}

// Exact equality of two device results over `count` rows, including the
// validity bytes past the last row.
std::string compare_exact(const Result &a, const Result &b, size_t count) {
  for (size_t row = 0; row < count; ++row) {
    if (!same_bits(a.x[row], b.x[row]) || !same_bits(a.y[row], b.y[row]) ||
        !same_bits(a.z[row], b.z[row]))
      return "ordinates differ at row " + std::to_string(row);
    if (a.status[row] != b.status[row]) return "status differs at row " + std::to_string(row);
    if (a.cause[row] != b.cause[row]) return "cause differs at row " + std::to_string(row);
  }
  if (a.bits != b.bits) return "validity bytes differ";
  return "";
}

struct OracleReport {
  size_t mismatches = 0;
  double worst_error_metres = 0.0;
  std::string first;
};

// Against the PROJ host path: status, cause and validity exactly; OK rows
// finite on both sides and within one micrometre on every axis; failed rows
// quiet NaN.
OracleReport compare_oracle(const Result &expected, const Result &actual,
                            size_t count, bool cartesian) {
  OracleReport report;
  auto miss = [&](size_t row, const std::string &what) {
    if (report.mismatches++ == 0) report.first = "row " + std::to_string(row) + ": " + what;
  };
  for (size_t row = 0; row < count; ++row) {
    if (actual.status[row] != expected.status[row]) {
      miss(row, "status " + std::to_string(actual.status[row]) + " != PROJ " +
                    std::to_string(expected.status[row]));
      continue;
    }
    if (actual.cause[row] != expected.cause[row]) {
      miss(row, "cause " + std::to_string(actual.cause[row]) + " != PROJ " +
                    std::to_string(expected.cause[row]));
      continue;
    }
    if (valid_bit(actual.bits, row) != valid_bit(expected.bits, row)) {
      miss(row, "validity differs");
      continue;
    }
    if (expected.status[row] == CUGEO_PROJ_ROW_OK) {
      if (!std::isfinite(actual.x[row]) || !std::isfinite(actual.y[row]) ||
          !std::isfinite(actual.z[row])) {
        miss(row, "OK row is not finite");
        continue;
      }
      if (!std::isfinite(expected.x[row]) || !std::isfinite(expected.y[row]) ||
          !std::isfinite(expected.z[row])) {
        miss(row, "PROJ OK row is not finite");
        continue;
      }
      const double scale = cartesian ? 1.0 : kMetresPerDegree;
      const double error = std::max({std::fabs(actual.x[row] - expected.x[row]) * scale,
                                     std::fabs(actual.y[row] - expected.y[row]) * scale,
                                     std::fabs(actual.z[row] - expected.z[row])});
      report.worst_error_metres = std::max(report.worst_error_metres, error);
      if (!(error <= kMaximumErrorMetres)) {
        char detail[160];
        std::snprintf(detail, sizeof(detail), "differs from PROJ by %.3g m", error);
        miss(row, detail);
      }
    } else if (!std::isnan(actual.x[row]) || !std::isnan(actual.y[row]) ||
               !std::isnan(actual.z[row])) {
      miss(row, "failed row is not NaN");
    }
  }
  return report;
}

std::string status_counts(const Result &r, size_t count) {
  size_t counts[256] = {};
  for (size_t row = 0; row < count; ++row) ++counts[r.status[row] * 16 + r.cause[row] % 16];
  std::string out = "{";
  bool first = true;
  for (int k = 0; k < 256; ++k)
    if (counts[k]) {
      out += (first ? "\"" : ",\"") + std::to_string(k / 16) + "/" +
             std::to_string(k % 16) + "\":" + std::to_string(counts[k]);
      first = false;
    }
  return out + "}";
}

}  // namespace

int main(int argc, char **argv) {
  if (argc != 3) fail("usage: runner REQUEST.txt RESPONSE.json");
  const auto request = read_request(argv[1]);
  const Corpus corpus = read_corpus(field(request, "corpus"));
  const std::vector<size_t> counts = split_sizes(field(request, "counts"));
  const std::vector<std::string> boundaries = split_words(field(request, "boundaries"));
  const std::vector<std::string> pairs = split_words(field(request, "pairs"));
  const size_t warmup_pairs = std::stoull(field(request, "warmup_pairs"));
  const size_t sample_pairs = std::stoull(field(request, "sample_pairs"));
  const size_t calibration_chunks = std::stoull(field(request, "calibration_chunks"));
  const double target_ms = std::stod(field(request, "target_ms"));
  const size_t maximum_repeats = std::stoull(field(request, "maximum_repeats"));
  const bool cartesian = field(request, "cartesian") == "1";
  if (sample_pairs % 2) fail("sample_pairs must be even");
  for (size_t count : counts)
    if (count == 0 || count > corpus.n) fail("count outside the corpus");

  if (cuInit(0) != CUDA_SUCCESS) {
    std::puts("UNTESTED: no CUDA driver");
    return 77;
  }
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
    std::puts("UNTESTED: no CUDA device");
    return 77;
  }
  check_cuda(cudaSetDevice(0), "set device");
  check_cuda(cudaFree(nullptr), "create context");
  CUcontext context = nullptr;
  if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || context == nullptr) fail("current context");
  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");

  std::string resolve = "{\"source\":" + json_string(field(request, "source")) +
                        ",\"target\":" + json_string(field(request, "target")) +
                        ",\"resource_directory\":" +
                        json_string(field(request, "resource_directory")) +
                        field(request, "extra") + "}";
  cugeo_proj_error error = new_error();
  cugeo_proj_resolution *resolution = nullptr;
  check(cugeo_proj_resolution_create(resolve.c_str(), 0, 0, nullptr,  &resolution, &error), error, "resolve");
  uint32_t dimensions = 0;
  check(cugeo_proj_resolution_dimensions(resolution, &dimensions, &error), error, "dimensions");
  if (dimensions != 3) fail("the route is not three-dimensional");
  const uint32_t axis_order = CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY;
  cugeo_proj_route_prepared *prepared = nullptr;
  check(cugeo_proj_route_prepare_cuda(resolution, axis_order,
                                      reinterpret_cast<uintptr_t>(context), nullptr, 0, 0, nullptr,  &prepared, &error),
        error, "prepare route");
  size_t required = 0;
  check(cugeo_proj_route_explain(prepared, nullptr, 0, &required, &error), error, "explain size");
  std::string explain(required, '\0');
  check(cugeo_proj_route_explain(prepared, explain.data(), required, &required, &error), error,
        "explain");
  explain.resize(std::strlen(explain.c_str()));
  size_t resolution_bytes = 0;
  check(cugeo_proj_resolution_explain(resolution, nullptr, 0, &resolution_bytes, &error), error,
        "resolution explain size");
  std::string resolution_explain(resolution_bytes, '\0');
  check(cugeo_proj_resolution_explain(resolution, resolution_explain.data(), resolution_bytes,
                                      &resolution_bytes, &error),
        error, "resolution explain");
  resolution_explain.resize(std::strlen(resolution_explain.c_str()));
  auto *lease = new device::route_lease(device::route_lease::acquire(prepared));

  double oracle_seconds = 0.0;
  const Result oracle = host_oracle(resolution, axis_order, corpus, &oracle_seconds);

  cudaDeviceProp properties{};
  check_cuda(cudaGetDeviceProperties(&properties, 0), "device properties");
  int driver = 0, runtime = 0;
  cudaDriverGetVersion(&driver);
  cudaRuntimeGetVersion(&runtime);
  cudaFuncAttributes fused_attributes{};
  check_cuda(cudaFuncGetAttributes(&fused_attributes, fused_route_kernel), "fused attributes");
  int fused_blocks_per_sm = 0;
  check_cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&fused_blocks_per_sm,
                                                           fused_route_kernel, kThreads, 0),
             "fused occupancy");
  char uuid[64];
  for (int k = 0; k < 16; ++k)
    std::snprintf(uuid + 2 * k, 3, "%02x", static_cast<unsigned char>(properties.uuid.bytes[k]));

  DeviceInput input(corpus, stream);
  const size_t validity_bytes = input.bits_bytes;
  DeviceOutput out_a(corpus.n, validity_bytes), out_b(corpus.n, validity_bytes);

  std::string json = "{\n\"schema\":\"cugeo.proj.route-staged-fused-response.v1\",\n";
  json += "\"request\":{";
  bool first_field = true;
  for (const auto &[key, value] : request) {
    json += (first_field ? "" : ",") + json_string(key) + ":" + json_string(value);
    first_field = false;
  }
  json += "},\n";
  char buffer_text[512];
  std::snprintf(buffer_text, sizeof(buffer_text),
                "\"device\":{\"name\":%s,\"compute_capability\":\"%d.%d\",\"multiprocessors\":%d,"
                "\"uuid\":\"%s\",\"driver_version\":%d,\"runtime_version\":%d,"
                "\"integrated\":%d},\n",
                json_string(properties.name).c_str(), properties.major, properties.minor,
                properties.multiProcessorCount, uuid, driver, runtime, properties.integrated);
  json += buffer_text;
  std::snprintf(buffer_text, sizeof(buffer_text),
                "\"fused_kernel\":{\"registers\":%d,\"local_bytes\":%zu,\"shared_bytes\":%zu,"
                "\"const_bytes\":%zu,\"max_threads_per_block\":%d,\"ptx_version\":%d,"
                "\"binary_version\":%d,\"threads_per_block\":%u,\"blocks_per_sm\":%d},\n",
                fused_attributes.numRegs, fused_attributes.localSizeBytes,
                fused_attributes.sharedSizeBytes, fused_attributes.constSizeBytes,
                fused_attributes.maxThreadsPerBlock, fused_attributes.ptxVersion,
                fused_attributes.binaryVersion, kThreads, fused_blocks_per_sm);
  json += buffer_text;
  json += "\"route_explain\":" + explain + ",\n";
  json += "\"resolution_explain\":" + resolution_explain + ",\n";
  std::snprintf(buffer_text, sizeof(buffer_text), "\"oracle\":{\"rows\":%zu,\"host_seconds\":%.6f,",
                corpus.n, oracle_seconds);
  json += buffer_text;
  json += "\"status_cause_counts\":" + status_counts(oracle, corpus.n) + "},\n\"counts\":[\n";

  bool failed = false;
  for (size_t ci = 0; ci < counts.size(); ++ci) {
    const size_t count = counts[ci];
    Context c{stream, prepared, lease->view(), &input, count};
    Side staged{Kind::Staged, &out_a, {}};
    Side fused{Kind::Fused, &out_b, {}};
    ensure_workspaces(c, staged, 1);

    // Equality before timing.
    out_a.reset(stream);
    out_b.reset(stream);
    run_once(c, staged);
    run_once(c, fused);
    const Result staged_result = out_a.read(count, stream);
    const Result fused_result = out_b.read(count, stream);
    std::string equality = compare_exact(staged_result, fused_result, count);
    const OracleReport staged_oracle = compare_oracle(oracle, staged_result, count, cartesian);
    const OracleReport fused_oracle = compare_oracle(oracle, fused_result, count, cartesian);
    if (!equality.empty() || staged_oracle.mismatches || fused_oracle.mismatches) failed = true;
    std::fprintf(stderr, "count %zu: equality %s; oracle staged %zu fused %zu mismatches\n", count,
                 equality.empty() ? "exact" : equality.c_str(), staged_oracle.mismatches,
                 fused_oracle.mismatches);

    json += std::string(ci ? ",\n" : "") + "{\"count\":" + std::to_string(count);
    json += ",\"equality\":" + json_string(equality.empty() ? "exact" : equality);
    std::snprintf(buffer_text, sizeof(buffer_text),
                  ",\"oracle\":{\"staged_mismatches\":%zu,\"fused_mismatches\":%zu,"
                  "\"staged_worst_error_metres\":%.6g,\"fused_worst_error_metres\":%.6g,",
                  staged_oracle.mismatches, fused_oracle.mismatches,
                  staged_oracle.worst_error_metres, fused_oracle.worst_error_metres);
    json += buffer_text;
    json += "\"staged_first\":" + json_string(staged_oracle.first) +
            ",\"fused_first\":" + json_string(fused_oracle.first) +
            ",\"status_cause_counts\":" + status_counts(staged_result, count) + "}";
    json += ",\"timings\":[";

    Timer timer;
    bool first_timing = true;
    for (const std::string &pair : pairs) {
      Kind first_kind, second_kind;
      if (pair == "staged-fused") first_kind = Kind::Staged, second_kind = Kind::Fused;
      else if (pair == "staged-staged") first_kind = second_kind = Kind::Staged;
      else if (pair == "fused-fused") first_kind = second_kind = Kind::Fused;
      else fail("unknown pair " + pair);
      Side a{first_kind, &out_a, {}};
      Side b{second_kind, &out_b, {}};
      for (const std::string &boundary : boundaries) {
        const bool device_ready = boundary == "device-ready";
        if (!device_ready && boundary != "enqueue") fail("unknown boundary " + boundary);
        // Calibration: the shared power-of-two repeat whose faster median
        // chunk reaches target_ms; every attempt is retained.
        std::string attempts = "[";
        size_t repeats = 1;
        double spin_ms = 1.0;
        for (;;) {
          if (repeats > maximum_repeats)
            fail("chunks stay below the target at the maximum repeat for count " +
                 std::to_string(count) + ": " + attempts + "]");
          ensure_workspaces(c, a, repeats);
          ensure_workspaces(c, b, repeats);
          double host_ms = 0.0;
          for (Side *side : {&a, &b}) {
            double probe_spin = 50.0;
            for (int k = 0; k < 2; ++k)
              host_ms = std::max(host_ms, time_side(c, *side, repeats, true, probe_spin, timer)
                                              .host_enqueue_ms);
          }
          spin_ms = 2.0 * host_ms + 0.2;
          std::vector<double> chunks[2];
          for (size_t k = 0; k < calibration_chunks; ++k)
            for (int side : (k % 2 == 0 ? std::vector<int>{0, 1} : std::vector<int>{1, 0}))
              chunks[side].push_back(
                  time_side(c, side == 0 ? a : b, repeats, device_ready, spin_ms, timer).ms);
          const double faster = std::min(median(chunks[0]), median(chunks[1]));
          std::snprintf(buffer_text, sizeof(buffer_text),
                        "%s{\"repeats\":%zu,\"spin_ms\":%.6g,\"host_enqueue_ms\":%.6g,"
                        "\"faster_median_chunk_ms\":%.6g,",
                        repeats == 1 ? "" : ",", repeats, spin_ms, host_ms, faster);
          attempts += buffer_text;
          attempts += "\"a_chunk_ms\":" + json_numbers(chunks[0]) +
                      ",\"b_chunk_ms\":" + json_numbers(chunks[1]) + "}";
          if (faster >= target_ms) break;
          repeats *= 2;
        }
        attempts += "]";

        std::vector<double> warm_a, warm_b, sample_a, sample_b, host_a, host_b, order;
        int extensions = 0;
        for (size_t k = 0; k < warmup_pairs + sample_pairs; ++k) {
          const bool a_first = k % 2 == 0;
          Sample sa, sb;
          if (a_first) {
            sa = time_side(c, a, repeats, device_ready, spin_ms, timer);
            sb = time_side(c, b, repeats, device_ready, spin_ms, timer);
          } else {
            sb = time_side(c, b, repeats, device_ready, spin_ms, timer);
            sa = time_side(c, a, repeats, device_ready, spin_ms, timer);
          }
          extensions += sa.spin_extensions + sb.spin_extensions;
          if (k < warmup_pairs) {
            warm_a.push_back(sa.ms / repeats);
            warm_b.push_back(sb.ms / repeats);
          } else {
            sample_a.push_back(sa.ms / repeats);
            sample_b.push_back(sb.ms / repeats);
            host_a.push_back(sa.host_enqueue_ms / repeats);
            host_b.push_back(sb.host_enqueue_ms / repeats);
            order.push_back(a_first ? 0.0 : 1.0);
          }
        }
        std::fprintf(stderr, "count %zu %s %s: repeats %zu median a %.6g ms b %.6g ms\n", count,
                     pair.c_str(), boundary.c_str(), repeats, median(sample_a), median(sample_b));
        std::snprintf(buffer_text, sizeof(buffer_text),
                      "%s{\"pair\":\"%s\",\"a\":\"%s\",\"b\":\"%s\",\"boundary\":\"%s\","
                      "\"repeats\":%zu,\"spin_ms\":%.6g,\"spin_extensions\":%d,"
                      "\"warmup_pairs\":%zu,\"sample_pairs\":%zu,\"target_ms\":%.6g,",
                      first_timing ? "" : ",", pair.c_str(), kind_name(a.kind),
                      kind_name(b.kind), boundary.c_str(), repeats, spin_ms, extensions,
                      warmup_pairs, sample_pairs, target_ms);
        first_timing = false;
        json += buffer_text;
        json += "\"calibration\":" + attempts;
        json += ",\"warmup_a_ms\":" + json_numbers(warm_a) + ",\"warmup_b_ms\":" +
                json_numbers(warm_b);
        json += ",\"a_ms\":" + json_numbers(sample_a) + ",\"b_ms\":" + json_numbers(sample_b);
        json += ",\"a_host_enqueue_ms\":" + json_numbers(host_a) +
                ",\"b_host_enqueue_ms\":" + json_numbers(host_b);
        json += ",\"b_first\":" + json_numbers(order) + "}";
      }
      release_workspaces(a);
      release_workspaces(b);
    }
    json += "]";

    // Equality after timing: every timed execution wrote the outputs that
    // the staged route wrote before timing.
    std::string after = compare_exact(staged_result, out_a.read(count, stream), count);
    if (after.empty()) after = compare_exact(staged_result, out_b.read(count, stream), count);
    json += ",\"equality_after_timing\":" + json_string(after.empty() ? "exact" : after) + "}";
    if (!after.empty()) failed = true;
    release_workspaces(staged);
  }
  json += "\n],\n\"result\":\"";
  json += failed ? "FAILED" : "PASSED";
  json += "\"\n}\n";

  std::ofstream out(argv[2]);
  out << json;
  if (!out) fail(std::string("write ") + argv[2]);
  delete lease;
  cugeo_proj_route_prepared_release(prepared);
  cugeo_proj_resolution_release(resolution);
  check_cuda(cudaStreamDestroy(stream), "destroy stream");
  std::printf("route-staged-fused: %s\n", failed ? "FAILED" : "PASSED");
  return failed ? 1 : 0;
}

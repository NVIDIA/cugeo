// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo/proj/error.hpp>
#include <cugeo/proj/frame.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>

namespace cugeo::proj {
namespace detail {

inline void validate_extent(const void* data, std::size_t extent_bytes,
                            std::size_t offset_bytes,
                            std::size_t stride_bytes, std::size_t count,
                            std::size_t element_bytes,
                            std::size_t alignment) {
  if (count != 0 && data == nullptr) {
    throw_invalid("a nonempty buffer requires a data pointer");
  }
  const auto base = reinterpret_cast<std::uintptr_t>(data);
  if (offset_bytes > std::numeric_limits<std::uintptr_t>::max() - base ||
      (base + offset_bytes) % alignment != 0 ||
      stride_bytes % alignment != 0) {
    throw_invalid(
        "buffer effective address and stride must preserve element alignment");
  }
  if (count != 0 && stride_bytes < element_bytes) {
    throw_invalid("buffer stride is smaller than one element");
  }
  if (count == 0) {
    if (offset_bytes > extent_bytes) {
      throw_invalid("empty buffer offset exceeds its allocation extent");
    }
    return;
  }
  if (offset_bytes > std::numeric_limits<std::size_t>::max() - element_bytes) {
    throw_invalid("buffer extent calculation overflows size_t");
  }
  const auto rows = count - 1;
  if (rows > (std::numeric_limits<std::size_t>::max() - offset_bytes -
              element_bytes) /
                 stride_bytes) {
    throw_invalid("buffer extent calculation overflows size_t");
  }
  const auto required = offset_bytes + rows * stride_bytes + element_bytes;
  if (required > extent_bytes) {
    throw_invalid("buffer view exceeds its allocation extent");
  }
}

inline std::size_t contiguous_extent(std::size_t count,
                                     std::size_t element_bytes) {
  if (count > std::numeric_limits<std::size_t>::max() / element_bytes) {
    throw_invalid("contiguous buffer size overflows size_t");
  }
  return count * element_bytes;
}

struct host_space {};
struct device_space {};

template <typename Space, bool Mutable>
class basic_buffer final {
 public:
  using pointer = std::conditional_t<Mutable, double*, const double*>;

  basic_buffer() noexcept = default;

  basic_buffer(pointer data, std::size_t extent_bytes, std::size_t offset_bytes,
               std::size_t stride_bytes, std::size_t count)
      : data_(data),
        extent_bytes_(extent_bytes),
        offset_bytes_(offset_bytes),
        stride_bytes_(stride_bytes),
        count_(count),
        present_(true) {
    validate_extent(data, extent_bytes, offset_bytes, stride_bytes, count,
                    sizeof(double), alignof(double));
  }

  template <typename S = Space>
    requires std::is_same_v<S, host_space>
  explicit basic_buffer(
      std::conditional_t<Mutable, std::span<double>, std::span<const double>> values)
      : basic_buffer(values.data(), contiguous_extent(values.size(), sizeof(double)),
                     0, sizeof(double), values.size()) {}

  [[nodiscard]] pointer data() const noexcept { return data_; }
  [[nodiscard]] std::size_t extent_bytes() const noexcept { return extent_bytes_; }
  [[nodiscard]] std::size_t offset_bytes() const noexcept { return offset_bytes_; }
  [[nodiscard]] std::size_t stride_bytes() const noexcept { return stride_bytes_; }
  [[nodiscard]] std::size_t count() const noexcept { return count_; }
  [[nodiscard]] bool present() const noexcept { return present_; }

  [[nodiscard]] cugeo_proj_buffer native() const noexcept {
    if (!present_) {
      cugeo_proj_buffer value{};
      value.abi_size = sizeof(value);
      return value;
    }
    return {sizeof(cugeo_proj_buffer),
            0,
            const_cast<double*>(data_),
            extent_bytes_,
            offset_bytes_,
            stride_bytes_,
            count_};
  }

 private:
  pointer data_ = nullptr;
  std::size_t extent_bytes_ = 0;
  std::size_t offset_bytes_ = 0;
  std::size_t stride_bytes_ = sizeof(double);
  std::size_t count_ = 0;
  bool present_ = false;
};

}  // namespace detail

using host_input_buffer = detail::basic_buffer<detail::host_space, false>;
using host_output_buffer = detail::basic_buffer<detail::host_space, true>;
using device_input_buffer = detail::basic_buffer<detail::device_space, false>;
using device_output_buffer = detail::basic_buffer<detail::device_space, true>;

class input_validity final {
 public:
  input_validity() noexcept = default;
  input_validity(const std::uint8_t* data, std::size_t extent_bytes,
                 std::size_t bit_offset, std::size_t count)
      : data_(data), extent_bytes_(extent_bytes), bit_offset_(bit_offset), count_(count),
        present_(true) {
    validate();
  }

  [[nodiscard]] bool present() const noexcept { return present_; }
  [[nodiscard]] cugeo_proj_bitmap native() const noexcept {
    return {sizeof(cugeo_proj_bitmap), 0, const_cast<std::uint8_t*>(data_),
            extent_bytes_, bit_offset_, count_};
  }

 private:
  void validate() {
    if (count_ != 0 && data_ == nullptr) {
      detail::throw_invalid("nonempty input validity requires a data pointer");
    }
    if (count_ > std::numeric_limits<std::size_t>::max() - bit_offset_) {
      detail::throw_invalid("input validity bit range overflows size_t");
    }
    const auto end = bit_offset_ + count_;
    if ((end / 8 + (end % 8 != 0)) > extent_bytes_) {
      detail::throw_invalid("input validity exceeds its allocation extent");
    }
  }

  const std::uint8_t* data_ = nullptr;
  std::size_t extent_bytes_ = 0;
  std::size_t bit_offset_ = 0;
  std::size_t count_ = 0;
  bool present_ = false;
};

class output_validity final {
 public:
  output_validity() noexcept = default;
  output_validity(std::uint8_t* data, std::size_t extent_bytes,
                  std::size_t bit_offset, std::size_t count)
      : data_(data), extent_bytes_(extent_bytes), bit_offset_(bit_offset), count_(count),
        present_(true) {
    if (count_ != 0 && data_ == nullptr) {
      detail::throw_invalid("nonempty output validity requires a data pointer");
    }
    if (count_ > std::numeric_limits<std::size_t>::max() - bit_offset_) {
      detail::throw_invalid("output validity bit range overflows size_t");
    }
    const auto end = bit_offset_ + count_;
    if ((end / 8 + (end % 8 != 0)) > extent_bytes_) {
      detail::throw_invalid("output validity exceeds its allocation extent");
    }
  }

  [[nodiscard]] bool present() const noexcept { return present_; }
  [[nodiscard]] cugeo_proj_bitmap native() const noexcept {
    return {sizeof(cugeo_proj_bitmap), 0, data_, extent_bytes_, bit_offset_, count_};
  }

 private:
  std::uint8_t* data_ = nullptr;
  std::size_t extent_bytes_ = 0;
  std::size_t bit_offset_ = 0;
  std::size_t count_ = 0;
  bool present_ = false;
};

namespace detail {

template <typename Row>
class basic_row_buffer final {
 public:
  basic_row_buffer() noexcept = default;
  explicit basic_row_buffer(std::span<Row> values)
      : basic_row_buffer(values.data(), values.size_bytes(), 0, sizeof(Row),
                         values.size()) {}
  basic_row_buffer(Row* data, std::size_t extent_bytes, std::size_t offset_bytes,
                   std::size_t stride_bytes, std::size_t count)
      : data_(data),
        extent_bytes_(extent_bytes),
        offset_bytes_(offset_bytes),
        stride_bytes_(stride_bytes),
        count_(count),
        present_(true) {
    validate_extent(data, extent_bytes, offset_bytes, stride_bytes, count,
                    sizeof(Row), alignof(Row));
  }

  [[nodiscard]] bool present() const noexcept { return present_; }
  [[nodiscard]] cugeo_proj_status_buffer native() const noexcept {
    return {sizeof(cugeo_proj_status_buffer),
            0,
            reinterpret_cast<std::uint8_t*>(data_),
            extent_bytes_,
            offset_bytes_,
            stride_bytes_,
            count_};
  }

 private:
  Row* data_ = nullptr;
  std::size_t extent_bytes_ = 0;
  std::size_t offset_bytes_ = 0;
  std::size_t stride_bytes_ = sizeof(Row);
  std::size_t count_ = 0;
  bool present_ = false;
};

}  // namespace detail

using status_buffer = detail::basic_row_buffer<row_status>;
/// Optional per-row failure causes. A default-constructed buffer is absent.
using failure_buffer = detail::basic_row_buffer<row_failure>;

struct host_transform_io final {
  host_input_buffer x;
  host_input_buffer y;
  host_output_buffer out_x;
  host_output_buffer out_y;
  input_validity input;
  output_validity output;
  status_buffer status;
  failure_buffer failure_causes;
};

struct device_transform_io final {
  device_input_buffer x;
  device_input_buffer y;
  device_output_buffer out_x;
  device_output_buffer out_y;
  input_validity input;
  output_validity output;
  status_buffer status;
  failure_buffer failure_causes;
};

struct host_transform_io_3d final {
  host_input_buffer x;
  host_input_buffer y;
  host_input_buffer z;
  host_output_buffer out_x;
  host_output_buffer out_y;
  host_output_buffer out_z;
  input_validity input;
  output_validity output;
  status_buffer status;
  failure_buffer failure_causes;
};

struct device_transform_io_3d final {
  device_input_buffer x;
  device_input_buffer y;
  device_input_buffer z;
  device_output_buffer out_x;
  device_output_buffer out_y;
  device_output_buffer out_z;
  input_validity input;
  output_validity output;
  status_buffer status;
  failure_buffer failure_causes;
};

namespace detail {

template <typename Io>
class native_transform_io_3d final {
 public:
  explicit native_transform_io_3d(const Io& io)
      : input_(io.input.native()),
        output_(io.output.native()),
        failure_causes_(io.failure_causes.native()) {
    value_ = {sizeof(cugeo_proj_transform_io_3d),
              0,
              io.x.native(),
              io.y.native(),
              io.z.native(),
              io.out_x.native(),
              io.out_y.native(),
              io.out_z.native(),
              io.input.present() ? &input_ : nullptr,
              io.output.present() ? &output_ : nullptr,
              io.status.native(),
              io.failure_causes.present() ? &failure_causes_ : nullptr};
  }
  [[nodiscard]] const cugeo_proj_transform_io_3d* get() const noexcept {
    return &value_;
  }

 private:
  cugeo_proj_bitmap input_{};
  cugeo_proj_bitmap output_{};
  cugeo_proj_status_buffer failure_causes_{};
  cugeo_proj_transform_io_3d value_{};
};

// A route descriptor for rows of x and y: z and out_z stay zero-initialized,
// which a route of a two-dimensional pair requires.
template <typename Io>
class native_route_io_2d final {
 public:
  explicit native_route_io_2d(const Io& io)
      : input_(io.input.native()),
        output_(io.output.native()),
        failure_causes_(io.failure_causes.native()) {
    value_ = {sizeof(cugeo_proj_transform_io_3d),
              0,
              io.x.native(),
              io.y.native(),
              {},
              io.out_x.native(),
              io.out_y.native(),
              {},
              io.input.present() ? &input_ : nullptr,
              io.output.present() ? &output_ : nullptr,
              io.status.native(),
              io.failure_causes.present() ? &failure_causes_ : nullptr};
  }
  [[nodiscard]] const cugeo_proj_transform_io_3d* get() const noexcept {
    return &value_;
  }

 private:
  cugeo_proj_bitmap input_{};
  cugeo_proj_bitmap output_{};
  cugeo_proj_status_buffer failure_causes_{};
  cugeo_proj_transform_io_3d value_{};
};

template <typename Io>
class native_transform_io final {
 public:
  explicit native_transform_io(const Io& io)
      : input_(io.input.native()),
        output_(io.output.native()),
        failure_causes_(io.failure_causes.native()) {
    value_ = {sizeof(cugeo_proj_transform_io),
              0,
              io.x.native(),
              io.y.native(),
              io.out_x.native(),
              io.out_y.native(),
              io.input.present() ? &input_ : nullptr,
              io.output.present() ? &output_ : nullptr,
              io.status.native(),
              io.failure_causes.present() ? &failure_causes_ : nullptr};
  }

  [[nodiscard]] const cugeo_proj_transform_io* get() const noexcept { return &value_; }

 private:
  cugeo_proj_bitmap input_{};
  cugeo_proj_bitmap output_{};
  cugeo_proj_status_buffer failure_causes_{};
  cugeo_proj_transform_io value_{};
};

}  // namespace detail
}  // namespace cugeo::proj

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "dbf_columns.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "text_offsets.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/types.hpp>

#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>
#include <cuda/iterator>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda_runtime_api.h>

#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail::dbf {
namespace {

using u128 = unsigned __int128;
using i128 = __int128;

constexpr int kBlock = 256;

// Data error codes, in the low byte of the error key.
enum ErrorCode : unsigned {
  kBadNumber = 1,
  kNumberRange = 2,
  kFractionDigits = 3,
  kBadDate = 4,
  kBadLogical = 5,
  kBadUtf8 = 6,
  kUndefinedCp1252 = 7,
  kNonAscii = 8,
};

char const* reason(unsigned code) noexcept {
  switch (code) {
    case kBadNumber: return "malformed number";
    case kNumberRange: return "number outside the field's exact range";
    case kFractionDigits: return "more fractional digits than the field declares";
    case kBadDate: return "invalid YYYYMMDD date";
    case kBadLogical: return "invalid logical value";
    case kBadUtf8: return "invalid UTF-8 text";
    case kUndefinedCp1252: return "byte undefined in CP1252";
    case kNonAscii: return "non-ASCII text without a declared codepage";
    default: return "invalid value";
  }
}

struct Spec {
  std::uint32_t offset;
  std::uint32_t width;
  std::int32_t precision;
  std::int32_t scale;
  std::uint32_t column;
};

struct ColumnStatus {
  unsigned long long nulls;
  unsigned long long text_bytes;
};

// The complemented key makes atomicMax keep the smallest (row, column, code);
// zero means no error.
__device__ void report(unsigned long long* error, std::uint64_t row,
                       std::uint32_t column, unsigned code) {
  auto const key = (static_cast<unsigned long long>(row) << 24) |
                   (static_cast<unsigned long long>(column) << 8) | code;
  atomicMax(error, ~key);
}

__device__ std::uint8_t const* field_bytes(DeviceRecords const& records,
                                           std::uint64_t row, Spec const& spec) {
  auto const record = records.live != nullptr ? records.live[row] : row;
  return records.bytes + record * records.record_bytes + 1 + spec.offset;
}

__device__ bool pad(std::uint8_t c) { return c == ' ' || c == 0; }

__device__ void trim(std::uint8_t const* p, std::uint32_t width,
                     std::uint32_t& begin, std::uint32_t& end) {
  begin = 0;
  end = width;
  while (begin < end && pad(p[begin])) ++begin;
  while (end > begin && pad(p[end - 1])) --end;
}

// A character field ends at its first NUL (shapelib/GDAL); spaces are then
// trimmed at both ends.
__device__ void trim_text(std::uint8_t const* p, std::uint32_t width,
                          std::uint32_t& begin, std::uint32_t& end) {
  end = 0;
  while (end < width && p[end] != 0) ++end;
  begin = 0;
  while (begin < end && p[begin] == ' ') ++begin;
  while (end > begin && p[end - 1] == ' ') --end;
}

// Blank or '*'-filled numeric fields are NULL.
__device__ bool numeric_null(std::uint8_t const* p, std::uint32_t begin,
                             std::uint32_t end) {
  for (auto i = begin; i < end; ++i)
    if (p[i] != '*') return false;
  return true;
}

// One validity word per warp; every lane of the block must reach the ballot.
__device__ void publish_validity(::cudf::bitmask_type* mask, std::uint64_t row,
                                 std::uint64_t rows, bool valid,
                                 unsigned long long* nulls) {
  auto const ballot = __ballot_sync(0xffffffffu, valid);
  if ((threadIdx.x & 31u) != 0) return;
  if (row >= rows) return;
  mask[row / 32] = ballot;
  auto const in_range = rows - row < 32 ? rows - row : 32;
  auto const missing = in_range - static_cast<std::uint64_t>(__popc(ballot));
  if (missing != 0) atomicAdd(nulls, static_cast<unsigned long long>(missing));
}

// Exact decimal: [sign] digits [. digits] [(e|E) [sign] digits], scaled by
// 10^scale. The value must be exactly representable at the field's scale
// (digits past the scale, after applying the exponent, must be zeros) and
// hold at most `precision` significant digits there; exponent notation
// (e.g. 1.23456789000e+004 in N(19,11)) is accepted on the same terms.
__device__ unsigned parse_decimal(std::uint8_t const* p, std::uint32_t begin,
                                  std::uint32_t end, std::int32_t precision,
                                  std::int32_t scale, i128& out) {
  auto i = begin;
  bool negative = false;
  if (p[i] == '+' || p[i] == '-') {
    negative = p[i] == '-';
    ++i;
  }
  // Mantissa syntax, recording the first and last nonzero digit.
  std::int32_t digits = 0;      // mantissa digits seen
  std::int32_t fraction = 0;    // of which after the point
  std::int32_t first = -1;      // digit index of the first nonzero digit
  std::int32_t last = -1;       // digit index of the last nonzero digit
  std::uint32_t mantissa_end = i;
  bool point = false;
  for (; i < end; ++i) {
    auto const c = p[i];
    if (c == '.') {
      if (point) return kBadNumber;
      point = true;
      continue;
    }
    if (c < '0' || c > '9') break;
    if (c != '0') {
      if (first < 0) first = digits;
      last = digits;
    }
    ++digits;
    if (point) ++fraction;
  }
  mantissa_end = i;
  if (digits == 0) return kBadNumber;
  std::int32_t exponent = 0;
  if (i < end) {
    if (p[i] != 'e' && p[i] != 'E') return kBadNumber;
    ++i;
    bool exponent_negative = false;
    if (i < end && (p[i] == '+' || p[i] == '-')) {
      exponent_negative = p[i] == '-';
      ++i;
    }
    if (i == end) return kBadNumber;
    for (; i < end; ++i) {
      if (p[i] < '0' || p[i] > '9') return kBadNumber;
      exponent = exponent * 10 + (p[i] - '0');
      if (exponent > 1000) return kNumberRange;
    }
    if (exponent_negative) exponent = -exponent;
  }
  if (first < 0) {
    out = 0;
    return 0;
  }
  // value = M * 10^shift at the field's scale, where M is the digit run
  // first..last and shift counts the dropped trailing zeros.
  auto const length = last - first + 1;
  auto const shift = (digits - 1 - last) + exponent - fraction + scale;
  if (shift < 0) return kFractionDigits;
  if (length + shift > precision) return kNumberRange;
  i128 value = 0;
  std::int32_t index = 0;
  for (auto k = begin; k < mantissa_end; ++k) {
    auto const c = p[k];
    if (c < '0' || c > '9') continue;
    if (index >= first && index <= last) value = value * 10 + (c - '0');
    ++index;
  }
  for (std::int32_t k = 0; k < shift; ++k) value *= 10;
  out = negative ? -value : value;
  return 0;
}

__device__ int bit_length(u128 value) {
  auto const high = static_cast<std::uint64_t>(value >> 64);
  if (high != 0) return 128 - __clzll(static_cast<long long>(high));
  auto const low = static_cast<std::uint64_t>(value);
  return low == 0 ? 0 : 64 - __clzll(static_cast<long long>(low));
}

__device__ __constant__ std::uint64_t kPow10[20] = {
    1ull, 10ull, 100ull, 1000ull, 10000ull, 100000ull, 1000000ull,
    10000000ull, 100000000ull, 1000000000ull, 10000000000ull,
    100000000000ull, 1000000000000ull, 10000000000000ull,
    100000000000000ull, 1000000000000000ull, 10000000000000000ull,
    100000000000000000ull, 1000000000000000000ull,
    10000000000000000000ull};

__device__ __constant__ double kExact10[23] = {
    1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,  1e8,  1e9,  1e10, 1e11,
    1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};

// numerator / denominator (both nonzero) rounded to nearest-even binary64.
// The quotient is formed with 54 significant bits plus a sticky remainder.
__device__ double round_quotient(u128 numerator, std::uint64_t denominator) {
  auto const denominator_bits =
      64 - static_cast<int>(__clzll(static_cast<long long>(denominator)));
  // CUDA's __clzll is unsigned on ARM64/GCC. Scaling larger numerators
  // needs a negative shift, so keep the bit count and shift signed.
  auto shift = 53 + denominator_bits - bit_length(numerator);
  u128 quotient = 0;
  bool sticky = false;
  for (int attempt = 0; attempt < 2; ++attempt) {
    u128 scaled;
    sticky = false;
    if (shift >= 0) {
      scaled = numerator << shift;
    } else {
      scaled = numerator >> -shift;
      sticky = (scaled << -shift) != numerator;
    }
    quotient = scaled / denominator;
    sticky = sticky || (scaled % denominator) != 0;
    if (quotient >= (u128{1} << 53)) break;
    ++shift;
  }
  auto mantissa = static_cast<std::uint64_t>(quotient >> 1);
  auto const round = (static_cast<std::uint64_t>(quotient) & 1u) != 0;
  if (round && (sticky || (mantissa & 1u) != 0)) ++mantissa;
  if (mantissa == (std::uint64_t{1} << 53)) {
    mantissa >>= 1;
    --shift;
  }
  return ldexp(static_cast<double>(mantissa), 1 - shift);
}

// Correctly rounded decimal-to-binary64 for at most 19 significant digits and
// a decimal exponent within +-19 (the Clinger fast path covers +-22 for
// mantissas below 2^53). Anything else is a range error, never approximated.
__device__ unsigned parse_float(std::uint8_t const* p, std::uint32_t begin,
                                std::uint32_t end, double& out) {
  auto i = begin;
  bool negative = false;
  if (p[i] == '+' || p[i] == '-') {
    negative = p[i] == '-';
    ++i;
  }
  std::uint64_t mantissa = 0;
  int significant = 0;
  int pending = 0;         // zeros seen after a nonzero digit, not yet applied
  int integer_pending = 0; // pending zeros at the decimal point
  int position = 0;        // fraction digits seen
  int last = 0;            // fraction position of the last applied digit
  bool point = false;
  bool digits = false;
  for (; i < end; ++i) {
    auto const c = p[i];
    if (c == '.') {
      if (point) return kBadNumber;
      point = true;
      integer_pending = pending;
      continue;
    }
    if (c < '0' || c > '9') break;
    digits = true;
    if (point) ++position;
    auto const d = static_cast<std::uint64_t>(c - '0');
    if (d == 0) {
      if (significant > 0) ++pending;
      continue;
    }
    if (significant + pending + 1 > 19) return kNumberRange;
    for (; pending > 0; --pending, ++significant) mantissa *= 10;
    mantissa = mantissa * 10 + d;
    ++significant;
    if (point) last = position;
  }
  if (!digits) return kBadNumber;
  int exponent = last > 0 ? -last : (point ? integer_pending : pending);
  if (i < end) {
    if (p[i] != 'e' && p[i] != 'E') return kBadNumber;
    ++i;
    bool exponent_negative = false;
    if (i < end && (p[i] == '+' || p[i] == '-')) {
      exponent_negative = p[i] == '-';
      ++i;
    }
    if (i == end) return kBadNumber;
    int value = 0;
    for (; i < end; ++i) {
      if (p[i] < '0' || p[i] > '9') return kBadNumber;
      value = value * 10 + (p[i] - '0');
      if (value > 1000) return kNumberRange;
    }
    exponent += exponent_negative ? -value : value;
  }
  double magnitude;
  if (mantissa == 0) {
    magnitude = 0.0;
  } else if (mantissa < (std::uint64_t{1} << 53) && exponent >= -22 &&
             exponent <= 22) {
    magnitude = exponent >= 0
                    ? static_cast<double>(mantissa) * kExact10[exponent]
                    : static_cast<double>(mantissa) / kExact10[-exponent];
  } else if (exponent >= 0 && exponent <= 19) {
    magnitude = round_quotient(u128{mantissa} * kPow10[exponent], 1);
  } else if (exponent < 0 && exponent >= -19) {
    magnitude = round_quotient(u128{mantissa}, kPow10[-exponent]);
  } else {
    return kNumberRange;
  }
  out = negative ? -magnitude : magnitude;
  return 0;
}

// Days from 1970-01-01 of a proleptic Gregorian date (Hinnant).
__device__ std::int32_t days_from_civil(int y, unsigned m, unsigned d) {
  y -= m <= 2;
  auto const era = (y >= 0 ? y : y - 399) / 400;
  auto const yoe = static_cast<unsigned>(y - era * 400);
  auto const doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
  auto const doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
  return era * 146097 + static_cast<int>(doe) - 719468;
}

__device__ unsigned parse_date(std::uint8_t const* p, bool& valid,
                               std::int32_t& out) {
  bool blank = true;
  for (int k = 0; k < 8; ++k)
    if (!(p[k] == ' ' || p[k] == '0' || p[k] == 0)) blank = false;
  if (blank) {
    valid = false;
    return 0;
  }
  int value[8];
  for (int k = 0; k < 8; ++k) {
    if (p[k] < '0' || p[k] > '9') return kBadDate;
    value[k] = p[k] - '0';
  }
  auto const y = value[0] * 1000 + value[1] * 100 + value[2] * 10 + value[3];
  auto const m = static_cast<unsigned>(value[4] * 10 + value[5]);
  auto const d = static_cast<unsigned>(value[6] * 10 + value[7]);
  constexpr unsigned kDays[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
  auto const leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
  if (y < 1 || m < 1 || m > 12 || d < 1 ||
      d > kDays[m - 1] + (m == 2 && leap ? 1u : 0u))
    return kBadDate;
  out = days_from_civil(y, m, d);
  valid = true;
  return 0;
}

template <FieldKind Kind, class T>
__global__ void parse_fixed_kernel(DeviceRecords records, Spec spec, T* values,
                                   ::cudf::bitmask_type* mask,
                                   ColumnStatus* status,
                                   unsigned long long* error) {
  auto const row =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  bool valid = false;
  if (row < records.rows) {
    auto const* p = field_bytes(records, row, spec);
    T value{};
    unsigned code = 0;
    if constexpr (Kind == FieldKind::Date) {
      std::int32_t days = 0;
      code = parse_date(p, valid, days);
      value = T{days};
    } else if constexpr (Kind == FieldKind::Logical) {
      auto const c = p[0];
      if (c == 'T' || c == 't' || c == 'Y' || c == 'y') {
        value = 1;
        valid = true;
      } else if (c == 'F' || c == 'f' || c == 'N' || c == 'n') {
        valid = true;
      } else if (!(c == '?' || c == ' ' || c == 0)) {
        code = kBadLogical;
      }
    } else {
      std::uint32_t begin, end;
      trim(p, spec.width, begin, end);
      if (begin != end && !numeric_null(p, begin, end)) {
        if constexpr (Kind == FieldKind::Float64) {
          double parsed = 0.0;
          code = parse_float(p, begin, end, parsed);
          if (code == 0) value = parsed;
        } else {
          i128 parsed = 0;
          code = parse_decimal(p, begin, end, spec.precision, spec.scale,
                               parsed);
          if (code == 0) value = static_cast<T>(parsed);
        }
        valid = code == 0;
      }
    }
    if (code != 0) {
      report(error, row, spec.column, code);
      valid = false;
      value = T{};
    }
    values[row] = value;
  }
  publish_validity(mask, row, records.rows, valid, &status->nulls);
}

// Transcodes one trimmed text field to UTF-8. Returns the output length and
// writes it when `out` is not null.
__device__ std::uint32_t transcode(std::uint8_t const* p, std::uint32_t begin,
                                   std::uint32_t end, std::uint32_t codepage,
                                   char* out, unsigned& code) {
  std::uint32_t length = 0;
  auto const put = [&](std::uint32_t scalar) {
    if (scalar < 0x80) {
      if (out) out[length] = static_cast<char>(scalar);
      length += 1;
    } else if (scalar < 0x800) {
      if (out) {
        out[length] = static_cast<char>(0xC0 | (scalar >> 6));
        out[length + 1] = static_cast<char>(0x80 | (scalar & 0x3F));
      }
      length += 2;
    } else {
      if (out) {
        out[length] = static_cast<char>(0xE0 | (scalar >> 12));
        out[length + 1] = static_cast<char>(0x80 | ((scalar >> 6) & 0x3F));
        out[length + 2] = static_cast<char>(0x80 | (scalar & 0x3F));
      }
      length += 3;
    }
  };
  if (codepage == CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_UTF8) {
    for (auto i = begin; i < end;) {
      auto const b = p[i];
      std::uint32_t n = 0, minimum = 0, scalar = 0;
      if (b < 0x80) {
        n = 0;
      } else if (b >= 0xC2 && b < 0xE0) {
        n = 1; minimum = 0x80; scalar = b & 0x1F;
      } else if (b >= 0xE0 && b < 0xF0) {
        n = 2; minimum = 0x800; scalar = b & 0x0F;
      } else if (b >= 0xF0 && b < 0xF5) {
        n = 3; minimum = 0x10000; scalar = b & 0x07;
      } else {
        code = kBadUtf8;
        return 0;
      }
      if (n != 0) {
        if (end - i <= n) {
          code = kBadUtf8;
          return 0;
        }
        for (std::uint32_t k = 1; k <= n; ++k) {
          auto const c = p[i + k];
          if ((c & 0xC0) != 0x80) {
            code = kBadUtf8;
            return 0;
          }
          scalar = (scalar << 6) | (c & 0x3F);
        }
        if (scalar < minimum || scalar > 0x10FFFF ||
            (scalar >= 0xD800 && scalar <= 0xDFFF)) {
          code = kBadUtf8;
          return 0;
        }
      }
      if (out)
        for (std::uint32_t k = 0; k <= n; ++k)
          out[length + k] = static_cast<char>(p[i + k]);
      length += n + 1;
      i += n + 1;
    }
    return length;
  }
  for (auto i = begin; i < end; ++i) {
    auto const b = p[i];
    if (b < 0x80) {
      put(b);
    } else if (codepage == CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_LATIN1) {
      put(b);
    } else if (codepage == CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_CP1252) {
      auto const scalar = cp1252_scalar(b);
      if (scalar == 0) {
        code = kUndefinedCp1252;
        return 0;
      }
      put(scalar);
    } else {
      code = kNonAscii;
      return 0;
    }
  }
  return length;
}

__global__ void text_length_kernel(DeviceRecords records, Spec spec,
                                   std::uint32_t codepage,
                                   std::int64_t* lengths,
                                   ::cudf::bitmask_type* mask,
                                   ColumnStatus* status,
                                   unsigned long long* error) {
  auto const row =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  bool valid = false;
  if (row < records.rows) {
    auto const* p = field_bytes(records, row, spec);
    std::uint32_t begin, end;
    trim_text(p, spec.width, begin, end);
    std::uint32_t length = 0;
    if (begin != end) {
      unsigned code = 0;
      length = transcode(p, begin, end, codepage, nullptr, code);
      if (code != 0) {
        report(error, row, spec.column, code);
        length = 0;
      } else {
        valid = true;
      }
    }
    lengths[row] = length;
  }
  if (row == records.rows) lengths[row] = 0;
  publish_validity(mask, row, records.rows, valid, &status->nulls);
}

__global__ void text_total_kernel(std::int64_t const* offsets,
                                  std::uint64_t rows, ColumnStatus* status) {
  status->text_bytes = static_cast<unsigned long long>(offsets[rows]);
}

// Rows' chars, and with `narrow` set their Int32 offsets (rows + 1 threads).
__global__ void text_write_kernel(DeviceRecords records, Spec spec,
                                  std::uint32_t codepage,
                                  std::int64_t const* offsets64,
                                  std::int32_t* narrow, char* chars) {
  auto const row =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row > records.rows) return;
  if (narrow != nullptr) narrow[row] = static_cast<std::int32_t>(offsets64[row]);
  if (row == records.rows) return;
  auto const length = offsets64[row + 1] - offsets64[row];
  if (length == 0) return;
  auto const* p = field_bytes(records, row, spec);
  std::uint32_t begin, end;
  trim_text(p, spec.width, begin, end);
  unsigned code = 0;
  (void)transcode(p, begin, end, codepage, chars + offsets64[row], code);
}

unsigned grid(std::uint64_t threads) {
  return static_cast<unsigned>((threads + kBlock - 1) / kBlock);
}

struct Pending {
  FieldKind kind{};
  rmm::device_buffer values;
  rmm::device_buffer mask;
  std::optional<rmm::device_uvector<std::int64_t>> offsets64;
  ::cudf::data_type type{};
};

template <FieldKind Kind, class T>
void launch_fixed(DeviceRecords const& records, Spec const& spec,
                  Pending& pending, ColumnStatus* status,
                  unsigned long long* error, ::cuda::stream_ref stream,
                  rmm::device_async_resource_ref resource) {
  pending.values = rmm::device_buffer{records.rows * sizeof(T), stream, resource};
  if (records.rows == 0) return;
  parse_fixed_kernel<Kind, T><<<grid(records.rows), kBlock, 0, stream.get()>>>(
      records, spec, static_cast<T*>(pending.values.data()),
      static_cast<::cudf::bitmask_type*>(pending.mask.data()), status, error);
  require_cuda(cudaGetLastError(), "DBF field kernel launch");
}

}

namespace {

__global__ void extract_flags_kernel(std::uint8_t const* chunk,
                                     std::uint64_t chunk_offset,
                                     std::uint64_t chunk_bytes,
                                     std::uint64_t record_bytes,
                                     std::uint64_t first, std::uint64_t count,
                                     std::uint8_t* flags) {
  auto const index =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= count) return;
  auto const record = first + index;
  auto const at = record * record_bytes - chunk_offset;
  if (at < chunk_bytes) flags[record] = chunk[at];
}

// flag byte -> live (1) / deleted (0); an invalid byte records its record.
__global__ void live_flags_kernel(std::uint8_t const* raw, std::uint64_t records,
                                  std::uint8_t* live,
                                  unsigned long long* invalid) {
  auto const record =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (record >= records) return;
  auto const flag = raw[record];
  live[record] = flag == ' ' ? 1 : 0;
  if (flag != ' ' && flag != '*') atomicMin(invalid, record);
}

}

void extract_flags(std::uint8_t const* chunk, std::uint64_t chunk_offset,
                   std::uint64_t chunk_bytes, std::uint64_t record_bytes,
                   std::uint64_t records, std::uint8_t* flags,
                   ::cuda::stream_ref stream) {
  if (chunk_bytes == 0 || records == 0) return;
  // Records whose flag byte r * record_bytes lies in the chunk.
  auto const first = (chunk_offset + record_bytes - 1) / record_bytes;
  auto const end = std::min(records,
                            (chunk_offset + chunk_bytes + record_bytes - 1) / record_bytes);
  if (first >= end) return;
  auto const count = end - first;
  extract_flags_kernel<<<grid(count), kBlock, 0, stream.get()>>>(
      chunk, chunk_offset, chunk_bytes, record_bytes, first, count, flags);
  require_cuda(cudaGetLastError(), "DBF deletion flag kernel launch");
}

LiveRows select_live(std::uint8_t const* flags, std::uint64_t records,
                     ::cuda::stream_ref stream,
                     rmm::device_async_resource_ref resource) {
  LiveRows result;
  if (records == 0) return result;
  // [invalid record (min)][selected count][live flags x records]
  rmm::device_buffer block{16 + records, stream, resource};
  auto* invalid = static_cast<unsigned long long*>(block.data());
  auto* selected = reinterpret_cast<std::uint64_t*>(invalid + 1);
  auto* live_flags = reinterpret_cast<std::uint8_t*>(invalid + 2);
  require_cuda(cudaMemsetAsync(invalid, 0xFF, sizeof(*invalid), stream.get()),
               "DBF deletion flag clear");
  live_flags_kernel<<<grid(records), kBlock, 0, stream.get()>>>(
      flags, records, live_flags, invalid);
  require_cuda(cudaGetLastError(), "DBF deletion flag kernel launch");
  result.live = rmm::device_buffer{records * sizeof(std::uint64_t), stream, resource};
  auto const ordinals = ::cuda::counting_iterator<std::uint64_t>{0};
  auto* out = static_cast<std::uint64_t*>(result.live.data());
  std::size_t temp_bytes = 0;
  require_cuda(cub::DeviceSelect::Flagged(nullptr, temp_bytes, ordinals, live_flags,
                                          out, selected,
                                          static_cast<std::int64_t>(records),
                                          stream.get()),
               "DBF live-row selection size");
  rmm::device_buffer temp{temp_bytes, stream, resource};
  require_cuda(cub::DeviceSelect::Flagged(temp.data(), temp_bytes, ordinals,
                                          live_flags, out, selected,
                                          static_cast<std::int64_t>(records),
                                          stream.get()),
               "DBF live-row selection");
  std::uint64_t host[2];
  require_cuda(cudaMemcpyAsync(host, block.data(), sizeof(host),
                               cudaMemcpyDeviceToHost, stream.get()),
               "DBF live-row count download");
  require_cuda(cudaStreamSynchronize(stream.get()), "DBF live-row selection");
  if (host[0] != ~std::uint64_t{0})
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR,
                      "invalid .dbf deletion flag at record " + std::to_string(host[0]));
  result.rows = host[1];
  if (result.rows == records) result.live = rmm::device_buffer{};
  return result;
}

std::vector<std::unique_ptr<::cudf::column>> read_columns(
    DeviceRecords const& records, std::span<Field const* const> fields,
    std::uint32_t codepage, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource) {
  if (records.rows > static_cast<std::uint64_t>(
                         std::numeric_limits<::cudf::size_type>::max()))
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "DBF rows exceed the column row bound");
  auto const count = fields.size();
  // [error][ColumnStatus x count], zeroed.
  auto const status_bytes = sizeof(unsigned long long) + count * sizeof(ColumnStatus);
  rmm::device_buffer status_block{status_bytes, stream, resource};
  require_cuda(cudaMemsetAsync(status_block.data(), 0, status_bytes, stream.get()),
               "DBF status clear");
  auto* error = static_cast<unsigned long long*>(status_block.data());
  auto* statuses = reinterpret_cast<ColumnStatus*>(error + 1);
  auto const mask_bytes = ::cudf::bitmask_allocation_size_bytes(
      static_cast<::cudf::size_type>(records.rows));

  std::vector<Pending> pending(count);
  rmm::device_buffer scan_scratch;
  for (std::size_t index = 0; index < count; ++index) {
    auto const& field = *fields[index];
    Spec const spec{field.offset, field.width, field.precision, field.scale,
                    static_cast<std::uint32_t>(index)};
    auto& column = pending[index];
    column.kind = field.kind;
    column.mask = rmm::device_buffer{mask_bytes, stream, resource};
    require_cuda(cudaMemsetAsync(column.mask.data(), 0, mask_bytes, stream.get()),
                 "DBF validity clear");
    auto* status = statuses + index;
    switch (field.kind) {
      case FieldKind::Int32:
        column.type = ::cudf::data_type{::cudf::type_id::INT32};
        launch_fixed<FieldKind::Int32, std::int32_t>(
            records, Spec{spec.offset, spec.width, 9, 0, spec.column}, column,
            status, error, stream, resource);
        break;
      case FieldKind::Int64:
        column.type = ::cudf::data_type{::cudf::type_id::INT64};
        launch_fixed<FieldKind::Int64, std::int64_t>(
            records, Spec{spec.offset, spec.width, 18, 0, spec.column}, column,
            status, error, stream, resource);
        break;
      case FieldKind::Decimal64:
        column.type = ::cudf::data_type{::cudf::type_id::DECIMAL64,
                                      numeric::scale_type{-field.scale}};
        launch_fixed<FieldKind::Decimal64, std::int64_t>(
            records, spec, column, status, error, stream, resource);
        break;
      case FieldKind::Decimal128:
        column.type = ::cudf::data_type{::cudf::type_id::DECIMAL128,
                                      numeric::scale_type{-field.scale}};
        launch_fixed<FieldKind::Decimal128, i128>(records, spec, column, status,
                                                  error, stream, resource);
        break;
      case FieldKind::Float64:
        column.type = ::cudf::data_type{::cudf::type_id::FLOAT64};
        launch_fixed<FieldKind::Float64, double>(records, spec, column, status,
                                                 error, stream, resource);
        break;
      case FieldKind::Date:
        column.type = ::cudf::data_type{::cudf::type_id::TIMESTAMP_DAYS};
        launch_fixed<FieldKind::Date, std::int32_t>(records, spec, column,
                                                    status, error, stream,
                                                    resource);
        break;
      case FieldKind::Logical:
        column.type = ::cudf::data_type{::cudf::type_id::BOOL8};
        launch_fixed<FieldKind::Logical, std::uint8_t>(records, spec, column,
                                                       status, error, stream,
                                                       resource);
        break;
      case FieldKind::Text: {
        column.type = ::cudf::data_type{::cudf::type_id::STRING};
        auto const entries = records.rows + 1;
        rmm::device_buffer lengths{entries * sizeof(std::int64_t), stream, resource};
        column.offsets64.emplace(entries, stream, resource);
        text_length_kernel<<<grid(entries), kBlock, 0, stream.get()>>>(
            records, spec, codepage, static_cast<std::int64_t*>(lengths.data()),
            static_cast<::cudf::bitmask_type*>(column.mask.data()), status, error);
        require_cuda(cudaGetLastError(), "DBF text length kernel launch");
        auto* in = static_cast<std::int64_t const*>(lengths.data());
        auto* out = column.offsets64->data();
        std::size_t temp_bytes = 0;
        require_cuda(cub::DeviceScan::ExclusiveSum(nullptr, temp_bytes, in, out,
                                                   entries, stream.get()),
                     "DBF text offset scan size");
        if (scan_scratch.size() < temp_bytes)
          scan_scratch = rmm::device_buffer{temp_bytes, stream, resource};
        require_cuda(cub::DeviceScan::ExclusiveSum(scan_scratch.data(), temp_bytes,
                                                   in, out, entries, stream.get()),
                     "DBF text offset scan");
        text_total_kernel<<<1, 1, 0, stream.get()>>>(out, records.rows, status);
        require_cuda(cudaGetLastError(), "DBF text total kernel launch");
        break;
      }
      case FieldKind::Opaque:
        throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "opaque DBF field");
    }
  }

  // The one synchronization of a read: errors, null counts, text sizes.
  std::vector<unsigned char> host(status_bytes);
  require_cuda(cudaMemcpyAsync(host.data(), status_block.data(), status_bytes,
                               cudaMemcpyDeviceToHost, stream.get()),
               "DBF status download");
  require_cuda(cudaStreamSynchronize(stream.get()), "DBF parse");
  unsigned long long error_key;
  std::memcpy(&error_key, host.data(), sizeof(error_key));
  if (error_key != 0) {
    auto const key = ~error_key;
    auto const row = key >> 24;
    auto const column = static_cast<std::size_t>((key >> 8) & 0xFFFF);
    auto const code = static_cast<unsigned>(key & 0xFF);
    auto const name = column < count ? fields[column]->name : std::string{"?"};
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "invalid .dbf value in field " + name +
                                          " at row " + std::to_string(row) +
                                          ": " + reason(code));
  }
  std::vector<ColumnStatus> host_status(count);
  if (count != 0)
    std::memcpy(host_status.data(), host.data() + sizeof(unsigned long long),
                count * sizeof(ColumnStatus));

  std::vector<std::unique_ptr<::cudf::column>> result;
  result.reserve(count);
  auto const rows = static_cast<::cudf::size_type>(records.rows);
  for (std::size_t index = 0; index < count; ++index) {
    auto& column = pending[index];
    auto const nulls = static_cast<::cudf::size_type>(host_status[index].nulls);
    auto mask = nulls != 0 ? std::move(column.mask) : rmm::device_buffer{};
    if (column.kind != FieldKind::Text) {
      result.push_back(std::make_unique<::cudf::column>(
          column.type, rows, std::move(column.values), std::move(mask), nulls));
      continue;
    }
    auto const total = host_status[index].text_bytes;
    rmm::device_buffer chars{static_cast<std::size_t>(total), stream, resource};
    Spec const spec{fields[index]->offset, fields[index]->width, 0, 0,
                    static_cast<std::uint32_t>(index)};
    auto const* offsets64 = column.offsets64->data();
    auto offsets = text_offsets_column(*column.offsets64,
                                       static_cast<std::int64_t>(total), stream,
                                       resource);
    text_write_kernel<<<grid(records.rows + 1), kBlock, 0, stream.get()>>>(
        records, spec, codepage, offsets64, offsets.narrow,
        static_cast<char*>(chars.data()));
    require_cuda(cudaGetLastError(), "DBF text write kernel launch");
    result.push_back(::cudf::make_strings_column(rows, std::move(offsets.column),
                                               std::move(chars), nulls,
                                               std::move(mask)));
  }
  return result;
}

}

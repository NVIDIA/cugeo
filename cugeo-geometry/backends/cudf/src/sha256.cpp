// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "sha256.hpp"

#include <algorithm>
#include <bit>
#include <cstring>

#if defined(__linux__) && defined(__aarch64__)
#include <arm_neon.h>
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

namespace cugeo::geometry::cudf::detail {
namespace {

constexpr std::array<std::uint32_t, 64> kRoundConstants{
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U,
    0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
    0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
    0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
    0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
    0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
    0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
    0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
    0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U,
    0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U,
    0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
    0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U};

#if defined(__linux__) && defined(__aarch64__)
__attribute__((target("+crypto")))
void compress_sha2(std::array<std::uint32_t, 8>& state,
                   const std::uint8_t* block) noexcept {
  auto abcd = vld1q_u32(state.data());
  auto efgh = vld1q_u32(state.data() + 4);
  const auto initial_abcd = abcd;
  const auto initial_efgh = efgh;
  uint32x4_t message[4];
  for (unsigned i = 0; i < 4; ++i)
    message[i] = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block + 16 * i)));
  for (unsigned round = 0; round < 16; ++round) {
    const auto i = round % 4;
    const auto words = vaddq_u32(message[i], vld1q_u32(kRoundConstants.data() + 4 * round));
    const auto previous_abcd = abcd;
    abcd = vsha256hq_u32(abcd, efgh, words);
    efgh = vsha256h2q_u32(efgh, previous_abcd, words);
    if (round < 12)
      message[i] = vsha256su1q_u32(vsha256su0q_u32(message[i], message[(i + 1) % 4]),
                                   message[(i + 2) % 4], message[(i + 3) % 4]);
  }
  vst1q_u32(state.data(), vaddq_u32(abcd, initial_abcd));
  vst1q_u32(state.data() + 4, vaddq_u32(efgh, initial_efgh));
}
#endif

[[nodiscard]] constexpr std::uint32_t load_be32(
    const std::uint8_t* bytes) noexcept {
  return (static_cast<std::uint32_t>(bytes[0]) << 24U) |
         (static_cast<std::uint32_t>(bytes[1]) << 16U) |
         (static_cast<std::uint32_t>(bytes[2]) << 8U) |
         static_cast<std::uint32_t>(bytes[3]);
}

constexpr void store_be32(std::uint32_t value, std::uint8_t* bytes) noexcept {
  bytes[0] = static_cast<std::uint8_t>(value >> 24U);
  bytes[1] = static_cast<std::uint8_t>(value >> 16U);
  bytes[2] = static_cast<std::uint8_t>(value >> 8U);
  bytes[3] = static_cast<std::uint8_t>(value);
}

constexpr void store_be64(std::uint64_t value, std::uint8_t* bytes) noexcept {
  for (std::size_t index = 0; index < 8; ++index) {
    bytes[index] = static_cast<std::uint8_t>(value >> (56U - index * 8U));
  }
}

}

Sha256::Sha256() noexcept { reset(); }

void Sha256::reset() noexcept {
  state_ = {0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
            0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U};
  buffer_.fill(0);
  total_bytes_ = 0;
  buffered_bytes_ = 0;
}

void Sha256::update(const void* bytes, std::size_t size) noexcept {
  update(std::span<const std::byte>(static_cast<const std::byte*>(bytes), size));
}

void Sha256::update(std::span<const std::byte> bytes) noexcept {
  if (bytes.empty()) {
    return;
  }
  const auto* input = reinterpret_cast<const std::uint8_t*>(bytes.data());
  std::size_t remaining = bytes.size();
  total_bytes_ += static_cast<std::uint64_t>(remaining);

  if (buffered_bytes_ != 0) {
    const std::size_t copied =
        std::min(remaining, buffer_.size() - buffered_bytes_);
    std::memcpy(buffer_.data() + buffered_bytes_, input, copied);
    buffered_bytes_ += copied;
    input += copied;
    remaining -= copied;
    if (buffered_bytes_ == buffer_.size()) {
      transform(buffer_.data());
      buffered_bytes_ = 0;
    }
  }

  while (remaining >= buffer_.size()) {
    transform(input);
    input += buffer_.size();
    remaining -= buffer_.size();
  }

  if (remaining != 0) {
    std::memcpy(buffer_.data(), input, remaining);
    buffered_bytes_ = remaining;
  }
}

void Sha256::update(std::string_view bytes) noexcept {
  update(std::as_bytes(std::span{bytes.data(), bytes.size()}));
}

Sha256Digest Sha256::digest() const noexcept {
  Sha256 copy = *this;
  return copy.finalize_in_place();
}

cugeo_geometry_cudf_digest256 Sha256::finish() const noexcept {
  const Sha256Digest result = digest();
  cugeo_geometry_cudf_digest256 output{};
  std::memcpy(output.bytes, result.data(), result.size());
  return output;
}

Sha256Digest Sha256::hash(std::span<const std::byte> bytes) noexcept {
  Sha256 hash;
  hash.update(bytes);
  return hash.digest();
}

Sha256Digest Sha256::hash(std::string_view bytes) noexcept {
  Sha256 hash;
  hash.update(bytes);
  return hash.digest();
}

void Sha256::transform(const std::uint8_t block[64]) noexcept {
#if defined(__linux__) && defined(__aarch64__)
  static const bool accelerated = std::endian::native == std::endian::little &&
      (getauxval(AT_HWCAP) & (HWCAP_SHA2 | HWCAP_ASIMD)) == (HWCAP_SHA2 | HWCAP_ASIMD);
  if (accelerated) {
    compress_sha2(state_, block);
    return;
  }
#endif
  std::array<std::uint32_t, 64> words{};
  for (std::size_t index = 0; index < 16; ++index) {
    words[index] = load_be32(block + index * 4);
  }
  for (std::size_t index = 16; index < words.size(); ++index) {
    const std::uint32_t s0 = std::rotr(words[index - 15], 7) ^
                             std::rotr(words[index - 15], 18) ^
                             (words[index - 15] >> 3U);
    const std::uint32_t s1 = std::rotr(words[index - 2], 17) ^
                             std::rotr(words[index - 2], 19) ^
                             (words[index - 2] >> 10U);
    words[index] = words[index - 16] + s0 + words[index - 7] + s1;
  }

  std::uint32_t a = state_[0];
  std::uint32_t b = state_[1];
  std::uint32_t c = state_[2];
  std::uint32_t d = state_[3];
  std::uint32_t e = state_[4];
  std::uint32_t f = state_[5];
  std::uint32_t g = state_[6];
  std::uint32_t h = state_[7];

  for (std::size_t index = 0; index < words.size(); ++index) {
    const std::uint32_t sum1 = std::rotr(e, 6) ^ std::rotr(e, 11) ^
                               std::rotr(e, 25);
    const std::uint32_t choose = (e & f) ^ ((~e) & g);
    const std::uint32_t temp1 =
        h + sum1 + choose + kRoundConstants[index] + words[index];
    const std::uint32_t sum0 = std::rotr(a, 2) ^ std::rotr(a, 13) ^
                               std::rotr(a, 22);
    const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
    const std::uint32_t temp2 = sum0 + majority;

    h = g;
    g = f;
    f = e;
    e = d + temp1;
    d = c;
    c = b;
    b = a;
    a = temp1 + temp2;
  }

  state_[0] += a;
  state_[1] += b;
  state_[2] += c;
  state_[3] += d;
  state_[4] += e;
  state_[5] += f;
  state_[6] += g;
  state_[7] += h;
}

Sha256Digest Sha256::finalize_in_place() noexcept {
  const std::uint64_t bit_count = total_bytes_ * 8U;
  buffer_[buffered_bytes_++] = 0x80U;
  if (buffered_bytes_ > 56) {
    std::fill(buffer_.begin() + static_cast<std::ptrdiff_t>(buffered_bytes_),
              buffer_.end(), 0);
    transform(buffer_.data());
    buffered_bytes_ = 0;
  }
  std::fill(buffer_.begin() + static_cast<std::ptrdiff_t>(buffered_bytes_),
            buffer_.begin() + 56, 0);
  store_be64(bit_count, buffer_.data() + 56);
  transform(buffer_.data());

  Sha256Digest output{};
  for (std::size_t index = 0; index < state_.size(); ++index) {
    store_be32(state_[index], output.data() + index * 4);
  }
  return output;
}

}

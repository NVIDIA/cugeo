// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// SHA-256 of the exact nvTIFF extension module, recorded in its identity.
// Part of nvimgcodec.cpp's translation unit; uses its io_common helpers.

namespace {

constexpr uint32_t kSha256RoundConstants[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b,
    0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01,
    0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7,
    0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
    0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152,
    0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
    0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
    0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819,
    0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08,
    0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f,
    0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

constexpr uint32_t rotate_right(uint32_t value, unsigned shift) noexcept {
  return (value >> shift) | (value << (32 - shift));
}

struct Sha256 {
  uint32_t state[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372,
                       0xa54ff53a, 0x510e527f, 0x9b05688c,
                       0x1f83d9ab, 0x5be0cd19};
  uint64_t total_bytes = 0;
  uint8_t block[64]{};
  size_t block_bytes = 0;

  void transform(const uint8_t *input) noexcept {
    uint32_t words[64]{};
    for (size_t index = 0; index < 16; ++index) {
      words[index] = (static_cast<uint32_t>(input[index * 4]) << 24) |
                     (static_cast<uint32_t>(input[index * 4 + 1]) << 16) |
                     (static_cast<uint32_t>(input[index * 4 + 2]) << 8) |
                     static_cast<uint32_t>(input[index * 4 + 3]);
    }
    for (size_t index = 16; index < 64; ++index) {
      const uint32_t left = words[index - 15];
      const uint32_t right = words[index - 2];
      const uint32_t sigma0 = rotate_right(left, 7) ^ rotate_right(left, 18) ^
                              (left >> 3);
      const uint32_t sigma1 = rotate_right(right, 17) ^
                              rotate_right(right, 19) ^ (right >> 10);
      words[index] = words[index - 16] + sigma0 + words[index - 7] + sigma1;
    }
    uint32_t a = state[0];
    uint32_t b = state[1];
    uint32_t c = state[2];
    uint32_t d = state[3];
    uint32_t e = state[4];
    uint32_t f = state[5];
    uint32_t g = state[6];
    uint32_t h = state[7];
    for (size_t index = 0; index < 64; ++index) {
      const uint32_t sum1 = rotate_right(e, 6) ^ rotate_right(e, 11) ^
                            rotate_right(e, 25);
      const uint32_t choice = (e & f) ^ ((~e) & g);
      const uint32_t temporary1 =
          h + sum1 + choice + kSha256RoundConstants[index] + words[index];
      const uint32_t sum0 = rotate_right(a, 2) ^ rotate_right(a, 13) ^
                            rotate_right(a, 22);
      const uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t temporary2 = sum0 + majority;
      h = g;
      g = f;
      f = e;
      e = d + temporary1;
      d = c;
      c = b;
      b = a;
      a = temporary1 + temporary2;
    }
    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
  }

  bool update(const uint8_t *input, size_t size) noexcept {
    if (size > std::numeric_limits<uint64_t>::max() - total_bytes) return false;
    total_bytes += size;
    while (size != 0) {
      const size_t copied = std::min(size, sizeof(block) - block_bytes);
      std::memcpy(block + block_bytes, input, copied);
      block_bytes += copied;
      input += copied;
      size -= copied;
      if (block_bytes == sizeof(block)) {
        transform(block);
        block_bytes = 0;
      }
    }
    return true;
  }

  bool finish(uint8_t output[32]) noexcept {
    if (total_bytes > std::numeric_limits<uint64_t>::max() / 8) return false;
    const uint64_t total_bits = total_bytes * 8;
    block[block_bytes++] = 0x80;
    if (block_bytes > 56) {
      std::memset(block + block_bytes, 0, sizeof(block) - block_bytes);
      transform(block);
      block_bytes = 0;
    }
    std::memset(block + block_bytes, 0, 56 - block_bytes);
    for (size_t index = 0; index < 8; ++index)
      block[63 - index] = static_cast<uint8_t>(total_bits >> (index * 8));
    transform(block);
    for (size_t index = 0; index < 8; ++index) {
      output[index * 4] = static_cast<uint8_t>(state[index] >> 24);
      output[index * 4 + 1] = static_cast<uint8_t>(state[index] >> 16);
      output[index * 4 + 2] = static_cast<uint8_t>(state[index] >> 8);
      output[index * 4 + 3] = static_cast<uint8_t>(state[index]);
    }
    return true;
  }
};

bool sha256_file(const char *path, uint8_t output[32], char *error,
                 size_t error_capacity) noexcept {
  const int descriptor = open(path, O_RDONLY | O_CLOEXEC);
  if (descriptor < 0) {
    set_detail_error(error, error_capacity,
                     "open exact nvTIFF extension for SHA-256 failed: %s",
                     std::strerror(errno));
    return false;
  }
  Sha256 digest;
  uint8_t buffer[64 * 1024];
  bool success = true;
  while (success) {
    const ssize_t count = read(descriptor, buffer, sizeof(buffer));
    if (count > 0) {
      success = digest.update(buffer, static_cast<size_t>(count));
    } else if (count == 0) {
      break;
    } else if (errno != EINTR) {
      set_detail_error(error, error_capacity,
                       "read exact nvTIFF extension for SHA-256 failed: %s",
                       std::strerror(errno));
      success = false;
    }
  }
  const int close_status = close(descriptor);
  if (success && close_status != 0) {
    set_detail_error(error, error_capacity,
                     "close exact nvTIFF extension after SHA-256 failed: %s",
                     std::strerror(errno));
    success = false;
  }
  if (success && !digest.finish(output)) {
    set_detail_error(error, error_capacity,
                     "exact nvTIFF extension is too large to hash: %s", path);
    success = false;
  }
  return success;
}

}  // namespace

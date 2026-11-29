// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/proj/proj.h>

#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct short_error {
  uint32_t abi_size;
  uint32_t code;
} short_error;

static int fail(const char *message) {
  fprintf(stderr, "error ABI test: %s\n", message);
  return 1;
}

static int rejects_mismatched_error(cugeo_proj_error *error,
                                    const void *error_before,
                                    size_t error_bytes) {
  unsigned char output[32];
  unsigned char output_before[sizeof(output)];
  size_t required = 0x5a5a5a5aU;

  memset(output, 0xa5, sizeof(output));
  memcpy(output_before, output, sizeof(output));
  if (cugeo_proj_capabilities((char *)output, sizeof(output), &required, error) !=
      CUGEO_PROJ_INVALID_ARGUMENT)
    return fail("mismatched error ABI was not rejected");
  if (memcmp(error, error_before, error_bytes) != 0)
    return fail("mismatched error descriptor was modified");
  if (memcmp(output, output_before, sizeof(output)) != 0 ||
      required != 0x5a5a5a5aU)
    return fail("operation outputs changed after error ABI rejection");
  return 0;
}

int main(void) {
  short_error short_descriptor = {sizeof(short_descriptor), 0xdeadbeefU};
  short_error short_before = short_descriptor;
  if (rejects_mismatched_error((cugeo_proj_error *)&short_descriptor, &short_before,
                               sizeof(short_descriptor)) != 0)
    return 1;

  cugeo_proj_error mismatched = {sizeof(mismatched) - 1U, 0xdeadbeefU, {0}};
  memset(mismatched.message, 0xa5, sizeof(mismatched.message));
  cugeo_proj_error mismatched_before = mismatched;
  if (rejects_mismatched_error(&mismatched, &mismatched_before,
                               sizeof(mismatched)) != 0)
    return 1;

  size_t required = 0;
  if (cugeo_proj_capabilities(NULL, 0, &required, NULL) != CUGEO_PROJ_SUCCESS ||
      required == 0)
    return fail("null error descriptor did not preserve the size-query path");
  return 0;
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/proj/experimental/device/utm.cuh>

int main() {
  namespace device = cugeo::proj::experimental::device_v1;
  const auto host = cugeo::proj::plan::from_epsg(4326, 32631);
  try {
    (void)device::utm_plan<device::direction::forward>::from(host.ref());
  } catch (const cugeo::proj::error& error) {
    return error.code() == cugeo::proj::error_code::unsupported ? 0 : 1;
  }
  return 1;
}

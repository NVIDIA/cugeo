# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Select the raster payload before a provider directory that may contain another raster DSO.
select_raster_test_library() {
  local library
  library=$(realpath -e -- "$1") || return
  export CUGEO_RASTER_LIBRARY="$library"
  export LD_LIBRARY_PATH="$(dirname -- "$library")${CUGEO_PROJ_LIBRARY:+:$(dirname -- "$CUGEO_PROJ_LIBRARY")}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
}

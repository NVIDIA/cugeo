# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_native_contract_test tests/native_contract_test.cpp
  INCLUDES include GENERATED_INCLUDES include LINK cugeo_geometry_cudf)

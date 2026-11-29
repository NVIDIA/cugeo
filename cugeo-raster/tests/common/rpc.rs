// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! RPC00B sensor-model fixtures.

use cugeo_raster::{RpcModel, GEOTIFF_RPC_VALUE_COUNT};

/// GeoTIFF RPC coefficients whose model returns sample = longitude and
/// line = latitude in cugeo-raster's pixel-corner convention, for any height.
/// ERR_BIAS and ERR_RAND are zero.
pub fn identity_rpc_values() -> [f64; GEOTIFF_RPC_VALUE_COUNT] {
    let mut values = [0.0; GEOTIFF_RPC_VALUE_COUNT];
    values[2] = -0.5;
    values[3] = -0.5;
    values[7..12].fill(1.0);
    values[14] = 1.0;
    values[32] = 1.0;
    values[53] = 1.0;
    values[72] = 1.0;
    values
}

pub fn identity_rpc() -> RpcModel {
    RpcModel::from_geotiff_tag(&identity_rpc_values()).unwrap()
}

/// GeoTIFF RPC coefficients whose normalized polynomials are the identity
/// (normalized sample = normalized longitude, normalized line = normalized
/// latitude) under non-trivial offsets and scales: longitude 10.05, latitude
/// 20.1 at any height maps to sample 100.5, line 140.5 in cugeo-raster's
/// pixel-corner convention. ERR_BIAS and ERR_RAND are zero.
pub fn normalized_identity_rpc_values() -> [f64; GEOTIFF_RPC_VALUE_COUNT] {
    let mut values = [0.0; GEOTIFF_RPC_VALUE_COUNT];
    values[2] = 40.0;
    values[3] = 50.0;
    values[4] = 20.0;
    values[5] = 10.0;
    values[6] = 100.0;
    values[7] = 200.0;
    values[8] = 100.0;
    values[9] = 0.2;
    values[10] = 0.1;
    values[11] = 500.0;
    values[14] = 1.0;
    values[32] = 1.0;
    values[53] = 1.0;
    values[72] = 1.0;
    values
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The SpatialBench queries: fixtures, file contracts, physical plans and live runs.

#[cfg(feature = "cudf-request")]
#[allow(dead_code)] // SpatialBench reads only the scalar band.
#[path = "../support/distance_band.rs"]
mod distance_band;
#[cfg(feature = "cudf-request")]
#[allow(dead_code)] // SpatialBench compares only areas.
#[path = "../support/overlay_tolerance.rs"]
mod overlay_tolerance;
#[cfg(feature = "cudf-request")]
#[path = "../support/postgres_datetime.rs"]
mod postgres_datetime;
#[cfg(feature = "cudf-request")]
#[path = "../support/select_profile.rs"]
mod select_profile;
#[cfg(feature = "cudf-request")]
#[path = "../support/spatialbench_q10_result.rs"]
mod spatialbench_q10_result;
#[cfg(feature = "cudf-request")]
#[path = "../support/spatialbench_q12_result.rs"]
mod spatialbench_q12_result;
#[cfg(feature = "cudf-request")]
#[path = "../support/spatialbench_q1_result.rs"]
mod spatialbench_q1_result;
#[cfg(feature = "cudf-request")]
#[path = "../support/spatialbench_q3_result.rs"]
mod spatialbench_q3_result;
#[cfg(feature = "cudf-request")]
#[path = "../support/spatialbench_q5_result.rs"]
mod spatialbench_q5_result;
#[cfg(feature = "cudf-request")]
#[path = "../support/spatialbench_q6_result.rs"]
mod spatialbench_q6_result;
#[cfg(feature = "cudf-request")]
#[path = "../support/spatialbench_q7_result.rs"]
mod spatialbench_q7_result;
#[path = "../support/spatialbench_q8_fixture.rs"]
mod spatialbench_q8_data;
#[cfg(feature = "cudf-request")]
#[path = "../support/spatialbench_q9_result.rs"]
mod spatialbench_q9_result;

mod knn_top_k_replay_live;
mod knn_top_k_sf_timing_live;
mod q4_limit_live;
mod q4_physical_sort;
mod spatialbench_catalog_physical;
mod spatialbench_q10_fixture;
mod spatialbench_q10_local_file_live;
mod spatialbench_q10_physical;
mod spatialbench_q10_sf1_live;
mod spatialbench_q11_core;
mod spatialbench_q11_sf1_live;
mod spatialbench_q12_file_contract;
mod spatialbench_q12_fixture;
mod spatialbench_q12_local_file_live;
mod spatialbench_q12_physical;
mod spatialbench_q12_sf1_live;
mod spatialbench_q1_file_contract;
mod spatialbench_q1_fixture;
mod spatialbench_q1_local_file_live;
mod spatialbench_q1_sf1_live;
mod spatialbench_q2_core;
mod spatialbench_q2_sf1_live;
mod spatialbench_q3_fixture;
mod spatialbench_q3_local_file_live;
mod spatialbench_q3_sf1_live;
mod spatialbench_q4_core;
mod spatialbench_q4_sf1_live;
mod spatialbench_q5_file_contract;
mod spatialbench_q5_fixture;
mod spatialbench_q5_local_file_live;
mod spatialbench_q5_physical;
mod spatialbench_q5_sf1_live;
mod spatialbench_q6_fixture;
mod spatialbench_q6_local_file_live;
mod spatialbench_q6_sf1_live;
mod spatialbench_q7_file_contract;
mod spatialbench_q7_fixture;
mod spatialbench_q7_local_file_live;
mod spatialbench_q7_physical;
mod spatialbench_q7_sf1_live;
mod spatialbench_q8_acceptance;
mod spatialbench_q8_file_contract;
mod spatialbench_q8_fixture;
mod spatialbench_q8_sf1_live;
mod spatialbench_q9_file_contract;
mod spatialbench_q9_fixture;
mod spatialbench_q9_local_file_live;
mod spatialbench_q9_physical;
mod spatialbench_q9_sf1_live;

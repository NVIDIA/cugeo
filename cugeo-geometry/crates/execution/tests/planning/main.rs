// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Binding, physical planning, ingestion and the host side of query execution.

mod binding_snapshot;
mod bound_data;
mod data_identity;
mod dataframe;
mod decimal_literal_descriptor;
mod dwithin_radius_forms;
mod engine;
mod geometry_binding;
mod geometry_query_failures;
mod ingestion;
mod local_file_catalog;
mod physical_planning;
mod postgis_capture;
#[path = "../support/postgis_capture.rs"]
mod postgis_capture_fixture;
mod postgis_copy_binary;
mod postgis_query_corpus;
mod query_output_text;
mod raw_wkb_input;
mod region_partition_plan;
mod table_binding;

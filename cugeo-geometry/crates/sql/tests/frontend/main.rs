// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[path = "../../examples/common/mod.rs"]
mod common;
#[path = "../support/reference_probes.rs"]
mod reference_probes;

mod acceptance;
mod constant_float8_folding;
mod constant_integer_folding;
mod declared_schema;
mod default_names;
mod diagnostic_subjects;
mod distinct_on;
mod exact_arithmetic;
mod exact_numeric_comparisons;
mod frontend_gaps;
mod geography;
mod geometry_functions;
mod gis_contracts;
mod implicit_geometry_casts;
mod lateral_knn;
mod lateral_scalar;
mod literal_input;
mod narrowed_geometry_arguments;
mod normalize_reads_merges;
mod null_safe_conditionals;
mod output_names;
mod predicate_subqueries;
mod profiles;
mod projection_demand;
mod qual_lists;
mod result_typmods;
mod source_catalog;
mod srid_wkb_output;
mod temporal_types;
mod text_functions;
mod unadmitted_functions;
mod window_ranges;
mod windows;

mod payload_budget;
mod scalar_policy_regressions;
mod transform;
mod wkb_srid;
mod zero_column_relations;

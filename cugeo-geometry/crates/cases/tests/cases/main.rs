// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Case admission, reference verdicts, Normalize fingerprints, program identity, the stages
//! of the canonical queries, the stage admission oracle, each case's stage strategies and the
//! table preflight parity table.

mod case_admission;
mod case_reference_verdicts;
mod normalize_tripwire;
mod postgis_srid_parity;
mod program_identity;
mod query_stages;
mod stage_admission_oracle;
mod stage_strategies;
mod table_preflight_parity;

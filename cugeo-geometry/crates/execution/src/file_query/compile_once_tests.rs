// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Merge-tier facade compilation control using the adapter's existing runtime seam.
use crate as cugeo_geometry_execution;
use crate::{
    data::{
        c_abi::{
            cugeo_geometry_cudf_status_exhausts_resources, CugeoGeometryCudfDigest256,
            CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, CUGEO_GEOMETRY_CUDF_OP_LITERAL,
            CUGEO_GEOMETRY_CUDF_TYPE_INT32,
        },
        HostColumnValues, InputId,
    },
    file_query::{
        FileQueryAdapter, FileQueryConfig, FileQueryRuntime, FileQueryStage, PartitionRequest,
        PartitionedScan, RefutedFamily, ScanChunk, StreamedExecutionError, StreamedScan,
    },
    grouped_request::{
        GroupedHostColumn, GroupedHostResult, GroupedInputProjection, GroupedInputRole,
        GroupedLoadedInput, GroupedRequestLimits, GroupedSourceCatalog, RowFilterLiteral,
    },
    planning::physical::{ir::PhysicalOperation, PhysicalProgram},
};
use cugeo_geometry_plan::{DataType, Field, ValueType};
use std::{collections::BTreeMap, error::Error, fmt};

#[allow(dead_code)]
#[path = "../../tests/file_query_adapter/fake_runtime.rs"]
mod fake_runtime;
use fake_runtime::{FakeError, FakeRuntime, Sources};

#[test]
fn sql_facade_compiles_once_across_forced_recovery() {
    let catalog = super::scan_row_filter_tests::q2_catalog();
    let sql = "SELECT COUNT(*) AS n FROM trip t JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))";
    for stream in [false, true] {
        super::sql::COMPILE_CALLS.with(|calls| calls.set(0));
        let runtime = FakeRuntime {
            refusals: [(
                FileQueryStage::Execution,
                FakeError::observed_family("family evidence"),
            )]
            .into(),
            ..Default::default()
        };
        let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(catalog.clone()));
        let sources = Sources::for_relations(&["trip", "zone"]);
        if stream {
            let batches = adapter
                .execute_stream_in_context(&mut (), sql, &sources, 0)
                .unwrap();
            adapter.release_stream(batches);
        } else {
            adapter.execute(sql, &sources).unwrap();
        }
        assert_eq!(
            super::sql::COMPILE_CALLS.with(|calls| calls.get()),
            1,
            "the SQL facade compiles once per execution, including recovery"
        );
        assert!(
            adapter.runtime().refusals.is_empty(),
            "the fault must be consumed"
        );
        assert!(
            adapter
                .runtime()
                .released
                .iter()
                .filter(|name| *name == "program")
                .count()
                > 1,
            "forced recovery must run another plan"
        );
    }
}

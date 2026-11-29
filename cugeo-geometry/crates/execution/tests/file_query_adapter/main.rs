// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! FileQueryAdapter tests against FakeRuntime, a recording FileQueryRuntime
//! double; no GPU. Built only with the `cudf-request` feature.
//! The shared imports and the module map of this test crate.
#![cfg(feature = "cudf-request")]

use cugeo_geometry_execution::{
    data::{
        c_abi::{
            cugeo_geometry_cudf_status_exhausts_resources, CugeoGeometryCudfDigest256,
            CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED, CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE,
            CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO, CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED,
            CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN,
            CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN,
            CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_IMPL_READ,
            CUGEO_GEOMETRY_CUDF_IMPL_RESULT, CUGEO_GEOMETRY_CUDF_IMPL_SORT,
            CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_IMPL_TOP_K,
            CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, CUGEO_GEOMETRY_CUDF_MAX_ROWS,
            CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE,
            CUGEO_GEOMETRY_CUDF_OP_LITERAL, CUGEO_GEOMETRY_CUDF_TYPE_INT32,
            CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED,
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
use cugeo_geometry_plan::{DataType, Field, TimeUnit, ValueType};
use cugeo_geometry_sql::{SqlCatalog, SqlColumnSchema, SqlRelationSchema};
use std::{collections::BTreeMap, error::Error, fmt};

mod bound_queries;
mod count_grouped_and_point_bindings;
mod fake_runtime;
mod loading_and_release;
#[path = "../support/native_status_expectations.rs"]
mod native_status_expectations;
mod observed_statistics;
mod partner_stream_fallback;
mod projection_pair_and_knn_bindings;
mod queries;
mod refusals_and_retries;
mod result_streams;
mod streaming_and_partitions;

use fake_runtime::*;
use queries::*;

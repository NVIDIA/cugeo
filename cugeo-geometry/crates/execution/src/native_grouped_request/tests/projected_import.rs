// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests of projected imports: import fields, read-operation ordinals and plain/provider import ABI selection.

use super::*;

const SQL: &str = "SELECT z.key AS key, count(*) AS count FROM points p JOIN zones z ON ST_Intersects(p.geom,z.geom) GROUP BY z.key";

fn target() -> ContractTarget {
    let base = ContractTarget::default();
    ContractTarget::try_new(
        base.residency(),
        base.fixed_width_layout(),
        base.text_layout(),
        base.geometry_layout(),
        base.opaque_layout(),
        base.stream(),
        base.synchronization(),
        base.intermediate_resources(),
        base.result_resources(),
        CountLowering::SignedInt64SumOfOnes,
        base.count_valid_lowering(),
    )
    .unwrap()
}

fn sql_catalog() -> SqlCatalog {
    let field = |id, name: &str, value_type| Field {
        id: FieldId(id),
        name: name.into(),
        value_type,
    };
    let inputs = vec![
        InputSchema {
            name: "points".into(),
            fields: vec![field(
                10,
                "geom",
                ValueType::geometry([Family::Point], true),
            )],
            shape: Shape::Relation,
            row_domain: "point-rows".into(),
            active_geometry: Some(FieldId(10)),
            host: None,
        },
        InputSchema {
            name: "zones".into(),
            fields: vec![
                field(20, "geom", ValueType::geometry([Family::Polygon], true)),
                field(21, "key", ValueType::int64(true)),
            ],
            shape: Shape::Relation,
            row_domain: "zone-rows".into(),
            active_geometry: Some(FieldId(20)),
            host: None,
        },
    ];
    SqlCatalog {
        version: "native-grouped-read-binding-test:1".into(),
        tables: inputs
            .into_iter()
            .map(|declaration| SqlTable {
                schema: "public".into(),
                name: declaration.name.clone(),
                source_types: cugeo_geometry_sql::SqlSourceProfile {
                    text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
                    geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
                }
                .fields(&declaration.fields),
                declaration,
                plain_relation: true,
                geometry_typmods: BTreeMap::new(),
            })
            .collect(),
        ..SqlCatalog::default()
    }
}

#[test]
fn unit_read_graph_is_empty_without_relaxing_required_sources() {
    use crate::file_query::{plan_file_query, FileQueryConfig, FileQueryStage};
    use crate::planning::physical::select::{Fusion, SelectOptions};
    use crate::source::BoundFileCatalog;
    let sources = BoundFileCatalog::default();
    for fusion in [Fusion::Enabled, Fusion::Disabled] {
        let mut config = FileQueryConfig::new(SqlCatalog::default());
        config.select = SelectOptions::stage_route(fusion);
        for sql in ["SELECT 1::int8 AS v", "SELECT NULL::text AS v WHERE false"] {
            let planned = plan_file_query(
                sql,
                &config,
                &sources,
                CugeoGeometryCudfDigest256 { bytes: [9; 32] },
            )
            .unwrap();
            let descriptor = planned.descriptor();
            let reads = collect_read_fields(descriptor).unwrap();
            assert!(reads.is_empty());
            verify_execution_input_topology(&reads, &[]).unwrap();
            assert_eq!(
                result_source_read(descriptor.operations(), descriptor.semantics(), &reads)
                    .unwrap(),
                None
            );
        }
        config.sql_catalog = sql_catalog();
        for sql in ["SELECT geom FROM points", "SELECT key FROM zones"] {
            let Err(error) = plan_file_query(
                sql,
                &config,
                &sources,
                CugeoGeometryCudfDigest256 { bytes: [9; 32] },
            ) else {
                panic!("required Read must retain its source binding")
            };
            assert_eq!(error.stage(), FileQueryStage::SourceBinding);
            assert!(error.refusal_class().is_none());
        }
    }
}

#[test]
fn import_fields_follow_read_operations_and_boundary_ordinals() {
    let sql = sql_catalog();
    let plan = match cugeo_geometry_sql::compile(SQL, &sql, &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled.plan,
        other => panic!("fixture SQL did not compile: {other:?}"),
    };
    let limits = CapabilityLimits::default();
    let identity = ImplementationIdentity::try_new(
        "read-binding-test",
        "native-grouped",
        1,
        "11".repeat(32),
        "spatial-cudf-v1",
        [(plan.semantic_profile(), plan.semantic_profile_digest())],
        BTreeMap::new(),
        BTreeMap::from([("native_grouped_request.rs".into(), "22".repeat(32))]),
        limits,
    )
    .unwrap();
    let physical = lower_with_options(
        &plan,
        &identity,
        target(),
        PhysicalLimits::default(),
        limits,
    )
    .unwrap();
    // Read records only: each lowered operation its own stage.
    let lowered = crate::data::c_abi::CugeoGeometryCudfLoweredProgram::describe(
        &physical,
        &plan,
        CugeoGeometryCudfDigest256 { bytes: [9; 32] },
    )
    .unwrap();
    let count = lowered.operations().len();
    let regions = (0..count)
        .map(|position| {
            let last = position + 1 == count;
            crate::data::c_abi::CugeoGeometryCudfStageRegion {
                point_xy_decodes: Default::default(),
                decode_families: Default::default(),
                implementation: if last {
                    crate::data::c_abi::CUGEO_GEOMETRY_CUDF_IMPL_RESULT
                } else {
                    crate::data::c_abi::CUGEO_GEOMETRY_CUDF_IMPL_PROJECT
                },
                output_kind: if last {
                    crate::data::c_abi::CUGEO_GEOMETRY_CUDF_STAGE_OUT_RESULT
                } else {
                    crate::data::c_abi::CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS
                },
                flags: 0,
                operations: vec![position],
                boundary: position,
                inputs: position
                    .checked_sub(1)
                    .map(|i| i as u32)
                    .into_iter()
                    .collect(),
                ordered_averages: Vec::new(),
                demands: Vec::new(),
            }
        })
        .collect::<Vec<_>>();
    let descriptor = lowered.into_stage_program(&regions).unwrap();

    assert!(
        descriptor.fields().iter().all(|field| field.field_id != 10),
        "the regression fixture must retain the physical/canonical ID distinction"
    );
    let reads = collect_read_fields(&descriptor).unwrap();
    let source = |input: &[u8]| {
        let [read] = reads
            .values()
            .filter(|read| read.input_id == input)
            .collect::<Vec<_>>()[..]
        else {
            panic!("each source has one Read");
        };
        &read.fields
    };
    let point = &source(b"points")[&10];
    assert_eq!(
        (point.id, point.logical_type, point.name.as_slice()),
        (10, CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, b"geom".as_slice())
    );
    let region = &source(b"zones")[&20];
    assert_eq!(
        (region.id, region.logical_type, region.name.as_slice()),
        (20, CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, b"geom".as_slice())
    );
    let key = &source(b"zones")[&21];
    assert_eq!(
        (key.id, key.logical_type, key.name.as_slice()),
        (21, CUGEO_GEOMETRY_CUDF_TYPE_INT64, b"key".as_slice())
    );
}

static ORDINARY_IMPORT_CALLS: AtomicU64 = AtomicU64::new(0);
static PROVIDER_IMPORT_CALLS: AtomicU64 = AtomicU64::new(0);
static IMPORT_COLUMN_COUNT: AtomicU64 = AtomicU64::new(0);
static IMPORT_GEOMETRY_COUNT: AtomicU64 = AtomicU64::new(0);
static IMPORT_ROW_COUNT: AtomicU64 = AtomicU64::new(0);
static IMPORT_TABLE_VERSION: AtomicU64 = AtomicU64::new(0);
static IMPORT_ROW_DOMAIN_VERSION: AtomicU64 = AtomicU64::new(0);
static IMPORT_FIRST_COLUMN_VERSION: AtomicU64 = AtomicU64::new(0);
static IMPORT_SECOND_COLUMN_VERSION: AtomicU64 = AtomicU64::new(0);
static IMPORT_STORAGE_OWNER_COUNT: AtomicU64 = AtomicU64::new(0);
static IMPORT_STATUS: std::sync::atomic::AtomicI32 =
    std::sync::atomic::AtomicI32::new(CUGEO_GEOMETRY_CUDF_SUCCESS);
static IMPORT_NULL_OUTPUT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

unsafe fn observe_imported_table(table: *const CugeoGeometryCudfTableDesc) {
    if table.is_null() {
        return;
    }
    // SAFETY: each mock is called synchronously with a live descriptor.
    let table = unsafe { &*table };
    IMPORT_COLUMN_COUNT.store(table.column_count, Ordering::SeqCst);
    IMPORT_ROW_COUNT.store(table.row_count, Ordering::SeqCst);
    IMPORT_TABLE_VERSION.store(table.table_version.hi, Ordering::SeqCst);
    IMPORT_ROW_DOMAIN_VERSION.store(table.row_domain_version.hi, Ordering::SeqCst);
    if table.column_count == 2 && !table.columns.is_null() {
        // SAFETY: this focused fixture supplies exactly two live columns.
        let columns = unsafe { std::slice::from_raw_parts(table.columns, 2) };
        IMPORT_FIRST_COLUMN_VERSION.store(columns[0].column_version.hi, Ordering::SeqCst);
        IMPORT_SECOND_COLUMN_VERSION.store(columns[1].column_version.hi, Ordering::SeqCst);
        IMPORT_STORAGE_OWNER_COUNT.store(
            columns
                .iter()
                .filter(|column| !column.storage_owner.is_null())
                .count() as u64,
            Ordering::SeqCst,
        );
    }
}

unsafe fn finish_import_mock(
    output: *mut *mut CugeoGeometryCudfTable,
    diagnostic: *mut CugeoGeometryCudfDiagnostic,
) -> i32 {
    let status = IMPORT_STATUS.load(Ordering::SeqCst);
    if !diagnostic.is_null() {
        // SAFETY: the caller supplies a live diagnostic output.
        unsafe { (*diagnostic).status = status };
    }
    if !output.is_null() {
        let value = if IMPORT_NULL_OUTPUT.load(Ordering::SeqCst) {
            ptr::null_mut()
        } else {
            ptr::without_provenance_mut(1)
        };
        // SAFETY: the caller supplies a live handle output.
        unsafe { *output = value };
    }
    status
}

unsafe extern "C" fn mock_table_import(
    _context: *mut CugeoGeometryCudfContext,
    table: *const CugeoGeometryCudfTableDesc,
    output: *mut *mut CugeoGeometryCudfTable,
    diagnostic: *mut CugeoGeometryCudfDiagnostic,
) -> i32 {
    ORDINARY_IMPORT_CALLS.fetch_add(1, Ordering::SeqCst);
    // SAFETY: forwarded from the synchronous import helper.
    unsafe { observe_imported_table(table) };
    // SAFETY: forwarded from the synchronous import helper.
    unsafe { finish_import_mock(output, diagnostic) }
}

unsafe extern "C" fn mock_provider_spatial_table_import(
    _context: *mut CugeoGeometryCudfContext,
    provider: *const CugeoGeometryCudfProviderSpatialTableDesc,
    output: *mut *mut CugeoGeometryCudfTable,
    diagnostic: *mut CugeoGeometryCudfDiagnostic,
) -> i32 {
    PROVIDER_IMPORT_CALLS.fetch_add(1, Ordering::SeqCst);
    if !provider.is_null() {
        // SAFETY: forwarded from the synchronous import helper.
        let provider = unsafe { &*provider };
        IMPORT_GEOMETRY_COUNT.store(provider.geometry_count, Ordering::SeqCst);
        // SAFETY: a provider descriptor keeps its base table live.
        unsafe { observe_imported_table(provider.table) };
    }
    // SAFETY: forwarded from the synchronous import helper.
    unsafe { finish_import_mock(output, diagnostic) }
}

#[test]
fn projected_import_selects_plain_or_provider_abi_without_losing_identity() {
    for counter in [
        &ORDINARY_IMPORT_CALLS,
        &PROVIDER_IMPORT_CALLS,
        &IMPORT_COLUMN_COUNT,
        &IMPORT_GEOMETRY_COUNT,
        &IMPORT_ROW_COUNT,
        &IMPORT_TABLE_VERSION,
        &IMPORT_ROW_DOMAIN_VERSION,
        &IMPORT_FIRST_COLUMN_VERSION,
        &IMPORT_SECOND_COLUMN_VERSION,
        &IMPORT_STORAGE_OWNER_COUNT,
    ] {
        counter.store(0, Ordering::SeqCst);
    }
    IMPORT_STATUS.store(CUGEO_GEOMETRY_CUDF_SUCCESS, Ordering::SeqCst);
    IMPORT_NULL_OUTPUT.store(false, Ordering::SeqCst);

    // These descriptors model the two ordinary Q5 customer columns after
    // scanner admission. Only identity/lifetime fields matter to this seam.
    let mut columns = [
        // SAFETY: every C ABI field is integer, byte-array, or pointer data.
        unsafe { std::mem::zeroed::<CugeoGeometryCudfColumnDesc>() },
        unsafe { std::mem::zeroed::<CugeoGeometryCudfColumnDesc>() },
    ];
    columns[0].column_version = CugeoGeometryCudfIdentity::new(301, 302);
    columns[1].column_version = CugeoGeometryCudfIdentity::new(401, 402);
    columns[0].storage_owner = ptr::without_provenance_mut(11);
    columns[1].storage_owner = ptr::without_provenance_mut(11);
    let table = CugeoGeometryCudfTableDesc {
        input_id: bytes(b"customer"),
        row_domain_name: bytes(b"customer-rows"),
        row_count: 17,
        column_count: 2,
        columns: columns.as_ptr(),
        table_version: CugeoGeometryCudfIdentity::new(101, 102),
        table_owner: CugeoGeometryCudfIdentity::new(103, 104),
        row_domain_version: CugeoGeometryCudfIdentity::new(201, 202),
        row_domain_owner: CugeoGeometryCudfIdentity::new(203, 204),
        ..CugeoGeometryCudfTableDesc::new()
    };
    let mut diagnostic = new_diagnostic();
    let plain = import_projected_table(
        mock_table_import,
        mock_provider_spatial_table_import,
        ptr::without_provenance_mut(1),
        &table,
        None,
        &mut diagnostic,
    )
    .unwrap();
    assert!(!plain.is_null());
    assert_eq!(ORDINARY_IMPORT_CALLS.load(Ordering::SeqCst), 1);
    assert_eq!(PROVIDER_IMPORT_CALLS.load(Ordering::SeqCst), 0);
    assert_eq!(IMPORT_COLUMN_COUNT.load(Ordering::SeqCst), 2);
    assert_eq!(IMPORT_GEOMETRY_COUNT.load(Ordering::SeqCst), 0);
    assert_eq!(IMPORT_ROW_COUNT.load(Ordering::SeqCst), 17);
    assert_eq!(IMPORT_TABLE_VERSION.load(Ordering::SeqCst), 101);
    assert_eq!(IMPORT_ROW_DOMAIN_VERSION.load(Ordering::SeqCst), 201);
    assert_eq!(IMPORT_FIRST_COLUMN_VERSION.load(Ordering::SeqCst), 301);
    assert_eq!(IMPORT_SECOND_COLUMN_VERSION.load(Ordering::SeqCst), 401);
    assert_eq!(IMPORT_STORAGE_OWNER_COUNT.load(Ordering::SeqCst), 2);

    // A trip geometry projection continues through the provider-spatial
    // entry point with its exact sidecar and unchanged base table.
    let geometry = unsafe { std::mem::zeroed::<CugeoGeometryCudfProviderGeometrySidecarDesc>() };
    let provider = CugeoGeometryCudfProviderSpatialTableDesc {
        table: &table,
        geometry_count: 1,
        geometries: &geometry,
        ..CugeoGeometryCudfProviderSpatialTableDesc::new()
    };
    diagnostic = new_diagnostic();
    let spatial = import_projected_table(
        mock_table_import,
        mock_provider_spatial_table_import,
        ptr::without_provenance_mut(1),
        &table,
        Some(&provider),
        &mut diagnostic,
    )
    .unwrap();
    assert!(!spatial.is_null());
    assert_eq!(ORDINARY_IMPORT_CALLS.load(Ordering::SeqCst), 1);
    assert_eq!(PROVIDER_IMPORT_CALLS.load(Ordering::SeqCst), 1);
    assert_eq!(IMPORT_GEOMETRY_COUNT.load(Ordering::SeqCst), 1);

    // Native status wins over a non-null hostile output, while a native
    // success with no handle is reported only after status validation.
    IMPORT_STATUS.store(
        crate::data::c_abi::CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
        Ordering::SeqCst,
    );
    diagnostic = new_diagnostic();
    let error = import_projected_table(
        mock_table_import,
        mock_provider_spatial_table_import,
        ptr::without_provenance_mut(1),
        &table,
        None,
        &mut diagnostic,
    )
    .unwrap_err();
    assert_eq!(error.operation(), "cugeo_geometry_cudf_table_import");
    assert_eq!(
        error.status(),
        Some(crate::data::c_abi::CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT)
    );

    IMPORT_STATUS.store(CUGEO_GEOMETRY_CUDF_SUCCESS, Ordering::SeqCst);
    IMPORT_NULL_OUTPUT.store(true, Ordering::SeqCst);
    diagnostic = new_diagnostic();
    let error = import_projected_table(
        mock_table_import,
        mock_provider_spatial_table_import,
        ptr::without_provenance_mut(1),
        &table,
        None,
        &mut diagnostic,
    )
    .unwrap_err();
    assert_eq!(error.operation(), "cugeo_geometry_cudf_table_import");
    assert_eq!(error.status(), None);
}

#[test]
fn an_imported_column_without_a_native_type_is_refused_before_a_scan() {
    let field = |id, name: &str, value_type| Field {
        id: FieldId(id),
        name: name.into(),
        value_type,
    };
    let projection = |extra: Vec<Field>| {
        let mut fields = vec![
            field(0, "key", ValueType::int64(true)),
            field(1, "boundary", ValueType::geometry([Family::Polygon], true)),
        ];
        fields.extend(extra);
        GroupedInputProjection::new(
            crate::data::InputId::try_new("zone").unwrap(),
            vec![cugeo_geometry_plan::RelationId(1)],
            "zone-rows",
            crate::grouped_request::GroupedInputRole::Regions,
            fields,
            FieldId(1),
            GeometrySourceEncoding::Wkb,
            ValueType::geometry([Family::Polygon], true),
            vec![],
        )
    };
    // The decoded geometry is not imported as a column, so its type is not
    // mapped.
    require_ordinary_columns(&projection(vec![])).unwrap();
    for (source_type, kind) in [
        (
            crate::data::c_abi::CUGEO_GEOMETRY_CUDF_SOURCE_LIST,
            "a Parquet LIST",
        ),
        (
            crate::data::c_abi::CUGEO_GEOMETRY_CUDF_SOURCE_STRUCT,
            "a Parquet STRUCT",
        ),
        (
            CUGEO_GEOMETRY_CUDF_SOURCE_TIMESTAMP,
            "a UTC-adjusted Parquet TIMESTAMP",
        ),
    ] {
        let opaque = field(2, "odd", opaque_source_type(source_type, true));
        let error = require_ordinary_columns(&projection(vec![opaque])).unwrap_err();
        assert!(error.is_capability_gap(), "{error}");
        assert!(
            error
                .to_string()
                .contains(&format!("column zone.odd is {kind}")),
            "{error}"
        );
    }
}

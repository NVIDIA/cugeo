// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::data::{BoundColumn, BoundTable, HostColumnValues, InputId, RowDomain};
use cugeo_geometry_plan::{BoundExprKind, BoundRelationKind, ValueType};
use std::{collections::BTreeMap, sync::Arc};

#[derive(Debug)]
struct FakeError(&'static str);

impl fmt::Display for FakeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.0)
    }
}

impl StdError for FakeError {}

#[derive(Clone, Copy)]
enum Failure {
    Compile,
    Import,
    Execute,
    Export,
}

#[derive(Default)]
struct FakeRuntime {
    rows: usize,
    releases: Vec<&'static str>,
    failure: Option<Failure>,
    reported_rows: Option<u64>,
    reported_fields: Option<usize>,
    validation_calls: usize,
    export_calls: usize,
}

impl ProjectionRequestRuntime for FakeRuntime {
    type Error = FakeError;
    type Context = ();
    type Program = ();
    type Table = ();
    type Result = ();

    fn complete_backend_digest(&self) -> crate::data::c_abi::CugeoGeometryCudfDigest256 {
        crate::data::c_abi::CugeoGeometryCudfDigest256 { bytes: [1; 32] }
    }

    fn create_context(
        &mut self,
        _limits: ProjectionRequestLimits,
    ) -> Result<Self::Context, Self::Error> {
        Ok(())
    }

    fn compile_program(
        &mut self,
        _context: &mut Self::Context,
        _program: &CugeoGeometryCudfOwnedProgramDesc,
    ) -> Result<Self::Program, Self::Error> {
        if matches!(self.failure, Some(Failure::Compile)) {
            return Err(FakeError("compile"));
        }
        Ok(())
    }

    fn import_table(
        &mut self,
        _context: &mut Self::Context,
        _program: &mut Self::Program,
        input: &BoundInput,
    ) -> Result<Self::Table, Self::Error> {
        if matches!(self.failure, Some(Failure::Import)) {
            return Err(FakeError("import"));
        }
        self.rows = usize::try_from(input.row_count()).map_err(|_| FakeError("rows"))?;
        Ok(())
    }

    fn execute(
        &mut self,
        _context: &mut Self::Context,
        _program: &mut Self::Program,
        _input: &mut Self::Table,
    ) -> Result<Self::Result, Self::Error> {
        if matches!(self.failure, Some(Failure::Execute)) {
            return Err(FakeError("execute"));
        }
        Ok(())
    }

    fn validate_result(
        &mut self,
        _result: &mut Self::Result,
        expected_fields: &[Field],
        expected_row_count: u64,
        maximum_rows: u64,
    ) -> Result<(), Self::Error> {
        self.validation_calls += 1;
        let rows = self.reported_rows.unwrap_or(self.rows as u64);
        if rows != expected_row_count || rows > maximum_rows {
            return Err(FakeError("row count"));
        }
        if self.reported_fields.unwrap_or(expected_fields.len()) != expected_fields.len() {
            return Err(FakeError("field count"));
        }
        Ok(())
    }

    fn export_host(
        &mut self,
        _result: &mut Self::Result,
        expected_fields: &[Field],
        expected_row_count: u64,
        maximum_rows: u64,
    ) -> Result<ProjectionHostResult, Self::Error> {
        self.export_calls += 1;
        if matches!(self.failure, Some(Failure::Export)) {
            return Err(FakeError("export"));
        }
        assert_eq!(expected_row_count, self.rows as u64);
        assert!(expected_row_count <= maximum_rows);
        let columns = expected_fields
            .iter()
            .cloned()
            .map(|field| {
                let (values, validity) = match field.name.as_str() {
                    "flag" => (
                        ProjectionHostValues::Boolean(vec![1, 0, 1][..self.rows].to_vec()),
                        HostValidity::AllValid,
                    ),
                    "small" | "small_again" => (
                        ProjectionHostValues::Int32(vec![10, 20, 30][..self.rows].to_vec()),
                        HostValidity::bytes(Arc::<[u8]>::from(vec![1, 0, 1][..self.rows].to_vec())),
                    ),
                    "large" => (
                        ProjectionHostValues::Int64(vec![100, 200, 300][..self.rows].to_vec()),
                        HostValidity::AllValid,
                    ),
                    "int32-field" => (
                        ProjectionHostValues::Int64(vec![-10_i64, 0, 10][..self.rows].to_vec()),
                        HostValidity::AllValid,
                    ),
                    "nullable-int32-field" | "nullable-int32-field-again" => (
                        ProjectionHostValues::Int64(vec![10_i64, 20, 30][..self.rows].to_vec()),
                        HostValidity::bytes(Arc::<[u8]>::from(vec![1, 0, 1][..self.rows].to_vec())),
                    ),
                    "int64-identity" => (
                        ProjectionHostValues::Int64(vec![100_i64, 200, 300][..self.rows].to_vec()),
                        HostValidity::AllValid,
                    ),
                    "nullable-int64-identity" => (
                        ProjectionHostValues::Int64(vec![100_i64, 200, 300][..self.rows].to_vec()),
                        HostValidity::bytes(Arc::<[u8]>::from(vec![1, 0, 1][..self.rows].to_vec())),
                    ),
                    "int32-min" => (
                        ProjectionHostValues::Int64(vec![i64::from(i32::MIN); self.rows]),
                        HostValidity::AllValid,
                    ),
                    "int32-max" => (
                        ProjectionHostValues::Int64(vec![i64::from(i32::MAX); self.rows]),
                        HostValidity::AllValid,
                    ),
                    "int32-negative-one" => (
                        ProjectionHostValues::Int64(vec![-1; self.rows]),
                        HostValidity::AllValid,
                    ),
                    "int32-zero" => (
                        ProjectionHostValues::Int64(vec![0; self.rows]),
                        HostValidity::AllValid,
                    ),
                    "int32-one" => (
                        ProjectionHostValues::Int64(vec![1; self.rows]),
                        HostValidity::AllValid,
                    ),
                    "null-int32" => (
                        ProjectionHostValues::Int64(vec![0; self.rows]),
                        HostValidity::bytes(Arc::<[u8]>::from(vec![0; self.rows])),
                    ),
                    "nullable-cast-is-null" | "nullable-cast-is-null-again" => (
                        ProjectionHostValues::Boolean(vec![0_u8, 1, 0][..self.rows].to_vec()),
                        HostValidity::AllValid,
                    ),
                    "nullable-cast-equals-nullable-int64" => (
                        ProjectionHostValues::Boolean(vec![0; self.rows]),
                        HostValidity::bytes(Arc::<[u8]>::from(vec![1, 0, 1][..self.rows].to_vec())),
                    ),
                    "min-cast-equals-int64-min" => (
                        ProjectionHostValues::Boolean(vec![1; self.rows]),
                        HostValidity::AllValid,
                    ),
                    "measure" | "measure_again" => (
                        ProjectionHostValues::Float64Bits(
                            [
                                1.5_f64.to_bits(),
                                0x7ff8_0000_0000_0042,
                                (-0.0_f64).to_bits(),
                            ][..self.rows]
                                .to_vec(),
                        ),
                        HostValidity::bytes(Arc::<[u8]>::from(vec![1, 0, 1][..self.rows].to_vec())),
                    ),
                    "literal_float" => (
                        ProjectionHostValues::Float64Bits(vec![0x7ff8_0000_0000_0042; self.rows]),
                        HostValidity::AllValid,
                    ),
                    "literal_missing" => (
                        ProjectionHostValues::Int64(vec![0; self.rows]),
                        HostValidity::bytes(Arc::<[u8]>::from(vec![0; self.rows])),
                    ),
                    "literal_true" | "literal_true_again" => (
                        ProjectionHostValues::Boolean(vec![1; self.rows]),
                        HostValidity::AllValid,
                    ),
                    "literal_i32" => (
                        ProjectionHostValues::Int32(vec![i32::MIN; self.rows]),
                        HostValidity::AllValid,
                    ),
                    "literal_i64" => (
                        ProjectionHostValues::Int64(vec![i64::MIN + 17; self.rows]),
                        HostValidity::AllValid,
                    ),
                    "small_is_null" | "small_is_null_again" => (
                        ProjectionHostValues::Boolean(vec![0_u8, 1, 0][..self.rows].to_vec()),
                        HostValidity::AllValid,
                    ),
                    "null_literal_is_null" => (
                        ProjectionHostValues::Boolean(vec![1; self.rows]),
                        HostValidity::AllValid,
                    ),
                    "large_is_null" | "nonnull_literal_is_null" => (
                        ProjectionHostValues::Boolean(vec![0; self.rows]),
                        HostValidity::AllValid,
                    ),
                    _ => return Err(FakeError("unknown projected alias")),
                };
                Ok(ProjectionHostColumn::new(field, values, validity))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(ProjectionHostResult::new(
            self.reported_rows.unwrap_or(self.rows as u64),
            columns,
        ))
    }

    fn release_result(&mut self, _result: Self::Result) {
        self.releases.push("result");
    }

    fn release_table(&mut self, _table: Self::Table) {
        self.releases.push("table");
    }

    fn release_program(&mut self, _program: Self::Program) {
        self.releases.push("program");
    }

    fn release_context(&mut self, _context: Self::Context) {
        self.releases.push("context");
    }
}

fn field(id: u32, name: &str, value_type: ValueType) -> Field {
    Field {
        id: FieldId(id),
        name: name.into(),
        value_type,
    }
}

fn schema() -> SchemaSnapshot {
    SchemaSnapshot {
        version: "phase5-direct-projection-test:1".into(),
        inputs: vec![InputSchema {
            name: "input".into(),
            fields: vec![
                field(1, "flag", ValueType::boolean(false)),
                field(2, "small", ValueType::int32(true)),
                field(3, "large", ValueType::int64(false)),
                field(4, "measure", ValueType::float64(true)),
                field(5, "maybe_flag", ValueType::boolean(true)),
                field(6, "maybe_large", ValueType::int64(true)),
                field(7, "certain_small", ValueType::int32(false)),
            ],
            shape: Shape::Relation,
            row_domain: "input-rows".into(),
            active_geometry: None,
            host: None,
        }],
        ..SchemaSnapshot::default()
    }
}

fn input(rows: usize) -> BoundInput {
    let schema = schema();
    let domain = Arc::new(RowDomain::try_new("input-rows", rows as u64).unwrap());
    let values = [
        (
            schema.inputs[0].fields[0].clone(),
            BoundColumn::try_new_host(
                domain.clone(),
                ValueType::boolean(false),
                HostColumnValues::Boolean(Arc::from(vec![1_u8, 0, 1][..rows].to_vec())),
                HostValidity::AllValid,
            )
            .unwrap(),
        ),
        (
            schema.inputs[0].fields[1].clone(),
            BoundColumn::try_new_host(
                domain.clone(),
                ValueType::int32(true),
                HostColumnValues::Int32(Arc::from(vec![10_i32, 20, 30][..rows].to_vec())),
                HostValidity::bytes(Arc::<[u8]>::from(vec![1_u8, 0, 1][..rows].to_vec())),
            )
            .unwrap(),
        ),
        (
            schema.inputs[0].fields[2].clone(),
            BoundColumn::try_new_host(
                domain.clone(),
                ValueType::int64(false),
                HostColumnValues::Int64(Arc::from(vec![100_i64, 200, 300][..rows].to_vec())),
                HostValidity::AllValid,
            )
            .unwrap(),
        ),
        (
            schema.inputs[0].fields[3].clone(),
            BoundColumn::try_new_host(
                domain.clone(),
                ValueType::float64(true),
                HostColumnValues::Float64(Arc::from(
                    vec![1.5, f64::from_bits(0x7ff8_0000_0000_0042), -0.0][..rows].to_vec(),
                )),
                HostValidity::bytes(Arc::<[u8]>::from(vec![1_u8, 0, 1][..rows].to_vec())),
            )
            .unwrap(),
        ),
        (
            schema.inputs[0].fields[4].clone(),
            BoundColumn::try_new_host(
                domain.clone(),
                ValueType::boolean(true),
                HostColumnValues::Boolean(Arc::from(vec![1_u8, 0, 1][..rows].to_vec())),
                HostValidity::bytes(Arc::<[u8]>::from(vec![1_u8, 0, 1][..rows].to_vec())),
            )
            .unwrap(),
        ),
        (
            schema.inputs[0].fields[5].clone(),
            BoundColumn::try_new_host(
                domain.clone(),
                ValueType::int64(true),
                HostColumnValues::Int64(Arc::from(vec![100_i64, 200, 300][..rows].to_vec())),
                HostValidity::bytes(Arc::<[u8]>::from(vec![1_u8, 0, 1][..rows].to_vec())),
            )
            .unwrap(),
        ),
        (
            schema.inputs[0].fields[6].clone(),
            BoundColumn::try_new_host(
                domain.clone(),
                ValueType::int32(false),
                HostColumnValues::Int32(Arc::from(vec![-10_i32, 0, 10][..rows].to_vec())),
                HostValidity::AllValid,
            )
            .unwrap(),
        ),
    ];
    let table = BoundTable::try_new(
        InputId::try_new("input").unwrap(),
        domain,
        values.into_iter().collect(),
    )
    .unwrap();
    BoundInput::try_new(table, vec![]).unwrap()
}

fn build_plan(
    schema: &SchemaSnapshot,
    projection: &ProjectionExpressionArena,
) -> cugeo_geometry_plan::CanonicalPlan {
    let environment = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    build_expression_canonical_plan(schema, &environment, &limits, &schema.inputs[0], projection)
        .unwrap()
}

fn config(projections: &[&ProjectionExpressionArena]) -> ProjectionRequestConfig {
    let schema = schema();
    let plan = build_plan(&schema, projections[0]);
    let identity = ImplementationIdentity::try_new(
        "phase5-test",
        "direct-projection",
        1,
        "11".repeat(32),
        "cpu-fake-v1",
        [(plan.semantic_profile(), plan.semantic_profile_digest())],
        BTreeMap::new(),
        BTreeMap::from([("projection_request.rs".into(), "22".repeat(32))]),
        CapabilityLimits::default(),
    )
    .unwrap();
    ProjectionRequestConfig::new(schema, identity)
}

#[test]
fn executes_reordered_aliases_repeated_sources_nulls_and_exact_float_bits() {
    let mut projection = ProjectionExpressionArena::new();
    let measure = projection.field(FieldId(4));
    let small = projection.field(FieldId(2));
    let flag = projection.field(FieldId(1));
    let large = projection.field(FieldId(3));
    projection.project("measure", &measure).unwrap();
    projection.project("small", &small).unwrap();
    projection.project("small_again", &small).unwrap();
    projection.project("flag", &flag).unwrap();
    projection.project("large", &large).unwrap();
    let mut adapter = ProjectionRequestAdapter::new(FakeRuntime::default(), config(&[&projection]));
    let result = adapter.execute(&input(3), &projection).unwrap();
    assert_eq!(result.row_count(), 3);
    assert_eq!(
        result
            .columns()
            .iter()
            .map(|column| column.field().name.as_str())
            .collect::<Vec<_>>(),
        ["measure", "small", "small_again", "flag", "large"]
    );
    assert_eq!(
        result.columns()[0].values(),
        &ProjectionHostValues::Float64Bits(vec![
            1.5_f64.to_bits(),
            0x7ff8_0000_0000_0042,
            (-0.0_f64).to_bits(),
        ])
    );
    assert_eq!(
        result.columns()[1].validity().as_bytes(),
        Some(&[1, 0, 1][..])
    );
    assert_ne!(
        result.columns()[1].field().id,
        result.columns()[2].field().id
    );
    assert_eq!(
        adapter.runtime().releases,
        ["table", "program", "context", "result"]
    );
}

#[test]
fn preserves_typed_schema_for_empty_rows() {
    let mut projection = ProjectionExpressionArena::new();
    let flag = projection.field(FieldId(1));
    let measure = projection.field(FieldId(4));
    projection.project("flag", &flag).unwrap();
    projection.project("measure", &measure).unwrap();
    let mut adapter = ProjectionRequestAdapter::new(FakeRuntime::default(), config(&[&projection]));
    let result = adapter.execute(&input(0), &projection).unwrap();
    assert_eq!(result.row_count(), 0);
    assert_eq!(
        result.columns()[0].values(),
        &ProjectionHostValues::Boolean(vec![])
    );
    assert_eq!(
        result.columns()[1].values(),
        &ProjectionHostValues::Float64Bits(vec![])
    );
    assert_eq!(result.columns()[1].validity().as_bytes(), Some(&[][..]));
}

#[test]
fn executes_ordered_mixed_fields_literals_typed_null_and_repeated_aliases() {
    let mut projection = ProjectionExpressionArena::new();
    let literal_float = projection.literal(
        Literal::Float64(0x7ff8_0000_0000_0042),
        ValueType::float64(false),
    );
    let small = projection.field(FieldId(2));
    let literal_missing = projection.literal(Literal::Null, ValueType::int64(true));
    let literal_true = projection.literal(Literal::Boolean(true), ValueType::boolean(false));
    let literal_i32 = projection.literal(Literal::Int32(i32::MIN), ValueType::int32(false));
    let literal_i64 = projection.literal(Literal::Int64(i64::MIN + 17), ValueType::int64(false));
    for (alias, expression) in [
        ("literal_float", &literal_float),
        ("small", &small),
        ("literal_missing", &literal_missing),
        ("literal_true", &literal_true),
        ("literal_i32", &literal_i32),
        ("literal_i64", &literal_i64),
        ("literal_true_again", &literal_true),
    ] {
        projection.project(alias, expression).unwrap();
    }
    let mut adapter = ProjectionRequestAdapter::new(FakeRuntime::default(), config(&[&projection]));
    let result = adapter.execute(&input(3), &projection).unwrap();
    assert_eq!(result.row_count(), 3);
    assert_eq!(
        result
            .columns()
            .iter()
            .map(|column| column.field().name.as_str())
            .collect::<Vec<_>>(),
        [
            "literal_float",
            "small",
            "literal_missing",
            "literal_true",
            "literal_i32",
            "literal_i64",
            "literal_true_again",
        ]
    );
    assert_eq!(
        result.columns()[0].values(),
        &ProjectionHostValues::Float64Bits(vec![0x7ff8_0000_0000_0042; 3])
    );
    assert_eq!(
        result.columns()[2].validity().as_bytes(),
        Some(&[0, 0, 0][..])
    );
    assert_eq!(result.columns()[3].values(), result.columns()[6].values());
    assert_ne!(
        result.columns()[3].field().id,
        result.columns()[6].field().id
    );
    assert_eq!(
        adapter.runtime().releases,
        ["table", "program", "context", "result"]
    );
}

#[test]
fn executes_bounded_is_null_fields_literals_and_repeated_dag_occurrences() {
    let mut projection = ProjectionExpressionArena::new();
    let small = projection.field(FieldId(2));
    let large = projection.field(FieldId(3));
    let null = projection.literal(Literal::Null, ValueType::int64(true));
    let truth = projection.literal(Literal::Boolean(true), ValueType::boolean(false));
    let small_is_null = projection.is_null(&small).unwrap();
    let large_is_null = projection.is_null(&large).unwrap();
    let null_is_null = projection.is_null(&null).unwrap();
    let truth_is_null = projection.is_null(&truth).unwrap();
    projection.project("small_is_null", &small_is_null).unwrap();
    projection.project("large_is_null", &large_is_null).unwrap();
    projection
        .project("null_literal_is_null", &null_is_null)
        .unwrap();
    projection
        .project("nonnull_literal_is_null", &truth_is_null)
        .unwrap();
    projection
        .project("small_is_null_again", &small_is_null)
        .unwrap();
    let mut adapter = ProjectionRequestAdapter::new(FakeRuntime::default(), config(&[&projection]));
    let result = adapter.execute(&input(3), &projection).unwrap();
    assert_eq!(result.row_count(), 3);
    assert!(result
        .columns()
        .iter()
        .all(|column| column.field().value_type == ValueType::boolean(false)));
    assert_eq!(
        result.columns()[0].values(),
        &ProjectionHostValues::Boolean(vec![0, 1, 0])
    );
    assert_eq!(
        result.columns()[1].values(),
        &ProjectionHostValues::Boolean(vec![0, 0, 0])
    );
    assert_eq!(result.columns()[0].values(), result.columns()[4].values());
    assert_ne!(
        result.columns()[0].field().id,
        result.columns()[4].field().id
    );
    assert_eq!(
        result.columns()[2].values(),
        &ProjectionHostValues::Boolean(vec![1, 1, 1])
    );
    assert_eq!(
        result.columns()[3].values(),
        &ProjectionHostValues::Boolean(vec![0, 0, 0])
    );
    assert_eq!(
        adapter.runtime().releases,
        ["table", "program", "context", "result"]
    );
}

fn equality_projection() -> ProjectionExpressionArena {
    let mut projection = ProjectionExpressionArena::new();
    let flag = projection.field(FieldId(1));
    let maybe_flag = projection.field(FieldId(5));
    let small = projection.field(FieldId(2));
    let large = projection.field(FieldId(3));
    let maybe_large = projection.field(FieldId(6));
    let truth = projection.literal(Literal::Boolean(true), ValueType::boolean(false));
    let falsehood = projection.literal(Literal::Boolean(false), ValueType::boolean(false));
    let i32_min = projection.literal(Literal::Int32(i32::MIN), ValueType::int32(false));
    let i32_max = projection.literal(Literal::Int32(i32::MAX), ValueType::int32(false));
    let i64_min = projection.literal(Literal::Int64(i64::MIN), ValueType::int64(false));
    let i64_max = projection.literal(Literal::Int64(i64::MAX), ValueType::int64(false));
    let i64_current = projection.literal(Literal::Int64(i64::MIN + 17), ValueType::int64(false));
    let i64_null = projection.literal(Literal::Null, ValueType::int64(true));
    let cases = [
        (
            projection.equal(&flag, &maybe_flag).unwrap(),
            "bool-field-field",
        ),
        (
            projection.equal(&flag, &truth).unwrap(),
            "bool-field-literal",
        ),
        (
            projection.equal(&falsehood, &maybe_flag).unwrap(),
            "bool-literal-field",
        ),
        (
            projection.equal(&falsehood, &truth).unwrap(),
            "bool-literal-literal",
        ),
        (projection.equal(&small, &small).unwrap(), "int32-self"),
        (
            projection.equal(&small, &i32_min).unwrap(),
            "int32-field-min",
        ),
        (
            projection.equal(&i32_max, &small).unwrap(),
            "int32-max-field",
        ),
        (
            projection.equal(&i32_min, &i32_max).unwrap(),
            "int32-extrema",
        ),
        (
            projection.equal(&large, &maybe_large).unwrap(),
            "int64-field-field",
        ),
        (
            projection.equal(&large, &i64_min).unwrap(),
            "int64-field-min",
        ),
        (
            projection.equal(&i64_max, &maybe_large).unwrap(),
            "int64-max-field",
        ),
        (
            projection.equal(&i64_null, &i64_current).unwrap(),
            "int64-null-current",
        ),
    ];
    for (expression, alias) in &cases {
        projection.project(*alias, expression).unwrap();
    }
    projection
        .project("bool-field-literal-again", &cases[1].0)
        .unwrap();
    let reversed = projection.equal(&truth, &flag).unwrap();
    projection
        .project("bool-literal-field-reversed", &reversed)
        .unwrap();
    projection
}

fn to_int64_projection() -> ProjectionExpressionArena {
    let mut projection = ProjectionExpressionArena::new();
    let int32 = projection.field(FieldId(7));
    let nullable_int32 = projection.field(FieldId(2));
    let int64 = projection.field(FieldId(3));
    let nullable_int64 = projection.field(FieldId(6));
    let int32_min = projection.literal(Literal::Int32(i32::MIN), ValueType::int32(false));
    let int32_max = projection.literal(Literal::Int32(i32::MAX), ValueType::int32(false));
    let null_int32 = projection.literal(Literal::Null, ValueType::int32(true));
    let int64_min = projection.literal(Literal::Int64(i64::MIN), ValueType::int64(false));
    let widened = projection.to_int64(&int32).unwrap();
    let widened_nullable = projection.to_int64(&nullable_int32).unwrap();
    let widened_min = projection.to_int64(&int32_min).unwrap();
    let widened_max = projection.to_int64(&int32_max).unwrap();
    let widened_null = projection.to_int64(&null_int32).unwrap();
    let widened_is_null = projection.is_null(&widened_nullable).unwrap();
    let widened_equal_field = projection
        .equal(&widened_nullable, &nullable_int64)
        .unwrap();
    let widened_equal_literal = projection.equal(&widened_min, &int64_min).unwrap();
    for (alias, expression) in [
        ("int32-field", &widened),
        ("nullable-int32-field", &widened_nullable),
        ("int64-identity", &int64),
        ("nullable-int64-identity", &nullable_int64),
        ("int32-min", &widened_min),
        ("int32-max", &widened_max),
        ("null-int32", &widened_null),
        ("nullable-cast-is-null", &widened_is_null),
        ("nullable-cast-equals-nullable-int64", &widened_equal_field),
        ("min-cast-equals-int64-min", &widened_equal_literal),
        ("nullable-int32-field-again", &widened_nullable),
        ("nullable-cast-is-null-again", &widened_is_null),
    ] {
        projection.project(alias, expression).unwrap();
    }
    projection
}

#[test]
fn plans_lossless_to_int64_casts_direct_inputs_reuse_and_order() {
    let projection = to_int64_projection();
    assert_eq!(
        projection
            .nodes
            .iter()
            .filter(|node| matches!(node, ProjectionExpressionNode::ToInt64(_)))
            .count(),
        5
    );
    let plan = build_plan(&schema(), &projection);
    let project_expressions = plan
        .graph()
        .relations
        .iter()
        .find_map(|relation| match &relation.kind {
            BoundRelationKind::Project { expressions, .. } => Some(expressions),
            _ => None,
        })
        .expect("ToInt64 projection relation");
    assert_eq!(project_expressions.len(), 12);
    let projected_expression =
        |index: usize| &plan.graph().expressions[project_expressions[index].0 as usize];
    assert_eq!(
        projected_expression(1).origin,
        projected_expression(10).origin
    );
    assert_eq!(
        projected_expression(7).origin,
        projected_expression(11).origin
    );
    assert!(matches!(
        projected_expression(2).kind,
        BoundExprKind::Field { .. }
    ));
    assert!(matches!(
        projected_expression(3).kind,
        BoundExprKind::Field { .. }
    ));
    let casts = plan
        .graph()
        .expressions
        .iter()
        .filter(|expression| {
            matches!(
                expression.kind,
                BoundExprKind::Call {
                    operation: Operation::ToInt64,
                    ..
                }
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(casts.len(), 10);
    assert!(casts.iter().all(|expression| {
        expression.value_type.data == DataType::Int64
            && expression.value_type.nullable
                == matches!(
                    expression.origin,
                    origin
                        if origin == projected_expression(1).origin
                            || origin == projected_expression(6).origin
                )
    }));
    assert_eq!(
        plan.graph()
            .result
            .fields
            .iter()
            .map(|field| field.name.as_str())
            .collect::<Vec<_>>(),
        [
            "int32-field",
            "nullable-int32-field",
            "int64-identity",
            "nullable-int64-identity",
            "int32-min",
            "int32-max",
            "null-int32",
            "nullable-cast-is-null",
            "nullable-cast-equals-nullable-int64",
            "min-cast-equals-int64-min",
            "nullable-int32-field-again",
            "nullable-cast-is-null-again",
        ]
    );
    assert_eq!(
        plan.graph()
            .result
            .fields
            .iter()
            .map(|field| field.value_type.clone())
            .collect::<Vec<_>>(),
        vec![
            ValueType::int64(false),
            ValueType::int64(true),
            ValueType::int64(false),
            ValueType::int64(true),
            ValueType::int64(false),
            ValueType::int64(false),
            ValueType::int64(true),
            ValueType::boolean(false),
            ValueType::boolean(true),
            ValueType::boolean(false),
            ValueType::int64(true),
            ValueType::boolean(false),
        ]
    );
}

#[test]
fn executes_to_int64_composed_dag_for_nonzero_and_zero_rows() {
    let projection = to_int64_projection();
    for rows in [3, 0] {
        let mut adapter =
            ProjectionRequestAdapter::new(FakeRuntime::default(), config(&[&projection]));
        let result = adapter.execute(&input(rows), &projection).unwrap();
        assert_eq!(result.row_count(), rows as u64);
        assert_eq!(result.columns().len(), 12);
        assert_eq!(result.columns()[1].values(), result.columns()[10].values());
        assert_eq!(result.columns()[7].values(), result.columns()[11].values());
        assert_eq!(
            adapter.runtime().releases,
            ["table", "program", "context", "result"]
        );
    }
}

#[test]
fn admits_every_canonical_int32_literal_payload_for_to_int64() {
    let mut projection = ProjectionExpressionArena::new();
    for (alias, value) in [
        ("int32-min", i32::MIN),
        ("int32-negative-one", -1),
        ("int32-zero", 0),
        ("int32-one", 1),
        ("int32-max", i32::MAX),
    ] {
        let literal = projection.literal(Literal::Int32(value), ValueType::int32(false));
        let widened = projection.to_int64(&literal).unwrap();
        projection.project(alias, &widened).unwrap();
    }
    let mut adapter = ProjectionRequestAdapter::new(FakeRuntime::default(), config(&[&projection]));
    let result = adapter.execute(&input(1), &projection).unwrap();
    assert_eq!(
        result
            .columns()
            .iter()
            .map(|column| match column.values() {
                ProjectionHostValues::Int64(values) => values[0],
                other => panic!("unexpected ToInt64 result: {other:?}"),
            })
            .collect::<Vec<_>>(),
        [i64::from(i32::MIN), -1, 0, 1, i64::from(i32::MAX)]
    );
}

#[test]
fn rejects_to_int64_non_int32_and_nonprimitive_inputs_before_native_handles() {
    let valid = to_int64_projection();
    let mut foreign = ProjectionExpressionArena::new();
    let foreign_int32 = foreign.field(FieldId(7));
    let mut local = ProjectionExpressionArena::new();
    assert!(matches!(
        local.to_int64(&foreign_int32),
        Err(ProjectionExpressionBuildError::ForeignHandle)
    ));
    let local_int32 = local.field(FieldId(7));
    let widened = local.to_int64(&local_int32).unwrap();
    assert!(matches!(
        local.to_int64(&widened),
        Err(ProjectionExpressionBuildError::NonPrimitiveOperand)
    ));

    for operand in [
        ProjectionExpressionNode::Field(FieldId(1)),
        ProjectionExpressionNode::Field(FieldId(3)),
        ProjectionExpressionNode::Field(FieldId(4)),
        ProjectionExpressionNode::Literal {
            value: Literal::Int64(0),
            value_type: ValueType::int64(false),
        },
        ProjectionExpressionNode::Literal {
            value: Literal::Boolean(true),
            value_type: ValueType::int32(false),
        },
        ProjectionExpressionNode::Literal {
            value: Literal::Int32(0),
            value_type: ValueType::int32(true),
        },
        ProjectionExpressionNode::Literal {
            value: Literal::Null,
            value_type: ValueType::int32(false),
        },
    ] {
        let mut projection = ProjectionExpressionArena::new();
        let operand = projection.push(operand);
        let widened = projection.to_int64(&operand).unwrap();
        projection.project("invalid", &widened).unwrap();
        let mut adapter = ProjectionRequestAdapter::new(FakeRuntime::default(), config(&[&valid]));
        let error = adapter.execute(&input(1), &projection).unwrap_err();
        assert_eq!(error.stage(), ProjectionRequestStage::RequestAdmission);
        assert!(adapter.runtime().releases.is_empty());
    }
}

#[test]
fn plans_bounded_equal_shapes_types_nullability_reuse_and_order() {
    let projection = equality_projection();
    let plan = build_plan(&schema(), &projection);
    let project_expressions = plan
        .graph()
        .relations
        .iter()
        .find_map(|relation| match &relation.kind {
            BoundRelationKind::Project { expressions, .. } => Some(expressions),
            _ => None,
        })
        .expect("equality projection relation");
    assert_eq!(project_expressions.len(), projection.outputs().len());
    let projected_expression =
        |index: usize| &plan.graph().expressions[project_expressions[index].0 as usize];
    assert_eq!(
        projected_expression(1).origin,
        projected_expression(12).origin
    );
    assert_ne!(
        projected_expression(1).origin,
        projected_expression(13).origin
    );

    let equal_calls = plan
        .graph()
        .expressions
        .iter()
        .filter_map(|expression| match &expression.kind {
            BoundExprKind::Call {
                operation: Operation::Equal,
                arguments,
                ..
            } => Some((expression, arguments)),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(equal_calls.len(), projection.outputs().len());
    assert!(equal_calls
        .iter()
        .all(|(_, arguments)| arguments.len() == 2));

    let self_equal = equal_calls
        .iter()
        .find(|(expression, _)| expression.id == project_expressions[4])
        .expect("Equal(x, x) expression");
    assert_ne!(self_equal.1[0], self_equal.1[1]);

    assert!(plan.graph().result.fields.iter().all(|field| {
        field.value_type.data == DataType::Boolean
            && field.value_type.nullable
                == matches!(
                    field.name.as_str(),
                    "bool-field-field"
                        | "bool-literal-field"
                        | "int32-self"
                        | "int32-field-min"
                        | "int32-max-field"
                        | "int64-field-field"
                        | "int64-max-field"
                        | "int64-null-current"
                )
    }));
    let ids = plan
        .graph()
        .result
        .fields
        .iter()
        .map(|field| field.id)
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(ids.len(), projection.outputs().len());
}

#[test]
fn equal_reaches_the_public_semantic_pipeline_for_nonzero_and_zero_rows() {
    let projection = equality_projection();
    for rows in [3, 0] {
        let mut adapter =
            ProjectionRequestAdapter::new(FakeRuntime::default(), config(&[&projection]));
        let retained = adapter.execute_retained(&input(rows), &projection).unwrap();
        assert_eq!(retained.expected_row_count(), rows as u64);
        assert_eq!(retained.expected_fields().len(), projection.outputs().len());
        assert!(retained
            .expected_fields()
            .iter()
            .all(|field| field.value_type.data == DataType::Boolean));
        drop(retained);
        assert_eq!(
            adapter.runtime().releases,
            ["table", "program", "context", "result"]
        );
    }
}

fn nested_logic_projection() -> ProjectionExpressionArena {
    let mut projection = ProjectionExpressionArena::new();
    let flag = projection.field(FieldId(1));
    let maybe_flag = projection.field(FieldId(5));
    let null = projection.literal(Literal::Null, ValueType::boolean(true));
    let small = projection.field(FieldId(2));
    let small_is_null = projection.is_null(&small).unwrap();
    let self_and = projection.and(&maybe_flag, &maybe_flag).unwrap();
    let null_or_flag = projection.or(&null, &flag).unwrap();
    let conjunction = projection.and(&self_and, &null_or_flag).unwrap();
    let negated = projection.not(&conjunction).unwrap();
    let root = projection.or(&negated, &small_is_null).unwrap();
    projection.project("logic", &root).unwrap();
    projection.project("logic-again", &root).unwrap();
    projection
}

#[test]
fn plans_nested_three_valued_logic_with_ordered_occurrences_and_reused_roots() {
    let projection = nested_logic_projection();
    let plan = build_plan(&schema(), &projection);
    assert_eq!(plan.graph().result.fields.len(), 2);
    assert!(plan
        .graph()
        .result
        .fields
        .iter()
        .all(|field| field.value_type == ValueType::boolean(true)));
    let projected = plan
        .graph()
        .relations
        .iter()
        .find_map(|relation| match &relation.kind {
            BoundRelationKind::Project { expressions, .. } => Some(expressions),
            _ => None,
        })
        .unwrap();
    let first = &plan.graph().expressions[projected[0].0 as usize];
    let second = &plan.graph().expressions[projected[1].0 as usize];
    assert_eq!(first.origin, second.origin);
    assert_ne!(first.id, second.id);

    let self_and = plan
        .graph()
        .expressions
        .iter()
        .find_map(|expression| match &expression.kind {
            BoundExprKind::Call {
                operation: Operation::And,
                arguments,
                ..
            } if arguments.len() == 2
                && plan.graph().expressions[arguments[0].0 as usize].origin
                    == plan.graph().expressions[arguments[1].0 as usize].origin =>
            {
                Some(arguments)
            }
            _ => None,
        })
        .expect("And(x, x) call");
    assert_ne!(self_and[0], self_and[1]);
    assert!(plan.graph().expressions.iter().any(|expression| matches!(
        expression.kind,
        BoundExprKind::Call {
            operation: Operation::Not,
            ..
        }
    )));
}

#[test]
fn nested_logic_reaches_the_public_pipeline_for_zero_and_nonzero_rows() {
    let projection = nested_logic_projection();
    for rows in [0, 3] {
        let mut adapter =
            ProjectionRequestAdapter::new(FakeRuntime::default(), config(&[&projection]));
        let retained = adapter.execute_retained(&input(rows), &projection).unwrap();
        assert_eq!(retained.expected_row_count(), rows as u64);
        assert_eq!(retained.expected_fields().len(), 2);
        drop(retained);
        assert_eq!(
            adapter.runtime().releases,
            ["table", "program", "context", "result"]
        );
    }
}

#[test]
fn rejects_logic_type_scope_foreign_handles_and_resource_overflow_before_native_handles() {
    let valid = nested_logic_projection();
    let mut foreign = ProjectionExpressionArena::new();
    let foreign_flag = foreign.field(FieldId(1));
    let mut local = ProjectionExpressionArena::new();
    assert!(matches!(
        local.not(&foreign_flag),
        Err(ProjectionExpressionBuildError::ForeignHandle)
    ));
    let local_flag = local.field(FieldId(1));
    let computed = local.not(&local_flag).unwrap();
    assert!(matches!(
        local.is_null(&computed),
        Err(ProjectionExpressionBuildError::NonPrimitiveOperand)
    ));

    let mut non_boolean = ProjectionExpressionArena::new();
    let int32 = non_boolean.field(FieldId(2));
    let invalid_not = non_boolean.not(&int32).unwrap();
    non_boolean.project("invalid", &invalid_not).unwrap();
    let mut adapter = ProjectionRequestAdapter::new(FakeRuntime::default(), config(&[&valid]));
    let error = adapter.execute(&input(1), &non_boolean).unwrap_err();
    assert_eq!(error.stage(), ProjectionRequestStage::RequestAdmission);
    assert!(error.detail().contains("non-Boolean"));
    assert!(adapter.runtime().releases.is_empty());

    let mut bounded_config = config(&[&valid]);
    bounded_config.request_limits.maximum_expression_depth = 2;
    let mut adapter = ProjectionRequestAdapter::new(FakeRuntime::default(), bounded_config);
    let error = adapter.execute(&input(1), &valid).unwrap_err();
    assert_eq!(error.stage(), ProjectionRequestStage::RequestAdmission);
    assert!(error.detail().contains("depth limit"));
    assert!(adapter.runtime().releases.is_empty());

    for constrain in [
        |limits: &mut ProjectionRequestLimits| limits.maximum_expression_nodes = 2,
        |limits: &mut ProjectionRequestLimits| limits.maximum_expression_edges = 1,
        |limits: &mut ProjectionRequestLimits| limits.maximum_projection_fields = 1,
    ] {
        let mut bounded_config = config(&[&valid]);
        constrain(&mut bounded_config.request_limits);
        let mut adapter = ProjectionRequestAdapter::new(FakeRuntime::default(), bounded_config);
        let error = adapter.execute(&input(1), &valid).unwrap_err();
        assert_eq!(error.stage(), ProjectionRequestStage::RequestAdmission);
        assert!(adapter.runtime().releases.is_empty());
    }
}

#[test]
fn logic_operator_and_operand_order_change_the_native_request_digest() {
    fn binary(operation: Operation, reversed: bool) -> ProjectionExpressionArena {
        let mut projection = ProjectionExpressionArena::new();
        let left = projection.field(FieldId(1));
        let right = projection.field(FieldId(5));
        let expression = match (operation, reversed) {
            (Operation::And, false) => projection.and(&left, &right).unwrap(),
            (Operation::And, true) => projection.and(&right, &left).unwrap(),
            (Operation::Or, false) => projection.or(&left, &right).unwrap(),
            _ => unreachable!(),
        };
        projection.project("logic", &expression).unwrap();
        projection
    }
    let and = binary(Operation::And, false);
    let reversed = binary(Operation::And, true);
    let or = binary(Operation::Or, false);
    let config = config(&[&and, &reversed, &or]);
    let descriptor = |projection: &ProjectionExpressionArena| {
        let adapter = ProjectionRequestAdapter::new(FakeRuntime::default(), config.clone());
        let declared = adapter.admit_request(&input(1), projection).unwrap();
        let (plan, physical) = adapter.plan(declared, projection).unwrap();
        select_stage_program(
            &plan,
            &physical,
            SelectOptions::default(),
            adapter.runtime.complete_backend_digest(),
        )
        .unwrap()
    };
    let and = descriptor(&and).normalized_record_digest();
    let reversed = descriptor(&reversed).normalized_record_digest();
    let or = descriptor(&or).normalized_record_digest();
    assert_ne!(and, reversed);
    assert_ne!(and, or);
    assert_ne!(reversed, or);
}

#[test]
fn dead_exploratory_nodes_are_charged_but_not_lowered_or_serialized() {
    fn direct(dead_before: bool, dead_after: bool) -> ProjectionExpressionArena {
        fn append_dead(projection: &mut ProjectionExpressionArena) {
            let left = projection.literal(Literal::Int32(i32::MIN), ValueType::int32(false));
            let right = projection.literal(Literal::Int32(i32::MAX), ValueType::int32(false));
            projection.equal(&left, &right).unwrap();
        }

        let mut projection = ProjectionExpressionArena::new();
        if dead_before {
            append_dead(&mut projection);
        }
        let flag = projection.field(FieldId(1));
        projection.project("flag", &flag).unwrap();
        if dead_after {
            append_dead(&mut projection);
        }
        projection
    }

    let clean = direct(false, false);
    let dead_before = direct(true, false);
    let dead_after = direct(false, true);
    for projection in [&dead_before, &dead_after] {
        let plan = build_plan(&schema(), projection);
        assert!(!plan.graph().expressions.iter().any(|expression| matches!(
            expression.kind,
            BoundExprKind::Call {
                operation: Operation::Equal,
                ..
            }
        )));
    }

    let union_config = config(&[&clean, &dead_before, &dead_after]);
    let descriptor = |projection: &ProjectionExpressionArena| {
        let adapter = ProjectionRequestAdapter::new(FakeRuntime::default(), union_config.clone());
        let declared = adapter.admit_request(&input(1), projection).unwrap();
        let (plan, physical) = adapter.plan(declared, projection).unwrap();
        select_stage_program(
            &plan,
            &physical,
            SelectOptions::default(),
            adapter.runtime.complete_backend_digest(),
        )
        .unwrap()
        .normalized_record_digest()
    };
    assert_eq!(descriptor(&clean), descriptor(&dead_before));
    assert_eq!(descriptor(&clean), descriptor(&dead_after));

    let mut bounded_config = config(&[&clean]);
    bounded_config.request_limits.maximum_expression_nodes = clean.node_count();
    let mut adapter = ProjectionRequestAdapter::new(FakeRuntime::default(), bounded_config);
    let error = adapter.execute(&input(1), &dead_before).unwrap_err();
    assert_eq!(error.stage(), ProjectionRequestStage::RequestAdmission);
    assert!(error.detail().contains("node limit"));
    assert!(adapter.runtime().releases.is_empty());
}

#[test]
fn grossly_oversized_arenas_fail_preflight_before_planning_or_native_handles() {
    let valid = field_projection();
    let mut oversized = ProjectionExpressionArena::new();
    let flag = oversized.field(FieldId(1));
    oversized.project("flag", &flag).unwrap();
    for _ in 0..4096 {
        oversized.literal(Literal::Boolean(true), ValueType::boolean(false));
    }

    let mut request_config = config(&[&valid]);
    request_config.request_limits.maximum_expression_nodes = 8;
    let mut adapter = ProjectionRequestAdapter::new(FakeRuntime::default(), request_config);
    let error = adapter.execute(&input(1), &oversized).unwrap_err();
    assert_eq!(error.stage(), ProjectionRequestStage::RequestAdmission);
    assert!(error.detail().contains("node limit"));
    assert!(adapter.runtime().releases.is_empty());

    let compiler_limits = CompilerLimits {
        nodes: 8,
        ..CompilerLimits::default()
    };
    let error = oversized
        .canonical_plan(&schema(), &SemanticEnvironment::default(), &compiler_limits)
        .unwrap_err();
    assert_eq!(error.stage(), ProjectionRequestStage::SemanticPlanning);
    assert!(error.detail().contains("compiler node"));
}

#[test]
fn compiler_envelope_preflight_is_allocation_free_and_precedes_semantic_admission() {
    fn admitted_error_without_vectors(
        projection: &ProjectionExpressionArena,
        config: ProjectionRequestConfig,
    ) -> ProjectionRequestError {
        reset_admission_vector_reserved_slots();
        let mut adapter = ProjectionRequestAdapter::new(FakeRuntime::default(), config);
        let error = adapter.execute(&input(1), projection).unwrap_err();
        assert_eq!(admission_vector_reserved_slots(), 0);
        assert!(adapter.runtime().releases.is_empty());
        error
    }

    let valid = field_projection();
    let mut node_heavy = ProjectionExpressionArena::new();
    let flag = node_heavy.field(FieldId(1));
    node_heavy.project("flag", &flag).unwrap();
    for _ in 0..4096 {
        node_heavy.literal(Literal::Boolean(true), ValueType::boolean(false));
    }
    assert_eq!(node_heavy.submitted_edges, 0);
    let mut compiler_limited = config(&[&valid]);
    compiler_limited.compiler_limits.nodes = 16;
    compiler_limited.request_limits.maximum_expression_nodes = 5000;
    compiler_limited.request_limits.maximum_expression_edges = 10_000;
    let error = admitted_error_without_vectors(&node_heavy, compiler_limited);
    assert_eq!(error.stage(), ProjectionRequestStage::RequestAdmission);
    assert!(error.detail().contains("compiler node-and-edge"));

    let mut edge_heavy = ProjectionExpressionArena::new();
    let root = edge_heavy.field(FieldId(1));
    edge_heavy.project("flag", &root).unwrap();
    let mut previous = root;
    for _ in 0..64 {
        previous = edge_heavy.and(&previous, &previous).unwrap();
    }
    assert_eq!(edge_heavy.submitted_edges, 128);
    let mut edge_compiler_limited = config(&[&valid]);
    edge_compiler_limited.compiler_limits.nodes = 80;
    edge_compiler_limited
        .request_limits
        .maximum_expression_nodes = 5000;
    edge_compiler_limited
        .request_limits
        .maximum_expression_edges = 10_000;
    let error = admitted_error_without_vectors(&edge_heavy, edge_compiler_limited.clone());
    assert!(error.detail().contains("compiler node-and-edge"));

    let mut node_cap_first = edge_compiler_limited.clone();
    node_cap_first.request_limits.maximum_expression_nodes = 32;
    node_cap_first.request_limits.maximum_expression_edges = 1;
    let error = admitted_error_without_vectors(&edge_heavy, node_cap_first);
    assert!(error.detail().contains("configured node limit"));

    let mut edge_cap_second = edge_compiler_limited;
    edge_cap_second.request_limits.maximum_expression_edges = 1;
    let error = admitted_error_without_vectors(&edge_heavy, edge_cap_second);
    assert!(error.detail().contains("configured edge limit"));
}

#[test]
fn rejects_equal_near_misses_before_native_handles() {
    let valid = equality_projection();
    let invalid = [
        (
            ProjectionExpressionNode::Field(FieldId(999)),
            ProjectionExpressionNode::Field(FieldId(1)),
        ),
        (
            ProjectionExpressionNode::Field(FieldId(4)),
            ProjectionExpressionNode::Field(FieldId(4)),
        ),
        (
            ProjectionExpressionNode::Field(FieldId(1)),
            ProjectionExpressionNode::Field(FieldId(2)),
        ),
        (
            ProjectionExpressionNode::Literal {
                value: Literal::Boolean(true),
                value_type: ValueType::int32(false),
            },
            ProjectionExpressionNode::Field(FieldId(2)),
        ),
        (
            ProjectionExpressionNode::Literal {
                value: Literal::Float64(0),
                value_type: ValueType::float64(false),
            },
            ProjectionExpressionNode::Field(FieldId(4)),
        ),
    ];
    for (left, right) in invalid {
        let mut projection = ProjectionExpressionArena::new();
        let left = projection.push(left);
        let right = projection.push(right);
        let equal = projection.equal(&left, &right).unwrap();
        projection.project("invalid", &equal).unwrap();
        let mut adapter = ProjectionRequestAdapter::new(FakeRuntime::default(), config(&[&valid]));
        let error = adapter.execute(&input(1), &projection).unwrap_err();
        assert_eq!(error.stage(), ProjectionRequestStage::RequestAdmission);
        assert!(adapter.runtime().releases.is_empty());
    }
}

#[test]
fn admits_arbitrary_equal_literal_payloads_and_typed_nulls() {
    fn projection_with_payloads(
        boolean: bool,
        int32: i32,
        int64: i64,
    ) -> ProjectionExpressionArena {
        let mut projection = ProjectionExpressionArena::new();
        let bool_field = projection.field(FieldId(1));
        let nullable_bool_field = projection.field(FieldId(5));
        let int32_field = projection.field(FieldId(2));
        let int64_field = projection.field(FieldId(3));
        let bool_literal = projection.literal(Literal::Boolean(boolean), ValueType::boolean(false));
        let bool_null = projection.literal(Literal::Null, ValueType::boolean(true));
        let int32_literal = projection.literal(Literal::Int32(int32), ValueType::int32(false));
        let int32_null = projection.literal(Literal::Null, ValueType::int32(true));
        let int64_literal = projection.literal(Literal::Int64(int64), ValueType::int64(false));
        let int64_null = projection.literal(Literal::Null, ValueType::int64(true));
        for (alias, left, right) in [
            ("bool-arbitrary", bool_literal, bool_field),
            ("bool-null", bool_null, nullable_bool_field),
            ("int32-arbitrary", int32_literal, int32_field.clone()),
            ("int32-null", int32_null, int32_field),
            ("int64-arbitrary", int64_literal, int64_field.clone()),
            ("int64-null", int64_null, int64_field),
        ] {
            let equal = projection.equal(&left, &right).unwrap();
            projection.project(alias, &equal).unwrap();
        }
        projection
    }
    let valid = projection_with_payloads(true, i32::MIN, i64::MIN);
    let projection = projection_with_payloads(false, 42, 42);
    let mut adapter = ProjectionRequestAdapter::new(FakeRuntime::default(), config(&[&valid]));
    drop(adapter.execute_retained(&input(1), &projection).unwrap());
    assert_eq!(
        adapter.runtime().releases,
        ["table", "program", "context", "result"]
    );
}

#[test]
fn rejects_is_null_undeclared_or_malformed_literals_before_handles() {
    let mut valid = ProjectionExpressionArena::new();
    let small = valid.field(FieldId(2));
    let small_is_null = valid.is_null(&small).unwrap();
    valid.project("small_is_null", &small_is_null).unwrap();
    let invalid = [
        ProjectionExpressionNode::Field(FieldId(999)),
        ProjectionExpressionNode::Literal {
            value: Literal::Int32(7),
            value_type: ValueType::int32(true),
        },
        ProjectionExpressionNode::Literal {
            value: Literal::Boolean(true),
            value_type: ValueType::int32(false),
        },
    ];
    for operand in invalid {
        let mut projection = ProjectionExpressionArena::new();
        let operand = projection.push(operand);
        let is_null = projection.is_null(&operand).unwrap();
        projection.project("invalid", &is_null).unwrap();
        let mut adapter = ProjectionRequestAdapter::new(FakeRuntime::default(), config(&[&valid]));
        let error = adapter.execute(&input(1), &projection).unwrap_err();
        assert_eq!(error.stage(), ProjectionRequestStage::RequestAdmission);
        assert!(adapter.runtime().releases.is_empty());
    }
}

#[test]
fn admits_is_null_for_every_supported_fixed_width_literal_contract() {
    let mut fixture = ProjectionExpressionArena::new();
    let fixture_literals = [
        fixture.literal(Literal::Boolean(true), ValueType::boolean(false)),
        fixture.literal(Literal::Int32(0), ValueType::int32(false)),
        fixture.literal(Literal::Int64(0), ValueType::int64(false)),
        fixture.literal(Literal::Float64(0), ValueType::float64(false)),
        fixture.literal(Literal::Null, ValueType::boolean(true)),
        fixture.literal(Literal::Null, ValueType::int32(true)),
        fixture.literal(Literal::Null, ValueType::int64(true)),
        fixture.literal(Literal::Null, ValueType::float64(true)),
    ];
    for (index, literal) in fixture_literals.into_iter().enumerate() {
        let is_null = fixture.is_null(&literal).unwrap();
        fixture
            .project(format!("fixture-{index}"), &is_null)
            .unwrap();
    }

    let mut projection = ProjectionExpressionArena::new();
    let literals = [
        projection.literal(Literal::Boolean(false), ValueType::boolean(false)),
        projection.literal(Literal::Int32(42), ValueType::int32(false)),
        projection.literal(Literal::Int64(42), ValueType::int64(false)),
        projection.literal(
            Literal::Float64(42.5_f64.to_bits()),
            ValueType::float64(false),
        ),
        projection.literal(Literal::Null, ValueType::boolean(true)),
        projection.literal(Literal::Null, ValueType::int32(true)),
        projection.literal(Literal::Null, ValueType::int64(true)),
        projection.literal(Literal::Null, ValueType::float64(true)),
    ];
    for (index, literal) in literals.into_iter().enumerate() {
        let is_null = projection.is_null(&literal).unwrap();
        projection
            .project(format!("literal-{index}-is-null"), &is_null)
            .unwrap();
    }
    let mut adapter = ProjectionRequestAdapter::new(FakeRuntime::default(), config(&[&fixture]));
    drop(adapter.execute_retained(&input(1), &projection).unwrap());
    assert_eq!(
        adapter.runtime().releases,
        ["table", "program", "context", "result"]
    );
}

fn field_projection() -> ProjectionExpressionArena {
    let mut projection = ProjectionExpressionArena::new();
    let flag = projection.field(FieldId(1));
    projection.project("flag", &flag).unwrap();
    projection
}

#[test]
fn retained_result_is_the_only_live_handle_before_export() {
    let projection = field_projection();
    let mut adapter = ProjectionRequestAdapter::new(FakeRuntime::default(), config(&[&projection]));
    let mut retained = adapter.execute_retained(&input(1), &projection).unwrap();
    assert_eq!(retained.runtime.releases, ["table", "program", "context"]);
    assert_eq!(retained.export_host().unwrap().row_count(), 1);
    drop(retained);
    assert_eq!(
        adapter.runtime().releases,
        ["table", "program", "context", "result"]
    );
}

#[test]
fn rejects_malformed_or_unauthorized_literals_before_native_handles() {
    let mut valid = ProjectionExpressionArena::new();
    let truth = valid.literal(Literal::Boolean(true), ValueType::boolean(false));
    valid.project("truth", &truth).unwrap();
    let invalid = [
        (Literal::Boolean(true), ValueType::int32(false)),
        (Literal::Int32(7), ValueType::int32(true)),
        (Literal::Null, ValueType::int64(false)),
        (Literal::Text("unsupported".into()), ValueType::text(false)),
    ];
    for (value, value_type) in invalid {
        let mut projection = ProjectionExpressionArena::new();
        let literal = projection.literal(value, value_type);
        projection.project("invalid", &literal).unwrap();
        let mut adapter = ProjectionRequestAdapter::new(FakeRuntime::default(), config(&[&valid]));
        let error = adapter.execute(&input(1), &projection).unwrap_err();
        assert_eq!(error.stage(), ProjectionRequestStage::RequestAdmission);
        assert!(error.detail().contains("literal payload"));
        assert!(adapter.runtime().releases.is_empty());
    }
}

#[test]
fn rejects_unsupported_scope_before_native_handles() {
    let valid = field_projection();
    let mut adapter = ProjectionRequestAdapter::new(FakeRuntime::default(), config(&[&valid]));

    let error = adapter
        .execute(&input(1), &ProjectionExpressionArena::new())
        .unwrap_err();
    assert_eq!(error.stage(), ProjectionRequestStage::RequestAdmission);
    let mut missing = ProjectionExpressionArena::new();
    let missing_field = missing.field(FieldId(999));
    missing.project("missing", &missing_field).unwrap();
    let error = adapter.execute(&input(1), &missing).unwrap_err();
    assert_eq!(error.stage(), ProjectionRequestStage::RequestAdmission);
    assert!(adapter.runtime().releases.is_empty());

    let other_schema = schema();
    let domain = Arc::new(RowDomain::try_new("different-domain", 1).unwrap());
    let column = BoundColumn::try_new_host(
        domain.clone(),
        ValueType::boolean(false),
        HostColumnValues::Boolean(Arc::from([1_u8])),
        HostValidity::AllValid,
    )
    .unwrap();
    let table = BoundTable::try_new(
        InputId::try_new("input").unwrap(),
        domain,
        vec![(other_schema.inputs[0].fields[0].clone(), column)],
    )
    .unwrap();
    let mismatched = BoundInput::try_new(table, vec![]).unwrap();
    let error = adapter.execute(&mismatched, &valid).unwrap_err();
    assert_eq!(error.stage(), ProjectionRequestStage::InputAdmission);
    assert!(adapter.runtime().releases.is_empty());
}

#[test]
fn every_post_context_failure_releases_all_acquired_handles() {
    let projection = field_projection();
    let cases = [
        (Failure::Compile, vec!["context"]),
        (Failure::Import, vec!["program", "context"]),
        (Failure::Execute, vec!["table", "program", "context"]),
        (
            Failure::Export,
            vec!["table", "program", "context", "result"],
        ),
    ];
    for (failure, expected) in cases {
        let runtime = FakeRuntime {
            failure: Some(failure),
            ..FakeRuntime::default()
        };
        let mut adapter = ProjectionRequestAdapter::new(runtime, config(&[&projection]));
        assert!(adapter.execute(&input(1), &projection).is_err());
        assert_eq!(adapter.runtime().releases, expected);
        adapter.runtime_mut().failure = None;
        adapter.runtime_mut().releases.clear();
        assert_eq!(
            adapter.execute(&input(1), &projection).unwrap().row_count(),
            1
        );
        assert_eq!(
            adapter.runtime().releases,
            ["table", "program", "context", "result"]
        );
    }
}

#[test]
fn result_row_count_mismatch_and_oversize_fail_before_value_validation() {
    let projection = field_projection();
    for reported_rows in [2, ProjectionRequestLimits::default().maximum_rows + 1] {
        let runtime = FakeRuntime {
            reported_rows: Some(reported_rows),
            ..FakeRuntime::default()
        };
        let mut adapter = ProjectionRequestAdapter::new(runtime, config(&[&projection]));
        let error = adapter
            .execute_retained(&input(1), &projection)
            .err()
            .expect("invalid metadata must not publish a retained result");
        assert_eq!(error.stage(), ProjectionRequestStage::ResultValidation);
        assert!(error.detail().contains("row count"));
        assert_eq!(adapter.runtime().validation_calls, 1);
        assert_eq!(adapter.runtime().export_calls, 0);
        assert_eq!(
            adapter.runtime().releases,
            ["table", "program", "context", "result"]
        );
        adapter.runtime_mut().reported_rows = None;
        adapter.runtime_mut().releases.clear();
        assert_eq!(
            adapter.execute(&input(1), &projection).unwrap().row_count(),
            1
        );
        assert_eq!(
            adapter.runtime().releases,
            ["table", "program", "context", "result"]
        );
        assert_eq!(adapter.runtime().export_calls, 1);
    }
}

#[test]
fn result_field_metadata_drift_rejects_before_export_and_allows_retry() {
    let projection = field_projection();
    let runtime = FakeRuntime {
        reported_fields: Some(2),
        ..FakeRuntime::default()
    };
    let mut adapter = ProjectionRequestAdapter::new(runtime, config(&[&projection]));
    let error = adapter
        .execute_retained(&input(1), &projection)
        .err()
        .expect("field metadata drift must not publish a retained result");
    assert_eq!(error.stage(), ProjectionRequestStage::ResultValidation);
    assert!(error.detail().contains("field count"));
    assert_eq!(adapter.runtime().validation_calls, 1);
    assert_eq!(adapter.runtime().export_calls, 0);
    assert_eq!(
        adapter.runtime().releases,
        ["table", "program", "context", "result"]
    );

    adapter.runtime_mut().reported_fields = None;
    adapter.runtime_mut().releases.clear();
    assert_eq!(
        adapter.execute(&input(1), &projection).unwrap().row_count(),
        1
    );
    assert_eq!(adapter.runtime().validation_calls, 2);
    assert_eq!(adapter.runtime().export_calls, 1);
    assert_eq!(
        adapter.runtime().releases,
        ["table", "program", "context", "result"]
    );
}

#[test]
fn a_binder_rejection_lists_each_diagnostic_in_its_debug_text() {
    use cugeo_geometry_plan::{Diagnostic, DiagnosticCode, DiagnosticSubject, Location, Source};
    let at = |location| {
        Some(Source {
            adapter: "adapter".into(),
            location,
        })
    };
    let diagnostics = [
        Diagnostic {
            code: DiagnosticCode::TypeMismatch,
            subject: DiagnosticSubject::Expression(cugeo_geometry_plan::ExprId(2)),
            source: at(Location::Byte(41)),
            detail: "predicate requires Boolean".into(),
        },
        Diagnostic {
            code: DiagnosticCode::InvalidScope,
            subject: DiagnosticSubject::Text("scope".into()),
            source: None,
            detail: "d".into(),
        },
    ];
    let error = admission::rejected_binding(&diagnostics);
    assert_eq!(error.stage(), ProjectionRequestStage::SemanticPlanning);
    assert_eq!(
        error.detail(),
        r#"canonical binding rejected expression projection: [Diagnostic { code: TypeMismatch, subject: "2", source: Some(Source { adapter: "adapter", location: "byte:41" }), arguments: {"detail": "predicate requires Boolean"} }, Diagnostic { code: InvalidScope, subject: "scope", source: None, arguments: {"detail": "d"} }]"#
    );
}

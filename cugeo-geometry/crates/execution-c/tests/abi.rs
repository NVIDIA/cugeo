// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The C entry points: compiled plans equal the SQL frontend's, every status
//! class is reported with its layer, a refused compile publishes no handle,
//! and a later compile succeeds.
use cugeo_geometry_execution_c::abi::{
    self, Diagnostic, Failure, Field, INTERNAL, INVALID_ARGUMENT, LAYER_BINDER, LAYER_NONE,
    LAYER_REQUEST, LAYER_SELECT, MISSING_CAPABILITY, RESOURCE_LIMIT, SUCCESS, UNSUPPORTED_MEANING,
};
use cugeo_geometry_execution_c::fragment::{self, Projection};
use cugeo_geometry_execution_c::function;
use cugeo_geometry_plan::{
    Field as PlanField, FieldId, InputSchema, SchemaSnapshot, Shape, ValueType,
};

fn field(id: u32, kind: u32, family_mask: u32, assurance: u32) -> Field {
    Field {
        id,
        kind,
        nullable: 1,
        family_mask,
        assurance,
    }
}

fn join_fields(family_mask: u32) -> Vec<Field> {
    vec![
        field(902, 5, 0, 0),
        field(73, 7, family_mask, 1),
        field(19, 3, 0, 0),
    ]
}

fn join_request(left: &[Field], right: &[Field], projections: &[Projection]) -> fragment::Request {
    fragment::Request {
        struct_size: std::mem::size_of::<fragment::Request>() as u32,
        inputs: [left, right].map(|fields| fragment::Input {
            fields: fields.as_ptr(),
            count: fields.len() as u32,
            geometry_channel: 1,
        }),
        operation: 3,
        join_kind: 0,
        profile: 1,
        projections: projections.as_ptr(),
        projection_count: projections.len() as u32,
    }
}

fn diagnostic() -> Diagnostic {
    Diagnostic {
        struct_size: std::mem::size_of::<Diagnostic>() as u32,
        status: -1,
        layer: 99,
        subject: [0xff; 128],
        reason: [0xff; 884],
    }
}

fn text(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|b| *b == 0).expect("NUL-terminated");
    String::from_utf8(bytes[..end].to_vec()).unwrap()
}

/// Compile `request`; return its status, the diagnostic and the handle.
fn compile_join(request: &fragment::Request) -> (i32, Diagnostic, *mut fragment::Compiled) {
    let mut output = std::ptr::dangling_mut();
    let mut report = diagnostic();
    let status =
        unsafe { fragment::cugeo_geometry_fragment_compile(request, &mut output, &mut report) };
    (status, report, output)
}

fn compile_function(request: &function::Request) -> (i32, Diagnostic, *mut function::Compiled) {
    let mut output = std::ptr::dangling_mut();
    let mut report = diagnostic();
    let status =
        unsafe { function::cugeo_geometry_function_compile(request, &mut output, &mut report) };
    (status, report, output)
}

fn schema(inputs: &[(&str, &[Field], Option<u32>)]) -> SchemaSnapshot {
    SchemaSnapshot {
        version: "fragment".into(),
        inputs: inputs
            .iter()
            .enumerate()
            .map(|(side, (name, fields, geometry))| InputSchema {
                name: (*name).into(),
                fields: fields
                    .iter()
                    .map(|f| PlanField {
                        id: FieldId(f.id),
                        name: format!("f{}", f.id),
                        value_type: match f.kind {
                            1 => ValueType::boolean(true),
                            3 => ValueType::int64(true),
                            5 => ValueType::text(true),
                            _ => ValueType::geometry(
                                [
                                    cugeo_geometry_plan::Family::Point,
                                    cugeo_geometry_plan::Family::LineString,
                                    cugeo_geometry_plan::Family::Polygon,
                                    cugeo_geometry_plan::Family::MultiPoint,
                                    cugeo_geometry_plan::Family::MultiLineString,
                                    cugeo_geometry_plan::Family::MultiPolygon,
                                    cugeo_geometry_plan::Family::GeometryCollection,
                                ]
                                .into_iter()
                                .enumerate()
                                .filter(|(bit, _)| f.family_mask & (1 << bit) != 0)
                                .map(|(_, family)| family),
                                true,
                            ),
                        },
                    })
                    .collect(),
                shape: Shape::Relation,
                row_domain: if inputs.len() == 1 {
                    "rows".into()
                } else {
                    format!("domain{side}")
                },
                active_geometry: geometry.map(FieldId),
                host: None,
            })
            .collect(),
        ..Default::default()
    }
}

fn sql_plan(schema: &SchemaSnapshot, sql: &str) -> cugeo_geometry_plan::CanonicalPlan {
    let catalog = cugeo_geometry_sql::SqlCatalog {
        version: schema.version.clone(),
        tables: schema
            .inputs
            .iter()
            .map(|input| {
                serde_json::from_value(serde_json::json!({
                    "schema": "public", "name": input.name, "declaration": input,
                    "plain_relation": true, "source_types": cugeo_geometry_sql::SqlSourceProfile { text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"), geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry") }.fields(&input.fields)
                }))
                .unwrap()
            })
            .collect(),
        ..Default::default()
    };
    let cugeo_geometry_sql::CompileOutcome::Compiled(compiled) =
        cugeo_geometry_sql::compile(sql, &catalog, &Default::default())
    else {
        panic!("equivalent SQL did not bind: {sql}")
    };
    compiled.plan
}

#[test]
fn join_matches_sql_and_owns_its_recipe() {
    let left = join_fields(1);
    let right = join_fields(4);
    let projections = vec![
        Projection {
            input: 1,
            channel: 2,
        },
        Projection {
            input: 0,
            channel: 0,
        },
        Projection {
            input: 0,
            channel: 1,
        },
        Projection {
            input: 1,
            channel: 2,
        },
    ];
    let (status, report, output) = compile_join(&join_request(&left, &right, &projections));
    assert_eq!(status, SUCCESS, "{}", text(&report.reason));
    assert_eq!((report.status, report.layer), (SUCCESS, LAYER_NONE));
    let expected = sql_plan(
        &schema(&[("input0", &left, Some(73)), ("input1", &right, Some(73))]),
        "SELECT r.f19 AS out0, p.f902 AS out1, p.f73 AS out2, r.f19 AS out3 \
         FROM input0 p INNER JOIN input1 r ON ST_Within(p.f73, r.f73)",
    );
    assert!(unsafe { &*output }
        .plan()
        .semantically_equivalent(&expected));
    drop((left, right, projections));
    let mut recipe = fragment::Recipe::default();
    assert_eq!(
        unsafe { fragment::cugeo_geometry_fragment_recipe(output, &mut recipe) },
        SUCCESS
    );
    assert_eq!(
        recipe,
        fragment::Recipe {
            operation: 3,
            join_kind: 0,
            operand_order: 0,
            point_input: 0,
            profile: 1,
            geometry_channels: [1, 1],
            assurance: [1, 1],
            projection_count: 4,
        }
    );
    let mut projection = Projection::default();
    assert_eq!(
        unsafe { fragment::cugeo_geometry_fragment_projection(output, 3, &mut projection) },
        SUCCESS
    );
    assert_eq!(
        projection,
        Projection {
            input: 1,
            channel: 2
        }
    );
    assert_eq!(
        unsafe { fragment::cugeo_geometry_fragment_projection(output, 4, &mut projection) },
        INVALID_ARGUMENT
    );
    assert_eq!(projection, Projection::default());
    unsafe { fragment::cugeo_geometry_fragment_release(output) };
}

#[test]
fn mixed_family_payload_declarations_survive_join_and_scalar_binding() {
    use cugeo_geometry_plan::Family::{Point, Polygon};
    let mut left = join_fields(1);
    let right = join_fields(4);
    left.push(field(808, 7, (1 << 0) | (1 << 2), 0));
    let projections = [
        Projection {
            input: 0,
            channel: 3,
        },
        Projection {
            input: 0,
            channel: 3,
        },
    ];
    let mut expected_schema = schema(&[("input0", &left, Some(73)), ("input1", &right, Some(73))]);
    expected_schema.inputs[0].fields[3].value_type = ValueType::geometry([Point, Polygon], true);
    let (status, report, output) = compile_join(&join_request(&left, &right, &projections));
    assert_eq!(status, SUCCESS, "{}", text(&report.reason));
    let expected = sql_plan(&expected_schema,
        "SELECT p.f808 AS out0, p.f808 AS out1 FROM input0 p INNER JOIN input1 r ON ST_Within(p.f73, r.f73)");
    let matches = unsafe { &*output }
        .plan()
        .semantically_equivalent(&expected);
    unsafe { fragment::cugeo_geometry_fragment_release(output) };
    assert!(matches, "join must retain the complete carried family set");

    let mut fields = scalar_fields();
    fields.push(field(808, 7, (1 << 0) | (1 << 2), 0));
    let mut expected_schema = schema(&[("input", &fields, None)]);
    expected_schema.inputs[0].fields[3].value_type = ValueType::geometry([Point, Polygon], true);
    let (status, report, output) = compile_function(&scalar_request(&fields, 1));
    assert_eq!(status, SUCCESS, "{}", text(&report.reason));
    let expected = sql_plan(&expected_schema, "SELECT ST_Area(f91) AS value FROM input");
    let plan = unsafe { &*output }.plan();
    let area_matches = plan.semantically_equivalent(&expected);
    let declarations_match = plan.matches_declarations(&expected_schema, &Default::default());
    expected_schema.inputs[0].fields[3].value_type = ValueType::geometry([Point], true);
    let narrowed_matches = plan.matches_declarations(&expected_schema, &Default::default());
    unsafe { function::cugeo_geometry_function_release(output) };
    assert!(
        area_matches,
        "a mixed carried field must leave Area semantics unchanged"
    );
    assert!(
        declarations_match,
        "the scalar input snapshot must retain the complete family set"
    );
    assert!(
        !narrowed_matches,
        "the scalar input snapshot must reject a narrowed carried declaration"
    );
}

#[test]
fn family_masks_refuse_at_the_owning_layer_without_poisoning_later_requests() {
    let right = join_fields(4);
    let projection = [Projection {
        input: 0,
        channel: 0,
    }];
    // Mask 5 is Point|Polygon. Undefined bits are ABI misuse; defined but
    // inconsistent declarations are request errors; evaluation stays in Select.
    let cases = [
        (1, 0, 1, UNSUPPORTED_MEANING, LAYER_REQUEST),
        (1, 1 << 7, 1, INVALID_ARGUMENT, LAYER_NONE),
        (1, (1 << 31) | 1, 1, INVALID_ARGUMENT, LAYER_NONE),
        (0, 1, 0, UNSUPPORTED_MEANING, LAYER_REQUEST),
        (0, 0, 1, UNSUPPORTED_MEANING, LAYER_REQUEST),
        (1, 5, 1, MISSING_CAPABILITY, LAYER_SELECT),
        (1, 2, 1, MISSING_CAPABILITY, LAYER_SELECT),
        (1, 8, 1, MISSING_CAPABILITY, LAYER_SELECT),
        (1, 16, 1, MISSING_CAPABILITY, LAYER_SELECT),
        (1, 32, 1, MISSING_CAPABILITY, LAYER_SELECT),
        (1, 64, 1, MISSING_CAPABILITY, LAYER_SELECT),
    ];
    for (channel, mask, assurance, expected, layer) in cases {
        let mut left = join_fields(1);
        left[channel].family_mask = mask;
        left[channel].assurance = assurance;
        let (status, report, output) = compile_join(&join_request(&left, &right, &projection));
        assert_eq!(
            (status, report.status, report.layer, output.is_null()),
            (expected, expected, layer, true),
            "join channel {channel} mask {mask}"
        );
        let good = join_fields(1);
        let (status, _, output) = compile_join(&join_request(&good, &right, &projection));
        assert_eq!(status, SUCCESS);
        unsafe { fragment::cugeo_geometry_fragment_release(output) };

        let mut fields = scalar_fields();
        let scalar_channel = if channel == 1 { 0 } else { 1 };
        fields[scalar_channel].family_mask = mask;
        fields[scalar_channel].assurance = assurance;
        let (status, report, output) = compile_function(&scalar_request(&fields, 1));
        assert_eq!(
            (status, report.status, report.layer, output.is_null()),
            (expected, expected, layer, true),
            "scalar mask {mask}"
        );
        let good = scalar_fields();
        let (status, _, output) = compile_function(&scalar_request(&good, 1));
        assert_eq!(status, SUCCESS);
        unsafe { function::cugeo_geometry_function_release(output) };
    }
}

#[test]
fn mixed_evaluated_families_do_not_widen_any_fragment_recipe() {
    for side in 0..2 {
        let mut inputs = [join_fields(1), join_fields(4)];
        inputs[side][1].family_mask = 5;
        let (status, report, output) = compile_join(&join_request(
            &inputs[0],
            &inputs[1],
            &[Projection::default()],
        ));
        assert_eq!(
            (status, report.layer, output.is_null()),
            (MISSING_CAPABILITY, LAYER_SELECT, true)
        );
    }
    for operation in 1..=6 {
        let pair = matches!(operation, 3 | 6);
        for channel in if pair { vec![0, 2] } else { vec![0] } {
            let mut fields = scalar_fields();
            fields[channel].family_mask = 5;
            let (status, report, output) = compile_function(&scalar_request(&fields, operation));
            assert_eq!(
                (status, report.layer, output.is_null()),
                (MISSING_CAPABILITY, LAYER_SELECT, true),
                "operation {operation} argument channel {channel}"
            );
        }
    }
}

#[test]
fn every_defined_family_can_be_carried_without_becoming_an_evaluated_operand() {
    use cugeo_geometry_plan::Family::*;
    for (bit, family) in [
        Point,
        LineString,
        Polygon,
        MultiPoint,
        MultiLineString,
        MultiPolygon,
        GeometryCollection,
    ]
    .into_iter()
    .enumerate()
    {
        let mut left = join_fields(1);
        left.push(field(808, 7, 1 << bit, 0));
        let right = join_fields(4);
        let projections = [Projection {
            input: 0,
            channel: 3,
        }];
        let (status, report, output) = compile_join(&join_request(&left, &right, &projections));
        assert_eq!(status, SUCCESS, "{}", text(&report.reason));
        let mut expected_schema =
            schema(&[("input0", &left, Some(73)), ("input1", &right, Some(73))]);
        expected_schema.inputs[0].fields[3].value_type = ValueType::geometry([family], true);
        assert!(unsafe { &*output }
            .plan()
            .semantically_equivalent(&sql_plan(
            &expected_schema,
            "SELECT p.f808 AS out0 FROM input0 p INNER JOIN input1 r ON ST_Within(p.f73, r.f73)"
        )));
        unsafe { fragment::cugeo_geometry_fragment_release(output) };
    }
}

#[test]
fn unchecked_and_invalid_geometry_compile_and_the_recipes_carry_their_assurance() {
    // MISSING (0) and INVALID (2) geometry compile; the recipe returns the tag.
    for tag in [0, 2] {
        let mut left = join_fields(1);
        left[1].assurance = tag;
        let right = join_fields(4);
        let projections = [Projection::default()];
        let (status, report, output) = compile_join(&join_request(&left, &right, &projections));
        assert_eq!(status, SUCCESS, "{}", text(&report.reason));
        let mut recipe = fragment::Recipe::default();
        assert_eq!(
            unsafe { fragment::cugeo_geometry_fragment_recipe(output, &mut recipe) },
            SUCCESS
        );
        assert_eq!(recipe.assurance, [tag, 1]);
        unsafe { fragment::cugeo_geometry_fragment_release(output) };

        let mut fields = scalar_fields();
        fields[0].assurance = tag;
        let (status, report, output) = compile_function(&scalar_request(&fields, 1));
        assert_eq!(status, SUCCESS, "{}", text(&report.reason));
        let mut recipe = function::Recipe::default();
        assert_eq!(
            unsafe { function::cugeo_geometry_function_recipe(output, &mut recipe) },
            SUCCESS
        );
        assert_eq!(recipe.assurance[0], tag);
        unsafe { function::cugeo_geometry_function_release(output) };
    }
    // An undefined tag is the embedding's misuse.
    let mut left = join_fields(1);
    left[1].assurance = 3;
    let right = join_fields(4);
    let projections = [Projection::default()];
    let (status, _, output) = compile_join(&join_request(&left, &right, &projections));
    assert_eq!(status, INVALID_ARGUMENT);
    assert!(output.is_null());
}

#[test]
fn point_first_intersects_over_point_and_polygon_compiles_with_its_recipe() {
    let (left, right) = (join_fields(1), join_fields(4));
    let projections = [Projection {
        input: 1,
        channel: 0,
    }];
    let mut request = join_request(&left, &right, &projections);
    request.operation = 1;
    let (status, report, output) = compile_join(&request);
    assert_eq!(status, SUCCESS, "{}", text(&report.reason));
    let mut recipe = fragment::Recipe::default();
    assert_eq!(
        unsafe { fragment::cugeo_geometry_fragment_recipe(output, &mut recipe) },
        SUCCESS
    );
    assert_eq!(
        recipe,
        fragment::Recipe {
            operation: 1,
            join_kind: 0,
            operand_order: 0,
            point_input: 0,
            profile: 1,
            geometry_channels: [1, 1],
            assurance: [1, 1],
            projection_count: 1,
        }
    );
    unsafe { fragment::cugeo_geometry_fragment_release(output) };
}

#[test]
fn point_first_within_and_intersects_under_presto_compile_with_their_recipes() {
    let (left, right) = (join_fields(1), join_fields(4));
    let projections = [Projection {
        input: 1,
        channel: 0,
    }];
    for operation in [3, 1] {
        let mut request = join_request(&left, &right, &projections);
        request.operation = operation;
        request.profile = 2;
        let (status, report, output) = compile_join(&request);
        assert_eq!(status, SUCCESS, "{}", text(&report.reason));
        let mut recipe = fragment::Recipe::default();
        assert_eq!(
            unsafe { fragment::cugeo_geometry_fragment_recipe(output, &mut recipe) },
            SUCCESS
        );
        assert_eq!(
            (recipe.operation, recipe.point_input, recipe.profile),
            (operation, 0, 2)
        );
        unsafe { fragment::cugeo_geometry_fragment_release(output) };
    }
}

#[test]
fn join_statuses_name_class_and_layer_and_retry_succeeds() {
    let left = join_fields(1);
    let right = join_fields(4);
    let projections = [Projection {
        input: 0,
        channel: 2,
    }];
    let mut duplicate = left.clone();
    duplicate[2].id = duplicate[0].id;
    let wide = vec![field(1, 5, 0, 0); 4097];
    type Edit = fn(&mut fragment::Request);
    let cases: Vec<(&[Field], Edit, i32, u32)> = vec![
        (&duplicate, |_| {}, UNSUPPORTED_MEANING, LAYER_REQUEST),
        (
            &left,
            |r| r.inputs[0].geometry_channel = 0,
            UNSUPPORTED_MEANING,
            LAYER_BINDER,
        ),
        (&left, |r| r.join_kind = 1, MISSING_CAPABILITY, LAYER_SELECT),
        (&left, |r| r.operation = 4, MISSING_CAPABILITY, LAYER_SELECT),
        (
            &left,
            |r| {
                r.operation = 4;
                r.profile = 2
            },
            UNSUPPORTED_MEANING,
            LAYER_BINDER,
        ),
        (&wide, |_| {}, RESOURCE_LIMIT, LAYER_SELECT),
        (
            &left,
            |r| r.inputs[1].count = u32::MAX,
            RESOURCE_LIMIT,
            LAYER_SELECT,
        ),
        (
            &left,
            |r| r.projection_count = u32::MAX,
            RESOURCE_LIMIT,
            LAYER_SELECT,
        ),
        (&left, |r| r.struct_size += 8, INVALID_ARGUMENT, LAYER_NONE),
        (&left, |r| r.operation = 9, INVALID_ARGUMENT, LAYER_NONE),
        (&left, |r| r.profile = 0, INVALID_ARGUMENT, LAYER_NONE),
        (&left, |r| r.profile = 3, INVALID_ARGUMENT, LAYER_NONE),
        (
            &left,
            |r| r.projections = std::ptr::null(),
            INVALID_ARGUMENT,
            LAYER_NONE,
        ),
    ];
    for (index, (fields, edit, expected, layer)) in cases.into_iter().enumerate() {
        let mut request = join_request(fields, &right, &projections);
        edit(&mut request);
        let (status, report, output) = compile_join(&request);
        assert_eq!(
            (status, report.status, report.layer),
            (expected, expected, layer),
            "case {index}"
        );
        assert!(output.is_null(), "case {index}");
        assert!(!text(&report.subject).is_empty() && !text(&report.reason).is_empty());
        let (status, report, output) = compile_join(&join_request(&left, &right, &projections));
        assert_eq!(
            status,
            SUCCESS,
            "retry after case {index}: {}",
            text(&report.reason)
        );
        unsafe { fragment::cugeo_geometry_fragment_release(output) };
    }
}

#[test]
fn null_and_undersized_arguments_are_misuse() {
    let left = join_fields(1);
    let right = join_fields(4);
    let projections = [Projection::default()];
    let request = join_request(&left, &right, &projections);
    let mut output = std::ptr::dangling_mut();
    let mut report = diagnostic();
    assert_eq!(
        unsafe {
            fragment::cugeo_geometry_fragment_compile(std::ptr::null(), &mut output, &mut report)
        },
        INVALID_ARGUMENT
    );
    assert!(output.is_null());
    assert_eq!(
        unsafe {
            fragment::cugeo_geometry_fragment_compile(&request, std::ptr::null_mut(), &mut report)
        },
        INVALID_ARGUMENT
    );
    for size in [1024 - 4, 2048] {
        report.struct_size = size;
        output = std::ptr::dangling_mut();
        assert_eq!(
            unsafe {
                fragment::cugeo_geometry_fragment_compile(&request, &mut output, &mut report)
            },
            INVALID_ARGUMENT
        );
        assert!(output.is_null(), "diagnostic size {size}");
        let fields = scalar_fields();
        let mut function_output = std::ptr::dangling_mut();
        assert_eq!(
            unsafe {
                function::cugeo_geometry_function_compile(
                    &scalar_request(&fields, 1),
                    &mut function_output,
                    &mut report,
                )
            },
            INVALID_ARGUMENT
        );
        assert!(function_output.is_null(), "diagnostic size {size}");
    }
    assert_eq!(
        unsafe {
            fragment::cugeo_geometry_fragment_compile(&request, &mut output, std::ptr::null_mut())
        },
        SUCCESS
    );
    unsafe { fragment::cugeo_geometry_fragment_release(output) };
    let mut recipe = fragment::Recipe::default();
    assert_eq!(
        unsafe { fragment::cugeo_geometry_fragment_recipe(std::ptr::null(), &mut recipe) },
        INVALID_ARGUMENT
    );
}

fn scalar_fields() -> Vec<Field> {
    vec![field(91, 7, 4, 1), field(7, 1, 0, 0), field(501, 7, 1, 1)]
}

fn scalar_request(fields: &[Field], operation: u32) -> function::Request {
    let pair = matches!(operation, 3 | 6);
    function::Request {
        struct_size: std::mem::size_of::<function::Request>() as u32,
        fields: fields.as_ptr(),
        field_count: fields.len() as u32,
        operation,
        argument_count: if pair { 2 } else { 1 },
        arguments: if pair { [0, 2] } else { [0, 0] },
        guard_channel: u32::MAX,
        radius_state: if operation == 6 { 2 } else { 0 },
        radius: if operation == 6 { 5.0 } else { 0.0 },
        profile: 1,
    }
}

#[test]
fn guarded_scalars_match_sql() {
    let fields = scalar_fields();
    let schema = schema(&[("input", &fields, None)]);
    for (operation, sql) in [
        (1, "SELECT CASE WHEN f7 THEN ST_Area(f91) ELSE NULL::double precision END AS value FROM input"),
        (6, "SELECT CASE WHEN f7 THEN ST_DWithin(f91, f501, 5.0) ELSE NULL::boolean END AS value FROM input"),
        (3, "SELECT CASE WHEN f7 THEN ST_Distance(f91, f501) ELSE NULL::double precision END AS value FROM input"),
        (2, "SELECT CASE WHEN f7 THEN ST_Centroid(f91) ELSE NULL::geometry END AS value FROM input"),
    ] {
        let mut request = scalar_request(&fields, operation);
        request.guard_channel = 1;
        let (status, report, output) = compile_function(&request);
        assert_eq!(status, SUCCESS, "{}", text(&report.reason));
        assert!(unsafe { &*output }.plan().semantically_equivalent(&sql_plan(&schema, sql)));
        unsafe { function::cugeo_geometry_function_release(output) };
    }
}

#[test]
fn every_scalar_operation_compiles_and_owns_its_recipe() {
    for (operation, kind, family) in [
        (1, 4, 0),
        (2, 7, 1),
        (3, 4, 0),
        (4, 4, 0),
        (5, 2, 0),
        (6, 1, 0),
    ] {
        let fields = scalar_fields();
        let (status, report, output) = compile_function(&scalar_request(&fields, operation));
        assert_eq!(status, SUCCESS, "{operation}: {}", text(&report.reason));
        drop(fields);
        let mut recipe = function::Recipe::default();
        assert_eq!(
            unsafe { function::cugeo_geometry_function_recipe(output, &mut recipe) },
            SUCCESS
        );
        assert_eq!(
            (
                recipe.operation,
                recipe.result_kind,
                recipe.result_family,
                recipe.families[0],
                recipe.assurance[0]
            ),
            (operation, kind, family, 3, 1)
        );
        unsafe { function::cugeo_geometry_function_release(output) };
    }
}

#[test]
fn presto_calls_compile_and_their_recipe_names_the_profile_and_variant() {
    for (operation, profile, variant) in [
        (1, 2, 0),
        (5, 2, 1),
        (2, 2, 2),
        (1, 1, 0),
        (5, 1, 0),
        (2, 1, 0),
    ] {
        for channel in [0, 2] {
            let fields = scalar_fields();
            let mut request = scalar_request(&fields, operation);
            request.arguments[0] = channel;
            request.profile = profile;
            let (status, report, output) = compile_function(&request);
            assert_eq!(
                status,
                SUCCESS,
                "{operation} {channel}: {}",
                text(&report.reason)
            );
            let mut recipe = function::Recipe::default();
            assert_eq!(
                unsafe { function::cugeo_geometry_function_recipe(output, &mut recipe) },
                SUCCESS
            );
            assert_eq!(
                (recipe.operation, recipe.profile, recipe.variant),
                (operation, profile, variant),
                "{operation} under {profile}"
            );
            unsafe { function::cugeo_geometry_function_release(output) };
        }
    }
}

#[test]
fn scalar_statuses_name_class_and_layer_and_retry_succeeds() {
    type Edit = fn(&mut Vec<Field>, &mut function::Request);
    let cases: Vec<(Edit, i32, u32)> = vec![
        (|f, _| f[2].id = 91, UNSUPPORTED_MEANING, LAYER_REQUEST),
        (
            |_, r| r.arguments[0] = 999,
            UNSUPPORTED_MEANING,
            LAYER_REQUEST,
        ),
        (
            |_, r| r.guard_channel = 0,
            UNSUPPORTED_MEANING,
            LAYER_BINDER,
        ),
        (
            |f, r| {
                f.push(field(8, 2, 0, 0));
                r.operation = 2;
                r.guard_channel = 3
            },
            UNSUPPORTED_MEANING,
            LAYER_BINDER,
        ),
        (
            |_, r| {
                r.operation = 2;
                r.guard_channel = 0
            },
            UNSUPPORTED_MEANING,
            LAYER_BINDER,
        ),
        (
            |f, r| {
                f.push(field(8, 2, 0, 0));
                r.operation = 5;
                r.guard_channel = 3
            },
            UNSUPPORTED_MEANING,
            LAYER_BINDER,
        ),
        (
            |_, r| {
                r.operation = 5;
                r.guard_channel = 2
            },
            UNSUPPORTED_MEANING,
            LAYER_BINDER,
        ),
        (
            |_, r| {
                r.radius_state = 2;
                r.radius = 1.0
            },
            UNSUPPORTED_MEANING,
            LAYER_BINDER,
        ),
        (
            |f, _| f[0].family_mask = 2,
            MISSING_CAPABILITY,
            LAYER_SELECT,
        ),
        (
            |f, _| f.resize(4097, field(1, 5, 0, 0)),
            RESOURCE_LIMIT,
            LAYER_SELECT,
        ),
        (
            |f, r| {
                f[0].family_mask = 2;
                r.profile = 2
            },
            UNSUPPORTED_MEANING,
            LAYER_BINDER,
        ),
        (
            |f, r| {
                f[0].family_mask = 2;
                r.operation = 2;
                r.profile = 2
            },
            UNSUPPORTED_MEANING,
            LAYER_BINDER,
        ),
        (
            |_, r| {
                r.operation = 4;
                r.profile = 2
            },
            UNSUPPORTED_MEANING,
            LAYER_BINDER,
        ),
        (|_, r| r.profile = 3, INVALID_ARGUMENT, LAYER_NONE),
        (|_, r| r.operation = 99, INVALID_ARGUMENT, LAYER_NONE),
        (|_, r| r.radius_state = 3, INVALID_ARGUMENT, LAYER_NONE),
        (|_, r| r.radius = 1.0, INVALID_ARGUMENT, LAYER_NONE),
        (|_, r| r.arguments[1] = 2, INVALID_ARGUMENT, LAYER_NONE),
        (|f, _| f[1].nullable = 2, INVALID_ARGUMENT, LAYER_NONE),
    ];
    for (index, (edit, expected, layer)) in cases.into_iter().enumerate() {
        let mut fields = scalar_fields();
        let mut request = scalar_request(&fields, 1);
        edit(&mut fields, &mut request);
        request.fields = fields.as_ptr();
        request.field_count = fields.len() as u32;
        if index == 0 {
            let mut huge = request;
            huge.field_count = u32::MAX;
            let (status, report, output) = compile_function(&huge);
            assert_eq!(
                (status, report.layer, output.is_null()),
                (RESOURCE_LIMIT, LAYER_SELECT, true)
            );
        }
        let (status, report, output) = compile_function(&request);
        assert_eq!(
            (status, report.status, report.layer),
            (expected, expected, layer),
            "case {index}: {}",
            text(&report.reason)
        );
        assert!(output.is_null(), "case {index}");
        let good = scalar_fields();
        let (status, _, output) = compile_function(&scalar_request(&good, 1));
        assert_eq!(status, SUCCESS, "retry after case {index}");
        unsafe { function::cugeo_geometry_function_release(output) };
    }
    let fields = scalar_fields();
    let mut recipe = function::Recipe::default();
    let (_, _, output) = compile_function(&scalar_request(&fields, 1));
    assert_eq!(
        unsafe { function::cugeo_geometry_function_recipe(output, std::ptr::null_mut()) },
        INVALID_ARGUMENT
    );
    assert_eq!(
        unsafe { function::cugeo_geometry_function_recipe(output, &mut recipe) },
        SUCCESS
    );
    unsafe { function::cugeo_geometry_function_release(output) };
}

#[test]
fn defined_profile_codes_map_to_their_profiles_and_back() {
    use cugeo_geometry_execution::fragment::Profile;
    for (code, profile) in [(1, Profile::Postgis), (2, Profile::Presto)] {
        assert_eq!(abi::profile(code).ok(), Some(profile));
        assert_eq!(abi::profile_code(profile), code);
    }
}

#[test]
fn a_panic_is_internal_and_publishes_no_handle() {
    let mut output: *mut u8 = std::ptr::dangling_mut();
    let mut report = diagnostic();
    let status = unsafe {
        abi::compile(
            &0u32,
            &mut output,
            &mut report,
            |_: &u32| -> Result<u8, Failure> { panic!("induced") },
        )
    };
    assert_eq!(
        (status, report.status, report.layer, output.is_null()),
        (INTERNAL, INTERNAL, LAYER_NONE, true)
    );
    assert!(!text(&report.reason).is_empty());
}

#[test]
fn a_panic_whose_payload_drop_panics_is_internal_and_publishes_no_handle() {
    struct PanicsWhenDropped;
    impl Drop for PanicsWhenDropped {
        fn drop(&mut self) {
            panic!("the test panic payload's drop panicked");
        }
    }
    let mut output: *mut u8 = std::ptr::dangling_mut();
    let mut report = diagnostic();
    let status = unsafe {
        abi::compile(
            &0u32,
            &mut output,
            &mut report,
            |_: &u32| -> Result<u8, Failure> { std::panic::panic_any(PanicsWhenDropped) },
        )
    };
    assert_eq!(
        (status, report.status, report.layer, output.is_null()),
        (INTERNAL, INTERNAL, LAYER_NONE, true)
    );
}

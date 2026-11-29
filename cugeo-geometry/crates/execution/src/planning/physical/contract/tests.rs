// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::planning::physical::ir::GeoArrowType;
use cugeo_geometry_plan::ErrorPhase;

include!("../../../../../plan/tests/fixtures/load.rs");

fn graph() -> PlanGraph {
    load_grouped_fixture(include_str!(
        "../../../../../plan/tests/fixtures/grouped-explain.json"
    ))
}

#[test]
fn serialized_text_budget_matches_decoded_json_strings() {
    fn text_bytes(value: &serde_json::Value) -> usize {
        match value {
            serde_json::Value::String(text) => text.len(),
            serde_json::Value::Array(values) => values.iter().map(text_bytes).sum(),
            serde_json::Value::Object(fields) => fields
                .iter()
                .map(|(key, value)| key.len() + text_bytes(value))
                .sum(),
            _ => 0,
        }
    }
    let controls: String = (0..32).map(char::from).collect();
    let value = serde_json::json!({
        "quote\" slash\\ é 🦀": [controls, "\\u0000\"\n\t", "é🦀".repeat(1024)],
        "numbers": [0, -15, 1.25, null, true, false],
        "empty": [{}, [], ""]
    });
    assert_eq!(
        validation::json_text_bytes(&value).unwrap(),
        text_bytes(&value)
    );

    let graph = graph();
    let required = derive_graph_requirements(
        &graph,
        ContractTarget::default(),
        PhysicalLimits::default(),
        CapabilityLimits::default(),
    )
    .unwrap();
    let bytes = text_bytes(&serde_json::to_value(required.requirements()).unwrap());
    let defaults = PhysicalLimits::default();
    for (budget, accepted) in [(bytes, true), (bytes - 1, false)] {
        let limits = PhysicalLimits::try_new(
            defaults.stages(),
            defaults.boundaries(),
            defaults.operators(),
            defaults.assignments(),
            defaults.edges(),
            defaults.diagnostics(),
            budget,
        )
        .unwrap();
        let result = derive_graph_requirements(
            &graph,
            ContractTarget::default(),
            limits,
            CapabilityLimits::default(),
        );
        if accepted {
            result.unwrap();
        } else {
            assert_eq!(result.unwrap_err().code(), ContractErrorCode::LimitExceeded);
        }
    }
}

/// A field whose lineage is an expression occurrence keeps its data type
/// and may only widen its nullability (a null-extending join or a scalar
/// subquery), never narrow it. In the fixture, field 30 carries
/// occurrence 3, a reference to the nullable Int64 field 21.
#[test]
fn expression_lineage_fields_may_widen_but_not_narrow_nullability() {
    let derive = |mutate: &dyn Fn(&mut serde_json::Value)| {
        let mut value: serde_json::Value = load_grouped_fixture(include_str!(
            "../../../../../plan/tests/fixtures/grouped-explain.json"
        ));
        mutate(&mut value);
        let graph: PlanGraph = serde_json::from_value(value).unwrap();
        derive_graph_requirements(
            &graph,
            ContractTarget::default(),
            PhysicalLimits::default(),
            CapabilityLimits::default(),
        )
    };
    let fields = |value: &mut serde_json::Value, id: u64, edit: &dyn Fn(&mut serde_json::Value)| {
        for relation in value["relations"].as_array_mut().unwrap() {
            for field in relation["fields"].as_array_mut().unwrap() {
                if field["field"]["id"] == id {
                    edit(&mut field["field"]["value_type"]);
                }
            }
        }
    };
    let non_null = |value_type: &mut serde_json::Value| value_type["nullable"] = false.into();
    assert!(derive(&|_| {}).is_ok());

    // Field 21 and every occurrence of it become non-null; field 30 stays
    // nullable, as a null-extending join would leave it.
    let widened = derive(&|value| {
        fields(value, 21, &non_null);
        for expression in value["expressions"].as_array_mut().unwrap() {
            if expression["kind"]["kind"] == "Field" && expression["kind"]["field"] == 21 {
                non_null(&mut expression["value_type"]);
            }
        }
    });
    assert!(widened.is_ok(), "{widened:?}");

    let narrowed = derive(&|value| fields(value, 30, &non_null));
    assert_eq!(
        narrowed.unwrap_err().code(),
        ContractErrorCode::TypeMismatch
    );

    let retyped = derive(&|value| {
        fields(value, 30, &|value_type| {
            value_type["data"] = serde_json::json!({"kind": "Float64"})
        })
    });
    assert_eq!(retyped.unwrap_err().code(), ContractErrorCode::TypeMismatch);
}

/// A Project over a geometry column whose CRS is per-value rewrites the
/// property's source from the input field to the output field that passes it
/// through, so the output field and its expression differ in that one field
/// id. The derivation accepts exactly that rewrite: a source that is neither
/// the expression's nor a field of the relation that copies it (an absent
/// field, the input field, or an output field computed from another
/// expression), and any other difference in the type, is a type mismatch.
#[test]
fn a_projected_per_value_crs_source_follows_the_field_that_copies_it() {
    use cugeo_geometry_plan::{
        DataType, Family, Field, FieldId, GeometryType, InputSchema, PropertyState, Shape,
    };
    use cugeo_geometry_sql::{compile, CompileOutcome, SqlCatalog, SqlLimits, SqlTable};
    let mut geometry = GeometryType::planar([Family::Point]);
    for property in &mut geometry.properties {
        if property.id == "spatial:crs" {
            property.value = PropertyState::PerValue(FieldId(2));
        }
    }
    let catalog = SqlCatalog {
        tables: vec![SqlTable {
            schema: "public".into(),
            name: "t".into(),
            source_types: [
                (
                    FieldId(1),
                    cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
                ),
                (
                    FieldId(2),
                    cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "int4"),
                ),
            ]
            .into(),
            declaration: InputSchema {
                name: "t".into(),
                fields: vec![
                    Field {
                        id: FieldId(1),
                        name: "g".into(),
                        value_type: ValueType {
                            data: DataType::Geometry(geometry),
                            nullable: true,
                        },
                    },
                    Field {
                        id: FieldId(2),
                        name: "srid".into(),
                        value_type: ValueType::int32(true),
                    },
                ],
                shape: Shape::Relation,
                row_domain: "t-rows".into(),
                active_geometry: None,
                host: None,
            },
            plain_relation: true,
            geometry_typmods: Default::default(),
        }],
        ..SqlCatalog::default()
    };
    let CompileOutcome::Compiled(compiled) = compile(
        "SELECT g, srid, srid AS copy, srid > 1 AS flag FROM t",
        &catalog,
        &SqlLimits::default(),
    ) else {
        panic!("the per-value CRS query compiles")
    };
    let input_source =
        compiled
            .plan
            .graph()
            .expressions
            .iter()
            .find_map(|expression| match &expression.value_type.data {
                DataType::Geometry(geometry) => geometry.properties.iter().find_map(|property| {
                    match (&property.id[..], &property.value) {
                        ("spatial:crs", PropertyState::PerValue(field)) => Some(*field),
                        _ => None,
                    }
                }),
                _ => None,
            })
            .expect("the geometry column's expression names its CRS source");
    let derive = |mutate: &mut dyn FnMut(&mut PropertyState)| {
        let mut graph = compiled.plan.graph().clone();
        let mut crs_of_g = |field: &mut Field| {
            let DataType::Geometry(geometry) = &mut field.value_type.data else {
                panic!("g is a geometry")
            };
            let crs = geometry
                .properties
                .iter_mut()
                .find(|property| property.id == "spatial:crs")
                .unwrap();
            mutate(&mut crs.value);
        };
        // The result's fields must equal the root relation's, so both change.
        for relation in &mut graph.relations {
            if matches!(relation.kind, BoundRelationKind::Project { .. }) {
                for field in relation.fields.iter_mut().filter(|f| f.field.name == "g") {
                    crs_of_g(&mut field.field);
                }
            }
        }
        for field in graph.result.fields.iter_mut().filter(|f| f.name == "g") {
            crs_of_g(field);
        }
        derive_graph_requirements(
            &graph,
            ContractTarget::default(),
            PhysicalLimits::default(),
            CapabilityLimits::default(),
        )
    };
    let mut projected_source = None;
    let projected = derive(&mut |state| {
        let PropertyState::PerValue(field) = state else {
            panic!("the projection keeps the CRS per-value")
        };
        projected_source = Some(*field);
    });
    assert!(projected.is_ok(), "{projected:?}");
    let projected_source = projected_source.expect("the mutation ran");
    assert_ne!(
        projected_source, input_source,
        "the projection rewrites the source to an output field"
    );
    let output_field = |name: &str| {
        let project = compiled
            .plan
            .graph()
            .relations
            .iter()
            .find(|relation| matches!(relation.kind, BoundRelationKind::Project { .. }))
            .expect("the query projects");
        project
            .fields
            .iter()
            .find(|field| field.field.name == name)
            .unwrap_or_else(|| panic!("the projection outputs {name}"))
            .field
            .id
    };
    let derived = output_field("flag");
    assert_ne!(derived, projected_source);
    for moved in [
        PropertyState::PerValue(input_source),
        PropertyState::PerValue(FieldId(9999)),
        // An output field of the relation that is no copy of the source.
        PropertyState::PerValue(derived),
        PropertyState::Unknown,
    ] {
        let error = derive(&mut |state| *state = moved.clone()).unwrap_err();
        assert_eq!(error.code(), ContractErrorCode::TypeMismatch, "{moved:?}");
    }
}

#[test]
fn grouped_contract_inventory_is_total_stable_and_lossless() {
    let graph = graph();
    let required = derive_graph_requirements(
        &graph,
        ContractTarget::default(),
        PhysicalLimits::default(),
        CapabilityLimits::default(),
    )
    .unwrap();
    assert_eq!(required.requirements().len(), 11);
    assert!(required
        .requirements()
        .windows(2)
        .all(|items| items[0].subject() < items[1].subject()));

    let aggregate = required
        .get(RequiredSubject::Relation(RelationId(3)))
        .unwrap();
    let CanonicalContractDetail::Relation { relation_kind, .. } = aggregate.canonical() else {
        panic!("relation subject must retain relation detail")
    };
    let BoundRelationKind::Aggregate { aggregates, .. } = relation_kind else {
        panic!("aggregate relation kind must be retained")
    };
    assert_eq!(aggregates[0].argument, None);
    assert_eq!(aggregates[1].argument, Some(OccurrenceId(4)));
    let OperatorContract::Aggregate { aggregates } = aggregate.contract().operation() else {
        panic!("aggregate capability required")
    };
    let AggregateContract::Count {
        contract: count_rows,
    } = &aggregates[0]
    else {
        panic!("count rows contract required")
    };
    let AggregateContract::Count {
        contract: count_valid,
    } = &aggregates[1]
    else {
        panic!("count valid contract required")
    };
    assert_eq!(count_rows.kind, PhysicalCountKind::CountRows);
    assert_eq!(count_valid.kind, PhysicalCountKind::CountValid);
    assert_eq!(
        aggregate.contract().output_ordering(),
        super::super::ir::OrderingContract::Unspecified
    );
    assert_eq!(
        aggregate.contract().row_identity(),
        super::super::capability::RowIdentityContract::Group
    );

    for relation in &graph.relations {
        let contract = required
            .get(RequiredSubject::Relation(relation.id))
            .unwrap()
            .contract();
        match relation.kind {
            BoundRelationKind::Read { .. } => {
                assert_eq!(
                    contract.row_identity(),
                    super::super::capability::RowIdentityContract::Source
                );
            }
            BoundRelationKind::Join { join, .. } => {
                assert_eq!(join, JoinKind::Inner);
                assert_eq!(
                    contract.row_identity(),
                    super::super::capability::RowIdentityContract::Join {
                        null_extension: super::super::capability::JoinNullExtensionContract::None,
                    }
                );
            }
            _ => {}
        }
    }

    let validation = required
        .get(RequiredSubject::Requirement(RequirementId(0)))
        .unwrap();
    let CanonicalContractDetail::Requirement { requirement } = validation.canonical() else {
        panic!("requirement subject must retain requirement detail")
    };
    assert!(matches!(
        &requirement.guard,
        Guard::OperandsNonNull { operands }
            if operands == &[OccurrenceId(0), OccurrenceId(1)]
    ));
    assert_eq!(requirement.error_phase, ErrorPhase::OperationBody);
    let OperatorContract::RequirementValidation { requirements } =
        validation.contract().operation()
    else {
        panic!("requirement subject must require validation")
    };
    assert_eq!(requirements[0].profile(), requirement.profile);
    assert_eq!(requirements[0].profile_digest(), requirement.profile_digest);
    assert_eq!(
        serde_json::to_vec(&required).unwrap(),
        serde_json::to_vec(
            &derive_graph_requirements(
                &graph,
                ContractTarget::default(),
                PhysicalLimits::default(),
                CapabilityLimits::default(),
            )
            .unwrap()
        )
        .unwrap()
    );
}

#[test]
fn duplicate_dangling_and_inventory_limits_fail_before_derivation() {
    let mut duplicate = graph();
    duplicate.relations.push(duplicate.relations[0].clone());
    assert_eq!(
        derive_graph_requirements(
            &duplicate,
            ContractTarget::default(),
            PhysicalLimits::default(),
            CapabilityLimits::default(),
        )
        .unwrap_err()
        .code(),
        ContractErrorCode::DuplicateId
    );

    let mut dangling = graph();
    let BoundRelationKind::Aggregate { input, .. } = &mut dangling.relations[3].kind else {
        panic!("fixture aggregate")
    };
    *input = RelationId(999);
    assert_eq!(
        derive_graph_requirements(
            &dangling,
            ContractTarget::default(),
            PhysicalLimits::default(),
            CapabilityLimits::default(),
        )
        .unwrap_err()
        .code(),
        ContractErrorCode::DanglingReference
    );

    let limits = PhysicalLimits::try_new(
        1,
        1,
        1,
        1,
        1,
        1,
        super::super::ir::MIN_PHYSICAL_STRING_BYTES,
    )
    .unwrap();
    assert_eq!(
        derive_graph_requirements(
            &graph(),
            ContractTarget::default(),
            limits,
            CapabilityLimits::default(),
        )
        .unwrap_err()
        .code(),
        ContractErrorCode::LimitExceeded
    );
}

#[test]
fn join_row_identity_null_extension_must_match_join_kind() {
    let mut malformed = graph();
    let join = malformed
        .relations
        .iter_mut()
        .find(|relation| matches!(relation.kind, BoundRelationKind::Join { .. }))
        .expect("fixture join");
    let RowIdentity::Join { null_extended, .. } = &mut join.row_identity else {
        panic!("fixture join row identity")
    };
    *null_extended = true;
    assert_eq!(
        derive_graph_requirements(
            &malformed,
            ContractTarget::default(),
            PhysicalLimits::default(),
            CapabilityLimits::default(),
        )
        .unwrap_err()
        .code(),
        ContractErrorCode::InvalidRowIdentity
    );
}

#[test]
fn graph_requirement_profiles_are_preserved_consistent_and_not_invented() {
    let mut different_name = graph();
    let mut second = different_name.requirements[0].clone();
    second.id = RequirementId(1);
    second.profile = "other-profile".into();
    different_name.requirements.push(second);
    assert_eq!(
        derive_graph_requirements(
            &different_name,
            ContractTarget::default(),
            PhysicalLimits::default(),
            CapabilityLimits::default(),
        )
        .unwrap_err()
        .code(),
        ContractErrorCode::InvalidRequirement
    );

    let mut different_version = graph();
    let mut second = different_version.requirements[0].clone();
    second.id = RequirementId(1);
    second.profile_digest = cugeo_geometry_plan::ContentDigest::of(&"other profile");
    different_version.requirements.push(second);
    assert_eq!(
        derive_graph_requirements(
            &different_version,
            ContractTarget::default(),
            PhysicalLimits::default(),
            CapabilityLimits::default(),
        )
        .unwrap_err()
        .code(),
        ContractErrorCode::InvalidRequirement
    );

    let mut requirement_free = graph();
    requirement_free.requirements.clear();
    let required = derive_graph_requirements(
        &requirement_free,
        ContractTarget::default(),
        PhysicalLimits::default(),
        CapabilityLimits::default(),
    )
    .unwrap();
    assert!(required
        .requirements()
        .iter()
        .all(|required| !matches!(required.subject(), RequiredSubject::Requirement(_))));
}

#[test]
fn canonical_requirement_profiles_must_match_authoritative_name_and_version() {
    let graph = graph();
    let requirement = &graph.requirements[0];
    assert!(validate_authoritative_requirement_profiles(
        &graph.requirements,
        &requirement.profile,
        requirement.profile_digest,
    )
    .is_ok());
    assert_eq!(
        validate_authoritative_requirement_profiles(
            &graph.requirements,
            "other-profile",
            requirement.profile_digest,
        )
        .unwrap_err()
        .code(),
        ContractErrorCode::InvalidRequirement
    );
    assert_eq!(
        validate_authoritative_requirement_profiles(
            &graph.requirements,
            &requirement.profile,
            cugeo_geometry_plan::ContentDigest::of(&"other profile"),
        )
        .unwrap_err()
        .code(),
        ContractErrorCode::InvalidRequirement
    );
}

/// Each encoding's layout by the field's `spatial:crs`: ISO WKB and native
/// GeoArrow only for a field whose CRS their metadata names (Absent, Uniform
/// without a value, or a Uniform positive `postgis:srid` in canonical decimal);
/// `Auto` and `IsoWkb` keep EWKB for the rest and `GeoArrow` refuses it, a
/// per-value CRS as a different reason. The `Auto` default leaves the
/// serialized target, and so every seal, unchanged.
#[test]
fn result_geometry_layout_publishes_srid_free_encodings_only_for_named_crs() {
    use cugeo_geometry_plan::{Crs, Family, GeometryType, PropertyState, PropertyValue};
    let with_crs = |state: PropertyState| {
        let mut geometry = GeometryType::planar([Family::Point]);
        for property in &mut geometry.properties {
            if property.id == "spatial:crs" {
                property.value = state.clone();
            }
        }
        geometry
    };
    let epsg = PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Authority {
        authority: "EPSG".into(),
        code: "4326".into(),
        definition_version: "1".into(),
    })));
    let opaque = |producer: &str, identity: &str| {
        PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Opaque {
            producer: producer.into(),
            identity: identity.into(),
        })))
    };
    let point = ColumnarLayout::GeometryGeoArrow(GeoArrowType::new(
        Family::Point,
        cugeo_geometry_plan::Axes::XY,
    ));
    let mut cases = vec![
        (
            PropertyState::Absent,
            ColumnarLayout::GeometryWkb,
            Ok(point),
        ),
        (
            PropertyState::Uniform(None),
            ColumnarLayout::GeometryWkb,
            Ok(point),
        ),
        (
            opaque("postgis:srid", "4326"),
            ColumnarLayout::GeometryWkb,
            Ok(point),
        ),
        (
            epsg,
            ColumnarLayout::GeometrySidecar,
            Err(ResultEncodingRefusal::CrsMetadata),
        ),
        (
            PropertyState::Unknown,
            ColumnarLayout::GeometryWkb,
            Ok(point),
        ),
        (
            PropertyState::PerValue(cugeo_geometry_plan::FieldId(7)),
            ColumnarLayout::GeometrySidecar,
            Err(ResultEncodingRefusal::PerValueCrs),
        ),
    ];
    for identity in [
        "0",
        "-4326",
        "04326",
        "+4326",
        " 4326",
        "4326.0",
        "2147483648",
        "x",
    ] {
        cases.push((
            opaque("postgis:srid", identity),
            ColumnarLayout::GeometrySidecar,
            Err(ResultEncodingRefusal::CrsMetadata),
        ));
    }
    cases.push((
        opaque("gdal:srs", "4326"),
        ColumnarLayout::GeometrySidecar,
        Err(ResultEncodingRefusal::CrsMetadata),
    ));
    for (state, iso, geoarrow) in cases {
        let geometry = with_crs(state.clone());
        let auto = match iso {
            ColumnarLayout::GeometryWkb => point,
            other => other,
        };
        assert_eq!(
            result_geometry_layout(&geometry, ResultGeometryEncoding::Ewkb),
            Ok(ColumnarLayout::GeometrySidecar),
            "{state:?}"
        );
        assert_eq!(
            result_geometry_layout(&geometry, ResultGeometryEncoding::IsoWkb),
            Ok(iso),
            "{state:?}"
        );
        assert_eq!(
            result_geometry_layout(&geometry, ResultGeometryEncoding::Auto),
            Ok(auto),
            "{state:?}"
        );
        assert_eq!(
            result_geometry_layout(&geometry, ResultGeometryEncoding::GeoArrow),
            geoarrow,
            "{state:?}"
        );
    }

    for (state, srid) in [
        (PropertyState::Absent, Some(ResultSrid::Declared(0))),
        (PropertyState::Uniform(None), Some(ResultSrid::Declared(0))),
        (
            opaque("postgis:srid", "4326"),
            Some(ResultSrid::Declared(4326)),
        ),
        (
            opaque("postgis:srid", "2147483647"),
            Some(ResultSrid::Declared(i32::MAX)),
        ),
        (opaque("postgis:srid", "0"), None),
        (PropertyState::Unknown, Some(ResultSrid::FromRows)),
        (
            PropertyState::PerValue(cugeo_geometry_plan::FieldId(7)),
            None,
        ),
    ] {
        assert_eq!(
            result_geometry_srid(&with_crs(state.clone())),
            srid,
            "{state:?}"
        );
    }

    let default = serde_json::to_value(ContractTarget::default()).unwrap();
    let auto = serde_json::to_value(
        ContractTarget::default().with_result_geometry_encoding(ResultGeometryEncoding::Auto),
    )
    .unwrap();
    let iso = serde_json::to_value(
        ContractTarget::default().with_result_geometry_encoding(ResultGeometryEncoding::IsoWkb),
    )
    .unwrap();
    let geoarrow = serde_json::to_value(
        ContractTarget::default().with_result_geometry_encoding(ResultGeometryEncoding::GeoArrow),
    )
    .unwrap();
    assert_eq!(default, auto);
    assert!(default.get("result_geometry_encoding").is_none());
    assert_eq!(iso["result_geometry_encoding"], "iso_wkb");
    assert_eq!(geoarrow["result_geometry_encoding"], "geoarrow");
}

/// The GeoArrow type the facts prove, for a CRS-free field: one family
/// group at one axes set is native GeoArrow of the group's widest admitted
/// family; facts that leave families or axes open are ISO WKB under `Auto`
/// and leave the type to the export under `GeoArrow`; facts that admit
/// several types are ISO WKB under `Auto` and refused under `GeoArrow`.
#[test]
fn result_geometry_layout_takes_the_geoarrow_type_from_the_facts() {
    use cugeo_geometry_plan::{Axes, Family, GeometryType};
    use Family::*;
    let geometry = |families: &[Family], axes: &[Axes]| {
        let mut geometry = GeometryType::planar(families.iter().copied());
        geometry.axes = axes.iter().copied().collect();
        geometry
    };
    let native = |family, axes| {
        Ok(ColumnarLayout::GeometryGeoArrow(GeoArrowType::new(
            family, axes,
        )))
    };
    let all_families = Family::all().into_iter().collect::<Vec<_>>();
    let all_axes = Axes::all().into_iter().collect::<Vec<_>>();
    let cases: Vec<(GeometryType, Result<ColumnarLayout, ResultEncodingRefusal>)> = vec![
        (geometry(&[Point], &[Axes::XY]), native(Point, Axes::XY)),
        (
            geometry(&[LineString], &[Axes::XYZ]),
            native(LineString, Axes::XYZ),
        ),
        (
            geometry(&[Polygon], &[Axes::XYM]),
            native(Polygon, Axes::XYM),
        ),
        (
            geometry(&[MultiPoint], &[Axes::XYZM]),
            native(MultiPoint, Axes::XYZM),
        ),
        (
            geometry(&[LineString, MultiLineString], &[Axes::XY]),
            native(MultiLineString, Axes::XY),
        ),
        (
            geometry(&[Polygon, MultiPolygon], &[Axes::XYZ]),
            native(MultiPolygon, Axes::XYZ),
        ),
        (
            geometry(&[MultiPolygon], &[Axes::XY]),
            native(MultiPolygon, Axes::XY),
        ),
        (
            geometry(&all_families, &[Axes::XY]),
            Ok(ColumnarLayout::GeometryGeoArrow(None)),
        ),
        (
            geometry(&[Point], &all_axes),
            Ok(ColumnarLayout::GeometryGeoArrow(None)),
        ),
        (
            geometry(&[], &[Axes::XY]),
            Ok(ColumnarLayout::GeometryGeoArrow(None)),
        ),
        (
            geometry(&[Point, Polygon], &[Axes::XY]),
            Err(ResultEncodingRefusal::MixedTypes),
        ),
        (
            geometry(&[Point, MultiPoint], &[Axes::XY]),
            Err(ResultEncodingRefusal::MixedTypes),
        ),
        (
            geometry(&[GeometryCollection], &[Axes::XY]),
            Err(ResultEncodingRefusal::MixedTypes),
        ),
        (
            geometry(&[Point], &[Axes::XY, Axes::XYZ]),
            Ok(ColumnarLayout::GeometryGeoArrow(None)),
        ),
        (
            geometry(&[Point, Polygon], &all_axes),
            Err(ResultEncodingRefusal::MixedTypes),
        ),
    ];
    // Auto keeps each row's type: a single family and its Multi family
    // publish GeoArrow only when the rows hold no single-family row, which
    // the native runtime decides.
    let promoting = [[LineString, MultiLineString], [Polygon, MultiPolygon]];
    for (geometry, geoarrow) in cases {
        let auto = match geoarrow {
            Ok(ColumnarLayout::GeometryGeoArrow(Some(geometry_type)))
                if promoting
                    .iter()
                    .any(|pair| geometry.families.iter().eq(pair.iter())) =>
            {
                ColumnarLayout::GeometryGeoArrowOrWkb(geometry_type)
            }
            Ok(ColumnarLayout::GeometryGeoArrow(Some(_))) => geoarrow.unwrap(),
            _ => ColumnarLayout::GeometryWkb,
        };
        let facts = (&geometry.families, &geometry.axes);
        assert_eq!(
            result_geometry_layout(&geometry, ResultGeometryEncoding::GeoArrow),
            geoarrow,
            "{facts:?}"
        );
        assert_eq!(
            result_geometry_layout(&geometry, ResultGeometryEncoding::Auto),
            Ok(auto),
            "{facts:?}"
        );
    }
}

#[test]
fn constructor_results_keep_wkb_through_aliases_and_guards() {
    use cugeo_geometry_sql::{compile, CompileOutcome, SqlCatalog, SqlLimits};
    for sql in [
        "SELECT ST_MakePoint($1::float8,$2::float8) AS g",
        "SELECT ST_MakeEnvelope($1::float8,2,$2::float8,4) AS renamed",
        "WITH c AS (SELECT ST_MakePoint($1::float8,$2::float8) AS a) SELECT a AS b FROM c",
        "SELECT CASE WHEN $1::float8 > 0 THEN ST_MakePoint($1::float8,$2::float8) ELSE NULL::geometry END AS g",
    ] {
        let CompileOutcome::Compiled(compiled)=compile(sql,&SqlCatalog::default(),&SqlLimits::default()) else {
            panic!("constructor graph must bind: {sql}");
        };
        let graph=compiled.plan.graph();
        let fields=constructor_wkb_fields(graph);
        for field in &graph.result.fields {
            assert!(fields.contains(&field.id),"{sql}: constructor field origin");
            let DataType::Geometry(geometry)=&field.value_type.data else { panic!("geometry result") };
            assert_eq!(result_geometry_storage_layout(geometry,ResultGeometryEncoding::Auto,true),Ok(ColumnarLayout::GeometryWkb));
            assert_eq!(result_geometry_storage_layout(geometry,ResultGeometryEncoding::Ewkb,true),Ok(ColumnarLayout::GeometrySidecar));
        }
        assert_eq!(result_encoding_refusal(graph,ResultGeometryEncoding::GeoArrow).map(|(_,why)|why),Some(ResultEncodingRefusal::WkbStorage));
        assert_eq!(result_encoding_refusal(graph,ResultGeometryEncoding::Auto),None);
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_plan::{
    functions::{classify_buffer_style, BufferStyle},
    *,
};

// Classifications come from the pinned ST_Buffer lexical/demand contract.
#[test]
fn captured_buffer_styles_preserve_prefixes_precedence_and_sign() {
    for style in [
        "quad_segs=8",
        "quad_segs=8x",
        "quad_segs=8.0",
        "quad_segs=08",
        "quad_segs=4294967304",
        "quad_segs=+8",
        "mitre_limit=garbage",
        "miter_limit=garbage",
        "",
        "quad_segs=4 quad_segs=8",
        "endcap=flat endcap=round",
        "join=bevel join=round",
        "side=left side=both",
        "  quad_segs=8  ",
        "quad_segs=8\tendcap=round",
    ] {
        assert_eq!(
            classify_buffer_style(style),
            BufferStyle::Round {
                quadrant_segments: 8
            },
            "{style}"
        );
    }
    assert_eq!(
        classify_buffer_style("quad_segs=\u{b}4"),
        BufferStyle::Round {
            quadrant_segments: 4
        }
    );
    for q in [1, 2, 3, 4, 5, 16] {
        assert_eq!(
            classify_buffer_style(&format!("quad_segs={q}")),
            BufferStyle::Round {
                quadrant_segments: q
            }
        );
    }
    assert_eq!(
        classify_buffer_style("quad_segs=8 quad_segs=4"),
        BufferStyle::Round {
            quadrant_segments: 4
        }
    );
    for style in [
        "endcap=flat",
        "join=bevel",
        "join=mitre mitre_limit=2",
        "side=left",
        "side=right side=both",
    ] {
        assert_eq!(classify_buffer_style(style), BufferStyle::Other, "{style}");
    }
    for style in [
        "unknown=8",
        "QUAD_SEGS=8",
        "endcap=ROUND",
        "endcap=wrong",
        "join=bogus",
        "quad_segs=",
        "quad_segs",
        "quad_segs = 8",
        "unknown=8 quad_segs=8",
        "endcap=wrong endcap=round",
    ] {
        assert_eq!(
            classify_buffer_style(style),
            BufferStyle::Invalid,
            "{style}"
        );
    }
}

#[test]
fn buffer_admits_only_closed_literal_options_and_exact_arity() {
    use cugeo_geometry_plan::catalog::Operation;
    let geometry = geometry_wkt_literal_type("POINT (0 0)").unwrap();
    let literal = |id, value, value_type| Expression {
        id: ExprId(id),
        kind: ExprKind::Literal { value, value_type },
        presentation: Presentation::default(),
    };
    let intent = |value, value_type| NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![],
        expressions: vec![
            literal(
                0,
                Literal::GeometryWkt {
                    text: "POINT (0 0)".into(),
                },
                geometry.clone(),
            ),
            literal(
                1,
                Literal::Float64(1f64.to_bits()),
                ValueType::float64(false),
            ),
            literal(2, value, value_type),
            Expression {
                id: ExprId(3),
                kind: ExprKind::Call {
                    operation: Operation::Buffer.id().into(),
                    arguments: vec![ExprId(0), ExprId(1), ExprId(2)],
                },
                presentation: Presentation::default(),
            },
        ],
        root: Root::Evaluate {
            left: None,
            right: None,
            expression: ExprId(3),
            policy: PairPolicy::ScalarScalar,
            nulls: NullConversion::Preserve,
        },
    };
    for (value, value_type) in [
        (Literal::Text("default".into()), ValueType::text(false)),
        (Literal::Int32(0), ValueType::int32(false)),
        (Literal::Int32(65537), ValueType::int32(false)),
        (Literal::Float64(4f64.to_bits()), ValueType::float64(false)),
    ] {
        let result = bind(
            &intent(value, value_type),
            &SchemaSnapshot::default(),
            &SemanticEnvironment::default(),
            &CompilerLimits::default(),
        );
        let BindingOutcome::Invalid { diagnostics } = result else {
            panic!("{result:?}")
        };
        assert_eq!(diagnostics[0].code, DiagnosticCode::TypeMismatch);
    }
    for count in [0, 1, 4, 5] {
        assert!(!Operation::Buffer.accepts_arity(count));
    }
    for count in [2, 3] {
        assert!(Operation::Buffer.accepts_arity(count));
    }
}

#[test]
fn default_resolution_in_canonical_input_reuses_two_operand_call() {
    let mut schema = SchemaSnapshot::default();
    schema
        .parameters
        .insert("g".into(), ValueType::geometry([Family::Point], false));
    let plan = NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![],
        expressions: vec![
            Expression {
                id: ExprId(0),
                kind: ExprKind::Parameter { name: "g".into() },
                presentation: Presentation::default(),
            },
            Expression {
                id: ExprId(1),
                kind: ExprKind::Literal {
                    value: Literal::Float64(1f64.to_bits()),
                    value_type: ValueType::float64(false),
                },
                presentation: Presentation::default(),
            },
            Expression {
                id: ExprId(2),
                kind: ExprKind::Literal {
                    value: Literal::Int32(8),
                    value_type: ValueType::int32(false),
                },
                presentation: Presentation::default(),
            },
            Expression {
                id: ExprId(3),
                kind: ExprKind::Call {
                    operation: catalog::Operation::Buffer.id().into(),
                    arguments: vec![ExprId(0), ExprId(1), ExprId(2)],
                },
                presentation: Presentation::default(),
            },
        ],
        root: Root::Evaluate {
            left: None,
            right: None,
            expression: ExprId(3),
            policy: PairPolicy::ScalarScalar,
            nulls: NullConversion::Preserve,
        },
    };
    let BindingOutcome::Bound { plan, .. } = bind(
        &plan,
        &schema,
        &SemanticEnvironment::default(),
        &CompilerLimits::default(),
    ) else {
        panic!("expected bound Buffer")
    };
    assert!(plan.graph().expressions.iter().any(|e| matches!(&e.kind,
        BoundExprKind::Call { operation: catalog::Operation::Buffer, overload, arguments, .. }
        if overload == "geometry_float64" && arguments.len() == 2)));
}

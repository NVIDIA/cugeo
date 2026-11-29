// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Reference-only PostgreSQL backend. Reads verified graph facts, never the SQL
//! text, parser tree, or normalized intent. This is not an execution API.
use crate::{CompiledSql, Result, SqlCatalog, SqlCode, SqlDiagnostic, SqlMeaning, SqlResultColumn};
use cugeo_geometry_plan::{catalog::Operation, *};
use std::collections::{BTreeMap, BTreeSet};

fn fail(detail: impl ToString) -> SqlDiagnostic {
    SqlDiagnostic::new(SqlCode::Unsupported, -1, "reference backend", detail)
}
pub fn quote_identifier(s: &str) -> String {
    format!("\"{}\"", s.replace('"', "\"\""))
}
fn quote_text(s: &str) -> String {
    format!("E'{}'", s.replace('\\', "\\\\").replace('\'', "''"))
}
/// # Errors
/// Returns `Unsupported` for a type without an oracle SQL representation
/// or a missing/ambiguous geometry type declaration.
pub fn postgres_type(t: &DataType, catalog: &SqlCatalog) -> Result<String> {
    Ok(match t {
        DataType::Boolean => "pg_catalog.bool".into(),
        DataType::Int32 => "pg_catalog.int4".into(),
        DataType::Int64 => "pg_catalog.int8".into(),
        DataType::Float64 => "pg_catalog.float8".into(),
        DataType::Binary => "pg_catalog.bytea".into(),
        DataType::Text { .. } => "pg_catalog.text".into(),
        DataType::Decimal { precision, scale } => {
            format!("pg_catalog.numeric({precision},{scale})")
        }
        DataType::Numeric => "pg_catalog.numeric".into(),
        DataType::Timestamp { .. } => "pg_catalog.timestamp".into(),
        DataType::Date => "pg_catalog.date".into(),
        DataType::Duration { .. } => "pg_catalog.interval".into(),
        DataType::Geometry(_) => geometry_type(catalog)?,
        DataType::Geography(_) => spatial_type(catalog, crate::SqlTypeMeaning::Geography)?,
        _ => return Err(fail("unsupported SQL result/parameter type")),
    })
}
/// Declarations must be the exact bound snapshot (including inferred parameters).
/// Source mappings are trusted namespace declarations supplied by the adapter.
/// Output expansion is bounded independently of compiler input limits.
///
/// # Errors
/// Returns diagnostics for invalid or mismatched declarations, unsupported
/// graph semantics or missing namespace mappings; `LimitExceeded` for serialized
/// input bounds and `Unsupported` for SQL emission/expansion exceeding `max_bytes`.
pub fn emit(
    plan: &CanonicalPlan,
    catalog: &SqlCatalog,
    declarations: &SchemaSnapshot,
    max_bytes: usize,
) -> Result<String> {
    emit_inner(plan, catalog, declarations, None, max_bytes)
}
/// Preserve SQL output type modifiers while consuming only the verified graph
/// and its sealed presentation sidecar. No parser/normalized/source access.
///
/// # Errors
/// Returns the errors of [`emit`], or `Unsupported` when the sealed
/// presentation metadata differs from the graph/catalog.
pub fn emit_compiled(
    compiled: &CompiledSql,
    catalog: &SqlCatalog,
    max_bytes: usize,
) -> Result<String> {
    crate::frontend::bounded_json(catalog, max_bytes)?;
    crate::frontend::bounded_json(compiled.plan.graph(), max_bytes)?;
    if !compiled.metadata_is_current(catalog) {
        return Err(fail("SQL metadata does not match this graph/catalog"));
    }
    emit_inner(
        &compiled.plan,
        catalog,
        &compiled.declarations,
        Some(compiled.result_columns()),
        max_bytes,
    )
}
fn emit_inner(
    plan: &CanonicalPlan,
    catalog: &SqlCatalog,
    declarations: &SchemaSnapshot,
    columns: Option<&[SqlResultColumn]>,
    max_bytes: usize,
) -> Result<String> {
    crate::frontend::bounded_json(catalog, max_bytes)?;
    crate::frontend::bounded_json(declarations, max_bytes)?;
    catalog.validate()?;
    if !plan.matches_declarations(declarations, &catalog.semantics)
        || catalog.snapshot().inputs != declarations.inputs
        || catalog.version != declarations.version
    {
        return Err(fail("declarations differ from verified snapshot"));
    }
    if catalog.semantics != SemanticEnvironment::default() {
        return Err(fail(
            "custom semantic environment cannot be executed by this reference backend",
        ));
    }
    let g = plan.graph();
    let BoundRoot::Relation { relation } = g.root else {
        return Err(fail("only relational SQL roots"));
    };
    if g.pairing.is_some() {
        return Err(fail("external pairing"));
    }
    for e in &g.expressions {
        if let DataType::Geometry(geom) | DataType::Geography(geom) = &e.value_type.data {
            let expected = GeometryType::planar(Family::all());
            for p in &geom.properties {
                if p.id == "spatial:crs" {
                    continue;
                }
                if p.affects_meaning && !expected.properties.contains(p) {
                    return Err(fail(format!(
                        "unimplemented geometry interpretation: {}",
                        p.id
                    )));
                }
            }
        }
        if !matches!(e.value_type.data, DataType::Geometry(_)) {
            postgres_type(&e.value_type.data, catalog)?;
        }
    }
    let mut emitter = Emitter {
        catalog,
        max_bytes,
        expressions: g.expressions.iter().map(|e| (e.id, e)).collect(),
        spent: 0,
    };
    // Normalization can place a consumer before its input in the graph vector.
    // Each relation still needs one CTE, defined before every consumer.
    let relations: BTreeMap<_, _> = g.relations.iter().map(|r| (r.id, r)).collect();
    let mut seen = BTreeSet::new();
    let mut stack = vec![(relation, false)];
    let mut ctes = vec![];
    while let Some((id, finish)) = stack.pop() {
        let r = relations
            .get(&id)
            .ok_or_else(|| fail("missing verified relation"))?;
        if finish {
            let sql = emitter.relation(r)?;
            emitter.spend(sql.len())?;
            let materialized = if r.literal_boundary {
                " MATERIALIZED"
            } else {
                ""
            };
            ctes.push(format!("{} AS{materialized} ({sql})", relname(id)));
        } else if seen.insert(id) {
            stack.push((id, true));
            for dependency in r.kind.inputs().into_iter().rev() {
                stack.push((dependency, false));
            }
        }
    }
    if ctes.len() != g.relations.len() {
        return Err(fail("unreachable verified relation"));
    }
    let columns = g
        .result
        .fields
        .iter()
        .enumerate()
        .map(|(index, f)| {
            let mut value = fieldname(f.id);
            if let Some(column) = columns.map(|values| &values[index]) {
                let key = column
                    .sql_type
                    .as_ref()
                    .ok_or_else(|| fail("result has no admitted SQL identity"))?;
                let qualified = if key.schema == "pg_catalog" {
                    format!("pg_catalog.{}", key.name)
                } else {
                    format!(
                        "{}.{}",
                        quote_identifier(&key.schema),
                        quote_identifier(&key.name)
                    )
                };
                let cast = match (key.name.as_str(), column.typmod) {
                    (_, -1) => Some(qualified),
                    ("varchar", n) if n >= 4 => Some(format!("pg_catalog.varchar({})", n - 4)),
                    ("numeric", n) if n >= 4 => {
                        let encoded = n - 4;
                        let precision = encoded >> 16;
                        let scale = ((encoded & 0x7FF) << 21) >> 21;
                        Some(format!("pg_catalog.numeric({precision},{scale})"))
                    }
                    ("timestamp", n) if n >= 0 => Some(format!("pg_catalog.timestamp({n})")),
                    ("interval", n) if n >= 0 && n >> 16 == 0x7FFF => {
                        Some(format!("interval({})", n & 0xFFFF))
                    }
                    ("interval", n) if n >= 0 => Some(
                        interval_cast(n)
                            .ok_or_else(|| fail("result interval typmod has no admitted range"))?,
                    ),
                    ("geometry" | "geography", _) => None,
                    _ => return Err(fail("result typmod does not match its SQL type")),
                };
                if let Some(cast) = cast {
                    value = format!("({value})::{cast}");
                }
            }
            Ok(format!("{value} AS {}", quote_identifier(&f.name)))
        })
        .collect::<Result<Vec<_>>>()?
        .join(", ");
    if columns.is_empty() {
        return Err(fail("zero-column SQL result is not admitted"));
    }
    let sql = format!(
        "WITH {} SELECT {columns} FROM {}",
        ctes.join(", "),
        relname(relation)
    );
    if sql.len() > max_bytes {
        return Err(fail("emitted SQL byte budget"));
    }
    Ok(sql)
}
fn interval_cast(typmod: i32) -> Option<String> {
    let range = match typmod >> 16 {
        4 => "year",
        2 => "month",
        8 => "day",
        1024 => "hour",
        2048 => "minute",
        4096 => "second",
        6 => "year to month",
        1032 => "day to hour",
        3080 => "day to minute",
        7176 => "day to second",
        3072 => "hour to minute",
        7168 => "hour to second",
        6144 => "minute to second",
        _ => return None,
    };
    let precision = typmod & 0xFFFF;
    if precision == 0xFFFF {
        Some(format!("interval {range}"))
    } else if range.ends_with("second") {
        Some(format!("interval {range}({precision})"))
    } else {
        None
    }
}
fn relname(id: RelationId) -> String {
    format!("\"r{}\"", id.0)
}
fn fieldname(id: FieldId) -> String {
    format!("\"f{}\"", id.0)
}
struct Emitter<'a> {
    catalog: &'a SqlCatalog,
    max_bytes: usize,
    spent: usize,
    expressions: BTreeMap<OccurrenceId, &'a BoundExpression>,
}
impl Emitter<'_> {
    fn declared_symbol(&self, meaning: SqlMeaning, operator: bool) -> Result<String> {
        let symbol = self
            .catalog
            .symbols
            .iter()
            .find(|symbol| symbol.meaning == meaning && symbol.operator == operator)
            .ok_or_else(|| fail(format!("missing {meaning:?} source contract")))?;
        Ok(format!(
            "{}.{}",
            quote_identifier(&symbol.schema),
            if operator {
                symbol.name.clone()
            } else {
                quote_identifier(&symbol.name)
            }
        ))
    }

    fn spend(&mut self, n: usize) -> Result<()> {
        self.spent = self.spent.saturating_add(n);
        if self.spent > self.max_bytes {
            Err(fail("emitted SQL expansion budget"))
        } else {
            Ok(())
        }
    }
    fn expression(&mut self, id: OccurrenceId, depth: usize) -> Result<String> {
        if depth > 128 {
            return Err(fail("expression depth"));
        }
        let e = *self
            .expressions
            .get(&id)
            .ok_or_else(|| fail("missing occurrence"))?;
        let sql = match &e.kind {
            BoundExprKind::Field { field } => fieldname(*field),
            BoundExprKind::Parameter { name } => {
                let n = name
                    .parse::<u32>()
                    .map_err(|_| fail("non-positional parameter"))?;
                if n == 0 || n > 65535 {
                    return Err(fail("parameter range"));
                }
                format!("${n}")
            }
            BoundExprKind::Literal { value } => {
                if let Literal::GeometryWkt { text } = value {
                    format!(
                        "{}({})",
                        self.declared_symbol(SqlMeaning::GeomFromText, false)?,
                        quote_text(text)
                    )
                } else {
                    let v = match value {
                        Literal::Null => "NULL".into(),
                        Literal::Boolean(v) => v.to_string(),
                        Literal::Int32(v) => v.to_string(),
                        Literal::Int64(v) => v.to_string(),
                        Literal::Float64(bits) => {
                            let value = f64::from_bits(*bits);
                            quote_text(&if value.is_nan() {
                                "NaN".into()
                            } else if value == f64::INFINITY {
                                "Infinity".into()
                            } else if value == f64::NEG_INFINITY {
                                "-Infinity".into()
                            } else {
                                value.to_string()
                            })
                        }
                        Literal::Text(s) => quote_text(s),
                        Literal::Decimal(unscaled) => {
                            let DataType::Decimal { scale, .. } = e.value_type.data else {
                                return Err(fail("decimal literal without a Decimal type"));
                            };
                            quote_text(&decimal_text(unscaled, scale))
                        }
                        Literal::Timestamp(value) => {
                            let DataType::Timestamp { unit } = e.value_type.data else {
                                return Err(fail("timestamp literal without a Timestamp type"));
                            };
                            quote_text(&timestamp_text(*value, unit))
                        }
                        Literal::Date(days) => {
                            let text = timestamp_text(
                                i64::from(*days) * 86_400_000_000,
                                TimeUnit::Microsecond,
                            );
                            quote_text(&text[..text.find(' ').unwrap_or(text.len())])
                        }
                        Literal::Duration(value) => {
                            let DataType::Duration { unit } = e.value_type.data else {
                                return Err(fail("duration literal without a Duration type"));
                            };
                            let micros = match unit {
                                TimeUnit::Millisecond => i128::from(*value) * 1000,
                                TimeUnit::Microsecond => i128::from(*value),
                            };
                            quote_text(&format!("{micros} microseconds"))
                        }
                        Literal::GeometryWkt { .. } => unreachable!(),
                    };
                    format!(
                        "({v})::{}",
                        postgres_type(&e.value_type.data, self.catalog)?
                    )
                }
            }
            BoundExprKind::Call {
                operation,
                arguments,
                ..
            } => {
                let args = arguments
                    .iter()
                    .map(|a| self.expression(*a, depth + 1))
                    .collect::<Result<Vec<_>>>()?;
                let constructor = match operation {
                    Operation::MakePoint => Some(SqlMeaning::MakePoint),
                    Operation::MakeEnvelope => Some(SqlMeaning::MakeEnvelope),
                    Operation::SetSrid => Some(SqlMeaning::SetSrid),
                    _ => None,
                };
                match operation {
                    Operation::ToGeography => format!(
                        "({})::{}",
                        args[0],
                        spatial_type(self.catalog, crate::SqlTypeMeaning::Geography)?
                    ),
                    op if op.is_spatial() || constructor.is_some() => {
                        let symbol = self
                            .catalog
                            .symbols
                            .iter()
                            .find(|s| {
                                !s.operator
                                    && (s.meaning.operation() == Some(*op)
                                        || constructor == Some(s.meaning))
                            })
                            .ok_or_else(|| fail("missing spatial source contract"))?;
                        format!(
                            "{}.{}({})",
                            quote_identifier(&symbol.schema),
                            quote_identifier(&symbol.name),
                            args.join(", ")
                        )
                    }
                    Operation::Equal => format!("({} OPERATOR(pg_catalog.=) {})", args[0], args[1]),
                    Operation::NotDistinct => {
                        format!("({} IS NOT DISTINCT FROM {})", args[0], args[1])
                    }
                    Operation::LessThan => {
                        format!("({} OPERATOR(pg_catalog.<) {})", args[0], args[1])
                    }
                    Operation::LessEqual => {
                        format!("({} OPERATOR(pg_catalog.<=) {})", args[0], args[1])
                    }
                    Operation::InList => format!("({} IN ({}))", args[0], args[1..].join(", ")),
                    Operation::And => format!("({} AND {})", args[0], args[1]),
                    Operation::Or => format!("({} OR {})", args[0], args[1]),
                    Operation::Not => format!("(NOT {})", args[0]),
                    Operation::IsNull => format!("({} IS NULL)", args[0]),
                    Operation::ToInt64 => format!("({})::pg_catalog.int8", args[0]),
                    Operation::ToFloat64 => format!("({})::pg_catalog.float8", args[0]),
                    Operation::ToText => format!("({})::pg_catalog.text", args[0]),
                    Operation::TextConcat => {
                        format!("({} OPERATOR(pg_catalog.||) {})", args[0], args[1])
                    }
                    Operation::Replace => {
                        format!("pg_catalog.replace({}, {}, {})", args[0], args[1], args[2])
                    }
                    Operation::Add => {
                        format!("({} OPERATOR(pg_catalog.+) {})", args[0], args[1])
                    }
                    Operation::Subtract => {
                        format!("({} OPERATOR(pg_catalog.-) {})", args[0], args[1])
                    }
                    Operation::Divide => {
                        format!("({} OPERATOR(pg_catalog./) {})", args[0], args[1])
                    }
                    Operation::Modulo => {
                        format!("({} OPERATOR(pg_catalog.%) {})", args[0], args[1])
                    }
                    Operation::Multiply => {
                        format!("({} OPERATOR(pg_catalog.*) {})", args[0], args[1])
                    }
                    Operation::ToNumeric | Operation::ToDecimal => {
                        format!("({})::pg_catalog.numeric", args[0])
                    }
                    Operation::NullIf => format!("NULLIF({}, {})", args[0], args[1]),
                    Operation::Greatest => format!("GREATEST({})", args.join(", ")),
                    Operation::Least => format!("LEAST({})", args.join(", ")),
                    Operation::CaseWhen => {
                        format!(
                            "(CASE WHEN {} THEN {} ELSE {} END)",
                            args[0], args[1], args[2]
                        )
                    }
                    Operation::Coalesce => format!("COALESCE({})", args.join(", ")),
                    Operation::GeomFromWkb => {
                        format!(
                            "{}({})",
                            self.declared_symbol(SqlMeaning::GeomFromWkb, false)?,
                            args.join(", ")
                        )
                    }
                    Operation::SubtractTimestamp
                    | Operation::SubtractDate
                    | Operation::SubtractDays => format!("({} - {})", args[0], args[1]),
                    Operation::AddDays => format!("({} + {})", args[0], args[1]),
                    Operation::ToTimestamp => format!("({})::pg_catalog.timestamp", args[0]),
                    Operation::DateTrunc => {
                        format!("pg_catalog.date_trunc({}, {})", args[0], args[1])
                    }
                    Operation::Floor | Operation::Extract | Operation::DatePart => {
                        let meaning = match operation {
                            Operation::Floor => SqlMeaning::Floor,
                            Operation::Extract => SqlMeaning::Extract,
                            _ => SqlMeaning::DatePart,
                        };
                        format!(
                            "{}({})",
                            self.declared_symbol(meaning, false)?,
                            args.join(", ")
                        )
                    }
                    _ => return Err(fail("unknown operation")),
                }
            }
        };
        let sql = if matches!(&e.value_type.data, DataType::Text { .. }) {
            // The canonical Text type promises UTF-8 values with C/binary
            // bytewise comparison, independent of the database default.
            format!("({sql} COLLATE pg_catalog.\"C\")")
        } else {
            sql
        };
        // Count intermediate strings too, bounding amplification of shared DAGs.
        self.spend(sql.len())?;
        Ok(sql)
    }
    fn relation(&mut self, r: &BoundRelation) -> Result<String> {
        let fields = || {
            if r.fields.is_empty() {
                "1 AS \"_unit\"".into()
            } else {
                r.fields
                    .iter()
                    .map(|f| fieldname(f.field.id))
                    .collect::<Vec<_>>()
                    .join(", ")
            }
        };
        Ok(match &r.kind {
            BoundRelationKind::Unit => "SELECT 1 AS \"_unit\"".into(),
            BoundRelationKind::Read { input, host } => {
                if host.is_some() {
                    return Err(fail("host boundary"));
                }
                let table = self
                    .catalog
                    .tables
                    .iter()
                    .find(|t| t.declaration.name == *input)
                    .ok_or_else(|| fail("missing source mapping"))?;
                let mut columns = vec![];
                for f in &r.fields {
                    let FieldLineage::Input { field, .. } = f.lineage else {
                        return Err(fail("read lineage"));
                    };
                    let source = table
                        .declaration
                        .fields
                        .iter()
                        .find(|f| f.id == field)
                        .ok_or_else(|| fail("source field mapping"))?;
                    columns.push(format!(
                        "{} AS {}",
                        quote_identifier(&source.name),
                        fieldname(f.field.id)
                    ));
                }
                if columns.is_empty() {
                    columns.push("1 AS \"_unit\"".into());
                }
                format!(
                    "SELECT {} FROM {}.{}",
                    columns.join(", "),
                    quote_identifier(&table.schema),
                    quote_identifier(&table.name)
                )
            }
            BoundRelationKind::Project { input, expressions } => {
                let mut columns = vec![];
                for (f, e) in r.fields.iter().zip(expressions) {
                    columns.push(format!(
                        "{} AS {}",
                        self.expression(*e, 0)?,
                        fieldname(f.field.id)
                    ));
                }
                if columns.is_empty() {
                    columns.push("1 AS \"_unit\"".into());
                }
                format!("SELECT {} FROM {}", columns.join(", "), relname(*input))
            }
            BoundRelationKind::Filter { input, condition } => format!(
                "SELECT {} FROM {} WHERE {}",
                fields(),
                relname(*input),
                self.expression(*condition, 0)?
            ),
            BoundRelationKind::Join {
                left,
                right,
                join,
                condition,
            } => format!(
                "SELECT {} FROM {} {} JOIN {} ON {}",
                fields(),
                relname(*left),
                if *join == JoinKind::Left {
                    "LEFT"
                } else {
                    "INNER"
                },
                relname(*right),
                self.expression(*condition, 0)?
            ),
            BoundRelationKind::KnnJoin {
                left,
                right,
                query,
                target,
                selection: cugeo_geometry_plan::KnnSelection::FixedK(k),
                distance: KnnDistanceMode::Planar,
                absent: KnnAbsent::RankLast,
            } => {
                let operator = self.declared_symbol(SqlMeaning::Distance, true)?;
                format!(
                    "SELECT {} FROM {} CROSS JOIN LATERAL (SELECT * FROM {} ORDER BY {} OPERATOR({operator}) {} LIMIT {}) AS \"lateral_r{}\"",
                    fields(),
                    relname(*left),
                    relname(*right),
                    self.expression(*query, 0)?,
                    self.expression(*target, 0)?,
                    k,
                    r.id.0
                )
            }
            BoundRelationKind::KnnJoin {
                absent: KnnAbsent::RankLast,
                ..
            } => return Err(fail("spheroid nearest-neighbor ordering")),
            BoundRelationKind::KnnJoin {
                left,
                right,
                query,
                target,
                selection: cugeo_geometry_plan::KnnSelection::FixedK(k),
                distance,
                absent: KnnAbsent::Skip,
            } => {
                let function = self.declared_symbol(SqlMeaning::Knn, false)?;
                format!(
                    "SELECT {} FROM {} INNER JOIN {} ON {function}({}, {}, {}, {})",
                    fields(),
                    relname(*left),
                    relname(*right),
                    self.expression(*query, 0)?,
                    self.expression(*target, 0)?,
                    k,
                    match distance {
                        KnnDistanceMode::Planar => "FALSE",
                        KnnDistanceMode::Spheroid => "TRUE",
                    }
                )
            }
            BoundRelationKind::KnnJoin { .. } => {
                return Err(fail(
                    "native all-minimum reference requires the stored comparison band",
                ))
            }
            BoundRelationKind::Aggregate {
                input,
                keys,
                aggregates,
            } => {
                let mut columns = vec![];
                for (f, key) in r.fields.iter().zip(keys) {
                    columns.push(format!(
                        "{} AS {}",
                        self.expression(*key, 0)?,
                        fieldname(f.field.id)
                    ));
                }
                for a in aggregates {
                    let arg = match a.argument {
                        Some(e) => self.expression(e, 0)?,
                        None => "*".into(),
                    };
                    // PostgreSQL spells MIN/MAX over Boolean bool_and/bool_or.
                    let boolean = a.argument.is_some_and(|e| {
                        self.expressions
                            .get(&e)
                            .is_some_and(|e| e.value_type.data == DataType::Boolean)
                    });
                    let function = if a.function == BoundAggregateFunction::CollectGeometry {
                        self.declared_symbol(SqlMeaning::Collect, false)?
                    } else if a.function == BoundAggregateFunction::UnionGeometry {
                        self.declared_symbol(SqlMeaning::Union, false)?
                    } else {
                        match a.function {
                            BoundAggregateFunction::Count => "pg_catalog.count",
                            BoundAggregateFunction::Average => "pg_catalog.avg",
                            BoundAggregateFunction::Sum => "pg_catalog.sum",
                            BoundAggregateFunction::Min if boolean => "pg_catalog.bool_and",
                            BoundAggregateFunction::Max if boolean => "pg_catalog.bool_or",
                            BoundAggregateFunction::Min => "pg_catalog.min",
                            BoundAggregateFunction::Max => "pg_catalog.max",
                            BoundAggregateFunction::CollectGeometry
                            | BoundAggregateFunction::UnionGeometry => unreachable!(),
                        }
                        .to_owned()
                    };
                    let filter = match a.filter {
                        Some(condition) => {
                            format!(" FILTER (WHERE {})", self.expression(condition, 0)?)
                        }
                        None => String::new(),
                    };
                    let distinct = if a.distinct { "DISTINCT " } else { "" };
                    columns.push(format!(
                        "{function}({distinct}{arg}){filter} AS {}",
                        fieldname(a.output)
                    ));
                }
                // A keyless aggregate with no requested counts still returns one
                // row on empty input. A hidden count establishes that SQL domain.
                if columns.is_empty() {
                    columns.push("pg_catalog.count(*) AS \"_unit\"".into());
                }
                let grouping = if keys.is_empty() {
                    String::new()
                } else {
                    format!(
                        " GROUP BY {}",
                        (1..=keys.len())
                            .map(|i| i.to_string())
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                };
                format!(
                    "SELECT {} FROM {}{grouping}",
                    columns.join(", "),
                    relname(*input)
                )
            }
            BoundRelationKind::Sort { input, keys } => {
                let order = keys
                    .iter()
                    .map(|key| {
                        Ok(format!(
                            "{} {} NULLS {}",
                            self.expression(key.expression, 0)?,
                            match key.direction {
                                SortDirection::Ascending => "ASC",
                                SortDirection::Descending => "DESC",
                            },
                            match key.nulls {
                                NullPlacement::First => "FIRST",
                                NullPlacement::Last => "LAST",
                            }
                        ))
                    })
                    .collect::<Result<Vec<_>>>()?;
                format!(
                    "SELECT {} FROM {} ORDER BY {}",
                    fields(),
                    relname(*input),
                    order.join(", ")
                )
            }
            BoundRelationKind::Window {
                input,
                partition,
                order,
                functions,
            } => {
                let carried = r.fields.len() - functions.len();
                let mut columns: Vec<String> = r.fields[..carried]
                    .iter()
                    .map(|f| fieldname(f.field.id))
                    .collect();
                let mut window = vec![];
                if !partition.is_empty() {
                    let keys = partition
                        .iter()
                        .map(|key| self.expression(*key, 0))
                        .collect::<Result<Vec<_>>>()?;
                    window.push(format!("PARTITION BY {}", keys.join(", ")));
                }
                if !order.is_empty() {
                    let keys = order
                        .iter()
                        .map(|key| {
                            Ok(format!(
                                "{} {} NULLS {}",
                                self.expression(key.expression, 0)?,
                                match key.direction {
                                    SortDirection::Ascending => "ASC",
                                    SortDirection::Descending => "DESC",
                                },
                                match key.nulls {
                                    NullPlacement::First => "FIRST",
                                    NullPlacement::Last => "LAST",
                                }
                            ))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    window.push(format!("ORDER BY {}", keys.join(", ")));
                }
                for function in functions {
                    let arguments = function
                        .arguments
                        .iter()
                        .map(|e| self.expression(*e, 0))
                        .collect::<Result<Vec<_>>>()?;
                    let call = match function.kind {
                        BoundWindowKind::RowNumber => "pg_catalog.row_number()".to_owned(),
                        BoundWindowKind::Rank => "pg_catalog.rank()".to_owned(),
                        BoundWindowKind::DenseRank => "pg_catalog.dense_rank()".to_owned(),
                        BoundWindowKind::PercentRank => "pg_catalog.percent_rank()".to_owned(),
                        BoundWindowKind::CumeDist => "pg_catalog.cume_dist()".to_owned(),
                        BoundWindowKind::Ntile => format!("pg_catalog.ntile({})", arguments[0]),
                        BoundWindowKind::Lag { offset } | BoundWindowKind::Lead { offset } => {
                            let name = if matches!(function.kind, BoundWindowKind::Lag { .. }) {
                                "lag"
                            } else {
                                "lead"
                            };
                            match arguments.get(1) {
                                Some(default) => format!(
                                    "pg_catalog.{name}({}, {offset}, {default})",
                                    arguments[0]
                                ),
                                None => format!("pg_catalog.{name}({}, {offset})", arguments[0]),
                            }
                        }
                        BoundWindowKind::FirstValue => {
                            format!("pg_catalog.first_value({})", arguments[0])
                        }
                        BoundWindowKind::LastValue => {
                            format!("pg_catalog.last_value({})", arguments[0])
                        }
                        BoundWindowKind::Aggregate {
                            function: aggregate,
                        } => {
                            let boolean = function.arguments.first().is_some_and(|e| {
                                self.expressions
                                    .get(e)
                                    .is_some_and(|e| e.value_type.data == DataType::Boolean)
                            });
                            let name = match aggregate {
                                BoundAggregateFunction::Count => "pg_catalog.count",
                                BoundAggregateFunction::Average => "pg_catalog.avg",
                                BoundAggregateFunction::Sum => "pg_catalog.sum",
                                BoundAggregateFunction::Min if boolean => "pg_catalog.bool_and",
                                BoundAggregateFunction::Max if boolean => "pg_catalog.bool_or",
                                BoundAggregateFunction::Min => "pg_catalog.min",
                                BoundAggregateFunction::Max => "pg_catalog.max",
                                BoundAggregateFunction::CollectGeometry => {
                                    return Err(fail("ST_Collect window"))
                                }
                                BoundAggregateFunction::UnionGeometry => {
                                    return Err(fail("ST_Union window"))
                                }
                            };
                            format!(
                                "{name}({})",
                                arguments.first().cloned().unwrap_or_else(|| "*".into())
                            )
                        }
                    };
                    let offset = |offset: FrameOffset| match offset {
                        FrameOffset::Count(n) => n.to_string(),
                        FrameOffset::Integer(n) => format!("({n})::bigint"),
                        FrameOffset::Numeric {
                            coefficient,
                            exponent,
                        } => format!("'{coefficient}e{exponent}'::numeric"),
                        FrameOffset::Float64(bits) => {
                            format!("'{:?}'::float8", f64::from_bits(bits))
                        }
                        FrameOffset::Interval(value) => format!(
                            "'{} months {} days {} microseconds'::interval",
                            value.months, value.days, value.micros
                        ),
                    };
                    let bound = |b: FrameBound| match b {
                        FrameBound::UnboundedPreceding => "UNBOUNDED PRECEDING".to_owned(),
                        FrameBound::Preceding(n) => format!("{} PRECEDING", offset(n)),
                        FrameBound::CurrentRow => "CURRENT ROW".to_owned(),
                        FrameBound::Following(n) => format!("{} FOLLOWING", offset(n)),
                        FrameBound::UnboundedFollowing => "UNBOUNDED FOLLOWING".to_owned(),
                    };
                    let mut spec = window.clone();
                    spec.push(format!(
                        "{} BETWEEN {} AND {}",
                        match function.frame.unit {
                            FrameUnit::Rows => "ROWS",
                            FrameUnit::Range => "RANGE",
                            FrameUnit::Groups => "GROUPS",
                        },
                        bound(function.frame.start),
                        bound(function.frame.end)
                    ));
                    columns.push(format!(
                        "{call} OVER ({}) AS {}",
                        spec.join(" "),
                        fieldname(function.output)
                    ));
                }
                format!("SELECT {} FROM {}", columns.join(", "), relname(*input))
            }
            BoundRelationKind::Limit { input, count } => {
                format!("SELECT {} FROM {} LIMIT {count}", fields(), relname(*input))
            }
            BoundRelationKind::Scalarize { input } => {
                let field = r
                    .fields
                    .first()
                    .ok_or_else(|| fail("scalar subquery output"))?;
                let name = fieldname(field.field.id);
                format!("SELECT (SELECT {name} FROM {}) AS {name}", relname(*input))
            }
        })
    }
}

fn geometry_type(catalog: &SqlCatalog) -> Result<String> {
    spatial_type(catalog, crate::SqlTypeMeaning::Geometry)
}

fn spatial_type(catalog: &SqlCatalog, meaning: crate::SqlTypeMeaning) -> Result<String> {
    let t = catalog
        .types
        .iter()
        .find(|t| t.meaning == meaning)
        .ok_or_else(|| fail("missing spatial type contract"))?;
    Ok(format!(
        "{}.{}",
        quote_identifier(&t.schema),
        quote_identifier(&t.name)
    ))
}

/// `-12345` at scale 2 is `-123.45`.
fn decimal_text(unscaled: &str, scale: u8) -> String {
    let (sign, digits) = match unscaled.strip_prefix('-') {
        Some(digits) => ("-", digits),
        None => ("", unscaled),
    };
    let scale = usize::from(scale);
    if scale == 0 {
        return format!("{sign}{digits}");
    }
    let digits = format!("{digits:0>width$}", width = scale + 1);
    let (integer, fraction) = digits.split_at(digits.len() - scale);
    format!("{sign}{integer}.{fraction}")
}

/// ISO text of a timestamp without time zone in the proleptic Gregorian
/// calendar.
fn timestamp_text(value: i64, unit: TimeUnit) -> String {
    let micros = match unit {
        TimeUnit::Millisecond => i128::from(value) * 1000,
        TimeUnit::Microsecond => i128::from(value),
    };
    let day = micros.div_euclid(86_400_000_000);
    let within = micros.rem_euclid(86_400_000_000);
    // Howard Hinnant's civil_from_days.
    let z = day + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i128::from(m <= 2);
    format!(
        "{y:04}-{m:02}-{d:02} {:02}:{:02}:{:02}.{:06}",
        within / 3_600_000_000,
        within / 60_000_000 % 60,
        within / 1_000_000 % 60,
        within % 1_000_000
    )
}

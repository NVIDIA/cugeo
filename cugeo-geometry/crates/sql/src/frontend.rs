// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod arithmetic;
mod ast;
mod conditional;
mod literals;
mod presentation;
mod relations;
mod scalar;
mod windows;
use crate::{
    catalog::*, limits::preflight, Result, SqlCode as Code, SqlDiagnostic as D, SqlLimits,
};
use arithmetic::{arithmetic_operator, float_context};
use ast::*;
use cugeo_geometry_plan::*;
use pg_query::protobuf::{self as pg, node::Node as N};
pub use presentation::SqlResultColumn;
use presentation::{ExprTypmod, SqlBase, SqlPresentation};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::time::Instant;

#[derive(Clone, Debug, Serialize)]
pub struct CompileTimings {
    pub parse_ms: f64,
    pub normalize_bind_ms: f64,
    pub total_ms: f64,
}
#[derive(Clone, Debug)]
pub struct CompiledSql {
    pub plan: CanonicalPlan,
    pub declarations: SchemaSnapshot,
    pub timings: CompileTimings,
    metadata: SqlResultMetadata,
}

/// SQL presentation metadata is deliberately separate from canonical meanings.
/// It is compiler-produced, immutable and bound to the exact verified graph and
/// SQL namespace snapshot, including identity casts which strip typmods.
#[derive(Clone, Debug)]
struct SqlResultMetadata {
    columns: Vec<SqlResultColumn>,
    parameter_types: BTreeMap<String, SqlTypeKey>,
    graph_hash: [u8; 32],
    catalog_hash: [u8; 32],
}
impl CompiledSql {
    /// SQL base identity and modifier from statement Describe per result column,
    /// in canonical result order, sealed against this graph and catalog.
    pub fn result_columns(&self) -> &[SqlResultColumn] {
        &self.metadata.columns
    }
    /// PostgreSQL modifiers projected from `result_columns()` in result order.
    pub fn result_typmods(&self) -> impl ExactSizeIterator<Item = i32> + '_ {
        self.metadata.columns.iter().map(|column| column.typmod)
    }
    /// Resolved base SQL identities of declared and first-use inferred parameters.
    pub fn parameter_types(&self) -> &BTreeMap<String, SqlTypeKey> {
        &self.metadata.parameter_types
    }
    /// Verify that result metadata still belongs to the current plan and SQL catalog.
    pub fn metadata_is_current(&self, catalog: &SqlCatalog) -> bool {
        self.metadata.graph_hash == metadata_hash(self.plan.graph())
            && self.metadata.catalog_hash == metadata_hash(catalog)
    }
}
fn metadata_hash(value: &impl Serialize) -> [u8; 32] {
    bounded_json_hash(value, usize::MAX).expect("serializable declarations")
}
#[derive(Clone, Debug)]
pub enum CompileOutcome {
    Compiled(CompiledSql),
    NeedsBindings(D),
    Invalid(D),
}

/// Compiles one PostgreSQL spatial SQL SELECT and binds it under
/// `catalog.semantics`. SQL text follows the PostgreSQL spatial dialect, so another
/// registered profile is refused as [`crate::SqlCode::Unsupported`] (subject
/// `profile`) before parsing; an unregistered profile reaches the binder,
/// which refuses it as `UnsupportedProfile`.
pub fn compile(sql: &str, catalog: &SqlCatalog, limits: &SqlLimits) -> CompileOutcome {
    match compile_inner(sql, catalog, limits) {
        Ok(c) => CompileOutcome::Compiled(c),
        Err(d) if d.code == Code::MissingDeclaration => CompileOutcome::NeedsBindings(d),
        Err(d) => CompileOutcome::Invalid(d),
    }
}
fn compile_inner(sql: &str, catalog: &SqlCatalog, limits: &SqlLimits) -> Result<CompiledSql> {
    use cugeo_geometry_plan::catalog::Profile;
    let semantics = &catalog.semantics;
    if Profile::registered(&semantics.profile, semantics.profile_digest)
        .is_some_and(|profile| profile != Profile::Postgis)
    {
        return Err(D::new(
            Code::Unsupported,
            -1,
            "profile",
            format!(
                "SQL text has PostgreSQL/PostGIS meaning; it does not compile under {}",
                semantics.profile
            ),
        ));
    }
    let start = Instant::now();
    preflight(sql, limits)?;
    let catalog_hash = bounded_json_hash(catalog, limits.compiler.wire_bytes)?;
    catalog.validate()?;
    let pstart = Instant::now();
    let parsed = pg_query::parse(sql).map_err(|e| D::new(Code::Syntax, -1, "SQL", e))?;
    let parse_ms = pstart.elapsed().as_secs_f64() * 1000.;
    if parsed.protobuf.version / 10000 != 17 {
        return Err(D::new(
            Code::Unsupported,
            -1,
            "parser",
            "PostgreSQL 17 parser required",
        ));
    }
    if parsed.protobuf.stmts.len() != 1 {
        return Err(D::new(
            Code::Unsupported,
            -1,
            "statement",
            "exactly one SELECT statement required",
        ));
    }
    let raw = parsed.protobuf.stmts[0]
        .stmt
        .as_ref()
        .ok_or_else(|| D::new(Code::Syntax, -1, "statement", "empty statement"))?;
    let N::SelectStmt(select) = node(raw)? else {
        return Err(unsupported(raw, "only SELECT is admitted"));
    };
    let mut b = Builder {
        catalog,
        limits,
        schema: catalog.snapshot(),
        relations: vec![],
        expressions: vec![],
        field: 1,
        visits: 0,
        groups: BTreeMap::new(),
        aggregates: vec![],
        aggregate_keys: BTreeMap::new(),
        field_presentation: BTreeMap::new(),
        parameter_presentation: BTreeMap::new(),
        ctes: vec![],
        cte_definitions: 0,
        windows: Default::default(),
        deferred_ungrouped: None,
        earlier_items: None,
        enclosing: vec![],
        sort_input_projects: vec![],
    };
    for (number, key) in &catalog.parameter_types {
        let base = b.base_key(key);
        b.parameter_presentation
            .insert(number.to_string(), SqlPresentation::new(base));
    }
    let nstart = Instant::now();
    let (root, _) = b.select(select, false)?;
    let mut intent = NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: std::mem::take(&mut b.relations),
        expressions: std::mem::take(&mut b.expressions),
        root: Root::Relation { relation: root },
    };
    if !b.sort_input_projects.is_empty() {
        b.relations = intent.relations.clone();
        b.expressions = intent.expressions.clone();
    }
    let mut plan = bind_sql_intent(&mut intent, &b.schema, &catalog.semantics, &limits.compiler)?;
    if !b.sort_input_projects.is_empty() && b.sort_input_targets(&plan)? {
        intent.relations = b.relations;
        intent.expressions = b.expressions;
        plan = bind_sql_intent(&mut intent, &b.schema, &catalog.semantics, &limits.compiler)?;
    }
    let metadata = SqlResultMetadata {
        columns: plan
            .graph()
            .result
            .fields
            .iter()
            .map(|f| b.field_presentation[&f.id].seal(catalog))
            .collect::<Result<_>>()?,
        parameter_types: b
            .parameter_presentation
            .iter()
            .map(|(name, value)| {
                value.seal(catalog).and_then(|column| {
                    column
                        .sql_type
                        .map(|key| (name.clone(), key))
                        .ok_or_else(|| {
                            D::new(
                                Code::MissingDeclaration,
                                -1,
                                name,
                                "parameter has no admitted SQL identity",
                            )
                        })
                })
            })
            .collect::<Result<_>>()?,
        graph_hash: metadata_hash(plan.graph()),
        catalog_hash,
    };
    Ok(CompiledSql {
        metadata,
        plan,
        declarations: b.schema,
        timings: CompileTimings {
            parse_ms,
            normalize_bind_ms: nstart.elapsed().as_secs_f64() * 1000.,
            total_ms: start.elapsed().as_secs_f64() * 1000.,
        },
    })
}

fn bind_sql_intent(
    intent: &mut NormalizedPlan,
    schema: &SchemaSnapshot,
    semantics: &SemanticEnvironment,
    limits: &CompilerLimits,
) -> Result<CanonicalPlan> {
    prune_expressions(intent);
    let outcome = cugeo_geometry_plan::bind(intent, schema, semantics, limits);
    let plan = match outcome {
        BindingOutcome::Bound { plan, .. } => plan,
        BindingOutcome::NeedsBindings { diagnostics, .. }
        | BindingOutcome::Invalid { diagnostics } => {
            let d = &diagnostics[0];
            let code = Code::of_binder(d.code);
            return Err(D::from_binder(code, d));
        }
    };
    Ok(plan)
}

#[cfg(any(feature = "reference", test))]
pub(crate) fn bounded_json(value: &impl Serialize, limit: usize) -> Result<()> {
    bounded_json_to(value, limit, std::io::sink())
}
fn bounded_json_hash(value: &impl Serialize, limit: usize) -> Result<[u8; 32]> {
    let mut bytes = Vec::new();
    bounded_json_to(value, limit, &mut bytes)?;
    Ok(Sha256::digest(bytes).into())
}
fn bounded_json_to(value: &impl Serialize, limit: usize, sink: impl Write) -> Result<()> {
    struct Writer<W> {
        used: usize,
        limit: usize,
        sink: W,
    }
    #[cold]
    fn declaration_size_error() -> std::io::Error {
        std::io::Error::other("declaration size")
    }
    impl<W: Write> Write for Writer<W> {
        #[inline]
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.used = self.used.saturating_add(b.len());
            if self.used > self.limit {
                Err(declaration_size_error())
            } else {
                self.sink.write_all(b)?;
                Ok(b.len())
            }
        }
        #[inline]
        fn write_all(&mut self, b: &[u8]) -> std::io::Result<()> {
            if b.is_empty() {
                return Ok(());
            }
            self.write(b).map(|_| ())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            self.sink.flush()
        }
    }
    let mut writer = Writer {
        used: 0,
        limit,
        sink,
    };
    serde_json::to_writer(&mut writer, value)
        .and_then(|()| writer.flush().map_err(serde_json::Error::io))
        .map_err(|_| D::new(Code::LimitExceeded, -1, "catalog", "declaration byte limit"))
}
fn node(n: &pg::Node) -> Result<&N> {
    n.node
        .as_ref()
        .ok_or_else(|| D::new(Code::Syntax, -1, "AST", "missing node"))
}
pub(crate) fn location(n: &pg::Node) -> i32 {
    match n.node.as_ref() {
        Some(N::ColumnRef(v)) => v.location,
        Some(N::AConst(v)) => v.location,
        Some(N::ParamRef(v)) => v.location,
        Some(N::FuncCall(v)) => v.location,
        Some(N::AExpr(v)) => v.location,
        Some(N::BoolExpr(v)) => v.location,
        Some(N::NullTest(v)) => v.location,
        Some(N::TypeCast(v)) => v.location,
        Some(N::CaseExpr(v)) => v.location,
        Some(N::CoalesceExpr(v)) => v.location,
        Some(N::MinMaxExpr(v)) => v.location,
        Some(N::BooleanTest(v)) => v.location,
        Some(N::CaseWhen(v)) => v.location,
        Some(N::SubLink(v)) => v.location,
        Some(N::RangeVar(v)) => v.location,
        Some(N::ResTarget(v)) => v.location,
        _ => -1,
    }
}
/// A NULL constant without a cast: PostgreSQL's unknown-typed NULL, whose
/// type comes from its context.
fn untyped_null(n: &pg::Node) -> bool {
    matches!(n.node.as_ref(), Some(N::AConst(c)) if c.isnull)
}
/// A string constant, which PostgreSQL types as unknown.
fn unknown_literal(n: &pg::Node) -> bool {
    matches!(n.node.as_ref(), Some(N::AConst(c)) if !c.isnull && matches!(c.val, Some(pg::a_const::Val::Sval(_))))
}
fn unsupported(n: &pg::Node, detail: &str) -> D {
    D::new(Code::Unsupported, location(n), "SQL construct", detail)
}
fn names(nodes: &[pg::Node]) -> Result<Vec<String>> {
    nodes
        .iter()
        .map(|n| match node(n)? {
            N::String(s) => Ok(s.sval.clone()),
            _ => Err(unsupported(n, "expected an identifier")),
        })
        .collect()
}
fn required(n: &Option<Box<pg::Node>>) -> Result<&pg::Node> {
    n.as_deref()
        .ok_or_else(|| D::new(Code::Syntax, -1, "AST", "missing operand"))
}
fn generic_geometry() -> ValueType {
    let mut g = GeometryType::planar(Family::all());
    g.axes = Axes::all();
    g.properties[0].value = PropertyState::Unknown;
    ValueType {
        data: DataType::Geometry(g),
        nullable: true,
    }
}
fn same_domain(a: &DataType, b: &DataType) -> bool {
    a == b
        || matches!(
            (a, b),
            (DataType::Geometry(_), DataType::Geometry(_))
                | (DataType::Geography(_), DataType::Geography(_))
        )
}
fn generic_geography() -> ValueType {
    let DataType::Geometry(g) = generic_geometry().data else {
        unreachable!()
    };
    ValueType {
        data: DataType::Geography(g),
        nullable: true,
    }
}
fn integers(t: &DataType) -> bool {
    matches!(t, DataType::Int32 | DataType::Int64)
}

#[derive(Clone)]
struct Column {
    id: FieldId,
    name: String,
    qualifiers: Vec<Vec<String>>,
    ty: ValueType,
}
#[derive(Clone, Default)]
struct Scope {
    columns: Vec<Column>,
    /// The qualifiers the FROM items of this level answer to, whether or not
    /// they have columns: an alias, or a table's name and its schema-qualified
    /// name. The single-part ones are the names a whole-row reference uses.
    relations: BTreeSet<Vec<String>>,
    scalar_subqueries: BTreeMap<String, Column>,
    /// An aggregate SELECT's scalar subqueries read after aggregation (in
    /// HAVING, or outside every aggregate argument of a target or ORDER BY
    /// key), joined to the aggregate's output rather than to its input.
    aggregated_scalar_subqueries: BTreeMap<String, Column>,
    /// The enclosing query's scope, for a subquery whose WHERE references it
    /// (a correlated predicate subquery). A name resolves here first, as
    /// PostgreSQL resolves the innermost query level first.
    outer: Option<Box<Scope>>,
}
impl Scope {
    /// The column `parts` names, resolved at this level first and then
    /// outward. A bare name that no level carries as a column but that
    /// names a visible relation is a whole-row reference, which this dialect
    /// does not represent: `Unsupported`.
    fn column(&self, parts: &[String], loc: i32) -> Result<&Column> {
        self.resolve_column(parts, loc)
            .map_err(|error| match parts {
                [name] if error.code == Code::InvalidName && self.names_relation(name) => D::new(
                    Code::Unsupported,
                    loc,
                    name,
                    "a whole-row table reference is not admitted",
                ),
                _ => error,
            })
    }
    fn resolve_column(&self, parts: &[String], loc: i32) -> Result<&Column> {
        if parts.is_empty() {
            return Err(D::new(Code::InvalidName, loc, "column", "empty name"));
        }
        let candidates = self.candidates(parts);
        match candidates.as_slice() {
            [c] => Ok(c),
            [] if self.outer.is_some() => self
                .outer
                .as_deref()
                .expect("checked above")
                .resolve_column(parts, loc),
            [] => Err(D::name(
                Code::InvalidName,
                loc,
                parts,
                "column is outside this SQL scope",
            )),
            _ => Err(D::name(
                Code::AmbiguousName,
                loc,
                parts,
                "more than one visible column",
            )),
        }
    }
    /// Whether `name` is a relation or alias of this level or an outer one.
    fn names_relation(&self, name: &str) -> bool {
        self.relations
            .iter()
            .any(|q| matches!(q.as_slice(), [n] if n == name))
            || self
                .outer
                .as_deref()
                .is_some_and(|outer| outer.names_relation(name))
    }
    /// Whether PostgreSQL resolves the name `parts` from this level or an
    /// outer one: as a column, else, for a bare name, as a relation (a
    /// whole-row reference).
    fn resolves(&self, parts: &[String]) -> bool {
        self.level(parts).is_some() || matches!(parts, [name] if self.names_relation(name))
    }
    /// Whether `qualifier` is a relation name or alias of this level or an
    /// outer one.
    fn names_qualifier(&self, qualifier: &[String]) -> bool {
        self.relations.contains(qualifier)
            || self
                .outer
                .as_deref()
                .is_some_and(|outer| outer.names_qualifier(qualifier))
    }
    /// This query level's columns `parts` (an optionally qualified name)
    /// names.
    fn candidates(&self, parts: &[String]) -> Vec<&Column> {
        let Some((name, prefix)) = parts.split_last() else {
            return Vec::new();
        };
        self.columns
            .iter()
            .filter(|c| {
                c.name == *name && (prefix.is_empty() || c.qualifiers.iter().any(|q| q == prefix))
            })
            .collect()
    }
    /// The query level, counted outward from this one, whose columns `parts`
    /// names; `None` when no level does.
    fn level(&self, parts: &[String]) -> Option<usize> {
        if !self.candidates(parts).is_empty() {
            return Some(0);
        }
        self.outer.as_deref()?.level(parts).map(|level| level + 1)
    }
    fn merge(mut self, other: Scope) -> Result<Self> {
        if !self.relations.is_disjoint(&other.relations) {
            return Err(D::new(
                Code::InvalidName,
                -1,
                "FROM",
                "duplicate table alias",
            ));
        }
        self.columns.extend(other.columns);
        self.relations.extend(other.relations);
        for (key, column) in other.scalar_subqueries {
            if self.scalar_subqueries.insert(key, column).is_some() {
                return Err(D::new(
                    Code::AmbiguousName,
                    -1,
                    "scalar subquery",
                    "duplicate scalar-subquery occurrence",
                ));
            }
        }
        Ok(self)
    }
}
#[derive(Clone)]
struct Scalar {
    exact: Option<cugeo_geometry_plan::arithmetic::TypedLiteral>,
    id: ExprId,
    ty: ValueType,
    key: String,
    presentation: SqlPresentation,
}
#[derive(Clone)]
struct Target {
    node: pg::Node,
    name: String,
    bound: Option<Column>,
    source_location: i32,
}
#[derive(Clone)]
enum CteState {
    Pending,
    /// Aliases count lowering uses; source locations count distinct textual
    /// references within this resolved lexical binding.
    Ready {
        relation: RelationId,
        scope: Scope,
        references: usize,
        source_references: BTreeSet<i32>,
    },
}
struct CteBinding {
    location: i32,
    state: CteState,
}
struct Builder<'a> {
    catalog: &'a SqlCatalog,
    limits: &'a SqlLimits,
    schema: SchemaSnapshot,
    relations: Vec<Relation>,
    expressions: Vec<Expression>,
    sort_input_projects: Vec<RelationId>,
    field: u32,
    visits: usize,
    groups: BTreeMap<String, (FieldId, ValueType)>,
    aggregates: Vec<AggregateExpr>,
    aggregate_keys: BTreeMap<String, FieldId>,
    field_presentation: BTreeMap<FieldId, SqlPresentation>,
    parameter_presentation: BTreeMap<String, SqlPresentation>,
    /// Query-level CTE namespaces, innermost first during lookup. CTEs lower to
    /// their ordinary derived relation, shared by every reference, and never
    /// become a canonical operator.
    ctes: Vec<BTreeMap<String, CteBinding>>,
    /// Total CTE definitions in this statement, bounded by the existing SQL
    /// structural budget independently of normalized-plan expansion.
    cte_definitions: usize,
    /// The current SELECT's window specifications.
    windows: windows::WindowSpecs,
    deferred_ungrouped: Option<scalar::DeferredUngrouped>,
    /// While a FROM comma item binds: the scope of the items before it,
    /// which a LATERAL nested in that item may name but this dialect does
    /// not let it read (refused as unsupported, not as an unknown name).
    earlier_items: Option<Scope>,
    /// The scopes of the query levels enclosing the SELECT being bound,
    /// outermost first: the levels a correlated name resolves at. A
    /// subquery's own scope carries its enclosing level only while a
    /// correlated WHERE binds (`Scope::outer`).
    enclosing: Vec<Scope>,
}
impl Builder<'_> {
    fn visit(&mut self, depth: usize, n: &pg::Node) -> Result<()> {
        self.visits += 1;
        if self.visits > self.limits.ast_nodes || depth > self.limits.nesting {
            return Err(D::new(
                Code::LimitExceeded,
                location(n),
                "AST",
                "node/depth budget",
            ));
        }
        Ok(())
    }
    fn field(&mut self) -> FieldId {
        let id = FieldId(self.field);
        self.field += 1;
        id
    }
    fn rel(&mut self, kind: RelationKind) -> Result<RelationId> {
        self.reserve()?;
        let id = RelationId(self.relations.len() as u32);
        self.relations.push(Relation {
            literal_boundary: false,
            id,
            kind,
            presentation: Presentation::default(),
        });
        Ok(id)
    }
    fn reserve(&self) -> Result<()> {
        if self.expressions.len() + self.relations.len() + self.field as usize
            > self.limits.compiler.nodes
        {
            Err(D::new(
                Code::LimitExceeded,
                -1,
                "normalized",
                "expansion limit",
            ))
        } else {
            Ok(())
        }
    }
    fn expr_new(&mut self, kind: ExprKind, ty: ValueType, key: String, loc: i32) -> Result<Scalar> {
        self.reserve()?;
        let id = ExprId(self.expressions.len() as u32);
        let exact = match &kind {
            ExprKind::Literal { value, value_type } => {
                Some(cugeo_geometry_plan::arithmetic::TypedLiteral {
                    value: value.clone(),
                    value_type: value_type.clone(),
                })
            }
            _ => None,
        };
        self.expressions.push(Expression {
            id,
            kind,
            presentation: Presentation {
                source: Some(Source {
                    adapter: "spatial-sql/postgresql17".into(),
                    location: Location::Byte(loc),
                }),
                ..Default::default()
            },
        });
        Ok(Scalar {
            exact,
            id,
            presentation: self.presentation(&ty.data),
            ty,
            key,
        })
    }
    fn literal(&mut self, value: Literal, ty: ValueType, loc: i32) -> Result<Scalar> {
        let key = serde_json::to_string(&(&value, &ty.data)).expect("finite declaration");
        self.expr_new(
            ExprKind::Literal {
                value,
                value_type: ty.clone(),
            },
            ty,
            key,
            loc,
        )
    }
    /// A NULL of type `data`. Unconstrained numeric has no literal encoding
    /// (its values are per-row decimal text), so its NULL is the NULL
    /// Decimal(1,0) converted to numeric, which every route evaluates.
    fn null_of(&mut self, data: DataType, loc: i32) -> Result<Scalar> {
        if data == DataType::Numeric {
            let null = self.literal(Literal::Null, ValueType::decimal(1, 0, true), loc)?;
            let ty = ValueType::numeric(true);
            let mut value = self.call(
                cugeo_geometry_plan::catalog::Operation::ToNumeric.id(),
                vec![null],
                ty.clone(),
                loc,
            )?;
            value.exact = Some(cugeo_geometry_plan::arithmetic::TypedLiteral {
                value: Literal::Null,
                value_type: ty,
            });
            return Ok(value);
        }
        self.literal(
            Literal::Null,
            ValueType {
                data,
                nullable: true,
            },
            loc,
        )
    }
    fn field_ref(&mut self, id: FieldId, ty: ValueType, loc: i32) -> Result<Scalar> {
        let mut value = self.expr_new(
            ExprKind::Field {
                reference: FieldRef::Id { field: id },
            },
            ty,
            format!("field:{}", id.0),
            loc,
        )?;
        if let Some(presentation) = self.field_presentation.get(&id) {
            value.presentation = presentation.clone();
        }
        Ok(value)
    }
    fn call(&mut self, op: &str, args: Vec<Scalar>, ty: ValueType, loc: i32) -> Result<Scalar> {
        let presentation = (op == cugeo_geometry_plan::catalog::Operation::NullIf.id())
            .then(|| self.null_if_presentation(&args[0], &ty.data));
        let key = format!(
            "{op}({})",
            args.iter()
                .map(|a| a.key.as_str())
                .collect::<Vec<_>>()
                .join(",")
        );
        let mut result = self.expr_new(
            ExprKind::Call {
                operation: op.into(),
                arguments: args.iter().map(|a| a.id).collect(),
            },
            ty,
            key,
            loc,
        )?;
        if let Some(presentation) = presentation {
            result.presentation = presentation;
        }
        Ok(result)
    }
    fn bool_call(&mut self, op: &str, args: Vec<Scalar>, loc: i32) -> Result<Scalar> {
        if op != "core:is_null" && args.iter().any(|a| a.ty.data != DataType::Boolean) {
            return Err(D::new(
                Code::TypeMismatch,
                loc,
                op,
                "Boolean operand required",
            ));
        }
        let nullable = op != "core:is_null" && args.iter().any(|a| a.ty.nullable);
        self.call(op, args, ValueType::boolean(nullable), loc)
    }
}
fn prune_expressions(p: &mut NormalizedPlan) {
    let mut roots: Vec<ExprId> = p
        .relations
        .iter()
        .flat_map(|r| r.kind.expressions())
        .collect();
    let mut used = BTreeSet::new();
    while let Some(id) = roots.pop() {
        if used.insert(id) {
            if let ExprKind::Call { arguments, .. } = &p.expressions[id.0 as usize].kind {
                roots.extend(arguments);
            }
        }
    }
    p.expressions.retain(|e| used.contains(&e.id));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_catalog_digest_matches_serde_bytes() {
        for fields in [0, 1, 128] {
            let mut catalog = SqlCatalog::default();
            if fields != 0 {
                let columns: Vec<_> = (0..fields)
                    .map(|n| SqlColumnSchema::new(format!("field_{n}"), ValueType::text(true)))
                    .collect();
                let keys = columns
                    .iter()
                    .enumerate()
                    .map(|(n, c)| {
                        (
                            c.name.clone(),
                            SqlTypeKey::new(
                                "pg_catalog",
                                if n % 2 == 0 { "text" } else { "varchar" },
                            ),
                        )
                    })
                    .collect();
                catalog
                    .register_relations([SqlRelationSchema::new(
                        "public", "declared", "input", "rows", columns, keys,
                    )])
                    .unwrap();
            }
            catalog.parameters.insert(65535, ValueType::text(true));
            catalog
                .parameter_types
                .insert(65535, SqlTypeKey::new("pg_catalog", "varchar"));
            for padding in [0, 1, 8191, 8192, 8193, 20000] {
                catalog.version = format!("\"\\\n雪{}", "x".repeat(padding));
                let bytes = serde_json::to_vec(&catalog).unwrap();
                let expected: [u8; 32] = Sha256::digest(&bytes).into();
                let mut emitted = Vec::new();
                bounded_json_to(&catalog, bytes.len(), &mut emitted).unwrap();
                assert_eq!(emitted, bytes);
                assert_eq!(bounded_json_hash(&catalog, bytes.len()).unwrap(), expected);
                assert_eq!(metadata_hash(&catalog), expected);
                bounded_json(&catalog, bytes.len()).unwrap();
                assert_eq!(
                    bounded_json_hash(&catalog, bytes.len() - 1)
                        .unwrap_err()
                        .code,
                    Code::LimitExceeded
                );
                assert_eq!(
                    bounded_json(&catalog, bytes.len() - 1).unwrap_err().code,
                    Code::LimitExceeded
                );
            }
        }
    }

    #[test]
    fn serialized_metadata_errors_keep_the_limit_class() {
        struct Invalid;
        impl Serialize for Invalid {
            fn serialize<S: serde::Serializer>(
                &self,
                _: S,
            ) -> std::result::Result<S::Ok, S::Error> {
                Err(serde::ser::Error::custom("invalid metadata"))
            }
        }
        assert_eq!(
            bounded_json(&Invalid, usize::MAX).unwrap_err().code,
            Code::LimitExceeded
        );
        assert_eq!(
            bounded_json_hash(&Invalid, usize::MAX).unwrap_err().code,
            Code::LimitExceeded
        );
    }
}

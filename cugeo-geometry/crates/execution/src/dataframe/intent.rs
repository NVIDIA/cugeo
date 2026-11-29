// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{DataFrameError as E, GroupingOption, Result, UnsupportedAggregate};
use crate::source::FileSource;
use cugeo_geometry_plan::CompilerLimits;
use std::{
    collections::HashSet,
    hash::{Hash, Hasher},
    sync::Arc,
};

macro_rules! identity {
    ($name:ident) => {
        #[derive(Clone)]
        pub struct $name(Arc<()>);
        impl std::fmt::Debug for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.debug_tuple(stringify!($name))
                    .field(&Arc::as_ptr(&self.0))
                    .finish()
            }
        }
        impl $name {
            fn fresh() -> Self {
                Self(Arc::new(()))
            }
        }
        impl PartialEq for $name {
            fn eq(&self, other: &Self) -> bool {
                Arc::ptr_eq(&self.0, &other.0)
            }
        }
        impl Eq for $name {}
        impl Hash for $name {
            fn hash<H: Hasher>(&self, state: &mut H) {
                Arc::as_ptr(&self.0).hash(state);
            }
        }
    };
}
// Tokens keep identities alive without retaining a relation or its dependencies.
identity!(SourceKey);
identity!(ScopeId);

/// An unresolved file or registered-table request. Registrations have no file
/// locator; the submitting frontend retains and acquires their release slots.
#[derive(Clone, Debug)]
pub enum SourceDescriptor {
    File(FileSource),
    Registered,
}

/// An opaque source identity and its unresolved, owned description.
/// Clones keep the same key; constructing another source always creates a key,
/// even for the same path. Reader options are retained without discovery.
#[derive(Clone, Debug)]
pub struct Source {
    key: SourceKey,
    descriptor: Arc<SourceDescriptor>,
    cost: Cost,
}
impl Source {
    /// # Errors
    /// Returns `LimitExceeded` if construction cost exceeds default compiler limits.
    pub fn new(descriptor: &FileSource) -> Result<Self> {
        let limits = CompilerLimits::default();
        let mut cost = Cost::leaf(descriptor.path.as_os_str().len());
        cost.add_payload(descriptor.format.as_ref().map_or(0, String::len))?;
        let mut stack = vec![];
        for (key, value) in &descriptor.options {
            cost.add_payload(key.len())?;
            stack.push((value, 2));
            cost.nodes = add(cost.nodes, 1, limits.nodes, "nodes")?;
        }
        while let Some((value, depth)) = stack.pop() {
            if depth > limits.depth {
                return Err(E::LimitExceeded("depth"));
            }
            cost.depth = cost.depth.max(depth);
            match value {
                serde_json::Value::String(s) => cost.add_payload(s.len())?,
                serde_json::Value::Array(values) => {
                    cost.nodes = add(cost.nodes, values.len(), limits.nodes, "nodes")?;
                    stack.extend(values.iter().map(|v| (v, depth + 1)));
                }
                serde_json::Value::Object(values) => {
                    cost.nodes = add(cost.nodes, values.len(), limits.nodes, "nodes")?;
                    for (key, value) in values {
                        cost.add_payload(key.len())?;
                        stack.push((value, depth + 1));
                    }
                }
                _ => cost.add_payload(32)?,
            }
        }
        cost.check(&limits)?;
        Ok(Self {
            key: SourceKey::fresh(),
            descriptor: Arc::new(SourceDescriptor::File(descriptor.clone())),
            cost,
        })
    }
    pub fn registered() -> Self {
        Self {
            key: SourceKey::fresh(),
            descriptor: Arc::new(SourceDescriptor::Registered),
            cost: Cost::leaf(0),
        }
    }
    pub fn key(&self) -> &SourceKey {
        &self.key
    }
    pub fn descriptor(&self) -> &SourceDescriptor {
        &self.descriptor
    }
    /// A fresh read occurrence. Reuse the returned handle to preserve scope.
    ///
    /// # Errors
    /// Returns `LimitExceeded` if construction cost exceeds default compiler limits.
    pub fn read(&self) -> Result<LazyFrame> {
        let cost = Cost::parent(&[self.cost], 0, 0)?;
        Ok(LazyFrame(Arc::new(Relation {
            scope: ScopeId::fresh(),
            kind: Kind::Read(self.clone()),
            cost,
        })))
    }
}

/// Owned immutable relation intent. Dependency depth and conservative retained
/// nodes, fields and payload are checked before each dependency clone,
/// using default compiler limits. Input ancestry is counted once per projection;
/// column slots charge their local storage. Dependency destruction has bounded
/// depth. Debug formats the scope identity.
#[derive(Clone)]
pub struct LazyFrame(pub(super) Arc<Relation>);
#[derive(Debug)]
pub(super) struct Relation {
    pub scope: ScopeId,
    pub kind: Kind,
    pub cost: Cost,
}
#[derive(Debug)]
pub(super) enum Kind {
    Read(Source),
    Join {
        left: LazyFrame,
        right: LazyFrame,
        options: super::JoinOptions,
    },
    Project {
        input: LazyFrame,
        columns: Vec<ColumnExpr>,
    },
    Aggregate {
        input: LazyFrame,
        keys: Vec<Arc<str>>,
        counts: Vec<(Arc<str>, Option<Arc<str>>)>,
    },
    Filter {
        input: LazyFrame,
        condition: ColumnExpr,
    },
    SetGeometry {
        input: LazyFrame,
        name: Arc<str>,
    },
}

/// One bounded field/literal/call expression, with retained field dependencies.
#[derive(Clone)]
pub struct ColumnExpr {
    pub(super) kind: Arc<Expression>,
    pub(super) alias: Option<Arc<str>>,
}
#[derive(Debug)]
pub(super) enum Expression {
    Field(Field),
    Literal(Option<cugeo_geometry_plan::arithmetic::OperandRecipe>),
    Call(cugeo_geometry_plan::catalog::Operation, Vec<ColumnExpr>),
}
#[derive(Debug)]
pub(super) struct Field {
    pub relation: LazyFrame,
    pub name: Arc<str>,
    pub active: bool,
}
impl Field {
    pub fn scope(&self) -> &ScopeId {
        self.relation.scope()
    }
}
impl std::fmt::Debug for LazyFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("LazyFrame").field(self.scope()).finish()
    }
}
impl std::fmt::Debug for ColumnExpr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.kind.as_ref() {
            Expression::Field(field) => f.debug_tuple("ColumnExpr").field(field).finish(),
            Expression::Literal(_) => f.write_str("ColumnExpr(<literal>)"),
            Expression::Call(operation, _) => f.debug_tuple("ColumnExpr").field(operation).finish(),
        }
    }
}
/// A deferred keyed group retaining its input. Counts have keys first and preserve
/// request order and duplicate labels; group order is unspecified.
#[derive(Clone, Debug)]
pub struct LazyGrouped {
    input: LazyFrame,
    keys: Vec<Arc<str>>,
    cost: Cost,
}
impl LazyGrouped {
    /// Named non-NULL counts. Recognized unexposed aggregates are capability
    /// refusals; unknown names and empty requests are invalid call shapes.
    ///
    /// # Errors
    /// Returns `EmptyAggregates`, `UnknownAggregate`, `UnsupportedAggregate` or
    /// construction-limit errors. Labels are resolved during compilation.
    pub fn agg(&self, named: &[(&str, (&str, &str))]) -> Result<LazyFrame> {
        if named.is_empty() {
            return Err(E::EmptyAggregates);
        }
        Cost::parent(&[self.cost], 0, named.len())?;
        let mut unsupported = None;
        for (_, (_, aggregate)) in named {
            let recognized = match *aggregate {
                "count" => continue,
                "sum" => UnsupportedAggregate::Sum,
                "mean" => UnsupportedAggregate::Mean,
                "min" => UnsupportedAggregate::Min,
                "max" => UnsupportedAggregate::Max,
                other => return Err(E::UnknownAggregate(other.into())),
            };
            unsupported.get_or_insert(recognized);
        }
        if let Some(aggregate) = unsupported {
            return Err(E::UnsupportedAggregate(aggregate));
        }
        self.aggregate(
            &named
                .iter()
                .map(|(name, (column, _))| (*name, Some(*column)))
                .collect::<Vec<_>>(),
        )
    }
    /// Count every input occurrence, including duplicates and NULL values.
    ///
    /// # Errors
    /// Returns `LimitExceeded` if construction cost exceeds default compiler limits.
    pub fn size(&self, name: &str) -> Result<LazyFrame> {
        self.aggregate(&[(name, None)])
    }
    fn aggregate(&self, counts: &[(&str, Option<&str>)]) -> Result<LazyFrame> {
        let mut cost = Cost::parent(&[self.cost], 0, counts.len())?;
        for (name, column) in counts {
            cost.add_payload(name.len())?;
            cost.add_payload(column.map_or(0, str::len))?;
        }
        Ok(LazyFrame(Arc::new(Relation {
            scope: ScopeId::fresh(),
            kind: Kind::Aggregate {
                input: self.input.clone(),
                keys: self.keys.clone(),
                counts: counts
                    .iter()
                    .map(|(n, c)| ((*n).into(), c.map(Into::into)))
                    .collect(),
            },
            cost,
        })))
    }
}
impl LazyFrame {
    /// Record nonempty exact key labels without discovery. Only false options
    /// retain NULL tuples, request no sort and expose ordinary key columns.
    ///
    /// # Errors
    /// Returns `EmptyGroupingKeys`, `UnsupportedGroupingOption` for an enabled
    /// option, or construction-limit errors.
    pub fn groupby(
        &self,
        keys: &[&str],
        dropna: bool,
        sort: bool,
        as_index: bool,
    ) -> Result<LazyGrouped> {
        if keys.is_empty() {
            return Err(E::EmptyGroupingKeys);
        }
        for (enabled, option) in [
            (dropna, GroupingOption::DropNa),
            (sort, GroupingOption::Sort),
            (as_index, GroupingOption::AsIndex),
        ] {
            if enabled {
                return Err(E::UnsupportedGroupingOption(option));
            }
        }
        let mut cost = Cost::parent(&[self.0.cost], 0, keys.len())?;
        for key in keys {
            cost.add_payload(key.len())?;
        }
        Ok(LazyGrouped {
            input: self.clone(),
            keys: keys.iter().map(|key| (*key).into()).collect(),
            cost,
        })
    }
    pub fn scope(&self) -> &ScopeId {
        &self.0.scope
    }
    /// Record an exact output label. Missing/ambiguous labels fail at compile.
    ///
    /// # Errors
    /// Returns `LimitExceeded` if construction cost exceeds default compiler limits.
    pub fn column(&self, name: &str) -> Result<ColumnExpr> {
        Cost::parent(&[self.0.cost], name.len(), 0)?;
        Ok(ColumnExpr {
            kind: Arc::new(Expression::Field(Field {
                relation: self.clone(),
                name: name.into(),
                active: false,
            })),
            alias: None,
        })
    }
    /// Select a logical geometry slot lazily, replacing source Binary with a
    /// canonical WKB decode at binding. The input frame remains unchanged.
    ///
    /// # Errors
    /// Returns `LimitExceeded` if construction cost exceeds default compiler limits.
    pub fn set_geometry(&self, name: &str) -> Result<Self> {
        let cost = Cost::parent(&[self.0.cost], name.len(), 0)?;
        Ok(Self(Arc::new(Relation {
            scope: ScopeId::fresh(),
            kind: Kind::SetGeometry {
                input: self.clone(),
                name: name.into(),
            },
            cost,
        })))
    }
    /// Reference the active logical slot. Missing or ambiguous selection fails
    /// during compilation, after projection lineage has resolved.
    ///
    /// # Errors
    /// This constructor returns `Ok`; missing or ambiguous active geometry is
    /// reported during compilation.
    pub fn geometry(&self) -> Result<ColumnExpr> {
        Ok(ColumnExpr {
            kind: Arc::new(Expression::Field(Field {
                relation: self.clone(),
                name: "geometry".into(),
                active: true,
            })),
            alias: None,
        })
    }
    /// Ordered projection; aliases and duplicate slots/labels are preserved.
    /// Saved references cross projections only through retained-field lineage.
    ///
    /// # Errors
    /// Returns `LimitExceeded` if construction cost exceeds default compiler limits.
    pub fn select(&self, columns: &[ColumnExpr]) -> Result<Self> {
        let mut cost = Cost::parent(&[self.0.cost], 0, columns.len())?;
        for column in columns {
            cost.retain(column.cost(Some(self))?)?;
        }
        Ok(Self(Arc::new(Relation {
            scope: ScopeId::fresh(),
            kind: Kind::Project {
                input: self.clone(),
                columns: columns.to_vec(),
            },
            cost,
        })))
    }
    /// Keep only TRUE; scalar predicates broadcast in this input's row domain.
    ///
    /// # Errors
    /// Returns `LimitExceeded` if construction cost exceeds default compiler limits.
    pub fn filter(&self, condition: &ColumnExpr) -> Result<Self> {
        let cost = Cost::parent(&[self.0.cost, condition.cost(Some(self))?], 0, 0)?;
        Ok(Self(Arc::new(Relation {
            scope: ScopeId::fresh(),
            kind: Kind::Filter {
                input: self.clone(),
                condition: condition.clone(),
            },
            cost,
        })))
    }
    pub(super) fn contains_scope(&self, scope: &ScopeId) -> bool {
        let mut stack = vec![self];
        let mut seen = HashSet::new();
        while let Some(current) = stack.pop() {
            if !seen.insert(current.scope()) {
                continue;
            }
            if current.scope() == scope {
                return true;
            }
            match &current.0.kind {
                Kind::Read(_) => {}
                Kind::Project { input, .. }
                | Kind::Filter { input, .. }
                | Kind::SetGeometry { input, .. }
                | Kind::Aggregate { input, .. } => stack.push(input),
                Kind::Join { left, right, .. } => stack.extend([right, left]),
            }
        }
        false
    }
}
impl LazyFrame {
    /// # Errors
    /// Returns `LimitExceeded` if construction cost exceeds default compiler limits.
    pub fn sjoin(&self, right: &Self, options: &super::JoinOptions) -> Result<Self> {
        let mut cost = Cost::leaf(options.lsuffix.len() + options.rsuffix.len());
        cost.depth = self.0.cost.depth.max(right.0.cost.depth) + 1;
        let mut stack = vec![self, right];
        let mut seen = HashSet::new();
        while let Some(frame) = stack.pop() {
            if !seen.insert(frame.scope()) {
                continue;
            }
            let (nodes, fields, payload) = match &frame.0.kind {
                Kind::Read(source) => (1 + source.cost.nodes, 0, source.cost.payload),
                Kind::SetGeometry { input, name } => {
                    stack.push(input);
                    (1, 0, name.len())
                }
                Kind::Project { input, columns } => {
                    stack.push(input);
                    let mut payload = 0;
                    let mut nodes = 1;
                    for column in columns {
                        for field in column.fields() {
                            stack.push(&field.relation);
                        }
                        let local = column.cost(Some(frame))?;
                        payload = add(
                            payload,
                            local.payload,
                            CompilerLimits::default().payload_bytes,
                            "payload",
                        )?;
                        nodes = add(nodes, local.nodes, CompilerLimits::default().nodes, "nodes")?;
                    }
                    (nodes, columns.len(), payload)
                }
                Kind::Filter { input, condition } => {
                    stack.push(input);
                    for field in condition.fields() {
                        stack.push(&field.relation);
                    }
                    let local = condition.cost(Some(frame))?;
                    (1 + local.nodes, 0, local.payload)
                }
                Kind::Aggregate {
                    input,
                    keys,
                    counts,
                } => {
                    stack.push(input);
                    let payload = keys
                        .iter()
                        .map(|s| s.len())
                        .chain(
                            counts
                                .iter()
                                .map(|(n, c)| n.len() + c.as_ref().map_or(0, |c| c.len())),
                        )
                        .sum();
                    (3, keys.len() + counts.len(), payload)
                }
                Kind::Join {
                    left,
                    right,
                    options,
                } => {
                    stack.extend([right, left]);
                    (1, 0, options.lsuffix.len() + options.rsuffix.len())
                }
            };
            let limits = CompilerLimits::default();
            cost.nodes = add(cost.nodes, nodes, limits.nodes, "nodes")?;
            cost.fields = add(cost.fields, fields, limits.fields, "fields")?;
            cost.add_payload(payload)?;
        }
        cost.check(&CompilerLimits::default())?;
        Ok(Self(Arc::new(Relation {
            scope: ScopeId::fresh(),
            kind: Kind::Join {
                left: self.clone(),
                right: right.clone(),
                options: options.clone(),
            },
            cost,
        })))
    }
}
#[derive(Clone, Copy, Debug)]
pub(super) struct Cost {
    pub(super) nodes: usize,
    pub(super) fields: usize,
    pub(super) payload: usize,
    pub(super) depth: usize,
}
impl Cost {
    pub(super) fn leaf(payload: usize) -> Self {
        Self {
            nodes: 1,
            fields: 0,
            payload,
            depth: 1,
        }
    }
    pub(super) fn add_payload(&mut self, payload: usize) -> Result<()> {
        self.payload = add(
            self.payload,
            payload,
            CompilerLimits::default().payload_bytes,
            "payload",
        )?;
        Ok(())
    }
    pub(super) fn parent(dependencies: &[Self], payload: usize, fields: usize) -> Result<Self> {
        let mut cost = Self {
            fields,
            ..Self::leaf(payload)
        };
        cost.check(&CompilerLimits::default())?;
        for dependency in dependencies {
            cost.retain(*dependency)?;
        }
        Ok(cost)
    }
    pub(super) fn retain(&mut self, dependency: Self) -> Result<()> {
        let limits = CompilerLimits::default();
        self.nodes = add(self.nodes, dependency.nodes, limits.nodes, "nodes")?;
        self.fields = add(self.fields, dependency.fields, limits.fields, "fields")?;
        self.add_payload(dependency.payload)?;
        self.depth = self.depth.max(dependency.depth + 1);
        self.check(&limits)
    }
    pub fn check(&self, limits: &CompilerLimits) -> Result<()> {
        for (value, maximum, name) in [
            (self.nodes, limits.nodes, "nodes"),
            (self.fields, limits.fields, "fields"),
            (self.payload, limits.payload_bytes, "payload"),
            (self.depth, limits.depth, "depth"),
        ] {
            if value > maximum {
                return Err(E::LimitExceeded(name));
            }
        }
        Ok(())
    }
}
pub(super) fn add(a: usize, b: usize, max: usize, name: &'static str) -> Result<usize> {
    a.checked_add(b)
        .filter(|n| *n <= max)
        .ok_or(E::LimitExceeded(name))
}

/// Distinct sources reachable from this root, before declarations exist, in
/// stable first-use order (input before projected columns, left to right).
/// Equality is source-key equality, never path, label or locator equality.
/// A sibling-scoped reference fails before any source requests are returned.
///
/// # Errors
/// Returns `SiblingReference` for sibling-scoped fields or `LimitExceeded`
/// for traversal bounds.
pub fn reachable_sources(root: &LazyFrame) -> Result<Vec<Source>> {
    let mut sources = vec![];
    let mut seen = HashSet::new();
    for relation in walk(root, &CompilerLimits::default())? {
        if let Kind::Read(source) = &relation.0.kind {
            if seen.insert(source.key.clone()) {
                sources.push(source.clone());
            }
        }
    }
    Ok(sources)
}

pub(super) fn walk(root: &LazyFrame, limits: &CompilerLimits) -> Result<Vec<LazyFrame>> {
    root.0.cost.check(limits)?;
    let mut stack = vec![(root, false)];
    let mut seen = HashSet::new();
    let mut order = vec![];
    while let Some((relation, expanded)) = stack.pop() {
        if expanded {
            order.push(relation.clone());
            continue;
        }
        if !seen.insert(relation.scope().clone()) {
            continue;
        }
        stack.push((relation, true));
        if let Kind::Project { input, columns } = &relation.0.kind {
            for column in columns {
                check_scope(input, column)?;
            }
            stack.push((input, false));
        } else if let Kind::Filter { input, condition } = &relation.0.kind {
            check_scope(input, condition)?;
            stack.push((input, false));
        } else if let Kind::Join { left, right, .. } = &relation.0.kind {
            stack.push((right, false));
            stack.push((left, false));
        } else if let Kind::SetGeometry { input, .. } | Kind::Aggregate { input, .. } =
            &relation.0.kind
        {
            stack.push((input, false));
        }
    }
    Ok(order)
}

fn check_scope(input: &LazyFrame, column: &ColumnExpr) -> Result<()> {
    for field in column.fields() {
        if !input.contains_scope(field.scope()) {
            return Err(E::SiblingReference {
                scope: input.scope().clone(),
                defining: field.scope().clone(),
                name: field.name.to_string(),
            });
        }
    }
    Ok(())
}

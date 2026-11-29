// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod scalars;
use super::{
    intent::{walk, Expression, Field, Kind},
    AssignmentError, ColumnExpr, DataFrameError as E, LazyFrame, Result, ScopeId, SourceKey,
};
use crate::{
    data::InputId,
    engine::{json_bytes, EngineBuilder, EngineCount, EngineError, ExprHandle, RelationHandle},
    source::FileRelation,
};
use cugeo_geometry_plan::{
    catalog::Operation, BindingOutcome, CompilerLimits, DataType, FieldId, InputSchema,
    SchemaSnapshot, SemanticEnvironment,
};
use std::collections::{HashMap, HashSet};

/// One request's explicit mapping from source identity to neutral declaration
/// identity, row domain and physical locator. The caller retains this table;
/// the compiler reads the declaration name, never the physical locator.
#[derive(Clone, Debug)]
pub struct SourceAssignment {
    pub source: SourceKey,
    pub input: InputId,
    pub row_domain: String,
    pub locator: FileRelation,
}

/// Complete real binder outcome, reachable declarations and supplied environment.
/// No builder handle survives compilation. Non-bound outcomes remain unchanged.
#[derive(Clone, Debug)]
pub struct Compilation<'a> {
    pub outcome: BindingOutcome,
    pub declarations: SchemaSnapshot,
    pub environment: &'a SemanticEnvironment,
}

/// Resolve reachable intent against this request's assignments and declarations.
/// Each call starts fresh, including after failure. Extra assignments and input
/// declarations are ignored. Construction bounds also apply during compilation;
/// stricter supplied limits can reject before builder emission or in the binder.
///
/// # Errors
/// Returns intent/assignment errors for missing or conflicting declarations,
/// invalid scopes/lineage, unsupported forms or compiler limits. Canonical binder
/// refusals are retained in the compilation outcome.
pub fn compile<'a>(
    root: &LazyFrame,
    assignments: &[SourceAssignment],
    schema: &SchemaSnapshot,
    environment: &'a SemanticEnvironment,
    limits: &CompilerLimits,
) -> Result<Compilation<'a>> {
    let order = walk(root, limits)?;
    let mut declarations = vec![];
    let mut field_slots = 0usize;
    let mut sources = HashMap::new();
    let mut inputs = HashSet::new();
    let mut locators = HashSet::new();
    for relation in &order {
        let Kind::Read(source) = &relation.0.kind else {
            continue;
        };
        if sources.contains_key(source.key()) {
            continue;
        }
        let error = |cause| E::Assignment {
            source: source.key().clone(),
            cause,
        };
        let mut matches = assignments.iter().filter(|a| &a.source == source.key());
        let assignment = matches
            .next()
            .ok_or_else(|| error(AssignmentError::Missing))?;
        if matches.next().is_some() {
            return Err(error(AssignmentError::Duplicate));
        }
        if !inputs.insert(&assignment.input) {
            return Err(error(AssignmentError::ConflictingInput));
        }
        if !locators.insert(&assignment.locator) {
            return Err(error(AssignmentError::ConflictingLocator));
        }
        let mut matches = schema
            .inputs
            .iter()
            .filter(|s| s.name == assignment.input.as_str());
        let declaration = matches
            .next()
            .ok_or_else(|| error(AssignmentError::MissingDeclaration))?;
        if matches.next().is_some() {
            return Err(error(AssignmentError::AmbiguousDeclaration));
        }
        if assignment.row_domain.is_empty() || assignment.row_domain != declaration.row_domain {
            return Err(error(AssignmentError::RowDomain));
        }
        field_slots = field_slots
            .checked_add(declaration.fields.len())
            .filter(|n| *n <= limits.fields)
            .ok_or(E::LimitExceeded("fields"))?;
        declarations.push(declaration);
        sources.insert(source.key().clone(), declaration);
    }
    // Count the reachable snapshot before cloning metadata. Unused declaration
    // payloads must neither consume this budget nor enter the bound carrier.
    json_bytes(
        &(
            &schema.version,
            &declarations,
            &schema.parameters,
            &schema.pairing_relations,
        ),
        limits.payload_bytes,
    )
    .map_err(|error| match error {
        EngineError::LimitExceeded("payload") => E::LimitExceeded("payload"),
        other => E::Engine(other),
    })?;
    let declarations = SchemaSnapshot {
        version: schema.version.clone(),
        inputs: declarations.into_iter().cloned().collect(),
        parameters: schema.parameters.clone(),
        pairing_relations: schema.pairing_relations.clone(),
    };
    let mut builder = EngineBuilder::new(&declarations, environment, limits);
    let mut lowered: HashMap<ScopeId, Lowered> = HashMap::new();
    macro_rules! expression {
        ($column:expr, $input:expr, $types:expr) => {
            match scalars::expression($column, $input, &lowered, &mut builder, $types) {
                Ok(expression) => expression,
                Err(scalars::Failure::Intent(error)) => return Err(error),
                Err(scalars::Failure::Binding(outcome)) => {
                    return Ok(Compilation {
                        outcome,
                        declarations,
                        environment,
                    })
                }
            }
        };
    }
    for relation in &order {
        let mut scalar_types = None;
        let result = match &relation.0.kind {
            Kind::Join {
                left,
                right,
                options,
            } => join(&mut builder, left, right, options, &lowered)?,
            Kind::Read(source) => {
                let declaration = sources[source.key()];
                let handle = builder.read(&declaration.name)?;
                Lowered::read(handle, declaration)
            }
            Kind::Project { input, columns } => {
                let input_lowered = &lowered[input.scope()];
                let mut expressions = Vec::with_capacity(columns.len());
                let mut parents = Vec::with_capacity(columns.len());
                let mut names = Vec::with_capacity(columns.len());
                for column in columns {
                    let parent = match column.kind.as_ref() {
                        Expression::Field(field) => Some(resolve(field, input.scope(), &lowered)?),
                        _ => None,
                    };
                    expressions.push(match parent {
                        Some(ordinal) => input_lowered.field(&mut builder, ordinal)?,
                        None => expression!(column, input, &mut scalar_types),
                    });
                    parents.push(parent);
                    let name =
                        column
                            .alias
                            .as_deref()
                            .unwrap_or_else(|| match column.kind.as_ref() {
                                Expression::Field(field) if field.active => {
                                    &lowered[field.scope()].names
                                        [resolve_origin(field, &lowered).expect("resolved field")]
                                }
                                Expression::Field(field) => &field.name,
                                _ => "expression",
                            });
                    names.push(name.to_owned());
                }
                project(
                    &mut builder,
                    input,
                    input_lowered,
                    expressions,
                    names,
                    parents,
                )?
            }
            Kind::Filter { input, condition } => {
                let predicate = expression!(condition, input, &mut scalar_types);
                let parent = &lowered[input.scope()];
                Lowered {
                    handle: builder.filter(&parent.handle, &predicate)?,
                    names: parent.names.clone(),
                    inputs: vec![input.scope().clone()],
                    parents: (0..parent.names.len()).map(|i| Some((0, i))).collect(),
                    sources: None,
                    source_lineage: parent.source_lineage.clone(),
                    active: parent.active.clone(),
                }
            }
            Kind::Aggregate {
                input,
                keys,
                counts,
            } => {
                let parent = &lowered[input.scope()];
                let mut key_exprs = vec![];
                for name in keys {
                    let ordinal = resolve_label(input, name, &lowered)?;
                    key_exprs.push(parent.field(&mut builder, ordinal)?);
                }
                let mut count_exprs = vec![];
                for (_, column) in counts {
                    count_exprs.push(match column {
                        Some(name) => {
                            let ordinal = resolve_label(input, name, &lowered)?;
                            Some(parent.field(&mut builder, ordinal)?)
                        }
                        None => None,
                    });
                }
                let keys = keys
                    .iter()
                    .zip(&key_exprs)
                    .map(|(n, e)| (n.as_ref(), e))
                    .collect::<Vec<_>>();
                let counts = counts
                    .iter()
                    .zip(&count_exprs)
                    .map(|((n, _), e)| {
                        (
                            n.as_ref(),
                            e.as_ref().map_or(EngineCount::Rows, EngineCount::Valid),
                        )
                    })
                    .collect::<Vec<_>>();
                let names = keys
                    .iter()
                    .map(|(n, _)| (*n).to_owned())
                    .chain(counts.iter().map(|(n, _)| (*n).to_owned()))
                    .collect::<Vec<_>>();
                let handle = builder.aggregate(&parent.handle, &keys, &counts)?;
                Lowered {
                    handle,
                    inputs: vec![input.scope().clone()],
                    parents: vec![None; names.len()],
                    sources: None,
                    source_lineage: vec![false; names.len()],
                    active: vec![],
                    names,
                }
            }
            Kind::SetGeometry { input, name } => {
                let input_lowered = &lowered[input.scope()];
                let selected = resolve_label(input, name, &lowered)?;
                let outcome = builder.inspect(&input_lowered.handle)?;
                let BindingOutcome::Bound { plan, .. } = outcome else {
                    return Ok(Compilation {
                        outcome,
                        declarations,
                        environment,
                    });
                };
                let mut expressions = vec![];
                let mut parents = vec![];
                for (ordinal, field) in plan.graph().result.fields.iter().enumerate() {
                    let mut expression = input_lowered.field(&mut builder, ordinal)?;
                    let decode = ordinal == selected
                        && !matches!(field.value_type.data, DataType::Geometry(_));
                    if decode {
                        if field.value_type.data == DataType::Binary
                            && !input_lowered.source_lineage[ordinal]
                        {
                            return Err(E::UnsupportedGeometryLineage {
                                scope: input.scope().clone(),
                                name: name.to_string(),
                            });
                        }
                        expression = builder.call(Operation::GeomFromWkb, &[&expression])?;
                    }
                    expressions.push(expression);
                    parents.push((!decode).then_some(ordinal));
                }
                let mut result = project(
                    &mut builder,
                    input,
                    input_lowered,
                    expressions,
                    input_lowered.names.clone(),
                    parents,
                )?;
                result.active = vec![selected];
                result
            }
        };
        lowered.insert(relation.scope().clone(), result);
    }
    let outcome = builder.inspect(&lowered[root.scope()].handle)?;
    Ok(Compilation {
        outcome,
        declarations,
        environment,
    })
}

struct Lowered {
    handle: RelationHandle,
    names: Vec<String>,
    inputs: Vec<ScopeId>,
    parents: Vec<Option<(usize, usize)>>,
    sources: Option<Vec<FieldId>>,
    source_lineage: Vec<bool>,
    active: Vec<usize>,
}
impl Lowered {
    fn read(handle: RelationHandle, declaration: &InputSchema) -> Self {
        Self {
            handle,
            names: declaration.fields.iter().map(|f| f.name.clone()).collect(),
            inputs: vec![],
            parents: vec![],
            sources: Some(declaration.fields.iter().map(|f| f.id).collect()),
            source_lineage: vec![true; declaration.fields.len()],
            active: vec![],
        }
    }
    fn field(&self, builder: &mut EngineBuilder<'_>, ordinal: usize) -> Result<ExprHandle> {
        let field = match &self.sources {
            Some(fields) => builder.source_field(&self.handle, fields[ordinal])?,
            None => builder.output_field(&self.handle, ordinal)?,
        };
        Ok(builder.field(&field)?)
    }
}
fn project(
    builder: &mut EngineBuilder<'_>,
    input: &LazyFrame,
    lowered: &Lowered,
    expressions: Vec<ExprHandle>,
    names: Vec<String>,
    parents: Vec<Option<usize>>,
) -> Result<Lowered> {
    let named = names
        .iter()
        .zip(&expressions)
        .map(|(n, e)| (n.as_str(), e))
        .collect::<Vec<_>>();
    let handle = builder.project(&lowered.handle, &named)?;
    Ok(Lowered {
        handle,
        source_lineage: parents
            .iter()
            .map(|p| p.is_some_and(|p| lowered.source_lineage[p]))
            .collect(),
        active: parents
            .iter()
            .enumerate()
            .filter_map(|(i, p)| p.filter(|p| lowered.active.contains(p)).map(|_| i))
            .collect(),
        names,
        inputs: vec![input.scope().clone()],
        parents: parents
            .into_iter()
            .map(|p| p.map(|ordinal| (0, ordinal)))
            .collect(),
        sources: None,
    })
}
fn resolve_origin(column: &Field, lowered: &HashMap<ScopeId, Lowered>) -> Result<usize> {
    let origin = &lowered[column.scope()];
    if column.active {
        return match origin.active.as_slice() {
            [ordinal] => Ok(*ordinal),
            [] => Err(E::MissingGeometry {
                scope: column.scope().clone(),
            }),
            _ => Err(E::AmbiguousGeometry {
                scope: column.scope().clone(),
            }),
        };
    }
    let mut matches = origin
        .names
        .iter()
        .enumerate()
        .filter(|(_, n)| n.as_str() == column.name.as_ref());
    let (ordinal, _) = matches.next().ok_or_else(|| E::MissingName {
        scope: column.scope().clone(),
        name: column.name.to_string(),
    })?;
    if matches.next().is_some() {
        return Err(E::AmbiguousName {
            scope: column.scope().clone(),
            name: column.name.to_string(),
        });
    }
    Ok(ordinal)
}
fn resolve(column: &Field, scope: &ScopeId, lowered: &HashMap<ScopeId, Lowered>) -> Result<usize> {
    let defining = column.scope();
    let origin_ordinal = resolve_origin(column, lowered)?;
    let reference = |kind: u8| {
        let (scope, defining, name) = (scope.clone(), defining.clone(), column.name.to_string());
        match kind {
            0 => E::SiblingReference {
                scope,
                defining,
                name,
            },
            1 => E::DroppedReference {
                scope,
                defining,
                name,
            },
            _ => E::AmbiguousReference {
                scope,
                defining,
                name,
            },
        }
    };
    let mut stack = vec![(scope, false)];
    let mut seen = HashSet::new();
    let mut candidates: HashMap<&ScopeId, HashSet<usize>> = HashMap::new();
    while let Some((current, expanded)) = stack.pop() {
        if current == defining {
            candidates.insert(current, HashSet::from([origin_ordinal]));
        } else if expanded {
            let relation = &lowered[current];
            let retained = relation
                .parents
                .iter()
                .enumerate()
                .filter_map(|(i, parent)| {
                    let (side, ordinal) = parent.as_ref()?;
                    candidates[&relation.inputs[*side]]
                        .contains(ordinal)
                        .then_some(i)
                })
                .collect();
            candidates.insert(current, retained);
        } else if seen.insert(current) {
            stack.push((current, true));
            stack.extend(lowered[current].inputs.iter().map(|input| (input, false)));
        }
    }
    if !candidates.contains_key(defining) {
        return Err(reference(0));
    }
    let retained = &candidates[scope];
    match retained.len() {
        1 => Ok(*retained.iter().next().unwrap()),
        0 => Err(reference(1)),
        _ => Err(reference(2)),
    }
}

fn join(
    builder: &mut EngineBuilder<'_>,
    left: &LazyFrame,
    right: &LazyFrame,
    options: &super::JoinOptions,
    lowered: &HashMap<ScopeId, Lowered>,
) -> Result<Lowered> {
    let inputs = [&lowered[left.scope()], &lowered[right.scope()]];
    let active = [
        resolve_active(left, lowered)?,
        resolve_active(right, lowered)?,
    ];
    let retained = [
        (0..inputs[0].names.len()).collect::<Vec<_>>(),
        (0..inputs[1].names.len())
            .filter(|i| *i != active[1])
            .collect(),
    ];
    let mut labels = [HashSet::new(), HashSet::new()];
    for side in 0..2 {
        for &ordinal in &retained[side] {
            let name = &inputs[side].names[ordinal];
            if !labels[side].insert(name) {
                return Err(E::DuplicateLabel { name: name.clone() });
            }
        }
    }
    let mut names = vec![];
    let mut parents = vec![];
    let mut unique = HashSet::new();
    for side in 0..2 {
        for &ordinal in &retained[side] {
            let label = &inputs[side].names[ordinal];
            let suffix = if side == 0 {
                &options.lsuffix
            } else {
                &options.rsuffix
            };
            let name = if labels[1 - side].contains(label) {
                format!("{label}_{suffix}")
            } else {
                label.clone()
            };
            if !unique.insert(name.clone()) {
                return Err(E::DuplicateLabel { name });
            }
            names.push(name);
            parents.push(Some((side, ordinal)));
        }
    }
    let mut sides = vec![];
    for input in inputs {
        let expressions = (0..input.names.len())
            .map(|i| input.field(builder, i))
            .collect::<Result<Vec<_>>>()?;
        let named = input
            .names
            .iter()
            .zip(&expressions)
            .map(|(n, e)| (n.as_str(), e))
            .collect::<Vec<_>>();
        sides.push(builder.project(&input.handle, &named)?);
    }
    let joined = crate::engine::geometry::spatial_join(
        builder,
        &sides[0],
        &sides[1],
        active[0],
        active[1],
        options.how,
        options.predicate,
    )?;
    let expressions = parents
        .iter()
        .map(|parent| {
            let (side, ordinal) = parent.unwrap();
            let joined_ordinal = ordinal + if side == 0 { 0 } else { inputs[0].names.len() };
            Ok(builder.field(&builder.output_field(&joined, joined_ordinal)?)?)
        })
        .collect::<Result<Vec<_>>>()?;
    let named = names
        .iter()
        .zip(&expressions)
        .map(|(n, e)| (n.as_str(), e))
        .collect::<Vec<_>>();
    Ok(Lowered {
        handle: builder.project(&joined, &named)?,
        source_lineage: parents
            .iter()
            .map(|p| {
                let (side, ordinal) = p.unwrap();
                inputs[side].source_lineage[ordinal]
            })
            .collect(),
        active: vec![active[0]],
        names,
        inputs: vec![left.scope().clone(), right.scope().clone()],
        parents,
        sources: None,
    })
}

fn resolve_label(
    input: &LazyFrame,
    name: &str,
    lowered: &HashMap<ScopeId, Lowered>,
) -> Result<usize> {
    resolve(
        &Field {
            relation: input.clone(),
            name: name.into(),
            active: false,
        },
        input.scope(),
        lowered,
    )
}
fn resolve_active(input: &LazyFrame, lowered: &HashMap<ScopeId, Lowered>) -> Result<usize> {
    resolve_origin(
        &Field {
            relation: input.clone(),
            name: "geometry".into(),
            active: true,
        },
        lowered,
    )
}

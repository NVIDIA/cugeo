// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! CPU-only preparation of bound meaning: physical
//! lowering, stage selection, and binding each canonical input to a source
//! with its projection and decode roles.

use super::scan_filter::{scan_bbox_prunes_for_graph, scan_row_filters};
use super::{
    Bindings, BoundQuery, BoundQueryOptions, FileQueryError, FileQueryStage, ResolvedInput,
};
use crate::failure::RefusalClass;
use crate::{
    data::c_abi::{
        CugeoGeometryCudfDigest256, CugeoGeometryCudfLoweredProgram,
        CugeoGeometryCudfOwnedProgramDesc,
    },
    grouped_request::{
        grouped_implementation_identity, phase4_contract_target, GroupedGeometryProjection,
        GroupedInputProjection, GroupedInputRole, GroupedSourceCatalog, ProjectionBboxPrune,
        ProjectionRowFilter, RowFilterLiteral,
    },
    planning::{
        physical::{
            contract::{result_encoding_refusal, ResultEncodingRefusal},
            ir::ColumnarLayout,
            lower_with_options,
            select::{
                select_observed, FamilyRequirement, GeometryHints, InputDecode, InputMetadata,
                InputRows, InputTable, ResultStreamShape, Selection, StagePlan,
            },
            PlanningFailureKind,
        },
        GeometrySourceEncoding,
    },
};
use cugeo_geometry_plan::{
    derive_input_requirements, BoundRelationKind, CanonicalPlan, DataType, InputRequirement,
    RelationId, WkbDecode,
};
use std::collections::BTreeMap;

/// A prepared bound query: source bindings, physical lowering and program
/// description. Preparation touches no native runtime.
pub struct PlannedFileQuery<S> {
    pub(super) inputs: Bindings<S>,
    pub(super) physical: std::rc::Rc<crate::planning::physical::PhysicalProgram>,
    pub(super) descriptor: std::rc::Rc<CugeoGeometryCudfOwnedProgramDesc>,
    selection: Selection,
}

impl<S> PlannedFileQuery<S> {
    pub(crate) fn map_sources<T>(
        &self,
        mut source: impl FnMut(&GroupedInputProjection) -> Option<T>,
    ) -> Option<PlannedFileQuery<T>> {
        let mut bind = |inputs: &[ResolvedInput<S>]| {
            inputs
                .iter()
                .map(|input| {
                    Some(ResolvedInput {
                        source: source(&input.projection)?,
                        projection: input.projection.clone(),
                    })
                })
                .collect::<Option<Vec<_>>>()
        };
        Some(PlannedFileQuery {
            inputs: Bindings {
                delivered: bind(&self.inputs.delivered)?,
                shared: bind(&self.inputs.shared)?,
                fallback: bind(&self.inputs.fallback)?,
            },
            physical: std::rc::Rc::clone(&self.physical),
            descriptor: std::rc::Rc::clone(&self.descriptor),
            selection: self.selection.clone(),
        })
    }

    /// Select's route decision; its [`Selection::explain_json`] is the
    /// stage-plan EXPLAIN.
    pub fn selection(&self) -> &Selection {
        &self.selection
    }

    /// The shape in which this query's result streams over complete inputs
    /// (`cugeo_geometry_cudf_execute_result_stream`), mirroring native
    /// `result_stream_shape`, or `None` when it executes as one result: its
    /// stage plan does not stream it ([`StagePlan::result_stream`]), or a
    /// RESULT field is GeoArrow of a type the plan leaves to the rows of the
    /// whole result, which a stream's schema, fixed before any row, cannot
    /// wait for.
    pub fn result_stream(&self) -> Option<ResultStreamShape> {
        let shape = self.selection.stage_plan()?.result_stream()?;
        let result = self.physical.graph().stages().last()?.output();
        let open = result
            .fields()
            .iter()
            .any(|field| field.layout() == ColumnarLayout::GeometryGeoArrow(None));
        (!open).then_some(shape)
    }

    /// The tables Select delivers ([`StagePlan::tables`]), in binding order.
    pub fn input_roles(&self) -> Vec<InputRoles> {
        roles(&self.inputs.delivered)
    }

    /// One table per input ([`StagePlan::shared_tables`]), in binding order,
    /// when a streamed Read loads its own table beside other Reads of its
    /// input: what an execution whose stream fits in one chunk loads instead
    /// of [`Self::input_roles`]. Empty otherwise.
    pub fn shared_input_roles(&self) -> Vec<InputRoles> {
        roles(&self.inputs.shared)
    }

    /// The tables an execution loads after [`Self::input_roles`] ran out of
    /// device memory ([`StagePlan::fallback_tables`]), in binding order: a
    /// Read streamed beside its pair-join partner. Empty when the plan has
    /// no such Read.
    pub fn fallback_input_roles(&self) -> Vec<InputRoles> {
        roles(&self.inputs.fallback)
    }

    /// The input of the delivered table an execution may pass as row-range
    /// partitions (the first partitionable table in binding order, as the
    /// runtime picks it), if any.
    pub fn partitionable_input(&self) -> Option<&str> {
        self.inputs
            .delivered
            .iter()
            .find(|input| input.projection.partitionable())
            .map(|input| input.projection.relation().as_str())
    }

    pub fn physical(&self) -> &crate::planning::physical::PhysicalProgram {
        &self.physical
    }

    pub fn descriptor(&self) -> &CugeoGeometryCudfOwnedProgramDesc {
        &self.descriptor
    }
}

/// One bound table: its input, the Reads that bind it, the decode role of each
/// decoded geometry column (source column name, role; empty for a plain
/// relational table), whether it streams and whether an execution may pass
/// it as row-range partitions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputRoles {
    pub input: String,
    pub reads: Vec<RelationId>,
    pub roles: Vec<(String, GroupedInputRole)>,
    pub streamed: bool,
    pub partitionable: bool,
    /// The literal of the scan row filter the table's read applies, if any.
    pub row_filter: Option<RowFilterLiteral>,
}

fn roles<S>(inputs: &[ResolvedInput<S>]) -> Vec<InputRoles> {
    inputs
        .iter()
        .map(|input| {
            let projection = &input.projection;
            let roles = projection
                .geometries()
                .iter()
                .map(|geometry| {
                    let column = projection
                        .fields()
                        .iter()
                        .find(|field| field.id == geometry.field())
                        .map_or_else(String::new, |field| field.name.clone());
                    (column, geometry.role())
                })
                .collect();
            InputRoles {
                input: projection.relation().as_str().to_owned(),
                reads: projection.reads().to_vec(),
                roles,
                streamed: projection.streamable(),
                partitionable: projection.partitionable(),
                row_filter: projection
                    .row_filter()
                    .map(|filter| filter.literal().clone()),
            }
        })
        .collect()
}

pub(crate) struct SourceMetadata {
    pub metadata: InputMetadata,
    scan_filters: BTreeMap<RelationId, ProjectionRowFilter>,
    scan_prunes: BTreeMap<RelationId, ProjectionBboxPrune>,
}

pub(crate) fn source_metadata<C: GroupedSourceCatalog>(
    plan: &CanonicalPlan,
    sources: &C,
) -> Result<SourceMetadata, FileQueryError> {
    let input_rows: InputRows = plan
        .graph()
        .relations
        .iter()
        .filter_map(|relation| {
            let BoundRelationKind::Read { input, .. } = &relation.kind else {
                return None;
            };
            let id = crate::data::InputId::try_new(input.clone()).ok()?;
            sources.row_count(&id).map(|rows| (input.clone(), rows))
        })
        .collect();
    let mut scan_filters = scan_row_filters(plan);
    let scan_prunes = scan_bbox_prunes_for_graph(plan.graph(), |input, source_field| {
        let name = plan.graph().relations.iter().find_map(|relation| {
            relation
                .fields
                .iter()
                .find_map(|field| match &field.lineage {
                    cugeo_geometry_plan::FieldLineage::Input {
                        input: lineage_input,
                        field: lineage_field,
                    } if lineage_input == input && *lineage_field == source_field => {
                        Some(field.field.name.as_str())
                    }
                    _ => None,
                })
        })?;
        let input = crate::data::InputId::try_new(input).ok()?;
        C::wkb_srid(&sources.resolve(&input)?, name)
    });
    let mut metadata = InputMetadata {
        rows: input_rows,
        ..InputMetadata::default()
    };
    for relation in &plan.graph().relations {
        let BoundRelationKind::Read { input, .. } = &relation.kind else {
            continue;
        };
        let id = crate::data::InputId::try_new(input.clone())
            .map_err(|error| FileQueryError::new(FileQueryStage::SourceBinding, error))?;
        if let Some(source) = sources.resolve(&id) {
            if !C::pushes_row_filter(&source) {
                scan_filters.remove(&relation.id);
            }
            if scan_prunes.get(&relation.id).is_some_and(|prune| {
                relation.fields.iter().any(|field| {
                    matches!(&field.lineage, cugeo_geometry_plan::FieldLineage::Input { field: source_field, .. }
                        if *source_field == prune.field())
                        && C::prunes_bbox(&source, &field.field.name)
                })
            }) {
                metadata.pruned.insert(relation.id);
            }
            if !C::carries_wkb(&source) {
                metadata.non_wkb.insert(input.clone());
            }
        }
    }
    metadata.pushed_filters = scan_filters.keys().copied().collect();
    // The filtered read keeps every matching row resident, however many
    // batches its decode takes, and an integer key's matches may lie in every
    // row group: an integer push applies only where its Read would not stream,
    // which Select decides.
    metadata.declinable_filters = scan_filters
        .iter()
        .filter(|(_, filter)| matches!(filter.literal(), RowFilterLiteral::Integer(_)))
        .map(|(read, _)| *read)
        .collect();
    Ok(SourceMetadata {
        metadata,
        scan_filters,
        scan_prunes,
    })
}

/// Prepare verified meaning against its declaration/environment pair before
/// encoding admission, lowering, selection, source binding and description.
/// No native runtime or reader is opened. `backend_digest` binds the program
/// to the loaded implementation.
///
/// # Errors
/// Returns `FileQueryError` for mismatched declarations, encoding admission,
/// physical lowering/selection, parameter/source binding or C ABI description failures.
pub fn prepare_bound_query<C: GroupedSourceCatalog>(
    request: &BoundQuery,
    sources: &C,
    backend_digest: CugeoGeometryCudfDigest256,
) -> Result<PlannedFileQuery<C::Source>, FileQueryError> {
    prepare_with_options(request, &request.options, sources, backend_digest)
}

pub(super) fn prepare_with_options<C: GroupedSourceCatalog>(
    request: &BoundQuery,
    config: &BoundQueryOptions,
    sources: &C,
    backend_digest: CugeoGeometryCudfDigest256,
) -> Result<PlannedFileQuery<C::Source>, FileQueryError> {
    let plan = &request.plan;
    let requirements = derive_input_requirements(plan, &request.declarations, &request.semantics)
        .map_err(FileQueryError::cached_plan_mismatch)?;
    admit_result_encoding(plan, config)?;
    let physical = lower(plan, config, backend_digest)?;
    let SourceMetadata {
        metadata,
        scan_filters,
        scan_prunes,
    } = source_metadata(plan, sources)?;
    let selection = select_observed(
        plan,
        &physical,
        config.select,
        &config.geometry_hints,
        &config.observed_families,
        &config.unique_keys,
        &metadata,
    );
    let (inputs, descriptor) = match &selection {
        Selection::NotExecutable(refusal) => return Err(FileQueryError::not_executable(refusal)),
        Selection::Stage(stage_plan) => {
            let binding = Binding {
                plan,
                requirements: &requirements,
                catalog: sources,
                geometry_hints: &config.geometry_hints,
                scan_filters: &scan_filters,
                scan_prunes: &scan_prunes,
            };
            let tables = stage_plan.tables();
            let shared = stage_plan.shared_tables();
            let inputs = Bindings {
                delivered: binding.bind(stage_plan, &tables)?,
                shared: if shared.len() == tables.len() {
                    Vec::new()
                } else {
                    binding.bind(stage_plan, &shared)?
                },
                fallback: match stage_plan.fallback_tables() {
                    Some(fallback) => binding.bind(stage_plan, &fallback)?,
                    None => Vec::new(),
                },
            };
            // Described only after Select admits the plan, so an operation
            // outside the stage encoding is a Select refusal naming it.
            let descriptor =
                CugeoGeometryCudfLoweredProgram::describe(&physical, plan, backend_digest)
                    .map_err(|error| {
                        FileQueryError::new(FileQueryStage::ProgramDescription, error)
                    })?
                    .into_stage_program(&stage_plan.regions())
                    .map_err(|error| {
                        FileQueryError::new(FileQueryStage::ProgramDescription, error)
                    })?;
            (inputs, descriptor)
        }
    };
    Ok(PlannedFileQuery {
        inputs,
        physical: std::rc::Rc::new(physical),
        descriptor: std::rc::Rc::new(descriptor),
        selection,
    })
}

/// Refuse a RESULT geometry field that the asked encoding cannot publish,
/// before lowering, as [`result_encoding_refusal`] decides: a per-value CRS
/// as unsupported meaning, every other reason as a missing capability. The
/// message is `<code>{<field>}: <reason>`.
fn admit_result_encoding(
    plan: &CanonicalPlan,
    config: &BoundQueryOptions,
) -> Result<(), FileQueryError> {
    let Some((field, refusal)) =
        result_encoding_refusal(plan.graph(), config.result_geometry_encoding)
    else {
        return Ok(());
    };
    let (class, code) = match refusal {
        ResultEncodingRefusal::PerValueCrs => {
            (RefusalClass::RESULT_ENCODING_MEANING_REFUSAL, "PerValueCrs")
        }
        ResultEncodingRefusal::MixedTypes
        | ResultEncodingRefusal::CrsMetadata
        | ResultEncodingRefusal::WkbStorage => {
            (RefusalClass::RESULT_ENCODING_REFUSAL, "ResultEncoding")
        }
    };
    Err(FileQueryError::refused(
        FileQueryStage::PhysicalLowering,
        class,
        format!("{code}{{{field}}}: {}", refusal.detail()),
    ))
}

/// Physical lowering onto the loaded image's implementation identity; its
/// one-operation-per-stage description follows Select.
fn lower(
    plan: &CanonicalPlan,
    config: &BoundQueryOptions,
    backend_digest: CugeoGeometryCudfDigest256,
) -> Result<crate::planning::physical::PhysicalProgram, FileQueryError> {
    let implementation = grouped_implementation_identity(backend_digest, config.capability_limits)
        .map_err(|error| FileQueryError::new(FileQueryStage::PhysicalLowering, error))?;
    lower_with_options(
        plan,
        &implementation,
        phase4_contract_target().with_result_geometry_encoding(config.result_geometry_encoding),
        config.physical_limits,
        config.capability_limits,
    )
    .map_err(FileQueryError::from)
}

impl From<crate::planning::physical::UnsupportedPhysicalPlan> for FileQueryError {
    fn from(error: crate::planning::physical::UnsupportedPhysicalPlan) -> Self {
        match error.kind() {
            PlanningFailureKind::MissingCapability => Self::refused(
                FileQueryStage::PhysicalLowering,
                RefusalClass::LOWERING_CONTRACT_REFUSAL,
                error,
            ),
            PlanningFailureKind::ResourceLimit => Self::refused(
                FileQueryStage::PhysicalLowering,
                RefusalClass::LOWERING_LIMIT_REFUSAL,
                error,
            ),
            PlanningFailureKind::Internal => Self::new(FileQueryStage::PhysicalLowering, error),
        }
    }
}

/// What binding a plan's tables to their sources reads: canonical meaning,
/// the source catalog, the declared families and the per-Read scan filters
/// and row-group prunes ([`super::scan_filter`]).
struct Binding<'a, C> {
    plan: &'a CanonicalPlan,
    requirements: &'a [InputRequirement],
    catalog: &'a C,
    geometry_hints: &'a GeometryHints,
    scan_filters: &'a BTreeMap<RelationId, ProjectionRowFilter>,
    scan_prunes: &'a BTreeMap<RelationId, ProjectionBboxPrune>,
}

impl<C: GroupedSourceCatalog> Binding<'_, C> {
    /// Bind each of `tables` to its source, each decoded geometry column with
    /// the decode role Select's per-column family requirements give it. The
    /// Reads of a table share one loaded table ([`SharedSource`]) and each
    /// binds it as its own execution input. The stage plan names which table
    /// streams, which tables no executed stage reads (bound unread, with no
    /// streaming, partitioning or scan filter) and the spatial operators of
    /// each decoded column; `geometry_hints` attaches the declared families
    /// the decode verifies (a declaration violation is a DataContract
    /// failure). A scan filter applies to a table when every Read that binds
    /// it pushes an equal filter ([`Self::table_filter`]); a row-group prune
    /// applies only to a table its Read alone binds. Otherwise the plan's
    /// Filter alone evaluates the condition.
    fn bind(
        &self,
        stage_plan: &StagePlan,
        tables: &[InputTable<'_>],
    ) -> Result<Vec<ResolvedInput<C::Source>>, FileQueryError> {
        let by_read = self
            .requirements
            .iter()
            .map(|projection| (projection.read, projection))
            .collect::<BTreeMap<_, _>>();
        let reads = self
            .plan
            .graph()
            .relations
            .iter()
            .filter(|relation| matches!(relation.kind, BoundRelationKind::Read { host: None, .. }))
            .count();
        let bound: usize = tables.iter().map(|table| table.reads.len()).sum();
        if reads != by_read.len() || reads != bound {
            return Err(FileQueryError::new(
                FileQueryStage::SourceBinding,
                "canonical reads and logical input requirements differ",
            ));
        }
        tables
            .iter()
            .map(|table| self.bind_table(stage_plan, table, &by_read))
            .collect()
    }

    fn bind_table(
        &self,
        stage_plan: &StagePlan,
        table: &InputTable<'_>,
        by_read: &BTreeMap<RelationId, &InputRequirement>,
    ) -> Result<ResolvedInput<C::Source>, FileQueryError> {
        let input = table.input;
        let reads = table.read_ids();
        let source_projection = SharedSource::new(self.plan, by_read, input, &reads)?;
        let relation = crate::data::InputId::try_new(input.to_owned())
            .map_err(|error| FileQueryError::new(FileQueryStage::SourceBinding, error))?;
        let source = self.catalog.resolve(&relation).ok_or_else(|| {
            FileQueryError::new(
                FileQueryStage::SourceBinding,
                format!("no physical source is mapped for relation {input}"),
            )
        })?;
        let decode = table.decode().loaded(C::carries_wkb(&source));
        let plain_relational = decode.families.is_empty();
        let mut projection = projection(&source_projection, relation, &decode)?
            .with_declared_families(|column| {
                self.geometry_hints
                    .get(&(input.to_owned(), column.to_owned()))
                    .copied()
            })
            .with_consumers(|column| table.consumers(column))
            .with_kept_axes(|column| table.keeps_axes(column))
            .with_checked_point_xy(|column| {
                table.reads.iter().any(|read| read.checked_point_xy(column))
            })
            .with_geom_from_wkb_only(|column| table.geom_from_wkb_only(column))
            .with_geography_only(|column| table.geography_only(column));
        // Streaming rule (requirements.rs): a table streams only when its one
        // Read decodes (if any geometry) only per-row Point operands, or is
        // the probe side of a region×region join.
        if decode.unread {
            projection = projection.with_unread();
        } else if decode.streamed {
            projection = projection.with_streaming();
        } else if stage_plan.partitionable_table(table) && !plain_relational {
            projection = projection.with_partitioning();
        }
        if let [only] = reads.as_slice() {
            if let Some(prune) = self.scan_prunes.get(only) {
                // The native read names the prune column; it must be one of the
                // projected source fields (the Filter decodes it anyway).
                if source_projection
                    .fields
                    .iter()
                    .any(|field| field.id == prune.field())
                {
                    projection = projection.with_bbox_prune(prune.clone());
                }
            }
        }
        if let Some(filter) = self.table_filter(table) {
            let admitted = source_projection.fields.iter().any(|field| {
                field.id == filter.field()
                    && match filter.literal() {
                        RowFilterLiteral::Text(_) => matches!(
                            field.value_type.data,
                            DataType::Text {
                                comparison: cugeo_geometry_plan::TextComparison::Binary,
                                ..
                            }
                        ),
                        RowFilterLiteral::Integer(_) => {
                            matches!(field.value_type.data, DataType::Int32 | DataType::Int64)
                        }
                    }
            });
            if !admitted {
                return Err(FileQueryError::new(
                    FileQueryStage::SourceBinding,
                    format!(
                        "relation {input} scan filter field is not a projected field of the \
                         filter's type"
                    ),
                ));
            }
            projection = projection.with_row_filter(filter.clone());
        }
        Ok(ResolvedInput { source, projection })
    }

    /// The scan filter `table` loads with: the filter every Read of it pushes,
    /// when they all push equal filters (field and literal) and none is
    /// unread or streamed; otherwise none. Select streams a Read only once it
    /// declines the Read's pushed filter, so a streamed Read, alone in its
    /// table or sharing one, evaluates its Filter per chunk.
    fn table_filter(&self, table: &InputTable<'_>) -> Option<&ProjectionRowFilter> {
        let mut filters = table.reads.iter().map(|read| {
            self.scan_filters
                .get(&read.read)
                .filter(|_| !read.unread && !read.streamed)
        });
        let first = filters.next()??;
        filters.all(|filter| filter == Some(first)).then_some(first)
    }
}

/// The decode role a column's family requirement selects.
fn decode_role(family: FamilyRequirement) -> GroupedInputRole {
    match family {
        FamilyRequirement::Point => GroupedInputRole::Points,
        FamilyRequirement::Any => GroupedInputRole::Any,
        FamilyRequirement::Region => GroupedInputRole::Regions,
    }
}

/// The source projection the Reads of one table share: their fields, in
/// source order, and their WKB decodes, with a decoded field's WKB kept when
/// any Read reads it raw.
struct SharedSource {
    input: String,
    reads: Vec<cugeo_geometry_plan::RelationId>,
    row_domain: String,
    fields: Vec<cugeo_geometry_plan::Field>,
    wkb_decodes: Vec<WkbDecode>,
    raw_wkb: std::collections::BTreeSet<cugeo_geometry_plan::FieldId>,
}

impl SharedSource {
    /// The shared projection of `reads`, non-host Reads of `input`, in plan
    /// order.
    fn new(
        plan: &CanonicalPlan,
        by_read: &std::collections::BTreeMap<cugeo_geometry_plan::RelationId, &InputRequirement>,
        input: &str,
        reads: &[RelationId],
    ) -> Result<Self, FileQueryError> {
        let mut shared = Self {
            input: input.to_owned(),
            reads: Vec::new(),
            row_domain: String::new(),
            fields: Vec::new(),
            wkb_decodes: Vec::new(),
            raw_wkb: Default::default(),
        };
        for relation in &plan.graph().relations {
            if !reads.contains(&relation.id) {
                continue;
            }
            if !matches!(&relation.kind, BoundRelationKind::Read { input: read, host: None } if read == input)
            {
                return Err(FileQueryError::new(
                    FileQueryStage::SourceBinding,
                    format!("canonical read {} is no Read of {input}", relation.id.0),
                ));
            }
            let read = by_read
                .get(&relation.id)
                .filter(|projection| projection.input == input)
                .ok_or_else(|| {
                    FileQueryError::new(
                        FileQueryStage::SourceBinding,
                        format!(
                            "canonical read {} of {input} has no logical input requirement",
                            relation.id.0
                        ),
                    )
                })?;
            if shared.reads.is_empty() {
                shared.row_domain.clone_from(&read.row_domain);
            } else if shared.row_domain != read.row_domain {
                return Err(FileQueryError::new(
                    FileQueryStage::SourceBinding,
                    format!("the Reads of {input} name different row domains"),
                ));
            }
            shared.reads.push(relation.id);
            for field in &read.fields {
                if !shared.fields.iter().any(|kept| kept.id == field.id) {
                    shared.fields.push(field.clone());
                }
            }
            for decode in &read.wkb_decodes {
                match shared.wkb_decodes.iter().find(|kept| {
                    kept.source_field == decode.source_field && kept.policy == decode.policy
                }) {
                    Some(kept) if kept != decode => {
                        return Err(FileQueryError::new(
                            FileQueryStage::SourceBinding,
                            format!("the Reads of {input} decode one WKB field to different types"),
                        ))
                    }
                    Some(_) => {}
                    None => shared.wkb_decodes.push(decode.clone()),
                }
            }
            shared.raw_wkb.extend(read.raw_wkb.iter().copied());
        }
        if shared.reads.len() != reads.len() {
            return Err(FileQueryError::new(
                FileQueryStage::SourceBinding,
                format!("canonical read {input} has no logical input requirement"),
            ));
        }
        shared.fields.sort_by_key(|field| field.id);
        shared
            .wkb_decodes
            .sort_by_key(|decode| (decode.source_field, decode.policy));
        Ok(shared)
    }
}

/// The loaded projection of one input ([`InputDecode::loaded`]). A column
/// only `spatial:is_empty` decodes ([`InputDecode::emptiness_only`]) is
/// loaded as its WKB, with no decode: emptiness is read from the record
/// headers.
fn projection(
    source: &SharedSource,
    relation: crate::data::InputId,
    decode: &InputDecode,
) -> Result<GroupedInputProjection, FileQueryError> {
    let wkb_decodes: Vec<_> = source
        .wkb_decodes
        .iter()
        .filter(|decode_field| {
            !source.fields.iter().any(|field| {
                field.id == decode_field.source_field
                    && (decode.emptiness_only.contains(&field.name)
                        || decode.program_decoded.contains(&field.name))
            })
        })
        .collect();
    let native: Vec<_> = source
        .fields
        .iter()
        .filter(|field| {
            matches!(
                field.value_type.data,
                DataType::Geometry(_) | DataType::Geography(_)
            ) && decode.family(&field.name).is_some()
        })
        .collect();
    let plain_relational = decode.families.is_empty();
    if wkb_decodes.is_empty() && native.is_empty() && !plain_relational {
        return Err(FileQueryError::new(
            FileQueryStage::SourceBinding,
            format!("relation {} has no verified WKB decode", source.input),
        ));
    }
    if !wkb_decodes.is_empty() && plain_relational {
        return Err(FileQueryError::new(
            FileQueryStage::SourceBinding,
            format!(
                "plain relational input {} unexpectedly declares a WKB decode",
                source.input
            ),
        ));
    }
    let mut geometries = wkb_decodes
        .into_iter()
        .map(|decode_field| {
            let field = source
                .fields
                .iter()
                .find(|field| field.id == decode_field.source_field)
                .ok_or_else(|| {
                    FileQueryError::new(
                        FileQueryStage::SourceBinding,
                        format!(
                            "relation {} WKB decode is absent from its projected fields",
                            source.input
                        ),
                    )
                })?;
            if field.value_type.data != DataType::Binary {
                return Err(FileQueryError::new(
                    FileQueryStage::SourceBinding,
                    format!("relation {} WKB source is not Binary", source.input),
                ));
            }
            let family = decode.family(&field.name).ok_or_else(|| {
                FileQueryError::new(
                    FileQueryStage::SourceBinding,
                    format!(
                        "no canonical geometry role was derived for column {} of relation {}",
                        field.name, source.input
                    ),
                )
            })?;
            let geometry = GroupedGeometryProjection::new(
                decode_field.source_field,
                GeometrySourceEncoding::Wkb,
                decode_field.target_type.clone(),
                decode_role(family),
            )
            .with_policy(decode_field.policy);
            Ok(if source.raw_wkb.contains(&decode_field.source_field) {
                geometry.with_kept_wkb()
            } else {
                geometry
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    geometries.extend(native.into_iter().map(|field| {
        GroupedGeometryProjection::new(
            field.id,
            GeometrySourceEncoding::NativeGeometry,
            field.value_type.clone(),
            decode_role(decode.family(&field.name).expect("filtered geometry role")),
        )
    }));
    Ok(GroupedInputProjection::with_geometries(
        relation,
        source.reads.clone(),
        source.row_domain.clone(),
        source.fields.clone(),
        geometries,
        Vec::new(),
    ))
}

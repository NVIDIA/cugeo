// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The public Select vocabulary: planner options, stage implementations and
//! output kinds (`CUGEO_GEOMETRY_CUDF_IMPL_*`, `CUGEO_GEOMETRY_CUDF_STAGE_OUT_*`), the selected stage
//! plan with its per-Read input requirements, and the selection with its
//! stable explain JSON. Types only: no plan analysis and no matching.

use cugeo_geometry_plan::RelationId;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

/// Declared geometry families (GeoParquet `geometry_types`)
/// keyed by (input name, source column name as the input spells it), as
/// `CUGEO_GEOMETRY_CUDF_FAMILY_*` masks. Only declared columns appear (an empty or
/// unrecognized declaration is absent, i.e. undeclared).
pub type GeometryHints = BTreeMap<(String, String), u32>;

/// Source columns the embedding declares to be keys of their input, keyed
/// by (input name, lower-case source column name): no two rows share a
/// value and no row is NULL. Nothing is inferred; an undeclared column is
/// not a key. Select marks a Float8 AVERAGE over KNN pairs ORDERED only when
/// a grouping key is such a column of the join's query side, so that each
/// group holds the pairs of exactly one query row.
pub type UniqueKeys = BTreeSet<(String, String)>;

/// Known physical input row counts, keyed by canonical input name. Missing
/// inputs have unknown size; counts describe the source before scan filters.
pub type InputRows = BTreeMap<String, u64>;

/// Source facts that constrain input delivery before candidate selection.
#[derive(Clone, Debug, Default, Serialize)]
pub struct InputMetadata {
    pub rows: InputRows,
    /// Reads with a proven scan row filter their source pushes; range reads
    /// cannot apply it.
    pub pushed_filters: BTreeSet<RelationId>,
    /// The Reads of `pushed_filters` whose filter Select declines when the
    /// Read, without it, would stream: such a Read streams with its Filter
    /// evaluated per chunk, and binding applies no scan filter to it.
    pub declinable_filters: BTreeSet<RelationId>,
    /// Reads with a proven row-group prune on a column whose source reports
    /// row-group bounds, which narrows the scan of a table the Read alone
    /// binds.
    pub pruned: BTreeSet<RelationId>,
    /// Inputs whose readers must decode emptiness-only geometry columns.
    pub non_wkb: BTreeSet<String>,
}

/// Whether Select may replace generic regions by fused implementations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Fusion {
    #[default]
    Enabled,
    /// Forced generic: every stage is a generic implementation.
    Disabled,
}

/// Which evidence decides a spatial join's Point and region sides.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum JoinSides {
    /// Declared families, then predicate direction and grouping keys. The
    /// decided sides decode as Point / region, may stream and may fuse; data
    /// that contradicts a side is refused at decode.
    #[default]
    Evidence,
    /// Declared families only: a join the other evidence would decide is
    /// observed at run time (`ObservedJoin`), so any data a point×region
    /// join admits runs, resident and generic.
    Declared,
}

/// Planner options for the stage route.
///
/// The default runs Select with fusion: a plan inside the stage vocabulary
/// becomes a stage program; everything else is not executable.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SelectOptions {
    pub fusion: Fusion,
    pub join_sides: JoinSides,
}

impl SelectOptions {
    pub const fn stage_route(fusion: Fusion) -> Self {
        Self {
            fusion,
            join_sides: JoinSides::Evidence,
        }
    }

    /// These options with join sides decided by declared families only.
    pub const fn observing_join_sides(self) -> Self {
        Self {
            join_sides: JoinSides::Declared,
            ..self
        }
    }
}

/// `CUGEO_GEOMETRY_CUDF_IMPL_*`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum StageImplementation {
    Unit,
    Read,
    Filter,
    Project,
    ConstantJoin,
    Scalarize,
    Aggregate,
    Sort,
    TopK,
    Limit,
    Result,
    /// One point×region `RelationalJoin`: PAIRS.
    SpatialJoin,
    /// One planar `KnnJoin`: PAIRS plus the pair distance.
    KnnJoin,
    /// One inner `RelationalJoin` on field equalities: PAIRS.
    EquiJoin,
    /// One `Window` over every row of its input (a pipeline breaker): ROWS.
    Window,
}

impl StageImplementation {
    pub const fn abi_code(self) -> u64 {
        use crate::data::c_abi::*;
        match self {
            Self::Unit => CUGEO_GEOMETRY_CUDF_IMPL_UNIT,
            Self::Read => CUGEO_GEOMETRY_CUDF_IMPL_READ,
            Self::Filter => CUGEO_GEOMETRY_CUDF_IMPL_FILTER,
            Self::Project => CUGEO_GEOMETRY_CUDF_IMPL_PROJECT,
            Self::ConstantJoin => CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN,
            Self::Scalarize => CUGEO_GEOMETRY_CUDF_IMPL_SCALARIZE,
            Self::Aggregate => CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE,
            Self::Sort => CUGEO_GEOMETRY_CUDF_IMPL_SORT,
            Self::TopK => CUGEO_GEOMETRY_CUDF_IMPL_TOP_K,
            Self::Limit => CUGEO_GEOMETRY_CUDF_IMPL_LIMIT,
            Self::Result => CUGEO_GEOMETRY_CUDF_IMPL_RESULT,
            Self::SpatialJoin => CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN,
            Self::KnnJoin => CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN,
            Self::EquiJoin => CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN,
            Self::Window => CUGEO_GEOMETRY_CUDF_IMPL_WINDOW,
        }
    }

    /// The ABI name (`KNN_JOIN`).
    pub fn name(self) -> String {
        serde_json::to_value(self)
            .ok()
            .and_then(|value| value.as_str().map(str::to_owned))
            .unwrap_or_default()
    }

    pub const fn is_fused(self) -> bool {
        false
    }
}

/// `CUGEO_GEOMETRY_CUDF_STAGE_OUT_*` (NONE and AGG_STATE are never emitted by Select).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum StageOutputKind {
    Rows,
    ZeroOrOne,
    Groups,
    TopK,
    Scalar,
    Result,
    /// SPATIAL_JOIN, KNN_JOIN (with the pair distance) and EQUI_JOIN.
    Pairs,
}

impl StageOutputKind {
    pub const fn abi_code(self) -> u64 {
        use crate::data::c_abi::*;
        match self {
            Self::Rows => CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS,
            Self::ZeroOrOne => CUGEO_GEOMETRY_CUDF_STAGE_OUT_ZERO_OR_ONE,
            Self::Groups => CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS,
            Self::TopK => CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K,
            Self::Scalar => CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR,
            Self::Result => CUGEO_GEOMETRY_CUDF_STAGE_OUT_RESULT,
            Self::Pairs => CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS,
        }
    }
}

/// One stage of a [`StagePlan`]: an implementation region over lowered
/// operations.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SelectedStage {
    pub implementation: StageImplementation,
    pub output_kind: StageOutputKind,
    /// Every consumer reads this stage's whole output at once: a consumer
    /// needs it resident while its rows would otherwise move (another join's
    /// PAIRS pages), so they are collected first (`CUGEO_GEOMETRY_CUDF_STAGE_MATERIALIZED`).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub materialized: bool,
    /// Relational operations owned, in region order.
    pub relations: Vec<RelationId>,
    /// Earlier stages whose output relations this stage consumes.
    pub inputs: Vec<usize>,
    /// Lowered positions (one operation each) owned by this stage, in
    /// emission order.
    #[serde(skip)]
    pub lowered_operations: Vec<usize>,
    /// Lowered position whose output boundary this stage exposes.
    #[serde(skip)]
    pub lowered_boundary: usize,
    pub boundary_fields: Vec<String>,
    /// Descriptive parameters, all taken from the operation records.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub parameters: BTreeMap<&'static str, String>,
    /// Float8 AVERAGE aggregates whose input order is defined, as (lowered
    /// Aggregate position, aggregate ordinal): their records carry the
    /// ordered contract instead of the tolerance one.
    #[serde(skip)]
    pub ordered_averages: Vec<(usize, u64)>,
    /// What this stage's one consumer needs of its output (`consumer_demand.rs`),
    /// sorted.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub demands: Vec<DemandTerm>,
}

/// `CUGEO_GEOMETRY_CUDF_DEMAND_*`: what the result needs of a stage's output.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum DemandKind {
    /// Only the groups of the consumer AGGREGATE.
    Reduce,
    /// Only the rows (with `Reduce`, the groups) the consumer TOP_K keeps.
    Bound,
    /// The consumer call re-reads the producer's operands or reads its output.
    Value,
}

impl DemandKind {
    pub const fn abi_code(self) -> u32 {
        use crate::data::c_abi::*;
        match self {
            Self::Reduce => CUGEO_GEOMETRY_CUDF_DEMAND_REDUCE,
            Self::Bound => CUGEO_GEOMETRY_CUDF_DEMAND_BOUND,
            Self::Value => CUGEO_GEOMETRY_CUDF_DEMAND_VALUE,
        }
    }

    /// The ABI name (`REDUCE`).
    pub const fn name(self) -> &'static str {
        match self {
            Self::Reduce => "REDUCE",
            Self::Bound => "BOUND",
            Self::Value => "VALUE",
        }
    }
}

/// One consumer demand term of a stage: its producer operation in the stage
/// and its consumer operation in a later stage, by lowered position.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub struct DemandTerm {
    pub kind: DemandKind,
    pub producer: usize,
    pub consumer: usize,
}

/// A consumer demand propagation that stopped before reaching a consumer of
/// its kind.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct DemandStop {
    pub kind: DemandKind,
    /// The producing stage's output relation.
    pub subject: RelationId,
    pub reason: String,
}

/// A fused-region attempt and its outcome.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct FusionDecision {
    pub implementation: StageImplementation,
    /// The relation that anchors the candidate region: a Filter, a spatial
    /// join, a KNN join or a point hull's Aggregate.
    pub anchor: RelationId,
    pub fused: bool,
    pub reason: String,
}

/// The geometry family the selected implementations require of one decoded
/// geometry column (`required`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FamilyRequirement {
    /// A per-row operand of a point kernel: decode as Point, verify per chunk.
    Point,
    /// A resident constant (zero-or-one) source: decode once with the
    /// family-discovering decode and dispatch on the observed family.
    Any,
    /// A region column: decode as regions. The Read streams only when no
    /// join holds its regions whole (the region side of a point×region
    /// join is resident) and the result does not keep the column as is with
    /// every row of the Read (a filter, LIMIT or aggregate that drops rows of
    /// each chunk first lets it stream); a per-row operand or a region×region
    /// join's probe side may stream.
    Region,
}

impl FamilyRequirement {
    /// The requirement of a column two Reads of one table both decode: `Any`
    /// when either is `Any` or they disagree between Point and Region.
    fn merge(self, other: Self) -> Self {
        if self == other {
            self
        } else {
            Self::Any
        }
    }
}

/// The requirement of one Read. Several Reads of one input keep separate
/// requirements (a row side and a constant side of one table differ).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct InputRequirement {
    pub read: RelationId,
    pub input: String,
    /// The family each decoded geometry column of this Read requires
    /// (source column name -> family); empty for plain relational Reads
    /// (no WKB decode). One Read may hold Point and region columns.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub families: BTreeMap<String, FamilyRequirement>,
    /// The single row-side Read whose chunks stream through the stages
    /// ([`StagePlan::tables`]: its own table when its input has other Reads).
    pub streamed: bool,
    /// The Read that streams beside its pair-join partner only in an
    /// execution that follows a shared attempt that ran out of device
    /// memory ([`StagePlan::fallback_tables`]). Set on at most one Read, and
    /// only when no Read is `streamed`.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub fallback_streamed: bool,
    /// The operations consuming each decoded column of this Read (source
    /// column name -> operation ids, in plan order): a decode failure names
    /// them as the operation that cannot execute the row, and the families
    /// only some operations execute are admitted when they alone read it.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub consumers: BTreeMap<String, Vec<&'static str>>,
    /// The keyless Point×Point ST_DWithin join whose resident grid side this
    /// Read is, when that side may arrive in row-range partitions (it is not
    /// the preserved side of a LEFT join): [`StagePlan::partitionable`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grid: Option<RelationId>,
    /// The decoded columns whose family an observation of the data (not a
    /// declaration or the query) decided, with that observation: a decode
    /// that meets another family refuses, and the plan is made again.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub observed: BTreeMap<String, super::ObservedEvidence>,
    /// The decoded columns (keys of `families`) whose every decode only
    /// `spatial:is_empty` consumes: emptiness is read from the WKB record
    /// headers, so a source that keeps WKB need not decode them.
    #[serde(skip_serializing_if = "BTreeSet::is_empty")]
    pub emptiness_only: BTreeSet<String>,
    #[serde(skip_serializing_if = "BTreeSet::is_empty")]
    pub program_decoded: BTreeSet<String>,
    /// The decoded columns (keys of `families`) whose every read in the
    /// query, over every Read of their input, is the operand of
    /// `spatial:geom_from_wkb`: no other read sees a row a decode admits as
    /// NULL ([`InputTable::geom_from_wkb_only`]).
    #[serde(skip_serializing_if = "BTreeSet::is_empty")]
    pub geom_from_wkb_only: BTreeSet<String>,
    /// Decoded columns whose every use is an explicit geography construction.
    #[serde(skip_serializing_if = "BTreeSet::is_empty")]
    pub geography_only: BTreeSet<String>,
    /// The decoded columns (keys of `families`) whose rows reach a result
    /// geometry that keeps their Z and M ordinates in the SQL oracle (the column
    /// itself, or an overlay of it): a decode that projects them to planar
    /// XY must refuse records with Z or M.
    #[serde(skip_serializing_if = "BTreeSet::is_empty")]
    pub axes_kept: BTreeSet<String>,
    /// No executed stage reads this Read's rows: every chain of consumers
    /// from it to the root passes a LIMIT 0.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub unread: bool,
}

impl InputRequirement {
    /// The source decode validates original XY Point records on every chunk.
    pub fn checked_point_xy(&self, column: &str) -> bool {
        !self.unread
            && self.geom_from_wkb_only.contains(column)
            && !self.program_decoded.contains(column)
            && self
                .observed
                .get(column)
                .is_some_and(|evidence| evidence.observed.proves_point_xy())
    }

    /// The family decoded column `column` requires, if decoded.
    pub fn family(&self, column: &str) -> Option<FamilyRequirement> {
        self.families.get(column).copied()
    }

    /// The one family every decoded column shares, if they agree.
    pub fn uniform(&self) -> Option<FamilyRequirement> {
        uniform(&self.families)
    }

    /// The decoded columns other than the emptiness-only ones: those a
    /// source that keeps WKB decodes.
    pub fn decoded_families(&self) -> impl Iterator<Item = (&String, &FamilyRequirement)> {
        self.families.iter().filter(|(column, _)| {
            !self.emptiness_only.contains(*column) && !self.program_decoded.contains(*column)
        })
    }

    /// Every decoded geometry column supplies collection members and optional
    /// validity counts. No consumer needs a source-wide geometry layout.
    pub fn per_row_collection_members(&self) -> bool {
        let mut columns = self.families.iter().peekable();
        columns.peek().is_some()
            && columns.all(|(column, _)| {
                self.consumers.get(column).is_some_and(|operations| {
                    operations.contains(&"spatial:collect")
                        && operations.iter().all(|operation| {
                            matches!(
                                *operation,
                                "spatial:collect" | "core:count_valid" | "core:is_null"
                            )
                        })
                })
            })
    }

    /// Whether this Read decodes geometry and every decoded column is a
    /// per-row Point operand: a row side, as a [`Self::per_row_decoded`]
    /// Read whose regions no join holds whole is (a plan's only Read can
    /// also stream without geometry when the result does not preserve its
    /// row domain). Emptiness-only
    /// columns do not count: loaded undecoded, they stream like any value,
    /// and a source that decodes them streams only when the family allows
    /// (the file-query projection decides).
    pub fn per_row_points(&self) -> bool {
        self.decoded_families().next().is_some()
            && self
                .decoded_families()
                .all(|(_, family)| *family == FamilyRequirement::Point)
    }

    /// Whether this Read decodes geometry and every decoded column has a
    /// decided Point or Region family: no column is family-discovering
    /// (`Any`), the decode of a constant or an observed side. Emptiness-only
    /// columns do not count. A Read whose region columns no join holds
    /// whole and the result does not keep as is with every row (Select
    /// decides both) is then a row side as a [`Self::per_row_points`] Read
    /// is.
    pub fn per_row_decoded(&self) -> bool {
        self.decoded_families().next().is_some()
            && self
                .decoded_families()
                .all(|(_, family)| *family != FamilyRequirement::Any)
    }

    /// Whether this Read decodes no geometry and has an emptiness-only
    /// column of Point family: the Point side it would be were the column
    /// decoded. Such a Read streams beside others only when no Read is a
    /// row side by its decoded columns (per-row Point or region columns),
    /// so that loading a column undecoded never costs
    /// a plan the stream it had, nor takes the stream from a decoded side.
    pub fn emptiness_point_side(&self) -> bool {
        self.decoded_families().next().is_none()
            && self.families.iter().any(|(column, family)| {
                *family == FamilyRequirement::Point && self.emptiness_only.contains(column)
            })
    }
}

/// The loaded projection of one table: the decode family of each geometry
/// column over the Reads that bind it, and whether it streams.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputDecode {
    /// Source column name -> family; empty for a plain relational table.
    pub families: BTreeMap<String, FamilyRequirement>,
    /// Every Read of the table streams (so there is exactly one).
    pub streamed: bool,
    /// The decoded columns every Read decoding them consumes only through
    /// `spatial:is_empty` ([`InputRequirement::emptiness_only`]).
    pub emptiness_only: BTreeSet<String>,
    pub program_decoded: BTreeSet<String>,
    /// No executed stage reads any Read of the table
    /// ([`InputRequirement::unread`]).
    pub unread: bool,
}

impl InputDecode {
    /// The projection a source loads. A source that keeps WKB (`keeps_wkb`)
    /// loads the emptiness-only columns undecoded, so they leave `families`;
    /// any other decodes them like every other column, so `emptiness_only`
    /// is cleared.
    pub fn loaded(mut self, keeps_wkb: bool) -> Self {
        if keeps_wkb {
            self.families.retain(|column, _| {
                !self.emptiness_only.contains(column) && !self.program_decoded.contains(column)
            });
        } else {
            self.emptiness_only.clear();
            self.program_decoded.clear();
        }
        self
    }

    /// The family decoded column `column` requires, if decoded.
    pub fn family(&self, column: &str) -> Option<FamilyRequirement> {
        self.families.get(column).copied()
    }

    /// The one family every decoded column shares, if they agree.
    pub fn uniform(&self) -> Option<FamilyRequirement> {
        uniform(&self.families)
    }
}

fn uniform(families: &BTreeMap<String, FamilyRequirement>) -> Option<FamilyRequirement> {
    let mut families = families.values().copied();
    let first = families.next()?;
    families.all(|family| family == first).then_some(first)
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct StagePlan {
    pub fusion: Fusion,
    pub stages: Vec<SelectedStage>,
    pub fusion_decisions: Vec<FusionDecision>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub demand_stops: Vec<DemandStop>,
    pub inputs: Vec<InputRequirement>,
}

impl StagePlan {
    /// The stage regions this plan partitions its lowered program into.
    pub fn regions(&self) -> Vec<crate::data::c_abi::CugeoGeometryCudfStageRegion> {
        self.stages
            .iter()
            .map(|stage| crate::data::c_abi::CugeoGeometryCudfStageRegion {
                implementation: stage.implementation.abi_code(),
                output_kind: stage.output_kind.abi_code(),
                flags: if stage.materialized {
                    crate::data::c_abi::CUGEO_GEOMETRY_CUDF_STAGE_MATERIALIZED
                } else {
                    0
                },
                operations: stage.lowered_operations.clone(),
                boundary: stage.lowered_boundary,
                inputs: stage.inputs.iter().map(|input| *input as u32).collect(),
                ordered_averages: stage.ordered_averages.clone(),
                point_xy_decodes: self
                    .inputs
                    .iter()
                    .filter(|read| stage.relations.contains(&read.read))
                    .flat_map(|read| {
                        read.families
                            .keys()
                            .filter(|column| read.checked_point_xy(column))
                            .cloned()
                    })
                    .collect(),
                decode_families: {
                    let mut families = std::collections::BTreeMap::new();
                    let reads = self
                        .inputs
                        .iter()
                        .filter(|read| stage.relations.contains(&read.read));
                    for (column, family) in reads.flat_map(|read| &read.families) {
                        let mask = match family {
                            FamilyRequirement::Point => {
                                crate::data::c_abi::CUGEO_GEOMETRY_CUDF_FAMILY_POINT
                            }
                            FamilyRequirement::Region => {
                                crate::data::c_abi::CUGEO_GEOMETRY_CUDF_READ_DECODE_REGION
                            }
                            FamilyRequirement::Any => 0,
                        };
                        families
                            .entry(column.clone())
                            .and_modify(|known: &mut u32| {
                                if *known != mask {
                                    *known = 0;
                                }
                            })
                            .or_insert(mask);
                    }
                    families
                },
                demands: stage
                    .demands
                    .iter()
                    .map(|term| crate::data::c_abi::CugeoGeometryCudfRegionDemand {
                        kind: term.kind.abi_code(),
                        producer: term.producer,
                        consumer: term.consumer,
                    })
                    .collect(),
            })
            .collect()
    }

    /// The requirements of every Read of input `name`, in plan order.
    pub fn reads<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a InputRequirement> + 'a {
        self.inputs.iter().filter(move |read| read.input == name)
    }

    /// The tables an execution loads, in the plan order of their first Read:
    /// the Reads of one input share one table, except a streamed Read of an
    /// input read more than once, which loads its own table, so the other
    /// Reads stay resident.
    pub fn tables(&self) -> Vec<InputTable<'_>> {
        self.grouped(|read| read.streamed)
    }

    /// One table per input, bound by every Read of it, in the plan order of
    /// its first Read: the tables when no Read streams. An execution whose
    /// streamed Read fits in one chunk loads these.
    pub fn shared_tables(&self) -> Vec<InputTable<'_>> {
        self.grouped(|_| false)
    }

    /// The tables an execution loads after its shared tables
    /// ([`Self::tables`]) ran out of device memory, when a Read streams
    /// only then ([`InputRequirement::fallback_streamed`]): that Read loads
    /// its own table, streamed, beside its input's other Reads. `None` when
    /// no Read streams so.
    pub fn fallback_tables(&self) -> Option<Vec<InputTable<'_>>> {
        self.inputs
            .iter()
            .any(|read| read.fallback_streamed)
            .then(|| self.grouped(|read| read.fallback_streamed))
    }

    fn grouped(&self, alone: impl Fn(&InputRequirement) -> bool) -> Vec<InputTable<'_>> {
        let mut tables: Vec<InputTable<'_>> = Vec::new();
        for read in &self.inputs {
            let own = alone(read) && self.reads(&read.input).nth(1).is_some();
            match tables
                .iter_mut()
                .find(|table| !own && table.input == read.input && !table.own)
            {
                Some(table) => table.reads.push(read),
                None => tables.push(InputTable {
                    input: &read.input,
                    reads: vec![read],
                    own,
                }),
            }
        }
        tables
    }

    /// The decode of input `name` when it loads exactly one table
    /// ([`Self::tables`]).
    pub fn input(&self, name: &str) -> Option<InputDecode> {
        let mut tables = self
            .tables()
            .into_iter()
            .filter(|table| table.input == name);
        let table = tables.next()?;
        tables.next().is_none().then(|| table.decode())
    }
}

/// One loaded table of an input and the Reads that bind it, in plan order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputTable<'a> {
    pub input: &'a str,
    pub reads: Vec<&'a InputRequirement>,
    /// A streamed Read's own table beside the input's other Reads; it
    /// streams.
    own: bool,
}

impl InputTable<'_> {
    /// The relation IDs of the Reads that bind this table.
    pub fn read_ids(&self) -> Vec<RelationId> {
        self.reads.iter().map(|read| read.read).collect()
    }

    /// The table's loaded projection: the decode family of each geometry
    /// column over its Reads ([`FamilyRequirement::merge`]: `Any` when a Read
    /// decodes it as a resident constant side or the Reads disagree between
    /// Point and Region) and whether it streams (it is a streamed Read's own
    /// table, or every Read streams). A source sidecar is retained when any
    /// Read needs its decoded value.
    pub fn decode(&self) -> InputDecode {
        let mut decode = InputDecode {
            families: BTreeMap::new(),
            streamed: true,
            emptiness_only: BTreeSet::new(),
            program_decoded: BTreeSet::new(),
            unread: true,
        };
        let mut decoded_otherwise = BTreeSet::new();
        for read in &self.reads {
            decode
                .program_decoded
                .extend(read.program_decoded.iter().cloned());
            for column in read.families.keys() {
                if read.emptiness_only.contains(column) {
                    decode.emptiness_only.insert(column.clone());
                } else {
                    decoded_otherwise.insert(column.clone());
                }
            }
            for (column, family) in &read.families {
                decode
                    .families
                    .entry(column.clone())
                    .and_modify(|merged| *merged = merged.merge(*family))
                    .or_insert(*family);
            }
            decode.streamed &= self.own || read.streamed;
            decode.unread &= read.unread;
        }
        decode
            .emptiness_only
            .retain(|column| !decoded_otherwise.contains(column));
        decode.program_decoded.retain(|column| {
            self.reads.iter().all(|read| {
                !read.families.contains_key(column)
                    || read.program_decoded.contains(column)
                    || read.emptiness_only.contains(column)
            })
        });
        decode
    }

    /// Whether some Read of this table decodes column `column` and every
    /// Read that does reads it only through `spatial:geom_from_wkb`
    /// ([`InputRequirement::geom_from_wkb_only`]).
    pub fn geom_from_wkb_only(&self, column: &str) -> bool {
        let mut decoding = self
            .reads
            .iter()
            .filter(|read| read.families.contains_key(column))
            .peekable();
        decoding.peek().is_some() && decoding.all(|read| read.geom_from_wkb_only.contains(column))
    }

    /// Whether every read constructs geography from this column.
    pub fn geography_only(&self, column: &str) -> bool {
        let mut decoding = self
            .reads
            .iter()
            .filter(|read| read.families.contains_key(column))
            .peekable();
        decoding.peek().is_some() && decoding.all(|read| read.geography_only.contains(column))
    }

    /// Whether decoded column `column` reaches a result geometry that keeps
    /// Z and M ([`InputRequirement::axes_kept`]) in any Read of this table.
    pub fn keeps_axes(&self, column: &str) -> bool {
        self.reads
            .iter()
            .any(|read| read.axes_kept.contains(column))
    }

    /// The spatial operators consuming decoded column `column` over the
    /// table's Reads, e.g. `spatial:dwithin|spatial:distance`; `None` when no
    /// spatial operator consumes it.
    pub fn consumers(&self, column: &str) -> Option<String> {
        let mut operations = Vec::new();
        for read in &self.reads {
            for operation in read.consumers.get(column).into_iter().flatten() {
                if !operations.contains(operation) {
                    operations.push(*operation);
                }
            }
        }
        (!operations.is_empty()).then(|| operations.join("|"))
    }
}

/// Select cannot execute a plan, call or fragment: `subject` names the
/// refusing operation or rule and `reason` says what is missing.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct NotExecutable {
    pub subject: String,
    pub reason: String,
}

impl NotExecutable {
    pub fn new(subject: impl Into<String>, reason: impl Into<String>) -> Self {
        Self {
            subject: subject.into(),
            reason: reason.into(),
        }
    }
}

impl std::fmt::Display for NotExecutable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "NotExecutable{{{}}}: {}", self.subject, self.reason)
    }
}

impl std::error::Error for NotExecutable {}

/// Select's decision for one plan.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "route", rename_all = "snake_case")]
pub enum Selection {
    Stage(StagePlan),
    /// No stage implementation executes the plan.
    NotExecutable(NotExecutable),
}

impl Selection {
    pub fn stage_plan(&self) -> Option<&StagePlan> {
        match self {
            Self::Stage(plan) => Some(plan),
            _ => None,
        }
    }

    /// One line: the route and, for a stage plan, its implementations in
    /// stage order (e.g. `stage:READ,FILTER,PROJECT,TOP_K,RESULT`).
    pub fn summary(&self) -> String {
        match self {
            Self::NotExecutable(refusal) => format!("not_executable:{}", refusal.subject),
            Self::Stage(plan) => format!(
                "stage:{}",
                plan.stages
                    .iter()
                    .map(|stage| stage.implementation.name())
                    .collect::<Vec<_>>()
                    .join(",")
            ),
        }
    }

    /// The ABI names of the plan's fused implementations, in stage order:
    /// the stages Select chose only because fusion is enabled. Empty for a
    /// plan that is not executable, and for a stage plan Select builds
    /// identically with fusion disabled.
    pub fn fused(&self) -> Vec<String> {
        self.stage_plan()
            .map(|plan| {
                plan.stages
                    .iter()
                    .filter(|stage| stage.implementation.is_fused())
                    .map(|stage| stage.implementation.name())
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Stable explain JSON: each stage's implementation, boundary and
    /// parameters, and every fusion decision with its reason.
    pub fn explain_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("selection serializes to finite JSON")
    }
}

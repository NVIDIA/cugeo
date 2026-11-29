// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Spatial joins: which Read is the Point side
//! and which the region side, from lineage and never from input position,
//! or, when lineage leaves them undecided (or only declared families may
//! decide), or decides two Point or two region sides, a join whose sides
//! the SPATIAL_JOIN stage observes at run time ([`ObservedJoin`]); each join's driver predicate, residual conjuncts and
//! orientation; computed operand result families and resident inputs;
//! the two-per-row-operand (per-pair) predicate check;
//! SPATIAL_JOIN parameters.
//! It must not solve column families (solver.rs), match fused regions
//! (fusion.rs) or assign stages (mod.rs).

use super::analysis::{
    is_spatial_pair, is_topology, pairs_regions, reads_region_operands, Analysis, Radius, Verdict,
};
use super::demand::Demand;
use super::predicate_name;
use super::solver::{Column, Fam};
use super::ObservedCoverage;
use crate::data::c_abi::{
    family_mask, CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING, CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON,
    CUGEO_GEOMETRY_CUDF_FAMILY_POINT, CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
};
use cugeo_geometry_plan::{
    catalog::Operation, BoundExprKind, BoundRelation, BoundRelationKind, DataType, JoinKind,
    OccurrenceId, RelationId,
};
use std::collections::{BTreeMap, BTreeSet};

/// The families some spatial join or topology predicate executes as an
/// operand.
pub(super) const JOIN_OPERAND_FAMILIES: u32 = CUGEO_GEOMETRY_CUDF_FAMILY_POINT
    | CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING
    | CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON
    | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON;

/// The records of one point×region `RelationalJoin`.
#[derive(Clone, Debug)]
pub(super) struct JoinRoles {
    pub(super) kind: JoinKind,
    /// The driver: the first conjunct that is a spatial predicate over two
    /// per-row operands reading different join inputs.
    pub(super) operation: Operation,
    /// The other conjuncts of the condition, in written order.
    pub(super) residuals: Vec<OccurrenceId>,
    /// SQL operand position (0 or 1) of the Point operand.
    pub(super) point_operand: usize,
    /// Whether the Point operand reads the join's left input.
    pub(super) point_left: bool,
    pub(super) point_read: RelationId,
    pub(super) region_read: RelationId,
    /// The join inputs on the Point and on the region side.
    pub(super) point_input: RelationId,
    pub(super) region_input: RelationId,
    pub(super) radius: Option<Radius>,
}

/// A spatial `RelationalJoin` whose lineage evidence does not decide which
/// Read is the Point side, a keyless Point×Point ST_DWithin join, or a
/// topology join of two decided region sides. The SPATIAL_JOIN stage
/// takes the roles from the families it observes in the decoded operands
/// (two Points: it grids the resident side and probes the other; two
/// regions: it indexes the resident side and pairs every probe row with it
/// through the region-pair cursor), so each undecided Read decodes with
/// the family-discovering decode and is resident. Operand columns decided
/// one family on both sides ([`Self::family`]) decode as that family, and
/// one side may stream (requirements.rs).
#[derive(Clone, Debug)]
pub(super) struct ObservedJoin {
    pub(super) kind: JoinKind,
    pub(super) operation: Operation,
    pub(super) residuals: Vec<OccurrenceId>,
    /// The Reads of the SQL operands, in SQL order.
    pub(super) reads: [RelationId; 2],
    /// The decoded columns of the SQL operands, in SQL order.
    pub(super) columns: [Column; 2],
    /// The join's (left, right) inputs.
    pub(super) inputs: [RelationId; 2],
    pub(super) radius: Option<Radius>,
    /// The family both operand columns are decided (declared, observed or
    /// derived), if one is.
    pub(super) family: Option<Fam>,
}

/// A keyless Point×Point join of two decided Point columns
/// ([`Analysis::point_point_joins`]).
pub(super) struct PointPointJoin {
    pub(super) join: RelationId,
    /// The operand Reads under the join's (left, right) inputs.
    pub(super) reads: [RelationId; 2],
    /// The join's (left, right) input relations.
    pub(super) inputs: [RelationId; 2],
    /// The join preserves its left input's rows (LEFT, SEMI or ANTI): a
    /// match state over them spans every run.
    pub(super) left_join: bool,
    /// An ST_DWithin join: its grid side may arrive in row-range
    /// partitions. A topology join indexes its resident side whole.
    pub(super) partitionable: bool,
}

/// Select's view of one `RelationalJoin`.
#[derive(Clone, Debug)]
pub(super) enum JoinStatus {
    /// Inner, condition TRUE, one side zero-or-one (CONSTANT_JOIN).
    Constant,
    Spatial(JoinRoles),
    /// A topology join over a computed operand whose operands pair as one
    /// Point and one region operand or as two region operands
    /// ([`Analysis::classify_computed_joins`]); source decode families are
    /// independent of operand result families. Native evaluates the original
    /// operands and pairs them by the families it observes. `region_input`
    /// is resident: the region operand's input, or of two region operands
    /// the computed one's input. Two computed regions may probe either side.
    Computed {
        region_input: Option<RelationId>,
        /// Of two region operands, their Reads under the join's (left,
        /// right) inputs, none for a computed operand: a source column's
        /// side probes the resident computed side and may stream.
        region_pair: Option<[Option<RelationId>; 2]>,
    },
    Observed(ObservedJoin),
    /// Inner, one or more field equalities, no point×region driver.
    Equi(super::equi::EquiRoles),
    NotExecutable(String, String),
}

/// A join's driver conjunct.
pub(super) struct DriverCall {
    conjunct: OccurrenceId,
    operation: Operation,
    operands: [OccurrenceId; 2],
    /// Whether the first SQL operand reads the join's left input.
    first_left: bool,
    radius: Option<Radius>,
}

/// One non-constant Inner or Left join and the Reads its driver decodes.
pub(super) struct Driver {
    pub(super) join: RelationId,
    pub(super) left: RelationId,
    pub(super) right: RelationId,
    kind: JoinKind,
    condition: OccurrenceId,
    call: DriverCall,
    pub(super) reads: [RelationId; 2],
    /// The decoded columns of the SQL operands, in SQL order.
    pub(super) columns: [Column; 2],
}

impl Driver {
    /// The driver conjunct of the join condition.
    pub(super) fn conjunct(&self) -> OccurrenceId {
        self.call.conjunct
    }

    /// (Point Read, region Read) when the Point operand reads the left
    /// input exactly when `point_left`.
    pub(super) fn reads_with_point_left(&self, point_left: bool) -> (RelationId, RelationId) {
        if self.call.first_left == point_left {
            (self.reads[0], self.reads[1])
        } else {
            (self.reads[1], self.reads[0])
        }
    }

    /// (Point column, region column), as [`Self::reads_with_point_left`].
    pub(super) fn columns_with_point_left(&self, point_left: bool) -> (&Column, &Column) {
        if self.call.first_left == point_left {
            (&self.columns[0], &self.columns[1])
        } else {
            (&self.columns[1], &self.columns[0])
        }
    }
}

impl Analysis<'_> {
    /// A spatial call over two per-row operands (the join driver, a
    /// per-pair residual in the join condition, a FILTER/PROJECT over PAIRS,
    /// or two columns of one row, such as one column against itself),
    /// evaluated pair by pair over the rows of its relation. A topology
    /// predicate pairs any two Point, LineString, Polygon or MultiPolygon
    /// operands, whichever families each decodes; ST_DWithin and
    /// ST_Distance measure any two families. An undecided column decodes as
    /// a Point (or, on an observed join's Read, with the family-discovering
    /// decode), and the stage refuses a pair whose observed families it does
    /// not execute. ST_Intersects reads each computed operand's row family,
    /// including ST_MakeValid results; ST_Contains admits computed Polygon
    /// and MultiPolygon results only.
    pub(super) fn check_pair_call(
        &self,
        occurrence: OccurrenceId,
        operation: Operation,
        arguments: &[OccurrenceId],
    ) -> Result<(), Verdict> {
        let refuse =
            |reason: String| Err(Verdict::NotExecutable(operation.id().to_owned(), reason));
        for operand in arguments.iter().take(2) {
            if self.operand_read(*operand).is_some() {
                continue;
            }
            if operation == Operation::Intersects {
                continue;
            }
            if !matches!(operation, Operation::Intersects | Operation::Contains) {
                return refuse(
                    "a computed per-row operand pairs only in ST_Intersects and ST_Contains; \
                     other spatial calls need per-row source operands"
                        .to_owned(),
                );
            }
            let mask = match self.expression(*operand).map(|e| &e.value_type.data) {
                Some(DataType::Geometry(geometry)) => family_mask(&geometry.families),
                _ => 0,
            };
            if mask == 0
                || mask
                    & !(CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON
                        | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON)
                    != 0
            {
                return refuse(format!(
                    "a computed operand's result type holds {}; a computed per-pair operand pairs as Polygon and MultiPolygon rows",
                    super::knn::family_names(mask)
                ));
            }
        }
        // Distance and DWithin measure any two families pair by pair.
        if operation == Operation::Distance {
            return Ok(());
        }
        if operation == Operation::DWithin {
            return if arguments.get(2).is_none_or(|r| !self.radius_operand(*r)) {
                refuse("needs a FLOAT64 radius".to_owned())
            } else {
                Ok(())
            };
        }
        match arguments.iter().take(2).find_map(|operand| {
            self.unexecutable_operand(
                Demand::Call(occurrence),
                *operand,
                JOIN_OPERAND_FAMILIES,
                false,
            )
        }) {
            Some(evidence) => refuse(format!(
                "{evidence}; a per-pair topology predicate pairs Point, LineString, Polygon and MultiPolygon operands"
            )),
            None => Ok(()),
        }
    }
}

/// Join roles: each join's driver, its status from the solved column
/// families (solver.rs), and the grouping-key evidence the solver reads.
impl<'a> Analysis<'a> {
    /// The family a computed join operand of a `join` pairs as, from its
    /// canonical family bounds: a result type of Points only or of Polygons
    /// and MultiPolygons only; in an INNER join, also a result type within
    /// Point, LineString, Polygon and MultiPolygon whose producer stores
    /// every row in the region layout ([`Self::region_storage`]), which pairs
    /// as region rows (the stage pairs a Point side with them, or indexes the
    /// resident side for the region-pair cursor when they hold a
    /// LineString); under ST_Intersects, also a result stored as WKB, which
    /// the stage converts to region rows of the same point set
    /// (topology_operand).
    /// Else, for a decoded source column, its solved family (a
    /// declaration or observation admitting no Point solves it a region,
    /// [`Fam::bounded_by`]), or the per-row Point default when no evidence
    /// decides it. None for any other computed result and for a column
    /// decoded with the family-discovering decode, read by a constant, or on
    /// an observed join's Read.
    fn operand_family(
        &self,
        operand: OccurrenceId,
        join: JoinKind,
        operation: Operation,
    ) -> Option<Fam> {
        if let DataType::Geometry(geometry) = &self.expression(operand)?.value_type.data {
            let mask = family_mask(&geometry.families);
            if mask == CUGEO_GEOMETRY_CUDF_FAMILY_POINT {
                return Some(Fam::Point);
            }
            if mask != 0
                && mask
                    & !(CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON
                        | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON)
                    == 0
            {
                return Some(Fam::Region);
            }
            if operation == Operation::Intersects && self.region_storage(operand, operation) {
                return Some(Fam::Region);
            }
            if join == JoinKind::Inner
                && mask != 0
                && mask & !JOIN_OPERAND_FAMILIES == 0
                && self.region_storage(operand, operation)
            {
                return Some(Fam::Region);
            }
        }
        let column = self.row_column(self.unlabeled(operand))?;
        self.families.get(&column).copied().or_else(|| {
            (!self.discovered.contains(&column)
                && !self.constant_column(&column)
                && !self.observed_read(column.0))
            .then_some(Fam::Point)
        })
    }

    /// `operand` without the ST_SetSRID calls around it: a label changes only
    /// the SRID, so the labeled rows hold the families of the rows labeled.
    fn unlabeled(&self, mut operand: OccurrenceId) -> OccurrenceId {
        while let Some((Operation::SetSrid, arguments)) = self.call(operand) {
            operand = arguments[0];
        }
        operand
    }

    /// Whether `operand` stores region rows, including degenerate and EMPTY
    /// boxes, or stores WKB that `operation` converts to region rows.
    /// Region-only producers may return non-areal families in WKB; Intersects
    /// converts those rows independently of their result family bounds.
    fn region_storage(&self, operand: OccurrenceId, operation: Operation) -> bool {
        self.producing_call(operand).is_some_and(|producer| {
            producer == Operation::Envelope
                || (operation == Operation::Intersects && reads_region_operands(producer))
        })
    }

    /// Classifies expression joins after source families have been solved.
    /// A topology predicate over a computed operand executes on the
    /// SPATIAL_JOIN when its operands pair as one Point and one region
    /// operand or as two region operands ([`Self::operand_family`]): the
    /// stage pairs a Point side with region rows, or indexes the resident
    /// side's regions and probes them with the other side's through the
    /// region-pair cursor. A computed pair that does not qualify for
    /// `JoinStatus::Computed` falls back to `equi_status` in `drivers`,
    /// allowing an equi join or cross join with a residual predicate.
    /// An operand declared, or bound by statistics over every row group,
    /// to hold no family a join executes is refused here.
    pub(super) fn classify_computed_joins(&mut self) {
        for relation in &self.plan.graph().relations {
            let BoundRelationKind::Join {
                left,
                right,
                join,
                condition,
            } = relation.kind
            else {
                continue;
            };
            if !matches!(
                join,
                JoinKind::Inner | JoinKind::Left | JoinKind::Semi | JoinKind::Anti
            ) {
                continue;
            }
            let Some(call) = self.join_driver(left, right, condition) else {
                continue;
            };
            if !is_topology(call.operation)
                || call
                    .operands
                    .iter()
                    .any(|operand| self.is_constant(*operand, relation.id))
                || call
                    .operands
                    .iter()
                    .all(|operand| self.row_column(*operand).is_some())
            {
                continue;
            }
            let computed = call
                .operands
                .map(|operand| self.operand_read(operand).is_none());
            // The fixed resident operand in SQL order, if any.
            let mut families = call
                .operands
                .map(|operand| self.operand_family(operand, join, call.operation));
            // Converted region rows pair with a decoded column of undecided
            // families (an observed Read); the computed side stays resident.
            if call.operation == Operation::Intersects
                && call
                    .operands
                    .iter()
                    .any(|operand| self.region_storage(*operand, call.operation))
            {
                for (family, operand) in families.iter_mut().zip(call.operands) {
                    if self.operand_read(operand).is_some() {
                        family.get_or_insert(Fam::Region);
                    }
                }
            }
            let resident_first = match families {
                [Some(Fam::Point), Some(Fam::Region)] => Some(false),
                [Some(Fam::Region), Some(Fam::Point)] => Some(true),
                // A single computed region stays resident. Two computed
                // regions may probe either side; the right input is
                // collected when both page.
                [Some(Fam::Region), Some(Fam::Region)] => match computed {
                    [true, false] => Some(true),
                    [false, true] => Some(false),
                    [true, true] => None,
                    [false, false] => Some(!call.first_left),
                },
                _ => continue,
            };
            if let Some(evidence) = call.operands.into_iter().find_map(|operand| {
                self.unexecutable_operand(
                    Demand::JoinSides(relation.id),
                    operand,
                    JOIN_OPERAND_FAMILIES,
                    false,
                )
            }) {
                let refusal = (
                    call.operation.id().to_owned(),
                    format!(
                        "{evidence}; a spatial join operand is a Point, LineString, Polygon or MultiPolygon geometry"
                    ),
                );
                self.pair_calls.insert(call.conjunct, Err(refusal.clone()));
                self.joins
                    .insert(relation.id, JoinStatus::NotExecutable(refusal.0, refusal.1));
                continue;
            }
            let region_input = resident_first.map(|first| {
                if first == call.first_left {
                    left
                } else {
                    right
                }
            });
            for (operand, computed) in call.operands.into_iter().zip(computed) {
                if computed {
                    self.discovered.extend(
                        self.decode_dependencies(operand)
                            .into_iter()
                            .filter(|column| !self.families.contains_key(column)),
                    );
                }
            }
            let region_pair = (families == [Some(Fam::Region); 2]).then(|| {
                let [first, second] = call
                    .operands
                    .map(|operand| self.operand_read(operand).map(|column| column.0));
                if call.first_left {
                    [first, second]
                } else {
                    [second, first]
                }
            });
            self.pair_calls.insert(call.conjunct, Ok(()));
            self.joins.insert(
                relation.id,
                JoinStatus::Computed {
                    region_input,
                    region_pair,
                },
            );
        }
    }

    /// Whether a computed region's resident supplying input depends on `read`.
    pub(super) fn computed_region_read(&self, read: RelationId) -> bool {
        self.joins.values().any(|status| {
            matches!(status,
            JoinStatus::Computed { region_input: Some(input), .. } if self.reads_under(*input, read))
        })
    }

    /// Whether `read` supplies one of two computed region operands whose
    /// rows may probe the other input's resident index.
    pub(super) fn computed_region_probe_read(&self, read: RelationId) -> bool {
        self.joins.iter().any(|(join, status)| {
            let BoundRelationKind::Join {
                left,
                right,
                condition,
                ..
            } = self.relations[join].kind
            else {
                return false;
            };
            matches!(
                status,
                JoinStatus::Computed {
                    region_pair: Some([None, None]),
                    ..
                }
            ) && self
                .join_driver(left, right, condition)
                .is_some_and(|call| {
                    call.operands.iter().any(|operand| {
                        self.decode_dependencies(*operand)
                            .iter()
                            .any(|column| column.0 == read)
                    })
                })
        })
    }

    /// Whether `read` is an operand Read of a join whose sides the stage
    /// observes.
    pub(super) fn observed_read(&self, read: RelationId) -> bool {
        self.observed_pairs
            .iter()
            .any(|(a, b)| *a == read || *b == read)
    }

    /// The driver of a non-constant join's condition, if any: the first
    /// spatial predicate over two operands reading different inputs.
    pub(super) fn join_driver(
        &self,
        left: RelationId,
        right: RelationId,
        condition: OccurrenceId,
    ) -> Option<DriverCall> {
        self.conjuncts(condition).into_iter().find_map(|conjunct| {
            let (operation, arguments) = self.call(conjunct)?;
            if !(is_topology(operation) || operation == Operation::DWithin) {
                return None;
            }
            if !self.planar_pair(arguments) {
                return None;
            }
            let (a, b) = (*arguments.first()?, *arguments.get(1)?);
            let radius = if operation == Operation::DWithin {
                Some(self.radius_literal(*arguments.get(2)?)?)
            } else {
                None
            };
            let (side_a, side_b) = (
                self.input_side(a, left, right)?,
                self.input_side(b, left, right)?,
            );
            (side_a != side_b).then_some(DriverCall {
                conjunct,
                operation,
                operands: [a, b],
                first_left: side_a,
                radius,
            })
        })
    }

    /// Whether `driver` is an ST_DWithin beside an equality key of an inner
    /// join: unless its sides are decided point×region it runs as that
    /// key's EQUI_JOIN residual ([`Self::join_status`]).
    pub(super) fn keyed_dwithin(&self, driver: &Driver) -> bool {
        driver.call.operation == Operation::DWithin
            && self.keyed(driver.left, driver.right, driver.condition)
            && matches!(
                self.equi_status(driver.left, driver.right, driver.kind, driver.condition),
                JoinStatus::Equi(_)
            )
    }

    /// The non-constant joins' drivers; every other join gets its status.
    pub(super) fn drivers(&mut self) -> Vec<Driver> {
        let graph = self.plan.graph();
        let mut drivers = Vec::new();
        for relation in &graph.relations {
            let BoundRelationKind::Join {
                left,
                right,
                join,
                condition,
            } = &relation.kind
            else {
                continue;
            };
            let status = if self.constant_join(relation.id) {
                JoinStatus::Constant
            } else if !matches!(
                join,
                JoinKind::Inner | JoinKind::Left | JoinKind::Semi | JoinKind::Anti
            ) {
                JoinStatus::NotExecutable(
                    "JOIN".to_owned(),
                    format!("a {join:?} join has no stage implementation"),
                )
            } else if let Some(call) = self.join_driver(*left, *right, *condition) {
                match (
                    self.operand_read(call.operands[0]),
                    self.operand_read(call.operands[1]),
                ) {
                    (Some(a), Some(b)) => {
                        drivers.push(Driver {
                            join: relation.id,
                            left: *left,
                            right: *right,
                            kind: *join,
                            condition: *condition,
                            call,
                            reads: [a.0, b.0],
                            columns: [a, b],
                        });
                        continue;
                    }
                    _ => self.equi_status(*left, *right, *join, *condition),
                }
            } else {
                self.equi_status(*left, *right, *join, *condition)
            };
            self.joins.insert(relation.id, status);
        }
        drivers
    }

    pub(super) fn join_status(
        &self,
        driver: &Driver,
        families: &BTreeMap<Column, Fam>,
        contested: &BTreeSet<Column>,
        constant_only: &BTreeSet<Column>,
    ) -> JoinStatus {
        let reads = driver.reads;
        let columns = &driver.columns;
        let operation = driver.call.operation;
        // A column declared, or bound by statistics over every row group, to
        // hold only families no join operand executes (MultiPoint,
        // MultiLineString, GeometryCollection) is refused here rather than
        // by the decode of its first row.
        if let Some(evidence) = driver.call.operands.into_iter().find_map(|operand| {
            self.unexecutable_operand(
                Demand::JoinSides(driver.join),
                operand,
                JOIN_OPERAND_FAMILIES,
                false,
            )
        }) {
            return JoinStatus::NotExecutable(
                operation.id().to_owned(),
                format!(
                    "{evidence}; a spatial join operand is a Point, LineString, Polygon or MultiPolygon geometry"
                ),
            );
        }
        let sides = (families.get(&columns[0]), families.get(&columns[1]));
        let point_region = matches!(
            sides,
            (Some(Fam::Point), Some(Fam::Region)) | (Some(Fam::Region), Some(Fam::Point))
        );
        if operation == Operation::DWithin
            && !point_region
            && !columns.iter().any(|column| constant_only.contains(column))
        {
            // Not a decided point×region join: with an equality key the
            // EQUI_JOIN runs and the DWithin is its per-pair residual, which
            // is Point×Point or point×region over the families observed.
            if self.keyed(driver.left, driver.right, driver.condition) {
                if let equi @ JoinStatus::Equi(_) =
                    self.equi_status(driver.left, driver.right, driver.kind, driver.condition)
                {
                    return equi;
                }
            }
            // Without one, two Point sides (or two decodes of one source
            // column, hence one family) run as a SPATIAL_JOIN that grids
            // one side's Points and probes the other's (another join's
            // PAIRS pages probe; when both sides would page, one is
            // materialized); the stage observes the families and pairs
            // region rows through the region-pair cursor instead.
            let point_point =
                sides == (Some(&Fam::Point), Some(&Fam::Point)) || self.same_source_column(driver);
            if point_point {
                return JoinStatus::Observed(ObservedJoin {
                    kind: driver.kind,
                    operation,
                    residuals: self.residuals(driver),
                    reads,
                    columns: *columns,
                    inputs: [driver.left, driver.right],
                    radius: driver.call.radius,
                    family: (sides == (Some(&Fam::Point), Some(&Fam::Point))).then_some(Fam::Point),
                });
            }
        }
        match sides {
            (Some(Fam::Point), Some(Fam::Region)) | (Some(Fam::Region), Some(Fam::Point)) => {
                let point_operand = usize::from(families[&columns[0]] == Fam::Region);
                let point_left = (point_operand == 0) == driver.call.first_left;
                // A region side derived from another join's PAIRS is
                // materialized (materialize.rs).
                let region_input = if point_left {
                    driver.right
                } else {
                    driver.left
                };
                JoinStatus::Spatial(JoinRoles {
                    kind: driver.kind,
                    operation,
                    residuals: self.residuals(driver),
                    point_operand,
                    point_left,
                    point_read: reads[point_operand],
                    region_read: reads[1 - point_operand],
                    point_input: if point_left {
                        driver.left
                    } else {
                        driver.right
                    },
                    region_input,
                    radius: driver.call.radius,
                })
            }
            // Two region sides: a topology predicate or ST_DWithin (its
            // boxes expanded by the radius, refined by the exact distance)
            // pairs them through the region-pair cursor, the resident side
            // indexed once and the other side's rows (streamed, or another
            // join's PAIRS pages) probing it, indexed per run. When both
            // sides would page, one is materialized.
            (Some(Fam::Region), Some(Fam::Region)) if pairs_regions(operation) => {
                JoinStatus::Observed(ObservedJoin {
                    kind: driver.kind,
                    operation,
                    residuals: self.residuals(driver),
                    reads,
                    columns: *columns,
                    inputs: [driver.left, driver.right],
                    radius: driver.call.radius,
                    family: Some(Fam::Region),
                })
            }
            (Some(Fam::Region), Some(Fam::Region)) => JoinStatus::NotExecutable(
                operation.id().to_owned(),
                "both spatial join operands are region sides; a region×region join executes ST_Intersects, ST_Contains, ST_Within, ST_Covers, ST_CoveredBy, ST_Touches or ST_DWithin"
                    .to_owned(),
            ),
            // Two Point sides under a topology predicate: the region-pair
            // cursor indexes the resident side's Points as single-vertex
            // rows and probes them with the other side's (ST_DWithin ran
            // above).
            (Some(Fam::Point), Some(Fam::Point)) => JoinStatus::Observed(ObservedJoin {
                kind: driver.kind,
                operation,
                residuals: self.residuals(driver),
                reads,
                columns: *columns,
                inputs: [driver.left, driver.right],
                radius: driver.call.radius,
                family: Some(Fam::Point),
            }),
            // Undecided sides: the stage observes them. A column only
            // constants read is no per-row operand. Occurrence-local WKB
            // decodes are per-row operands whose families the stage observes.
            // Under a topology predicate one side may be another join's PAIRS:
            // its pages move, and the stage pairs them as the Point side of a
            // point×region join or as region rows probing the resident
            // side's region index (when both would page, one is
            // materialized; under another predicate every paged side is).
            _ if columns.iter().any(|column| constant_only.contains(column)) => {
                JoinStatus::NotExecutable(
                    "SPATIAL_JOIN".to_owned(),
                    if columns.iter().any(|column| contested.contains(column)) {
                        "the Point and region evidence of the spatial join disagrees and one side is not a resident per-row source".to_owned()
                    } else {
                        "the Point and region sides of the spatial join are undetermined and one side is not a resident per-row source".to_owned()
                    },
                )
            }
            // Both operands decode one source column, so the pairs are never
            // one Point and one region: a topology predicate pairs its rows
            // as two region-layout operands (a mixed column's Points
            // included), which the stage observes.
            _ if self.same_source_column(driver) && !is_topology(operation) => {
                JoinStatus::NotExecutable(
                    "SPATIAL_JOIN".to_owned(),
                    "both spatial join operands decode the same source column; a point×region join needs one of each"
                        .to_owned(),
                )
            }
            _ => JoinStatus::Observed(ObservedJoin {
                kind: driver.kind,
                operation,
                residuals: self.residuals(driver),
                reads,
                columns: *columns,
                inputs: [driver.left, driver.right],
                radius: driver.call.radius,
                family: None,
            }),
        }
    }

    /// Every keyless Point×Point join whose operand columns are both
    /// decided Points: the SPATIAL_JOIN grids (ST_DWithin) or indexes (a
    /// topology predicate) one side's Points and probes them with the
    /// other's, so either side may stream while the other is resident.
    pub(super) fn point_point_joins(&self) -> Vec<PointPointJoin> {
        self.joins
            .iter()
            .filter_map(|(join, status)| match status {
                JoinStatus::Observed(observed) if observed.family == Some(Fam::Point) => {
                    let [a, b] = observed.reads;
                    Some(PointPointJoin {
                        join: *join,
                        reads: if self.reads_under(observed.inputs[0], a) {
                            [a, b]
                        } else {
                            [b, a]
                        },
                        inputs: observed.inputs,
                        left_join: observed.kind != JoinKind::Inner,
                        partitionable: observed.operation == Operation::DWithin,
                    })
                }
                _ => None,
            })
            .collect()
    }

    /// Every topology join of two decided region sides, as its operand
    /// Reads under the join's (left, right) inputs (none for a computed
    /// operand). A single computed operand stays resident; two computed
    /// operands may probe either side's resident index. The right input is
    /// collected when both page.
    pub(super) fn region_region_joins(&self) -> Vec<[Option<RelationId>; 2]> {
        self.joins
            .values()
            .filter_map(|status| match status {
                JoinStatus::Observed(observed) if observed.family == Some(Fam::Region) => {
                    let [a, b] = observed.reads;
                    Some(if self.reads_under(observed.inputs[0], a) {
                        [Some(a), Some(b)]
                    } else {
                        [Some(b), Some(a)]
                    })
                }
                JoinStatus::Computed {
                    region_pair: Some(reads),
                    ..
                } => Some(*reads),
                _ => None,
            })
            .collect()
    }

    /// Whether `a` and `b` lie under opposite inputs of one join that emits
    /// pairs (not SEMI or ANTI) and whose condition includes a spatial
    /// predicate: a spatial join, or an equality join with a spatial
    /// residual.
    pub(super) fn pair_join_partners(&self, a: RelationId, b: RelationId) -> bool {
        self.joins.values().any(|status| {
            let (kind, [one, other]) = match status {
                JoinStatus::Spatial(roles) => (roles.kind, [roles.point_input, roles.region_input]),
                JoinStatus::Observed(observed) => (observed.kind, observed.inputs),
                JoinStatus::Equi(roles)
                    if roles.residuals.iter().any(|residual| {
                        self.call(*residual)
                            .is_some_and(|(operation, _)| is_spatial_pair(operation))
                    }) =>
                {
                    (roles.kind, [roles.left, roles.right])
                }
                _ => return false,
            };
            let under = |x, y| self.reads_under(one, x) && self.reads_under(other, y);
            !matches!(kind, JoinKind::Semi | JoinKind::Anti) && (under(a, b) || under(b, a))
        })
    }

    /// Whether a join may hold `read`'s regions whole: `read` is the region
    /// side of a point×region join, which the stage indexes and probes with
    /// every Point, or an operand Read of a join whose sides the stage
    /// observes with no family decided for both, which indexes whichever
    /// side the observed families make the region side.
    pub(super) fn resident_region_read(&self, read: RelationId) -> bool {
        self.joins.values().any(|status| match status {
            JoinStatus::Spatial(roles) => roles.region_read == read,
            JoinStatus::Observed(observed) => {
                observed.family.is_none() && observed.reads.contains(&read)
            }
            _ => false,
        })
    }

    /// The evidence that `operand` holds no family in `executable`: its
    /// declaration, or Parquet statistics covering every row group (a bound
    /// on every non-NULL row, so the decode would refuse the first one).
    /// With `declared_within`, a declaration naming any family outside
    /// `executable` is evidence too, for a caller whose layouts hold no such
    /// row beside executable ones. `None` unless `demand` provably evaluates every row of the Read
    /// `operand` decodes ([`Self::demands_every_read_row`]): any other use
    /// plans, and its rows decide at run time.
    pub(super) fn unexecutable_operand(
        &self,
        demand: Demand,
        operand: OccurrenceId,
        executable: u32,
        declared_within: bool,
    ) -> Option<String> {
        if !self.demands_every_read_row(demand, operand) {
            return None;
        }
        if self.declared_family(operand).is_some_and(|mask| {
            mask != 0 && (mask & executable == 0 || declared_within && mask & !executable != 0)
        }) {
            return Some(self.family_evidence(operand, None));
        }
        let column = self.operand_read(operand)?;
        let observed = self.observed_family(&column).filter(|observed| {
            observed.coverage == ObservedCoverage::Complete
                && observed.mask != 0
                && observed.mask & executable == 0
        })?;
        Some(format!(
            "{}.{} holds only {} by the Parquet statistics of every row group",
            self.read_input(column.0),
            self.column_name(&column),
            super::knn::family_names(observed.mask)
        ))
    }

    /// The operand column the driver's join reads from another join's
    /// PAIRS, when exactly one of its inputs carries PAIRS.
    pub(super) fn paged_column(&self, driver: &Driver) -> Option<Column> {
        let paged_left = match (
            self.carries_pairs(driver.left),
            self.carries_pairs(driver.right),
        ) {
            (true, false) => true,
            (false, true) => false,
            _ => return None,
        };
        // The Point column of `columns_with_point_left(true)` reads the left
        // input.
        Some(*driver.columns_with_point_left(paged_left).0)
    }

    /// Whether both driver operands decode one source column (one family).
    pub(super) fn same_source_column(&self, driver: &Driver) -> bool {
        let [a, b] = driver.call.operands.map(|operand| {
            self.operand_read(operand)
                .and_then(|column| self.source_column(&column))
        });
        a.is_some() && a == b
    }

    fn residuals(&self, driver: &Driver) -> Vec<OccurrenceId> {
        self.conjuncts(driver.condition)
            .into_iter()
            .filter(|c| *c != driver.call.conjunct)
            .collect()
    }

    /// The keys of the first non-empty-keyed Aggregate reached from this
    /// join through single-consumer Filter/Project relations.
    fn grouping_keys(&self, join: RelationId) -> Option<&'a [OccurrenceId]> {
        let mut relation = join;
        for _ in 0..=self.relations.len() {
            let [consumer] = self.consumer_relations.get(&relation)?.as_slice() else {
                return None;
            };
            let bound: &'a BoundRelation = *self.relations.get(consumer)?;
            match &bound.kind {
                BoundRelationKind::Filter { .. } | BoundRelationKind::Project { .. } => {
                    relation = *consumer;
                }
                BoundRelationKind::Aggregate { keys, .. } if !keys.is_empty() => {
                    return Some(keys.as_slice());
                }
                _ => return None,
            }
        }
        None
    }

    /// The join input (`true` = left) whose rows the grouping keys read:
    /// every field a key reads originates under that one input.
    pub(super) fn key_input_side(
        &self,
        join: RelationId,
        left: RelationId,
        right: RelationId,
    ) -> Option<bool> {
        let mut side = None;
        for key in self.grouping_keys(join)? {
            for field in self.fields_read(*key) {
                let (read, _) = self.origin_read(field)?;
                let here = if self.reads_under(left, read) {
                    true
                } else if self.reads_under(right, read) {
                    false
                } else {
                    return None;
                };
                if side.replace(here).is_some_and(|previous| previous != here) {
                    return None;
                }
            }
        }
        side
    }

    /// The operand (`true` = the one reading the left input) whose Read the
    /// grouping keys name: every key is a plain field of that one Read. A
    /// key computed from a Read's columns (e.g. a truncated timestamp)
    /// buckets its rows rather than naming them, and a key of another Read
    /// on the same input (a chained join) says nothing about this operand.
    pub(super) fn key_operand_side(&self, driver: &Driver) -> Option<bool> {
        let (left_read, right_read) = driver.reads_with_point_left(true);
        let mut side = None;
        for key in self.grouping_keys(driver.join)? {
            let Some(BoundExprKind::Field { field }) = self.expression(*key).map(|e| &e.kind)
            else {
                return None;
            };
            let (read, _) = self.origin_read(*field)?;
            let here = if read == left_read {
                true
            } else if read == right_read {
                false
            } else {
                return None;
            };
            if side.replace(here).is_some_and(|previous| previous != here) {
                return None;
            }
        }
        side
    }
}

/// The `join` parameter of a pair join: which rows it emits.
pub(super) fn join_name(kind: JoinKind) -> &'static str {
    match kind {
        JoinKind::Left => "left",
        JoinKind::Semi => "semi",
        JoinKind::Anti => "anti",
        _ => "inner",
    }
}

/// Descriptive SPATIAL_JOIN parameters (all from the join records).
pub(super) fn join_parameters(
    analysis: &Analysis<'_>,
    roles: &JoinRoles,
) -> BTreeMap<&'static str, String> {
    let mut parameters = BTreeMap::from([
        ("predicate", predicate_name(roles.operation)),
        ("join", join_name(roles.kind).to_owned()),
        (
            "orientation",
            if roles.point_operand == 0 {
                "point_region"
            } else {
                "region_point"
            }
            .to_owned(),
        ),
        (
            "point_input",
            if roles.point_left { "left" } else { "right" }.to_owned(),
        ),
        ("point", analysis.read_input(roles.point_read)),
        ("region", analysis.read_input(roles.region_read)),
        ("residuals", roles.residuals.len().to_string()),
        ("point_side", side_path(analysis, roles.point_input)),
        ("region_side", side_path(analysis, roles.region_input)),
    ]);
    if let Some(radius) = roles.radius {
        parameters.insert("radius", radius.to_string());
    }
    parameters
}

/// Descriptive SPATIAL_JOIN parameters of a join whose Point side the stage
/// observes: `point` and `region` are `observed`, as is `orientation` unless
/// both sides are decided regions (`region_region`).
pub(super) fn observed_join_parameters(
    analysis: &Analysis<'_>,
    observed: &ObservedJoin,
) -> BTreeMap<&'static str, String> {
    let mut parameters = BTreeMap::from([
        ("predicate", predicate_name(observed.operation)),
        ("join", join_name(observed.kind).to_owned()),
        (
            "orientation",
            if observed.family == Some(Fam::Region) {
                "region_region"
            } else {
                "observed"
            }
            .to_owned(),
        ),
        ("point", "observed".to_owned()),
        ("region", "observed".to_owned()),
        (
            "operands",
            format!(
                "{},{}",
                analysis.read_input(observed.reads[0]),
                analysis.read_input(observed.reads[1])
            ),
        ),
        ("residuals", observed.residuals.len().to_string()),
        ("left_side", side_path(analysis, observed.inputs[0])),
        ("right_side", side_path(analysis, observed.inputs[1])),
    ]);
    if let Some(radius) = observed.radius {
        parameters.insert("radius", radius.to_string());
    }
    parameters
}

/// How a join input is derived, down to its Read, a breaker or PAIRS, e.g.
/// `filter(spatial)>read` (a region prefilter), `project>top_k` (Q4's Point
/// side), `filter>pairs` (a chained join) or `materialized>pairs` (PAIRS
/// collected for a side that must be resident).
pub(super) fn side_path(analysis: &Analysis<'_>, mut relation: RelationId) -> String {
    let mut path = Vec::new();
    if analysis.materialized.contains(&relation) {
        path.push("materialized");
    }
    for _ in 0..=analysis.relations.len() {
        let Some(bound) = analysis.relations.get(&relation) else {
            break;
        };
        let (step, next) = match &bound.kind {
            BoundRelationKind::Read { .. } => ("read", None),
            BoundRelationKind::Filter { input, condition } => {
                let spatial = analysis.conjuncts(*condition).into_iter().any(|c| {
                    analysis
                        .call(c)
                        .is_some_and(|(operation, _)| is_spatial_pair(operation))
                });
                (
                    if spatial { "filter(spatial)" } else { "filter" },
                    Some(*input),
                )
            }
            BoundRelationKind::Project { input, .. } => ("project", Some(*input)),
            BoundRelationKind::Limit { .. } | BoundRelationKind::Sort { .. } => ("top_k", None),
            BoundRelationKind::Join { .. } if !analysis.constant_join(relation) => ("pairs", None),
            BoundRelationKind::KnnJoin { .. } => ("pairs", None),
            BoundRelationKind::Aggregate { .. } => ("groups", None),
            _ => ("other", None),
        };
        path.push(step);
        match next {
            Some(input) => relation = input,
            None => break,
        }
    }
    path.join(">")
}

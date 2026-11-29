// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Geometry column families: the evidence that decides whether each
//! decoded column is a Point or a region side ([`Solver`]), applied in
//! strength order by [`Analysis::infer_families`].

use super::analysis::{is_spatial_pair, is_topology, reads_region_operands, Analysis};
use super::joins::JoinStatus;
use super::JoinSides;
use crate::data::c_abi::{
    family_mask, CUGEO_GEOMETRY_CUDF_FAMILY_GEOMETRYCOLLECTION as FAMILY_COLLECTION,
    CUGEO_GEOMETRY_CUDF_FAMILY_POINT as FAMILY_POINT,
};
use cugeo_geometry_plan::{
    catalog::Operation, BoundExprKind, DataType, FieldId, OccurrenceId, RelationId,
};
use std::collections::{BTreeMap, BTreeSet};

/// The decoded geometry family of one Read's per-row operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fam {
    Point,
    Region,
}

impl Fam {
    /// The family a column decodes as when `mask` (`CUGEO_GEOMETRY_CUDF_FAMILY_*` bits,
    /// declared or observed) bounds every row: Point when it admits only
    /// Points, region when it admits neither Point nor GeometryCollection.
    /// A GeometryCollection needs WKB storage; its decode, like one admitting
    /// Points beside other families, discovers the layout from the records.
    /// An empty mask establishes no family.
    pub(super) const fn bounded_by(mask: u32) -> Option<Self> {
        if mask == FAMILY_POINT {
            Some(Self::Point)
        } else if mask != 0 && mask & (FAMILY_POINT | FAMILY_COLLECTION) == 0 {
            Some(Self::Region)
        } else {
            None
        }
    }
}

/// One decoded geometry column of one Read: the Read and its field. Families
/// are solved per column, so one table may hold Point and region columns.
pub(super) type Column = (RelationId, FieldId);

/// The operand column of a join driver that the join reads from another
/// join's PAIRS (a chained join), if one is. Such a side arrives page by
/// page, so it is never a point×region join's region side: a region there
/// pairs only with another region, and decides nothing about the other
/// side.
pub(super) type Paged = Option<Column>;

/// Decided column families, the symmetric pairs between columns, the
/// columns only constants read (never per-row), the columns whose family is
/// declared, the columns whose lineage evidence disagrees, and the first
/// conflict between declared families.
#[derive(Default)]
pub(super) struct Solver {
    pub(super) families: BTreeMap<Column, Fam>,
    /// Symmetric pairs of per-row operands of different Reads, with the
    /// side a join reads from another join's PAIRS ([`Paged`]). Each
    /// predicate executes one Point and one region side, two Points or two
    /// region sides, so only query-shape evidence takes one side's family
    /// as the other side's opposite.
    opposite: Vec<(Column, Column, Paged)>,
    /// Pairs of one family: two decodes of one source column.
    same: Vec<(Column, Column)>,
    /// Decodes of a source column a topology predicate joins with itself:
    /// query-shape evidence never makes them Points, so without a declared
    /// or observed fact they decode with the family-discovering decode,
    /// which lays out Points and regions alike.
    self_joined: BTreeSet<Column>,
    excluded: BTreeSet<Column>,
    /// Set while declared evidence (and its propagation) is applied.
    declaring: bool,
    /// Whether one decided side of a symmetric pair makes the other side its
    /// opposite family. Off while declared and observed facts apply: the
    /// other side may hold the same family, which only its own facts tell.
    speculating: bool,
    declared: BTreeSet<Column>,
    contested: BTreeSet<Column>,
    conflict: Option<Column>,
}

impl Solver {
    /// Records `fam` for `column`. A declared family wins over lineage
    /// evidence; two declared families that disagree are a conflict; two
    /// lineage facts that disagree leave the column undecided (contested).
    pub(super) fn set(&mut self, column: &Column, fam: Fam) -> bool {
        if self.excluded.contains(column) || self.contested.contains(column) {
            return false;
        }
        if self.speculating && fam == Fam::Point && self.self_joined.contains(column) {
            return false;
        }
        match self.families.get(column) {
            Some(existing) if *existing != fam => {
                if self.declaring {
                    self.conflict.get_or_insert(*column);
                } else if !self.declared.contains(column) {
                    self.contest(column);
                }
                false
            }
            Some(_) => false,
            None => {
                self.families.insert(*column, fam);
                if self.declaring {
                    self.declared.insert(*column);
                }
                true
            }
        }
    }

    fn contest(&mut self, column: &Column) {
        self.families.remove(column);
        self.contested.insert(*column);
    }

    fn any_decided(&self, columns: &[Column]) -> bool {
        columns
            .iter()
            .any(|column| self.families.contains_key(column))
    }

    /// One decode of a source column decides its others. Once declared and
    /// observed facts are applied ([`Self::speculating`]), one decided side
    /// of a symmetric pair decides the other as the opposite family (no
    /// evidence shows it holds the same one, and a Point side may stream);
    /// before that a side decides nothing about the other. Two decided
    /// sides stay as they are: every pair of families executes.
    pub(super) fn propagate(&mut self) {
        let flip = |fam: Fam| match fam {
            Fam::Point => Fam::Region,
            Fam::Region => Fam::Point,
        };
        loop {
            let mut changed = false;
            for (a, b) in self.same.clone() {
                match (
                    self.families.get(&a).copied(),
                    self.families.get(&b).copied(),
                ) {
                    (Some(fa), None) => changed |= self.set(&b, fa),
                    (None, Some(fb)) => changed |= self.set(&a, fb),
                    _ => {}
                }
            }
            let opposite = if self.speculating {
                self.opposite.clone()
            } else {
                Vec::new()
            };
            for (a, b, paged) in opposite {
                match (
                    self.families.get(&a).copied(),
                    self.families.get(&b).copied(),
                ) {
                    // A paged side is a Point side or pairs with a region:
                    // as a region it decides nothing, and nothing makes it
                    // a region.
                    (Some(Fam::Region), None) if paged == Some(a) => {}
                    (Some(Fam::Point), None) if paged == Some(b) => {}
                    (None, Some(Fam::Region)) if paged == Some(b) => {}
                    (None, Some(Fam::Point)) if paged == Some(a) => {}
                    (Some(fa), None) => changed |= self.set(&b, flip(fa)),
                    (None, Some(fb)) => changed |= self.set(&a, flip(fb)),
                    _ => {}
                }
            }
            if !changed {
                break;
            }
        }
    }

    /// A decoded column with no family evidence of its own takes the family
    /// every decided column of its Read agrees on (none when they disagree
    /// or none is decided), then the symmetric pairs propagate it. This runs
    /// after all other evidence, so it never overrides a column's own facts.
    /// A column in `own` never inherits: its family comes from its own use or
    /// stays undecided.
    fn inherit(
        &mut self,
        columns: &BTreeMap<RelationId, BTreeSet<FieldId>>,
        own: &BTreeSet<Column>,
    ) {
        loop {
            let mut changed = false;
            for (read, names) in columns {
                let mut decided = names
                    .iter()
                    .filter_map(|field| self.families.get(&(*read, *field)).copied());
                let Some(first) = decided.next() else {
                    continue;
                };
                if decided.any(|fam| fam != first) {
                    continue;
                }
                for field in names {
                    let column = (*read, *field);
                    if !self.families.contains_key(&column) && !own.contains(&column) {
                        changed |= self.set(&column, first);
                    }
                }
            }
            self.propagate();
            if !changed {
                break;
            }
        }
    }
}

/// Point×region families and join roles: families and orientation come
/// from lineage, never from input position.
///
/// Each decoded column whose rows are per-row spatial operands is a Point or
/// a region side; one Read may hold columns of both. Evidence, strongest
/// first:
///
/// 1. declared families: GeoParquet `geometry_types` and Point-only
///    operators (`ST_X`/`ST_Y`), and a typed column's families; a column
///    declared to hold neither Point nor GeometryCollection is a region side
///    ([`Fam::bounded_by`]), and
///    one a GeoParquet declaration lets hold Points beside other families
///    is mixed, as an observed one is;
///    then observed families (observed.rs: what the data's statistics show),
///    which steps 2-6 never override;
/// 2. predicate direction: the operand positions of the converse predicates
///    (`CoveredBy(p, r)`, `Contains`/`Covers(r, p)`), unless the
///    region position is a side its join reads from another join's PAIRS
///    (a paged side is no point×region join's region side, so the
///    predicate pairs two regions there);
/// 3. grouping keys: a join whose output is aggregated by keys of exactly
///    one input groups by that input's rows, the region side;
/// 4. a join input derived row-locally from another spatial join's PAIRS
///    (a chained join) is the Point side: a point×region join's region side
///    must be resident, so a paged one is materialized (held whole instead
///    of one page at a time). The data refutes that by a refused
///    decode; a paged side then known to be a region decides nothing about
///    the other side (a topology predicate pairs it with region rows);
/// 5. a per-row operand compared with or measured against a constant is a
///    Point (the single-input point kernels; the data refutes it by a
///    refused decode, and ST_Distance / ST_DWithin then measure the region
///    rows), unless decided otherwise;
/// 6. a decoded column with no evidence of its own takes the family every
///    decided column of its Read agrees on, except an Intersects prefilter
///    column of a join operand's Read (undecided, it decodes with the
///    family-discovering decode: it may hold Points or regions whatever the
///    Read's other columns hold) and, when only declared families decide
///    join sides, a spatial join operand (undecided, the stage observes it).
///
/// After each step, a symmetric predicate (`Intersects`, `Touches`,
/// `DWithin`, or a converse predicate whose direction a declared or observed
/// family contradicts) over two per-row operands of different Reads pairs
/// one Point with one region side, two Points or two region sides, so two
/// decided sides stay as they are. One decided side makes the other its
/// opposite family only after steps 1 and 1b (the other side's own
/// declaration or observation may show either family), as query-shape
/// evidence: the data refutes that by a refused decode, after which the
/// adapter plans again with the column observed. Two decodes of one source column
/// in a `DWithin` or a topology predicate share one family instead (their
/// pairs are never one Point and one region, so no grouping-key or chain
/// evidence splits them), and an ST_DWithin beside an
/// equality key of its join (which runs as that EQUI_JOIN's per-pair
/// residual whatever its families, joins.rs) is no pairing, grouping-key or
/// chain evidence. A `Distance` between two per-row operands outside a KNN
/// join is weak (step 5) Point evidence for both; an overlay operand is weak
/// region evidence. A declared family wins over 2-6. Where the other
/// evidence disagrees (a predicate direction against grouping keys, or two
/// directions), the columns involved stay undecided; declared families that
/// disagree, or one source column decoded as a Point by one Read and as a
/// region by another, are NotExecutable, naming the column. The SPATIAL_JOIN
/// stage always takes the Point operand from the families it observes at
/// run time, and refuses a pair of operands that is neither one Point and
/// one Polygon/MultiPolygon side (a mixed column's Points included) nor two
/// geometries a region index holds (Points, LineStrings, Polygons and
/// MultiPolygons; ST_DWithin grids two Point columns); these families only
/// choose the decode and the streamed side. So a join whose
/// sides stay undecided is still a SPATIAL_JOIN ([`ObservedJoin`]): its
/// undecided Reads decode with the family-discovering decode, nothing
/// streams, and no fused stage (which needs the sides at planning) applies.
///
/// Only row-side work is evidence. An expression only constants evaluate
/// ([`Analysis::constant_work`]) runs over the decode the row side chooses,
/// so a column a constant reads and the row side also takes as an operand
/// gets its family from the row side alone; a column only constants read is
/// excluded (`Any`).
impl Analysis<'_> {
    pub(super) fn infer_families(&mut self) {
        let graph = self.plan.graph();
        let mut declared: Vec<(Column, Fam)> = Vec::new();
        // Columns a GeoParquet declaration lets hold Points beside other
        // families.
        let mut declared_mixed: BTreeSet<Column> = BTreeSet::new();
        // (column, family) of both operands of a converse predicate.
        let mut direction: Vec<([(Column, Fam); 2], Paged)> = Vec::new();
        let mut weak: Vec<(Column, Operation)> = Vec::new();
        let constant_only: BTreeSet<Column> = self
            .constant_columns
            .iter()
            .filter(|column| self.constant_only_column(column))
            .copied()
            .collect();
        let mut solver = Solver {
            excluded: constant_only.clone(),
            ..Solver::default()
        };
        let program_decoded = super::emptiness::program_decoded_fields(self);
        for relation in &graph.relations {
            let Some(fields) = program_decoded.get(&relation.id) else {
                continue;
            };
            solver.excluded.extend(
                relation
                    .fields
                    .iter()
                    .filter(|field| fields.contains(&field.field.name))
                    .map(|field| (relation.id, field.field.id)),
            );
        }
        let mut columns: BTreeMap<RelationId, BTreeSet<FieldId>> = BTreeMap::new();
        let drivers = self.drivers();
        // A DWithin driver beside an equality key runs as that key's
        // EQUI_JOIN residual whatever its families, so it is no evidence of
        // a point×region pair and takes none from grouping keys or chains.
        let keyed: BTreeSet<OccurrenceId> = drivers
            .iter()
            .filter(|driver| self.keyed_dwithin(driver))
            .map(|driver| driver.conjunct())
            .collect();
        // Join drivers whose direction a paged region side voids.
        let mut undirected: BTreeSet<OccurrenceId> = BTreeSet::new();
        let paged: BTreeMap<OccurrenceId, Column> = drivers
            .iter()
            .filter_map(|driver| Some((driver.conjunct(), self.paged_column(driver)?)))
            .collect();
        for expression in &graph.expressions {
            // Native embeddings can bind already typed geometry fields rather
            // than GeomFromWkb calls. Their per-column family declaration is
            // equally strong evidence, classified as a declared mask is
            // ([`Fam::bounded_by`]); it establishes no topology assurance. A
            // type admitting Points beside other families decides neither
            // layout; an explicit source declaration keeps its mixed decode.
            // A type excluding Points but admitting collections needs WKB storage.
            if matches!(expression.kind, BoundExprKind::Field { .. }) {
                if let DataType::Geometry(geometry) | DataType::Geography(geometry) =
                    &expression.value_type.data
                {
                    if let Some(column) = self.operand_read(expression.id) {
                        columns.entry(column.0).or_default().insert(column.1);
                        let mask = family_mask(&geometry.families);
                        if let Some(fam) = Fam::bounded_by(mask) {
                            declared.push((column, fam));
                        } else if mask & FAMILY_COLLECTION != 0 && mask & FAMILY_POINT == 0
                            || self.declared_mask(&column).is_some_and(|mask| mask != 0)
                        {
                            declared_mixed.insert(column);
                        }
                    }
                }
            }
            let BoundExprKind::Call {
                operation,
                arguments,
                ..
            } = &expression.kind
            else {
                continue;
            };
            let operation = *operation;
            if operation == Operation::GeomFromWkb {
                if let Some(column) = self.operand_read(expression.id) {
                    columns.entry(column.0).or_default().insert(column.1);
                    if let Some(mask) = self.declared_mask(&column).filter(|mask| *mask != 0) {
                        match Fam::bounded_by(mask) {
                            Some(fam) => declared.push((column, fam)),
                            None => {
                                declared_mixed.insert(column);
                            }
                        }
                    }
                }
                continue;
            }
            // Only constants evaluate it: it reads the decode the row side
            // chose and is no per-row evidence.
            if self.constant_work.contains(&expression.id) {
                continue;
            }
            if matches!(
                operation,
                Operation::X | Operation::Y | Operation::DistanceSphere
            ) {
                // A coordinate or a spherical distance of a constant
                // source's value (a scalar subquery's geometry) is no
                // evidence for the column the value came from.
                let points = if operation == Operation::DistanceSphere {
                    2
                } else {
                    1
                };
                for column in arguments
                    .iter()
                    .take(points)
                    .filter_map(|a| self.row_column(*a))
                {
                    declared.push((column, Fam::Point));
                }
                continue;
            }
            if reads_region_operands(operation) {
                // An overlay or a repair has only a region implementation:
                // weak region evidence (step 5).
                for operand in arguments.iter().take(2) {
                    if let Some(column) = self.row_column(*operand) {
                        weak.push((column, operation));
                    }
                }
                continue;
            }
            if !is_spatial_pair(operation) || !self.planar_pair(arguments) {
                continue;
            }
            let Some(relation) = self.row_relation(expression.id) else {
                continue;
            };
            // A region self-join's Intersects pairs two region operands.
            if self.pair_calls.contains_key(&expression.id) {
                continue;
            }
            let (a, b) = (arguments[0], arguments[1]);
            if let (Some(ca), Some(cb)) = (self.row_column(a), self.row_column(b)) {
                let one_source = ca == cb
                    || self
                        .source_column(&ca)
                        .is_some_and(|source| self.source_column(&cb).as_ref() == Some(&source));
                match operation {
                    // A distance outside a KNN join measures two Points:
                    // weak evidence, below every operation role.
                    Operation::Distance => {
                        if !self.knn_distance(arguments, relation) {
                            weak.push((ca, operation));
                            weak.push((cb, operation));
                        }
                    }
                    // Two decodes of one source column have one family.
                    Operation::DWithin if one_source => solver.same.push((ca, cb)),
                    _ if ca.0 == cb.0 || keyed.contains(&expression.id) => {}
                    // So do those a topology predicate joins
                    // ([`Solver::self_joined`]).
                    _ if one_source && is_topology(operation) => {
                        solver.same.push((ca, cb));
                        solver.self_joined.extend([ca, cb]);
                    }
                    // The direction names the region side; a paged region
                    // side pairs only with a region, so it names none, and
                    // the stage observes both sides (no grouping-key or
                    // chain evidence either).
                    Operation::CoveredBy | Operation::Contains | Operation::Covers
                        if paged.get(&expression.id)
                            == Some(if operation == Operation::CoveredBy {
                                &cb
                            } else {
                                &ca
                            }) =>
                    {
                        undirected.insert(expression.id);
                        solver
                            .opposite
                            .push((ca, cb, paged.get(&expression.id).copied()));
                    }
                    Operation::CoveredBy => direction.push((
                        [(ca, Fam::Point), (cb, Fam::Region)],
                        paged.get(&expression.id).copied(),
                    )),
                    Operation::Contains | Operation::Covers => direction.push((
                        [(ca, Fam::Region), (cb, Fam::Point)],
                        paged.get(&expression.id).copied(),
                    )),
                    _ => solver
                        .opposite
                        .push((ca, cb, paged.get(&expression.id).copied())),
                }
                continue;
            }
            match (self.is_constant(a, relation), self.is_constant(b, relation)) {
                (false, true) | (true, false) => {
                    let row = if self.is_constant(a, relation) { b } else { a };
                    let Some(column) = self.operand_read(row) else {
                        continue;
                    };
                    weak.push((column, operation));
                }
                _ => {}
            }
        }

        solver.declaring = true;
        for (column, fam) in &declared {
            solver.set(column, *fam);
        }
        solver.propagate();
        // Operation roles are hard: evidence against one refuses the
        // operation instead of bending the role.
        self.decline_non_point_hulls(&solver);
        self.apply_pair_metric_points(&mut solver);
        solver.declaring = false;
        // A declared mixed column is no side of either family, as an
        // observed one is (unless an operation role decided it).
        for column in &declared_mixed {
            if !solver.declared.contains(column) {
                solver.contest(column);
            }
        }
        // 1b. Observed families: what the data shows wins over the query
        // shape (2-6), never over a declaration or an operation role.
        let observed = self.apply_observed(&mut solver, &columns);
        // KNN operand roles: assumed, below declared and observed facts.
        self.assume_knn_roles(&mut solver);
        solver.speculating = true;
        // Declared and observed families, and what they propagated: the
        // query-shape evidence below never overrides them.
        let settled: BTreeSet<Column> = solver.families.keys().copied().collect();
        let evidence = self.join_sides == JoinSides::Evidence;
        for (pair, paged) in direction {
            let against_declared = pair.iter().any(|(column, fam)| {
                settled.contains(column) && solver.families.get(column) != Some(fam)
            });
            if against_declared || !evidence {
                // The declared family wins; the predicate still pairs one
                // Point with one region side, two Points or two region sides.
                let [(a, _), (b, _)] = pair;
                solver.opposite.push((a, b, paged));
            } else {
                for (column, fam) in &pair {
                    solver.set(column, *fam);
                }
            }
        }
        solver.propagate();
        // 3. Grouping keys of exactly one input: that input is the region
        // side. A declared family wins; plain keys of one operand's Read that
        // contradict the predicate direction leave the join undecided.
        for driver in drivers.iter().filter(|driver| {
            evidence
                && !keyed.contains(&driver.conjunct())
                && !undirected.contains(&driver.conjunct())
                && !self.same_source_column(driver)
        }) {
            if driver.columns.iter().any(|column| settled.contains(column)) {
                continue;
            }
            if solver.any_decided(&driver.columns) {
                let Some(region_left) = self.key_operand_side(driver) else {
                    continue;
                };
                let (point, region) = driver.columns_with_point_left(!region_left);
                if solver.families.get(point) == Some(&Fam::Region)
                    || solver.families.get(region) == Some(&Fam::Point)
                {
                    solver.contest(point);
                    solver.contest(region);
                }
            } else if let Some(region_left) =
                self.key_input_side(driver.join, driver.left, driver.right)
            {
                let (point, region) = driver.columns_with_point_left(!region_left);
                solver.set(point, Fam::Point);
                solver.set(region, Fam::Region);
            }
        }
        solver.propagate();
        // 4. Chained joins: a join input derived row-locally from PAIRS is
        // the Point side of a point×region join, so its pages drive the join
        // (a paged region side would be materialized). Query-shape evidence: where only declared
        // families decide join sides, the stage observes the join.
        for driver in &drivers {
            if !evidence
                || solver.any_decided(&driver.columns)
                || keyed.contains(&driver.conjunct())
                || undirected.contains(&driver.conjunct())
                || self.same_source_column(driver)
            {
                continue;
            }
            let point_left = match (
                self.carries_pairs(driver.left),
                self.carries_pairs(driver.right),
            ) {
                (true, false) => true,
                (false, true) => false,
                _ => continue,
            };
            let (point, region) = driver.columns_with_point_left(point_left);
            solver.set(point, Fam::Point);
            solver.set(region, Fam::Region);
        }
        solver.propagate();
        // 5. The single-input default for a per-row operand against a
        // constant region, for a column that is no spatial join operand: a
        // join's sides come from join evidence only. On another column of a
        // join operand's Read, an Intersects may be a region prefilter, so
        // only the other predicates (which have only a Point kernel) decide.
        let join_reads: BTreeSet<RelationId> =
            drivers.iter().flat_map(|driver| driver.reads).collect();
        let join_columns: BTreeSet<Column> =
            drivers.iter().flat_map(|driver| driver.columns).collect();
        let mut prefilters = BTreeSet::new();
        for (column, operation) in &weak {
            let prefilter = operation == &Operation::Intersects && join_reads.contains(&column.0);
            if prefilter {
                prefilters.insert(*column);
            } else if !join_columns.contains(column) && !solver.families.contains_key(column) {
                solver.set(
                    column,
                    if reads_region_operands(*operation) {
                        Fam::Region
                    } else {
                        Fam::Point
                    },
                );
            }
        }
        solver.propagate();
        // 6. A column without evidence of its own takes its Read's family.
        // Where only declared families decide join sides, a join operand
        // takes none from its Read's other columns either.
        let mut own = prefilters.clone();
        if !evidence {
            own.extend(join_columns);
        }
        solver.inherit(&columns, &own);
        self.discovered.extend(
            prefilters
                .into_iter()
                .filter(|column| !solver.families.contains_key(column)),
        );
        // A column holding mixed families or GeometryCollections needs the
        // family-discovering decode: normalized rows when possible, WKB
        // storage when a row is a GeometryCollection.
        let mixed: Vec<Column> = columns
            .iter()
            .flat_map(|(read, fields)| fields.iter().map(move |field| (*read, *field)))
            .filter(|column| {
                !solver.families.contains_key(column)
                    && (declared_mixed.contains(column)
                        || self
                            .observed_family(column)
                            .is_some_and(|o| o.needs_discovery()))
            })
            .collect();
        self.discovered.extend(mixed);

        // A column decoded both ways (two Reads of one input) conflicts too.
        let mut by_column: BTreeMap<(String, FieldId), Fam> = BTreeMap::new();
        for (column, fam) in &solver.families {
            let Some(key) = self.source_column(column) else {
                continue;
            };
            match by_column.get(&key) {
                Some(existing) if existing != fam => {
                    solver.conflict.get_or_insert(*column);
                }
                _ => {
                    by_column.insert(key, *fam);
                }
            }
        }
        if let Some(column) = solver.conflict {
            let (read, name) = (column.0, self.column_name(&column));
            self.family_conflict = Some((
                "spatial operands".to_owned(),
                format!(
                    "column {name} of input {} is both a Point and a region operand; a point×region stage needs one of each",
                    self.read_input(read)
                ),
            ));
        }
        for driver in drivers {
            let status =
                self.join_status(&driver, &solver.families, &solver.contested, &constant_only);
            // A refused join's driver reports the join's reason, not a
            // per-pair evaluation it never reaches.
            if let JoinStatus::NotExecutable(subject, reason) = &status {
                self.pair_calls
                    .insert(driver.conjunct(), Err((subject.clone(), reason.clone())));
            }
            if let JoinStatus::Observed(observed) = &status {
                let [a, b] = observed.reads;
                self.observed_pairs.insert((a.min(b), a.max(b)));
                // Two region sides pair through the stage's region-pair
                // cursor; no per-pair evaluator runs the driver.
                if observed.family == Some(Fam::Region) {
                    self.pair_calls.insert(driver.conjunct(), Ok(()));
                }
            }
            // A DWithin driver that became an equality join's residual: an
            // undecided operand column decodes with the family-discovering
            // decode, and the residual observes the families per pair.
            if matches!(status, JoinStatus::Equi(_)) {
                self.discovered.extend(
                    driver
                        .columns
                        .iter()
                        .filter(|column| !solver.families.contains_key(*column)),
                );
            }
            self.joins.insert(driver.join, status);
        }
        for (column, (fam, observation)) in observed {
            if solver.families.get(&column) == Some(&fam) {
                self.observed_columns
                    .insert(column, super::ObservedEvidence::new(fam, observation));
            }
        }
        self.families = solver.families;
    }

    /// Records the fact each decoded column's observation supports (an
    /// observation of several kinds supports none; one of Points and
    /// regions leaves the column undecided against all query-shape
    /// evidence), then propagates them. A declared family or an operation
    /// role already decided wins.
    fn apply_observed(
        &self,
        solver: &mut Solver,
        columns: &BTreeMap<RelationId, BTreeSet<FieldId>>,
    ) -> BTreeMap<Column, (Fam, super::ObservedFamily)> {
        let mut applied = BTreeMap::new();
        for (read, fields) in columns {
            for field in fields {
                let column = (*read, *field);
                let Some(observation) = self.observed_family(&column) else {
                    continue;
                };
                // Mixed families and collections need a layout-discovering
                // decode, unless a declared operation role decides it.
                if observation.needs_discovery() && !solver.declared.contains(&column) {
                    solver.contest(&column);
                    continue;
                }
                let Some(fam) = observation.fact() else {
                    continue;
                };
                if solver.set(&column, fam) {
                    applied.insert(column, (fam, observation));
                }
            }
        }
        solver.propagate();
        applied
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Selection of one candidate from PROJ's ranking.

use super::epoch::{definition_epoch, resolve_epoch, EpochFailure};
use super::factory::{self, ResolutionContext};
use super::{
    pick, AreaOfInterest, Candidate, CrsBox, DatabaseIdentity, EpochChoice, OperationPin,
    PickRegions, PinDifference, RejectionReason, Resolution, ResolutionRequest, ResolvedEpoch,
    RowChoice, SkipReason, SkippedCandidate,
};
use crate::proj::crs::preparation::{Preparation, PreparationFailure};
use crate::proj::ProjTransform;
use crate::{Error, Result};

type SelectionFailure = PreparationFailure<RejectionReason>;

fn skip_reason(candidate: &Candidate, budget: &Preparation) -> Result<Option<SkipReason>> {
    if candidate.ballpark {
        return Ok(Some(SkipReason::Ballpark));
    }
    let grids = budget.try_collect(
        candidate
            .grids
            .iter()
            .filter(|grid| !grid.available)
            .map(|grid| budget.string(&grid.name)),
    )?;
    Ok(if !grids.is_empty() {
        Some(SkipReason::MissingGrids { grids })
    } else if !candidate.instantiable {
        Some(SkipReason::NotInstantiable)
    } else {
        None
    })
}

/// Apply the fixed resolution rules to candidates in PROJ's ranking.
pub(super) fn select(
    candidates: &[Candidate],
    budget: &Preparation,
) -> std::result::Result<(usize, Vec<SkippedCandidate>), SelectionFailure> {
    let mut skipped = Vec::new();
    for (index, candidate) in candidates.iter().enumerate() {
        match skip_reason(candidate, budget)? {
            Some(reason) => {
                let entry = SkippedCandidate {
                    rank: candidate.rank,
                    name: budget.string(&candidate.name)?,
                    reason,
                };
                budget.push(&mut skipped, entry)?;
            }
            None => return Ok((index, skipped)),
        }
    }
    let first_exact = skipped
        .iter()
        .find(|entry| entry.reason != SkipReason::Ballpark);
    Err(PreparationFailure::Detail(match first_exact {
        None if candidates.is_empty() => RejectionReason::NoOperation,
        None => RejectionReason::OnlyBallpark,
        Some(SkippedCandidate {
            rank,
            name,
            reason: SkipReason::MissingGrids { grids },
        }) => RejectionReason::MissingGrids {
            rank: *rank,
            name: budget.string(name)?,
            grids: budget.cloned(grids)?,
        },
        Some(entry) => RejectionReason::NotInstantiable {
            rank: entry.rank,
            name: budget.string(&entry.name)?,
        },
    }))
}

/// Select the one candidate that matches a pin. The fixed rules still apply.
fn select_pinned(
    candidates: &[Candidate],
    pin: &OperationPin,
    budget: &Preparation,
) -> std::result::Result<usize, SelectionFailure> {
    let matches = budget.collect(
        candidates
            .iter()
            .enumerate()
            .filter(|(_, candidate)| pin.matches(candidate))
            .map(|(index, _)| index),
    )?;
    let index = match matches.as_slice() {
        [index] => *index,
        [] => {
            let same_name = match pin {
                OperationPin::Candidate(pinned) => budget.try_collect(
                    candidates
                        .iter()
                        .filter(|candidate| candidate.name == pinned.name)
                        .map(|candidate| {
                            let fields = budget.collect(
                                [
                                    ("definition", candidate.definition != pinned.definition),
                                    (
                                        "grids",
                                        !candidate
                                            .grids
                                            .iter()
                                            .map(|grid| grid.name.as_str())
                                            .eq(pinned.grids.iter().map(String::as_str)),
                                    ),
                                ]
                                .into_iter()
                                .filter_map(|(field, differs)| differs.then_some(field)),
                            )?;
                            Ok::<_, Error>(PinDifference {
                                rank: candidate.rank,
                                fields,
                            })
                        }),
                )?,
                OperationPin::Authority { .. } => Vec::new(),
            };
            return Err(PreparationFailure::Detail(RejectionReason::PinNotFound {
                pin: budget.cloned(pin)?,
                same_name,
            }));
        }
        many => {
            return Err(PreparationFailure::Detail(RejectionReason::PinAmbiguous {
                pin: budget.cloned(pin)?,
                ranks: budget.collect(many.iter().map(|index| candidates[*index].rank))?,
            }))
        }
    };
    let candidate = &candidates[index];
    match skip_reason(candidate, budget)? {
        None => Ok(index),
        Some(skip) => Err(PreparationFailure::Detail(
            RejectionReason::PinnedCandidateUnusable {
                rank: candidate.rank,
                name: budget.string(&candidate.name)?,
                skip,
            },
        )),
    }
}

/// The distinct per-point picks over a region; `None` is a point that no usable
/// candidate contains.
type Picks = std::collections::BTreeSet<Option<usize>>;

/// Where PROJ's per-point choice is evaluated: the area of interest in the
/// source CRS, and how rows in each axis order read longitude.
pub(super) struct Placed {
    pub(super) interest: Vec<CrsBox>,
    pub(super) longitude_axis: Option<usize>,
    pub(super) swaps: bool,
    pub(super) visual_axis: Option<usize>,
}

impl Placed {
    /// Picks over the rows `selected` serves, or over every row of the area
    /// of interest when `selected` is `None`, with that region in both row
    /// axis orders.
    fn picks(
        &self,
        candidates: &[Candidate],
        selected: Option<usize>,
        budget: &Preparation,
    ) -> std::result::Result<(Picks, PickRegions), PreparationFailure<String>> {
        let (picks, native) = pick::per_point_picks(
            candidates,
            selected,
            &self.interest,
            self.longitude_axis,
            budget,
        )?;
        let always_xy = if self.swaps {
            native.swapped(budget)?
        } else {
            budget.cloned(&native)?
        };
        if always_xy.longitude_axis != self.visual_axis {
            return Err(PreparationFailure::Detail(budget.string(
                "the source CRS's longitude axis differs between axis orders",
            )?));
        }
        Ok((picks, PickRegions { native, always_xy }))
    }
}

/// Place each candidate's area in the source CRS as PROJ places it, and the
/// area of interest with them. Returns why the areas cannot be placed as the
/// inner error. A PROJ fault is the outer error.
fn place(
    context: &ResolutionContext,
    source: &factory::PjObject,
    target: &factory::PjObject,
    candidates: &mut [Candidate],
    area_of_interest: Option<AreaOfInterest>,
    budget: &Preparation,
) -> Result<std::result::Result<Placed, String>> {
    let (Some(to_source), Some(to_target)) = (
        context.placement(source, budget)?,
        context.placement(target, budget)?,
    ) else {
        return Ok(Err(budget.string(
            "the source or target CRS has no geodetic CRS in which to place a candidate's area",
        )?));
    };
    if matches!(to_source, factory::Placement::Geocentric) {
        return Ok(Err(budget.string(
            "PROJ tests a geocentric source point in longitude and latitude, which the route \
             does not compute before its first step",
        )?));
    }
    for candidate in candidates.iter_mut() {
        let area = candidate
            .area_of_use
            .as_ref()
            .map_or([-180.0, -90.0, 180.0, 90.0], |area| {
                [area.west, area.south, area.east, area.north]
            });
        let pieces = budget.collect(pick::split(area[0], area[1], area[2], area[3]).filter_map(
            |piece| {
                let source = context.place(&to_source, piece);
                let target = context.place(&to_target, piece);
                (source.min_x <= source.max_x && target.min_x <= target.max_x).then(|| {
                    pick::AreaPiece {
                        pseudo_area: pick::pseudo_area(piece),
                        source,
                    }
                })
            },
        ))?;
        budget.replace(&mut candidate.pieces, pieces)?;
    }
    let interest: Vec<CrsBox> = match area_of_interest {
        Some(area) => budget.collect(
            pick::split(area.west, area.south, area.east, area.north)
                .map(|piece| context.place(&to_source, piece)),
        )?,
        None => budget.collect([CrsBox::UNBOUNDED])?,
    };
    let longitude_axis = context.longitude_axis(source, budget)?;
    let (visual, swaps) = context.for_visualization(source, budget)?;
    let visual_axis = context.longitude_axis(&visual, budget)?;
    Ok(Ok(Placed {
        interest,
        longitude_axis,
        swaps,
        visual_axis,
    }))
}

/// PROJ's last resort for a point: the first candidate in its list that
/// uses no grid.
fn last_resort(candidates: &[Candidate]) -> Option<usize> {
    candidates
        .iter()
        .position(|candidate| candidate.grids.is_empty())
}

/// PROJ's list for a pair whose served rows all run `selected`: the
/// operations PROJ's retry walks when `selected` fails a row, of which only
/// `selected` (slot 0) is prepared.
fn alternatives(
    placed: &Placed,
    candidates: &[Candidate],
    selected: usize,
    regions: &PickRegions,
    budget: &Preparation,
) -> Result<RowChoice> {
    let mut slots = budget.collect(std::iter::repeat_n(None, candidates.len()))?;
    slots[selected] = Some(0);
    let mut candidate = budget.cloned(&candidates[selected])?;
    budget.replace(&mut candidate.pieces, Vec::new())?;
    Ok(RowChoice {
        entries: pick::choice_entries(candidates, &slots, placed.swaps, budget)?,
        fallback: last_resort(candidates).and_then(|index| slots[index]),
        native_longitude_axis: regions.native.longitude_axis,
        always_xy_longitude_axis: regions.always_xy.longitude_axis,
        candidates: budget.collect([candidate])?,
    })
}

/// PROJ's per-point choice over every row of the area of interest, for a
/// request where PROJ picks more than one candidate. Returns the choice and
/// the rows it serves, or why it cannot run.
pub(super) fn row_choice(
    placed: &Placed,
    candidates: &[Candidate],
    budget: &Preparation,
) -> std::result::Result<(RowChoice, PickRegions), PreparationFailure<String>> {
    let (picks, regions) = placed.picks(candidates, None, budget)?;
    if regions.native.boxes.is_empty() {
        return Err(PreparationFailure::Detail(
            budget.string("the area of interest has no point that a row can hold")?,
        ));
    }
    let mut reachable: Vec<usize> = budget.collect(picks.iter().flatten().copied())?;
    let fallback = last_resort(candidates);
    if picks.contains(&None) {
        if let Some(fallback) = fallback {
            budget.push(&mut reachable, fallback)?;
        }
    }
    reachable.sort_unstable();
    reachable.dedup();
    for &index in &reachable {
        let candidate = &candidates[index];
        if !candidate.grids.is_empty() {
            return Err(PreparationFailure::Detail(budget.format(format_args!(
                "PROJ picks \"{}\" (rank {}) for some rows, and it uses the grids {}; \
                 per-row execution runs only operations without grids",
                candidate.name,
                candidate.rank,
                crate::proj::crs::preparation::Joined(
                    &budget.collect(candidate.grids.iter().map(|grid| grid.name.as_str()))?,
                    ", "
                )
            ))?));
        }
    }
    let mut slots = budget.collect(std::iter::repeat_n(None, candidates.len()))?;
    for (slot, &index) in reachable.iter().enumerate() {
        slots[index] = Some(slot);
    }
    let choice = RowChoice {
        entries: pick::choice_entries(candidates, &slots, placed.swaps, budget)?,
        fallback: fallback.and_then(|index| slots[index]),
        native_longitude_axis: regions.native.longitude_axis,
        always_xy_longitude_axis: regions.always_xy.longitude_axis,
        candidates: budget.try_collect(reachable.iter().map(|&index| {
            let mut candidate = budget.cloned(&candidates[index])?;
            budget.replace(&mut candidate.pieces, Vec::new())?;
            Ok::<_, Error>(candidate)
        }))?,
    };
    Ok((choice, regions))
}

/// The epoch of a candidate's stages for the requested epoch, or why it has
/// none.
fn resolved_epoch(
    candidate: &Candidate,
    request: Option<EpochChoice>,
    budget: &Preparation,
) -> std::result::Result<ResolvedEpoch, SelectionFailure> {
    match resolve_epoch(&candidate.stages, request, budget) {
        Ok(epoch) => Ok(epoch),
        Err(PreparationFailure::Call(error)) => Err(PreparationFailure::Call(error)),
        Err(PreparationFailure::Detail(failure)) => {
            let rank = candidate.rank;
            let name = budget.string(&candidate.name)?;
            Err(PreparationFailure::Detail(match failure {
                EpochFailure::Required { stages } => {
                    RejectionReason::EpochRequired { rank, name, stages }
                }
                EpochFailure::ReferenceUnavailable { detail } => {
                    RejectionReason::ReferenceEpochUnavailable { rank, name, detail }
                }
            }))
        }
    }
}

/// The epoch of the rows of a resolution: that of the selected candidate, or
/// with a row choice that of every candidate rows run, which must agree.
pub(super) fn resolution_epoch(
    selected: &Candidate,
    choice: Option<&RowChoice>,
    request: Option<EpochChoice>,
    budget: &Preparation,
) -> std::result::Result<ResolvedEpoch, SelectionFailure> {
    let Some(choice) = choice else {
        return resolved_epoch(selected, request, budget);
    };
    let epochs = budget.try_collect(
        choice
            .candidates
            .iter()
            .map(|candidate| resolved_epoch(candidate, request, budget)),
    )?;
    if epochs.windows(2).all(|pair| pair[0] == pair[1]) {
        Ok(epochs
            .into_iter()
            .next()
            .expect("a row choice holds a candidate"))
    } else {
        Err(PreparationFailure::Detail(
            RejectionReason::PerRowChoiceUnavailable {
                detail: budget.string(
                    "the candidates PROJ picks for different rows take different coordinate epochs",
                )?,
            },
        ))
    }
}

/// Enumerate candidates for a request in PROJ's ranking.
///
/// The request's pin and epoch do not affect enumeration.
pub fn candidates(request: &ResolutionRequest<'_>) -> Result<Vec<Candidate>> {
    let budget = &Preparation::options(request.preparation)?;

    let context = ResolutionContext::new(request.resources, budget)?;
    let source = context.create_crs(request.source, budget)?.crs;
    let target = context.create_crs(request.target, budget)?.crs;
    context.candidates(&source, &target, request.area_of_interest, budget)
}

/// Resolve a request to one operation, or reject it with an actionable reason.
pub fn resolve(request: &ResolutionRequest<'_>) -> Result<Resolution> {
    let budget = Preparation::options(request.preparation)?;
    let mut resolution = budget.scoped(|| resolve_in(request, &budget))?;
    resolution.preparation = budget.info(
        request.preparation.unwrap_or_default().retained_input_bytes,
        request
            .source
            .len()
            .checked_add(request.target.len())
            .ok_or_else(crate::proj::crs::preparation::exhausted)?,
    );
    Ok(resolution)
}

pub(crate) fn resolve_in(
    request: &ResolutionRequest<'_>,
    budget: &Preparation,
) -> Result<Resolution> {
    if let Some(EpochChoice::Supplied { decimal_year }) = request.epoch {
        if !decimal_year.is_finite() {
            return Err(budget.error(
                Error::InvalidArgument,
                format_args!("the coordinate epoch must be a finite decimal year"),
            ));
        }
    }
    let context = ResolutionContext::new(request.resources, budget)?;
    let source = context.create_crs(request.source, budget)?;
    let target = context.create_crs(request.target, budget)?;
    let epoch = definition_epoch(
        request.epoch,
        (request.source, source.epoch),
        (request.target, target.epoch),
        budget,
    )?;
    let (source_crs, target_crs) = (
        context.instantiated(&source, budget)?,
        context.instantiated(&target, budget)?,
    );
    let (source, target) = (source.crs, target.crs);
    let mut candidates = context.candidates(&source, &target, request.area_of_interest, budget)?;
    let resource_directory = request
        .resources
        .map(|directory| budget.path(directory.path()))
        .transpose()?;
    let reject = |reason: RejectionReason| {
        budget.error(
            if reason.is_missing_resource() {
                Error::MissingResource
            } else {
                Error::Unsupported
            },
            format_args!(
                "{}",
                super::rejection::RejectionText {
                    source: request.source,
                    target: request.target,
                    area_of_interest: request.area_of_interest,
                    resource_directory: resource_directory.as_deref(),
                    reason: &reason,
                }
            ),
        )
    };
    let (mut index, mut skipped) = match request.pin {
        None => select(&candidates, budget),
        Some(pin) => select_pinned(&candidates, pin, budget).map(|index| (index, Vec::new())),
    }
    .map_err(|failure| match failure {
        PreparationFailure::Detail(reason) => reject(reason),
        PreparationFailure::Call(error) => error,
    })?;
    let mut pick_region = None;
    let mut choice = None;
    let mut retried = None;
    if request.pin.is_none() && candidates.len() > 1 {
        let (rank, name) = (
            candidates[index].rank,
            budget.string(&candidates[index].name)?,
        );
        let unavailable = |detail: String| match budget.string(&name) {
            Ok(name) => reject(RejectionReason::PerPointRegionUnavailable { rank, name, detail }),
            Err(error) => error,
        };
        let placed = place(
            &context,
            &source,
            &target,
            &mut candidates,
            request.area_of_interest,
            budget,
        )
        .map_err(|error| match error {
            Error::Proj(message) => budget.error(
                Error::Proj,
                format_args!(
                    "placing the areas where PROJ picks each candidate for {} to {}: {message}",
                    request.source, request.target
                ),
            ),
            other => other,
        })?
        .map_err(unavailable)?;
        let (picks, regions) =
            placed
                .picks(&candidates, Some(index), budget)
                .map_err(|failure| match failure {
                    PreparationFailure::Detail(detail) => unavailable(detail),
                    PreparationFailure::Call(error) => error,
                })?;
        if regions.native.boxes.is_empty() {
            return Err(unavailable(budget.string(
                "the area of interest has no point in the selected candidate's area",
            )?));
        }
        let only = (picks.len() == 1)
            .then(|| picks.first().copied().flatten())
            .flatten();
        let regions = match only {
            Some(only) => {
                if only != index {
                    let entry = SkippedCandidate {
                        rank: candidates[index].rank,
                        name: budget.string(&candidates[index].name)?,
                        reason: SkipReason::ReplacedPerPoint {
                            by: candidates[only].rank,
                        },
                    };
                    budget.push(&mut skipped, entry)?;
                    index = only;
                }
                retried = Some(alternatives(&placed, &candidates, index, &regions, budget)?);
                regions
            }
            _ => {
                let (rows, regions) =
                    row_choice(&placed, &candidates, budget).map_err(|failure| match failure {
                        PreparationFailure::Detail(detail) => {
                            reject(RejectionReason::PerRowChoiceUnavailable { detail })
                        }
                        PreparationFailure::Call(error) => error,
                    })?;
                choice = Some(rows);
                regions
            }
        };
        if !regions.native.boxes.contains(&CrsBox::UNBOUNDED) {
            pick_region = Some(regions);
        }
    }
    let epoch = resolution_epoch(&candidates[index], choice.as_ref(), epoch, budget).map_err(
        |failure| match failure {
            PreparationFailure::Detail(reason) => reject(reason),
            PreparationFailure::Call(error) => error,
        },
    )?;
    Ok(Resolution {
        preparation: crate::PreparationInfo::default(),
        coordinate_kinds: [
            context.coordinate_kind(&source),
            context.coordinate_kind(&target),
        ],
        source: budget.string(request.source)?,
        target: budget.string(request.target)?,
        source_crs,
        target_crs,
        area_of_interest: request.area_of_interest,
        resource_directory,
        source_ordinates: context.ordinates(&source, budget)?,
        target_ordinates: context.ordinates(&target, budget)?,
        pin: request.pin.map(|pin| budget.cloned(pin)).transpose()?,
        candidate_count: candidates.len(),
        pick_region,
        row_choice: choice,
        alternatives: retried,
        selected: {
            let mut selected = candidates.swap_remove(index);
            budget.replace(&mut selected.pieces, Vec::new())?;
            selected
        },
        skipped,
        epoch,
        database: DatabaseIdentity {
            proj_version: budget.string(ProjTransform::proj_version())?,
            database_proj_version: context.metadata("PROJ.VERSION", budget)?,
            epsg_version: context.metadata("EPSG.VERSION", budget)?,
            proj_data_version: context.metadata("PROJ_DATA.VERSION", budget)?,
        },
        transverse_mercator_default: context.default_transverse_mercator_algorithm()?,
    })
}

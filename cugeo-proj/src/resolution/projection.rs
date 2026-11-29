// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{AxisOrder, Resolution};
use crate::proj::crs::preparation::{HeapStorage, Preparation};
use crate::{Error, Plan, Result};

/// The execution form of a resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Executor {
    /// A registered two-dimensional projection plan; see
    /// [`Resolution::prepare_projection`].
    ProjectionPlan,
    /// A typed route of datum, unit and projection steps; see
    /// [`Resolution::prepare_route`] and [`Resolution::prepare_host`].
    Route,
}

impl HeapStorage for Executor {
    fn heap_bytes(&self) -> Result<usize> {
        Ok(0)
    }
}

impl Resolution {
    /// Whether the source and target CRSs both have three ordinates.
    pub fn is_three_dimensional(&self) -> bool {
        self.source_ordinates.len() == 3 && self.target_ordinates.len() == 3
    }

    /// Choose how the selected operation executes in `axis_order`.
    ///
    /// A three-dimensional pair executes as a route. A two-dimensional pair
    /// executes as a projection plan when one in longitude/easting-first
    /// order executes the selected pipeline and the resolution has neither a
    /// checked region nor a row choice, and otherwise as a route when
    /// every stage of the pipeline, its projections included, lowers to a
    /// typed step. Returns [`Error::Unsupported`] with both reasons when
    /// neither form executes the pipeline. The returned facts describe this
    /// query's admitted trial preparation, including newly allocated shared
    /// cache controls; the query retains no selected transform.
    pub fn executor(
        &self,
        axis_order: AxisOrder,
        options: Option<crate::PreparationOptions>,
    ) -> Result<(Executor, crate::PreparationInfo)> {
        let budget = Preparation::options(options)?;
        let executor = budget.scoped(|| self.executor_in(axis_order, &budget))?;
        let mut facts = budget.info(
            options.unwrap_or_default().retained_input_bytes,
            self.heap_bytes()?,
        );
        facts.external_retained_bytes = budget.limited().then_some(0);
        Ok((executor, facts))
    }

    pub(crate) fn executor_in(
        &self,
        axis_order: AxisOrder,
        budget: &Preparation,
    ) -> Result<Executor> {
        if self.is_three_dimensional() {
            return Ok(Executor::Route);
        }
        let projection = match axis_order {
            AxisOrder::AlwaysXy => match self.prepare_projection_in(budget) {
                Ok(plan) => {
                    budget.discard(plan)?;
                    return Ok(Executor::ProjectionPlan);
                }
                Err(Error::Unsupported(reason)) => reason,
                Err(error) => return Err(error),
            },
            AxisOrder::Native => {
                budget.string("a projection plan takes longitude/easting-first rows")?
            }
        };
        match self.prepare_route_in(axis_order, None, budget) {
            Ok(_) => Ok(Executor::Route),
            Err(Error::Unsupported(route)) => Err(budget.error(
                Error::Unsupported,
                format_args!(
                    "{} to {} has no executor: projection plan: {projection}; route: {route}",
                    self.source, self.target
                ),
            )),
            Err(error) => Err(error),
        }
    }

    /// Prepare the registered two-dimensional plan that executes the selected
    /// operation. The plan must select the same PROJ pipeline as this
    /// resolution, so a pin, area of interest, or record that selects another
    /// operation is rejected, as is a resolution with a checked region, whose
    /// rows outside it a plan would not refuse, with a row choice, whose
    /// rows run different operations, or with alternatives that PROJ's retry runs.
    pub fn prepare_projection(&self, options: Option<crate::PreparationOptions>) -> Result<Plan> {
        let budget = Preparation::options(options)?;
        self.prepare_projection_in(&budget)
    }

    pub(crate) fn prepare_projection_in(&self, budget: &Preparation) -> Result<Plan> {
        budget.scoped(|| {
        if self.is_three_dimensional() {
            return Err(budget.error(Error::Unsupported, format_args!(
                "{} to {} is three-dimensional and executes as a route, not a projection plan",
                self.source, self.target
            )));
        }
        if self.row_choice.is_some() {
            return Err(budget.error(Error::Unsupported, format_args!(
                "PROJ picks an operation for each point of {} to {}, and a projection plan \
                 executes one operation for every row",
                self.source, self.target
            )));
        }
        if self.pick_region.is_some() {
            return Err(budget.error(Error::Unsupported, format_args!(
                "PROJ picks an operation for each point of {} to {}, and a projection plan \
                 does not check that a row lies where it picks the selected one",
                self.source, self.target
            )));
        }
        if self.alternatives.is_some() {
            return Err(budget.error(Error::Unsupported, format_args!(
                "PROJ has several operations for {} to {} and retries a row that the selected \
                 one fails, which a projection plan does not classify", self.source, self.target
            )));
        }
        let plan = Plan::from_crs_in(&self.source, &self.target, budget)?;
        let selected = pipeline_steps(&self.selected.always_xy_definition);
        if !pipeline_steps(&plan.explain().operation_definition).eq(selected) {
            return Err(budget.error(Error::Unsupported, format_args!(
                "the projection plan for {} to {} executes \"{}\", but the resolution selected \"{}\"",
                self.source,
                self.target,
                plan.explain().operation_definition,
                self.selected.name
            )));
        }
        Ok(plan)
        })
    }
}

fn pipeline_steps(definition: &str) -> impl Iterator<Item = &str> {
    definition
        .split_whitespace()
        .map(|token| token.trim_start_matches('+'))
}

#[cfg(test)]
mod tests {
    use super::super::{resolve, AreaOfInterest, ResolutionRequest};
    use super::*;

    fn resolution(source: &str, target: &str) -> Resolution {
        resolution_within(source, target, None)
    }

    fn resolution_within(
        source: &str,
        target: &str,
        area_of_interest: Option<AreaOfInterest>,
    ) -> Resolution {
        resolve(&ResolutionRequest {
            preparation: None,
            source,
            target,
            area_of_interest,
            resources: None,
            pin: None,
            epoch: None,
        })
        .unwrap()
    }

    #[test]
    fn a_two_dimensional_pair_prepares_the_same_pipeline() {
        let resolution = resolution("EPSG:4326", "EPSG:32631");
        assert!(!resolution.is_three_dimensional());
        let plan = resolution.prepare_projection(None).unwrap();
        assert_eq!(
            pipeline_steps(&plan.explain().operation_definition).collect::<Vec<_>>(),
            pipeline_steps(&resolution.selected.always_xy_definition).collect::<Vec<_>>()
        );
    }

    #[test]
    fn a_three_dimensional_pair_is_not_a_projection_plan() {
        let resolution = resolution("EPSG:4979", "EPSG:4978");
        assert!(resolution.is_three_dimensional());
        let error = resolution
            .prepare_projection(None)
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("executes as a route"), "{error}");
    }

    #[test]
    fn the_executor_prefers_a_projection_plan_and_falls_back_to_a_route() {
        for (source, target, axis_order, expected) in [
            (
                "EPSG:4979",
                "EPSG:4978",
                AxisOrder::AlwaysXy,
                Executor::Route,
            ),
            (
                "EPSG:4326",
                "EPSG:32631",
                AxisOrder::AlwaysXy,
                Executor::ProjectionPlan,
            ),
            (
                "EPSG:4326",
                "EPSG:32631",
                AxisOrder::Native,
                Executor::Route,
            ),
            (
                "EPSG:26918",
                "EPSG:4326",
                AxisOrder::AlwaysXy,
                Executor::Route,
            ),
            (
                "EPSG:4326",
                "EPSG:26918",
                AxisOrder::AlwaysXy,
                Executor::Route,
            ),
            (
                "EPSG:4326",
                "EPSG:2263",
                AxisOrder::AlwaysXy,
                Executor::Route,
            ),
            (
                "EPSG:28992",
                "EPSG:3857",
                AxisOrder::AlwaysXy,
                Executor::Route,
            ),
            (
                "EPSG:7855",
                "EPSG:28355",
                AxisOrder::AlwaysXy,
                Executor::Route,
            ),
        ] {
            let resolution = resolution(source, target);
            for options in [
                None,
                Some(crate::PreparationOptions {
                    memory_budget_bytes: Some(8 << 20),
                    retained_input_bytes: 37,
                }),
            ] {
                let (executor, facts) = resolution.executor(axis_order, options).unwrap();
                assert_eq!(executor, expected, "{source} -> {target} {axis_order:?}");
                assert_eq!(facts.requested_peak_bytes.is_some(), options.is_some());
                if let Some(peak) = facts.requested_peak_bytes {
                    assert!((37..=8 << 20).contains(&peak));
                    assert_eq!(facts.external_retained_bytes, Some(0));
                }
            }
            if !resolution.is_three_dimensional() {
                let (result, allocations) = crate::test_allocations::allocations(|| {
                    resolution.executor(
                        axis_order,
                        Some(crate::PreparationOptions {
                            memory_budget_bytes: Some(0),
                            retained_input_bytes: 0,
                        }),
                    )
                });
                assert!(matches!(result, Err(Error::ResourceLimit(_))));
                assert_eq!(
                    allocations, 0,
                    "exhausted query refuses before trial construction"
                );
            }
        }
        let error = resolution("EPSG:26918", "EPSG:4326")
            .prepare_projection(None)
            .err()
            .unwrap()
            .to_string();
        assert!(
            error.contains("picks an operation for each point"),
            "{error}"
        );
        let conterminous_states = AreaOfInterest::new(-125.0, 24.0, -66.0, 50.0).unwrap();
        assert_eq!(
            resolution_within("EPSG:4326", "EPSG:4269", Some(conterminous_states))
                .executor(AxisOrder::AlwaysXy, None)
                .unwrap()
                .0,
            Executor::Route
        );
    }

    #[test]
    fn a_pair_neither_executor_runs_reports_both_reasons() {
        let error = resolution("EPSG:4326", "EPSG:27700")
            .executor(AxisOrder::AlwaysXy, None)
            .unwrap_err();
        assert!(matches!(error, Error::Unsupported(_)), "{error}");
        let error = error.to_string();
        assert!(
            error.contains("has no executor: projection plan: ")
                && error.contains("; route: stage 4 (cart) has no device form"),
            "{error}"
        );
    }

    #[test]
    fn a_different_selected_pipeline_is_rejected() {
        let mut resolution = resolution("EPSG:4326", "EPSG:32631");
        resolution.selected.always_xy_definition = resolution
            .selected
            .always_xy_definition
            .replace("zone=31", "zone=32");
        let error = resolution
            .prepare_projection(None)
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("but the resolution selected"), "{error}");
    }
}

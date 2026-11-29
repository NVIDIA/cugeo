// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Mathematical closed-rectangle chart proofs for a prepared host operation.
//! All intermediate sets are enclosed; failure to prove containment refuses.
//! Coordinate precision and numerical row failures remain separate contracts.

mod interval;
mod projections;

use super::route::{
    axis_swap, projection_step, unit, unit_conversion, UnitScale, DEGREES_TO_RADIANS,
};
use super::stages::parse_stages;
use super::{
    AxisOrder, OperationStage, OperationStageKind, Ordinate, PickRegion, ProjectionStep,
    Resolution, RouteStep, RouteStepKind, StepUnits,
};
use crate::lowering::HostDomain;
use crate::proj::crs::preparation::{heap_fields, HeapStorage, Preparation};
use crate::{Direction, Error, Result};
use interval::Interval as I;

#[derive(Clone, Copy, Debug)]
pub(super) enum CoordinateKind {
    Geographic,
    Projected,
    Other,
}

#[derive(Debug)]
enum Chart {
    Plane,
    Geographic { longitude: usize, factors: [f64; 2] },
}

fn unprovable(reason: &str) -> Error {
    Error::Unsupported(format!(
        "missing capability: rectangle certification: {reason}"
    ))
}

impl Chart {
    fn new(
        kind: CoordinateKind,
        axes: &[Ordinate],
        order: AxisOrder,
        budget: &Preparation,
    ) -> Result<Self> {
        let unprovable = |reason: &str| {
            budget.error(
                Error::Unsupported,
                format_args!("missing capability: rectangle certification: {reason}"),
            )
        };
        match kind {
            CoordinateKind::Projected => Ok(Self::Plane),
            CoordinateKind::Geographic => {
                let [first, second] = axes else {
                    return Err(unprovable("geographic chart needs two axes"));
                };
                let longitude = match (first.direction.as_str(), second.direction.as_str()) {
                    ("east", "north") => 0,
                    ("north", "east") => 1,
                    _ => return Err(unprovable("geographic axis directions")),
                };
                let mut factors = [first.unit_to_si, second.unit_to_si];
                if factors
                    .iter()
                    .any(|factor| !factor.is_finite() || *factor <= 0.0)
                {
                    return Err(unprovable("geographic angular units"));
                }
                let longitude = if order == AxisOrder::AlwaysXy {
                    if longitude == 1 {
                        factors.swap(0, 1);
                    }
                    0
                } else {
                    longitude
                };
                Ok(Self::Geographic { longitude, factors })
            }
            CoordinateKind::Other => Err(unprovable("CRS has no admitted horizontal chart")),
        }
    }

    fn contains(&self, xy: [I; 2]) -> bool {
        if xy.iter().any(|value| !value.finite()) {
            return false;
        }
        let Self::Geographic { longitude, factors } = self else {
            return true;
        };
        (0..2).all(|axis| {
            let magnitude = xy[axis].magnitude();
            if factors[axis] == DEGREES_TO_RADIANS {
                if axis == *longitude {
                    magnitude <= 180.0
                } else {
                    magnitude < 90.0
                }
            } else {
                // Binary64 PI is below real pi. Rounding the product upwards
                // encloses conversion by the stored angular-to-SI factor.
                let radians = (I::point(magnitude) * I::point(factors[axis])).hi;
                radians
                    < if axis == *longitude {
                        std::f64::consts::PI
                    } else {
                        std::f64::consts::FRAC_PI_2
                    }
            }
        })
    }
}

#[derive(Debug)]
enum Step {
    Linear(RouteStep, I),
    Projection {
        effective: ProjectionStep,
        original: Option<ProjectionStep>,
    },
}

fn unit_factor(stage: &OperationStage, name: Option<&str>, budget: &Preparation) -> Result<I> {
    let scale = if let Some(name) = name {
        unit(stage, name, budget)?.2
    } else {
        UnitScale::One
    };
    Ok(match scale {
        UnitScale::One => I::point(1.0),
        UnitScale::PiOver(denominator) => I::pi() / I::point(f64::from(denominator)),
        UnitScale::Ratio(numerator, denominator) => {
            I::point(f64::from(numerator)) / I::point(f64::from(denominator))
        }
    })
}

#[derive(Debug)]
struct Program {
    charts: [Chart; 2],
    steps: Vec<Step>,
    direction: Direction,
}

#[derive(Debug)]
pub(super) struct RectangleProof(Result<Program>);

heap_fields!(Program => steps);
heap_fields!(RectangleProof => 0);
impl HeapStorage for Step {
    fn heap_bytes(&self) -> Result<usize> {
        match self {
            Self::Linear(step, _) => step.heap_bytes(),
            Self::Projection {
                effective,
                original,
            } => effective
                .heap_bytes()?
                .checked_add(original.heap_bytes()?)
                .ok_or_else(crate::proj::crs::preparation::exhausted),
        }
    }
}

impl Step {
    fn enclose(&self, input: [I; 2]) -> Result<[I; 2]> {
        let Self::Linear(step, factor) = self else {
            let Self::Projection {
                effective,
                original,
            } = self
            else {
                unreachable!()
            };
            if let Some(original) = original {
                if original.direction == Direction::Inverse {
                    retained_geographic(original, input)?;
                }
            }
            let output = projections::enclose(effective, input)?;
            if let Some(original) = original {
                let domain = HostDomain::new(&original.lowered)?;
                let input = if original.direction == Direction::Forward {
                    degrees(output)
                } else {
                    output
                };
                if domain.input_rectangle_contains(projections::bounds(input)) != Some(true) {
                    return Err(unprovable(
                        "recovered stage input exceeds original restrictions",
                    ));
                }
            }
            return Ok(output);
        };
        let output = match step.kind {
            RouteStepKind::AxisSwap {
                count: 2,
                source,
                sign,
            } if source[..2].iter().all(|axis| *axis < 2) => [
                input[source[0]] * I::point(sign[0]),
                input[source[1]] * I::point(sign[1]),
            ],
            RouteStepKind::UnitConvert { xy_factor, .. }
                if xy_factor.is_finite() && xy_factor != 0.0 =>
            {
                input.map(|value| {
                    if step.inverse {
                        value / *factor
                    } else {
                        value * *factor
                    }
                })
            }
            _ => return Err(unprovable("linear stage has no two-dimensional enclosure")),
        };
        let units = if step.inverse { step.left } else { step.right };
        if units == StepUnits::Radians && !projections::radians_chart(output)
            || units == StepUnits::Degrees
                && (output[0].magnitude() > 180.0 || output[1].magnitude() >= 90.0)
            || output.iter().any(|value| !value.finite())
        {
            return Err(unprovable("linear stage leaves a permitted chart"));
        }
        Ok(output)
    }
}

fn degrees(xy: [I; 2]) -> [I; 2] {
    let factor = (I::pi() / I::point(180.0)).hull(I::point(DEGREES_TO_RADIANS));
    xy.map(|value| value / factor)
}

fn retained_geographic(step: &ProjectionStep, xy: [I; 2]) -> Result<()> {
    if HostDomain::new(&step.lowered)?
        .geographic_rectangle_contains(projections::bounds(degrees(xy)))
        != Some(true)
    {
        return Err(unprovable("stage output exceeds original restrictions"));
    }
    Ok(())
}

fn region_contains(region: Option<&PickRegion>, xy: [I; 2]) -> Result<()> {
    if let Some(region) = region {
        if !region
            .boxes
            .iter()
            .any(|area| area.contains(xy[0].lo, xy[1].lo) && area.contains(xy[0].hi, xy[1].hi))
        {
            return Err(unprovable(
                "rectangle is not enclosed by the selection region",
            ));
        }
    }
    Ok(())
}

impl RectangleProof {
    pub(super) fn require_program(&self, budget: &Preparation) -> Result<()> {
        match &self.0 {
            Ok(_) => Ok(()),
            Err(error) => Err(budget.cloned(error)?),
        }
    }

    #[cfg(test)]
    pub(super) fn without_crs() -> Self {
        Self(Err(unprovable("executor has no CRS chart metadata")))
    }

    /// Capture the pipeline and CRS metadata used by host preparation. No
    /// operation is selected, and a refusal does not affect row execution.
    pub(super) fn new(
        resolution: &Resolution,
        order: AxisOrder,
        definitions: &[&str],
        direction: Direction,
        budget: &Preparation,
    ) -> Result<Self> {
        let unprovable = |reason: &str| {
            budget.error(
                Error::Unsupported,
                format_args!("missing capability: rectangle certification: {reason}"),
            )
        };
        let result = (|| {
            if resolution.row_choice.is_some() {
                return Err(unprovable("per-row operation choice"));
            }
            let [definition] = definitions else {
                return Err(unprovable("operation has no single pipeline"));
            };
            let stages = parse_stages(definition, budget)?
                .map_err(|_| unprovable("selected pipeline has no typed form"))?;
            if stages.is_empty() {
                return Err(unprovable("selected pipeline contains no stages"));
            }
            let mut steps = budget.vector(stages.len())?;
            let reverse = direction == Direction::Inverse;
            for position in 0..stages.len() {
                let index = if reverse {
                    stages.len() - 1 - position
                } else {
                    position
                };
                let mut stage = budget.cloned(&stages[index])?;
                stage.inverse ^= reverse;
                budget.push(
                    &mut steps,
                    match &stage.kind {
                        OperationStageKind::Noop => continue,
                        OperationStageKind::AxisSwap { order } => {
                            Step::Linear(axis_swap(&stage, order, budget)?, I::point(1.0))
                        }
                        OperationStageKind::UnitConvert(units) => {
                            let step = unit_conversion(&stage, units, budget)?;
                            let RouteStepKind::UnitConvert { xy_factor, .. } = step.kind else {
                                unreachable!()
                            };
                            let factor = (unit_factor(&stage, units.xy_in.as_deref(), budget)?
                                / unit_factor(&stage, units.xy_out.as_deref(), budget)?)
                            .hull(I::point(xy_factor));
                            Step::Linear(step, factor)
                        }
                        OperationStageKind::Projection { parameters } => Step::Projection {
                            effective: projection_step(
                                &stage,
                                parameters,
                                resolution.transverse_mercator_default,
                                budget,
                            )?,
                            original: if reverse {
                                Some(projection_step(
                                    &stages[index],
                                    parameters,
                                    resolution.transverse_mercator_default,
                                    budget,
                                )?)
                            } else {
                                None
                            },
                        },
                        _ => {
                            return Err(unprovable("selected stage has no mathematical enclosure"))
                        }
                    },
                )?;
            }
            let mut charts = [
                Chart::new(
                    resolution.coordinate_kinds[0],
                    &resolution.source_ordinates,
                    order,
                    budget,
                )?,
                Chart::new(
                    resolution.coordinate_kinds[1],
                    &resolution.target_ordinates,
                    order,
                    budget,
                )?,
            ];
            if reverse {
                charts.swap(0, 1);
            }
            Ok(Program {
                charts,
                steps,
                direction,
            })
        })();
        match result {
            Err(error @ Error::ResourceLimit(_)) => Err(error),
            result => Ok(Self(result)),
        }
    }

    pub(super) fn certify(
        &self,
        dimensions: usize,
        region: Option<&PickRegion>,
        bounds: [f64; 4],
    ) -> Result<()> {
        // Opaque integer observations keep the signed-zero exception from becoming
        // floating comparisons that treat subnormal operands as zero under DAZ.
        let reversed = |lo: f64, hi: f64| {
            lo.total_cmp(&hi).is_gt()
                && !(std::hint::black_box(lo.to_bits()) == 0
                    && std::hint::black_box(hi.to_bits()) == 1_u64 << 63)
        };
        if bounds.iter().any(|value| !value.is_finite())
            || reversed(bounds[0], bounds[2])
            || reversed(bounds[1], bounds[3])
        {
            return Err(Error::InvalidArgument(
                "rectangle bounds must be finite and ordered on both axes".into(),
            ));
        }
        if dimensions != 2 {
            return Err(Error::InvalidArgument(
                "rectangle certification requires a two-dimensional executor".into(),
            ));
        }
        let program = self.0.as_ref().map_err(Clone::clone)?;
        if !I::arithmetic_supported() {
            return Err(unprovable(
                "proof arithmetic requires IEEE gradual underflow",
            ));
        }
        let mut xy = [
            I {
                lo: bounds[0],
                hi: bounds[2],
            },
            I {
                lo: bounds[1],
                hi: bounds[3],
            },
        ];
        if !program.charts[0].contains(xy) {
            return Err(unprovable(
                "rectangle leaves a permitted longitude/latitude chart",
            ));
        }
        if program.direction == Direction::Forward {
            region_contains(region, xy)?;
        }
        for step in &program.steps {
            xy = step.enclose(xy)?;
        }
        if !program.charts[1].contains(xy) {
            return Err(unprovable("output enclosure leaves a permitted chart"));
        }
        if program.direction == Direction::Inverse {
            region_contains(region, xy)?;
        }
        Ok(())
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::stages::{OperationStage, OperationStageKind, PipelineError};
use crate::proj::crs::preparation::{Joined, Preparation, PreparationFailure};
use crate::{Error, Result as CrateResult};
use serde::{Deserialize, Serialize};

/// How the caller chooses the coordinate epoch of a batch.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "choice", rename_all = "snake_case")]
pub enum EpochChoice {
    /// A decimal year that applies to every input and output coordinate.
    Supplied {
        #[serde(with = "decimal_text")]
        decimal_year: f64,
    },
    /// The reference epoch of the route's only time-dependent stage.
    ReferenceEpoch,
}

impl crate::proj::crs::preparation::JsonSchema for EpochChoice {
    const BUFFERED: bool = true;
    fn error_context() -> CrateResult<usize> {
        Ok(concat!(
            "internally tagged enum EpochChoice ",
            "`choice`, `supplied`, `reference_epoch`, `decimal_year`, ",
            " is not a finite decimal year"
        )
        .len())
    }
}

/// The coordinate epoch that a resolution records, and how it was chosen.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "choice", rename_all = "snake_case")]
pub enum ResolvedEpoch {
    Supplied {
        #[serde(with = "decimal_text")]
        decimal_year: f64,
    },
    ReferenceEpoch {
        #[serde(with = "decimal_text")]
        decimal_year: f64,
        stage: usize,
    },
    NotRequired,
    /// The route contains stages whose time dependence is unknown.
    Undetermined {
        reason: String,
    },
}

impl crate::proj::crs::preparation::HeapStorage for ResolvedEpoch {
    fn heap_bytes(&self) -> crate::Result<usize> {
        match self {
            Self::Undetermined { reason } => reason.heap_bytes(),
            _ => Ok(0),
        }
    }
    fn clone_bytes(&self) -> crate::Result<usize> {
        match self {
            Self::Undetermined { reason } => reason.clone_bytes(),
            _ => Ok(0),
        }
    }
}

/// Decimal years as JSON text, so that a record keeps the exact value.
mod decimal_text {
    use serde::{de::Error, Deserialize, Deserializer, Serializer};

    pub(super) fn serialize<S: Serializer>(value: &f64, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(value)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
        let text = String::deserialize(deserializer)?;
        text.parse::<f64>()
            .ok()
            .filter(|value| value.is_finite())
            .ok_or_else(|| D::Error::custom(format_args!("{text} is not a finite decimal year")))
    }
}

/// The epoch choice of a request whose CRS definitions may carry a
/// coordinate epoch, as `proj_create_crs_to_crs` applies one to a row without
/// a time: the source definition's epoch, or the target's when the source has
/// none. A definition's epoch is a supplied epoch. Definitions with two
/// different epochs ask for a point motion between epochs, which one batch
/// epoch cannot express, and fail with `Error::Unsupported`. A requested
/// choice other than the same supplied year fails with
/// `Error::InvalidArgument`.
pub(super) fn definition_epoch(
    choice: Option<EpochChoice>,
    source: (&str, Option<f64>),
    target: (&str, Option<f64>),
    budget: &Preparation,
) -> CrateResult<Option<EpochChoice>> {
    let (definition, decimal_year) = match (source, target) {
        ((_, None), (_, None)) => return Ok(choice),
        ((source, Some(from)), (target, Some(to))) if from != to => {
            return Err(budget.error(
                Error::Unsupported,
                format_args!(
                    "the source {source} has coordinate epoch {from} and the target {target} has \
                 coordinate epoch {to}; operation resolution applies one epoch to a batch and \
                 does not move coordinates between epochs"
                ),
            ))
        }
        ((definition, Some(year)), _) | (_, (definition, Some(year))) => (definition, year),
    };
    match choice {
        None => Ok(Some(EpochChoice::Supplied { decimal_year })),
        Some(EpochChoice::Supplied {
            decimal_year: supplied,
        }) if supplied == decimal_year => Ok(choice),
        Some(EpochChoice::Supplied {
            decimal_year: supplied,
        }) => Err(budget.error(
            Error::InvalidArgument,
            format_args!(
            "epoch {supplied} conflicts with the coordinate epoch {decimal_year} of {definition}"
        ),
        )),
        Some(EpochChoice::ReferenceEpoch) => Err(budget.error(
            Error::InvalidArgument,
            format_args!(
            "reference_epoch conflicts with the coordinate epoch {decimal_year} of {definition}"
        ),
        )),
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(super) enum EpochFailure {
    Required { stages: Vec<usize> },
    ReferenceUnavailable { detail: String },
}

struct TimeDependence {
    stages: Vec<(usize, Option<f64>)>,
    undetermined: Option<String>,
}

fn time_dependence(
    stages: &Result<Vec<OperationStage>, PipelineError>,
    budget: &Preparation,
) -> CrateResult<TimeDependence> {
    let stages = match stages {
        Ok(stages) => stages,
        Err(error) => {
            return Ok(TimeDependence {
                stages: Vec::new(),
                undetermined: Some(budget.format(format_args!(
                    "the pipeline definition is unreadable: {error}"
                ))?),
            })
        }
    };
    let mut dependent = Vec::new();
    let mut untyped = Vec::new();
    for stage in stages {
        match &stage.kind {
            OperationStageKind::Helmert(helmert) if helmert.rates.is_some() => {
                budget.push(&mut dependent, (stage.index, helmert.reference_epoch))?;
            }
            OperationStageKind::VerticalGridShift(shift)
                if shift.reference_epoch.is_some() || shift.final_epoch.is_some() =>
            {
                budget.push(&mut dependent, (stage.index, None))?;
            }
            OperationStageKind::Untyped { .. } => budget.push(&mut untyped, stage.index)?,
            _ => {}
        }
    }
    let undetermined = if untyped.is_empty() {
        None
    } else {
        Some(budget.format(format_args!(
            "the time dependence of untyped stages {} is unknown",
            Joined(&untyped, ", ")
        ))?)
    };
    budget.discard(untyped)?;
    Ok(TimeDependence {
        stages: dependent,
        undetermined,
    })
}

pub(super) fn resolve_epoch(
    stages: &Result<Vec<OperationStage>, PipelineError>,
    choice: Option<EpochChoice>,
    budget: &Preparation,
) -> Result<ResolvedEpoch, PreparationFailure<EpochFailure>> {
    let dependence = time_dependence(stages, budget)?;
    match choice {
        Some(EpochChoice::Supplied { decimal_year }) => {
            Ok(ResolvedEpoch::Supplied { decimal_year })
        }
        Some(EpochChoice::ReferenceEpoch) => {
            if let Some(reason) = dependence.undetermined {
                return Err(PreparationFailure::Detail(
                    EpochFailure::ReferenceUnavailable { detail: reason },
                ));
            }
            match dependence.stages.as_slice() {
                [(stage, Some(decimal_year))] => Ok(ResolvedEpoch::ReferenceEpoch {
                    decimal_year: *decimal_year,
                    stage: *stage,
                }),
                [(stage, None)] => Err(PreparationFailure::Detail(
                    EpochFailure::ReferenceUnavailable {
                        detail: budget.format(format_args!(
                            "time-dependent stage {stage} has no reference epoch"
                        ))?,
                    },
                )),
                [] => Err(PreparationFailure::Detail(
                    EpochFailure::ReferenceUnavailable {
                        detail: budget.string("the route has no time-dependent stage")?,
                    },
                )),
                many => Err(PreparationFailure::Detail(
                    EpochFailure::ReferenceUnavailable {
                        detail: budget.format(format_args!(
                            "the route has {} time-dependent stages",
                            many.len()
                        ))?,
                    },
                )),
            }
        }
        None if !dependence.stages.is_empty() => {
            Err(PreparationFailure::Detail(EpochFailure::Required {
                stages: budget.collect(dependence.stages.iter().map(|(stage, _)| *stage))?,
            }))
        }
        None => Ok(match dependence.undetermined {
            Some(reason) => ResolvedEpoch::Undetermined { reason },
            None => ResolvedEpoch::NotRequired,
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::super::stages::parse_stages;
    use super::*;

    fn resolve_epoch(
        stages: &Result<Vec<OperationStage>, PipelineError>,
        choice: Option<EpochChoice>,
    ) -> Result<ResolvedEpoch, EpochFailure> {
        super::resolve_epoch(stages, choice, &Preparation::new(None, 0).unwrap()).map_err(
            |failure| match failure {
                PreparationFailure::Detail(detail) => detail,
                PreparationFailure::Call(error) => panic!("{error}"),
            },
        )
    }

    const REGIONAL: &str = "+proj=pipeline +step +proj=axisswap +order=2,1 \
        +step +proj=unitconvert +xy_in=deg +xy_out=rad \
        +step +proj=vgridshift +grids=us_noaa_g2018u0.tif +multiplier=1 \
        +step +proj=cart +ellps=GRS80 \
        +step +inv +proj=helmert +x=1.0053 +y=-1.90921 +z=-0.54157 \
        +rx=-0.02678138 +ry=0.00042027 +rz=-0.01093206 +s=0.00368999 \
        +dx=0.00079 +dy=-0.0006 +dz=-0.00134 +drx=-6.667e-05 +dry=0.00075744 \
        +drz=5.133e-05 +ds=-0.00010201 +t_epoch=2010 +convention=coordinate_frame \
        +step +inv +proj=cart +ellps=WGS84 \
        +step +proj=unitconvert +xy_in=rad +xy_out=deg \
        +step +proj=axisswap +order=2,1";

    #[test]
    fn time_dependent_route_requires_an_epoch() {
        let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

        let stages = parse_stages(REGIONAL, budget).unwrap();
        assert_eq!(
            resolve_epoch(&stages, None),
            Err(EpochFailure::Required { stages: vec![4] })
        );
        assert_eq!(
            resolve_epoch(
                &stages,
                Some(EpochChoice::Supplied {
                    decimal_year: 2006.0429245276637
                })
            ),
            Ok(ResolvedEpoch::Supplied {
                decimal_year: 2006.0429245276637
            })
        );
        assert_eq!(
            resolve_epoch(&stages, Some(EpochChoice::ReferenceEpoch)),
            Ok(ResolvedEpoch::ReferenceEpoch {
                decimal_year: 2010.0,
                stage: 4
            })
        );
    }

    #[test]
    fn decimal_years_serialize_as_exact_text() {
        let choice = EpochChoice::Supplied {
            decimal_year: 2006.0429245276637,
        };
        let text = serde_json::to_string(&choice).unwrap();
        assert_eq!(
            text,
            r#"{"choice":"supplied","decimal_year":"2006.0429245276637"}"#
        );
        assert_eq!(serde_json::from_str::<EpochChoice>(&text).unwrap(), choice);
        assert!(serde_json::from_str::<EpochChoice>(
            r#"{"choice":"supplied","decimal_year":"inf"}"#
        )
        .is_err());
    }

    #[test]
    fn static_route_needs_no_epoch_and_has_no_reference_epoch() {
        let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

        let stages = parse_stages(
            "+proj=pipeline +step +proj=unitconvert +xy_in=deg +xy_out=rad \
             +step +proj=vgridshift +grids=us_nga_egm96_15.tif +multiplier=1 \
             +step +proj=unitconvert +xy_in=rad +xy_out=deg",
            budget,
        )
        .unwrap();
        assert_eq!(resolve_epoch(&stages, None), Ok(ResolvedEpoch::NotRequired));
        assert!(matches!(
            resolve_epoch(&stages, Some(EpochChoice::ReferenceEpoch)),
            Err(EpochFailure::ReferenceUnavailable { .. })
        ));
    }

    #[test]
    fn untyped_stages_leave_the_requirement_undetermined() {
        let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

        let stages = parse_stages(
            "+proj=pipeline +step +proj=deformation +t_epoch=2010",
            budget,
        )
        .unwrap();
        assert!(matches!(
            resolve_epoch(&stages, None),
            Ok(ResolvedEpoch::Undetermined { .. })
        ));
        assert!(matches!(
            resolve_epoch(&stages, Some(EpochChoice::ReferenceEpoch)),
            Err(EpochFailure::ReferenceUnavailable { .. })
        ));
        assert!(matches!(
            resolve_epoch(&parse_stages("", budget).unwrap(), None),
            Ok(ResolvedEpoch::Undetermined { .. })
        ));
    }

    #[test]
    fn temporal_grid_shift_requires_an_epoch_without_a_reference_epoch() {
        let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

        let stages = parse_stages(
            "+proj=vgridshift +grids=a.tif +multiplier=1 +t_epoch=2010 +t_final=2020",
            budget,
        )
        .unwrap();
        assert_eq!(
            resolve_epoch(&stages, None),
            Err(EpochFailure::Required { stages: vec![0] })
        );
        assert!(matches!(
            resolve_epoch(&stages, Some(EpochChoice::ReferenceEpoch)),
            Err(EpochFailure::ReferenceUnavailable { .. })
        ));
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed stages parsed from a PROJ pipeline definition.
//!
//! PROJ synthesizes operations for compound CRS requests without concatenated
//! steps, so the pipeline definition is the only structure available for them.
//! A method without a typed form, or a typed method with a parameter outside
//! that form, becomes an untyped stage that keeps every parameter.

use crate::proj::crs::preparation::{heap_fields, HeapStorage, Preparation};
use crate::registry::HelmertConvention;
use serde::{Deserialize, Serialize};
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PipelineError(String);

impl fmt::Display for PipelineError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Parameter {
    pub key: String,
    pub value: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OperationStage {
    pub index: usize,
    pub inverse: bool,
    pub method: String,
    pub kind: OperationStageKind,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum OperationStageKind {
    AxisSwap {
        order: Vec<i8>,
    },
    UnitConvert(UnitConversion),
    Cartesian {
        ellipsoid: Ellipsoid,
    },
    Helmert(HelmertParameters),
    VerticalGridShift(VerticalGridShift),
    /// PROJ `noop`.
    Noop,
    /// PROJ `push`: save the listed ordinates, numbered from 1.
    Push {
        ordinates: Vec<u8>,
    },
    /// PROJ `pop`: restore the listed ordinates, numbered from 1.
    Pop {
        ordinates: Vec<u8>,
    },
    /// A map projection of a registered family. Projections do not depend on
    /// time; the route lowers the stage to a registered profile.
    Projection {
        parameters: Vec<Parameter>,
    },
    Untyped {
        reason: String,
        parameters: Vec<Parameter>,
    },
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct UnitConversion {
    pub xy_in: Option<String>,
    pub xy_out: Option<String>,
    pub z_in: Option<String>,
    pub z_out: Option<String>,
    pub t_in: Option<String>,
    pub t_out: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "form", rename_all = "kebab-case")]
pub enum Ellipsoid {
    Named {
        name: String,
    },
    InverseFlattening {
        semi_major_metres: f64,
        inverse_flattening: f64,
    },
    SemiMinor {
        semi_major_metres: f64,
        semi_minor_metres: f64,
    },
}

/// Helmert parameters in the units of the PROJ `helmert` method.
///
/// Absent translation, rotation, and scale parameters are zero in PROJ.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HelmertParameters {
    pub translation_metres: [f64; 3],
    pub rotation_arcseconds: [f64; 3],
    pub scale_ppm: f64,
    pub rates: Option<HelmertRates>,
    pub reference_epoch: Option<f64>,
    pub convention: Option<HelmertConvention>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HelmertRates {
    pub translation_metres_per_year: [f64; 3],
    pub rotation_arcseconds_per_year: [f64; 3],
    pub scale_ppm_per_year: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerticalGridShift {
    pub grids: Vec<GridReference>,
    pub multiplier: f64,
    pub reference_epoch: Option<f64>,
    pub final_epoch: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GridReference {
    pub name: String,
    pub optional: bool,
}

heap_fields!(Parameter => key, value);
heap_fields!(OperationStage => method, kind);
heap_fields!(PipelineError => 0);
heap_fields!(UnitConversion => xy_in, xy_out, z_in, z_out, t_in, t_out);
heap_fields!(VerticalGridShift => grids);
heap_fields!(GridReference => name);

impl HeapStorage for Ellipsoid {
    fn heap_bytes(&self) -> crate::Result<usize> {
        match self {
            Self::Named { name } => name.heap_bytes(),
            _ => Ok(0),
        }
    }
    fn clone_bytes(&self) -> crate::Result<usize> {
        match self {
            Self::Named { name } => name.clone_bytes(),
            _ => Ok(0),
        }
    }
}

macro_rules! kind_storage {
    ($method:ident) => {
        fn $method(&self) -> crate::Result<usize> {
            match self {
                Self::AxisSwap { order } => order.$method(),
                Self::UnitConvert(value) => value.$method(),
                Self::Cartesian { ellipsoid } => ellipsoid.$method(),
                Self::VerticalGridShift(value) => value.$method(),
                Self::Push { ordinates } | Self::Pop { ordinates } => ordinates.$method(),
                Self::Projection { parameters } => parameters.$method(),
                Self::Untyped { reason, parameters } => reason
                    .$method()?
                    .checked_add(parameters.$method()?)
                    .ok_or_else(crate::proj::crs::preparation::exhausted),
                Self::Helmert(_) | Self::Noop => Ok(0),
            }
        }
    };
}
impl HeapStorage for OperationStageKind {
    kind_storage!(heap_bytes);
    kind_storage!(clone_bytes);
}

type Failure = crate::proj::crs::preparation::PreparationFailure<String>;
type Parsed<T> = Result<T, Failure>;

fn outcome<T>(value: Parsed<T>) -> crate::Result<Result<T, PipelineError>> {
    match value {
        Ok(value) => Ok(Ok(value)),
        Err(Failure::Detail(reason)) => Ok(Err(PipelineError(reason))),
        Err(Failure::Call(error)) => Err(error),
    }
}

pub(super) fn parse_stages(
    definition: &str,
    budget: &Preparation,
) -> crate::Result<Result<Vec<OperationStage>, PipelineError>> {
    outcome((|| {
        let steps = parse_steps(definition, budget)?;
        budget.try_collect(steps.into_iter().enumerate().map(|(index, step)| {
            let kind = match typed_kind(&step.method, &step.parameters, budget) {
                Ok(kind) => kind,
                Err(Failure::Detail(reason)) => OperationStageKind::Untyped {
                    reason,
                    parameters: step.parameters,
                },
                Err(error) => return Err(error),
            };
            Ok(OperationStage {
                index,
                inverse: step.inverse,
                method: step.method,
                kind,
            })
        }))
    })())
}

struct Step {
    inverse: bool,
    method: String,
    parameters: Vec<Parameter>,
}

/// The pipeline of `definition` that runs only the steps in `steps`, which
/// must be a non-empty range of its step indices. Every other step stays in
/// the pipeline with `omit_fwd` and `omit_inv`, so that PROJ gives each step
/// the input and output units that it has in the whole pipeline.
pub(super) fn pipeline_segment(
    definition: &str,
    steps: std::ops::Range<usize>,
    budget: &Preparation,
) -> crate::Result<Result<String, PipelineError>> {
    outcome(segment(definition, steps, budget))
}

fn segment(
    definition: &str,
    steps: std::ops::Range<usize>,
    budget: &Preparation,
) -> Parsed<String> {
    let parsed = parse_steps(definition, budget)?;
    if steps.is_empty() || steps.end > parsed.len() {
        return Err(error(
            format_args!(
                "the pipeline has {} steps, not steps {steps:?}",
                parsed.len()
            ),
            budget,
        ));
    }
    let mut pipeline = budget.string("+proj=pipeline")?;
    for (index, step) in parsed.iter().enumerate() {
        budget.append(&mut pipeline, " +step")?;
        if step.inverse {
            budget.append(&mut pipeline, " +inv")?;
        }
        budget.append(&mut pipeline, " +proj=")?;
        budget.append(&mut pipeline, &step.method)?;
        for parameter in &step.parameters {
            budget.append(&mut pipeline, " +")?;
            budget.append(&mut pipeline, &parameter.key)?;
            if let Some(value) = &parameter.value {
                budget.append(&mut pipeline, "=")?;
                budget.append(&mut pipeline, value)?;
            }
        }
        if !steps.contains(&index) {
            for flag in ["omit_fwd", "omit_inv"] {
                if !step
                    .parameters
                    .iter()
                    .any(|parameter| parameter.key == flag)
                {
                    budget.append(&mut pipeline, " +")?;
                    budget.append(&mut pipeline, flag)?;
                }
            }
        }
    }
    Ok(pipeline)
}

fn error(message: impl fmt::Display, budget: &Preparation) -> Failure {
    match budget.format(format_args!("{message}")) {
        Ok(message) => Failure::Detail(message),
        Err(error) => Failure::Call(error),
    }
}

fn parse_steps(definition: &str, budget: &Preparation) -> Parsed<Vec<Step>> {
    if definition.contains('"') {
        return Err(error(
            "quoted PROJ parameter values have no typed form",
            budget,
        ));
    }
    let tokens = budget.collect(
        definition
            .split_whitespace()
            .map(|token| token.strip_prefix('+').unwrap_or(token)),
    )?;
    if tokens.is_empty() {
        return Err(error("PROJ exported no pipeline definition", budget));
    }
    if !tokens.contains(&"proj=pipeline") {
        return Ok(budget.collect([parse_step(&tokens, budget)?])?);
    }
    let mut groups = tokens.split(|token| *token == "step");
    let global = groups.next().unwrap_or_default();
    if let Some(parameter) = global.iter().find(|token| **token != "proj=pipeline") {
        return Err(error(
            format_args!("pipeline-level parameter {parameter} has no typed form"),
            budget,
        ));
    }
    if global.len() != 1 {
        return Err(error("pipeline must begin with one proj=pipeline", budget));
    }
    let steps = budget.try_collect(groups.map(|tokens| parse_step(tokens, budget)))?;
    if steps.is_empty() {
        return Err(error("pipeline has no steps", budget));
    }
    Ok(steps)
}

fn parse_step(tokens: &[&str], budget: &Preparation) -> Parsed<Step> {
    let mut inverse = false;
    let mut method = None;
    let mut parameters: Vec<Parameter> = Vec::new();
    for token in tokens {
        if *token == "inv" {
            if inverse {
                return Err(error("pipeline step repeats inv", budget));
            }
            inverse = true;
            continue;
        }
        let (key, value) = match token.split_once('=') {
            Some((key, value)) => (key, Some(budget.string(value)?)),
            None => (*token, None),
        };
        if key.is_empty() {
            return Err(error(
                format_args!("pipeline token {token} has no key"),
                budget,
            ));
        }
        if key == "proj" {
            let name = value.filter(|name| !name.is_empty());
            if method.replace(name).is_some() {
                return Err(error("pipeline step repeats proj", budget));
            }
            continue;
        }
        if parameters.iter().any(|parameter| parameter.key == key) {
            return Err(error(format_args!("pipeline step repeats {key}"), budget));
        }
        budget.push(
            &mut parameters,
            Parameter {
                key: budget.string(key)?,
                value,
            },
        )?;
    }
    match method {
        Some(Some(method)) if method != "pipeline" => Ok(Step {
            inverse,
            method,
            parameters,
        }),
        Some(Some(_)) => Err(error("nested pipelines have no typed form", budget)),
        _ => Err(error("pipeline step has no proj method", budget)),
    }
}

/// Reads the parameters of one step and rejects any key it does not consume.
struct Reader<'a> {
    parameters: &'a [Parameter],
    consumed: Vec<&'a str>,
    budget: &'a Preparation,
}

impl<'a> Reader<'a> {
    fn new(parameters: &'a [Parameter], budget: &'a Preparation) -> Self {
        Self {
            parameters,
            consumed: Vec::new(),
            budget,
        }
    }

    fn text(&mut self, key: &'a str) -> Parsed<Option<&'a str>> {
        let budget = self.budget;

        let Some(parameter) = self
            .parameters
            .iter()
            .find(|parameter| parameter.key == key)
        else {
            return Ok(None);
        };
        budget.push(&mut self.consumed, key)?;
        parameter
            .value
            .as_deref()
            .filter(|value| !value.is_empty())
            .map(Some)
            .ok_or_else(|| error(format_args!("parameter {key} has no value"), budget))
    }

    fn number(&mut self, key: &'a str) -> Parsed<Option<f64>> {
        let budget = self.budget;

        self.text(key)?
            .map(|value| {
                value
                    .parse::<f64>()
                    .ok()
                    .filter(|number| number.is_finite())
                    .ok_or_else(|| {
                        error(
                            format_args!("parameter {key}={value} is not a finite number"),
                            budget,
                        )
                    })
            })
            .transpose()
    }

    fn zero_default(&mut self, key: &'a str) -> Parsed<f64> {
        Ok(self.number(key)?.unwrap_or(0.0))
    }

    fn finish<T>(self, value: T) -> Parsed<T> {
        let budget = self.budget;

        match self
            .parameters
            .iter()
            .find(|parameter| !self.consumed.contains(&parameter.key.as_str()))
        {
            Some(parameter) => Err(error(
                format_args!("parameter {} has no typed form", parameter.key),
                budget,
            )),
            None => Ok(value),
        }
    }
}

/// Parameters that give a projection stage a datum, grid, or time meaning
/// beyond the projection itself.
const NON_PROJECTION_PARAMETERS: [&str; 6] = [
    "towgs84",
    "nadgrids",
    "geoidgrids",
    "t_epoch",
    "t_final",
    "datum",
];

fn typed_kind(
    method: &str,
    parameters: &[Parameter],
    budget: &Preparation,
) -> Parsed<OperationStageKind> {
    if crate::registry::is_projection_method(method) {
        if let Some(parameter) = parameters
            .iter()
            .find(|parameter| NON_PROJECTION_PARAMETERS.contains(&parameter.key.as_str()))
        {
            return Err(error(
                format_args!("projection parameter {} has no typed form", parameter.key),
                budget,
            ));
        }
        return Ok(OperationStageKind::Projection {
            parameters: budget.to_vec(parameters)?,
        });
    }
    match method {
        // PROJ's noop passes every coordinate through and reads none of its
        // parameters.
        "noop" => return Ok(OperationStageKind::Noop),
        "push" => {
            return Ok(OperationStageKind::Push {
                ordinates: stack_ordinates(parameters, budget)?,
            })
        }
        "pop" => {
            return Ok(OperationStageKind::Pop {
                ordinates: stack_ordinates(parameters, budget)?,
            })
        }
        _ => {}
    }
    let mut reader = Reader::new(parameters, budget);
    let kind = match method {
        "axisswap" => OperationStageKind::AxisSwap {
            order: axis_order(&mut reader)?,
        },
        "unitconvert" => OperationStageKind::UnitConvert(UnitConversion {
            xy_in: reader
                .text("xy_in")?
                .map(|text| budget.string(text))
                .transpose()?,
            xy_out: reader
                .text("xy_out")?
                .map(|text| budget.string(text))
                .transpose()?,
            z_in: reader
                .text("z_in")?
                .map(|text| budget.string(text))
                .transpose()?,
            z_out: reader
                .text("z_out")?
                .map(|text| budget.string(text))
                .transpose()?,
            t_in: reader
                .text("t_in")?
                .map(|text| budget.string(text))
                .transpose()?,
            t_out: reader
                .text("t_out")?
                .map(|text| budget.string(text))
                .transpose()?,
        }),
        "cart" => OperationStageKind::Cartesian {
            ellipsoid: ellipsoid(&mut reader)?,
        },
        "helmert" => OperationStageKind::Helmert(helmert(&mut reader)?),
        "vgridshift" => OperationStageKind::VerticalGridShift(vertical_grid_shift(&mut reader)?),
        _ => {
            return Err(error(
                format_args!("method {method} has no typed form"),
                budget,
            ))
        }
    };
    reader.finish(kind)
}

/// The ordinates that a `push` or `pop` stage names with its `v_1` to `v_4`
/// flags. Every parameter must be such a flag.
fn stack_ordinates(parameters: &[Parameter], budget: &Preparation) -> Parsed<Vec<u8>> {
    let mut ordinates = budget.vector(parameters.len())?;
    for parameter in parameters {
        let ordinate = match (parameter.key.as_str(), &parameter.value) {
            ("v_1", None) => 1,
            ("v_2", None) => 2,
            ("v_3", None) => 3,
            ("v_4", None) => 4,
            _ => {
                return Err(error(
                    format_args!("parameter {} has no typed form", parameter.key),
                    budget,
                ))
            }
        };
        ordinates.push(ordinate);
    }
    ordinates.sort_unstable();
    Ok(ordinates)
}

fn axis_order(reader: &mut Reader<'_>) -> Parsed<Vec<i8>> {
    let budget = reader.budget;

    let value = reader
        .text("order")?
        .ok_or_else(|| error("axisswap without order has no typed form", budget))?;
    let order = budget.try_collect(value.split(',').map(|axis| {
        axis.parse::<i8>()
            .ok()
            .filter(|axis| (1..=4).contains(&axis.unsigned_abs()))
            .ok_or_else(|| error(format_args!("axisswap order {value} is invalid"), budget))
    }))?;
    let mut axes = budget.collect(order.iter().map(|axis| axis.unsigned_abs()))?;
    axes.sort_unstable();
    axes.dedup();
    if axes.len() != order.len() {
        return Err(error(
            format_args!("axisswap order {value} repeats an axis"),
            budget,
        ));
    }
    Ok(order)
}

fn ellipsoid(reader: &mut Reader<'_>) -> Parsed<Ellipsoid> {
    let budget = reader.budget;

    let name = reader.text("ellps")?;
    let semi_major = reader.number("a")?;
    let inverse_flattening = reader.number("rf")?;
    let semi_minor = reader.number("b")?;
    match (name, semi_major, inverse_flattening, semi_minor) {
        (Some(name), None, None, None) => Ok(Ellipsoid::Named {
            name: budget.string(name)?,
        }),
        (None, Some(semi_major_metres), Some(inverse_flattening), None) => {
            Ok(Ellipsoid::InverseFlattening {
                semi_major_metres,
                inverse_flattening,
            })
        }
        (None, Some(semi_major_metres), None, Some(semi_minor_metres)) => {
            Ok(Ellipsoid::SemiMinor {
                semi_major_metres,
                semi_minor_metres,
            })
        }
        _ => Err(error("ellipsoid definition has no typed form", budget)),
    }
}

fn helmert(reader: &mut Reader<'_>) -> Parsed<HelmertParameters> {
    let budget = reader.budget;

    let translation_metres = [
        reader.zero_default("x")?,
        reader.zero_default("y")?,
        reader.zero_default("z")?,
    ];
    let rotation_arcseconds = [
        reader.zero_default("rx")?,
        reader.zero_default("ry")?,
        reader.zero_default("rz")?,
    ];
    let scale_ppm = reader.zero_default("s")?;
    let rate_values = [
        reader.number("dx")?,
        reader.number("dy")?,
        reader.number("dz")?,
        reader.number("drx")?,
        reader.number("dry")?,
        reader.number("drz")?,
        reader.number("ds")?,
    ];
    let rates = rate_values.iter().any(Option::is_some).then(|| {
        let [dx, dy, dz, drx, dry, drz, ds] = rate_values.map(|value| value.unwrap_or(0.0));
        HelmertRates {
            translation_metres_per_year: [dx, dy, dz],
            rotation_arcseconds_per_year: [drx, dry, drz],
            scale_ppm_per_year: ds,
        }
    });
    let reference_epoch = reader.number("t_epoch")?;
    let convention = match reader.text("convention")? {
        None => None,
        Some("position_vector") => Some(HelmertConvention::PositionVector),
        Some("coordinate_frame") => Some(HelmertConvention::CoordinateFrame),
        Some(other) => {
            return Err(error(
                format_args!("Helmert convention {other} has no typed form"),
                budget,
            ))
        }
    };
    let rotates = rotation_arcseconds.iter().any(|value| *value != 0.0)
        || rates.as_ref().is_some_and(|rates| {
            rates
                .rotation_arcseconds_per_year
                .iter()
                .any(|value| *value != 0.0)
        });
    if rotates && convention.is_none() {
        return Err(error(
            "Helmert rotation without a convention has no typed form",
            budget,
        ));
    }
    if rates.is_some() && reference_epoch.is_none() {
        return Err(error(
            "Helmert rates without t_epoch have no typed form",
            budget,
        ));
    }
    Ok(HelmertParameters {
        translation_metres,
        rotation_arcseconds,
        scale_ppm,
        rates,
        reference_epoch,
        convention,
    })
}

fn vertical_grid_shift(reader: &mut Reader<'_>) -> Parsed<VerticalGridShift> {
    let budget = reader.budget;

    let grids = budget.try_collect(
        reader
            .text("grids")?
            .ok_or_else(|| error("vgridshift without grids has no typed form", budget))?
            .split(',')
            .map(|grid| {
                let (name, optional) = match grid.strip_prefix('@') {
                    Some(name) => (name, true),
                    None => (grid, false),
                };
                if name.is_empty() {
                    return Err(error("vgridshift grid list has an empty entry", budget));
                }
                Ok(GridReference {
                    name: budget.string(name)?,
                    optional,
                })
            }),
    )?;
    let multiplier = reader.number("multiplier")?.ok_or_else(|| {
        error(
            "vgridshift without an explicit multiplier has no typed form",
            budget,
        )
    })?;
    Ok(VerticalGridShift {
        grids,
        multiplier,
        reference_epoch: reader.number("t_epoch")?,
        final_epoch: reader.number("t_final")?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const REGIONAL: &str = "+proj=pipeline +step +proj=axisswap +order=2,1 +step +proj=unitconvert +xy_in=deg +xy_out=rad +step +proj=vgridshift +grids=us_noaa_g2018u0.tif +multiplier=1 +step +proj=cart +ellps=GRS80 +step +inv +proj=helmert +x=1.0053 +y=-1.90921 +z=-0.54157 +rx=0.02678138 +ry=-0.00042027 +rz=0.01093206 +s=0.00036891 +dx=0.00079 +dy=-0.0006 +dz=-0.00144 +drx=6.667e-05 +dry=-0.00075744 +drz=-5.133e-05 +ds=-7.201e-05 +t_epoch=2010 +convention=coordinate_frame +step +inv +proj=cart +ellps=WGS84 +step +proj=unitconvert +xy_in=rad +xy_out=deg +step +proj=axisswap +order=2,1";

    fn kinds(definition: &str) -> Vec<OperationStageKind> {
        let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

        parse_stages(definition, budget)
            .unwrap()
            .unwrap()
            .into_iter()
            .map(|stage| stage.kind)
            .collect()
    }

    #[test]
    fn regional_route_has_typed_stages_in_order() {
        let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

        let stages = parse_stages(REGIONAL, budget).unwrap().unwrap();
        let methods: Vec<(&str, bool)> = stages
            .iter()
            .map(|stage| (stage.method.as_str(), stage.inverse))
            .collect();
        assert_eq!(
            methods,
            [
                ("axisswap", false),
                ("unitconvert", false),
                ("vgridshift", false),
                ("cart", false),
                ("helmert", true),
                ("cart", true),
                ("unitconvert", false),
                ("axisswap", false),
            ]
        );
        assert!(stages
            .iter()
            .all(|stage| !matches!(stage.kind, OperationStageKind::Untyped { .. })));
        assert_eq!(
            stages[2].kind,
            OperationStageKind::VerticalGridShift(VerticalGridShift {
                grids: vec![GridReference {
                    name: "us_noaa_g2018u0.tif".into(),
                    optional: false,
                }],
                multiplier: 1.0,
                reference_epoch: None,
                final_epoch: None,
            })
        );
        assert_eq!(
            stages[4].kind,
            OperationStageKind::Helmert(HelmertParameters {
                translation_metres: [1.0053, -1.90921, -0.54157],
                rotation_arcseconds: [0.02678138, -0.00042027, 0.01093206],
                scale_ppm: 0.00036891,
                rates: Some(HelmertRates {
                    translation_metres_per_year: [0.00079, -0.0006, -0.00144],
                    rotation_arcseconds_per_year: [6.667e-05, -0.00075744, -5.133e-05],
                    scale_ppm_per_year: -7.201e-05,
                }),
                reference_epoch: Some(2010.0),
                convention: Some(HelmertConvention::CoordinateFrame),
            })
        );
        assert_eq!(
            stages[5].kind,
            OperationStageKind::Cartesian {
                ellipsoid: Ellipsoid::Named {
                    name: "WGS84".into()
                }
            }
        );
        assert_eq!(
            stages[0].kind,
            OperationStageKind::AxisSwap { order: vec![2, 1] }
        );
    }

    #[test]
    fn unprefixed_definition_matches_prefixed_definition() {
        let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

        assert_eq!(
            parse_stages(REGIONAL, budget).unwrap().unwrap(),
            parse_stages(&REGIONAL.replace('+', ""), budget)
                .unwrap()
                .unwrap()
        );
    }

    #[test]
    fn single_operation_is_one_stage() {
        let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

        let stages = parse_stages("+proj=cart +ellps=GRS80", budget)
            .unwrap()
            .unwrap();
        assert_eq!(stages.len(), 1);
        assert_eq!(stages[0].method, "cart");
    }

    #[test]
    fn unknown_method_and_unknown_parameter_keep_every_parameter() {
        let kinds = kinds(
            "+proj=pipeline +step +proj=deformation +grids=a.tif +t_epoch=2010 +step +proj=helmert +x=1 +exact",
        );
        let OperationStageKind::Untyped { reason, parameters } = &kinds[0] else {
            panic!("{kinds:?}");
        };
        assert!(reason.contains("deformation"), "{reason}");
        assert_eq!(parameters.len(), 2);
        let OperationStageKind::Untyped { reason, parameters } = &kinds[1] else {
            panic!("{kinds:?}");
        };
        assert!(reason.contains("exact"), "{reason}");
        assert_eq!(
            parameters[1],
            Parameter {
                key: "exact".into(),
                value: None
            }
        );
    }

    #[test]
    fn optional_grids_and_time_bounds_are_typed() {
        let kinds = kinds(
            "+proj=vgridshift +grids=@a.tif,b.tif +multiplier=-1 +t_epoch=2010 +t_final=2020.5",
        );
        assert_eq!(
            kinds[0],
            OperationStageKind::VerticalGridShift(VerticalGridShift {
                grids: vec![
                    GridReference {
                        name: "a.tif".into(),
                        optional: true
                    },
                    GridReference {
                        name: "b.tif".into(),
                        optional: false
                    },
                ],
                multiplier: -1.0,
                reference_epoch: Some(2010.0),
                final_epoch: Some(2020.5),
            })
        );
    }

    #[test]
    fn implicit_or_non_numeric_semantics_are_untyped() {
        for definition in [
            "+proj=vgridshift +grids=a.tif",
            "+proj=vgridshift +grids=a.tif +multiplier=1 +t_final=now",
            "+proj=vgridshift +grids=a.tif,,b.tif +multiplier=1",
            "+proj=helmert +rx=1",
            "+proj=helmert +dx=1",
            "+proj=helmert +x=nan",
            "+proj=helmert +x=inf",
            "+proj=helmert +convention=unknown",
            "+proj=cart +ellps=GRS80 +a=6378137",
            "+proj=cart",
            "+proj=axisswap +order=1,1",
            "+proj=axisswap +order=0,1",
            "+proj=axisswap +axis=neu",
            "+proj=unitconvert +xy_in",
        ] {
            assert!(
                matches!(kinds(definition)[0], OperationStageKind::Untyped { .. }),
                "{definition}"
            );
        }
    }

    #[test]
    fn helmert_defaults_are_zero_without_rates() {
        assert_eq!(
            kinds("+proj=helmert +x=1 +convention=position_vector")[0],
            OperationStageKind::Helmert(HelmertParameters {
                translation_metres: [1.0, 0.0, 0.0],
                rotation_arcseconds: [0.0; 3],
                scale_ppm: 0.0,
                rates: None,
                reference_epoch: None,
                convention: Some(HelmertConvention::PositionVector),
            })
        );
    }

    #[test]
    fn datum_shift_pipeline_stages_are_typed() {
        let amersfoort = "+proj=pipeline +step +inv +proj=sterea +lat_0=52.1561605555556 +lon_0=5.38763888888889 +k=0.9999079 +x_0=155000 +y_0=463000 +ellps=bessel +step +proj=push +v_3 +step +proj=cart +ellps=bessel +step +proj=helmert +x=565.4171 +y=50.3319 +z=465.5524 +rx=1.9342 +ry=-1.6677 +rz=9.1019 +s=4.0725 +convention=coordinate_frame +step +inv +proj=cart +ellps=WGS84 +step +proj=pop +v_3 +step +proj=webmerc +lat_0=0 +lon_0=0 +x_0=0 +y_0=0 +ellps=WGS84";
        let stages = kinds(amersfoort);
        assert!(
            matches!(&stages[0], OperationStageKind::Projection { parameters } if parameters.len() == 6)
        );
        assert_eq!(stages[1], OperationStageKind::Push { ordinates: vec![3] });
        assert_eq!(stages[5], OperationStageKind::Pop { ordinates: vec![3] });
        assert!(matches!(&stages[6], OperationStageKind::Projection { .. }));
        assert_eq!(kinds("+proj=noop")[0], OperationStageKind::Noop);
        assert_eq!(
            kinds("+proj=noop +ellps=GRS80")[0],
            OperationStageKind::Noop
        );
        assert_eq!(
            kinds("+proj=push +v_3 +v_1")[0],
            OperationStageKind::Push {
                ordinates: vec![1, 3]
            }
        );
    }

    #[test]
    fn projections_with_datum_or_time_meaning_and_unknown_stack_flags_are_untyped() {
        for definition in [
            "+proj=tmerc +towgs84=1,2,3",
            "+proj=utm +zone=18 +nadgrids=a.gsb",
            "+proj=lcc +lat_1=33 +datum=NAD83",
            "+proj=push +v_5",
            "+proj=pop +v_3=1",
        ] {
            assert!(
                matches!(kinds(definition)[0], OperationStageKind::Untyped { .. }),
                "{definition}"
            );
        }
    }

    #[test]
    fn a_pipeline_segment_omits_the_other_steps() {
        let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

        let definition = "+proj=pipeline +step +inv +proj=utm +zone=55 +south +ellps=GRS80 +step +proj=push +v_3 +step +proj=cart +ellps=GRS80 +omit_fwd";
        assert_eq!(
            pipeline_segment(definition, 0..2, budget).unwrap().unwrap(),
            "+proj=pipeline +step +inv +proj=utm +zone=55 +south +ellps=GRS80 +step +proj=push +v_3 +step +proj=cart +ellps=GRS80 +omit_fwd +omit_inv"
        );
        assert_eq!(
            pipeline_segment(definition, 1..3, budget).unwrap().unwrap(),
            "+proj=pipeline +step +inv +proj=utm +zone=55 +south +ellps=GRS80 +omit_fwd +omit_inv +step +proj=push +v_3 +step +proj=cart +ellps=GRS80 +omit_fwd"
        );
        assert_eq!(
            pipeline_segment("+proj=utm +zone=18 +ellps=GRS80", 0..1, budget)
                .unwrap()
                .unwrap(),
            "+proj=pipeline +step +proj=utm +zone=18 +ellps=GRS80"
        );
        assert!(pipeline_segment(definition, 1..1, budget).unwrap().is_err());
        assert!(pipeline_segment(definition, 2..4, budget).unwrap().is_err());
    }

    #[test]
    fn malformed_pipelines_are_errors() {
        let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

        for definition in [
            "",
            "+proj=pipeline",
            "+proj=pipeline +ellps=GRS80 +step +proj=cart",
            "+proj=pipeline +proj=pipeline +step +proj=cart",
            "+proj=pipeline +step +inv +inv +proj=cart +ellps=GRS80",
            "+proj=pipeline +step +proj=cart +proj=cart",
            "+proj=pipeline +step +proj=cart +ellps=GRS80 +ellps=WGS84",
            "+proj=pipeline +step +ellps=GRS80",
            "+proj=pipeline +step +proj=pipeline",
            "+proj=pipeline +step +proj=vgridshift +grids=\"a b.tif\" +multiplier=1",
            "+proj=pipeline +step +proj=cart +=GRS80",
        ] {
            assert!(
                parse_stages(definition, budget).unwrap().is_err(),
                "{definition}"
            );
        }
    }
}

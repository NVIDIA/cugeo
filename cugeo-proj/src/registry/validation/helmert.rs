// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

pub(super) fn validate_helmert_operation(operation: &HelmertOperation) -> Result<(), String> {
    if operation.name.trim().is_empty() || operation.profiles.len() != 4 {
        return Err("coordinate operation helmert must contain exactly 4 profiles".into());
    }
    validate_selection_contract("helmert", &operation.selection)?;
    let expected_ids = BTreeSet::from([
        "epsg-1840-qnd95-to-wgs84",
        "epsg-8048-gda94-to-gda2020",
        "epsg-7790-itrf2008-to-itrf2014",
        "epsg-8970-itrf2014-to-nad83-2011",
    ]);
    let actual_ids = operation
        .profiles
        .iter()
        .map(|profile| profile.id.as_str())
        .collect::<BTreeSet<_>>();
    if actual_ids != expected_ids || actual_ids.len() != operation.profiles.len() {
        return Err("coordinate operation helmert has an invalid profile set".into());
    }
    let expected_operation_status = if operation
        .profiles
        .iter()
        .all(|profile| profile.status == CoordinateStatus::Qualified)
    {
        CoordinateStatus::Qualified
    } else {
        CoordinateStatus::Implemented
    };
    if operation.status != expected_operation_status {
        return Err("coordinate operation helmert has inconsistent family status".into());
    }
    for profile in &operation.profiles {
        if operation.status == CoordinateStatus::Qualified
            && profile.status != CoordinateStatus::Qualified
        {
            return Err("qualified Helmert family contains an unqualified profile".into());
        }
        validate_bidirectional_directions(&profile.id, &profile.directions)?;
        validate_coordinate_common(
            &profile.id,
            profile.status,
            &profile.row_statuses,
            &profile.numerical_budget,
            &profile.fallback,
            &profile.implementation,
        )?;
        if profile.storage_dtype != "float64"
            || profile.calculation_precision != "float64"
            || profile.axis_semantics
                != [
                    "longitude degrees",
                    "latitude degrees",
                    "ellipsoidal height metres",
                    "optional coordinate epoch decimal years",
                ]
            || profile.implementation.id != "cuda-c-helmert-fp64-v1"
            || profile.implementation.artifact_manifest != "artifacts/cuda/helmert_manifest.json"
            || !profile.implementation.components.is_empty()
            || profile.qualification_cases.is_empty()
        {
            return Err(format!(
                "coordinate profile {} has an invalid Helmert execution contract",
                profile.id
            ));
        }
        if profile.implementation_limits.bounds.endpoints != "inclusive" {
            return Err(format!(
                "coordinate profile {} must declare inclusive domain endpoints",
                profile.id
            ));
        }
        validate_geographic_domain(
            &profile.id,
            "forward input",
            &profile.implementation_limits.bounds.forward_input,
        )?;
        validate_geographic_domain(
            &profile.id,
            "inverse input",
            &profile.implementation_limits.bounds.inverse_input,
        )?;
        let expected = match profile.id.as_str() {
            "epsg-1840-qnd95-to-wgs84" => (
                "EPSG:4614 promoted to 3D",
                "EPSG:4979",
                "DERIVED_FROM(EPSG):1840",
                "EPSG:9606",
                "EPSG:9606",
                HelmertConvention::PositionVector,
                vec![EpochMode::Static],
                vec![3],
                HelmertImplementationBounds {
                    endpoints: "inclusive".into(),
                    forward_input: GeographicInputBounds {
                        longitude_degrees: vec![[50.69, 51.68]],
                        latitude_degrees: [24.55, 26.2],
                        height_metres: [-200000.0, 200000.0],
                        epoch_decimal_years: None,
                    },
                    inverse_input: GeographicInputBounds {
                        longitude_degrees: vec![[50.689, 51.68]],
                        latitude_degrees: [24.5506, 26.2008],
                        height_metres: [-200031.0, 199974.0],
                        epoch_decimal_years: None,
                    },
                    maximum_absolute_epoch_delta_years: None,
                },
                "proj=pipeline step proj=unitconvert xy_in=deg z_in=m xy_out=rad z_out=m step proj=cart ellps=intl step proj=helmert x=-119.4248 y=-303.65872 z=-11.00061 rx=1.164298 ry=0.174458 rz=1.096259 s=3.657065 convention=position_vector step inv proj=cart ellps=WGS84 step proj=unitconvert xy_in=rad z_in=m xy_out=deg z_out=m",
            ),
            "epsg-8048-gda94-to-gda2020" => (
                "EPSG:4283 promoted to 3D",
                "EPSG:7843",
                "EPSG:8048",
                "EPSG:9607",
                "EPSG:9607",
                HelmertConvention::CoordinateFrame,
                vec![EpochMode::Static],
                vec![3],
                HelmertImplementationBounds {
                    endpoints: "inclusive".into(),
                    forward_input: GeographicInputBounds {
                        longitude_degrees: vec![[93.41, 173.34]],
                        latitude_degrees: [-60.55, -8.47],
                        height_metres: [-200000.0, 200000.0],
                        epoch_decimal_years: None,
                    },
                    inverse_input: GeographicInputBounds {
                        longitude_degrees: vec![[93.41, 173.341]],
                        latitude_degrees: [-60.55, -8.4699],
                        height_metres: [-200001.0, 200001.0],
                        epoch_decimal_years: None,
                    },
                    maximum_absolute_epoch_delta_years: None,
                },
                "proj=pipeline step proj=unitconvert xy_in=deg z_in=m xy_out=rad z_out=m step proj=cart ellps=GRS80 step proj=helmert x=0.06155 y=-0.01087 z=-0.04019 rx=-0.0394924 ry=-0.0327221 rz=-0.0328979 s=-0.009994 convention=coordinate_frame step inv proj=cart ellps=GRS80 step proj=unitconvert xy_in=rad z_in=m xy_out=deg z_out=m",
            ),
            "epsg-7790-itrf2008-to-itrf2014" => (
                "EPSG:7911",
                "EPSG:7912",
                "EPSG:7790",
                "EPSG:1054",
                "EPSG:1053",
                HelmertConvention::PositionVector,
                vec![EpochMode::Fixed, EpochMode::PerRow],
                vec![3, 4],
                HelmertImplementationBounds {
                    endpoints: "inclusive".into(),
                    forward_input: GeographicInputBounds {
                        longitude_degrees: vec![[-180.0, 180.0]],
                        latitude_degrees: [-90.0, 90.0],
                        height_metres: [-200000.0, 200000.0],
                        epoch_decimal_years: Some([1900.0, 2200.0]),
                    },
                    inverse_input: GeographicInputBounds {
                        longitude_degrees: vec![[-180.0, 180.0]],
                        latitude_degrees: [-90.0, 90.0],
                        height_metres: [-200001.0, 200001.0],
                        epoch_decimal_years: Some([1900.0, 2200.0]),
                    },
                    maximum_absolute_epoch_delta_years: Some(200.0),
                },
                "proj=pipeline step proj=unitconvert xy_in=deg z_in=m xy_out=rad z_out=m step proj=cart ellps=GRS80 step proj=helmert x=-0.0016 y=-0.0019 z=-0.0024 rx=0 ry=0 rz=0 s=0.00002 dx=0 dy=0 dz=0.0001 drx=0 dry=0 drz=0 ds=-0.00003 t_epoch=2010 convention=position_vector step inv proj=cart ellps=GRS80 step proj=unitconvert xy_in=rad z_in=m xy_out=deg z_out=m",
            ),
            "epsg-8970-itrf2014-to-nad83-2011" => (
                "EPSG:7912",
                "EPSG:6319",
                "EPSG:8970",
                "EPSG:1057",
                "EPSG:1056",
                HelmertConvention::CoordinateFrame,
                vec![EpochMode::Fixed, EpochMode::PerRow],
                vec![3, 4],
                HelmertImplementationBounds {
                    endpoints: "inclusive".into(),
                    forward_input: GeographicInputBounds {
                        longitude_degrees: vec![[-192.35, -63.88], [167.65, 180.0]],
                        latitude_degrees: [14.92, 74.71],
                        height_metres: [-200000.0, 200000.0],
                        epoch_decimal_years: Some([1900.0, 2200.0]),
                    },
                    inverse_input: GeographicInputBounds {
                        longitude_degrees: vec![[-180.0, -63.879], [167.649, 180.0]],
                        latitude_degrees: [14.9199, 74.7101],
                        height_metres: [-200003.0, 200003.0],
                        epoch_decimal_years: Some([1900.0, 2200.0]),
                    },
                    maximum_absolute_epoch_delta_years: Some(200.0),
                },
                "proj=pipeline step proj=unitconvert xy_in=deg z_in=m xy_out=rad z_out=m step proj=cart ellps=GRS80 step proj=helmert x=1.0053 y=-1.90921 z=-0.54157 rx=0.02678138 ry=-0.00042027 rz=0.01093206 s=0.00036891 dx=0.00079 dy=-0.0006 dz=-0.00144 drx=0.00006667 dry=-0.00075744 drz=-0.00005133 ds=-0.00007201 t_epoch=2010 convention=coordinate_frame step inv proj=cart ellps=GRS80 step proj=unitconvert xy_in=rad z_in=m xy_out=deg z_out=m",
            ),
            _ => unreachable!(),
        };
        if profile.source != expected.0
            || profile.target != expected.1
            || profile.operation != expected.2
            || profile.method != expected.3
            || profile.selected_raw_method != expected.4
            || profile.convention != expected.5
            || profile.epoch_modes != expected.6
            || profile.dimensions != expected.7
            || profile.implementation_limits.bounds != expected.8
            || profile.pipeline != expected.9
        {
            return Err(format!(
                "coordinate profile {} does not match its exact registered Helmert identity",
                profile.id
            ));
        }
        let dynamic = profile.epoch_modes != [EpochMode::Static];
        if dynamic
            != profile
                .implementation_limits
                .bounds
                .maximum_absolute_epoch_delta_years
                .is_some()
            || profile
                .implementation_limits
                .bounds
                .maximum_absolute_epoch_delta_years
                .is_some_and(|value| value != 200.0)
        {
            return Err(format!(
                "coordinate profile {} has inconsistent epoch bounds",
                profile.id
            ));
        }
    }
    Ok(())
}

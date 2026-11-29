// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde::Serialize;

use crate::generated::cuda_argument_layouts as layout;

pub const CUDA_ARGUMENT_LAYOUT_VERSION: u32 = layout::ARGUMENT_LAYOUT_VERSION;

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Method {
    Utm = layout::method::UTM,
    WebMercator = layout::method::WEB_MERCATOR,
    Mercator = layout::method::MERCATOR,
    EquidistantCylindrical = layout::method::EQUIDISTANT_CYLINDRICAL,
    LambertConformalConic = layout::method::LAMBERT_CONFORMAL_CONIC,
    AlbersEqualArea = layout::method::ALBERS_EQUAL_AREA,
    CylindricalEqualArea = layout::method::CYLINDRICAL_EQUAL_AREA,
    LambertAzimuthalEqualArea = layout::method::LAMBERT_AZIMUTHAL_EQUAL_AREA,
    PolarStereographic = layout::method::POLAR_STEREOGRAPHIC,
    Orthographic = layout::method::ORTHOGRAPHIC,
    Gnomonic = layout::method::GNOMONIC,
    AzimuthalEquidistant = layout::method::AZIMUTHAL_EQUIDISTANT,
    Sinusoidal = layout::method::SINUSOIDAL,
    EqualEarth = layout::method::EQUAL_EARTH,
    Mollweide = layout::method::MOLLWEIDE,
    EckertIv = layout::method::ECKERT_IV,
    EckertVi = layout::method::ECKERT_VI,
    Robinson = layout::method::ROBINSON,
    NaturalEarth = layout::method::NATURAL_EARTH,
    ObliqueMercator = layout::method::OBLIQUE_MERCATOR,
    Krovak = layout::method::KROVAK,
    Geostationary = layout::method::GEOSTATIONARY,
    ObliqueStereographic = layout::method::OBLIQUE_STEREOGRAPHIC,
    WinkelTripel = layout::method::WINKEL_TRIPEL,
}

impl Method {
    pub fn profile_id(self) -> &'static str {
        match self {
            Self::Utm => crate::registry::REFERENCE_ALGORITHM_PROFILE_ID,
            Self::WebMercator => "epsg-3857-web-mercator",
            Self::Mercator => "epsg-3395-world-mercator",
            Self::EquidistantCylindrical => "epsg-4087-world-equidistant-cylindrical",
            Self::LambertConformalConic => "lcc-native-fp64-target",
            Self::AlbersEqualArea => "aea-native-fp64-target",
            Self::CylindricalEqualArea => "cea-native-fp64-target",
            Self::LambertAzimuthalEqualArea => "laea-native-fp64-target",
            Self::PolarStereographic => "stere-native-fp64-target",
            Self::Orthographic => "ortho-native-fp64-target",
            Self::Gnomonic => "gnom-native-fp64-target",
            Self::AzimuthalEquidistant => "aeqd-native-fp64-target",
            Self::Sinusoidal => "sinu-native-fp64-target",
            Self::EqualEarth => "eqearth-native-fp64-target",
            Self::Mollweide => "moll-native-fp64-target",
            Self::EckertIv => "eck4-native-fp64-target",
            Self::EckertVi => "eck6-native-fp64-target",
            Self::Robinson => "robin-native-fp64-target",
            Self::NaturalEarth => "natearth-native-fp64-target",
            Self::ObliqueMercator => "omerc-native-fp64-target",
            Self::Krovak => "krovak-native-fp64-target",
            Self::Geostationary => "geos-native-fp64-target",
            Self::ObliqueStereographic => "sterea-native-fp64-target",
            Self::WinkelTripel => "wintri-native-fp64-target",
        }
    }

    pub fn projection_stage(self) -> &'static str {
        match self {
            Self::Utm => "transverse-mercator",
            Self::WebMercator => "web-mercator",
            Self::Mercator => "mercator",
            Self::EquidistantCylindrical => "equidistant-cylindrical",
            Self::LambertConformalConic => "lambert-conformal-conic",
            Self::AlbersEqualArea => "albers-equal-area",
            Self::CylindricalEqualArea => "cylindrical-equal-area",
            Self::LambertAzimuthalEqualArea => "lambert-azimuthal-equal-area",
            Self::PolarStereographic => "polar-stereographic",
            Self::Orthographic => "orthographic",
            Self::Gnomonic => "gnomonic",
            Self::AzimuthalEquidistant => "azimuthal-equidistant",
            Self::Sinusoidal => "sinusoidal",
            Self::EqualEarth => "equal-earth",
            Self::Mollweide => "mollweide",
            Self::EckertIv => "eckert-iv",
            Self::EckertVi => "eckert-vi",
            Self::Robinson => "robinson",
            Self::NaturalEarth => "natural-earth",
            Self::ObliqueMercator => "oblique-mercator",
            Self::Krovak => "krovak",
            Self::Geostationary => "geostationary",
            Self::ObliqueStereographic => "oblique-stereographic",
            Self::WinkelTripel => "winkel-tripel",
        }
    }

    pub fn cuda_artifact(self) -> &'static str {
        match self {
            Self::Utm => "cuda-c-poder-engsager6-v2",
            Self::WebMercator | Self::Mercator | Self::EquidistantCylindrical => {
                "cuda-c-cylindrical-fp64-v1"
            }
            Self::LambertConformalConic | Self::PolarStereographic => "cuda-c-conformal-fp64-v1",
            Self::AlbersEqualArea
            | Self::CylindricalEqualArea
            | Self::LambertAzimuthalEqualArea => "cuda-c-equal-area-fp64-v1",
            Self::Orthographic | Self::Gnomonic | Self::AzimuthalEquidistant => {
                "cuda-c-azimuthal-fp64-v1"
            }
            Self::Sinusoidal | Self::Robinson => "cuda-c-sinu-robin-fp64-v1",
            Self::EqualEarth
            | Self::Mollweide
            | Self::EckertIv
            | Self::EckertVi
            | Self::NaturalEarth => "cuda-c-world-fp64-v1",
            Self::ObliqueMercator | Self::Krovak | Self::Geostationary => {
                "cuda-c-specialized-fp64-v1"
            }
            Self::ObliqueStereographic | Self::WinkelTripel => "cuda-c-repair-fp64-v1",
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CudaPlanWire {
    pub argument_layout_version: u32,
    pub method: u32,
    pub direction: u32,
    pub variant: u32,
    pub parameters: [f64; layout::PARAMETER_COUNT],
}

#[cfg(any(test, feature = "cuda", feature = "experimental-plan-export"))]
#[derive(Clone, Copy)]
pub struct CudaStageSequence {
    #[allow(dead_code)]
    stages: [CudaPlanWire; 2],
    len: u8,
}

#[cfg(any(test, feature = "cuda", feature = "experimental-plan-export"))]
impl CudaStageSequence {
    pub fn one(stage: CudaPlanWire) -> Self {
        Self {
            stages: [stage, stage],
            len: 1,
        }
    }

    pub fn two(first: CudaPlanWire, second: CudaPlanWire) -> Self {
        Self {
            stages: [first, second],
            len: 2,
        }
    }

    #[cfg(any(test, feature = "cuda", feature = "experimental-plan-export"))]
    pub fn as_slice(&self) -> &[CudaPlanWire] {
        &self.stages[..usize::from(self.len)]
    }
}

impl CudaPlanWire {
    pub fn new(method: Method, direction: u32) -> Self {
        Self {
            argument_layout_version: CUDA_ARGUMENT_LAYOUT_VERSION,
            method: method as u32,
            direction,
            variant: 0,
            parameters: [0.0; layout::PARAMETER_COUNT],
        }
    }
}

const _: () = {
    assert!(std::mem::size_of::<CudaPlanWire>() == layout::WIRE_SIZE_BYTES);
    assert!(std::mem::align_of::<CudaPlanWire>() == layout::WIRE_ALIGNMENT_BYTES);
    assert!(
        std::mem::offset_of!(CudaPlanWire, argument_layout_version)
            == layout::WIRE_OFFSET_ARGUMENT_LAYOUT_VERSION
    );
    assert!(std::mem::offset_of!(CudaPlanWire, method) == layout::WIRE_OFFSET_METHOD);
    assert!(std::mem::offset_of!(CudaPlanWire, direction) == layout::WIRE_OFFSET_DIRECTION);
    assert!(std::mem::offset_of!(CudaPlanWire, variant) == layout::WIRE_OFFSET_VARIANT);
    assert!(std::mem::offset_of!(CudaPlanWire, parameters) == layout::WIRE_OFFSET_PARAMETERS);
};

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::model::*;
use serde::de::{self, DeserializeOwned, Visitor};
use serde::Deserializer;
use serde_json::{json, Value};

#[derive(Debug)]
struct Fields(Vec<&'static str>);
impl std::fmt::Display for Fields {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("struct field schema")
    }
}
impl std::error::Error for Fields {}
impl de::Error for Fields {
    fn custom<T: std::fmt::Display>(_: T) -> Self {
        Self(vec![])
    }
}
struct Probe;
impl<'de> Deserializer<'de> for Probe {
    type Error = Fields;
    fn deserialize_any<V: Visitor<'de>>(self, _: V) -> Result<V::Value, Fields> {
        Err(Fields(vec![]))
    }
    fn deserialize_struct<V: Visitor<'de>>(
        self,
        _: &'static str,
        fields: &'static [&'static str],
        _: V,
    ) -> Result<V::Value, Fields> {
        Err(Fields(fields.to_vec()))
    }
    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 u8 u16 u32 u64 f32 f64 char str string bytes byte_buf option unit
        unit_struct newtype_struct seq tuple tuple_struct map enum identifier ignored_any
    }
}
fn fields<T: DeserializeOwned>() -> Vec<&'static str> {
    match T::deserialize(Probe) {
        Err(Fields(fields)) if !fields.is_empty() => fields,
        _ => panic!("expected a typed struct"),
    }
}

pub fn contract_fields() -> Value {
    json!({
        "reference_algorithm_profile": REFERENCE_ALGORITHM_PROFILE_ID,
        "Registry": fields::<Registry>(),
        "Profile": fields::<Profile>(),
        "UserCoordinateConvention": fields::<UserCoordinateConvention>(),
        "ImplementationLimits": fields::<ImplementationLimits>(),
        "GeographicLimits": fields::<GeographicLimits>(),
        "ProjectionLimits": fields::<ProjectionLimits>(),
        "AreaOfUse": fields::<AreaOfUse>(),
        "LongitudeUnion": fields::<LongitudeUnion>(),
        "CoordinateContract": fields::<CoordinateContract>(),
        "FailureSemantics": fields::<FailureSemantics>(),
        "ProjectionNumericalBudget": fields::<ProjectionNumericalBudget>(),
        "CoordinateImplementationLimits": fields::<CoordinateImplementationLimits<HelmertImplementationBounds>>(),
        "HelmertImplementationBounds": fields::<HelmertImplementationBounds>(),
        "GeocentricImplementationBounds": fields::<GeocentricImplementationBounds>(),
        "FrameImplementationBounds": fields::<FrameImplementationBounds>(),
        "GeographicInputBounds": fields::<GeographicInputBounds>(),
        "GeocentricInputBounds": fields::<GeocentricInputBounds>(),
        "GeocentricProjectedBounds": fields::<GeocentricProjectedBounds>(),
        "ProjectedInputBounds": fields::<ProjectedInputBounds>(),
        "HelmertProfile": fields::<HelmertProfile>(),
        "GeocentricProfile": fields::<GeocentricProfile>(),
        "FrameProfile": fields::<FrameProfile>()
    })
}

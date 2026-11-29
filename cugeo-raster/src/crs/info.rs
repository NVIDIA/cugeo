// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde::de::{self, Deserialize, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};
use std::fmt;

struct Axes(usize);

impl<'de> Deserialize<'de> for Axes {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct AxisCount;
        impl<'de> Visitor<'de> for AxisCount {
            type Value = Axes;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("CRS axis array")
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut sequence: A) -> Result<Axes, A::Error> {
                let mut count = 0usize;
                while sequence.next_element::<IgnoredAny>()?.is_some() {
                    count = count
                        .checked_add(1)
                        .ok_or_else(|| de::Error::custom("axis count overflows"))?;
                }
                Ok(Axes(count))
            }
        }
        deserializer.deserialize_seq(AxisCount)
    }
}

pub(crate) struct Info {
    pub(crate) kind: i64,
    pub(crate) axes: usize,
}

impl<'de> Deserialize<'de> for Info {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Fields;
        impl<'de> Visitor<'de> for Fields {
            type Value = Info;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("CRS information object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Info, A::Error> {
                let (mut kind, mut axes) = (None, None);
                while let Some(key) = map.next_key::<&str>()? {
                    match key {
                        "kind" => {
                            if kind.is_some() {
                                return Err(de::Error::duplicate_field("kind"));
                            }
                            kind = Some(map.next_value()?);
                        }
                        "axis_info" => {
                            if axes.is_some() {
                                return Err(de::Error::duplicate_field("axis_info"));
                            }
                            axes = Some(map.next_value::<Axes>()?.0);
                        }
                        _ => {
                            map.next_value::<IgnoredAny>()?;
                        }
                    }
                }
                Ok(Info {
                    kind: kind.ok_or_else(|| de::Error::missing_field("kind"))?,
                    axes: axes.ok_or_else(|| de::Error::missing_field("axis_info"))?,
                })
            }
        }
        deserializer.deserialize_map(Fields)
    }
}

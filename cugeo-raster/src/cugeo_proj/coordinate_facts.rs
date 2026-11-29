// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde::de::{Deserialize, Deserializer, IgnoredAny, MapAccess, Visitor};
use std::fmt;

#[derive(Clone, Copy, Default)]
pub(crate) struct Facts {
    pub allocation_count: usize,
    pub allocated_bytes: usize,
    pub waits: usize,
    pub host_to_device_bytes: usize,
    pub workspace_bytes_per_row: Option<usize>,
}

#[derive(Clone, Copy)]
pub(crate) struct Preparation {
    pub facts: Facts,
    pub workspace_bytes: usize,
    pub text_bytes: usize,
    pub host_working_bound: usize,
}

enum Field {
    Count,
    Bytes,
    Waits,
    Transfer,
    Memory,
    Workspace,
    Other,
}

impl<'de> Deserialize<'de> for Field {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Name;
        impl Visitor<'_> for Name {
            type Value = Field;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("coordinate preparation field")
            }
            fn visit_str<E: serde::de::Error>(self, value: &str) -> Result<Field, E> {
                Ok(match value {
                    "preparation_allocation_count" => Field::Count,
                    "preparation_allocated_bytes" => Field::Bytes,
                    "preparation_wait_count" => Field::Waits,
                    "preparation_host_to_device_transfer_bytes" => Field::Transfer,
                    "device_memory" => Field::Memory,
                    "workspace_bytes_per_row" => Field::Workspace,
                    _ => Field::Other,
                })
            }
        }
        deserializer.deserialize_identifier(Name)
    }
}

struct Memory(Option<usize>);
impl<'de> Deserialize<'de> for Memory {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Fields;
        impl<'de> Visitor<'de> for Fields {
            type Value = Memory;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("coordinate device memory facts")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Memory, A::Error> {
                let mut workspace = None;
                while let Some(field) = map.next_key::<Field>()? {
                    match field {
                        Field::Workspace => workspace = Some(map.next_value()?),
                        _ => {
                            map.next_value::<IgnoredAny>()?;
                        }
                    }
                }
                Ok(Memory(workspace))
            }
        }
        deserializer.deserialize_map(Fields)
    }
}

impl<'de> Deserialize<'de> for Facts {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Fields;
        impl<'de> Visitor<'de> for Fields {
            type Value = Facts;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("coordinate preparation facts")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Facts, A::Error> {
                let (mut count, mut bytes, mut waits, mut transfer, mut workspace) =
                    (None, None, None, None, None);
                while let Some(field) = map.next_key::<Field>()? {
                    match field {
                        Field::Count => count = Some(map.next_value()?),
                        Field::Bytes => bytes = Some(map.next_value()?),
                        Field::Waits => waits = Some(map.next_value()?),
                        Field::Transfer => transfer = Some(map.next_value()?),
                        Field::Memory => workspace = map.next_value::<Memory>()?.0,
                        _ => {
                            map.next_value::<IgnoredAny>()?;
                        }
                    }
                }
                use serde::de::Error;
                Ok(Facts {
                    allocation_count: count
                        .ok_or_else(|| A::Error::missing_field("preparation_allocation_count"))?,
                    allocated_bytes: bytes
                        .ok_or_else(|| A::Error::missing_field("preparation_allocated_bytes"))?,
                    waits: waits
                        .ok_or_else(|| A::Error::missing_field("preparation_wait_count"))?,
                    host_to_device_bytes: transfer.ok_or_else(|| {
                        A::Error::missing_field("preparation_host_to_device_transfer_bytes")
                    })?,
                    workspace_bytes_per_row: workspace,
                })
            }
        }
        deserializer.deserialize_map(Fields)
    }
}

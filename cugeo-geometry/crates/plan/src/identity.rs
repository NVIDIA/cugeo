// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Canonical SHA-256 identities for cuGeo-owned declarations.
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use sha2::{Digest, Sha256};
use std::{fmt, sync::OnceLock};

/// SHA-256 content identity, serialized as exactly 64 lowercase hexadecimal bytes.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct ContentDigest([u8; 32]);
impl ContentDigest {
    /// Hash canonical JSON: recursively sorted object keys, retained array order,
    /// compact UTF-8 encoding, and no computed identity in the supplied preimage.
    pub fn of(value: &impl Serialize) -> Self {
        fn sort(value: &mut serde_json::Value) {
            match value {
                serde_json::Value::Object(fields) => {
                    fields.values_mut().for_each(sort);
                    fields.sort_keys();
                }
                serde_json::Value::Array(values) => values.iter_mut().for_each(sort),
                _ => {}
            }
        }
        let mut canonical = serde_json::to_value(value).expect("finite identity declaration");
        sort(&mut canonical);
        Self(Sha256::digest(serde_json::to_vec(&canonical).expect("canonical JSON")).into())
    }
    pub fn is_missing(self) -> bool {
        self.0 == [0; 32]
    }
}
impl fmt::Display for ContentDigest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut text = [0; 64];
        for (index, byte) in self.0.iter().copied().enumerate() {
            text[2 * index] = HEX[usize::from(byte >> 4)];
            text[2 * index + 1] = HEX[usize::from(byte & 15)];
        }
        f.write_str(std::str::from_utf8(&text).map_err(|_| fmt::Error)?)
    }
}
impl fmt::Debug for ContentDigest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}
impl Serialize for ContentDigest {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}
impl<'de> Deserialize<'de> for ContentDigest {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = String::deserialize(deserializer)?;
        if text.len() != 64
            || !text
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        {
            return Err(serde::de::Error::custom(
                "expected lowercase SHA-256 identity",
            ));
        }
        let mut bytes = [0; 32];
        for (i, byte) in bytes.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&text[2 * i..2 * i + 2], 16)
                .map_err(serde::de::Error::custom)?;
        }
        Ok(Self(bytes))
    }
}

/// Identity of the normalized and cached plan declarations, including serde
/// representation rules. The declaration sources contain no computed identities.
pub fn plan_schema_digest() -> ContentDigest {
    static DIGEST: OnceLock<ContentDigest> = OnceLock::new();
    *DIGEST.get_or_init(|| {
        ContentDigest::of(&serde_json::json!({
            "domain": "cugeo/plan-schema",
            "intent": include_str!("dto.rs"),
            "bound": include_str!("plan.rs"),
            "evidence": include_str!("evidence.rs"),
            "catalog": include_str!("catalog.rs"),
            "identity": include_str!("identity.rs")
        }))
    })
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::dto::{PropertyState, PropertyValue, SemanticProperty};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Property {
    Crs,
    Storage,
    Axis,
    Units,
    Precision,
    Edges,
}

pub(crate) enum Interpretation {
    Crs,
    Admitted,
    Unresolved,
    Unsupported,
}

impl Property {
    const ALL: [Self; 6] = [
        Self::Crs,
        Self::Storage,
        Self::Axis,
        Self::Units,
        Self::Precision,
        Self::Edges,
    ];

    pub(crate) fn lookup(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|property| property.id() == id)
    }

    pub(crate) fn id(self) -> &'static str {
        match self {
            Self::Crs => "spatial:crs",
            Self::Storage => "spatial:storage",
            Self::Axis => "spatial:axis",
            Self::Units => "spatial:units",
            Self::Precision => "spatial:precision",
            Self::Edges => "spatial:edges",
        }
    }

    pub(crate) fn digest(self) -> crate::ContentDigest {
        static DIGESTS: std::sync::OnceLock<[(Property, crate::ContentDigest); 6]> =
            std::sync::OnceLock::new();
        DIGESTS
            .get_or_init(|| {
                Self::ALL
                    .map(|property| (property, crate::ContentDigest::of(&property.definition())))
            })
            .iter()
            .find(|(property, _)| *property == self)
            .expect("registered property")
            .1
    }

    fn definition(self) -> serde_json::Value {
        serde_json::json!({"id": self.id(), "affects_meaning": true,
            "value": if self == Self::Crs { "typed CRS reference; absent has no default authority" } else { "text interpretation" },
            "admitted_text": self.admitted_text(),
            "unresolved": ["Uniform(null)", "Unknown", "PerValue"],
            "absent": if self == Self::Crs { "no CRS authority" } else { "invalid" }})
    }

    fn admitted_text(self) -> Option<&'static str> {
        match self {
            Self::Crs => None,
            Self::Storage | Self::Axis => Some("xy"),
            Self::Units => Some("coordinate"),
            Self::Precision => Some("binary64"),
            Self::Edges => Some("planar"),
        }
    }

    pub(crate) fn declaration_valid(self, value: &PropertyState) -> bool {
        self != Self::Crs
            || !matches!(value, PropertyState::Uniform(Some(value)) if !matches!(value, PropertyValue::Crs(_)))
    }

    pub(crate) fn interpret(self, value: &PropertyState) -> Interpretation {
        let Some(admitted) = self.admitted_text() else {
            return Interpretation::Crs;
        };
        match value {
            PropertyState::Uniform(Some(PropertyValue::Text(value))) if value == admitted => {
                Interpretation::Admitted
            }
            PropertyState::Uniform(None) | PropertyState::Unknown | PropertyState::PerValue(_) => {
                Interpretation::Unresolved
            }
            _ => Interpretation::Unsupported,
        }
    }

    fn default_declaration(self) -> SemanticProperty {
        SemanticProperty {
            id: self.id().into(),
            definition_digest: self.digest(),
            value: match self.admitted_text() {
                Some(value) => PropertyState::Uniform(Some(PropertyValue::Text(value.into()))),
                None => PropertyState::Absent,
            },
            affects_meaning: true,
        }
    }

    pub(crate) fn planar_defaults() -> Vec<SemanticProperty> {
        Self::ALL
            .into_iter()
            .map(Self::default_declaration)
            .collect()
    }
}

pub(crate) fn definitions() -> Vec<serde_json::Value> {
    Property::ALL
        .into_iter()
        .map(Property::definition)
        .collect()
}
/// Registered cuGeo property identity; unknown definitions have no identity.
pub fn property_digest(id: &str) -> Option<crate::ContentDigest> {
    Property::lookup(id).map(Property::digest)
}

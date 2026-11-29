// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod model;

pub use model::*;

mod load;
mod query;
mod validation;

pub use load::{registry, registry_digest};
pub use query::capabilities_json;

pub(crate) use query::{is_projection_method, profile};
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coordinate_operations_survive_public_serialization() {
        let registry = registry();
        assert_eq!(registry.coordinate_operations.len(), 3);
        let json: serde_json::Value = serde_json::from_str(&capabilities_json()).unwrap();
        let coordinate = json["coordinate_operations"].as_array().unwrap();
        assert!(coordinate.iter().any(|value| value["family"] == "helmert"));
        assert!(coordinate
            .iter()
            .any(|value| value["family"] == "geocentric-conversion"));
    }

    #[test]
    fn typed_projection_contracts_preserve_the_canonical_catalog() {
        let canonical: serde_json::Value =
            serde_json::from_str(include_str!("../../registry/operations.json")).unwrap();
        for profile in registry()
            .operations
            .iter()
            .flat_map(|operation| &operation.profiles)
        {
            let expected = canonical["operations"]
                .as_array()
                .unwrap()
                .iter()
                .flat_map(|operation| operation["profiles"].as_array().unwrap())
                .find(|candidate| candidate["id"] == profile.id)
                .unwrap();
            assert_eq!(
                serde_json::to_value(&profile.implementation_limits).unwrap(),
                expected["implementation_limits"]
            );
            assert_eq!(
                serde_json::to_value(&profile.axis_semantics).unwrap(),
                expected["axis_semantics"]
            );
            assert_eq!(
                serde_json::to_value(&profile.validation_sample_bounds).unwrap(),
                expected["validation_sample_bounds"]
            );
            assert_eq!(
                serde_json::to_value(&profile.unsupported_reason).unwrap(),
                expected["unsupported_reason"]
            );
        }
    }

    #[test]
    fn projection_domains_reject_unordered_bounds_and_unknown_fields() {
        let mut candidate = registry().clone();
        let profile = candidate
            .operations
            .iter_mut()
            .flat_map(|operation| &mut operation.profiles)
            .find(|profile| {
                profile
                    .implementation_limits
                    .as_ref()
                    .and_then(|limits| limits.forward.as_ref())
                    .is_some_and(|forward| forward.latitude_degrees.is_some())
            })
            .unwrap();
        profile
            .implementation_limits
            .as_mut()
            .unwrap()
            .forward
            .as_mut()
            .unwrap()
            .latitude_degrees = Some([1.0, -1.0]);
        assert!(candidate
            .validate()
            .unwrap_err()
            .contains("non-finite or unordered forward latitude bounds"));

        let mut value: serde_json::Value =
            serde_json::from_str(include_str!("../../registry/operations.json")).unwrap();
        value["operations"][0]["profiles"][1]["implementation_limits"]["forward"]
            ["unknown_domain_field"] = serde_json::json!(true);
        assert!(serde_json::from_value::<Registry>(value)
            .unwrap_err()
            .to_string()
            .contains("unknown field"));
    }

    #[test]
    fn validation_rejects_malformed_coordinate_operation_profiles() {
        let mut candidate = registry().clone();
        let profile = candidate
            .coordinate_operations
            .iter_mut()
            .find_map(|operation| match operation {
                CoordinateOperation::Helmert(operation) => operation.profiles.first_mut(),
                CoordinateOperation::GeocentricConversion(_) => None,
                CoordinateOperation::FrameComposition(_) => None,
            })
            .unwrap();
        profile.directions.clear();
        assert!(candidate
            .validate()
            .unwrap_err()
            .contains("must support exact forward and inverse directions"));
    }

    #[test]
    fn qualified_coordinate_operation_requires_typed_evidence_references() {
        let mut candidate = registry().clone();
        let profile = candidate
            .coordinate_operations
            .iter_mut()
            .find_map(|operation| match operation {
                CoordinateOperation::Helmert(operation) => operation.profiles.first_mut(),
                CoordinateOperation::GeocentricConversion(_) => None,
                CoordinateOperation::FrameComposition(_) => None,
            })
            .unwrap();
        profile.status = CoordinateStatus::Qualified;
        profile.numerical_budget.status = CoordinateNumericalStatus::Qualified;
        profile.implementation.status = CoordinateNumericalStatus::Qualified;
        profile.implementation.qualification_lanes = vec!["test-lane".into()];
        assert!(candidate
            .validate()
            .unwrap_err()
            .contains("has no qualification records evidence"));
    }

    #[test]
    fn coordinate_operation_deserialization_rejects_unknown_shape() {
        let mut value = serde_json::to_value(registry()).unwrap();
        value["coordinate_operations"][0]["profiles"][0]["unknown_contract_field"] =
            serde_json::json!(true);
        assert!(serde_json::from_value::<Registry>(value)
            .unwrap_err()
            .to_string()
            .contains("unknown field"));
    }

    #[test]
    fn validation_accepts_an_explicit_unsupported_profile_without_implementations() {
        let mut candidate = registry().clone();
        let profile_id = {
            let profile = candidate
                .operations
                .iter_mut()
                .flat_map(|operation| &mut operation.profiles)
                .find(|profile| profile.is_native_executable())
                .expect("registry has an executable profile");
            profile.status = "unsupported".into();
            profile.scope = "unsupported".into();
            profile.implementations.clear();
            profile.unsupported_reason = Some(UnsupportedReason {
                category: "compatibility".into(),
                code: "operation-selection-unavailable".into(),
                fallback: "none".into(),
                operation_selection: "PROJ cannot construct the exact operation".into(),
                reason: "test unsupported profile".into(),
                status: "unsupported".into(),
            });
            profile.id.clone()
        };
        candidate.validate().unwrap();

        let profile = candidate
            .operations
            .iter_mut()
            .flat_map(|operation| &mut operation.profiles)
            .find(|profile| profile.id == profile_id)
            .unwrap();
        profile.implementations.push(Implementation {
            id: "invalid-unsupported-implementation".into(),
            backend: "cuda-c".into(),
            status: "implemented-unqualified".into(),
            directions: vec!["forward".into(), "inverse".into()],
            setup_predicate: "true".into(),
            qualification_lanes: vec![],
            artifact_manifest: None,
            qualification_records: vec![],
        });
        assert!(candidate
            .validate()
            .unwrap_err()
            .contains("unsupported profile"));
    }
}

#[cfg(test)]
mod contract_tests;

#[cfg(test)]
mod field_schema;

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The check of a failed local-file query against a PostgreSQL error
//! case of a fixture manifest:
//! - the failure code: `CUGEO_GEOMETRY_CUDF_*` names a native status (layer `native`),
//!   any other name an SQL frontend `SqlCode` (layer `frontend`);
//! - cuGeo's SQLSTATE equals the one the case records, `None` included;
//! - native SQLSTATE and refusal class agree with the status-class contract;
//! - without a recorded divergence, that SQLSTATE is PostgreSQL's and cuGeo's
//!   message contains PostgreSQL's;
//! - a recorded divergence still diverges: the SQLSTATE differs, or for a
//!   wording divergence cuGeo's message lacks PostgreSQL's and names the
//!   cause by the recorded cuGeo fragment;
//! - a native failure where PostgreSQL raises a value-domain error (a result
//!   out of range or a division by zero, SQLSTATE 22003, 22008 or 22012)
//!   carries the status of PostgreSQL's exact condition, which the runtime
//!   never retries, rather than a resource status, divergence or not;
//! - native NTILE and RANGE-size errors carry the exact recorded condition
//!   (22014 or 22013), with native execution metadata and no refusal or
//!   exhaustion in the public CLI record.
//!
//! Alternatives record an independent oracle SQL, input model and stage for
//! each required condition. Status selects its record; every condition uses
//! the same exact SQLSTATE, diagnostic and resource checks.

use cugeo_geometry_execution::{
    data::c_abi::{
        cugeo_geometry_cudf_status_name, cugeo_geometry_cudf_status_sqlstate,
        CUGEO_GEOMETRY_CUDF_STATUSES,
    },
    failure::RefusalClass,
    file_query::{FileQueryError, RejectionLayer},
    query_cli::LocalFileQueryError,
};

/// The child's stderr line that reports how many runs the value-domain check
/// covered.
pub const VALUE_ERRORS_MARK: &str = "native value-domain errors checked: ";

/// The child's stderr line that reports how many native window argument
/// failures passed the direct and process CLI condition checks.
pub const CLI_CONDITIONS_MARK: &str = "native window CLI conditions checked: ";

const VALUE_DOMAIN_SQLSTATES: [&str; 3] = ["22003", "22008", "22012"];

/// A known difference between cuGeo's error and PostgreSQL's, with its reason.
#[derive(Clone, Debug)]
struct Divergence {
    reason: String,
    wording: bool,
    cugeo_message: Option<String>,
}

/// A query PostgreSQL rejects, as its fixture manifest records it.
#[derive(Clone, Debug)]
pub struct ErrorCase {
    postgresql_sqlstate: String,
    postgresql_message: String,
    code: String,
    sqlstate: Option<String>,
    divergence: Option<Divergence>,
    stage: Option<String>,
    alternatives: Vec<Self>,
}

impl ErrorCase {
    /// Whether the manifest records a native failure where PostgreSQL raises
    /// a value-domain error.
    pub fn native_value_domain_error(&self) -> bool {
        self.code.starts_with("CUGEO_GEOMETRY_CUDF_")
            && VALUE_DOMAIN_SQLSTATES.contains(&self.postgresql_sqlstate.as_str())
    }

    /// Whether the manifest records a native NTILE or RANGE-size condition.
    pub fn native_window_argument_error(&self) -> bool {
        self.code.starts_with("CUGEO_GEOMETRY_CUDF_")
            && matches!(self.postgresql_sqlstate.as_str(), "22013" | "22014")
    }

    /// The case `value` (a manifest error object).
    pub fn parse(value: &serde_json::Value) -> Self {
        let text = |field: &serde_json::Value| field.as_str().map(str::to_owned);
        let divergence = &value["divergence"];
        Self {
            postgresql_sqlstate: text(&value["postgresql"]["sqlstate"]).unwrap(),
            postgresql_message: text(&value["postgresql"]["message"]).unwrap(),
            code: text(&value["code"]).unwrap(),
            sqlstate: text(&value["sqlstate"]),
            divergence: (!divergence.is_null()).then(|| Divergence {
                reason: text(&divergence["reason"]).unwrap(),
                wording: divergence["wording"].as_bool().unwrap(),
                cugeo_message: text(&divergence["cugeo_message"]),
            }),
            stage: text(&value["stage"]),
            alternatives: value["alternatives"]
                .as_array()
                .map_or_else(Vec::new, |cases| {
                    cases
                        .iter()
                        .map(|case| {
                            for field in ["oracle_sql", "model", "stage"] {
                                assert!(case[field].as_str().is_some_and(|text| !text.is_empty()));
                            }
                            Self::parse(case)
                        })
                        .collect()
                }),
        }
    }

    fn condition(&self, error: &LocalFileQueryError) -> &Self {
        let status = error
            .stage_failure()
            .and_then(|failure| failure.native_status())
            .and_then(cugeo_geometry_cudf_status_name);
        self.alternatives
            .iter()
            .find(|case| status == Some(case.code.as_str()))
            .unwrap_or(self)
    }

    /// Panics, naming `label`, unless `error` fails as this case records;
    /// returns whether it is a native value-domain failure.
    pub fn check(&self, label: &str, error: &LocalFileQueryError) -> bool {
        self.condition(error).check_with_wording(label, error)
    }

    /// Checks a recorded required condition and its query stage. An
    /// alternative's independent oracle and stage override the primary's.
    pub fn check_at(&self, label: &str, error: &LocalFileQueryError, stage: &str) -> bool {
        let condition = self.condition(error);
        let value_domain = condition.check_with_wording(label, error);
        assert_eq!(
            error
                .stage_failure()
                .map(|failure| failure.stage().as_str()),
            Some(condition.stage.as_deref().unwrap_or(stage)),
            "{label}: {error}"
        );
        value_domain
    }

    /// Checks the recorded typed condition without requiring the reference engine's wording.
    pub fn check_condition<'a>(
        &self,
        label: &str,
        error: &'a LocalFileQueryError,
    ) -> &'a FileQueryError {
        self.condition(error).typed_condition(label, error)
    }

    fn typed_condition<'a>(
        &self,
        label: &str,
        error: &'a LocalFileQueryError,
    ) -> &'a FileQueryError {
        let failure = error
            .stage_failure()
            .unwrap_or_else(|| panic!("{label}: no query stage raised the failure: {error}"));
        let code = match (failure.layer(), failure.native_status(), failure.sql_code()) {
            (RejectionLayer::Native, Some(status), None) => {
                assert_eq!(
                    failure.sqlstate(),
                    cugeo_geometry_cudf_status_sqlstate(status),
                    "{label}: native SQLSTATE must agree with the status-class contract"
                );
                assert_eq!(
                    failure.refusal_class(),
                    RefusalClass::of_native_status(status),
                    "{label}: native refusal class must agree with the status-class contract"
                );
                cugeo_geometry_cudf_status_name(status).map(str::to_owned)
            }
            (RejectionLayer::Frontend, None, Some(code)) => Some(format!("{code:?}")),
            _ => None,
        };
        assert_eq!(
            code.as_deref(),
            Some(self.code.as_str()),
            "{label}: PostgreSQL raises {} ({}): {error}",
            self.postgresql_sqlstate,
            self.postgresql_message
        );
        assert_eq!(
            failure.sqlstate(),
            self.sqlstate.as_deref(),
            "{label}: cuGeo's SQLSTATE, against PostgreSQL's {}: {error}",
            self.postgresql_sqlstate
        );
        if self.native_window_argument_error() {
            assert_eq!(
                self.sqlstate.as_deref(),
                Some(self.postgresql_sqlstate.as_str()),
                "{label}: a window argument error requires PostgreSQL's exact condition"
            );
        }
        failure
    }

    fn check_with_wording(&self, label: &str, error: &LocalFileQueryError) -> bool {
        let failure = self.typed_condition(label, error);
        let agrees = self.sqlstate.as_deref() == Some(self.postgresql_sqlstate.as_str());
        let text = error.to_string();
        let carries_message = text.contains(self.postgresql_message.as_str());
        match &self.divergence {
            None => {
                assert!(
                    agrees,
                    "{label}: SQLSTATE {:?} against PostgreSQL's {}",
                    self.sqlstate, self.postgresql_sqlstate
                );
                assert!(
                    carries_message,
                    "{label}: PostgreSQL's {:?} is not in {text}",
                    self.postgresql_message
                );
            }
            Some(divergence) => {
                let still = |holds: bool| {
                    assert!(
                        holds,
                        "{label}: the divergence ({}) is gone; remove it from the fixture \
                         generator: {error}",
                        divergence.reason
                    )
                };
                if divergence.wording {
                    still(!carries_message);
                    if let Some(fragment) = &divergence.cugeo_message {
                        assert!(
                            text.contains(fragment.as_str()),
                            "{label}: cuGeo's cause {fragment:?} is not in {text}"
                        );
                    }
                } else {
                    still(!agrees);
                    assert!(
                        carries_message,
                        "{label}: PostgreSQL's {:?} is not in {text}",
                        self.postgresql_message
                    );
                }
            }
        }
        let value_domain =
            failure.layer() == RejectionLayer::Native && self.native_value_domain_error();
        if value_domain {
            assert_eq!(
                failure
                    .native_status()
                    .and_then(cugeo_geometry_cudf_status_sqlstate),
                Some(self.postgresql_sqlstate.as_str()),
                "{label}: a value-domain error must carry PostgreSQL's exact condition: {error}"
            );
        }
        value_domain
    }

    /// Checks a native NTILE or RANGE-size failure's public CLI record
    /// against the recorded condition, status and execution metadata;
    /// returns whether it graded the record.
    pub fn check_cli(&self, label: &str, record: &serde_json::Value) -> bool {
        if !self.native_window_argument_error() {
            return false;
        }
        let status = CUGEO_GEOMETRY_CUDF_STATUSES
            .iter()
            .find(|&&(name, _)| name == self.code)
            .unwrap_or_else(|| panic!("{label}: {} is not an ABI status", self.code))
            .1;
        for (field, expected) in [
            ("query_error", serde_json::json!(2)),
            ("kind", serde_json::json!("query")),
            ("stage", serde_json::json!("execution")),
            ("layer", serde_json::json!("native")),
            ("native_status", serde_json::json!(status)),
            ("native_status_name", serde_json::json!(self.code)),
            ("sqlstate", serde_json::json!(self.postgresql_sqlstate)),
            ("sql_code", serde_json::Value::Null),
            ("refusal_class", serde_json::Value::Null),
            ("device_memory_exhausted", serde_json::json!(false)),
            ("host_memory_exhausted", serde_json::json!(false)),
        ] {
            assert_eq!(
                record.get(field),
                Some(&expected),
                "{label}: {field}: {record}"
            );
        }
        true
    }
}

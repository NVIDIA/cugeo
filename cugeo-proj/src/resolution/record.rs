// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Resolved-operation records: verified pins, not executable plans.
//!
//! Loading a record re-creates the source and target CRS and the operation
//! through PROJ and compares them with the record. It never re-resolves to a
//! different operation. A record of an unpinned request serves the rows the
//! resolution that wrote it served: loading resolves the request again and
//! fails unless PROJ still selects the recorded operation, over the recorded
//! checked region when there is one.

use super::factory::ResolutionContext;
use super::{
    resolve, AreaOfInterest, CandidatePin, DatabaseIdentity, EpochChoice, InstantiatedCrs,
    OperationPin, OperationStage, PickRegions, Resolution, ResolutionRequest, ResolvedEpoch,
    ResourceDirectory, StepIdentity,
};
use crate::proj::crs::preparation::Preparation;
use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::fs;
use std::path::Path;

pub const RECORD_SCHEMA_VERSION: u32 = 3;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedOperationRecord {
    pub schema_version: u32,
    pub request: RecordedRequest,
    /// The CRS PROJ instantiated from `request.source`. Loading fails unless
    /// PROJ instantiates a CRS from it again that PROJ holds equivalent
    /// (`PJ_COMP_EQUIVALENT`), with the same coordinate epoch.
    pub source_crs: InstantiatedCrs,
    /// The CRS PROJ instantiated from `request.target`, verified as
    /// `source_crs` is.
    pub target_crs: InstantiatedCrs,
    pub operation: RecordedOperation,
    pub grids: Vec<GridDigest>,
    /// Regular files in the resource directory during resolution.
    pub resource_directory_grids: Vec<String>,
    pub epoch: ResolvedEpoch,
    pub database: DatabaseIdentity,
    /// [`Resolution::pick_region`]: the rows the operation serves when PROJ
    /// chooses an operation for each point, or `None` for every row.
    pub pick_region: Option<PickRegions>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecordedRequest {
    pub source: String,
    pub target: String,
    pub area_of_interest: Option<AreaOfInterest>,
    pub epoch: Option<EpochChoice>,
    /// Whether the request pinned the operation. A pinned record serves
    /// every row; an unpinned one loads only while PROJ still selects the
    /// recorded operation over the recorded region.
    pub pinned: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecordedOperation {
    pub rank: usize,
    pub name: String,
    pub identifier: Option<String>,
    pub definition: String,
    /// Absent when the definition is not a readable pipeline.
    pub stages: Option<Vec<RecordedStage>>,
    pub steps: Vec<StepIdentity>,
    pub accuracy_metres: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecordedStage {
    pub stage: OperationStage,
    /// The cugeo-proj implementation that executes the stage. It is absent while
    /// no implementation supports the stage's method.
    pub implementation: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GridDigest {
    pub name: String,
    pub sha256: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum IdentityOwner {
    OperationSemantics,
    ResourceContents,
    Implementation,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RecordDifference {
    pub owner: IdentityOwner,
    pub field: String,
    pub recorded: String,
    pub current: String,
}

/// A record that loaded, with the identity changes that do not alter the
/// operation it pins.
#[derive(Debug, Clone)]
pub struct LoadedRecord {
    pub resolution: Resolution,
    pub drift: Vec<RecordDifference>,
}

impl Resolution {
    /// Record the selected operation with the digests of its grids.
    ///
    /// A resolution with a row choice has no record, because a record pins
    /// one operation; it returns [`Error::Unsupported`].
    pub fn record(&self) -> Result<ResolvedOperationRecord> {
        if self.row_choice.is_some() {
            return Err(Error::Unsupported(format!(
                "PROJ picks an operation for each point of {} to {}, and a resolved-operation \
                 record pins one operation; pass an area of interest in which PROJ picks one \
                 candidate, or pin a candidate",
                self.source, self.target
            )));
        }
        let selected = &self.selected;
        let grids = selected
            .grids
            .iter()
            .map(|grid| {
                let path = grid.path.as_deref().ok_or_else(|| {
                    Error::MissingResource(format!("grid {} has no resolved file", grid.name))
                })?;
                Ok(GridDigest {
                    name: grid.name.clone(),
                    sha256: grid_digest(path, self.resource_directory.as_deref())?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(ResolvedOperationRecord {
            schema_version: RECORD_SCHEMA_VERSION,
            request: RecordedRequest {
                source: self.source.clone(),
                target: self.target.clone(),
                area_of_interest: self.area_of_interest,
                epoch: match self.epoch {
                    ResolvedEpoch::Supplied { decimal_year } => {
                        Some(EpochChoice::Supplied { decimal_year })
                    }
                    ResolvedEpoch::ReferenceEpoch { .. } => Some(EpochChoice::ReferenceEpoch),
                    ResolvedEpoch::NotRequired | ResolvedEpoch::Undetermined { .. } => None,
                },
                pinned: self.pin.is_some(),
            },
            source_crs: self.source_crs.clone(),
            target_crs: self.target_crs.clone(),
            operation: RecordedOperation {
                rank: selected.rank,
                name: selected.name.clone(),
                identifier: selected.identifier.clone(),
                definition: selected.definition.clone(),
                stages: selected.stages.as_ref().ok().map(|stages| {
                    stages
                        .iter()
                        .map(|stage| RecordedStage {
                            stage: stage.clone(),
                            implementation: None,
                        })
                        .collect()
                }),
                steps: selected.steps.clone(),
                accuracy_metres: selected.accuracy_metres,
            },
            grids,
            resource_directory_grids: match &self.resource_directory {
                Some(directory) => directory_files(directory)?,
                None => Vec::new(),
            },
            epoch: self.epoch.clone(),
            database: self.database.clone(),
            pick_region: self.pick_region.clone(),
        })
    }
}

impl ResolvedOperationRecord {
    /// Re-create the recorded CRSs and operation through PROJ and verify them.
    ///
    /// A recorded CRS that PROJ does not hold equivalent to the one it
    /// instantiates now, a different coordinate epoch, and any difference in
    /// operation semantics or resource contents fail as `Error::Unsupported`
    /// and name the difference. Other identity changes are returned as drift;
    /// CRS metadata that equivalence ignores, such as names and remarks, is not
    /// compared.
    pub fn load(&self, resources: Option<&ResourceDirectory>) -> Result<LoadedRecord> {
        let budget = &Preparation::new(None, 0)?;

        if self.schema_version != RECORD_SCHEMA_VERSION {
            return Err(Error::InvalidArgument(format!(
                "resolved-operation record schema version {} is not supported; expected {}",
                self.schema_version, RECORD_SCHEMA_VERSION
            )));
        }
        let area_of_interest = self
            .request
            .area_of_interest
            .map(|area| AreaOfInterest::new(area.west, area.south, area.east, area.north))
            .transpose()?;
        let pin = OperationPin::Candidate(CandidatePin {
            name: self.operation.name.clone(),
            definition: self.operation.definition.clone(),
            grids: self.grids.iter().map(|grid| grid.name.clone()).collect(),
        });
        let resolution = resolve(&ResolutionRequest {
            preparation: None,
            source: &self.request.source,
            target: &self.request.target,
            area_of_interest,
            resources,
            pin: Some(&pin),
            epoch: self.request.epoch,
        })
        .map_err(|error| match error {
            Error::Unsupported(message) => Error::Unsupported(format!(
                "resolved-operation record does not load: {message}"
            )),
            Error::MissingResource(message) => Error::MissingResource(format!(
                "resolved-operation record does not load: {message}"
            )),
            other => other,
        })?;
        let mut resolution = resolution;
        let mut failures = Vec::new();
        if self.request.pinned {
            if self.pick_region.is_some() {
                return Err(Error::InvalidArgument(
                    "a resolved-operation record of a pinned operation carries no checked region"
                        .into(),
                ));
            }
        } else {
            let text = |region: &Option<PickRegions>| {
                serde_json::to_string(region).expect("serialize pick region")
            };
            match resolve(&ResolutionRequest {
                preparation: None,
                source: &self.request.source,
                target: &self.request.target,
                area_of_interest,
                resources,
                pin: None,
                epoch: self.request.epoch,
            }) {
                Ok(unpinned)
                    if unpinned.row_choice.is_none()
                        && unpinned.selected.definition == self.operation.definition =>
                {
                    if unpinned.pick_region != self.pick_region {
                        failures.push(RecordDifference {
                            owner: IdentityOwner::OperationSemantics,
                            field: "pick_region".into(),
                            recorded: text(&self.pick_region),
                            current: text(&unpinned.pick_region),
                        });
                    }
                    resolution = unpinned;
                }
                Err(error) if !matches!(error, Error::Unsupported(_)) => return Err(error),
                selected => failures.push(RecordDifference {
                    owner: IdentityOwner::OperationSemantics,
                    field: "operation.selected".into(),
                    recorded: self.operation.name.clone(),
                    current: match selected {
                        Ok(unpinned) if unpinned.row_choice.is_some() => {
                            "an operation for each row".into()
                        }
                        Ok(unpinned) => unpinned.selected.name,
                        Err(error) => error.to_string(),
                    },
                }),
            }
        }
        let current = resolution.record()?;
        let context = ResolutionContext::new(resources, budget)?;
        failures.extend(crs_differences(&context, self, &current, budget)?);
        let (differences, drift) = compare(self, &current);
        failures.extend(differences);
        let mut identifiers: Vec<&str> = current
            .operation
            .identifier
            .iter()
            .chain(
                current
                    .operation
                    .steps
                    .iter()
                    .filter_map(|step| step.operation.as_ref()),
            )
            .map(String::as_str)
            .collect();
        identifiers.sort_unstable();
        identifiers.dedup();
        for identifier in identifiers {
            if context.operation_deprecated(identifier, budget)? {
                failures.push(RecordDifference {
                    owner: IdentityOwner::OperationSemantics,
                    field: "operation.deprecated".into(),
                    recorded: identifier.into(),
                    current: format!("{identifier} is deprecated"),
                });
            }
        }
        if failures.is_empty() {
            return Ok(LoadedRecord { resolution, drift });
        }
        Err(Error::Unsupported(format!(
            "resolved-operation record does not match what PROJ now returns: {}",
            failures
                .iter()
                .map(|difference| format!(
                    "{} ({:?}) recorded {} but found {}",
                    difference.field, difference.owner, difference.recorded, difference.current
                ))
                .collect::<Vec<_>>()
                .join("; ")
        )))
    }
}

fn compare(
    recorded: &ResolvedOperationRecord,
    current: &ResolvedOperationRecord,
) -> (Vec<RecordDifference>, Vec<RecordDifference>) {
    let mut failures = Vec::new();
    let mut drift = Vec::new();
    let semantics = IdentityOwner::OperationSemantics;
    let (old, new) = (&recorded.operation, &current.operation);
    push(
        &mut failures,
        semantics,
        "operation.identifier",
        &old.identifier,
        &new.identifier,
    );
    push(
        &mut failures,
        semantics,
        "operation.steps",
        &old.steps,
        &new.steps,
    );
    push(
        &mut failures,
        semantics,
        "operation.accuracy_metres",
        &old.accuracy_metres,
        &new.accuracy_metres,
    );
    push(
        &mut failures,
        semantics,
        "epoch",
        &recorded.epoch,
        &current.epoch,
    );
    for (index, grid) in recorded.grids.iter().enumerate() {
        push(
            &mut failures,
            IdentityOwner::ResourceContents,
            &format!("grids.{}.sha256", grid.name),
            &grid.sha256,
            &current.grids[index].sha256,
        );
    }

    push(
        &mut drift,
        semantics,
        "operation.rank",
        &old.rank,
        &new.rank,
    );
    let (old_database, new_database) = (&recorded.database, &current.database);
    for (field, old_value, new_value) in [
        (
            "database.proj_version",
            &old_database.proj_version,
            &new_database.proj_version,
        ),
        (
            "database.database_proj_version",
            &old_database.database_proj_version,
            &new_database.database_proj_version,
        ),
        (
            "database.epsg_version",
            &old_database.epsg_version,
            &new_database.epsg_version,
        ),
        (
            "database.proj_data_version",
            &old_database.proj_data_version,
            &new_database.proj_data_version,
        ),
    ] {
        push(&mut drift, semantics, field, old_value, new_value);
    }
    push(
        &mut drift,
        IdentityOwner::ResourceContents,
        "resource_directory_grids",
        &recorded.resource_directory_grids,
        &current.resource_directory_grids,
    );
    push(
        &mut drift,
        IdentityOwner::Implementation,
        "operation.stages",
        &old.stages,
        &new.stages,
    );
    (failures, drift)
}

fn push<T: Serialize + PartialEq>(
    differences: &mut Vec<RecordDifference>,
    owner: IdentityOwner,
    field: &str,
    recorded: &T,
    current: &T,
) {
    if recorded != current {
        let text = |value: &T| serde_json::to_string(value).expect("serialize record field");
        differences.push(RecordDifference {
            owner,
            field: field.into(),
            recorded: text(recorded),
            current: text(current),
        });
    }
}

/// Compare each recorded CRS with the CRS PROJ instantiates from its
/// definition now. PROJ decides equivalence (`PJ_COMP_EQUIVALENT`), so
/// metadata such as the CRS name, identifiers, remarks and usages may differ;
/// a recorded PROJJSON PROJ cannot read as a CRS differs. Coordinate epochs
/// must be equal.
fn crs_differences(
    context: &ResolutionContext,
    recorded: &ResolvedOperationRecord,
    current: &ResolvedOperationRecord,
    budget: &Preparation,
) -> Result<Vec<RecordDifference>> {
    let semantics = IdentityOwner::OperationSemantics;
    let unreadable = || "PROJJSON that PROJ does not read as a CRS".to_string();
    let mut failures = Vec::new();
    for (field, old, new) in [
        ("source_crs", &recorded.source_crs, &current.source_crs),
        ("target_crs", &recorded.target_crs, &current.target_crs),
    ] {
        let difference = match (
            context.crs_from_projjson(&old.projjson, budget)?,
            context.crs_from_projjson(&new.projjson, budget)?,
        ) {
            (Some(old_crs), Some(new_crs)) => {
                (!context.equivalent_crs(&old_crs, &new_crs)).then(|| {
                    (
                        crs_name(&old.projjson),
                        format!(
                            "{}, which PROJ does not hold equivalent",
                            crs_name(&new.projjson)
                        ),
                    )
                })
            }
            (None, _) => Some((unreadable(), crs_name(&new.projjson))),
            (Some(_), None) => Some((crs_name(&old.projjson), unreadable())),
        };
        if let Some((recorded, current)) = difference {
            failures.push(RecordDifference {
                owner: semantics,
                field: field.into(),
                recorded,
                current,
            });
        }
        push(
            &mut failures,
            semantics,
            &format!("{field}.coordinate_epoch"),
            &old.coordinate_epoch,
            &new.coordinate_epoch,
        );
    }
    Ok(failures)
}

fn crs_name(projjson: &Value) -> String {
    match projjson.get("name").and_then(Value::as_str) {
        Some(name) => format!("CRS {name:?}"),
        None => "an unnamed CRS".into(),
    }
}

fn grid_digest(path: &Path, directory: Option<&Path>) -> Result<String> {
    let budget = crate::proj::crs::preparation::Preparation::new(None, 0)?;
    let io = |error| crate::grid::grid_file_error(path, error, &budget);
    let canonical = path.canonicalize().map_err(io)?;
    if !directory.is_some_and(|directory| canonical.starts_with(directory)) {
        return Err(Error::Unsupported(format!(
            "grid {} resolves outside the resource directory",
            path.display()
        )));
    }
    let mut file = fs::File::open(&canonical).map_err(io)?;
    let mut hasher = Sha256::new();
    std::io::copy(&mut file, &mut hasher).map_err(io)?;
    Ok(format!("{:x}", hasher.finalize()))
}

fn directory_files(directory: &Path) -> Result<Vec<String>> {
    let io = |error: std::io::Error| {
        Error::Io(format!(
            "resource directory {}: {error}",
            directory.display()
        ))
    };
    let mut names = Vec::new();
    for entry in fs::read_dir(directory).map_err(io)? {
        let entry = entry.map_err(io)?;
        if entry.file_type().map_err(io)?.is_file() {
            names.push(entry.file_name().to_string_lossy().into_owned());
        }
    }
    names.sort();
    Ok(names)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_directory::TemporaryDirectory;

    struct Grids(TemporaryDirectory);

    impl Grids {
        fn new(label: &str, contents: &[u8]) -> Self {
            let directory = TemporaryDirectory::new(&format!("record-{label}"));
            fs::write(directory.path().join("us_noaa_g2018u0.tif"), contents).unwrap();
            Self(directory)
        }

        fn resources(&self) -> ResourceDirectory {
            ResourceDirectory::new(self.0.path()).unwrap()
        }
    }

    fn regional(resources: &ResourceDirectory) -> ResolvedOperationRecord {
        resolve(&ResolutionRequest {
            preparation: None,
            source: "EPSG:6318+5703",
            target: "EPSG:9754",
            area_of_interest: Some(AreaOfInterest::new(-81.0, 26.0, -80.0, 27.0).unwrap()),
            resources: Some(resources),
            pin: None,
            epoch: Some(EpochChoice::Supplied {
                decimal_year: 2006.0429245276637,
            }),
        })
        .unwrap()
        .record()
        .unwrap()
    }

    #[test]
    fn record_round_trips_and_loads_without_drift() {
        let grids = Grids::new("round-trip", b"grid contents");
        let resources = grids.resources();
        let record = regional(&resources);
        assert_eq!(
            record.grids,
            [GridDigest {
                name: "us_noaa_g2018u0.tif".into(),
                sha256: format!("{:x}", Sha256::digest(b"grid contents")),
            }]
        );
        assert_eq!(record.resource_directory_grids, ["us_noaa_g2018u0.tif"]);
        let text = serde_json::to_string(&record).unwrap();
        let parsed: ResolvedOperationRecord = serde_json::from_str(&text).unwrap();
        assert_eq!(parsed, record);
        let loaded = parsed.load(Some(&resources)).unwrap();
        assert!(loaded.drift.is_empty(), "{:?}", loaded.drift);
        assert_eq!(
            loaded.resolution.selected.definition,
            record.operation.definition
        );
    }

    #[test]
    fn changed_grid_contents_fail_to_load() {
        let original = Grids::new("original", b"grid contents");
        let record = regional(&original.resources());
        let changed = Grids::new("changed", b"other contents");
        let error = record
            .load(Some(&changed.resources()))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("grids.us_noaa_g2018u0.tif.sha256 (ResourceContents)"),
            "{error}"
        );
    }

    #[test]
    fn semantic_differences_fail_and_identity_changes_drift() {
        let grids = Grids::new("drift", b"grid contents");
        let resources = grids.resources();
        let record = regional(&resources);

        let mut changed = record.clone();
        changed.operation.accuracy_metres = Some(123.0);
        let error = changed.load(Some(&resources)).unwrap_err().to_string();
        assert!(error.contains("operation.accuracy_metres"), "{error}");

        let mut changed = record.clone();
        changed.operation.definition.push_str(" +step +proj=noop");
        let error = changed.load(Some(&resources)).unwrap_err().to_string();
        assert!(error.contains("does not load"), "{error}");
        assert!(error.contains("different definition"), "{error}");

        let mut changed = record.clone();
        changed.target_crs.coordinate_epoch = Some(2006.0);
        let error = changed.load(Some(&resources)).unwrap_err().to_string();
        assert!(
            error.contains("target_crs.coordinate_epoch (OperationSemantics)"),
            "{error}"
        );

        let mut changed = record.clone();
        changed.operation.rank = 7;
        changed.database.epsg_version = "v0".into();
        let loaded = changed.load(Some(&resources)).unwrap();
        assert_eq!(
            loaded
                .drift
                .iter()
                .map(|difference| difference.field.as_str())
                .collect::<Vec<_>>(),
            ["operation.rank", "database.epsg_version"]
        );

        let mut changed = record;
        changed.schema_version = 1;
        assert!(matches!(
            changed.load(Some(&resources)),
            Err(Error::InvalidArgument(_))
        ));
    }

    fn nad83(area: Option<AreaOfInterest>, pin: Option<&OperationPin>) -> Resolution {
        resolve(&ResolutionRequest {
            preparation: None,
            source: "EPSG:4326",
            target: "EPSG:4269",
            area_of_interest: area,
            resources: None,
            pin,
            epoch: None,
        })
        .unwrap()
    }

    #[test]
    fn a_record_carries_and_verifies_the_checked_region() {
        let strip = AreaOfInterest::new(-160.0, 24.0, -155.0, 25.5).unwrap();
        let resolution = nad83(Some(strip), None);
        let region = resolution
            .pick_region
            .clone()
            .expect("PROJ picks per point");
        let record = resolution.record().unwrap();
        assert_eq!(record.pick_region.as_ref(), Some(&region));
        let parsed: ResolvedOperationRecord =
            serde_json::from_str(&serde_json::to_string(&record).unwrap()).unwrap();
        let loaded = parsed.load(None).unwrap();
        assert!(loaded.drift.is_empty(), "{:?}", loaded.drift);
        assert_eq!(loaded.resolution.pick_region, Some(region));
        assert_eq!(loaded.resolution.record().unwrap(), record);

        let mut widened = record.clone();
        widened.pick_region.as_mut().unwrap().always_xy.boxes[0].max_y = 40.0;
        let error = widened.load(None).unwrap_err().to_string();
        assert!(
            error.contains("pick_region (OperationSemantics)"),
            "{error}"
        );

        let mut dropped = record.clone();
        dropped.pick_region = None;
        let error = dropped.load(None).unwrap_err().to_string();
        assert!(
            error.contains("pick_region (OperationSemantics)"),
            "{error}"
        );

        let mut pinned = record;
        pinned.request.pinned = true;
        assert!(matches!(pinned.load(None), Err(Error::InvalidArgument(_))));
    }

    #[test]
    fn a_proj_fault_in_the_unpinned_resolution_keeps_its_class() {
        let strip = AreaOfInterest::new(-160.0, 24.0, -155.0, 25.5).unwrap();
        let record = nad83(Some(strip), None).record().unwrap();
        assert!(!record.request.pinned);
        let _fault = crate::resolution::factory::PlacementFault::inject();
        let error = record.load(None).unwrap_err();
        assert!(matches!(error, Error::Proj(_)), "{error:?}");
    }

    #[test]
    fn a_projected_region_round_trips_bit_for_bit() {
        let record = resolve(&ResolutionRequest {
            preparation: None,
            source: "EPSG:5514",
            target: "EPSG:4326",
            area_of_interest: Some(AreaOfInterest::new(14.0, 49.5, 14.8, 50.3).unwrap()),
            resources: None,
            pin: None,
            epoch: None,
        })
        .unwrap()
        .record()
        .unwrap();
        assert!(record.pick_region.is_some());
        let parsed: ResolvedOperationRecord =
            serde_json::from_str(&serde_json::to_string(&record).unwrap()).unwrap();
        assert_eq!(parsed, record);
        assert!(parsed.load(None).is_ok());
    }

    #[test]
    fn a_pinned_record_serves_every_row() {
        let pin = OperationPin::Authority {
            code: "INVERSE(EPSG):1188".into(),
        };
        let record = nad83(None, Some(&pin)).record().unwrap();
        assert!(record.request.pinned);
        assert_eq!(record.pick_region, None);
        let loaded = record.load(None).unwrap();
        assert_eq!(loaded.resolution.pick_region, None);
    }

    #[test]
    fn grid_outside_the_resource_directory_is_not_recorded() {
        let outside = Grids::new("outside", b"grid contents");
        let linked = TemporaryDirectory::new("record-linked");
        std::os::unix::fs::symlink(
            outside.0.path().join("us_noaa_g2018u0.tif"),
            linked.path().join("us_noaa_g2018u0.tif"),
        )
        .unwrap();
        let resources = ResourceDirectory::new(linked.path()).unwrap();
        let resolution = resolve(&ResolutionRequest {
            preparation: None,
            source: "EPSG:6318+5703",
            target: "EPSG:9754",
            area_of_interest: None,
            resources: Some(&resources),
            pin: None,
            epoch: Some(EpochChoice::ReferenceEpoch),
        })
        .unwrap();
        let error = resolution.record().unwrap_err().to_string();
        assert!(error.contains("outside the resource directory"), "{error}");
    }

    #[test]
    fn a_record_keeps_each_crs_proj_instantiates_with_its_epoch() {
        let record = resolve(&ResolutionRequest {
            preparation: None,
            source: "EPSG:9989@2020.0",
            target: "EPSG:7912",
            area_of_interest: None,
            resources: None,
            pin: None,
            epoch: None,
        })
        .unwrap()
        .record()
        .unwrap();
        assert_eq!(record.source_crs.coordinate_epoch, Some(2020.0));
        assert_eq!(record.source_crs.projjson["id"]["code"], 9989);
        assert_eq!(record.target_crs.coordinate_epoch, None);
        assert_eq!(record.target_crs.projjson["id"]["code"], 7912);
        let parsed: ResolvedOperationRecord =
            serde_json::from_str(&serde_json::to_string(&record).unwrap()).unwrap();
        assert_eq!(parsed, record);
        let loaded = parsed.load(None).unwrap();
        assert!(loaded.drift.is_empty(), "{:?}", loaded.drift);
    }

    #[test]
    fn a_record_loads_while_proj_holds_each_crs_equivalent() {
        let record = resolve(&ResolutionRequest {
            preparation: None,
            source: "EPSG:9989@2020.0",
            target: "EPSG:7912",
            area_of_interest: None,
            resources: None,
            pin: None,
            epoch: None,
        })
        .unwrap()
        .record()
        .unwrap();
        let refusal = |changed: &ResolvedOperationRecord| match changed.load(None) {
            Err(Error::Unsupported(message)) => message,
            other => panic!("expected a record mismatch, found {other:?}"),
        };

        let mut changed = record.clone();
        changed.source_crs.projjson["name"] = "renamed".into();
        changed.source_crs.projjson["remarks"] = "altered".into();
        changed.target_crs.projjson["name"] = "renamed".into();
        assert!(changed.load(None).is_ok());

        let mut changed = record.clone();
        let axes = changed.source_crs.projjson["coordinate_system"]["axis"]
            .as_array_mut()
            .unwrap();
        axes.swap(0, 1);
        let message = refusal(&changed);
        assert!(
            message.contains("source_crs (OperationSemantics)"),
            "{message}"
        );
        assert!(!message.contains("target_crs"), "{message}");

        let mut changed = record.clone();
        changed.target_crs.projjson["datum"]["frame_reference_epoch"] = 2005.0.into();
        let message = refusal(&changed);
        assert!(
            message.contains("target_crs (OperationSemantics)"),
            "{message}"
        );

        let mut changed = record.clone();
        changed.source_crs.projjson = serde_json::json!({"type": "GeographicCRS"});
        let message = refusal(&changed);
        assert!(message.contains("does not read as a CRS"), "{message}");

        let mut changed = record;
        changed.source_crs.coordinate_epoch = Some(2021.0);
        let message = refusal(&changed);
        assert!(
            message.contains("source_crs.coordinate_epoch (OperationSemantics)"),
            "{message}"
        );
    }

    #[test]
    fn deprecation_follows_the_database_operation() {
        let budget = &Preparation::new(None, 0).unwrap();

        let context = ResolutionContext::new(None, budget).unwrap();
        assert!(context.operation_deprecated("EPSG:1086", budget).unwrap());
        assert!(!context.operation_deprecated("EPSG:1173", budget).unwrap());
        assert!(!context
            .operation_deprecated("DERIVED_FROM(EPSG):1173", budget)
            .unwrap());
        assert!(!context
            .operation_deprecated("INVERSE(EPSG):1173", budget)
            .unwrap());
        assert!(context.operation_deprecated("EPSG:0", budget).is_err());
    }
}

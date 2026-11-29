// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The text of a [`Rejection`].

use super::{AreaOfInterest, Rejection, RejectionReason, SkipReason};
use crate::proj::crs::preparation::Joined;
use std::fmt;

pub(super) struct RejectionText<'a> {
    pub source: &'a str,
    pub target: &'a str,
    pub area_of_interest: Option<AreaOfInterest>,
    pub resource_directory: Option<&'a std::path::Path>,
    pub reason: &'a RejectionReason,
}

impl fmt::Display for Rejection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        RejectionText {
            source: &self.source,
            target: &self.target,
            area_of_interest: self.area_of_interest,
            resource_directory: self.resource_directory.as_deref(),
            reason: &self.reason,
        }
        .fmt(f)
    }
}

impl fmt::Display for RejectionText<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "no operation from {} to {} resolves",
            self.source, self.target
        )?;
        if let Some(area) = self.area_of_interest {
            write!(f, " within the area of interest ({area})")?;
        }
        match &self.reason {
            RejectionReason::NoOperation => f.write_str(": PROJ found no candidate operation"),
            RejectionReason::OnlyBallpark => f.write_str(
                ": PROJ offers only ballpark operations; declare a more specific CRS or an area of interest",
            ),
            RejectionReason::MissingGrids { rank, name, grids } => {
                write!(
                    f,
                    ": PROJ's first non-ballpark candidate (rank {rank}) is \"{name}\"; it requires {} ",
                    Joined(grids, ", ")
                )?;
                match &self.resource_directory {
                    Some(directory) => {
                        write!(f, "in the resource directory {}", directory.display())
                    }
                    None => f.write_str("and no resource directory is configured"),
                }
            }
            RejectionReason::NotInstantiable { rank, name } => write!(
                f,
                ": PROJ cannot instantiate its first non-ballpark candidate (rank {rank}), \"{name}\""
            ),
            RejectionReason::PinNotFound { pin, same_name } => {
                write!(f, ": no candidate matches the pinned {pin}")?;
                for difference in same_name {
                    write!(
                        f,
                        "; candidate rank {} has the same name but a different {}",
                        difference.rank,
                        Joined(&difference.fields, " and ")
                    )?;
                }
                f.write_str("; enumerate the candidates for this request and pin one of them")
            }
            RejectionReason::PinAmbiguous { pin, ranks } => write!(
                f,
                ": the pinned {pin} matches candidates at ranks {}; pin an enumerated candidate",
                Joined(ranks, ", ")
            ),
            RejectionReason::PinnedCandidateUnusable { rank, name, skip } => {
                write!(f, ": the pinned candidate (rank {rank}), \"{name}\", ")?;
                match skip {
                    SkipReason::Ballpark => f.write_str("is a ballpark operation"),
                    SkipReason::NotInstantiable => f.write_str("cannot be instantiated by PROJ"),
                    SkipReason::ReplacedPerPoint { by } => {
                        write!(f, "is replaced by rank {by} at every point")
                    }
                    SkipReason::MissingGrids { grids } => {
                        write!(f, "requires {} ", Joined(grids, ", "))?;
                        match &self.resource_directory {
                            Some(directory) => {
                                write!(f, "in the resource directory {}", directory.display())
                            }
                            None => f.write_str("and no resource directory is configured"),
                        }
                    }
                }
            }
            RejectionReason::EpochRequired { rank, name, stages } => write!(
                f,
                ": the selected candidate (rank {rank}), \"{name}\", is time-dependent at stages {}; \
                 supply the batch coordinate epoch as a decimal year, or explicitly choose the \
                 operation's reference epoch",
                Joined(stages, ", ")
            ),
            RejectionReason::ReferenceEpochUnavailable { rank, name, detail } => write!(
                f,
                ": the selected candidate (rank {rank}), \"{name}\", has no single reference epoch: \
                 {detail}; supply the batch coordinate epoch as a decimal year"
            ),
            RejectionReason::PerRowChoiceUnavailable { detail } => write!(
                f,
                ": PROJ picks an operation for each point, and execution cannot repeat its \
                 choice for each row: {detail}; pass an area of interest in which PROJ picks one \
                 candidate, or pin a candidate"
            ),
            RejectionReason::PerPointRegionUnavailable { rank, name, detail } => write!(
                f,
                ": PROJ picks an operation for each point, and the region in which it picks \
                 the selected candidate (rank {rank}), \"{name}\", cannot be checked: {detail}; \
                 pin a candidate"
            ),
        }
    }
}

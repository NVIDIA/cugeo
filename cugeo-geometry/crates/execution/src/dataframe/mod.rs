// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Immutable, bounded dataframe intent over caller-supplied declarations.
//!
//! Construction and source enumeration perform no IO or native access. Columns
//! retain their defining scope; only explicit projection lineage carries a saved
//! reference into another scope. Labels match exactly, including case. Every
//! compile uses a fresh engine builder and preserves its typed binder outcome.
mod compile;
mod intent;
mod joins;
mod scalar;
pub use joins::JoinOptions;
pub use scalar::Scalar;

pub use compile::{compile, Compilation, SourceAssignment};
pub use intent::{
    reachable_sources, ColumnExpr, LazyFrame, LazyGrouped, ScopeId, Source, SourceDescriptor,
    SourceKey,
};

use crate::engine::EngineError;
use std::fmt;

/// Frontend causes remain separate from engine errors and binder diagnostics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DataFrameError {
    InvalidOption {
        option: &'static str,
        value: String,
    },
    MissingCapability {
        option: &'static str,
        value: String,
    },
    DuplicateLabel {
        name: String,
    },
    EmptyGroupingKeys,
    EmptyAggregates,
    UnknownAggregate(String),
    UnsupportedAggregate(UnsupportedAggregate),
    UnsupportedGroupingOption(GroupingOption),
    MissingName {
        scope: ScopeId,
        name: String,
    },
    AmbiguousName {
        scope: ScopeId,
        name: String,
    },
    MissingGeometry {
        scope: ScopeId,
    },
    AmbiguousGeometry {
        scope: ScopeId,
    },
    UnsupportedGeometryLineage {
        scope: ScopeId,
        name: String,
    },
    DroppedReference {
        scope: ScopeId,
        defining: ScopeId,
        name: String,
    },
    SiblingReference {
        scope: ScopeId,
        defining: ScopeId,
        name: String,
    },
    AmbiguousReference {
        scope: ScopeId,
        defining: ScopeId,
        name: String,
    },
    Assignment {
        source: SourceKey,
        cause: AssignmentError,
    },
    LimitExceeded(&'static str),
    Engine(EngineError),
    UnsupportedScalar,
    Decimal(cugeo_geometry_plan::arithmetic::DecimalConstructionError),
    Coercion(cugeo_geometry_plan::arithmetic::OperandCoercionError),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupingOption {
    DropNa,
    Sort,
    AsIndex,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnsupportedAggregate {
    Sum,
    Mean,
    Min,
    Max,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssignmentError {
    Missing,
    Duplicate,
    MissingDeclaration,
    AmbiguousDeclaration,
    RowDomain,
    ConflictingInput,
    ConflictingLocator,
}

impl DataFrameError {
    pub fn common_cause(&self) -> Option<crate::failure::Cause> {
        match self {
            Self::Engine(error) => Some(error.clone().into()),
            Self::Decimal(error) => Some((*error).into()),
            Self::Coercion(error) => Some(error.clone().into()),
            _ => None,
        }
    }
}

impl From<EngineError> for DataFrameError {
    fn from(error: EngineError) -> Self {
        Self::Engine(error)
    }
}
impl fmt::Display for DataFrameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidOption { option, value } => write!(f, "invalid {option}: {value:?}"),
            Self::MissingCapability { option, value } => {
                write!(f, "unsupported {option}: {value:?}")
            }
            Self::DuplicateLabel { name } => write!(f, "duplicate join label {name:?}"),
            Self::EmptyGroupingKeys => f.write_str("grouping keys must be nonempty"),
            Self::EmptyAggregates => f.write_str("named aggregates must be nonempty"),
            Self::UnknownAggregate(name) => write!(f, "unknown aggregate {name:?}"),
            Self::UnsupportedAggregate(aggregate) => {
                let name = match aggregate {
                    UnsupportedAggregate::Sum => "sum",
                    UnsupportedAggregate::Mean => "mean",
                    UnsupportedAggregate::Min => "min",
                    UnsupportedAggregate::Max => "max",
                };
                write!(f, "unsupported aggregate {name:?}")
            }
            Self::UnsupportedGroupingOption(option) => {
                let name = match option {
                    GroupingOption::DropNa => "dropna",
                    GroupingOption::Sort => "sort",
                    GroupingOption::AsIndex => "as_index",
                };
                write!(f, "unsupported grouping option {name}=True")
            }
            Self::MissingName { name, .. } => write!(f, "missing column {name:?}"),
            Self::AmbiguousName { name, .. } => write!(f, "ambiguous column {name:?}"),
            Self::MissingGeometry { .. } => f.write_str("no active geometry selected"),
            Self::AmbiguousGeometry { .. } => f.write_str("ambiguous active geometry selection"),
            Self::UnsupportedGeometryLineage { name, .. } => {
                write!(f, "geometry column {name:?} requires source Binary lineage")
            }
            Self::DroppedReference { name, .. } => write!(f, "dropped column reference {name:?}"),
            Self::SiblingReference { name, .. } => write!(f, "sibling column reference {name:?}"),
            Self::AmbiguousReference { name, .. } => {
                write!(f, "ambiguous column reference {name:?}")
            }
            Self::Assignment { cause, .. } => write!(f, "source assignment: {cause:?}"),
            Self::LimitExceeded(limit) => write!(f, "dataframe compiler limit exceeded: {limit}"),
            Self::Engine(error) => error.fmt(f),
            Self::UnsupportedScalar => f.write_str("non-finite Decimal scalar"),
            Self::Decimal(error) => error.fmt(f),
            Self::Coercion(error) => error.fmt(f),
        }
    }
}
impl std::error::Error for DataFrameError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Engine(error) => Some(error),
            Self::Decimal(error) => Some(error),
            Self::Coercion(error) => Some(error),
            _ => None,
        }
    }
}
type Result<T> = std::result::Result<T, DataFrameError>;

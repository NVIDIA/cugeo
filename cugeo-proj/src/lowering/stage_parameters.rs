// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tokens of one normalized PROJ stage definition, shared by every lowering
//! family.
//!
//! A definition is whitespace-separated `key=value` parameters and bare
//! flags, each with an optional leading `+`. A family states its grammar in a
//! [`Syntax`] and turns each [`Fault`] into its own error, so the error text
//! and class stay the family's. Values borrow the definition text.

use crate::proj::crs::preparation::{btree_node_bytes, Preparation, Storage};
use std::collections::BTreeMap;

/// How a family reads a definition.
#[derive(Clone, Copy)]
pub(super) struct Syntax {
    /// Strip every leading `+` of a token instead of one.
    pub strip_every_plus: bool,
    /// Tokens, after `+` stripping, that carry no parameter.
    pub ignored: &'static [&'static str],
    pub inverse: InverseToken,
    /// Keep a token without `=` as a flag instead of a fault.
    pub flags: bool,
    /// Reject `key=` with an empty value.
    pub reject_empty_values: bool,
}

/// How a family reads the bare `inv` token.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum InverseToken {
    /// No special meaning: `inv` follows the flag rule.
    Plain,
    /// Sets [`StageParameters::inverse`]; a repeat is accepted.
    Flag,
    /// Sets [`StageParameters::inverse`]; a repeat is a fault.
    UniqueFlag,
    /// Kept as the flag key `inv`; a repeat is a duplicate parameter.
    Key,
}

/// The first violation of a [`Syntax`], in token order.
pub(super) enum Fault<'a> {
    /// A token without `=` where flags are not accepted. `raw` keeps its
    /// leading `+`; `token` does not.
    Bare {
        raw: &'a str,
        token: &'a str,
    },
    RepeatedInverse,
    EmptyValue {
        key: &'a str,
    },
    Duplicate {
        key: &'a str,
    },
}

/// The parameters and flags of one stage definition. A flag has no value.
pub(super) struct StageParameters<'a> {
    values: BTreeMap<&'a str, Option<&'a str>>,
    inverse: bool,
    _storage: Storage<'a>,
}

impl<'a> StageParameters<'a> {
    pub(super) fn parse<E: From<crate::Error>>(
        definition: &'a str,
        syntax: Syntax,
        fault: impl Fn(Fault<'a>) -> E,
        budget: &'a Preparation,
    ) -> Result<Self, E> {
        let mut values = BTreeMap::new();
        let mut storage = budget.reserve(0).map_err(E::from)?;
        let mut insert = |key, value| -> Result<_, E> {
            if !values.contains_key(key) {
                storage
                    .grow(btree_node_bytes::<&str, Option<&str>>())
                    .map_err(E::from)?;
            }
            Ok(values.insert(key, value))
        };
        let mut inverse = false;
        for raw in definition.split_whitespace() {
            let token = if syntax.strip_every_plus {
                raw.trim_start_matches('+')
            } else {
                raw.strip_prefix('+').unwrap_or(raw)
            };
            if token == "inv" {
                match syntax.inverse {
                    InverseToken::Plain => {}
                    InverseToken::Flag => {
                        inverse = true;
                        continue;
                    }
                    InverseToken::UniqueFlag => {
                        if inverse {
                            return Err(fault(Fault::RepeatedInverse));
                        }
                        inverse = true;
                        continue;
                    }
                    InverseToken::Key => {
                        if insert(token, None)?.is_some() {
                            return Err(fault(Fault::Duplicate { key: token }));
                        }
                        continue;
                    }
                }
            }
            if syntax.ignored.contains(&token) {
                continue;
            }
            let (key, value) = match token.split_once('=') {
                Some((key, value)) => (key, Some(value)),
                None if syntax.flags => (token, None),
                None => return Err(fault(Fault::Bare { raw, token })),
            };
            if syntax.reject_empty_values && value == Some("") {
                return Err(fault(Fault::EmptyValue { key }));
            }
            if insert(key, value)?.is_some() {
                return Err(fault(Fault::Duplicate { key }));
            }
        }
        Ok(Self {
            values,
            inverse,
            _storage: storage,
        })
    }

    pub(super) fn preparation(&self) -> &'a Preparation {
        self._storage.preparation()
    }

    /// Whether an `inv` token appeared, under [`InverseToken::Flag`] or
    /// [`InverseToken::UniqueFlag`].
    pub(super) fn inverse(&self) -> bool {
        self.inverse
    }

    pub(super) fn contains(&self, key: &str) -> bool {
        self.values.contains_key(key)
    }

    /// The value of `key`; `None` when it is absent or a flag.
    pub(super) fn value(&self, key: &str) -> Option<&'a str> {
        self.values.get(key).copied().flatten()
    }

    /// `None` when `key` is absent, `Some(None)` when it is a flag.
    pub(super) fn entry(&self, key: &str) -> Option<Option<&'a str>> {
        self.values.get(key).copied()
    }

    /// Parameter and flag keys in ascending order.
    pub(super) fn keys(&self) -> impl Iterator<Item = &'a str> + '_ {
        self.values.keys().copied()
    }
}

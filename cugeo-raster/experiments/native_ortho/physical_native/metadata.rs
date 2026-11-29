// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[allow(dead_code)]
#[allow(clippy::needless_lifetimes)]
mod parser {
    include!("../metadata_driver.rs");

    pub struct TypedDocument(Box<MetadataOwner>);
    #[derive(Clone, Copy)]
    pub struct Field<'a> {
        owner: &'a MetadataOwner,
        index: usize,
    }
    impl TypedDocument {
        pub fn parse(bytes: &[u8], kind: u32) -> super::super::Result<Self> {
            let mut output = std::ptr::null_mut();
            let status = unsafe {
                cugeo_local_metadata_parse(bytes.as_ptr(), bytes.len(), kind, &mut output)
            };
            if status != 0 {
                return Err(super::super::Error::new(
                    if status == UNSUPPORTED { 2 } else { 1 },
                    format!("metadata kind {kind}, status {status}"),
                ));
            }
            Ok(Self(unsafe { Box::from_raw(output) }))
        }
        pub fn root(&self) -> Field<'_> {
            Field {
                owner: &self.0,
                index: 0,
            }
        }
    }
    impl<'a> Field<'a> {
        fn entry(self) -> &'a Entry {
            &self.owner.entries[self.index]
        }
        pub fn get(self, name: &str) -> super::super::Result<Self> {
            self.entry()
                .children
                .iter()
                .copied()
                .find(|&i| self.owner.entries[i].name == name)
                .map(|index| Self {
                    owner: self.owner,
                    index,
                })
                .ok_or_else(|| super::super::Error::invalid(format!("missing typed field {name}")))
        }
        pub fn list(self) -> super::super::Result<Vec<Self>> {
            if !matches!(self.entry().value, Value::List(_)) {
                return Err(super::super::Error::invalid("expected typed list"));
            }
            Ok(self
                .entry()
                .children
                .iter()
                .map(|&index| Self {
                    owner: self.owner,
                    index,
                })
                .collect())
        }
        pub fn text(self) -> super::super::Result<&'a str> {
            match &self.entry().value {
                Value::Text(s) => Ok(s),
                _ => Err(super::super::Error::invalid("expected typed text")),
            }
        }
        pub fn integer(self) -> super::super::Result<i64> {
            match self.entry().value {
                Value::Integer(v) => Ok(v),
                _ => Err(super::super::Error::invalid("expected typed integer")),
            }
        }
        pub fn real(self) -> super::super::Result<f64> {
            match self.entry().value {
                Value::Real(v) => Ok(v),
                _ => Err(super::super::Error::invalid("expected typed real")),
            }
        }
        pub fn reals(self) -> super::super::Result<&'a [f64]> {
            match &self.entry().value {
                Value::Reals(v) => Ok(v),
                _ => Err(super::super::Error::invalid("expected binary real buffer")),
            }
        }
        pub fn integers(self) -> super::super::Result<&'a [i64]> {
            match &self.entry().value {
                Value::Integers(v) => Ok(v),
                _ => Err(super::super::Error::invalid(
                    "expected binary integer buffer",
                )),
            }
        }
        pub fn absent(self) -> bool {
            matches!(self.entry().value, Value::Null)
        }
    }
}
pub use parser::{Field, TypedDocument as Document};

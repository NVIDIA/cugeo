// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum ErrorKind {
    InvalidInput = 1,
    Capacity = 2,
    Unsupported = 5,
}

#[derive(Clone, Debug)]
pub struct Error {
    pub kind: ErrorKind,
    pub message: String,
}

impl Error {
    pub(crate) fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }
    pub(crate) fn input(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::InvalidInput, message)
    }
    pub(crate) fn capacity(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Capacity, message)
    }
    pub(crate) fn io(error: std::io::Error) -> Self {
        Self::input(format!("WKB stream: {error}"))
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.kind as i32, self.message)
    }
}
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;

pub(crate) fn reserve<T>(buffer: &mut Vec<T>, additional: usize) -> Result<()> {
    buffer
        .try_reserve(additional)
        .map_err(|e| Error::capacity(e.to_string()))
}
pub(crate) fn push<T>(buffer: &mut Vec<T>, value: T) -> Result<()> {
    reserve(buffer, 1)?;
    buffer.push(value);
    Ok(())
}

/// The value of `body`, or the text of its panic: the payload's `&str` or
/// `String`, else "non-text panic payload". No panic leaves this function, including from a panicking payload destructor.
///
/// # Errors
/// Returns the caught panic text if `body` unwinds.
pub fn contain_panic<T>(body: impl FnOnce() -> T) -> std::result::Result<T, String> {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    catch_unwind(AssertUnwindSafe(body)).map_err(|payload| {
        let cause = payload
            .downcast_ref::<&str>()
            .map(|cause| (*cause).to_owned())
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "non-text panic payload".to_owned());
        if let Err(secondary) = catch_unwind(AssertUnwindSafe(|| drop(payload))) {
            std::mem::forget(secondary);
        }
        cause
    })
}

/// A panic payload whose own drop panics.
#[cfg(test)]
pub(crate) struct PanicsWhenDropped;

#[cfg(test)]
impl Drop for PanicsWhenDropped {
    fn drop(&mut self) {
        panic!("the test panic payload's drop panicked");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_contained_panic_returns_its_text() {
        assert_eq!(contain_panic(|| 7), Ok(7));
        assert_eq!(
            contain_panic(|| panic!("static text")),
            Err::<(), _>("static text".to_owned())
        );
        assert_eq!(
            contain_panic(|| panic!("formatted {}", 7)),
            Err::<(), _>("formatted 7".to_owned())
        );
    }

    #[test]
    fn a_payload_whose_drop_panics_is_contained() {
        assert_eq!(
            contain_panic(|| std::panic::panic_any(PanicsWhenDropped)),
            Err::<(), _>("non-text panic payload".to_owned())
        );
    }
}

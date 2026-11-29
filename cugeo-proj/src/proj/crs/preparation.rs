// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::{Error, Result};
use serde::de::{DeserializeOwned, DeserializeSeed, MapAccess, SeqAccess, Visitor};
use std::cell::Cell;
use std::fmt;
use std::mem::size_of;

mod json;
mod storage;
pub(crate) use storage::{
    arc_control_bytes, btree_node_bytes, hashmap_storage, heap_fields, vector, HeapStorage, Joined,
    Storage,
};

pub(crate) trait JsonSchema {
    const BUFFERED: bool = false;
    fn error_context() -> Result<usize>;
}

macro_rules! json_struct {
    ($(#[$meta:meta])* $vis:vis struct $name:ident {
        $($(#[$field_meta:meta])* $field_vis:vis $field:ident: $ty:ty,)*
    }) => {
        $(#[$meta])* $vis struct $name {
            $($(#[$field_meta])* $field_vis $field: $ty,)*
        }
        impl $crate::proj::crs::preparation::JsonSchema for $name {
            const BUFFERED: bool = false $(|| <$ty as $crate::proj::crs::preparation::JsonSchema>::BUFFERED)*;
            fn error_context() -> $crate::Result<usize> {
                let fields = [$(stringify!($field),)*].len();
                let mut bytes = concat!("struct ", stringify!($name), " with  elements").len()
                    + fields.checked_ilog10().unwrap_or(0) as usize + 1;
                $(bytes = bytes.checked_add(concat!("`", stringify!($field), "`, ").len())
                    .ok_or_else($crate::proj::crs::preparation::exhausted)?;
                  bytes = bytes.checked_add(
                      <$ty as $crate::proj::crs::preparation::JsonSchema>::error_context()?)
                    .ok_or_else($crate::proj::crs::preparation::exhausted)?;)*
                Ok(bytes)
            }
        }
    };
}
pub(crate) use json_struct;

impl JsonSchema for String {
    fn error_context() -> Result<usize> {
        Ok("a string".len())
    }
}
impl JsonSchema for serde_json::Value {
    fn error_context() -> Result<usize> {
        Ok("any valid JSON value".len())
    }
}
impl JsonSchema for serde_json::Map<String, serde_json::Value> {
    fn error_context() -> Result<usize> {
        Ok("a map".len())
    }
}

impl<T: JsonSchema> JsonSchema for Option<T> {
    const BUFFERED: bool = T::BUFFERED;
    fn error_context() -> Result<usize> {
        T::error_context()
    }
}
impl<T: JsonSchema> JsonSchema for Vec<T> {
    const BUFFERED: bool = T::BUFFERED;
    fn error_context() -> Result<usize> {
        add(T::error_context()?, "a sequence".len())
    }
}
impl<T: JsonSchema, const N: usize> JsonSchema for [T; N] {
    const BUFFERED: bool = T::BUFFERED;
    fn error_context() -> Result<usize> {
        add(
            T::error_context()?,
            add(
                "an array of length ".len(),
                N.checked_ilog10().unwrap_or(0) as usize + 1,
            )?,
        )
    }
}
impl JsonSchema for f64 {
    fn error_context() -> Result<usize> {
        Ok("f64".len())
    }
}

/// Host preparation admission for requested first-party heap storage.
/// The cap includes `retained_input_bytes` throughout preparation. Caller
/// borrowed spans, opaque PROJ/libtiff allocations and allocator overhead are
/// separate. Facts bound requested storage, rather than physical residency.
#[derive(Clone, Copy, Debug, Default)]
pub struct PreparationOptions {
    pub memory_budget_bytes: Option<usize>,
    pub retained_input_bytes: usize,
}

/// Facts of one preparation, rather than the current size of a mutable value.
/// Requested values are absent for unbounded calls. The peak includes the
/// declared retained input. Retained bounds cover the new result and newly
/// requested shared-cache controls. Shared immutable spans captured during
/// preparation have a separate external bound; aliases can overlap new
/// storage already admitted in the same preparation. Opaque PROJ allocation
/// size remains unknown. These facts give no process or allocator isolation.
#[derive(Clone, Copy, Debug, Default)]
pub struct PreparationInfo {
    pub retained_input_bytes: usize,
    pub borrowed_input_bytes: usize,
    pub external_retained_bytes: Option<usize>,
    pub requested_retained_bytes: Option<usize>,
    pub requested_peak_bytes: Option<usize>,
    pub opaque_proj_bytes: Option<usize>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum PreparationFailure<T> {
    Detail(T),
    Call(Error),
}

impl<T> From<Error> for PreparationFailure<T> {
    fn from(error: Error) -> Self {
        Self::Call(error)
    }
}

/// Requested first-party heap storage during host CRS preparation. PROJ's
/// private allocations and caller storage are not measured by these facts.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CrsMemoryInfo {
    pub retained_bytes: usize,
    pub peak_bytes: usize,
}

pub(crate) struct Preparation {
    limit: Option<usize>,
    current: Cell<usize>,
    facts: Cell<CrsMemoryInfo>,
    external: Cell<usize>,
    persistent: Cell<usize>,
    diagnostics: Cell<usize>,
}

impl Preparation {
    pub(crate) fn options(options: Option<PreparationOptions>) -> Result<Self> {
        let options = options.unwrap_or_default();
        Self::new(options.memory_budget_bytes, options.retained_input_bytes)
    }

    pub(crate) fn info(&self, retained_input: usize, borrowed_input: usize) -> PreparationInfo {
        let facts = self.facts();
        PreparationInfo {
            retained_input_bytes: retained_input,
            borrowed_input_bytes: borrowed_input,
            external_retained_bytes: self
                .limited()
                .then(|| self.external.get())
                .filter(|bytes| *bytes != 0),
            requested_retained_bytes: self
                .limited()
                .then(|| facts.retained_bytes - retained_input),
            requested_peak_bytes: self.limited().then_some(facts.peak_bytes),
            opaque_proj_bytes: None,
        }
    }
    pub(crate) fn limited(&self) -> bool {
        self.limit.is_some()
    }

    pub(crate) fn fits(&self, bytes: usize) -> bool {
        self.current
            .get()
            .checked_add(bytes)
            .is_some_and(|total| self.limit.is_none_or(|limit| total <= limit))
    }
    pub(crate) fn new(limit: Option<usize>, retained: usize) -> Result<Self> {
        let value = Self {
            limit,
            current: Cell::new(0),
            facts: Cell::new(CrsMemoryInfo::default()),
            external: Cell::new(0),
            persistent: Cell::new(0),
            diagnostics: Cell::new(0),
        };
        value.retain(retained)?;
        Ok(value)
    }

    pub(crate) fn check(&self, transient: usize) -> Result<()> {
        let peak = self
            .current
            .get()
            .checked_add(transient)
            .ok_or_else(exhausted)?;
        let mut facts = self.facts.get();
        facts.peak_bytes = facts.peak_bytes.max(peak);
        self.facts.set(facts);
        if self.limit.is_some_and(|limit| peak > limit) {
            return Err(exhausted());
        }
        Ok(())
    }

    pub(crate) fn retain(&self, bytes: usize) -> Result<()> {
        self.check(bytes)?;
        self.set_current(self.current.get() + bytes);
        Ok(())
    }

    pub(crate) fn external(&self, bytes: usize) -> Result<()> {
        self.external.set(add(self.external.get(), bytes)?);
        Ok(())
    }

    pub(crate) fn persist(&self, already_admitted: usize) -> Result<()> {
        self.persistent
            .set(add(self.persistent.get(), already_admitted)?);
        Ok(())
    }

    pub(crate) fn release(&self, bytes: usize) {
        self.set_current(self.current.get() - bytes);
    }

    fn set_current(&self, bytes: usize) {
        self.current.set(bytes);
        let mut facts = self.facts.get();
        facts.retained_bytes = bytes;
        self.facts.set(facts);
    }

    pub(crate) fn facts(&self) -> CrsMemoryInfo {
        self.facts.get()
    }

    pub(crate) fn reserve(&self, bytes: usize) -> Result<Storage<'_>> {
        self.retain(bytes)?;
        Ok(Storage::new(self, bytes))
    }

    pub(crate) fn diagnostic_workspace(&self, bytes: usize) -> Result<DiagnosticWorkspace<'_>> {
        let reservation = self.reserve(bytes)?;
        self.diagnostics.set(add(self.diagnostics.get(), bytes)?);
        Ok(DiagnosticWorkspace {
            preparation: self,
            _reservation: reservation,
            bytes,
        })
    }

    pub(crate) fn string(&self, text: &str) -> Result<String> {
        self.retain(text.len())?;
        let mut value = String::new();
        value
            .try_reserve_exact(text.len())
            .map_err(|_| exhausted())?;
        value.push_str(text);
        Ok(value)
    }

    pub(crate) fn c_string(
        &self,
        bytes: impl AsRef<[u8]>,
        role: &str,
    ) -> Result<std::ffi::CString> {
        let bytes = bytes.as_ref();
        if bytes.contains(&0) {
            return Err(self.error(Error::InvalidArgument, format_args!("{role} contains NUL")));
        }
        let mut value = self.vector(add(bytes.len(), 1)?)?;
        value.extend_from_slice(bytes);
        value.push(0);
        std::ffi::CString::from_vec_with_nul(value)
            .map_err(|_| self.error(Error::InvalidArgument, format_args!("{role} contains NUL")))
    }

    pub(crate) fn path(&self, path: &std::path::Path) -> Result<std::path::PathBuf> {
        self.retain(path.as_os_str().len())?;
        Ok(path.to_path_buf())
    }

    /// Copy PROJ's nullable text using the same replacement characters as
    /// CStr::to_string_lossy, reserving the exact UTF-8 output before growth.
    pub(crate) unsafe fn c_text(&self, pointer: *const std::ffi::c_char) -> Result<String> {
        if pointer.is_null() {
            return Ok(String::new());
        }
        let bytes = std::ffi::CStr::from_ptr(pointer).to_bytes();
        self.utf8_text(bytes)
    }

    pub(crate) fn utf8_text(&self, bytes: &[u8]) -> Result<String> {
        let length = bytes.utf8_chunks().try_fold(0usize, |n, chunk| {
            add(
                add(n, chunk.valid().len())?,
                usize::from(!chunk.invalid().is_empty()) * 3,
            )
        })?;
        self.retain(length)?;
        let mut value = String::new();
        value.try_reserve_exact(length).map_err(|_| exhausted())?;
        for chunk in bytes.utf8_chunks() {
            value.push_str(chunk.valid());
            if !chunk.invalid().is_empty() {
                value.push('\u{fffd}');
            }
        }
        Ok(value)
    }

    pub(crate) fn cloned<T: Clone + HeapStorage>(&self, value: &T) -> Result<T> {
        self.retain(value.clone_bytes()?)?;
        Ok(value.clone())
    }

    pub(crate) fn boxed<T>(&self, value: T) -> Result<Box<T>> {
        self.retain(size_of::<T>())?;
        Ok(Box::new(value))
    }

    pub(crate) fn arc<T>(&self, value: T) -> Result<std::sync::Arc<T>> {
        self.retain(storage::arc_control_bytes::<T>()?)?;
        Ok(std::sync::Arc::new(value))
    }

    pub(crate) fn vector<T>(&self, capacity: usize) -> Result<Vec<T>> {
        self.retain(product(capacity, size_of::<T>())?)?;
        storage::vector(capacity)
    }

    pub(crate) fn collect<T>(&self, values: impl IntoIterator<Item = T>) -> Result<Vec<T>> {
        let values = values.into_iter();
        let mut output = self.vector(values.size_hint().0)?;
        for value in values {
            self.push(&mut output, value)?;
        }
        Ok(output)
    }

    pub(crate) fn try_collect<T, E: From<Error>>(
        &self,
        values: impl IntoIterator<Item = std::result::Result<T, E>>,
    ) -> std::result::Result<Vec<T>, E> {
        let values = values.into_iter();
        let mut output = self.vector(values.size_hint().0).map_err(E::from)?;
        for value in values {
            self.push(&mut output, value?).map_err(E::from)?;
        }
        Ok(output)
    }

    pub(crate) fn to_vec<T: Clone + HeapStorage>(&self, values: &[T]) -> Result<Vec<T>> {
        let bytes = values
            .iter()
            .try_fold(product(values.len(), size_of::<T>())?, |bytes, value| {
                add(bytes, value.clone_bytes()?)
            })?;
        self.retain(bytes)?;
        Ok(values.to_vec())
    }

    pub(crate) fn workers<T: HeapStorage>(
        &self,
        first: T,
        maximum: usize,
        clone: impl Fn(&T, &Self) -> Result<T>,
    ) -> Result<(Vec<T>, usize)> {
        let mut count = if self.limited() { maximum } else { 1 };
        let bytes = |count: usize| -> Result<usize> {
            add(
                product(count, size_of::<T>())?,
                product(count - 1, first.clone_bytes()?)?,
            )
        };
        while count > 1 && !bytes(count).is_ok_and(|bytes| self.fits(bytes)) {
            count -= 1;
        }
        let mut workers = self.vector(count)?;
        workers.push(first);
        for _ in 1..count {
            let next = clone(&workers[0], self)?;
            workers.push(next);
        }
        Ok((workers, if self.limited() { count } else { maximum }))
    }

    pub(crate) fn append(&self, value: &mut String, text: &str) -> Result<()> {
        let length = add(value.len(), text.len())?;
        if length > value.capacity() {
            let old = value.capacity();
            let capacity = length.max(product(old, 2)?);
            self.check(capacity)?;
            value
                .try_reserve_exact(capacity - value.len())
                .map_err(|_| exhausted())?;
            self.release(old);
            self.retain(capacity)?;
        }
        value.push_str(text);
        Ok(())
    }

    pub(crate) fn replace<T: HeapStorage>(&self, target: &mut T, value: T) -> Result<()> {
        let previous = std::mem::replace(target, value);
        let bytes = previous.heap_bytes()?;
        drop(previous);
        self.release(bytes);
        Ok(())
    }

    pub(crate) fn discard<T: HeapStorage>(&self, value: T) -> Result<()> {
        let bytes = value.heap_bytes()?;
        drop(value);
        self.release(bytes);
        Ok(())
    }

    pub(crate) fn set_insert<T: Ord>(
        &self,
        values: &mut std::collections::BTreeSet<T>,
        value: T,
    ) -> Result<()> {
        if !values.contains(&value) {
            self.retain(btree_node_bytes::<T, ()>())?;
            values.insert(value);
        }
        Ok(())
    }

    pub(crate) fn push<T>(&self, values: &mut Vec<T>, value: T) -> Result<()> {
        if size_of::<T>() != 0 && values.len() == values.capacity() {
            let old = product(values.capacity(), size_of::<T>())?;
            let capacity = values.len().checked_add(1).ok_or_else(exhausted)?;
            let capacity = capacity.max(values.capacity().checked_mul(2).ok_or_else(exhausted)?);
            let bytes = product(capacity, size_of::<T>())?;
            self.check(bytes)?;
            values
                .try_reserve_exact(capacity - values.len())
                .map_err(|_| exhausted())?;
            self.release(old);
            self.retain(bytes)?;
        }
        values.push(value);
        Ok(())
    }

    pub(crate) fn extend<T>(&self, target: &mut Vec<T>, source: Vec<T>) -> Result<()> {
        let storage = product(source.capacity(), size_of::<T>())?;
        for value in source {
            self.push(target, value)?;
        }
        self.release(storage);
        Ok(())
    }

    pub(crate) fn extend_slice<T: Copy>(&self, target: &mut Vec<T>, source: &[T]) -> Result<()> {
        let length = add(target.len(), source.len())?;
        if length > target.capacity() && size_of::<T>() != 0 {
            let old = product(target.capacity(), size_of::<T>())?;
            let capacity = length.max(product(target.capacity(), 2)?);
            let bytes = product(capacity, size_of::<T>())?;
            self.check(bytes)?;
            target
                .try_reserve_exact(capacity - target.len())
                .map_err(|_| exhausted())?;
            self.release(old);
            self.retain(bytes)?;
        }
        target.extend_from_slice(source);
        Ok(())
    }

    pub(crate) fn replaced(&self, text: &str, from: &str, to: &str) -> Result<String> {
        let count = text.matches(from).count();
        let removed = product(count, from.len())?;
        let length = add(text.len() - removed, product(count, to.len())?)?;
        self.retain(length)?;
        let mut output = String::new();
        output.try_reserve_exact(length).map_err(|_| exhausted())?;
        let mut pieces = text.split(from);
        output.push_str(pieces.next().unwrap_or_default());
        for piece in pieces {
            output.push_str(to);
            output.push_str(piece);
        }
        Ok(output)
    }

    pub(crate) fn format(&self, arguments: fmt::Arguments<'_>) -> Result<String> {
        struct Length(usize);
        impl fmt::Write for Length {
            fn write_str(&mut self, value: &str) -> fmt::Result {
                self.0 = self.0.checked_add(value.len()).ok_or(fmt::Error)?;
                Ok(())
            }
        }
        let mut length = Length(0);
        fmt::write(&mut length, arguments).map_err(|_| exhausted())?;
        self.retain(length.0)?;
        let mut value = String::new();
        value.try_reserve_exact(length.0).map_err(|_| exhausted())?;
        fmt::write(&mut value, arguments).map_err(|_| exhausted())?;
        Ok(value)
    }

    pub(crate) fn array<const N: usize>(
        &self,
        values: [serde_json::Value; N],
    ) -> Result<serde_json::Value> {
        self.retain(product(N, size_of::<serde_json::Value>())?)?;
        Ok(serde_json::Value::Array(Vec::from(values)))
    }

    pub(crate) fn object<const N: usize>(
        &self,
        fields: [(&str, serde_json::Value); N],
    ) -> Result<serde_json::Value> {
        let mut object = serde_json::Map::new();
        for (key, value) in fields {
            self.retain(storage::json_node_bytes())?;
            object.insert(self.string(key)?, value);
        }
        Ok(serde_json::Value::Object(object))
    }

    pub(crate) fn insert(
        &self,
        object: &mut serde_json::Map<String, serde_json::Value>,
        key: &str,
        value: serde_json::Value,
    ) -> Result<()> {
        let new_key = !object.contains_key(key);
        if new_key {
            self.retain(storage::json_node_bytes())?;
        }
        let old = object.insert(self.string(key)?, value);
        if !new_key {
            self.release(key.len());
        }
        if let Some(old) = old {
            let bytes = old.heap_bytes()?;
            drop(old);
            self.release(bytes);
        }
        Ok(())
    }

    pub(crate) fn text(&self, text: &str) -> Result<serde_json::Value> {
        self.string(text).map(serde_json::Value::String)
    }

    pub(crate) fn value<T: serde::Serialize + ?Sized>(
        &self,
        value: &T,
    ) -> Result<serde_json::Value> {
        let mut shape = Shape::default();
        value
            .serialize(json::Sizer::new(&mut shape))
            .map_err(|error| error.0)?;
        self.retain(shape.owned)?;
        serde_json::to_value(value).map_err(|error| {
            Error::InvalidArgument(crate::error::diagnostic(format_args!(
                "JSON value: {error}"
            )))
        })
    }

    pub(crate) fn json_bytes<T: serde::Serialize>(&self, value: &T) -> Result<Vec<u8>> {
        let length = super::json_length(value, false)?;
        let mut bytes = self.vector(length)?;
        serde_json::to_writer(&mut bytes, value).map_err(|error| {
            self.error(Error::InvalidArgument, format_args!("JSON output: {error}"))
        })?;
        Ok(bytes)
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn json_string<T: serde::Serialize>(
        &self,
        value: &T,
        pretty: bool,
    ) -> Result<String> {
        let length = super::json_length(value, pretty)?;
        let mut bytes = self.vector(length)?;
        let result = if pretty {
            serde_json::to_writer_pretty(&mut bytes, value)
        } else {
            serde_json::to_writer(&mut bytes, value)
        };
        result.map_err(|error| {
            self.error(Error::InvalidArgument, format_args!("JSON output: {error}"))
        })?;
        // JSON serialization writes UTF-8; ownership conversion allocates nothing.
        Ok(unsafe { String::from_utf8_unchecked(bytes) })
    }

    pub(crate) fn error(&self, class: fn(String) -> Error, arguments: fmt::Arguments<'_>) -> Error {
        match self.format(arguments) {
            Ok(text) => class(text),
            Err(error) => error,
        }
    }

    /// Run one owner while its input stays retained; discard dead temporary
    /// charges when only the returned value remains. Every growth in the owner
    /// must already have been admitted before this reconciliation.
    pub(crate) fn scoped<T: HeapStorage>(
        &self,
        operation: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        self.scoped_with(operation, HeapStorage::heap_bytes)
    }

    pub(crate) fn scoped_with<T>(
        &self,
        operation: impl FnOnce() -> Result<T>,
        storage: impl FnOnce(&T) -> Result<usize>,
    ) -> Result<T> {
        let before = self.current.get();
        self.scoped_from(before, operation, storage)
    }

    pub(crate) fn consuming<I: HeapStorage, T: HeapStorage>(
        &self,
        input: I,
        operation: impl FnOnce(I) -> Result<T>,
    ) -> Result<T> {
        let before = self
            .current
            .get()
            .checked_sub(input.heap_bytes()?)
            .ok_or_else(exhausted)?;
        self.scoped_from(before, || operation(input), HeapStorage::heap_bytes)
    }

    fn scoped_from<T>(
        &self,
        before: usize,
        operation: impl FnOnce() -> Result<T>,
        storage: impl FnOnce(&T) -> Result<usize>,
    ) -> Result<T> {
        let persistent = self.persistent.get();
        let result = operation();
        let persistent = self.persistent.get() - persistent;
        let retained = match &result {
            Ok(value) => add(add(before, storage(value)?)?, persistent)?,
            Err(error) => add(
                add(
                    before,
                    error.heap_bytes()?.saturating_sub(self.diagnostics.get()),
                )?,
                persistent,
            )?,
        };
        if retained > self.current.get() {
            return Err(Error::Io("unadmitted preparation storage".into()));
        }
        self.set_current(retained);
        result
    }
}

pub(crate) struct DiagnosticWorkspace<'a> {
    preparation: &'a Preparation,
    _reservation: Storage<'a>,
    bytes: usize,
}

impl Drop for DiagnosticWorkspace<'_> {
    fn drop(&mut self) {
        self.preparation
            .diagnostics
            .set(self.preparation.diagnostics.get() - self.bytes);
    }
}

pub(crate) fn exhausted() -> Error {
    Error::ResourceLimit(String::new())
}

pub(crate) fn add(left: usize, right: usize) -> Result<usize> {
    left.checked_add(right).ok_or_else(exhausted)
}

pub(crate) fn product(left: usize, right: usize) -> Result<usize> {
    left.checked_mul(right).ok_or_else(exhausted)
}

fn vector_storage(length: usize, item: usize, minimum: usize) -> Result<usize> {
    // At a growth request of n elements, the old capacity is below n and
    // the replacement is at most 2n. Bulk appends need not yield powers of two.
    product(product(length.max(minimum), 3)?, item)
}

#[derive(Default)]
struct Shape {
    owned: usize,
    overflow: bool,
    sequence_item_bytes: usize,
}

impl Shape {
    fn charge<E: serde::de::Error>(&mut self, bytes: Result<usize>) -> std::result::Result<(), E> {
        match bytes.and_then(|bytes| add(self.owned, bytes)) {
            Ok(value) => {
                self.owned = value;
                Ok(())
            }
            Err(_) => {
                self.overflow = true;
                Err(E::custom("JSON requested storage overflows"))
            }
        }
    }
}

struct ShapeSeed<'a>(&'a mut Shape);

impl<'de> DeserializeSeed<'de> for ShapeSeed<'_> {
    type Value = ();

    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        input: D,
    ) -> std::result::Result<(), D::Error> {
        input.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for ShapeSeed<'_> {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON value")
    }
    fn visit_bool<E: serde::de::Error>(self, _: bool) -> std::result::Result<(), E> {
        Ok(())
    }
    fn visit_i64<E: serde::de::Error>(self, _: i64) -> std::result::Result<(), E> {
        Ok(())
    }
    fn visit_u64<E: serde::de::Error>(self, _: u64) -> std::result::Result<(), E> {
        Ok(())
    }
    fn visit_f64<E: serde::de::Error>(self, _: f64) -> std::result::Result<(), E> {
        Ok(())
    }
    fn visit_unit<E: serde::de::Error>(self) -> std::result::Result<(), E> {
        Ok(())
    }
    fn visit_str<E: serde::de::Error>(self, value: &str) -> std::result::Result<(), E> {
        self.0.charge(Ok(value.len()))
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut items: A) -> std::result::Result<(), A::Error> {
        let mut count = 0usize;
        while items.next_element_seed(ShapeSeed(self.0))?.is_some() {
            count = count
                .checked_add(1)
                .ok_or_else(|| serde::de::Error::custom("JSON extent overflow"))?;
        }
        if count != 0 {
            self.0
                .charge(vector_storage(count, self.0.sequence_item_bytes, 4))?;
        }
        Ok(())
    }
    fn visit_map<A: MapAccess<'de>>(self, mut items: A) -> std::result::Result<(), A::Error> {
        while items.next_key_seed(ShapeSeed(self.0))?.is_some() {
            items.next_value_seed(ShapeSeed(self.0))?;
            // std's B-tree has eleven key/value slots and twelve edges per
            // node. Charging one full internal node per pair also covers
            // partially filled nodes and duplicate-key replacement overlap.
            let node = storage::json_node_bytes();
            self.0.charge(Ok(node))?;
        }
        Ok(())
    }
}

pub(crate) fn parse_json<T: DeserializeOwned + JsonSchema>(
    text: &str,
    role: &str,
    budget: &Preparation,
) -> Result<(T, usize)> {
    let scratch = vector_storage(text.len(), 1, 8)?;
    // serde_json owns a boxed error frame and may replace it while attaching
    // a position. Its largest code payload is a boxed string or io::Error.
    let error_frames = product(
        2,
        size_of::<(usize, usize, usize, Box<str>)>().max(size_of::<(
            usize,
            usize,
            usize,
            std::io::Error,
        )>()),
    )?;
    let diagnostic = crate::error::DIAGNOSTIC_BYTES;
    budget.check(add(scratch, add(error_frames, diagnostic)?)?)?;
    let mut shape = Shape {
        // An internally tagged enum buffers a Content sequence while its
        // destination is built. Content's largest payload is a Vec, with one
        // discriminant; Value has at least the same size and alignment.
        sequence_item_bytes: product(
            size_of::<serde_json::Value>(),
            if T::BUFFERED { 2 } else { 1 },
        )?,
        ..Shape::default()
    };
    let mut decoder = serde_json::Deserializer::from_str(text);
    ShapeSeed(&mut shape)
        .deserialize(&mut decoder)
        .and_then(|()| decoder.end())
        .map_err(|error| {
            if shape.overflow {
                return exhausted();
            }
            if let Err(error) = budget.retain(diagnostic) {
                return error;
            }
            Error::InvalidArgument(crate::error::diagnostic(format_args!("{role}: {error}")))
        })?;
    drop(decoder);
    struct Length(usize);
    impl fmt::Write for Length {
        fn write_str(&mut self, text: &str) -> fmt::Result {
            self.0 = self.0.checked_add(text.len()).ok_or(fmt::Error)?;
            Ok(())
        }
    }
    let mut debug = Length(0);
    fmt::write(&mut debug, format_args!("{text:?}")).map_err(|_| exhausted())?;
    // A typed Serde error formats at most the input's unexpected text, the
    // schema's expected names, and one of these fixed error contexts. Bounding
    // the complete input's Debug text covers escaped decoded strings too.
    let context = concat!(
        "invalid type: , expected ",
        "invalid value: , expected ",
        "invalid length , expected ",
        "missing field ``",
        "duplicate field ``",
        "unknown field ``, expected one of ",
        "unknown variant ``, expected one of ",
        "boolean `false`",
        "integer ``",
        "floating point ``",
        "string ",
        "unit value",
        "Option value",
        "newtype struct",
        "enum",
        "unit variant",
        "newtype variant",
        "tuple variant",
        "struct variant",
        "sequence",
        "map",
        " at line  column ",
        "JSON requested storage overflows",
        "JSON extent overflow"
    )
    .len();
    let digits = usize::MAX.ilog10() as usize + 1;
    let mut float = Length(0);
    // Binary64's smallest spacing needs at most 324 decimal fractional
    // digits. The smallest negative subnormal bounds default Display width;
    // Serde may additionally append `.0` to an integral float.
    fmt::write(&mut float, format_args!("{}", -f64::from_bits(1))).map_err(|_| exhausted())?;
    let message = add(
        add(float.0, 2)?,
        add(
            add(debug.0, T::error_context()?)?,
            add(context, product(digits, 3)?)?,
        )?,
    )?;
    let errors = add(
        vector_storage(message, 1, 8)?,
        add(error_frames, diagnostic)?,
    )?;
    budget.check(add(add(scratch, shape.owned)?, errors)?)?;
    let value = serde_json::from_str(text).map_err(|error| {
        if let Err(error) = budget.retain(diagnostic) {
            return error;
        }
        Error::InvalidArgument(crate::error::diagnostic(format_args!("{role}: {error}")))
    })?;
    budget.retain(shape.owned)?;
    Ok((value, shape.owned))
}

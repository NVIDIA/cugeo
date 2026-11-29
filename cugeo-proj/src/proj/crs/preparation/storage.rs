// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::exhausted;
use super::{add, product, Preparation};
use crate::Result;
use std::mem::size_of;

pub(crate) fn vector<T>(capacity: usize) -> Result<Vec<T>> {
    let mut value = Vec::new();
    value
        .try_reserve_exact(capacity)
        .map_err(|_| super::exhausted())?;
    Ok(value)
}

pub(crate) struct Storage<'a> {
    preparation: &'a Preparation,
    bytes: usize,
}

impl<'a> Storage<'a> {
    pub(super) fn new(preparation: &'a Preparation, bytes: usize) -> Self {
        Self { preparation, bytes }
    }
    pub(crate) fn grow(&mut self, bytes: usize) -> Result<()> {
        let total = add(self.bytes, bytes)?;
        self.preparation.retain(bytes)?;
        self.bytes = total;
        Ok(())
    }
    pub(crate) fn finish(mut self, retained: usize) -> Result<()> {
        if retained > self.bytes {
            return Err(crate::Error::ResourceLimit(
                "retained preparation exceeds its admitted workspace".into(),
            ));
        }
        self.preparation.release(self.bytes - retained);
        self.bytes = 0;
        Ok(())
    }

    pub(crate) fn preparation(&self) -> &'a Preparation {
        self.preparation
    }
}

impl Drop for Storage<'_> {
    fn drop(&mut self) {
        self.preparation.release(self.bytes);
    }
}

/// Requested owned heap capacity, excluding borrowed spans and opaque foreign
/// objects. Clone storage uses the clone algorithm's capacity, not spare
/// capacity in its input.
pub(crate) trait HeapStorage {
    fn heap_bytes(&self) -> Result<usize>;
    fn clone_bytes(&self) -> Result<usize> {
        self.heap_bytes()
    }
}

pub(crate) fn arc_control_bytes<T>() -> Result<usize> {
    std::alloc::Layout::new::<[std::sync::atomic::AtomicUsize; 2]>()
        .extend(std::alloc::Layout::new::<T>())
        .map(|(layout, _)| layout.pad_to_align().size())
        .map_err(|_| super::exhausted())
}

impl<T: HeapStorage> HeapStorage for Box<T> {
    fn heap_bytes(&self) -> Result<usize> {
        add(size_of::<T>(), self.as_ref().heap_bytes()?)
    }
    fn clone_bytes(&self) -> Result<usize> {
        add(size_of::<T>(), self.as_ref().clone_bytes()?)
    }
}

impl<T: HeapStorage> HeapStorage for std::sync::Arc<T> {
    fn heap_bytes(&self) -> Result<usize> {
        add(arc_control_bytes::<T>()?, self.as_ref().heap_bytes()?)
    }
    fn clone_bytes(&self) -> Result<usize> {
        Ok(0)
    }
}

impl<T: ?Sized> HeapStorage for &T {
    fn heap_bytes(&self) -> Result<usize> {
        Ok(0)
    }
}

impl<A: HeapStorage, B: HeapStorage> HeapStorage for (A, B) {
    fn heap_bytes(&self) -> Result<usize> {
        add(self.0.heap_bytes()?, self.1.heap_bytes()?)
    }
    fn clone_bytes(&self) -> Result<usize> {
        add(self.0.clone_bytes()?, self.1.clone_bytes()?)
    }
}

impl HeapStorage for std::path::PathBuf {
    fn heap_bytes(&self) -> Result<usize> {
        Ok(self.capacity())
    }
    fn clone_bytes(&self) -> Result<usize> {
        Ok(self.as_os_str().len())
    }
}

impl HeapStorage for crate::Error {
    fn heap_bytes(&self) -> Result<usize> {
        match self {
            Self::InvalidArgument(text)
            | Self::InvalidCrs(text)
            | Self::Unsupported(text)
            | Self::MissingResource(text)
            | Self::ProjVersionRequired(text)
            | Self::Proj(text)
            | Self::Buffer(text)
            | Self::CudaUnavailable(text)
            | Self::Cuda(text)
            | Self::Capture(text)
            | Self::OutOfMemory(text)
            | Self::ResourceLimit(text)
            | Self::Io(text) => text.heap_bytes(),
            Self::Busy => Ok(0),
        }
    }
    fn clone_bytes(&self) -> Result<usize> {
        match self {
            Self::InvalidArgument(text)
            | Self::InvalidCrs(text)
            | Self::Unsupported(text)
            | Self::MissingResource(text)
            | Self::ProjVersionRequired(text)
            | Self::Proj(text)
            | Self::Buffer(text)
            | Self::CudaUnavailable(text)
            | Self::Cuda(text)
            | Self::Capture(text)
            | Self::OutOfMemory(text)
            | Self::ResourceLimit(text)
            | Self::Io(text) => text.clone_bytes(),
            Self::Busy => Ok(0),
        }
    }
}

pub(crate) struct Joined<'a, T>(pub &'a [T], pub &'a str);

impl<T: std::fmt::Display> std::fmt::Display for Joined<'_, T> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (index, value) in self.0.iter().enumerate() {
            if index != 0 {
                formatter.write_str(self.1)?;
            }
            write!(formatter, "{value}")?;
        }
        Ok(())
    }
}

macro_rules! heap_fields {
    ($owner:ty => $($field:tt),* $(,)?) => {
        impl $crate::proj::crs::preparation::HeapStorage for $owner {
            fn heap_bytes(&self) -> $crate::Result<usize> {
                let total = 0usize;
                $(let total = total.checked_add($crate::proj::crs::preparation::HeapStorage::heap_bytes(&self.$field)?).ok_or_else($crate::proj::crs::preparation::exhausted)?;)*
                Ok(total)
            }
            fn clone_bytes(&self) -> $crate::Result<usize> {
                let total = 0usize;
                $(let total = total.checked_add($crate::proj::crs::preparation::HeapStorage::clone_bytes(&self.$field)?).ok_or_else($crate::proj::crs::preparation::exhausted)?;)*
                Ok(total)
            }
        }
    };
}
pub(crate) use heap_fields;

impl HeapStorage for String {
    fn heap_bytes(&self) -> Result<usize> {
        Ok(self.capacity())
    }
    fn clone_bytes(&self) -> Result<usize> {
        Ok(self.len())
    }
}

impl<T: HeapStorage> HeapStorage for Vec<T> {
    fn heap_bytes(&self) -> Result<usize> {
        self.iter()
            .try_fold(product(self.capacity(), size_of::<T>())?, |n, value| {
                add(n, value.heap_bytes()?)
            })
    }
    fn clone_bytes(&self) -> Result<usize> {
        self.iter()
            .try_fold(product(self.len(), size_of::<T>())?, |n, value| {
                add(n, value.clone_bytes()?)
            })
    }
}

impl<T: HeapStorage> HeapStorage for std::collections::BTreeSet<T> {
    fn heap_bytes(&self) -> Result<usize> {
        self.iter().try_fold(
            product(self.len(), btree_node_bytes::<T, ()>())?,
            |bytes, value| add(bytes, value.heap_bytes()?),
        )
    }
    fn clone_bytes(&self) -> Result<usize> {
        self.iter().try_fold(
            product(self.len(), btree_node_bytes::<T, ()>())?,
            |bytes, value| add(bytes, value.clone_bytes()?),
        )
    }
}

impl<T: HeapStorage> HeapStorage for Option<T> {
    fn heap_bytes(&self) -> Result<usize> {
        self.as_ref().map_or(Ok(0), HeapStorage::heap_bytes)
    }
    fn clone_bytes(&self) -> Result<usize> {
        self.as_ref().map_or(Ok(0), HeapStorage::clone_bytes)
    }
}

impl<T: HeapStorage, E: HeapStorage> HeapStorage for std::result::Result<T, E> {
    fn heap_bytes(&self) -> Result<usize> {
        match self {
            Ok(value) => value.heap_bytes(),
            Err(error) => error.heap_bytes(),
        }
    }
    fn clone_bytes(&self) -> Result<usize> {
        match self {
            Ok(value) => value.clone_bytes(),
            Err(error) => error.clone_bytes(),
        }
    }
}

macro_rules! no_heap {
    ($($value:ty),* $(,)?) => { $(impl HeapStorage for $value {
        fn heap_bytes(&self) -> Result<usize> { Ok(0) }
    })* };
}
no_heap!(
    (),
    bool,
    u8,
    i8,
    u16,
    i16,
    u32,
    i32,
    u64,
    i64,
    usize,
    isize,
    f32,
    f64
);

impl<T: HeapStorage, const N: usize> HeapStorage for [T; N] {
    fn heap_bytes(&self) -> Result<usize> {
        self.iter()
            .try_fold(0, |n, value| add(n, value.heap_bytes()?))
    }
    fn clone_bytes(&self) -> Result<usize> {
        self.iter()
            .try_fold(0, |n, value| add(n, value.clone_bytes()?))
    }
}

pub(super) fn json_node_bytes() -> usize {
    btree_node_bytes::<String, serde_json::Value>()
}

pub(crate) fn btree_node_bytes<K, V>() -> usize {
    size_of::<[(K, V); 11]>() + size_of::<[usize; 12]>() + size_of::<[usize; 4]>()
}

impl HeapStorage for serde_json::Value {
    fn heap_bytes(&self) -> Result<usize> {
        match self {
            Self::String(value) => value.heap_bytes(),
            Self::Array(values) => values.heap_bytes(),
            Self::Object(values) => values.iter().try_fold(
                product(values.len(), json_node_bytes())?,
                |n, (key, value)| add(add(n, key.heap_bytes()?)?, value.heap_bytes()?),
            ),
            _ => Ok(0),
        }
    }
    fn clone_bytes(&self) -> Result<usize> {
        match self {
            Self::String(value) => value.clone_bytes(),
            Self::Array(values) => values.clone_bytes(),
            Self::Object(values) => values.iter().try_fold(
                product(values.len(), json_node_bytes())?,
                |n, (key, value)| add(add(n, key.clone_bytes()?)?, value.clone_bytes()?),
            ),
            _ => Ok(0),
        }
    }
}

// HashMap's table keeps at least one empty bucket, a 7/8 maximum load for
// large tables, and at most sixteen trailing control bytes. Data/control
// alignment is the larger of entry alignment and the control group width.
pub(crate) fn hashmap_storage<K, V>(capacity: usize) -> Result<usize> {
    if capacity == 0 {
        return Ok(0);
    }
    let buckets = if capacity < 4 {
        4
    } else if capacity < 8 {
        8
    } else {
        capacity
            .checked_mul(8)
            .and_then(|n| n.checked_add(6))
            .map(|n| n / 7)
            .and_then(usize::checked_next_power_of_two)
            .ok_or_else(exhausted)?
    };
    let alignment = std::mem::align_of::<(K, V)>().max(16);
    let data = buckets
        .checked_mul(std::mem::size_of::<(K, V)>())
        .and_then(|n| n.checked_add(alignment - 1))
        .map(|n| n & !(alignment - 1))
        .ok_or_else(exhausted)?;
    data.checked_add(buckets)
        .and_then(|n| n.checked_add(16))
        .ok_or_else(exhausted)
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Known native payload capacities under one model cap. System allocator
//! bookkeeping, parser internals, filesystem handles and ERFA backing are
//! unobserved. Reservations precede allocation, including old/new overlap.

use crate::{interface::MemoryInfo, Error, Result};
use std::{
    cell::RefCell,
    mem::size_of,
    ops::{Deref, DerefMut},
    sync::{Arc, Mutex},
};

#[derive(Debug)]
pub struct Refusal;
fn refuse() -> ! {
    std::panic::resume_unwind(Box::new(Refusal))
}
#[derive(Debug)]
pub struct Account {
    cap: usize,
    state: Mutex<(usize, usize)>,
}
impl Account {
    pub fn new(cap: usize) -> Result<Arc<Self>> {
        if cap == 0 {
            return Err(Error::invalid("positive physical memory budget required"));
        }
        let base = size_of::<Self>() + 2 * size_of::<usize>();
        if cap < base {
            return Err(Error::new(
                8,
                "physical account storage exceeds memory budget",
            ));
        }
        Ok(Arc::new(Self {
            cap,
            state: Mutex::new((base, base)),
        }))
    }
    pub fn info(&self, external: usize) -> MemoryInfo {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        MemoryInfo {
            limit_bytes: self.cap,
            retained_bytes: state.0,
            peak_bytes: state.1,
            caller_bytes: external,
            opaque: 1,
        }
    }
    fn acquire(self: &Arc<Self>, bytes: usize, external: usize) -> Lease {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let next = state.0.checked_add(bytes);
        if next
            .and_then(|n| n.checked_add(external))
            .is_none_or(|n| n > self.cap)
        {
            drop(state);
            refuse();
        }
        state.0 = next.unwrap();
        state.1 = state.1.max(state.0);
        Lease {
            account: self.clone(),
            bytes,
        }
    }
}
#[derive(Debug)]
pub struct Lease {
    account: Arc<Account>,
    bytes: usize,
}
impl Drop for Lease {
    fn drop(&mut self) {
        self.account
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .0 -= self.bytes;
    }
}
thread_local! { static CURRENT: RefCell<Option<(Arc<Account>, usize)>> = const { RefCell::new(None) }; }
pub fn scope<T>(account: &Arc<Account>, external: usize, call: impl FnOnce() -> T) -> T {
    struct Restore(Option<(Arc<Account>, usize)>);
    impl Drop for Restore {
        fn drop(&mut self) {
            CURRENT.with(|c| *c.borrow_mut() = self.0.take());
        }
    }
    let _restore = Restore(CURRENT.with(|c| c.replace(Some((account.clone(), external)))));
    call()
}
pub fn reserve(bytes: usize) -> Lease {
    let (account, external) = CURRENT.with(|c| {
        c.borrow()
            .as_ref()
            .expect("native allocation scope")
            .clone()
    });
    account.acquire(bytes, external)
}
fn extent<T>(count: usize) -> usize {
    count
        .checked_mul(size_of::<T>())
        .filter(|n| *n <= isize::MAX as usize)
        .unwrap_or_else(|| refuse())
}

#[derive(Debug)]
pub struct Buffer<T> {
    values: std::vec::Vec<T>,
    lease: Option<Lease>,
}
impl<T> Buffer<T> {
    pub fn new() -> Self {
        Self {
            values: std::vec::Vec::new(),
            lease: None,
        }
    }
    pub fn with_capacity(count: usize) -> Self {
        let lease = reserve(extent::<T>(count));
        let mut values = std::vec::Vec::new();
        if values.try_reserve_exact(count).is_err() {
            refuse();
        }
        Self {
            values,
            lease: Some(lease),
        }
    }
    fn grow(&mut self, count: usize) {
        if count <= self.values.capacity() {
            return;
        }
        // Allocate replacement storage while the old capacity remains charged.
        let preferred = count.max(self.values.capacity().saturating_mul(2));
        let fits = CURRENT.with(|c| {
            let current = c.borrow();
            let (account, external) = current.as_ref().unwrap();
            let state = account.state.lock().unwrap_or_else(|e| e.into_inner());
            preferred
                .checked_mul(size_of::<T>())
                .and_then(|n| n.checked_add(state.0))
                .and_then(|n| n.checked_add(*external))
                .is_some_and(|n| n <= account.cap)
        });
        let mut replacement = Self::with_capacity(if fits { preferred } else { count });
        replacement.values.append(&mut self.values);
        *self = replacement;
    }
    pub fn push(&mut self, value: T) {
        self.grow(self.len().checked_add(1).unwrap_or_else(|| refuse()));
        self.values.push(value);
    }
    pub fn pop(&mut self) -> Option<T> {
        self.values.pop()
    }
    pub fn insert(&mut self, at: usize, value: T) {
        self.grow(self.len().checked_add(1).unwrap_or_else(|| refuse()));
        self.values.insert(at, value);
    }
    pub fn as_slice(&self) -> &[T] {
        &self.values
    }
    pub fn capacity(&self) -> usize {
        self.values.capacity()
    }
}
impl<T> Default for Buffer<T> {
    fn default() -> Self {
        Self::new()
    }
}
impl<T> Deref for Buffer<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.values
    }
}
impl<T> DerefMut for Buffer<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.values
    }
}
impl<T> Extend<T> for Buffer<T> {
    fn extend<I: IntoIterator<Item = T>>(&mut self, iter: I) {
        let iter = iter.into_iter();
        self.grow(
            self.len()
                .checked_add(iter.size_hint().0)
                .unwrap_or_else(|| refuse()),
        );
        for value in iter {
            self.push(value);
        }
    }
}
impl<T> FromIterator<T> for Buffer<T> {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        let iter = iter.into_iter();
        let mut result = Self::with_capacity(iter.size_hint().0);
        result.extend(iter);
        result
    }
}
impl<T: Clone> Clone for Buffer<T> {
    fn clone(&self) -> Self {
        self.iter().cloned().collect()
    }
}
pub struct IntoIter<T> {
    iter: std::vec::IntoIter<T>,
    _lease: Option<Lease>,
}
impl<T> Iterator for IntoIter<T> {
    type Item = T;
    fn next(&mut self) -> Option<T> {
        self.iter.next()
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.iter.size_hint()
    }
}
impl<T> IntoIterator for Buffer<T> {
    type Item = T;
    type IntoIter = IntoIter<T>;
    fn into_iter(self) -> Self::IntoIter {
        IntoIter {
            iter: self.values.into_iter(),
            _lease: self.lease,
        }
    }
}
impl<'a, T> IntoIterator for &'a Buffer<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}
impl<T, const N: usize> TryFrom<Buffer<T>> for [T; N] {
    type Error = Buffer<T>;
    fn try_from(value: Buffer<T>) -> std::result::Result<Self, Self::Error> {
        if value.len() != N {
            return Err(value);
        }
        let mut iter = value.into_iter();
        Ok(std::array::from_fn(|_| iter.next().unwrap()))
    }
}
impl std::io::Write for Buffer<u8> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.extend(bytes.iter().copied());
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct Text(Buffer<u8>);
impl Text {
    pub fn as_str(&self) -> &str {
        std::str::from_utf8(&self.0).unwrap()
    }
    pub fn formatted(arguments: std::fmt::Arguments<'_>) -> Self {
        let mut value = Self(Buffer::new());
        std::fmt::write(&mut value, arguments).unwrap();
        value
    }
    pub fn push_str(&mut self, text: &str) {
        self.0.extend(text.bytes());
    }
}
impl std::fmt::Write for Text {
    fn write_str(&mut self, text: &str) -> std::fmt::Result {
        self.push_str(text);
        Ok(())
    }
}
impl Deref for Text {
    type Target = str;
    fn deref(&self) -> &str {
        self.as_str()
    }
}
impl AsRef<str> for Text {
    fn as_ref(&self) -> &str {
        self
    }
}
impl std::borrow::Borrow<str> for Text {
    fn borrow(&self) -> &str {
        self
    }
}
impl From<&str> for Text {
    fn from(s: &str) -> Self {
        Self(s.bytes().collect())
    }
}
impl From<std::string::String> for Text {
    fn from(s: std::string::String) -> Self {
        s.as_str().into()
    }
}
impl std::fmt::Display for Text {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.as_str().fmt(f)
    }
}
impl PartialEq for Text {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}
impl Eq for Text {}
impl PartialOrd for Text {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Text {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.as_str().cmp(other.as_str())
    }
}
impl PartialEq<str> for Text {
    fn eq(&self, other: &str) -> bool {
        self.as_str() == other
    }
}
impl PartialEq<&str> for Text {
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}

#[derive(Debug)]
pub struct Map<K, V> {
    values: std::collections::BTreeMap<K, V>,
    leases: Buffer<Lease>,
}
impl<K: Ord, V> Map<K, V> {
    pub fn new() -> Self {
        Self {
            values: std::collections::BTreeMap::new(),
            leases: Buffer::new(),
        }
    }
    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        if !self.values.contains_key(&key) {
            let lease = reserve(size_of::<(K, V)>());
            self.leases.push(lease);
        }
        self.values.insert(key, value)
    }
    pub fn get_mut(&mut self, key: &K) -> Option<&mut V> {
        self.values.get_mut(key)
    }
}
impl<K, V> Deref for Map<K, V> {
    type Target = std::collections::BTreeMap<K, V>;
    fn deref(&self) -> &Self::Target {
        &self.values
    }
}
impl<K: Ord, V> Default for Map<K, V> {
    fn default() -> Self {
        Self::new()
    }
}
impl<K: Ord + Clone, V: Clone> Clone for Map<K, V> {
    fn clone(&self) -> Self {
        self.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
    }
}
impl<K: Ord, V> FromIterator<(K, V)> for Map<K, V> {
    fn from_iter<I: IntoIterator<Item = (K, V)>>(iter: I) -> Self {
        let mut result = Self::new();
        for (k, v) in iter {
            result.insert(k, v);
        }
        result
    }
}
impl<'a, K, V> IntoIterator for &'a Map<K, V> {
    type Item = (&'a K, &'a V);
    type IntoIter = std::collections::btree_map::Iter<'a, K, V>;
    fn into_iter(self) -> Self::IntoIter {
        self.values.iter()
    }
}

macro_rules! vec {
    ($value:expr; $count:expr) => { $crate::memory::Buffer::from_iter(std::iter::repeat($value).take($count)) };
    ($($value:expr),* $(,)?) => { $crate::memory::Buffer::from_iter([$($value),*]) };
}

#[derive(Debug)]
pub struct PathBuf {
    value: std::path::PathBuf,
    _lease: Lease,
}
impl PathBuf {
    pub fn as_path(&self) -> &std::path::Path {
        &self.value
    }
}
impl Deref for PathBuf {
    type Target = std::path::Path;
    fn deref(&self) -> &Self::Target {
        &self.value
    }
}
impl AsRef<std::path::Path> for PathBuf {
    fn as_ref(&self) -> &std::path::Path {
        self
    }
}
impl From<&std::path::Path> for PathBuf {
    fn from(path: &std::path::Path) -> Self {
        let lease = reserve(path.as_os_str().len());
        Self {
            value: path.to_path_buf(),
            _lease: lease,
        }
    }
}
impl From<std::path::PathBuf> for PathBuf {
    fn from(path: std::path::PathBuf) -> Self {
        let lease = reserve(path.capacity());
        Self {
            value: path,
            _lease: lease,
        }
    }
}
impl Clone for PathBuf {
    fn clone(&self) -> Self {
        self.as_path().into()
    }
}
impl PartialEq for PathBuf {
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value
    }
}
impl Eq for PathBuf {}
impl PartialOrd for PathBuf {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for PathBuf {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.value.cmp(&other.value)
    }
}

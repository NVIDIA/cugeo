// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::{Error, Result};

#[derive(Default)]
pub(crate) struct AlignedBytes {
    words: Box<[u64]>,
    logical_bytes: usize,
    pub(crate) growths: usize,
}

impl AlignedBytes {
    pub(crate) fn from_words(words: Box<[u64]>, logical_bytes: usize) -> Self {
        Self {
            words,
            logical_bytes,
            growths: 1,
        }
    }

    pub(crate) fn allocation_bytes_for(logical_bytes: usize) -> Result<usize> {
        logical_bytes
            .checked_add(std::mem::size_of::<u64>() - 1)
            .map(|value| value / std::mem::size_of::<u64>() * std::mem::size_of::<u64>())
            .ok_or_else(|| Error::ResourceLimit("aligned host-buffer size overflows size_t".into()))
    }

    pub(crate) fn ensure(&mut self, logical_bytes: usize) -> Result<bool> {
        let allocation_bytes = Self::allocation_bytes_for(logical_bytes)?;
        if self.words.len() * std::mem::size_of::<u64>() < allocation_bytes {
            self.words = Box::default();
            self.logical_bytes = 0;
            let words = allocation_bytes / std::mem::size_of::<u64>();
            let mut storage = Vec::new();
            storage.try_reserve_exact(words).map_err(|error| {
                Error::ResourceLimit(format!(
                    "could not allocate {allocation_bytes} host bytes: {error}"
                ))
            })?;
            storage.resize(words, 0);
            self.words = storage.into_boxed_slice();
            self.growths += 1;
            self.logical_bytes = logical_bytes;
            Ok(true)
        } else {
            self.logical_bytes = logical_bytes;
            Ok(false)
        }
    }

    pub(crate) fn capacity_bytes(&self) -> usize {
        self.words.len() * std::mem::size_of::<u64>()
    }

    pub(crate) fn as_bytes(&self) -> &[u8] {
        // SAFETY: u64 storage is initialized, and logical_bytes never exceeds
        // its byte extent.
        unsafe { std::slice::from_raw_parts(self.words.as_ptr().cast(), self.logical_bytes) }
    }

    pub(crate) fn as_mut_bytes(&mut self) -> &mut [u8] {
        // SAFETY: this exclusive borrow covers initialized u64 storage and the
        // requested logical extent.
        unsafe {
            std::slice::from_raw_parts_mut(self.words.as_mut_ptr().cast(), self.logical_bytes)
        }
    }

    pub(crate) fn release(&mut self) {
        self.words = Box::default();
        self.logical_bytes = 0;
    }
}

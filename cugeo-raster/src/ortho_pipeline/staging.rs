// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::mapped_file::host_storage::AlignedBytes;

/// Safe reusable storage for file-pipeline intermediate data. It exposes no
/// raw allocator callback and no pointer-bearing public field.
#[derive(Default)]
pub struct OrthorectifyHostBuffers {
    controller: crate::mapped_file::host::Arena,
    geometry: AlignedBytes,
    pixels: AlignedBytes,
    allocation_growths: u64,
    capacity_releases: u64,
}

impl OrthorectifyHostBuffers {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn retained_bytes(&self) -> usize {
        self.controller.bytes().saturating_add(
            self.geometry
                .capacity_bytes()
                .saturating_add(self.pixels.capacity_bytes()),
        )
    }

    #[cfg(feature = "cuda")]
    fn release_all(&mut self) {
        self.controller.release();
        self.geometry.release();
        self.pixels.release();
        self.capacity_releases = self.capacity_releases.saturating_add(1);
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

struct CachedChunk {
    bytes: Arc<Vec<u8>>,
    last_used: u64,
}

struct ChunkCache {
    capacity_bytes: usize,
    resident_bytes: usize,
    clock: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
    entries: HashMap<(u64, u64), CachedChunk>,
}

#[derive(Clone, Copy)]
struct PlannedChunkMemory {
    key: (u64, u64),
    row_staging_bytes: usize,
    codec_scratch_bytes: usize,
    direct: bool,
}

struct ReadMemoryProjection {
    transient_high_water_bytes: usize,
    cache_high_water_bytes: usize,
    working_high_water_bytes: usize,
    has_cacheable_miss: bool,
    has_uncacheable_miss: bool,
}

enum ChunkData {
    Owned(Vec<u8>),
    Cached(Arc<Vec<u8>>),
}

impl AsRef<[u8]> for ChunkData {
    fn as_ref(&self) -> &[u8] {
        match self {
            Self::Owned(bytes) => bytes,
            Self::Cached(bytes) => bytes,
        }
    }
}

impl ChunkCache {
    fn new(capacity_bytes: usize) -> Self {
        Self {
            capacity_bytes,
            resident_bytes: 0,
            clock: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
            entries: HashMap::new(),
        }
    }

    fn snapshot(&self) -> CacheSnapshot {
        CacheSnapshot {
            capacity_bytes: self.capacity_bytes,
            resident_bytes: self.resident_bytes,
            entries: self.entries.len(),
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
        }
    }

    fn project_read_memory(&self, chunks: &[PlannedChunkMemory]) -> Result<ReadMemoryProjection> {
        let mut resident = self.resident_bytes;
        let mut cache_high_water = resident;
        let mut transient_high_water = 0usize;
        let mut working_high_water = resident;
        let mut row_staging_capacity = 0usize;
        let mut codec_scratch_capacity = 0usize;
        let mut has_cacheable_miss = false;
        let mut has_uncacheable_miss = false;
        let mut clock = self.clock;
        let mut entries = self
            .entries
            .iter()
            .map(|(key, entry)| (*key, (entry.bytes.len(), entry.last_used)))
            .collect::<HashMap<_, _>>();
        for chunk in chunks {
            if chunk.direct {
                continue;
            }
            let key = chunk.key;
            codec_scratch_capacity = codec_scratch_capacity.max(chunk.codec_scratch_bytes);
            if let Some((_, last_used)) = entries.get_mut(&key) {
                clock = clock.wrapping_add(1);
                *last_used = clock;
                update_memory_high_water(
                    row_staging_capacity
                        .checked_add(codec_scratch_capacity)
                        .ok_or_else(|| {
                            Error::Io("TIFF transient byte count overflows size_t".into())
                        })?,
                    resident,
                    &mut transient_high_water,
                    &mut working_high_water,
                )?;
                continue;
            }

            let Ok(length) = usize::try_from(key.1) else {
                has_uncacheable_miss = true;
                row_staging_capacity = row_staging_capacity.max(chunk.row_staging_bytes);
                update_memory_high_water(
                    row_staging_capacity
                        .checked_add(codec_scratch_capacity)
                        .ok_or_else(|| {
                            Error::Io("TIFF transient byte count overflows size_t".into())
                        })?,
                    resident,
                    &mut transient_high_water,
                    &mut working_high_water,
                )?;
                continue;
            };
            if length == 0 || length > self.capacity_bytes {
                has_uncacheable_miss = true;
                row_staging_capacity = row_staging_capacity.max(chunk.row_staging_bytes);
                update_memory_high_water(
                    row_staging_capacity
                        .checked_add(codec_scratch_capacity)
                        .ok_or_else(|| {
                            Error::Io("TIFF transient byte count overflows size_t".into())
                        })?,
                    resident,
                    &mut transient_high_water,
                    &mut working_high_water,
                )?;
                continue;
            }

            has_cacheable_miss = true;
            // `read_chunk` first misses the cache, then owns the newly read
            // Vec concurrently with the persistent row staging allocation and
            // the cache's pre-eviction retained state.
            clock = clock.wrapping_add(1);
            let transient = row_staging_capacity
                .checked_add(codec_scratch_capacity)
                .and_then(|value| value.checked_add(length))
                .ok_or_else(|| Error::Io("TIFF transient byte count overflows size_t".into()))?;
            update_memory_high_water(
                transient,
                resident,
                &mut transient_high_water,
                &mut working_high_water,
            )?;
            while resident
                .checked_add(length)
                .is_none_or(|required| required > self.capacity_bytes)
            {
                let Some(oldest) = entries
                    .iter()
                    .min_by_key(|(_, (_, last_used))| *last_used)
                    .map(|(key, _)| *key)
                else {
                    break;
                };
                let (removed, _) = entries
                    .remove(&oldest)
                    .expect("selected projected cache entry exists");
                resident = resident.checked_sub(removed).ok_or_else(|| {
                    Error::Internal("projected TIFF cache residency underflowed".into())
                })?;
            }
            clock = clock.wrapping_add(1);
            resident = resident
                .checked_add(length)
                .ok_or_else(|| Error::Io("projected TIFF cache residency overflows".into()))?;
            cache_high_water = cache_high_water.max(resident);
            entries.insert(key, (length, clock));
            update_memory_high_water(
                row_staging_capacity
                    .checked_add(codec_scratch_capacity)
                    .ok_or_else(|| {
                        Error::Io("TIFF transient byte count overflows size_t".into())
                    })?,
                resident,
                &mut transient_high_water,
                &mut working_high_water,
            )?;
        }
        Ok(ReadMemoryProjection {
            transient_high_water_bytes: transient_high_water,
            cache_high_water_bytes: cache_high_water,
            working_high_water_bytes: working_high_water,
            has_cacheable_miss,
            has_uncacheable_miss,
        })
    }

    fn get(&mut self, key: (u64, u64)) -> Option<Arc<Vec<u8>>> {
        if self.capacity_bytes == 0 {
            return None;
        }
        self.clock = self.clock.wrapping_add(1);
        if let Some(entry) = self.entries.get_mut(&key) {
            self.hits = self.hits.wrapping_add(1);
            entry.last_used = self.clock;
            Some(Arc::clone(&entry.bytes))
        } else {
            self.misses = self.misses.wrapping_add(1);
            None
        }
    }

    fn insert(&mut self, key: (u64, u64), bytes: Vec<u8>) -> ChunkData {
        if self.capacity_bytes == 0 || bytes.len() > self.capacity_bytes {
            return ChunkData::Owned(bytes);
        }
        if let Some(existing) = self.entries.get(&key) {
            return ChunkData::Cached(Arc::clone(&existing.bytes));
        }
        while self
            .resident_bytes
            .checked_add(bytes.len())
            .is_none_or(|required| required > self.capacity_bytes)
        {
            let Some(oldest) = self
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(key, _)| *key)
            else {
                break;
            };
            if let Some(removed) = self.entries.remove(&oldest) {
                self.resident_bytes -= removed.bytes.len();
                self.evictions = self.evictions.wrapping_add(1);
            }
        }
        self.clock = self.clock.wrapping_add(1);
        let bytes = Arc::new(bytes);
        self.resident_bytes += bytes.len();
        self.entries.insert(
            key,
            CachedChunk {
                bytes: Arc::clone(&bytes),
                last_used: self.clock,
            },
        );
        ChunkData::Cached(bytes)
    }
}

fn update_memory_high_water(
    transient: usize,
    retained: usize,
    transient_high_water: &mut usize,
    working_high_water: &mut usize,
) -> Result<()> {
    *transient_high_water = (*transient_high_water).max(transient);
    *working_high_water = (*working_high_water).max(
        transient
            .checked_add(retained)
            .ok_or_else(|| Error::Io("TIFF working-memory byte count overflows size_t".into()))?,
    );
    Ok(())
}

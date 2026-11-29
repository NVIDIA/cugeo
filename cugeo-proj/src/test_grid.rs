// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A minimal single-band float32 GeoTIFF writer for host execution tests.

use std::path::Path;

pub(crate) const NODATA: f32 = -32768.0;

pub(crate) const VERTICAL_METADATA: &str = "<GDALMetadata>\
<Item name=\"TYPE\">VERTICAL_OFFSET_GEOGRAPHIC_TO_VERTICAL</Item>\
<Item name=\"DESCRIPTION\" sample=\"0\" role=\"description\">geoid_undulation</Item>\
<Item name=\"UNITTYPE\" sample=\"0\" role=\"unittype\">metre</Item>\
</GDALMetadata>";

pub(crate) const PIXEL_IS_AREA: u16 = 1;
pub(crate) const PIXEL_IS_POINT: u16 = 2;
pub(crate) const OMIT_RASTER_TYPE: u16 = 0;

/// A geographic grid whose nodes lie on integer multiples of `step` degrees.
pub(crate) struct GeographicGrid {
    pub west: f64,
    pub north: f64,
    pub step: f64,
    pub columns: u32,
    pub rows: u32,
}

impl GeographicGrid {
    pub fn node(&self, column: u32, row: u32) -> (f64, f64) {
        (
            self.west + f64::from(column) * self.step,
            self.north - f64::from(row) * self.step,
        )
    }

    /// Write a pixel-is-point vertical offset grid with
    /// `value(longitude, latitude)` at each node.
    pub fn write(&self, path: &Path, value: impl Fn(f64, f64) -> f32) {
        self.write_with(path, PIXEL_IS_POINT, VERTICAL_METADATA, value)
    }

    pub fn write_with(
        &self,
        path: &Path,
        raster_type: u16,
        metadata: &str,
        value: impl Fn(f64, f64) -> f32,
    ) {
        self.write_edited(path, raster_type, metadata, value, |_| {})
    }

    /// Write the grid after `edit` changes its directory entries; the
    /// strip offset is placed after editing.
    pub fn write_edited(
        &self,
        path: &Path,
        raster_type: u16,
        metadata: &str,
        value: impl Fn(f64, f64) -> f32,
        edit: impl FnOnce(&mut Vec<Entry>),
    ) {
        let (tie_west, tie_north) = if raster_type == PIXEL_IS_AREA {
            (self.west - self.step / 2.0, self.north + self.step / 2.0)
        } else {
            (self.west, self.north)
        };
        let mut samples = Vec::new();
        for row in 0..self.rows {
            for column in 0..self.columns {
                let (longitude, latitude) = self.node(column, row);
                samples.extend_from_slice(&value(longitude, latitude).to_le_bytes());
            }
        }
        let mut keys = vec![
            [1024, 0, 1, 2],    // model type: geographic
            [2048, 0, 1, 4326], // geographic CRS
            [2054, 0, 1, 9102], // angular unit: degree
        ];
        if raster_type != OMIT_RASTER_TYPE {
            keys.insert(1, [1025, 0, 1, raster_type]);
        }
        let mut geokeys = vec![1, 1, 0, keys.len() as u16];
        geokeys.extend(keys.into_iter().flatten());
        let mut entries = vec![
            Entry::long(256, self.columns),
            Entry::long(257, self.rows),
            Entry::short(258, 32),
            Entry::short(259, 1),
            Entry::short(262, 1),
            Entry::long(273, 0),
            Entry::short(277, 1),
            Entry::long(278, self.rows),
            Entry::long(279, samples.len() as u32),
            Entry::short(284, 1),
            Entry::short(339, 3),
            Entry::doubles(33550, &[self.step, self.step, 0.0]),
            Entry::doubles(33922, &[0.0, 0.0, 0.0, tie_west, tie_north, 0.0]),
            Entry::shorts(34735, &geokeys),
            Entry::ascii(42112, metadata),
            Entry::ascii(42113, &NODATA.to_string()),
        ];
        edit(&mut entries);
        entries.sort_by_key(|entry| entry.tag);
        let ifd_size = 2 + 12 * entries.len() + 4;
        let base = 8 + ifd_size;
        let mut extra = Vec::new();
        let mut place = |bytes: &[u8]| {
            let offset = (base + extra.len()) as u32;
            extra.extend_from_slice(bytes);
            if extra.len() % 2 == 1 {
                extra.push(0);
            }
            offset
        };
        let mut values: Vec<[u8; 4]> = entries
            .iter()
            .map(|entry| match entry.data.len() {
                0..=4 => {
                    let mut inline = [0; 4];
                    inline[..entry.data.len()].copy_from_slice(&entry.data);
                    inline
                }
                _ => place(&entry.data).to_le_bytes(),
            })
            .collect();
        let samples_at = place(&samples);
        if let Some(strip) = entries.iter().position(|entry| entry.tag == 273) {
            values[strip] = samples_at.to_le_bytes();
        }
        let mut file = b"II*\0".to_vec();
        file.extend_from_slice(&8u32.to_le_bytes());
        file.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for (entry, value) in entries.iter().zip(values) {
            file.extend_from_slice(&entry.tag.to_le_bytes());
            file.extend_from_slice(&entry.kind.to_le_bytes());
            file.extend_from_slice(&entry.count.to_le_bytes());
            file.extend_from_slice(&value);
        }
        file.extend_from_slice(&0u32.to_le_bytes());
        file.extend_from_slice(&extra);
        std::fs::write(path, file).unwrap();
    }
}

/// One TIFF directory entry: tag, field type, value count and the value
/// bytes, which a writer stores inline when they fit in four bytes.
pub(crate) struct Entry {
    pub tag: u16,
    pub kind: u16,
    pub count: u32,
    pub data: Vec<u8>,
}

pub(crate) const ASCII: u16 = 2;
pub(crate) const SHORT: u16 = 3;
pub(crate) const LONG: u16 = 4;
pub(crate) const FLOAT: u16 = 11;
pub(crate) const DOUBLE: u16 = 12;

impl Entry {
    pub fn short(tag: u16, value: u16) -> Self {
        Self::shorts(tag, &[value])
    }

    pub fn long(tag: u16, value: u32) -> Self {
        Self {
            tag,
            kind: LONG,
            count: 1,
            data: value.to_le_bytes().to_vec(),
        }
    }

    pub fn shorts(tag: u16, values: &[u16]) -> Self {
        Self {
            tag,
            kind: SHORT,
            count: values.len() as u32,
            data: values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
        }
    }

    pub fn doubles(tag: u16, values: &[f64]) -> Self {
        Self {
            tag,
            kind: DOUBLE,
            count: values.len() as u32,
            data: values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
        }
    }

    pub fn ascii(tag: u16, text: &str) -> Self {
        let mut data = text.as_bytes().to_vec();
        data.push(0);
        Self {
            tag,
            kind: ASCII,
            count: data.len() as u32,
            data,
        }
    }
}

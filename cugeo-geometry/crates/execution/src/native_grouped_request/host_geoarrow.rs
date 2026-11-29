// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The host copy of a native GeoArrow result column
//! ([`HostGeoArrow`]): the host export's packed offsets and ordinates,
//! checked against the column's geometry type, and each row as ISO WKB.

use super::NativeGroupedRequestError;

/// The family code (1 Point through 6 MultiPolygon), list levels and
/// ordinate count of the ISO WKB `geometry_type` GeoArrow publishes; `None`
/// for any other code.
pub(super) fn geoarrow_shape(geometry_type: u32) -> Option<(u32, usize, usize)> {
    let family = geometry_type % 1000;
    let ordinates = match geometry_type / 1000 {
        0 => 2,
        1 | 2 => 3,
        3 => 4,
        _ => return None,
    };
    let levels = match family {
        1 => 0,
        2 | 4 => 1,
        3 | 5 => 2,
        6 => 3,
        _ => return None,
    };
    Some((family, levels, ordinates))
}

fn contract(detail: &'static str) -> NativeGroupedRequestError {
    NativeGroupedRequestError::contract("cugeo_geometry_cudf_result_to_host", detail)
}

/// A native GeoArrow column in host memory, as Arrow lays it out: Int64
/// offsets per list level, outermost first, and one binary64 array per
/// ordinate (x, y, then z and m as the type has them), held in the host
/// export's packed buffers. Every level starts at 0 and never decreases;
/// level 0 has one entry per row plus one, each later level one entry per
/// element of the level before plus one, and the ordinate arrays one value
/// per element of the innermost level (per row for a Point). Values under a
/// NULL row are unspecified but in range.
#[derive(Clone, Debug, PartialEq)]
pub struct HostGeoArrow {
    geometry_type: u32,
    rows: usize,
    offsets: Vec<i64>,
    /// Each level's range in `offsets`.
    levels: Vec<std::ops::Range<usize>>,
    values: Vec<f64>,
    coordinates: usize,
}

impl HostGeoArrow {
    /// Take the host export of `rows` rows of `geometry_type`: `offsets` is
    /// every level's offsets back to back, `values` every ordinate array
    /// back to back. A layout the type does not describe is a contract
    /// error.
    pub(super) fn from_packed(
        geometry_type: u32,
        rows: usize,
        offsets: Vec<i64>,
        values: Vec<f64>,
    ) -> Result<Self, NativeGroupedRequestError> {
        let (_, level_count, ordinate_count) = geoarrow_shape(geometry_type)
            .ok_or_else(|| contract("GeoArrow column names no GeoArrow geometry type"))?;
        let mut levels = Vec::with_capacity(level_count);
        let mut elements = rows;
        let mut start = 0_usize;
        for _ in 0..level_count {
            let end = elements
                .checked_add(1)
                .and_then(|entries| start.checked_add(entries))
                .filter(|end| *end <= offsets.len())
                .ok_or_else(|| contract("GeoArrow offsets are shorter than their levels"))?;
            let level = &offsets[start..end];
            if level[0] != 0 || level.windows(2).any(|pair| pair[0] > pair[1]) {
                return Err(contract(
                    "GeoArrow offsets do not start at 0 or are not monotonic",
                ));
            }
            elements = usize::try_from(level[level.len() - 1])
                .map_err(|_| contract("GeoArrow offsets are not host-addressable"))?;
            levels.push(start..end);
            start = end;
        }
        if start != offsets.len() {
            return Err(contract("GeoArrow offsets are longer than their levels"));
        }
        if elements.checked_mul(ordinate_count) != Some(values.len()) {
            return Err(contract(
                "GeoArrow ordinates differ from the coordinates the offsets name",
            ));
        }
        Ok(Self {
            geometry_type,
            rows,
            offsets,
            levels,
            values,
            coordinates: elements,
        })
    }

    /// The ISO WKB type code of every row.
    pub fn geometry_type(&self) -> u32 {
        self.geometry_type
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The number of list levels; none for a Point.
    pub fn level_count(&self) -> usize {
        self.levels.len()
    }

    /// The Int64 offsets of list level `level`, outermost first.
    pub fn level(&self, level: usize) -> &[i64] {
        &self.offsets[self.levels[level].clone()]
    }

    /// The number of coordinates: the innermost level's last offset, or the
    /// rows of a Point.
    pub fn coordinates(&self) -> usize {
        self.coordinates
    }

    /// The number of ordinate arrays.
    pub fn ordinate_count(&self) -> usize {
        geoarrow_shape(self.geometry_type)
            .expect("checked at construction")
            .2
    }

    /// Ordinate array `ordinate`: x, y, then z and m as the type has them.
    pub fn ordinate(&self, ordinate: usize) -> &[f64] {
        &self.values[ordinate * self.coordinates..(ordinate + 1) * self.coordinates]
    }

    /// Row `row` as little-endian ISO WKB: Multi members as their own
    /// geometries of the same dimension, an EMPTY Point as NaN ordinates.
    /// The row must be valid (non-NULL) and below [`Self::rows`].
    pub fn iso_wkb(&self, row: usize) -> Vec<u8> {
        let (family, _, _) = geoarrow_shape(self.geometry_type).expect("checked at construction");
        let dimension = self.geometry_type - family;
        let mut out = Vec::new();
        let range = |level: usize, index: usize| {
            let offsets = self.level(level);
            offsets[index] as usize..offsets[index + 1] as usize
        };
        match family {
            1 => self.point(&mut out, dimension, row),
            2 => self.line(&mut out, dimension, range(0, row)),
            3 => self.polygon(&mut out, dimension, 1, range(0, row)),
            4 => {
                let points = range(0, row);
                header(&mut out, 4 + dimension, points.len());
                for point in points {
                    self.point(&mut out, dimension, point);
                }
            }
            5 => {
                let lines = range(0, row);
                header(&mut out, 5 + dimension, lines.len());
                for line in lines {
                    self.line(&mut out, dimension, range(1, line));
                }
            }
            _ => {
                let polygons = range(0, row);
                header(&mut out, 6 + dimension, polygons.len());
                for polygon in polygons {
                    self.polygon(&mut out, dimension, 2, range(1, polygon));
                }
            }
        }
        out
    }

    fn coordinate(&self, out: &mut Vec<u8>, index: usize) {
        for ordinate in 0..self.ordinate_count() {
            out.extend_from_slice(&self.ordinate(ordinate)[index].to_le_bytes());
        }
    }

    fn point(&self, out: &mut Vec<u8>, dimension: u32, index: usize) {
        out.push(1);
        out.extend_from_slice(&(1 + dimension).to_le_bytes());
        self.coordinate(out, index);
    }

    fn line(&self, out: &mut Vec<u8>, dimension: u32, coordinates: std::ops::Range<usize>) {
        header(out, 2 + dimension, coordinates.len());
        for index in coordinates {
            self.coordinate(out, index);
        }
    }

    /// A Polygon of the rings `rings`, each ring's coordinates its range in
    /// level `coordinate_level`.
    fn polygon(
        &self,
        out: &mut Vec<u8>,
        dimension: u32,
        coordinate_level: usize,
        rings: std::ops::Range<usize>,
    ) {
        header(out, 3 + dimension, rings.len());
        let offsets = self.level(coordinate_level);
        for ring in rings {
            let coordinates = offsets[ring] as usize..offsets[ring + 1] as usize;
            out.extend_from_slice(&(coordinates.len() as u32).to_le_bytes());
            for index in coordinates {
                self.coordinate(out, index);
            }
        }
    }
}

fn header(out: &mut Vec<u8>, geometry_type: u32, count: usize) {
    out.push(1);
    out.extend_from_slice(&geometry_type.to_le_bytes());
    out.extend_from_slice(&(count as u32).to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::HostGeoArrow;

    /// Little-endian ISO WKB written from the WKB specification: a header
    /// (byte order, type code), then counts and interleaved ordinates.
    fn wkb(code: u32, body: &[&[u8]]) -> Vec<u8> {
        let mut out = vec![1];
        out.extend_from_slice(&code.to_le_bytes());
        for part in body {
            out.extend_from_slice(part);
        }
        out
    }

    fn count(n: u32) -> Vec<u8> {
        n.to_le_bytes().to_vec()
    }

    fn coords(values: &[f64]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    /// A MultiPolygon XY column of three rows: two polygons (the second with
    /// an EMPTY ring list), an EMPTY MultiPolygon and a NULL row with no
    /// parts. Each valid row's ISO WKB nests its members as their own
    /// Polygons; the packed buffers unpack into the Arrow levels.
    // Tier: every merge.
    #[test]
    fn a_multipolygon_column_unpacks_and_writes_iso_wkb() {
        let offsets = [
            // polygons per row
            0, 2, 2, 2, // rings per polygon
            0, 1, 1, // coordinates per ring
            0, 4,
        ];
        let x = [0.0, 1.0, 1.0, 0.0];
        let y = [0.0, 0.0, 1.0, 0.0];
        let values: Vec<f64> = x.iter().chain(&y).copied().collect();
        let column = HostGeoArrow::from_packed(6, 3, offsets.to_vec(), values).unwrap();
        assert_eq!(column.level_count(), 3);
        assert_eq!(column.level(0), &[0, 2, 2, 2]);
        assert_eq!(column.level(1), &[0, 1, 1]);
        assert_eq!(column.level(2), &[0, 4]);
        assert_eq!((column.ordinate(0), column.ordinate(1)), (&x[..], &y[..]));
        let ring = coords(&[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0]);
        let first = wkb(3, &[&count(1), &count(4), &ring]);
        let second = wkb(3, &[&count(0)]);
        assert_eq!(column.iso_wkb(0), wkb(6, &[&count(2), &first, &second]));
        assert_eq!(column.iso_wkb(1), wkb(6, &[&count(0)]));
    }

    /// Z and M ordinates follow x and y in each WKB coordinate, under the
    /// ISO dimension code; an EMPTY Point is NaN ordinates.
    // Tier: every merge.
    #[test]
    fn points_carry_every_ordinate_under_the_iso_code() {
        let nan = f64::NAN;
        let values = [1.0, nan, 2.0, nan, 3.0, nan, 4.0, nan];
        let column = HostGeoArrow::from_packed(3001, 2, Vec::new(), values.to_vec()).unwrap();
        assert_eq!(
            column.iso_wkb(0),
            wkb(3001, &[&coords(&[1.0, 2.0, 3.0, 4.0])])
        );
        assert_eq!(
            column.iso_wkb(1),
            wkb(3001, &[&coords(&[nan, nan, nan, nan])])
        );
        let line =
            HostGeoArrow::from_packed(2002, 1, vec![0, 2], vec![0.0, 1.0, 5.0, 6.0, 7.0, 8.0])
                .unwrap();
        assert_eq!(
            line.iso_wkb(0),
            wkb(2002, &[&count(2), &coords(&[0.0, 5.0, 7.0, 1.0, 6.0, 8.0])])
        );
    }

    /// A packed layout the type does not describe is a contract error, not
    /// a misread: an unknown code, a level that does not start at 0, a
    /// decreasing level, offsets longer or shorter than the levels, and
    /// ordinates that differ from the coordinates the offsets name.
    // Tier: every merge.
    #[test]
    fn malformed_packed_layouts_are_refused() {
        let packed = |geometry_type: u32, rows: usize, offsets: &[i64], values: &[f64]| {
            HostGeoArrow::from_packed(geometry_type, rows, offsets.to_vec(), values.to_vec())
        };
        let line = |offsets: &[i64], values: &[f64]| packed(2, 1, offsets, values);
        assert!(line(&[0, 2], &[0.0, 1.0, 0.0, 1.0]).is_ok());
        assert!(packed(7, 1, &[0, 2], &[0.0; 4]).is_err());
        assert!(packed(4002, 1, &[0, 2], &[0.0; 4]).is_err());
        assert!(line(&[1, 2], &[0.0; 2]).is_err());
        assert!(packed(2, 2, &[0, 2, 1], &[0.0; 2]).is_err());
        assert!(line(&[0, 2, 0], &[0.0; 4]).is_err());
        assert!(line(&[0], &[]).is_err());
        assert!(line(&[0, 2], &[0.0; 6]).is_err());
        assert!(packed(1, 2, &[], &[0.0; 2]).is_err());
    }
}

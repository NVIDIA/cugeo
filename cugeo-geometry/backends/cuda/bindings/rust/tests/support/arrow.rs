// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Test-only GeoArrow records over device buffers (Arrow C Data / C Device),
//! for the installed import tests. The fixture's Points and regions as
//! `geoarrow.point` and `geoarrow.polygon` columns.
use super::cuda;
use cugeo_geometry_cuda::raw;

/// Arrow C Data records over device buffers. Boxed records and inner vectors
/// keep stable addresses while the arena grows.
#[derive(Default)]
#[allow(clippy::vec_box)] // Boxes pin records that children point to.
pub struct Arrow {
    strings: Vec<std::ffi::CString>,
    blobs: Vec<Vec<u8>>,
    schemas: Vec<Box<raw::ArrowSchema>>,
    arrays: Vec<Box<raw::ArrowArray>>,
    schema_children: Vec<Vec<*mut raw::ArrowSchema>>,
    array_children: Vec<Vec<*mut raw::ArrowArray>>,
    buffers: Vec<Vec<*const std::ffi::c_void>>,
}
// Arrow marks a live record by a non-null release; the arena owns the bytes.
unsafe extern "C" fn keep_schema(_: *mut raw::ArrowSchema) {}
unsafe extern "C" fn keep_array(_: *mut raw::ArrowArray) {}
impl Arrow {
    pub fn schema(
        &mut self,
        format: &str,
        name: &'static std::ffi::CStr,
        children: Vec<*mut raw::ArrowSchema>,
    ) -> *mut raw::ArrowSchema {
        self.strings.push(std::ffi::CString::new(format).unwrap());
        let n_children = children.len() as i64;
        self.schema_children.push(children);
        self.schemas.push(Box::new(raw::ArrowSchema {
            format: self.strings.last().unwrap().as_ptr(),
            name: name.as_ptr(),
            flags: i64::from(raw::ARROW_FLAG_NULLABLE),
            n_children,
            children: self.schema_children.last_mut().unwrap().as_mut_ptr(),
            release: Some(keep_schema),
            ..Default::default()
        }));
        &mut **self.schemas.last_mut().unwrap()
    }
    pub fn array(
        &mut self,
        length: i64,
        null_count: i64,
        buffers: &[u64],
        children: Vec<*mut raw::ArrowArray>,
    ) -> *mut raw::ArrowArray {
        self.buffers.push(
            buffers
                .iter()
                .map(|&b| b as *const std::ffi::c_void)
                .collect(),
        );
        let n_children = children.len() as i64;
        self.array_children.push(children);
        self.arrays.push(Box::new(raw::ArrowArray {
            length,
            null_count,
            n_buffers: buffers.len() as i64,
            n_children,
            buffers: self.buffers.last_mut().unwrap().as_mut_ptr(),
            children: self.array_children.last_mut().unwrap().as_mut_ptr(),
            release: Some(keep_array),
            ..Default::default()
        }));
        &mut **self.arrays.last_mut().unwrap()
    }
    pub fn extension(&mut self, schema: *mut raw::ArrowSchema, name: &str) {
        let key = b"ARROW:extension:name";
        let mut blob = 1i32.to_ne_bytes().to_vec();
        blob.extend((key.len() as i32).to_ne_bytes());
        blob.extend(key);
        blob.extend((name.len() as i32).to_ne_bytes());
        blob.extend(name.as_bytes());
        self.blobs.push(blob);
        unsafe { (*schema).metadata = self.blobs.last().unwrap().as_ptr().cast() };
    }
    /// A struct<x: double, y: double> coordinate array over `xs`/`ys`.
    pub fn coordinates(
        &mut self,
        storage: &mut cuda::Buffers,
        xs: &[f64],
        ys: &[f64],
    ) -> (*mut raw::ArrowSchema, *mut raw::ArrowArray) {
        let n = xs.len() as i64;
        let (x, y) = (storage.upload(xs), storage.upload(ys));
        let children = vec![
            self.schema("g", c"x", vec![]),
            self.schema("g", c"y", vec![]),
        ];
        let schema = self.schema("+s", c"", children);
        let children = vec![
            self.array(n, 0, &[0, x], vec![]),
            self.array(n, 0, &[0, y], vec![]),
        ];
        (schema, self.array(n, 0, &[0], children))
    }
}
pub fn device_array(array: *mut raw::ArrowArray, ordinal: i32) -> raw::ArrowDeviceArray {
    raw::ArrowDeviceArray {
        array: unsafe { *array },
        device_id: ordinal.into(),
        device_type: raw::ARROW_DEVICE_CUDA,
        ..Default::default()
    }
}

/// The shared fixture's Points: row 3 NULL (validity), row 4 EMPTY (NaN).
pub fn fixture_points(
    arrow: &mut Arrow,
    storage: &mut cuda::Buffers,
    ordinal: i32,
) -> (*mut raw::ArrowSchema, raw::ArrowDeviceArray) {
    let nan = f64::NAN;
    let (schema, array) =
        arrow.coordinates(storage, &[1., 0., 3., 0., nan], &[1., 0., 3., 0., nan]);
    let validity = storage.upload(&[0b1_0111u8]);
    unsafe {
        (*array).null_count = 1;
        *(*array).buffers = validity as *const std::ffi::c_void;
    }
    arrow.extension(schema, "geoarrow.point");
    (schema, device_array(array, ordinal))
}
/// The shared fixture's regions: two copies of the (0,0)-(2,2) square.
pub fn fixture_regions(
    arrow: &mut Arrow,
    storage: &mut cuda::Buffers,
    ordinal: i32,
) -> (*mut raw::ArrowSchema, raw::ArrowDeviceArray) {
    let square_x = [0., 2., 2., 0., 0.];
    let square_y = [0., 0., 2., 2., 0.];
    let (xs, ys) = ([square_x, square_x].concat(), [square_y, square_y].concat());
    let (vertices_schema, vertices_array) = arrow.coordinates(storage, &xs, &ys);
    let ring_offsets = storage.upload(&[0i32, 5, 10]);
    let polygon_offsets = storage.upload(&[0i32, 1, 2]);
    let ring_schema = arrow.schema("+l", c"vertices", vec![vertices_schema]);
    let ring_array = arrow.array(2, 0, &[0, ring_offsets], vec![vertices_array]);
    let polygon_schema = arrow.schema("+l", c"geometry", vec![ring_schema]);
    let polygon_array = arrow.array(2, 0, &[0, polygon_offsets], vec![ring_array]);
    arrow.extension(polygon_schema, "geoarrow.polygon");
    (polygon_schema, device_array(polygon_array, ordinal))
}

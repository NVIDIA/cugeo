// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// On-demand whole-image models and pinned GDAL comparisons through native CUDA.
use super::{options, read, upload, with_residency};
use crate::codec_test_support::{cuda_ok, DeviceAllocation, TestStream};
use crate::cuda;
use crate::geolocation::Registration;
use crate::geolocation::{
    CoordinateView, Coordinates, CudaIo, CudaPlan, GeolocationGrid, RegistrationConvention,
};
use crate::memory::{RasterView, RasterViewMut, Residency};
use crate::{DataType, GeoGrid, Interpolation};
use serde_json::{json, Value};
use std::io::Write;
use std::process::{Command, Stdio};

fn gdal(cases: &[Value]) -> Vec<Value> {
    let reference_python = std::env::var_os("CUGEO_GDAL_REFERENCE_PYTHON")
        .expect("CUGEO_GDAL_REFERENCE_PYTHON must select pinned GDAL 3.8.4");
    let mut process = Command::new("uv")
        .args(["run", "--no-sync"])
        .arg(reference_python)
        .args([
            "-c",
            include_str!("../../tests/geolocation_cuda_reference.py"),
        ])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    process
        .stdin
        .take()
        .unwrap()
        .write_all(serde_json::to_string(cases).unwrap().as_bytes())
        .unwrap();
    let result = process.wait_with_output().unwrap();
    assert!(
        result.status.success(),
        "pinned GDAL reference: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let answers: Vec<Value> = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(answers.len(), cases.len());
    assert!(!answers.is_empty());
    answers
}
fn strides(layout: usize, w: usize, h: usize, bands: usize, item: usize) -> [usize; 3] {
    match layout {
        0 => [(w * bands + 2) * item, bands * item, item],
        1 => [(w + 1) * item, item, (h * (w + 1) + 3) * item],
        2 => [(bands * (w + 1) + 2) * item, item, (w + 1) * item],
        3 => [(w * 7 + 3) * item, 7 * item, 2 * item],
        _ => panic!("unknown test layout"),
    }
}
fn extent(shape: [usize; 3], s: [usize; 3], dtype: DataType) -> usize {
    (shape[0] - 1) * s[0] + (shape[1] - 1) * s[1] + (shape[2] - 1) * s[2] + dtype.size()
}
fn store(bytes: &mut [u8], offset: usize, v: u64, dtype: DataType) {
    match dtype {
        DataType::U8 => bytes[offset] = v as u8,
        DataType::U16 => bytes[offset..offset + 2].copy_from_slice(&(v as u16).to_ne_bytes()),
        DataType::F32 => bytes[offset..offset + 4].copy_from_slice(&(v as f32).to_ne_bytes()),
    }
}
fn sample(bytes: &[u8], offset: usize, dtype: DataType) -> f64 {
    match dtype {
        DataType::U8 => f64::from(bytes[offset]),
        DataType::U16 => f64::from(u16::from_ne_bytes(
            bytes[offset..offset + 2].try_into().unwrap(),
        )),
        DataType::F32 => f64::from(f32::from_ne_bytes(
            bytes[offset..offset + 4].try_into().unwrap(),
        )),
    }
}
fn value(row: usize, col: usize, band: usize) -> u64 {
    (17 + 11 * row + 3 * col + 7 * band) as u64
}
fn invalid(row: usize, col: usize) -> bool {
    (row == 2 && col == 2) || (row == 1 && col == 3)
}
// Integer masses over16 avoid the implementation's floating accumulation graph.
fn model(
    row: usize,
    col: usize,
    band: usize,
    masked: bool,
    interp: Interpolation,
    dtype: DataType,
) -> (u8, f64) {
    if row >= 5 || col >= 6 {
        return (1, 11.);
    }
    if masked && invalid(row, col) {
        return (2, 11.);
    }
    if interp == Interpolation::Nearest {
        return (0, value(row, col, band) as f64);
    }
    let xs = if col == 5 {
        vec![(5, 4)]
    } else {
        vec![(col, 3), (col + 1, 1)]
    };
    let ys = if row == 0 {
        vec![(0, 4)]
    } else {
        vec![(row - 1, 1), (row, 3)]
    };
    let (mut numerator, mut denominator) = (0u64, 0u64);
    for (y, wy) in ys {
        for &(x, wx) in &xs {
            if masked && invalid(y, x) {
                continue;
            }
            let weight = wx * wy;
            denominator += weight;
            numerator += weight * value(y, x, band);
        }
    }
    assert_ne!(denominator, 0);
    let v = match dtype {
        DataType::F32 => f64::from((numerator as f64 / denominator as f64) as f32),
        _ => {
            let q = numerator / denominator;
            let r = numerator % denominator;
            (q + u64::from(2 * r > denominator || (2 * r == denominator && q % 2 == 1))) as f64
        }
    };
    (0, v)
}
fn dtype_name(dtype: DataType) -> &'static str {
    match dtype {
        DataType::U8 => "U8",
        DataType::U16 => "U16",
        DataType::F32 => "F32",
    }
}
#[test]
#[ignore = "requires admitted CUDA and pinned GDAL3.8.4; native geolocation images"]
fn whole_images_types_strides_nodata_and_gdal() {
    let instrumented = std::env::var_os("CUGEO_RASTER_GEOLOCATION_SANITIZER").is_some();
    let selected_type = match std::env::var("CUGEO_RASTER_GEOLOCATION_IMAGE_TYPE") {
        Ok(name) => Some(match name.as_str() {
            "U8" => DataType::U8,
            "U16" => DataType::U16,
            "F32" => DataType::F32,
            _ => panic!("unknown image comparison type"),
        }),
        Err(std::env::VarError::NotPresent) => None,
        Err(error) => panic!("invalid image comparison type: {error}"),
    };
    let stream = TestStream::non_blocking();
    let context = cuda::current_context().unwrap();
    let crs = crate::Crs::from_epsg(4326).unwrap();
    let mut reference_inputs = Vec::new();
    for dtype in [DataType::U8, DataType::U16, DataType::F32] {
        for interpolation in [Interpolation::Nearest, Interpolation::Bilinear] {
            let pixels: Vec<u64> = (0..5)
                .flat_map(|r| (0..6).flat_map(move |c| (0..3).map(move |b| value(r, c, b))))
                .collect();
            reference_inputs.push(json!({"dtype": dtype_name(dtype), "shape": [5,6,3], "pixels": pixels,
            "source_transform": [10.,2.,0.,-5.,0.,3.], "source_crs": "EPSG:4326", "destination_shape": [6,7],
            "destination_transform": [10.5,2.,0.,-5.75,0.,3.], "destination_crs":"EPSG:4326", "interpolation": format!("{interpolation:?}")}));
        }
    }
    let reference = gdal(&reference_inputs);
    let mut comparisons = 0;
    for (di, dtype) in [DataType::U8, DataType::U16, DataType::F32]
        .into_iter()
        .enumerate()
    {
        if selected_type.is_some_and(|selected| selected != dtype) {
            continue;
        }
        eprintln!("Independent image comparison type: {}", dtype_name(dtype));
        for (ii, interp) in [Interpolation::Nearest, Interpolation::Bilinear]
            .into_iter()
            .enumerate()
        {
            for masked in [false, true] {
                for layout in 0..4 {
                    for signed_center in [false, true] {
                        let x = if signed_center {
                            [18_f32, 99., 10.]
                        } else {
                            [10_f32, 99., 18.]
                        };
                        let y = if signed_center {
                            [7_f64, 99., 99., -5.]
                        } else {
                            [-5_f64, 99., 99., 7.]
                        };
                        let geometry = GeolocationGrid::new(
                            Coordinates::SeparableAxes {
                                x: CoordinateView::from_slice(&x, 2, 1, 12, 8).unwrap(),
                                y: CoordinateView::from_slice(&y, 2, 1, 32, 24).unwrap(),
                            },
                            6,
                            5,
                            &crs,
                            Registration::new(
                                if signed_center { [6.; 2] } else { [0.; 2] },
                                if signed_center { [-4.; 2] } else { [4.; 2] },
                                if signed_center {
                                    RegistrationConvention::PixelCenter
                                } else {
                                    RegistrationConvention::PixelCorner
                                },
                            )
                            .unwrap(),
                            None,
                        )
                        .unwrap();
                        let ss = strides(layout, 6, 5, 3, dtype.size());
                        let ds = strides((layout + 1) % 4, 7, 6, 3, dtype.size());
                        let mut bytes = vec![0xcdu8; extent([5, 6, 3], ss, dtype)];
                        for r in 0..5 {
                            for c in 0..6 {
                                for b in 0..3 {
                                    store(
                                        &mut bytes,
                                        r * ss[0] + c * ss[1] + b * ss[2],
                                        if masked && r == 2 && c == 2 && b == 1 {
                                            0
                                        } else {
                                            value(r, c, b)
                                        },
                                        dtype,
                                    );
                                }
                            }
                        }
                        let source = upload(&bytes, stream.raw());
                        let destination = upload(
                            &vec![0xa5u8; extent([6, 7, 3], ds, dtype) + 32],
                            stream.raw(),
                        );
                        let status = DeviceAllocation::new(44);
                        let validity = upload(&[0xa0u8; 8], stream.raw());
                        let mut source_bits = [0xffu8; 4];
                        source_bits[9 / 8] &= !(1 << (9 % 8));
                        let source_validity = upload(&source_bits, stream.raw());
                        for modes in [[0, 0], [1, 1], [2, 1]] {
                            if instrumented && modes != [[0, 0], [1, 1], [2, 1]][layout % 3] {
                                continue;
                            }
                            with_residency(geometry, modes, stream.raw(), |g| {
                                let mut opts = options(interp);
                                opts.output_fill = 11.;
                                opts.source_nodata = masked.then_some(0.);
                                let plan = CudaPlan::new(
                                    g,
                                    GeoGrid::new(7, 6, [10.5, 2., 0., -5.75, 0., 3.]).unwrap(),
                                    "EPSG:4326",
                                    3,
                                    dtype,
                                    opts,
                                    None,
                                )
                                .unwrap();
                                for tiled in [false, true] {
                                    let prepared = plan
                                        .prepare(
                                            context,
                                            if tiled { 12 } else { 42 },
                                            [4, 8, 12, 4][layout] << 20,
                                            stream.raw(),
                                        )
                                        .unwrap();
                                    assert_eq!(prepared.memory().workers, [1, 2, 4, 1][layout]);
                                    assert_eq!(prepared.arena_offset % 16, 0);
                                    let origins: Vec<_> = if tiled {
                                        (0..6)
                                            .step_by(4)
                                            .flat_map(|y| (0..7).step_by(3).map(move |x| (x, y)))
                                            .collect()
                                    } else {
                                        vec![(0, 0)]
                                    };
                                    for (ox, oy) in origins {
                                        let (w, h) = if tiled {
                                            ((7 - ox).min(3), (6 - oy).min(4))
                                        } else {
                                            (7, 6)
                                        };
                                        let initial = vec![0xa5u8; destination.bytes];
                                        let initial_status = [0xa5u8; 44];
                                        let initial_bits = [0xa0u8; 8];
                                        for (target, bytes) in [
                                            (&destination, initial.as_slice()),
                                            (&status, initial_status.as_slice()),
                                            (&validity, initial_bits.as_slice()),
                                        ] {
                                            cuda::cuda_copy_async(
                                                target.pointer,
                                                bytes.as_ptr().cast(),
                                                bytes.len(),
                                                1,
                                                stream.raw(),
                                                "reset tile guards",
                                            )
                                            .unwrap();
                                        }
                                        let mut execution = unsafe {
                                            prepared.enqueue(
                                                CudaIo {
                                                    source: RasterView::from_raw(
                                                        source.pointer.cast(),
                                                        source.bytes,
                                                        6,
                                                        5,
                                                        3,
                                                        ss[0],
                                                        ss[1],
                                                        ss[2],
                                                        dtype,
                                                        Residency::CudaDevice,
                                                    )
                                                    .unwrap(),
                                                    destination: RasterViewMut::from_raw(
                                                        destination.pointer.cast::<u8>().add(16),
                                                        destination.bytes - 32,
                                                        w,
                                                        h,
                                                        3,
                                                        ds[0],
                                                        ds[1],
                                                        ds[2],
                                                        dtype,
                                                        Residency::CudaDevice,
                                                    )
                                                    .unwrap(),
                                                    source_validity: if masked {
                                                        source_validity.pointer.cast()
                                                    } else {
                                                        std::ptr::null()
                                                    },
                                                    source_validity_extent: if masked {
                                                        4
                                                    } else {
                                                        0
                                                    },
                                                    destination_validity: validity
                                                        .pointer
                                                        .cast::<u8>()
                                                        .add(1),
                                                    destination_validity_extent: 6,
                                                    status: status.pointer.cast::<u8>().add(1),
                                                    status_extent: 42,
                                                    destination_origin: (ox, oy),
                                                },
                                                stream.raw(),
                                                &[],
                                            )
                                        }
                                        .unwrap();
                                        execution.wait().unwrap();
                                        let out = read(
                                            destination.pointer.cast::<u8>(),
                                            destination.bytes,
                                            stream.raw(),
                                        );
                                        let statuses =
                                            read(status.pointer.cast::<u8>(), 44, stream.raw());
                                        let bits =
                                            read(validity.pointer.cast::<u8>(), 8, stream.raw());
                                        let mut expected_out = initial;
                                        let mut expected_status = initial_status;
                                        let mut expected_bits = initial_bits;
                                        for r in 0..h {
                                            for c in 0..w {
                                                let (expected_status_value, _) =
                                                    model(oy + r, ox + c, 0, masked, interp, dtype);
                                                let index = r * w + c;
                                                expected_status[1 + index] = expected_status_value;
                                                let mask = 1 << (index % 8);
                                                if expected_status_value == 0 {
                                                    expected_bits[1 + index / 8] |= mask;
                                                } else {
                                                    expected_bits[1 + index / 8] &= !mask;
                                                }
                                                for b in 0..3 {
                                                    let (_, expected) = model(
                                                        oy + r,
                                                        ox + c,
                                                        b,
                                                        masked,
                                                        interp,
                                                        dtype,
                                                    );
                                                    let offset =
                                                        16 + r * ds[0] + c * ds[1] + b * ds[2];
                                                    let actual = sample(&out, offset, dtype);
                                                    assert_eq!(actual, expected, "input-derived tile {tiled} origin({ox},{oy}) row{r} col{c} band{b} {dtype:?} {interp:?} masked={masked}");
                                                    match dtype {
                                                        DataType::F32 => expected_out
                                                            [offset..offset + 4]
                                                            .copy_from_slice(
                                                                &(expected as f32).to_ne_bytes(),
                                                            ),
                                                        _ => store(
                                                            &mut expected_out,
                                                            offset,
                                                            expected as u64,
                                                            dtype,
                                                        ),
                                                    }
                                                    if !masked {
                                                        assert_eq!(actual, reference[di*2+ii]["pixels"][((oy+r)*7+ox+c)*3+b].as_f64().unwrap(), "pinned GDAL absolute destination pixel");
                                                    }
                                                    comparisons += 1;
                                                }
                                            }
                                        }
                                        assert_eq!(
                                            out, expected_out,
                                            "complete destination backing and stride guards"
                                        );
                                        assert_eq!(
                                            statuses, expected_status,
                                            "tile statuses and guards"
                                        );
                                        assert_eq!(
                                            bits, expected_bits,
                                            "tile validity, unused bits and guards"
                                        );
                                        execution.close().unwrap();
                                    }
                                }
                            });
                        }
                    }
                }
            }
        }
    }
    assert!(comparisons > 0);
    eprintln!("Independent whole-image CUDA comparisons: {comparisons}");
}

#[test]
#[ignore = "requires admitted CUDA and pinned GDAL3.8.4; complete CRS composition"]
fn nonidentity_crs_coordinates_and_complete_samples() {
    let stream = TestStream::non_blocking();
    let context = cuda::current_context().unwrap();
    let pixels: Vec<f32> = (0..4)
        .flat_map(|r| {
            (0..4).flat_map(move |c| (0..3).map(move |b| (100 * r + 3 * c + 7 * b) as f32))
        })
        .collect();
    let cases:Vec<Value>=[Interpolation::Nearest,Interpolation::Bilinear].into_iter().map(|interp| json!({
        "dtype":"F32","shape":[4,4,3],"pixels":pixels,"source_transform":[0.,100000.,0.,0.,0.,100000.],
        "source_crs":"EPSG:3857","destination_shape":[1,1],"destination_transform":[0.75,0.5,0.,0.75,0.,0.5],
        "destination_crs":"EPSG:4326","interpolation":format!("{interp:?}"),"queries":[[1.,1.]],
    })).collect();
    let expected = gdal(&cases);
    let crs = crate::Crs::from_epsg(3857).unwrap();
    let axis = [0., 200000.];
    let geometry = GeolocationGrid::new(
        Coordinates::SeparableAxes {
            x: CoordinateView::from_slice(&axis, 2, 1, 16, 8).unwrap(),
            y: CoordinateView::from_slice(&axis, 2, 1, 16, 8).unwrap(),
        },
        4,
        4,
        &crs,
        Registration::new([0.; 2], [2.; 2], RegistrationConvention::PixelCorner).unwrap(),
        None,
    )
    .unwrap();
    let source = upload(&pixels, stream.raw());
    let destination = DeviceAllocation::new(12);
    let status = DeviceAllocation::new(1);
    let validity = upload(&[0xacu8], stream.raw());
    for (i, interp) in [Interpolation::Nearest, Interpolation::Bilinear]
        .into_iter()
        .enumerate()
    {
        let plan = CudaPlan::new(
            geometry,
            GeoGrid::new(1, 1, [0.75, 0.5, 0., 0.75, 0., 0.5]).unwrap(),
            "EPSG:4326",
            3,
            DataType::F32,
            options(interp),
            None,
        )
        .unwrap();
        let prepared = plan.prepare(context, 1, 4 << 20, 0).unwrap();
        assert!(
            !prepared.memory().coordinate_preparation.is_null(),
            "nonidentity coordinate owner was prepared"
        );
        cuda_ok(
            unsafe { cuda::synchronize(stream.0) },
            "establish nonidentity input readiness before legacy enqueue",
        );
        let (submitted, allocations) = crate::test_alloc::counted_allocations(|| unsafe {
            prepared.enqueue(
                CudaIo {
                    source: RasterView::from_raw(
                        source.pointer.cast(),
                        source.bytes,
                        4,
                        4,
                        3,
                        48,
                        12,
                        4,
                        DataType::F32,
                        Residency::CudaDevice,
                    )
                    .unwrap(),
                    destination: RasterViewMut::from_raw(
                        destination.pointer.cast(),
                        12,
                        1,
                        1,
                        3,
                        12,
                        12,
                        4,
                        DataType::F32,
                        Residency::CudaDevice,
                    )
                    .unwrap(),
                    source_validity: std::ptr::null(),
                    source_validity_extent: 0,
                    destination_validity: validity.pointer.cast(),
                    destination_validity_extent: 1,
                    status: status.pointer.cast(),
                    status_extent: 1,
                    destination_origin: (0, 0),
                },
                0,
                &[],
            )
        });
        assert_eq!(allocations, 0, "nonidentity raster Rust enqueue allocation");
        let mut execution = submitted.unwrap();
        execution.wait().unwrap();
        let receipt = execution.receipt().unwrap();
        assert_eq!(receipt.coordinate_operations, 1);
        assert!(receipt.complete);
        assert_eq!(read(status.pointer.cast::<u8>(), 1, stream.raw()), [0]);
        assert_eq!(read(validity.pointer.cast::<u8>(), 1, stream.raw()), [0xad]);
        let x = prepared.workspace.as_ptr().cast::<f64>();
        let actual = [
            read(x, 1, stream.raw())[0],
            read(unsafe { x.add(prepared.maximum_pixels) }, 1, stream.raw())[0],
        ];
        // The coordinate owner's one-micrometre horizontal bound becomes 1e-11
        // source pixels under the exact 100000 metres/pixel registration.
        for (k, actual) in actual.iter().enumerate() {
            let expected = expected[i]["coordinates"][0][k].as_f64().unwrap() / 100000.;
            assert!(
                (actual - expected).abs() <= 1e-11,
                "projected source axis{k}: {actual} vs {expected}"
            );
        }
        for (band, actual) in read(destination.pointer.cast::<f32>(), 3, stream.raw())
            .into_iter()
            .enumerate()
        {
            let reference = expected[i]["pixels"][band].as_f64().unwrap() as f32;
            let lo = f32::from_bits(reference.to_bits() - 1);
            let hi = f32::from_bits(reference.to_bits() + 1);
            assert!(
                lo <= actual && actual <= hi,
                "complete CRS GDAL sample {band}: {actual} vs {reference}"
            );
        }
        execution.close().unwrap();
    }
}

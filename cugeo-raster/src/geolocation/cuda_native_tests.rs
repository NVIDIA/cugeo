// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// On-demand CUDA qualification against the generated independent exact corpus.
use super::{
    cudaMemsetAsync, cugeo_raster_geolocation_inverse_launch, CudaIo, CudaPlan, CudaPrepared,
    InverseDetail, WorkerReport,
};
use crate::codec_test_support::{cuda_ok, DeviceAllocation, TestStream};
use crate::cuda;
use crate::geolocation::cell::cell_tests::{fixture, with_fixture_geometry};
use crate::geolocation::numeric::{SourceAxis, SourceBoundary};
use crate::geolocation::{CoordinateView, Coordinates, GeolocationGrid, RegistrationConvention};
use crate::memory::{RasterView, RasterViewMut, Residency};
use crate::Interpolation;
use crate::{DataType, GeoGrid, WarpOptions};
use std::cmp::Ordering;
use std::ffi::c_void;
use std::mem::size_of;
use std::rc::Rc;

static PEAK_SLOTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

struct CompletionFixture {
    id: &'static str,
    query: [u64; 2],
    requested: Interpolation,
    kind: &'static str,
    required: bool,
    tight: [[u64; 2]; 2],
    envelope: [[u64; 2]; 2],
    footprint: [[u64; 2]; 2],
    values: [u64; 4],
    pixels: [[u64; 2]; 3],
}
#[allow(dead_code)]
struct BoundaryFixture {
    solver: &'static str,
    nodes: [[u64; 2]; 4],
    query: [u64; 2],
    k: usize,
    parameter: u64,
    physical: [u64; 2],
    edge_bounds: [u64; 2],
    axis: SourceAxis,
    edge: SourceBoundary,
    expected: Ordering,
}
#[allow(dead_code)]
mod reference {
    use super::{
        BoundaryFixture, CompletionFixture, Interpolation, Ordering, SourceAxis, SourceBoundary,
    };
    include!("../../tests/data/geolocation_encoded/completion.rs");
    pub(super) fn completion_fixtures() -> &'static [CompletionFixture] {
        COMPLETION
    }
}
use reference::completion_fixtures;

fn read<T: Copy + Default>(pointer: *const T, n: usize, stream: usize) -> Vec<T> {
    let mut out = vec![T::default(); n];
    cuda::cuda_copy_async(
        out.as_mut_ptr().cast(),
        pointer.cast(),
        n * size_of::<T>(),
        2,
        stream,
        "read device qualification",
    )
    .unwrap();
    cuda_ok(
        unsafe { cuda::synchronize(stream as *mut c_void) },
        "complete qualification read",
    );
    out
}
fn map(
    p: &CudaPrepared<'_>,
    query: [f64; 2],
    stream: usize,
) -> ([f64; 2], u8, [[f64; 2]; 2], InverseDetail) {
    let x = p.workspace.as_ptr() as *mut f64;
    let y = unsafe { x.add(p.maximum_pixels) };
    let status = unsafe { y.add(p.maximum_pixels).cast::<u8>() };
    let bounds = DeviceAllocation::new(4 * size_of::<f64>());
    let reason = DeviceAllocation::new(size_of::<InverseDetail>());
    cuda::cuda_copy_async(
        x.cast(),
        query.as_ptr().cast(),
        8,
        1,
        stream,
        "upload exact X query",
    )
    .unwrap();
    cuda::cuda_copy_async(
        y.cast(),
        unsafe { query.as_ptr().add(1).cast() },
        8,
        1,
        stream,
        "upload exact Y query",
    )
    .unwrap();
    cuda_ok(
        unsafe { cudaMemsetAsync(status.cast(), 0, 1, stream as *mut c_void) },
        "initialize inverse status",
    );
    cuda_ok(
        unsafe {
            cugeo_raster_geolocation_inverse_launch(
                &p.grid,
                x,
                y,
                status,
                bounds.pointer.cast(),
                reason.pointer.cast(),
                1,
                p.workers,
                p.workspace.as_ptr().add(p.arena_offset) as *mut c_void,
                p.workspace.as_ptr().add(p.reports_offset) as *mut WorkerReport,
                p.plan.sampler.sampling() as u32,
                stream,
            )
        },
        "launch inverse",
    );
    cuda_ok(
        unsafe { cuda::synchronize(stream as *mut c_void) },
        "complete inverse",
    );
    let reports = read(
        unsafe {
            p.workspace
                .as_ptr()
                .add(p.reports_offset)
                .cast::<WorkerReport>()
        },
        p.workers,
        stream,
    );
    PEAK_SLOTS.fetch_max(
        reports
            .iter()
            .map(|r| r.peak_slots as usize)
            .max()
            .unwrap_or(0),
        std::sync::atomic::Ordering::Relaxed,
    );
    assert!(
        reports.iter().all(|r| r.exhausted == 0),
        "actual expansion storage exhausted"
    );
    let b = read(bounds.pointer.cast::<f64>(), 4, stream);
    (
        [read(x, 1, stream)[0], read(y, 1, stream)[0]],
        read(status, 1, stream)[0],
        [[b[0], b[1]], [b[2], b[3]]],
        read(reason.pointer.cast::<InverseDetail>(), 1, stream)[0],
    )
}

fn refinement_limit_case(stream: usize) {
    // X=uv, Y=u-e*v+(1+e)uv; q=(2^-280,0), e=2^-140.
    // The eliminant is u²+(1+e)2^-280*u-2^-420. Its positive
    // root lies in (2^-211,2^-209), v in (2^-71,2^-69); its
    // negative root is outside. Both recovery denominators cross the initial
    // bracket for more than128 bisections, so no source certificate is supplied.
    let x = [0., 0., 0., 1.];
    let y = [0., 1., -2_f64.powi(-140), 2.];
    let crs = crate::Crs::from_epsg(4326).unwrap();
    let g = GeolocationGrid::new(
        Coordinates::Dense {
            x: CoordinateView::from_slice(&x, 2, 2, 16, 8).unwrap(),
            y: CoordinateView::from_slice(&y, 2, 2, 16, 8).unwrap(),
        },
        2,
        2,
        &crs,
        crate::geolocation::Registration::new(
            [0.; 2],
            [1.; 2],
            RegistrationConvention::PixelCorner,
        )
        .unwrap(),
        None,
    )
    .unwrap();
    for interpolation in [Interpolation::Nearest, Interpolation::Bilinear] {
        let plan = CudaPlan::new(
            g,
            GeoGrid::new(1, 1, [0., 1., 0., 0., 0., 1.]).unwrap(),
            "EPSG:4326",
            1,
            DataType::F32,
            options(interpolation),
            None,
        )
        .unwrap();
        let prepared = plan
            .prepare(cuda::current_context().unwrap(), 1, 4 << 20, stream)
            .unwrap();
        let (coordinate, status, bounds, detail) = map(&prepared, [2_f64.powi(-280), 0.], stream);
        assert_eq!(status, 3, "work-limited eligible root remains unresolved");
        assert_eq!(
            detail.reason, 8,
            "actual device refinement must report WorkLimit"
        );
        assert!(coordinate.iter().all(|v| v.is_nan()));
        assert!(bounds.iter().flatten().all(|v| v.is_nan()));
    }
}

#[test]
#[ignore = "requires admitted CUDA hardware; geolocation CUDA qualification"]
fn exact_completion_corpus_cuda() {
    let instrumented = std::env::var_os("CUGEO_RASTER_GEOLOCATION_SANITIZER").is_some();
    let stream = TestStream::non_blocking();
    let context = cuda::current_context().unwrap();
    refinement_limit_case(stream.raw());
    let mut compared = 0;
    let mut valid = 0;
    let mut sample_bounds = 0;
    let mut required = 0;
    for f in completion_fixtures() {
        for (expanded, padded) in [(false, false), (false, true), (true, false)] {
            with_fixture_geometry(fixture(f.id), expanded, padded, |g| {
                for rx in 0..3 {
                    for ry in 0..3 {
                        if instrumented && (expanded || padded || rx != 0 || ry != 0) {
                            continue;
                        }
                        with_residency(g, [rx, ry], stream.raw(), |g| {
                            let plan = CudaPlan::new(
                                g,
                                GeoGrid::new(1, 1, [0., 1., 0., 0., 0., 1.]).unwrap(),
                                "EPSG:4326",
                                1,
                                DataType::F32,
                                WarpOptions {
                                    interpolation: f.requested,
                                    nodata_policy: crate::warp::NodataPolicy::AnyBand,
                                    invalid_output_policy: crate::warp::InvalidOutputPolicy::Fill,
                                    source_nodata: None,
                                    output_fill: 0.0,
                                },
                                None,
                            )
                            .unwrap();
                            let prepared = plan.prepare(context, 1, 4 << 20, stream.raw()).unwrap();
                            let (coordinate, status, bounds, detail) =
                                map(&prepared, f.query.map(f64::from_bits), stream.raw());
                            let reason = detail.reason;
                            let proof = match f.kind {
                                "Sample" => 0,
                                "Absent" => 1,
                                "Ambiguous" => 2,
                                "Outside" => 3,
                                "Unresolved" => 4,
                                _ => panic!("unknown exact proof"),
                            };
                            assert_eq!(
                                detail.classification, proof,
                                "{} {:?} exact proof classification, reason={reason}",
                                f.id, f.requested
                            );
                            let expected = match f.kind {
                                "Sample" => 0,
                                "Outside" | "Absent" => 1,
                                "Ambiguous" | "Unresolved" => 3,
                                kind => panic!("unknown independent completion {kind}"),
                            };
                            assert_eq!(status, expected, "{} {:?} expanded={expanded} padded={padded} coordinate={coordinate:?} reason={reason}", f.id, f.requested);
                            compared += 1;
                            required += usize::from(f.required);
                            if status == 0 {
                                valid += 1;
                                for k in 0..2 {
                                    let [lo, hi] = f.tight[k].map(f64::from_bits);
                                    let [el, eh] = f.envelope[k].map(f64::from_bits);
                                    assert!(
                                        bounds[k][0] <= lo && hi <= bounds[k][1],
                                        "{} exact source {k}: {:?}",
                                        f.id,
                                        bounds[k]
                                    );
                                    assert!(
                                        el <= bounds[k][0] && bounds[k][1] <= eh,
                                        "{} source enclosure quality {k}",
                                        f.id
                                    );
                                    if bounds[k][0] == bounds[k][1] {
                                        assert_eq!(
                                            coordinate[k], bounds[k][0],
                                            "{} singleton {k}",
                                            f.id
                                        );
                                    } else {
                                        let bits = coordinate[k].to_bits();
                                        assert!(
                                            f64::from_bits(bits - 1) <= bounds[k][0]
                                                && bounds[k][1] <= f64::from_bits(bits + 1),
                                            "{} quantum {k}",
                                            f.id
                                        );
                                    }
                                    let extent = g.source_shape()[1 - k];
                                    let actual = if prepared.plan.sampler.sampling()
                                        == Interpolation::Nearest
                                    {
                                        [coordinate[k].floor() as u64; 2]
                                    } else {
                                        let (l, h, _) =
                                            crate::warp::bilinear_axis(coordinate[k], extent)
                                                .unwrap();
                                        [l as u64, h as u64]
                                    };
                                    assert_eq!(
                                        actual, f.footprint[k],
                                        "{} stable footprint {k}",
                                        f.id
                                    );
                                }
                                let shape = g.source_shape();
                                if prepared.plan.sampler.sampling() == Interpolation::Bilinear
                                    && !expanded
                                    && !padded
                                    && rx == 0
                                    && ry == 0
                                    && shape.iter().all(|n| *n <= 64)
                                {
                                    sampler_bound(&prepared, f, stream.raw());
                                    sample_bounds += 1;
                                }
                            } else {
                                assert!(coordinate.iter().all(|x| x.is_nan()));
                            }
                        });
                    }
                }
            });
        }
    }
    assert!(
        compared > 0 && valid > 0 && sample_bounds > 0 && required > 0,
        "empty independent CUDA comparison"
    );
    eprintln!(
        "Independent device sampler output bounds: {sample_bounds}; required queries: {required}"
    );
    eprintln!("CUDA exact completion: {compared} queries, {valid} certified coordinates, peak {} expansion slots", PEAK_SLOTS.load(std::sync::atomic::Ordering::Relaxed));
    analytic_branch_domain_cases(context, stream.raw());
}

fn analytic_branch_domain_cases(context: usize, stream: usize) {
    let mut compared = 0;
    crate::geolocation::inverse_analytic_tests::with_fields(|grid, queries, expected| {
        for interpolation in [Interpolation::Nearest, Interpolation::Bilinear] {
            let plan = CudaPlan::new(
                grid,
                GeoGrid::new(1, 1, [0., 1., 0., 0., 0., 1.]).unwrap(),
                "EPSG:32631",
                1,
                DataType::F32,
                options(interpolation),
                None,
            )
            .unwrap();
            let prepared = plan.prepare(context, 1, 4 << 20, stream).unwrap();
            let [height, width] = grid.source_shape();
            for (&query, &point) in queries.iter().zip(expected) {
                let (coordinate, status, _, _) = map(&prepared, query, stream);
                let inside = point[0] >= 0.
                    && point[0] < width as f64
                    && point[1] >= 0.
                    && point[1] < height as f64;
                assert_eq!(
                    status,
                    if inside { 0 } else { 1 },
                    "{interpolation:?}: {point:?}"
                );
                if inside {
                    for axis in 0..2 {
                        assert!(
                            (coordinate[axis] - point[axis]).abs() <= 2e-10,
                            "source-pixel coordinate {axis}: {coordinate:?} vs {point:?}"
                        );
                    }
                } else {
                    assert!(coordinate.iter().all(|v| v.is_nan()));
                }
                compared += 1;
            }
        }
    });
    assert!(compared > 0);
    eprintln!("independent CUDA registered inverse queries compared: {compared}");
}

fn options(interpolation: Interpolation) -> WarpOptions {
    WarpOptions {
        interpolation,
        nodata_policy: crate::warp::NodataPolicy::AnyBand,
        invalid_output_policy: crate::warp::InvalidOutputPolicy::Fill,
        source_nodata: None,
        output_fill: -999.,
    }
}
fn upload<T>(values: &[T], stream: usize) -> DeviceAllocation {
    let data = DeviceAllocation::new(std::mem::size_of_val(values));
    cuda::cuda_copy_async(
        data.pointer,
        values.as_ptr().cast(),
        data.bytes,
        1,
        stream,
        "upload test samples",
    )
    .unwrap();
    data
}
fn sample_geometry(
    g: GeolocationGrid<'_>,
    query: [f64; 2],
    exact: [f64; 2],
    interpolation: Interpolation,
    stream: usize,
    producer: usize,
) -> Vec<f32> {
    let [height, width] = g.source_shape();
    let bands = 3;
    let values: Vec<f32> = (0..height)
        .flat_map(|row| {
            (0..width).flat_map(move |col| {
                (0..bands).map(move |band| (100 * row + 3 * col + 7 * band) as f32)
            })
        })
        .collect();
    let source = DeviceAllocation::new(std::mem::size_of_val(values.as_slice()));
    let destination = DeviceAllocation::new(bands * 4);
    let status = DeviceAllocation::new(1);
    let validity = upload(&[0xaau8], producer);
    let context = cuda::current_context().unwrap();
    let mut ready = cuda::CudaEvent::create(context, "create independent producer event").unwrap();
    let grid = GeoGrid::new(1, 1, [query[0] - 0.5, 1., 0., query[1] - 0.5, 0., 1.]).unwrap();
    // Encoded query admission is checked before testing the inverse: these
    // subtractions and additions must deliver the original exact binary inputs.
    assert_eq!([grid.transform[0] + 0.5, grid.transform[3] + 0.5], query);
    let plan = CudaPlan::new(
        g,
        grid,
        "EPSG:4326",
        bands,
        DataType::F32,
        options(interpolation),
        None,
    )
    .unwrap();
    let prepared = plan.prepare(context, 1, 4 << 20, stream).unwrap();
    cuda::cuda_copy_async(
        source.pointer,
        values.as_ptr().cast(),
        source.bytes,
        1,
        producer,
        "produce image after preparation",
    )
    .unwrap();
    ready.record(producer, "record image producer").unwrap();
    let (submitted, allocations) = crate::test_alloc::counted_allocations(|| unsafe {
        prepared.enqueue(
            CudaIo {
                source: RasterView::from_raw(
                    source.pointer.cast(),
                    source.bytes,
                    width,
                    height,
                    bands,
                    width * bands * 4,
                    bands * 4,
                    4,
                    DataType::F32,
                    Residency::CudaDevice,
                )
                .unwrap(),
                destination: RasterViewMut::from_raw(
                    destination.pointer.cast(),
                    destination.bytes,
                    1,
                    1,
                    bands,
                    bands * 4,
                    bands * 4,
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
            stream,
            &[ready.raw() as usize],
        )
    });
    assert_eq!(allocations, 0, "raster Rust enqueue must not allocate");
    let mut execution = submitted.unwrap();
    // The execution must retain the preparation after both public aliases end.
    let weak = Rc::downgrade(&prepared);
    drop(plan);
    drop(prepared);
    assert!(weak.upgrade().is_some());
    let _ = execution.query().unwrap();
    execution.wait().unwrap();
    assert_eq!(
        execution.receipt().unwrap().borrowed_io_span_bytes,
        source.bytes + destination.bytes + status.bytes + validity.bytes
    );
    assert_eq!(read(status.pointer.cast::<u8>(), 1, stream), [0]);
    assert_eq!(read(validity.pointer.cast::<u8>(), 1, stream), [0xab]);
    let p = &execution.prepared;
    let map = p.workspace.as_ptr().cast::<f64>();
    let actual = [
        read(map, 1, stream)[0],
        read(unsafe { map.add(p.maximum_pixels) }, 1, stream)[0],
    ];
    let result = read(destination.pointer.cast::<f32>(), bands, stream);
    let expected: Vec<f32> = (0..bands)
        .map(|band| {
            if interpolation == Interpolation::Nearest {
                (100. * exact[1].floor() + 3. * exact[0].floor() + 7. * band as f64) as f32
            } else {
                (100. * (exact[1] - 0.5).clamp(0., (height - 1) as f64)
                    + 3. * (exact[0] - 0.5).clamp(0., (width - 1) as f64)
                    + 7. * band as f64) as f32
            }
        })
        .collect();
    assert_eq!(
        result, expected,
        "independent affine image at exact input root"
    );
    for k in 0..2 {
        if exact[k].fract() == 0.0 {
            assert_eq!(
                actual[k], exact[k],
                "exact certified integer source boundary"
            );
        }
        let b = exact[k].to_bits();
        assert!(
            f64::from_bits(b - 1) <= actual[k] && actual[k] <= f64::from_bits(b + 1),
            "device materialization axis{k}: {actual:?} vs {exact:?}"
        );
    }
    execution.close().unwrap();
    drop(execution);
    assert!(weak.upgrade().is_none());
    result
}

#[test]
#[ignore = "requires admitted CUDA hardware; native geolocation sampler qualification"]
fn singleton_materialization_through_shared_cuda_sampler() {
    let producer = TestStream::non_blocking();
    let consumer = TestStream::non_blocking();
    let crs = crate::Crs::from_epsg(4326).unwrap();
    let d = 2_f64.powi(-27);
    let x = [1., -1., 0.5, -0.5];
    let y = [0., 3., 3. * d, 3. * (1. + d)];
    let geometry = GeolocationGrid::new(
        Coordinates::Dense {
            x: CoordinateView::from_slice(&x, 2, 2, 16, 8).unwrap(),
            y: CoordinateView::from_slice(&y, 2, 2, 16, 8).unwrap(),
        },
        2,
        2,
        &crs,
        super::super::Registration::new([0.; 2], [1.; 2], RegistrationConvention::PixelCorner)
            .unwrap(),
        None,
    )
    .unwrap();
    // Eliminating the encoded query gives u=1/2±d; substitution gives
    // v=1 and 3 respectively. Only (1/2+d,1) lies in the closed physical domain.
    for stream in [0, 1, 2, consumer.raw()] {
        for interpolation in [Interpolation::Bilinear, Interpolation::Nearest] {
            for rx in 0..3 {
                for ry in 0..3 {
                    with_residency(geometry, [rx, ry], producer.raw(), |geometry| {
                        sample_geometry(
                            geometry,
                            [-d, 1.5 + 6. * d],
                            [0.5 + d, 1.],
                            interpolation,
                            stream,
                            producer.raw(),
                        )
                    });
                }
            }
        }
    }
    let x = [
        0x4028516872b020c5u64,
        0x402856872b020c4a,
        0x40285ba5e353f7cf,
        0x4028516872b020c5,
        0x402856872b020c4b,
        0x40285ba5e353f7ce,
        0x4028516872b020c4,
        0x402856872b020c4a,
        0x40285ba5e353f7cf,
    ]
    .map(f64::from_bits);
    let y = [
        0x4046c5604189374cu64,
        0x4046c5604189374c,
        0x4046c5604189374c,
        0x4046c4189374bc6b,
        0x4046c4189bd8383b,
        0x4046c418a43bb40c,
        0x4046c2d0e5604189,
        0x4046c2d0f627392a,
        0x4046c2d106ee30ca,
    ]
    .map(f64::from_bits);
    let geometry = GeolocationGrid::new(
        Coordinates::Dense {
            x: CoordinateView::from_slice(&x, 3, 3, 24, 8).unwrap(),
            y: CoordinateView::from_slice(&y, 3, 3, 24, 8).unwrap(),
        },
        40,
        40,
        &crs,
        super::super::Registration::new([0.; 2], [10.; 2], RegistrationConvention::PixelCenter)
            .unwrap(),
        None,
    )
    .unwrap();
    // This query is the encoded interior node itself, registered at 10*(1+0.5).
    // The independent exact corpus regression proves it is the only source root.
    for stream in [0, 1, 2, consumer.raw()] {
        for interpolation in [Interpolation::Bilinear, Interpolation::Nearest] {
            for rx in 0..3 {
                for ry in 0..3 {
                    with_residency(geometry, [rx, ry], producer.raw(), |geometry| {
                        sample_geometry(
                            geometry,
                            [x[4], y[4]],
                            [15., 15.],
                            interpolation,
                            stream,
                            producer.raw(),
                        )
                    });
                }
            }
        }
    }
}

extern "C" {
    fn cudaHostAlloc(pointer: *mut *mut c_void, bytes: usize, flags: u32) -> i32;
    fn cudaFreeHost(pointer: *mut c_void) -> i32;
}
struct PinnedField(*mut c_void);
impl Drop for PinnedField {
    fn drop(&mut self) {
        cuda_ok(
            unsafe { cudaFreeHost(self.0) },
            "free pinned coordinate test field",
        );
    }
}
enum FieldStorage {
    Device(DeviceAllocation),
    Pinned(PinnedField),
}
fn with_residency<T>(
    g: GeolocationGrid<'_>,
    modes: [u8; 2],
    stream: usize,
    consume: impl FnOnce(GeolocationGrid<'_>) -> T,
) -> T {
    let (Coordinates::Dense { x, y } | Coordinates::SeparableAxes { x, y }) = g.coordinates();
    let original = [x, y];
    let owners: [Option<FieldStorage>; 2] = std::array::from_fn(|k| match modes[k] {
        0 => None,
        1 => {
            let d = DeviceAllocation::new(original[k].extent_bytes());
            cuda::cuda_copy_async(
                d.pointer,
                original[k].as_ptr().cast(),
                d.bytes,
                1,
                stream,
                "produce borrowed device coordinates",
            )
            .unwrap();
            Some(FieldStorage::Device(d))
        }
        2 => {
            let mut p = std::ptr::null_mut();
            cuda_ok(
                unsafe { cudaHostAlloc(&mut p, original[k].extent_bytes(), 0) },
                "allocate pinned coordinates",
            );
            unsafe {
                std::ptr::copy_nonoverlapping(
                    original[k].as_ptr(),
                    p.cast::<u8>(),
                    original[k].extent_bytes(),
                )
            };
            Some(FieldStorage::Pinned(PinnedField(p)))
        }
        _ => panic!("unknown coordinate test residency"),
    });
    let views = std::array::from_fn::<_, 2, _>(|k| {
        let (pointer, residency) = match &owners[k] {
            None => (original[k].as_ptr(), Residency::Host),
            Some(FieldStorage::Device(d)) => (d.pointer.cast_const().cast(), Residency::CudaDevice),
            Some(FieldStorage::Pinned(p)) => (p.0.cast_const().cast(), Residency::PinnedHost),
        };
        let [h, w] = original[k].shape();
        let [rs, cs] = original[k].strides_bytes();
        unsafe {
            CoordinateView::from_raw(
                pointer,
                original[k].extent_bytes(),
                w,
                h,
                rs,
                cs,
                original[k].dtype(),
                residency,
            )
        }
        .unwrap()
    });
    let [x, y] = views;
    let coordinates = if matches!(g.coordinates(), Coordinates::Dense { .. }) {
        Coordinates::Dense { x, y }
    } else {
        Coordinates::SeparableAxes { x, y }
    };
    let [h, w] = g.source_shape();
    consume(
        GeolocationGrid::new(coordinates, w, h, g.crs(), g.registration(), g.x_nodata()).unwrap(),
    )
}

#[test]
#[ignore = "requires admitted CUDA; independent translated exact-input roots"]
fn translated_fields_preserve_source_certificates() {
    let cases: serde_json::Value = serde_json::from_str(include_str!(
        "../../tests/data/geolocation_execution/cases.json"
    ))
    .unwrap();
    let stream = TestStream::non_blocking();
    let context = cuda::current_context().unwrap();
    let mut compared = 0;
    let cases = cases.as_array().unwrap();
    let start = std::env::var("CUGEO_GEOLOCATION_EXECUTION_START")
        .map(|s| s.parse::<usize>().unwrap())
        .unwrap_or(0);
    let end = std::env::var("CUGEO_GEOLOCATION_EXECUTION_END")
        .map(|s| s.parse::<usize>().unwrap())
        .unwrap_or(cases.len());
    assert!(start < end && end <= cases.len());
    for case in &cases[start..end] {
        let [h, w] = [0, 1].map(|k| case["source_shape"][k].as_u64().unwrap() as usize);
        let decode = |axis: &str| -> Vec<f64> {
            case[axis]
                .as_array()
                .unwrap()
                .iter()
                .flat_map(|r| r.as_array().unwrap())
                .map(|v| {
                    let s = v.as_str().unwrap();
                    let mut bytes = [0u8; 8];
                    for (i, b) in bytes.iter_mut().enumerate() {
                        *b = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap();
                    }
                    f64::from_le_bytes(bytes)
                })
                .collect()
        };
        let x = decode("x");
        let y = decode("y");
        let crs = crate::Crs::from_epsg(case["crs"].as_u64().unwrap() as u32).unwrap();
        let geometry = GeolocationGrid::from_pair(
            CoordinateView::from_slice(&x, w, h, w * 8, 8).unwrap(),
            CoordinateView::from_slice(&y, w, h, w * 8, 8).unwrap(),
            w,
            h,
            &crs,
        )
        .unwrap();
        for modes in [[0, 0], [1, 1], [0, 1], [1, 0]] {
            with_residency(geometry, modes, stream.raw(), |g| {
                for method in [Interpolation::Nearest, Interpolation::Bilinear] {
                    let plan = CudaPlan::new(
                        g,
                        GeoGrid::new(1, 1, [0., 1., 0., 0., 0., 1.]).unwrap(),
                        &format!("EPSG:{}", case["crs"]),
                        1,
                        DataType::F32,
                        options(method),
                        None,
                    )
                    .unwrap();
                    let prepared = plan.prepare(context, 1, 4 << 20, stream.raw()).unwrap();
                    for probe in case["probes"].as_array().unwrap() {
                        let q = [0, 1].map(|k| probe["query"][k].as_f64().unwrap());
                        let (coordinate, status, bounds, detail) = map(&prepared, q, stream.raw());
                        assert_eq!(
                            status, 0,
                            "{} {modes:?} {method:?} {q:?}, reason={}",
                            case["name"], detail.reason
                        );
                        for k in 0..2 {
                            let expected = probe["source"][k].as_f64().unwrap();
                            assert!((coordinate[k] - expected).abs() <= 2e-10);
                            assert!(coordinate[k].is_finite() && coordinate[k] > 0.);
                            assert!(
                                bounds[k][0].is_finite()
                                    && bounds[k][1].is_finite()
                                    && bounds[k][0] <= bounds[k][1]
                            );
                            if bounds[k][0] == bounds[k][1] {
                                assert_eq!(coordinate[k], bounds[k][0]);
                            }
                            assert!(
                                bounds[k][0] >= f64::from_bits(coordinate[k].to_bits() - 1)
                                    && bounds[k][1] <= f64::from_bits(coordinate[k].to_bits() + 1)
                            );
                            compared += 1;
                        }
                    }
                }
            });
        }
    }
    assert!(compared > 0);
    eprintln!("Independent translated device source-coordinate certificates={compared}");
}

mod image {
    include!("cuda_image_tests.rs");
}

mod lifecycle {
    include!("cuda_lifecycle_tests.rs");
}

fn sampler_bound(p: &CudaPrepared<'_>, f: &CompletionFixture, stream: usize) {
    let [h, w] = p.plan.geometry.source_shape();
    let pixels: Vec<f32> = (0..h)
        .flat_map(|row| (0..w).map(move |col| (7 + 3 * col + 11 * row + 7 * col * row) as f32))
        .collect();
    for ky in 0..2 {
        for kx in 0..2 {
            let col = f.footprint[0][kx] as usize;
            let row = f.footprint[1][ky] as usize;
            assert_eq!(
                f64::from(pixels[row * w + col]),
                f64::from_bits(f.values[kx + 2 * ky]),
                "exact independent contributor values"
            );
        }
    }
    let source = upload(&pixels, stream);
    let destination = DeviceAllocation::new(4);
    let status = DeviceAllocation::new(1);
    let x = p.workspace.as_ptr().cast::<f64>();
    let y = unsafe { x.add(p.maximum_pixels) };
    let map_status = unsafe { y.add(p.maximum_pixels).cast::<u8>() };
    let mut execution = unsafe {
        p.sampler.enqueue_coordinate_map_roi(
            source.pointer,
            source.bytes,
            w,
            h,
            w * 4,
            4,
            4,
            destination.pointer,
            4,
            1,
            1,
            4,
            4,
            4,
            std::ptr::null(),
            0,
            std::ptr::null_mut(),
            0,
            status.pointer.cast(),
            1,
            (0, 0),
            Some((0, 0)),
            stream,
            crate::cuda::SourcePixelMap {
                completion_event: p.completion.borrow().raw() as usize,
                x,
                x_extent: 8,
                y,
                y_extent: 8,
                status: map_status,
                status_extent: 1,
            },
        )
    }
    .unwrap();
    execution.wait().unwrap();
    assert_eq!(read(status.pointer.cast::<u8>(), 1, stream), [0]);
    let value = f64::from(read(destination.pointer.cast::<f32>(), 1, stream)[0]);
    let [lo, hi] = f.pixels[0].map(f64::from_bits);
    assert!(
        lo <= value && value <= hi,
        "{} device fixed-sampler output {value} outside independent [{lo},{hi}]",
        f.id
    );
    execution.close_current().unwrap();
}

mod producer {
    include!("cuda_producer_tests.rs");
}

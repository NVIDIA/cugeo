// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Merge-tier native primitives against independently recomputed encoded cells.

use super::{
    Cells, CoordinateType, CoordinateView, Coordinates, Domain, Enclosure, Error, GeolocationGrid,
    Outcome, RegistrationConvention, Result, SourceAxis, Unresolved,
};
use crate::memory::Residency;
use crate::Crs;
use std::collections::{BTreeMap, BTreeSet};

pub(in crate::geolocation) struct Fixture {
    id: &'static str,
    axes: bool,
    node_shape: [usize; 2],
    shape: [usize; 2],
    dtype: [CoordinateType; 2],
    raw: [&'static [u64]; 2],
    offset: [u64; 2],
    step: [u64; 2],
    center: bool,
    nodata: Option<u64>,
    cells: &'static [Expected],
}

struct Expected {
    index: [usize; 2],
    outcome: Outcome,
    endpoints: Option<[[u64; 2]; 4]>,
    exact: Option<[&'static str; 4]>,
    nodes: [[u64; 2]; 4],
}

include!("../../../tests/data/geolocation_encoded/cells.rs");

struct Plane {
    storage: Vec<u64>,
    shape: [usize; 2],
    strides: [usize; 2],
    dtype: CoordinateType,
}

impl Plane {
    fn new(f: &Fixture, k: usize, dense: bool, padded: bool) -> Self {
        let [ny, nx] = f.node_shape;
        let shape = if dense {
            [ny, nx]
        } else {
            [1, if k == 0 { nx } else { ny }]
        };
        let dtype = f.dtype[k];
        let cs = dtype.size() * if padded { 2 + k } else { 1 };
        let rs = shape[1] * cs + if padded { (3 + k) * dtype.size() } else { 0 };
        let mut p = Self {
            storage: vec![0x43f0000042f00000; (shape[0] * rs + 23) / 8],
            shape,
            strides: [rs, cs],
            dtype,
        };
        for row in 0..shape[0] {
            for col in 0..shape[1] {
                let source = if !f.axes {
                    row * nx + col
                } else if k == 0 {
                    col
                } else if dense {
                    row
                } else {
                    col
                };
                // SAFETY: storage is aligned to u64 and includes the leading pad and every sample.
                unsafe {
                    let ptr = p
                        .storage
                        .as_mut_ptr()
                        .cast::<u8>()
                        .add(8 + row * rs + col * cs);
                    match dtype {
                        CoordinateType::F32 => ptr.cast::<u32>().write(f.raw[k][source] as u32),
                        CoordinateType::F64 => ptr.cast::<u64>().write(f.raw[k][source]),
                    }
                }
            }
        }
        p
    }

    fn view(&self) -> CoordinateView<'_> {
        // SAFETY: this host allocation is immutable while borrowed, aligned and fully spanned.
        unsafe {
            CoordinateView::from_raw(
                self.storage.as_ptr().cast::<u8>().add(8),
                self.storage.len() * 8 - 8,
                self.shape[1],
                self.shape[0],
                self.strides[0],
                self.strides[1],
                self.dtype,
                Residency::Host,
            )
            .unwrap()
        }
    }
}

pub(in crate::geolocation) mod bounds_tests;

pub(in crate::geolocation) fn fixture(id: &str) -> &'static Fixture {
    FIXTURES.iter().find(|f| f.id == id).unwrap()
}

pub(in crate::geolocation) fn descriptor_ids() -> impl Iterator<Item = &'static str> {
    FIXTURES.iter().map(|f| f.id)
}

pub(in crate::geolocation) fn fixture_cells(
    f: &Fixture,
    expanded: bool,
    padded: bool,
) -> Vec<super::Cell> {
    with_fixture_geometry(f, expanded, padded, |g| {
        Cells::new(g).unwrap().collect::<Result<Vec<_>>>().unwrap()
    })
}

pub(in crate::geolocation) fn with_fixture_geometry<T>(
    f: &Fixture,
    expanded: bool,
    padded: bool,
    consume: impl FnOnce(GeolocationGrid<'_>) -> T,
) -> T {
    let crs = Crs::from_epsg(4326).unwrap();
    let dense = !f.axes || expanded;
    let x = Plane::new(f, 0, dense, padded);
    let y = Plane::new(f, 1, dense, padded);
    let coordinates = if dense {
        Coordinates::Dense {
            x: x.view(),
            y: y.view(),
        }
    } else {
        Coordinates::SeparableAxes {
            x: x.view(),
            y: y.view(),
        }
    };
    let registration = super::super::Registration::new(
        f.offset.map(f64::from_bits),
        f.step.map(f64::from_bits),
        if f.center {
            RegistrationConvention::PixelCenter
        } else {
            RegistrationConvention::PixelCorner
        },
    )
    .unwrap();
    let g = GeolocationGrid::new(
        coordinates,
        f.shape[0],
        f.shape[1],
        &crs,
        registration,
        f.nodata.map(f64::from_bits),
    )
    .unwrap();
    consume(g)
}

#[test]
fn encoded_cells_domains_nodes_and_layouts() {
    let mut population = BTreeMap::<String, usize>::new();
    for f in FIXTURES {
        for (expanded, padded) in [(false, false), (false, true), (true, true)] {
            let cells = fixture_cells(f, expanded, padded);
            assert_eq!(cells.len(), f.cells.len(), "{} multiplicity", f.id);
            let actual: BTreeMap<_, _> = cells.into_iter().map(|c| (c.index, c)).collect();
            assert_eq!(
                actual.keys().copied().collect::<BTreeSet<_>>(),
                f.cells.iter().map(|c| c.index).collect(),
                "{} completeness",
                f.id
            );
            for expected in f.cells {
                let c = &actual[&expected.index];
                assert_eq!(c.outcome, expected.outcome, "{} {:?}", f.id, c.index);
                *population.entry(format!("{:?}", c.outcome)).or_default() += 1;
                if c.outcome == Outcome::Empty {
                    assert!(c.nodes.is_none());
                    continue;
                }
                assert_eq!(
                    c.nodes.unwrap().map(|p| p.map(f64::to_bits)),
                    expected.nodes,
                    "{} nodes",
                    f.id
                );
                if let Some(endpoints) = expected.endpoints {
                    let bounds = c.domain.bounds.unwrap().unwrap();
                    for k in 0..2 {
                        assert_eq!(
                            [bounds[k].lo, bounds[k].hi],
                            [
                                f64::from_bits(endpoints[2 * k][0]),
                                f64::from_bits(endpoints[2 * k + 1][1])
                            ],
                            "{} axis {k}, exact {:?}",
                            f.id,
                            expected.exact
                        );
                    }
                    for u in [bounds[0].lo, bounds[0].hi] {
                        for v in [bounds[1].lo, bounds[1].hi] {
                            let expected_member = [u, v].into_iter().enumerate().all(|(k, p)| {
                                p >= f64::from_bits(endpoints[2 * k][1])
                                    && p <= f64::from_bits(endpoints[2 * k + 1][0])
                            });
                            assert_eq!(
                                c.domain.contains([u, v]),
                                Ok(expected_member),
                                "{} exact physical constraints",
                                f.id
                            );
                        }
                    }
                    let inside = [endpoints[0][1], endpoints[2][1]].map(f64::from_bits);
                    assert_eq!(
                        c.domain.contains(inside),
                        Ok(true),
                        "{} inner lower edges",
                        f.id
                    );
                    let inside = [endpoints[1][0], endpoints[3][0]].map(f64::from_bits);
                    assert_eq!(
                        c.domain.contains(inside),
                        Ok(true),
                        "{} inner upper edges",
                        f.id
                    );
                }
            }
        }
    }
    for kind in ["Hole", "Empty", "Unresolved(NonFinite)", "Finite"] {
        assert!(
            population.get(kind).copied().unwrap_or(0) > 0,
            "empty native population: {kind}"
        );
    }
    println!(
        "descriptor fixtures: {}; cell comparisons: {population:?}",
        FIXTURES.len()
    );
}

#[test]
fn device_members_refused_before_access_even_without_cells() {
    let crs = Crs::from_epsg(4326).unwrap();
    let nodes = [1.0_f64; 4];
    for (n, axes) in [(1, false), (1, true), (2, false), (2, true)] {
        let host =
            CoordinateView::from_slice(&nodes, n, if axes { 1 } else { n }, n * 8, 8).unwrap();
        // Inaccessible device metadata is intentional: this test requires refusal before access.
        let mut device = host;
        device.data = std::ptr::null();
        device.residency = Residency::CudaDevice;
        for (x, y) in [(host, device), (device, host), (device, device)] {
            let coordinates = if axes {
                Coordinates::SeparableAxes { x, y }
            } else {
                Coordinates::Dense { x, y }
            };
            let g = GeolocationGrid::new(
                coordinates,
                1,
                1,
                &crs,
                super::super::Registration::new(
                    [0.0; 2],
                    [1.0; 2],
                    RegistrationConvention::PixelCorner,
                )
                .unwrap(),
                None,
            )
            .unwrap();
            assert!(matches!(Cells::new(g), Err(Error::Unsupported(_))));
        }
    }
}

#[test]
fn pinned_host_members_remain_readable() {
    unsafe extern "C" {
        fn mlock(address: *const std::ffi::c_void, len: usize) -> i32;
        fn munlock(address: *const std::ffi::c_void, len: usize) -> i32;
    }
    struct Locked<'a>(&'a [f64]);
    impl Drop for Locked<'_> {
        fn drop(&mut self) {
            // SAFETY: the immutable slice stays alive through this guard's release.
            assert_eq!(
                unsafe { munlock(self.0.as_ptr().cast(), std::mem::size_of_val(self.0)) },
                0
            );
        }
    }
    let nodes = [0.0_f64, 1.0, 0.0, 1.0];
    // SAFETY: these readable host pages remain borrowed until munlock completes.
    assert_eq!(
        unsafe { mlock(nodes.as_ptr().cast(), std::mem::size_of_val(&nodes)) },
        0
    );
    let locked = Locked(&nodes);
    let host = CoordinateView::from_slice(locked.0, 2, 2, 16, 8).unwrap();
    let mut pinned = host;
    pinned.residency = Residency::PinnedHost;
    let crs = Crs::from_epsg(4326).unwrap();
    let reg =
        super::super::Registration::new([0.0; 2], [1.0; 2], RegistrationConvention::PixelCorner)
            .unwrap();
    for (x, y) in [(host, pinned), (pinned, host), (pinned, pinned)] {
        let g = GeolocationGrid::new(Coordinates::Dense { x, y }, 1, 1, &crs, reg, None).unwrap();
        let c = Cells::new(g).unwrap().next().unwrap().unwrap();
        assert_eq!(c.outcome, Outcome::Finite);
        assert_eq!(c.nodes, Some([[0.0; 2], [1.0; 2], [0.0; 2], [1.0; 2]]));
    }
}

#[test]
fn membership_respects_interior_cell_band() {
    let nodes = [0.0_f64, 1.0, 2.0, 3.0];
    let view = CoordinateView::from_slice(&nodes, 4, 1, 32, 8).unwrap();
    let crs = Crs::from_epsg(4326).unwrap();
    let reg =
        super::super::Registration::new([0.0; 2], [1.0; 2], RegistrationConvention::PixelCorner)
            .unwrap();
    let g = GeolocationGrid::new(
        Coordinates::SeparableAxes { x: view, y: view },
        4,
        4,
        &crs,
        reg,
        None,
    )
    .unwrap();
    let c = Cells::new(g)
        .unwrap()
        .find(|c| c.as_ref().unwrap().index == [1, 1])
        .unwrap()
        .unwrap();
    assert_eq!(c.outcome, Outcome::Finite);
    // Source positions 1/2 and 5/2 are inside the image but outside this cell.
    for uv in [[-0.5, 0.5], [1.5, 0.5], [0.5, -0.5], [0.5, 1.5]] {
        assert_eq!(c.domain.contains(uv), Ok(false));
    }
    assert_eq!(c.domain.contains([0.5; 2]), Ok(true));
}

#[test]
fn nonrepresentable_physical_edges_retain_exact_constraints() {
    // Independent analytical domain: 0 <= -1+3*u <= 1 iff 1/3 <= u <= 2/3.
    let axis = SourceAxis {
        offset: -1.0,
        step: 3.0,
        index: 0,
        center: false,
        extent: 1,
    };
    let bounds = axis
        .clip(Enclosure::new(0.0, 2.0).unwrap())
        .unwrap()
        .unwrap();
    assert_eq!(bounds.lo.to_bits(), 0x3fd5555555555555);
    assert_eq!(bounds.hi.to_bits(), 0x3fe5555555555556);
    let domain = Domain {
        axes: [axis; 2],
        bounds: Ok(Some([bounds; 2])),
    };
    assert_eq!(domain.contains([bounds.lo, 0.5]), Ok(false));
    assert_eq!(domain.contains([0.5, bounds.hi]), Ok(false));
    assert_eq!(domain.contains([0.5; 2]), Ok(true));
}

#[test]
fn exact_large_integer_edges_and_uncertain_arithmetic() {
    // Analytical witnesses use integer identities, independently of descriptor corpus membership.
    let touching = SourceAxis {
        offset: -2.0,
        step: 1.0,
        index: 0,
        center: false,
        extent: 1,
    };
    assert_eq!(
        touching.clip(Enclosure::new(0.0, 2.0).unwrap()),
        Ok(Some(Enclosure::new(2.0, 2.0).unwrap()))
    );
    let base = 1_u64 << 53;
    let axis = SourceAxis {
        offset: -(base as f64),
        step: 1.0,
        index: base + 1,
        center: true,
        extent: 1,
    };
    assert_eq!(
        axis.clip(Enclosure::new(-0.5, 1.5).unwrap()),
        Ok(Some(Enclosure::new(-0.5, -0.5).unwrap()))
    );
    let edge = SourceAxis {
        offset: base as f64,
        step: 1.0,
        index: 0,
        center: false,
        extent: base + 1,
    };
    assert_eq!(
        edge.clip(Enclosure::new(0.0, 2.0).unwrap()),
        Ok(Some(Enclosure::new(0.0, 1.0).unwrap()))
    );
    let uncertain = SourceAxis {
        step: f64::from_bits(1),
        ..edge
    };
    assert_eq!(
        uncertain.clip(Enclosure::new(0.0, 1.0).unwrap()),
        Err(Unresolved::Underflow)
    );
    let nodes = [0.0, 1.0, 0.0, 1.0];
    let view = CoordinateView::from_slice(&nodes, 2, 2, 16, 8).unwrap();
    let crs = Crs::from_epsg(4326).unwrap();
    let reg = super::super::Registration::new(
        [0.0; 2],
        [f64::from_bits(1), 1.0],
        RegistrationConvention::PixelCorner,
    )
    .unwrap();
    for nodata in [None, Some(-0.0)] {
        let g = GeolocationGrid::new(
            Coordinates::Dense { x: view, y: view },
            1,
            1,
            &crs,
            reg,
            nodata,
        )
        .unwrap();
        let c = Cells::new(g).unwrap().next().unwrap().unwrap();
        assert_eq!(
            c.outcome,
            if nodata.is_some() {
                Outcome::Hole
            } else {
                Outcome::Unresolved(Unresolved::Underflow)
            }
        );
        assert_eq!(c.domain.bounds, Err(Unresolved::Underflow));
    }
}

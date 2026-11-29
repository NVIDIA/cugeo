// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Merge-tier cold host allocation checks for the window contract's operation
//! budget, including mask-plan records, selection maps and transient overlap.

use cugeo_raster::io::{BackendPolicy, ReadPolicy};
use cugeo_raster::{
    Dataset, Error, Interpolation, NativeRasterMut, NativeSampleType, RasterExtent,
    ReadGeometryRequest,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

struct Counting;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let pointer = System.alloc(layout);
        if !pointer.is_null() {
            let live = LIVE.fetch_add(layout.size(), SeqCst) + layout.size();
            PEAK.fetch_max(live, SeqCst);
        }
        pointer
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        System.dealloc(pointer, layout);
        LIVE.fetch_sub(layout.size(), SeqCst);
    }
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let replacement = System.realloc(pointer, layout, size);
        if !replacement.is_null() {
            if size >= layout.size() {
                let live = LIVE.fetch_add(size - layout.size(), SeqCst) + size - layout.size();
                PEAK.fetch_max(live, SeqCst);
            } else {
                LIVE.fetch_sub(layout.size() - size, SeqCst);
            }
        }
        replacement
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

#[derive(Clone, Copy, Debug)]
enum Mode {
    Plan,
    Masks,
    Admit,
    Fill,
    NoFill,
}

struct Fixture {
    path: PathBuf,
    extent: RasterExtent,
    first: Vec<u8>,
    first_masks: Vec<u8>,
}

impl Fixture {
    fn load() -> Self {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let packet: serde_json::Value =
            serde_json::from_str(include_str!("data/read_sampling/reference.json")).unwrap();
        assert_eq!(packet["reference"]["gdal"], "3.8.4");
        let case = packet["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|case| case["id"] == "nearest/fractional_odd/uint8")
            .unwrap();
        Self {
            path: root
                .join("tests/data/read_sampling")
                .join(case["source_file"].as_str().unwrap()),
            extent: RasterExtent::new(
                case["source_hw"][1].as_u64().unwrap() as usize,
                case["source_hw"][0].as_u64().unwrap() as usize,
            )
            .unwrap(),
            first: case["source_values"]
                .as_array()
                .unwrap()
                .iter()
                .map(|band| band[0][0].as_u64().unwrap() as u8)
                .collect(),
            first_masks: vec![255; case["source_values"].as_array().unwrap().len()],
        }
    }

    fn run(&self, indexes: &[u32], mode: Mode, budget: usize) -> (bool, usize) {
        self.run_shape(indexes, mode, budget, 1)
    }

    fn run_shape(&self, indexes: &[u32], mode: Mode, budget: usize, edge: usize) -> (bool, usize) {
        let source = Dataset::open(&self.path).unwrap();
        let pixels = edge * edge;
        let mut backing = vec![197u8; indexes.len() * pixels * 2];
        let mut output = unsafe {
            NativeRasterMut::from_raw(
                backing.as_mut_ptr(),
                backing.len(),
                edge,
                edge,
                indexes.len(),
                edge * indexes.len() * 2,
                indexes.len() * 2,
                2,
                NativeSampleType::U8,
            )
            .unwrap()
        };
        let geometry = ReadGeometryRequest {
            window: [0.0, 0.0, 1.0, 1.0],
            image: self.extent,
            output_shape: Some([edge, edge]),
            boundless: false,
            fill_value: matches!(mode, Mode::Fill).then_some(0.0),
        };
        let policy =
            ReadPolicy::with_max_workers(BackendPolicy::NativeTiff, budget, true, 1).unwrap();
        let base = LIVE.load(SeqCst);
        PEAK.store(base, SeqCst);
        let result = match mode {
            Mode::Plan => source
                .as_raster_source()
                .plan_masks(
                    0,
                    geometry,
                    Interpolation::Nearest,
                    Some(indexes),
                    false,
                    budget,
                )
                .map(|plan| {
                    assert!(plan
                        .selection()
                        .iter()
                        .copied()
                        .eq(indexes.iter().map(|&b| b as usize - 1)));
                }),
            Mode::Admit => source.as_raster_source().admit_masks_host(
                0,
                geometry,
                Interpolation::Nearest,
                Some(indexes),
                false,
                &mut output,
                budget,
            ),
            Mode::Masks => source.read_masks_into(
                0,
                geometry,
                Interpolation::Nearest,
                Some(indexes),
                false,
                &mut output,
                budget,
            ),
            Mode::Fill | Mode::NoFill => source
                .read_window_into(
                    0,
                    geometry,
                    Interpolation::Nearest,
                    Some(indexes),
                    &mut output,
                    policy,
                    None,
                )
                .map(|_| ()),
        };
        let peak = PEAK.load(SeqCst).saturating_sub(base);
        let ok = match &result {
            Ok(()) => true,
            Err(Error::ResourceLimit(_)) => false,
            Err(error) => panic!("unexpected {mode:?} error at {budget}: {error}"),
        };
        drop(result);
        if matches!(mode, Mode::Admit) {
            assert_eq!(LIVE.load(SeqCst), base, "admission retains no workspace");
        }
        for (position, &band) in indexes.iter().enumerate() {
            let expected = if !ok || matches!(mode, Mode::Plan | Mode::Admit) {
                197
            } else if matches!(mode, Mode::Masks) {
                self.first_masks[band as usize - 1]
            } else {
                self.first[band as usize - 1]
            };
            for pixel in 0..pixels {
                let offset = (pixel * indexes.len() + position) * 2;
                assert_eq!(
                    backing[offset], expected,
                    "{mode:?}, budget={budget}, band={position}, pixel={pixel}"
                );
                assert_eq!(backing[offset + 1], 197);
            }
        }
        (ok, peak)
    }

    fn minimum(&self, indexes: &[u32], mode: Mode) -> usize {
        self.minimum_shape(indexes, mode, 1)
    }

    fn minimum_shape(&self, indexes: &[u32], mode: Mode, edge: usize) -> usize {
        let (mut low, mut high) = (1, indexes.len() * edge * edge * 32 + (1 << 16));
        assert!(self.run_shape(indexes, mode, high, edge).0);
        while low < high {
            let middle = low + (high - low) / 2;
            if self.run_shape(indexes, mode, middle, edge).0 {
                high = middle;
            } else {
                low = middle + 1;
            }
        }
        low
    }
}

#[test]
fn host_selection_storage_and_transient_peaks_fit_the_operation_budget() {
    let fixture = Fixture::load();
    let mut violations = Vec::new();
    for count in [2, 1000, 1_000_000] {
        let indexes = (0..count)
            .map(|i| if i % 2 == 0 { 3 } else { 1 })
            .collect::<Vec<_>>();
        for mode in [
            Mode::Plan,
            Mode::Admit,
            Mode::Masks,
            Mode::Fill,
            Mode::NoFill,
        ] {
            let minimum = fixture.minimum(&indexes, mode);
            let (ok, peak) = fixture.run(&indexes, mode, minimum);
            assert!(ok);
            let (below_ok, below_peak) = fixture.run(&indexes, mode, minimum - 1);
            assert!(!below_ok);
            println!("bands={count} mode={mode:?} budget={minimum} peak={peak} one_below_peak={below_peak}");
            if peak > minimum || below_peak > minimum - 1 {
                violations.push(format!(
                    "{count}/{mode:?}: peak {peak} at {minimum}; below {below_peak}"
                ));
            }
        }
        if count >= 1000 {
            let original_budget = 9 * count + 336;
            for mode in [Mode::Masks, Mode::Fill] {
                let (ok, peak) = fixture.run(&indexes, mode, original_budget);
                println!("original bands={count} mode={mode:?} budget={original_budget} admitted={ok} peak={peak}");
                if peak > original_budget {
                    violations.push(format!("original {count}/{mode:?}: admitted={ok}, peak={peak} at {original_budget}"));
                }
            }
        }
    }
    for edge in [32, 128] {
        let indexes = [3, 1];
        let minimum = fixture.minimum_shape(&indexes, Mode::Fill, edge);
        let (ok, peak) = fixture.run_shape(&indexes, Mode::Fill, minimum, edge);
        let (below_ok, below_peak) = fixture.run_shape(&indexes, Mode::Fill, minimum - 1, edge);
        assert!(ok);
        assert!(!below_ok);
        println!("fill edge={edge} budget={minimum} peak={peak} one_below_peak={below_peak}");
        if peak > minimum || below_peak > minimum - 1 {
            violations.push(format!(
                "fill edge={edge}: peak {peak} at {minimum}; below {below_peak}"
            ));
        }
    }
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/dataset_masks");
    let cases: serde_json::Value =
        serde_json::from_str(include_str!("data/dataset_masks/oracles.json")).unwrap();
    for name in [
        "alpha_nodata",
        "internal_lzw_lsb",
        "per_band_sidecar",
        "multiblock_tile_deflate",
    ] {
        let shape = cases[name]["shape"].as_array().unwrap();
        let fixture = Fixture {
            path: root.join(format!("{name}.tif")),
            extent: RasterExtent::new(
                shape[2].as_u64().unwrap() as usize,
                shape[1].as_u64().unwrap() as usize,
            )
            .unwrap(),
            first: Vec::new(),
            first_masks: cases[name]["band_masks"]
                .as_array()
                .unwrap()
                .iter()
                .map(|band| band[0][0].as_u64().unwrap() as u8)
                .collect(),
        };
        let indexes = [shape[0].as_u64().unwrap() as u32, 1, 1];
        let minimum = fixture.minimum(&indexes, Mode::Admit);
        assert_eq!(minimum, fixture.minimum(&indexes, Mode::Masks));
        let (ok, peak) = fixture.run(&indexes, Mode::Admit, minimum);
        let (below_ok, below_peak) = fixture.run(&indexes, Mode::Admit, minimum - 1);
        let (read_ok, read_peak) = fixture.run(&indexes, Mode::Masks, minimum);
        assert!(ok);
        assert!(read_ok);
        assert!(!below_ok);
        println!("{name}: budget={minimum} admit_peak={peak} one_below_peak={below_peak} read_peak={read_peak}");
        assert!(peak <= read_peak);
    }
    assert!(violations.is_empty(), "{}", violations.join("\n"));
}

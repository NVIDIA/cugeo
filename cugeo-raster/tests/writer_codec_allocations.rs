// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

#[derive(Clone, Copy, Default, Debug)]
struct Requests {
    live: usize,
    peak: usize,
    realloc_bound: usize,
    allocations: usize,
}

thread_local! {
    static REQUESTS: Cell<Option<Requests>> = const { Cell::new(None) };
}

struct Counting;

fn allocated(size: usize, old: usize) {
    REQUESTS.with(|requests| {
        if let Some(mut value) = requests.get() {
            value.realloc_bound = value.realloc_bound.max(value.live + size);
            value.live = value.live - old + size;
            value.peak = value.peak.max(value.live);
            value.allocations += 1;
            requests.set(Some(value));
        }
    });
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the original layout is delegated unchanged to System.
        let result = unsafe { System.alloc(layout) };
        if !result.is_null() {
            allocated(layout.size(), 0);
        }
        result
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        REQUESTS.with(|requests| {
            if let Some(mut value) = requests.get() {
                value.live -= layout.size();
                requests.set(Some(value));
            }
        });
        // SAFETY: pointer and layout are the allocator's original pair.
        unsafe { System.dealloc(pointer, layout) };
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // SAFETY: pointer/layout and new size are forwarded unchanged.
        let result = unsafe { System.realloc(pointer, layout, size) };
        if !result.is_null() {
            allocated(size, layout.size());
        }
        result
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn start() {
    REQUESTS.with(|value| value.set(Some(Requests::default())));
}
fn current() -> Requests {
    REQUESTS.with(|value| value.get().unwrap())
}
fn stop() -> Requests {
    REQUESTS.with(|value| value.replace(None).unwrap())
}

fn input(alphabet: u32) -> Vec<u8> {
    let mut state = 0x1234_5678_u32;
    (0..1_048_576)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state % alphabet) as u8
        })
        .collect()
}

#[test]
fn pinned_deflate_fixed_heap_is_separate_from_stack_record() {
    use miniz_oxide::deflate::core::{
        compress_to_output, create_comp_flags_from_zip_params, CompressorOxide, TDEFLFlush,
        TDEFLStatus,
    };
    let bytes = input(256);
    start();
    let mut encoder = CompressorOxide::new(create_comp_flags_from_zip_params(6, 15, 0));
    let constructed = current();
    let result = compress_to_output(&mut encoder, &bytes, TDEFLFlush::Finish, |_| true);
    let finished = current();
    drop(encoder);
    let released = stop();
    assert_eq!(result, (TDEFLStatus::Done, bytes.len()));
    assert_eq!(constructed.live, 253_614);
    assert_eq!(constructed.allocations, 5);
    assert_eq!(finished.live, constructed.live);
    assert_eq!(finished.peak, constructed.live);
    assert_eq!(released.live, 0);
    assert_eq!(std::mem::size_of::<CompressorOxide>(), 65_712);
}

#[test]
fn pinned_lzw_dictionary_growth_and_resets_fit_proved_reservation() {
    // The codec's 12-bit dictionary bounds each epoch; resets retain capacity.
    // Requested-byte observations freeze the pinned dependency independently
    // of production admission. The reserve also covers old/new Vec storage.
    for (alphabet, live, calls, transient_bound) in [
        (2, 215_200, 18, 317_600),
        (16, 112_800, 17, 164_000),
        (32, 143_520, 21, 194_720),
        (256, 99_488, 20, 132_256),
    ] {
        let bytes = input(alphabet);
        let mut output = [0_u8; 65_536];
        start();
        let mut encoder = weezl::encode::Encoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8);
        let constructed = current();
        let mut stream = encoder.into_stream(std::io::sink());
        stream.set_buffer(&mut output);
        let result = stream.encode_all(bytes.as_slice());
        let finished = current();
        drop(encoder);
        let released = stop();
        assert!(result.status.is_ok());
        assert_eq!(result.bytes_read, bytes.len());
        assert_eq!(constructed.live, 2660);
        assert_eq!(constructed.allocations, 3);
        assert_eq!(finished.live, live);
        assert_eq!(finished.peak, live);
        assert_eq!(finished.allocations, calls);
        assert_eq!(finished.realloc_bound, transient_bound);
        assert!(result.bytes_written > 12_288);
        assert!(finished.realloc_bound <= 446_624);
        assert_eq!(released.live, 0);
        eprintln!("alphabet={alphabet} constructor={constructed:?} finished={finished:?}");
    }
}

#[test]
fn standard_copy_fallback_uses_one_bounded_stack_buffer() {
    use std::io::{Read, Write};
    struct Input {
        remaining: usize,
        maximum: usize,
    }
    impl Read for Input {
        fn read(&mut self, output: &mut [u8]) -> std::io::Result<usize> {
            self.maximum = self.maximum.max(output.len());
            let bytes = self.remaining.min(output.len());
            output[..bytes].fill(19);
            self.remaining -= bytes;
            Ok(bytes)
        }
    }
    struct Output(usize);
    impl Write for Output {
        fn write(&mut self, input: &[u8]) -> std::io::Result<usize> {
            assert!(input.iter().all(|&byte| byte == 19));
            self.0 += input.len();
            Ok(input.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut source = Input {
        remaining: 65_539,
        maximum: 0,
    };
    let mut output = Output(0);
    start();
    let copied = std::io::copy(&mut source, &mut output).unwrap();
    let requested = stop();
    assert_eq!(copied, 65_539);
    assert_eq!(output.0, 65_539);
    assert_eq!(source.maximum, 8_192);
    assert_eq!(requested.allocations, 0);
}

#[test]
fn admission_control_facts_fit_actual_constructor_allocations() {
    use cugeo_raster::{
        ColorInterpretation, MemoryAdmission, NativeSampleType, RasterWriteDriver,
        RasterWriteProfile, RasterWriteSession, WriteBandMetadata,
    };
    for records in [31usize, 79, 513] {
        start();
        let admission = MemoryAdmission::try_new(1_000_000, records).unwrap();
        let controls = stop();
        let profile = RasterWriteProfile::new(
            RasterWriteDriver::GeoTiff,
            1,
            1,
            NativeSampleType::U8,
            vec![WriteBandMetadata::new(ColorInterpretation::Gray)],
        )
        .unwrap();
        let path = std::env::temp_dir().join(format!(
            "cugeo-control-facts-{}-{records}.tif",
            std::process::id()
        ));
        let session = RasterWriteSession::create(profile, path, admission.clone(), 8).unwrap();
        let facts = session.budget().unwrap();
        let table = records * std::mem::size_of::<Option<usize>>();
        let fixed_fields_minimum =
            6 * std::mem::size_of::<u64>() + 5 * std::mem::size_of::<usize>();
        assert!(facts.admission_control_known_bytes >= table + fixed_fields_minimum);
        assert!(facts.admission_control_known_bytes <= controls.live);
        assert_eq!(facts.resource_capacity_bytes, 1_000_000);
        drop(session);
        assert_eq!(admission.info().unwrap().current_bytes, 0);
        eprintln!(
            "records={records} known={} constructor={controls:?}",
            facts.admission_control_known_bytes
        );
    }
}

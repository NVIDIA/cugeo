// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! On-demand standalone native controls using immutable independent fixtures.
use super::*;
use std::{
    fs,
    path::{Path, PathBuf},
};
#[link(name = "cuda")]
extern "C" {
    fn cuInit(flags: u32) -> i32;
    fn cuDeviceGet(device: *mut i32, ordinal: i32) -> i32;
    fn cuCtxCreate_v2(context: *mut usize, flags: u32, device: i32) -> i32;
    fn cuCtxDestroy_v2(context: usize) -> i32;
    fn cuCtxSetCurrent(context: usize) -> i32;
    fn cuStreamCreate(stream: *mut usize, flags: u32) -> i32;
    fn cuStreamDestroy_v2(stream: usize) -> i32;
    fn cuStreamSynchronize(stream: usize) -> i32;
    fn cuMemAlloc_v2(pointer: *mut u64, size: usize) -> i32;
    fn cuMemFree_v2(pointer: u64) -> i32;
    fn cuMemHostAlloc(pointer: *mut *mut c_void, size: usize, flags: u32) -> i32;
    fn cuMemFreeHost(pointer: *mut c_void) -> i32;
    fn cuMemcpyDtoHAsync_v2(host: *mut c_void, device: u64, size: usize, stream: usize) -> i32;
}
struct Device {
    context: usize,
    stream: usize,
    other: usize,
}
impl Device {
    fn new() -> Self {
        unsafe {
            assert_eq!(cuInit(0), 0);
            let mut device = 0;
            assert_eq!(cuDeviceGet(&mut device, 0), 0);
            let mut context = 0;
            assert_eq!(cuCtxCreate_v2(&mut context, 0, device), 0);
            let mut stream = 0;
            let mut other = 0;
            assert_eq!(cuStreamCreate(&mut stream, 1), 0);
            assert_eq!(cuStreamCreate(&mut other, 1), 0);
            Self {
                context,
                stream,
                other,
            }
        }
    }
    fn allocate(&self, bytes: usize) -> u64 {
        let mut p = 0;
        assert_eq!(unsafe { cuMemAlloc_v2(&mut p, bytes) }, 0);
        p
    }
    fn download(&self, pointer: u64, bytes: usize) -> Vec<u8> {
        unsafe {
            let mut host = std::ptr::null_mut();
            assert_eq!(cuMemHostAlloc(&mut host, bytes, 0), 0);
            assert_eq!(cuMemcpyDtoHAsync_v2(host, pointer, bytes, self.other), 0);
            assert_eq!(cuStreamSynchronize(self.other), 0);
            let result = std::slice::from_raw_parts(host.cast::<u8>(), bytes).to_vec();
            assert_eq!(cuMemFreeHost(host), 0);
            result
        }
    }
}
impl Drop for Device {
    fn drop(&mut self) {
        unsafe {
            assert_eq!(cuCtxSetCurrent(self.context), 0);
            assert_eq!(cuStreamDestroy_v2(self.stream), 0);
            assert_eq!(cuStreamDestroy_v2(self.other), 0);
            assert_eq!(cuCtxDestroy_v2(self.context), 0);
        }
    }
}
fn values(path: &Path) -> Vec<f64> {
    let bytes = fs::read(path).unwrap();
    assert!(!bytes.is_empty() && bytes.len() % 8 == 0);
    bytes
        .chunks_exact(8)
        .map(|b| f64::from_le_bytes(b.try_into().unwrap()))
        .collect()
}
fn xyz(lon: f64, lat: f64, height: f64) -> [f64; 3] {
    let lon = lon.to_radians();
    let lat = lat.to_radians();
    let e2 = (1.0 / 298.257223563) * (2.0 - 1.0 / 298.257223563);
    let n = 6378137.0 / (1.0 - e2 * lat.sin().powi(2)).sqrt();
    [
        (n + height) * lat.cos() * lon.cos(),
        (n + height) * lat.cos() * lon.sin(),
        (n * (1.0 - e2) + height) * lat.sin(),
    ]
}
fn compare(actual: &[f64], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    assert!(!actual.is_empty() && actual.len() % 3 == 0);
    let n = actual.len() / 3;
    let mut maximum = 0.0f64;
    for i in 0..n {
        let a = [actual[i], actual[n + i], actual[2 * n + i]];
        let e = [expected[i], expected[n + i], expected[2 * n + i]];
        assert!(
            a.iter().all(|v| v.is_finite()) && e.iter().all(|v| v.is_finite()),
            "unexpected unresolved node {i}"
        );
        let a = xyz(a[0], a[1], a[2]);
        let e = xyz(e[0], e[1], e[2]);
        let error = ((a[0] - e[0]).powi(2) + (a[1] - e[1]).powi(2) + (a[2] - e[2]).powi(2)).sqrt();
        maximum = maximum.max(error);
        assert!(
            error <= 0.001,
            "physical node {i} differs by {error} ECEF metres"
        );
    }
    maximum
}
#[test]
fn comparison_rejects_wrong_physical_height() {
    let expected = [-93.0, 44.0, 200.0];
    let bad = [-93.0, 44.0, 200.01];
    assert!(std::panic::catch_unwind(|| compare(&bad, &expected)).is_err());
}
#[test]
#[ignore = "on-demand authentic S2B/S2C terrain control; CUGEO_TERRAIN_CONTROL and GPU admission required"]
fn independent_native_terrain() {
    let root = PathBuf::from(std::env::var_os("CUGEO_TERRAIN_CONTROL").unwrap());
    let manifest = fs::read_to_string(root.join("CONTROL.tsv")).unwrap();
    let device = Device::new();
    let mut checked = 0;
    let mut nodes = 0;
    let mut maximum = 0.0f64;
    for record in manifest.lines() {
        let f: Vec<_> = record.split('\t').collect();
        assert_eq!(f.len(), 10);
        let folder = root.join(f[0]);
        let band = f[1];
        let region = Region {
            west: f[4].parse().unwrap(),
            south: f[5].parse().unwrap(),
            east: f[6].parse().unwrap(),
            north: f[7].parse().unwrap(),
        };
        let source = TerrainSource::open(Path::new(f[2]), Path::new(f[3])).unwrap();
        source.check_region(region).unwrap();
        let rows_flat = values(&folder.join(format!("{band}-rows.bin")));
        let rows: Vec<[f64; 12]> = rows_flat
            .chunks_exact(12)
            .map(|v| v.try_into().unwrap())
            .collect();
        let raw_flat = values(&folder.join(format!("{band}-raw.bin")));
        let raw: Vec<[f64; 3]> = raw_flat
            .chunks_exact(3)
            .map(|v| v.try_into().unwrap())
            .collect();
        let pixels = values(&folder.join(format!("{band}-pixels.bin")));
        let expected = values(&folder.join(format!("{band}-values.bin")));
        let count = rows.len() * pixels.len();
        assert_eq!(count, expected.len() / 3);
        for retained in [false, true] {
            let resources = if retained {
                let path = std::env::var_os("CUGEO_PHYSICAL_TERRAIN_LIBRARY").unwrap();
                let exhausted =
                    Arc::new(TileResources::new(Path::new(&path), device.context, 1).unwrap());
                *source.shared.device_tiles.lock().unwrap() = Some(exhausted.clone());
                assert_eq!(
                    source
                        .prepare(region, device.context, device.stream)
                        .err()
                        .unwrap()
                        .kind,
                    ErrorKind::ResourceLimit
                );
                assert_eq!(exhausted.info().unwrap()[1], 0);
                let resources = Arc::new(
                    TileResources::new(Path::new(&path), device.context, usize::MAX).unwrap(),
                );
                *source.shared.device_tiles.lock().unwrap() = Some(resources.clone());
                Some(resources)
            } else {
                None
            };
            for chunk in [65536, 32] {
                let mut terrain = source
                    .prepare(region, device.context, device.stream)
                    .unwrap();
                if let Some(resources) = &resources {
                    let live = resources.info().unwrap()[1];
                    assert!(live > 0);
                    let mut another = source
                        .prepare(region, device.context, device.other)
                        .unwrap();
                    assert_eq!(
                        resources.info().unwrap()[1],
                        live,
                        "reuse charged immutable tiles twice"
                    );
                    another.close().unwrap();
                    assert_eq!(
                        source
                            .prepare(region, device.context, 0)
                            .err()
                            .unwrap()
                            .kind,
                        ErrorKind::InvalidInput
                    );
                }
                if chunk == 65536 {
                    let mut bad = region;
                    bad.west = -179.0;
                    bad.east = -178.9;
                    assert!(source.check_region(bad).is_err());
                    let error = unsafe { terrain.compute(&rows, &raw, &pixels, chunk, 0, 0, 0) }
                        .err()
                        .unwrap();
                    assert_eq!(error.kind, ErrorKind::InvalidInput);
                    let output = device.allocate(count * 24);
                    let status = device.allocate(8);
                    let foreign = Device::new();
                    let error = unsafe {
                        terrain.compute(&rows, &raw, &pixels, chunk, device.other, output, status)
                    }
                    .err()
                    .unwrap();
                    assert_eq!(error.kind, ErrorKind::InvalidInput);
                    drop(foreign);
                    unsafe {
                        assert_eq!(cuCtxSetCurrent(device.context), 0);
                    }
                    let error = unsafe {
                        terrain.compute(&rows, &raw, &pixels, chunk, device.other, output, output)
                    }
                    .err()
                    .unwrap();
                    assert_eq!(error.kind, ErrorKind::InvalidInput);
                    unsafe {
                        assert_eq!(cuMemFree_v2(output), 0);
                        assert_eq!(cuMemFree_v2(status), 0);
                    }
                }
                let output = device.allocate(count * 24);
                let status = device.allocate(8);
                let mut execution = unsafe {
                    terrain.compute(&rows, &raw, &pixels, chunk, device.other, output, status)
                }
                .unwrap();
                terrain.close().unwrap();
                drop(terrain);
                if let Some(resources) = &resources {
                    resources.clear().unwrap();
                    let info = resources.info().unwrap();
                    assert_eq!(info[3], 0, "clear retained device extents");
                    assert!(
                        info[1] > 0,
                        "execution lease lost its native allocation charges"
                    );
                }
                let _ = execution.query().unwrap();
                if chunk == 65536 {
                    execution.wait().unwrap();
                }
                execution.close().unwrap();
                if let Some(resources) = &resources {
                    assert_eq!(
                        resources.info().unwrap()[1],
                        0,
                        "completed last lease leaked charges"
                    );
                }
                let actual: Vec<f64> = device
                    .download(output, count * 24)
                    .chunks_exact(8)
                    .map(|b| f64::from_ne_bytes(b.try_into().unwrap()))
                    .collect();
                assert_eq!(
                    u64::from_ne_bytes(device.download(status, 8).try_into().unwrap()),
                    0,
                    "unexpected unresolved physical nodes"
                );
                maximum = maximum.max(compare(&actual, &expected));
                unsafe {
                    assert_eq!(cuMemFree_v2(output), 0);
                    assert_eq!(cuMemFree_v2(status), 0);
                }
                checked += 1;
                nodes += count;
            }
            *source.shared.device_tiles.lock().unwrap() = None;
        }
    }
    assert!(checked > 0 && nodes > 0);
    println!("NATIVE_TERRAIN controls={checked} nodes={nodes} max_ecef_m={maximum:.17e}");
}

#[test]
#[ignore = "on-demand complete independent terrain arrays; testing control_adapter DSO and GPU admission required"]
fn independent_native_atlas() {
    let root = PathBuf::from(std::env::var_os("CUGEO_TERRAIN_CONTROL").unwrap());
    let manifest = fs::read_to_string(root.join("CONTROL.tsv")).unwrap();
    let device = Device::new();
    let mut checked = std::collections::BTreeSet::new();
    for record in manifest.lines() {
        let f: Vec<_> = record.split('\t').collect();
        if !checked.insert(f[0].to_owned()) {
            continue;
        }
        let source = TerrainSource::open(Path::new(f[2]), Path::new(f[3])).unwrap();
        let region = Region {
            west: f[4].parse().unwrap(),
            south: f[5].parse().unwrap(),
            east: f[6].parse().unwrap(),
            north: f[7].parse().unwrap(),
        };
        for retained in [false, true] {
            if retained {
                let path = std::env::var_os("CUGEO_PHYSICAL_TERRAIN_LIBRARY").unwrap();
                *source.shared.device_tiles.lock().unwrap() = Some(Arc::new(
                    TileResources::new(Path::new(&path), device.context, usize::MAX).unwrap(),
                ));
            }
            let terrain = source
                .prepare(region, device.context, device.stream)
                .unwrap();
            type Compare =
                unsafe extern "C" fn(*mut c_void, *const c_char, *mut c_char, usize) -> i32;
            let symbol = unsafe {
                dlsym(
                    terrain.api.library,
                    c"cugeo_terrain_control_compare".as_ptr(),
                )
            };
            assert!(
                !symbol.is_null(),
                "testing DSO with complete-array comparison is required"
            );
            let compare: Compare = unsafe { std::mem::transmute(symbol) };
            let folder = CString::new(root.join(f[0]).as_os_str().as_encoded_bytes()).unwrap();
            call(|error, size| unsafe { compare(terrain.handle, folder.as_ptr(), error, size) })
                .unwrap();
            *source.shared.device_tiles.lock().unwrap() = None;
        }
    }
    assert!(!checked.is_empty());
    println!(
        "NATIVE_ATLAS full independent heights/metadata/trees atlases={}",
        checked.len()
    );
}

#[test]
fn strict_hgt_inputs_and_coverage() {
    let root = std::env::temp_dir().join(format!("cugeo-terrain-inputs-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let geoid = Geoid {
        identity: None,
        values: vec![0.0; 4],
        width: 2,
        height: 2,
        lat0: 2.0,
        lon0: -1.0,
        dlat: 4.0,
        dlon: 4.0,
        global_longitudes: false,
    };
    let region = Region {
        west: 0.1,
        south: 0.1,
        east: 0.2,
        north: 0.2,
    };
    assert_eq!(
        DemIndex::scan(&root).err().unwrap().kind,
        ErrorKind::InvalidInput
    );
    fs::write(root.join("invalid.hgt"), [0u8; 2]).unwrap();
    assert_eq!(
        DemIndex::scan(&root).err().unwrap().kind,
        ErrorKind::InvalidInput
    );
    fs::remove_file(root.join("invalid.hgt")).unwrap();
    fs::write(root.join("N00E000.hgt"), [0u8; 2]).unwrap();
    assert_eq!(
        DemIndex::scan(&root).err().unwrap().kind,
        ErrorKind::InvalidInput
    );
    let file = fs::File::create(root.join("N00E000.hgt")).unwrap();
    file.set_len(1201 * 1201 * 2).unwrap();
    drop(file);
    let source = DemIndex::scan(&root).unwrap();
    source.check_region(&geoid, region).unwrap();
    let mut missing = region;
    missing.east = 1.0;
    assert_eq!(
        source.check_region(&geoid, missing).unwrap_err().kind,
        ErrorKind::InvalidInput
    );
    let file = fs::File::create(root.join("N00E001.hgt")).unwrap();
    file.set_len(3601 * 3601 * 2).unwrap();
    drop(file);
    let source = DemIndex::scan(&root).unwrap();
    assert_eq!(
        source.check_region(&geoid, missing).unwrap_err().kind,
        ErrorKind::UnsupportedMeaning
    );
    let mut bytes = vec![0u8; 1201 * 1201 * 2];
    bytes[0] = 0x80;
    bytes[1] = 0x00;
    fs::write(root.join("N00E000.hgt"), bytes).unwrap();
    assert_eq!(
        source.prepare(&geoid, region).err().unwrap().kind,
        ErrorKind::InvalidInput
    );
    assert_eq!(
        Geoid::read(&root.join("absent.tif")).err().unwrap().kind,
        ErrorKind::InvalidInput
    );
    fs::write(root.join("malformed.tif"), b"invalid TIFF").unwrap();
    assert_eq!(
        Geoid::read(&root.join("malformed.tif")).err().unwrap().kind,
        ErrorKind::InvalidInput
    );
    fs::remove_dir_all(root).unwrap();
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! On-demand CPU controls at the caller-selected terrain DSO boundary.
use super::*;

fn prepared(root: &Path, cell: i32, value: f64) -> source::PreparedTile {
    let path = root.join(format!("{cell}.input"));
    if !path.exists() {
        std::fs::write(&path, value.to_ne_bytes()).unwrap();
    }
    let file = cugeo_raster::FileIdentity::capture(&path).unwrap();
    source::PreparedTile {
        identity: Some(TileIdentity {
            hgt: file.clone(),
            geoid: file,
            west: cell,
            south: 0,
            size: 1,
        }),
        raw: Arc::new(vec![value]),
        geoid: vec![0.0],
        rows: vec![0],
        cols: vec![0],
        wr: vec![0.0],
        wc: vec![0.0],
        size: 1,
        geoid_height: 1,
        geoid_width: 1,
        west: cell,
        south: 0,
    }
}
fn value(atlas: &Terrain) -> f64 {
    type Value = unsafe extern "C" fn(*mut c_void, *mut f64, *mut c_char, usize) -> c_int;
    let symbol = unsafe { dlsym(atlas.api.library, c"cugeo_terrain_control_value".as_ptr()) };
    assert!(!symbol.is_null());
    let get: Value = unsafe { std::mem::transmute(symbol) };
    let mut out = f64::NAN;
    call(|e, n| unsafe { get(atlas.handle, &mut out, e, n) }).unwrap();
    out
}

#[test]
fn explicit_eviction_covers_cpp_leases_handoff_and_cumulative_counts() {
    let root = std::env::temp_dir().join(format!(
        "cugeo-admission-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&root).unwrap();
    let path = root.join("control.so");
    assert!(std::process::Command::new("c++")
        .args([
            "-std=c++17",
            "-pthread",
            "-shared",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-Werror"
        ])
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("terrain/control_adapter_cpu.cpp"))
        .arg("-o")
        .arg(&path)
        .status()
        .unwrap()
        .success());
    {
        let owner = TileResources::new(&path, 1, 16).unwrap();
        let a = [prepared(&root, 0, 7.0)];
        let b = [prepared(&root, 1, -9.0)];
        let c = [prepared(&root, 2, 42.0)];
        let mut atlas = owner.assemble(&a, 1, 7).unwrap();
        // SWATH.md: one completed publication; subsequent retained lookups are hits.
        assert_eq!(owner.info().unwrap(), [16, 8, 8, 8, 0, 1, 1, 0, 0]);
        {
            let state = owner.tiles.lock().unwrap();
            let tile = &state.entries[a[0].identity.as_ref().unwrap()];
            assert_eq!(
                Arc::strong_count(tile),
                1,
                "exercise sole Rust cache reference"
            );
            assert!(!tile.unleased().unwrap(), "C++ atlas owns the tile");
        }
        owner.evict_unused().unwrap();
        assert_eq!(owner.info().unwrap()[3..], [8, 0, 1, 1, 0, 0]);
        let mut again = owner.assemble(&a, 1, 9).unwrap();
        assert_eq!(value(&again), 7.0);
        again.close().unwrap();
        let mut other = owner.assemble(&b, 1, 7).unwrap();
        other.close().unwrap();
        assert_eq!(owner.info().unwrap(), [16, 16, 16, 16, 0, 2, 2, 1, 0]);
        assert_eq!(
            owner.assemble(&c, 1, 7).err().unwrap().kind,
            ErrorKind::ResourceLimit
        );
        assert_eq!(
            owner.info().unwrap()[6..],
            [2, 1, 0],
            "failed build never published"
        );
        owner.evict_unused().unwrap();
        assert_eq!(owner.info().unwrap(), [16, 8, 16, 8, 0, 1, 2, 1, 1]);
        let mut reacquired = owner.assemble(&b, 1, 7).unwrap();
        assert_eq!(value(&reacquired), -9.0);
        reacquired.close().unwrap();
        assert_eq!(owner.info().unwrap()[6..], [3, 1, 1]);
        // Execution ownership keeps the C++ atlas alive after its model handle closes.
        type Lease =
            unsafe extern "C" fn(*mut c_void, *mut *mut c_void, *mut c_char, usize) -> c_int;
        let symbol = unsafe { dlsym(atlas.api.library, c"cugeo_terrain_control_lease".as_ptr()) };
        assert!(!symbol.is_null());
        let lease: Lease = unsafe { std::mem::transmute(symbol) };
        let mut handle = std::ptr::null_mut();
        call(|e, n| unsafe { lease(atlas.handle, &mut handle, e, n) }).unwrap();
        let mut execution = Terrain {
            api: atlas.api.clone(),
            handle,
        };
        atlas.close().unwrap();
        owner.evict_unused().unwrap();
        assert_eq!(owner.info().unwrap(), [16, 8, 16, 8, 0, 1, 3, 1, 2]);
        assert_eq!(value(&execution), 7.0);
        let mut cached = owner.assemble(&a, 1, 7).unwrap();
        assert_eq!(value(&cached), 7.0);
        cached.close().unwrap();
        execution.close().unwrap();
        // The cache owns the allocation until the caller explicitly evicts it.
        assert_eq!(owner.info().unwrap()[1], 8);
        owner.evict_unused().unwrap();
        assert_eq!(owner.info().unwrap(), [16, 0, 16, 0, 0, 0, 3, 2, 3]);
        let mut rebuilt = owner.assemble(&a, 1, 7).unwrap();
        rebuilt.close().unwrap();
        let handoff = owner.tiles.lock().unwrap().entries[a[0].identity.as_ref().unwrap()].clone();
        assert!(
            handoff.unleased().unwrap(),
            "no native lease during Rust-only handoff"
        );
        owner.evict_unused().unwrap();
        assert_eq!(
            owner.info().unwrap()[5],
            1,
            "Rust handoff must keep cached entry"
        );
        drop(handoff);
        owner.evict_unused().unwrap();
        assert_eq!(owner.info().unwrap(), [16, 0, 16, 0, 0, 0, 4, 2, 4]);
        let mut active = owner.assemble(&a, 1, 7).unwrap();
        owner.clear().unwrap();
        owner.clear().unwrap();
        assert_eq!(owner.info().unwrap(), [16, 8, 16, 0, 0, 0, 5, 2, 5]);
        assert_eq!(value(&active), 7.0);
        active.close().unwrap();
        assert_eq!(owner.info().unwrap(), [16, 0, 16, 0, 0, 0, 5, 2, 5]);
        owner.assemble(&a, 1, 7).unwrap().close().unwrap();
        owner.assemble(&b, 1, 7).unwrap().close().unwrap();
        let failed = [prepared(&root, 0, 7.0), prepared(&root, 2, 42.0)];
        assert_eq!(
            owner.assemble(&failed, 1, 7).err().unwrap().kind,
            ErrorKind::ResourceLimit
        );
        assert_eq!(
            owner.info().unwrap(),
            [16, 16, 16, 16, 0, 2, 7, 3, 5],
            "count retained lookup before later failure"
        );
        owner.clear().unwrap();
        let start = std::sync::Barrier::new(4);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                let (owner, a, start) = (&owner, &a, &start);
                scope.spawn(move || {
                    start.wait();
                    let mut atlas = owner.assemble(a, 1, 7).unwrap();
                    assert_eq!(value(&atlas), 7.0);
                    atlas.close().unwrap();
                });
            }
        });
        assert_eq!(owner.info().unwrap(), [16, 8, 16, 8, 0, 1, 8, 6, 7]);
    }
    std::fs::remove_dir_all(root).unwrap();
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Merge-tier public native creation/lifecycle qualification. Pixel expectations
//! come from input arithmetic and the explicit uniform-fill contract; GDAL
//! 3.8.4 independently reopens the actual published files.

use cugeo_raster::{
    Error, MemoryAdmission, NativeRaster, NativeSampleType, RasterWriteOption, RasterWriteProfile,
    RasterWriteSession, RasterWriteValue as V, TiffWriteBlockLayout,
};
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT: AtomicU64 = AtomicU64::new(0);
struct Directory(PathBuf);
impl Directory {
    fn new() -> Self {
        let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!(
            "writer-public-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn options() -> [RasterWriteOption<'static>; 6] {
    [
        RasterWriteOption {
            key: "driver",
            values: &[V::Text("gTiFf")],
        },
        RasterWriteOption {
            key: "width",
            values: &[V::Integer(7)],
        },
        RasterWriteOption {
            key: "height",
            values: &[V::Integer(5)],
        },
        RasterWriteOption {
            key: "count",
            values: &[V::Integer(1)],
        },
        RasterWriteOption {
            key: "dtype",
            values: &[V::Text("uint16")],
        },
        RasterWriteOption {
            key: "nodata",
            values: &[V::Number(7.5)],
        },
    ]
}

#[test]
fn relative_destination_uses_creation_directory() {
    const CHILD: &str = "CUGEO_RASTER_TEST_RELATIVE_WRITER";
    if let Ok(entry) = std::env::var(CHILD) {
        if entry.ends_with("deep") {
            for depth in 0..90 {
                let name = format!("{depth:02}-{}", "d".repeat(57));
                std::fs::create_dir(&name).unwrap();
                std::env::set_current_dir(name).unwrap();
            }
            std::fs::create_dir("other").unwrap();
        }
        let admission = MemoryAdmission::try_new(1_000_000, 4096).unwrap();
        let target = PathBuf::from("./output.tif");
        let mut session = if entry.starts_with("typed") {
            let profile = RasterWriteProfile::from_options(&options()).unwrap();
            RasterWriteSession::create(profile, target, admission, 128).unwrap()
        } else {
            RasterWriteSession::from_options(&options(), &target, admission, 128).unwrap()
        };
        std::env::set_current_dir("other").unwrap();
        assert_eq!(session.close().unwrap().path().as_os_str(), "./output.tif");
        assert!(std::path::Path::new("../output.tif").is_file());
        assert!(!std::path::Path::new("output.tif").exists());
        return;
    }
    for entry in ["typed", "options", "typed-deep", "options-deep"] {
        let directory = Directory::new();
        std::fs::create_dir(directory.0.join("other")).unwrap();
        let status = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "relative_destination_uses_creation_directory"])
            .env(CHILD, entry)
            .current_dir(&directory.0)
            .status()
            .unwrap();
        assert!(status.success(), "{entry}: {status}");
    }
}

#[test]
fn destination_storage_is_admitted_until_session_release() {
    let directory = Directory::new();
    let short = directory.0.join("output.tif");
    let long = directory.0.join(format!("{}output.tif", "./".repeat(1500)));
    let short_gate = MemoryAdmission::try_new(1_000_000, 4096).unwrap();
    let long_gate = MemoryAdmission::try_new(1_000_000, 4096).unwrap();
    let short_session =
        RasterWriteSession::from_options(&options(), &short, short_gate.clone(), 128).unwrap();
    let long_session =
        RasterWriteSession::from_options(&options(), &long, long_gate.clone(), 128).unwrap();
    let extra = long_gate.info().unwrap().current_bytes - short_gate.info().unwrap().current_bytes;
    assert!(extra >= long.as_os_str().len() - short.as_os_str().len());
    drop((short_session, long_session));
    assert_eq!(short_gate.info().unwrap().current_bytes, 0);
    assert_eq!(long_gate.info().unwrap().current_bytes, 0);
}

#[test]
fn destination_spelling_and_invalid_paths_are_preserved() {
    for target in ["", ".", "..", "/"] {
        assert!(matches!(
            RasterWriteSession::from_options(
                &options(),
                std::path::Path::new(target),
                MemoryAdmission::try_new(1_000_000, 4096).unwrap(),
                128,
            ),
            Err(Error::InvalidArgument(_))
        ));
    }
    let directory = Directory::new();
    let target = directory.0.join("./output.tif");
    let mut session = RasterWriteSession::from_options(
        &options(),
        &target,
        MemoryAdmission::try_new(1_000_000, 4096).unwrap(),
        128,
    )
    .unwrap();
    assert_eq!(
        session.close().unwrap().path().as_os_str(),
        target.as_os_str()
    );
    let target = directory.0.join("output.tif/.");
    assert!(matches!(
        RasterWriteSession::from_options(
            &options(),
            &target,
            MemoryAdmission::try_new(1_000_000, 4096).unwrap(),
            128,
        ),
        Err(Error::Io(_))
    ));
    assert!(directory.0.join("output.tif").is_file());
}

#[cfg(all(
    target_pointer_width = "64",
    any(feature = "nvtiff", feature = "nvjpeg2k")
))]
#[test]
fn device_encoder_integer_limits_refuse_before_cuda_queries_or_mutation() {
    use cugeo_raster::{ColorInterpretation, RasterWriteDriver, WriteBandMetadata};
    let directory = Directory::new();
    let target = directory.0.join("encoder-bounds");
    std::fs::write(&target, b"old destination").unwrap();
    let too_large = u32::MAX as usize + 1;
    for driver in [
        #[cfg(feature = "nvtiff")]
        RasterWriteDriver::GeoTiff,
        #[cfg(feature = "nvjpeg2k")]
        RasterWriteDriver::Jp2,
    ] {
        for (width, height, blocks) in [
            (
                too_large,
                2,
                TiffWriteBlockLayout::Strips { rows_per_strip: 2 },
            ),
            (
                2,
                too_large,
                TiffWriteBlockLayout::Strips { rows_per_strip: 2 },
            ),
            (
                2,
                2,
                TiffWriteBlockLayout::Tiles {
                    width: too_large,
                    height: 16,
                },
            ),
        ] {
            if driver == RasterWriteDriver::Jp2
                && matches!(blocks, TiffWriteBlockLayout::Tiles { .. })
            {
                continue;
            }
            let profile = RasterWriteProfile::new(
                driver,
                width,
                height,
                NativeSampleType::U8,
                vec![WriteBandMetadata::new(ColorInterpretation::Gray)],
            )
            .unwrap()
            .with_block_layout(blocks);
            let admission = MemoryAdmission::try_new(1_000_000, 1024).unwrap();
            let mut writer =
                RasterWriteSession::create(profile, target.clone(), admission.clone(), 8).unwrap();
            let before = admission.info().unwrap().current_bytes;
            assert!(matches!(
                writer.preflight_device(),
                Err(Error::Unsupported(_))
            ));
            assert!(writer.is_open());
            assert_eq!(writer.budget().unwrap().sample_disk_bytes, 0);
            assert_eq!(admission.info().unwrap().current_bytes, before);
            assert_eq!(std::fs::read(&target).unwrap(), b"old destination");
            writer.abort();
            drop(writer);
            assert_eq!(admission.info().unwrap().current_bytes, 0);
        }
    }
}

#[test]
fn exhausted_working_capacity_retains_terminal_diagnostic_and_cleanup() {
    use cugeo_raster::{
        ColorInterpretation, MemoryAdmissionResult, RasterWriteDriver, WriteBandMetadata,
    };
    let directory = Directory::new();
    let target = directory.0.join("budget.tif");
    std::fs::write(&target, b"old destination").unwrap();
    let profile = RasterWriteProfile::new(
        RasterWriteDriver::GeoTiff,
        4,
        4,
        NativeSampleType::U16,
        vec![WriteBandMetadata::new(ColorInterpretation::Gray)],
    )
    .unwrap();
    let admission = MemoryAdmission::try_new(1_000_000, 1024).unwrap();
    let mut writer =
        RasterWriteSession::create(profile, target.clone(), admission.clone(), 64).unwrap();
    let before = admission.info().unwrap();
    let held = match admission
        .try_admit(before.capacity_bytes - before.current_bytes, 1)
        .unwrap()
    {
        MemoryAdmissionResult::Acquired(lease) => lease,
        MemoryAdmissionResult::WouldBlock => panic!("remaining capacity must fit exactly"),
    };
    assert_eq!(
        admission.info().unwrap().current_bytes,
        before.capacity_bytes
    );
    let first = writer.close().unwrap_err();
    let Error::ResourceLimit(message) = first else {
        panic!("{first:?}")
    };
    assert!(!message.is_empty());
    let original = message.clone();
    drop(held);
    assert!(matches!(writer.close(), Err(Error::ResourceLimit(message)) if message == &original));
    assert!(writer.receipt().is_none());
    assert_eq!(std::fs::read(&target).unwrap(), b"old destination");
    drop(writer);
    assert_eq!(admission.info().unwrap().current_bytes, 0);
    assert_eq!(std::fs::read_dir(&directory.0).unwrap().count(), 1);
}

#[test]
fn immutable_device_refusal_needs_no_source_and_preserves_open_state() {
    use cugeo_raster::{
        ColorInterpretation, OverviewResampling, RasterWriteDriver, WriteBandMetadata,
    };
    let directory = Directory::new();
    let target = directory.0.join("unpublished.tif");
    std::fs::write(&target, b"old destination").unwrap();
    let profile = RasterWriteProfile::new(
        RasterWriteDriver::Cog,
        4,
        4,
        NativeSampleType::U16,
        vec![WriteBandMetadata::new(ColorInterpretation::Gray)],
    )
    .unwrap()
    .with_block_layout(TiffWriteBlockLayout::Tiles {
        width: 16,
        height: 16,
    })
    .with_overviews(vec![2], OverviewResampling::Nearest)
    .unwrap();
    let mut writer = RasterWriteSession::create(
        profile,
        target.clone(),
        MemoryAdmission::try_new(1_000_000, 1024).unwrap(),
        64,
    )
    .unwrap();
    assert!(matches!(
        writer.preflight_device(),
        Err(Error::Unsupported(_))
    ));
    assert!(writer.is_open());
    assert!(writer.receipt().is_none());
    assert_eq!(writer.budget().unwrap().sample_disk_bytes, 0);
    assert_eq!(std::fs::read(&target).unwrap(), b"old destination");
    writer.abort();
    assert!(matches!(
        writer.preflight_device(),
        Err(Error::InvalidArgument(_))
    ));
    assert_eq!(std::fs::read(&target).unwrap(), b"old destination");
}

#[test]
fn normalized_mapping_and_typed_profiles_share_real_lifecycle_and_reopen() {
    let directory = Directory::new();
    let mut values = options().to_vec();
    values.push(RasterWriteOption {
        key: "interleave",
        values: &[V::Text("band")],
    });
    values.push(RasterWriteOption {
        key: "blockxsize",
        values: &[V::Integer(7)],
    });
    values.push(RasterWriteOption {
        key: "blockysize",
        values: &[V::Integer(256)],
    });
    let profile = RasterWriteProfile::from_options(&values).unwrap();
    assert_eq!(
        profile.block_layout(),
        TiffWriteBlockLayout::Strips { rows_per_strip: 5 }
    );
    assert_eq!(profile.nodata(), Some(7.5));
    let gate = MemoryAdmission::try_new(1_000_000, 512).unwrap();
    let path = directory.0.join("copied.tif");
    let mut writer = RasterWriteSession::from_options(&values, &path, gate.clone(), 64).unwrap();
    assert_eq!(writer.profile(), &profile);
    assert!(writer.receipt().is_none());
    assert!(!path.exists());
    {
        let mut input: Vec<u16> = (0..35).map(|n| n * 11 + 3).collect();
        let raster = unsafe {
            NativeRaster::from_raw(
                input.as_ptr().cast(),
                input.len() * 2,
                7,
                5,
                1,
                14,
                2,
                2,
                NativeSampleType::U16,
            )
            .unwrap()
        };
        writer.write_full(&raster, input.capacity() * 2).unwrap();
        assert!(!path.exists());
        input.fill(65535);
    }
    writer.close().unwrap();
    assert!(writer.receipt().unwrap().atomically_published());
    assert_eq!(
        writer
            .receipt()
            .unwrap()
            .budget()
            .borrowed_host_backing_peak_bytes,
        70
    );
    let encoded = std::fs::read(&path).unwrap();
    writer.close().unwrap();
    writer.abort();
    assert_eq!(std::fs::read(&path).unwrap(), encoded);
    assert!(writer.receipt().is_some());
    drop(writer);
    assert_eq!(gate.info().unwrap().current_bytes, 0);
    let fill = directory.0.join("fill.tif");
    let mut writer = RasterWriteSession::create(profile, fill, gate.clone(), 64).unwrap();
    writer.close().unwrap();
    drop(writer);
    assert_eq!(gate.info().unwrap().current_bytes, 0);
    let reference=Command::new("uv").args(["run","--no-project","--python"])
        .arg(std::env::var_os("PYTHON").unwrap_or_else(||"python3".into()))
        .args(["python","-c",r#"
import pathlib,sys
import numpy as np
from osgeo import gdal
gdal.UseExceptions()
assert gdal.VersionInfo('RELEASE_NAME')=='3.8.4'
root=pathlib.Path(sys.argv[1]); paths=list(root.glob('*.tif')); assert len(paths)==2
for path in paths:
 ds=gdal.Open(str(path)); band=ds.GetRasterBand(1)
 expected=np.full((5,7),8,np.uint16) if path.stem=='fill' else (np.arange(35,dtype=np.uint16)*11+3).reshape(5,7)
 np.testing.assert_array_equal(band.ReadAsArray(),expected)
 assert band.GetNoDataValue()==7.5
 assert ds.GetSpatialRef() is None
 assert band.GetColorInterpretation()==gdal.GCI_GrayIndex
 if path.stem=='fill': np.testing.assert_array_equal(band.GetMaskBand().ReadAsArray(),np.full((5,7),255,np.uint8))
print('GDAL 3.8.4: 2 public session outputs, 70 exact samples, fractional fill/mask, raw CRS absence')
"#]).arg(&directory.0).output().unwrap();
    assert!(
        reference.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&reference.stdout),
        String::from_utf8_lossy(&reference.stderr)
    );
    eprint!("{}", String::from_utf8_lossy(&reference.stdout));
}

#[test]
fn creation_conflicts_types_and_capabilities_keep_destination_untouched() {
    let directory = Directory::new();
    let path = directory.0.join("result.tif");
    std::fs::write(&path, b"old").unwrap();
    for (extra, unsupported) in [
        (
            RasterWriteOption {
                key: "WIDTH",
                values: &[V::Integer(7)],
            },
            false,
        ),
        (
            RasterWriteOption {
                key: "width",
                values: &[V::Boolean(true)],
            },
            false,
        ),
        (
            RasterWriteOption {
                key: "driver",
                values: &[V::Text("JP2")],
            },
            true,
        ),
        (
            RasterWriteOption {
                key: "dtype",
                values: &[V::Text("uint64")],
            },
            true,
        ),
        (
            RasterWriteOption {
                key: "nodata",
                values: &[V::Number(f64::INFINITY)],
            },
            true,
        ),
        (
            RasterWriteOption {
                key: "driver",
                values: &[V::Text("GEOTIFF")],
            },
            true,
        ),
    ] {
        let mut values = options().to_vec();
        if extra.key != "WIDTH" {
            values.retain(|option| option.key != extra.key);
        }
        values.push(extra);
        let result = RasterWriteSession::from_options(
            &values,
            &path,
            MemoryAdmission::try_new(1_000_000, 512).unwrap(),
            64,
        );
        match result {
            Err(Error::Unsupported(_)) if unsupported => {}
            Err(Error::InvalidArgument(_)) if !unsupported => {}
            _ => panic!("wrong refusal class"),
        }
        assert_eq!(std::fs::read(&path).unwrap(), b"old");
        assert_eq!(std::fs::read_dir(&directory.0).unwrap().count(), 1);
    }
}

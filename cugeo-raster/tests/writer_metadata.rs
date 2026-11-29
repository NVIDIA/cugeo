// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Merge-tier immutable metadata and admission checks through public native creation.

use cugeo_raster::io::{
    BandText, MetadataAvailability, MetadataCatalog, MetadataDomain, MetadataDomainKind,
    MetadataItem, MetadataOrigin, MetadataValue,
};
use cugeo_raster::{
    ColorInterpretation, Error, MemoryAdmission, NativeSampleType, RasterWriteDriver,
    RasterWriteOption, RasterWriteProfile, RasterWriteSession, RasterWriteValue as V,
    WriteBandMetadata,
};

fn profile() -> RasterWriteProfile {
    RasterWriteProfile::new(
        RasterWriteDriver::GeoTiff,
        7,
        5,
        NativeSampleType::U16,
        vec![WriteBandMetadata::new(ColorInterpretation::Gray)],
    )
    .unwrap()
}

fn catalog(value: String) -> MetadataCatalog {
    MetadataCatalog {
        discovery: MetadataAvailability::Present,
        domains: vec![MetadataDomain {
            band_index: None,
            name: "custom".into(),
            kind: MetadataDomainKind::KeyValue,
            availability: MetadataAvailability::Present,
            origin: MetadataOrigin::Embedded,
            listed: true,
            items: vec![MetadataItem {
                key: Some("λ".into()),
                value,
            }],
        }],
        bands: vec![BandText {
            description: MetadataValue::Absent,
            unit: MetadataValue::Absent,
        }],
    }
}

#[test]
fn owned_inner_text_and_catalog_copies_require_real_admission() {
    for (index, profile) in [
        RasterWriteProfile::new(
            RasterWriteDriver::GeoTiff,
            7,
            5,
            NativeSampleType::U16,
            vec![WriteBandMetadata::new(ColorInterpretation::Gray)
                .with_description("λ".repeat(128 * 1024))],
        )
        .unwrap(),
        profile()
            .with_metadata(catalog("λ".repeat(128 * 1024)))
            .unwrap(),
    ]
    .into_iter()
    .enumerate()
    {
        let target = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!(
            "metadata-budget-{}-{index}.tif",
            std::process::id()
        ));
        std::fs::create_dir_all(target.parent().unwrap()).unwrap();
        std::fs::write(&target, b"old destination").unwrap();
        let gate = MemoryAdmission::try_new(64 * 1024, 1024).unwrap();
        assert!(matches!(
            RasterWriteSession::create(profile.clone(), target.clone(), gate.clone(), 64),
            Err(Error::ResourceLimit(_))
        ));
        assert_eq!(std::fs::read(&target).unwrap(), b"old destination");
        assert_eq!(gate.info().unwrap().current_bytes, 0);
        let retained_gate = MemoryAdmission::try_new(16 * 1024 * 1024, 2048).unwrap();
        let accepted =
            RasterWriteSession::create(profile, target.clone(), retained_gate.clone(), 64).unwrap();
        // The writer contract charges resident owned metadata until session release.
        assert!(retained_gate.info().unwrap().current_bytes >= 256 * 1024);
        drop(accepted);
        assert_eq!(retained_gate.info().unwrap().current_bytes, 0);
        assert_eq!(std::fs::read(&target).unwrap(), b"old destination");
        std::fs::remove_file(target).unwrap();
    }
}

#[test]
fn owned_spare_metadata_capacity_is_admitted_and_released() {
    fn reserved_text() -> String {
        let mut value = String::with_capacity(128 * 1024);
        value.push('x');
        value
    }
    fn input(case: usize) -> (RasterWriteProfile, usize) {
        let mut profile = profile();
        let text = reserved_text();
        let capacity = text.capacity();
        match case {
            0 | 1 => {
                let band = WriteBandMetadata::new(ColorInterpretation::Gray);
                let band = if case == 0 {
                    band.with_description(text)
                } else {
                    band.with_unit(text)
                };
                profile = RasterWriteProfile::new(
                    RasterWriteDriver::GeoTiff,
                    7,
                    5,
                    NativeSampleType::U16,
                    vec![band],
                )
                .unwrap();
            }
            _ => {
                let mut metadata = catalog("value".into());
                match case {
                    2 => metadata.domains[0].items[0].value = text,
                    3 => metadata.domains[0].items[0].key = Some(text),
                    4 => metadata.domains[0].name = text,
                    5 => metadata.bands[0].description = MetadataValue::Present(text),
                    6 => metadata.bands[0].unit = MetadataValue::Present(text),
                    7 => metadata.domains.reserve_exact(capacity),
                    8 => metadata.domains[0].items.reserve_exact(capacity),
                    9 => metadata.bands.reserve_exact(capacity),
                    _ => unreachable!(),
                }
                profile = profile.with_metadata(metadata).unwrap();
            }
        }
        (profile, capacity)
    }
    struct Target(std::path::PathBuf);
    impl Drop for Target {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    for case in 0..10 {
        let target = Target(
            std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
                .join(format!("metadata-spare-{}-{case}.tif", std::process::id())),
        );
        std::fs::create_dir_all(target.0.parent().unwrap()).unwrap();
        std::fs::write(&target.0, b"old destination").unwrap();
        let gate = MemoryAdmission::try_new(64 * 1024, 1024).unwrap();
        let (profile, _) = input(case);
        assert!(
            matches!(
                RasterWriteSession::create(profile, target.0.clone(), gate.clone(), 64),
                Err(Error::ResourceLimit(_))
            ),
            "case {case}"
        );
        assert_eq!(gate.info().unwrap().current_bytes, 0);
        assert_eq!(std::fs::read(&target.0).unwrap(), b"old destination");
        let gate = MemoryAdmission::try_new(64 * 1024 * 1024, 2048).unwrap();
        let (profile, minimum) = input(case);
        let session =
            RasterWriteSession::create(profile, target.0.clone(), gate.clone(), 64).unwrap();
        // The writer contract retains actual owned capacities until release.
        assert!(gate.info().unwrap().current_bytes >= minimum);
        drop(session);
        assert_eq!(gate.info().unwrap().current_bytes, 0);
        assert_eq!(std::fs::read(&target.0).unwrap(), b"old destination");
    }
}

#[test]
fn primitive_creation_detaches_strings_and_reopens_without_pixels() {
    let target = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("metadata-native-{}.tif", std::process::id()));
    std::fs::create_dir_all(target.parent().unwrap()).unwrap();
    let mut text = "μ & a=b".to_string();
    let gate = MemoryAdmission::try_new(2 * 1024 * 1024, 2048).unwrap();
    let mut writer = {
        let values = [
            RasterWriteOption {
                key: "driver",
                values: &[V::Text("GTiff")],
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
                key: "descriptions",
                values: &[V::Text(&text)],
            },
            RasterWriteOption {
                key: "units",
                values: &[V::Text("m/s")],
            },
            RasterWriteOption {
                key: "metadata",
                values: &[V::None, V::Text("custom"), V::Text("λ"), V::Text(&text)],
            },
        ];
        RasterWriteSession::from_options(&values, &target, gate.clone(), 64).unwrap()
    };
    text.clear();
    assert_eq!(writer.profile().bands()[0].description(), Some("μ & a=b"));
    writer.close().unwrap();
    assert!(writer.receipt().unwrap().atomically_published());
    drop(writer);
    assert_eq!(gate.info().unwrap().current_bytes, 0);
    let reference = std::process::Command::new("uv")
        .args(["run", "--offline", "--no-project", "--python"])
        .arg(
            std::env::var_os("CUGEO_GDAL_REFERENCE_PYTHON")
                .filter(|value| !value.is_empty())
                .expect("pinned GDAL interpreter"),
        )
        .args([
            "python",
            "-c",
            r#"
import sys
from osgeo import gdal
gdal.UseExceptions(); assert gdal.VersionInfo('RELEASE_NAME') == '3.8.4'
d=gdal.Open(sys.argv[1]); b=d.GetRasterBand(1)
assert b.GetDescription() == 'μ & a=b'
assert b.GetUnitType() == 'm/s'
assert d.GetMetadata('custom') == {'λ':'μ & a=b'}
assert all(value == 0 for row in b.ReadAsArray().tolist() for value in row)
"#,
        ])
        .arg(&target)
        .output()
        .unwrap();
    assert!(
        reference.status.success(),
        "{}",
        String::from_utf8_lossy(&reference.stderr)
    );
    std::fs::remove_file(target).unwrap();
}

#[test]
fn metadata_publication_failure_is_terminal_and_preserves_destination() {
    let root = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("metadata-rename-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let target = root.join("output.tif");
    std::fs::create_dir(&target).unwrap();
    std::fs::write(target.join("keep"), b"old destination").unwrap();
    let profile = profile().with_metadata(catalog("雪 & a=b".into())).unwrap();
    let gate = MemoryAdmission::try_new(2 * 1024 * 1024, 2048).unwrap();
    let mut writer = RasterWriteSession::create(profile, target.clone(), gate.clone(), 64).unwrap();
    for _ in 0..2 {
        assert!(matches!(writer.close(), Err(Error::Io(_))));
        assert!(writer.receipt().is_none());
        assert!(!writer.is_open());
        assert_eq!(
            std::fs::read(target.join("keep")).unwrap(),
            b"old destination"
        );
        assert_eq!(std::fs::read_dir(&root).unwrap().count(), 1);
    }
    drop(writer);
    assert_eq!(gate.info().unwrap().current_bytes, 0);
    std::fs::remove_dir_all(root).unwrap();
}

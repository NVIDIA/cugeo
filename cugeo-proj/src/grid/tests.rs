// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::tiff::{GDAL_METADATA, GDAL_NODATA, GEO_KEY_DIRECTORY, MODEL_PIXEL_SCALE};
use super::*;
use crate::test_directory::TemporaryDirectory;
use crate::test_grid::{
    Entry, GeographicGrid, DOUBLE, FLOAT, LONG, NODATA, OMIT_RASTER_TYPE, PIXEL_IS_AREA,
    PIXEL_IS_POINT, SHORT, VERTICAL_METADATA,
};
use std::fs;
use std::path::{Path, PathBuf};

const GRID: GeographicGrid = GeographicGrid {
    west: 230.0,
    north: 58.0,
    step: 0.25,
    columns: 7,
    rows: 5,
};

fn value(longitude: f64, latitude: f64) -> f32 {
    if longitude == 231.5 && latitude == 57.0 {
        NODATA
    } else {
        (longitude * 0.01 - latitude * 0.1) as f32
    }
}

#[test]
fn point_registered_grid_decodes_at_file_precision() {
    let directory = TemporaryDirectory::new("grid-point");
    let path = directory.path().join("point.tif");
    GRID.write(&path, value);
    let prepared = prepare_grid(
        "point.tif",
        &path,
        directory.path(),
        None,
        &Preparation::new(None, 0).unwrap(),
    )
    .unwrap();
    let grid = &prepared.grid;
    assert_eq!(
        grid.sha256,
        format!("{:x}", Sha256::digest(fs::read(&path).unwrap()))
    );
    assert_eq!(
        grid.kind,
        Some(GridKind::VerticalOffsetGeographicToVertical)
    );
    assert_eq!(grid.description.as_deref(), Some("geoid_undulation"));
    assert_eq!(grid.geographic_crs, Some(4326));
    let subgrid = &grid.subgrids[0];
    assert_eq!(
        (
            subgrid.west_degrees,
            subgrid.north_degrees,
            subgrid.step_east_degrees
        ),
        (230.0, 58.0, 0.25)
    );
    assert_eq!((subgrid.columns, subgrid.rows), (7, 5));
    assert_eq!(subgrid.registration, Registration::PixelIsPoint);
    assert_eq!(subgrid.nodata, Some(NODATA));
    for row in 0..5 {
        for column in 0..7 {
            let (longitude, latitude) = GRID.node(column, row);
            assert_eq!(
                subgrid.samples[(row * 7 + column) as usize].to_bits(),
                value(longitude, latitude).to_bits()
            );
        }
    }
    assert_eq!(prepared.sample_bytes, 7 * 5 * 4);
}

#[test]
fn area_registration_places_nodes_at_pixel_centres() {
    let directory = TemporaryDirectory::new("grid-area");
    let path = directory.path().join("area.tif");
    GRID.write_with(&path, PIXEL_IS_AREA, VERTICAL_METADATA, value);
    let prepared = prepare_grid(
        "area.tif",
        &path,
        directory.path(),
        None,
        &Preparation::new(None, 0).unwrap(),
    )
    .unwrap();
    let subgrid = &prepared.grid.subgrids[0];
    assert_eq!(subgrid.registration, Registration::PixelIsArea);
    assert_eq!((subgrid.west_degrees, subgrid.north_degrees), (230.0, 58.0));
}

#[test]
fn identical_contents_share_one_decoded_grid() {
    let first = TemporaryDirectory::new("grid-share-a");
    let second = TemporaryDirectory::new("grid-share-b");
    GRID.write(&first.path().join("a.tif"), value);
    GRID.write(&second.path().join("b.tif"), value);
    let a = prepare_grid(
        "a.tif",
        &first.path().join("a.tif"),
        first.path(),
        None,
        &Preparation::new(None, 0).unwrap(),
    )
    .unwrap();
    let b = prepare_grid(
        "b.tif",
        &second.path().join("b.tif"),
        second.path(),
        None,
        &Preparation::new(None, 0).unwrap(),
    )
    .unwrap();
    assert!(Arc::ptr_eq(&a.grid, &b.grid));
    assert_eq!(b.name, "b.tif");
}

#[test]
fn admitted_grid_preparation_preserves_parsed_metadata_samples_and_reuse() {
    let directory = TemporaryDirectory::new("admitted-grid");
    let path = directory.path().join("déplacement 地図.tif");
    let description = "étendue 地図 &lt; &amp; \" ".repeat(2048);
    let encoded_description = description.replace('&', "&amp;").replace('"', "&quot;");
    let metadata = VERTICAL_METADATA.replace("geoid_undulation", &encoded_description);
    GRID.write_with(&path, PIXEL_IS_POINT, &metadata, value);
    let check = |grid: &PreparedGrid| {
        assert_eq!(grid.grid.description.as_deref(), Some(description.trim()));
        let subgrid = &grid.grid.subgrids[0];
        for row in 0..GRID.rows {
            for column in 0..GRID.columns {
                let (x, y) = GRID.node(column, row);
                assert_eq!(
                    subgrid.samples[(row * GRID.columns + column) as usize].to_bits(),
                    value(x, y).to_bits()
                );
            }
        }
        assert_eq!(subgrid.samples.len(), (GRID.rows * GRID.columns) as usize);
        assert_eq!(subgrid.registration, Registration::PixelIsPoint);
        assert_eq!(subgrid.nodata, Some(NODATA));
    };
    let empty = Preparation::new(Some(0), 0).unwrap();
    let (result, allocations) = crate::test_allocations::allocations(|| {
        prepare_grid(
            "déplacement 地図.tif",
            &path,
            directory.path(),
            None,
            &empty,
        )
    });
    assert!(matches!(result, Err(Error::ResourceLimit(_))));
    assert_eq!(
        allocations, 0,
        "zero-cap preparation refuses before owned growth"
    );
    let overlap_cap = 2 * fs::metadata(&path).unwrap().len() as usize;
    let overlap = Preparation::new(Some(overlap_cap), 0).unwrap();
    assert!(matches!(
        prepare_grid(
            "déplacement 地図.tif",
            &path,
            directory.path(),
            None,
            &overlap
        ),
        Err(Error::ResourceLimit(_))
    ));
    let large = Preparation::new(Some(8 << 20), 0).unwrap();
    let prepared = prepare_grid(
        "déplacement 地図.tif",
        &path,
        directory.path(),
        None,
        &large,
    )
    .unwrap();
    check(&prepared);
    assert!(
        large.facts().retained_bytes
            >= description.len() + GRID.rows as usize * GRID.columns as usize * 4
    );
    assert!(large.facts().peak_bytes <= 8 << 20);
    let reused_budget = Preparation::new(Some(overlap_cap), 0).unwrap();
    let reused = prepare_grid(
        "déplacement 地図.tif",
        &path,
        directory.path(),
        None,
        &reused_budget,
    )
    .unwrap();
    check(&reused);
    assert!(Arc::ptr_eq(&prepared.grid, &reused.grid));
    assert!(
        reused_budget.info(0, 0).external_retained_bytes.unwrap()
            >= description.len() + prepared.sample_bytes
    );
    assert!(reused_budget.facts().peak_bytes <= overlap_cap);
    let absent = path.with_extension("missing");
    assert!(matches!(
        prepare_grid(
            "absent",
            &absent,
            directory.path(),
            None,
            &Preparation::new(Some(8 << 20), 0).unwrap()
        ),
        Err(Error::MissingResource(_))
    ));
}

#[test]
fn changed_escaping_missing_and_malformed_grids_fail() {
    let directory = TemporaryDirectory::new("grid-reject");
    let path = directory.path().join("grid.tif");
    GRID.write(&path, value);
    let error = prepare_grid(
        "grid.tif",
        &path,
        directory.path(),
        Some("0".repeat(64).as_str()),
        &Preparation::new(None, 0).unwrap(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("the record requires"), "{error}");

    let outside = TemporaryDirectory::new("grid-reject-outside");
    std::os::unix::fs::symlink(&path, outside.path().join("link.tif")).unwrap();
    let error = prepare_grid(
        "link.tif",
        &outside.path().join("link.tif"),
        outside.path(),
        None,
        &Preparation::new(None, 0).unwrap(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("outside the resource directory"), "{error}");

    assert!(prepare_grid(
        "absent.tif",
        &directory.path().join("absent.tif"),
        directory.path(),
        None,
        &Preparation::new(None, 0).unwrap()
    )
    .is_err());

    let bytes = fs::read(&path).unwrap();
    for (label, contents) in [
        ("garbage", b"not a tiff file".to_vec()),
        ("truncated", bytes[..bytes.len() - 40].to_vec()),
    ] {
        let malformed = directory.path().join(format!("{label}.tif"));
        fs::write(&malformed, contents).unwrap();
        let error = prepare_grid(
            label,
            &malformed,
            directory.path(),
            None,
            &Preparation::new(None, 0).unwrap(),
        )
        .err()
        .unwrap_or_else(|| panic!("{label} grid decoded"))
        .to_string();
        assert!(
            !error.contains('%'),
            "{label}: unformatted libtiff message: {error}"
        );
    }
}

#[test]
fn a_grid_without_a_declared_type_is_accepted_as_proj_does() {
    let directory = TemporaryDirectory::new("grid-untyped");
    let path = directory.path().join("untyped.tif");
    GRID.write_with(&path, 2, "<GDALMetadata></GDALMetadata>", value);
    let prepared = prepare_grid(
        "untyped.tif",
        &path,
        directory.path(),
        None,
        &Preparation::new(None, 0).unwrap(),
    )
    .unwrap();
    assert_eq!(prepared.grid.kind, None);
    assert_eq!(prepared.grid.unit, "metre");
}

#[test]
fn unsupported_metadata_is_rejected() {
    let directory = TemporaryDirectory::new("grid-metadata");
    for (label, metadata, reason) in [
        (
            "horizontal",
            "<GDALMetadata><Item name=\"TYPE\">HORIZONTAL_OFFSET</Item></GDALMetadata>",
            "grid type HORIZONTAL_OFFSET",
        ),
        (
            "feet",
            "<GDALMetadata><Item name=\"TYPE\">VERTICAL_OFFSET_GEOGRAPHIC_TO_VERTICAL</Item>\
             <Item name=\"UNITTYPE\" sample=\"0\" role=\"unittype\">foot</Item></GDALMetadata>",
            "sample unit foot",
        ),
        (
            "scaled",
            "<GDALMetadata><Item name=\"TYPE\">VERTICAL_OFFSET_GEOGRAPHIC_TO_VERTICAL</Item>\
             <Item name=\"SCALE\" sample=\"0\" role=\"scale\">0.01</Item></GDALMetadata>",
            "band scale",
        ),
    ] {
        let path = directory.path().join(format!("{label}.tif"));
        GRID.write_with(&path, 2, metadata, value);
        let error = prepare_grid(
            label,
            &path,
            directory.path(),
            None,
            &Preparation::new(None, 0).unwrap(),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains(reason), "{label}: {error}");
    }
}

/// Compare a real grid with float32 little-endian samples from an independent
/// decoder, such as `gdal_translate -of ENVI`.
#[test]
#[ignore = "needs CUGEO_PROJ_GRID_FILE and CUGEO_PROJ_GRID_REFERENCE_RAW"]
fn real_grid_matches_independent_decoder() {
    let file = PathBuf::from(std::env::var("CUGEO_PROJ_GRID_FILE").unwrap());
    let reference = fs::read(std::env::var("CUGEO_PROJ_GRID_REFERENCE_RAW").unwrap()).unwrap();
    let directory = file.parent().unwrap();
    let name = file.file_name().unwrap().to_string_lossy().into_owned();
    let prepared = prepare_grid(
        &name,
        &file,
        directory,
        None,
        &Preparation::new(None, 0).unwrap(),
    )
    .unwrap();
    let samples = &prepared.grid.subgrids[0].samples;
    assert_eq!(reference.len(), samples.len() * 4);
    for (index, (sample, bytes)) in samples.iter().zip(reference.chunks_exact(4)).enumerate() {
        assert_eq!(
            sample.to_bits(),
            u32::from_le_bytes(bytes.try_into().unwrap()),
            "sample {index}"
        );
    }
    eprintln!("{}", serde_json::to_string(&prepared).unwrap());
}

/// Classify grids from PROJ's test data directory (`data/tests` in a PROJ
/// source tree).
#[test]
#[ignore = "needs CUGEO_PROJ_PROJ_TEST_GRIDS"]
fn proj_test_grids_are_accepted_or_rejected_with_their_reason() {
    let directory = PathBuf::from(std::env::var("CUGEO_PROJ_PROJ_TEST_GRIDS").unwrap());
    for (file, outcome) in [
        ("test_vgrid_bigendian.tif", None),
        ("test_vgrid_bigendian_bigtiff.tif", None),
        (
            "egm96_15_uncompressed_truncated.tif",
            Some("could not decode"),
        ),
        ("test_hgrid_with_subgrid.tif", Some("TIFF directories")),
        ("test_hgrid_with_overview.tif", Some("TIFF directories")),
        ("test_hgrid.tif", Some("bands")),
        ("nkgrf03vel_realigned_extract.tif", Some("bands")),
    ] {
        let result = prepare_grid(
            file,
            &directory.join(file),
            &directory,
            None,
            &Preparation::new(None, 0).unwrap(),
        );
        match (outcome, result) {
            (None, Ok(_)) => {}
            (Some(reason), Err(error)) => {
                let error = error.to_string();
                assert!(error.contains(reason), "{file}: {error}");
            }
            (outcome, result) => panic!("{file}: expected {outcome:?}, found {result:?}"),
        }
    }
}

#[test]
fn georeferencing_follows_proj_extent_bounds() {
    let directory = TemporaryDirectory::new("grid-extent");
    let west_at_bound: f64 = 720.0 - 1.5;
    for (label, west, north, accepted) in [
        ("east-at-bound", west_at_bound, 58.0, true),
        (
            "east-past-bound",
            f64::from_bits(west_at_bound.to_bits() + 1),
            58.0,
            false,
        ),
        ("north-past-bound", 230.0, 181.0, false),
    ] {
        let grid = GeographicGrid {
            west,
            north,
            ..GRID
        };
        let path = directory.path().join(format!("{label}.tif"));
        grid.write_with(&path, PIXEL_IS_POINT, VERTICAL_METADATA, |_, _| 1.0);
        match prepare_grid(
            label,
            &path,
            directory.path(),
            None,
            &Preparation::new(None, 0).unwrap(),
        ) {
            Ok(prepared) => {
                assert!(accepted, "{label} was accepted");
                let subgrid = &prepared.grid.subgrids[0];
                assert_eq!(subgrid.west_degrees + 1.5, 720.0);
            }
            Err(error) => {
                assert!(!accepted, "{label}: {error}");
                assert!(error.to_string().contains("inconsistent georeferencing"));
            }
        }
    }
}

#[test]
fn a_grid_without_a_raster_type_is_point_registered_as_proj_reads_it() {
    let directory = TemporaryDirectory::new("grid-raster-type");
    let path = directory.path().join("untyped-raster.tif");
    GRID.write_with(&path, OMIT_RASTER_TYPE, VERTICAL_METADATA, value);
    let prepared = prepare_grid(
        "untyped-raster.tif",
        &path,
        directory.path(),
        None,
        &Preparation::new(None, 0).unwrap(),
    )
    .unwrap();
    let subgrid = &prepared.grid.subgrids[0];
    assert_eq!(subgrid.registration, Registration::PixelIsPoint);
    assert_eq!(subgrid.west_degrees, GRID.west);
    assert_eq!(subgrid.north_degrees, GRID.north);
}

const REGISTRATION_CHILD: &str = "CUGEO_PROJ_TIFF_REGISTRATION_CHILD";

/// Open `path` with a PROJ grid shift, which installs PROJ's process-wide
/// libtiff tag extender.
fn open_with_proj(path: &Path) {
    use std::ffi::{c_char, c_int, c_void, CString};
    #[repr(C)]
    struct Coord {
        v: [f64; 4],
    }
    #[link(name = "proj")]
    unsafe extern "C" {
        fn proj_context_create() -> *mut c_void;
        fn proj_context_destroy(ctx: *mut c_void) -> *mut c_void;
        fn proj_create(ctx: *mut c_void, definition: *const c_char) -> *mut c_void;
        fn proj_trans(operation: *mut c_void, direction: c_int, coord: Coord) -> Coord;
        fn proj_destroy(object: *mut c_void) -> *mut c_void;
    }
    let definition = CString::new(format!(
        "+proj=vgridshift +grids={} +multiplier=1",
        path.display()
    ))
    .unwrap();
    let (longitude, latitude) = GRID.node(1, 1);
    unsafe {
        let ctx = proj_context_create();
        let operation = proj_create(ctx, definition.as_ptr());
        assert!(
            !operation.is_null(),
            "PROJ could not open {}",
            path.display()
        );
        let out = proj_trans(
            operation,
            1,
            Coord {
                v: [longitude.to_radians(), latitude.to_radians(), 0.0, 0.0],
            },
        );
        assert!(out.v[2].is_finite());
        proj_destroy(operation);
        proj_context_destroy(ctx);
    }
}

fn decode_file(path: &Path) -> Result<GeodeticGrid> {
    let bytes = fs::read(path).unwrap();
    geodetic::decode(
        &bytes,
        "grid.tif",
        String::new(),
        &Preparation::new(None, 0).unwrap(),
    )
}

fn anonymous(path: &Path, tag: u32) -> Option<bool> {
    let bytes = fs::read(path).unwrap();
    let budget = Preparation::new(None, 0).unwrap();
    let file = tiff::TiffFile::open(&bytes, "grid.tif", &budget).unwrap();
    file.anonymous(tag).unwrap()
}

/// GeoTIFF and GDAL tags whose field types disagree with the GeoTIFF and GDAL
/// field definitions.
fn mistyped_grids(directory: &Path) -> Vec<(u32, PathBuf)> {
    let retyped = [
        (33550, SHORT, 2),
        (33922, FLOAT, 4),
        (34735, LONG, 4),
        (42112, DOUBLE, 8),
        (42113, SHORT, 2),
        (34264, SHORT, 2),
    ];
    retyped
        .into_iter()
        .map(|(tag, kind, size)| {
            let path = directory.join(format!("mistyped-{tag}.tif"));
            GRID.write_edited(&path, PIXEL_IS_POINT, VERTICAL_METADATA, value, |entries| {
                if tag == 34264 {
                    entries.push(Entry::doubles(34264, &[0.0; 16]));
                }
                let entry = entries.iter_mut().find(|entry| entry.tag == tag).unwrap();
                entry.kind = kind;
                entry.count = entry.data.len() as u32 / size;
            });
            (u32::from(tag), path)
        })
        .collect()
}

/// libtiff's tag registration is process-wide, so this runs in a child
/// process: first with libtiff's anonymous registration, then after PROJ
/// installs its tag extender.
#[test]
fn grid_field_types_are_checked_under_both_tag_registrations() {
    let name = "grid::tests::grid_field_types_are_checked_under_both_tag_registrations";
    if std::env::var_os(REGISTRATION_CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([name, "--exact", "--nocapture", "--test-threads=1"])
            .env(REGISTRATION_CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        let report = format!("{stdout}{}", String::from_utf8_lossy(&output.stderr));
        assert!(output.status.success(), "{report}");
        assert!(stdout.contains("1 passed"), "{report}");
        return;
    }
    let directory = TemporaryDirectory::new("grid-registration");
    let valid = directory.path().join("valid.tif");
    GRID.write(&valid, value);
    let mistyped = mistyped_grids(directory.path());

    for tag in [
        MODEL_PIXEL_SCALE,
        GEO_KEY_DIRECTORY,
        GDAL_METADATA,
        GDAL_NODATA,
    ] {
        assert_eq!(anonymous(&valid, tag), Some(true), "tag {tag}");
    }
    let anonymous_decode = decode_file(&valid).unwrap();
    for (tag, path) in &mistyped {
        match decode_file(path) {
            Err(Error::Unsupported(message)) => {
                assert!(
                    message.contains(&format!("TIFF tag {tag} has TIFF type")),
                    "{message}"
                )
            }
            other => panic!("tag {tag}: {other:?}"),
        }
    }

    open_with_proj(&valid);
    for tag in [
        MODEL_PIXEL_SCALE,
        GEO_KEY_DIRECTORY,
        GDAL_METADATA,
        GDAL_NODATA,
    ] {
        assert_eq!(anonymous(&valid, tag), Some(false), "tag {tag}");
    }
    let extended_decode = decode_file(&valid).unwrap();
    assert_eq!(extended_decode, anonymous_decode);
    assert_eq!(
        extended_decode.description.as_deref(),
        Some("geoid_undulation")
    );
    assert_eq!(extended_decode.subgrids[0].nodata, Some(NODATA));
    for row in 0..GRID.rows {
        for column in 0..GRID.columns {
            let (longitude, latitude) = GRID.node(column, row);
            assert_eq!(
                extended_decode.subgrids[0].samples[(row * GRID.columns + column) as usize]
                    .to_bits(),
                value(longitude, latitude).to_bits()
            );
        }
    }
}

/// A deflate grid of `columns` by `rows` whose one strip holds the bytes of a
/// 7 by 5 grid: its decoded footprint is declared, not stored.
fn write_declared(path: &Path, columns: u32, rows: u32) {
    let step = 1e-6;
    GRID.write_edited(path, PIXEL_IS_POINT, VERTICAL_METADATA, value, |entries| {
        for entry in entries.iter_mut() {
            match entry.tag {
                256 => *entry = Entry::long(256, columns),
                257 | 278 => *entry = Entry::long(entry.tag, rows),
                259 => *entry = Entry::short(259, 8),
                33550 => *entry = Entry::doubles(33550, &[step, step, 0.0]),
                _ => {}
            }
        }
    });
}

#[test]
fn a_declared_footprint_beyond_host_memory_is_refused_before_allocation() {
    let directory = TemporaryDirectory::new("grid-footprint");
    let path = directory.path().join("declared.tif");
    let side = 1 << 24;
    write_declared(&path, side, side);
    let prepare =
        |budget: &Preparation| prepare_grid("declared.tif", &path, directory.path(), None, budget);
    match prepare(&Preparation::new(None, 0).unwrap()) {
        Err(Error::Io(message)) => assert!(
            message.contains("decoded samples need 2251799813685276 bytes")
                && message.contains("bytes of host memory are available"),
            "{message}"
        ),
        other => panic!("{other:?}"),
    }
    let result = prepare(&Preparation::new(Some(1 << 30), 0).unwrap());
    assert!(matches!(result, Err(Error::ResourceLimit(_))), "{result:?}");

    let valid = directory.path().join("valid.tif");
    GRID.write(&valid, value);
    let prepared = prepare_grid(
        "valid.tif",
        &valid,
        directory.path(),
        None,
        &Preparation::new(None, 0).unwrap(),
    )
    .unwrap();
    assert_eq!(prepared.sample_bytes, 7 * 5 * 4);
}

#[test]
fn refused_sample_and_scratch_allocations_are_host_memory_errors() {
    // Under 8 KiB of samples, so libtiff keeps the single strip unchopped and
    // the scratch block holds the whole image and one spare sample.
    let grid = GeographicGrid {
        columns: 41,
        rows: 37,
        ..GRID
    };
    let directory = TemporaryDirectory::new("grid-allocation");
    let output_bytes = 41 * 37 * 4;
    let scratch_bytes = output_bytes + 4;
    for (label, refused) in [("output", output_bytes), ("scratch", scratch_bytes)] {
        let path = directory.path().join(format!("{label}.tif"));
        grid.write_with(&path, PIXEL_IS_POINT, VERTICAL_METADATA, |x, y| {
            (x - y) as f32
        });
        let result = crate::test_allocations::refusing(refused, || {
            prepare_grid(
                label,
                &path,
                directory.path(),
                None,
                &Preparation::new(None, 0).unwrap(),
            )
        });
        match result {
            Err(Error::Io(message)) => assert!(
                message.contains(&format!("host memory allocation of {refused} bytes failed")),
                "{label}: {message}"
            ),
            other => panic!("{label}: {other:?}"),
        }
        let prepared = prepare_grid(
            label,
            &path,
            directory.path(),
            None,
            &Preparation::new(None, 0).unwrap(),
        )
        .unwrap();
        let (x, y) = grid.node(40, 36);
        assert_eq!(
            prepared.grid.subgrids[0].samples[41 * 37 - 1].to_bits(),
            ((x - y) as f32).to_bits()
        );
    }
}

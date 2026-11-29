// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Merge-tier Rust CRS values against independently called runtime PROJ.
use cugeo_proj::{Crs, WktVersion};
use std::ffi::{c_char, c_int, c_void, CStr, CString};

#[test]
fn family_membership_preserves_complete_meaning_without_narrowing_noops() {
    use cugeo_proj::{resolve, AxisOrder, CrsFamily as P, ResolutionRequest};
    for (definition, expected) in [
        ("EPSG:4326", P::Wgs84Geographic),
        ("OGC:CRS84", P::Wgs84Geographic),
        ("+proj=longlat +datum=WGS84 +type=crs", P::Wgs84Geographic),
        ("EPSG:32631", P::Wgs84Utm),
        (
            "+proj=utm +zone=31 +datum=WGS84 +units=m +type=crs",
            P::Wgs84Utm,
        ),
        ("EPSG:32756", P::Wgs84Utm),
        ("EPSG:3857", P::WebMercator),
        ("EPSG:3395", P::WorldMercator),
        ("EPSG:4087", P::EquidistantCylindrical),
        ("EPSG:3035", P::Unlisted),
        ("EPSG:4269", P::Unlisted),
        ("EPSG:4979", P::Unlisted),
        ("EPSG:7405", P::Unlisted),
        (
            "+proj=utm +zone=31 +datum=WGS84 +units=ft +type=crs",
            P::Wgs84Utm,
        ),
        ("+proj=utm +zone=31 +datum=WGS84 +units=us-ft +type=crs", P::Wgs84Utm),
        ("+proj=utm +zone=31 +datum=WGS84 +units=ft +axis=neu +type=crs", P::Wgs84Utm),
        ("+proj=merc +a=6378137 +b=6378137 +lat_ts=0 +lon_0=0 +x_0=0 +y_0=0 +k=1 +units=ft +nadgrids=@null +wktext +type=crs", P::WebMercator),
        ("+proj=merc +a=6378137 +b=6378137 +lat_ts=0 +lon_0=0 +x_0=0 +y_0=0 +k=1 +units=us-ft +nadgrids=@null +wktext +type=crs", P::WebMercator),
        ("+proj=webmerc +datum=WGS84 +axis=neu +type=crs", P::WebMercator),
        ("+proj=utm +zone=31 +datum=NAD83 +units=ft +type=crs", P::Unlisted),
        ("+proj=utm +zone=31 +datum=WGS84 +pm=paris +units=ft +type=crs", P::Unlisted),
    ] {
        let crs = Crs::from_definition(definition).unwrap();
        let before = crs.to_projjson().unwrap();
        assert_eq!(crs.family().unwrap(), expected, "{definition}");
        assert_eq!(crs.to_projjson().unwrap(), before);
    }
    let mut radians: serde_json::Value = serde_json::from_str(
        &Crs::from_definition("EPSG:4326")
            .unwrap()
            .to_projjson()
            .unwrap(),
    )
    .unwrap();
    for axis in radians["coordinate_system"]["axis"].as_array_mut().unwrap() {
        axis["unit"] =
            serde_json::json!({"type":"AngularUnit","name":"radian","conversion_factor":1});
    }
    assert_eq!(
        Crs::from_definition(&radians.to_string())
            .unwrap()
            .family()
            .unwrap(),
        P::Unlisted
    );
    let wkt = Crs::from_definition("EPSG:32631")
        .unwrap()
        .to_wkt(WktVersion::Wkt2_2019)
        .unwrap();
    for definition in [
        wkt.replace("500000", "500001"),
        wkt.replace("0.9996", "0.99961"),
    ] {
        assert_eq!(
            Crs::from_definition(&definition).unwrap().family().unwrap(),
            P::Unlisted
        );
    }
    for definition in ["EPSG:3035", "EPSG:4269"] {
        let selected = resolve(&ResolutionRequest {
            preparation: None,
            source: definition,
            target: definition,
            area_of_interest: None,
            resources: None,
            pin: None,
            epoch: None,
        })
        .unwrap();
        selected
            .prepare_host(AxisOrder::AlwaysXy, None)
            .unwrap()
            .certify_rectangle([0.0, 0.0, 1.0, 1.0])
            .unwrap();
    }
}

#[test]
fn identified_near_matches_are_not_complete_equivalence_or_executable_profiles() {
    use cugeo_proj::{Error, Plan};

    let reference = Crs::from_definition("EPSG:32631").unwrap();
    let wkt = reference.to_wkt(WktVersion::Wkt2_2019).unwrap();
    let (base, coordinates) = wkt.split_once("CS[Cartesian,2]").unwrap();
    let foot_axes = format!(
        "{base}CS[Cartesian,2]{}",
        coordinates.replace("LENGTHUNIT[\"metre\",1]", "LENGTHUNIT[\"foot\",0.3048]")
    );
    for definition in [
        wkt.replace("500000", "500001"),
        wkt.replace("0.9996", "0.99961"),
        foot_axes,
    ] {
        let crs = Crs::from_definition(&definition).unwrap();
        assert!(!crs.identify(Some("EPSG"), 0).unwrap().is_empty());
        unsafe {
            let context = proj_context_create();
            assert!(!context.is_null());
            let original = proj_create(context, CString::new(definition.clone()).unwrap().as_ptr());
            let authority = proj_create(context, c"EPSG:32631".as_ptr());
            assert!(!original.is_null() && !authority.is_null());
            assert_eq!(
                proj_is_equivalent_to_with_ctx(context, original, authority, 2),
                0
            );
            proj_destroy(original);
            proj_destroy(authority);
            proj_context_destroy(context);
        }
        assert_eq!(crs.equivalent_epsg(true).unwrap(), None);
        for (source, target) in [
            ("EPSG:4326", definition.as_str()),
            (definition.as_str(), "EPSG:4326"),
        ] {
            assert!(matches!(
                Plan::from_crs(source, target, None),
                Err(Error::Unsupported(_))
            ));
        }
    }
}

#[test]
fn geographic_prime_meridian_metadata_uses_radians_and_retains_compound_meaning() {
    for (definition, degrees) in [
        ("EPSG:4326", 0.0),
        ("EPSG:6318+5703", 0.0),
        ("EPSG:4807", 2.33722917),
    ] {
        let info = Crs::from_definition(definition).unwrap().info().unwrap();
        let longitude = info.prime_meridian_longitude_radians.unwrap();
        assert!((longitude - degrees * std::f64::consts::PI / 180.0).abs() < 1e-14);
    }
    for definition in ["EPSG:32631", "EPSG:5703"] {
        assert_eq!(
            Crs::from_definition(definition)
                .unwrap()
                .info()
                .unwrap()
                .prime_meridian_longitude_radians,
            None
        );
    }
}

#[link(name = "proj")]
unsafe extern "C" {
    fn proj_context_create() -> *mut c_void;
    fn proj_context_destroy(ctx: *mut c_void);
    fn proj_context_set_enable_network(ctx: *mut c_void, enabled: c_int) -> c_int;
    fn proj_create(ctx: *mut c_void, definition: *const c_char) -> *mut c_void;
    fn proj_destroy(object: *mut c_void);
    fn proj_as_wkt(
        ctx: *mut c_void,
        object: *const c_void,
        version: c_int,
        options: *const *const c_char,
    ) -> *const c_char;
    fn proj_is_equivalent_to_with_ctx(
        ctx: *mut c_void,
        left: *mut c_void,
        right: *mut c_void,
        criterion: c_int,
    ) -> c_int;
}

#[test]
fn admitted_plans_keep_complete_large_literals_and_analytic_coordinates() {
    use cugeo_proj::{Error, Plan, PreparationOptions, RowStatus};
    let wkt = unsafe {
        let context = proj_context_create();
        assert!(!context.is_null());
        proj_context_set_enable_network(context, 0);
        let object = proj_create(context, c"EPSG:3857".as_ptr());
        assert!(!object.is_null());
        let text = proj_as_wkt(context, object, 2, std::ptr::null());
        assert!(!text.is_null());
        let value = CStr::from_ptr(text).to_str().unwrap().to_owned();
        proj_destroy(object);
        proj_context_destroy(context);
        value
    };
    for name in ["Complete chart ".repeat(7027), "地図 échelle ".repeat(4931)] {
        let end = wkt.find('\"').unwrap() + 1;
        let name_end = end + wkt[end..].find('\"').unwrap();
        let mut definition = format!("{}{name}{}", &wkt[..end], &wkt[name_end..]);
        let expected = definition.clone();
        for capacity in [0, 8, definition.len() / 2] {
            assert!(matches!(
                Plan::from_crs(
                    "EPSG:4326",
                    &definition,
                    Some(PreparationOptions {
                        memory_budget_bytes: Some(capacity),
                        retained_input_bytes: 0,
                    })
                ),
                Err(Error::ResourceLimit(_))
            ));
        }
        let cap = 128 * 1024 * 1024;
        let retained = 4321;
        let plan = Plan::from_crs(
            "EPSG:4326",
            &definition,
            Some(PreparationOptions {
                memory_budget_bytes: Some(cap),
                retained_input_bytes: retained,
            }),
        )
        .unwrap();
        let mut request = cugeo_proj::ResolutionRequest {
            preparation: Some(PreparationOptions {
                memory_budget_bytes: Some(cap),
                retained_input_bytes: retained,
            }),
            source: "EPSG:4326",
            target: &definition,
            area_of_interest: None,
            resources: None,
            pin: None,
            epoch: None,
        };
        for capacity in [0, 8, definition.len() / 2] {
            request.preparation.as_mut().unwrap().memory_budget_bytes = Some(capacity);
            assert!(matches!(
                cugeo_proj::resolve(&request),
                Err(Error::ResourceLimit(_))
            ));
        }
        request.preparation.as_mut().unwrap().memory_budget_bytes = Some(cap);
        let mut resolution = cugeo_proj::resolve(&request).unwrap();
        assert_eq!(resolution.source, request.source);
        assert_eq!(resolution.target, expected);
        assert_eq!(resolution.target_crs.projjson["name"], name);
        let facts = resolution.memory_info();
        assert_eq!(facts.retained_input_bytes, retained);
        assert!(facts.requested_retained_bytes.unwrap() >= expected.len());
        assert!(
            facts.requested_peak_bytes.unwrap()
                >= retained + facts.requested_retained_bytes.unwrap()
        );
        assert!(facts.requested_peak_bytes.unwrap() <= cap);
        assert_eq!(facts.opaque_proj_bytes, None);
        let clone = resolution.clone();
        resolution.target.clear();
        resolution.target_crs.projjson["name"] = serde_json::Value::Null;
        assert_eq!(clone.target, expected);
        assert_eq!(clone.target_crs.projjson["name"], name);
        for capacity in [0, 8, expected.len() / 2] {
            assert!(matches!(
                clone.prepare_host(
                    cugeo_proj::AxisOrder::AlwaysXy,
                    Some(PreparationOptions {
                        memory_budget_bytes: Some(capacity),
                        retained_input_bytes: retained,
                    })
                ),
                Err(Error::ResourceLimit(_))
            ));
        }
        let selected_projection = clone
            .prepare_projection(Some(PreparationOptions {
                memory_budget_bytes: Some(cap),
                retained_input_bytes: retained,
            }))
            .unwrap();
        assert_eq!(selected_projection.explain().target_crs, expected);
        assert!(
            selected_projection
                .memory_info()
                .requested_peak_bytes
                .unwrap()
                <= cap
        );
        let mut selected_host = clone
            .prepare_host(
                cugeo_proj::AxisOrder::AlwaysXy,
                Some(PreparationOptions {
                    memory_budget_bytes: Some(cap),
                    retained_input_bytes: retained,
                }),
            )
            .unwrap();
        let host_facts = selected_host.memory_info();
        assert_eq!(host_facts.retained_input_bytes, retained);
        assert!(host_facts.requested_retained_bytes.unwrap() >= expected.len());
        assert!(
            host_facts.requested_peak_bytes.unwrap()
                >= retained + host_facts.requested_retained_bytes.unwrap()
        );
        assert!(host_facts.requested_peak_bytes.unwrap() <= cap);
        assert_eq!(host_facts.opaque_proj_bytes, None);
        drop(clone);
        definition.clear();
        assert_eq!(plan.explain().target_crs, expected);
        let info = plan.memory_info();
        assert_eq!(
            info.borrowed_input_bytes,
            "EPSG:4326".len() + expected.len()
        );
        assert_eq!(info.retained_input_bytes, retained);
        assert!(info.requested_retained_bytes.unwrap() >= expected.len());
        assert!(
            info.requested_retained_bytes.unwrap() + retained <= info.requested_peak_bytes.unwrap()
        );
        assert!(info.requested_peak_bytes.unwrap() <= cap);
        assert_eq!(info.opaque_proj_bytes, None);
        let longitude = [0.0_f64, 17.5, -123.25];
        let latitude = [0.0_f64, 48.0, -36.5];
        let (x, y, status, validity) = plan.transform_slices(&longitude, &latitude, None).unwrap();
        let (selected_x, selected_y, selected_status, selected_validity) = selected_projection
            .transform_slices(&longitude, &latitude, None)
            .unwrap();
        let (mut host_x, mut host_y) = ([f64::NAN; 3], [f64::NAN; 3]);
        let mut host_status = [RowStatus::NullInput; 3];
        selected_host
            .transform(
                vec![
                    cugeo_proj::Buffer::contiguous(&longitude),
                    cugeo_proj::Buffer::contiguous(&latitude),
                ],
                vec![
                    cugeo_proj::BufferMut::contiguous(&mut host_x),
                    cugeo_proj::BufferMut::contiguous(&mut host_y),
                ],
                None,
                None,
                &mut host_status,
                None,
            )
            .unwrap();
        for row in 0..longitude.len() {
            let expected_x = 6_378_137.0 * longitude[row].to_radians();
            let expected_y = 6_378_137.0
                * (std::f64::consts::FRAC_PI_4 + latitude[row].to_radians() / 2.0)
                    .tan()
                    .ln();
            assert!((x[row] - expected_x).hypot(y[row] - expected_y) <= 1e-6);
            assert!((host_x[row] - expected_x).hypot(host_y[row] - expected_y) <= 1e-6);
            assert!((selected_x[row] - expected_x).hypot(selected_y[row] - expected_y) <= 1e-6);
            assert_eq!(selected_status[row], RowStatus::Ok);
            assert!(selected_validity[row]);
            assert_eq!(host_status[row], RowStatus::Ok);
            assert_eq!(status[row], RowStatus::Ok);
            assert!(validity[row]);
        }
    }
}

#[test]
fn owned_rust_values_keep_complete_definitions_after_inputs_and_parents_drop() {
    let inputs: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/crs_inputs.json")).unwrap();
    let definitions = inputs["definitions"].as_array().unwrap();
    assert!(!definitions.is_empty());
    for definition in definitions {
        let mut input = definition.as_str().unwrap().to_owned();
        let crs = Crs::from_definition(&input).unwrap();
        let reference_definition = CString::new(input.clone()).unwrap();
        input.clear();
        let exported = CString::new(crs.to_wkt(WktVersion::Wkt2_2019).unwrap()).unwrap();
        let metadata = crs.info().unwrap();
        drop(crs);
        assert!(!metadata.axis_info.is_empty());
        unsafe {
            let context = proj_context_create();
            assert!(!context.is_null());
            let reference = proj_create(context, reference_definition.as_ptr());
            let actual = proj_create(context, exported.as_ptr());
            assert!(!reference.is_null() && !actual.is_null());
            assert_eq!(
                proj_is_equivalent_to_with_ctx(context, reference, actual, 1),
                1
            );
            proj_destroy(actual);
            proj_destroy(reference);
            proj_context_destroy(context);
        }
    }
    let children = Crs::from_authority("EPSG", "7405")
        .unwrap()
        .components()
        .unwrap();
    assert!(children[0]
        .equals(&Crs::from_authority("EPSG", "27700").unwrap())
        .unwrap());
    let bound = Crs::from_proj4("+proj=longlat +ellps=clrk66 +towgs84=-8,160,176").unwrap();
    let source = bound.bound_crs(false).unwrap().unwrap();
    drop(bound);
    assert!(source.info().unwrap().is_geographic);
    let mut mapping = serde_json::json!({"proj":"utm", "zone":31, "datum":"WGS84"})
        .as_object()
        .unwrap()
        .clone();
    let value = Crs::from_mapping(&mapping).unwrap();
    mapping.clear();
    assert!(value
        .equals(&Crs::from_authority("EPSG", "32631").unwrap())
        .unwrap());
}

#[test]
fn complete_rust_equality_matches_runtime_proj_for_each_criterion() {
    let inputs: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/crs_inputs.json")).unwrap();
    let pairs = inputs["equality_pairs"].as_array().unwrap();
    assert!(!pairs.is_empty());
    for pair in pairs {
        let left = pair[0].as_str().unwrap();
        let right = pair[1].as_str().unwrap();
        let actual_left = Crs::from_definition(left).unwrap();
        let actual_right = Crs::from_definition(right).unwrap();
        let left_text = CString::new(left).unwrap();
        let right_text = CString::new(right).unwrap();
        unsafe {
            let context = proj_context_create();
            assert!(!context.is_null());
            proj_context_set_enable_network(context, 0);
            let reference_left = proj_create(context, left_text.as_ptr());
            let reference_right = proj_create(context, right_text.as_ptr());
            assert!(!reference_left.is_null() && !reference_right.is_null());
            for ignore_axes in [false, true] {
                let expected = proj_is_equivalent_to_with_ctx(
                    context,
                    reference_left,
                    reference_right,
                    if ignore_axes { 2 } else { 1 },
                ) != 0;
                assert_eq!(
                    actual_left.equivalent(&actual_right, ignore_axes).unwrap(),
                    expected,
                    "{left} / {right}, ignore_axes={ignore_axes}"
                );
                if !ignore_axes {
                    assert_eq!(
                        actual_left.equals(&actual_right).unwrap(),
                        expected,
                        "ordinary equality: {left} / {right}"
                    );
                }
            }
            proj_destroy(reference_left);
            proj_destroy(reference_right);
            proj_context_destroy(context);
        }
    }
}

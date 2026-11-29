// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_proj::{Plan, RowStatus};

const FOOT_TMERC: &str = "+proj=tmerc +lat_0=10.25 +lon_0=93.25 +k=0.9999428 +x_0=304800 +y_0=304800 +datum=WGS84 +units=ft +type=crs";
const FOOT_LCC: &str = "+proj=lcc +lat_0=35 +lon_0=-90 +lat_1=35 +k_0=0.9999 +x_0=304800 +y_0=609600 +datum=WGS84 +units=ft +type=crs";
const OBLIQUE_LAEA: &str =
    "+proj=laea +lat_0=35 +lon_0=10 +x_0=0 +y_0=0 +datum=WGS84 +units=m +type=crs";

#[test]
fn full_wkt_plans_retain_both_requested_definitions() {
    use cugeo_proj::{Crs, WktVersion};

    for (source, target) in [
        ("EPSG:4326", "EPSG:3857"),
        ("OGC:CRS84", "EPSG:3395"),
        ("EPSG:4326", "EPSG:4087"),
        ("EPSG:4326", "EPSG:32631"),
        ("EPSG:4326", "EPSG:7777"),
        ("EPSG:4326", "EPSG:8035"),
        ("EPSG:4326", FOOT_TMERC),
        ("EPSG:4326", FOOT_LCC),
        ("EPSG:4326", OBLIQUE_LAEA),
        ("EPSG:4289", "EPSG:28992"),
    ] {
        let source = Crs::from_definition(source)
            .unwrap()
            .to_wkt(WktVersion::Wkt2_2019)
            .unwrap();
        let target = Crs::from_definition(target)
            .unwrap()
            .to_wkt(WktVersion::Wkt2_2019)
            .unwrap();
        for (source, target) in [(&source, &target), (&target, &source)] {
            let plan = Plan::from_crs(source, target, None).unwrap();
            let explain: serde_json::Value = serde_json::from_str(&plan.explain_json()).unwrap();
            assert_eq!(explain["source_crs"], *source);
            assert_eq!(explain["target_crs"], *target);
        }
    }
}

#[test]
fn full_crs_capability_gaps_keep_their_meaning() {
    use cugeo_proj::{Crs, Error};

    let near_misses = [
        FOOT_TMERC.replace("+units=ft", "+units=m"),
        FOOT_TMERC.replace("+units=ft", "+units=us-ft"),
        FOOT_TMERC.replace("+lon_0=93.25", "+lon_0=93.5"),
        FOOT_TMERC.replace("+lat_0=10.25", "+lat_0=10.5"),
        FOOT_TMERC.replace("+k=0.9999428", "+k=0.9999"),
        FOOT_TMERC.replace("+x_0=304800", "+x_0=304801"),
        FOOT_TMERC.replace("+y_0=304800", "+y_0=304801"),
        FOOT_TMERC.replace("+datum=WGS84", "+datum=NAD83"),
        FOOT_TMERC.replace("+datum=WGS84", "+datum=WGS84 +pm=paris"),
        FOOT_TMERC.replace("+units=ft", "+units=ft +axis=neu"),
        FOOT_LCC.replace("+units=ft", "+units=ft +axis=neu"),
        OBLIQUE_LAEA.replace("+units=m", "+units=m +axis=neu"),
        "EPSG:4979".into(),
        "EPSG:4978".into(),
        "EPSG:5703".into(),
        "EPSG:7405".into(),
        "EPSG:4326+5703".into(),
    ];
    for definition in near_misses {
        Crs::from_definition(&definition).unwrap();
        for (source, target) in [
            ("EPSG:4326", definition.as_str()),
            (definition.as_str(), "EPSG:4326"),
            (definition.as_str(), definition.as_str()),
        ] {
            assert!(
                matches!(
                    Plan::from_crs(source, target, None),
                    Err(Error::Unsupported(_))
                ),
                "{source} -> {target}"
            );
        }
    }
    let geographic_3d = Crs::from_definition("EPSG:4979")
        .unwrap()
        .to_wkt(cugeo_proj::WktVersion::Wkt2_2019)
        .unwrap();
    assert!(matches!(
        Plan::from_crs(&geographic_3d, "EPSG:32631", None),
        Err(Error::Unsupported(_))
    ));
    let metadata = format!("COORDINATEMETADATA[{geographic_3d},EPOCH[2020]]");
    assert!(matches!(
        Plan::from_crs(&metadata, "EPSG:32631", None),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn exact_general_tmerc_profiles_reach_the_public_plan_and_host_surface() {
    for (epsg, longitude, latitude, profile) in [
        (7777, 94.33, 13.73, "epsg-7777-andaman-nicobar-tmerc"),
        (8035, -59.99, 12.34, "epsg-8035-st-croix-usft-tmerc"),
    ] {
        let forward = Plan::from_epsg(4326, epsg, None)
            .unwrap_or_else(|error| panic!("create EPSG:4326 -> EPSG:{epsg}: {error}"));
        let explain: serde_json::Value = serde_json::from_str(&forward.explain_json()).unwrap();
        assert_eq!(explain["method_profile"], profile);
        assert_eq!(explain["cuda_artifact"], "cuda-c-tmerc-general-fp64-v1");
        assert_eq!(explain["hemisphere"], "global");

        let (x, y, status, validity) = forward
            .transform_slices(&[longitude], &[latitude], None)
            .unwrap();
        assert_eq!(status, [RowStatus::Ok]);
        assert_eq!(validity, [true]);

        let inverse = Plan::from_epsg(epsg, 4326, None)
            .unwrap_or_else(|error| panic!("create EPSG:{epsg} -> EPSG:4326: {error}"));
        let (roundtrip_lon, roundtrip_lat, status, validity) =
            inverse.transform_slices(&x, &y, None).unwrap();
        assert_eq!(status, [RowStatus::Ok]);
        assert_eq!(validity, [true]);
        assert!((roundtrip_lon[0] - longitude).abs() < 1e-11);
        assert!((roundtrip_lat[0] - latitude).abs() < 1e-11);
    }
}

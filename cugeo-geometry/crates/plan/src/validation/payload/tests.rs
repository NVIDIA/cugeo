// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate as cugeo_geometry_plan;
use crate::dto::*;

include!("../../../tests/fixtures/load.rs");
use serde::ser::SerializeMap;
#[path = "../../../tests/support/payload.rs"]
mod payload;

fn equivalent(value: &impl Serialize) {
    let count = payload::oracle(value);
    assert_eq!(measure(value, usize::MAX), Ok(count));
    assert_eq!(measure(value, count), Ok(count));
    if count > 0 {
        assert_eq!(measure(value, count - 1), Err(()));
    }
}
struct Entry<T>(T);
impl<T: Serialize> Serialize for Entry<T> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(1))?;
        map.serialize_entry(&self.0, &())?;
        map.end()
    }
}
struct Bytes<'a>(&'a [u8]);
impl Serialize for Bytes<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_bytes(self.0)
    }
}
#[derive(Serialize)]
enum Synthetic {
    Unit,
    Newtype(String),
    Tuple(bool, i64),
    Struct { field: String },
}
#[derive(Serialize)]
struct Skipped {
    #[serde(skip_serializing_if = "Option::is_none")]
    absent: Option<String>,
    present: Option<String>,
}
#[test]
fn synthetic_scalar_key_string_and_bytes_model() {
    // These exercise the formatter's serde domain, not admitted plan inputs.
    equivalent(&Entry(true));
    equivalent(&Entry(false));
    equivalent(&Entry(-12345i32));
    equivalent(&Entry(u64::MAX));
    equivalent(&Entry(-1.25f64));
    equivalent(&Entry(1.25f32));
    equivalent(&Entry('雪'));
    equivalent(&Entry("\"\\/\n\t\u{0001}é雪🦀"));
    equivalent(&Bytes(&[]));
    equivalent(&Bytes(&[0, 9, 128, 255]));
    equivalent(&(i8::MIN, i16::MIN, i32::MIN, i64::MIN, i128::from(i64::MIN)));
    equivalent(&(u8::MAX, u16::MAX, u32::MAX, u64::MAX, u128::from(u64::MAX)));
    equivalent(&(f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.0f64));
    equivalent(&(f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0f32));
    equivalent(&Synthetic::Unit);
    equivalent(&Synthetic::Newtype("é雪🦀".into()));
    equivalent(&Synthetic::Tuple(true, -29));
    equivalent(&Synthetic::Struct {
        field: "\"\\\n".into(),
    });
    equivalent(&Skipped {
        absent: None,
        present: Some(String::new()),
    });
    equivalent(&Skipped {
        absent: Some("x".into()),
        present: None,
    });
    equivalent(&());
    equivalent(&Vec::<String>::new());
    equivalent(&std::collections::BTreeMap::<String, String>::new());
}
#[test]
fn dto_custom_serializers_frames_and_retained_full_examples_match_value_model() {
    equivalent(&Location::Byte(i32::MIN));
    equivalent(&Location::Other("\"é雪🦀".into()));
    for offset in [
        FrameOffset::Numeric {
            coefficient: -99999999999999999999999999999999999999,
            exponent: -38,
        },
        FrameOffset::Count(u64::MAX),
        FrameOffset::Integer(i64::MIN),
        FrameOffset::Float64(f64::NAN.to_bits()),
        FrameOffset::Interval(CalendarInterval {
            months: i32::MIN,
            days: i32::MAX,
            micros: i64::MIN,
        }),
    ] {
        equivalent(&WindowFrame {
            unit: FrameUnit::Range,
            start: FrameBound::Preceding(offset),
            end: FrameBound::Following(offset),
        });
    }
    let input: NormalizedPlan = load_grouped_fixture(include_str!(
        "../../../tests/fixtures/grouped-normalized.json"
    ));
    let schema: SchemaSnapshot =
        serde_json::from_str(include_str!("../../../tests/fixtures/grouped-schema.json")).unwrap();
    equivalent(&(&input, &schema, &SemanticEnvironment::default()));
}

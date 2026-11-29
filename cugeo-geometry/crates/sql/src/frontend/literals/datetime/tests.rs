// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Date and timestamp input, checked against PostgreSQL 17.

use super::*;

#[test]
fn timestamp_constants_are_exact_microseconds() {
    let day = 86_400_000_000i64;
    assert_eq!(timestamp_constant("1970-01-01"), Ok(0));
    assert_eq!(timestamp_constant("epoch"), Ok(0));
    assert_eq!(timestamp_constant(" EPOCH "), Ok(0));
    assert_eq!(timestamp_constant("1995-01-01"), Ok(788_918_400_000_000));
    assert_eq!(
        timestamp_constant("2000-02-29 12:34:56.789"),
        Ok(951_827_696_789_000)
    );
    assert_eq!(timestamp_constant("1969-12-31T23:59:59.999999"), Ok(-1));
    assert_eq!(
        timestamp_constant("1970-1-2 1:2:3"),
        Ok(day + 3_723_000_000)
    );
    // 24:00:00 and a leap second are the next midnight.
    assert_eq!(timestamp_constant("1970-01-01 24:00:00"), Ok(day));
    assert_eq!(timestamp_constant("1970-01-01 23:59:60"), Ok(day));
    assert_eq!(timestamp_constant("1970-01-01 24:00:00.0000004"), Ok(day));
    // PostgreSQL's rint of the binary64 fraction.
    assert_eq!(
        timestamp_constant("1970-01-01 00:00:00.1234565"),
        Ok(123_456)
    );
    assert_eq!(
        timestamp_constant("1970-01-01 00:00:00.1234575"),
        Ok(123_458)
    );
    assert_eq!(timestamp_constant("1970-01-01 00:00:00.0000025"), Ok(2));
    assert_eq!(timestamp_constant("1970-01-01 00:00:00.000000500"), Ok(0));
    assert_eq!(timestamp_constant("1970-01-01 23:59:59.9999995"), Ok(day));
    assert_eq!(timestamp_constant("1970-01-01 00:00:00."), Ok(0));
    // A zone is checked and ignored.
    for zoned in [
        "1970-01-01 00:00:00+05",
        "1970-01-01 00:00:00 -15:59:59",
        "1970-01-01 00:00:00-1530",
        "1970-01-01T00:00:00Z",
        "1970-01-01 00:00:00 UTC",
        "1970-01-01+5",
    ] {
        assert_eq!(timestamp_constant(zoned), Ok(0), "{zoned}");
    }
    // BC and wide years.
    assert_eq!(
        timestamp_constant("4714-11-24 00:00:00 BC"),
        Ok(-2_440_588 * day)
    );
    assert_eq!(
        timestamp_constant("0044-03-15 bc 12:00"),
        timestamp_constant("0044-03-15 12:00 BC")
    );
    assert_eq!(timestamp_constant("12345-01-01").map(|_| ()), Ok(()));
    let range = |text| timestamp_constant(text).unwrap_err().0;
    for out in [
        "1999-02-29",
        "1999-13-01",
        "1999-01-01 24:00:01",
        "1999-01-01 23:59:60.5",
        "1999-01-01 25:00",
        "4714-11-23 23:59:59.999999 BC",
        "294276-12-31 23:59:59.9999995",
    ] {
        assert_eq!(range(out), DateTimeError::Range, "{out}");
    }
    assert_eq!(
        range("1999-01-01 10:00:00+16"),
        DateTimeError::TimeZoneDisplacement
    );
    assert_eq!(range("294250-01-01"), DateTimeError::Representation);
    for bad in [
        "99-01-01",
        "1999-01-01 12",
        "1999-01-01 10:00:00 America/New_York",
        "epoch 12:00",
        "infinity",
        "-infinity",
        "now",
        "today",
        "1999-01-01 10:00:00+123456",
    ] {
        assert_eq!(range(bad), DateTimeError::Syntax, "{bad}");
    }
}

#[test]
fn date_constants_are_days() {
    assert_eq!(date_constant("1970-01-01"), Ok(0));
    assert_eq!(date_constant("epoch"), Ok(0));
    assert_eq!(date_constant(" 2024-02-29 "), Ok(19_782));
    assert_eq!(date_constant("1969-12-31"), Ok(-1));
    assert_eq!(date_constant("4714-11-24 BC"), Ok(-2_440_588));
    assert_eq!(date_constant("0001-12-31 bc"), Ok(-719_163));
    assert_eq!(date_constant("5874897-12-31"), Ok(2_145_042_905));
    // A time and zone are checked and ignored.
    assert_eq!(date_constant("1970-01-01 23:59:59.9999999"), Ok(0));
    assert_eq!(date_constant("1970-01-01 24:00:00"), Ok(0));
    assert_eq!(date_constant("1970-01-01T10:00+05"), Ok(0));
    assert_eq!(date_constant("1970-1-1"), Ok(0));
    let range = Err((DateTimeError::Range, "date out of range"));
    assert_eq!(date_constant("5874898-01-01"), range);
    assert_eq!(date_constant("4714-11-23 BC"), range);
    assert_eq!(
        date_constant("2023-02-29").unwrap_err().0,
        DateTimeError::Range
    );
    assert_eq!(
        date_constant("1970-01-01 25:00").unwrap_err().0,
        DateTimeError::Range
    );
    for bad in ["2024-01", "infinity", "today", "0000-01-01", "24-01-01"] {
        assert!(date_constant(bad).is_err(), "{bad}");
    }
}

/// The forms below were checked against PostgreSQL 17 (`'...'::timestamp`
/// and `'...'::date` under DateStyle ISO, MDY); each expectation is the
/// canonical ISO input of PostgreSQL's answer.
fn same(input: &str, canonical: &str) {
    assert_eq!(
        timestamp_constant(input),
        Ok(timestamp_constant(canonical).expect("canonical input")),
        "{input}"
    );
}

#[test]
fn meridiem_adjusts_the_hour_field() {
    same("2020-01-01 10:00 AM", "2020-01-01 10:00");
    same("2020-01-01 12:00 AM", "2020-01-01 00:00");
    same("2020-01-01 12:30 PM", "2020-01-01 12:30");
    same("2020-01-01 0:30 PM", "2020-01-01 12:30");
    same("2020-01-01 0:00 am", "2020-01-01 00:00");
    same("2020-01-01 PM", "2020-01-01 12:00");
    same("2020-01-01 AM", "2020-01-01 00:00");
    same("2020-01-01 10:00pm", "2020-01-01 22:00");
    same("2020-01-01 10:00:00.5PM", "2020-01-01 22:00:00.5");
    same("2020-01-01 PM 10:00", "2020-01-01 22:00");
    same("2020-1-1 1:00 pm", "2020-01-01 13:00");
    same("2020-01-01 10:00 am BC", "2020-01-01 10:00 BC");
    same("2020-01-01T10:00:00 am", "2020-01-01 10:00");
    same("2020-01-01 10:00:00 Z am", "2020-01-01 10:00");
    same("2020-01-01 10:00 UTC PM", "2020-01-01 22:00");
    same("2020-01-01 10:00+05 PM", "2020-01-01 22:00");
    same(
        "2020-01-01 12:00:00.000001 AM",
        "2020-01-01 00:00:00.000001",
    );
    // The day check precedes AM/PM, so a leap second rolls into the next day.
    same("2020-01-01 11:59:59.9999999 PM", "2020-01-02 00:00");
    same("2020-01-01 11:59:60.5 PM", "2020-01-02 00:00:00.5");
    same("2020-01-01 12:00:60 AM", "2020-01-01 00:01:00");
    same("2020-01-01 allballs pm", "2020-01-01 12:00");
    for out in [
        "2020-01-01 13:00 PM",
        "2020-01-01 24:00 AM",
        "2020-01-01 AM 13:00",
    ] {
        assert_eq!(timestamp_constant(out), Err(FIELD_RANGE), "{out}");
    }
    for bad in ["2020-01-01 10:00 AM PM", "2020-01-01 10:00 pm pm"] {
        assert_eq!(timestamp_constant(bad), Err(SYNTAX), "{bad}");
    }
    assert_eq!(timestamp_constant("2020-01-01 10:00 a.m."), Err(SYNTAX));
}

#[test]
fn julian_days_count_from_4714_bc() {
    same("J2451545", "2000-01-01");
    same("j 2451545", "2000-01-01");
    same("julian 2451545", "2000-01-01");
    same("jd2451545", "2000-01-01");
    same("jd 2451545", "2000-01-01");
    same("J2451545.5", "2000-01-01 12:00");
    same("J2451545.123456789", "2000-01-01 02:57:46.666569");
    same("J2451545.000000000001", "2000-01-01");
    same("J2451545 10:00", "2000-01-01 10:00");
    same("J 2451545 10:00 BC", "2000-01-01 10:00");
    same("J2451545 BC", "2000-01-01");
    same("J2451545.25 PM", "2000-01-01 18:00");
    same("J2451545.5 AM", "2000-01-01 00:00");
    same("J0", "4714-11-24 BC");
    assert_eq!(date_constant("J2451545.5"), date_constant("2000-01-01"));
    assert_eq!(date_constant("j2451545 bc"), date_constant("2000-01-01"));
    assert_eq!(date_constant("J2451545T10:00"), date_constant("2000-01-01"));
    assert_eq!(date_constant("J2451545+05"), date_constant("2000-01-01"));
    assert_eq!(
        date_constant("J 2451545.25 BC"),
        date_constant("2000-01-01")
    );
    assert_eq!(timestamp_constant("J2451545.75 PM"), Err(FIELD_RANGE));
    assert_eq!(timestamp_constant("J2147483648"), Err(FIELD_RANGE));
    assert_eq!(
        timestamp_constant("J2147483494").unwrap_err().0,
        DateTimeError::Range
    );
    assert_eq!(
        date_constant("J2147483494"),
        Err((DateTimeError::Range, "date out of range"))
    );
    for bad in [
        "J-1",
        "J",
        "J2451545.",
        "2020-01-01 J2451545",
        "J2451545.5 10:00",
    ] {
        assert_eq!(timestamp_constant(bad), Err(SYNTAX), "{bad}");
    }
}

#[test]
fn compact_and_wide_dates_follow_their_fixed_field_order() {
    same("20200101", "2020-01-01");
    same("200101", "2020-01-01");
    same("690101", "2069-01-01");
    same("700101", "1970-01-01");
    same("000101", "2000-01-01");
    same("010101", "2001-01-01");
    same("2020101", "0202-01-01");
    same("202001010", "20200-10-10");
    same("20200101 10:00", "2020-01-01 10:00");
    same("20200101T10:00", "2020-01-01 10:00");
    same("20200101 t 10:00", "2020-01-01 10:00");
    same("20200101Z", "2020-01-01");
    same("20200101+05", "2020-01-01");
    same("20200101 BC", "2020-01-01 BC");
    // A BC year is never widened from two digits.
    same("200101 BC", "0020-01-01 BC");
    same("999-01-01", "0999-01-01");
    same("999-1-1", "0999-01-01");
    same("001-01-01", "0001-01-01");
    same("999-01-01 BC", "0999-01-01 BC");
    same("2020-01-001", "2020-01-01");
    same("2020-01-0000001", "2020-01-01");
    assert_eq!(
        date_constant("2020-01-001 BC"),
        date_constant("2020-01-01 BC")
    );
    same("2020/01/01", "2020-01-01");
    same("2020/1/1 10:00", "2020-01-01 10:00");
    for out in ["00000101", "000101 BC", "000-01-01", "2147483648-01-01"] {
        assert_eq!(timestamp_constant(out), Err(FIELD_RANGE), "{out}");
    }
    assert_eq!(
        timestamp_constant("1234567890-01-01"),
        Err((DateTimeError::Range, "timestamp out of range"))
    );
    // The DateStyle setting orders a date whose first field is short.
    for ordered in ["99-01-01", "1-01-01", "01-01-01", "12/31/2020"] {
        assert_eq!(timestamp_constant(ordered), Err(DATE_ORDER), "{ordered}");
    }
    for bad in ["2020-01/01", "2020-001-01"] {
        assert!(timestamp_constant(bad).is_err(), "{bad}");
    }
}

#[test]
fn special_words_and_separators() {
    same("2020-01-01Z", "2020-01-01");
    same("2020-01-01T 10:00", "2020-01-01 10:00");
    same("2020-01-01 T 10:00", "2020-01-01 10:00");
    same("2020-01-01 T10:00", "2020-01-01 10:00");
    same("2020-01-01 + 05", "2020-01-01");
    same("2020-01-01 10:00 + 05:30", "2020-01-01 10:00");
    same("2020-01-01 allballs", "2020-01-01");
    same("2020-01-01 allballs BC", "2020-01-01 BC");
    same("epoch BC", "1970-01-01");
    same("epoch AD", "1970-01-01");
    same("epoch pm", "1970-01-01");
    assert_eq!(
        date_constant("2020-01-01 allballs am"),
        date_constant("2020-01-01")
    );
    for bad in [
        "2020-01-01 T",
        "2020-01-01T10:00 T",
        "2020-01-01 t 10:00 t",
        "2020-01-01Ta",
        "2020-01-01 10:00 allballs",
        "allballs",
        "2020-01-01 allballs UTC",
        "allballs 2020-01-01",
        "epoch BC BC",
        "epoch am pm",
        "epoch 10:00",
        "2020-01-01 BC AD",
        "2020-01-01 am am",
    ] {
        assert!(timestamp_constant(bad).is_err(), "{bad}");
    }
    let refusal = |text| timestamp_constant(text).unwrap_err().1;
    assert_eq!(refusal("2020-01-01 10:00 EST"), ZONE_NAME.1);
    assert_eq!(refusal("2020-01-01 10:00 zulu"), ZONE_NAME.1);
    assert_eq!(refusal("2020-01-01 10:00 America/New_York"), ZONE_NAME.1);
    assert_eq!(
        refusal("2020-01-01 10:00:00.1e3"),
        "exponents in date/time fields are not implemented"
    );
    // The range is checked on the instant, after 24:00 rolls the day.
    assert_eq!(
        timestamp_constant("4714-11-23 BC 24:00"),
        timestamp_constant("4714-11-24 BC")
    );
    assert_eq!(
        date_constant("4714-11-23 BC 24:00"),
        Err((DateTimeError::Range, "date out of range"))
    );
    assert_eq!(refusal("2020-01-01 10:00:00 UTC+05"), ZONE_NAME.1);
    assert_eq!(
        refusal("Wed 2020-01-01"),
        "month and weekday names are not implemented"
    );
    assert_eq!(refusal("2020-Jan-01"), "month names are not implemented");
    assert_eq!(
        refusal("2020-01-01 101112"),
        "a time without colons (HHMM or HHMMSS) is not implemented"
    );
    // PostgreSQL 17 reads a word joined to `-`, `.` or `/` as one date field
    // and ignores it: '2000-01-01 1:00 pm-05' is 01:00, '2000-01-01 bc-05'
    // is 2000 AD and 'J 2440588 PM-05:30' is midnight.
    for joined in [
        "2000-01-01 1:00 pm-05",
        "2000-01-01 1:00 pm.5",
        "2000-01-01 1:00 pm/5",
        "2000-01-01 bc-05",
        "2000-01-01bc-05:30 AM",
        "J 2440588 PM-05:30",
        "281125 bc-15:59:59",
        "2000-01-01 12:00 z-05",
    ] {
        assert!(timestamp_constant(joined).is_err(), "{joined}");
        assert!(date_constant(joined).is_err(), "{joined}");
    }
    // A keyword joined to `+` or a digit stays a keyword, as in PostgreSQL.
    same("2000-01-01 1:00 pm+05", "2000-01-01 13:00");
}

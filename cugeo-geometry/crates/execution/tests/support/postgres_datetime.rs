// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The one test-side parser of PostgreSQL ISO DateStyle `date` and
//! `timestamp without time zone` output text (what `cugeo-geometry-query` and `write_tsv`
//! print) into exact epoch counts, plus the proleptic Gregorian day count the
//! SpatialBench donor oracles' date text is graded with. It is written
//! independently of the product formatter so live gates do not grade the
//! product with itself.
//!
//! Both types are zone-less.

/// Days since 1970-01-01 of a proleptic Gregorian civil date in astronomical
/// years (1 BC is year 0), after H. Hinnant's `days_from_civil`.
pub fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    assert!((1..=12).contains(&month), "month {month} out of range");
    let leap = year.rem_euclid(4) == 0 && (year.rem_euclid(100) != 0 || year.rem_euclid(400) == 0);
    let month_days = [
        31,
        if leap { 29 } else { 28 },
        31,
        30,
        31,
        30,
        31,
        31,
        30,
        31,
        30,
        31,
    ];
    assert!(
        (1..=month_days[usize::try_from(month - 1).unwrap()]).contains(&day),
        "day {day} out of range for {year}-{month:02}"
    );
    let adjusted_year = year - i64::from(month <= 2);
    let era = adjusted_year.div_euclid(400);
    let year_of_era = adjusted_year - era * 400;
    let shifted_month = month + if month > 2 { -3 } else { 9 };
    let day_of_year = (153 * shifted_month + 2) / 5 + day - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    era * 146_097 + day_of_era - 719_468
}

fn digits(text: &str, width: usize, what: &str, whole: &str) -> i64 {
    assert!(
        text.len() == width && text.bytes().all(|byte| byte.is_ascii_digit()),
        "{what} of {whole:?} is not {width} digits"
    );
    text.parse().unwrap()
}

/// `(date, BC?)` split of PostgreSQL's ` BC` era suffix.
fn strip_era(text: &str) -> (&str, bool) {
    match text.strip_suffix(" BC") {
        Some(rest) => (rest, true),
        None => (text, false),
    }
}

fn parse_civil(date: &str, before_christ: bool, whole: &str) -> i64 {
    let mut pieces = date.splitn(3, '-');
    let year_text = pieces.next().unwrap();
    assert!(
        year_text.len() >= 4 && year_text.bytes().all(|byte| byte.is_ascii_digit()),
        "year of {whole:?} is not at least four digits"
    );
    let year: i64 = year_text.parse().unwrap();
    assert!(
        year >= 1,
        "year of {whole:?} is zero; PostgreSQL has no year 0"
    );
    let month = digits(pieces.next().expect("date month"), 2, "month", whole);
    let day = digits(pieces.next().expect("date day"), 2, "day", whole);
    days_from_civil(if before_christ { 1 - year } else { year }, month, day)
}

/// Days since 1970-01-01 of PostgreSQL `date` output (`YYYY-MM-DD[ BC]`).
pub fn date_days(text: &str) -> i64 {
    let (date, before_christ) = strip_era(text);
    parse_civil(date, before_christ, text)
}

/// Epoch microseconds of PostgreSQL `timestamp` output
/// (`YYYY-MM-DD HH:MM:SS[.f][ BC]`). The fraction has one to six digits and,
/// as PostgreSQL prints it, no trailing zero; anything else is rejected.
pub fn timestamp_microseconds(text: &str) -> i64 {
    let (body, before_christ) = strip_era(text);
    let (date, time) = body
        .split_once(' ')
        .unwrap_or_else(|| panic!("{text:?} is not PostgreSQL timestamp text"));
    let days = parse_civil(date, before_christ, text);
    let (clock, fraction) = match time.split_once('.') {
        Some((clock, fraction)) => {
            assert!(
                (1..=6).contains(&fraction.len())
                    && fraction.bytes().all(|byte| byte.is_ascii_digit())
                    && !fraction.ends_with('0'),
                "fraction of {text:?} is not PostgreSQL's trimmed 1-6 digits"
            );
            (clock, format!("{fraction:0<6}").parse::<i64>().unwrap())
        }
        None => (time, 0),
    };
    let mut fields = clock.splitn(3, ':');
    let hour = digits(fields.next().unwrap(), 2, "hour", text);
    let minute = digits(fields.next().expect("timestamp minute"), 2, "minute", text);
    let second = digits(fields.next().expect("timestamp second"), 2, "second", text);
    assert!(
        hour < 24 && minute < 60 && second < 60,
        "time of day of {text:?} is out of range"
    );
    (days * 86_400 + hour * 3_600 + minute * 60 + second) * 1_000_000 + fraction
}

/// Epoch milliseconds of PostgreSQL `timestamp` output that must carry no
/// sub-millisecond digits.
pub fn timestamp_milliseconds(text: &str) -> i64 {
    let microseconds = timestamp_microseconds(text);
    assert_eq!(
        microseconds.rem_euclid(1_000),
        0,
        "{text:?} has sub-millisecond digits"
    );
    microseconds.div_euclid(1_000)
}

/// Exact microseconds of PostgreSQL day/clock intervals with no calendar
/// months and clock hours below 24. Other interval forms fail closed.
pub fn interval_microseconds(text: &str) -> i64 {
    let parts = text.split_whitespace().collect::<Vec<_>>();
    let (days, clock) = match parts.as_slice() {
        [clock] => (0, *clock),
        [days, "day" | "days", clock] => (days.parse::<i64>().unwrap(), *clock),
        _ => panic!("unadmitted interval text {text:?}"),
    };
    let (sign, clock) = if let Some(clock) = clock.strip_prefix('-') {
        (-1, clock)
    } else {
        (1, clock.strip_prefix('+').unwrap_or(clock))
    };
    let clock = timestamp_microseconds(&format!("1970-01-01 {clock}"));
    days.checked_mul(86_400_000_000)
        .unwrap()
        .checked_add(sign * clock)
        .unwrap()
}

#[cfg(test)]
mod tests {
    use super::{date_days, interval_microseconds, timestamp_microseconds, timestamp_milliseconds};

    #[test]
    fn day_clock_intervals_are_exact_and_reject_calendar_units() {
        assert_eq!(
            interval_microseconds("1 day 02:00:00.000003"),
            93_600_000_003
        );
        assert_eq!(interval_microseconds("-1 days +02:00:00"), -79_200_000_000);
        assert_eq!(interval_microseconds("-00:00:00.000001"), -1);
        for text in ["1 mon", "1 year 00:00:00", "1 day 25:00:00", "00:60:00"] {
            assert!(std::panic::catch_unwind(|| interval_microseconds(text)).is_err());
        }
    }

    #[test]
    fn dates_and_timestamps_parse_exactly() {
        assert_eq!(date_days("1970-01-01"), 0);
        assert_eq!(date_days("2000-03-01"), 11_017);
        assert_eq!(date_days("0001-12-31 BC"), -719_163);
        assert_eq!(timestamp_microseconds("1970-01-01 00:00:00"), 0);
        assert_eq!(
            timestamp_microseconds("2024-01-01 00:00:00"),
            1_704_067_200_000_000
        );
        assert_eq!(timestamp_microseconds("1969-12-31 23:59:59.999999"), -1);
        assert_eq!(timestamp_microseconds("1970-01-01 00:00:00.5"), 500_000);
        assert_eq!(
            timestamp_milliseconds("2024-01-01 00:01:00"),
            1_704_067_260_000
        );
        assert_eq!(
            timestamp_microseconds("0001-01-01 00:00:00 BC"),
            -62_167_219_200_000_000
        );
    }

    #[test]
    fn non_postgresql_text_is_rejected() {
        for text in [
            "1704067200000000",
            "2024-01-01T00:00:00",
            "2024-01-01 00:00:00.500000",
            "2024-01-01 00:00:00.",
            "2024-1-01 00:00:00",
            "2024-02-30 00:00:00",
            "2024-01-01 24:00:00",
            "0000-01-01 00:00:00",
        ] {
            assert!(
                std::panic::catch_unwind(|| timestamp_microseconds(text)).is_err(),
                "{text:?} was accepted"
            );
        }
        assert!(
            std::panic::catch_unwind(|| timestamp_milliseconds("1970-01-01 00:00:00.0005"))
                .is_err()
        );
    }
}

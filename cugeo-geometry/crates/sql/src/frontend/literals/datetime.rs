// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! PostgreSQL `date` and `timestamp` (without time zone) text input.
//!
//! Owns: reading the date/time input forms whose value does not depend on
//! session settings exactly as PostgreSQL 17's `ParseDateTime` and
//! `DecodeDateTime` do, and classifying the rest as a refusal: input outside
//! these forms (or a form cuGeo does not represent) or a field or value out
//! of range.
//! Does not own: interval or numeric input (`literals.rs`), or the
//! diagnostics built from a refusal (`scalar.rs`).

use super::super::ast::sql_trim;
use super::{MICROS_PER_DAY, MICROS_PER_SECOND};

/// PostgreSQL's first day (Julian day 0, 4714-11-24 BC) and the end of its
/// date and timestamp ranges, in days since 1970-01-01.
const FIRST_DAY: i128 = -2_440_588;
const LAST_DATE: i128 = 2_145_042_905;
const TIMESTAMP_END_DAY: i128 = 106_762_940; // 294277-01-01
const MICROS_PER_HOUR: i128 = 3600 * MICROS_PER_SECOND;

/// Why a date or timestamp constant has no value: input outside the admitted
/// syntax (or a form cuGeo does not represent); a field or value out of
/// range (22008) or a time zone displacement out of range (22009), which
/// PostgreSQL rejects too; or a timestamp PostgreSQL accepts past the signed
/// 64-bit microsecond count cuGeo represents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::frontend) enum DateTimeError {
    Syntax,
    Range,
    TimeZoneDisplacement,
    Representation,
}

type Refusal = (DateTimeError, &'static str);

const SYNTAX: Refusal = (
    DateTimeError::Syntax,
    "date/time input must be a date (YYYY-MM-DD, YYYY/MM/DD, YYYYMMDD or J<Julian day>) \
     with an optional time HH:MM[:SS[.fraction]], AM/PM, zone and BC",
);
const DATE_SYNTAX: Refusal = (DateTimeError::Syntax, "date input must be YYYY-MM-DD");
const FIELD_RANGE: Refusal = (DateTimeError::Range, "date/time field value out of range");
const DATE_ORDER: Refusal = (
    DateTimeError::Syntax,
    "a date whose first field has one or two digits is read in the DateStyle field order; \
     write the year with at least three digits",
);
const ZONE_NAME: Refusal = (
    DateTimeError::Syntax,
    "time zone names other than UTC, GMT and Z are not implemented",
);

/// A parsed date/time input: days since 1970-01-01 and the time of day in
/// microseconds (at most one whole day plus 12 hours: `24:00:00`,
/// `23:59:60` and `11:59:60 PM` reach the next day).
struct DateTime {
    days: i128,
    time: i128,
}

/// A time of day as PostgreSQL holds it while decoding: the hour field
/// apart, for AM/PM, and the rest in microseconds.
#[derive(Clone, Copy)]
struct Clock {
    hours: i128,
    rest: i128,
}

/// One input field as PostgreSQL's `ParseDateTime` splits the text.
enum Field<'a> {
    /// Digits, with an optional `.digits` part.
    Number(&'a str),
    /// Digits joined by one delimiter, `-` or `/`.
    Date(&'a str, u8),
    /// Digits joined by `:`, with an optional fraction.
    Time(&'a str),
    Word(&'a str),
    /// A `+`/`-` zone displacement (a space after the sign removed).
    Zone(String),
}

/// The fields of lowercase `text`.
fn fields(text: &str) -> Result<Vec<Field<'_>>, Refusal> {
    let bytes = text.as_bytes();
    let run = |mut at: usize, accept: &dyn Fn(u8) -> bool| {
        while at < bytes.len() && accept(bytes[at]) {
            at += 1;
        }
        at
    };
    let mut out = Vec::new();
    let mut at = 0;
    while at < bytes.len() {
        let start = at;
        let byte = bytes[at];
        if byte.is_ascii_whitespace() {
            at += 1;
        } else if byte.is_ascii_digit() {
            at = run(at, &|b| b.is_ascii_digit());
            match bytes.get(at) {
                Some(b':') => {
                    at = run(at, &|b| b.is_ascii_digit() || b == b':' || b == b'.');
                    out.push(Field::Time(&text[start..at]));
                }
                Some(&delimiter @ (b'-' | b'/')) => {
                    match bytes.get(at + 1) {
                        Some(next) if next.is_ascii_digit() => {}
                        Some(next) if next.is_ascii_alphabetic() => {
                            return Err((DateTimeError::Syntax, "month names are not implemented"))
                        }
                        _ => return Err(SYNTAX),
                    }
                    at = run(at, &|b| b.is_ascii_digit() || b == delimiter);
                    out.push(Field::Date(&text[start..at], delimiter));
                }
                Some(b'.') => {
                    at = run(at + 1, &|b| b.is_ascii_digit() || b == b'.');
                    out.push(Field::Number(&text[start..at]));
                }
                _ => out.push(Field::Number(&text[start..at])),
            }
        } else if byte.is_ascii_alphabetic() {
            at = run(at, &|b| b.is_ascii_alphabetic());
            if matches!(bytes.get(at), Some(b'/' | b'_')) {
                // A time zone database name such as America/New_York.
                return Err(ZONE_NAME);
            }
            if matches!(bytes.get(at), Some(b'-' | b'.')) {
                // PostgreSQL reads a word joined to `-` or `.` as one date
                // field (`pm-05:30`), not as the keyword and a displacement.
                return Err(SYNTAX);
            }
            if &text[start..at] == "e" && start > 0 && bytes[start - 1].is_ascii_digit() {
                return Err((
                    DateTimeError::Syntax,
                    "exponents in date/time fields are not implemented",
                ));
            }
            out.push(Field::Word(&text[start..at]));
        } else if byte == b'+' || byte == b'-' {
            let digits = run(at + 1, &|b| b.is_ascii_whitespace());
            match bytes.get(digits) {
                Some(next) if next.is_ascii_digit() => {
                    at = run(digits, &|b| b.is_ascii_digit() || b == b':' || b == b'.');
                    out.push(Field::Zone(format!(
                        "{}{}",
                        byte as char,
                        &text[digits..at]
                    )));
                }
                Some(next) if next.is_ascii_alphabetic() => return Err(ZONE_NAME),
                _ => return Err(SYNTAX),
            }
        } else {
            return Err(SYNTAX);
        }
    }
    Ok(out)
}

/// The date being decoded: a calendar date, or a Julian day.
enum Date {
    Calendar {
        year: i128,
        month: i128,
        day: i128,
        two_digit_year: bool,
    },
    Julian(i128),
}

/// PostgreSQL's date/time input (`DecodeDateTime`) for the forms whose
/// meaning does not depend on DateStyle or the time zone database:
///
/// - a date first: `Y..Y-M[M]-D..D` or `Y..Y/M[M]/D..D` (three or more year
///   digits), `Y..YMMDD` (six or more digits; a two-digit year is 1970 to
///   2069), or a Julian day `J<digits>[.fraction]` (also `jd`, `julian`,
///   or a space before the day; the fraction is the time of day, truncated
///   to microseconds, and BC is ignored);
/// - then, in any order: a time `H..:M[M][:S[S][.fraction]]` (after a space
///   or `T`), `AM` or `PM`, a zone (`Z`, `UTC`, `GMT`, or a `+`/`-`
///   displacement up to 15:59:59, also `+ HH`), `BC` or `AD`, and
///   `allballs` (midnight in UTC);
/// - or the special value `epoch`, with at most one `BC`/`AD` and one
///   `AM`/`PM`, which it ignores.
///
/// A fraction of a second rounds to microseconds as PostgreSQL rounds it
/// (`rint` of the binary64 fraction times 10^6). The zone is checked and
/// ignored, as for a type without a time zone. Refused as forms cuGeo does
/// not represent: infinite values, the transaction-time values (`now`,
/// `today`, `tomorrow`, `yesterday`), named time zones, month and weekday
/// names, dates whose first field has one or two digits (DateStyle orders
/// them), and times without colons.
fn date_time(text: &str) -> Result<DateTime, Refusal> {
    let lower = sql_trim(text).to_ascii_lowercase();
    let words: Vec<&str> = lower.split_ascii_whitespace().collect();
    if words
        .iter()
        .any(|word| matches!(*word, "now" | "today" | "tomorrow" | "yesterday"))
    {
        return Err((
            DateTimeError::Syntax,
            "the transaction-time values now, today, tomorrow and yesterday are not implemented",
        ));
    }
    if words
        .iter()
        .any(|word| word.trim_start_matches(['+', '-']) == "infinity")
    {
        return Err((
            DateTimeError::Syntax,
            "infinite dates and timestamps are not implemented",
        ));
    }
    let fields = fields(&lower)?;
    let mut rest = fields.iter();
    let mut time: Option<Clock> = None;
    let date = match rest.next().ok_or(SYNTAX)? {
        Field::Word("epoch") => return epoch(rest),
        Field::Word("j" | "jd" | "julian") => match rest.next() {
            Some(Field::Number(number)) => {
                let (days, fraction) = julian(number)?;
                time = fraction;
                Date::Julian(days)
            }
            _ => return Err(SYNTAX),
        },
        Field::Date(text, delimiter) => calendar(text, *delimiter)?,
        Field::Number(digits) if digits.len() >= 6 && !digits.contains('.') => compact(digits)?,
        Field::Word(word) => return Err(unknown_word(word)),
        _ => return Err(SYNTAX),
    };
    let mut zone = false;
    let mut era: Option<bool> = None;
    let mut meridiem: Option<bool> = None;
    let mut iso_time = false;
    let mut zone_word = false;
    for field in rest {
        // PostgreSQL's `T` must be followed by the time.
        if std::mem::take(&mut iso_time) && !matches!(field, Field::Time(_) | Field::Number(_)) {
            return Err(SYNTAX);
        }
        // A displacement after a zone word is a POSIX zone name (`UTC+05`).
        if std::mem::take(&mut zone_word) && matches!(field, Field::Zone(_)) {
            return Err(ZONE_NAME);
        }
        match field {
            Field::Time(text) if time.is_none() => time = Some(clock(text)?),
            Field::Zone(text) if !zone => {
                displacement(text)?;
                zone = true;
            }
            Field::Number(digits)
                if matches!(digits.split('.').next().map(str::len), Some(4 | 6)) =>
            {
                return Err((
                    DateTimeError::Syntax,
                    "a time without colons (HHMM or HHMMSS) is not implemented",
                ));
            }
            Field::Word("t") if time.is_none() => iso_time = true,
            Field::Word(word @ ("am" | "pm")) if meridiem.is_none() => {
                meridiem = Some(*word == "pm");
            }
            Field::Word(word @ ("bc" | "ad")) if era.is_none() => era = Some(*word == "bc"),
            Field::Word("z" | "utc" | "gmt") if !zone => {
                zone = true;
                zone_word = true;
            }
            Field::Word("allballs") if time.is_none() && !zone => {
                time = Some(Clock { hours: 0, rest: 0 });
                zone = true;
            }
            Field::Word(word)
                if !matches!(
                    *word,
                    "t" | "am"
                        | "pm"
                        | "bc"
                        | "ad"
                        | "z"
                        | "utc"
                        | "gmt"
                        | "allballs"
                        | "epoch"
                        | "j"
                        | "jd"
                        | "julian"
                ) =>
            {
                return Err(unknown_word(word));
            }
            _ => return Err(SYNTAX),
        }
    }
    if iso_time {
        return Err(SYNTAX);
    }
    let days = match date {
        Date::Julian(days) => days,
        Date::Calendar {
            year,
            month,
            day,
            two_digit_year,
        } => civil_day(year, month, day, two_digit_year, era == Some(true))?,
    };
    let mut clock = time.unwrap_or(Clock { hours: 0, rest: 0 });
    if let Some(pm) = meridiem {
        if clock.hours > 12 {
            return Err(FIELD_RANGE);
        }
        if !pm && clock.hours == 12 {
            clock.hours = 0;
        } else if pm && clock.hours != 12 {
            clock.hours += 12;
        }
    }
    Ok(DateTime {
        days,
        time: clock.hours * MICROS_PER_HOUR + clock.rest,
    })
}

/// `epoch` followed by at most one era and one AM/PM word, which
/// PostgreSQL accepts and ignores.
fn epoch(rest: std::slice::Iter<'_, Field<'_>>) -> Result<DateTime, Refusal> {
    let (mut era, mut meridiem) = (false, false);
    for field in rest {
        match field {
            Field::Word("bc" | "ad") if !era => era = true,
            Field::Word("am" | "pm") if !meridiem => meridiem = true,
            _ => return Err(SYNTAX),
        }
    }
    Ok(DateTime { days: 0, time: 0 })
}

/// A word that is not a date/time keyword cuGeo reads.
fn unknown_word(word: &str) -> Refusal {
    const MONTHS_AND_DAYS: [&str; 39] = [
        "jan",
        "january",
        "feb",
        "february",
        "mar",
        "march",
        "apr",
        "april",
        "may",
        "jun",
        "june",
        "jul",
        "july",
        "aug",
        "august",
        "sep",
        "sept",
        "september",
        "oct",
        "october",
        "nov",
        "november",
        "dec",
        "december",
        "sun",
        "sunday",
        "mon",
        "monday",
        "tue",
        "tues",
        "tuesday",
        "wed",
        "wednesday",
        "thu",
        "thur",
        "thurs",
        "thursday",
        "fri",
        "friday",
    ];
    if MONTHS_AND_DAYS.contains(&word) || matches!(word, "sat" | "saturday") {
        (
            DateTimeError::Syntax,
            "month and weekday names are not implemented",
        )
    } else {
        ZONE_NAME
    }
}

/// A field PostgreSQL reads with `strtoint`: a value past int4 is a field
/// overflow.
fn int4_field(digits: &str) -> Result<i128, Refusal> {
    let significant = digits.trim_start_matches('0');
    if significant.len() > 10 {
        return Err(FIELD_RANGE);
    }
    let value: i128 = if significant.is_empty() {
        0
    } else {
        significant.parse().expect("ASCII digits")
    };
    if value > i128::from(i32::MAX) {
        return Err(FIELD_RANGE);
    }
    Ok(value)
}

/// `Y..Y-M[M]-D..D` (or with `/`): a year of three or more digits, a month
/// of one or two, and a day of any width.
fn calendar(text: &str, delimiter: u8) -> Result<Date, Refusal> {
    let mut parts = text.split(delimiter as char);
    let (Some(year), Some(month), Some(day), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(DATE_SYNTAX);
    };
    if year.is_empty() || month.is_empty() || day.is_empty() {
        return Err(DATE_SYNTAX);
    }
    if year.len() <= 2 {
        return Err(DATE_ORDER);
    }
    if month.len() > 2 {
        return Err(DATE_SYNTAX);
    }
    Ok(Date::Calendar {
        year: int4_field(year)?,
        month: int4_field(month)?,
        day: int4_field(day)?,
        two_digit_year: false,
    })
}

/// `Y..YMMDD` (PostgreSQL's `DecodeNumberField`): the last two digits are
/// the day, the two before them the month, and the rest the year.
fn compact(digits: &str) -> Result<Date, Refusal> {
    let split = digits.len() - 4;
    Ok(Date::Calendar {
        year: int4_field(&digits[..split])?,
        month: int4_field(&digits[split..split + 2])?,
        day: int4_field(&digits[split + 2..])?,
        two_digit_year: split == 2,
    })
}

/// A Julian day `digits[.fraction]`: days since 1970-01-01, and the time of
/// day of a fraction (`fraction * 86400e6` in binary64, truncated).
fn julian(number: &str) -> Result<(i128, Option<Clock>), Refusal> {
    let (whole, fraction) = match number.split_once('.') {
        Some((whole, fraction)) => (whole, Some(fraction)),
        None => (number, None),
    };
    let days = int4_field(whole)? + FIRST_DAY;
    let time = match fraction {
        None => None,
        Some(digits) => {
            if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
                return Err(SYNTAX);
            }
            let value: f64 = format!("0.{digits}").parse().expect("ASCII digits");
            let micros = (value * (MICROS_PER_DAY as f64)) as i128;
            Some(Clock {
                hours: micros / MICROS_PER_HOUR,
                rest: micros % MICROS_PER_HOUR,
            })
        }
    };
    Ok((days, time))
}

/// A `+`/`-` time zone displacement: `H`, `HH`, `HMM`, `HHMM`, `HH:MM` or
/// `HH:MM:SS`, at most 15:59:59.
fn displacement(text: &str) -> Result<(), Refusal> {
    const SYNTAX: &str = "time zone displacement must be +HH[:MM[:SS]] or +HHMM";
    let digits = &text[1..];
    let number = |part: &str| -> Result<u32, Refusal> {
        (!part.is_empty() && part.len() <= 2 && part.bytes().all(|b| b.is_ascii_digit()))
            .then(|| part.parse().expect("ASCII digits"))
            .ok_or((DateTimeError::Syntax, SYNTAX))
    };
    let (hours, minutes, seconds) = if digits.contains(':') {
        let mut parts = digits.split(':');
        let hours = number(parts.next().unwrap_or(""))?;
        let minutes = number(parts.next().unwrap_or(""))?;
        let seconds = parts.next().map(number).transpose()?.unwrap_or(0);
        if parts.next().is_some() {
            return Err((DateTimeError::Syntax, SYNTAX));
        }
        (hours, minutes, seconds)
    } else {
        match digits.len() {
            1 | 2 => (number(digits)?, 0, 0),
            3 | 4 => {
                let split = digits.len() - 2;
                (number(&digits[..split])?, number(&digits[split..])?, 0)
            }
            _ => return Err((DateTimeError::Syntax, SYNTAX)),
        }
    };
    if hours > 15 || minutes > 59 || seconds > 59 {
        return Err((
            DateTimeError::TimeZoneDisplacement,
            "time zone displacement out of range",
        ));
    }
    Ok(())
}

/// PostgreSQL `timestamp` (without time zone) input (`date_time`), as
/// microseconds since 1970-01-01 00:00:00, inside PostgreSQL's timestamp
/// range (from 4714-11-24 00:00:00 BC, before 294277-01-01) and the signed
/// 64-bit microsecond count (which ends at 294247-01-10 04:00:54.775807).
pub(in crate::frontend) fn timestamp_constant(text: &str) -> Result<i64, Refusal> {
    let value = date_time(text)?;
    let micros = value.days * MICROS_PER_DAY + value.time;
    // PostgreSQL checks the instant, so `4714-11-23 BC 24:00` is the first.
    if !(FIRST_DAY * MICROS_PER_DAY..TIMESTAMP_END_DAY * MICROS_PER_DAY).contains(&micros) {
        return Err((DateTimeError::Range, "timestamp out of range"));
    }
    i64::try_from(micros).map_err(|_| {
        (
            DateTimeError::Representation,
            "timestamp out of range for a signed 64-bit microsecond count",
        )
    })
}

/// PostgreSQL `date` input (`date_time`; a time and zone are checked and
/// ignored), as days since 1970-01-01, inside PostgreSQL's date range
/// (4714-11-24 BC to 5874897-12-31).
pub(in crate::frontend) fn date_constant(text: &str) -> Result<i32, Refusal> {
    let days = date_time(text)?.days;
    if !(FIRST_DAY..=LAST_DATE).contains(&days) {
        return Err((DateTimeError::Range, "date out of range"));
    }
    Ok(i32::try_from(days).expect("PostgreSQL's date range fits int4 days"))
}

/// A calendar date as PostgreSQL's `ValidateDate` checks it, as days since
/// 1970-01-01 in the proleptic Gregorian calendar: `bc` counts years before
/// 1 AD (1 BC is astronomical year 0); otherwise a two-digit year is 1970
/// to 2069.
fn civil_day(
    year: i128,
    month: i128,
    day: i128,
    two_digit_year: bool,
    bc: bool,
) -> Result<i128, Refusal> {
    let year = if bc {
        if year == 0 {
            return Err(FIELD_RANGE);
        }
        1 - year
    } else if two_digit_year {
        match year {
            0..70 => year + 2000,
            70..100 => year + 1900,
            _ => year,
        }
    } else {
        if year == 0 {
            return Err(FIELD_RANGE);
        }
        year
    };
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let days_in_month = [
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
    if !(1..=12).contains(&month) || day == 0 || day > days_in_month[month as usize - 1] {
        return Err(FIELD_RANGE);
    }
    Ok(days_from_civil(year, month, day))
}

/// A time of day `H...:M[M][:S[S][.fraction]]`, as PostgreSQL's
/// `DecodeTime` reads it: minutes below 60, seconds up to 60 (a leap
/// second), the fraction rounded to microseconds (`rint` of the binary64
/// fraction times 10^6), and the whole at most one day (`24:00:00`).
fn clock(text: &str) -> Result<Clock, Refusal> {
    const SYNTAX: &str = "time input must be HH:MM[:SS[.fraction]]";
    let syntax = (DateTimeError::Syntax, SYNTAX);
    let mut parts = text.split(':');
    let (Some(hours), Some(minutes)) = (parts.next(), parts.next()) else {
        return Err(syntax);
    };
    let seconds = parts.next().unwrap_or("0");
    if parts.next().is_some() {
        return Err(syntax);
    }
    let (whole, fraction) = seconds.split_once('.').unwrap_or((seconds, ""));
    let number = |text: &str, widths: std::ops::RangeInclusive<usize>| -> Result<i128, Refusal> {
        (widths.contains(&text.len()) && text.bytes().all(|byte| byte.is_ascii_digit()))
            .then(|| text.parse().expect("ASCII digits"))
            .ok_or(syntax)
    };
    let (hours, minutes, seconds) = (
        number(hours, 1..=9)?,
        number(minutes, 1..=2)?,
        number(whole, 1..=2)?,
    );
    if !fraction.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(syntax);
    }
    let fraction = rounded_fraction(fraction);
    if hours > 24
        || minutes > 59
        || seconds > 60
        || (hours == 24 && (minutes > 0 || seconds > 0 || fraction > 0))
    {
        return Err(FIELD_RANGE);
    }
    let rest = (minutes * 60 + seconds) * MICROS_PER_SECOND + fraction;
    if hours * MICROS_PER_HOUR + rest > MICROS_PER_DAY {
        return Err(FIELD_RANGE);
    }
    Ok(Clock { hours, rest })
}

/// The decimal fraction `.digits` in microseconds, as PostgreSQL computes
/// it: `rint(strtod(".digits") * 1e6)` in binary64 (ties to even).
fn rounded_fraction(digits: &str) -> i128 {
    if digits.is_empty() {
        return 0;
    }
    let value: f64 = format!("0.{digits}").parse().expect("ASCII digits");
    (value * 1e6).round_ties_even() as i128
}

/// Howard Hinnant's days_from_civil: days since 1970-01-01.
fn days_from_civil(year: i128, month: i128, day: i128) -> i128 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = year.div_euclid(400);
    let yoe = year - era * 400;
    let mp = (month + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

#[cfg(test)]
mod tests;

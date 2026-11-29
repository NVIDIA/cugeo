// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! PostgreSQL `interval` input.
//!
//! Owns: reading an interval constant into PostgreSQL's three fields
//! (months, days, microseconds) as `DecodeInterval` fills them, for the
//! postgres-style syntax `[@] quantity unit [quantity unit ...]
//! [HH:MM[:SS[.ffffff]]] [ago]`. Does not own: what an interval means to a
//! consumer (a Duration value cannot hold months; a RANGE offset can), the
//! ISO 8601 and SQL-standard `Y-M` spellings or the infinite intervals,
//! which are rejected.
//!
//! Units: microsecond(s)/us/usec(s), millisecond(s)/ms/msec(s),
//! second(s)/s/sec(s), minute(s)/m/min(s), hour(s)/h/hr(s), day(s)/d,
//! week(s)/w, month(s)/mon(s), year(s)/y/yr(s), decade(s)/dec(s),
//! century/centuries/c/cent, millennium/millennia/mil(s). A bare quantity
//! before a clock counts days and a final bare quantity seconds.
//!
//! The fields are read right to left, as `DecodeInterval` reads them: a
//! unit names the quantity before it, a bare quantity counts seconds unless
//! a clock or an hour quantity follows it (then days), each unit (and the
//! clock, which covers hours to microseconds) may appear once, and a clock
//! replaces the microseconds the fields after it accumulated. Each step
//! checks PostgreSQL's per-field ranges (int32 days, months and years,
//! int64 microseconds), so an input PostgreSQL rejects is rejected here.
//!
//! Fractions spill as PostgreSQL's do: a fractional month into 30-day days
//! and then microseconds, a fractional week or day into days and then
//! microseconds, a fractional year (decade, ...) into whole months. Where
//! PostgreSQL rounds a fraction in floating point (a year fraction that is
//! not whole months, a time fraction that is not whole microseconds) the
//! input is rejected instead, so every admitted constant is exact. The
//! encodings PostgreSQL 17 reads as +-infinity are rejected too.
use super::{sql_trim, MICROS_PER_DAY, MICROS_PER_SECOND};
use cugeo_geometry_plan::CalendarInterval;

const SYNTAX: &str =
    "interval input must be quantities such as '1 month', '2 hours' or '1 day 02:00:00'";
const RANGE: &str = "interval is out of range";

/// A unit: where its quantity lands and its field bit.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Unit {
    /// Microseconds per unit.
    Time(i64, u16),
    /// Days per unit (a day or a week).
    Days(i32, u16),
    /// A month (fractions spill to days).
    Month,
    /// Years per unit (fractions must be whole months).
    Years(i32, u16),
}

const MICROSECOND: u16 = 1;
const MILLISECOND: u16 = 1 << 1;
const SECOND: u16 = 1 << 2;
const MINUTE: u16 = 1 << 3;
const HOUR: u16 = 1 << 4;
const DAY: u16 = 1 << 5;
const WEEK: u16 = 1 << 6;
const MONTH: u16 = 1 << 7;
const YEAR: u16 = 1 << 8;
const DECADE: u16 = 1 << 9;
const CENTURY: u16 = 1 << 10;
const MILLENNIUM: u16 = 1 << 11;
const ALL_SECONDS: u16 = SECOND | MILLISECOND | MICROSECOND;
const CLOCK: u16 = HOUR | MINUTE | ALL_SECONDS;

const SECONDS: Unit = Unit::Time(MICROS_PER_SECOND as i64, SECOND);
const HOURS: Unit = Unit::Time(3600 * MICROS_PER_SECOND as i64, HOUR);
const DAYS: Unit = Unit::Days(1, DAY);

/// What a quantity read next (leftwards) counts.
#[derive(Clone, Copy)]
enum Pending {
    /// Seconds: nothing to its right says otherwise.
    Default,
    /// A trailing `ago`: a quantity needs a unit.
    Ago,
    Unit(Unit),
}

/// PostgreSQL's `pg_itm_in`: years and months apart until the end.
#[derive(Default)]
struct Fields {
    micros: i64,
    days: i32,
    months: i32,
    years: i32,
}

/// PostgreSQL `interval` input (see the module comment).
pub(in crate::frontend) fn interval_constant(text: &str) -> Result<CalendarInterval, &'static str> {
    let mut tokens: Vec<&str> = sql_trim(text).split_ascii_whitespace().collect();
    if tokens.first() == Some(&"@") {
        tokens.remove(0);
    }
    let ago = tokens
        .last()
        .is_some_and(|token| token.eq_ignore_ascii_case("ago"));
    if ago {
        tokens.pop();
    }
    if tokens.is_empty() {
        return Err(SYNTAX);
    }
    let mut fields = Fields::default();
    let mut pending = if ago { Pending::Ago } else { Pending::Default };
    let mut seen = 0u16;
    for token in tokens.iter().rev() {
        if let Some(unit) = unit(token) {
            pending = Pending::Unit(unit);
            continue;
        }
        // A sign must precede a digit ("-.5" is not a quantity).
        let (negative, unsigned) = match token.as_bytes() {
            [b'-', b'0'..=b'9', ..] => (true, &token[1..]),
            [b'+', b'0'..=b'9', ..] => (false, &token[1..]),
            [b'-' | b'+', ..] => return Err(SYNTAX),
            _ => (false, *token),
        };
        let field = if unsigned.contains(':') {
            let micros = i64::try_from(clock(unsigned).ok_or(SYNTAX)?).map_err(|_| RANGE)?;
            fields.micros = if negative { -micros } else { micros };
            pending = Pending::Unit(DAYS);
            CLOCK
        } else {
            let unit = match pending {
                Pending::Default => SECONDS,
                Pending::Ago => return Err(SYNTAX),
                Pending::Unit(unit) => unit,
            };
            if unit == HOURS {
                pending = Pending::Unit(DAYS);
            }
            let (whole, fraction, denominator) = quantity(unsigned).ok_or(SYNTAX)?;
            let sign = if negative { -1 } else { 1 };
            fields.add(sign * whole, sign * fraction, denominator, unit)?
        };
        if seen & field != 0 {
            return Err("an interval unit appears twice");
        }
        seen |= field;
    }
    fields.finish(ago)
}

/// An interval as a Duration value's microseconds (a day is 24 hours).
/// A Duration has no months: a calendar interval is rejected.
pub(in crate::frontend) fn duration_micros(value: CalendarInterval) -> Result<i64, &'static str> {
    if value.months != 0 {
        return Err("calendar intervals (months and longer) have no exact duration");
    }
    i64::try_from(i128::from(value.days) * MICROS_PER_DAY + i128::from(value.micros))
        .map_err(|_| RANGE)
}

impl Fields {
    /// Adds `whole + fraction / denominator` units (both parts carry the
    /// sign) with PostgreSQL's range checks, spilling the fraction
    /// (truncating toward zero into the next field); returns the unit's
    /// field bits.
    fn add(
        &mut self,
        whole: i128,
        fraction: i128,
        denominator: i128,
        unit: Unit,
    ) -> Result<u16, &'static str> {
        let int32 = |value: i128| i32::try_from(value).map_err(|_| RANGE);
        let int64 = |value: i128| i64::try_from(value).map_err(|_| RANGE);
        // `numerator / denominator` days as whole microseconds.
        let spill_micros = |micros: &mut i64, numerator: i128| -> Result<(), &'static str> {
            let scaled = numerator * MICROS_PER_DAY;
            if scaled % denominator != 0 {
                return Err("interval input is not a whole number of microseconds");
            }
            *micros = micros
                .checked_add(int64(scaled / denominator)?)
                .ok_or(RANGE)?;
            Ok(())
        };
        // `numerator / denominator` days: whole days, then microseconds.
        let spill_days = |fields: &mut Fields, numerator: i128| -> Result<(), &'static str> {
            let days = int32(numerator / denominator)?;
            fields.days = fields.days.checked_add(days).ok_or(RANGE)?;
            spill_micros(&mut fields.micros, numerator % denominator)
        };
        let whole64 = int64(whole)?;
        Ok(match unit {
            Unit::Time(scale, field) => {
                let micros = whole64.checked_mul(scale).ok_or(RANGE)?;
                self.micros = self.micros.checked_add(micros).ok_or(RANGE)?;
                let scaled = fraction * i128::from(scale);
                if scaled % denominator != 0 {
                    return Err("interval input is not a whole number of microseconds");
                }
                self.micros = self
                    .micros
                    .checked_add(int64(scaled / denominator)?)
                    .ok_or(RANGE)?;
                if field == SECOND && fraction != 0 {
                    ALL_SECONDS
                } else {
                    field
                }
            }
            Unit::Days(scale, field) => {
                let days = int32(whole)?.checked_mul(scale).ok_or(RANGE)?;
                self.days = self.days.checked_add(days).ok_or(RANGE)?;
                spill_days(self, fraction * i128::from(scale))?;
                field
            }
            Unit::Month => {
                self.months = self.months.checked_add(int32(whole)?).ok_or(RANGE)?;
                spill_days(self, fraction * 30)?;
                MONTH
            }
            Unit::Years(scale, field) => {
                let years = int32(whole)?.checked_mul(scale).ok_or(RANGE)?;
                self.years = self.years.checked_add(years).ok_or(RANGE)?;
                let months = fraction * i128::from(scale) * 12;
                if months % denominator != 0 {
                    return Err(
                        "a fraction of a year, decade, century or millennium must be whole months",
                    );
                }
                self.months = self
                    .months
                    .checked_add(int32(months / denominator)?)
                    .ok_or(RANGE)?;
                field
            }
        })
    }

    /// `ago` negates every field (none may be at its minimum); the years
    /// and months then make one int32 of months.
    fn finish(self, ago: bool) -> Result<CalendarInterval, &'static str> {
        let Fields {
            mut micros,
            mut days,
            mut months,
            mut years,
        } = self;
        if ago {
            micros = micros.checked_neg().ok_or(RANGE)?;
            days = days.checked_neg().ok_or(RANGE)?;
            months = months.checked_neg().ok_or(RANGE)?;
            years = years.checked_neg().ok_or(RANGE)?;
        }
        let months = i32::try_from(i64::from(years) * 12 + i64::from(months)).map_err(|_| RANGE)?;
        // PostgreSQL 17 reads these two encodings as +-infinity.
        let infinite = (months == i32::MAX && days == i32::MAX && micros == i64::MAX)
            || (months == i32::MIN && days == i32::MIN && micros == i64::MIN);
        if infinite {
            return Err("infinite intervals are not admitted");
        }
        Ok(CalendarInterval {
            months,
            days,
            micros,
        })
    }
}

fn unit(unit: &str) -> Option<Unit> {
    let time = |micros: i64, field| Unit::Time(micros, field);
    let second = MICROS_PER_SECOND as i64;
    Some(match unit.to_ascii_lowercase().as_str() {
        "microsecond" | "microseconds" | "us" | "usec" | "usecs" => time(1, MICROSECOND),
        "millisecond" | "milliseconds" | "ms" | "msec" | "msecs" => time(1000, MILLISECOND),
        "second" | "seconds" | "s" | "sec" | "secs" => SECONDS,
        "minute" | "minutes" | "m" | "min" | "mins" => time(60 * second, MINUTE),
        "hour" | "hours" | "h" | "hr" | "hrs" => HOURS,
        "day" | "days" | "d" => DAYS,
        "week" | "weeks" | "w" => Unit::Days(7, WEEK),
        "month" | "months" | "mon" | "mons" => Unit::Month,
        "year" | "years" | "y" | "yr" | "yrs" => Unit::Years(1, YEAR),
        "decade" | "decades" | "dec" | "decs" => Unit::Years(10, DECADE),
        "century" | "centuries" | "c" | "cent" => Unit::Years(100, CENTURY),
        "millennium" | "millennia" | "mil" | "mils" => Unit::Years(1000, MILLENNIUM),
        _ => return None,
    })
}

/// `digits[.digits]` as `(whole, fraction, 10^fraction digits)`.
fn quantity(text: &str) -> Option<(i128, i128, i128)> {
    let (whole, fraction) = text.split_once('.').unwrap_or((text, ""));
    if whole.len() + fraction.len() == 0
        || whole.len() > 19
        || fraction.len() > 18
        || !whole
            .bytes()
            .chain(fraction.bytes())
            .all(|byte| byte.is_ascii_digit())
    {
        return None;
    }
    let denominator = 10i128.pow(fraction.len() as u32);
    let parse = |digits: &str| {
        if digits.is_empty() {
            Some(0)
        } else {
            digits.parse().ok()
        }
    };
    Some((parse(whole)?, parse(fraction)?, denominator))
}

/// An interval's `HH:MM[:SS[.ffffff]]` as microseconds, with minutes and
/// seconds below 60.
fn clock(text: &str) -> Option<i128> {
    let mut parts = text.split(':');
    let hours = parts.next()?;
    let minutes = parts.next()?;
    let seconds = parts.next().unwrap_or("0");
    if parts.next().is_some() {
        return None;
    }
    let (whole, fraction) = seconds.split_once('.').unwrap_or((seconds, ""));
    let number = |text: &str, maximum: i128| -> Option<i128> {
        (!text.is_empty() && text.len() <= 2 && text.bytes().all(|byte| byte.is_ascii_digit()))
            .then(|| text.parse().expect("ASCII digits"))
            .filter(|value| *value <= maximum)
    };
    let hours = number(hours, i128::MAX)?;
    let minutes = number(minutes, 59)?;
    let seconds = number(whole, 59)?;
    if fraction.len() > 6 || !fraction.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let fraction = format!("{fraction:0<6}").parse::<i128>().ok()?;
    Some(((hours * 60 + minutes) * 60 + seconds) * MICROS_PER_SECOND + fraction)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn interval(months: i32, days: i32, micros: i64) -> CalendarInterval {
        CalendarInterval {
            months,
            days,
            micros,
        }
    }

    #[test]
    fn day_time_quantities() {
        let hour = 3_600_000_000;
        let i = interval_constant;
        assert_eq!(i("2 hours"), Ok(interval(0, 0, 2 * hour)));
        assert_eq!(i("@ 1.5 hours ago"), Ok(interval(0, 0, -3 * hour / 2)));
        assert_eq!(i("1 day 02:00:00"), Ok(interval(0, 1, 2 * hour)));
        assert_eq!(i("90 minutes"), Ok(interval(0, 0, 3 * hour / 2)));
        assert_eq!(i("1 day -1 hour"), Ok(interval(0, 1, -hour)));
        assert_eq!(i("00:00:00.5"), Ok(interval(0, 0, 500_000)));
        assert_eq!(i("5"), Ok(interval(0, 0, 5_000_000)));
        assert_eq!(i("1.5 days"), Ok(interval(0, 1, 12 * hour)));
        assert_eq!(i("-1.5 weeks"), Ok(interval(0, -10, -12 * hour)));
        assert_eq!(i("3 01:00"), Ok(interval(0, 3, hour)));
    }

    #[test]
    fn calendar_quantities() {
        let hour = 3_600_000_000;
        let i = interval_constant;
        assert_eq!(i("1 month"), Ok(interval(1, 0, 0)));
        assert_eq!(i("1 mon"), Ok(interval(1, 0, 0)));
        assert_eq!(i("2 years"), Ok(interval(24, 0, 0)));
        assert_eq!(i("1.5 years"), Ok(interval(18, 0, 0)));
        assert_eq!(
            i("1 year 2 mons 3 days 04:05:06"),
            Ok(interval(14, 3, 4 * hour + 306_000_000))
        );
        assert_eq!(i("1.5 months"), Ok(interval(1, 15, 0)));
        assert_eq!(i("0.01 months"), Ok(interval(0, 0, 25_920_000_000)));
        assert_eq!(i("-1.5 months"), Ok(interval(-1, -15, 0)));
        assert_eq!(i("1 month ago"), Ok(interval(-1, 0, 0)));
        assert_eq!(i("1 month -40 days"), Ok(interval(1, -40, 0)));
        assert_eq!(
            i("1 decade 1 century 1 millennium"),
            Ok(interval(13_320, 0, 0))
        );
        assert_eq!(i("178956970 years 7 months"), Ok(interval(i32::MAX, 0, 0)));
    }

    #[test]
    fn durations_have_no_months() {
        let hour = 3_600_000_000;
        let d = |text| interval_constant(text).and_then(duration_micros);
        assert_eq!(d("1 day 02:00:00"), Ok(26 * hour));
        assert_eq!(d("1 day -1 hour"), Ok(23 * hour));
        assert!(d("1 month").is_err());
        assert!(d("2 years").is_err());
        assert!(d("106751992 days").is_err());
    }

    /// Values PostgreSQL 17 reads from inputs whose meaning depends on
    /// its right-to-left field order.
    #[test]
    fn right_to_left_fields() {
        let hour = 3_600_000_000;
        let i = interval_constant;
        // A clock replaces the microseconds a fraction after it spilled.
        assert_eq!(i("-01:00 1.5 days"), Ok(interval(0, 1, -hour)));
        assert_eq!(i("1.5 days -01:00"), Ok(interval(0, 1, 11 * hour)));
        assert_eq!(i("02:45 .4 days"), Ok(interval(0, 0, 11 * hour / 4)));
        // A quantity before an hour quantity or a clock counts days.
        assert_eq!(i("1 -2 hours"), Ok(interval(0, 1, -2 * hour)));
        assert_eq!(i("1 +02:00"), Ok(interval(0, 1, 2 * hour)));
        assert_eq!(i("1 day 5"), Ok(interval(0, 1, 5_000_000)));
        // Years and months are separate until the end.
        assert_eq!(
            i("178956971 years -13 months"),
            Ok(interval(2_147_483_639, 0, 0))
        );
        assert_eq!(i("1 s 1 ms"), Ok(interval(0, 0, 1_001_000)));
        assert_eq!(i("1 week 1 day"), Ok(interval(0, 8, 0)));
    }

    #[test]
    fn rejected_input() {
        for bad in [
            "1 fortnight",
            "0.0000001 seconds",
            "1.01 years",
            "178956971 years",
            "2147483648 days",
            "",
            "ago",
            "P1M",
            "1-2",
            "infinity",
            // A unit (or the clock's hours to microseconds) twice.
            "1 day 1 day",
            "1 mons 1 mon",
            "1 week -0.5 weeks",
            "1 02:00 3 days",
            "02:00 1 hour",
            "02:00 1",
            "1 second 1.5",
            "1.5 s 1 ms",
            "1 2",
            // A quantity before "ago" needs a unit.
            "1 ago",
            // A sign before a fraction point.
            "-.5 days",
            "+.5 hours",
            // PostgreSQL's per-field ranges, checked right to left.
            "2147483648 days -1 week",
            "-1 hour 9223372036854775807 us 1 min",
            "-2147483648 months ago",
            // PostgreSQL 17 reads these as +-infinity.
            "178956970 years 7 months 2147483647 days 2562047788 hours 54.775807 seconds",
            "-178956970 years -8 months -2147483648 days -2562047788 hours -54.775808 seconds",
        ] {
            assert!(interval_constant(bad).is_err(), "{bad}");
        }
    }
}

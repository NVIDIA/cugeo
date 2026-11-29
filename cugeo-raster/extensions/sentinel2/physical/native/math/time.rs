// SPDX-FileCopyrightText: Copyright 2002-2022 CS GROUP
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use super::{error, ErrorKind, Result};

#[derive(Clone, Copy, Debug, PartialEq)]
/// Integer TAI seconds from J2000.0 TAI and fractional seconds in [0, 1).
/// Arithmetic requires finite shifts and representable integer seconds.
pub struct Date {
    pub epoch: i64,
    pub offset: f64,
}
#[derive(Clone, Copy, Debug)]
pub enum TimeScale {
    Gps,
    Utc,
}

impl Date {
    pub fn shifted_by(self, dt: f64) -> Self {
        let total = self.offset + dt;
        let a_prime = total - dt;
        let residual = (self.offset - a_prime) + (dt - (total - a_prime));
        normalize(self.epoch, total, residual)
    }
    pub fn duration_from(self, other: Self) -> f64 {
        (self.epoch - other.epoch) as f64 + (self.offset - other.offset)
    }
    pub fn relative_to(self, epoch: i64) -> f64 {
        (self.epoch - epoch) as f64 + self.offset
    }
}
fn normalize(epoch: i64, total: f64, residual: f64) -> Date {
    let whole = total.floor();
    let regular = (total - whole) + residual;
    if regular < 0.0 {
        Date {
            epoch: epoch + whole as i64 - 1,
            offset: 1.0 + regular,
        }
    } else if regular >= 1.0 {
        Date {
            epoch: epoch + whole as i64 + 1,
            offset: regular - 1.0,
        }
    } else {
        Date {
            epoch: epoch + whole as i64,
            offset: regular,
        }
    }
}

#[link(name = "erfa", kind = "static")]
extern "C" {
    fn eraDat(iy: i32, im: i32, id: i32, fd: f64, deltat: *mut f64) -> i32;
}

fn parts(text: &str) -> Result<(i32, i32, i32, i32, i32, f64)> {
    let text = text.trim().strip_suffix('Z').unwrap_or(text.trim());
    let invalid = || {
        error(
            ErrorKind::InvalidInput,
            format!("unsupported timestamp {text:?}"),
        )
    };
    let (ymd, hms) = text.split_once('T').ok_or_else(invalid)?;
    if ymd.len() != 10 || !ymd.is_ascii() || &ymd[4..5] != "-" || &ymd[7..8] != "-" {
        return Err(invalid());
    }
    if !ymd[..4]
        .bytes()
        .chain(ymd[5..7].bytes())
        .chain(ymd[8..].bytes())
        .all(|b| b.is_ascii_digit())
        || !hms.is_ascii()
    {
        return Err(invalid());
    }
    let y = ymd[..4].parse::<i32>().map_err(|_| invalid())?;
    let m = ymd[5..7].parse::<i32>().map_err(|_| invalid())?;
    let d = ymd[8..].parse::<i32>().map_err(|_| invalid())?;
    let bytes = hms.as_bytes();
    if bytes.len() < 4 || !bytes[..2].iter().all(u8::is_ascii_digit) {
        return Err(invalid());
    }
    let h = hms[..2].parse::<i32>().map_err(|_| invalid())?;
    let mut cursor = 2;
    if bytes.get(cursor) == Some(&b':') {
        cursor += 1;
    }
    if bytes.len() < cursor + 2 || !bytes[cursor..cursor + 2].iter().all(u8::is_ascii_digit) {
        return Err(invalid());
    }
    let mi = hms[cursor..cursor + 2]
        .parse::<i32>()
        .map_err(|_| invalid())?;
    cursor += 2;
    if bytes.get(cursor) == Some(&b':') {
        cursor += 1;
    }
    let s = if cursor == bytes.len() {
        0.0
    } else {
        if bytes.len() < cursor + 2 || !bytes[cursor..cursor + 2].iter().all(u8::is_ascii_digit) {
            return Err(invalid());
        }
        let end = cursor + 2;
        if bytes.len() > end
            && (!(bytes[end] == b'.' || bytes[end] == b',')
                || bytes.len() == end + 1
                || !bytes[end + 1..].iter().all(u8::is_ascii_digit))
        {
            return Err(invalid());
        }
        hms[cursor..]
            .replace(',', ".")
            .parse::<f64>()
            .map_err(|_| invalid())?
    };
    let leap = y % 4 == 0 && (y % 100 != 0 || y % 400 == 0);
    let days = [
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
    if !(1..=9999).contains(&y)
        || !(1..=12).contains(&m)
        || d < 1
        || d > days[(m - 1) as usize]
        || !(0..24).contains(&h)
        || !(0..60).contains(&mi)
        || !(0.0..60.0).contains(&s)
    {
        return Err(invalid());
    }
    Ok((y, m, d, h, mi, s))
}
fn ordinal(y: i32, m: i32, d: i32) -> i64 {
    let previous = (y - 1) as i64;
    let days_before = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];
    let leap = y % 4 == 0 && (y % 100 != 0 || y % 400 == 0);
    previous * 365 + previous / 4 - previous / 100
        + previous / 400
        + days_before[(m - 1) as usize]
        + d as i64
        + if leap && m > 2 { 1 } else { 0 }
}
pub fn utc_offset_of(text: &str) -> Result<f64> {
    let (y, m, d, h, mi, s) = parts(text)?;
    let mut delta = 0.0;
    let status = unsafe {
        eraDat(
            y,
            m,
            d,
            (h as f64 * 3600.0 + mi as f64 * 60.0 + s) / 86400.0,
            &mut delta,
        )
    };
    if status < 0 {
        Err(error(
            ErrorKind::InvalidInput,
            "invalid UTC date for ERFA leap table",
        ))
    } else if status > 0 {
        Err(error(
            ErrorKind::UnsupportedMeaning,
            "date exceeds the ERFA leap-table envelope",
        ))
    } else {
        Ok(delta)
    }
}
pub fn parse_date(text: &str, scale: TimeScale) -> Result<Date> {
    let (y, m, d, h, mi, s) = parts(text)?;
    let day = ordinal(y, m, d) - ordinal(2000, 1, 1);
    let epoch = 60 * ((day * 24 + h as i64) * 60 + mi as i64 - 720);
    let delta = match scale {
        TimeScale::Gps => 19.0,
        TimeScale::Utc => utc_offset_of(text)?,
    };
    let total = s + delta;
    let a_prime = total - delta;
    let residual = (s - a_prime) + (delta - (total - a_prime));
    Ok(normalize(epoch, total, residual))
}
pub fn tt_jd(epoch: i64, seconds: f64) -> (f64, f64) {
    (
        2451545.0 + epoch.div_euclid(86400) as f64,
        (epoch.rem_euclid(86400) as f64 + seconds + 32.184) / 86400.0,
    )
}

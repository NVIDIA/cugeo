// SPDX-FileCopyrightText: Copyright 2024-2025, CS GROUP, https://www.cs-soprasteria.com/
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{Error, Result};

#[derive(Clone)]
pub struct Labels {
    pub step: f64,
    pub columns: Vec<f64>,
    pub lines: Vec<f64>,
}
fn labels(limit: f64, step: f64) -> Result<Vec<f64>> {
    let mut value = 0.5 - step / 2.0;
    let estimated = ((limit - value) / step).floor() + 3.0;
    if !estimated.is_finite() || estimated < 0.0 || estimated > isize::MAX as f64 / 8.0 {
        return Err(Error::new(3, "lattice extent exceeds host resources"));
    }
    let mut values = Vec::new();
    values
        .try_reserve(estimated as usize)
        .map_err(|_| Error::new(3, "lattice allocation"))?;
    while values.is_empty() || value <= limit {
        values.push(value);
        let next = value + step;
        if next == value || !next.is_finite() {
            return Err(Error::invalid("non-progressing lattice"));
        }
        value = next;
    }
    Ok(values)
}
impl Labels {
    pub fn build(step: f64, start: i64, rows: i64, columns: i64) -> Result<Self> {
        if !step.is_finite() || step <= 0.0 || start < 0 || rows <= 0 || columns <= 0 {
            return Err(Error::invalid("invalid direct-location lattice extent"));
        }
        let end = start
            .checked_add(rows)
            .ok_or_else(|| Error::invalid("lattice extent overflow"))?;
        let columns = labels(columns as f64, step)?;
        let mut lines = labels(end as f64, step)?;
        let required = ((end as f64 + step / 2.0) / step).floor() as usize;
        if required >= lines.len() {
            let last = *lines.last().unwrap();
            let count = required
                .checked_add(1)
                .and_then(|n| n.checked_sub(lines.len()))
                .ok_or_else(|| Error::invalid("lattice size overflow"))?;
            lines
                .try_reserve(count)
                .map_err(|_| Error::new(3, "lattice allocation"))?;
            for i in 1..=count {
                lines.push(last + step * i as f64);
            }
        }
        Ok(Self {
            step,
            columns,
            lines,
        })
    }
    pub fn row(&self, line: i64) -> usize {
        ((line as f64 + self.step / 2.0) * 1.0 / self.step).floor() as usize
    }
    pub fn rows(&self, first: i64, count: i64) -> Result<(usize, usize)> {
        let end = first
            .checked_add(count)
            .ok_or_else(|| Error::invalid("granule extent overflow"))?;
        let (start, stop) = (self.row(first), self.row(end));
        if stop >= self.lines.len() {
            return Err(Error::invalid("granule exceeds direct-location lattice"));
        }
        Ok((start, stop))
    }
    pub fn pixels(&self) -> Vec<f64> {
        self.columns
            .iter()
            .map(|v| v + (self.step / 2.0 - 0.5))
            .collect()
    }
    pub fn sensor_lines(&self, first: usize, last: usize) -> Vec<f64> {
        self.lines[first..=last]
            .iter()
            .map(|v| v + (self.step / 2.0 + 0.5))
            .collect()
    }
}

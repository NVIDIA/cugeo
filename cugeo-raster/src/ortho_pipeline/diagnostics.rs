// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::io::host_memory::{retain, HostAdmission};
use crate::tiff::writer_session::{writer_path, writer_vec, GuardedString, WriterVec};

struct DiagnosticRecord<T> {
    value: T,
    lease: Option<crate::MemoryAdmissionLease>,
}

struct FileDiagnostics {
    admission: HostAdmission,
    _fixed: Option<crate::MemoryAdmissionLease>,
    retained: Option<crate::MemoryAdmissionLease>,
    refused: std::cell::Cell<bool>,
}

impl FileDiagnostics {
    fn new(
        controller: &crate::mapped_file::FileController,
        live: usize,
        fixed: usize,
    ) -> Result<Self> {
        let (fixed, admission) =
            controller.prepare_diagnostics(live, fixed, |lease, _| Ok(lease))?;
        Ok(Self {
            admission,
            _fixed: fixed,
            retained: None,
            refused: std::cell::Cell::new(false),
        })
    }
    fn info(&self) -> Result<crate::io::HostMemoryInfo> {
        self.admission.info()
    }

    fn record<T>(
        &self,
        live: usize,
        build: impl FnOnce(&mut Option<crate::MemoryAdmissionLease>) -> Result<T>,
    ) -> Result<DiagnosticRecord<T>> {
        let result = (|| {
            let _scope = self.admission.enter_with_input(live)?;
            let mut lease = None;
            let value = build(&mut lease)?;
            Ok(DiagnosticRecord { value, lease })
        })();
        if result.is_err() {
            self.refused.set(true);
        }
        result
    }

    fn keep<T>(&mut self, record: DiagnosticRecord<T>) -> Result<T> {
        retain(&mut self.retained, record.lease)?;
        Ok(record.value)
    }
}

fn diagnostic_text(
    parts: &[&str],
    leases: &mut Option<crate::MemoryAdmissionLease>,
) -> Result<String> {
    let bytes = parts.iter().try_fold(0, |bytes, part| {
        crate::io::host_memory::add(bytes, part.len())
    })?;
    let mut value = writer_vec(bytes)?;
    for part in parts {
        value.extend_from_slice(part.as_bytes())?;
    }
    let (text, lease) = GuardedString::from_bytes(value)?.into_parts();
    retain(leases, lease)?;
    Ok(text)
}

fn diagnostic_path(
    path: &Path,
    leases: &mut Option<crate::MemoryAdmissionLease>,
) -> Result<PathBuf> {
    let (path, lease) = writer_path(path)?;
    retain(leases, lease)?;
    Ok(path)
}

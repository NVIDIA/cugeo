// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[macro_use]
mod memory;
mod calibration;
mod inputs;
#[path = "../interface.rs"]
mod interface;
mod math;
mod metadata;
mod product;

use interface::{Api, GridRequest, MemoryInfo, PreparedView, INTERFACE};
use memory::{Account, Buffer as Vec};
#[cfg(feature = "cuda")]
extern "C" {
    fn cugeo_sentinel2_physical_direct(
        parameters: *const interface::DeviceGrid,
        stream: usize,
    ) -> i32;
    fn cugeo_sentinel2_physical_layout(values: *mut usize, capacity: usize) -> u32;
    fn cugeo_sentinel2_physical_prepare_device() -> i32;
}
use serde_json::Value;
use std::{
    ffi::{c_char, c_void},
    path::Path,
    ptr, slice,
    sync::Arc,
};

#[derive(Debug)]
pub struct Error {
    pub kind: u32,
    pub detail: String,
}
pub type Result<T> = std::result::Result<T, Error>;
impl Error {
    pub fn new(kind: u32, detail: impl Into<String>) -> Self {
        Self {
            kind,
            detail: detail.into(),
        }
    }
    pub fn invalid(detail: impl Into<String>) -> Self {
        Self::new(1, detail)
    }
}
impl From<math::MathError> for Error {
    fn from(e: math::MathError) -> Self {
        Self::new(
            match e.kind {
                math::ErrorKind::UnsupportedMeaning => 2,
                _ => 1,
            },
            e.detail,
        )
    }
}

struct Model {
    account: Arc<Account>,
    input_bytes: usize,
    _storage: memory::Lease,
    product: product::Product,
    host: math::HostModel,
    calibration: math::Gipp,
    report: Vec<u8>,
}
struct GridPreparation {
    account: Arc<Account>,
    _storage: memory::Lease,
    rows: Vec<math::Row>,
    raw: Vec<math::Vec3>,
}

fn text<'a>(value: &'a Value, name: &str) -> Result<&'a str> {
    value
        .get(name)
        .and_then(Value::as_str)
        .ok_or_else(|| Error::invalid(format!("missing string: {name}")))
}

macro_rules! report_object {
    ($($key:literal:$value:expr),+ $(,)?) => {{
        let mut output=Vec::new();
        output.push(b'{');
        $(serde_json::to_writer(&mut output,$key).map_err(|e|Error::invalid(e.to_string()))?;
          output.push(b':');
          serde_json::to_writer(&mut output,&$value).map_err(|e|Error::invalid(e.to_string()))?;
          output.push(b',');)+
        output.pop(); output.push(b'}'); output
    }};
}

impl Model {
    fn prepare(value: Value, account: Arc<Account>, input_bytes: usize) -> Result<Self> {
        let settings = value
            .as_object()
            .ok_or_else(|| Error::invalid("physical settings must be an object"))?;
        if settings.keys().any(|key| {
            !matches!(
                key.as_str(),
                "product" | "datastrip" | "calibration" | "dem" | "geoid" | "memory_budget_bytes"
            )
        }) {
            return Err(Error::invalid("unknown physical setting"));
        }
        if value.get("memory_budget_bytes").and_then(Value::as_u64)
            != Some(account.info(0).limit_bytes as u64)
        {
            return Err(Error::invalid(
                "configuration/native memory budget mismatch",
            ));
        }
        let storage = memory::reserve(std::mem::size_of::<Self>());
        let product = product::Product::open(
            Path::new(text(&value, "product")?),
            value
                .get("datastrip")
                .and_then(Value::as_str)
                .map(Path::new),
        )?;
        let doc = inputs::read(&product.datastrip, 1)?;
        let root = doc.root();
        if !matches!(
            root.get("spacecraft")?.text()?,
            "Sentinel-2B" | "Sentinel-2C"
        ) || root.get("processing_baseline")?.text()? != "05.13"
            || root.get("datatake_type")?.text()? != "INS-NOBS"
            || !root
                .get("image_refining_flag")?
                .text()?
                .eq_ignore_ascii_case("REFINED")
        {
            return Err(Error::new(
                2,
                "physical preparation requires S2B/S2C PB05.13 refined INS-NOBS metadata",
            ));
        }
        if product.granules.is_empty() {
            return Err(Error::invalid("no physical granules"));
        }
        let detectors: memory::Map<_, ()> = product
            .granules
            .iter()
            .map(|g| (g.detector.as_str(), ()))
            .collect();
        for detector in detectors.keys() {
            product.selected(detector, root)?;
        }
        let bands = inputs::BAND_NAMES
            .into_iter()
            .map(inputs::band)
            .collect::<Result<Vec<_>>>()?;
        let (calibration, resources) =
            calibration::load(Path::new(text(&value, "calibration")?), root, &bands)?;
        let host = math::HostModel::build(inputs::datastrip(root)?, true)?;
        let coverage = host.coverage();
        let resource_paths: Vec<_> = resources.iter().map(|p| p.as_path()).collect();
        let mut report = report_object! {"kind":"sentinel2_physical", "spacecraft":root.get("spacecraft")?.text()?,
        "datastrip_id":root.get("datastrip_id")?.text()?, "processing_baseline":"05.13", "refining":true,
        "sensing_start_utc":root.get("sensing_start")?.text()?, "sensing_stop_utc":root.get("sensing_stop")?.text()?,
        "state_time_scale":"GPS", "internal_time_scale":"split TAI", "frame":"EME2000/terrestrial IERS2010 simple-EOP",
        "absolute_realization":Value::Null, "coordinate_epoch":Value::Null,
        "ellipsoid":"WGS84", "horizontal_crs":"EPSG:4326", "height_units":"metre",
        "erfa":"2.0.1", "eop_profile":"11 UTC-midnight metadata entries; zero LOD/nutation offsets",
        "ut1_minus_utc":root.get("iers")?.get("ut1_minus_utc")?.real()?,
        "pole_arcseconds":[root.get("iers")?.get("pole_u_arcsec")?.real()?,root.get("iers")?.get("pole_v_arcsec")?.real()?],
        "calibration":resource_paths.as_slice(), "datastrip":product.datastrip.as_path(),
        "leap_table":"ERFA 2.0.1", "host_state_preparation":true, "qualified":false};
        report.pop();
        report.extend(b",\"granules\":[".iter().copied());
        for (index, g) in product.granules.iter().enumerate() {
            if index != 0 {
                report.push(b',');
            }
            let item = report_object! {"name":g.name.as_str(),"detector":g.detector.as_str(),
            "position":g.position,"pixel_origin":g.pixel_origin,"sizes":&*g.sizes,
            "metadata":g.metadata_path.as_path(),"datastrip_id":g.datastrip_id.as_str()};
            report.extend(item.iter().copied());
        }
        report.push(b']');
        for (name, dates) in [
            ("prepared_state_span_tai", &coverage[..2]),
            ("metadata_eop_span_tai", &coverage[2..]),
        ] {
            report.push(b',');
            serde_json::to_writer(&mut report, name).map_err(|e| Error::invalid(e.to_string()))?;
            report.extend(b":[".iter().copied());
            for (index, date) in dates.iter().enumerate() {
                if index != 0 {
                    report.push(b',');
                }
                let item = report_object! {"tai_seconds_from_j2000":date.epoch,"fractional_seconds":date.offset};
                report.extend(item.iter().copied());
            }
            report.push(b']');
        }
        report.push(b'}');
        Ok(Self {
            account,
            input_bytes,
            _storage: storage,
            product,
            host,
            calibration,
            report,
        })
    }

    fn prepare_grid(&self, request: &GridRequest) -> Result<(GridPreparation, [usize; 2])> {
        let band = inputs::band(
            inputs::BAND_NAMES
                .get(request.band as usize)
                .ok_or_else(|| Error::invalid("band index"))?,
        )?;
        let granule = self
            .product
            .granules
            .get(request.granule)
            .ok_or_else(|| Error::invalid("granule index"))?;
        let (rows, columns) = granule.size(band.resolution as i64)?;
        let origin = granule.first_line(band.resolution as i64)? as f64;
        if rows <= 0
            || columns <= 0
            || request.width == 0
            || request.height == 0
            || request.width.checked_mul(request.height).is_none()
            || request
                .offsets
                .iter()
                .chain(&request.steps)
                .any(|v| !v.is_finite())
            || request.steps.contains(&0.0)
        {
            return Err(Error::invalid("invalid direct lattice"));
        }
        let sensor = self
            .host
            .sensor(&self.calibration, &band, &granule.detector)?;
        let lines: Vec<_> = (0..request.height)
            .map(|r| origin + request.offsets[1] + (r as f64 + 0.5) * request.steps[1] + 0.5)
            .collect();
        let rows = self.host.rows(&sensor, &lines)?;
        Ok((
            GridPreparation {
                account: self.account.clone(),
                _storage: memory::reserve(std::mem::size_of::<GridPreparation>()),
                rows,
                raw: sensor.raw().iter().copied().collect(),
            },
            [
                granule.size(band.resolution as i64)?.0 as usize,
                columns as usize,
            ],
        ))
    }
}

unsafe fn diagnostic(buffer: *mut c_char, capacity: usize, message: &str) {
    if !buffer.is_null() && capacity != 0 {
        let n = message.len().min(capacity - 1);
        unsafe {
            ptr::copy_nonoverlapping(message.as_ptr(), buffer.cast(), n);
            buffer.add(n).write(0);
        }
    }
}
fn boundary(error: *mut c_char, capacity: usize, call: impl FnOnce() -> Result<()>) -> u32 {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(call)) {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => {
            unsafe {
                diagnostic(error, capacity, &e.detail);
            }
            e.kind
        }
        Err(e) => {
            if e.is::<memory::Refusal>() {
                unsafe {
                    diagnostic(
                        error,
                        capacity,
                        "physical known native storage exceeds memory budget",
                    );
                }
                return 8;
            }
            unsafe {
                diagnostic(error, capacity, "physical native panic");
            }
            6
        }
    }
}
unsafe extern "C" fn prepare(
    bytes: *const u8,
    length: usize,
    budget: usize,
    output: *mut *mut c_void,
    error: *mut c_char,
    capacity: usize,
) -> u32 {
    if output.is_null() {
        return 1;
    }
    unsafe {
        output.write(ptr::null_mut());
    }
    boundary(error, capacity, || {
        if bytes.is_null() || length > isize::MAX as usize {
            return Err(Error::invalid("configuration extent"));
        }
        let account = Account::new(budget)?;
        memory::scope(&account, 0, || {
            // The caller's immutable bytes remain external. Admission precedes
            // the owned configuration copy and parser/resource access.
            let input: Vec<u8> = unsafe { slice::from_raw_parts(bytes, length) }
                .iter()
                .copied()
                .collect();
            let value =
                serde_json::from_slice(&input).map_err(|e| Error::invalid(e.to_string()))?;
            let model = Model::prepare(value, account.clone(), length)?;
            unsafe {
                output.write(Box::into_raw(Box::new(model)).cast());
            }
            Ok(())
        })
    })
}
unsafe extern "C" fn close(owner: *mut c_void) {
    if !owner.is_null() {
        unsafe {
            drop(Box::from_raw(owner.cast::<Model>()));
        }
    }
}
unsafe extern "C" fn inspect(
    owner: *const c_void,
    output: *mut c_char,
    capacity: usize,
    required: *mut usize,
) -> u32 {
    boundary(ptr::null_mut(), 0, || {
        if owner.is_null() || required.is_null() {
            return Err(Error::invalid("null physical owner/output"));
        }
        let report = &unsafe { &*owner.cast::<Model>() }.report;
        unsafe {
            required.write(report.len() + 1);
        }
        if output.is_null() && capacity == 0 {
            return Ok(());
        }
        if output.is_null() || capacity <= report.len() {
            return Err(Error::new(3, "short inspection storage"));
        }
        unsafe {
            diagnostic(output, capacity, std::str::from_utf8(report).unwrap());
        }
        Ok(())
    })
}
unsafe extern "C" fn grid_prepare(
    owner: *const c_void,
    request: *const GridRequest,
    output: *mut *mut c_void,
    view: *mut PreparedView,
    error: *mut c_char,
    capacity: usize,
) -> u32 {
    if output.is_null() || view.is_null() {
        return 1;
    }
    unsafe {
        output.write(ptr::null_mut());
        view.write(PreparedView {
            rows: ptr::null(),
            raw: ptr::null(),
            raw_count: 0,
            source_shape: [0; 2],
        });
    }
    boundary(error, capacity, || {
        if owner.is_null() || request.is_null() {
            return Err(Error::invalid("null physical grid preparation"));
        }
        let model = unsafe { &*owner.cast::<Model>() };
        let request = unsafe { &*request };
        memory::scope(&model.account, request.external_bytes, || {
            let (grid, source_shape) = model.prepare_grid(request)?;
            let grid = Box::new(grid);
            unsafe {
                view.write(PreparedView {
                    rows: grid.rows.as_ptr().cast(),
                    raw: grid.raw.as_ptr().cast(),
                    raw_count: grid.raw.len(),
                    source_shape,
                });
                output.write(Box::into_raw(grid).cast());
            }
            Ok(())
        })
    })
}

unsafe extern "C" fn memory_info(
    owner: *const c_void,
    grid: *const c_void,
    output: *mut MemoryInfo,
) -> u32 {
    if owner.is_null() == grid.is_null() || output.is_null() {
        return 1;
    }
    let info = if !owner.is_null() {
        let model = unsafe { &*owner.cast::<Model>() };
        model.account.info(model.input_bytes)
    } else {
        unsafe { &*grid.cast::<GridPreparation>() }.account.info(0)
    };
    unsafe {
        output.write(info);
    }
    0
}
unsafe extern "C" fn grid_close(owner: *mut c_void) {
    if !owner.is_null() {
        unsafe {
            drop(Box::from_raw(owner.cast::<GridPreparation>()));
        }
    }
}

static API: Api = Api {
    size: std::mem::size_of::<Api>(),
    version: INTERFACE,
    prepare,
    close,
    inspect,
    grid_prepare,
    grid_close,
    memory: memory_info,
    #[cfg(feature = "cuda")]
    device_layout: Some(cugeo_sentinel2_physical_layout),
    #[cfg(not(feature = "cuda"))]
    device_layout: None,
    #[cfg(feature = "cuda")]
    device_prepare: Some(cugeo_sentinel2_physical_prepare_device),
    #[cfg(not(feature = "cuda"))]
    device_prepare: None,
    #[cfg(feature = "cuda")]
    device_enqueue: Some(cugeo_sentinel2_physical_direct),
    #[cfg(not(feature = "cuda"))]
    device_enqueue: None,
};

#[no_mangle]
pub extern "C" fn cugeo_sentinel2_physical_api(version: u32, size: usize) -> *const Api {
    if version == INTERFACE && size == std::mem::size_of::<Api>() {
        &API
    } else {
        ptr::null()
    }
}

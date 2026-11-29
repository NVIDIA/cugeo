// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

impl NvImageCodecInfo {
    pub fn inspect(path: &str, extension_path: Option<&str>) -> Result<Self> {
        Self::inspect_impl(path, extension_path, None)
    }

    pub fn inspect_region(
        path: &str,
        extension_path: Option<&str>,
        source_window: [usize; 4],
    ) -> Result<Self> {
        if source_window[2] == 0 || source_window[3] == 0 {
            return Err(Error::InvalidArgument(
                "nvImageCodec inspection region must be non-empty".into(),
            ));
        }
        Self::inspect_impl(path, extension_path, Some(source_window))
    }

    fn inspect_impl(
        path: &str,
        extension_path: Option<&str>,
        source_window: Option<[usize; 4]>,
    ) -> Result<Self> {
        let path = CString::new(path)
            .map_err(|_| Error::InvalidArgument("dataset path contains NUL".into()))?;
        let extension_path = extension_path
            .map(CString::new)
            .transpose()
            .map_err(|_| Error::InvalidArgument("extension path contains NUL".into()))?;
        let mut raw = RawInfo {
            library_version: 0,
            cudart_version: 0,
            width: 0,
            height: 0,
            planes: 0,
            channels: 0,
            sample_type: 0,
            sample_format: 0,
            precision: 0,
            codec: [0; 64],
        };
        let mut error = [0 as c_char; 512];
        let [source_x, source_y, source_width, source_height] =
            source_window.unwrap_or([0, 0, 0, 0]);
        let status = unsafe {
            cugeo_raster_nvimagecodec_probe_impl(
                path.as_ptr(),
                extension_path
                    .as_ref()
                    .map_or(std::ptr::null(), |value| value.as_ptr()),
                source_x,
                source_y,
                source_width,
                source_height,
                &mut raw,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            let detail = unsafe { CStr::from_ptr(error.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            return Err(Error::Io(if detail.is_empty() {
                format!("nvImageCodec status {status}")
            } else {
                detail
            }));
        }
        let codec = unsafe { CStr::from_ptr(raw.codec.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        Ok(Self {
            library_version: raw.library_version,
            cudart_version: raw.cudart_version,
            width: raw.width,
            height: raw.height,
            planes: raw.planes,
            channels: raw.channels,
            sample_type: raw.sample_type,
            sample_format: raw.sample_format,
            precision: raw.precision,
            codec,
        })
    }

    pub fn inspect_with_installed_extensions(path: &str) -> Result<Self> {
        Self::inspect(
            path,
            Some(concat!(
                env!("CUGEO_RASTER_NVIMAGECODEC_ROOT"),
                "/extensions"
            )),
        )
    }

    pub fn inspect_region_with_installed_extensions(
        path: &str,
        source_window: [usize; 4],
    ) -> Result<Self> {
        Self::inspect_region(
            path,
            Some(concat!(
                env!("CUGEO_RASTER_NVIMAGECODEC_ROOT"),
                "/extensions"
            )),
            source_window,
        )
    }
}

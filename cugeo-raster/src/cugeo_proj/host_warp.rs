// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

impl ReprojectPlan {
    #[allow(clippy::too_many_arguments)]
    pub fn warp_host_window(
        &self,
        coordinates: &ReprojectHostCoordinates<'_>,
        source: Option<Raster<'_>>,
        destination: RasterMut<'_>,
        source_validity: Option<&[u8]>,
        destination_validity: Option<&mut [u8]>,
        status: &mut [PixelStatus],
    ) -> Result<()> {
        self.warp_host_window_with_receipt(
            coordinates,
            source,
            destination,
            source_validity,
            destination_validity,
            status,
        )
        .map(|_| ())
    }

    /// Sample one already-materialized coordinate tile and report the direct
    /// route selected from the exact source/destination strides.
    #[allow(clippy::too_many_arguments)]
    pub fn warp_host_window_with_receipt(
        &self,
        coordinates: &ReprojectHostCoordinates<'_>,
        source: Option<Raster<'_>>,
        mut destination: RasterMut<'_>,
        source_validity: Option<&[u8]>,
        destination_validity: Option<&mut [u8]>,
        status: &mut [PixelStatus],
    ) -> Result<ComputeReceipt> {
        let total_started = Instant::now();
        if (
            destination.width,
            destination.height,
            destination.bands,
            destination.dtype,
        ) != (
            coordinates.width,
            coordinates.height,
            self.sampler.bands,
            self.sampler.dtype,
        ) || status.len() < coordinates.width * coordinates.height
        {
            return Err(Error::InvalidArgument(
                "reprojection coordinate view does not match destination/status".into(),
            ));
        }
        match (coordinates.source_window, source.as_ref()) {
            (Some(window), Some(source))
                if (source.width, source.height, source.bands, source.dtype)
                    == (
                        window.width,
                        window.height,
                        self.sampler.bands,
                        self.sampler.dtype,
                    ) => {}
            (None, None) => {}
            _ => {
                return Err(Error::InvalidArgument(
                    "reprojection source raster does not match its prepared exact window".into(),
                ))
            }
        }
        let source_layout = source.as_ref().map(exact_layout).transpose()?;
        let destination_layout = exact_mut_layout(&destination)?;
        let route = source_layout.map_or(ComputeRoute::Generic, direct_route);
        let logical_bytes = source
            .as_ref()
            .map(|source| {
                checked_logical_bytes(source.width, source.height, source.bands, source.dtype)
            })
            .transpose()?
            .unwrap_or(0);
        let output_bytes = checked_logical_bytes(
            destination.width,
            destination.height,
            destination.bands,
            destination.dtype,
        )?;
        let preparation_time_ns = elapsed_ns(total_started);
        let execution_started = Instant::now();
        crate::warp::source_map::sample_host(
            &self.sampler,
            coordinates.source_x,
            coordinates.source_y,
            |i| {
                if coordinates.coordinate_status[i] == 0 {
                    PixelStatus::Valid
                } else {
                    self.coordinate_failure(coordinates.coordinate_status[i])
                }
            },
            source.as_ref(),
            coordinates.source_window.map(|w| (w.x, w.y)),
            &mut destination,
            source_validity,
            destination_validity,
            status,
        )?;
        let execution_time_ns = elapsed_ns(execution_started);
        Ok(compute_receipt(
            source_layout,
            destination_layout,
            route,
            ComputeBackend::HostGeneric,
            logical_bytes,
            output_bytes,
            0,
            0,
            0,
            preparation_time_ns,
            None,
            Some(execution_time_ns),
            elapsed_ns(total_started),
        ))
    }

    pub fn warp_host(
        &self,
        source: Raster<'_>,
        destination: RasterMut<'_>,
        source_validity: Option<&[u8]>,
        destination_validity: Option<&mut [u8]>,
        status: &mut [PixelStatus],
        destination_origin: (usize, usize),
    ) -> Result<()> {
        self.warp_host_with_receipt(
            source,
            destination,
            source_validity,
            destination_validity,
            status,
            destination_origin,
        )
        .map(|_| ())
    }

    /// Materialize host coordinates, sample directly at the caller's strides,
    /// and return exact allocation and route accounting.
    pub fn warp_host_with_receipt(
        &self,
        source: Raster<'_>,
        mut destination: RasterMut<'_>,
        source_validity: Option<&[u8]>,
        destination_validity: Option<&mut [u8]>,
        status: &mut [PixelStatus],
        destination_origin: (usize, usize),
    ) -> Result<ComputeReceipt> {
        let total_started = Instant::now();
        self.sampler.validate_io(
            &source,
            &destination,
            source_validity,
            destination_validity.as_deref(),
            status,
            destination_origin,
        )?;
        let source_layout = exact_layout(&source)?;
        let destination_layout = exact_mut_layout(&destination)?;
        let route = direct_route(source_layout);
        let logical_bytes =
            checked_logical_bytes(source.width, source.height, source.bands, source.dtype)?;
        let output_bytes = checked_logical_bytes(
            destination.width,
            destination.height,
            destination.bands,
            destination.dtype,
        )?;
        let count = destination
            .width
            .checked_mul(destination.height)
            .ok_or_else(|| Error::ResourceLimit("coordinate map size overflows size_t".into()))?;
        let mut destination_x = Vec::with_capacity(count);
        let mut destination_y = Vec::with_capacity(count);
        for row in 0..destination.height {
            for column in 0..destination.width {
                let (x, y) = self.destination_grid.coordinate(
                    (destination_origin.0 + column) as f64 + 0.5,
                    (destination_origin.1 + row) as f64 + 0.5,
                );
                destination_x.push(x);
                destination_y.push(y);
            }
        }
        let mut source_x = vec![f64::NAN; count];
        let mut source_y = vec![f64::NAN; count];
        let mut coordinate_status = vec![255u8; count];
        let mut memory = crate::mapped_file::WorkingMemory::default();
        self.transform_coordinates_bounded(
            &mut destination_x,
            &mut destination_y,
            &mut source_x,
            &mut source_y,
            &mut coordinate_status,
            usize::MAX,
            &mut memory,
        )?;

        let preparation_time_ns = elapsed_ns(total_started);
        let execution_started = Instant::now();
        crate::warp::source_map::sample_host(
            &self.sampler,
            &source_x,
            &source_y,
            |i| {
                if coordinate_status[i] == 0 {
                    PixelStatus::Valid
                } else {
                    self.coordinate_failure(coordinate_status[i])
                }
            },
            Some(&source),
            Some((0, 0)),
            &mut destination,
            source_validity,
            destination_validity,
            status,
        )?;
        let execution_time_ns = elapsed_ns(execution_started);
        let allocated_bytes = count
            .checked_mul(4 * std::mem::size_of::<f64>() + std::mem::size_of::<u8>())
            .ok_or_else(|| Error::ResourceLimit("reprojection allocation bytes overflow".into()))?;
        Ok(compute_receipt(
            Some(source_layout),
            destination_layout,
            route,
            ComputeBackend::HostGeneric,
            logical_bytes,
            output_bytes,
            0,
            5 + memory.allocations,
            allocated_bytes
                .checked_add(memory.allocated_bytes)
                .ok_or_else(|| {
                    Error::ResourceLimit("reprojection working allocations overflow".into())
                })?,
            preparation_time_ns,
            None,
            Some(execution_time_ns),
            elapsed_ns(total_started),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn transform_coordinates_bounded(
        &self,
        x: &mut [f64],
        y: &mut [f64],
        output_x: &mut [f64],
        output_y: &mut [f64],
        status: &mut [u8],
        budget: usize,
        memory: &mut crate::mapped_file::WorkingMemory,
    ) -> Result<()> {
        let retained_before = self.coordinates.retained_working_bytes();
        if self.coordinates.is_identity() {
            output_x.copy_from_slice(x);
            output_y.copy_from_slice(y);
            status.fill(0);
        } else {
            self.project_coordinates(x, y, output_x, output_y, status, budget, memory)?;
        }
        let growth = self
            .coordinates
            .retained_working_bytes()
            .saturating_sub(retained_before);
        if let Some(rpc) = &self.rpc {
            let mut context =
                crate::rpc_transform::RpcHostContext::new(budget.checked_sub(growth).ok_or_else(
                    || Error::ResourceLimit("retained coordinates exceed capacity".into()),
                )?);
            struct Points<'a> {
                x: &'a mut [f64],
                y: &'a mut [f64],
                status: &'a mut [u8],
            }
            impl crate::rpc_transform::HostPoints for Points<'_> {
                fn len(&self) -> usize {
                    self.x.len()
                }
                fn get(&self, i: usize) -> [f64; 3] {
                    if self.status[i] != 0 {
                        [f64::NAN, f64::NAN, 0.]
                    } else {
                        [self.x[i], self.y[i], 0.]
                    }
                }
                fn put(&mut self, index: usize, point: crate::RpcPointResult) -> Result<()> {
                    if self.status[index] != 0 {
                        self.status[index] = PixelStatus::CoordinateFailure as u8;
                        return Ok(());
                    }
                    match point {
                        Ok((column, row)) => {
                            self.x[index] = column;
                            self.y[index] = row;
                        }
                        Err(cause) => {
                            self.x[index] = f64::NAN;
                            self.y[index] = f64::NAN;
                            self.status[index] = rpc_pixel_status(cause) as u8;
                        }
                    }
                    Ok(())
                }
            }
            let result = rpc.transform_host_points(
                &mut Points {
                    x: output_x,
                    y: output_y,
                    status,
                },
                None,
                &mut context,
            );
            memory.record(
                crate::io::host_memory::add(growth, context.memory.peak)?,
                context.memory.allocations,
                context.memory.allocated_bytes,
            )?;
            result?;
        }
        if self.rpc.is_none() {
            for index in 0..x.len() {
                if status[index] == 0 {
                    let (a, b) =
                        apply_transform(self.inverse_source, output_x[index], output_y[index]);
                    output_x[index] = a;
                    output_y[index] = b;
                }
            }
        }
        Ok(())
    }

    fn coordinate_failure(&self, status: u8) -> PixelStatus {
        if self.rpc.is_some() {
            match status {
                4 => PixelStatus::TerrainFailure,
                5 => PixelStatus::SensorFailure,
                _ => PixelStatus::CoordinateFailure,
            }
        } else {
            PixelStatus::CoordinateFailure
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn project_coordinates(
        &self,
        x: &mut [f64],
        y: &mut [f64],
        output_x: &mut [f64],
        output_y: &mut [f64],
        status: &mut [u8],
        budget: usize,
        memory: &mut crate::mapped_file::WorkingMemory,
    ) -> Result<()> {
        let count = x.len();
        let buffer = |values: &mut [f64]| ProjBuffer {
            abi_size: std::mem::size_of::<ProjBuffer>() as u32,
            reserved: 0,
            data: values.as_mut_ptr().cast(),
            extent_bytes: std::mem::size_of_val(values),
            offset_bytes: 0,
            stride_bytes: std::mem::size_of::<f64>(),
            count,
        };
        let io = TransformIo {
            abi_size: std::mem::size_of::<TransformIo>() as u32,
            reserved: 0,
            x: buffer(x),
            y: buffer(y),
            out_x: buffer(output_x),
            out_y: buffer(output_y),
            input_validity: ptr::null(),
            output_validity: ptr::null_mut(),
            status: StatusBuffer {
                abi_size: std::mem::size_of::<StatusBuffer>() as u32,
                reserved: 0,
                data: status.as_mut_ptr(),
                extent_bytes: status.len(),
                offset_bytes: 0,
                stride_bytes: 1,
                count,
            },
            failure_causes: ptr::null_mut(),
        };
        self.coordinates.transform(&io, budget, memory)
    }
}

fn rpc_pixel_status(status: crate::RpcPointStatus) -> PixelStatus {
    match status {
        crate::RpcPointStatus::Success => PixelStatus::Valid,
        crate::RpcPointStatus::Terrain => PixelStatus::TerrainFailure,
        crate::RpcPointStatus::Coordinate => PixelStatus::CoordinateFailure,
        _ => PixelStatus::SensorFailure,
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::window::PixelWindow;

fn windows(bounds: [usize; 8]) -> Result<[Option<PixelWindow>; 2]> {
    let mut output = [None; 2];
    for (index, values) in bounds.chunks_exact(4).enumerate() {
        if values[2] == 0 && values[3] == 0 {
            continue;
        }
        let width = values[2]
            .checked_sub(values[0])
            .ok_or_else(|| Error::Internal("invalid DEM window reduction".into()))?;
        let height = values[3]
            .checked_sub(values[1])
            .ok_or_else(|| Error::Internal("invalid DEM window reduction".into()))?;
        output[index] = Some(PixelWindow::new(values[0], values[1], width, height)?);
    }
    Ok(output)
}

impl RpcCudaExecution {
    unsafe fn sample_dem(
        &mut self,
        params: &mut Params,
        bounds_offset: usize,
        reduction_bytes: usize,
        base_bytes: usize,
        budget: usize,
    ) -> Result<()> {
        let original = *params;
        let mut pending = std::collections::VecDeque::from([(0, params.count)]);
        let stream = self.binding.raw();
        let result_pointer = self.storage.pointer.cast::<u8>().add(bounds_offset).cast();
        let reduction_pointer = self
            .storage
            .pointer
            .cast::<u8>()
            .add(bounds_offset + 256)
            .cast();
        while let Some((start, count)) = pending.pop_front() {
            if count == 0 {
                continue;
            }
            let mut wave = original;
            wave.count = count;
            wave.x = original.x.add(start);
            wave.y = original.y.add(start);
            wave.z = original.z.add(start);
            wave.out_x = original.out_x.add(start);
            wave.out_y = original.out_y.add(start);
            wave.dem_x = original.dem_x.add(start);
            wave.dem_y = original.dem_y.add(start);
            wave.heights = original.heights.add(start);
            wave.coordinate_status = original.coordinate_status.add(start);
            wave.status = original.status.add(start);
            let mut available = reduction_bytes;
            cuda::check(
                cugeo_raster_rpc_dem_bounds_impl(
                    &wave,
                    reduction_pointer,
                    &mut available,
                    result_pointer,
                    stream,
                ),
                "reduce RPC DEM windows",
            )?;
            let mut bounds = [0usize; 8];
            let copy = cuda::cuda_copy_async(
                bounds.as_mut_ptr().cast(),
                result_pointer,
                std::mem::size_of_val(&bounds),
                2,
                stream,
                "read RPC DEM control summary",
            );
            let drain = cuda::check(
                cuda::synchronize(stream as *mut c_void),
                "complete RPC DEM control summary",
            );
            if drain.is_err() {
                std::process::abort();
            }
            copy?;
            self.d2h_bytes += std::mem::size_of_val(&bounds);
            self.waits += 1;
            let selected = windows(bounds)?;
            let attempt = self.sample_dem_wave(&mut wave, selected, base_bytes, budget);
            match attempt {
                Err(Error::ResourceLimit(_)) if count > 1 => {
                    let first = count / 2;
                    pending.push_front((start + first, count - first));
                    pending.push_front((start, first));
                }
                other => other?,
            }
        }
        *params = original;
        Ok(())
    }

    unsafe fn sample_dem_wave(
        &mut self,
        params: &mut Params,
        selected: [Option<PixelWindow>; 2],
        base_bytes: usize,
        budget: usize,
    ) -> Result<()> {
        let owner = self._owner.clone();
        let dem = owner
            .dem
            .as_ref()
            .expect("DEM sampling has a retained source");
        let mut node_bytes = 0usize;
        for window in selected.into_iter().flatten() {
            node_bytes = window
                .width
                .checked_mul(window.height)
                .and_then(|n| n.checked_mul(8))
                .and_then(|n| node_bytes.checked_add(n))
                .ok_or_else(|| Error::ResourceLimit("RPC DEM nodes overflow".into()))?;
        }
        let remaining = budget
            .checked_sub(base_bytes)
            .ok_or_else(|| Error::ResourceLimit("RPC DEM wave exceeds budget".into()))?;
        let mut host = [None, None];
        let mut host_bytes = 0usize;
        let mut host_peak = 0usize;
        for (index, window) in selected.into_iter().enumerate() {
            let value = window
                .map(|window| {
                    dem.read_window(
                        window,
                        remaining.checked_sub(host_bytes).ok_or_else(|| {
                            Error::ResourceLimit("RPC DEM host nodes exceed budget".into())
                        })?,
                    )
                })
                .transpose()?;
            if let Some(value) = &value {
                host_peak = host_peak.max(host_bytes + value.peak_bytes);
                self.memory
                    .record(0, value.allocation_count, value.allocated_bytes)?;
                self.host_memory.record(
                    host_peak,
                    value.allocation_count,
                    value.allocated_bytes,
                )?;
                host_bytes += value.nodes.len() * 8;
            }
            host[index] = value;
        }
        let combined_nodes = node_bytes
            .checked_mul(2)
            .ok_or_else(|| Error::ResourceLimit("RPC DEM staging bytes overflow".into()))?;
        if combined_nodes > remaining {
            return Err(Error::ResourceLimit(
                "RPC DEM host/device staging exceeds capacity".into(),
            ));
        }
        self.composed_peak_bytes = self
            .composed_peak_bytes
            .max(base_bytes + host_peak.max(combined_nodes));
        let stream = self.binding.raw();
        let pointer = if node_bytes == 0 {
            std::ptr::null_mut()
        } else {
            self.storage.resource.allocate(node_bytes, 256, stream)?
        };
        let storage = (node_bytes != 0).then(|| Storage {
            context: self.storage.context,
            resource: self.storage.resource.clone(),
            pointer,
            bytes: node_bytes,
            retirement: self.storage.retirement.clone(),
        });
        self.memory.record(
            self.base_owned_bytes + host_peak.max(combined_nodes),
            usize::from(node_bytes != 0),
            node_bytes,
        )?;
        params.node_windows = [0; 8];
        let mut offset = 0;
        let attempt = (|| {
            for (index, nodes) in host.iter().enumerate() {
                let Some(nodes) = nodes else {
                    continue;
                };
                let window = nodes.window;
                params.node_windows[index * 4..index * 4 + 4].copy_from_slice(&[
                    window.x,
                    window.y,
                    window.x + window.width,
                    window.y + window.height,
                ]);
                let target = pointer.cast::<u8>().add(offset).cast::<f64>();
                if index == 0 {
                    params.nodes = target;
                } else {
                    params.nodes_aux = target;
                }
                let bytes = nodes.nodes.len() * 8;
                cuda::cuda_copy_async(
                    target.cast(),
                    nodes.nodes.as_ptr().cast(),
                    bytes,
                    1,
                    stream,
                    "upload bounded RPC DEM window",
                )?;
                offset += bytes;
                self.h2d_bytes += bytes;
            }
            cuda::check(
                cugeo_raster_rpc_cuda_launch_impl(params, 1, stream),
                "sample bounded RPC DEM wave",
            )?;
            cuda::check(
                cuda::synchronize(stream as *mut c_void),
                "retire RPC DEM staging",
            )
        })();
        if attempt.is_err() && cuda::synchronize(stream as *mut c_void) != 0 {
            std::process::abort();
        }
        drop(storage);
        self.waits += 1 + usize::from(node_bytes != 0);
        attempt
    }
}

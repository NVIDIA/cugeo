// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{RpcHostContext, RpcInversePolicy, RpcPointResult, RpcTransformer};
use crate::{Error, Result};

pub(crate) trait HostPoints {
    fn len(&self) -> usize;
    fn get(&self, index: usize) -> [f64; 3];
    fn put(&mut self, index: usize, point: RpcPointResult) -> Result<()>;
}

struct Demand {
    block: (usize, usize),
    index: usize,
}

impl RpcTransformer {
    pub(crate) fn transform_host_points<P: HostPoints>(
        &self,
        points: &mut P,
        inverse: Option<RpcInversePolicy>,
        context: &mut RpcHostContext,
    ) -> Result<()> {
        let evaluate = |index: usize, points: &mut P, context: &mut RpcHostContext| -> Result<()> {
            let [x, y, z] = HostPoints::get(points, index);
            let result = match inverse {
                None => self.forward_bounded(x, y, z, context),
                Some(policy) => self.inverse_bounded(x, y, z, policy, context),
            }?;
            points.put(index, result)
        };
        if self.dem.as_ref().is_none_or(|dem| dem.snapshot().is_some()) {
            if let Some(nodes) = self.dem.as_ref().and_then(|dem| dem.snapshot()) {
                let bytes = nodes.nodes.capacity() * 8;
                if bytes > context.budget {
                    return Err(Error::ResourceLimit(
                        "retained RPC DEM snapshot exceeds capacity".into(),
                    ));
                }
                context.memory.record(bytes, 0, 0)?;
            }
            for index in 0..points.len() {
                evaluate(index, points, context)?;
            }
            return Ok(());
        }
        let dem = self.dem.as_ref().expect("bounded DEM owner");
        let demand = |index: usize, points: &P| -> Result<_> {
            let [x, y, z] = HostPoints::get(points, index);
            if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                return Ok(((usize::MAX, usize::MAX), 0));
            }
            let (x, y) = if inverse.is_some() {
                let Some(point) = self.correction.undo(x, y)? else {
                    return Ok(((usize::MAX, usize::MAX), 0));
                };
                point
            } else {
                (x, y)
            };
            let (lon, lat) = match inverse {
                None => (x, y),
                Some(RpcInversePolicy::Reference) => {
                    let g = self.inverse;
                    (g[0] + g[1] * x + g[2] * y, g[3] + g[4] * x + g[5] * y)
                }
                Some(RpcInversePolicy::Grid) => {
                    let v = self.model.geotiff_tag();
                    (v[5], v[4])
                }
            };
            dem.demand(lon, lat)
        };
        let record_bytes = std::mem::size_of::<Demand>();
        let maximum = crate::io::ReadPolicy::default().memory_budget_bytes() / record_bytes;
        let mut start = 0;
        while start < points.len() {
            let limit = (points.len() - start).min(maximum);
            let mut reserve = 0;
            let mut count = 0;
            for index in start..start + limit {
                let next = reserve.max(demand(index, points)?.1);
                let ordering = (count + 1) * record_bytes;
                if ordering > context.budget || next > context.budget - ordering {
                    break;
                }
                reserve = next;
                count += 1;
            }
            if count < 2 {
                evaluate(start, points, context)?;
                start += 1;
                continue;
            }
            context.cache.clear();
            let mut order = Vec::new();
            while count >= 2 && order.try_reserve_exact(count).is_err() {
                count /= 2;
            }
            if count < 2 {
                evaluate(start, points, context)?;
                start += 1;
                continue;
            }
            for index in start..start + count {
                order.push(Demand {
                    block: demand(index, points)?.0,
                    index,
                });
            }
            order.sort_unstable_by_key(|value| (value.block, value.index));
            let bytes = order.capacity().checked_mul(record_bytes).ok_or_else(|| {
                Error::ResourceLimit("RPC point demand ordering bytes overflow".into())
            })?;
            let budget = context.budget;
            context.budget = budget.checked_sub(bytes).ok_or_else(|| {
                Error::ResourceLimit("RPC point demand ordering exceeds capacity".into())
            })?;
            let previous = std::mem::take(&mut context.memory);
            let result: Result<()> = (|| {
                for value in &order {
                    evaluate(value.index, points, context)?;
                }
                Ok(())
            })();
            let work = std::mem::replace(&mut context.memory, previous);
            context.budget = budget;
            context.memory.record(
                bytes.checked_add(work.peak).ok_or_else(|| {
                    Error::ResourceLimit("RPC point demand working bytes overflow".into())
                })?,
                work.allocations + 1,
                work.allocated_bytes.checked_add(bytes).ok_or_else(|| {
                    Error::ResourceLimit("RPC point demand allocated bytes overflow".into())
                })?,
            )?;
            result?;
            start += count;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ColorInterpretation, Crs, NativeRaster, NativeSampleType, PixelInterpretation,
        RasterWriteCompression, RasterWriteDriver, RasterWritePlan, RasterWriteProfile,
        TiffWriteBlockLayout, WriteBandMetadata,
    };

    struct Points {
        input: Vec<[f64; 3]>,
        output: Vec<Option<RpcPointResult>>,
    }
    impl HostPoints for Points {
        fn len(&self) -> usize {
            self.input.len()
        }
        fn get(&self, index: usize) -> [f64; 3] {
            self.input[index]
        }
        fn put(&mut self, index: usize, point: RpcPointResult) -> Result<()> {
            assert!(self.output[index].replace(point).is_none());
            Ok(())
        }
    }

    #[test]
    fn scattered_batches_reuse_bounded_dem_windows_beyond_the_cache_envelope() {
        let (width, height) = (3072, 3072);
        assert!(width * height * 8 > crate::io::ReadPolicy::default().memory_budget_bytes());
        let directory = std::env::var_os("CARGO_TARGET_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target"));
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join(format!("rpc-demand-{}.tif", std::process::id()));
        let backing = vec![42f32; width + height];
        let source = unsafe {
            NativeRaster::from_raw(
                backing.as_ptr().cast(),
                backing.len() * 4,
                width,
                height,
                1,
                4,
                4,
                4,
                NativeSampleType::F32,
            )
        }
        .unwrap();
        let profile = RasterWriteProfile::new(
            RasterWriteDriver::GeoTiff,
            width,
            height,
            NativeSampleType::F32,
            vec![WriteBandMetadata::new(ColorInterpretation::Gray)],
        )
        .unwrap()
        .with_georeference(
            [
                9.95,
                0.1 / width as f64,
                0.,
                20.05,
                0.,
                -0.1 / height as f64,
            ],
            Crs::from_epsg(4326).unwrap(),
            PixelInterpretation::Area,
        )
        .unwrap()
        .with_compression(RasterWriteCompression::Deflate)
        .with_block_layout(TiffWriteBlockLayout::Tiles {
            width: 128,
            height: 64,
        });
        RasterWritePlan::new(profile, &source)
            .unwrap()
            .write(&path, &source, backing.len() * 4)
            .unwrap();
        let data: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/data/rpc_transforms.json")).unwrap();
        let metadata = data["payload"]["metadata"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(key, value)| (key.as_str(), value.as_str().unwrap()))
            .collect::<Vec<_>>();
        let owner = RpcTransformer::from_gdal(
            &metadata,
            &[
                ("RPC_DEM", path.to_str().unwrap()),
                ("RPC_HEIGHT", "17"),
                ("RPC_HEIGHT_SCALE", "1.8"),
            ],
            super::super::RpcPreparation::Bounded,
        )
        .unwrap();
        let mut allocations = Vec::new();
        for repetitions in [1, 17] {
            let input = [
                [9.96, 20.04, 0.],
                [10.04, 19.96, 3.],
                [9.96, 19.96, -7.],
                [10.04, 20.04, 15.],
            ]
            .repeat(repetitions);
            let mut points = Points {
                output: vec![None; input.len()],
                input,
            };
            let budget = 4 << 20;
            let mut context = RpcHostContext::new(budget);
            owner
                .transform_host_points(&mut points, None, &mut context)
                .unwrap();
            for (input, output) in points.input.iter().zip(points.output) {
                let [lon, lat, z] = *input;
                let (l, p, h) = (
                    (lon - 10.) / 0.1,
                    (lat - 20.) / 0.2,
                    (z + 17. + 1.8 * 42. - 100.) / 500.,
                );
                let column = 50.5
                    + 100. * (l + 0.07 * h + 0.05 * p * p - 0.005 * l * p * h)
                        / (1. - 0.01 * p * h);
                let row = 40.5 + 200. * (p + 0.03 * h + 0.1 * l * l) / (1. + 0.02 * l);
                let actual = output.unwrap().unwrap();
                assert!((actual.0 - column).abs() < 1e-9 && (actual.1 - row).abs() < 1e-9);
            }
            assert!(context.memory.peak > 0 && context.memory.peak <= budget);
            allocations.push(context.memory.allocations);
        }
        assert_eq!(allocations[0], allocations[1]);
        for budget in [0, 1, std::mem::size_of::<Demand>() - 1] {
            let input = vec![
                [f64::NAN, 20., 0.],
                [10., f64::INFINITY, 0.],
                [10., 20., f64::NEG_INFINITY],
            ];
            let mut points = Points {
                output: vec![None; input.len()],
                input,
            };
            let mut context = RpcHostContext::new(budget);
            owner
                .transform_host_points(&mut points, None, &mut context)
                .unwrap();
            assert_eq!(context.memory.peak, 0);
            assert!(points
                .output
                .iter()
                .all(|point| *point == Some(Err(super::super::RpcPointStatus::Numerical))));
        }
        std::fs::remove_file(path).unwrap();
    }
}

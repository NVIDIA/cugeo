// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::suggestion::{flags, map_points, override_grid, suggest, Mapping};
use super::{GridOverride, Operation};
use crate::tiff::writer_session::WriterVec;
use crate::{Error, GeoGrid, Result, RpcInversePolicy, RpcPointResult, RpcTransformer};

struct RpcMapping<'a> {
    rpc: &'a RpcTransformer,
    forward: Operation,
    inverse: Operation,
    context: std::cell::RefCell<crate::rpc_transform::RpcHostContext>,
}

fn required(point: RpcPointResult) -> Result<[f64; 2]> {
    point.map(|(x, y)| [x, y]).map_err(|status| {
        Error::Unsupported(format!(
            "unsupported domain: required RPC grid point {status:?}"
        ))
    })
}

struct Points<'a>(&'a mut [[f64; 2]]);
impl crate::rpc_transform::HostPoints for Points<'_> {
    fn len(&self) -> usize {
        self.0.len()
    }
    fn get(&self, index: usize) -> [f64; 3] {
        [self.0[index][0], self.0[index][1], 0.]
    }
    fn put(&mut self, index: usize, point: RpcPointResult) -> Result<()> {
        self.0[index] = required(point)?;
        Ok(())
    }
}

impl Mapping for RpcMapping<'_> {
    fn forward(&self, points: &mut [[f64; 2]]) -> Result<WriterVec<bool>> {
        let mut context = self.context.borrow_mut();
        self.rpc.transform_host_points(
            &mut Points(points),
            Some(RpcInversePolicy::Reference),
            &mut context,
        )?;
        let mut bounds = [
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ];
        for p in points.iter() {
            bounds[0] = bounds[0].min(p[0]);
            bounds[1] = bounds[1].min(p[1]);
            bounds[2] = bounds[2].max(p[0]);
            bounds[3] = bounds[3].max(p[1]);
        }
        self.forward.certify(bounds)?;
        map_points(points, &self.forward, None, None)?;
        flags(points.len(), true)
    }

    fn inverse(&self, points: &mut [[f64; 2]]) -> Result<WriterVec<bool>> {
        map_points(points, &self.inverse, None, None)?;
        let mut context = self.context.borrow_mut();
        self.rpc
            .transform_host_points(&mut Points(points), None, &mut context)?;
        flags(points.len(), true)
    }

    fn certify_inverse(&self, rectangle: [f64; 4]) -> Result<()> {
        self.inverse.certify(rectangle)
    }
}

/// Suggest a synchronous host grid from RPC image geometry at user Z zero.
/// Borrows one immutable model/options/DEM snapshot for both directions. RPC
/// ground coordinates are WGS84 degrees regardless of dataset CRS. The common
/// suggestion owns scale, borders, rounding and overrides. Every required RPC
/// or coordinate failure refuses the whole grid with Unsupported; resources
/// retain their owning error. Samples establish no complete terrain coverage
/// or global inverse uniqueness. Source dimensions must be positive.
pub fn suggested_rpc_output(
    rpc: &RpcTransformer,
    width: usize,
    height: usize,
    target_crs: &str,
    request: GridOverride,
) -> Result<GeoGrid> {
    if width == 0 || height == 0 {
        return Err(Error::InvalidArgument(
            "source dimensions must be positive".into(),
        ));
    }
    let forward = Operation::for_suggestion("EPSG:4326", target_crs)?;
    let inverse = forward.inverse()?;
    let mapping = RpcMapping {
        rpc,
        forward,
        inverse,
        context: std::cell::RefCell::new(crate::rpc_transform::RpcHostContext::new(usize::MAX)),
    };
    override_grid(
        suggest(&mapping, width, height, || Ok(None), false)?,
        request,
    )
}

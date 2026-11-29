// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[test]
fn retryable_cuda_close_apis_reject_null_slots_and_accept_null_handles() {
    let mut error = c_error();
    unsafe {
        assert_eq!(
            cugeo_raster_execution_close_v1(ptr::null_mut(), &mut error),
            Code::InvalidArgument as u32
        );
        assert_eq!(
            cugeo_raster_reproject_execution_close_v1(ptr::null_mut(), &mut error),
            Code::InvalidArgument as u32
        );
        assert_eq!(
            cugeo_raster_orthorect_geometry_close_v1(ptr::null_mut(), &mut error),
            Code::InvalidArgument as u32
        );
        assert_eq!(
            cugeo_raster_nvtiff_decode_close_v1(ptr::null_mut(), &mut error),
            Code::InvalidArgument as u32
        );
        assert_eq!(
            cugeo_raster_nvimagecodec_decode_close_v1(ptr::null_mut(), &mut error),
            Code::InvalidArgument as u32
        );
        assert_eq!(
            cugeo_raster_orthorect_execution_close_v1(ptr::null_mut(), &mut error),
            Code::InvalidArgument as u32
        );
        assert_eq!(
            cugeo_raster_orthorect_file_execution_close_v1(ptr::null_mut(), &mut error),
            Code::InvalidArgument as u32
        );
        assert_eq!(
            cugeo_raster_nvtiff_prepared_close_v1(ptr::null_mut(), &mut error),
            Code::InvalidArgument as u32
        );
        assert_eq!(
            cugeo_raster_read_batch_plan_close_v1(ptr::null_mut(), &mut error),
            Code::InvalidArgument as u32
        );

        let mut execution = ptr::null_mut();
        let mut reproject = ptr::null_mut();
        let mut geometry = ptr::null_mut();
        let mut nvtiff = ptr::null_mut();
        let mut nvimagecodec = ptr::null_mut();
        let mut orthorect_execution = ptr::null_mut();
        let mut file_execution = ptr::null_mut();
        let mut nvtiff_prepared = ptr::null_mut();
        let mut read_plan = ptr::null_mut();
        assert_eq!(
            cugeo_raster_execution_close_v1(&mut execution, &mut error),
            Code::Success as u32
        );
        assert_eq!(
            cugeo_raster_reproject_execution_close_v1(&mut reproject, &mut error),
            Code::Success as u32
        );
        assert_eq!(
            cugeo_raster_orthorect_geometry_close_v1(&mut geometry, &mut error),
            Code::Success as u32
        );
        assert_eq!(
            cugeo_raster_nvtiff_decode_close_v1(&mut nvtiff, &mut error),
            Code::Success as u32
        );
        assert_eq!(
            cugeo_raster_nvimagecodec_decode_close_v1(&mut nvimagecodec, &mut error),
            Code::Success as u32
        );
        assert_eq!(
            cugeo_raster_orthorect_execution_close_v1(&mut orthorect_execution, &mut error,),
            Code::Success as u32
        );
        assert_eq!(
            cugeo_raster_orthorect_file_execution_close_v1(&mut file_execution, &mut error,),
            Code::Success as u32
        );
        assert_eq!(
            cugeo_raster_nvtiff_prepared_close_v1(&mut nvtiff_prepared, &mut error),
            Code::Success as u32
        );
        assert_eq!(
            cugeo_raster_read_batch_plan_close_v1(&mut read_plan, &mut error),
            Code::Success as u32
        );
    }
}

#[test]
fn synchronous_owner_close_apis_are_null_safe_and_alias_safe() {
    macro_rules! check_close {
        ($function:path, $owner:ty, $error:expr) => {{
            assert_eq!(
                $function(ptr::null_mut(), $error),
                Code::InvalidArgument as u32
            );
            let mut owner: *mut $owner = ptr::null_mut();
            assert_eq!($function(&mut owner, $error), Code::Success as u32);
        }};
    }

    let mut error = c_error();
    unsafe {
        check_close!(
            cugeo_raster_sensor_model_close_v1,
            SensorModelHandle,
            &mut error
        );
        check_close!(
            cugeo_raster_terrain_plan_close_v1,
            Arc<TerrainPlan>,
            &mut error
        );
        check_close!(cugeo_raster_orthorect_plan_close_v1, c_void, &mut error);
        check_close!(
            cugeo_raster_orthorect_prepared_close_v1,
            COrthorectPrepared,
            &mut error
        );
        check_close!(
            cugeo_raster_orthorect_host_buffers_close_v1,
            COrthorectHostBuffers,
            &mut error
        );
        check_close!(
            cugeo_raster_orthorect_cancellation_close_v1,
            COrthorectCancellation,
            &mut error
        );
        check_close!(
            cugeo_raster_orthorect_file_plan_close_v1,
            COrthorectFilePlan,
            &mut error
        );
        check_close!(cugeo_raster_plan_close_v1, Arc<AffinePlan>, &mut error);
        check_close!(
            cugeo_raster_reproject_plan_close_v1,
            Arc<ReprojectPlan>,
            &mut error
        );
        check_close!(
            cugeo_raster_reproject_prepared_close_v1,
            Rc<ReprojectPrepared>,
            &mut error
        );
        check_close!(cugeo_raster_prepared_close_v1, Prepared, &mut error);
        check_close!(
            cugeo_raster_prepared_layout_copy_host_close_v1,
            CPreparedLayoutCopyHost,
            &mut error
        );
        check_close!(
            cugeo_raster_read_batch_cancellation_close_v1,
            CReadBatchCancellation,
            &mut error
        );
        check_close!(
            cugeo_raster_raster_source_close_v1,
            NativeRasterSource,
            &mut error
        );
        check_close!(cugeo_raster_reducer_close_v1, Reducer, &mut error);
        check_close!(
            cugeo_raster_composite_plan_close_v1,
            CompositePlan,
            &mut error
        );
        check_close!(
            cugeo_raster_composite_host_session_close_v1,
            CCompositeHostSession,
            &mut error
        );
    }

    let mut storage = [0_u64; (std::mem::size_of::<CError>() + 15) / 8];
    let error = unsafe { storage.as_mut_ptr().cast::<u8>().add(4).cast::<CError>() };
    assert_eq!((error as usize) % std::mem::align_of::<CError>(), 0);
    assert_ne!((error as usize) % std::mem::align_of::<*mut c_void>(), 0);
    unsafe {
        assert_eq!(
            cugeo_raster_sensor_model_close_v1(error.cast(), error),
            Code::InvalidArgument as u32
        );
        assert_eq!(
            cugeo_raster_terrain_plan_close_v1(error.cast(), error),
            Code::InvalidArgument as u32
        );
        assert_eq!(
            cugeo_raster_orthorect_plan_close_v1(error.cast(), error),
            Code::InvalidArgument as u32
        );
        assert_eq!(
            cugeo_raster_orthorect_prepared_close_v1(error.cast(), error),
            Code::InvalidArgument as u32
        );
        assert_eq!(
            cugeo_raster_orthorect_host_buffers_close_v1(error.cast(), error),
            Code::InvalidArgument as u32
        );
        assert_eq!(
            cugeo_raster_orthorect_cancellation_close_v1(error.cast(), error),
            Code::InvalidArgument as u32
        );
        assert_eq!(
            cugeo_raster_orthorect_file_plan_close_v1(error.cast(), error),
            Code::InvalidArgument as u32
        );
        assert_eq!(
            cugeo_raster_plan_close_v1(error.cast(), error),
            Code::InvalidArgument as u32
        );
        assert_eq!(
            cugeo_raster_reproject_plan_close_v1(error.cast(), error),
            Code::InvalidArgument as u32
        );
        assert_eq!(
            cugeo_raster_reproject_prepared_close_v1(error.cast(), error),
            Code::InvalidArgument as u32
        );
        assert_eq!(
            cugeo_raster_prepared_close_v1(error.cast(), error),
            Code::InvalidArgument as u32
        );
        assert_eq!(
            cugeo_raster_prepared_layout_copy_host_close_v1(error.cast(), error),
            Code::InvalidArgument as u32
        );
        assert_eq!(
            cugeo_raster_read_batch_cancellation_close_v1(error.cast(), error),
            Code::InvalidArgument as u32
        );
        assert_eq!(
            cugeo_raster_raster_source_close_v1(error.cast(), error),
            Code::InvalidArgument as u32
        );
        assert_eq!(
            cugeo_raster_reducer_close_v1(error.cast(), error),
            Code::InvalidArgument as u32
        );
        assert_eq!(
            cugeo_raster_composite_plan_close_v1(error.cast(), error),
            Code::InvalidArgument as u32
        );
        assert_eq!(
            cugeo_raster_composite_host_session_close_v1(error.cast(), error),
            Code::InvalidArgument as u32
        );
    }
}

#[test]
fn pointer_to_pointer_destroy_aliases_are_rejected_before_misaligned_loads() {
    let mut storage = [0_u64; (std::mem::size_of::<CError>() + 15) / 8];
    let error = unsafe { storage.as_mut_ptr().cast::<u8>().add(4).cast::<CError>() };
    // CError is four-byte aligned, while every owner slot below requires
    // pointer alignment. The exact alias must return before loading the
    // deliberately four-but-not-eight-aligned slot.
    assert_eq!((error as usize) % std::mem::align_of::<CError>(), 0);
    assert_ne!((error as usize) % std::mem::align_of::<*mut c_void>(), 0);
    unsafe {
        assert_eq!(
            cugeo_raster_layout_cuda_prepared_destroy_v1(error.cast(), error),
            Code::InvalidArgument as u32
        );
        assert_eq!(
            cugeo_raster_layout_cuda_execution_destroy_v1(error.cast(), error),
            Code::InvalidArgument as u32
        );
        assert_eq!(
            cugeo_raster_cuda_bip_allocation_destroy_v1(error.cast(), error),
            Code::InvalidArgument as u32
        );
        assert_eq!(
            cugeo_raster_execution_close_v1(error.cast(), error),
            Code::InvalidArgument as u32
        );
        assert_eq!(
            cugeo_raster_reproject_execution_close_v1(error.cast(), error),
            Code::InvalidArgument as u32
        );
        assert_eq!(
            cugeo_raster_orthorect_geometry_close_v1(error.cast(), error),
            Code::InvalidArgument as u32
        );
        assert_eq!(
            cugeo_raster_nvtiff_decode_close_v1(error.cast(), error),
            Code::InvalidArgument as u32
        );
        assert_eq!(
            cugeo_raster_nvimagecodec_decode_close_v1(error.cast(), error),
            Code::InvalidArgument as u32
        );
        assert_eq!(
            cugeo_raster_orthorect_execution_close_v1(error.cast(), error),
            Code::InvalidArgument as u32
        );
        assert_eq!(
            cugeo_raster_orthorect_file_execution_close_v1(error.cast(), error),
            Code::InvalidArgument as u32
        );
        assert_eq!(
            cugeo_raster_nvtiff_prepared_close_v1(error.cast(), error),
            Code::InvalidArgument as u32
        );
        assert_eq!(
            cugeo_raster_read_batch_plan_close_v1(error.cast(), error),
            Code::InvalidArgument as u32
        );
    }
}

#[cfg(feature = "orthorect")]
#[test]
fn orthorect_host_geometry_close_and_plan_interior_alias_contracts() {
    let mut rpc_values = [0.0; crate::rpc::GEOTIFF_RPC_VALUE_COUNT];
    rpc_values[2] = -0.5;
    rpc_values[3] = -0.5;
    rpc_values[7] = 1.0;
    rpc_values[8] = 1.0;
    rpc_values[9] = 1.0;
    rpc_values[10] = 1.0;
    rpc_values[11] = 1.0;
    rpc_values[14] = 1.0;
    rpc_values[32] = 1.0;
    rpc_values[53] = 1.0;
    rpc_values[72] = 1.0;
    let transform = [0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let terrain_plan = Arc::new(
        TerrainPlan::raster(
            TerrainGrid::new(1, 1, transform, "EPSG:4326").unwrap(),
            TerrainOptions {
                interpolation: Interpolation::Nearest,
                dtype: TerrainDataType::F64,
                scale: 1.0,
                offset: 0.0,
                nodata: None,
                units: TerrainUnit::Metre,
                vertical_reference: TerrainVerticalReference::Wgs84Ellipsoid,
            },
        )
        .unwrap(),
    );
    let plan = Arc::new(
        OrthorectifyPlan::new(
            Arc::new(SensorModelHandle::rpc(
                RpcModel::from_geotiff_tag(&rpc_values).unwrap(),
            )),
            Arc::clone(&terrain_plan),
            OrthorectifyOptions::new(
                1,
                1,
                1,
                DataType::U8,
                OrthorectifyGrid::new(1, 1, transform, "EPSG:4326").unwrap(),
                WarpOptions {
                    nodata_policy: crate::warp::NodataPolicy::AnyBand,
                    invalid_output_policy: crate::warp::InvalidOutputPolicy::Fill,
                    interpolation: Interpolation::Nearest,
                    source_nodata: None,
                    output_fill: 0.0,
                },
            )
            .unwrap(),
        )
        .unwrap(),
    );
    let mut plan_handle = Box::into_raw(Box::new(Arc::clone(&plan))).cast::<c_void>();
    let original_plan_handle = plan_handle;
    let overlapping_error = unsafe { plan_handle.cast::<u8>().add(4).cast::<CError>() };
    assert_eq!(
        (overlapping_error as usize) % std::mem::align_of::<CError>(),
        0
    );
    assert_eq!(
        unsafe { cugeo_raster_orthorect_plan_close_v1(&mut plan_handle, overlapping_error) },
        Code::InvalidArgument as u32
    );
    assert_eq!(plan_handle, original_plan_handle);
    let mut plan_error = c_error();
    assert_eq!(
        unsafe { cugeo_raster_orthorect_plan_close_v1(&mut plan_handle, &mut plan_error) },
        Code::Success as u32
    );
    assert!(plan_handle.is_null());
    let terrain_values = [0.0_f64];
    let terrain = unsafe {
        TerrainView::from_raw(
            terrain_values.as_ptr().cast(),
            std::mem::size_of_val(&terrain_values),
            1,
            1,
            std::mem::size_of::<f64>(),
            std::mem::size_of::<f64>(),
            TerrainDataType::F64,
            None,
        )
        .unwrap()
    };
    let tile = OrthorectifyTile::new(0, 0, 1, 1).unwrap();
    let layout = plan.geometry_host_scratch_layout(tile).unwrap();
    let mut scratch = vec![0_u64; layout.bytes.div_ceil(std::mem::size_of::<u64>())];
    let scratch_start = scratch.as_mut_ptr() as usize;
    let geometry = plan
        .geometry_host_into(terrain, tile, unsafe {
            slice::from_raw_parts_mut(scratch.as_mut_ptr().cast::<u8>(), layout.bytes)
        })
        .unwrap();
    let mut handle = Box::into_raw(Box::new(COrthorectGeometry {
        inner: COrthorectGeometryInner::Host {
            geometry: Box::new(geometry),
            plan_start: Arc::as_ptr(&plan) as usize,
            scratch_start,
            scratch_bytes: layout.bytes,
        },
    }));
    let mut error = c_error();
    assert_eq!(
        unsafe { cugeo_raster_orthorect_geometry_close_v1(&mut handle, &mut error) },
        Code::Success as u32
    );
    assert!(handle.is_null());
    assert_eq!(
        unsafe { cugeo_raster_orthorect_geometry_close_v1(&mut handle, &mut error) },
        Code::Success as u32
    );
}

#[cfg(not(any(
    feature = "cuda",
    feature = "orthorect",
    feature = "nvtiff",
    feature = "nvimagecodec"
)))]
#[test]
fn retryable_cuda_close_stubs_preserve_nonnull_handles_and_reject_error_aliases() {
    let mut error = c_error();
    unsafe {
        let mut execution = 1usize as *mut Execution;
        assert_eq!(
            cugeo_raster_execution_close_v1(&mut execution, &mut error),
            Code::CudaUnavailable as u32
        );
        assert_eq!(execution as usize, 1);
        let mut reproject = 2usize as *mut ReprojectExecution;
        assert_eq!(
            cugeo_raster_reproject_execution_close_v1(&mut reproject, &mut error),
            Code::CudaUnavailable as u32
        );
        assert_eq!(reproject as usize, 2);
        let mut geometry = 3usize as *mut COrthorectGeometry;
        assert_eq!(
            cugeo_raster_orthorect_geometry_close_v1(&mut geometry, &mut error),
            Code::CudaUnavailable as u32
        );
        assert_eq!(geometry as usize, 3);
        let mut nvtiff = 4usize as *mut NvTiffDecode;
        assert_eq!(
            cugeo_raster_nvtiff_decode_close_v1(&mut nvtiff, &mut error),
            Code::Unsupported as u32
        );
        assert_eq!(nvtiff as usize, 4);
        let mut nvimagecodec = 5usize as *mut NvImageCodecDecode;
        assert_eq!(
            cugeo_raster_nvimagecodec_decode_close_v1(&mut nvimagecodec, &mut error),
            Code::Unsupported as u32
        );
        assert_eq!(nvimagecodec as usize, 5);
        let mut orthorect_execution = 6usize as *mut COrthorectExecution;
        assert_eq!(
            cugeo_raster_orthorect_execution_close_v1(&mut orthorect_execution, &mut error,),
            Code::CudaUnavailable as u32
        );
        assert_eq!(orthorect_execution as usize, 6);
        let mut nvtiff_prepared = 7usize as *mut NvTiffPrepared;
        assert_eq!(
            cugeo_raster_nvtiff_prepared_close_v1(&mut nvtiff_prepared, &mut error),
            Code::Unsupported as u32
        );
        assert_eq!(nvtiff_prepared as usize, 7);
        let mut file_execution = 8usize as *mut COrthorectFileExecution;
        assert_eq!(
            cugeo_raster_orthorect_file_execution_close_v1(&mut file_execution, &mut error,),
            Code::Unsupported as u32
        );
        assert_eq!(file_execution as usize, 8);

        let mut reproject_prepared = 10usize as *mut Rc<ReprojectPrepared>;
        assert_eq!(
            cugeo_raster_reproject_prepared_close_v1(&mut reproject_prepared, &mut error),
            if true {
                Code::CudaUnavailable
            } else {
                Code::Unsupported
            } as u32
        );
        assert_eq!(reproject_prepared as usize, 10);
        let mut affine_prepared = 11usize as *mut Prepared;
        assert_eq!(
            cugeo_raster_prepared_close_v1(&mut affine_prepared, &mut error),
            Code::CudaUnavailable as u32
        );
        assert_eq!(affine_prepared as usize, 11);
        let mut orthorect_plan = 12usize as *mut c_void;
        assert_eq!(
            cugeo_raster_orthorect_plan_close_v1(&mut orthorect_plan, &mut error),
            Code::Unsupported as u32
        );
        assert_eq!(orthorect_plan as usize, 12);
        let mut orthorect_prepared = 13usize as *mut COrthorectPrepared;
        assert_eq!(
            cugeo_raster_orthorect_prepared_close_v1(&mut orthorect_prepared, &mut error),
            Code::Unsupported as u32
        );
        assert_eq!(orthorect_prepared as usize, 13);
        let mut host_buffers = 14usize as *mut COrthorectHostBuffers;
        assert_eq!(
            cugeo_raster_orthorect_host_buffers_close_v1(&mut host_buffers, &mut error),
            Code::Unsupported as u32
        );
        assert_eq!(host_buffers as usize, 14);
        let mut cancellation = 15usize as *mut COrthorectCancellation;
        assert_eq!(
            cugeo_raster_orthorect_cancellation_close_v1(&mut cancellation, &mut error),
            Code::Unsupported as u32
        );
        assert_eq!(cancellation as usize, 15);
        let mut file_plan = 16usize as *mut COrthorectFilePlan;
        assert_eq!(
            cugeo_raster_orthorect_file_plan_close_v1(&mut file_plan, &mut error),
            Code::Unsupported as u32
        );
        assert_eq!(file_plan as usize, 16);

        let execution_alias = (&mut error as *mut CError).cast::<*mut Execution>();
        assert_eq!(
            cugeo_raster_execution_close_v1(execution_alias, &mut error),
            Code::InvalidArgument as u32
        );
        let reproject_alias = (&mut error as *mut CError).cast::<*mut ReprojectExecution>();
        assert_eq!(
            cugeo_raster_reproject_execution_close_v1(reproject_alias, &mut error),
            Code::InvalidArgument as u32
        );
        let geometry_alias = (&mut error as *mut CError).cast::<*mut COrthorectGeometry>();
        assert_eq!(
            cugeo_raster_orthorect_geometry_close_v1(geometry_alias, &mut error),
            Code::InvalidArgument as u32
        );
        let nvtiff_alias = (&mut error as *mut CError).cast::<*mut NvTiffDecode>();
        assert_eq!(
            cugeo_raster_nvtiff_decode_close_v1(nvtiff_alias, &mut error),
            Code::InvalidArgument as u32
        );
        let nvimagecodec_alias = (&mut error as *mut CError).cast::<*mut NvImageCodecDecode>();
        assert_eq!(
            cugeo_raster_nvimagecodec_decode_close_v1(nvimagecodec_alias, &mut error),
            Code::InvalidArgument as u32
        );
        let orthorect_execution_alias =
            (&mut error as *mut CError).cast::<*mut COrthorectExecution>();
        assert_eq!(
            cugeo_raster_orthorect_execution_close_v1(orthorect_execution_alias, &mut error,),
            Code::InvalidArgument as u32
        );
        let nvtiff_prepared_alias = (&mut error as *mut CError).cast::<*mut NvTiffPrepared>();
        assert_eq!(
            cugeo_raster_nvtiff_prepared_close_v1(nvtiff_prepared_alias, &mut error),
            Code::InvalidArgument as u32
        );
        let file_execution_alias =
            (&mut error as *mut CError).cast::<*mut COrthorectFileExecution>();
        assert_eq!(
            cugeo_raster_orthorect_file_execution_close_v1(file_execution_alias, &mut error,),
            Code::InvalidArgument as u32
        );
    }
}

fn assert_invalid_enqueue(code: u32, output: *const c_void, error: &CError) {
    assert_eq!(code, Code::InvalidArgument as u32);
    assert!(output.is_null(), "failure must clear the output handle");
    assert_eq!(error.code, code);
}

#[test]
fn accelerated_c_abi_rejects_null_inputs_and_clears_outputs_with_default_streams() {
    for stream in 0..=2 {
        let mut error = c_error();
        let mut warp = 1usize as *mut Execution;
        let code = unsafe {
            cugeo_raster_warp_cuda_enqueue(ptr::null(), ptr::null(), stream, &mut warp, &mut error)
        };
        assert_ne!(code, Code::Success as u32);
        assert!(warp.is_null());

        let mut reproject = 1usize as *mut ReprojectExecution;
        let code = unsafe {
            cugeo_raster_reproject_cuda_enqueue(
                ptr::null(),
                ptr::null(),
                ptr::null_mut(),
                0,
                stream,
                &mut reproject,
                &mut error,
            )
        };
        assert_ne!(code, Code::Success as u32);
        assert!(reproject.is_null());

        let mut nvimagecodec = 1usize as *mut NvImageCodecDecode;
        let code = unsafe {
            cugeo_raster_decode_nvimagecodec(
                ptr::null(),
                ptr::null(),
                ptr::null(),
                stream,
                &mut nvimagecodec,
                &mut error,
            )
        };
        assert_ne!(code, Code::Success as u32);
        assert!(nvimagecodec.is_null());

        nvimagecodec = 1usize as *mut NvImageCodecDecode;
        let code = unsafe {
            cugeo_raster_decode_nvimagecodec_window(
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                stream,
                &mut nvimagecodec,
                &mut error,
            )
        };
        assert_ne!(code, Code::Success as u32);
        assert!(nvimagecodec.is_null());

        let mut nvtiff_prepared = 1usize as *mut NvTiffPrepared;
        let code = unsafe {
            cugeo_raster_prepare_nvtiff(ptr::null(), stream, &mut nvtiff_prepared, &mut error)
        };
        assert_ne!(code, Code::Success as u32);
        assert!(nvtiff_prepared.is_null());

        let mut nvtiff = 1usize as *mut NvTiffDecode;
        let code = unsafe {
            cugeo_raster_decode_nvtiff(ptr::null(), ptr::null(), stream, &mut nvtiff, &mut error)
        };
        assert_ne!(code, Code::Success as u32);
        assert!(nvtiff.is_null());

        nvtiff = 1usize as *mut NvTiffDecode;
        let code = unsafe {
            cugeo_raster_decode_nvtiff_window(
                ptr::null(),
                ptr::null(),
                ptr::null(),
                stream,
                &mut nvtiff,
                &mut error,
            )
        };
        assert_ne!(code, Code::Success as u32);
        assert!(nvtiff.is_null());

        let mut geometry = 1usize as *mut COrthorectGeometry;
        let code = unsafe {
            cugeo_raster_orthorect_geometry_cuda_enqueue(
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null_mut(),
                0,
                ptr::null_mut(),
                0,
                stream,
                &mut geometry,
                &mut error,
            )
        };
        assert_invalid_enqueue(code, geometry.cast(), &error);

        let mut orthorect = 1usize as *mut COrthorectExecution;
        let code = unsafe {
            cugeo_raster_orthorect_sample_cuda_enqueue(
                ptr::null(),
                ptr::null(),
                stream,
                &mut orthorect,
                &mut error,
            )
        };
        assert_invalid_enqueue(code, orthorect.cast(), &error);
    }
}

#[cfg(feature = "npp")]
#[test]
fn experimental_npp_c_abi_rejects_null_inputs_without_native_work() {
    let mut destination = [0xa5_u16];
    let transform = [0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    for stream in 0..=2 {
        assert_eq!(
            unsafe {
                cugeo_raster_npp_affine_u16(
                    ptr::null(),
                    1,
                    1,
                    2,
                    destination.as_mut_ptr(),
                    1,
                    1,
                    2,
                    1,
                    transform.as_ptr(),
                    1,
                    stream,
                )
            },
            -5
        );
        assert_eq!(
            unsafe {
                cugeo_raster_npp_affine_u16_impl(
                    ptr::null(),
                    1,
                    1,
                    2,
                    destination.as_mut_ptr(),
                    1,
                    1,
                    2,
                    1,
                    transform.as_ptr(),
                    1,
                    stream,
                )
            },
            -5
        );
        assert_eq!(destination, [0xa5]);
    }
}

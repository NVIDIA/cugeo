// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum GeometryIsNullFamily {
    Point,
    Polygon,
}

impl GeometryIsNullFamily {
    const ALL: [Self; 2] = [Self::Point, Self::Polygon];

    fn name(self) -> &'static str {
        match self {
            Self::Point => "point",
            Self::Polygon => "polygon",
        }
    }

    fn plan_family(self) -> Family {
        match self {
            Self::Point => Family::Point,
            Self::Polygon => Family::Polygon,
        }
    }

    fn spatial_family_mask(self) -> u32 {
        match self {
            Self::Point => CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
            Self::Polygon => CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
        }
    }

    fn spatial_kind(self) -> u32 {
        match self {
            Self::Point => 1,
            Self::Polygon => 2,
        }
    }

    fn index(self) -> usize {
        match self {
            Self::Point => 0,
            Self::Polygon => 1,
        }
    }
}

fn geometry_is_null_projection_fixture(family: GeometryIsNullFamily) -> CugeoGeometryCudfOwnedProgramDesc {
    let schema = SchemaSnapshot {
        version: "native-geometry-is-null-projection:1".into(),
        inputs: vec![InputSchema {
            name: "input".into(),
            fields: vec![Field {
                id: FieldId(1),
                name: "geometry".into(),
                value_type: ValueType::geometry([family.plan_family()], true),
            }],
            shape: Shape::Relation,
            row_domain: "geometry-is-null-projection-rows".into(),
            active_geometry: Some(FieldId(1)),
            host: None,
        }],
        ..Default::default()
    };
    let environment = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut builder = EngineBuilder::new(&schema, &environment, &limits);
    let input = builder.read("input").expect("geometry IsNull read");
    let source = builder
        .source_field(&input, FieldId(1))
        .expect("geometry IsNull source field");
    let field = builder.field(&source).expect("geometry IsNull field");
    let is_null = builder
        .call(Operation::IsNull, &[&field])
        .expect("geometry IsNull call");
    let projected = builder
        .project(
            &input,
            &[
                ("geometry-is-null-first", &is_null),
                ("geometry-is-null-again", &is_null),
            ],
        )
        .expect("geometry IsNull duplicate projection");
    let plan = match builder
        .bind(&projected)
        .expect("bind geometry IsNull projection")
    {
        BindingOutcome::Bound { plan, .. } => plan,
        other => panic!("geometry IsNull projection did not bind: {other:#?}"),
    };
    owned_for_plan(&plan, false)
}

struct GeometryIsNullProgram {
    family: GeometryIsNullFamily,
    owned: CugeoGeometryCudfOwnedProgramDesc,
    handle: *mut CugeoGeometryCudfProgram,
    info: CugeoGeometryCudfProgramInfo,
}

impl GeometryIsNullProgram {
    fn result_fields(&self) -> &[CugeoGeometryCudfProgramField] {
        let boundary = self.owned.boundaries().last().unwrap();
        let offset = boundary.field_offset as usize;
        &self.owned.fields()[offset..offset + boundary.field_count as usize]
    }
}

#[derive(Clone, Copy)]
struct GeometryIsNullInput {
    family: GeometryIsNullFamily,
    table: *mut CugeoGeometryCudfTable,
    table_version: CugeoGeometryCudfIdentity,
    table_owner: CugeoGeometryCudfIdentity,
    row_domain_version: CugeoGeometryCudfIdentity,
    row_domain_owner: CugeoGeometryCudfIdentity,
}

type GeometryProfilerCall = unsafe extern "C" fn() -> i32;

struct GeometryIsNullProfiler {
    _library: Library,
    start: GeometryProfilerCall,
    stop: GeometryProfilerCall,
}

impl GeometryIsNullProfiler {
    fn load() -> Self {
        let path = env::var_os("CUGEO_GEOMETRY_CUDF_CUDART_LIBRARY")
            .unwrap_or_else(|| "libcudart.so.13".into());
        // SAFETY: the profile lane supplies the CUDA runtime used by the exact
        // native image, and the retained library outlives both copied symbols.
        let library = unsafe { Library::new(&path) }
            .unwrap_or_else(|error| panic!("failed to load CUDA profiler API: {error}"));
        // SAFETY: these CUDA Runtime profiler functions have a stable no-arg C
        // signature and the retained library keeps both symbols live.
        let start = *unsafe { library.get::<GeometryProfilerCall>(b"cudaProfilerStart\0") }
            .expect("CUDA runtime is missing cudaProfilerStart");
        // SAFETY: same lifetime and signature argument as `start`.
        let stop = *unsafe { library.get::<GeometryProfilerCall>(b"cudaProfilerStop\0") }
            .expect("CUDA runtime is missing cudaProfilerStop");
        Self {
            _library: library,
            start,
            stop,
        }
    }

    fn start(&self) {
        // SAFETY: this is the process-global CUDA profiler range API.
        let status = unsafe { (self.start)() };
        assert_eq!(status, 0, "cudaProfilerStart failed with {status}");
    }

    fn stop(&self) {
        // SAFETY: paired with a successful `start` in the same test thread.
        let status = unsafe { (self.stop)() };
        assert_eq!(status, 0, "cudaProfilerStop failed with {status}");
    }
}

struct GeometryIsNullLiveHarness {
    native: NativeApi,
    context: *mut CugeoGeometryCudfContext,
    context_info: CugeoGeometryCudfContextInfo,
    spatial: *mut CugeoGeometryCudaContext,
    programs: [GeometryIsNullProgram; 2],
    inputs: [GeometryIsNullInput; 2],
    spatial_host_baseline: u64,
    spatial_input_host_baseline: u64,
    owner_calls: Box<AtomicUsize>,
}

impl GeometryIsNullLiveHarness {
    fn new() -> Self {
        const MIB: u64 = 1024 * 1024;
        let native = NativeApi::load();
        let sdk = sdk_identity(&native);
        let (provider, profile) = (sdk.provider.as_slice(), sdk.profile.as_slice());
        let qualification = sdk.qualification;
        let spatial_component = sdk.component;

        let mut build = CugeoGeometryCudfBuildIdentityInfo {
            component_count: u32::MAX,
            reserved0: u32::MAX,
            components: ptr::NonNull::dangling().as_ptr(),
            complete_backend_digest: CugeoGeometryCudfDigest256 { bytes: [0xa5; 32] },
            reserved: [u64::MAX; 4],
            ..CugeoGeometryCudfBuildIdentityInfo::new()
        };
        let mut diag = diagnostic();
        assert_eq!(
            native.get_build_identity(&mut build, &mut diag),
            CUGEO_GEOMETRY_CUDF_SUCCESS
        );
        assert_eq!(build.component_count, CUGEO_GEOMETRY_CUDF_MAX_BUILD_COMPONENTS);
        assert!(!build.components.is_null());
        assert_eq!(build.reserved0, 0);
        assert_eq!(build.reserved, [0; 4]);
        assert_ne!(build.complete_backend_digest.bytes, [0; 32]);

        let context_desc = CugeoGeometryCudfContextDesc {
            device_ordinal: 0,
            pinned_host_policy: CUGEO_GEOMETRY_CUDF_PINNED_HOST_PROCESS_ENVELOPE,
            process_id: u64::from(std::process::id()),
            maximum_rows: 3,
            input_device_bytes: 8 * MIB,
            spatial_device_bytes: 64 * MIB,
            relational_device_bytes: 8 * MIB,
            export_device_bytes: MIB,
            composite_device_bytes: 81 * MIB + 16,
            pinned_host_bytes: MIB,
            device_memory_limit_bytes: 0,
            spatial_provider: CugeoGeometryCudfBytes {
                data: provider.as_ptr(),
                size: provider.len() as u64,
            },
            spatial_profile: CugeoGeometryCudfBytes {
                data: profile.as_ptr(),
                size: profile.len() as u64,
            },
            spatial_qualification_digest: qualification,
            complete_backend_digest: build.complete_backend_digest,
            device_allocator: ptr::null(),
            host_allocator: ptr::null(),
            ..CugeoGeometryCudfContextDesc::new()
        };
        let mut context = ptr::null_mut();
        diag = diagnostic();
        assert_eq!(
            native.create_context(&context_desc, &mut context, &mut diag),
            CUGEO_GEOMETRY_CUDF_SUCCESS,
            "geometry IsNull context creation diagnostic status {}",
            diag.status
        );
        assert!(!context.is_null());
        // Context creation wraps libcudf's process pinned resource in the
        // backend's pageable fallback; later native work must not replace it.
        native.capture_pinned_resource();
        let mut context_info = CugeoGeometryCudfContextInfo {
            device_ordinal: -1,
            pinned_host_policy: 0,
            process_id: 0,
            maximum_rows: 0,
            input_device_bytes: 0,
            spatial_device_bytes: 0,
            relational_device_bytes: 0,
            export_device_bytes: 0,
            composite_device_bytes: 0,
            pinned_host_bytes: 0,
            device_memory_limit_bytes: 0,
            cuda_context: 0,
            execution_stream: 0,
            context_identity: CugeoGeometryCudfIdentity::ZERO,
            spatial_qualification_digest: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
            complete_backend_digest: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
            ..CugeoGeometryCudfContextInfo::new()
        };
        diag = diagnostic();
        assert_eq!(
            native.context_info(context, &mut context_info, &mut diag),
            CUGEO_GEOMETRY_CUDF_SUCCESS
        );
        assert_eq!(context_info.device_ordinal, context_desc.device_ordinal);
        assert_eq!(context_info.maximum_rows, context_desc.maximum_rows);
        assert_ne!(context_info.cuda_context, 0);
        assert_ne!(context_info.execution_stream, 0);
        assert_ne!(context_info.context_identity, CugeoGeometryCudfIdentity::ZERO);
        assert_eq!(
            context_info.spatial_qualification_digest,
            context_desc.spatial_qualification_digest
        );
        assert_eq!(
            context_info.complete_backend_digest,
            context_desc.complete_backend_digest
        );
        assert_eq!(context_info.reserved, [0; 4]);

        let mut spatial = ptr::null_mut();
        diag = diagnostic();
        assert_eq!(
            native.borrow_cugeo_geometry_cuda(context, &mut spatial, &mut diag),
            CUGEO_GEOMETRY_CUDF_SUCCESS
        );
        assert!(!spatial.is_null());
        let spatial_baseline = native.spatial_memory_telemetry(spatial);
        let spatial_host_baseline = spatial_baseline.host_reserved_bytes;

        let mut programs = Vec::with_capacity(2);
        for family in GeometryIsNullFamily::ALL {
            let owned = geometry_is_null_projection_fixture(family);
            let operations = owned.operations();
            assert_eq!(operations.len(), 7, "geometry IsNull exact graph");
            assert_ne!(
                operations[2].subject_id,
                operations[4].subject_id,
                "separately lowered geometry IsNull expressions preserve provenance"
            );
            let mut descriptor = owned.descriptor();
            descriptor.required_backend_digest = build.complete_backend_digest;
            let mut handle = ptr::null_mut();
            diag = diagnostic();
            assert_eq!(
                native.compile_public(
                    b"cugeo_geometry_cudf_program_compile_records\0",
                    context,
                    &descriptor,
                    &mut handle,
                    &mut diag,
                ),
                CUGEO_GEOMETRY_CUDF_SUCCESS,
                "{} geometry IsNull compilation diagnostic status {}",
                family.name(),
                diag.status
            );
            assert!(!handle.is_null());
            let mut info = program_info(0);
            diag = diagnostic();
            assert_eq!(
                native.program_info(handle, &mut info, &mut diag),
                CUGEO_GEOMETRY_CUDF_SUCCESS
            );
            let program = GeometryIsNullProgram {
                family,
                owned,
                handle,
                info,
            };
            assert_eq!(program.result_fields().len(), 2);
            for field in program.result_fields() {
                assert_eq!(field.logical_type, CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN);
                assert_eq!(field.nullable, 0);
            }
            programs.push(program);
        }
        let programs: [GeometryIsNullProgram; 2] = programs.try_into().unwrap_or_else(|_| {
            panic!("geometry IsNull exact program count")
        });

        let owner_calls = Box::new(AtomicUsize::new(0));
        let owner_desc = CugeoGeometryCudfExternalOwnerDesc {
            state: ptr::from_ref(owner_calls.as_ref()).cast_mut().cast(),
            release: Some(counting_owner_callback),
            ..CugeoGeometryCudfExternalOwnerDesc::new()
        };
        let mut storage_owner = ptr::null_mut();
        diag = diagnostic();
        assert_eq!(
            native.create_external_owner(&owner_desc, &mut storage_owner, &mut diag),
            CUGEO_GEOMETRY_CUDF_SUCCESS
        );
        assert!(!storage_owner.is_null());

        let cuda_access = CugeoGeometryCudfCudaAccess {
            device_ordinal: context_info.device_ordinal,
            producer_kind: CUGEO_GEOMETRY_CUDF_PRODUCER_READY,
            cuda_context: context_info.cuda_context,
            producer_handle: 0,
            context_identity: context_info.context_identity,
            producer_identity: CugeoGeometryCudfIdentity::new(0, 0),
            ..CugeoGeometryCudfCudaAccess::new()
        };
        let mut inputs = Vec::with_capacity(2);
        for family in GeometryIsNullFamily::ALL {
            let mut states = [0_u8, 1, 2];
            let mut dimensions = [0_u8; 3];
            let mut coordinates = match family {
                GeometryIsNullFamily::Point => vec![
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0,
                ],
                GeometryIsNullFamily::Polygon => vec![
                    0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0,
                    0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                ],
            };
            let mut families = match family {
                GeometryIsNullFamily::Point => vec![],
                GeometryIsNullFamily::Polygon => vec![3_u8; 3],
            };
            let mut row_parts = match family {
                GeometryIsNullFamily::Point => vec![],
                GeometryIsNullFamily::Polygon => vec![0_u64, 0, 0, 1],
            };
            let mut part_rings = match family {
                GeometryIsNullFamily::Point => vec![],
                GeometryIsNullFamily::Polygon => vec![0_u64, 1],
            };
            let mut ring_coordinates = match family {
                GeometryIsNullFamily::Point => vec![],
                GeometryIsNullFamily::Polygon => vec![0_u64, 5],
            };
            let descriptor = CugeoGeometryCudaGeometryDesc {
                kind: family.spatial_kind(),
                flags: 0,
                rows: 3,
                parts: u64::from(family == GeometryIsNullFamily::Polygon),
                rings: u64::from(family == GeometryIsNullFamily::Polygon),
                vertices: if family == GeometryIsNullFamily::Point {
                    3
                } else {
                    5
                },
                coordinate_stride_bytes: 32,
                coordinates_bytes: std::mem::size_of_val(coordinates.as_slice()) as u64,
                states_bytes: states.len() as u64,
                dimensions_bytes: dimensions.len() as u64,
                families_bytes: families.len() as u64,
                row_parts_bytes: std::mem::size_of_val(row_parts.as_slice()) as u64,
                part_rings_bytes: std::mem::size_of_val(part_rings.as_slice()) as u64,
                ring_coordinates_bytes: std::mem::size_of_val(ring_coordinates.as_slice()) as u64,
                coordinates: coordinates.as_ptr(),
                states: states.as_ptr(),
                dimensions: dimensions.as_ptr(),
                families: if families.is_empty() {
                    ptr::null()
                } else {
                    families.as_ptr()
                },
                row_parts: if row_parts.is_empty() {
                    ptr::null()
                } else {
                    row_parts.as_ptr()
                },
                part_rings: if part_rings.is_empty() {
                    ptr::null()
                } else {
                    part_rings.as_ptr()
                },
                ring_coordinates: if ring_coordinates.is_empty() {
                    ptr::null()
                } else {
                    ring_coordinates.as_ptr()
                },
                identity: CugeoGeometryCudaGeometryIdentity {
                    hi: 100 + family.index() as u64,
                    lo: 0,
                    assurance_hi: 100 + family.index() as u64,
                    assurance_lo: 0,
                    assurance: 1,
                    srid: 0,
                    srid_mode: cugeo_geometry_cuda::raw::SRID_UNIFORM,
                },
                ..CugeoGeometryCudaGeometryDesc::new()
            };
            let mut cugeo_geometry_cuda_diag = CugeoGeometryCudaDiagnostic::new();
            let mut geometry = ptr::null_mut();
            assert_eq!(
                native.upload_geometry(spatial, &descriptor, &mut geometry, &mut cugeo_geometry_cuda_diag),
                0,
                "{} geometry upload diagnostic status {}",
                family.name(),
                cugeo_geometry_cuda_diag.status
            );
            assert!(!geometry.is_null());

            let identity_base = 700 + 20 * family.index() as u64;
            let row_domain_version = CugeoGeometryCudfIdentity::new(identity_base, identity_base + 1);
            let row_domain_owner = CugeoGeometryCudfIdentity::new(identity_base + 2, identity_base + 3);
            let table_version = CugeoGeometryCudfIdentity::new(identity_base + 4, identity_base + 5);
            let table_owner = CugeoGeometryCudfIdentity::new(identity_base + 6, identity_base + 7);
            let table_desc = CugeoGeometryCudfTableDesc {
                input_id: CugeoGeometryCudfBytes {
                    data: b"input".as_ptr(),
                    size: 5,
                },
                row_domain_name: CugeoGeometryCudfBytes {
                    data: b"geometry-is-null-projection-rows".as_ptr(),
                    size: 32,
                },
                row_count: 3,
                column_count: 0,
                columns: ptr::null(),
                table_version,
                table_owner,
                row_domain_version,
                row_domain_owner,
                ..CugeoGeometryCudfTableDesc::new()
            };
            let read = &programs[family.index()].owned.operations()[0];
            let stage = &programs[family.index()].owned.stages()[read.stage_id as usize];
            let boundary =
                &programs[family.index()].owned.boundaries()[stage.output_boundary_id as usize];
            let field = &programs[family.index()].owned.fields()[boundary.field_offset as usize];
            let sidecar = [CugeoGeometryCudfProviderGeometrySidecarDesc {
                field_id: 1,
                logical_type: CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY,
                decimal_precision: field.decimal_precision,
                decimal_scale: field.decimal_scale,
                time_unit: field.time_unit,
                timestamp_adjusted_to_utc: field.timestamp_adjusted_to_utc,
                nullable: 1,
                layout: CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR,
                field_name: CugeoGeometryCudfBytes {
                    data: b"geometry".as_ptr(),
                    size: 8,
                },
                type_digest: field.type_digest,
                family_mask: family.spatial_family_mask(),
                axes: CUGEO_GEOMETRY_CUDF_AXES_XY,
                srid: 0,

                row_count: 3,
                provider_object: geometry.cast(),

                provider_object_kind: 1,
                provider_object_version: 1,
                provider_identity: spatial_component,
                qualification_identity: qualification,
                geometry_version: CugeoGeometryCudfIdentity::new(100 + family.index() as u64, 0),
                geometry_owner: CugeoGeometryCudfIdentity::new(identity_base + 10, identity_base + 11),
                row_domain_version,
                row_domain_owner,
                storage_owner,
                cuda: &cuda_access,
                ..CugeoGeometryCudfProviderGeometrySidecarDesc::new()
            }];
            let provider_desc = CugeoGeometryCudfProviderSpatialTableDesc {
                table: &table_desc,
                geometry_count: 1,
                geometries: sidecar.as_ptr(),
                ..CugeoGeometryCudfProviderSpatialTableDesc::new()
            };
            let mut table = ptr::null_mut();
            diag = diagnostic();
            assert_eq!(
                native.import_provider_spatial_table(
                    context,
                    &provider_desc,
                    &mut table,
                    &mut diag,
                ),
                CUGEO_GEOMETRY_CUDF_SUCCESS,
                "{} geometry import diagnostic status {}",
                family.name(),
                diag.status
            );
            assert!(!table.is_null());
            native.release_geometry(geometry);
            states.fill(u8::MAX);
            dimensions.fill(u8::MAX);
            coordinates.fill(f64::NAN);
            families.fill(u8::MAX);
            row_parts.fill(u64::MAX);
            part_rings.fill(u64::MAX);
            ring_coordinates.fill(u64::MAX);
            inputs.push(GeometryIsNullInput {
                family,
                table,
                table_version,
                table_owner,
                row_domain_version,
                row_domain_owner,
            });
        }
        native.release_external_owner(storage_owner);
        assert_eq!(owner_calls.load(Ordering::Acquire), 0);
        let inputs: [GeometryIsNullInput; 2] = inputs
            .try_into()
            .unwrap_or_else(|_| panic!("geometry IsNull exact input count"));
        let memory = native.context_memory_telemetry(context);
        assert_eq!(memory.live_input_reservations, 2);
        assert_eq!(memory.live_queries, 0);
        assert_eq!(memory.live_result_reservations, 0);
        let spatial_memory = native.spatial_memory_telemetry(spatial);
        let spatial_input_host_baseline = spatial_memory.host_reserved_bytes;
        // The uploaded inputs are the child's own device bytes. Its host
        // reservations grow only by shared-page descriptors, which a child
        // allocating through the context's pool (256-byte allocations,
        // cugeo_geometry_cuda_device_allocator) does not create.
        assert!(spatial_memory.owned_device_bytes > spatial_baseline.owned_device_bytes);
        assert!(spatial_input_host_baseline >= spatial_host_baseline);
        assert_eq!(spatial_memory.device_ordinal, context_info.device_ordinal);

        Self {
            native,
            context,
            context_info,
            spatial,
            programs,
            inputs,
            spatial_host_baseline,
            spatial_input_host_baseline,
            owner_calls,
        }
    }

    fn spatial_host_baseline(&self) -> u64 {
        self.spatial_host_baseline
    }

    fn spatial_input_host_baseline(&self) -> u64 {
        self.spatial_input_host_baseline
    }

    fn with_execute_desc<T>(
        &self,
        family: GeometryIsNullFamily,
        nonce: u64,
        call: impl FnOnce(&CugeoGeometryCudfExecuteDesc) -> T,
    ) -> T {
        const MIB: u64 = 1024 * 1024;
        let input = &self.inputs[family.index()];
        assert_eq!(input.family, family);
        let execution_input = CugeoGeometryCudfExecutionInput {
            input_id: CugeoGeometryCudfBytes {
                data: b"input".as_ptr(),
                size: 5,
            },
            read_id: sole_read(&self.programs[family.index()].owned),
            table: input.table,
            table_version: input.table_version,
            table_owner: input.table_owner,
            ..CugeoGeometryCudfExecutionInput::new()
        };
        let envelope_bytes = [0, 0, MIB, MIB];
        let envelopes = std::array::from_fn::<_, 4, _>(|index| CugeoGeometryCudfMemoryEnvelope {
            domain: CUGEO_GEOMETRY_CUDF_MEMORY_INPUT + index as u32,
            bytes: envelope_bytes[index],
            ..CugeoGeometryCudfMemoryEnvelope::new()
        });
        let program = &self.programs[family.index()];
        assert_eq!(program.family, family);
        let descriptor = CugeoGeometryCudfExecuteDesc {
            input_count: 1,
            inputs: &execution_input,
            envelope_count: envelopes.len() as u64,
            envelopes: envelopes.as_ptr(),
            parameter_count: 0,
            parameters: ptr::null(),
            expected_program_identity: program.info.program_identity,
            result_version: CugeoGeometryCudfIdentity::new(800 + nonce, 900 + nonce),
            result_owner: CugeoGeometryCudfIdentity::new(1_000 + nonce, 1_100 + nonce),
            result_row_domain_version: input.row_domain_version,
            result_row_domain_owner: input.row_domain_owner,
            result_contract: CugeoGeometryCudfResultContractIdentity {

                algorithm: CUGEO_GEOMETRY_CUDF_DIGEST_SHA256,
                result_contract: program.info.result_contract_digest,
                physical_program_seal: program.info.physical_program_seal,
            },
            ..CugeoGeometryCudfExecuteDesc::new()
        };
        call(&descriptor)
    }

    fn execute(
        &self,
        family: GeometryIsNullFamily,
        nonce: u64,
        profiler: Option<&GeometryIsNullProfiler>,
    ) -> *mut CugeoGeometryCudfResult {
        self.with_execute_desc(family, nonce, |descriptor| {
            let mut result = ptr::null_mut();
            let mut diag = diagnostic();
            if let Some(profiler) = profiler {
                profiler.start();
            }
            let status = self.native.execute(
                self.context,
                self.programs[family.index()].handle,
                descriptor,
                &mut result,
                &mut diag,
            );
            if let Some(profiler) = profiler {
                profiler.stop();
            }
            let message = diag
                .message
                .iter()
                .copied()
                .take_while(|byte| *byte != 0)
                .map(|byte| byte.to_ne_bytes()[0])
                .collect::<Vec<_>>();
            assert_eq!(
                status,
                CUGEO_GEOMETRY_CUDF_SUCCESS,
                "{} geometry IsNull execute diagnostic status {}: {}",
                family.name(),
                diag.status,
                String::from_utf8_lossy(&message)
            );
            assert!(!result.is_null());
            result
        })
    }

    fn execute_failure(
        &self,
        family: GeometryIsNullFamily,
        nonce: u64,
        failure_stage: u32,
    ) {
        self.with_execute_desc(family, nonce, |descriptor| {
            let mut diag = diagnostic();
            assert_eq!(
                self.native.execute_fail_result_state_once(
                    self.context,
                    self.programs[family.index()].handle,
                    descriptor,
                    failure_stage,
                    &mut diag,
                ),
                CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                "{} geometry IsNull result-state failure stage {failure_stage}",
                family.name()
            );
            assert_eq!(diag.status, CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
        });
    }

    fn assert_cuda_result(&self, family: GeometryIsNullFamily, result: *mut CugeoGeometryCudfResult) {
        let cuda = CudaDriver::load();
        let consumer_stream = cuda.create_stream(self.context_info.cuda_context);
        let consumer = CugeoGeometryCudfCudaConsumer {
            device_ordinal: self.context_info.device_ordinal,
            cuda_context: self.context_info.cuda_context,
            consumer_stream,
            context_identity: self.context_info.context_identity,
            ..CugeoGeometryCudfCudaConsumer::new()
        };
        let mut view = CugeoGeometryCudfTableView {
            shape: 0,
            row_count: 0,
            column_count: 0,
            columns: ptr::null(),
            contract: CugeoGeometryCudfResultContractIdentity {

                algorithm: 0,
                result_contract: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
                physical_program_seal: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
            },
            ..CugeoGeometryCudfTableView::new()
        };
        let mut lease = ptr::null_mut();
        let mut diag = diagnostic();
        assert_eq!(
            self.native
                .borrow_result_cuda(result, &consumer, &mut view, &mut lease, &mut diag),
            CUGEO_GEOMETRY_CUDF_SUCCESS,
            "{} geometry IsNull CUDA borrow diagnostic status {}",
            family.name(),
            diag.status
        );
        assert!(!lease.is_null());
        assert_eq!(view.shape, CUGEO_GEOMETRY_CUDF_SHAPE_RELATION);
        assert_eq!(view.row_count, 3);
        assert_eq!(view.column_count, 2);
        assert_eq!(
            view.contract,
            CugeoGeometryCudfResultContractIdentity {

                algorithm: CUGEO_GEOMETRY_CUDF_DIGEST_SHA256,
                result_contract: self.programs[family.index()].info.result_contract_digest,
                physical_program_seal: self.programs[family.index()].info.physical_program_seal,
            }
        );
        // SAFETY: the live lease retains exactly the two reported columns.
        let columns = unsafe { std::slice::from_raw_parts(view.columns, 2) };
        for column in columns {
            assert_eq!(column.logical_type, CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN);
            assert_eq!(column.nullable, 0);
            assert_eq!(column.row_count, 3);
            assert_eq!(column.values_bytes, 3);
            assert!(!column.values.is_null());
            assert_eq!(column.validity.encoding, CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID);
            assert!(column.validity.data.is_null());
            assert_eq!(column.validity.byte_length, 0);
        }
        diag = diagnostic();
        assert_eq!(
            self.native.release_result_lease(lease, &mut diag),
            CUGEO_GEOMETRY_CUDF_SUCCESS
        );
        cuda.destroy_stream(self.context_info.cuda_context, consumer_stream);
    }

    fn assert_host_result(&self, family: GeometryIsNullFamily, result: *mut CugeoGeometryCudfResult) {
        let fields = self.programs[family.index()].result_fields();
        let mut first = [0xff_u8; 3];
        let mut second = [0xff_u8; 3];
        let mut columns = [
            CugeoGeometryCudfMutableHostColumnDesc {
                field_id: fields[0].field_id,
                logical_type: fields[0].logical_type,
                decimal_precision: fields[0].decimal_precision,
                decimal_scale: fields[0].decimal_scale,
                time_unit: fields[0].time_unit,
                timestamp_adjusted_to_utc: fields[0].timestamp_adjusted_to_utc,
                type_digest: fields[0].type_digest,
                nullable: fields[0].nullable,
                layout: CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
                field_name: fields[0].name,
                row_count: 3,
                values: first.as_mut_ptr().cast(),
                values_bytes: first.len() as u64,
                text_offsets: ptr::null_mut(),
                text_offsets_bytes: 0,
                text_chars: ptr::null_mut(),
                text_chars_bytes: 0,
                validity: ptr::null_mut(),
                validity_bytes: 0,
                ..CugeoGeometryCudfMutableHostColumnDesc::new()
            },
            CugeoGeometryCudfMutableHostColumnDesc {
                field_id: fields[1].field_id,
                logical_type: fields[1].logical_type,
                decimal_precision: fields[1].decimal_precision,
                decimal_scale: fields[1].decimal_scale,
                time_unit: fields[1].time_unit,
                timestamp_adjusted_to_utc: fields[1].timestamp_adjusted_to_utc,
                type_digest: fields[1].type_digest,
                nullable: fields[1].nullable,
                layout: CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
                field_name: fields[1].name,
                row_count: 3,
                values: second.as_mut_ptr().cast(),
                values_bytes: second.len() as u64,
                text_offsets: ptr::null_mut(),
                text_offsets_bytes: 0,
                text_chars: ptr::null_mut(),
                text_chars_bytes: 0,
                validity: ptr::null_mut(),
                validity_bytes: 0,
                ..CugeoGeometryCudfMutableHostColumnDesc::new()
            },
        ];
        let mut output = CugeoGeometryCudfMutableHostTableDesc {
            shape: CUGEO_GEOMETRY_CUDF_SHAPE_RELATION,
            row_count: 3,
            column_count: 2,
            columns: columns.as_mut_ptr(),
            ..CugeoGeometryCudfMutableHostTableDesc::new()
        };
        let mut diag = diagnostic();
        assert_eq!(
            self.native.result_to_host(result, &mut output, &mut diag),
            CUGEO_GEOMETRY_CUDF_SUCCESS,
            "{} geometry IsNull host export diagnostic status {}",
            family.name(),
            diag.status
        );
        assert_eq!(first, [1, 0, 0]);
        assert_eq!(second, first);
    }

    fn release_caller_handles(&mut self) {
        for input in &mut self.inputs {
            if !input.table.is_null() {
                self.native.release_table(input.table);
                input.table = ptr::null_mut();
            }
        }
        for program in &mut self.programs {
            if !program.handle.is_null() {
                self.native.release_program(program.handle);
                program.handle = ptr::null_mut();
            }
        }
    }

    fn finish(mut self) {
        self.release_caller_handles();
        assert_eq!(self.owner_calls.load(Ordering::Acquire), 1);
        let memory = self.native.context_memory_telemetry(self.context);
        assert_eq!(memory.live_input_reservations, 0);
        assert_eq!(memory.live_queries, 0);
        assert_eq!(memory.live_result_reservations, 0);
        assert_eq!(memory.live_export_reservations, 0);
        assert_eq!(memory.live_export_resource_adaptors, 0);
        assert_eq!(
            self.native.spatial_memory_telemetry(self.spatial).host_reserved_bytes,
            self.spatial_host_baseline()
        );
        self.native.verify_pinned_resource();
        self.native.release_context(self.context);
    }
}

fn geometry_is_null_profile_family() -> Option<GeometryIsNullFamily> {
    let value = env::var_os("CUGEO_GEOMETRY_CUDF_GEOMETRY_IS_NULL_PROFILE_FAMILY")?;
    match value.to_str() {
        Some("point") => Some(GeometryIsNullFamily::Point),
        Some("polygon") => Some(GeometryIsNullFamily::Polygon),
        _ => panic!(
            "CUGEO_GEOMETRY_CUDF_GEOMETRY_IS_NULL_PROFILE_FAMILY must be exactly `point` or `polygon`"
        ),
    }
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run by the cugeo-geometry-cudf ctests (run_rust_public_dso_test.py)"]
fn native_live_geometry_is_null_executes_reuses_and_exports() {
    let selected = geometry_is_null_profile_family();
    let mut harness = GeometryIsNullLiveHarness::new();
    let profiler = selected.map(|_| GeometryIsNullProfiler::load());
    let families = selected.map_or_else(
        || GeometryIsNullFamily::ALL.to_vec(),
        |family| vec![family],
    );
    let mut results = Vec::with_capacity(families.len());
    for (index, family) in families.iter().copied().enumerate() {
        let result = harness.execute(family, 10 + index as u64, profiler.as_ref());
        assert_eq!(
            harness
                .native
                .spatial_memory_telemetry(harness.spatial)
                .host_reserved_bytes,
            harness.spatial_input_host_baseline(),
            "a published result retains no geometry row-state lease"
        );
        results.push((family, result));
    }
    // The results stay readable after the caller releases its tables and
    // programs. Whether the input owner has run while a result is live is
    // unspecified (api.h); it runs once, by the time the results are released.
    harness.release_caller_handles();
    assert!(harness.owner_calls.load(Ordering::Acquire) <= 1);
    assert_eq!(
        harness
            .native
            .spatial_memory_telemetry(harness.spatial)
            .host_reserved_bytes,
        harness.spatial_host_baseline()
    );
    for (family, result) in &results {
        harness.assert_cuda_result(*family, *result);
        harness.assert_host_result(*family, *result);
        if selected.is_some() {
            println!(
                "phase5-geometry-is-null-profile-v1 family={} rows=3 columns=2 source_row_states=null-empty-nonempty result=correct",
                family.name()
            );
        }
    }
    for (_, result) in results {
        harness.native.release_result(result);
        assert_eq!(
            harness
                .native
                .spatial_memory_telemetry(harness.spatial)
                .host_reserved_bytes,
            harness.spatial_host_baseline()
        );
    }
    harness.finish();
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run by the cugeo-geometry-cudf ctests (run_rust_public_dso_test.py)"]
fn native_live_geometry_is_null_failure_rolls_back_and_same_context_retries() {
    let mut harness = GeometryIsNullLiveHarness::new();
    let initial = harness.native.context_memory_telemetry(harness.context);
    let mut nonce = 100_u64;
    for family in GeometryIsNullFamily::ALL {
        for failure_stage in [
            CUGEO_GEOMETRY_CUDF_TEST_RESULT_FAIL_CONSTRUCTION_EVENT_CREATE,
            CUGEO_GEOMETRY_CUDF_TEST_RESULT_FAIL_CONSTRUCTION_EVENT_RECORD,
        ] {
            let before = harness.native.context_memory_telemetry(harness.context);
            harness.execute_failure(family, nonce, failure_stage);
            nonce += 1;
            let failed = harness.native.context_memory_telemetry(harness.context);
            assert_eq!(failed.live_queries, 0);
            assert_eq!(failed.live_result_reservations, 0);
            assert_eq!(failed.live_export_reservations, 0);
            assert_eq!(failed.live_input_reservations, 2);
            assert_eq!(failed.admitted_queries, before.admitted_queries + 1);
            assert_eq!(
                failed.published_result_reservations,
                before.published_result_reservations + 1
            );
            assert_eq!(
                failed.retired_result_reservations,
                before.retired_result_reservations + 1
            );
            assert_eq!(
                harness
                    .native
                    .spatial_memory_telemetry(harness.spatial)
                    .host_reserved_bytes,
                harness.spatial_input_host_baseline(),
                "a failed execution retains no geometry row-state lease"
            );
            assert_eq!(harness.owner_calls.load(Ordering::Acquire), 0);

            let retry = harness.execute(family, nonce, None);
            nonce += 1;
            assert_eq!(
                harness
                    .native
                    .spatial_memory_telemetry(harness.spatial)
                    .host_reserved_bytes,
                harness.spatial_input_host_baseline()
            );
            harness.assert_cuda_result(family, retry);
            harness.assert_host_result(family, retry);
            harness.native.release_result(retry);
            assert_eq!(
                harness
                    .native
                    .spatial_memory_telemetry(harness.spatial)
                    .host_reserved_bytes,
                harness.spatial_input_host_baseline()
            );
        }
    }
    let completed = harness.native.context_memory_telemetry(harness.context);
    assert_eq!(completed.admitted_queries, initial.admitted_queries + 8);
    assert_eq!(completed.published_result_reservations, 8);
    assert_eq!(completed.retired_result_reservations, 8);
    harness.release_caller_handles();
    assert_eq!(harness.owner_calls.load(Ordering::Acquire), 1);
    harness.finish();
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run by the cugeo-geometry-cudf ctests (run_rust_public_dso_test.py)"]
fn native_live_geometry_is_null_arrow_libcudf_lifetimes() {
    let mut harness = GeometryIsNullLiveHarness::new();
    let cuda = CudaDriver::load();
    let mut nonce = 300_u64;
    for family in GeometryIsNullFamily::ALL {
        let result = harness.execute(family, nonce, None);
        nonce += 1;
        let stream = cuda.create_stream(harness.context_info.cuda_context);
        let consumer = CugeoGeometryCudfCudaConsumer {
            device_ordinal: harness.context_info.device_ordinal,
            cuda_context: harness.context_info.cuda_context,
            consumer_stream: stream,
            context_identity: harness.context_info.context_identity,
            ..CugeoGeometryCudfCudaConsumer::new()
        };
        let mut schema = ArrowSchema::default();
        let mut device = ArrowDeviceArray::default();
        let mut diag = diagnostic();
        assert_eq!(
            harness.native.export_result_arrow_device(
                result,
                &consumer,
                &mut schema,
                &mut device,
                &mut diag,
            ),
            CUGEO_GEOMETRY_CUDF_SUCCESS,
            "{} geometry IsNull Arrow export diagnostic status {}",
            family.name(),
            diag.status
        );
        assert_eq!(device.device_id, i64::from(harness.context_info.device_ordinal));
        assert_eq!(device.device_type, ARROW_DEVICE_CUDA);
        assert!(!device.sync_event.is_null());
        assert_eq!(device.array.length, 3);
        assert_eq!(device.array.null_count, 0);
        assert_eq!(device.array.n_buffers, 1);
        assert_eq!(device.array.n_children, 2);
        assert_eq!(schema.n_children, 2);
        assert!(schema.release.is_some());
        assert!(device.array.release.is_some());
        // SAFETY: both live roots retain their exact two child arrays.
        let schema_children = unsafe { std::slice::from_raw_parts(schema.children, 2) };
        // SAFETY: same retained-root argument for the device children.
        let array_children = unsafe { std::slice::from_raw_parts(device.array.children, 2) };
        let fields = harness.programs[family.index()].result_fields();
        for index in 0..2 {
            // SAFETY: both child slots are non-null and retained by their roots.
            let schema_child = unsafe { &*schema_children[index] };
            // SAFETY: same retained-root argument for the device child.
            let array_child = unsafe { &*array_children[index] };
            assert_eq!(unsafe { CStr::from_ptr(schema_child.format) }.to_bytes(), b"b");
            let expected_name = unsafe {
                std::slice::from_raw_parts(fields[index].name.data, fields[index].name.size as usize)
            };
            assert_eq!(
                unsafe { CStr::from_ptr(schema_child.name) }.to_bytes(),
                expected_name
            );
            assert_eq!(schema_child.flags, 0);
            assert_eq!(array_child.length, 3);
            assert_eq!(array_child.null_count, 0);
            assert_eq!(array_child.n_buffers, 2);
            // SAFETY: primitive Arrow children expose validity and values.
            let buffers = unsafe { std::slice::from_raw_parts(array_child.buffers, 2) };
            assert!(buffers[0].is_null());
            assert!(!buffers[1].is_null());
        }
        harness.native.release_result(result);
        assert_eq!(
            harness
                .native
                .spatial_memory_telemetry(harness.spatial)
                .host_reserved_bytes,
            harness.spatial_input_host_baseline(),
            "Arrow roots retain the inputs, not a geometry lease, after result release"
        );

        let mut first = [0xff_u8; 3];
        let mut second = [0xff_u8; 3];
        let mut first_validity = [0xff_u8; 3];
        let mut second_validity = [0xff_u8; 3];
        let mut host_columns = [
            CugeoGeometryCudfMutableHostColumnDesc {
                field_id: fields[0].field_id,
                logical_type: fields[0].logical_type,
                decimal_precision: fields[0].decimal_precision,
                decimal_scale: fields[0].decimal_scale,
                time_unit: fields[0].time_unit,
                timestamp_adjusted_to_utc: fields[0].timestamp_adjusted_to_utc,
                type_digest: fields[0].type_digest,
                nullable: fields[0].nullable,
                layout: CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
                field_name: fields[0].name,
                row_count: 3,
                values: first.as_mut_ptr().cast(),
                values_bytes: 3,
                text_offsets: ptr::null_mut(),
                text_offsets_bytes: 0,
                text_chars: ptr::null_mut(),
                text_chars_bytes: 0,
                validity: first_validity.as_mut_ptr(),
                validity_bytes: 3,
                ..CugeoGeometryCudfMutableHostColumnDesc::new()
            },
            CugeoGeometryCudfMutableHostColumnDesc {
                field_id: fields[1].field_id,
                logical_type: fields[1].logical_type,
                decimal_precision: fields[1].decimal_precision,
                decimal_scale: fields[1].decimal_scale,
                time_unit: fields[1].time_unit,
                timestamp_adjusted_to_utc: fields[1].timestamp_adjusted_to_utc,
                type_digest: fields[1].type_digest,
                nullable: fields[1].nullable,
                layout: CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
                field_name: fields[1].name,
                row_count: 3,
                values: second.as_mut_ptr().cast(),
                values_bytes: 3,
                text_offsets: ptr::null_mut(),
                text_offsets_bytes: 0,
                text_chars: ptr::null_mut(),
                text_chars_bytes: 0,
                validity: second_validity.as_mut_ptr(),
                validity_bytes: 3,
                ..CugeoGeometryCudfMutableHostColumnDesc::new()
            },
        ];
        let mut host = CugeoGeometryCudfMutableHostTableDesc {
            shape: CUGEO_GEOMETRY_CUDF_SHAPE_RELATION,
            row_count: 3,
            column_count: 2,
            columns: host_columns.as_mut_ptr(),
            ..CugeoGeometryCudfMutableHostTableDesc::new()
        };
        diag = diagnostic();
        assert_eq!(
            harness.native.consume_arrow_device_with_cudf(
                &schema,
                &device,
                stream,
                &mut host,
                &mut diag,
            ),
            CUGEO_GEOMETRY_CUDF_SUCCESS,
            "{} geometry IsNull libcudf consumer diagnostic status {}",
            family.name(),
            diag.status
        );
        assert_eq!(first, [1, 0, 0]);
        assert_eq!(second, first);
        assert_eq!(first_validity, [1, 1, 1]);
        assert_eq!(second_validity, first_validity);
        let schema_release = schema.release.unwrap();
        let array_release = device.array.release.unwrap();
        match family {
            GeometryIsNullFamily::Point => {
                // SAFETY: first and only release of the schema root.
                unsafe { schema_release(&mut schema) };
                assert_eq!(
                    harness
                        .native
                        .spatial_memory_telemetry(harness.spatial)
                        .host_reserved_bytes,
                    harness.spatial_input_host_baseline()
                );
                // SAFETY: first and only release of the device root.
                unsafe { array_release(&mut device.array) };
            }
            GeometryIsNullFamily::Polygon => {
                // SAFETY: exercise the independent roots in the opposite order.
                unsafe { array_release(&mut device.array) };
                assert_eq!(
                    harness
                        .native
                        .spatial_memory_telemetry(harness.spatial)
                        .host_reserved_bytes,
                    harness.spatial_input_host_baseline()
                );
                // SAFETY: first and only release of the schema root.
                unsafe { schema_release(&mut schema) };
            }
        }
        assert!(schema.release.is_none());
        assert!(device.array.release.is_none());
        assert_eq!(
            harness
                .native
                .spatial_memory_telemetry(harness.spatial)
                .host_reserved_bytes,
            harness.spatial_input_host_baseline()
        );
        let retired = harness.native.context_memory_telemetry(harness.context);
        assert_eq!(retired.live_result_reservations, 0);
        assert_eq!(retired.live_export_reservations, 0);
        assert_eq!(retired.live_export_resource_adaptors, 0);

        let retry = harness.execute(family, nonce, None);
        nonce += 1;
        harness.assert_host_result(family, retry);
        harness.native.release_result(retry);
        assert_eq!(
            harness
                .native
                .spatial_memory_telemetry(harness.spatial)
                .host_reserved_bytes,
            harness.spatial_input_host_baseline()
        );
        cuda.destroy_stream(harness.context_info.cuda_context, stream);
    }
    harness.release_caller_handles();
    assert_eq!(harness.owner_calls.load(Ordering::Acquire), 1);
    harness.finish();
}

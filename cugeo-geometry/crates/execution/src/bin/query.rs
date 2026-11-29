// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_execution::query_cli::{
    apply_query_process_defaults, execute_local_file_query_with_options, load_request, parse_args,
    write_tsv, CliFailure, NativeQueryBootstrap, ParseOutcome, USAGE,
};

fn main() {
    // Still single-threaded: nothing has read the environment yet.
    apply_query_process_defaults();
    if let Err(failure) = run() {
        eprintln!("{}", failure.record());
        std::process::exit(failure.kind().exit_status());
    }
}

fn run() -> Result<(), CliFailure> {
    let config = match parse_args(std::env::args_os().skip(1)).map_err(CliFailure::Usage)? {
        ParseOutcome::Help => {
            print!("{USAGE}");
            return Ok(());
        }
        ParseOutcome::Run(config) => config,
    };

    let select = config.select;
    let unique_keys = config.unique_keys.clone();
    let device_memory_limit_bytes = config.device_memory_limit_bytes;
    let device_reserve = config.device_reserve;
    #[cfg(feature = "test-device-allocator")]
    let device_allocator_library = config.device_allocator_library.clone();
    let request = load_request(config).map_err(CliFailure::Input)?;
    #[allow(unused_mut)]
    let mut bootstrap = NativeQueryBootstrap::from_process_env().map_err(CliFailure::Run)?;
    #[cfg(feature = "test-device-allocator")]
    {
        bootstrap.device_allocator_library = device_allocator_library;
    }
    let work = (|| {
        let result = execute_local_file_query_with_options(
            &request,
            &bootstrap,
            &[],
            select,
            &unique_keys,
            device_memory_limit_bytes,
            device_reserve,
        )
        .map_err(CliFailure::Run)?;
        let stdout = std::io::stdout();
        write_tsv(&result, stdout.lock()).map_err(CliFailure::Run)
    })();
    let trim = bootstrap
        .trim_io_pinned_cache(0)
        .map(|_| ())
        .map_err(CliFailure::Run);
    match (work, trim) {
        (Err(primary), Err(secondary)) => {
            eprintln!("{{\"query_cleanup_error\":{}}}", secondary.record());
            Err(primary)
        }
        (Err(primary), Ok(())) => Err(primary),
        (Ok(()), trim) => trim,
    }
}

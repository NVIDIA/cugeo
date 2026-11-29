// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn configure_elf_exports(contract: &ProductionContract) {
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux") {
        return;
    }
    let header =
        fs::read_to_string("include/cugeo/raster/raster.h").expect("read public C ABI header");
    let header = strip_c_comments(&header);
    let mut symbols = Vec::new();
    let bytes = header.as_bytes();
    let mut offset = 0;
    while let Some(relative) = header[offset..].find("cugeo_raster_") {
        let start = offset + relative;
        let mut end = start + "cugeo_raster_".len();
        while end < bytes.len() && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_') {
            end += 1;
        }
        let mut next = end;
        while next < bytes.len() && bytes[next].is_ascii_whitespace() {
            next += 1;
        }
        if next < bytes.len()
            && bytes[next] == b'('
            && bytes
                .get(start + "cugeo_raster_".len())
                .is_some_and(u8::is_ascii_lowercase)
            && header[..start]
                .rfind([';', '{', '}'])
                .map_or(&header[..start], |boundary| &header[boundary + 1..start])
                .contains("CUGEO_RASTER_API")
        {
            symbols.push(header[start..end].to_owned());
        }
        offset = end;
    }
    symbols.sort();
    symbols.dedup();
    assert!(!symbols.is_empty(), "public C ABI header has no functions");
    let experimental_symbols = env::var_os("CARGO_FEATURE_NPP")
        .is_some()
        .then(|| vec!["cugeo_raster_npp_affine_u16"])
        .unwrap_or_default();
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    let elf_version = contract.required("elf.version");
    assert!(
        !elf_version.is_empty()
            && elf_version
                .bytes()
                .all(|byte| { byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.') }),
        "elf.version contains characters unsafe for a GNU version map"
    );
    let allowlist = out.join("cugeo_raster.exports");
    let mut contents = symbols.join("\n");
    contents.push('\n');
    fs::write(&allowlist, contents).expect("write ELF public-symbol allowlist");
    let version_map = out.join("cugeo_raster.map");
    let mut map = format!("{elf_version} {{\n  global:\n");
    for symbol in &symbols {
        map.push_str("    ");
        map.push_str(symbol);
        map.push_str(";\n");
    }
    if experimental_symbols.is_empty() {
        map.push_str("  local:\n    *;\n};\n");
    } else {
        map.push_str("};\nCUGEO_RASTER_EXPERIMENTAL_0 {\n  global:\n");
        for symbol in &experimental_symbols {
            map.push_str("    ");
            map.push_str(symbol);
            map.push_str(";\n");
        }
        map.push_str(&format!("  local:\n    *;\n}} {elf_version};\n"));
    }
    fs::write(&version_map, map).expect("write ELF public-symbol version map");
    let dev_runpaths = out.join("cugeo-raster-dev-runpaths");
    fs::write(&dev_runpaths, "").expect("initialize ELF development RUNPATH list");
    let dev_link_libraries = out.join("cugeo-raster-dev-link-libraries");
    fs::write(&dev_link_libraries, "").expect("initialize ELF development link-library list");
    /* rustc supplies an anonymous visibility script for every cdylib. GNU ld
     * rejects combining that anonymous node with a named ABI node, so the
     * linker wrapper replaces only rustc's generated version-script argument
     * with this exact named map. This preserves local Rust implementation
     * symbols and gives consumers a stable CUGEO_RASTER_8.0 dependency. Cargo
     * emits only libcugeo_raster.so, so do not add a versioned SONAME until
     * packaging installs the matching file and symlink. */
    let wrapper_directory = write_elf_linker_wrapper(
        &out,
        &version_map,
        &dev_runpaths,
        &dev_link_libraries,
        elf_version,
    );
    println!("cargo:rustc-link-arg=-B{}", wrapper_directory.display());
    /* A driver that bypasses the matching ld wrapper must fail instead of
     * silently producing an unversioned library. Every generated wrapper
     * consumes exactly one otherwise-invalid sentinel. */
    println!("cargo:rustc-link-arg=-Wl,--cugeo-raster-version-wrapper-required");
    println!(
        "cargo:rustc-env=CUGEO_RASTER_ELF_EXPORT_ALLOWLIST={}",
        allowlist.display()
    );
}

#[cfg(unix)]
fn write_elf_linker_wrapper(
    out: &Path,
    version_map: &Path,
    dev_runpaths: &Path,
    dev_link_libraries: &Path,
    elf_version: &str,
) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;

    println!("cargo:rerun-if-env-changed=CUGEO_RASTER_REAL_LD");
    let target = env::var("TARGET").expect("TARGET");
    let target_key = target.replace('-', "_");
    let upper_target_key = target_key.to_ascii_uppercase();
    let driver = nonempty_env(&format!("CARGO_TARGET_{upper_target_key}_LINKER"))
        .or_else(|| nonempty_env("RUSTC_LINKER"))
        .unwrap_or_else(|| "cc".into());
    let default_linker = nonempty_env("CUGEO_RASTER_REAL_LD")
        .map(PathBuf::from)
        .and_then(|path| find_executable(&path))
        .or_else(|| linker_from_driver(&driver, "ld"))
        .and_then(|path| path.canonicalize().ok())
        .expect("resolve the ELF linker; set CUGEO_RASTER_REAL_LD for a custom toolchain");
    let directory = out.join("cugeo-raster-linker");
    fs::create_dir_all(&directory).expect("create ELF linker-wrapper directory");
    write_one_elf_linker_wrapper(
        &directory.join("ld"),
        &default_linker,
        version_map,
        dev_runpaths,
        dev_link_libraries,
        elf_version,
        fs::Permissions::from_mode(0o755),
    );
    for name in ["ld.bfd", "ld.gold", "ld.lld", "ld.mold"] {
        if let Some(linker) =
            linker_from_driver(&driver, name).and_then(|path| path.canonicalize().ok())
        {
            write_one_elf_linker_wrapper(
                &directory.join(name),
                &linker,
                version_map,
                dev_runpaths,
                dev_link_libraries,
                elf_version,
                fs::Permissions::from_mode(0o755),
            );
        } else {
            let wrapper = directory.join(name);
            fs::write(
                &wrapper,
                format!(
                    "#!/usr/bin/env bash\necho 'cugeo-raster: requested linker {name} is unavailable to the audited ELF version-map wrapper' >&2\nexit 1\n"
                ),
            )
            .expect("write unsupported ELF linker wrapper");
            fs::set_permissions(&wrapper, fs::Permissions::from_mode(0o755))
                .expect("make unsupported ELF linker wrapper executable");
        }
    }
    directory
}

#[cfg(unix)]
fn linker_from_driver(driver: &std::ffi::OsStr, name: &str) -> Option<PathBuf> {
    let output = Command::new(driver)
        .arg(format!("-print-prog-name={name}"))
        .output()
        .ok()
        .filter(|output| output.status.success())?;
    let path = PathBuf::from(String::from_utf8(output.stdout).ok()?.trim());
    find_executable(&path)
}

#[cfg(unix)]
fn write_one_elf_linker_wrapper(
    wrapper: &Path,
    linker: &Path,
    version_map: &Path,
    dev_runpaths: &Path,
    dev_link_libraries: &Path,
    elf_version: &str,
    permissions: fs::Permissions,
) {
    let script = format!(
        "#!/usr/bin/env bash\n\
         set -euo pipefail\n\
         arguments=()\n\
         rustc_scripts=0\n\
         sentinels=0\n\
         shared=0\n\
         for argument in \"$@\"; do\n\
           case \"$argument\" in\n\
             -shared|--shared)\n\
               shared=1\n\
               arguments+=(\"$argument\") ;;\n\
             --version-script=*)\n\
               candidate=${{argument#*=}}\n\
               first=$(sed -n '/[^[:space:]]/{{s/^[[:space:]]*//;p;q;}}' \"$candidate\")\n\
               if [[ \"$first\" != \"{{\" ]] || ! grep -q '^[[:space:]]*local:' \"$candidate\" || ! grep -q '^[[:space:]]*\\*;' \"$candidate\"; then\n\
                 echo \"cugeo-raster: refusing to replace unexpected version script $candidate\" >&2\n\
                 exit 1\n\
               fi\n\
               rustc_scripts=$((rustc_scripts + 1)) ;;\n\
             --no-undefined-version) ;;\n\
             --cugeo-raster-version-wrapper-required)\n\
               sentinels=$((sentinels + 1)) ;;\n\
             --default-symver)\n\
               echo \"cugeo-raster: --default-symver conflicts with {}\" >&2\n\
               exit 1 ;;\n\
             *) arguments+=(\"$argument\") ;;\n\
           esac\n\
         done\n\
         if [[ $rustc_scripts -eq 0 ]]; then\n\
           if [[ $sentinels -gt 1 ]]; then\n\
             echo \"cugeo-raster: found multiple version-wrapper sentinels\" >&2\n\
             exit 1\n\
           fi\n\
           if [[ $sentinels -eq 1 && $shared -eq 1 ]]; then\n\
             echo \"cugeo-raster: shared-object link has the version sentinel but no rustc cdylib map\" >&2\n\
             exit 1\n\
           fi\n\
           if [[ $sentinels -eq 1 && $shared -eq 0 && -s {} ]]; then\n\
             while IFS= read -r runpath; do\n\
               [[ -z \"$runpath\" ]] && continue\n\
               arguments+=(--enable-new-dtags -rpath \"$runpath\")\n\
             done < {}\n\
           fi\n\
           if [[ $sentinels -eq 1 && $shared -eq 0 && -s {} ]]; then\n\
             while IFS= read -r library; do\n\
               [[ -z \"$library\" ]] && continue\n\
               arguments+=(--no-as-needed \"-l$library\" --as-needed)\n\
             done < {}\n\
           fi\n\
           exec {} \"${{arguments[@]}}\"\n\
         fi\n\
         if [[ $rustc_scripts -ne 1 ]]; then\n\
           echo \"cugeo-raster: found multiple rustc anonymous cdylib version scripts\" >&2\n\
           exit 1\n\
         fi\n\
         if [[ $sentinels -ne 1 ]]; then\n\
           echo \"cugeo-raster: expected exactly one version-wrapper sentinel\" >&2\n\
           exit 1\n\
         fi\n\
         exec {} \"${{arguments[@]}}\" --version-script={} --no-undefined-version\n",
        elf_version,
        shell_quote(dev_runpaths),
        shell_quote(dev_runpaths),
        shell_quote(dev_link_libraries),
        shell_quote(dev_link_libraries),
        shell_quote(linker),
        shell_quote(linker),
        shell_quote(version_map),
    );
    fs::write(wrapper, script).expect("write ELF linker wrapper");
    fs::set_permissions(wrapper, permissions).expect("make ELF linker wrapper executable");
}

#[cfg(not(unix))]
fn write_elf_linker_wrapper(
    _out: &Path,
    _version_map: &Path,
    _dev_runpaths: &Path,
    _dev_link_libraries: &Path,
    _elf_version: &str,
) -> PathBuf {
    panic!("cross-compiling an ELF cdylib requires a Unix build host")
}

#[cfg(unix)]
fn shell_quote(path: &Path) -> String {
    format!("'{}'", path.to_string_lossy().replace('\'', "'\\''"))
}

fn strip_c_comments(source: &str) -> String {
    let mut output = String::with_capacity(source.len());
    let bytes = source.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index..].starts_with(b"/*") {
            index += 2;
            while index < bytes.len() && !bytes[index..].starts_with(b"*/") {
                index += 1;
            }
            index = (index + 2).min(bytes.len());
        } else if bytes[index..].starts_with(b"//") {
            index += 2;
            while index < bytes.len() && bytes[index] != b'\n' {
                index += 1;
            }
        } else {
            output.push(bytes[index] as char);
            index += 1;
        }
    }
    output
}

fn find_executable(name: &Path) -> Option<PathBuf> {
    if name.is_absolute() || name.components().count() > 1 {
        return name.exists().then(|| name.to_path_buf());
    }
    env::var_os("PATH")
        .into_iter()
        .flat_map(|value| env::split_paths(&value).collect::<Vec<_>>())
        .map(|directory| directory.join(name))
        .find(|candidate| candidate.is_file())
}

fn nonempty_env(name: &str) -> Option<std::ffi::OsString> {
    env::var_os(name).filter(|value| !value.is_empty())
}

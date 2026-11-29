// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{
    inputs,
    math::{Band, Gipp},
    metadata::{Document, Field},
    product::sorted,
    Error, Result,
};
use regex::Regex;
use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
};

struct Payload {
    name: String,
    source: String,
    resource: PathBuf,
    bytes: Vec<u8>,
}
fn walk(root: &Path) -> Result<Vec<PathBuf>> {
    let mut all = Vec::new();
    for p in sorted(root)? {
        if p.is_dir() {
            all.extend(walk(&p)?);
        } else if p.is_file() {
            all.push(p);
        }
    }
    all.sort();
    Ok(all)
}
pub(super) fn inventory(root: &Path) -> Result<Vec<PathBuf>> {
    Ok(walk(root)?
        .into_iter()
        .filter(|p| valid(p) || archive(p))
        .collect())
}
fn valid(p: &Path) -> bool {
    matches!(
        p.extension().and_then(|s| s.to_str()),
        Some("xml" | "XML" | "dbl" | "DBL")
    )
}
fn archive(p: &Path) -> bool {
    let n = p.to_string_lossy();
    n.ends_with(".TGZ") || n.ends_with(".tgz") || n.ends_with(".tar.gz")
}
fn stem(p: &Path) -> String {
    let n = p.file_name().unwrap().to_string_lossy();
    if n.contains(".tar.gz") {
        n[..n.rfind(".tar").unwrap()].into()
    } else {
        p.file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned()
    }
}
fn file(p: &Path) -> Result<Payload> {
    Ok(Payload {
        name: p.file_name().unwrap().to_string_lossy().into_owned(),
        source: p.display().to_string(),
        resource: p.into(),
        bytes: std::fs::read(p).map_err(|e| Error::invalid(e.to_string()))?,
    })
}
fn find(root: &Path, kind: &str, names: &[String], auto: bool) -> Result<Vec<Payload>> {
    let files = walk(root)?;
    let mut found = Vec::new();
    let mut stems = BTreeSet::new();
    if auto {
        let patterns = names
            .iter()
            .filter(|s| s.contains(kind))
            .map(|s| {
                Regex::new(&format!("^(?:{s})$"))
                    .map_err(|e| Error::invalid(format!("GIPP selection pattern: {e}")))
            })
            .collect::<Result<Vec<_>>>()?;
        let expected = patterns.len();
        for pattern in &patterns {
            for path in &files {
                if valid(path) && pattern.is_match(&stem(path)) {
                    found.push(file(path)?);
                    stems.insert(stem(path));
                }
            }
        }
        if found.len() != expected {
            for pattern in patterns {
                for path in &files {
                    if archive(path)
                        && pattern.is_match(&stem(path))
                        && !stems.contains(&stem(path))
                    {
                        for payload in read_archive(path)? {
                            if !found.iter().any(|p| p.name == payload.name) {
                                found.push(payload);
                            }
                        }
                    }
                }
            }
        }
    } else {
        for path in files {
            let qualified = path
                .strip_prefix(root)
                .unwrap()
                .parent()
                .unwrap()
                .components()
                .any(|s| s.as_os_str() == kind)
                || path.file_name().unwrap().to_string_lossy().contains(kind);
            if !qualified {
                continue;
            }
            if archive(&path) {
                found.extend(read_archive(&path)?);
            } else if valid(&path) {
                found.push(file(&path)?);
            }
        }
    }
    Ok(found)
}
fn single(mut values: Vec<Payload>, kind: &str) -> Result<Payload> {
    if values.len() != 1 {
        return Err(Error::invalid(format!(
            "expected one {kind} GIPP, found {}",
            values.len()
        )));
    }
    Ok(values.remove(0))
}
fn check_version(payload: &Payload, root: Field<'_>, doc: &Document) -> Result<()> {
    let version = doc.root().get("version")?.text()?;
    for r in root.get("gipp_list")?.list()? {
        if payload.name.contains(r.get("name")?.text()?) && version == r.get("version")?.text()? {
            return Ok(());
        }
    }
    Err(Error::invalid(format!(
        "GIPP version mismatch {}",
        payload.source
    )))
}
pub fn load(
    folder: &Path,
    root: Field<'_>,
    bands: &[Band],
    auto_selection: bool,
) -> Result<(Gipp, Vec<PathBuf>)> {
    let _range = super::nvtx::Range::new(c"physical.gipp");
    let names = if auto_selection {
        root.get("gipp_list")?
            .list()?
            .into_iter()
            .map(|r| Ok(r.get("name")?.text()?.to_owned()))
            .collect::<Result<Vec<_>>>()?
    } else {
        Vec::new()
    };
    let auto = !names.is_empty();
    let blind = single(find(folder, "GIP_BLINDP", &names, auto)?, "GIP_BLINDP")?;
    let sc = single(find(folder, "GIP_SPAMOD", &names, auto)?, "GIP_SPAMOD")?;
    let views = find(folder, "GIP_VIEDIR", &names, auto)?;
    if auto {
        let doc = Document::parse(&blind.bytes, 5)?;
        check_version(&blind, root, &doc)?;
    }
    let doc = Document::parse(&sc.bytes, 4)?;
    if auto {
        check_version(&sc, root, &doc)?;
    }
    let mut gipp = inputs::spacecraft(doc.root())?;
    for band in bands {
        let mut selected = None;
        for payload in &views {
            let doc = Document::parse(&payload.bytes, 3)?;
            if doc.root().get("band_index")?.integer()? == band.index {
                selected = Some((payload, doc));
                break;
            }
        }
        let (selected, doc) = selected
            .ok_or_else(|| Error::invalid(format!("missing viewing GIPP {}", band.name)))?;
        if auto {
            check_version(selected, root, &doc)?;
        }
        gipp.viewing
            .insert(band.name.clone(), inputs::viewing(doc.root(), band)?);
    }
    let resources = std::iter::once(blind.resource)
        .chain(std::iter::once(sc.resource))
        .chain(views.into_iter().map(|p| p.resource))
        .collect();
    Ok((gipp, resources))
}
fn read_archive(path: &Path) -> Result<Vec<Payload>> {
    use std::ffi::{c_char, c_int, c_void, CStr, CString};
    #[link(name = "dl")]
    extern "C" {
        fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(library: *mut c_void, name: *const c_char) -> *mut c_void;
        fn dlclose(library: *mut c_void) -> c_int;
    }
    struct Library(*mut c_void);
    impl Drop for Library {
        fn drop(&mut self) {
            unsafe {
                dlclose(self.0);
            }
        }
    }
    unsafe fn symbol<T: Copy>(lib: &Library, name: &[u8]) -> Result<T> {
        let p = unsafe { dlsym(lib.0, name.as_ptr().cast()) };
        if p.is_null() {
            return Err(Error::new(2, "missing native archive symbol"));
        }
        Ok(unsafe { std::mem::transmute_copy(&p) })
    }
    let library = Library(unsafe { dlopen(c"libarchive.so.13".as_ptr(), 2) });
    if library.0.is_null() {
        return Err(Error::new(
            2,
            "native libarchive.so.13 required for GIPP archives",
        ));
    }
    type Handle = *mut c_void;
    unsafe {
        let new: unsafe extern "C" fn() -> Handle = symbol(&library, b"archive_read_new\0")?;
        let filters: unsafe extern "C" fn(Handle) -> c_int =
            symbol(&library, b"archive_read_support_filter_all\0")?;
        let format: unsafe extern "C" fn(Handle) -> c_int =
            symbol(&library, b"archive_read_support_format_tar\0")?;
        let open: unsafe extern "C" fn(Handle, *const c_char, usize) -> c_int =
            symbol(&library, b"archive_read_open_filename\0")?;
        let next: unsafe extern "C" fn(Handle, *mut Handle) -> c_int =
            symbol(&library, b"archive_read_next_header\0")?;
        let name: unsafe extern "C" fn(Handle) -> *const c_char =
            symbol(&library, b"archive_entry_pathname\0")?;
        let kind: unsafe extern "C" fn(Handle) -> u32 =
            symbol(&library, b"archive_entry_filetype\0")?;
        let read: unsafe extern "C" fn(Handle, *mut c_void, usize) -> isize =
            symbol(&library, b"archive_read_data\0")?;
        let free: unsafe extern "C" fn(Handle) -> c_int = symbol(&library, b"archive_read_free\0")?;
        struct Reader {
            p: Handle,
            free: unsafe extern "C" fn(Handle) -> c_int,
        }
        impl Drop for Reader {
            fn drop(&mut self) {
                unsafe {
                    (self.free)(self.p);
                }
            }
        }
        let p = new();
        if p.is_null() {
            return Err(Error::new(3, "archive allocation"));
        }
        let reader = Reader { p, free };
        let file = CString::new(path.as_os_str().as_encoded_bytes())
            .map_err(|_| Error::invalid("archive path NUL"))?;
        if filters(p) != 0 || format(p) != 0 || open(p, file.as_ptr(), 10240) != 0 {
            return Err(Error::invalid(format!(
                "cannot open GIPP archive {}",
                path.display()
            )));
        }
        let mut found = Vec::new();
        loop {
            let mut entry = std::ptr::null_mut();
            let status = next(reader.p, &mut entry);
            if status == 1 {
                break;
            }
            if status != 0 || entry.is_null() {
                return Err(Error::invalid("malformed GIPP archive"));
            }
            let n = name(entry);
            if n.is_null() {
                return Err(Error::invalid("archive member name"));
            }
            let member = CStr::from_ptr(n)
                .to_str()
                .map_err(|_| Error::invalid("archive member UTF-8"))?;
            let member_path = Path::new(member);
            if kind(entry) != 0o100000 || !valid(member_path) {
                continue;
            }
            let mut bytes = Vec::new();
            let mut buffer = [0u8; 65536];
            loop {
                let n = read(p, buffer.as_mut_ptr().cast(), buffer.len());
                if n == 0 {
                    break;
                }
                if n < 0 {
                    return Err(Error::invalid("corrupt GIPP member"));
                }
                bytes
                    .try_reserve(n as usize)
                    .map_err(|_| Error::new(3, "archive member allocation"))?;
                bytes.extend_from_slice(&buffer[..n as usize]);
            }
            found.push(Payload {
                name: member_path
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .into_owned(),
                source: format!("{}!{member}", path.display()),
                resource: path.into(),
                bytes,
            });
        }
        Ok(found)
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Opens a CUDA image and names the library that kept it from loading when
//! another component loaded that library first under a soname the image
//! needs.
//!
//! A process holds one library per soname in its default namespace: a later
//! `DT_NEEDED` entry of that name binds whichever was loaded first. An image
//! built against one librmm ABI series (the `rmm::_RMM_<major>_<minor>`
//! inline namespace) therefore cannot load into a process where a Python
//! `rmm` wheel of another series loaded its `librmm.so`. The check reads the
//! image's dynamic segment as the loader does and asks the loader's scope for
//! each undefined symbol in the dependency's C++ namespace, so it decides by
//! symbols, never by the loader's message.

use std::path::{Path, PathBuf};

use libloading::Library;

/// A library another component loaded into the process before the image,
/// under a soname the image needs, that does not define a symbol the image
/// binds from it, when nothing else in the image's lookup scope does. The
/// image cannot load in this process.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConflictingLibrary {
    /// The soname the image needs, such as `librmm.so`.
    pub soname: &'static str,
    /// The resident library's path, as the dynamic loader recorded it.
    pub resident: PathBuf,
    /// A mangled symbol the image binds from the library and nothing in the
    /// image's lookup scope defines.
    pub missing_symbol: String,
}

impl std::fmt::Display for ConflictingLibrary {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "{soname} at {} was loaded into this process before cuGeo's image and does not \
             define {}, which the image binds from it; a process keeps the first {soname} it \
             loads, so the image loads only where that one is of the series it was built \
             against",
            self.resident.display(),
            self.missing_symbol,
            soname = self.soname,
        )
    }
}

/// An image that did not load: the loader's error and, when a library loaded
/// first kept it from loading, that library.
#[derive(Debug)]
pub(crate) struct ImageLoadFailure {
    loader: libloading::Error,
    conflict: Option<ConflictingLibrary>,
}

impl ImageLoadFailure {
    /// The library that kept the image from loading, if one did.
    pub(crate) fn into_conflict(self) -> Option<ConflictingLibrary> {
        self.conflict
    }
}

impl std::fmt::Display for ImageLoadFailure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.conflict {
            Some(conflict) => write!(formatter, "{conflict} ({})", self.loader),
            None => write!(formatter, "{}", self.loader),
        }
    }
}

/// Opens the image at `path` with [`cugeo_geometry_cuda::open_resident_image`]. When
/// that fails, and only then, looks for a [`ConflictingLibrary`]; the lookup
/// loads nothing.
///
/// # Safety
///
/// As [`cugeo_geometry_cuda::open_resident_image`].
pub(crate) unsafe fn open_image(path: &Path) -> Result<Library, ImageLoadFailure> {
    // SAFETY: delegated to the caller by this function's safety contract.
    unsafe { cugeo_geometry_cuda::open_resident_image(path) }.map_err(|loader| ImageLoadFailure {
        conflict: conflicting_library(path),
        loader,
    })
}

/// The sonames checked, each with the C++ namespace of the symbols the image
/// binds from it.
const NAMESPACED_DEPENDENCIES: [(&str, &str); 1] = [("librmm.so", "rmm")];

/// The resident library that keeps `image` from loading, if one does: one of
/// [`NAMESPACED_DEPENDENCIES`] already loaded, and an undefined global
/// symbol of the image in its namespace that neither it, the process's
/// global scope nor an already loaded dependency of the image defines.
/// `None` leaves the failure to the loader's own error.
fn conflicting_library(image: &Path) -> Option<ConflictingLibrary> {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        let mut linkage = None;
        for (soname, namespace) in NAMESPACED_DEPENDENCIES {
            let Some(resident) = linux::Resident::find(soname) else {
                continue;
            };
            let (dynamic, dependencies) = match &mut linkage {
                Some(linkage) => linkage,
                empty => {
                    let dynamic = dynamic::Linkage::read(image)?;
                    let dependencies = dynamic
                        .needed
                        .iter()
                        .filter_map(|needed| linux::Resident::find(needed))
                        .collect::<Vec<_>>();
                    empty.insert((dynamic, dependencies))
                }
            };
            if let Some(missing) = dynamic
                .undefined
                .iter()
                .filter(|symbol| in_namespace(symbol, namespace))
                .find(|symbol| {
                    !resident.defines(symbol)
                        && !linux::defined_globally(symbol)
                        && !dependencies.iter().any(|loaded| loaded.defines(symbol))
                })
            {
                return Some(ConflictingLibrary {
                    soname,
                    resident: resident.path(),
                    missing_symbol: missing.clone(),
                });
            }
        }
        None
    }
    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    {
        let _ = image;
        None
    }
}

/// Whether the Itanium-mangled `symbol` names an entity, or the virtual
/// table, typeinfo or typeinfo name of a class, whose outermost namespace is
/// `namespace`.
fn in_namespace(symbol: &str, namespace: &str) -> bool {
    let Some(rest) = symbol.strip_prefix("_Z") else {
        return false;
    };
    let rest = ["TV", "TI", "TS", "TT"]
        .iter()
        .find_map(|special| rest.strip_prefix(special))
        .unwrap_or(rest);
    let Some(rest) = rest.strip_prefix('N') else {
        return false;
    };
    let rest = rest
        .trim_start_matches(['r', 'V', 'K'])
        .trim_start_matches(['R', 'O']);
    rest.strip_prefix(namespace.len().to_string().as_str())
        .is_some_and(|name| name.starts_with(namespace))
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
mod linux {
    use std::{
        ffi::{c_char, c_void, CStr, CString, OsStr},
        os::unix::ffi::OsStrExt,
        path::PathBuf,
        ptr,
    };

    /// The head of glibc's `struct link_map`, as `dlinfo(RTLD_DI_LINKMAP)`
    /// returns it.
    #[repr(C)]
    struct LinkMapHead {
        address: usize,
        name: *const c_char,
    }

    /// A reference to a library already loaded under a soname; it never
    /// loads one.
    pub(super) struct Resident(*mut c_void);

    impl Resident {
        pub(super) fn find(soname: &str) -> Option<Self> {
            let soname = CString::new(soname).ok()?;
            // SAFETY: RTLD_NOLOAD only looks up an object already loaded,
            // so no initializer runs.
            let handle =
                unsafe { libc::dlopen(soname.as_ptr(), libc::RTLD_LAZY | libc::RTLD_NOLOAD) };
            (!handle.is_null()).then(|| Self(handle))
        }

        pub(super) fn defines(&self, symbol: &str) -> bool {
            let Ok(symbol) = CString::new(symbol) else {
                return false;
            };
            // SAFETY: the handle is live and the name NUL-terminated.
            !unsafe { libc::dlsym(self.0, symbol.as_ptr()) }.is_null()
        }

        pub(super) fn path(&self) -> PathBuf {
            let mut map: *const LinkMapHead = ptr::null();
            // SAFETY: the handle is live; RTLD_DI_LINKMAP stores a pointer
            // to the object's link map, which lives while the object does.
            let status = unsafe {
                libc::dlinfo(
                    self.0,
                    libc::RTLD_DI_LINKMAP,
                    (&raw mut map).cast::<c_void>(),
                )
            };
            if status != 0 || map.is_null() {
                return PathBuf::new();
            }
            // SAFETY: as above; `l_name` is a NUL-terminated string.
            let name = unsafe { (*map).name };
            if name.is_null() {
                return PathBuf::new();
            }
            // SAFETY: as above.
            PathBuf::from(OsStr::from_bytes(
                unsafe { CStr::from_ptr(name) }.to_bytes(),
            ))
        }
    }

    /// Whether the process's global scope, the first scope the loader
    /// searches for an image's symbols, defines `symbol`.
    pub(super) fn defined_globally(symbol: &str) -> bool {
        let Ok(symbol) = CString::new(symbol) else {
            return false;
        };
        // SAFETY: RTLD_DEFAULT names the global scope; the name is
        // NUL-terminated.
        !unsafe { libc::dlsym(libc::RTLD_DEFAULT, symbol.as_ptr()) }.is_null()
    }

    impl Drop for Resident {
        fn drop(&mut self) {
            // SAFETY: drops the reference `find` took; the object stays
            // loaded for whoever loaded it.
            unsafe { libc::dlclose(self.0) };
        }
    }
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
mod dynamic {
    use object::{
        elf,
        read::elf::{Dyn, FileHeader, GnuHashTable, HashTable, ProgramHeader, Sym},
        Endianness, FileKind, ReadCache, ReadRef,
    };
    use std::{fs::File, path::Path};

    /// What the dynamic loader reads from an ELF object's dynamic segment.
    pub(super) struct Linkage {
        /// The `DT_NEEDED` sonames.
        pub(super) needed: Vec<String>,
        /// The undefined global symbols that are not weak: those the loader
        /// must bind for the object to load.
        pub(super) undefined: Vec<String>,
    }

    impl Linkage {
        /// Read through the program headers and the dynamic segment of the
        /// file at `path`, as the loader reads them; section headers are not
        /// consulted. Read through `object`'s read cache: nothing is mapped
        /// or loaded. `None` when the file cannot be read or is not an ELF
        /// object with a well-formed dynamic segment.
        pub(super) fn read(path: &Path) -> Option<Self> {
            let cache = ReadCache::new(File::open(path).ok()?);
            match FileKind::parse(&cache).ok()? {
                FileKind::Elf64 => linkage::<elf::FileHeader64<Endianness>>(&cache),
                FileKind::Elf32 => linkage::<elf::FileHeader32<Endianness>>(&cache),
                _ => None,
            }
        }
    }

    fn linkage<Elf: FileHeader<Endian = Endianness>>(data: &ReadCache<File>) -> Option<Linkage> {
        let header = Elf::parse(data).ok()?;
        let endian = header.endian().ok()?;
        let segments = header.program_headers(endian, data).ok()?;
        let entries = segments
            .iter()
            .find_map(|segment| segment.dynamic(endian, data).ok().flatten())?;
        let value = |tag| {
            entries
                .iter()
                .find(|entry| entry.tag(endian) == tag)
                .map(|entry| entry.val(endian))
        };
        // The file offset of a loaded address, and the bytes of its segment
        // the file holds from there.
        let file_range = |address: u64| {
            segments
                .iter()
                .filter(|segment| segment.p_type(endian) == elf::PT_LOAD)
                .find_map(|segment| {
                    let (offset, size) = segment.file_range(endian);
                    let into = address.checked_sub(segment.p_vaddr(endian).into())?;
                    (into < size).then(|| (offset + into, size - into))
                })
        };
        let (strings, _) = file_range(value(elf::DT_STRTAB)?)?;
        let strings = data.read_bytes_at(strings, value(elf::DT_STRSZ)?).ok()?;
        let string = |offset: u64| {
            let tail = strings.get(usize::try_from(offset).ok()?..)?;
            let name = &tail[..tail.iter().position(|byte| *byte == 0)?];
            std::str::from_utf8(name).ok().map(str::to_owned)
        };
        let count = match value(elf::DT_HASH) {
            Some(address) => {
                let (offset, size) = file_range(address)?;
                HashTable::<Elf>::parse(endian, data.read_bytes_at(offset, size).ok()?)
                    .ok()?
                    .symbol_table_length()
            }
            None => {
                let (offset, size) = file_range(value(elf::DT_GNU_HASH)?)?;
                let table =
                    GnuHashTable::<Elf>::parse(endian, data.read_bytes_at(offset, size).ok()?)
                        .ok()?;
                // A table that hashes no symbol holds only the unhashed ones
                // below its base, which include every undefined symbol.
                table
                    .symbol_table_length(endian)
                    .unwrap_or(table.symbol_base())
            }
        };
        let (symbols, _) = file_range(value(elf::DT_SYMTAB)?)?;
        let symbols = data
            .read_slice_at::<Elf::Sym>(symbols, usize::try_from(count).ok()?)
            .ok()?;
        Some(Linkage {
            needed: entries
                .iter()
                .filter(|entry| entry.tag(endian) == elf::DT_NEEDED)
                .filter_map(|entry| string(entry.val(endian)))
                .collect(),
            undefined: symbols
                .iter()
                .filter(|symbol| {
                    symbol.is_undefined(endian)
                        && symbol.st_bind() != elf::STB_LOCAL
                        && symbol.st_bind() != elf::STB_WEAK
                })
                .filter_map(|symbol| string(symbol.st_name(endian).into()))
                .filter(|name| !name.is_empty())
                .collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::in_namespace;

    #[test]
    fn rmm_symbols_are_those_whose_outermost_namespace_is_rmm() {
        // Names from libcugeo_geometry_cudf's undefined symbols, demangled by c++filt.
        for symbol in [
            // typeinfo for rmm::_RMM_26_12::bad_alloc
            "_ZTIN3rmm10_RMM_26_129bad_allocE",
            // rmm::_RMM_26_12::device_buffer::~device_buffer()
            "_ZN3rmm10_RMM_26_1213device_bufferD1Ev",
            // rmm::_RMM_26_8::cuda_stream_view::value() const
            "_ZNK3rmm9_RMM_26_816cuda_stream_view5valueEv",
            // vtable for rmm::_RMM_26_12::out_of_memory
            "_ZTVN3rmm10_RMM_26_1213out_of_memoryE",
        ] {
            assert!(in_namespace(symbol, "rmm"), "{symbol}");
        }
        for symbol in [
            // cudf::make_empty_column(cudf::type_id), taking no rmm type
            "_ZN4cudf17make_empty_columnENS_7type_idE",
            // cudf::column::set_null_mask(rmm::_RMM_26_12::device_buffer&&, int):
            // an rmm parameter type does not make the entity rmm's
            "_ZN4cudf6column13set_null_maskEON3rmm10_RMM_26_1213device_bufferEi",
            // rmmx::foo(): a namespace whose name only starts with rmm
            "_ZN4rmmx3fooEv",
            "malloc",
        ] {
            assert!(!in_namespace(symbol, "rmm"), "{symbol}");
        }
    }
}

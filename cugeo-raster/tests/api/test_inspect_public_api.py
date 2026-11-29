# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).with_name("inspect_public_api.py")
SPEC = importlib.util.spec_from_file_location("inspect_public_api", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
api = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = api
SPEC.loader.exec_module(api)


class InventoryFixture(unittest.TestCase):
    def repo(self) -> Path:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        return Path(temporary.name)

    def write(self, root: Path, relative: str, source: str) -> None:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")

    def test_rust_module_directory_is_equivalent_to_flat_source(self) -> None:
        root = self.repo()
        self.write(root, "src/lib.rs", "pub mod api;\n")
        self.write(root, "src/api/mod.rs", "pub struct Thing;\n")
        self.assertEqual(
            api.rust_inventory(root),
            ["module cugeo_raster::api", "struct cugeo_raster::api::Thing"],
        )

    def test_private_child_modules_are_equivalent_to_flat_source(self) -> None:
        flat = self.repo()
        self.write(flat, "src/lib.rs", "pub mod api;\nmod other;\npub use api::Thing;\n")
        self.write(
            flat,
            "src/api/mod.rs",
            "pub use crate::other::Other;\n"
            "pub struct Thing { pub size: usize }\n"
            "impl Thing { pub fn new() -> Self { Self { size: 0 } } }\n"
            "pub enum Kind { One }\n",
        )
        self.write(flat, "src/other.rs", "pub struct Other;\n")
        split = self.repo()
        self.write(split, "src/lib.rs", "pub mod api;\nmod other;\npub use api::Thing;\n")
        self.write(
            split,
            "src/api/mod.rs",
            "mod kinds;\nmod thing;\n"
            "pub use crate::other::Other;\n"
            "pub use kinds::Kind;\n"
            "pub use thing::Thing;\n",
        )
        self.write(split, "src/api/kinds.rs", "pub enum Kind { One }\n")
        self.write(
            split,
            "src/api/thing.rs",
            "pub struct Thing { pub size: usize }\n"
            "impl Thing { pub fn new() -> Self { Self { size: 0 } } }\n",
        )
        self.write(split, "src/other.rs", "pub struct Other;\n")
        inventory = api.rust_inventory(split)
        self.assertEqual(inventory, api.rust_inventory(flat))
        self.assertIn("struct cugeo_raster::api::Thing", inventory)
        self.assertIn("method cugeo_raster::api::Thing::new", inventory)
        self.assertIn("reexport cugeo_raster::api::Other", inventory)
        self.assertIn("reexport cugeo_raster::Thing", inventory)

    def test_rust_inventory_expands_local_mechanical_includes(self) -> None:
        root = self.repo()
        self.write(root, "src/lib.rs", 'pub mod api;\n')
        self.write(root, "src/api/mod.rs", 'include!("model.rs");\n')
        self.write(root, "src/api/model.rs", "pub struct Thing;\n")
        self.assertIn("struct cugeo_raster::api::Thing", api.rust_inventory(root))

    def test_included_fragments_are_not_independent_modules(self) -> None:
        root = self.repo()
        self.write(root, "src/lib.rs", "pub mod first;\npub mod second;\n")
        self.write(root, "src/first/mod.rs", 'include!("model.rs");\n')
        self.write(root, "src/first/model.rs", "pub struct First;\n")
        self.write(root, "src/second/mod.rs", 'include!("model.rs");\n')
        self.write(root, "src/second/model.rs", "pub struct Second;\n")
        inventory = api.rust_inventory(root)
        self.assertIn("struct cugeo_raster::first::First", inventory)
        self.assertIn("struct cugeo_raster::second::Second", inventory)

    def test_rust_preserves_definition_impl_and_member_cfg(self) -> None:
        root = self.repo()
        self.write(
            root,
            "src/lib.rs",
            '''
#[cfg(all(feature = "outer", any(feature = "x", not(feature = "y"))))]
pub mod api;
#[cfg(feature = "root")]
pub use hidden::RootThing;
mod hidden;
''',
        )
        body = '''
#[cfg(any(feature = "one", feature = "two"))]
pub struct RootThing;
#[cfg(feature = "impl")]
impl RootThing {
    #[cfg(not(feature = "member"))]
    pub const VALUE: usize = 1;
}
'''
        self.write(root, "src/hidden.rs", body)
        self.write(
            root,
            "src/api.rs",
            '''
pub trait Sample {
    #[cfg(any(feature = "u8", feature = "u16"))]
    const DATA_TYPE: usize;
}
pub struct Record {
    #[cfg(not(feature = "field_off"))]
    pub value: usize,
}
pub enum Choice {
    #[cfg(all(feature = "a", not(feature = "b")))]
    A,
}
#[cfg(any(feature = "fast", feature = "slow"))]
impl Record {
    #[cfg(not(feature = "disabled"))]
    pub fn run(&self) {}
}
''',
        )
        inventory = api.rust_inventory(root)
        joined = "\n".join(inventory)
        self.assertIn("associated-const cugeo_raster::api::Sample::DATA_TYPE", joined)
        self.assertIn('cfg(any(feature="u8",feature="u16"))', joined)
        self.assertIn('cfg(not(feature="field_off"))', joined)
        self.assertIn('cfg(all(feature="a",not(feature="b")))', joined)
        run = next(line for line in inventory if "Record::run" in line)
        self.assertEqual(
            run,
            'method cugeo_raster::api::Record::run [all(cfg(all(feature="outer",any(feature="x",not(feature="y")))),cfg(any(feature="fast",feature="slow")),cfg(not(feature="disabled")))]',
        )
        value = next(line for line in inventory if "RootThing::VALUE" in line)
        self.assertEqual(
            value,
            'associated-const cugeo_raster::RootThing::VALUE [all(cfg(feature="root"),cfg(any(feature="one",feature="two")),cfg(feature="impl"),cfg(not(feature="member")))]',
        )

    def test_rust_callable_qualifiers_visibility_and_direct_root_members(self) -> None:
        root = self.repo()
        self.write(
            root,
            "src/lib.rs",
            '''
pub struct Direct {
    pub visible: usize,
    pub(crate) crate_only: usize,
    pub(super) parent_only: usize,
    pub(in crate) scoped: usize,
}
pub union Bits {
    pub word: usize,
    pub(crate) hidden: usize,
}
pub enum Choice { Named { value: usize }, Tuple(usize) }
pub const unsafe extern "C" fn root_combined() {}
impl Direct {
    pub const fn size(&self) -> usize { 1 }
    pub async fn load(&self) {}
    pub unsafe fn raw(&self) {}
    pub extern "C" fn bridge(&self) {}
    pub const unsafe extern "C" fn combined(&self) {}
    pub(crate) fn hidden(&self) {}
}
#[cfg(feature = "a")]
impl Direct { pub fn selected(&self) {} }
#[cfg(feature = "b")]
impl Direct { pub fn selected(&self) {} }
''',
        )
        inventory = api.rust_inventory(root)
        expected = {
            "field cugeo_raster::Direct::visible",
            "field cugeo_raster::Bits::word",
            "variant-field cugeo_raster::Choice::Named.value",
            "variant-field cugeo_raster::Choice::Tuple.0",
            "method cugeo_raster::Direct::size",
            "method cugeo_raster::Direct::load",
            "method cugeo_raster::Direct::raw",
            "method cugeo_raster::Direct::bridge",
            "method cugeo_raster::Direct::combined",
            "fn cugeo_raster::root_combined",
            'method cugeo_raster::Direct::selected [any(cfg(feature="a"),cfg(feature="b"))]',
        }
        self.assertTrue(expected.issubset(set(inventory)), sorted(expected - set(inventory)))
        self.assertFalse(any(name in line for line in inventory for name in ("crate_only", "parent_only", "scoped", "Direct::hidden")))
        self.assertFalse(any(line.startswith("associated-const cugeo_raster::Direct::size") for line in inventory))

    def test_cfg_exclusive_duplicate_reexport_is_canonical(self) -> None:
        root = self.repo()
        self.write(
            root,
            "src/lib.rs",
            '''
mod hidden;
#[cfg(feature = "a")]
pub use hidden::Thing as Alias;
#[cfg(feature = "b")]
pub use hidden::Thing as Alias;
''',
        )
        self.write(root, "src/hidden.rs", "pub struct Thing;\n")
        self.assertIn(
            'reexport cugeo_raster::Alias [any(cfg(feature="a"),cfg(feature="b"))]',
            api.rust_inventory(root),
        )

    def test_rust_merges_cross_file_inherent_impls_with_module_cfg(self) -> None:
        root = self.repo()
        self.write(
            root,
            "src/lib.rs",
            '''
#[cfg(feature = "base")]
pub mod api;
#[cfg(all(feature = "base", feature = "cuda"))]
mod cuda_ext;
#[cfg(all(feature = "base", feature = "codec"))]
mod codec_ext;
pub use api::Thing;
''',
        )
        self.write(
            root,
            "src/api.rs",
            '''
#[cfg(feature = "type")]
pub struct Thing;
impl Thing { pub fn host(&self) {} }
''',
        )
        self.write(
            root,
            "src/cuda_ext.rs",
            '''
use crate::api::Thing;
#[cfg(feature = "prepared")]
impl Thing {
    #[cfg(feature = "stream")]
    pub fn prepare_cuda(&self) {}
}
''',
        )
        self.write(
            root,
            "src/codec_ext.rs",
            '''
impl crate::api::Thing {
    #[cfg(feature = "batch")]
    pub fn prepare_codec(&self) {}
}
''',
        )
        inventory = api.rust_inventory(root)
        for public_path in ("cugeo_raster::Thing", "cugeo_raster::api::Thing"):
            self.assertIn(
                f'method {public_path}::host [all(cfg(feature="base"),cfg(feature="type"))]',
                inventory,
            )
            self.assertIn(
                f'method {public_path}::prepare_cuda [all(cfg(feature="type"),cfg(all(feature="base",feature="cuda")),cfg(feature="prepared"),cfg(feature="stream"))]',
                inventory,
            )
            self.assertIn(
                f'method {public_path}::prepare_codec [all(cfg(feature="type"),cfg(all(feature="base",feature="codec")),cfg(feature="batch"))]',
                inventory,
            )

    def test_rust_inherent_impl_hrtb_bounds_do_not_look_like_trait_impls(self) -> None:
        root = self.repo()
        self.write(
            root,
            "src/lib.rs",
            '''
#[cfg(feature = "api")]
pub mod api;
#[cfg(all(feature = "api", feature = "extensions"))]
mod hrtb_ext;
pub use api::Thing;
''',
        )
        self.write(
            root,
            "src/api.rs",
            '''
pub struct Thing<T>(pub T);
pub trait Action { fn act(&self); }

#[cfg(feature = "target_hrtb")]
impl Thing<for<'a> fn(&'a str)> {
    pub fn target_hrtb(&self) {}
}
''',
        )
        self.write(
            root,
            "src/hrtb_ext.rs",
            '''
use crate::api::{Action, Thing};

#[cfg(feature = "impl")]
impl<T> Thing<T>
where
    T: for<'a> Fn(&'a str),
{
    #[cfg(feature = "member")]
    pub fn run(&self) {}
}

#[cfg(feature = "nested")]
impl<T> crate::api::Thing<T>
where
    T: for<'a> Fn(&'a str) -> Option<Result<&'a str, &'a str>>,
{
    pub fn nested(&self) {}
}

impl<T> Action for Thing<T>
where
    T: for<'a> Fn(&'a str),
{
    fn act(&self) {}
}
''',
        )
        inventory = api.rust_inventory(root)
        for public_path in ("cugeo_raster::Thing", "cugeo_raster::api::Thing"):
            self.assertIn(
                f'method {public_path}::run [all(cfg(all(feature="api",feature="extensions")),cfg(feature="impl"),cfg(feature="member"))]',
                inventory,
            )
            self.assertIn(
                f'method {public_path}::nested [all(cfg(all(feature="api",feature="extensions")),cfg(feature="nested"))]',
                inventory,
            )
            self.assertIn(
                f'method {public_path}::target_hrtb [all(cfg(feature="api"),cfg(feature="target_hrtb"))]',
                inventory,
            )
            self.assertFalse(any(f"{public_path}::act" in line for line in inventory))

    def test_rust_type_alias_chains_inherit_only_inherent_members(self) -> None:
        root = self.repo()
        self.write(
            root,
            "src/lib.rs",
            '''
#[cfg(feature = "api")]
pub mod api;
#[cfg(feature = "facade")]
pub mod facade;
''',
        )
        self.write(
            root,
            "src/api.rs",
            '''
pub struct Thing { pub value: usize }
#[cfg(feature = "impl")]
impl Thing {
    #[cfg(feature = "member")]
    pub fn run(&self) {}
}
pub type Alias = Thing;
''',
        )
        self.write(
            root,
            "src/facade.rs",
            '''
use crate::api::Alias;
#[cfg(feature = "friendly")]
pub type Friendly = Alias;
''',
        )
        inventory = api.rust_inventory(root)
        self.assertIn(
            'method cugeo_raster::api::Alias::run [all(cfg(feature="api"),cfg(feature="impl"),cfg(feature="member"))]',
            inventory,
        )
        self.assertIn(
            'method cugeo_raster::facade::Friendly::run [all(cfg(feature="facade"),cfg(feature="friendly"),cfg(feature="api"),cfg(feature="impl"),cfg(feature="member"))]',
            inventory,
        )
        self.assertFalse(any("Alias::value" in line or "Friendly::value" in line for line in inventory))

    def test_rust_rejects_cyclic_conflicting_and_unresolved_aliases(self) -> None:
        cases = {
            "cycle": "pub type A = B; pub type B = A;",
            "conflict": '''
pub struct One;
pub struct Two;
#[cfg(feature = "one")]
pub type Alias = One;
#[cfg(feature = "two")]
pub type Alias = Two;
''',
            "unresolved": "pub type Alias = Missing;",
        }
        for name, source in cases.items():
            with self.subTest(name=name):
                root = self.repo()
                self.write(root, "src/lib.rs", source)
                with self.assertRaisesRegex(
                    ValueError, "(cyclic public type alias|conflicting public type alias|unresolved Rust identity)"
                ):
                    api.rust_inventory(root)

    def test_rust_rejects_ambiguous_and_unresolved_cross_file_impls(self) -> None:
        root = self.repo()
        self.write(
            root,
            "src/lib.rs",
            "mod one; mod two; mod extension; pub use one::Thing;",
        )
        self.write(root, "src/one.rs", "pub struct Thing;")
        self.write(root, "src/two.rs", "pub struct Thing;")
        self.write(
            root,
            "src/extension.rs",
            '''
#[cfg(feature = "one")]
use crate::one::Thing;
#[cfg(feature = "two")]
use crate::two::Thing;
impl Thing { pub fn ambiguous(&self) {} }
''',
        )
        with self.assertRaisesRegex(ValueError, "ambiguous Rust import identity"):
            api.rust_inventory(root)

        unresolved = self.repo()
        self.write(unresolved, "src/lib.rs", "mod extension; pub struct Public;")
        self.write(
            unresolved,
            "src/extension.rs",
            "use crate::missing::Thing; impl Thing { pub fn unresolved(&self) {} }",
        )
        with self.assertRaisesRegex(ValueError, "cannot resolve public inherent impl"):
            api.rust_inventory(unresolved)

    def test_rust_fails_closed_on_unsupported_public_constructs(self) -> None:
        cases = {
            "macro": ('#[macro_export]\nmacro_rules! exported { () => {} }\n', "macro_export"),
            "conditional_macro": (
                '#[cfg_attr(feature = "exports", macro_export)]\nmacro_rules! exported { () => {} }\n',
                "syntax-affecting",
            ),
            "nested_conditional_macro": (
                '#[cfg_attr(feature = "outer", cfg_attr( feature = "inner", macro_export ))]\nmacro_rules! exported { () => {} }\n',
                "syntax-affecting",
            ),
            "inline": ("pub mod nested { pub struct Item; }\n", "inline public module"),
            "glob": ("mod hidden; pub use hidden::*;\n", "glob public re-exports"),
            "nested_use": ("mod hidden; pub use hidden::{one::{Item}};\n", "nested public re-export"),
            "conditional_path": (
                '#[cfg_attr(feature = "alternate", path = "alternate.rs")] pub mod api;\n',
                "syntax-affecting",
            ),
            "nested_conditional_path": (
                '#[cfg_attr(feature = "outer", cfg_attr( not ( feature = "inner" ), path = "alternate.rs" ))] pub mod api;\n',
                "syntax-affecting",
            ),
            "public_macro": ("pub macro exported() {}\n", "unsupported public declaration"),
            "ambiguous_impl_target": (
                "pub struct Thing<T>(T); impl<T> Thing<T>::Assoc { pub fn leaked(&self) {} }\n",
                "ambiguous inherent impl target",
            ),
            "malformed": ("pub struct Broken {\n", "unclosed"),
            "malformed_string": ('pub const BROKEN: &str = "\n', "unterminated Rust string"),
        }
        for name, (source, message) in cases.items():
            with self.subTest(name=name):
                root = self.repo()
                self.write(root, "src/lib.rs", source)
                if "hidden" in source:
                    self.write(root, "src/hidden.rs", "pub struct Item;\n")
                with self.assertRaisesRegex(ValueError, message):
                    api.rust_inventory(root)

    def test_rust_cfg_attr_detection_uses_attribute_payloads(self) -> None:
        root = self.repo()
        self.write(
            root,
            "src/lib.rs",
            '''
#[cfg_attr(path, allow(dead_code))]
#[cfg_attr(feature = "docs", doc = "path and macro_export are just text")]
pub struct Safe;
''',
        )
        self.assertIn("struct cugeo_raster::Safe", api.rust_inventory(root))

    def test_rust_rejects_same_stem_module_sources(self) -> None:
        root = self.repo()
        self.write(root, "src/lib.rs", "pub mod api;\n")
        self.write(root, "src/a/api.rs", "pub struct A;\n")
        self.write(root, "src/b/api.rs", "pub struct B;\n")
        with self.assertRaisesRegex(ValueError, "ambiguous Rust module stem"):
            api.rust_inventory(root)

    def test_rust_rejects_file_backed_nested_public_modules(self) -> None:
        root = self.repo()
        self.write(root, "src/lib.rs", "pub mod api;\n")
        self.write(root, "src/api.rs", "pub mod child;\n")
        self.write(root, "src/child.rs", "pub struct Item;\n")
        with self.assertRaisesRegex(ValueError, "nested public modules"):
            api.rust_inventory(root)

    def test_declared_packaged_tree_retains_namespace_members_and_cfg(self) -> None:
        root = self.repo()
        self.write(root, "src/lib.rs", '#[path = "../extensions/mod.rs"] pub mod extensions;')
        self.write(root, "extensions/mod.rs", '#[cfg(feature = "extension-sentinel2")] pub mod sentinel2;')
        self.write(root, "extensions/sentinel2/mod.rs", 'mod catalog; pub use catalog::Product; pub mod surface_reflectance;')
        self.write(root, "extensions/sentinel2/catalog.rs", 'pub struct Product; impl Product { pub fn open() {} }')
        self.write(root, "extensions/sentinel2/surface_reflectance.rs", '#[cfg(feature = "cuda")] pub fn execute() {}')
        inventory = api.rust_inventory(root)
        self.assertIn('struct cugeo_raster::extensions::sentinel2::Product [cfg(feature="extension-sentinel2")]', inventory)
        self.assertIn('method cugeo_raster::extensions::sentinel2::Product::open [cfg(feature="extension-sentinel2")]', inventory)
        self.assertIn('fn cugeo_raster::extensions::sentinel2::surface_reflectance::execute [all(cfg(feature="extension-sentinel2"),cfg(feature="cuda"))]', inventory)

    def test_declared_paths_reject_missing_escaping_ambiguous_cyclic_and_symlink_sources(self) -> None:
        for failure in ("missing", "escape", "ambiguous", "cycle", "symlink", "duplicate", "duplicate_name", "nonliteral", "not_module"):
            with self.subTest(failure=failure):
                root = self.repo()
                declaration = '#[path = "../extensions/mod.rs"] pub mod extensions;'
                self.write(root, "extensions/mod.rs", 'pub struct Product;')
                if failure == "missing":
                    (root / "extensions/mod.rs").unlink()
                elif failure == "escape":
                    outside = root.parent / f"{root.name}-outside.rs"
                    outside.write_text("pub struct Escaped;")
                    self.addCleanup(outside.unlink)
                    declaration = f'#[path = "../../{outside.name}"] pub mod extensions;'
                elif failure == "ambiguous":
                    self.write(root, "src/extensions.rs", 'pub struct Other;')
                elif failure == "cycle":
                    self.write(root, "extensions/mod.rs", '#[path = "mod.rs"] pub mod cycle;')
                elif failure == "symlink":
                    self.write(root, "actual.rs", 'pub struct Other;')
                    (root / "extensions/mod.rs").unlink()
                    (root / "extensions/mod.rs").symlink_to(root / "actual.rs")
                elif failure == "duplicate":
                    declaration += '#[path = "../extensions/mod.rs"] pub mod other;'
                elif failure == "duplicate_name":
                    self.write(root, "extensions/other.rs", "pub struct Other;")
                    declaration += '#[path = "../extensions/other.rs"] pub mod extensions;'
                elif failure == "nonliteral":
                    declaration = '#[path = concat!("../extensions/", "mod.rs")] pub mod extensions;'
                elif failure == "not_module":
                    declaration = '#[path = "../extensions/mod.rs"] pub struct Product;'
                self.write(root, "src/lib.rs", declaration)
                with self.assertRaises(ValueError):
                    api.rust_inventory(root)

    def test_declared_tree_does_not_redirect_absolute_core_imports(self) -> None:
        root = self.repo()
        self.write(root, "src/lib.rs", 'mod catalog; #[path = "../extensions/mod.rs"] pub mod extensions;')
        self.write(root, "src/catalog.rs", 'pub struct Thing; impl Thing { pub fn core_method() {} }')
        self.write(root, "extensions/mod.rs", 'mod catalog; pub use crate::catalog::Thing;')
        self.write(root, "extensions/catalog.rs", 'pub struct Thing; impl Thing { pub fn local_method() {} }')
        inventory = api.rust_inventory(root)
        self.assertIn("method cugeo_raster::extensions::Thing::core_method", inventory)
        self.assertNotIn("method cugeo_raster::extensions::Thing::local_method", inventory)

    def test_declared_tree_resolves_relative_parent_without_child_shadowing(self) -> None:
        root = self.repo()
        self.write(root, "src/lib.rs", '#[path = "../extensions/mod.rs"] pub mod extensions;')
        self.write(root, "extensions/mod.rs", 'mod catalog; pub mod child;')
        self.write(root, "extensions/catalog.rs", 'pub struct Thing; impl Thing { pub fn parent_method() {} }')
        self.write(root, "extensions/child.rs", 'mod catalog; pub use super::catalog::Thing;')
        self.write(root, "extensions/child/catalog.rs", 'pub struct Thing; impl Thing { pub fn child_method() {} }')
        inventory = api.rust_inventory(root)
        self.assertIn("method cugeo_raster::extensions::child::Thing::parent_method", inventory)
        self.assertNotIn("method cugeo_raster::extensions::child::Thing::child_method", inventory)

    def test_declared_tree_rejects_escaping_and_symlink_includes(self) -> None:
        for failure in ("escape", "symlink"):
            with self.subTest(failure=failure):
                root = self.repo()
                self.write(root, "src/lib.rs", '#[path = "../extensions/mod.rs"] pub mod extensions;')
                outside = root.parent / f"{root.name}-included.rs"
                outside.write_text("pub struct Escaped;")
                self.addCleanup(outside.unlink)
                if failure == "escape":
                    self.write(root, "extensions/mod.rs", f'include!("../../{outside.name}");')
                else:
                    self.write(root, "extensions/mod.rs", 'include!("fragment.rs");')
                    (root / "extensions/fragment.rs").symlink_to(outside)
                with self.assertRaises(ValueError):
                    api.rust_inventory(root)

    def compile_consumer(self, root: Path, *, succeeds: bool) -> None:
        library = root / "libprobe.rlib"
        built = subprocess.run(
            ["rustc", "--edition=2021", "--crate-name=probe", "--crate-type=rlib",
             str(root / "src/lib.rs"), "-o", str(library)],
            capture_output=True, text=True,
        )
        self.assertEqual(built.returncode, 0, built.stderr)
        self.write(root, "consumer.rs", "fn main() { assert_eq!(probe::plugins::Thing.real_method(), 41); }")
        consumer = root / "consumer"
        consumer.unlink(missing_ok=True)
        checked = subprocess.run(
            ["rustc", "--edition=2021", str(root / "consumer.rs"),
             "--extern", f"probe={library}", "-o", str(consumer)],
            capture_output=True, text=True,
        )
        if succeeds:
            self.assertEqual(checked.returncode, 0, checked.stderr)
            subprocess.run([str(consumer)], check=True)
        else:
            self.assertNotEqual(checked.returncode, 0)
            self.assertIn("E0599", checked.stderr)

    def test_qualified_reexports_track_real_type_and_removal(self) -> None:
        for origin in ("a::b::Thing", "self::a::b::Thing", "super::plugins::a::b::Thing",
                       "crate::plugins::a::b::Thing", "a::b::{Thing}", "crate::plugins::a::b::{Thing}"):
            with self.subTest(origin=origin):
                root = self.repo()
                self.write(root, "src/lib.rs", 'mod b; #[path="../plugins/mod.rs"] pub mod plugins;')
                self.write(root, "src/b.rs", "pub struct Thing; impl Thing { pub fn decoy_method(self) {} }")
                self.write(root, "plugins/mod.rs", f"mod a; mod b; pub use {origin};")
                self.write(root, "plugins/a.rs", "pub mod b;")
                real = "pub struct Thing; impl Thing { pub fn real_method(self) -> u8 { 41 } }"
                self.write(root, "plugins/a/b.rs", real)
                self.write(root, "plugins/b.rs", "pub struct Thing; impl Thing { pub fn decoy_method(self) {} }")
                self.compile_consumer(root, succeeds=True)
                before = api.rust_inventory(root)
                self.assertIn("method cugeo_raster::plugins::Thing::real_method", before)
                self.assertNotIn("method cugeo_raster::plugins::Thing::decoy_method", before)
                self.write(root, "plugins/a/b.rs", "pub struct Thing;")
                self.compile_consumer(root, succeeds=False)
                after = api.rust_inventory(root)
                self.assertNotEqual(before, after)
                self.assertNotIn("method cugeo_raster::plugins::Thing::real_method", after)

    def test_include_file_module_composition_fails_closed(self) -> None:
        root = self.repo()
        self.write(root, "src/lib.rs", '#[path="../plugins/mod.rs"] pub mod plugins;')
        self.write(root, "plugins/mod.rs", 'include!("parts/decl.rs");\npub use child::Thing;')
        self.write(root, "plugins/parts/decl.rs", '#[path="child.rs"] mod child;')
        self.write(root, "plugins/child.rs", "pub struct Thing; impl Thing { pub fn decoy_method(self) {} }")
        self.write(root, "plugins/parts/child.rs", "pub struct Thing; impl Thing { pub fn real_method(self) -> u8 { 41 } }")
        self.compile_consumer(root, succeeds=True)
        with self.assertRaises(ValueError):
            api.rust_inventory(root)
        self.write(root, "plugins/parts/child.rs", "pub struct Thing;")
        self.compile_consumer(root, succeeds=False)
        with self.assertRaises(ValueError):
            api.rust_inventory(root)

    def test_included_file_modules_cannot_use_including_directory_decoys(self) -> None:
        declarations = (
            "mod child;",
            "pub mod child;",
            "pub(crate) mod child;",
            "#[allow(dead_code)] mod child;",
            "#[cfg(all())] pub mod child;",
            "mod /* source directory */ child;",
        )
        for nested in (False, True):
            for declaration in declarations:
                with self.subTest(nested=nested, declaration=declaration):
                    root = self.repo()
                    self.write(root, "src/lib.rs", '#[path="../plugins/mod.rs"] pub mod plugins;')
                    self.write(root, "plugins/mod.rs", 'include!("parts/decl.rs");\npub use child::Thing;')
                    directory = "plugins/parts"
                    if nested:
                        self.write(root, "plugins/parts/decl.rs", 'include!("nested/decl.rs");')
                        directory += "/nested"
                    self.write(root, f"{directory}/decl.rs", declaration)
                    self.write(root, "plugins/child.rs", "pub struct Thing; impl Thing { pub fn decoy_method(self) {} }")
                    self.write(root, f"{directory}/child.rs", "pub struct Thing; impl Thing { pub fn real_method(self) -> u8 { 41 } }")
                    self.compile_consumer(root, succeeds=True)
                    with self.assertRaises(ValueError):
                        api.rust_inventory(root)
                    self.write(root, f"{directory}/child.rs", "pub struct Thing;")
                    self.compile_consumer(root, succeeds=False)
                    with self.assertRaises(ValueError):
                        api.rust_inventory(root)

    def test_same_directory_file_module_include_has_one_source_identity(self) -> None:
        root = self.repo()
        self.write(root, "src/lib.rs", '#[path="../plugins/mod.rs"] pub mod plugins;')
        self.write(root, "plugins/mod.rs", 'include!("decl.rs");\npub use child::Thing;')
        self.write(root, "plugins/decl.rs", 'mod child; #[cfg(test)] mod private_tests;')
        self.write(root, "plugins/private_tests.rs", "#[test] fn check() { assert_eq!(2 + 2, 4); }")
        self.write(root, "plugins/child.rs", "pub struct Thing; impl Thing { pub fn real_method(self) -> u8 { 41 } }")
        self.compile_consumer(root, succeeds=True)
        self.assertIn("method cugeo_raster::plugins::Thing::real_method", api.rust_inventory(root))
        self.write(root, "plugins/child.rs", "pub struct Thing;")
        self.compile_consumer(root, succeeds=False)
        self.assertNotIn("method cugeo_raster::plugins::Thing::real_method", api.rust_inventory(root))

    def test_include_beside_non_mod_source_cannot_change_its_module_directory(self) -> None:
        root = self.repo()
        self.write(root, "src/lib.rs", '#[path="../plugins/root.rs"] pub mod plugins;')
        self.write(root, "plugins/root.rs", 'include!("decl.rs");\npub use child::Thing;')
        self.write(root, "plugins/decl.rs", "mod child;")
        self.write(root, "plugins/child.rs", "pub struct Thing; impl Thing { pub fn real_method(self) -> u8 { 41 } }")
        self.write(root, "plugins/root/child.rs", "pub struct Thing; impl Thing { pub fn decoy_method(self) {} }")
        self.compile_consumer(root, succeeds=True)
        with self.assertRaises(ValueError):
            api.rust_inventory(root)
        self.write(root, "plugins/child.rs", "pub struct Thing;")
        self.compile_consumer(root, succeeds=False)
        with self.assertRaises(ValueError):
            api.rust_inventory(root)

    def test_mechanical_nested_includes_ignore_module_text_in_literals_and_comments(self) -> None:
        root = self.repo()
        self.write(root, "src/lib.rs", '#[path="../plugins/mod.rs"] pub mod plugins;')
        self.write(root, "plugins/mod.rs", 'include!("parts/decl.rs");')
        self.write(root, "plugins/parts/decl.rs", 'pub struct Thing;\ninclude!("nested/methods.rs");')
        self.write(root, "plugins/parts/nested/methods.rs", '''
            // mod child;
            /* pub mod child; /* mod nested; */ */
            impl Thing {
                pub fn real_method(self) -> u8 {
                    let _ = "mod child;";
                    let _ = r###"quoted " pub mod child; " text"###;
                    let _ = br##"quoted " mod child; " bytes"##;
                    let _ = cr##"quoted " mod child; " C string"##;
                    self.r#mod()
                }
                fn r#mod(self) -> u8 { 41 }
            }
        ''')
        self.compile_consumer(root, succeeds=True)
        self.assertEqual(api.rust_inventory(root), [
            "method cugeo_raster::plugins::Thing::real_method",
            "module cugeo_raster::plugins",
            "struct cugeo_raster::plugins::Thing",
        ])

    def test_nested_literal_path_ambiguity_guard(self) -> None:
        root = self.repo()
        self.write(root, "src/lib.rs", '#[path="../plugins/mod.rs"] pub mod plugins;')
        self.write(root, "plugins/mod.rs", '#[path="chosen.rs"] mod child; pub use child::Thing;')
        self.write(root, "plugins/chosen.rs", "pub struct Thing; impl Thing { pub fn real_method(self) -> u8 { 41 } }")
        self.write(root, "plugins/child.rs", "pub struct Decoy;")
        self.compile_consumer(root, succeeds=True)
        with self.assertRaises(ValueError):
            api.rust_inventory(root)
        (root / "plugins/child.rs").unlink()
        self.assertIn("method cugeo_raster::plugins::Thing::real_method", api.rust_inventory(root))

    def test_misplaced_path_attribute_cannot_redirect_next_module(self) -> None:
        root = self.repo()
        self.write(root, "src/lib.rs", '#[path="../plugins/mod.rs"] pub mod plugins;')
        self.write(root, "plugins/mod.rs", '#[path="chosen.rs"] fn helper() {} mod child; pub use child::Thing;')
        self.write(root, "plugins/chosen.rs", "pub struct Thing;")
        with self.assertRaises(ValueError):
            api.rust_inventory(root)

    def test_python_mapping_covers_all_maintained_runtime_subpackages(self) -> None:
        for location in ("cugeo/raster/unmapped", "extensions/extra/python/nested"):
            with self.subTest(location=location):
                root = self.python_repo()
                self.write(root, "config/production-build.txt", "package.python=cugeo.raster@cugeo/raster\n")
                self.write(root, f"{location}/__init__.py", "__all__ = []")
                self.write(root, f"{location}/hidden.py", "def operation(): pass")
                with self.assertRaises(ValueError):
                    api.python_modules(root)
                # Mapping every containing package admits both package and module.
                mapping = "cugeo.raster@cugeo/raster"
                if location.startswith("extensions/"):
                    self.write(root, "extensions/extra/python/__init__.py", "__all__ = []")
                    mapping += ";cugeo.raster.extra@extensions/extra/python"
                mapping += f";cugeo.raster.extra.nested@{location}"
                self.write(root, "config/production-build.txt", f"package.python={mapping}\n")
                modules = api.python_modules(root)
                self.assertIn("cugeo.raster.extra.nested.hidden", modules)
                self.assertIn("export cugeo.raster.item", api.python_inventory(root))
                self.write(root, "experiments/unpackaged/ignored.py", "pass")
                self.assertEqual(modules, api.python_modules(root))

    def python_repo(self, all_tail: str = "", version: str = '"1.2.3"') -> Path:
        root = self.repo()
        self.write(
            root,
            "cugeo/raster/__init__.py",
            f"def item(): pass\n__all__ = ['item']\n{all_tail}\n__version__ = {version}\n",
        )
        return root

    def test_python_accepts_one_literal_binding(self) -> None:
        self.assertEqual(
            api.python_inventory(self.python_repo()),
            ["attribute cugeo.raster.__version__", "export cugeo.raster.item"],
        )

    def test_python_rejects_all_mutation_reassignment_and_deletion(self) -> None:
        mutations = [
            "__all__.append('x')",
            "__all__.extend(['x'])",
            "__all__ += ['x']",
            "del __all__",
            "__all__ = ['item']",
            "__all__[0] = 'x'",
        ]
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                with self.assertRaisesRegex(ValueError, "__all__"):
                    api.python_inventory(self.python_repo(mutation))

    def test_python_rejects_invalid_version_lifecycle(self) -> None:
        for tail, version in [
            ("__version__ = 'again'", '"1.2.3"'),
            ("del __version__", '"1.2.3"'),
            ("", "None"),
        ]:
            with self.subTest(tail=tail, version=version):
                root = self.python_repo(version=version)
                if tail:
                    path = root / "cugeo/raster/__init__.py"
                    path.write_text(path.read_text() + f"\n{tail}\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "__version__"):
                    api.python_inventory(root)

    def test_python_tracks_export_rebinding_and_deletion_in_order(self) -> None:
        root = self.python_repo()
        path = root / "cugeo/raster/__init__.py"
        source = path.read_text(encoding="utf-8")
        path.write_text(source.replace("__version__", "item = 1\ndel item\n__version__", 1), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "unbound names.*item"):
            api.python_inventory(root)

        path.write_text(
            source.replace("__version__", "item = 1\ndel item\nitem = 2\n__version__", 1),
            encoding="utf-8",
        )
        self.assertIn("export cugeo.raster.item", api.python_inventory(root))

    def test_python_rejects_nested_export_bindings_and_deletions(self) -> None:
        compounds = {
            "if_true_delete": "if True:\n    del item",
            "if_false_rebind": "if False:\n    item = 2",
            "for": "for unused in ():\n    item = 2",
            "while": "while False:\n    del item",
            "try": "try:\n    item = 2\nexcept Exception:\n    pass",
            "with": "with context():\n    item = 2",
            "match": "match 1:\n    case _:\n        del item",
            "nested_definition": "if False:\n    def item():\n        pass",
            "nested_all": "if False:\n    del __all__",
            "nested_version": "if True:\n    __version__ = 'conditional'",
        }
        for name, source in compounds.items():
            with self.subTest(name=name):
                with self.assertRaisesRegex(
                    ValueError, "(__all__|__version__|compound statement)"
                ):
                    api.python_inventory(self.python_repo(source))

    def test_python_ignores_function_and_class_local_export_names(self) -> None:
        for name, source in {
            "function": "def helper():\n    item = 2",
            "class": "class Helper:\n    item = 2",
        }.items():
            with self.subTest(name=name):
                self.assertIn(
                    "export cugeo.raster.item",
                    api.python_inventory(self.python_repo(source)),
                )

    def test_missing_repo_has_controlled_cli_diagnostic(self) -> None:
        root = self.repo() / "missing"
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "rust", str(root)],
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("public API inventory error: missing Rust crate root", result.stderr)
        self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{add, product, vector_storage, Shape};
use crate::Error;
use serde::ser::{self, Serialize};
use std::fmt;
use std::mem::size_of;

#[derive(Debug)]
pub(super) struct Failure(pub Error);
impl fmt::Display for Failure {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(out)
    }
}
impl std::error::Error for Failure {}
impl ser::Error for Failure {
    fn custom<T: fmt::Display>(message: T) -> Self {
        Self(Error::InvalidArgument(crate::error::diagnostic(
            format_args!("{message}"),
        )))
    }
}

pub(super) struct Sizer<'a> {
    shape: &'a mut Shape,
    key: bool,
}
impl<'a> Sizer<'a> {
    pub(super) fn new(shape: &'a mut Shape) -> Self {
        Self { shape, key: false }
    }
    fn charge(&mut self, bytes: crate::Result<usize>) -> Result<(), Failure> {
        self.shape.owned = add(self.shape.owned, bytes.map_err(Failure)?).map_err(Failure)?;
        Ok(())
    }
    fn field(&mut self, key: &str) -> Result<(), Failure> {
        self.charge(add(super::storage::json_node_bytes(), key.len()))
    }
    fn scalar(self, value: impl fmt::Display) -> Result<(), Failure> {
        if self.key {
            ser::Serializer::collect_str(self, &value)
        } else {
            Ok(())
        }
    }
}

pub(super) struct Sequence<'a> {
    sizer: Sizer<'a>,
    count: usize,
}
impl Sequence<'_> {
    fn element<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Failure> {
        value.serialize(Sizer::new(self.sizer.shape))?;
        self.count = self
            .count
            .checked_add(1)
            .ok_or_else(|| Failure(super::exhausted()))?;
        Ok(())
    }
    fn finish(mut self) -> Result<(), Failure> {
        if self.count != 0 {
            self.sizer.charge(vector_storage(
                self.count,
                size_of::<serde_json::Value>(),
                4,
            ))?;
        }
        Ok(())
    }
}

impl ser::SerializeSeq for Sequence<'_> {
    type Ok = ();
    type Error = Failure;
    fn serialize_element<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Failure> {
        self.element(value)
    }
    fn end(self) -> Result<(), Failure> {
        self.finish()
    }
}
impl ser::SerializeTuple for Sequence<'_> {
    type Ok = ();
    type Error = Failure;
    fn serialize_element<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Failure> {
        self.element(value)
    }
    fn end(self) -> Result<(), Failure> {
        self.finish()
    }
}
impl ser::SerializeTupleStruct for Sequence<'_> {
    type Ok = ();
    type Error = Failure;
    fn serialize_field<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Failure> {
        self.element(value)
    }
    fn end(self) -> Result<(), Failure> {
        self.finish()
    }
}
impl ser::SerializeTupleVariant for Sequence<'_> {
    type Ok = ();
    type Error = Failure;
    fn serialize_field<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Failure> {
        self.element(value)
    }
    fn end(self) -> Result<(), Failure> {
        self.finish()
    }
}

impl ser::SerializeMap for Sizer<'_> {
    type Ok = ();
    type Error = Failure;
    fn serialize_key<T: Serialize + ?Sized>(&mut self, key: &T) -> Result<(), Failure> {
        self.charge(Ok(super::storage::json_node_bytes()))?;
        key.serialize(Sizer {
            shape: self.shape,
            key: true,
        })
    }
    fn serialize_value<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Failure> {
        value.serialize(Sizer::new(self.shape))
    }
    fn end(self) -> Result<(), Failure> {
        Ok(())
    }
}
impl ser::SerializeStruct for Sizer<'_> {
    type Ok = ();
    type Error = Failure;
    fn serialize_field<T: Serialize + ?Sized>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Failure> {
        self.field(key)?;
        value.serialize(Sizer::new(self.shape))
    }
    fn end(self) -> Result<(), Failure> {
        Ok(())
    }
}
impl ser::SerializeStructVariant for Sizer<'_> {
    type Ok = ();
    type Error = Failure;
    fn serialize_field<T: Serialize + ?Sized>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Failure> {
        self.field(key)?;
        value.serialize(Sizer::new(self.shape))
    }
    fn end(self) -> Result<(), Failure> {
        Ok(())
    }
}

macro_rules! scalar {
    ($($method:ident($ty:ty)),* $(,)?) => { $(fn $method(self, value: $ty) -> Result<(), Failure> { self.scalar(value) })* };
}
impl<'a> ser::Serializer for Sizer<'a> {
    type Ok = ();
    type Error = Failure;
    type SerializeSeq = Sequence<'a>;
    type SerializeTuple = Sequence<'a>;
    type SerializeTupleStruct = Sequence<'a>;
    type SerializeTupleVariant = Sequence<'a>;
    type SerializeMap = Self;
    type SerializeStruct = Self;
    type SerializeStructVariant = Self;
    scalar!(
        serialize_bool(bool),
        serialize_i8(i8),
        serialize_i16(i16),
        serialize_i32(i32),
        serialize_i64(i64),
        serialize_i128(i128),
        serialize_u8(u8),
        serialize_u16(u16),
        serialize_u32(u32),
        serialize_u64(u64),
        serialize_u128(u128),
        serialize_f32(f32),
        serialize_f64(f64)
    );
    fn serialize_char(mut self, value: char) -> Result<(), Failure> {
        self.charge(Ok(value.len_utf8()))
    }
    fn serialize_str(mut self, value: &str) -> Result<(), Failure> {
        self.charge(Ok(value.len()))
    }
    fn serialize_bytes(mut self, value: &[u8]) -> Result<(), Failure> {
        self.charge(product(value.len(), size_of::<serde_json::Value>()))
    }
    fn serialize_none(self) -> Result<(), Failure> {
        Ok(())
    }
    fn serialize_some<T: Serialize + ?Sized>(self, value: &T) -> Result<(), Failure> {
        value.serialize(self)
    }
    fn serialize_unit(self) -> Result<(), Failure> {
        Ok(())
    }
    fn serialize_unit_struct(self, _: &'static str) -> Result<(), Failure> {
        Ok(())
    }
    fn serialize_unit_variant(
        self,
        _: &'static str,
        _: u32,
        variant: &'static str,
    ) -> Result<(), Failure> {
        self.serialize_str(variant)
    }
    fn serialize_newtype_struct<T: Serialize + ?Sized>(
        self,
        _: &'static str,
        value: &T,
    ) -> Result<(), Failure> {
        value.serialize(self)
    }
    fn serialize_newtype_variant<T: Serialize + ?Sized>(
        mut self,
        _: &'static str,
        _: u32,
        variant: &'static str,
        value: &T,
    ) -> Result<(), Failure> {
        self.field(variant)?;
        value.serialize(self)
    }
    fn serialize_seq(self, _: Option<usize>) -> Result<Sequence<'a>, Failure> {
        Ok(Sequence {
            sizer: self,
            count: 0,
        })
    }
    fn serialize_tuple(self, length: usize) -> Result<Sequence<'a>, Failure> {
        self.serialize_seq(Some(length))
    }
    fn serialize_tuple_struct(
        self,
        _: &'static str,
        length: usize,
    ) -> Result<Sequence<'a>, Failure> {
        self.serialize_seq(Some(length))
    }
    fn serialize_tuple_variant(
        mut self,
        _: &'static str,
        _: u32,
        variant: &'static str,
        length: usize,
    ) -> Result<Sequence<'a>, Failure> {
        self.field(variant)?;
        self.serialize_seq(Some(length))
    }
    fn serialize_map(self, _: Option<usize>) -> Result<Self, Failure> {
        Ok(self)
    }
    fn serialize_struct(self, _: &'static str, _: usize) -> Result<Self, Failure> {
        Ok(self)
    }
    fn serialize_struct_variant(
        mut self,
        _: &'static str,
        _: u32,
        variant: &'static str,
        _: usize,
    ) -> Result<Self, Failure> {
        self.field(variant)?;
        Ok(self)
    }
    fn collect_str<T: fmt::Display + ?Sized>(mut self, value: &T) -> Result<(), Failure> {
        struct Length(usize);
        impl fmt::Write for Length {
            fn write_str(&mut self, text: &str) -> fmt::Result {
                self.0 = self.0.checked_add(text.len()).ok_or(fmt::Error)?;
                Ok(())
            }
        }
        let mut length = Length(0);
        fmt::write(&mut length, format_args!("{value}"))
            .map_err(|_| Failure(super::exhausted()))?;
        self.charge(vector_storage(length.0, 1, 8))
    }
}

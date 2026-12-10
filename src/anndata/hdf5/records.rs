//! Runtime layouts for nested HDF5 records and fields whose widths are stored on disk.

use std::{
    collections::HashMap,
    ffi::{CString, c_void},
    mem::{align_of, size_of},
    ops::Range,
    ptr,
};

use hdf5_metno::{
    Attribute, Dataset, Dataspace, Datatype, Group, H5Type, Hyperslab,
    datatype::CompoundMember,
    plist::DatasetTransfer,
    sync::sync,
    types::{FloatSize, IntSize, TypeDescriptor, VarLenUnicode},
};
use hdf5_metno_sys::{
    h5a::H5Aread,
    h5d::{H5Dread, H5Dwrite},
    h5p::{H5P_DEFAULT, H5Pset_vlen_mem_manager},
    h5t::{
        H5T_class_t, H5Tarray_create2, H5Tget_array_dims2, H5Tget_array_ndims, H5Tget_class,
        H5Tget_super, H5Tis_variable_str,
    },
};

use crate::{
    anndata::{
        ArrayData, TransferError, array_types, element_count,
        stream::{Dtype, RecordField},
    },
    capacity, filled,
};

const MAX_LAYOUT_DEPTH: usize = 32;

pub(super) struct Layout {
    dtype: Dtype,
    hdf: Datatype,
    align: usize,
    vlen: bool,
    kind: Kind,
}

struct Field {
    name: String,
    offset: usize,
    layout: Layout,
}

enum Kind {
    Primitive,
    Record(Vec<Field>),
    Subarray { element: Box<Layout>, count: usize },
}

pub(super) fn uses_layout(datatype: &Datatype) -> Result<bool, TransferError> {
    let class = class(datatype)?;
    if class == H5T_class_t::H5T_STRING {
        // SAFETY: datatype is a live string type and the native API holds its shared lock.
        let variable = sync(|| unsafe { H5Tis_variable_str(datatype.id()) });
        if variable < 0 {
            return Err(hdf_error("inspect string storage"));
        }
        return Ok(variable == 0);
    }
    Ok(matches!(
        class,
        H5T_class_t::H5T_COMPOUND | H5T_class_t::H5T_ARRAY
    ))
}

fn class(datatype: &Datatype) -> Result<H5T_class_t, TransferError> {
    // SAFETY: the identifier belongs to the live datatype borrowed here.
    let class = sync(|| unsafe { H5Tget_class(datatype.id()) });
    if class == H5T_class_t::H5T_NO_CLASS {
        return Err(hdf_error("inspect datatype"));
    }
    Ok(class)
}

pub(super) fn primitive_dtype(descriptor: &TypeDescriptor) -> Result<Dtype, TransferError> {
    Ok(match descriptor {
        TypeDescriptor::Boolean => Dtype::Bool,
        TypeDescriptor::Integer(IntSize::U1) => Dtype::I8,
        TypeDescriptor::Integer(IntSize::U2) => Dtype::I16,
        TypeDescriptor::Integer(IntSize::U4) => Dtype::I32,
        TypeDescriptor::Integer(IntSize::U8) => Dtype::I64,
        TypeDescriptor::Unsigned(IntSize::U1) => Dtype::U8,
        TypeDescriptor::Unsigned(IntSize::U2) => Dtype::U16,
        TypeDescriptor::Unsigned(IntSize::U4) => Dtype::U32,
        TypeDescriptor::Unsigned(IntSize::U8) => Dtype::U64,
        TypeDescriptor::Float(FloatSize::U4) => Dtype::F32,
        TypeDescriptor::Float(FloatSize::U8) => Dtype::F64,
        TypeDescriptor::VarLenAscii | TypeDescriptor::VarLenUnicode => Dtype::Text,
        TypeDescriptor::FixedAscii(width) => Dtype::FixedText {
            width: *width,
            utf8: false,
        },
        TypeDescriptor::FixedUnicode(width) => Dtype::FixedText {
            width: *width,
            utf8: true,
        },
        _ => return Err(format!("unsupported HDF5 datatype {descriptor}").into()),
    })
}

impl Layout {
    pub(super) fn from_file(datatype: &Datatype) -> Result<Self, TransferError> {
        Self::for_read(datatype, 0)
    }

    fn for_read(datatype: &Datatype, depth: usize) -> Result<Self, TransferError> {
        check_depth(depth)?;
        match class(datatype)? {
            H5T_class_t::H5T_COMPOUND => {
                let members = datatype.compound_members()?;
                let mut children = capacity(members.len())?;
                for member in members {
                    let layout = Self::for_read(&member.datatype, depth + 1)
                        .map_err(|error| format!("HDF5 field {:?}: {error}", member.name))?;
                    children.push((member.name, layout));
                }
                Self::compound(children, false)
            }
            H5T_class_t::H5T_ARRAY => {
                let (shape, base) = array_parts(datatype)?;
                Self::array(shape, Self::for_read(&base, depth + 1)?)
            }
            _ => {
                let descriptor = datatype.to_descriptor()?;
                let dtype = primitive_dtype(&descriptor)?;
                // Never convert between fixed and variable text. The descriptor's fixed
                // datatype canonicalizes HDF5 SPACEPAD and NULLTERM to NULLPAD, the convention
                // also used by h5py. Equal NULLPAD types retain embedded NUL bytes.
                let hdf = if dtype == Dtype::Text {
                    datatype.clone()
                } else {
                    Datatype::from_descriptor(&descriptor)?
                };
                Self::primitive(dtype, hdf)
            }
        }
    }

    fn for_write(dtype: &Dtype, packed: bool, depth: usize) -> Result<Self, TransferError> {
        check_depth(depth)?;
        match dtype {
            Dtype::Record(fields) => {
                let mut children = capacity(fields.len())?;
                for field in fields {
                    let layout = Self::for_write(&field.dtype, packed, depth + 1)
                        .map_err(|error| format!("HDF5 field {:?}: {error}", field.name))?;
                    children.push((field.name.clone(), layout));
                }
                Self::compound(children, packed)
            }
            Dtype::Subarray { shape, dtype } => {
                Self::array(shape.clone(), Self::for_write(dtype, packed, depth + 1)?)
            }
            _ => Self::primitive(
                dtype.clone(),
                Datatype::from_descriptor(&descriptor(dtype)?)?,
            ),
        }
    }

    fn primitive(dtype: Dtype, hdf: Datatype) -> Result<Self, TransferError> {
        if hdf.size() == 0 {
            return Err("HDF5 primitive datatype has zero width".into());
        }
        let align = match dtype {
            Dtype::FixedText { .. } => 1,
            Dtype::Text => align_of::<usize>(),
            _ => hdf.size().min(align_of::<u64>()),
        };
        let vlen = dtype == Dtype::Text;
        Ok(Self {
            dtype,
            hdf,
            align,
            vlen,
            kind: Kind::Primitive,
        })
    }

    fn compound(children: Vec<(String, Self)>, packed: bool) -> Result<Self, TransferError> {
        if children.is_empty() {
            return Err("HDF5 compound array requires at least one field".into());
        }
        let mut offset = 0;
        let mut alignment = 1;
        let mut vlen = false;
        let mut members = capacity(children.len())?;
        let mut fields = capacity(children.len())?;
        let mut schema = capacity(children.len())?;
        for (name, layout) in children {
            let align = if packed { 1 } else { layout.align };
            alignment = alignment.max(align);
            offset = aligned(offset, align)?;
            members.push(CompoundMember {
                name: name.clone(),
                offset,
                datatype: layout.hdf.clone(),
            });
            schema.push(RecordField {
                name: name.clone(),
                dtype: layout.dtype.clone(),
                text_width: None,
            });
            vlen |= layout.vlen;
            let end = offset
                .checked_add(layout.hdf.size())
                .ok_or("HDF5 compound extent overflow")?;
            fields.push(Field {
                name,
                offset,
                layout,
            });
            offset = end;
        }
        let hdf = Datatype::compound_with_size(aligned(offset, alignment)?, &members)?;
        Ok(Self {
            dtype: Dtype::Record(schema),
            hdf,
            align: alignment,
            vlen,
            kind: Kind::Record(fields),
        })
    }

    fn array(shape: Vec<usize>, element: Self) -> Result<Self, TransferError> {
        let count = element_count(&shape)?;
        if shape.is_empty() || shape.len() > MAX_LAYOUT_DEPTH || count == 0 {
            return Err(
                "HDF5 subarray dimensions must be nonzero and within the supported rank".into(),
            );
        }
        let size = count
            .checked_mul(element.hdf.size())
            .ok_or("HDF5 subarray extent overflow")?;
        let dims = shape
            .iter()
            .map(|&size| u64::try_from(size))
            .collect::<Result<Vec<_>, _>>()?;
        let hdf: Datatype = sync(|| {
            // SAFETY: the element datatype and the checked, contiguous dimension list live through
            // the call. H5Tarray_create2 returns a new owned datatype handle.
            unsafe {
                hdf5_metno::from_id(H5Tarray_create2(
                    element.hdf.id(),
                    dims.len() as u32,
                    dims.as_ptr(),
                ))
            }
        })?;
        if hdf.size() != size {
            return Err("HDF5 subarray size does not match its dimensions".into());
        }
        Ok(Self {
            dtype: Dtype::Subarray {
                shape,
                dtype: Box::new(element.dtype.clone()),
            },
            hdf,
            align: element.align,
            vlen: element.vlen,
            kind: Kind::Subarray {
                element: Box::new(element),
                count,
            },
        })
    }

    pub(super) fn dtype(&self) -> &Dtype {
        &self.dtype
    }

    pub(super) fn create(
        group: &Group,
        name: &str,
        shape: &[usize],
        chunks: &[usize],
        dtype: &Dtype,
    ) -> Result<(Dataset, Self), TransferError> {
        // AnnData's record reader expects disk fields without alignment padding.
        let packed = Self::for_write(dtype, true, 0)?;
        let native = Self::for_write(dtype, false, 0)?;
        let builder = group.new_dataset_builder().empty_as(&packed.hdf);
        let builder = if shape.is_empty() || shape.contains(&0) {
            builder
        } else {
            builder.chunk(chunks)
        };
        Ok((builder.shape(shape).create(name)?, native))
    }

    pub(super) fn read(
        &self,
        dataset: &Dataset,
        selection: Option<&Hyperslab>,
        len: usize,
    ) -> Result<ArrayData, TransferError> {
        let (file, memory) = spaces(dataset, selection, len)?;
        let mut buffer = Buffer::new(self.hdf.size(), len)?;
        let mut strings = StringArena::default();
        let status = sync(|| {
            let transfer = if self.vlen {
                let transfer = DatasetTransfer::try_new()?;
                let arena = ptr::from_mut(&mut strings).cast();
                // SAFETY: the transfer property list and arena are valid until the synchronous
                // H5Dread returns. Both callbacks access only the arena passed here.
                if unsafe {
                    H5Pset_vlen_mem_manager(
                        transfer.id(),
                        Some(allocate_string),
                        arena,
                        Some(free_string),
                        arena,
                    )
                } < 0
                {
                    return Err(hdf_error("set string allocator"));
                }
                Some(transfer)
            } else {
                None
            };
            // SAFETY: both selections contain exactly len elements, the buffer is aligned and
            // initialized for len values of self.hdf, and all HDF5 handles remain live.
            let status = unsafe {
                H5Dread(
                    dataset.id(),
                    self.hdf.id(),
                    memory.id(),
                    file.id(),
                    transfer.as_ref().map_or(H5P_DEFAULT, |list| list.id()),
                    buffer.words.as_mut_ptr().cast(),
                )
            };
            if status < 0 {
                Err(hdf_error("read compound block"))
            } else {
                Ok(())
            }
        });
        status?;
        self.decode(buffer.bytes(), &Slots::new(len, self.hdf.size()), &strings)
    }

    pub(super) fn write(
        &self,
        dataset: &Dataset,
        ranges: &[Range<usize>],
        data: &ArrayData,
    ) -> Result<(), TransferError> {
        let shape = ranges.iter().map(Range::len).collect::<Vec<_>>();
        let len = element_count(&shape)?;
        if data.len() != len {
            return Err("HDF5 block length differs from selection".into());
        }
        let selection = (!ranges.is_empty()).then(|| super::stream::hyperslab(ranges));
        let (file, memory) = spaces(dataset, selection.as_ref(), len)?;
        let mut buffer = Buffer::new(self.hdf.size(), len)?;
        let mut strings = Vec::new();
        self.encode(
            data,
            buffer.bytes_mut(),
            &Slots::new(len, self.hdf.size()),
            &mut strings,
        )?;
        sync(|| {
            // SAFETY: the checked memory and file selections agree, and the aligned buffer and all
            // C strings that it references remain live through the synchronous H5Dwrite.
            let status = unsafe {
                H5Dwrite(
                    dataset.id(),
                    self.hdf.id(),
                    memory.id(),
                    file.id(),
                    H5P_DEFAULT,
                    buffer.words.as_ptr().cast(),
                )
            };
            if status < 0 {
                Err(hdf_error("write compound block"))
            } else {
                Ok(())
            }
        })
    }

    fn decode(
        &self,
        bytes: &[u8],
        slots: &Slots,
        strings: &StringArena,
    ) -> Result<ArrayData, TransferError> {
        match (&self.kind, &self.dtype) {
            (Kind::Record(fields), _) => {
                let mut values = capacity(fields.len())?;
                for field in fields {
                    let start = slots.at(field.offset);
                    let data = field
                        .layout
                        .decode(bytes, &start, strings)
                        .map_err(|error| format!("HDF5 field {:?}: {error}", field.name))?;
                    values.push((field.name.clone(), data));
                }
                Ok(ArrayData::Record {
                    fields: values,
                    len: slots.len,
                })
            }
            (Kind::Subarray { element, count }, Dtype::Subarray { shape, .. }) => {
                Ok(ArrayData::Subarray {
                    shape: shape.clone(),
                    values: Box::new(element.decode(
                        bytes,
                        &slots.expand(*count, element.hdf.size())?,
                        strings,
                    )?),
                    len: slots.len,
                })
            }
            (Kind::Primitive, _) => self.decode_primitive(bytes, slots, strings),
            _ => Err("inconsistent HDF5 layout".into()),
        }
    }

    fn decode_primitive(
        &self,
        bytes: &[u8],
        slots: &Slots,
        strings: &StringArena,
    ) -> Result<ArrayData, TransferError> {
        macro_rules! decode {
            ([]; $(($variant:ident, $ty:ty, $zarr:ident)),+) => {
                match &self.dtype {
                    $(Dtype::$variant => read_typed!($variant, $ty)),+,
                    Dtype::FixedText { width, utf8 } => {
                        let size = width.checked_mul(slots.len).ok_or("HDF5 string extent overflow")?;
                        let mut data = capacity(size)?;
                        for value in slots.bytes(bytes, *width) {
                            data.extend_from_slice(value);
                        }
                        Ok(ArrayData::FixedText { width: *width, utf8: *utf8, bytes: data })
                    }
                    _ => Err("expected primitive HDF5 array".into()),
                }
            };
        }
        macro_rules! read_typed {
            (Bool, $ty:ty) => {{
                let mut data = capacity(slots.len)?;
                for value in slots.bytes(bytes, 1) {
                    data.push(match value[0] {
                        0 => false,
                        1 => true,
                        _ => return Err("invalid HDF5 boolean value".into()),
                    });
                }
                Ok(ArrayData::Bool(data))
            }};
            (Text, $ty:ty) => {{
                let mut data = capacity(slots.len)?;
                for value in slots.bytes(bytes, size_of::<usize>()) {
                    let address = usize::from_ne_bytes(value.try_into()?);
                    data.push(strings.get(address)?);
                }
                Ok(ArrayData::Text(data))
            }};
            ($variant:ident, $ty:ty) => {{
                let mut data = capacity(slots.len)?;
                for value in slots.bytes(bytes, size_of::<$ty>()) {
                    data.push(<$ty>::from_ne_bytes(value.try_into()?));
                }
                Ok(ArrayData::$variant(data))
            }};
        }
        array_types!(decode)
    }

    fn encode(
        &self,
        data: &ArrayData,
        bytes: &mut [u8],
        slots: &Slots,
        strings: &mut Vec<CString>,
    ) -> Result<(), TransferError> {
        if data.len() != slots.len {
            return Err("HDF5 field record count differs from the block".into());
        }
        match (&self.kind, &self.dtype, data) {
            (Kind::Record(fields), _, ArrayData::Record { fields: values, .. })
                if fields.len() == values.len() =>
            {
                for (field, (name, value)) in fields.iter().zip(values) {
                    if field.name != *name {
                        return Err("HDF5 record field names differ from the layout".into());
                    }
                    field
                        .layout
                        .encode(value, bytes, &slots.at(field.offset), strings)
                        .map_err(|error| format!("HDF5 field {name:?}: {error}"))?;
                }
                Ok(())
            }
            (
                Kind::Subarray { element, count },
                Dtype::Subarray { shape, .. },
                ArrayData::Subarray {
                    shape: actual,
                    values,
                    ..
                },
            ) if shape == actual => element.encode(
                values,
                bytes,
                &slots.expand(*count, element.hdf.size())?,
                strings,
            ),
            (Kind::Primitive, _, _) => self.encode_primitive(data, bytes, slots, strings),
            _ => Err("HDF5 compound block does not match datatype".into()),
        }
    }

    fn encode_primitive(
        &self,
        data: &ArrayData,
        bytes: &mut [u8],
        slots: &Slots,
        strings: &mut Vec<CString>,
    ) -> Result<(), TransferError> {
        macro_rules! encode {
            ([]; $(($variant:ident, $ty:ty, $zarr:ident)),+) => {
                match (&self.dtype, data) {
                    $((Dtype::$variant, ArrayData::$variant(data)) => write_typed!($variant, $ty, data)),+,
                    (Dtype::FixedText { width, utf8 }, ArrayData::FixedText { width: actual, utf8: actual_utf8, bytes: data })
                        if width == actual && utf8 == actual_utf8 && data.len() == width.checked_mul(slots.len).ok_or("HDF5 string extent overflow")? => {
                        for (offset, value) in slots.offsets().zip(data.chunks_exact(*width)) {
                            bytes[offset..offset + width].copy_from_slice(value);
                        }
                    }
                    _ => return Err("HDF5 field does not match primitive layout".into()),
                }
            };
        }
        macro_rules! write_typed {
            (Bool, $ty:ty, $values:expr) => {
                for (offset, value) in slots.offsets().zip($values) {
                    bytes[offset] = u8::from(*value);
                }
            };
            (Text, $ty:ty, $values:expr) => {{
                strings.try_reserve($values.len())?;
                for (offset, value) in slots.offsets().zip($values) {
                    let text = CString::new(value.as_str())?;
                    let pointer = text.as_ptr();
                    // SAFETY: the slot is sized for one C pointer. Copying the pointer's
                    // representation preserves its provenance into the HDF memory type.
                    unsafe {
                        ptr::copy_nonoverlapping(
                            ptr::from_ref(&pointer).cast::<u8>(),
                            bytes[offset..offset + size_of::<usize>()].as_mut_ptr(),
                            size_of::<usize>(),
                        );
                    }
                    strings.push(text);
                }
            }};
            ($variant:ident, $ty:ty, $values:expr) => {
                for (offset, value) in slots.offsets().zip($values) {
                    bytes[offset..offset + size_of::<$ty>()].copy_from_slice(&value.to_ne_bytes());
                }
            };
        }
        array_types!(encode);
        Ok(())
    }
}

fn descriptor(dtype: &Dtype) -> Result<TypeDescriptor, TransferError> {
    macro_rules! native {
        ([]; $(($variant:ident, $ty:ty, $zarr:ident)),+) => {
            match dtype {
                $(Dtype::$variant => Ok(leaf!($variant, $ty))),+,
                Dtype::FixedText { width, utf8: false } if *width != 0 => Ok(TypeDescriptor::FixedAscii(*width)),
                Dtype::FixedText { width, utf8: true } if *width != 0 => Ok(TypeDescriptor::FixedUnicode(*width)),
                _ => Err("invalid primitive HDF5 field type".into()),
            }
        };
    }
    macro_rules! leaf {
        (Text, $ty:ty) => {
            VarLenUnicode::type_descriptor()
        };
        ($variant:ident, $ty:ty) => {
            <$ty as H5Type>::type_descriptor()
        };
    }
    array_types!(native)
}

/// Read storage-level character attributes as logical text for the AnnData manifest.
pub(super) fn read_fixed_attribute(
    attribute: &Attribute,
    descriptor: &TypeDescriptor,
    count: usize,
) -> Result<ArrayData, TransferError> {
    let datatype = Datatype::from_descriptor(descriptor)?;
    let width = datatype.size();
    if width == 0 {
        return Err("HDF5 string attribute has zero width".into());
    }
    if count == 0 {
        return Ok(ArrayData::Text(Vec::new()));
    }
    let mut buffer = Buffer::new(width, count)?;
    sync(|| {
        // SAFETY: this caller holds a valid HDF5 attribute with exactly count elements.
        // The initialized buffer holds count values of datatype, which has fixed width.
        let status = unsafe {
            H5Aread(
                attribute.id(),
                datatype.id(),
                buffer.words.as_mut_ptr().cast(),
            )
        };
        if status < 0 {
            Err(hdf_error("read fixed text attribute"))
        } else {
            Ok(())
        }
    })?;
    let values = buffer
        .bytes()
        .chunks_exact(width)
        .map(|text| {
            let len = text
                .iter()
                .rposition(|&value| value != 0)
                .map_or(0, |index| index + 1);
            super::decode_text(&text[..len])
        })
        .collect::<Result<_, _>>()?;
    Ok(ArrayData::Text(values))
}

fn array_parts(datatype: &Datatype) -> Result<(Vec<usize>, Datatype), TransferError> {
    sync(|| {
        // SAFETY: datatype is a live H5T_ARRAY. The rank from HDF5 bounds the initialized
        // dimension buffer, and H5Tget_super returns a fresh handle owned by the result.
        let (dims, base) = unsafe {
            let rank = H5Tget_array_ndims(datatype.id());
            if rank <= 0 || rank as usize > MAX_LAYOUT_DEPTH {
                return Err("unsupported HDF5 array datatype rank".into());
            }
            let mut dims = vec![0; rank as usize];
            if H5Tget_array_dims2(datatype.id(), dims.as_mut_ptr()) != rank {
                return Err(hdf_error("read subarray dimensions"));
            }
            (dims, hdf5_metno::from_id(H5Tget_super(datatype.id()))?)
        };
        let shape = dims
            .into_iter()
            .map(usize::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        Ok((shape, base))
    })
}

fn aligned(offset: usize, align: usize) -> Result<usize, TransferError> {
    offset
        .checked_next_multiple_of(align)
        .ok_or_else(|| "HDF5 memory alignment overflow".into())
}

fn check_depth(depth: usize) -> Result<(), TransferError> {
    if depth > MAX_LAYOUT_DEPTH {
        Err("HDF5 compound nesting exceeds the depth limit".into())
    } else {
        Ok(())
    }
}

fn spaces(
    dataset: &Dataset,
    selection: Option<&Hyperslab>,
    len: usize,
) -> Result<(Dataspace, Dataspace), TransferError> {
    let file = dataset.space()?;
    let file = if let Some(selection) = selection {
        file.select(selection.clone())?
    } else {
        file
    };
    if file.selection_size() != len || len == 0 {
        return Err("HDF5 compound selection size differs from the block".into());
    }
    Ok((file, Dataspace::try_new([len])?))
}

fn hdf_error(operation: &str) -> TransferError {
    match hdf5_metno::Error::query() {
        Ok(error) => format!("HDF5 {operation}: {error}").into(),
        Err(_) => format!("HDF5 could not {operation}").into(),
    }
}

struct Buffer {
    words: Vec<u64>,
    len: usize,
}

impl Buffer {
    fn new(width: usize, count: usize) -> Result<Self, TransferError> {
        let len = width
            .checked_mul(count)
            .ok_or("HDF5 compound buffer extent overflow")?;
        let words = filled(len.div_ceil(size_of::<u64>()), 0_u64)?;
        Ok(Self { words, len })
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: all u64 words are initialized, and len is within the allocation.
        unsafe { std::slice::from_raw_parts(self.words.as_ptr().cast(), self.len) }
    }

    fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: all u64 words are initialized, len is within the allocation, and &mut self
        // ensures this view is unique. Every byte pattern is valid for u64.
        unsafe { std::slice::from_raw_parts_mut(self.words.as_mut_ptr().cast(), self.len) }
    }
}

#[derive(Clone)]
struct Slots {
    start: usize,
    dims: Vec<(usize, usize)>,
    len: usize,
}

impl Slots {
    fn new(len: usize, stride: usize) -> Self {
        Self {
            start: 0,
            dims: vec![(len, stride)],
            len,
        }
    }

    fn at(&self, offset: usize) -> Self {
        let mut slots = self.clone();
        slots.start += offset;
        slots
    }

    fn expand(&self, count: usize, stride: usize) -> Result<Self, TransferError> {
        let mut slots = self.clone();
        slots.len = self
            .len
            .checked_mul(count)
            .ok_or("HDF5 expanded block length overflow")?;
        slots.dims.push((count, stride));
        Ok(slots)
    }

    fn offsets(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.len).map(|mut index| {
            let mut offset = self.start;
            for &(length, stride) in self.dims.iter().rev() {
                offset += (index % length) * stride;
                index /= length;
            }
            offset
        })
    }

    fn bytes<'a>(&'a self, bytes: &'a [u8], width: usize) -> impl Iterator<Item = &'a [u8]> + 'a {
        self.offsets()
            .map(move |offset| &bytes[offset..offset + width])
    }
}

#[derive(Default)]
struct StringArena {
    blocks: HashMap<usize, Vec<u8>>,
}

impl StringArena {
    fn get(&self, address: usize) -> Result<String, TransferError> {
        if address == 0 {
            return Ok(String::new());
        }
        let bytes = self
            .blocks
            .get(&address)
            .ok_or("HDF5 returned an unowned string pointer")?;
        let end = bytes
            .iter()
            .position(|&byte| byte == 0)
            .ok_or("HDF5 string has no terminator")?;
        super::decode_text(&bytes[..end])
    }
}

unsafe extern "C" fn allocate_string(size: usize, info: *mut c_void) -> *mut c_void {
    // SAFETY: HDF5 invokes the callback synchronously with the arena installed by Layout::read.
    let arena = unsafe { &mut *info.cast::<StringArena>() };
    let mut bytes = Vec::new();
    if arena.blocks.try_reserve(1).is_err() || bytes.try_reserve_exact(size.max(1)).is_err() {
        return ptr::null_mut();
    }
    bytes.resize(size.max(1), 0);
    let allocation = bytes.as_mut_ptr();
    arena.blocks.insert(allocation.addr(), bytes);
    allocation.cast()
}

unsafe extern "C" fn free_string(address: *mut c_void, info: *mut c_void) {
    // SAFETY: the callback receives the live arena from Layout::read. Removing by address
    // avoids dereferencing any HDF5 pointer and leaves all other live allocations intact.
    let arena = unsafe { &mut *info.cast::<StringArena>() };
    arena.blocks.remove(&address.addr());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(name: &str, dtype: Dtype) -> RecordField {
        RecordField {
            name: name.to_owned(),
            dtype,
            text_width: None,
        }
    }

    #[test]
    fn fixed_text_canonicalizes_legacy_hdf5_padding() -> Result<(), TransferError> {
        use hdf5_metno_sys::{
            h5s::H5S_ALL,
            h5t::{H5T_str_t, H5Tset_strpad},
        };

        let temporary = tempfile::tempdir()?;
        let file = hdf5_metno::File::create(temporary.path().join("padding.h5"))?;
        let ascii = Datatype::from_descriptor(&TypeDescriptor::FixedAscii(5))?;
        let utf8 = Datatype::from_descriptor(&TypeDescriptor::FixedUnicode(5))?;
        sync(|| {
            // SAFETY: these two datatypes were just created and have not been attached.
            unsafe {
                assert_eq!(H5Tset_strpad(ascii.id(), H5T_str_t::H5T_STR_SPACEPAD), 0);
                assert_eq!(H5Tset_strpad(utf8.id(), H5T_str_t::H5T_STR_NULLTERM), 0);
            }
        });
        let dtype = Datatype::compound(&[
            CompoundMember {
                name: "spacepad".into(),
                offset: 0,
                datatype: ascii,
            },
            CompoundMember {
                name: "nullterm".into(),
                offset: 5,
                datatype: utf8,
            },
        ])?;
        let dataset = file
            .new_dataset_builder()
            .empty_as(&dtype)
            .shape([1])
            .create("legacy")?;
        let bytes = [b'a', b'b', b' ', b' ', b' ', 0xce, 0xb1, 0, b'x', b'y'];
        sync(|| {
            // SAFETY: both selections describe one record of the same datatype, exactly
            // matching the ten initialized bytes in the input buffer.
            let status = unsafe {
                H5Dwrite(
                    dataset.id(),
                    dtype.id(),
                    H5S_ALL,
                    H5S_ALL,
                    H5P_DEFAULT,
                    bytes.as_ptr().cast(),
                )
            };
            assert_eq!(status, 0);
        });

        let layout = Layout::from_file(&dtype)?;
        let ArrayData::Record { fields, len: 1 } = layout.read(&dataset, None, 1)? else {
            panic!("expected one record");
        };
        assert!(
            matches!(&fields[0].1, ArrayData::FixedText { width: 5, utf8: false, bytes }
            if bytes == b"ab\0\0\0")
        );
        assert!(
            matches!(&fields[1].1, ArrayData::FixedText { width: 5, utf8: true, bytes }
            if bytes == b"\xce\xb1\0\0\0")
        );
        Ok(())
    }

    #[test]
    fn nested_compounds_preserve_shapes_widths_and_strings() -> Result<(), TransferError> {
        let temporary = tempfile::tempdir()?;
        let file = hdf5_metno::File::create(temporary.path().join("records.h5"))?;
        let inner = Dtype::Record(vec![
            field("label", Dtype::Text),
            field("count", Dtype::U64),
            field(
                "matrix",
                Dtype::Subarray {
                    shape: vec![2, 3],
                    dtype: Box::new(Dtype::I16),
                },
            ),
        ]);
        let dtype = Dtype::Record(vec![
            field(
                "code",
                Dtype::FixedText {
                    width: 5,
                    utf8: false,
                },
            ),
            field(
                "payload",
                Dtype::Subarray {
                    shape: vec![2],
                    dtype: Box::new(inner),
                },
            ),
            field("score", Dtype::F32),
        ]);
        let (dataset, writer) = Layout::create(&file, "records", &[2, 2], &[1, 2], &dtype)?;
        let large = (1_u64 << 63) + 9;
        for row in 0..2 {
            let block = ArrayData::Record {
                fields: vec![
                    (
                        "code".into(),
                        ArrayData::FixedText {
                            width: 5,
                            utf8: false,
                            bytes: b"q\0r\0\0third".to_vec(),
                        },
                    ),
                    (
                        "payload".into(),
                        ArrayData::Subarray {
                            shape: vec![2],
                            values: Box::new(ArrayData::Record {
                                fields: vec![
                                    (
                                        "label".into(),
                                        ArrayData::Text(vec![
                                            "first".into(),
                                            "".into(),
                                            "cell-\u{03b1}".into(),
                                            "last".into(),
                                        ]),
                                    ),
                                    (
                                        "count".into(),
                                        ArrayData::U64(vec![large, 3, row as u64, large + 1]),
                                    ),
                                    (
                                        "matrix".into(),
                                        ArrayData::Subarray {
                                            shape: vec![2, 3],
                                            values: Box::new(ArrayData::I16(
                                                (0..24).map(|value| value - 4).collect(),
                                            )),
                                            len: 4,
                                        },
                                    ),
                                ],
                                len: 4,
                            }),
                            len: 2,
                        },
                    ),
                    ("score".into(), ArrayData::F32(vec![row as f32, -0.0])),
                ],
                len: 2,
            };
            writer.write(&dataset, &[row..row + 1, 0..2], &block)?;
        }

        let reader = Layout::from_file(&dataset.dtype()?)?;
        assert_eq!(reader.dtype(), &dtype);
        let selection = super::super::stream::hyperslab(&[0..2, 1..2]);
        let ArrayData::Record { fields, len: 2 } = reader.read(&dataset, Some(&selection), 2)?
        else {
            panic!("expected two selected records");
        };
        assert!(
            matches!(&fields[0].1, ArrayData::FixedText { width: 5, utf8: false, bytes }
            if bytes == b"thirdthird")
        );
        let ArrayData::Subarray {
            shape,
            values,
            len: 2,
        } = &fields[1].1
        else {
            panic!("expected an array of records");
        };
        assert_eq!(shape, &[2]);
        let ArrayData::Record {
            fields: inner,
            len: 4,
        } = values.as_ref()
        else {
            panic!("expected four nested records");
        };
        assert!(matches!(&inner[0].1, ArrayData::Text(values)
            if values == &["cell-\u{03b1}", "last", "cell-\u{03b1}", "last"]));
        assert!(
            matches!(&inner[1].1, ArrayData::U64(values) if values == &[0, large+1, 1, large+1])
        );
        assert!(
            matches!(&inner[2].1, ArrayData::Subarray { shape, values, len: 4 }
            if shape == &[2, 3] && matches!(values.as_ref(), ArrayData::I16(values)
                if values == &(8..20).chain(8..20).collect::<Vec<_>>()))
        );
        assert!(matches!(&fields[2].1, ArrayData::F32(values)
            if values.iter().all(|value| value.to_bits() == (-0.0_f32).to_bits())));
        Ok(())
    }
}

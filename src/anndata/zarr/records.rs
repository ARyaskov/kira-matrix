use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    ops::Range,
    path::{Path, PathBuf},
};

use base64::{Engine, engine::general_purpose::STANDARD as BASE64};
use serde_json::{Value as Json, json};
use zarrs::array::{ArrayBuilder, ArrayBytes, ArrayMetadata, CodecOptions, data_type};

use super::{Store, StoredArray, zarr_ranges};
use crate::anndata::{
    ArrayData, Attrs, TransferError, element_count,
    portable::check_zarr_attrs,
    stream::{Dtype, InputArray, InputKind, InputNode, OutputArray, RecordField},
};

const RECORD_FIELDS: &str = "kira-matrix:record-fields:v1";
const MAX_DEPTH: usize = 64;

type FieldPath = Vec<String>;
type ExtendedFields = BTreeMap<FieldPath, Json>;

#[derive(Clone, Copy)]
enum Endian {
    Little,
    Big,
}

enum Packing {
    Numeric,
    Utf32,
    FixedText,
    Record(Vec<Field>),
    Subarray {
        shape: Vec<usize>,
        item: Box<Layout>,
        count: usize,
    },
}

struct Layout {
    dtype: Dtype,
    width: usize,
    endian: Endian,
    packing: Packing,
}

struct Field {
    name: String,
    offset: usize,
    layout: Layout,
}

impl Layout {
    fn primitive(dtype: Dtype, endian: Endian) -> Result<Self, TransferError> {
        let (width, packing) = match &dtype {
            Dtype::Bool | Dtype::I8 | Dtype::U8 => (1, Packing::Numeric),
            Dtype::I16 | Dtype::U16 => (2, Packing::Numeric),
            Dtype::I32 | Dtype::U32 | Dtype::F32 => (4, Packing::Numeric),
            Dtype::I64 | Dtype::U64 | Dtype::F64 => (8, Packing::Numeric),
            Dtype::FixedText { width, .. } if *width != 0 => (*width, Packing::FixedText),
            _ => return Err("invalid Zarr record scalar dtype".into()),
        };
        Ok(Self {
            dtype,
            width,
            endian,
            packing,
        })
    }

    fn text(width: usize, endian: Endian) -> Result<Self, TransferError> {
        if width == 0 || !width.is_multiple_of(4) {
            return Err("invalid UTF-32 record field width".into());
        }
        Ok(Self {
            dtype: Dtype::Text,
            width,
            endian,
            packing: Packing::Utf32,
        })
    }

    fn record(
        fields: impl IntoIterator<Item = Result<(String, Self), TransferError>>,
        endian: Endian,
    ) -> Result<Self, TransferError> {
        let mut names = BTreeSet::new();
        let mut members = Vec::new();
        let mut schema = Vec::new();
        let mut width = 0_usize;
        for field in fields {
            let (name, layout) = field?;
            if name.is_empty() || !names.insert(name.clone()) {
                return Err("Zarr record field names must be nonempty and unique".into());
            }
            let offset = width;
            width = width
                .checked_add(layout.width)
                .ok_or("Zarr record width overflow")?;
            schema.push(RecordField {
                name: name.clone(),
                dtype: layout.dtype.clone(),
                text_width: layout.text_width(),
            });
            members.push(Field {
                name,
                offset,
                layout,
            });
        }
        if width == 0 {
            return Err("Zarr record must have at least one field".into());
        }
        Ok(Self {
            dtype: Dtype::Record(schema),
            width,
            endian,
            packing: Packing::Record(members),
        })
    }

    fn subarray(shape: Vec<usize>, item: Self, endian: Endian) -> Result<Self, TransferError> {
        if shape.is_empty() || shape.contains(&0) {
            return Err("Zarr subarray dimensions must be nonempty and positive".into());
        }
        let count = element_count(&shape)?;
        let width = count
            .checked_mul(item.width)
            .ok_or("Zarr subarray width overflow")?;
        let dtype = Dtype::Subarray {
            shape: shape.clone(),
            dtype: Box::new(item.dtype.clone()),
        };
        Ok(Self {
            dtype,
            width,
            endian,
            packing: Packing::Subarray {
                shape,
                item: Box::new(item),
                count,
            },
        })
    }

    fn from_dtype(
        dtype: Dtype,
        text_width: Option<usize>,
        depth: usize,
    ) -> Result<Self, TransferError> {
        check_depth(depth)?;
        let endian = Endian::Little;
        match dtype {
            Dtype::Record(fields) => Self::record(
                fields.into_iter().map(|field| {
                    Ok((
                        field.name,
                        Self::from_dtype(field.dtype, field.text_width, depth + 1)?,
                    ))
                }),
                endian,
            ),
            Dtype::Subarray { shape, dtype } => Self::subarray(
                shape,
                Self::from_dtype(*dtype, text_width, depth + 1)?,
                endian,
            ),
            Dtype::Text => {
                let width = text_width
                    .and_then(|width| width.checked_mul(4))
                    .ok_or("missing or overflowing Zarr record string width")?;
                Self::text(width, endian)
            }
            dtype => Self::primitive(dtype, endian),
        }
    }

    fn bits(&self) -> Result<usize, TransferError> {
        self.width
            .checked_mul(8)
            .ok_or_else(|| "Zarr record bit width overflow".into())
    }

    fn text_width(&self) -> Option<usize> {
        match &self.packing {
            Packing::Utf32 => Some(self.width / 4),
            Packing::Subarray { item, .. } => item.text_width(),
            _ => None,
        }
    }

    fn needs_endian(&self) -> bool {
        match &self.packing {
            Packing::Record(fields) => fields.iter().any(|field| field.layout.needs_endian()),
            // These values are either bytes or have a separate byte layout.
            Packing::FixedText | Packing::Subarray { .. } => false,
            _ => self.width > 1,
        }
    }
}

pub(super) fn open(
    store: &Store,
    dir: &Path,
    key: &str,
    v3: Option<Json>,
) -> Result<Option<InputNode>, TransferError> {
    let (alias, layout) = if let Some(mut metadata) = v3 {
        let original = &metadata["data_type"];
        let dtype_name = type_name(original);
        let bridge = metadata["attributes"].get(RECORD_FIELDS);
        if !matches!(
            dtype_name,
            Some("struct" | "structured" | "null_terminated_bytes")
        ) && bridge.is_none()
        {
            return Ok(None);
        }
        let mut extended = parse_extensions(bridge)?;
        let declared = metadata["codecs"]
            .as_array()
            .and_then(|codecs| bytes_endian(codecs));
        let endian = match declared {
            Some("big") => Endian::Big,
            Some("little") | None => Endian::Little,
            _ => return Err("invalid Zarr record endian configuration".into()),
        };
        let layout = parse_v3(original, endian, &mut Vec::new(), &mut extended, false, 0)?;
        if !extended.is_empty() {
            return Err("Zarr record extension refers to missing or incompatible fields".into());
        }
        if declared.is_none() && layout.needs_endian() {
            return Err("Zarr record requires a bytes codec declaring endianness".into());
        }
        let mut fill = crate::filled(layout.width, 0u8)?;
        layout.encode_fill(&metadata["fill_value"], &mut fill)?;
        metadata["fill_value"] = json!(fill);
        metadata["data_type"] = json!(format!("r{}", layout.bits()?));
        if let Some(attrs) = metadata["attributes"].as_object_mut() {
            attrs.remove(RECORD_FIELDS);
        }
        let alias: zarrs::array::ArrayMetadataV3 = serde_json::from_value(metadata)?;
        if let Some((name, _)) = alias
            .additional_fields
            .iter()
            .find(|(_, field)| field.must_understand())
        {
            return Err(format!("unsupported mandatory Zarr record metadata {name:?}").into());
        }
        (ArrayMetadata::V3(alias), layout)
    } else {
        let mut metadata: Json = serde_json::from_slice(&fs::read(dir.join(".zarray"))?)?;
        let dtype = &metadata["dtype"];
        if !dtype.is_array() && !dtype.as_str().is_some_and(is_v2_fixed_text) {
            return Ok(None);
        }
        let layout = parse_v2(dtype, 0)?;
        if matches!(layout.dtype, Dtype::FixedText { .. }) {
            // Zarr v2 may serialize a fixed byte string without its NUL padding.
            let mut fill = match &metadata["fill_value"] {
                Json::Null => Vec::new(),
                Json::String(encoded) => BASE64.decode(encoded)?,
                _ => return Err("invalid Zarr v2 fixed-string fill".into()),
            };
            if fill.len() > layout.width {
                return Err("Zarr v2 fixed-string fill exceeds its field width".into());
            }
            fill.try_reserve_exact(layout.width - fill.len())?;
            fill.resize(layout.width, 0);
            metadata["fill_value"] = json!(BASE64.encode(fill));
        }
        metadata["dtype"] = json!(format!("|V{}", layout.width));
        let mut alias: zarrs::array::ArrayMetadataV2 = serde_json::from_value(metadata)?;
        if let Some(attrs) = read_optional_attrs(dir)? {
            if attrs.contains_key(RECORD_FIELDS) {
                return Err("reserved Zarr record extension key on a native Zarr v2 array".into());
            }
            alias.attributes = attrs;
        }
        (ArrayMetadata::V2(alias), layout)
    };

    let array = StoredArray::new_with_metadata(store.clone(), key, alias)?;
    let attrs = array.attributes().clone();
    check_zarr_attrs(&attrs)?;
    let shape = array
        .shape()
        .iter()
        .map(|&len| usize::try_from(len))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Some(InputNode {
        attrs,
        kind: InputKind::Array(Box::new(Source {
            array,
            shape,
            layout,
        })),
    }))
}

fn read_optional_attrs(dir: &Path) -> Result<Option<Attrs>, TransferError> {
    match fs::read(dir.join(".zattrs")) {
        Ok(data) => Ok(Some(serde_json::from_slice(&data)?)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.into()),
    }
}

fn bytes_endian(codecs: &[Json]) -> Option<&str> {
    codecs
        .iter()
        .find_map(|codec| match codec["name"].as_str() {
            Some("bytes") => codec["configuration"]["endian"].as_str(),
            Some("sharding_indexed") => bytes_endian(codec["configuration"]["codecs"].as_array()?),
            _ => None,
        })
}

fn parse_extensions(value: Option<&Json>) -> Result<ExtendedFields, TransferError> {
    let mut result = ExtendedFields::new();
    let Some(value) = value else {
        return Ok(result);
    };
    let fields = value
        .as_object()
        .filter(|map| map.len() == 1)
        .and_then(|map| map.get("fields"))
        .and_then(Json::as_array)
        .ok_or("invalid Zarr record extension metadata")?;
    if fields.is_empty() {
        return Err("Zarr record extension contains no fields".into());
    }
    for field in fields {
        let field = field
            .as_object()
            .filter(|map| map.len() == 2)
            .ok_or("invalid Zarr record extension entry")?;
        let path = field
            .get("path")
            .and_then(Json::as_array)
            .ok_or("missing Zarr record extension field path")?;
        let path = path
            .iter()
            .map(|part| {
                part.as_str()
                    .filter(|name| !name.is_empty())
                    .map(str::to_owned)
                    .ok_or("invalid Zarr record extension path segment")
            })
            .collect::<Result<Vec<_>, _>>()?;
        check_depth(path.len())?;
        let dtype = field
            .get("type")
            .ok_or("missing Zarr record extension field type")?;
        if result.insert(path, dtype.clone()).is_some() {
            return Err("duplicate Zarr record extension field path".into());
        }
    }
    Ok(result)
}

fn check_depth(depth: usize) -> Result<(), TransferError> {
    if depth > MAX_DEPTH {
        return Err("Zarr record schema exceeds the nesting limit".into());
    }
    Ok(())
}

fn is_v2_fixed_text(dtype: &str) -> bool {
    dtype.as_bytes().get(1) == Some(&b'S')
}

fn parse_v2(value: &Json, depth: usize) -> Result<Layout, TransferError> {
    check_depth(depth)?;
    if let Some(fields) = value.as_array() {
        return Layout::record(
            fields.iter().map(|field| {
                let field = field
                    .as_array()
                    .filter(|parts| (2..=3).contains(&parts.len()))
                    .ok_or("invalid Zarr v2 record field descriptor")?;
                let name = field[0]
                    .as_str()
                    .ok_or("invalid Zarr v2 record field name")?;
                let layout = parse_v2(&field[1], depth + 1)?;
                let layout = if let Some(shape) = field.get(2) {
                    let endian = layout.endian;
                    let shape = if let Some(length) = shape.as_u64() {
                        vec![usize::try_from(length)?]
                    } else {
                        parse_shape(shape)?
                    };
                    Layout::subarray(shape, layout, endian)?
                } else {
                    layout
                };
                Ok((name.to_owned(), layout))
            }),
            Endian::Little,
        );
    }
    let descriptor = value
        .as_str()
        .ok_or("missing Zarr v2 record member dtype")?;
    let mut chars = descriptor.chars();
    let endian = match chars.next() {
        Some('<' | '|') => Endian::Little,
        Some('>') => Endian::Big,
        Some('=') if cfg!(target_endian = "little") => Endian::Little,
        Some('=') => Endian::Big,
        _ => return Err("invalid Zarr v2 record field endian".into()),
    };
    let descriptor = chars.as_str();
    let dtype = match descriptor {
        "b1" => Dtype::Bool,
        "i1" => Dtype::I8,
        "i2" => Dtype::I16,
        "i4" => Dtype::I32,
        "i8" => Dtype::I64,
        "u1" => Dtype::U8,
        "u2" => Dtype::U16,
        "u4" => Dtype::U32,
        "u8" => Dtype::U64,
        "f4" => Dtype::F32,
        "f8" => Dtype::F64,
        text if text.starts_with('S') => Dtype::FixedText {
            width: text[1..].parse()?,
            utf8: false,
        },
        text if text.starts_with('U') => {
            let width = text[1..]
                .parse::<usize>()?
                .checked_mul(4)
                .ok_or("UTF-32 width overflow")?;
            return Layout::text(width, endian);
        }
        _ => return Err(format!("unsupported Zarr v2 record field dtype {descriptor:?}").into()),
    };
    Layout::primitive(dtype, endian)
}

fn type_name(value: &Json) -> Option<&str> {
    value.as_str().or_else(|| value.get("name")?.as_str())
}

fn parse_shape(value: &Json) -> Result<Vec<usize>, TransferError> {
    value
        .as_array()
        .ok_or("missing Zarr record subarray shape")?
        .iter()
        .map(|length| {
            Ok(usize::try_from(
                length.as_u64().ok_or("invalid Zarr subarray dimension")?,
            )?)
        })
        .collect()
}

fn parse_v3(
    value: &Json,
    endian: Endian,
    path: &mut FieldPath,
    extended: &mut ExtendedFields,
    logical: bool,
    depth: usize,
) -> Result<Layout, TransferError> {
    check_depth(depth)?;
    let name = type_name(value).ok_or("missing Zarr v3 record field dtype")?;
    let dtype = match name {
        "bool" => Dtype::Bool,
        "int8" => Dtype::I8,
        "int16" => Dtype::I16,
        "int32" => Dtype::I32,
        "int64" => Dtype::I64,
        "uint8" => Dtype::U8,
        "uint16" => Dtype::U16,
        "uint32" => Dtype::U32,
        "uint64" => Dtype::U64,
        "float32" => Dtype::F32,
        "float64" => Dtype::F64,
        "fixed_length_utf32" => return Layout::text(v3_width(value)?, endian),
        "null_terminated_bytes" => Dtype::FixedText {
            width: v3_width(value)?,
            utf8: false,
        },
        "struct" | "structured" => {
            let fields = value["configuration"]["fields"]
                .as_array()
                .ok_or("missing Zarr record fields")?;
            return Layout::record(
                fields.iter().map(|field| {
                    let (name, dtype) =
                        if let Some(pair) = field.as_array().filter(|pair| pair.len() == 2) {
                            (&pair[0], &pair[1])
                        } else {
                            (&field["name"], &field["data_type"])
                        };
                    let name = name.as_str().ok_or("invalid Zarr record field name")?;
                    path.push(name.to_owned());
                    let parsed = parse_v3(dtype, endian, path, extended, logical, depth + 1);
                    path.pop();
                    Ok((name.to_owned(), parsed?))
                }),
                endian,
            );
        }
        "raw_bytes" if !logical => {
            let logical = extended
                .remove(path)
                .ok_or("raw Zarr record fields require a logical field descriptor")?;
            let layout = parse_v3(
                &logical,
                Endian::Little,
                path,
                &mut ExtendedFields::new(),
                true,
                depth + 1,
            )?;
            if !matches!(
                layout.dtype,
                Dtype::Subarray { .. } | Dtype::FixedText { utf8: true, .. }
            ) || layout.width != v3_width(value)?
            {
                return Err(
                    "Zarr record extension does not match its raw storage width or type".into(),
                );
            }
            return Ok(layout);
        }
        "subarray" if logical => {
            let shape = parse_shape(&value["shape"])?;
            let item = parse_v3(&value["element"], endian, path, extended, true, depth + 1)?;
            return Layout::subarray(shape, item, endian);
        }
        "fixed-text" if logical => Dtype::FixedText {
            width: usize::try_from(value["width"].as_u64().ok_or("invalid fixed text width")?)?,
            utf8: value["utf8"]
                .as_bool()
                .ok_or("invalid fixed text character set")?,
        },
        _ => return Err(format!("unsupported Zarr v3 record field dtype {name:?}").into()),
    };
    Layout::primitive(dtype, endian)
}

fn v3_width(value: &Json) -> Result<usize, TransferError> {
    Ok(usize::try_from(
        value["configuration"]["length_bytes"]
            .as_u64()
            .ok_or("missing Zarr record field width")?,
    )?)
}

struct Source {
    array: StoredArray,
    shape: Vec<usize>,
    layout: Layout,
}

impl InputArray for Source {
    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn dtype(&self) -> Dtype {
        self.layout.dtype.clone()
    }

    fn read(&self, ranges: &[Range<usize>]) -> Result<ArrayData, TransferError> {
        let shape: Vec<_> = ranges.iter().map(Range::len).collect();
        let len = element_count(&shape)?;
        let subset = zarr_ranges(ranges);
        let bytes = if len == 0 {
            ArrayBytes::new_flen(Vec::new())
        } else {
            self.array
                .retrieve_array_subset_opt::<ArrayBytes<'static>>(
                    &subset,
                    &CodecOptions::default().with_concurrent_target(1),
                )?
        };
        let bytes = bytes.into_fixed()?;
        if len.checked_mul(self.layout.width) != Some(bytes.len()) {
            return Err("Zarr record block has an unexpected byte length".into());
        }
        self.layout
            .decode(&bytes, len, &|index| index * self.layout.width)
    }
}

impl Layout {
    fn decode(
        &self,
        bytes: &[u8],
        count: usize,
        offset: &dyn Fn(usize) -> usize,
    ) -> Result<ArrayData, TransferError> {
        let slots = (0..count).map(|index| {
            let start = offset(index);
            &bytes[start..start + self.width]
        });
        macro_rules! decode {
            ($kind:ident, $ty:ty) => {{
                let mut values = crate::capacity(count)?;
                for value in slots {
                    let value = value.try_into()?;
                    values.push(match self.endian {
                        Endian::Little => <$ty>::from_le_bytes(value),
                        Endian::Big => <$ty>::from_be_bytes(value),
                    });
                }
                Ok(ArrayData::$kind(values))
            }};
        }
        match &self.dtype {
            Dtype::Bool => {
                let mut values = crate::capacity(count)?;
                for value in slots {
                    match value[0] {
                        0 => values.push(false),
                        1 => values.push(true),
                        _ => return Err("invalid boolean Zarr record field".into()),
                    }
                }
                Ok(ArrayData::Bool(values))
            }
            Dtype::I8 => decode!(I8, i8),
            Dtype::I16 => decode!(I16, i16),
            Dtype::I32 => decode!(I32, i32),
            Dtype::I64 => decode!(I64, i64),
            Dtype::U8 => decode!(U8, u8),
            Dtype::U16 => decode!(U16, u16),
            Dtype::U32 => decode!(U32, u32),
            Dtype::U64 => decode!(U64, u64),
            Dtype::F32 => decode!(F32, f32),
            Dtype::F64 => decode!(F64, f64),
            Dtype::Text => {
                let mut values = crate::capacity(count)?;
                for value in slots {
                    let mut text = String::new();
                    for &unit in value.as_chunks::<4>().0 {
                        let point = match self.endian {
                            Endian::Little => u32::from_le_bytes(unit),
                            Endian::Big => u32::from_be_bytes(unit),
                        };
                        text.push(
                            char::from_u32(point).ok_or("invalid UTF-32 in Zarr record field")?,
                        );
                    }
                    text.truncate(text.trim_end_matches('\0').len());
                    values.push(text);
                }
                Ok(ArrayData::Text(values))
            }
            Dtype::FixedText { width, utf8 } => {
                let mut values = crate::capacity(
                    count
                        .checked_mul(*width)
                        .ok_or("Zarr text block extent overflow")?,
                )?;
                for value in slots {
                    values.extend_from_slice(value);
                }
                Ok(ArrayData::FixedText {
                    width: *width,
                    utf8: *utf8,
                    bytes: values,
                })
            }
            Dtype::Record(_) => {
                let Packing::Record(fields) = &self.packing else {
                    unreachable!();
                };
                let mut values = crate::capacity(fields.len())?;
                for field in fields {
                    values.push((
                        field.name.clone(),
                        field
                            .layout
                            .decode(bytes, count, &|index| offset(index) + field.offset)?,
                    ));
                }
                Ok(ArrayData::Record {
                    fields: values,
                    len: count,
                })
            }
            Dtype::Subarray { .. } => {
                let Packing::Subarray {
                    shape,
                    item,
                    count: extent,
                } = &self.packing
                else {
                    unreachable!();
                };
                let values = item.decode(
                    bytes,
                    count
                        .checked_mul(*extent)
                        .ok_or("Zarr subarray block extent overflow")?,
                    &|index| offset(index / extent) + (index % extent) * item.width,
                )?;
                Ok(ArrayData::Subarray {
                    shape: shape.clone(),
                    values: Box::new(values),
                    len: count,
                })
            }
        }
    }

    fn encode_text(&self, value: &str, target: &mut [u8]) -> Result<(), TransferError> {
        let mut target = target.as_chunks_mut::<4>().0.iter_mut();
        for point in value.chars().map(u32::from) {
            let bytes = match self.endian {
                Endian::Little => point.to_le_bytes(),
                Endian::Big => point.to_be_bytes(),
            };
            target
                .next()
                .ok_or("Zarr record string exceeds its field width")?
                .copy_from_slice(&bytes);
        }
        Ok(())
    }

    fn encode_fill(&self, value: &Json, target: &mut [u8]) -> Result<(), TransferError> {
        macro_rules! write {
            ($ty:ty, $method:ident) => {{
                let value =
                    <$ty>::try_from(value.$method().ok_or("invalid numeric Zarr record fill")?)?;
                encode_bytes!(value);
            }};
        }
        macro_rules! encode_bytes {
            ($value:expr) => {
                match self.endian {
                    Endian::Little => target.copy_from_slice(&$value.to_le_bytes()),
                    Endian::Big => target.copy_from_slice(&$value.to_be_bytes()),
                }
            };
        }
        match &self.dtype {
            Dtype::Bool => {
                target[0] = u8::from(value.as_bool().ok_or("invalid boolean Zarr record fill")?)
            }
            Dtype::I8 => write!(i8, as_i64),
            Dtype::I16 => write!(i16, as_i64),
            Dtype::I32 => write!(i32, as_i64),
            Dtype::I64 => write!(i64, as_i64),
            Dtype::U8 => write!(u8, as_u64),
            Dtype::U16 => write!(u16, as_u64),
            Dtype::U32 => write!(u32, as_u64),
            Dtype::U64 => write!(u64, as_u64),
            Dtype::F32 => encode_bytes!((json_float(value)? as f32)),
            Dtype::F64 => encode_bytes!((json_float(value)?)),
            Dtype::Text => self.encode_text(
                value.as_str().ok_or("invalid text Zarr record fill")?,
                target,
            )?,
            Dtype::FixedText { .. } | Dtype::Subarray { .. } => {
                let fill = BASE64.decode(
                    value
                        .as_str()
                        .ok_or("invalid byte-valued Zarr record fill")?,
                )?;
                let fixed_ascii = matches!(self.dtype, Dtype::FixedText { utf8: false, .. });
                if fill.len() > target.len() || (!fixed_ascii && fill.len() != target.len()) {
                    return Err("byte-valued Zarr record fill has the wrong width".into());
                }
                target[..fill.len()].copy_from_slice(&fill);
            }
            Dtype::Record(_) => {
                if let Some(fill) = value.as_str() {
                    let fill = BASE64.decode(fill)?;
                    if fill.len() != target.len() {
                        return Err("Zarr byte-valued record fill has the wrong width".into());
                    }
                    target.copy_from_slice(&fill);
                    return Ok(());
                }
                let fill = value.as_object().ok_or("invalid Zarr record fill object")?;
                let Packing::Record(fields) = &self.packing else {
                    unreachable!();
                };
                if fill
                    .keys()
                    .any(|name| !fields.iter().any(|field| &field.name == name))
                {
                    return Err("Zarr record fill has unknown fields".into());
                }
                for field in fields {
                    if let Some(value) = fill.get(&field.name) {
                        field.layout.encode_fill(
                            value,
                            &mut target[field.offset..field.offset + field.layout.width],
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    fn encode_at(
        &self,
        values: &ArrayData,
        index: usize,
        target: &mut [u8],
    ) -> Result<(), TransferError> {
        macro_rules! write {
            ($values:expr) => {
                target.copy_from_slice(
                    &$values
                        .get(index)
                        .ok_or("missing Zarr record field value")?
                        .to_le_bytes(),
                )
            };
        }
        match (&self.dtype, values) {
            (Dtype::Bool, ArrayData::Bool(values)) => {
                target[0] = u8::from(
                    *values
                        .get(index)
                        .ok_or("missing Zarr boolean field value")?,
                )
            }
            (Dtype::I8, ArrayData::I8(values)) => write!(values),
            (Dtype::I16, ArrayData::I16(values)) => write!(values),
            (Dtype::I32, ArrayData::I32(values)) => write!(values),
            (Dtype::I64, ArrayData::I64(values)) => write!(values),
            (Dtype::U8, ArrayData::U8(values)) => write!(values),
            (Dtype::U16, ArrayData::U16(values)) => write!(values),
            (Dtype::U32, ArrayData::U32(values)) => write!(values),
            (Dtype::U64, ArrayData::U64(values)) => write!(values),
            (Dtype::F32, ArrayData::F32(values)) => write!(values),
            (Dtype::F64, ArrayData::F64(values)) => write!(values),
            (Dtype::Text, ArrayData::Text(values)) => {
                self.encode_text(
                    values.get(index).ok_or("missing Zarr text field value")?,
                    target,
                )?;
            }
            (
                Dtype::FixedText { width, utf8 },
                ArrayData::FixedText {
                    width: data_width,
                    utf8: data_utf8,
                    bytes,
                },
            ) if width == data_width && utf8 == data_utf8 => {
                let start = index
                    .checked_mul(*width)
                    .ok_or("Zarr fixed string offset overflow")?;
                let end = start
                    .checked_add(*width)
                    .ok_or("Zarr fixed string offset overflow")?;
                target.copy_from_slice(
                    bytes
                        .get(start..end)
                        .ok_or("missing Zarr fixed-text value")?,
                );
            }
            (
                Dtype::Record(_),
                ArrayData::Record {
                    fields: values,
                    len,
                },
            ) if index < *len => {
                let Packing::Record(fields) = &self.packing else {
                    unreachable!();
                };
                if fields.len() != values.len() {
                    return Err("Zarr record block does not match its layout".into());
                }
                for (field, (name, values)) in fields.iter().zip(values) {
                    if &field.name != name || values.len() != *len {
                        return Err("Zarr record fields differ in name, order or count".into());
                    }
                    field.layout.encode_at(
                        values,
                        index,
                        &mut target[field.offset..field.offset + field.layout.width],
                    )?;
                }
            }
            (
                Dtype::Subarray { shape, .. },
                ArrayData::Subarray {
                    shape: data_shape,
                    values,
                    len,
                },
            ) if shape == data_shape && index < *len => {
                let Packing::Subarray { item, count, .. } = &self.packing else {
                    unreachable!();
                };
                if len.checked_mul(*count) != Some(values.len()) {
                    return Err("Zarr subarray blocks differ in element count".into());
                }
                for (i, target) in target.chunks_exact_mut(item.width).enumerate() {
                    item.encode_at(values, index * count + i, target)?;
                }
            }
            _ => return Err("Zarr record field type does not match its layout".into()),
        }
        Ok(())
    }
}

fn json_float(value: &Json) -> Result<f64, TransferError> {
    if let Some(value) = value.as_f64() {
        return Ok(value);
    }
    match value.as_str() {
        Some("NaN") => Ok(f64::NAN),
        Some("Infinity") => Ok(f64::INFINITY),
        Some("-Infinity") => Ok(f64::NEG_INFINITY),
        _ => Err("invalid floating-point Zarr record fill".into()),
    }
}

pub(super) fn create(
    store: &Store,
    root: &Path,
    key: &str,
    attrs: &Attrs,
    shape: &[usize],
    dtype: Dtype,
    chunks: &[usize],
) -> Result<Target, TransferError> {
    if attrs.contains_key(RECORD_FIELDS) {
        return Err(format!("reserved Zarr record extension attribute {RECORD_FIELDS:?}").into());
    }
    let layout = Layout::from_dtype(dtype, None, 0)?;
    layout.bits()?;
    let shape: Vec<_> = shape.iter().map(|&length| length as u64).collect();
    let chunks: Vec<_> = chunks.iter().map(|&length| length as u64).collect();
    let mut array = ArrayBuilder::new(
        shape,
        chunks,
        data_type::raw_bits(layout.width),
        crate::filled(layout.width, 0u8)?,
    )
    .build(store.clone(), key)?;
    *array.attributes_mut() = attrs.clone();
    Ok(Target {
        array,
        layout,
        dir: root.join(key.trim_start_matches('/')),
    })
}

pub(super) struct Target {
    array: StoredArray,
    layout: Layout,
    dir: PathBuf,
}

impl OutputArray for Target {
    fn write(&self, ranges: &[Range<usize>], data: ArrayData) -> Result<(), TransferError> {
        let dims = ranges.iter().map(Range::len).collect::<Vec<_>>();
        let len = element_count(&dims)?;
        if data.len() != len {
            return Err("Zarr record block does not match its selected extent".into());
        }
        if len == 0 {
            return Ok(());
        }
        let size = self
            .layout
            .width
            .checked_mul(len)
            .ok_or("Zarr record block extent overflow")?;
        let mut bytes = crate::filled(size, 0u8)?;
        for (index, target) in bytes.chunks_exact_mut(self.layout.width).enumerate() {
            self.layout.encode_at(&data, index, target)?;
        }
        self.array.store_array_subset_opt(
            &zarr_ranges(ranges),
            ArrayBytes::new_flen(bytes),
            &CodecOptions::default().with_concurrent_target(1),
        )?;
        Ok(())
    }

    fn finish(self: Box<Self>) -> Result<(), TransferError> {
        let mut metadata = serde_json::to_value(self.array.metadata())?;
        let mut extended = Vec::new();
        let (dtype, fill) = self
            .layout
            .describe_v3(&mut Vec::new(), &mut extended, false)?;
        metadata["data_type"] = dtype;
        metadata["fill_value"] = fill;
        if !extended.is_empty() {
            metadata["attributes"][RECORD_FIELDS] = json!({ "fields": extended });
        }
        let codec = metadata["codecs"]
            .as_array_mut()
            .and_then(|codecs| codecs.iter_mut().find(|codec| codec["name"] == "bytes"))
            .ok_or("Zarr records require a bytes codec")?;
        codec["configuration"] = json!({ "endian": "little" });
        fs::create_dir_all(&self.dir)?;
        fs::write(self.dir.join("zarr.json"), serde_json::to_vec(&metadata)?)?;
        Ok(())
    }
}

impl Layout {
    fn describe_v3(
        &self,
        path: &mut FieldPath,
        extended: &mut Vec<Json>,
        logical: bool,
    ) -> Result<(Json, Json), TransferError> {
        let numeric = match &self.dtype {
            Dtype::Bool => return Ok((json!("bool"), json!(false))),
            Dtype::I8 => "int8",
            Dtype::I16 => "int16",
            Dtype::I32 => "int32",
            Dtype::I64 => "int64",
            Dtype::U8 => "uint8",
            Dtype::U16 => "uint16",
            Dtype::U32 => "uint32",
            Dtype::U64 => "uint64",
            Dtype::F32 => "float32",
            Dtype::F64 => "float64",
            Dtype::Text => return Ok((v3_bytes("fixed_length_utf32", self.width), json!(""))),
            Dtype::FixedText { utf8: false, .. } => {
                return Ok((v3_bytes("null_terminated_bytes", self.width), json!("")));
            }
            Dtype::FixedText { width, utf8: true } => {
                let description = json!({ "name": "fixed-text", "width": width, "utf8": true });
                return self.describe_bridge(path, extended, logical, description);
            }
            Dtype::Subarray { .. } => {
                let Packing::Subarray { shape, item, .. } = &self.packing else {
                    unreachable!();
                };
                let (item, _) = item.describe_v3(path, extended, true)?;
                let description = json!({ "name": "subarray", "shape": shape, "element": item });
                return self.describe_bridge(path, extended, logical, description);
            }
            Dtype::Record(_) => {
                let Packing::Record(fields) = &self.packing else {
                    unreachable!();
                };
                let mut native = crate::capacity(fields.len())?;
                let mut fill = Attrs::new();
                for field in fields {
                    path.push(field.name.clone());
                    let (dtype, value) = field.layout.describe_v3(path, extended, logical)?;
                    path.pop();
                    native.push(json!({"name":field.name, "data_type":dtype}));
                    fill.insert(field.name.clone(), value);
                }
                return Ok((
                    json!({"name":"struct", "configuration":{"fields":native}}),
                    Json::Object(fill),
                ));
            }
        };
        Ok((json!(numeric), json!(0)))
    }

    fn describe_bridge(
        &self,
        path: &FieldPath,
        extended: &mut Vec<Json>,
        logical: bool,
        descriptor: Json,
    ) -> Result<(Json, Json), TransferError> {
        if logical {
            return Ok((descriptor, Json::Null));
        }
        extended.push(json!({ "path": path, "type": descriptor }));
        let fill = BASE64.encode(crate::filled(self.width, 0u8)?);
        Ok((v3_bytes("raw_bytes", self.width), json!(fill)))
    }
}

fn v3_bytes(name: &str, width: usize) -> Json {
    json!({ "name": name, "configuration": { "length_bytes": width } })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_v2_subarrays_and_nested_fields_survive_v3_packing() -> Result<(), TransferError> {
        let v2 = parse_v2(
            &json!([
                ["nested", [["value", ">i2"]]],
                ["window", "<u4", [2, 2]],
                ["label", "|S3"]
            ]),
            0,
        )?;
        let mut source = Vec::new();
        for (value, window, label) in [
            (-19_i16, [3_u32, 2, 1, 0], b"a\0\0"),
            (301_i16, [4_u32, 5, 6, 7], b"bcd"),
        ] {
            source.extend(value.to_be_bytes());
            for item in window {
                source.extend(item.to_le_bytes());
            }
            source.extend(label);
        }
        let data = v2.decode(&source, 2, &|record| record * v2.width)?;

        let v3 = Layout::from_dtype(v2.dtype.clone(), None, 0)?;
        let mut extended = Vec::new();
        let (dtype, fill) = v3.describe_v3(&mut Vec::new(), &mut extended, false)?;
        assert_eq!(extended[0]["path"], json!(["window"]));
        assert_eq!(extended[0]["type"]["shape"], json!([2, 2]));
        let mut extension = parse_extensions(Some(&json!({"fields": extended})))?;
        let restored = parse_v3(
            &dtype,
            Endian::Little,
            &mut Vec::new(),
            &mut extension,
            false,
            0,
        )?;
        assert!(extension.is_empty());
        assert_eq!(restored.dtype, v2.dtype);
        let mut fill_bytes = vec![0; v3.width];
        restored.encode_fill(&fill, &mut fill_bytes)?;
        assert_eq!(fill_bytes, vec![0; restored.width]);

        let mut output = vec![0; source.len()];
        for (record, bytes) in output.chunks_exact_mut(v3.width).enumerate() {
            v3.encode_at(&data, record, bytes)?;
        }
        let data = restored.decode(&output, 2, &|record| record * restored.width)?;
        let ArrayData::Record { fields, len: 2 } = data else {
            panic!("expected two records");
        };
        let ArrayData::Record { fields: nested, .. } = &fields[0].1 else {
            panic!("expected nested records");
        };
        assert!(matches!(&nested[0].1, ArrayData::I16(values) if values == &[-19, 301]));
        let ArrayData::Subarray { shape, values, len } = &fields[1].1 else {
            panic!("expected shaped field");
        };
        assert_eq!(shape, &[2, 2]);
        assert_eq!(*len, 2);
        assert!(
            matches!(values.as_ref(), ArrayData::U32(items) if items == &[3, 2, 1, 0, 4, 5, 6, 7])
        );
        assert!(
            matches!(&fields[2].1, ArrayData::FixedText { width: 3, utf8: false, bytes } if bytes == b"a\0\0bcd")
        );
        Ok(())
    }

    #[test]
    fn fixed_utf8_bridge_requires_matching_width() -> Result<(), TransferError> {
        let utf8 = Layout::from_dtype(
            Dtype::FixedText {
                width: 5,
                utf8: true,
            },
            None,
            0,
        )?;
        let mut extended = Vec::new();
        let (dtype, _) = utf8.describe_v3(&mut Vec::new(), &mut extended, false)?;
        let extensions = json!({"fields": extended});
        let mut extension = parse_extensions(Some(&extensions))?;
        let restored = parse_v3(
            &dtype,
            Endian::Little,
            &mut Vec::new(),
            &mut extension,
            false,
            0,
        )?;
        assert_eq!(restored.dtype, utf8.dtype);
        assert!(extension.is_empty());
        let mut mismatched = dtype;
        mismatched["configuration"]["length_bytes"] = json!(4);
        let mut extension = parse_extensions(Some(&extensions))?;
        assert!(
            parse_v3(
                &mismatched,
                Endian::Little,
                &mut Vec::new(),
                &mut extension,
                false,
                0
            )
            .is_err()
        );
        Ok(())
    }
}

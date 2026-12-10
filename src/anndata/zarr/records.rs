use std::{
    collections::BTreeSet,
    fs,
    ops::Range,
    path::{Path, PathBuf},
};

use serde_json::{Value as Json, json};
use zarrs::array::{ArrayBuilder, ArrayBytes, ArrayMetadata, CodecOptions, data_type};

use super::{Store, StoredArray, zarr_ranges};
use crate::anndata::{
    ArrayData, Attrs, TransferError, element_count,
    portable::check_zarr_attrs,
    stream::{Dtype, InputArray, InputKind, InputNode, OutputArray, RecordField},
};

#[derive(Clone, Copy)]
enum Endian {
    Little,
    Big,
}

#[derive(Clone, Copy)]
enum Packing {
    Numeric,
    Utf32,
    Bytes,
}

struct Field {
    schema: RecordField,
    offset: usize,
    width: usize,
    endian: Endian,
    packing: Packing,
}

struct Layout {
    fields: Vec<Field>,
    width: usize,
}

impl Layout {
    fn new(
        fields: impl IntoIterator<Item = Result<(RecordField, Endian, Packing), TransferError>>,
    ) -> Result<Self, TransferError> {
        let mut names = BTreeSet::new();
        let mut layout = Self {
            fields: Vec::new(),
            width: 0,
        };
        for item in fields {
            let (schema, endian, packing) = item?;
            if schema.name.is_empty() || !names.insert(schema.name.clone()) {
                return Err("Zarr record field names must be nonempty and unique".into());
            }
            let width = match (&schema.dtype, packing) {
                (Dtype::Text, Packing::Utf32) => {
                    schema.text_width.and_then(|width| width.checked_mul(4))
                }
                (Dtype::Text, Packing::Bytes) => schema.text_width,
                (_, Packing::Numeric) => numeric_width(&schema.dtype),
                _ => None,
            }
            .filter(|&value| value > 0)
            .ok_or("invalid Zarr record field width")?;
            let offset = layout.width;
            layout.width = layout
                .width
                .checked_add(width)
                .ok_or("Zarr record width overflow")?;
            layout.fields.push(Field {
                schema,
                offset,
                width,
                endian,
                packing,
            });
        }
        if layout.width == 0 || layout.width.checked_mul(8).is_none() {
            return Err("invalid Zarr record size".into());
        }
        Ok(layout)
    }
}

pub(super) fn open(
    store: &Store,
    dir: &Path,
    key: &str,
    v3: Option<Json>,
) -> Result<Option<InputNode>, TransferError> {
    let (alias, layout) = if let Some(mut metadata) = v3 {
        let dtype = &metadata["data_type"];
        let name = dtype["name"].as_str();
        if !matches!(name, Some("struct" | "structured")) {
            return Ok(None);
        }
        let fields = dtype["configuration"]["fields"]
            .as_array()
            .ok_or("missing Zarr record fields")?;
        let endian = metadata["codecs"]
            .as_array()
            .and_then(|codecs| codecs.iter().find(|codec| codec["name"] == "bytes"))
            .and_then(|codec| codec["configuration"]["endian"].as_str())
            .ok_or("Zarr record requires a bytes codec declaring endianness")?;
        let endian = match endian {
            "little" => Endian::Little,
            "big" => Endian::Big,
            _ => return Err("invalid Zarr record endian configuration".into()),
        };
        let layout = Layout::new(fields.iter().map(|field| {
            let (name, dtype) = if let Some(pair) = field.as_array().filter(|pair| pair.len() == 2)
            {
                (&pair[0], &pair[1])
            } else {
                (&field["name"], &field["data_type"])
            };
            let name = name.as_str().ok_or("invalid Zarr record field name")?;
            parse_v3_field(name, dtype, endian)
        }))?;
        if let Some(values) = metadata["fill_value"].as_object() {
            if values.len() != layout.fields.len() {
                return Err("record fill fields differ from the Zarr record layout".into());
            }
            let mut packed = crate::filled(layout.width, 0u8)?;
            for field in &layout.fields {
                let value = values
                    .get(&field.schema.name)
                    .ok_or("missing Zarr record fill field")?;
                field.encode_json(value, &mut packed[field.offset..field.offset + field.width])?;
            }
            metadata["fill_value"] = json!(packed);
        }
        metadata["data_type"] = json!(format!("r{}", layout.width * 8));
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
        let Some(fields) = metadata["dtype"].as_array() else {
            return Ok(None);
        };
        let layout = Layout::new(fields.iter().map(parse_v2_field))?;
        metadata["dtype"] = json!(format!("|V{}", layout.width));
        let mut alias: zarrs::array::ArrayMetadataV2 = serde_json::from_value(metadata)?;
        if let Some(attrs) = read_optional_attrs(dir)? {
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
    let dtype = Dtype::Record(
        layout
            .fields
            .iter()
            .map(|field| field.schema.clone())
            .collect(),
    );
    Ok(Some(InputNode {
        attrs,
        kind: InputKind::Array(Box::new(Source {
            array,
            shape,
            dtype,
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

fn parse_v2_field(value: &Json) -> Result<(RecordField, Endian, Packing), TransferError> {
    let pair = value
        .as_array()
        .filter(|pair| pair.len() == 2)
        .ok_or("unsupported Zarr v2 record field descriptor")?;
    let name = pair[0]
        .as_str()
        .ok_or("invalid Zarr v2 record field name")?;
    let descriptor = pair[1]
        .as_str()
        .ok_or("nested Zarr v2 record fields are unsupported")?;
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
        text if text.starts_with('S') || text.starts_with('U') => {
            let width = text[1..].parse::<usize>()?;
            let packing = if text.starts_with('S') {
                Packing::Bytes
            } else {
                Packing::Utf32
            };
            return Ok((
                RecordField {
                    name: name.to_owned(),
                    dtype: Dtype::Text,
                    text_width: Some(width),
                },
                endian,
                packing,
            ));
        }
        _ => return Err(format!("unsupported Zarr v2 record field dtype {descriptor:?}").into()),
    };
    Ok((
        RecordField {
            name: name.to_owned(),
            dtype,
            text_width: None,
        },
        endian,
        Packing::Numeric,
    ))
}

fn parse_v3_field(
    name: &str,
    value: &Json,
    endian: Endian,
) -> Result<(RecordField, Endian, Packing), TransferError> {
    let descriptor = value
        .as_str()
        .or_else(|| value["name"].as_str())
        .ok_or("missing Zarr v3 record field dtype")?;
    let dtype = match descriptor {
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
        "fixed_length_utf32" => {
            let length = value["configuration"]["length_bytes"]
                .as_u64()
                .ok_or("missing UTF-32 record field width")?;
            if length % 4 != 0 {
                return Err("invalid UTF-32 record field width".into());
            }
            return Ok((
                RecordField {
                    name: name.to_owned(),
                    dtype: Dtype::Text,
                    text_width: Some(usize::try_from(length / 4)?),
                },
                endian,
                Packing::Utf32,
            ));
        }
        _ => return Err(format!("unsupported Zarr v3 record field dtype {descriptor:?}").into()),
    };
    Ok((
        RecordField {
            name: name.to_owned(),
            dtype,
            text_width: None,
        },
        endian,
        Packing::Numeric,
    ))
}

fn numeric_width(dtype: &Dtype) -> Option<usize> {
    match dtype {
        Dtype::Bool | Dtype::I8 | Dtype::U8 => Some(1),
        Dtype::I16 | Dtype::U16 => Some(2),
        Dtype::I32 | Dtype::U32 | Dtype::F32 => Some(4),
        Dtype::I64 | Dtype::U64 | Dtype::F64 => Some(8),
        _ => None,
    }
}

struct Source {
    array: StoredArray,
    shape: Vec<usize>,
    dtype: Dtype,
    layout: Layout,
}

impl InputArray for Source {
    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn dtype(&self) -> Dtype {
        self.dtype.clone()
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
        let mut fields = crate::capacity(self.layout.fields.len())?;
        for field in &self.layout.fields {
            fields.push((
                field.schema.name.clone(),
                field.decode(&bytes, self.layout.width, len)?,
            ));
        }
        Ok(ArrayData::Record { fields, len })
    }
}

impl Field {
    fn decode(
        &self,
        bytes: &[u8],
        record_width: usize,
        count: usize,
    ) -> Result<ArrayData, TransferError> {
        let field_bytes = bytes
            .chunks_exact(record_width)
            .map(|record| &record[self.offset..self.offset + self.width]);
        macro_rules! decode {
            ($kind:ident, $ty:ty) => {{
                let mut values = crate::capacity(count)?;
                for value in field_bytes {
                    let value = value.try_into()?;
                    values.push(match self.endian {
                        Endian::Little => <$ty>::from_le_bytes(value),
                        Endian::Big => <$ty>::from_be_bytes(value),
                    });
                }
                Ok(ArrayData::$kind(values))
            }};
        }
        match self.schema.dtype {
            Dtype::Bool => {
                let mut values = crate::capacity(count)?;
                for value in field_bytes {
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
                for value in field_bytes {
                    match self.packing {
                        Packing::Bytes => values.push(
                            std::str::from_utf8(value)?
                                .trim_end_matches('\0')
                                .to_owned(),
                        ),
                        Packing::Utf32 => {
                            let mut text = String::new();
                            for &unit in value.as_chunks::<4>().0 {
                                let point = match self.endian {
                                    Endian::Little => u32::from_le_bytes(unit),
                                    Endian::Big => u32::from_be_bytes(unit),
                                };
                                text.push(
                                    char::from_u32(point)
                                        .ok_or("invalid UTF-32 in Zarr record field")?,
                                );
                            }
                            text.truncate(text.trim_end_matches('\0').len());
                            values.push(text);
                        }
                        Packing::Numeric => return Err("invalid Zarr text record layout".into()),
                    }
                }
                Ok(ArrayData::Text(values))
            }
            Dtype::Record(_) => Err("nested Zarr record fields are unsupported".into()),
        }
    }

    fn encode_text(&self, value: &str, target: &mut [u8]) -> Result<(), TransferError> {
        let mut target = target.as_chunks_mut::<4>().0.iter_mut();
        for c in value.chars() {
            let bytes = match self.endian {
                Endian::Little => u32::from(c).to_le_bytes(),
                Endian::Big => u32::from(c).to_be_bytes(),
            };
            target
                .next()
                .ok_or("Zarr record string exceeds its field width")?
                .copy_from_slice(&bytes);
        }
        Ok(())
    }

    fn encode_json(&self, value: &Json, target: &mut [u8]) -> Result<(), TransferError> {
        macro_rules! write {
            ($ty:ty, $method:ident) => {{
                let value =
                    <$ty>::try_from(value.$method().ok_or("invalid numeric Zarr record fill")?)?;
                match self.endian {
                    Endian::Little => target.copy_from_slice(&value.to_le_bytes()),
                    Endian::Big => target.copy_from_slice(&value.to_be_bytes()),
                }
            }};
        }
        match self.schema.dtype {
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
            Dtype::F32 => {
                let value = json_float(value)? as f32;
                match self.endian {
                    Endian::Little => target.copy_from_slice(&value.to_le_bytes()),
                    Endian::Big => target.copy_from_slice(&value.to_be_bytes()),
                }
            }
            Dtype::F64 => {
                let value = json_float(value)?;
                match self.endian {
                    Endian::Little => target.copy_from_slice(&value.to_le_bytes()),
                    Endian::Big => target.copy_from_slice(&value.to_be_bytes()),
                }
            }
            Dtype::Text => self.encode_text(
                value.as_str().ok_or("invalid text Zarr record fill")?,
                target,
            )?,
            Dtype::Record(_) => return Err("nested Zarr record fields are unsupported".into()),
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
    fields: Vec<RecordField>,
    chunks: &[usize],
) -> Result<Target, TransferError> {
    let layout = Layout::new(fields.into_iter().map(|field| {
        let packing = if field.dtype == Dtype::Text {
            Packing::Utf32
        } else {
            Packing::Numeric
        };
        Ok((field, Endian::Little, packing))
    }))?;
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

impl Target {
    pub(super) fn write_ref(
        &self,
        ranges: &[Range<usize>],
        data: &ArrayData,
    ) -> Result<(), TransferError> {
        send_records(&self.array, &self.layout, ranges, data)
    }
}

impl OutputArray for Target {
    fn write(&self, ranges: &[Range<usize>], data: ArrayData) -> Result<(), TransferError> {
        self.write_ref(ranges, &data)
    }

    fn finish(self: Box<Self>) -> Result<(), TransferError> {
        let mut metadata = serde_json::to_value(self.array.metadata())?;
        let fields: Vec<_> = self.layout.fields.iter().map(|field| {
            let dtype = match &field.schema.dtype {
                Dtype::Bool => json!("bool"),
                Dtype::I8 => json!("int8"),
                Dtype::I16 => json!("int16"),
                Dtype::I32 => json!("int32"),
                Dtype::I64 => json!("int64"),
                Dtype::U8 => json!("uint8"),
                Dtype::U16 => json!("uint16"),
                Dtype::U32 => json!("uint32"),
                Dtype::U64 => json!("uint64"),
                Dtype::F32 => json!("float32"),
                Dtype::F64 => json!("float64"),
                Dtype::Text => json!({"name": "fixed_length_utf32", "configuration": {"length_bytes": field.width}}),
                Dtype::Record(_) => unreachable!("nested records were rejected when constructing the layout"),
            };
            json!({"name": field.schema.name, "data_type": dtype})
        }).collect();
        let fill = self
            .layout
            .fields
            .iter()
            .map(|field| {
                let value = match &field.schema.dtype {
                    Dtype::Bool => json!(false),
                    Dtype::Text => json!(""),
                    _ => json!(0),
                };
                (field.schema.name.clone(), value)
            })
            .collect::<serde_json::Map<_, _>>();
        metadata["data_type"] = json!({"name": "struct", "configuration": {"fields": fields}});
        metadata["fill_value"] = Json::Object(fill);
        let codec = metadata["codecs"]
            .as_array_mut()
            .and_then(|codecs| codecs.iter_mut().find(|codec| codec["name"] == "bytes"))
            .ok_or("Zarr records require a bytes codec")?;
        codec["configuration"] = json!({"endian": "little"});
        fs::create_dir_all(&self.dir)?;
        fs::write(self.dir.join("zarr.json"), serde_json::to_vec(&metadata)?)?;
        Ok(())
    }
}

fn send_records(
    array: &StoredArray,
    layout: &Layout,
    ranges: &[Range<usize>],
    data: &ArrayData,
) -> Result<(), TransferError> {
    let ArrayData::Record { fields, len } = data else {
        return Err("expected Zarr record block".into());
    };
    if fields.len() != layout.fields.len() || fields.iter().any(|(_, values)| values.len() != *len)
    {
        return Err("Zarr record block does not match its layout".into());
    }
    if *len == 0 {
        return Ok(());
    }
    let bytes = layout
        .width
        .checked_mul(*len)
        .ok_or("Zarr record block width overflow")?;
    let mut bytes = crate::filled(bytes, 0u8)?;
    for (field, (name, values)) in layout.fields.iter().zip(fields) {
        if name != &field.schema.name {
            return Err("Zarr record fields differ in name or order".into());
        }
        let slots = bytes
            .chunks_exact_mut(layout.width)
            .map(|record| &mut record[field.offset..field.offset + field.width]);
        macro_rules! write {
            ($values:expr) => {
                for (output, value) in slots.zip($values) {
                    output.copy_from_slice(&value.to_le_bytes());
                }
            };
        }
        match (&field.schema.dtype, values) {
            (Dtype::Bool, ArrayData::Bool(values)) => {
                for (output, &value) in slots.zip(values) {
                    output[0] = u8::from(value);
                }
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
                for (output, value) in slots.zip(values) {
                    field.encode_text(value, output)?;
                }
            }
            _ => return Err("Zarr record field type does not match its layout".into()),
        }
    }
    array.store_array_subset_opt(
        &zarr_ranges(ranges),
        ArrayBytes::new_flen(bytes),
        &CodecOptions::default().with_concurrent_target(1),
    )?;
    Ok(())
}

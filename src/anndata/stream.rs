//! Rectangular block transfer between AnnData storage adapters.

use std::{collections::BTreeMap, num::NonZeroUsize, ops::Range};

use super::{ArrayData, Attrs, TransferError, array_types, element_count, sparse_dimensions};

macro_rules! declare_dtype {
    ([]; $(($variant:ident, $ty:ty, $zarr:ident)),+) => {
        #[derive(Clone, Debug, Eq, PartialEq)]
        pub(super) enum Dtype {
            $($variant),+,
            Record(Vec<RecordField>),
            Subarray { shape: Vec<usize>, dtype: Box<Dtype> },
            FixedText { width: usize, utf8: bool },
        }

        impl ArrayData {
            pub(super) fn dtype(&self) -> Dtype {
                match self {
                    $(Self::$variant(_) => Dtype::$variant),+,
                    Self::Record { fields, .. } => Dtype::Record(fields.iter().map(|(name, values)| {
                        RecordField { name: name.clone(), dtype: values.dtype(), text_width: values.max_text_width() }
                    }).collect()),
                    Self::Subarray { shape, values, .. } => Dtype::Subarray {
                        shape: shape.clone(),
                        dtype: Box::new(values.dtype()),
                    },
                    Self::FixedText { width, utf8, .. } => Dtype::FixedText { width: *width, utf8: *utf8 },
                }
            }

            fn matches_dtype(&self, dtype: &Dtype) -> bool {
                match (self, dtype) {
                    $((Self::$variant(_), Dtype::$variant) => true),+,
                    (Self::Record { fields, len }, Dtype::Record(descriptors)) => {
                        fields.len() == descriptors.len()
                            && fields.iter().zip(descriptors).all(|((name, values), descriptor)| {
                                name == &descriptor.name && values.len() == *len
                                    && values.matches_dtype(&descriptor.dtype)
                            })
                    }
                    (Self::Subarray { shape, values, len }, Dtype::Subarray { shape: expected, dtype }) => {
                        shape == expected && element_count(shape).ok().and_then(|size| size.checked_mul(*len))
                            == Some(values.len()) && values.matches_dtype(dtype)
                    }
                    (Self::FixedText { width, utf8, bytes }, Dtype::FixedText { width: expected, utf8: charset }) => {
                        *width != 0 && width == expected && utf8 == charset && bytes.len().is_multiple_of(*width)
                    }
                    _ => false,
                }
            }
        }
    };
}

array_types!(declare_dtype);

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct RecordField {
    pub name: String,
    pub dtype: Dtype,
    pub text_width: Option<usize>,
}

impl ArrayData {
    fn max_text_width(&self) -> Option<usize> {
        match self {
            Self::Text(values) => Some(
                values
                    .iter()
                    .map(|value| value.chars().count())
                    .max()
                    .unwrap_or(0)
                    .max(1),
            ),
            Self::Subarray { values, .. } => values.max_text_width(),
            _ => None,
        }
    }
}

impl Dtype {
    pub(super) fn numeric(&self) -> bool {
        matches!(
            self,
            Self::Bool
                | Self::F32
                | Self::F64
                | Self::I8
                | Self::I16
                | Self::I32
                | Self::I64
                | Self::U8
                | Self::U16
                | Self::U32
                | Self::U64
        )
    }

    pub(super) fn integer(self) -> bool {
        matches!(
            self,
            Self::I8
                | Self::I16
                | Self::I32
                | Self::I64
                | Self::U8
                | Self::U16
                | Self::U32
                | Self::U64
        )
    }
}

pub(super) struct InputNode {
    pub attrs: Attrs,
    pub kind: InputKind,
}

pub(super) enum InputKind {
    Group(BTreeMap<String, InputNode>),
    Array(Box<dyn InputArray>),
}

pub(super) trait InputArray {
    fn shape(&self) -> &[usize];
    fn dtype(&self) -> Dtype;
    fn read(&self, ranges: &[Range<usize>]) -> Result<ArrayData, TransferError>;
}

pub(super) trait Output {
    fn uses_fixed_record_text(&self) -> bool {
        false
    }

    fn group(&self, key: &str, attrs: &Attrs) -> Result<(), TransferError>;

    fn array(
        &self,
        key: &str,
        attrs: &Attrs,
        shape: &[usize],
        dtype: Dtype,
        chunks: &[usize],
    ) -> Result<Box<dyn OutputArray>, TransferError>;

    fn finish(self: Box<Self>) -> Result<(), TransferError>;
}

pub(super) trait OutputArray {
    fn write(&self, ranges: &[Range<usize>], data: ArrayData) -> Result<(), TransferError>;

    fn finish(self: Box<Self>) -> Result<(), TransferError> {
        Ok(())
    }
}

pub(super) fn copy(
    root: InputNode,
    target: &dyn Output,
    limit: NonZeroUsize,
) -> Result<(), TransferError> {
    if root
        .attrs
        .get("encoding-type")
        .and_then(serde_json::Value::as_str)
        != Some("anndata")
        || !matches!(root.kind, InputKind::Group(_))
    {
        return Err("expected an AnnData root group".into());
    }
    copy_node(root, target, "/", limit, None)
}

fn copy_node(
    node: InputNode,
    target: &dyn Output,
    key: &str,
    limit: NonZeroUsize,
    sparse: Option<SparseStream>,
) -> Result<(), TransferError> {
    let InputNode { attrs, kind } = node;
    match kind {
        InputKind::Group(children) => {
            let sparse =
                sparse_checks(&attrs, &children).map_err(|error| format!("{key}: {error}"))?;
            target.group(key, &attrs)?;
            for (name, child) in children {
                let child_key = format!("{}/{name}", key.trim_end_matches('/'));
                let check = match (sparse, name.as_str()) {
                    (Some((nnz, _)), "indptr") => Some(SparseStream::Offsets {
                        nnz,
                        previous: None,
                    }),
                    (Some((_, dimension)), "indices") => Some(SparseStream::Indices { dimension }),
                    _ => None,
                };
                copy_node(child, target, &child_key, limit, check)?;
            }
            Ok(())
        }
        InputKind::Array(source) => copy_array(source.as_ref(), target, key, &attrs, limit, sparse)
            .map_err(|error| format!("{key}: {error}").into()),
    }
}

fn copy_array(
    source: &dyn InputArray,
    target: &dyn Output,
    key: &str,
    attrs: &Attrs,
    limit: NonZeroUsize,
    mut sparse: Option<SparseStream>,
) -> Result<(), TransferError> {
    let shape = source.shape();
    let chunks = block_shape(shape, limit);
    let mut dtype = source.dtype();
    if target.uses_fixed_record_text() {
        resolve_text_widths(source, &chunks, &mut dtype)?;
    }
    let sink = target.array(key, attrs, shape, dtype.clone(), &chunks)?;
    for ranges in Tiles::new(shape, &chunks) {
        let data = source.read(&ranges)?;
        let lengths = ranges.iter().map(Range::len).collect::<Vec<_>>();
        if !data.matches_dtype(&dtype) || data.len() != element_count(&lengths)? {
            return Err("array block does not match its declared type and shape".into());
        }
        if let Some(check) = &mut sparse {
            check.visit(&data)?;
        }
        sink.write(&ranges, data)?;
    }
    if let Some(SparseStream::Offsets { nnz, previous }) = sparse
        && previous != Some(nnz)
    {
        return Err("terminal sparse offset differs from the stored count".into());
    }
    sink.finish()
}

fn resolve_text_widths(
    source: &dyn InputArray,
    chunks: &[usize],
    dtype: &mut Dtype,
) -> Result<(), TransferError> {
    fn initialize(dtype: &mut Dtype) -> bool {
        match dtype {
            Dtype::Record(fields) => {
                let mut pending = false;
                for field in fields {
                    if field.dtype.is_text_leaf() && field.text_width.is_none() {
                        field.text_width = Some(1);
                        pending = true;
                    }
                    pending |= initialize(&mut field.dtype);
                }
                pending
            }
            Dtype::Subarray { dtype, .. } => initialize(dtype),
            _ => false,
        }
    }

    fn observe(
        actual: &ArrayData,
        original: &Dtype,
        resolved: &mut Dtype,
    ) -> Result<(), TransferError> {
        match (actual, original, resolved) {
            (
                ArrayData::Record { fields: values, .. },
                Dtype::Record(source),
                Dtype::Record(target),
            ) => {
                for (((_, data), source), target) in values.iter().zip(source).zip(target) {
                    if source.dtype.is_text_leaf() && source.text_width.is_none() {
                        let actual_width = data
                            .max_text_width()
                            .ok_or("expected text in record field")?;
                        target.text_width = target.text_width.map(|width| width.max(actual_width));
                    }
                    observe(data, &source.dtype, &mut target.dtype)?;
                }
            }
            (
                ArrayData::Subarray { values, .. },
                Dtype::Subarray { dtype: source, .. },
                Dtype::Subarray { dtype: target, .. },
            ) => {
                observe(values, source, target)?;
            }
            _ => {}
        }
        Ok(())
    }

    let original = dtype.clone();
    if initialize(dtype) {
        for ranges in Tiles::new(source.shape(), chunks) {
            let data = source.read(&ranges)?;
            if !data.matches_dtype(&original) {
                return Err("array block does not match its declared record schema".into());
            }
            observe(&data, &original, dtype)?;
        }
    }
    Ok(())
}

impl Dtype {
    fn is_text_leaf(&self) -> bool {
        match self {
            Self::Text => true,
            Self::Subarray { dtype, .. } => dtype.is_text_leaf(),
            _ => false,
        }
    }
}

fn sparse_checks(
    attrs: &Attrs,
    children: &BTreeMap<String, InputNode>,
) -> Result<Option<(u64, u64)>, TransferError> {
    let Some(encoding @ ("csr_matrix" | "csc_matrix")) = attrs
        .get("encoding-type")
        .and_then(serde_json::Value::as_str)
    else {
        return Ok(None);
    };
    let (major, minor) = sparse_dimensions(attrs, encoding)?;
    let array = |name| match children.get(name).map(|child| &child.kind) {
        Some(InputKind::Array(array)) if array.shape().len() == 1 => Ok(array.as_ref()),
        _ => Err("sparse data, indices and indptr must be one-dimensional arrays"),
    };
    let data = array("data")?;
    let offsets = array("indptr")?;
    let indices = array("indices")?;
    if !offsets.dtype().integer() || !indices.dtype().integer() || !data.dtype().numeric() {
        return Err("sparse storage requires numeric data and integer indexes".into());
    }
    let nnz = data.shape()[0] as u64;
    if indices.shape() != data.shape() || major.checked_add(1) != Some(offsets.shape()[0] as u64) {
        return Err("sparse array lengths must agree with shape and stored count".into());
    }
    Ok(Some((nnz, minor)))
}

enum SparseStream {
    Indices { dimension: u64 },
    Offsets { nnz: u64, previous: Option<u64> },
}

impl SparseStream {
    fn visit(&mut self, data: &ArrayData) -> Result<(), TransferError> {
        for index in 0..data.len() {
            let value = data
                .index(index)
                .ok_or("sparse indexes must be nonnegative integers")?;
            match self {
                Self::Indices { dimension } if value >= *dimension => {
                    return Err("sparse index is outside the minor dimension".into());
                }
                Self::Offsets { nnz, previous } => {
                    if value < previous.unwrap_or(0)
                        || value > *nnz
                        || (previous.is_none() && value != 0)
                    {
                        return Err(
                            "sparse offsets must start at zero, be monotone and stay in bounds"
                                .into(),
                        );
                    }
                    *previous = Some(value);
                }
                _ => {}
            }
        }
        Ok(())
    }
}

fn block_shape(shape: &[usize], limit: NonZeroUsize) -> Vec<usize> {
    let mut remaining = limit.get();
    let mut chunks = vec![1; shape.len()];
    for (&length, chunk) in shape.iter().rev().zip(chunks.iter_mut().rev()) {
        *chunk = length.clamp(1, remaining);
        remaining /= *chunk;
    }
    chunks
}

struct Tiles<'a> {
    shape: &'a [usize],
    chunks: &'a [usize],
    next: Option<Vec<usize>>,
}

impl<'a> Tiles<'a> {
    fn new(shape: &'a [usize], chunks: &'a [usize]) -> Self {
        let next = (!shape.contains(&0)).then(|| vec![0; shape.len()]);
        Self {
            shape,
            chunks,
            next,
        }
    }
}

impl Iterator for Tiles<'_> {
    type Item = Vec<Range<usize>>;

    fn next(&mut self) -> Option<Self::Item> {
        let mut origin = self.next.take()?;
        let range = origin
            .iter()
            .zip(self.chunks)
            .zip(self.shape)
            .map(|((&start, &step), &length)| start..start.saturating_add(step).min(length))
            .collect();
        for (axis, start) in origin.iter_mut().enumerate().rev() {
            let next = start.saturating_add(self.chunks[axis]);
            if next < self.shape[axis] {
                *start = next;
                self.next = Some(origin);
                break;
            }
            *start = 0;
        }
        Some(range)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_cover_partial_edges_scalars_and_empty_axes() {
        let chunks = block_shape(&[3, 5], NonZeroUsize::new(3).unwrap());
        assert_eq!(chunks, [1, 3]);
        let tiles = Tiles::new(&[3, 5], &chunks).collect::<Vec<_>>();
        assert_eq!(
            tiles,
            [
                vec![0..1, 0..3],
                vec![0..1, 3..5],
                vec![1..2, 0..3],
                vec![1..2, 3..5],
                vec![2..3, 0..3],
                vec![2..3, 3..5],
            ]
        );
        assert_eq!(Tiles::new(&[], &[]).count(), 1);
        assert_eq!(Tiles::new(&[0, 2], &[1, 2]).count(), 0);
    }
}

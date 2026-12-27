//! Sparse AnnData interchange with local Zarr v2 and v3 directory stores.

use std::{fs, io, num::NonZeroUsize, ops::Range, path::Path, sync::Arc};

use serde_json::{Map, Value as Json, json};
use zarrs::{
    array::{
        Array, ArrayBuilder, CodecOptions, DataType, Element, ElementOwned, FillValue, data_type,
    },
    filesystem::{FilesystemStore, FilesystemStoreOptions},
    group::Group,
};

use crate::{
    Axis, BackedError, BackedSums, DType, Error, Index, Layout, MatrixSlot, SelectionOptions,
    Shape, SliceOptions, SparseEdit, SparseMatrix, SparseView, TypedSparseMatrix, Value,
    backed::{Backing, PreparedConcatenation, dispatch_dtype, dispatch_sum_dtype},
    capacity,
};

pub type ZarrError = Box<dyn std::error::Error + Send + Sync>;

pub use crate::SparseLimits as ZarrLimits;

type Store = Arc<FilesystemStore>;
type ZarrArray = Array<FilesystemStore>;

fn open(path: &Path) -> Result<Store, ZarrError> {
    let mut options = FilesystemStoreOptions::default();
    options.file_handle_cache_size(0);
    let store = Arc::new(FilesystemStore::new_with_options(path, options)?);
    let root = Group::open(store.clone(), "/")?;
    if root
        .attributes()
        .get("encoding-type")
        .and_then(Json::as_str)
        != Some("anndata")
    {
        return Err(Error::InvalidStructure("expected an AnnData Zarr root").into());
    }
    Ok(store)
}

pub(crate) struct SparseGroup {
    shape: Shape,
    layout: Layout,
    data: ZarrArray,
    indices: ZarrArray,
    offsets: ZarrArray,
}

fn open_sparse(
    store: &Store,
    slot: MatrixSlot<'_>,
    limits: ZarrLimits,
) -> Result<SparseGroup, ZarrError> {
    let path = format!("/{}", slot.path()?);
    let group = Group::open(store.clone(), &path)?;
    let attrs = group.attributes();
    if attrs.get("encoding-version").and_then(Json::as_str) != Some("0.1.0") {
        return Err(
            Error::InvalidStructure("expected AnnData sparse Zarr encoding version 0.1.0").into(),
        );
    }
    let layout = attrs
        .get("encoding-type")
        .and_then(Json::as_str)
        .and_then(crate::anndata_layout)
        .ok_or(Error::InvalidStructure(
            "expected an AnnData CSR or CSC Zarr group",
        ))?;
    let dims = attrs
        .get("shape")
        .and_then(Json::as_array)
        .ok_or(Error::InvalidStructure("missing Zarr sparse shape"))?;
    let [rows, cols] = dims.as_slice() else {
        return Err(Error::InvalidStructure("expected a two-dimensional Zarr sparse shape").into());
    };
    let shape = Shape::new(
        rows.as_u64()
            .ok_or(Error::InvalidStructure("invalid Zarr row count"))?,
        cols.as_u64()
            .ok_or(Error::InvalidStructure("invalid Zarr column count"))?,
    );
    let major = layout.major_len(shape)?;
    if major > limits.max_segments {
        return Err(Error::LimitExceeded("Zarr compressed segments").into());
    }
    let offsets_len = major
        .checked_add(1)
        .ok_or(Error::Overflow("Zarr offset count"))?;
    let data = Array::open(store.clone(), &format!("{path}/data"))?;
    let indices = Array::open(store.clone(), &format!("{path}/indices"))?;
    let offsets = Array::open(store.clone(), &format!("{path}/indptr"))?;
    if vector_len(&data, limits.max_entries)? != vector_len(&indices, limits.max_entries)?
        || vector_len(&offsets, offsets_len)? != offsets_len
    {
        return Err(Error::InvalidStructure("inconsistent Zarr sparse array lengths").into());
    }
    Ok(SparseGroup {
        shape,
        layout,
        data,
        indices,
        offsets,
    })
}

fn vector_len(array: &ZarrArray, limit: usize) -> Result<usize, ZarrError> {
    let [length] = array.shape() else {
        return Err(Error::InvalidStructure("expected a vector in the sparse Zarr slot").into());
    };
    let length = usize::try_from(*length).map_err(|_| Error::Overflow("Zarr array length"))?;
    if length > limit || (length > 0 && array.chunk_shape(&[0])?[0].get() > 8_388_608) {
        return Err(Error::LimitExceeded("Zarr array or chunk length").into());
    }
    Ok(length)
}

/// Metadata-only shape inspection of a selected slot.
pub fn sparse_shape(
    path: &Path,
    slot: MatrixSlot<'_>,
    limits: ZarrLimits,
) -> Result<Shape, ZarrError> {
    Ok(open_sparse(&open(path)?, slot, limits)?.shape)
}

/// Reads canonical primitive CSR or CSC without coercing numeric values.
pub fn read_sparse(
    path: &Path,
    slot: MatrixSlot<'_>,
    limits: ZarrLimits,
) -> Result<TypedSparseMatrix, ZarrError> {
    let SparseGroup {
        shape,
        layout,
        data,
        indices,
        offsets,
    } = open_sparse(&open(path)?, slot, limits)?;
    let indices = indexes(&indices)?;
    let offsets = indexes(&offsets)?;
    macro_rules! read {
        ($ty:ty, $kind:ident) => {
            Ok(TypedSparseMatrix::$kind(SparseMatrix::new(
                shape,
                layout,
                offsets,
                indices,
                read_values::<$ty>(&data, 0..data.shape()[0] as usize)?,
            )?))
        };
    }
    dispatch_dtype!(value_dtype(&data)?, read)
}

fn value_dtype(array: &ZarrArray) -> Result<DType, ZarrError> {
    if array.data_type() == &data_type::int8() || array.data_type() == &data_type::int16() {
        return Ok(DType::I32);
    }
    dtype(array)
}

// Widen signed bytes and shorts only for numerical data. Structural indices
// retain their separate 32/64-bit validation contract.
fn read_values<T: ZarrValue + crate::ExactCast>(
    array: &ZarrArray,
    range: Range<usize>,
) -> Result<Vec<T>, ZarrError> {
    macro_rules! widen {
        ($ty:ty) => {{
            return read_vector::<$ty>(array, range)?
                .into_iter()
                .map(|v| {
                    T::from_numeric(crate::Numeric::Integer(i128::from(v))).map_err(ZarrError::from)
                })
                .collect();
        }};
    }
    if array.data_type() == &data_type::int8() {
        widen!(i8);
    }
    if array.data_type() == &data_type::int16() {
        widen!(i16);
    }
    read_vector(array, range)
}

fn dtype(array: &ZarrArray) -> Result<DType, ZarrError> {
    let kind = array.data_type();
    macro_rules! probe {
        ($(($ty:ty, $kind:ident)),+) => {$(
            if kind == &<$ty as ZarrValue>::data_type() { return Ok(DType::$kind); }
        )+};
    }
    probe!(
        (bool, Bool),
        (u8, U8),
        (u16, U16),
        (u32, U32),
        (u64, U64),
        (i32, I32),
        (i64, I64),
        (f32, F32),
        (f64, F64)
    );
    Err(Error::InvalidStructure("unsupported Zarr sparse value dtype").into())
}

/// Computes sparse sums without loading the entire Zarr slot.
pub fn sum_backed(
    path: &Path,
    slot: MatrixSlot<'_>,
    limits: ZarrLimits,
    axis: Option<Axis>,
    block: NonZeroUsize,
) -> Result<BackedSums, BackedError> {
    sum_backed_with_options(path, slot, limits, axis, block.into()).map(|(result, _)| result)
}

/// Validates each numerical block during the operation.
/// Returns the result and the number of workers in the numerical scan.
pub fn sum_backed_with_options(
    path: &Path,
    slot: MatrixSlot<'_>,
    limits: ZarrLimits,
    axis: Option<Axis>,
    execution: crate::BackedExecution,
) -> Result<(BackedSums, usize), BackedError> {
    let sparse = open_sparse(&open(path)?, slot, limits)?;
    macro_rules! sum {
        ($type:ty, $kind:ident) => {
            sparse
                .backing::<$type>()
                .with_domain(execution.domain)
                .sum_with_parallelism(
                    axis,
                    execution.block_entries,
                    limits.max_segments,
                    execution.parallelism,
                )
        };
    }
    dispatch_dtype!(value_dtype(&sparse.data)?, sum)
}

/// Computes per-axis moments in bounded scans without materializing the matrix.
pub fn moments_backed(
    path: &Path,
    slot: MatrixSlot<'_>,
    limits: ZarrLimits,
    axis: Axis,
    ddof: u64,
    block: NonZeroUsize,
) -> Result<Vec<crate::Moments>, BackedError> {
    moments_backed_with_options(path, slot, limits, axis, ddof, block.into())
}

/// Validates each numerical block during the operation.
pub fn moments_backed_with_options(
    path: &Path,
    slot: MatrixSlot<'_>,
    limits: ZarrLimits,
    axis: Axis,
    ddof: u64,
    execution: crate::BackedExecution,
) -> Result<Vec<crate::Moments>, BackedError> {
    let sparse = open_sparse(&open(path)?, slot, limits)?;
    macro_rules! moments {
        ($type:ty, $kind:ident) => {
            sparse
                .backing::<$type>()
                .with_domain(execution.domain)
                .moments(axis, ddof, execution.block_entries, limits.max_segments)
        };
    }
    dispatch_dtype!(value_dtype(&sparse.data)?, moments)
}

/// Applies a backed sparse slot to a dense vector.
pub fn matvec_backed(
    path: &Path,
    slot: MatrixSlot<'_>,
    limits: ZarrLimits,
    vector: &[crate::Numeric],
    block: NonZeroUsize,
) -> Result<Vec<crate::market::StreamSum>, BackedError> {
    matvec_backed_with_options(path, slot, limits, vector, block.into())
}

/// Validates each numerical block during the operation.
pub fn matvec_backed_with_options(
    path: &Path,
    slot: MatrixSlot<'_>,
    limits: ZarrLimits,
    vector: &[crate::Numeric],
    execution: crate::BackedExecution,
) -> Result<Vec<crate::market::StreamSum>, BackedError> {
    let sparse = open_sparse(&open(path)?, slot, limits)?;
    macro_rules! matvec {
        ($type:ty, $kind:ident) => {
            sparse
                .backing::<$type>()
                .with_domain(execution.domain)
                .matvec(vector, execution.block_entries, limits.max_segments)
        };
    }
    dispatch_dtype!(value_dtype(&sparse.data)?, matvec)
}

/// Streams a row-normalized matrix using two bounded scans.
pub fn normalize_backed(
    path: &Path,
    slot: MatrixSlot<'_>,
    limits: ZarrLimits,
    writer: impl std::io::Write,
    target: (Axis, f64),
    block: NonZeroUsize,
    layout: Option<Layout>,
) -> Result<(), BackedError> {
    normalize_backed_with_options(path, slot, limits, writer, target, block.into(), layout)
}

/// Validates each numerical block during the operation.
pub fn normalize_backed_with_options(
    path: &Path,
    slot: MatrixSlot<'_>,
    limits: ZarrLimits,
    writer: impl std::io::Write,
    target: (Axis, f64),
    execution: crate::BackedExecution,
    layout: Option<Layout>,
) -> Result<(), BackedError> {
    let sparse = open_sparse(&open(path)?, slot, limits)?;
    macro_rules! normalize {
        ($type:ty, $kind:ident) => {
            sparse
                .backing::<$type>()
                .with_domain(execution.domain)
                .normalize_rows(
                    writer,
                    target,
                    execution.block_entries,
                    limits.max_segments,
                    layout,
                )
        };
    }
    dispatch_dtype!(value_dtype(&sparse.data)?, normalize)
}

/// Streams a sparse slot or its transpose to Matrix Market.
pub fn write_market_backed(
    path: &Path,
    slot: MatrixSlot<'_>,
    limits: ZarrLimits,
    writer: impl std::io::Write,
    options: crate::MarketExport,
) -> Result<(), BackedError> {
    let sparse = open_sparse(&open(path)?, slot, limits)?;
    macro_rules! write {
        ($type:ty, $kind:ident) => {
            sparse.backing::<$type>().write_market(writer, options)
        };
    }
    dispatch_dtype!(value_dtype(&sparse.data)?, write)
}

/// Reads only compressed segments intersecting a contiguous mathematical slice.
pub fn slice_backed(
    path: &Path,
    slot: MatrixSlot<'_>,
    limits: ZarrLimits,
    options: SliceOptions,
) -> Result<TypedSparseMatrix, BackedError> {
    let sparse = open_sparse(&open(path)?, slot, limits)?;
    let rows = options.rows.unwrap_or(0..sparse.shape.rows);
    let cols = options.cols.unwrap_or(0..sparse.shape.cols);
    macro_rules! slice {
        ($type:ty, $kind:ident) => {
            sparse
                .backing::<$type>()
                .slice(
                    rows,
                    cols,
                    options.block_entries,
                    options.max_output_entries,
                )
                .map(TypedSparseMatrix::$kind)
        };
    }
    dispatch_dtype!(value_dtype(&sparse.data)?, slice)
}

/// Selects mathematical coordinates while scanning only the selected compressed ranges.
pub fn select_backed(
    path: &Path,
    slot: MatrixSlot<'_>,
    limits: ZarrLimits,
    options: SelectionOptions<'_>,
) -> Result<TypedSparseMatrix, BackedError> {
    let sparse = open_sparse(&open(path)?, slot, limits)?;
    macro_rules! select {
        ($type:ty, $kind:ident) => {
            sparse
                .backing::<$type>()
                .select(options)
                .map(TypedSparseMatrix::$kind)
        };
    }
    dispatch_dtype!(value_dtype(&sparse.data)?, select)
}

/// Groups source rows by ID, retaining a capped sparse accumulator.
pub fn group_backed(
    path: &Path,
    slot: MatrixSlot<'_>,
    limits: ZarrLimits,
    axis: Axis,
    groups: &[u64],
    group_count: u64,
    compute: crate::ComputeLimits,
) -> Result<TypedSparseMatrix, BackedError> {
    if groups.len() > limits.max_segments || group_count > limits.max_segments as u64 {
        return Err(Error::LimitExceeded("backed grouping axis length").into());
    }
    let sparse = open_sparse(&open(path)?, slot, limits)?;
    macro_rules! group {
        ($type:ty, $kind:ident) => {
            sparse
                .backing::<$type>()
                .group(
                    axis,
                    groups,
                    group_count,
                    compute.block_entries,
                    compute.max_output_entries,
                    |v| Ok(kira_matrix_core::Value::widen(v)),
                )
                .map(TypedSparseMatrix::$kind)
        };
    }
    dispatch_sum_dtype!(value_dtype(&sparse.data)?, group)
}

/// Aggregate declared integer counts without any floating-point additions.
pub fn group_counts_backed(
    path: &Path,
    slot: MatrixSlot<'_>,
    limits: ZarrLimits,
    axis: Axis,
    groups: &[u64],
    group_count: u64,
    compute: crate::ComputeLimits,
) -> Result<TypedSparseMatrix, BackedError> {
    if groups.len() > limits.max_segments || group_count > limits.max_segments as u64 {
        return Err(Error::LimitExceeded("backed grouping axis length").into());
    }
    let sparse = open_sparse(&open(path)?, slot, limits)?;
    macro_rules! group {
        ($type:ty, $kind:ident) => {
            sparse
                .backing::<$type>()
                .group(
                    axis,
                    groups,
                    group_count,
                    compute.block_entries,
                    compute.max_output_entries,
                    |v| {
                        <u64 as kira_matrix_core::ExactCast>::from_numeric(
                            kira_matrix_core::ExactCast::numeric(v),
                        )
                    },
                )
                .map(TypedSparseMatrix::U64)
        };
    }
    dispatch_sum_dtype!(value_dtype(&sparse.data)?, group)
}

/// Applies a backed sparse slot to a dense row-major panel.
pub fn spmm_backed(
    path: &Path,
    slot: MatrixSlot<'_>,
    limits: ZarrLimits,
    right: &[f64],
    columns: usize,
    compute: crate::ComputeLimits,
) -> Result<Vec<f64>, BackedError> {
    spmm_backed_with_options(
        path,
        slot,
        limits,
        right,
        columns,
        compute.max_output_entries,
        compute.block_entries.into(),
    )
    .map(|(result, _)| result)
}

/// Validates each numerical block during the operation.
/// Returns the result and the number of workers in the numerical scan.
pub fn spmm_backed_with_options(
    path: &Path,
    slot: MatrixSlot<'_>,
    limits: ZarrLimits,
    right: &[f64],
    columns: usize,
    max_output_entries: usize,
    execution: crate::BackedExecution,
) -> Result<(Vec<f64>, usize), BackedError> {
    let sparse = open_sparse(&open(path)?, slot, limits)?;
    macro_rules! multiply {
        ($type:ty, $kind:ident) => {
            sparse
                .backing::<$type>()
                .with_domain(execution.domain)
                .spmm_with_parallelism(
                    right,
                    columns,
                    execution.block_entries,
                    max_output_entries,
                    execution.parallelism,
                )
        };
    }
    dispatch_dtype!(value_dtype(&sparse.data)?, multiply)
}

/// Streams two same-dtype sparse slots into a joined Matrix Market matrix.
/// Coverage from a missing-fill join must be persisted by the caller.
pub fn concatenate_backed(
    left: (&Path, MatrixSlot<'_>),
    right: (&Path, MatrixSlot<'_>),
    limits: ZarrLimits,
    writer: impl std::io::Write,
    options: crate::ConcatenateOptions<'_>,
) -> Result<crate::ConcatenationAxes, BackedError> {
    let PreparedConcatenation {
        left,
        right,
        kind,
        axes,
        alignment,
    } = prepare_concatenation(left, right, limits, options)?;
    macro_rules! concatenate {
        ($type:ty, $kind:ident) => {
            left.backing::<$type>().concatenate(
                &right.backing::<$type>(),
                writer,
                options,
                alignment,
            )?
        };
    }
    dispatch_dtype!(kind, concatenate);
    Ok(axes)
}

/// Collects a typed, bounded join with both labeled axes and compact coverage.
pub fn concatenate_annotated(
    left: (&Path, MatrixSlot<'_>),
    right: (&Path, MatrixSlot<'_>),
    limits: ZarrLimits,
    options: crate::ConcatenateOptions<'_>,
    max_entries: usize,
) -> Result<(TypedSparseMatrix, crate::ConcatenationAxes), BackedError> {
    let PreparedConcatenation {
        left,
        right,
        kind,
        axes,
        alignment,
    } = prepare_concatenation(left, right, limits, options)?;
    macro_rules! concatenate {
        ($type:ty, $kind:ident) => {
            TypedSparseMatrix::$kind(left.backing::<$type>().concatenate_sparse(
                &right.backing::<$type>(),
                options,
                &axes,
                alignment,
                max_entries,
            )?)
        };
    }
    let matrix = dispatch_dtype!(kind, concatenate);
    Ok((matrix, axes))
}

pub(crate) fn prepare_concatenation(
    left: (&Path, MatrixSlot<'_>),
    right: (&Path, MatrixSlot<'_>),
    limits: ZarrLimits,
    options: crate::ConcatenateOptions<'_>,
) -> Result<PreparedConcatenation<SparseGroup>, BackedError> {
    let source_paths = [left.0, right.0];
    let source_slots = [left.1, right.1];
    options.keys.validate(options.join)?;
    let shared_axis = match options.axis {
        Axis::Rows => Axis::Columns,
        Axis::Columns => Axis::Rows,
    };
    let stacked = [
        axis_labels(left.0, left.1, options.axis, limits.max_segments)?,
        axis_labels(right.0, right.1, options.axis, limits.max_segments)?,
    ];
    let shared = [
        axis_keys(
            left.0,
            left.1,
            shared_axis,
            options.keys.left,
            limits.max_segments,
        )?,
        axis_keys(
            right.0,
            right.1,
            shared_axis,
            options.keys.right,
            limits.max_segments,
        )?,
    ];
    let left = open_sparse(&open(left.0)?, left.1, limits)?;
    let right = open_sparse(&open(right.0)?, right.1, limits)?;
    let kind = value_dtype(&left.data)?;
    if kind != value_dtype(&right.data)? {
        return Err(
            Error::InvalidStructure("backed concatenation requires matching dtypes").into(),
        );
    }
    let (mut axes, alignment) = crate::ConcatenationAxes::new(
        stacked,
        shared,
        [left.shape, right.shape],
        options,
        limits.max_segments,
    )?;
    let schema = [0, 1].map(|side| {
        crate::anndata::slot_measurement(
            source_paths[side],
            crate::anndata::AnnDataFormat::Zarr,
            source_slots[side],
        )
    });
    let [left_schema, right_schema] = schema;
    axes.measurement = options.measurement.verify(
        &axes,
        [left.shape.cols, right.shape.cols],
        [left_schema?, right_schema?],
        |side, aliases| {
            if matches!(source_slots[side], MatrixSlot::Layer(_))
                && matches!(aliases[0], "measurement_state" | "measurement_unit")
            {
                return Ok(None);
            }
            variable_field(
                source_paths[side],
                source_slots[side],
                limits.max_segments,
                aliases,
            )
        },
    )?;
    for (side, source) in source_paths.into_iter().enumerate() {
        if let Some(coverage) = missing_coverage(source)? {
            if source_slots[side] != MatrixSlot::X && !options.treat_unmeasured_as_zero {
                return Err(
                    "joined coverage only identifies measurements in the primary slot".into(),
                );
            }
            crate::anndata::coverage::apply_existing(
                &mut axes,
                side,
                coverage,
                || {
                    axis_keys(
                        source,
                        MatrixSlot::X,
                        options.axis,
                        Some("kira_source"),
                        limits.max_segments,
                    )
                },
                options,
            )?;
        }
    }
    Ok(PreparedConcatenation {
        left,
        right,
        kind,
        axes,
        alignment,
    })
}

impl SparseGroup {
    pub(crate) fn backing<T: ZarrValue + crate::ExactCast>(&self) -> Backing<'_, T> {
        Backing {
            shape: self.shape,
            layout: self.layout,
            stored: self.data.shape()[0] as usize,
            offsets: Box::new(|range| index_range(&self.offsets, range)),
            indices: Box::new(|range| index_range(&self.indices, range)),
            values: Box::new(|range| read_values(&self.data, range)),
        }
    }
}

fn read_vector<T: ElementOwned>(
    array: &ZarrArray,
    range: Range<usize>,
) -> Result<Vec<T>, ZarrError> {
    let span = range.start as u64..range.end as u64;
    Ok(array.retrieve_array_subset_opt::<Vec<T>>(
        &std::slice::from_ref(&span),
        &CodecOptions::default().with_concurrent_target(1),
    )?)
}

fn index_range(array: &ZarrArray, range: Range<usize>) -> Result<Vec<u64>, ZarrError> {
    let nonnegative = |value| {
        u64::try_from(value).map_err(|_| Error::InvalidStructure("negative Zarr sparse index"))
    };
    match dtype(array)? {
        DType::U64 => read_vector(array, range),
        DType::U32 => Ok(read_vector::<u32>(array, range)?
            .into_iter()
            .map(u64::from)
            .collect()),
        DType::I64 => Ok(read_vector::<i64>(array, range)?
            .into_iter()
            .map(nonnegative)
            .collect::<Result<_, _>>()?),
        DType::I32 => Ok(read_vector::<i32>(array, range)?
            .into_iter()
            .map(i64::from)
            .map(nonnegative)
            .collect::<Result<_, _>>()?),
        _ => Err(Error::InvalidStructure("expected 32-bit or 64-bit Zarr sparse indexes").into()),
    }
}

fn read_all<T: ElementOwned>(array: &ZarrArray) -> Result<Vec<T>, ZarrError> {
    Ok(array.retrieve_array_subset_opt::<Vec<T>>(
        &array.subset_all(),
        &CodecOptions::default().with_concurrent_target(1),
    )?)
}

fn indexes(array: &ZarrArray) -> Result<Vec<u64>, ZarrError> {
    let kind = array.data_type();
    if kind == &data_type::uint64() {
        return read_all(array);
    }
    if kind == &data_type::uint32() {
        return Ok(read_all::<u32>(array)?.into_iter().map(u64::from).collect());
    }
    if kind == &data_type::int64() {
        return Ok(read_all::<i64>(array)?
            .into_iter()
            .map(|value| {
                u64::try_from(value)
                    .map_err(|_| Error::InvalidStructure("negative Zarr sparse index"))
            })
            .collect::<Result<_, _>>()?);
    }
    if kind == &data_type::int32() {
        return Ok(read_all::<i32>(array)?
            .into_iter()
            .map(|value| {
                u64::try_from(value)
                    .map_err(|_| Error::InvalidStructure("negative Zarr sparse index"))
            })
            .collect::<Result<_, _>>()?);
    }
    Err(Error::InvalidStructure("expected 32-bit or 64-bit Zarr sparse indexes").into())
}

/// Returns standard layer names from a local AnnData store.
pub fn layers(path: &Path) -> Result<Vec<String>, ZarrError> {
    open(path)?;
    let parent = path.join("layers");
    if !parent.exists() {
        return Ok(Vec::new());
    }
    let mut names = Vec::new();
    for entry in fs::read_dir(parent)? {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            names.push(
                entry
                    .file_name()
                    .into_string()
                    .map_err(|_| Error::InvalidStructure("invalid UTF-8 Zarr layer name"))?,
            );
        }
    }
    names.sort_unstable();
    Ok(names)
}

pub(crate) fn history_location(path: &Path) -> Result<(bool, bool), ZarrError> {
    if !path.join("uns").exists() {
        return Ok((false, false));
    }
    let uns = Group::open(open(path)?, "/uns")?;
    let indexed = uns
        .attributes()
        .get("encoding-version")
        .and_then(Json::as_str)
        == Some("0.2.0");
    Ok((indexed, path.join("uns/kira_layer_history").exists()))
}

/// Reports whether this joined dataset declares a missing-fill coverage mask.
pub fn has_missing_coverage(path: &Path) -> Result<bool, ZarrError> {
    Ok(missing_coverage(path)?.is_some())
}

fn missing_coverage(
    path: &Path,
) -> Result<Option<crate::anndata::coverage::CompactCoverage>, ZarrError> {
    if !path.join("uns").exists() {
        return Ok(None);
    }
    let uns = Group::open(open(path)?, "/uns")?;
    let indexed = uns
        .attributes()
        .get("encoding-version")
        .and_then(Json::as_str)
        == Some("0.2.0");
    if !indexed && !path.join("uns/kira_concat").exists() {
        return Ok(None);
    }
    crate::anndata::coverage::read_missing(path, crate::anndata::AnnDataFormat::Zarr, indexed)
}

/// Reads text index arrays on the selected primary or raw axes.
pub fn axis_labels(
    path: &Path,
    slot: MatrixSlot<'_>,
    axis: Axis,
    limit: usize,
) -> Result<Vec<String>, ZarrError> {
    axis_keys(path, slot, axis, None, limit)
}

/// Reads text identifiers from an explicit axis column or from the axis index.
/// Missing values and non-text identifier domains are rejected.
pub fn axis_keys(
    path: &Path,
    slot: MatrixSlot<'_>,
    axis: Axis,
    key: Option<&str>,
    limit: usize,
) -> Result<Vec<String>, ZarrError> {
    let store = open(path)?;
    let group = match (slot, axis) {
        (_, Axis::Rows) => "/obs",
        (MatrixSlot::RawX, Axis::Columns) => "/raw/var",
        (_, Axis::Columns) => "/var",
    };
    let directory = Group::open(store.clone(), group)?;
    let key = match key {
        Some(name) => name,
        None => directory
            .attributes()
            .get("_index")
            .and_then(Json::as_str)
            .ok_or(Error::InvalidStructure("invalid Zarr axis index name"))?,
    };
    crate::alignment::validate_key_name(key)?;
    read_text_key(store, &format!("{group}/{key}"), limit, true)
}

/// Read the sample component of a composite observation identity when present.
pub fn observation_samples(path: &Path, limit: usize) -> Result<Option<Vec<String>>, ZarrError> {
    if !path.join("obs/sample_id").try_exists()? {
        return Ok(None);
    }
    axis_keys(path, MatrixSlot::X, Axis::Rows, Some("sample_id"), limit).map(Some)
}

/// Reads modality labels for the variable axis belonging to the selected slot.
pub fn feature_types(
    path: &Path,
    slot: MatrixSlot<'_>,
    limit: usize,
) -> Result<Option<Vec<String>>, ZarrError> {
    variable_field(path, slot, limit, &["feature_types", "feature_type"])
}

/// Read equivalent variable metadata aliases and reject contradictory fields.
pub fn variable_field(
    path: &Path,
    slot: MatrixSlot<'_>,
    limit: usize,
    names: &[&str],
) -> Result<Option<Vec<String>>, ZarrError> {
    for name in names {
        crate::alignment::validate_key_name(name)?;
    }

    let var_path = slot.var_path();
    let mut result = None;
    let store = open(path)?;
    for &name in names {
        if path.join(var_path).join(name).exists() {
            let field_path = format!("/{var_path}/{name}");
            let releases = if matches!(name, "annotation_release" | "annotation_version")
                && let Ok(array) = Array::open(store.clone(), &field_path)
            {
                vector_len(&array, limit)?;
                macro_rules! version_numbers {
                    ($($kind:ident => $ty:ty),*) => {{
                        $(if array.data_type() == &data_type::$kind() {
                            Some(read_all::<$ty>(&array)?.into_iter().map(|n| n.to_string()).collect())
                        } else)* { None }
                    }};
                }
                version_numbers!(int8 => i8, int16 => i16, int32 => i32, int64 => i64,
                    uint8 => u8, uint16 => u16, uint32 => u32, uint64 => u64)
            } else {
                None
            };
            let types = match releases {
                Some(labels) => labels,
                None => read_text_key(store.clone(), &field_path, limit, true)?,
            };
            if result.as_ref().is_some_and(|previous| *previous != types) {
                return Err(Error::InvalidStructure(
                    "conflicting AnnData variable metadata columns",
                )
                .into());
            }
            result = Some(types);
        }
    }
    Ok(result)
}

fn read_text_key(
    store: Store,
    path: &str,
    limit: usize,
    allow_categorical: bool,
) -> Result<Vec<String>, ZarrError> {
    let array = if let Ok(field) = Group::open(store.clone(), path) {
        match field
            .attributes()
            .get("encoding-type")
            .and_then(Json::as_str)
        {
            Some("nullable-string-array") => {
                let values = Array::open(store.clone(), &format!("{path}/values"))?;
                let mask = Array::open(store, &format!("{path}/mask"))?;
                if vector_len(&values, limit)? != vector_len(&mask, limit)?
                    || read_all::<bool>(&mask)?.contains(&true)
                {
                    return Err(
                        Error::InvalidStructure("missing or misaligned Zarr axis key").into(),
                    );
                }
                values
            }
            Some("categorical") if allow_categorical => {
                let categories =
                    read_text_key(store.clone(), &format!("{path}/categories"), limit, false)?;
                let codes = Array::open(store, &format!("{path}/codes"))?;
                let len = vector_len(&codes, limit)?;
                if !matches!(value_dtype(&codes)?, DType::I32 | DType::I64) {
                    return Err(
                        Error::InvalidStructure("expected signed categorical axis codes").into(),
                    );
                }
                let codes = if codes.data_type() == &data_type::int32() {
                    read_all::<i32>(&codes)?
                        .into_iter()
                        .map(i64::from)
                        .collect()
                } else {
                    read_values::<i64>(&codes, 0..len)?
                };
                return Ok(crate::alignment::decode_key_categories(&categories, codes)?);
            }
            _ => return Err(Error::InvalidStructure("unsupported Zarr axis key encoding").into()),
        }
    } else {
        Array::open(store, path)?
    };
    vector_len(&array, limit)?;
    read_all::<String>(&array)
}

/// Primitive values accepted by the numerical Zarr adapter.
pub trait ZarrValue: Value + Element + ElementOwned {
    const NUMPY_DTYPE: &'static str;
    fn data_type() -> DataType;
    fn fill() -> FillValue;
}
macro_rules! zarr_values {
    ($(($ty:ty, $dtype:literal, $constructor:ident)),+) => {$(
        impl ZarrValue for $ty {
            const NUMPY_DTYPE: &'static str = $dtype;
            fn data_type() -> DataType { data_type::$constructor() }
            fn fill() -> FillValue { <$ty>::default().into() }
        }
    )+};
}
zarr_values!(
    (bool, "|b1", bool),
    (u8, "|u1", uint8),
    (u16, "<u2", uint16),
    (u32, "<u4", uint32),
    (u64, "<u8", uint64),
    (i32, "<i4", int32),
    (i64, "<i8", int64),
    (f32, "<f4", float32),
    (f64, "<f8", float64)
);

/// Copies the complete store to a new local destination.
pub fn copy_zarr(source: &Path, destination: &Path) -> Result<(), ZarrError> {
    publish_copy(source, destination, |_| Ok(()))
}

/// Publishes an axis-preserving matrix edit with all other dataset keys copied.
pub fn write_sparse_copy<T: ZarrValue, I: Index, P: Index>(
    source: &Path,
    destination: &Path,
    source_slot: MatrixSlot<'_>,
    target_slot: MatrixSlot<'_>,
    matrix: SparseView<'_, T, I, P>,
    limits: ZarrLimits,
) -> Result<(), ZarrError> {
    write_sparse_copy_with_edit(
        source,
        destination,
        matrix,
        limits,
        SparseEdit {
            source: source_slot,
            target: target_slot,
            overwrite: true,
            transform: None,
        },
    )
}

/// Sparse copy with explicit overwrite policy and provenance.
pub fn write_sparse_copy_with_edit<T: ZarrValue, I: Index, P: Index>(
    source: &Path,
    destination: &Path,
    matrix: SparseView<'_, T, I, P>,
    limits: ZarrLimits,
    edit: SparseEdit<'_>,
) -> Result<(), ZarrError> {
    let (source_slot, target_slot) = (edit.source, edit.target);
    if source_slot != target_slot
        && (!matches!(target_slot, MatrixSlot::Layer(_)) || matches!(source_slot, MatrixSlot::RawX))
    {
        return Err(Error::InvalidStructure(
            "a different destination must be a named layer on the primary axes",
        )
        .into());
    }
    let target = target_slot.path()?;
    if matrix.nnz() > limits.max_entries
        || matrix.layout().major_len(matrix.shape())? > limits.max_segments
    {
        return Err(Error::LimitExceeded("Zarr output entries or segments").into());
    }
    publish_copy(source, destination, |root| {
        let store = open(root)?;
        let original = open_sparse(&store, source_slot, limits)?;
        let shape = matrix.shape();
        if original.shape != shape {
            return Err(Error::ShapeMismatch {
                left: original.shape,
                right: shape,
            }
            .into());
        }
        let path = root.join(&target);
        let v3 = root.join("zarr.json").is_file();
        let replaced = path.exists();
        if replaced && !edit.overwrite {
            return Err(Error::InvalidStructure(
                "output slot already exists; choose another layer or use --overwrite-slot",
            )
            .into());
        }
        let mut attrs = if replaced {
            let group = Group::open(store.clone(), &format!("/{target}"))?;
            let existing = open_sparse(&store, target_slot, limits)?;
            if existing.shape != shape {
                return Err(Error::ShapeMismatch {
                    left: existing.shape,
                    right: shape,
                }
                .into());
            }
            for array in [&existing.data, &existing.indices, &existing.offsets] {
                if !array.attributes().is_empty() {
                    return Err(Error::InvalidStructure(
                        "sparse arrays with custom Zarr attributes cannot be replaced",
                    )
                    .into());
                }
            }
            for name in ["data", "indices", "indptr"] {
                fs::remove_dir_all(path.join(name))?;
            }
            group.attributes().clone()
        } else {
            fs::create_dir(&path)?;
            Map::new()
        };
        attrs.insert(
            "encoding-type".into(),
            json!(match matrix.layout() {
                Layout::Csr => "csr_matrix",
                Layout::Csc => "csc_matrix",
            }),
        );
        attrs.insert("encoding-version".into(), json!("0.1.0"));
        attrs.insert("shape".into(), json!([shape.rows, shape.cols]));
        if v3 {
            let metadata = path.join("zarr.json");
            let mut encoded = if metadata.is_file() {
                serde_json::from_slice(&fs::read(&metadata)?)?
            } else {
                json!({"zarr_format": 3, "node_type": "group"})
            };
            let group = encoded
                .as_object_mut()
                .ok_or(Error::InvalidStructure("invalid Zarr group metadata"))?;
            group.insert("attributes".into(), Json::Object(attrs));
            group.remove("consolidated_metadata");
            fs::write(metadata, serde_json::to_vec(&encoded)?)?;
        } else {
            if !path.join(".zgroup").is_file() {
                fs::write(path.join(".zgroup"), b"{\"zarr_format\":2}")?;
            }
            fs::write(path.join(".zattrs"), serde_json::to_vec(&attrs)?)?;
        }
        let stem = format!("/{target}");
        let data = create_array::<T>(&store, root, &format!("{stem}/data"), matrix.nnz(), v3)?;
        write_chunks(&data, matrix.data())?;
        for (name, len) in [
            ("indices", matrix.indices().len()),
            ("indptr", matrix.indptr().len()),
        ] {
            let array = create_array::<i64>(&store, root, &format!("{stem}/{name}"), len, v3)?;
            if name == "indices" {
                write_index_chunks(&array, matrix.indices())?;
            } else {
                write_index_chunks(&array, matrix.indptr())?;
            }
        }
        invalidate_consolidation(root, &path, v3)?;
        if let Some(record) = crate::anndata::encode_layer_history(edit, replaced)? {
            write_layer_history(&store, root, &record, v3)?;
        }
        Ok(())
    })
}

fn write_layer_history(
    store: &Store,
    root: &Path,
    record: &[u8],
    v3: bool,
) -> Result<(), ZarrError> {
    fn dict(store: &Store, root: &Path, group: &str, v3: bool) -> Result<(), ZarrError> {
        let path = root.join(group);
        if path.exists() {
            let group = Group::open(store.clone(), &format!("/{group}"))?;
            if group
                .attributes()
                .get("encoding-type")
                .and_then(Json::as_str)
                != Some("dict")
            {
                return Err(
                    Error::InvalidStructure("layer history requires an AnnData dict").into(),
                );
            }
        } else {
            fs::create_dir(&path)?;
            let attributes = json!({"encoding-type": "dict", "encoding-version": "0.1.0"});
            if v3 {
                fs::write(
                    path.join("zarr.json"),
                    serde_json::to_vec(
                        &json!({"zarr_format": 3, "node_type": "group", "attributes": attributes}),
                    )?,
                )?;
            } else {
                fs::write(path.join(".zgroup"), b"{\"zarr_format\":2}")?;
                fs::write(path.join(".zattrs"), serde_json::to_vec(&attributes)?)?;
            }
        }
        Ok(())
    }
    const HISTORY: &str = "uns/kira_layer_history";
    dict(store, root, "uns", v3)?;
    dict(store, root, HISTORY, v3)?;
    let directory = root.join(HISTORY);
    let mut index = 0_usize;
    let name = loop {
        let candidate = format!("record_{index}");
        if !directory.join(&candidate).exists() {
            break candidate;
        }
        index = index
            .checked_add(1)
            .ok_or(Error::Overflow("layer history index"))?;
    };
    let key = format!("/{HISTORY}/{name}");
    let mut array = create_array::<u8>(store, root, &key, record.len(), v3)?;
    let attributes: Map<String, Json> = [
        ("encoding-type".into(), json!("array")),
        ("encoding-version".into(), json!("0.2.0")),
    ]
    .into_iter()
    .collect();
    if v3 {
        *array.attributes_mut() = attributes;
        array.store_metadata()?;
    } else {
        fs::write(
            directory.join(name).join(".zattrs"),
            serde_json::to_vec(&attributes)?,
        )?;
    }
    write_chunks(&array, record)?;
    invalidate_consolidation(root, &directory, v3)
}

/// Consolidation is a derived index and must be evicted when descendants change.
fn invalidate_consolidation(root: &Path, path: &Path, v3: bool) -> Result<(), ZarrError> {
    for parent in path.ancestors().take_while(|item| item.starts_with(root)) {
        if v3 {
            let metadata = parent.join("zarr.json");
            let mut encoded: Json = serde_json::from_slice(&fs::read(&metadata)?)?;
            if encoded
                .as_object_mut()
                .and_then(|group| group.remove("consolidated_metadata"))
                .is_some()
            {
                fs::write(metadata, serde_json::to_vec(&encoded)?)?;
            }
        } else {
            let metadata = parent.join(".zmetadata");
            if metadata.exists() {
                fs::remove_file(metadata)?;
            }
        }
    }
    Ok(())
}

const WRITE_CHUNK: usize = 65_536;

fn create_array<T: ZarrValue>(
    store: &Store,
    root: &Path,
    path: &str,
    count: usize,
    v3: bool,
) -> Result<ZarrArray, ZarrError> {
    let chunk = count.clamp(1, WRITE_CHUNK);
    if v3 {
        let array = ArrayBuilder::new(
            vec![count as u64],
            vec![chunk as u64],
            T::data_type(),
            T::fill(),
        )
        .build(store.clone(), path)?;
        array.store_metadata()?;
        Ok(array)
    } else {
        let folder = root.join(path.trim_start_matches('/'));
        fs::create_dir(&folder)?;
        let metadata = json!({"zarr_format":2,"shape":[count],"chunks":[chunk],"dtype":T::NUMPY_DTYPE,
            "fill_value":null,"order":"C","compressor":null,"filters":null});
        fs::write(folder.join(".zarray"), serde_json::to_vec(&metadata)?)?;
        Ok(Array::open(store.clone(), path)?)
    }
}

fn write_chunks<T: ZarrValue>(array: &ZarrArray, data: &[T]) -> Result<(), ZarrError> {
    for (index, chunk) in data.chunks(WRITE_CHUNK).enumerate() {
        let start = (index * WRITE_CHUNK) as u64;
        array.store_array_subset_opt(
            &std::slice::from_ref(&(start..start + chunk.len() as u64)),
            chunk,
            &CodecOptions::default().with_concurrent_target(1),
        )?;
    }
    Ok(())
}

fn write_index_chunks<I: Index>(array: &ZarrArray, values: &[I]) -> Result<(), ZarrError> {
    let mut buffer = capacity(values.len().min(WRITE_CHUNK))?;
    for (index, chunk) in values.chunks(WRITE_CHUNK).enumerate() {
        buffer.clear();
        for value in chunk {
            buffer.push(
                i64::try_from(value.to_u64()).map_err(|_| Error::Overflow("Zarr signed index"))?,
            );
        }
        let start = (index * WRITE_CHUNK) as u64;
        array.store_array_subset_opt(
            &std::slice::from_ref(&(start..start + buffer.len() as u64)),
            buffer.as_slice(),
            &CodecOptions::default().with_concurrent_target(1),
        )?;
    }
    Ok(())
}

fn publish_copy(
    source: &Path,
    destination: &Path,
    update: impl FnOnce(&Path) -> Result<(), ZarrError>,
) -> Result<(), ZarrError> {
    let source = source.canonicalize()?;
    open(&source)?;
    let parent = destination
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
        .canonicalize()?;
    if parent.starts_with(&source) {
        return Err(
            Error::InvalidStructure("Zarr destination must be outside the source store").into(),
        );
    }
    let absent = || -> io::Result<()> {
        match destination.symlink_metadata() {
            Ok(_) => Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "Zarr destination already exists",
            )),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(error),
        }
    };
    absent()?;
    let stage = tempfile::tempdir_in(parent)?;
    let root = stage.path().join("store");
    copy_directory(&source, &root, 0)?;
    update(&root)?;
    absent()?;
    fs::rename(root, destination)?;
    Ok(())
}

fn copy_directory(source: &Path, destination: &Path, depth: usize) -> Result<(), ZarrError> {
    if depth > 128 {
        return Err(Error::LimitExceeded("Zarr directory depth").into());
    }
    fs::create_dir(destination)?;
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        let target = destination.join(entry.file_name());
        if kind.is_file() {
            fs::copy(entry.path(), target)?;
        } else if kind.is_dir() {
            copy_directory(&entry.path(), &target, depth + 1)?;
        } else {
            return Err(Error::InvalidStructure(
                "Zarr store requires ordinary files and directories",
            )
            .into());
        }
    }
    Ok(())
}

pub fn validate_measurements_backed(
    path: &Path,
    slot: MatrixSlot<'_>,
    limits: ZarrLimits,

    block: NonZeroUsize,
    domain: crate::MeasurementValidator,
) -> Result<(), BackedError> {
    let sparse = open_sparse(&open(path)?, slot, limits)?;
    macro_rules! sum {
        ($type:ty, $kind:ident) => {
            sparse
                .backing::<$type>()
                .validate_measurements(block, domain)
        };
    }
    dispatch_dtype!(value_dtype(&sparse.data)?, sum)
}

//! Exact-dtype, selected sparse matrix reads from AnnData H5AD files.
//!
//! Biological axis metadata remains in the H5AD source. For metadata and
//! f32 ingestion together, use the upstream `kira_scio` reader.

mod write;

pub use write::{H5adValue, copy_h5ad, write_sparse_copy, write_sparse_copy_with_edit};

use std::{fmt, io, num::NonZeroUsize, ops::Range, path::Path};

use hdf5_metno::{
    Dataset, File, Group,
    filters::Filter,
    types::{FloatSize, IntSize, TypeDescriptor, VarLenAscii, VarLenUnicode},
};

use crate::{
    Axis, BackedError, BackedSums, DType, Error, Layout, SelectionOptions, Shape, SliceOptions,
    SparseMatrix, TypedSparseMatrix,
    backed::{Backing, PreparedConcatenation, dispatch_dtype, dispatch_sum_dtype},
};

#[derive(Debug)]
pub enum H5adError {
    Io(io::Error),
    Hdf5(hdf5_metno::Error),
    Matrix(Error),
    Unsupported(&'static str),
}

impl fmt::Display for H5adError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "{error}"),
            Self::Hdf5(error) => write!(f, "{error}"),
            Self::Matrix(error) => write!(f, "{error}"),
            Self::Unsupported(reason) => write!(f, "H5AD: {reason}"),
        }
    }
}

impl std::error::Error for H5adError {}

impl From<io::Error> for H5adError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

impl From<hdf5_metno::Error> for H5adError {
    fn from(error: hdf5_metno::Error) -> Self {
        Self::Hdf5(error)
    }
}

impl From<Error> for H5adError {
    fn from(error: Error) -> Self {
        Self::Matrix(error)
    }
}

pub use crate::MatrixSlot;

pub use crate::SparseLimits as H5adLimits;

pub fn sparse_shape(
    path: &Path,
    slot: MatrixSlot<'_>,
    limits: H5adLimits,
) -> Result<Shape, H5adError> {
    Ok(inspect_sparse(path, slot, limits)?.shape)
}

#[derive(Clone, Copy, Debug)]
pub struct H5adSparseInfo {
    pub shape: Shape,
    pub layout: Layout,
    pub stored: usize,
}

pub(crate) struct SparseGroup {
    data: Dataset,
    indices: Dataset,
    offsets: Dataset,
    info: H5adSparseInfo,
}

/// Lists layer names without loading any matrix values.
pub fn layers(path: &Path) -> Result<Vec<String>, H5adError> {
    let file = File::open(path)?;
    if !file.link_exists("layers") {
        return Ok(Vec::new());
    }
    let mut layer_names = file.group("layers")?.member_names()?;
    layer_names.sort_unstable();
    Ok(layer_names)
}

/// Checks the structural metadata of a canonical sparse matrix slot.
pub fn inspect_sparse(
    path: &Path,
    slot: MatrixSlot<'_>,
    limits: H5adLimits,
) -> Result<H5adSparseInfo, H5adError> {
    Ok(open_sparse(path, slot, limits)?.info)
}

/// Reads canonical CSR/CSC data, retaining the stored value dtype,
/// explicit zeros and observations-by-variables orientation.
pub fn read_sparse(
    path: &Path,
    slot: MatrixSlot<'_>,
    limits: H5adLimits,
) -> Result<TypedSparseMatrix, H5adError> {
    let sparse = open_sparse(path, slot, limits)?;
    let shape = sparse.info.shape;
    let layout = sparse.info.layout;
    let offsets = indexes(sparse.offsets)?;
    let indices = indexes(sparse.indices)?;
    macro_rules! read {
        ($type:ty, $kind:ident) => {
            Ok(TypedSparseMatrix::$kind(SparseMatrix::new(
                shape,
                layout,
                offsets,
                indices,
                sparse.data.read_raw::<$type>()?,
            )?))
        };
    }
    dispatch_dtype!(dtype(&sparse.data)?, read)
}

fn dtype(dataset: &Dataset) -> Result<DType, H5adError> {
    Ok(match dataset.dtype()?.to_descriptor()? {
        TypeDescriptor::Boolean => DType::Bool,
        TypeDescriptor::Unsigned(IntSize::U1) => DType::U8,
        TypeDescriptor::Unsigned(IntSize::U2) => DType::U16,
        TypeDescriptor::Unsigned(IntSize::U4) => DType::U32,
        TypeDescriptor::Unsigned(IntSize::U8) => DType::U64,
        TypeDescriptor::Integer(IntSize::U1 | IntSize::U2 | IntSize::U4) => DType::I32,
        TypeDescriptor::Integer(IntSize::U8) => DType::I64,
        TypeDescriptor::Float(FloatSize::U4) => DType::F32,
        TypeDescriptor::Float(FloatSize::U8) => DType::F64,
        _ => return Err(H5adError::Unsupported("unsupported sparse value dtype")),
    })
}

/// Computes sparse sums without loading the entire H5AD slot.
pub fn sum_backed(
    path: &Path,
    slot: MatrixSlot<'_>,
    limits: H5adLimits,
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
    limits: H5adLimits,
    axis: Option<Axis>,
    execution: crate::BackedExecution,
) -> Result<(BackedSums, usize), BackedError> {
    let sparse = open_sparse(path, slot, limits)?;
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
    dispatch_dtype!(dtype(&sparse.data)?, sum)
}

/// Computes per-axis moments in bounded scans without materializing the matrix.
pub fn moments_backed(
    path: &Path,
    slot: MatrixSlot<'_>,
    limits: H5adLimits,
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
    limits: H5adLimits,
    axis: Axis,
    ddof: u64,
    execution: crate::BackedExecution,
) -> Result<Vec<crate::Moments>, BackedError> {
    let sparse = open_sparse(path, slot, limits)?;
    macro_rules! moments {
        ($type:ty, $kind:ident) => {
            sparse
                .backing::<$type>()
                .with_domain(execution.domain)
                .moments(axis, ddof, execution.block_entries, limits.max_segments)
        };
    }
    dispatch_dtype!(dtype(&sparse.data)?, moments)
}

/// Applies a backed sparse slot to a dense vector.
pub fn matvec_backed(
    path: &Path,
    slot: MatrixSlot<'_>,
    limits: H5adLimits,
    vector: &[crate::Numeric],
    block: NonZeroUsize,
) -> Result<Vec<crate::market::StreamSum>, BackedError> {
    matvec_backed_with_options(path, slot, limits, vector, block.into())
}

/// Validates each numerical block during the operation.
pub fn matvec_backed_with_options(
    path: &Path,
    slot: MatrixSlot<'_>,
    limits: H5adLimits,
    vector: &[crate::Numeric],
    execution: crate::BackedExecution,
) -> Result<Vec<crate::market::StreamSum>, BackedError> {
    let sparse = open_sparse(path, slot, limits)?;
    macro_rules! matvec {
        ($type:ty, $kind:ident) => {
            sparse
                .backing::<$type>()
                .with_domain(execution.domain)
                .matvec(vector, execution.block_entries, limits.max_segments)
        };
    }
    dispatch_dtype!(dtype(&sparse.data)?, matvec)
}

/// Streams a row-normalized matrix using two bounded scans.
pub fn normalize_backed(
    path: &Path,
    slot: MatrixSlot<'_>,
    limits: H5adLimits,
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
    limits: H5adLimits,
    writer: impl std::io::Write,
    target: (Axis, f64),
    execution: crate::BackedExecution,
    layout: Option<Layout>,
) -> Result<(), BackedError> {
    let sparse = open_sparse(path, slot, limits)?;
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
    dispatch_dtype!(dtype(&sparse.data)?, normalize)
}

/// Streams a sparse slot or its transpose to Matrix Market.
pub fn write_market_backed(
    path: &Path,
    slot: MatrixSlot<'_>,
    limits: H5adLimits,
    writer: impl std::io::Write,
    options: crate::MarketExport,
) -> Result<(), BackedError> {
    let sparse = open_sparse(path, slot, limits)?;
    macro_rules! write {
        ($type:ty, $kind:ident) => {
            sparse.backing::<$type>().write_market(writer, options)
        };
    }
    dispatch_dtype!(dtype(&sparse.data)?, write)
}

/// Reads only compressed segments intersecting a contiguous mathematical slice.
pub fn slice_backed(
    path: &Path,
    slot: MatrixSlot<'_>,
    limits: H5adLimits,
    options: SliceOptions,
) -> Result<TypedSparseMatrix, BackedError> {
    let sparse = open_sparse(path, slot, limits)?;
    let rows = options.rows.unwrap_or(0..sparse.info.shape.rows);
    let cols = options.cols.unwrap_or(0..sparse.info.shape.cols);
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
    dispatch_dtype!(dtype(&sparse.data)?, slice)
}

/// Selects mathematical coordinates while scanning only the selected compressed ranges.
pub fn select_backed(
    path: &Path,
    slot: MatrixSlot<'_>,
    limits: H5adLimits,
    options: SelectionOptions<'_>,
) -> Result<TypedSparseMatrix, BackedError> {
    let sparse = open_sparse(path, slot, limits)?;
    macro_rules! select {
        ($type:ty, $kind:ident) => {
            sparse
                .backing::<$type>()
                .select(options)
                .map(TypedSparseMatrix::$kind)
        };
    }
    dispatch_dtype!(dtype(&sparse.data)?, select)
}

/// Groups source rows by ID, retaining a capped sparse accumulator.
pub fn group_backed(
    path: &Path,
    slot: MatrixSlot<'_>,
    limits: H5adLimits,
    axis: Axis,
    groups: &[u64],
    group_count: u64,
    compute: crate::ComputeLimits,
) -> Result<TypedSparseMatrix, BackedError> {
    if groups.len() > limits.max_segments || group_count > limits.max_segments as u64 {
        return Err(Error::LimitExceeded("backed grouping axis length").into());
    }
    let sparse = open_sparse(path, slot, limits)?;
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
    dispatch_sum_dtype!(dtype(&sparse.data)?, group)
}

/// Aggregate declared integer counts without any floating-point additions.
pub fn group_counts_backed(
    path: &Path,
    slot: MatrixSlot<'_>,
    limits: H5adLimits,
    axis: Axis,
    groups: &[u64],
    group_count: u64,
    compute: crate::ComputeLimits,
) -> Result<TypedSparseMatrix, BackedError> {
    if groups.len() > limits.max_segments || group_count > limits.max_segments as u64 {
        return Err(Error::LimitExceeded("backed grouping axis length").into());
    }
    let sparse = open_sparse(path, slot, limits)?;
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
    dispatch_sum_dtype!(dtype(&sparse.data)?, group)
}

/// Applies a backed sparse slot to a dense row-major panel.
pub fn spmm_backed(
    path: &Path,
    slot: MatrixSlot<'_>,
    limits: H5adLimits,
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
    limits: H5adLimits,
    right: &[f64],
    columns: usize,
    max_output_entries: usize,
    execution: crate::BackedExecution,
) -> Result<(Vec<f64>, usize), BackedError> {
    let sparse = open_sparse(path, slot, limits)?;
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
    dispatch_dtype!(dtype(&sparse.data)?, multiply)
}

/// Streams two same-dtype sparse slots into a joined Matrix Market matrix.
/// Coverage from a missing-fill join must be persisted by the caller.
pub fn concatenate_backed(
    left: (&Path, MatrixSlot<'_>),
    right: (&Path, MatrixSlot<'_>),
    limits: H5adLimits,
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
    limits: H5adLimits,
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
    limits: H5adLimits,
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
    let left = open_sparse(left.0, left.1, limits)?;
    let right = open_sparse(right.0, right.1, limits)?;
    let kind = dtype(&left.data)?;
    if kind != dtype(&right.data)? {
        return Err(
            Error::InvalidStructure("backed concatenation requires matching dtypes").into(),
        );
    }
    let (mut axes, alignment) = crate::ConcatenationAxes::new(
        stacked,
        shared,
        [left.info.shape, right.info.shape],
        options,
        limits.max_segments,
    )?;
    let schema = [0, 1].map(|side| {
        crate::anndata::slot_measurement(
            source_paths[side],
            crate::anndata::AnnDataFormat::H5ad,
            source_slots[side],
        )
    });
    let [left_schema, right_schema] = schema;
    axes.measurement = options.measurement.verify(
        &axes,
        [left.info.shape.cols, right.info.shape.cols],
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
                    Ok(axis_keys(
                        source,
                        MatrixSlot::X,
                        options.axis,
                        Some("kira_source"),
                        limits.max_segments,
                    )?)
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
    pub(crate) fn backing<T: H5adValue>(&self) -> Backing<'_, T> {
        Backing {
            shape: self.info.shape,
            layout: self.info.layout,
            stored: self.info.stored,
            offsets: Box::new(|range| Ok(index_range(&self.offsets, range)?)),
            indices: Box::new(|range| Ok(index_range(&self.indices, range)?)),
            values: Box::new(|range| Ok(read_vector(&self.data, range)?)),
        }
    }
}

fn read_vector<T: hdf5_metno::H5Type>(
    dataset: &Dataset,
    range: Range<usize>,
) -> Result<Vec<T>, H5adError> {
    Ok(dataset
        .read_slice_1d::<T, _>(range)?
        .into_raw_vec_and_offset()
        .0)
}

fn index_range(dataset: &Dataset, range: Range<usize>) -> Result<Vec<u64>, H5adError> {
    match dtype(dataset)? {
        DType::I32 | DType::I64 => read_vector::<i64>(dataset, range)?
            .into_iter()
            .map(nonnegative)
            .collect(),
        DType::U32 | DType::U64 => read_vector(dataset, range),
        _ => Err(H5adError::Unsupported(
            "sparse offsets and indexes require 32-bit or 64-bit integers",
        )),
    }
}

fn open_sparse(
    path: &Path,
    slot: MatrixSlot<'_>,
    limits: H5adLimits,
) -> Result<SparseGroup, H5adError> {
    let file = File::open(path)?;
    let name = slot.path()?;
    if !file.link_exists(&name) {
        return Err(H5adError::Unsupported("selected matrix slot is absent"));
    }
    let group = file.group(&name).map_err(|_| {
        H5adError::Unsupported(
            "selected slot must be a CSR/CSC group; use scio-f32 for a supported dense encoding",
        )
    })?;
    sparse_group(group, limits)
}

fn sparse_group(group: Group, limits: H5adLimits) -> Result<SparseGroup, H5adError> {
    let layout = crate::anndata_layout(&string_attribute(&group, "encoding-type")?).ok_or(
        H5adError::Unsupported("expected CSR or CSC matrix encoding"),
    )?;
    if string_attribute(&group, "encoding-version")? != "0.1.0" {
        return Err(H5adError::Unsupported(
            "unsupported sparse matrix encoding version",
        ));
    }
    let shape_attr = group.attr("shape")?;
    if shape_attr.shape() != [2] {
        return Err(H5adError::Unsupported("expected two shape dimensions"));
    }
    let dims = match shape_attr.dtype()?.to_descriptor()? {
        TypeDescriptor::Integer(IntSize::U4 | IntSize::U8) => shape_attr
            .read_raw::<i64>()?
            .into_iter()
            .map(nonnegative)
            .collect::<Result<Vec<_>, _>>()?,
        TypeDescriptor::Unsigned(IntSize::U4 | IntSize::U8) => shape_attr.read_raw::<u64>()?,
        _ => {
            return Err(H5adError::Unsupported(
                "shape dimensions require 32-bit or 64-bit integers",
            ));
        }
    };
    let shape = Shape::new(dims[0], dims[1]);
    let major = layout.major_len(shape)?;
    if major > limits.max_segments {
        return Err(Error::LimitExceeded("H5AD compressed segments").into());
    }
    let max_offsets = major
        .checked_add(1)
        .ok_or(Error::Overflow("H5AD offset count"))?;
    let data = group.dataset("data")?;
    let indices = group.dataset("indices")?;
    let offsets = group.dataset("indptr")?;
    let stored = vector_len(&data, limits.max_entries)?;
    if vector_len(&indices, limits.max_entries)? != stored
        || vector_len(&offsets, max_offsets)? != max_offsets
    {
        return Err(H5adError::Unsupported("inconsistent sparse array lengths"));
    }
    Ok(SparseGroup {
        data,
        indices,
        offsets,
        info: H5adSparseInfo {
            shape,
            layout,
            stored,
        },
    })
}

fn string_attribute(group: &Group, name: &str) -> Result<String, H5adError> {
    let attribute = group.attr(name)?;
    if !attribute.shape().is_empty() {
        return Err(H5adError::Unsupported(
            "expected a scalar encoding attribute",
        ));
    }
    match attribute.dtype()?.to_descriptor()? {
        TypeDescriptor::VarLenAscii => {
            Ok(attribute.read_scalar::<VarLenAscii>()?.as_str().to_owned())
        }
        TypeDescriptor::VarLenUnicode => Ok(attribute
            .read_scalar::<VarLenUnicode>()?
            .as_str()
            .to_owned()),
        _ => Err(H5adError::Unsupported(
            "expected a string encoding attribute",
        )),
    }
}

fn vector_len(dataset: &Dataset, limit: usize) -> Result<usize, H5adError> {
    if dataset.filters().iter().any(|filter| {
        !matches!(
            filter,
            Filter::Deflate(_) | Filter::Shuffle | Filter::Fletcher32
        )
    }) {
        return Err(H5adError::Unsupported(
            "supported sparse filters are DEFLATE, shuffle and Fletcher32",
        ));
    }
    let shape = dataset.shape();
    let [len] = shape.as_slice() else {
        return Err(H5adError::Unsupported(
            "expected one-dimensional sparse dataset",
        ));
    };
    if *len > limit
        || dataset
            .chunk()
            .is_some_and(|dims| dims.first().is_some_and(|&width| width > limit.max(1024)))
    {
        return Err(Error::LimitExceeded("H5AD sparse array or chunk length").into());
    }
    Ok(*len)
}

fn nonnegative(value: i64) -> Result<u64, H5adError> {
    u64::try_from(value).map_err(|_| H5adError::Unsupported("negative sparse index or dimension"))
}

fn indexes(dataset: Dataset) -> Result<Vec<u64>, H5adError> {
    match dataset.dtype()?.to_descriptor()? {
        TypeDescriptor::Integer(IntSize::U4 | IntSize::U8) => Ok(dataset
            .read_raw::<i64>()?
            .into_iter()
            .map(nonnegative)
            .collect::<Result<_, _>>()?),
        TypeDescriptor::Unsigned(IntSize::U4 | IntSize::U8) => Ok(dataset.read_raw::<u64>()?),
        _ => Err(H5adError::Unsupported(
            "sparse offsets and indexes require 32-bit or 64-bit integers",
        )),
    }
}

pub(crate) fn history_location(path: &Path) -> Result<(bool, bool), H5adError> {
    let file = File::open(path)?;
    if !file.link_exists("uns") {
        return Ok((false, false));
    }
    let uns = file.group("uns")?;
    let indexed = uns
        .attr_names()?
        .iter()
        .any(|name| name == "encoding-version")
        && string_attribute(&uns, "encoding-version")? == "0.2.0";
    Ok((indexed, uns.link_exists("kira_layer_history")))
}

/// Reports whether this joined dataset declares a missing-fill coverage mask.
pub fn has_missing_coverage(path: &Path) -> Result<bool, H5adError> {
    Ok(missing_coverage(path)?.is_some())
}

fn missing_coverage(
    path: &Path,
) -> Result<Option<crate::anndata::coverage::CompactCoverage>, H5adError> {
    let file = File::open(path)?;
    if !file.link_exists("uns") {
        return Ok(None);
    }
    let uns = file.group("uns")?;
    let indexed = uns
        .attr_names()?
        .iter()
        .any(|name| name == "encoding-version")
        && string_attribute(&uns, "encoding-version")? == "0.2.0";
    if !indexed && !uns.link_exists("kira_concat") {
        return Ok(None);
    }
    crate::anndata::coverage::read_missing(path, crate::anndata::AnnDataFormat::H5ad, indexed)
        .map_err(|error| H5adError::Io(io::Error::new(io::ErrorKind::InvalidData, error)))
}

/// Reads the selected AnnData observation or feature index. Feature labels
/// for `raw/X` come from `raw/var`. Text index order and duplicates are preserved.
pub fn axis_labels(
    path: &Path,
    slot: MatrixSlot<'_>,
    axis: crate::Axis,
    limit: usize,
) -> Result<Vec<String>, H5adError> {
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
) -> Result<Vec<String>, H5adError> {
    let file = File::open(path)?;
    let name = match axis {
        Axis::Rows => "obs",
        Axis::Columns => slot.var_path(),
    };
    let group = file.group(name)?;
    let key = match key {
        Some(name) => name.to_owned(),
        None => string_attribute(&group, "_index")?,
    };
    crate::alignment::validate_key_name(&key)?;
    read_text_key(&group, &key, limit, true)
}

/// Read the sample component of a composite observation identity when present.
pub fn observation_samples(path: &Path, limit: usize) -> Result<Option<Vec<String>>, H5adError> {
    let file = File::open(path)?;
    if !file.link_exists("obs") || !file.group("obs")?.link_exists("sample_id") {
        return Ok(None);
    }
    axis_keys(path, MatrixSlot::X, Axis::Rows, Some("sample_id"), limit).map(Some)
}

/// Reads modality labels for the variable axis belonging to the selected slot.
pub fn feature_types(
    path: &Path,
    slot: MatrixSlot<'_>,
    limit: usize,
) -> Result<Option<Vec<String>>, H5adError> {
    variable_field(path, slot, limit, &["feature_types", "feature_type"])
}

/// Read equivalent variable metadata aliases and reject contradictory fields.
pub fn variable_field(
    path: &Path,
    slot: MatrixSlot<'_>,
    limit: usize,
    names: &[&str],
) -> Result<Option<Vec<String>>, H5adError> {
    for name in names {
        crate::alignment::validate_key_name(name)?;
    }

    let file = File::open(path)?;
    let var_path = slot.var_path();
    if !file.link_exists(var_path) {
        return Ok(None);
    }
    let group = file.group(var_path)?;
    let mut result = None;
    for &name in names {
        if group.link_exists(name) {
            let release_numbers = if matches!(name, "annotation_release" | "annotation_version")
                && group.loc_info_by_name(name)?.loc_type == hdf5_metno::LocationType::Dataset
            {
                let dataset = group.dataset(name)?;
                vector_len(&dataset, limit)?;
                match dataset.dtype()?.to_descriptor()? {
                    TypeDescriptor::Integer(_) => Some(
                        dataset
                            .read_raw::<i64>()?
                            .into_iter()
                            .map(|n| n.to_string())
                            .collect(),
                    ),
                    TypeDescriptor::Unsigned(_) => Some(
                        dataset
                            .read_raw::<u64>()?
                            .into_iter()
                            .map(|n| n.to_string())
                            .collect(),
                    ),
                    _ => None,
                }
            } else {
                None
            };
            let types = match release_numbers {
                Some(labels) => labels,
                None => read_text_key(&group, name, limit, true)?,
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
    group: &Group,
    key: &str,
    limit: usize,
    allow_categorical: bool,
) -> Result<Vec<String>, H5adError> {
    let dataset = if group.loc_info_by_name(key)?.loc_type == hdf5_metno::LocationType::Group {
        let field = group.group(key)?;
        match string_attribute(&field, "encoding-type")?.as_str() {
            "nullable-string-array" => {
                let values = field.dataset("values")?;
                let mask = field.dataset("mask")?;
                if vector_len(&values, limit)? != vector_len(&mask, limit)?
                    || mask.read_raw::<bool>()?.contains(&true)
                {
                    return Err(H5adError::Unsupported(
                        "missing or misaligned AnnData axis key",
                    ));
                }
                values
            }
            "categorical" if allow_categorical => {
                let categories = read_text_key(&field, "categories", limit, false)?;
                let codes = field.dataset("codes")?;
                vector_len(&codes, limit)?;
                if !matches!(codes.dtype()?.to_descriptor()?, TypeDescriptor::Integer(_)) {
                    return Err(H5adError::Unsupported(
                        "expected signed categorical axis codes",
                    ));
                }
                return Ok(crate::alignment::decode_key_categories(
                    &categories,
                    codes.read_raw::<i64>()?,
                )?);
            }
            _ => {
                return Err(H5adError::Unsupported(
                    "unsupported AnnData axis key encoding",
                ));
            }
        }
    } else {
        group.dataset(key)?
    };
    vector_len(&dataset, limit)?;
    let labels = match dataset.dtype()?.to_descriptor()? {
        TypeDescriptor::VarLenAscii => dataset
            .read_raw::<VarLenAscii>()?
            .iter()
            .map(|label| label.as_str().to_owned())
            .collect(),
        TypeDescriptor::VarLenUnicode => dataset
            .read_raw::<VarLenUnicode>()?
            .iter()
            .map(|label| label.as_str().to_owned())
            .collect(),
        _ => {
            return Err(H5adError::Unsupported(
                "expected a variable-length text axis key",
            ));
        }
    };
    Ok(labels)
}

pub fn validate_measurements_backed(
    path: &Path,
    slot: MatrixSlot<'_>,
    limits: H5adLimits,

    block: NonZeroUsize,
    domain: crate::MeasurementValidator,
) -> Result<(), BackedError> {
    let sparse = open_sparse(path, slot, limits)?;
    macro_rules! sum {
        ($type:ty, $kind:ident) => {
            sparse
                .backing::<$type>()
                .validate_measurements(block, domain)
        };
    }
    dispatch_dtype!(dtype(&sparse.data)?, sum)
}

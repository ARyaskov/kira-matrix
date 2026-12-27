//! Result encoding and atomic publication.
use super::*;
pub(super) fn save<T: CliValue, I: kira_matrix::Index>(
    output: &Output,
    matrix: SparseView<'_, T, I>,
    max_segments: usize,
) -> CliResult {
    save_with_transform(output, matrix, max_segments, None)
}

pub(super) fn save_derived<T: CliValue, I: kira_matrix::Index>(
    output: &Output,
    matrix: SparseView<'_, T, I>,
    cli: &Cli,
    operation: &'static str,
    parameters: &str,
) -> CliResult {
    let state = plan::effective_state(cli).map(Scale::label);
    save_with_transform(
        output,
        matrix,
        cli.max_segments,
        Some(kira_matrix::LayerTransform {
            operation,
            parameters,
            source_state: state
                .as_deref()
                .or(output.source.slot_state.get().map(String::as_str)),
            source_unit: cli
                .measurement_unit
                .or(output.source.source_unit.get().copied())
                .map(plan::unit_name),
        }),
    )
}

fn save_with_transform<T: CliValue, I: kira_matrix::Index>(
    output: &Output,
    matrix: SparseView<'_, T, I>,
    max_segments: usize,
    transform: Option<kira_matrix::LayerTransform<'_>>,
) -> CliResult {
    let extension = output.output.extension().and_then(|ext| ext.to_str());
    #[cfg(feature = "hdf5")]
    if extension == Some("h5ad") {
        return save_h5ad(output, matrix, max_segments, transform);
    }
    #[cfg(feature = "zarr")]
    if extension == Some("zarr") {
        return save_zarr(output, matrix, max_segments, transform);
    }
    let _ = transform;
    let npz = match extension {
        Some("mtx") => false,
        Some("npz") if cfg!(feature = "npz") => true,
        Some("npz") => return Err("SciPy NPZ output requires the npz build feature".into()),
        _ => return Err("output path must have a supported .mtx or .npz extension".into()),
    };
    let layout = output
        .storage
        .and_then(Storage::layout)
        .unwrap_or(matrix.layout());
    atomic_output(&output.output, |writer| {
        if layout == matrix.layout() {
            write_sparse(writer, matrix, npz, output.storage)?;
        } else {
            check_axis_length(
                matrix.shape(),
                if layout == Layout::Csr {
                    Direction::Rows
                } else {
                    Direction::Columns
                },
                max_segments,
            )?;
            write_sparse(
                writer,
                matrix.to_layout::<u64, u64>(layout)?.view(),
                npz,
                output.storage,
            )?;
        }
        Ok(())
    })
}

#[cfg(any(feature = "hdf5", feature = "zarr"))]
pub(super) fn anndata_slot(name: Option<&str>) -> kira_matrix::MatrixSlot<'_> {
    use kira_matrix::MatrixSlot;
    match name {
        None | Some("X") => MatrixSlot::X,
        Some("raw/X") => MatrixSlot::RawX,
        Some(layer) => MatrixSlot::Layer(layer),
    }
}

#[cfg(any(feature = "hdf5", feature = "zarr"))]
fn save_anndata<T: CliValue, I: kira_matrix::Index>(
    output: &Output,
    matrix: SparseView<'_, T, I>,
    max_segments: usize,
    transform: Option<kira_matrix::LayerTransform<'_>>,
    write: impl FnOnce(
        SparseView<'_, T, u64>,
        kira_matrix::SparseLimits,
        kira_matrix::SparseEdit<'_>,
    ) -> CliResult,
    write_input: impl FnOnce(
        SparseView<'_, T, I>,
        kira_matrix::SparseLimits,
        kira_matrix::SparseEdit<'_>,
    ) -> CliResult,
) -> CliResult {
    use kira_matrix::{MatrixSlot, SparseEdit, SparseLimits};
    let source = anndata_slot(output.source.layer.as_deref());
    let derived = transform.map(|transform| {
        if transform.operation == "normalize" {
            "kira_normalized".to_owned()
        } else {
            format!("kira_{}", transform.operation)
        }
    });
    let target = if let Some(layer) = output.output_layer.as_deref() {
        MatrixSlot::Layer(layer)
    } else if let Some(layer) = derived.as_deref().filter(|_| !output.overwrite_slot) {
        if source == MatrixSlot::RawX {
            return Err(
                "raw/X has independent variables; use --overwrite-slot or export a separate matrix"
                    .into(),
            );
        }
        MatrixSlot::Layer(layer)
    } else {
        source
    };
    let transform = transform.or_else(|| {
        (source != target).then(|| kira_matrix::LayerTransform {
            operation: "copy",
            parameters: "",
            source_state: output.source.slot_state.get().map(String::as_str),
            source_unit: output
                .source
                .source_unit
                .get()
                .copied()
                .map(plan::unit_name),
        })
    });
    let edit = SparseEdit {
        source,
        target,
        overwrite: output.overwrite_slot
            || (source == target && transform.is_none() && output.output_layer.is_none()),
        transform,
    };
    let layout = output
        .storage
        .and_then(Storage::layout)
        .unwrap_or(matrix.layout());
    let limits = SparseLimits {
        max_entries: usize::MAX,
        max_segments,
    };
    if layout == matrix.layout() {
        write_input(matrix, limits, edit)
    } else {
        let axis = if layout == Layout::Csr {
            Direction::Rows
        } else {
            Direction::Columns
        };
        check_axis_length(matrix.shape(), axis, max_segments)?;
        let converted = matrix.to_layout::<u64, u64>(layout)?;
        write(converted.view(), limits, edit)
    }
}

#[cfg(feature = "hdf5")]
fn save_h5ad<T: CliValue, I: kira_matrix::Index>(
    output: &Output,
    matrix: SparseView<'_, T, I>,
    max_segments: usize,
    transform: Option<kira_matrix::LayerTransform<'_>>,
) -> CliResult {
    use kira_matrix::h5ad::write_sparse_copy_with_edit;
    save_anndata(
        output,
        matrix,
        max_segments,
        transform,
        |matrix, limits, edit| {
            Ok(write_sparse_copy_with_edit(
                &output.source.input,
                &output.output,
                matrix,
                limits,
                edit,
            )?)
        },
        |matrix, limits, edit| {
            Ok(write_sparse_copy_with_edit(
                &output.source.input,
                &output.output,
                matrix,
                limits,
                edit,
            )?)
        },
    )
}

#[cfg(feature = "zarr")]
fn save_zarr<T: CliValue, I: kira_matrix::Index>(
    output: &Output,
    matrix: SparseView<'_, T, I>,
    max_segments: usize,
    transform: Option<kira_matrix::LayerTransform<'_>>,
) -> CliResult {
    use kira_matrix::zarr::write_sparse_copy_with_edit;
    save_anndata(
        output,
        matrix,
        max_segments,
        transform,
        |matrix, limits, edit| {
            write_sparse_copy_with_edit(&output.source.input, &output.output, matrix, limits, edit)
                .map_err(zarr_error)
        },
        |matrix, limits, edit| {
            write_sparse_copy_with_edit(&output.source.input, &output.output, matrix, limits, edit)
                .map_err(zarr_error)
        },
    )
}

#[cfg(feature = "zarr")]
pub(super) fn zarr_error(error: kira_matrix::zarr::ZarrError) -> Box<dyn Error> {
    error
}

pub(super) fn atomic_output(
    path: &Path,
    write_output: impl FnOnce(&mut BufWriter<&mut File>) -> CliResult,
) -> CliResult {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut file = tempfile::NamedTempFile::new_in(parent)?;
    {
        let mut writer = BufWriter::new(file.as_file_mut());
        write_output(&mut writer)?;
        writer.flush()?;
    }
    file.as_file().sync_all()?;
    file.persist(path)?;
    Ok(())
}

fn write_sparse<T: CliValue, I: kira_matrix::Index>(
    writer: &mut (impl Write + io::Seek),
    matrix: SparseView<'_, T, I>,
    npz: bool,
    storage: Option<Storage>,
) -> CliResult {
    #[cfg(feature = "npz")]
    if npz {
        use kira_matrix::npz::{NpzStorage, write_npz};
        let format = match (storage, matrix.layout()) {
            (Some(Storage::Coo), _) => NpzStorage::Coo,
            (_, Layout::Csr) => NpzStorage::Csr,
            (_, Layout::Csc) => NpzStorage::Csc,
        };
        write_npz(writer, matrix, format)?;
        return Ok(());
    }
    #[cfg(not(feature = "npz"))]
    let _ = (npz, storage);
    write_matrix_market(writer, matrix)?;
    Ok(())
}

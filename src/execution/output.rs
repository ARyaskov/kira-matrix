//! Result encoding and atomic publication.
use super::*;
pub(super) fn save<T: CliValue, I: kira_matrix::Index>(
    output: &Output,
    matrix: SparseView<'_, T, I>,
    max_segments: usize,
) -> CliResult {
    let extension = output.output.extension().and_then(|ext| ext.to_str());
    #[cfg(feature = "hdf5")]
    if extension == Some("h5ad") {
        return save_h5ad(output, matrix, max_segments);
    }
    #[cfg(feature = "zarr")]
    if extension == Some("zarr") {
        return save_zarr(output, matrix, max_segments);
    }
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

#[cfg(feature = "hdf5")]
fn save_h5ad<T: CliValue, I: kira_matrix::Index>(
    output: &Output,
    matrix: SparseView<'_, T, I>,
    max_segments: usize,
) -> CliResult {
    use kira_matrix::h5ad::{H5adLimits, MatrixSlot, write_sparse_copy};
    let source = anndata_slot(output.source.layer.as_deref());
    let target = output
        .output_layer
        .as_deref()
        .map_or(source, MatrixSlot::Layer);
    let layout = output
        .storage
        .and_then(Storage::layout)
        .unwrap_or(matrix.layout());
    let limits = H5adLimits {
        max_entries: usize::MAX,
        max_segments,
    };
    if layout == matrix.layout() {
        write_sparse_copy(
            &output.source.input,
            &output.output,
            source,
            target,
            matrix,
            limits,
        )?;
    } else {
        let axis = if layout == Layout::Csr {
            Direction::Rows
        } else {
            Direction::Columns
        };
        check_axis_length(matrix.shape(), axis, max_segments)?;
        let converted = matrix.to_layout::<u64, u64>(layout)?;
        write_sparse_copy(
            &output.source.input,
            &output.output,
            source,
            target,
            converted.view(),
            limits,
        )?;
    }
    Ok(())
}

#[cfg(feature = "zarr")]
fn save_zarr<T: CliValue, I: kira_matrix::Index>(
    output: &Output,
    matrix: SparseView<'_, T, I>,
    max_segments: usize,
) -> CliResult {
    use kira_matrix::{
        MatrixSlot,
        zarr::{ZarrLimits, write_sparse_copy},
    };
    let source = anndata_slot(output.source.layer.as_deref());
    let target = output
        .output_layer
        .as_deref()
        .map_or(source, MatrixSlot::Layer);
    let layout = output
        .storage
        .and_then(Storage::layout)
        .unwrap_or(matrix.layout());
    let limits = ZarrLimits {
        max_entries: usize::MAX,
        max_segments,
    };
    if layout == matrix.layout() {
        write_sparse_copy(
            &output.source.input,
            &output.output,
            source,
            target,
            matrix,
            limits,
        )
        .map_err(zarr_error)?;
    } else {
        let axis = if layout == Layout::Csr {
            Direction::Rows
        } else {
            Direction::Columns
        };
        check_axis_length(matrix.shape(), axis, max_segments)?;
        let converted = matrix.to_layout::<u64, u64>(layout)?;
        write_sparse_copy(
            &output.source.input,
            &output.output,
            source,
            target,
            converted.view(),
            limits,
        )
        .map_err(zarr_error)?;
    }
    Ok(())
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

//! Biological commands must resolve mixed native AnnData feature types explicitly.

use super::*;

pub(super) fn validate(cli: &Cli, format: InputFormat) -> CliResult {
    let input = cli.command.input();
    if !matches!(format, InputFormat::H5ad | InputFormat::Zarr) {
        return Ok(());
    }
    if let Some(requested) = input.feature_type.as_deref()
        && requested != "all"
    {
        return Err(match format {
            InputFormat::H5ad => "feature type selection requires an explicit scio input format for H5AD",
            _ => "feature type selection is unavailable for native Zarr; select the desired features before analysis",
        }.into());
    }
    if !cli.command.needs_observations() {
        return Ok(());
    }
    let slot = anndata_slot(input.layer.as_deref());
    let limits = kira_matrix::SparseLimits {
        max_entries: usize::MAX,
        max_segments: cli.max_segments,
    };
    macro_rules! read_types {
        ($backend:ident, $map:path) => {{
            use kira_matrix::$backend::{feature_types, sparse_shape};
            let Some(types) =
                feature_types(&input.input, slot, limits.max_segments).map_err($map)?
            else {
                return Ok(());
            };
            let shape = sparse_shape(&input.input, slot, limits).map_err($map)?;
            (types, shape.cols)
        }};
    }
    let (types, columns) = match format {
        #[cfg(feature = "hdf5")]
        InputFormat::H5ad => read_types!(h5ad, Box::new),
        #[cfg(feature = "zarr")]
        InputFormat::Zarr => read_types!(zarr, zarr_error),
        _ => return Ok(()),
    };
    if types.len() as u64 != columns || types.iter().any(|name| name.trim().is_empty()) {
        return Err(
            "AnnData feature types must be nonempty and match the selected variable axis".into(),
        );
    }
    if input.feature_type.is_none()
        && types
            .first()
            .is_some_and(|first| types.iter().any(|name| name != first))
    {
        return Err("mixed AnnData modalities require --feature-type all or selection of a single modality before analysis".into());
    }
    Ok(())
}

//! Numerical command execution independent of input format.
use super::*;
pub(super) fn execute<T, I>(
    cli: &Cli,
    matrix: SparseView<'_, T, I>,
    orientation: Orientation,
    stdout: &mut impl Write,
) -> CliResult
where
    T: ExactCast + CliValue + Sync,
    T::Sum: Arithmetic + ExactCast + CliValue + Value<Sum = T::Sum> + std::str::FromStr,
    I: kira_matrix::Index + Sync,
    T::Sum: Send + Sync,
{
    execute_with_bundle(cli, matrix, orientation, stdout, None)
}

pub(super) fn execute_with_bundle<T, I>(
    cli: &Cli,
    matrix: SparseView<'_, T, I>,
    orientation: Orientation,
    stdout: &mut impl Write,
    bundle: BundleContext<'_>,
) -> CliResult
where
    T: ExactCast + CliValue + Sync,
    T::Sum: Arithmetic + ExactCast + CliValue + Value<Sum = T::Sum> + std::str::FromStr,
    I: kira_matrix::Index + Sync,
    T::Sum: Send + Sync,
{
    if matrix.nnz() > cli.max_entries {
        return Err("eager input exceeds --max-entries".into());
    }
    validate_values(cli, matrix.data())?;
    let shape = matrix.shape();
    let observations = plan::observations(cli, orientation);
    identity::resolve(cli, shape, observations)?;
    match &cli.command {
        Command::Inspect(_) => {
            let mathematical = matrix.count_nonzero();
            let cells = (shape.rows as u128) * (shape.cols as u128);
            let density = if cells == 0 {
                0.0
            } else {
                mathematical as f64 / cells as f64
            };
            let bytes = matrix.data().len() as u128 * std::mem::size_of::<T>() as u128
                + matrix.indices().len() as u128 * std::mem::size_of::<I>() as u128
                + matrix.indptr().len() as u128 * std::mem::size_of::<u64>() as u128;
            writeln!(stdout, "rows\t{}", shape.rows)?;
            writeln!(stdout, "columns\t{}", shape.cols)?;
            writeln!(stdout, "orientation\t{orientation}")?;
            writeln!(
                stdout,
                "observations\t{}",
                match (cli.observations, orientation.observations()) {
                    (None, None) => "unspecified",
                    _ if matches!(observations, Direction::Columns) => "columns",
                    _ => "rows",
                }
            )?;
            writeln!(stdout, "layout\t{:?}", matrix.layout())?;
            writeln!(stdout, "dtype\t{:?}", T::DTYPE)?;
            writeln!(stdout, "index_bits\t{}", std::mem::size_of::<I>() * 8)?;
            writeln!(stdout, "offset_bits\t64")?;
            writeln!(stdout, "nnz\t{}", matrix.nnz())?;
            writeln!(stdout, "count_nonzero\t{mathematical}")?;
            writeln!(stdout, "density\t{density}")?;
            writeln!(stdout, "buffer_bytes\t{bytes}")?;
        }
        Command::Shape(_) => writeln!(stdout, "{}\t{}", shape.rows, shape.cols)?,
        Command::Validate(_) => writeln!(stdout, "valid")?,
        Command::Layers(_) | Command::Obs(_) | Command::Var(_) => {
            return Err("layers requires AnnData H5AD input".into());
        }
        Command::Convert(output)
        | Command::Canonicalize { output, .. }
        | Command::SelectLayer(output) => save(output, matrix, cli.max_segments)?,
        Command::Cast { output, dtype } => {
            macro_rules! cast {
                ($kind:ty) => {
                    save(output, matrix.cast::<$kind>()?.view(), cli.max_segments)?
                };
            }
            match dtype {
                TargetDtype::Bool => cast!(bool),
                TargetDtype::U8 => cast!(u8),
                TargetDtype::U16 => cast!(u16),
                TargetDtype::U32 => cast!(u32),
                TargetDtype::U64 => cast!(u64),
                TargetDtype::I32 => cast!(i32),
                TargetDtype::I64 => cast!(i64),
                TargetDtype::F32 => cast!(f32),
                TargetDtype::F64 => cast!(f64),
            }
        }
        Command::Scale { output, factor } => save_derived(
            output,
            matrix.scale(*factor)?.view(),
            cli,
            "scale",
            &format!("factor={factor}"),
        )?,
        Command::Clip { output, min, max } => save_derived(
            output,
            matrix.clip(*min, *max)?.view(),
            cli,
            "clip",
            &format!("min={min}; max={max}"),
        )?,
        Command::Run { output, operations } => {
            let plan = kira_matrix::TransformPlan::new(operations.clone())?;
            save_derived(
                output,
                plan.execute(matrix)?.view(),
                cli,
                "transform",
                &format!("{:?}", plan.operations()),
            )?;
        }
        Command::Explain { operations, .. } => {
            let plan = kira_matrix::TransformPlan::new(operations.clone())?;
            writeln!(stdout, "value_passes\t1")?;
            writeln!(stdout, "output_dtype\tf64")?;
            writeln!(stdout, "stored_entries\t{}", matrix.nnz())?;
            for operation in plan.operations() {
                writeln!(stdout, "transform\t{operation:?}")?;
            }
        }
        Command::Transpose(output) => save(output, matrix.transpose(), cli.max_segments)?,
        Command::Slice { output, rows, cols } => {
            let slice = matrix.slice(
                rows.clone().unwrap_or(0..shape.rows),
                cols.clone().unwrap_or(0..shape.cols),
            )?;
            save(output, slice.view(), cli.max_segments)?;
        }
        Command::Select { output, rows, cols } => save(
            output,
            matrix.select(rows, cols, cli.max_entries)?.view(),
            cli.max_segments,
        )?,
        Command::EliminateZeros(output) => {
            save(output, matrix.eliminate_zeros()?.view(), cli.max_segments)?
        }
        Command::Binarize(output) => save_derived(
            output,
            matrix
                .map_zero_preserving(|v| Ok(!v.is_zero()))?
                .view()
                .eliminate_zeros()?
                .view(),
            cli,
            "binarize",
            "",
        )?,
        Command::Sum(reduction) => {
            if let Some(axis) = reduction.axis {
                check_axis_length(shape, axis, cli.max_segments)?;
                for sum in matrix.sums_wide_parallel_with_config(axis.into(), parallelism(cli))? {
                    writeln!(stdout, "{sum}")?;
                }
            } else {
                writeln!(stdout, "{}", matrix.sum_wide()?)?;
            }
        }
        Command::Nnz(_) => writeln!(stdout, "{}", matrix.nnz())?,
        Command::CountNonzero(_) => writeln!(stdout, "{}", matrix.count_nonzero())?,
        Command::Stats { axis, ddof, .. } => {
            check_axis_length(shape, *axis, cli.max_segments)?;
            write_stats(stdout, matrix.moments((*axis).into(), *ddof)?)?;
        }

        Command::Mean(query)
        | Command::Variance(query)
        | Command::Std(query)
        | Command::Min(query)
        | Command::Max(query) => {
            check_axis_length(shape, query.axis, cli.max_segments)?;
            for item in matrix.moments(query.axis.into(), query.ddof)? {
                let value = match cli.command {
                    Command::Mean(_) => item.mean,
                    Command::Variance(_) => item.variance,
                    Command::Std(_) => item.variance.map(f64::sqrt),
                    Command::Min(_) => item.min,
                    _ => item.max,
                };
                write_optional_value(stdout, value)?;
            }
        }
        Command::Median(query) | Command::Quantile { query, .. } => {
            let q = match cli.command {
                Command::Quantile { q, .. } => q,
                _ => 0.5,
            };
            check_axis_length(shape, query.axis, cli.max_segments)?;
            for value in matrix.quantile(query.axis.into(), q)? {
                write_optional_value(stdout, value)?;
            }
        }
        Command::Normalize { output, target_sum } => {
            check_axis_length(shape, observations, cli.max_segments)?;
            save_derived(
                output,
                matrix
                    .normalize_on_axis(observations.into(), *target_sum)?
                    .view(),
                cli,
                "normalize",
                &format!(
                    "target_sum={target_sum}; observations={}",
                    observation_axis_name(observations)
                ),
            )?;
        }
        Command::Tfidf {
            output,
            scale,
            profile,
            idf,
        } => {
            check_axis_length(shape, Direction::Rows, cli.max_segments)?;
            check_axis_length(shape, Direction::Columns, cli.max_segments)?;
            let source = kira_matrix::observations_as_rows(matrix, observations.into());
            let result = if let Some(path) = idf {
                identity::weights(cli, path, source.shape().cols, *scale, weighting(*profile))?
                    .transform(source)?
            } else {
                kira_matrix::tfidf(source, *scale, weighting(*profile))?
            };
            save_derived(
                output,
                kira_matrix::observations_as_rows(result.view(), observations.into()),
                cli,
                "tfidf",
                &format!(
                    "scale={scale}; profile={:?}; observations={}; idf_sha256={}",
                    weighting(*profile),
                    observation_axis_name(observations),
                    idf.as_deref()
                        .map(provenance::source_hash)
                        .transpose()?
                        .as_deref()
                        .unwrap_or("fitted")
                ),
            )?;
        }
        #[cfg(not(feature = "linalg"))]
        Command::Pca(_)
        | Command::Svd(_)
        | Command::Lsi { .. }
        | Command::FitPca { .. }
        | Command::FitLsi { .. }
        | Command::Project(_) => {
            return Err("decomposition requires the linalg build feature".into());
        }
        #[cfg(feature = "linalg")]
        Command::Pca(decomposition) => {
            let matrix = kira_matrix::observations_as_rows(matrix, observations.into());
            let result = kira_matrix::pca(matrix, svd_options(decomposition))?;
            write_decomposition(
                stdout,
                &result.decomposition,
                Some(&result.explained_variance),
                decomposition,
            )?;
        }
        #[cfg(feature = "linalg")]
        Command::Svd(decomposition) => {
            let matrix = kira_matrix::observations_as_rows(matrix, observations.into());
            let result = kira_matrix::truncated_svd(&matrix, svd_options(decomposition))?;
            write_decomposition(stdout, &result, None, decomposition)?;
        }
        #[cfg(feature = "linalg")]
        Command::Lsi {
            decomposition,
            scale,
            profile,
            idf,
        } => {
            check_axis_length(shape, Direction::Rows, cli.max_segments)?;
            check_axis_length(shape, Direction::Columns, cli.max_segments)?;
            let matrix = kira_matrix::observations_as_rows(matrix, observations.into());
            let options = svd_options(decomposition);
            let result = if let Some(path) = idf {
                identity::weights(cli, path, matrix.shape().cols, *scale, weighting(*profile))?
                    .decompose(matrix, options)?
            } else {
                kira_matrix::lsi(matrix, *scale, weighting(*profile), options)?
            };
            write_decomposition(stdout, &result, None, decomposition)?;
        }
        #[cfg(feature = "linalg")]
        Command::FitPca { fit } | Command::FitLsi { fit, .. } => {
            let input = &fit.decomposition.input;
            let matrix = kira_matrix::observations_as_rows(matrix, observations.into());
            let features = projection_features(input)?;
            let context = projection_context(cli, &fit.annotation)?;
            if fit.decomposition.allow_unconverged {
                return Err("model fitting requires convergence".into());
            }
            let options = svd_options(&fit.decomposition);
            let model = match cli.command {
                Command::FitLsi { scale, profile, .. } => kira_matrix::ProjectionModel::fit_lsi(
                    matrix,
                    features.clone(),
                    context,
                    scale,
                    weighting(profile),
                    options,
                )?,
                _ => kira_matrix::ProjectionModel::fit_pca(
                    matrix,
                    features.clone(),
                    context,
                    options,
                )?,
            };
            save_projection(&model, &fit.model)?;
            let training = model.training();
            let _ = fit.decomposition.diagnostics.set(DecompositionDiagnostics {
                converged: true,
                power_iterations: training.power_iterations,
                managed_bytes: training.managed_bytes,
                residual_tolerance_met: true,
                orthogonality_tolerance_met: true,
                max_relative_residual: training
                    .relative_residuals
                    .iter()
                    .copied()
                    .fold(0.0, f64::max),
                orthogonality_error: training
                    .left_orthogonality_error
                    .max(training.right_orthogonality_error),
            });
        }
        #[cfg(feature = "linalg")]
        Command::Project(project) => {
            let matrix = kira_matrix::observations_as_rows(matrix, observations.into());
            let features = projection_features(&project.input)?;
            let context = projection_context(cli, &project.annotation)?;
            let file = File::open(&project.model)?;
            let model_bytes = file.metadata()?.len();
            let model = kira_matrix::ProjectionModel::read(
                BufReader::new(file),
                model_bytes.min(project.max_model_bytes),
            )?;
            let scores = model.transform(
                matrix,
                features,
                &context,
                project.max_score_values.min(cli.max_entries),
            )?;
            let observations = project.input.resolved_observations.get().ok_or(
                "projection output requires embedded observation IDs or --observation-ids",
            )?;
            if observations.len() as u64 != matrix.shape().rows
                || observations
                    .iter()
                    .any(|id| id.contains(['\t', '\n', '\r']))
            {
                return Err("invalid projection output observation labels".into());
            }
            let observations = kira_matrix::FeatureAxis::new(observations.clone())?;
            let prefix = match model.preprocessing() {
                kira_matrix::ProjectionPreprocessing::Pca(_) => "PC",
                kira_matrix::ProjectionPreprocessing::Lsi(_) => "LSI",
            };
            let rank = model.singular_values().len();
            write!(stdout, "observation_id")?;
            for component in 1..=rank {
                write!(stdout, "\t{prefix}{component}")?;
            }
            writeln!(stdout)?;
            for (id, values) in observations.ids().iter().zip(scores.chunks_exact(rank)) {
                write!(stdout, "{id}")?;
                for value in values {
                    write!(stdout, "\t{value}")?;
                }
                writeln!(stdout)?;
            }
        }
        Command::Log1p(output) => save_derived(output, matrix.log1p()?.view(), cli, "log1p", "")?,
        Command::Sqrt(output) => save_derived(output, matrix.sqrt()?.view(), cli, "sqrt", "")?,
        Command::Pseudobulk { output, .. } | Command::Aggregate { output, .. } => {
            check_axis_length(shape, observations, cli.max_segments)?;
            let design = grouping::resolve(
                cli,
                Axis::from(observations).order(shape.rows, shape.cols).0,
            )?;
            let groups = &design.groups;
            let group_count = design.count;
            if matches!(cli.input_state, Some(Scale::Counts)) {
                let rows = kira_matrix::observations_as_rows(matrix, observations.into());
                let exact = rows.group_rows_map(groups, group_count, None, |v| {
                    u64::from_numeric(v.numeric())
                })?;
                grouping::save_result(
                    cli,
                    &design,
                    output,
                    kira_matrix::observations_as_rows(exact.view(), observations.into()),
                    observations,
                    bundle,
                )?;
                return design.write(stdout);
            }
            let grouped = match observations {
                Direction::Rows => matrix.group_rows(groups, group_count)?,
                Direction::Columns => matrix.group_columns(groups, group_count)?,
            };
            grouping::save_result(cli, &design, output, grouped.view(), observations, bundle)?;
            design.write(stdout)?;
        }
        Command::Add(binary) | Command::Subtract(binary) | Command::Multiply(binary) => {
            let (op, operation) = match cli.command {
                Command::Add(_) => (kira_matrix::Elementwise::Add, "add"),
                Command::Subtract(_) => (kira_matrix::Elementwise::Subtract, "subtract"),
                _ => (kira_matrix::Elementwise::Multiply, "multiply"),
            };
            let right = read_rhs::<T::Sum>(cli, &binary.right, matrix.layout())?;
            let result = kira_matrix::elementwise_limited(
                matrix,
                right.view(),
                op,
                ZeroPolicy::Drop,
                cli.max_entries,
            )?;
            save_derived(
                &binary.output,
                result.view(),
                cli,
                operation,
                &format!("right={}", binary.right.display()),
            )?;
        }
        Command::Vstack(binary) | Command::Hstack(binary) => {
            let axis = if matches!(cli.command, Command::Vstack(_)) {
                Axis::Rows
            } else {
                Axis::Columns
            };
            let left = as_csr(matrix, cli.max_segments)?;
            let right = read_rhs::<T>(cli, &binary.right, Layout::Csr)?;
            if left
                .view()
                .nnz()
                .checked_add(right.view().nnz())
                .is_none_or(|n| n > cli.max_entries)
            {
                return Err("concatenation exceeds --max-entries".into());
            }
            let joined = kira_matrix::concatenate(&[left.view(), right.view()], axis, Layout::Csr)?;
            save(&binary.output, joined.view(), cli.max_segments)?;
        }
        Command::Spgemm(binary) => {
            let left = kira_matrix::Csr::new(matrix, cli.max_segments)?;
            let right = read_rhs::<T::Sum>(cli, &binary.right, Layout::Csr)?;
            let result = kira_matrix::spgemm(
                left.view(),
                right.view(),
                product_limits(&binary.product, cli.max_entries),
            )?;
            save(&binary.product.output, result.view(), cli.max_segments)?;
        }
        Command::Crossprod(product) | Command::Tcrossprod(product) => {
            let forward = kira_matrix::Csr::new(matrix, cli.max_segments)?;
            let transpose = kira_matrix::Csr::new(matrix.transpose(), cli.max_segments)?;
            let pair = if matches!(cli.command, Command::Crossprod(_)) {
                (transpose.view(), forward.view())
            } else {
                (forward.view(), transpose.view())
            };
            let result =
                kira_matrix::spgemm(pair.0, pair.1, product_limits(product, cli.max_entries))?;
            save(&product.output, result.view(), cli.max_segments)?;
        }
        Command::Spmm {
            right,
            right_columns,
            ..
        } => {
            let left = kira_matrix::Csr::new(matrix, cli.max_segments)?;
            let dense = read_dense_panel(right, shape, *right_columns, cli.max_entries)?;
            let product = kira_matrix::spmm_parallel_with_config(
                left.view(),
                &dense,
                *right_columns,
                cli.max_entries,
                parallelism(cli),
                kira_matrix::AccumulationMode::default(),
            )?;
            write_dense_panel(stdout, &product, *right_columns)?;
        }
        Command::Matvec { vector, .. } => {
            let values = read_reduction_vector(vector, shape, cli.max_segments)?;
            for result in matrix.matvec_wide(&values)? {
                writeln!(stdout, "{result}")?;
            }
        }
    }
    Ok(())
}

fn parallelism(cli: &Cli) -> kira_matrix::Parallelism {
    kira_matrix::Parallelism {
        max_workers: cli.threads,
        min_work_per_worker: cli.parallel_min_work,
    }
}

pub(super) fn write_stats(
    output: &mut impl Write,
    items: Vec<kira_matrix::Moments>,
) -> io::Result<()> {
    writeln!(
        output,
        "index\tcount\tstored\tnonzero\tmean\tvariance\tmin\tmax"
    )?;
    for (index, item) in items.into_iter().enumerate() {
        let nullable =
            |value: Option<f64>| value.map_or_else(|| "NA".to_owned(), |value| value.to_string());
        writeln!(
            output,
            "{index}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            item.count,
            item.stored,
            item.nonzero,
            nullable(item.mean),
            nullable(item.variance),
            nullable(item.min),
            nullable(item.max)
        )?;
    }
    Ok(())
}

fn write_optional_value(output: &mut impl Write, value: Option<f64>) -> io::Result<()> {
    match value {
        Some(observed) => writeln!(output, "{observed}"),
        None => writeln!(output, "NA"),
    }
}

pub(super) fn observation_axis_name(axis: Direction) -> &'static str {
    match axis {
        Direction::Rows => "rows",
        Direction::Columns => "columns",
    }
}

#[cfg(feature = "linalg")]
fn projection_features(input: &Input) -> Result<&Vec<String>, Box<dyn Error>> {
    Ok(input
        .resolved_features
        .get()
        .ok_or("projection requires embedded feature IDs or --feature-ids in matrix order")?)
}

#[cfg(feature = "linalg")]
fn projection_context(
    cli: &Cli,
    annotation: &ProjectionAnnotation,
) -> Result<kira_matrix::ProjectionContext, Box<dyn Error>> {
    use kira_matrix::{
        MatrixState, ProjectionInputTransform as Transform, dataset::MeasurementUnit,
    };

    if cli
        .command
        .input()
        .feature_type
        .as_deref()
        .is_some_and(|filter| filter != "all" && filter != annotation.model_feature_type)
    {
        return Err("model feature type differs from the selected input feature type".into());
    }
    let input_state = match cli.input_state.ok_or("projection requires --input-state")? {
        Scale::Counts => MatrixState::Counts,
        Scale::FractionalCounts => MatrixState::FractionalCounts,
        Scale::Normalized => MatrixState::Normalized,
        Scale::LogTransformed => MatrixState::LogTransformed,
        Scale::Standardized => MatrixState::Standardized,
        Scale::Binary => MatrixState::Binary,
    };
    let declared = cli
        .measurement_unit
        .or(cli.command.input().source_unit.get().copied());
    if declared
        .zip(annotation.model_source_unit)
        .is_some_and(|(declared, model)| declared != model)
    {
        return Err("projection source unit conflicts with --measurement-unit".into());
    }
    let source_unit = match annotation.model_source_unit.or(declared) {
        None => MeasurementUnit::Unknown,
        Some(Unit::Umi) => MeasurementUnit::Umi,
        Some(Unit::Read) => MeasurementUnit::Read,
        Some(Unit::Fragment) => MeasurementUnit::Fragment,
        Some(Unit::Alignment) => MeasurementUnit::Alignment,
        Some(Unit::Molecule) => MeasurementUnit::Molecule,
        Some(Unit::WeightedCount) => MeasurementUnit::WeightedCount,
        Some(Unit::Indicator) => MeasurementUnit::Indicator,
    };
    let upstream = annotation
        .model_preprocessing
        .iter()
        .map(|step| {
            let (kind, parameters) = step
                .split_once(':')
                .ok_or("expected a projection transform and parameters")?;
            let transform = match kind {
                "normalize-total" => Transform::NormalizeTotal {
                    target_sum: parameters.parse()?,
                },
                "log" => {
                    let (base, pseudocount) = parameters
                        .split_once(':')
                        .ok_or("expected log:BASE:PSEUDOCOUNT")?;
                    Transform::Log {
                        base: base.parse()?,
                        pseudocount: pseudocount.parse()?,
                    }
                }
                "standardize" => {
                    let raw = parameters.as_bytes();
                    let mut parameters_sha256 = [0u8; 32];
                    if raw.len() != 64 {
                        return Err("standardization parameters require a 64-digit SHA-256".into());
                    }
                    for (digits, byte) in raw.as_chunks::<2>().0.iter().zip(&mut parameters_sha256)
                    {
                        let digit = |n: u8| {
                            char::from(n)
                                .to_digit(16)
                                .ok_or("invalid standardization SHA-256")
                        };
                        *byte = (digit(digits[0])? * 16 + digit(digits[1])?) as u8;
                    }
                    Transform::Standardize { parameters_sha256 }
                }
                _ => return Err("unsupported projection preprocessing step".into()),
            };
            Ok(transform)
        })
        .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
    Ok(kira_matrix::ProjectionContext {
        annotation_release: annotation.annotation_release.clone(),
        reference_assembly: annotation.model_reference_assembly.clone(),
        feature_type: annotation.model_feature_type.clone(),
        input_state,
        source_unit,
        upstream,
    })
}

#[cfg(any(feature = "kira", feature = "zarr"))]
pub(super) fn projection_annotation(cli: &Cli) -> Option<&ProjectionAnnotation> {
    match &cli.command {
        Command::FitPca { fit } | Command::FitLsi { fit, .. } => Some(&fit.annotation),
        Command::Project(project) => Some(&project.annotation),
        _ => None,
    }
}

#[cfg(any(feature = "kira", feature = "zarr"))]
pub(super) fn validate_projection_modalities(cli: &Cli, types: &[String]) -> CliResult {
    if let Some(annotation) = projection_annotation(cli)
        && types
            .iter()
            .any(|observed| observed != &annotation.model_feature_type)
    {
        return Err("model feature type differs from the matrix's stored feature types".into());
    }
    Ok(())
}

#[cfg(feature = "linalg")]
fn save_projection(model: &kira_matrix::ProjectionModel, path: &Path) -> CliResult {
    let parent = path
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut file = tempfile::NamedTempFile::new_in(parent)?;
    {
        let mut writer = BufWriter::new(file.as_file_mut());
        model.write(&mut writer)?;
        writer.flush()?;
    }
    file.as_file().sync_all()?;
    file.persist_noclobber(path)?;
    Ok(())
}

#[cfg(feature = "linalg")]
fn write_decomposition(
    output: &mut impl Write,
    result: &kira_matrix::TruncatedSvd,
    explained_variance: Option<&[f64]>,
    options: &Decompose,
) -> CliResult {
    let status = match (
        result.residual_tolerance_met,
        result.orthogonality_tolerance_met,
    ) {
        (true, true) => "tolerance_met",
        (false, true) => "residual_tolerance_exceeded",
        (true, false) => "orthogonality_tolerance_exceeded",
        (false, false) => "residual_and_orthogonality_tolerances_exceeded",
    };
    record_decomposition_diagnostics(options, result);
    let vectors = options.vectors;
    writeln!(output, "converged\t{}", result.converged)?;
    writeln!(output, "convergence_status\t{status}")?;
    writeln!(
        output,
        "left_orthogonality_error\t{}",
        result.left_orthogonality_error
    )?;
    writeln!(
        output,
        "right_orthogonality_error\t{}",
        result.right_orthogonality_error
    )?;
    writeln!(
        output,
        "orthogonality_error\t{}",
        result.orthogonality_error
    )?;
    writeln!(output, "power_iterations\t{}", result.power_iterations)?;
    writeln!(output, "managed_bytes\t{}", result.managed_bytes)?;
    for (component, &value) in result.singular_values.iter().enumerate() {
        writeln!(output, "singular_value\t{component}\t{value}")?;
        writeln!(
            output,
            "residual_norm\t{component}\t{}",
            result.residual_norms[component]
        )?;
        writeln!(
            output,
            "relative_residual\t{component}\t{}",
            result.relative_residuals[component]
        )?;
        if let Some(variance) = explained_variance {
            writeln!(
                output,
                "explained_variance\t{component}\t{}",
                variance[component]
            )?;
        }
    }
    if vectors {
        for (name, panel) in [("left", &result.left), ("right", &result.right)] {
            for (row, values) in panel.chunks_exact(result.singular_values.len()).enumerate() {
                write!(output, "{name}\t{row}")?;
                for value in values {
                    write!(output, "\t{value}")?;
                }
                writeln!(output)?;
            }
        }
    }
    Ok(())
}

#[cfg(feature = "linalg")]
fn record_decomposition_diagnostics(options: &Decompose, result: &kira_matrix::TruncatedSvd) {
    let _ = options.diagnostics.set(DecompositionDiagnostics {
        converged: result.converged,
        power_iterations: result.power_iterations,
        managed_bytes: result.managed_bytes,
        residual_tolerance_met: result.residual_tolerance_met,
        orthogonality_tolerance_met: result.orthogonality_tolerance_met,
        max_relative_residual: result
            .relative_residuals
            .iter()
            .copied()
            .fold(0.0, f64::max),
        orthogonality_error: result.orthogonality_error,
    });
}

pub(super) fn weighting(profile: Profile) -> kira_matrix::TfidfProfile {
    use kira_matrix::TfidfProfile as P;
    match profile {
        Profile::KiraNative => P::KiraNative,
        Profile::Signac1 => P::Signac1,
        Profile::Signac2 => P::Signac2,
        Profile::Signac3 => P::Signac3,
        Profile::Signac4 => P::Signac4,
    }
}

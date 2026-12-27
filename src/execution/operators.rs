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
    T::Sum: Send,
{
    if matrix.nnz() > cli.max_entries {
        return Err("eager input exceeds --max-entries".into());
    }
    validate_values(cli, matrix.data())?;
    let shape = matrix.shape();
    let observations = plan::observations(cli, orientation);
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
            cli.max_segments,
            "scale",
            &format!("factor={factor}"),
        )?,
        Command::Clip { output, min, max } => save_derived(
            output,
            matrix.clip(*min, *max)?.view(),
            cli.max_segments,
            "clip",
            &format!("min={min}; max={max}"),
        )?,
        Command::Run { output, operations } => {
            let plan = kira_matrix::TransformPlan::new(operations.clone())?;
            save_derived(
                output,
                plan.execute(matrix)?.view(),
                cli.max_segments,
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
            cli.max_segments,
            "binarize",
            "",
        )?,
        Command::Sum(reduction) => {
            if let Some(axis) = reduction.axis {
                check_axis_length(shape, axis, cli.max_segments)?;
                for sum in matrix.sums_wide_parallel(axis.into(), cli.threads)? {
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
                cli.max_segments,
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
                let weights = read_lines::<f64>(path, source.shape().cols)?;
                kira_matrix::TfidfModel::from_idf(weights, *scale, weighting(*profile))?
                    .transform(source)?
            } else {
                kira_matrix::tfidf(source, *scale, weighting(*profile))?
            };
            save_derived(
                output,
                kira_matrix::observations_as_rows(result.view(), observations.into()),
                cli.max_segments,
                "tfidf",
                &format!(
                    "scale={scale}; profile={:?}; observations={}",
                    weighting(*profile),
                    observation_axis_name(observations)
                ),
            )?;
        }
        #[cfg(not(feature = "linalg"))]
        Command::Pca(_) | Command::Svd(_) | Command::Lsi { .. } => {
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
                let weights = read_lines::<f64>(path, matrix.shape().cols)?;
                kira_matrix::TfidfModel::from_idf(weights, *scale, weighting(*profile))?
                    .decompose(matrix, options)?
            } else {
                kira_matrix::lsi(matrix, *scale, weighting(*profile), options)?
            };
            write_decomposition(stdout, &result, None, decomposition)?;
        }
        Command::Log1p(output) => save_derived(
            output,
            matrix.log1p()?.view(),
            cli.max_segments,
            "log1p",
            "",
        )?,
        Command::Sqrt(output) => {
            save_derived(output, matrix.sqrt()?.view(), cli.max_segments, "sqrt", "")?
        }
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
                save(
                    output,
                    kira_matrix::observations_as_rows(exact.view(), observations.into()),
                    cli.max_segments,
                )?;
                return design.write(stdout);
            }
            let grouped = match observations {
                Direction::Rows => matrix.group_rows(groups, group_count)?,
                Direction::Columns => matrix.group_columns(groups, group_count)?,
            };
            save(output, grouped.view(), cli.max_segments)?;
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
                cli.max_segments,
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
            let product = kira_matrix::spmm_parallel(
                left.view(),
                &dense,
                *right_columns,
                cli.max_entries,
                cli.threads,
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

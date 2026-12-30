//! Bind external operands to the ordered axes of the selected matrix.
use super::*;
use kira_matrix::{FeatureAxis, LabelledTfidf, TfidfModel, TfidfProfile};

#[cfg(any(feature = "kira", feature = "zarr"))]
pub(super) fn needed(cli: &Cli) -> bool {
    cli.provenance.is_some() || requires_labels(cli)
}

pub(super) fn requires_labels(cli: &Cli) -> bool {
    cli.command.input().gene_id_column.is_some()
        || cli.command.input().feature_ids.is_some()
        || cli.command.input().observation_ids.is_some()
        || matches!(
            cli.command,
            Command::Pseudobulk { .. }
                | Command::FitPca { .. }
                | Command::FitLsi { .. }
                | Command::Project(_)
                | Command::Tfidf { idf: Some(_), .. }
                | Command::Lsi { idf: Some(_), .. }
                | Command::Add(_)
                | Command::Subtract(_)
                | Command::Multiply(_)
                | Command::Spgemm(_)
        )
}

#[cfg(any(feature = "kira", feature = "zarr"))]
pub(super) fn bind(cli: &Cli, features: &[String], obs: &[String]) -> CliResult {
    if !needed(cli) {
        return Ok(());
    }
    let input = cli.command.input();
    input
        .resolved_features
        .set(features.to_vec())
        .map_err(|_| "feature axis already assigned")?;
    input
        .resolved_observations
        .set(obs.to_vec())
        .map_err(|_| "observation axis already assigned")?;
    Ok(())
}

/// Copy optional cache axes once, only when identity checks need them.
#[cfg(feature = "kira")]
pub(super) fn bind_cache(
    cli: &Cli,
    features: Option<kira_matrix::integration::kira_shared_sc_cache::StringTableView<'_>>,
    observations: Option<kira_matrix::integration::kira_shared_sc_cache::StringTableView<'_>>,
) -> CliResult {
    if !needed(cli) {
        return Ok(());
    }
    let input = cli.command.input();
    for (source, target, name) in [
        (features, &input.resolved_features, "feature"),
        (observations, &input.resolved_observations, "observation"),
    ] {
        if let Some(labels) = source {
            target
                .set(labels.to_vec())
                .map_err(|_| format!("{name} axis already assigned"))?;
        }
    }
    Ok(())
}

/// Preserve whitespace and leading zeros. The numeric vector parser trims
/// fields and imposes a much smaller line limit than metadata allows.
pub(super) fn read_ids(path: &Path, n: u64) -> Result<Vec<String>, Box<dyn Error>> {
    use std::io::Read;
    let mut file = BufReader::new(File::open(path)?);
    let mut ids = Vec::new();
    const MAX: u64 = 1 << 20;
    loop {
        let mut line = String::new();
        let bytes = file.by_ref().take(MAX + 1).read_line(&mut line)? as u64;
        if bytes == 0 {
            break;
        }
        if bytes > MAX || ids.len() as u64 >= n {
            return Err("too many or oversized axis labels".into());
        }
        if line.ends_with('\n') {
            line.pop();
            if line.ends_with('\r') {
                line.pop();
            }
        }
        ids.try_reserve(1)?;
        ids.push(line);
    }
    if ids.len() as u64 != n {
        return Err("axis label count mismatch".into());
    }
    Ok(ids)
}

pub(super) fn resolve(cli: &Cli, shape: kira_matrix::Shape, obs: Direction) -> CliResult {
    let input = cli.command.input();
    let (m, n) = Axis::from(obs).order(shape.rows, shape.cols);
    if let Some(previous) = input.validated_axes.get() {
        if *previous != (m, n) {
            return Err("matrix shape changed after axis resolution".into());
        }
        return Ok(());
    }
    for (path, axis, len, name) in [
        (&input.feature_ids, &input.resolved_features, n, "feature"),
        (
            &input.observation_ids,
            &input.resolved_observations,
            m,
            "observation",
        ),
    ] {
        if let Some(actual) = axis.get()
            && actual.len() as u64 != len
        {
            return Err(format!("embedded {name} IDs differ from matrix dimensions").into());
        }
        if let Some(path) = path {
            let ids = read_ids(path, len)?;
            FeatureAxis::new(ids.clone())?;
            if let Some(actual) = axis.get() {
                if actual != &ids {
                    return Err(format!("ordered {name} IDs differ from embedded labels").into());
                }
            } else {
                axis.set(ids).map_err(|_| "axis already assigned")?;
            }
        }
    }
    check_operands(cli, obs)?;
    input
        .validated_axes
        .set((m, n))
        .map_err(|_| "axes already resolved".into())
}

fn check_operands(cli: &Cli, obs: Direction) -> CliResult {
    let input = cli.command.input();
    let (row_ids, col_ids, product) = match &cli.command {
        Command::Add(b) | Command::Subtract(b) | Command::Multiply(b) => {
            (&b.right_row_ids, &b.right_column_ids, false)
        }
        Command::Spgemm(b) => (&b.right_row_ids, &None, true),
        _ => return Ok(()),
    };
    if input.positional {
        if row_ids.is_some() || col_ids.is_some() {
            return Err("choose either positional or labelled matching".into());
        }
        return Ok(());
    }
    let features = input.resolved_features.get();
    let observations = input.resolved_observations.get();
    let (rows, cols) = match obs {
        Direction::Rows => (observations, features),
        Direction::Columns => (features, observations),
    };
    let check = |path: &Option<std::path::PathBuf>, expected: Option<&Vec<String>>| -> CliResult {
        match (path, expected) {
            (Some(path), Some(ids)) => {
                let actual = FeatureAxis::new(read_ids(path, ids.len() as u64)?)?;
                if actual.ids() != ids {
                    return Err("right operand axis order differs".into());
                }
                Ok(())
            }
            _ => Err("supply matching right axis labels or explicitly use --positional".into()),
        }
    };
    if product {
        check(row_ids, cols)
    } else {
        check(row_ids, rows)?;
        check(col_ids, cols)
    }
}

pub(super) enum ExternalIdf<'a> {
    Positional(TfidfModel),
    Labelled(LabelledTfidf, &'a [String]),
}

impl ExternalIdf<'_> {
    pub(super) fn transform<T: kira_matrix::ExactFloat, I: kira_matrix::Index>(
        &self,
        matrix: SparseView<'_, T, I>,
    ) -> Result<kira_matrix::SparseMatrix<f64, u64>, kira_matrix::Error> {
        match self {
            Self::Positional(model) => model.transform(matrix),
            Self::Labelled(model, ids) => model.transform(matrix, ids),
        }
    }

    #[cfg(feature = "linalg")]
    pub(super) fn decompose<T: kira_matrix::ExactFloat, I: kira_matrix::Index>(
        &self,
        matrix: SparseView<'_, T, I>,
        options: kira_matrix::SvdOptions,
    ) -> Result<kira_matrix::TruncatedSvd, kira_matrix::PcaError> {
        match self {
            Self::Positional(model) => model.decompose(matrix, options),
            Self::Labelled(model, ids) => model.decompose(matrix, ids, options),
        }
    }
}

pub(super) fn weights<'a>(
    cli: &'a Cli,
    path: &Path,
    n: u64,
    scale: f64,
    profile: TfidfProfile,
) -> Result<ExternalIdf<'a>, Box<dyn Error>> {
    let input = cli.command.input();
    if input.positional {
        return Ok(ExternalIdf::Positional(TfidfModel::from_positional_idf(
            read_lines(path, n)?,
            scale,
            profile,
        )?));
    }
    let expected = input
        .resolved_features
        .get()
        .ok_or("external IDF requires feature IDs or --positional")?;
    let mut ids = Vec::new();
    let mut weights = Vec::new();
    for line in read_ids(path, n)? {
        let (id, v) = line
            .split_once('\t')
            .ok_or("expected feature ID and IDF weight separated by a tab")?;
        ids.push(id.to_owned());
        weights.push(v.parse()?);
    }
    Ok(ExternalIdf::Labelled(
        LabelledTfidf::from_idf(FeatureAxis::new(ids)?, weights, scale, profile)?,
        expected,
    ))
}

//! Bind external operands to the ordered axes of the selected matrix.
use super::*;
use kira_matrix::{FeatureAxis, LabelledTfidf, TfidfModel, TfidfProfile};

#[cfg(any(feature = "kira", feature = "zarr"))]
pub(super) fn needed(cli: &Cli) -> bool {
    cli.provenance.is_some() || requires_labels(cli)
}

pub(super) fn requires_labels(cli: &Cli) -> bool {
    cli.command.input().feature_ids.is_some()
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

pub(super) fn resolve(cli: &Cli, shape: kira_matrix::Shape, obs: Direction) -> CliResult {
    let input = cli.command.input();
    let (_, n) = Axis::from(obs).order(shape.rows, shape.cols);
    if let Some(path) = &input.feature_ids {
        let ids = read_lines::<String>(path, n)?;
        FeatureAxis::new(ids.clone())?;
        if let Some(actual) = input.resolved_features.get() {
            if actual != &ids {
                return Err("ordered feature IDs differ from embedded labels".into());
            }
        } else {
            input
                .resolved_features
                .set(ids)
                .map_err(|_| "feature axis already assigned")?;
        }
    }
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
            (None, None) => Ok(()),
            (Some(path), Some(ids)) => {
                let actual = FeatureAxis::new(read_lines(path, ids.len() as u64)?)?;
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

pub(super) fn weights(
    cli: &Cli,
    path: &Path,
    n: u64,
    scale: f64,
    profile: TfidfProfile,
) -> Result<TfidfModel, Box<dyn Error>> {
    let input = cli.command.input();
    if input.positional {
        return Ok(TfidfModel::from_positional_idf(
            read_lines(path, n)?,
            scale,
            profile,
        )?);
    }
    let expected = input
        .resolved_features
        .get()
        .ok_or("external IDF requires feature IDs or --positional")?;
    let mut ids = Vec::new();
    let mut weights = Vec::new();
    for line in read_lines::<String>(path, n)? {
        let (id, v) = line
            .split_once('\t')
            .ok_or("expected feature ID and IDF weight separated by a tab")?;
        ids.push(id.to_owned());
        weights.push(v.parse()?);
    }
    Ok(
        LabelledTfidf::from_idf(FeatureAxis::new(ids)?, weights, scale, profile)?
            .into_verified_model(expected)?,
    )
}

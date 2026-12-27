//! Resolve the companion tables of a Matrix Market join.

use super::*;
use std::{collections::HashSet, fs, path::PathBuf};

pub(super) struct MarketBundle {
    pub matrix: PathBuf,
    pub obs: Vec<String>,
    pub var: Vec<String>,
    pub missing: bool,
}

impl MarketBundle {
    pub fn discover(path: &Path, limit: usize) -> Result<Option<Self>, Box<dyn Error>> {
        let root = if path.is_dir() && path.extension().is_some_and(|ext| ext == "mtxbundle") {
            path
        } else if path.file_name().is_some_and(|name| name == "matrix.mtx") {
            let Some(parent) = path.parent() else {
                return Ok(None);
            };
            if !parent.extension().is_some_and(|ext| ext == "mtxbundle")
                && !parent.join("join.tsv").exists()
                && !parent.join("coverage.tsv").exists()
            {
                return Ok(None);
            }
            parent
        } else {
            return Ok(None);
        };
        let layout = tsv(&root.join("join.tsv"), 2)?;
        let [header, record] = layout.as_slice() else {
            return Err("invalid Matrix Market bundle join metadata".into());
        };
        let columns = [
            "stacked_axis",
            "fill_policy",
            "left_zero_imputed",
            "right_zero_imputed",
        ];
        if !matches!(header.len(), 2 | 4)
            || header != &columns[..header.len()]
            || record.len() != header.len()
            || record[2..].iter().any(|v| v.parse::<bool>().is_err())
        {
            return Err("invalid Matrix Market bundle join metadata".into());
        }
        let hstack = match record[0].as_str() {
            "obs" => false,
            "var" => true,
            _ => return Err("invalid Matrix Market bundle stacked axis".into()),
        };
        let missing = match record[1].as_str() {
            "missing" => true,
            "zero" | "reject" => false,
            _ => return Err("invalid Matrix Market bundle fill policy".into()),
        };
        let obs = axis_table(&root.join("obs.tsv"), !hstack, limit)?;
        let var = axis_table(&root.join("var.tsv"), hstack, limit)?;
        let shared = if hstack { &obs } else { &var };
        let coverage = tsv(&root.join("coverage.tsv"), limit.saturating_add(1))?;
        if coverage
            .first()
            .is_none_or(|row| row != &["id", "left_observed", "right_observed"])
            || coverage.len() - 1 != shared.len()
            || coverage[1..].iter().zip(shared).any(|(row, key)| {
                !matches!(row.as_slice(), [id, lhs, rhs] if id == key
                    && lhs.parse::<bool>().is_ok() && rhs.parse::<bool>().is_ok()
                    && (missing || lhs == "true" || rhs == "true")
                    && (record[1] != "reject" || lhs == rhs))
            })
        {
            return Err("invalid Matrix Market bundle coverage".into());
        }
        Ok(Some(Self {
            matrix: root.join("matrix.mtx"),
            obs,
            var,
            missing,
        }))
    }

    pub fn bind(&self, cli: &Cli, shape: kira_matrix::Shape) -> CliResult {
        if (shape.rows, shape.cols) != (self.obs.len() as u64, self.var.len() as u64) {
            return Err("Matrix Market bundle labels differ from matrix shape".into());
        }
        let input = cli.command.input();
        input
            .resolved_features
            .set(self.var.clone())
            .map_err(|_| "feature axis already assigned")?;
        input
            .resolved_observations
            .set(self.obs.clone())
            .map_err(|_| "observation axis already assigned")?;
        if let Command::Pseudobulk { labels, .. } = &cli.command {
            labels
                .set(self.obs.clone())
                .map_err(|_| "observation axis already assigned")?;
        }
        Ok(())
    }
}

fn axis_table(path: &Path, stacked: bool, limit: usize) -> Result<Vec<String>, Box<dyn Error>> {
    let rows = tsv(path, limit.saturating_add(1))?;
    let header: &[&str] = if stacked {
        &["id", "source", "original_id"]
    } else {
        &["id"]
    };
    if rows.first().is_none_or(|row| row != header) {
        return Err("invalid Matrix Market bundle axis header".into());
    }
    let mut ids = Vec::with_capacity(rows.len() - 1);
    let mut seen = HashSet::with_capacity(rows.len() - 1);
    for row in rows.iter().skip(1) {
        if row.len() != header.len()
            || row[0].trim().is_empty()
            || !seen.insert(&row[0])
            || (stacked
                && (!matches!(row[1].as_str(), "left" | "right") || row[2].trim().is_empty()))
        {
            return Err("invalid Matrix Market bundle axis row".into());
        }
        ids.push(row[0].clone());
    }
    Ok(ids)
}

fn tsv(path: &Path, max_rows: usize) -> Result<Vec<Vec<String>>, Box<dyn Error>> {
    const MAX_TABLE_BYTES: u64 = 128 << 20;
    if fs::metadata(path)?.len() > MAX_TABLE_BYTES {
        return Err("Matrix Market bundle metadata exceeds 128 MiB".into());
    }
    parse_tsv(&fs::read_to_string(path)?, max_rows)
}

/// Reads the quoted TSV emitted by the join writer, including embedded line breaks.
fn parse_tsv(source: &str, max_rows: usize) -> Result<Vec<Vec<String>>, Box<dyn Error>> {
    let mut rows = Vec::new();
    let mut row = Vec::new();
    let mut field = String::new();
    let (mut quoted, mut closed) = (false, false);
    let mut chars = source.chars().peekable();
    while let Some(c) = chars.next() {
        if quoted {
            if c == '"' {
                if chars.next_if_eq(&'"').is_some() {
                    field.push('"');
                } else {
                    quoted = false;
                    closed = true;
                }
            } else {
                field.push(c);
            }
        } else if c == '\t' || c == '\n' {
            row.push(std::mem::take(&mut field));
            closed = false;
            if c == '\n' {
                if rows.len() == max_rows {
                    return Err("Matrix Market bundle metadata exceeds axis limit".into());
                }
                rows.push(std::mem::take(&mut row));
            } else if row.len() >= 4 {
                return Err("too many Matrix Market bundle metadata columns".into());
            }
        } else if c == '"' && field.is_empty() && !closed {
            quoted = true;
        } else if closed || c == '"' || c == '\r' {
            return Err("invalid quoted Matrix Market bundle metadata".into());
        } else {
            field.push(c);
        }
    }
    if !row.is_empty() || !field.is_empty() || quoted || closed {
        return Err("unterminated Matrix Market bundle metadata record".into());
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quoted_axis_records_keep_the_original_identifier() {
        let expected = vec![vec![
            "a\tb".to_owned(),
            "quoted \"label\"\nwith newline".to_owned(),
        ]];
        assert_eq!(
            parse_tsv("\"a\tb\"\t\"quoted \"\"label\"\"\nwith newline\"\n", 1).unwrap(),
            expected
        );
        assert!(parse_tsv("\"a\"b\n", 1).is_err());
        assert!(parse_tsv("a\nb\n", 1).is_err());
    }
}

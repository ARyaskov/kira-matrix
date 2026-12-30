//! Versioned interchange of sample-by-feature count bundles written by kira-count.
use super::*;
use crate::dataset::MeasurementUnit;
use crate::{
    AxisMetadata, MatrixState, Orientation,
    market::{MarketMatrix, MarketOptions, read_matrix_market},
};
use std::{
    error::Error as StdError,
    fs::File,
    io::{BufRead, BufReader, Read},
    path::Path,
};

type ResultOf<T> = Result<T, Box<dyn StdError>>;

/// The observed assignment unit is distinct from raw UMI and read counts.
#[derive(Debug, PartialEq, Eq)]
pub enum AssignmentUnit {
    Integer,
    Weighted,
}
/// Alignment entity counted before assignment weights are applied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CountingUnit {
    Read,
    Fragment,
    Alignment,
}

impl CountingUnit {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::Fragment => "fragment",
            Self::Alignment => "alignment",
        }
    }
}

pub struct CountBundle {
    pub samples: AxisMetadata,
    pub features: AxisMetadata,
    pub matrix: MarketMatrix,
    pub unit: AssignmentUnit,
    /// Unit before aggregation, independent of the assignment representation.
    pub source_unit: MeasurementUnit,
    pub counting_unit: Option<CountingUnit>,
    pub feature_type: Option<String>,
    pub producer_version: String,
}
impl CountBundle {
    pub fn orientation(&self) -> Orientation {
        Orientation::GenesBySamples
    }
    pub fn state(&self) -> MatrixState {
        match self.unit {
            AssignmentUnit::Integer => MatrixState::Counts,
            AssignmentUnit::Weighted => MatrixState::FractionalCounts,
        }
    }

    /// Read schema 1. Check all three representations of each axis before use.
    pub fn read(dir: &Path, limit: usize, max_entries: usize) -> ResultOf<Self> {
        let metadata: serde_json::Value =
            serde_json::from_reader(File::open(dir.join("metadata.json"))?.take(1 << 20))?;
        if metadata["schema_version"] != 1
            || metadata["rows"] != "features"
            || metadata["columns"] != "samples"
        {
            return Err("unsupported count bundle schema or axes".into());
        }
        if metadata
            .get("coverage")
            .is_some_and(|policy| policy != "complete")
        {
            return Err("count bundle requires complete coverage".into());
        }
        let version = metadata["tool_version"]
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or("missing producer version")?;
        let gz = |name: &str| -> ResultOf<_> {
            Ok(BufReader::new(flate2::read::MultiGzDecoder::new(
                File::open(dir.join(name))?,
            )))
        };
        let axis = |name: &str| -> ResultOf<_> {
            let mut ids = Vec::new();
            for line in gz(name)?.lines() {
                let id = line?;
                if ids.len() >= limit || id.contains('\t') || id.trim().is_empty() {
                    return Err("invalid count bundle labels or axis limit".into());
                }
                ids.push(id);
            }
            Ok(AxisMetadata::new(ids, Default::default())?)
        };
        let samples = axis("samples.tsv.gz")?;
        let features = axis("features.tsv.gz")?;
        let expected = Shape::new(features.ids().len() as u64, samples.ids().len() as u64);
        if metadata["shape"] != serde_json::json!([expected.rows, expected.cols]) {
            return Err("manifest shape differs from labels".into());
        }
        let matrix = read_matrix_market(
            gz("matrix.mtx.gz")?,
            MarketOptions {
                layout: Layout::Csc,
                duplicates: crate::DuplicatePolicy::Reject,
                max_major_dimension: limit,
                max_entries,
                ..Default::default()
            },
        )?;
        let unit = match &matrix {
            MarketMatrix::Unsigned(m)
                if m.view().shape() == expected
                    && metadata["matrix_field"] == "integer"
                    && metadata["value_units"] == "integer_assignments" =>
            {
                AssignmentUnit::Integer
            }
            MarketMatrix::Real(m)
                if m.view().shape() == expected
                    && m.view().data().iter().all(|&x| x >= 0.0)
                    && metadata["matrix_field"] == "real"
                    && metadata["value_units"] == "weighted_assignments" =>
            {
                AssignmentUnit::Weighted
            }
            _ => return Err("count matrix disagrees with declared shape, field or units".into()),
        };
        let source_unit = match metadata.get("source_unit") {
            None | Some(serde_json::Value::Null) => MeasurementUnit::Unknown,
            Some(v) => match (v.as_str(), &unit) {
                (Some("umi" | "Umi"), AssignmentUnit::Integer) => MeasurementUnit::Umi,
                (Some("read" | "Read"), AssignmentUnit::Integer) => MeasurementUnit::Read,
                (Some("fragment" | "Fragment"), AssignmentUnit::Integer) => {
                    MeasurementUnit::Fragment
                }
                (Some("alignment" | "Alignment"), AssignmentUnit::Integer) => {
                    MeasurementUnit::Alignment
                }
                (Some("molecule" | "Molecule"), AssignmentUnit::Integer) => {
                    MeasurementUnit::Molecule
                }
                (Some("weighted-count" | "WeightedCount"), AssignmentUnit::Weighted) => {
                    MeasurementUnit::WeightedCount
                }
                _ => return Err("incompatible or unknown source measurement unit".into()),
            },
        };
        let counting_unit = match metadata.get("counting_unit") {
            None | Some(serde_json::Value::Null) => None,
            Some(value) => Some(match value.as_str() {
                Some("read") => CountingUnit::Read,
                Some("fragment") => CountingUnit::Fragment,
                Some("alignment") => CountingUnit::Alignment,
                _ => return Err("invalid count bundle counting unit".into()),
            }),
        };
        if matches!(
            (source_unit, counting_unit),
            (
                MeasurementUnit::Read,
                Some(CountingUnit::Fragment | CountingUnit::Alignment)
            ) | (
                MeasurementUnit::Fragment,
                Some(CountingUnit::Read | CountingUnit::Alignment)
            ) | (
                MeasurementUnit::Alignment,
                Some(CountingUnit::Read | CountingUnit::Fragment)
            )
        ) {
            return Err("counting unit disagrees with source measurement unit".into());
        }
        let feature_type = match metadata.get("feature_type") {
            None | Some(serde_json::Value::Null) => None,
            Some(v) => Some(
                v.as_str()
                    .filter(|s| !s.trim().is_empty() && !s.contains(['\t', '\r', '\n']))
                    .ok_or("invalid count bundle feature type")?
                    .to_owned(),
            ),
        };
        Ok(Self {
            source_unit,
            counting_unit,
            feature_type,
            matrix,
            unit,
            features,
            samples,
            producer_version: version.to_owned(),
        })
    }
}

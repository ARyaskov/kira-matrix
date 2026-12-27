//! Alignment of the shared axis in an annotated concatenation.
use std::collections::HashSet;

use crate::{Axis, Error, Shape};

/// Optional names of text columns to use in place of the AnnData indices.
/// Both names must refer to identifiers in the same namespace.
#[derive(Clone, Copy, Default)]
pub struct JoinKeys<'a> {
    pub left: Option<&'a str>,
    pub right: Option<&'a str>,
}

/// Measurement assertions for annotated joins. Stored values take precedence.
#[derive(Clone, Copy, Debug, Default)]
pub struct JoinMeasurement<'a> {
    pub unit: Option<&'a str>,
    pub require_stored_unit: bool,
    pub reference: Option<&'a str>,
    pub feature_type: Option<&'a str>,
    pub state: Option<&'a str>,
    pub allow_unverified: bool,
}

enum FieldValues {
    Constant(String),
    Column(Vec<String>),
}

impl FieldValues {
    fn get(&self, position: usize) -> &str {
        match self {
            Self::Constant(value) => value,
            Self::Column(values) => &values[position],
        }
    }

    fn valid(&self, len: u64, valid: impl Fn(&str) -> bool) -> bool {
        match self {
            Self::Constant(value) => valid(value),
            Self::Column(values) => {
                values.len() as u64 == len && values.iter().all(|value| valid(value))
            }
        }
    }

    fn uniform(&self) -> Option<&str> {
        match self {
            Self::Constant(value) => Some(value),
            Self::Column(values) => values
                .first()
                .filter(|first| values.iter().all(|value| value == *first))
                .map(String::as_str),
        }
    }
}

impl JoinMeasurement<'_> {
    pub(crate) fn verify<E>(
        self,
        axes: &ConcatenationAxes,
        column_counts: [u64; 2],
        schema: [Option<crate::anndata::SlotMeasurement>; 2],
        read: impl Fn(usize, &[&str]) -> Result<Option<Vec<String>>, E>,
    ) -> Result<Option<crate::anndata::SlotMeasurement>, crate::BackedError>
    where
        E: Into<crate::BackedError>,
    {
        let mut output = crate::anndata::SlotMeasurement::default();
        for (aliases, assertion, require_stored) in [
            (
                &["feature_types", "feature_type"][..],
                self.feature_type,
                true,
            ),
            (&["genome", "reference"][..], self.reference, true),
            (
                &["annotation_release", "annotation_version"][..],
                None,
                false,
            ),
            (
                &["measurement_unit"][..],
                self.unit,
                self.require_stored_unit,
            ),
            (&["measurement_state"][..], self.state, false),
            (
                &["gene_ids", "gene_id", "feature_ids", "feature_id"][..],
                None,
                false,
            ),
        ] {
            let field = aliases[0];
            let canonical = |value: String| {
                if field == "measurement_unit" && value == "reads" {
                    "read".to_owned()
                } else {
                    value
                }
            };
            let values = |side: usize| -> Result<Option<FieldValues>, crate::BackedError> {
                if let Some(record) = &schema[side] {
                    let override_value = match field {
                        "measurement_state" => Some(record.state.as_ref()),
                        "measurement_unit" => Some(record.unit.as_ref()),
                        _ => None,
                    };
                    if let Some(value) = override_value {
                        return Ok(
                            value.map(|value| FieldValues::Constant(canonical(value.clone())))
                        );
                    }
                }
                Ok(read(side, aliases)
                    .map_err(Into::into)?
                    .map(|values| FieldValues::Column(values.into_iter().map(canonical).collect())))
            };
            let columns = [values(0)?, values(1)?];
            let assertion = assertion.map(|value| canonical(value.to_owned()));
            for (side, values) in columns.iter().enumerate() {
                if let Some(values) = values {
                    if !values.valid(column_counts[side], |value| {
                        !value.trim().is_empty()
                            && assertion
                                .as_deref()
                                .is_none_or(|expected| expected == value)
                    }) {
                        return Err(format!(
                            "invalid or incompatible {field} metadata on join input {}",
                            side + 1
                        )
                        .into());
                    }
                } else if require_stored && assertion.is_some() && !self.allow_unverified {
                    return Err(format!("missing {field} on join input {} (use --allow-unverified-metadata to trust declarations)", side + 1).into());
                }
            }

            if matches!(field, "measurement_state" | "measurement_unit") {
                let [left, right] = columns
                    .each_ref()
                    .map(|values| values.as_ref().and_then(FieldValues::uniform));
                if let (Some(left), Some(right)) = (left, right)
                    && left != right
                {
                    return Err(format!("incompatible {field} on selected slots").into());
                }
                let common = assertion.clone().or_else(|| match (left, right) {
                    (Some(left), Some(right)) if left == right => Some(left.to_owned()),
                    _ => None,
                });
                if field == "measurement_state" {
                    output.state = common;
                } else {
                    output.unit = common;
                }
            }
            // Horizontal joins stack different feature keys.
            if axes.axis == Axis::Rows {
                match columns {
                    [Some(left), Some(right)] => axes.check_shared_values(field, &left, &right)?,
                    [Some(_), None] | [None, Some(_)]
                        if !self.allow_unverified && assertion.is_none() && field != "gene_ids" =>
                    {
                        return Err(format!("only one input provides {field} metadata").into());
                    }
                    _ => {}
                }
            }
        }
        Ok(
            (output.state.is_some() || output.unit.is_some() || schema.iter().any(Option::is_some))
                .then_some(output),
        )
    }
}

impl JoinKeys<'_> {
    pub(crate) fn validate(self, join: Join) -> Result<(), Error> {
        if self.left.is_some() != self.right.is_some() {
            return Err(Error::InvalidStructure("both join keys must be specified"));
        }
        if self.left.is_some() && join == Join::Positional {
            return Err(Error::InvalidStructure("positional joins cannot use keys"));
        }
        Ok(())
    }
}

pub(crate) fn validate_key_name(name: &str) -> Result<(), Error> {
    if name.trim().is_empty() || name.contains(['/', '\\', '\0']) || matches!(name, "." | "..") {
        return Err(Error::InvalidStructure("invalid AnnData axis key name"));
    }
    Ok(())
}

pub(crate) fn decode_key_categories(
    categories: &[String],
    codes: Vec<i64>,
) -> Result<Vec<String>, Error> {
    codes
        .into_iter()
        .map(|code| {
            usize::try_from(code)
                .ok()
                .and_then(|index| categories.get(index))
                .cloned()
                .ok_or(Error::InvalidStructure(
                    "missing or invalid categorical axis key",
                ))
        })
        .collect()
}
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Join {
    #[default]
    Exact,
    Inner,
    Outer,
    Positional,
}

/// Shared labels follow the left input, then right-only labels for outer joins.
/// Unmatched positions are implicit zeros. Positional joins do not read labels.
#[derive(Debug)]
pub struct Alignment {
    pub labels: Vec<String>,
    pub(crate) left: Vec<Option<u64>>,
    pub(crate) right: Vec<Option<u64>>,
}
impl Alignment {
    pub fn new(
        left: Vec<String>,
        right: Vec<String>,
        join: Join,
        limit: usize,
    ) -> Result<Option<Self>, Error> {
        if join == Join::Positional {
            return Ok(None);
        }
        fn index(labels: &[String]) -> Result<HashMap<&str, usize>, Error> {
            let mut result = HashMap::new();
            for (i, label) in labels.iter().enumerate() {
                if label.trim().is_empty() || result.insert(label.as_str(), i).is_some() {
                    return Err(Error::InvalidStructure(
                        "alignment requires unique nonempty axis labels",
                    ));
                }
            }
            Ok(result)
        }
        if left.len().max(right.len()) > limit {
            return Err(Error::LimitExceeded("alignment length"));
        }
        if join == Join::Exact && left != right {
            return Err(Error::InvalidStructure(
                "exact join requires identical ordered axis labels",
            ));
        }
        let lhs = index(&left)?;
        let rhs = index(&right)?;
        let mut labels = Vec::new();
        let mut l = vec![None; left.len()];
        let mut r = vec![None; right.len()];
        for (i, label) in left.iter().enumerate() {
            let j = rhs.get(label.as_str());
            if join == Join::Inner && j.is_none() {
                continue;
            }
            let pos = Some(labels.len() as u64);
            l[i] = pos;
            if let Some(&j) = j {
                r[j] = pos;
            }
            labels.push(label.clone());
        }
        if join == Join::Outer {
            for (j, label) in right.iter().enumerate() {
                if lhs.contains_key(label.as_str()) {
                    continue;
                }
                if labels.len() == limit {
                    return Err(Error::LimitExceeded("outer join axis length"));
                }
                r[j] = Some(labels.len() as u64);
                labels.push(label.clone());
            }
        }
        Ok(Some(Self {
            labels,
            left: l,
            right: r,
        }))
    }
}

/// Treatment of coordinates absent because the inputs have different axis keys.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FillPolicy {
    #[default]
    Reject,
    Zero,
    Missing,
}

/// Metadata of a joined matrix. The coverage vectors have one flag per shared
/// identifier and input. For a missing-fill join, an implicit value is missing
/// when its stacked identifier's source has no coverage of that shared key.
#[derive(Debug)]
pub struct ConcatenationAxes {
    pub axis: Axis,
    pub shared: Vec<String>,
    pub stacked: Vec<String>,
    pub original_ids: Vec<String>,
    pub left_len: usize,
    pub coverage: [Vec<bool>; 2],
    pub fill: FillPolicy,
    /// Each flag records explicit zero imputation of that source's existing coverage.
    pub(crate) zero_imputed_inputs: [bool; 2],
    pub(crate) composed_inputs: [bool; 2],
    pub(crate) measurement: Option<crate::anndata::SlotMeasurement>,
    pub(crate) shared_positions: Option<[Vec<Option<u64>>; 2]>,
}

impl ConcatenationAxes {
    pub fn labels(&self, axis: Axis) -> &[String] {
        if axis == self.axis {
            &self.stacked
        } else {
            &self.shared
        }
    }

    pub fn zero_imputed_inputs(&self) -> [bool; 2] {
        self.zero_imputed_inputs
    }

    pub fn source(&self, position: usize) -> &'static str {
        if position < self.left_len {
            "left"
        } else {
            "right"
        }
    }

    fn check_shared_values(
        &self,
        field: &str,
        left: &FieldValues,
        right: &FieldValues,
    ) -> Result<(), crate::BackedError> {
        let mismatch = if let Some([left_map, right_map]) = &self.shared_positions {
            let mut expected = vec![None; self.shared.len()];
            for (source, position) in left_map.iter().enumerate() {
                if let Some(position) = position {
                    expected[*position as usize] = Some(left.get(source));
                }
            }
            right_map.iter().enumerate().find_map(|(source, position)| {
                let position = position.as_ref().copied()? as usize;
                expected[position]
                    .filter(|prior| *prior != right.get(source))
                    .map(|_| position)
            })
        } else {
            (0..self.shared.len()).find(|&index| left.get(index) != right.get(index))
        };
        if let Some(position) = mismatch {
            return Err(format!(
                "conflicting metadata at axis key {:?} ({field})",
                self.shared[position]
            )
            .into());
        }
        Ok(())
    }

    pub(crate) fn new(
        stacked: [Vec<String>; 2],
        [left_shared, right_shared]: [Vec<String>; 2],
        [left_shape, right_shape]: [Shape; 2],
        options: crate::ConcatenateOptions<'_>,
        axis_limit: usize,
    ) -> Result<(Self, Option<Alignment>), Error> {
        let (left_along, left_across) = options.axis.order(left_shape.rows, left_shape.cols);
        let (right_along, right_across) = options.axis.order(right_shape.rows, right_shape.cols);
        if (stacked[0].len() as u64, left_shared.len() as u64) != (left_along, left_across)
            || (stacked[1].len() as u64, right_shared.len() as u64) != (right_along, right_across)
        {
            return Err(Error::InvalidStructure(
                "axis labels do not match matrix dimensions",
            ));
        }
        let alignment =
            Alignment::new(left_shared.clone(), right_shared, options.join, axis_limit)?;
        let shared = if let Some(alignment) = &alignment {
            alignment.labels.clone()
        } else {
            if left_across != right_across {
                return Err(Error::ShapeMismatch {
                    left: left_shape,
                    right: right_shape,
                });
            }
            left_shared
        };
        let mut coverage = [vec![false; shared.len()], vec![false; shared.len()]];
        if let Some(alignment) = &alignment {
            for (covered, mapping) in coverage.iter_mut().zip([&alignment.left, &alignment.right]) {
                for position in mapping.iter().flatten() {
                    covered[*position as usize] = true;
                }
            }
        } else {
            coverage.iter_mut().for_each(|covered| covered.fill(true));
        }
        if options.fill == FillPolicy::Reject
            && coverage.iter().any(|covered| covered.contains(&false))
        {
            return Err(Error::InvalidStructure(
                "join requires an explicit fill policy for absent keys",
            ));
        }
        let total = stacked[0]
            .len()
            .checked_add(stacked[1].len())
            .ok_or(Error::Overflow("concatenated axis length"))?;
        if total > axis_limit {
            return Err(Error::LimitExceeded("concatenated axis length"));
        }
        let left_len = stacked[0].len();
        let mut joined_ids = Vec::with_capacity(total);
        let mut original_ids = Vec::with_capacity(total);
        for (source, ids) in ["left", "right"].into_iter().zip(stacked) {
            let mut seen = HashSet::with_capacity(ids.len());
            for id in &ids {
                if id.trim().is_empty() || !seen.insert(id.as_str()) {
                    return Err(Error::InvalidStructure(
                        "stacked axis requires unique nonempty identifiers per input",
                    ));
                }
                joined_ids.push(format!("{source}:{id}"));
            }
            original_ids.extend(ids);
        }
        Ok((
            Self {
                axis: options.axis,
                shared,
                stacked: joined_ids,
                original_ids,
                left_len,
                coverage,
                fill: options.fill,
                zero_imputed_inputs: [false; 2],
                composed_inputs: [false; 2],
                measurement: None,
                shared_positions: alignment
                    .as_ref()
                    .map(|a| [a.left.clone(), a.right.clone()]),
            },
            alignment,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ordered_alignment_rejects_ambiguity_and_bounds_the_union() {
        let labels = |s: &str| s.split(',').map(str::to_owned).collect();
        let join = |mode, limit| Alignment::new(labels("b,a"), labels("a,c,b"), mode, limit);
        assert!(join(Join::Exact, 3).is_err());
        let outer = join(Join::Outer, 3).unwrap().unwrap();
        assert_eq!(outer.labels, ["b", "a", "c"]);
        assert_eq!(outer.right, [Some(1), Some(2), Some(0)]);
        assert_eq!(
            join(Join::Inner, 3).unwrap().unwrap().right,
            [Some(1), None, Some(0)]
        );
        assert!(Alignment::new(labels("a,b"), labels("b,c"), Join::Outer, 2).is_err());
        for s in ["a,a", "a,"] {
            assert!(Alignment::new(labels(s), labels(s), Join::Exact, 2).is_err());
        }
        assert!(join(Join::Positional, 0).unwrap().is_none());
    }
}

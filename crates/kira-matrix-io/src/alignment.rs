//! Alignment of the shared axis in an annotated concatenation.
use crate::Error;

/// Optional names of text columns to use in place of the AnnData indices.
/// Both names must refer to identifiers in the same namespace.
#[derive(Clone, Copy, Default)]
pub struct JoinKeys<'a> {
    pub left: Option<&'a str>,
    pub right: Option<&'a str>,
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

use std::collections::{BTreeMap, HashSet};

use crate::{Error, Index, SparseMatrix, Value};

mod provenance;
mod typed;
pub use provenance::{LayerProvenance, LayerSource, MeasurementUnit, ScaleEvidence};
pub use typed::TypedMatrixLayer;

/// A typed metadata field. Missing annotations are represented by None.
#[derive(Clone, Debug, PartialEq)]
pub enum MetadataColumn {
    Text(Vec<Option<String>>),
    Integer(Vec<Option<i64>>),
    Real(Vec<Option<f64>>),
    Boolean(Vec<Option<bool>>),
}

impl MetadataColumn {
    fn len(&self) -> usize {
        match self {
            Self::Text(values) => values.len(),
            Self::Integer(values) => values.len(),
            Self::Real(values) => values.len(),
            Self::Boolean(values) => values.len(),
        }
    }

    fn select(&self, positions: &[u64]) -> Result<Self, Error> {
        fn values<T: Clone>(source: &[T], positions: &[u64]) -> Result<Vec<T>, Error> {
            let mut selected = crate::capacity(positions.len())?;
            for &index in positions {
                selected.push(source[index as usize].clone());
            }
            Ok(selected)
        }
        Ok(match self {
            Self::Text(column) => Self::Text(values(column, positions)?),
            Self::Integer(column) => Self::Integer(values(column, positions)?),
            Self::Real(column) => Self::Real(values(column, positions)?),
            Self::Boolean(column) => Self::Boolean(values(column, positions)?),
        })
    }
}

/// Stable, unique identifiers and aligned metadata columns for one axis.
#[derive(Clone, Debug, PartialEq)]
pub struct AxisMetadata {
    ids: Vec<String>,
    fields: BTreeMap<String, MetadataColumn>,
}

impl AxisMetadata {
    pub fn new(ids: Vec<String>, fields: BTreeMap<String, MetadataColumn>) -> Result<Self, Error> {
        let mut seen = HashSet::new();
        seen.try_reserve(ids.len()).map_err(|_| Error::Allocation)?;
        for id in &ids {
            if id.is_empty() || !seen.insert(id.as_str()) {
                return Err(Error::InvalidStructure(
                    "axis identifiers must be nonempty and unique",
                ));
            }
        }
        if fields
            .iter()
            .any(|(name, field)| name.is_empty() || field.len() != ids.len())
        {
            return Err(Error::InvalidStructure(
                "metadata columns require a name and one item per axis identifier",
            ));
        }
        if fields.values().any(|field| matches!(field, MetadataColumn::Real(values) if values.iter().flatten().any(|value| !value.is_finite()))) {
            return Err(Error::InvalidValue("metadata real values must be finite or explicitly missing"));
        }
        Ok(Self { ids, fields })
    }

    pub fn ids(&self) -> &[String] {
        &self.ids
    }
    pub fn fields(&self) -> &BTreeMap<String, MetadataColumn> {
        &self.fields
    }

    pub fn select(&self, positions: &[u64]) -> Result<Self, Error> {
        let mut ids = crate::capacity(positions.len())?;
        for &position in positions {
            let index = usize::try_from(position).map_err(|_| Error::Overflow("metadata index"))?;
            ids.push(
                self.ids
                    .get(index)
                    .ok_or(Error::InvalidStructure(
                        "metadata index outside source axis",
                    ))?
                    .clone(),
            );
        }
        let fields = self
            .fields
            .iter()
            .map(|(name, field)| Ok((name.clone(), field.select(positions)?)))
            .collect::<Result<_, Error>>()?;
        Self::new(ids, fields)
    }
}

/// Declared numerical meaning, independent of storage dtype.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MatrixState {
    Counts,
    FractionalCounts,
    Normalized,
    LogTransformed,
    Standardized,
    Binary,
    General,
}

pub struct MatrixLayer<T, I = u64, P = u64> {
    pub matrix: SparseMatrix<T, I, P>,
    pub state: MatrixState,
    pub provenance: Option<LayerProvenance>,
}

impl<T, I, P> MatrixLayer<T, I, P> {
    /// Sets the layer state from the explicit source declaration.
    pub fn from_source(matrix: SparseMatrix<T, I, P>, provenance: LayerProvenance) -> Self {
        Self {
            state: provenance.source_state(),
            matrix,
            provenance: Some(provenance),
        }
    }
}

impl<T: Value, I: Index, P: Index> MatrixLayer<T, I, P> {
    fn select(
        &self,
        obs: &[u64],
        var: &[u64],
        max_entries: usize,
    ) -> Result<MatrixLayer<T>, Error> {
        Ok(MatrixLayer {
            matrix: self.matrix.view().select(obs, var, max_entries)?,
            state: self.state,
            provenance: self.provenance.clone(),
        })
    }
}

/// A mathematical observations-by-variables matrix and independent layers.
/// Missing coordinates may be recorded separately from numerical zeros.
pub struct AnnotatedMatrix<T, I = u64, P = u64> {
    primary: MatrixLayer<T, I, P>,
    obs: AxisMetadata,
    var: AxisMetadata,
    layers: BTreeMap<String, TypedMatrixLayer<I, P>>,
    missing: Option<SparseMatrix<bool, I, P>>,
}

impl<T: Value, I: Index, P: Index> AnnotatedMatrix<T, I, P> {
    pub fn new(
        primary: MatrixLayer<T, I, P>,
        obs: AxisMetadata,
        var: AxisMetadata,
        missing: Option<SparseMatrix<bool, I, P>>,
    ) -> Result<Self, Error> {
        let shape = primary.matrix.view().shape();
        let metadata_shape = crate::Shape::new(obs.ids.len() as u64, var.ids.len() as u64);
        if shape != metadata_shape {
            return Err(Error::ShapeMismatch {
                left: shape,
                right: metadata_shape,
            });
        }
        if let Some(mask) = &missing {
            let mask_shape = mask.view().shape();
            if shape != mask_shape {
                return Err(Error::ShapeMismatch {
                    left: shape,
                    right: mask_shape,
                });
            }
        }
        Ok(Self {
            primary,
            obs,
            var,
            layers: BTreeMap::new(),
            missing,
        })
    }

    pub fn primary(&self) -> &MatrixLayer<T, I, P> {
        &self.primary
    }
    pub fn obs(&self) -> &AxisMetadata {
        &self.obs
    }
    pub fn var(&self) -> &AxisMetadata {
        &self.var
    }
    pub fn layers(&self) -> &BTreeMap<String, TypedMatrixLayer<I, P>> {
        &self.layers
    }
    pub fn missing(&self) -> Option<&SparseMatrix<bool, I, P>> {
        self.missing.as_ref()
    }

    pub fn insert_layer(
        &mut self,
        name: String,
        layer: impl Into<TypedMatrixLayer<I, P>>,
    ) -> Result<(), Error> {
        if name.is_empty() || self.layers.contains_key(&name) {
            return Err(Error::InvalidStructure(
                "layer names must be nonempty and unique",
            ));
        }
        let primary_shape = self.primary.matrix.view().shape();
        let layer = layer.into();
        let layer_shape = layer.shape();
        if primary_shape != layer_shape {
            return Err(Error::ShapeMismatch {
                left: primary_shape,
                right: layer_shape,
            });
        }
        self.layers.insert(name, layer);
        Ok(())
    }

    /// Reindexes the primary matrix, every named layer, labels and the
    /// missing-value mask together. Axis identifiers must remain unique.
    pub fn select(
        &self,
        obs: &[u64],
        var: &[u64],
        max_entries: usize,
    ) -> Result<AnnotatedMatrix<T>, Error> {
        let obs_metadata = self.obs.select(obs)?;
        let var_metadata = self.var.select(var)?;
        let missing = self
            .missing
            .as_ref()
            .map(|mask| mask.view().select(obs, var, max_entries))
            .transpose()?;
        let mut dataset = AnnotatedMatrix::new(
            self.primary.select(obs, var, max_entries)?,
            obs_metadata,
            var_metadata,
            missing,
        )?;
        for (name, layer) in &self.layers {
            dataset.insert_layer(name.clone(), layer.select(obs, var, max_entries)?)?;
        }
        Ok(dataset)
    }
}

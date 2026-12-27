use kira_matrix_core::Error;

/// Numerical matrix slot in an AnnData dataset.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MatrixSlot<'a> {
    X,
    RawX,
    Layer(&'a str),
}

impl<'a> MatrixSlot<'a> {
    /// The variable annotations belonging to this matrix slot.
    pub fn var_path(self) -> &'static str {
        match self {
            Self::RawX => "raw/var",
            Self::X | Self::Layer(_) => "var",
        }
    }

    /// Format a link for an HDF5 reader that supports nested layer names.
    /// This is an HDF5 lookup key and must never be used as a filesystem path.
    pub fn hdf5_lookup_path(self) -> String {
        match self {
            Self::X => "X".to_owned(),
            Self::RawX => "raw/X".to_owned(),
            Self::Layer(name) => format!("layers/{name}"),
        }
    }

    /// A validated single-component layer name for matrix exchange and writes.
    pub fn path(self) -> Result<String, Error> {
        if let Self::Layer(name) = self
            && (name.is_empty() || name.contains(['/', '\\', '\0']) || matches!(name, "." | ".."))
        {
            return Err(Error::InvalidStructure("invalid AnnData layer name"));
        }
        Ok(self.hdf5_lookup_path())
    }
}

/// Operation and arguments recorded in an AnnData copy containing derived data.
#[derive(Clone, Copy)]
pub struct LayerTransform<'a> {
    pub operation: &'a str,
    pub parameters: &'a str,
    pub source_state: Option<&'a str>,
    pub source_unit: Option<&'a str>,
}
/// A sparse replacement policy for an axis-preserving AnnData copy.
#[derive(Clone, Copy)]
pub struct SparseEdit<'a> {
    pub source: MatrixSlot<'a>,
    pub target: MatrixSlot<'a>,
    pub overwrite: bool,
    pub transform: Option<LayerTransform<'a>>,
}

/// Numerical matrix slot in an AnnData dataset.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MatrixSlot<'a> {
    X,
    RawX,
    Layer(&'a str),
}

#[cfg(any(feature = "hdf5", feature = "zarr"))]
impl<'a> MatrixSlot<'a> {
    pub(crate) fn path(self) -> Result<String, crate::Error> {
        Ok(match self {
            Self::X => "X".to_owned(),
            Self::RawX => "raw/X".to_owned(),
            Self::Layer(name)
                if !name.is_empty()
                    && !name.contains(['/', '\\', '\0'])
                    && !matches!(name, "." | "..") =>
            {
                format!("layers/{name}")
            }
            Self::Layer(_) => {
                return Err(crate::Error::InvalidStructure("invalid AnnData layer name"));
            }
        })
    }
}

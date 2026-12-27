use super::{LayerProvenance, MatrixLayer, MatrixState, MeasurementCoverage};
use crate::{DType, Error, Index, Shape, SparseMatrix};

macro_rules! typed_layers {
    ($($kind:ident => $scalar:ty),+ $(,)?) => {
        /// A sparse layer with a runtime-selected scalar type and independent structure.
        pub enum TypedMatrixLayer<I = u64, P = u64> {
            $($kind(MatrixLayer<$scalar, I, P>)),+
        }

        $(
            impl<I, P> From<MatrixLayer<$scalar, I, P>> for TypedMatrixLayer<I, P> {
                fn from(layer: MatrixLayer<$scalar, I, P>) -> Self {
                    Self::$kind(layer)
                }
            }
        )+

        impl<I: Index, P: Index> TypedMatrixLayer<I, P> {
            pub fn stored_entries(&self)->usize{
                match self {$(Self::$kind(layer)=> layer.stored_entries()),+}
            }
            pub fn dtype(&self) -> DType {
                match self {
                    $(Self::$kind(_) => DType::$kind),+
                }
            }

            pub fn shape(&self) -> Shape {
                match self {
                    $(Self::$kind(layer) => layer.matrix().view().shape()),+
                }
            }

            pub fn coverage(&self) -> Option<&MeasurementCoverage> {
                match self {
                    $(Self::$kind(layer) => layer.coverage()),+
                }
            }

            pub fn missing(&self) -> Option<&SparseMatrix<bool, I, P>> {
                match self {
                    $(Self::$kind(layer) => layer.missing()),+
                }
            }

            pub fn with_missing(self, mask: SparseMatrix<bool, I, P>) -> Result<Self, Error> {
                match self {
                    $(Self::$kind(layer) => layer.with_missing(mask).map(Self::$kind)),+
                }
            }

            pub fn state(&self) -> MatrixState {
                match self {
                    $(Self::$kind(layer) => layer.state()),+
                }
            }

            pub fn provenance(&self) -> Option<&LayerProvenance> {
                match self {
                    $(Self::$kind(layer) => layer.provenance()),+
                }
            }

            pub fn select(
                &self,
                obs: &[u64],
                var: &[u64],
                max_entries: usize,
            ) -> Result<TypedMatrixLayer, Error> {
                match self {
                    $(Self::$kind(layer) => {
                        layer.select(obs, var, max_entries).map(TypedMatrixLayer::$kind)
                    }),+
                }
            }
        }
    };
}

typed_layers!(
    Bool => bool,
    U8 => u8,
    U16 => u16,
    U32 => u32,
    U64 => u64,
    I32 => i32,
    I64 => i64,
    F32 => f32,
    F64 => f64,
);

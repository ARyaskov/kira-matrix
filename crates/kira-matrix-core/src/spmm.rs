use std::num::NonZeroUsize;

use crate::{Error, ExactFloat, Index, Layout, Shape, SparseView, check_hardware, filled};

/// Multiplies CSR by a dense row-major f64 matrix. The output is
/// row-major and may use at most `max_output_entries` elements.
///
/// Accumulation follows canonical CSR order with separate multiply and add.
/// Input integers must be exactly representable in f64 before multiplication.
pub fn spmm<T: ExactFloat, I: Index, P: Index>(
    matrix: SparseView<'_, T, I, P>,
    right: &[f64],
    right_cols: usize,
    max_output_entries: usize,
) -> Result<Vec<f64>, Error> {
    let kernel = RowKernel::new()?;
    let mut output = spmm_output(matrix, right, right_cols, max_output_entries)?;
    if right_cols != 0 {
        multiply_rows(matrix, right, right_cols, &kernel, 0, &mut output)?;
    }
    Ok(output)
}

/// Multiplies CSR by a dense row-major panel with a bounded number of
/// threads. Each result uses the same accumulation order as `spmm`.
pub fn spmm_parallel<T: ExactFloat + Sync, I: Index + Sync, P: Index + Sync>(
    matrix: SparseView<'_, T, I, P>,
    right: &[f64],
    right_cols: usize,
    max_output_entries: usize,
    workers: NonZeroUsize,
) -> Result<Vec<f64>, Error> {
    let kernel = RowKernel::new()?;
    let mut output = spmm_output(matrix, right, right_cols, max_output_entries)?;
    if right_cols != 0 {
        crate::parallel::for_each_chunk_mut(
            &mut output,
            right_cols,
            matrix.indptr(),
            65_536,
            workers,
            |start, output| multiply_rows(matrix, right, right_cols, &kernel, start, output),
        )?;
    }
    Ok(output)
}

fn spmm_output<T: ExactFloat, I: Index, P: Index>(
    matrix: SparseView<'_, T, I, P>,
    right: &[f64],
    right_cols: usize,
    max_output_entries: usize,
) -> Result<Vec<f64>, Error> {
    if matrix.layout() != Layout::Csr {
        return Err(Error::InvalidStructure(
            "sparse-dense multiplication requires CSR input",
        ));
    }
    let rows = matrix.indptr().len() - 1;
    let size = rows
        .checked_mul(right_cols)
        .ok_or(Error::Overflow("dense output length"))?;
    if size > max_output_entries {
        return Err(Error::LimitExceeded("dense product output entries"));
    }
    if (matrix.shape().cols as u128) * (right_cols as u128) != right.len() as u128 {
        return Err(Error::ShapeMismatch {
            left: matrix.shape(),
            right: Shape::new(0, right_cols as u64),
        });
    }
    if right.iter().any(|value| !value.is_finite()) {
        return Err(Error::InvalidValue("nonfinite dense input"));
    }
    filled(size, 0.0)
}

fn multiply_rows<T: ExactFloat, I: Index, P: Index>(
    matrix: SparseView<'_, T, I, P>,
    right: &[f64],
    right_cols: usize,
    kernel: &RowKernel,
    start: usize,
    output: &mut [f64],
) -> Result<(), Error> {
    for (row, segment) in (start..).zip(output.chunks_exact_mut(right_cols)) {
        let (cols, values) = matrix.segment(row).expect("validated row");
        for (&col, &value) in cols.iter().zip(values) {
            let offset = col.to_u64() as usize * right_cols;
            kernel.add_scaled(
                segment,
                &right[offset..offset + right_cols],
                value.exact_f64()?,
            );
        }
        if segment.iter().any(|value| !value.is_finite()) {
            return Err(Error::Overflow("dense product arithmetic"));
        }
    }
    Ok(())
}

/// Capability checked once before a matrix traversal.
pub struct RowKernel(());

impl RowKernel {
    pub fn new() -> Result<Self, Error> {
        check_hardware()?;
        Ok(Self(()))
    }

    pub fn add_scaled(&self, dst: &mut [f64], src: &[f64], scale: f64) {
        assert_eq!(dst.len(), src.len());
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            // SAFETY: construction checks the target feature and the assertion checks lengths.
            // The mutable destination cannot alias the source.
            let processed = unsafe { vector_prefix(dst, src, scale) };
            for (dest, &value) in dst[processed..].iter_mut().zip(&src[processed..]) {
                *dest += value * scale;
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            let _ = (dst, src, scale);
            unreachable!("unsupported hardware is rejected by spmm");
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn vector_prefix(dst: &mut [f64], src: &[f64], scale: f64) -> usize {
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_set1_pd, _mm256_storeu_pd,
    };
    let scale = _mm256_set1_pd(scale);
    let prefix = dst.len() / 4 * 4;
    for i in (0..prefix).step_by(4) {
        // SAFETY: each i identifies four accessible elements in both slices.
        // Unaligned load/store instructions accept their native alignment.
        unsafe {
            let dest = dst.as_mut_ptr().add(i);
            let lhs = _mm256_loadu_pd(dest);
            let rhs = _mm256_loadu_pd(src.as_ptr().add(i));
            _mm256_storeu_pd(dest, _mm256_add_pd(lhs, _mm256_mul_pd(rhs, scale)));
        }
    }
    prefix
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn vector_prefix(dst: &mut [f64], src: &[f64], scale: f64) -> usize {
    use std::arch::aarch64::{vaddq_f64, vdupq_n_f64, vld1q_f64, vmulq_f64, vst1q_f64};
    let scale = vdupq_n_f64(scale);
    let prefix = dst.len() / 2 * 2;
    for i in (0..prefix).step_by(2) {
        // SAFETY: each i identifies two accessible f64 elements in both
        // slices, and Advanced SIMD loads/stores accept their alignment.
        unsafe {
            let dest = dst.as_mut_ptr().add(i);
            let lhs = vld1q_f64(dest);
            let rhs = vld1q_f64(src.as_ptr().add(i));
            vst1q_f64(dest, vaddq_f64(lhs, vmulq_f64(rhs, scale)));
        }
    }
    prefix
}

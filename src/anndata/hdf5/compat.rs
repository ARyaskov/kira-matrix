//! Opt-in UTF-8 storage for AnnData's HDF5 record decoder.

use crate::anndata::{ArrayData, TransferError, stream::Dtype};
use crate::capacity;

/// Rewrites fixed UTF-8 fields of a compound dtype. AnnData decodes top-level
/// variable-length string fields and exposes string subarrays as UTF-8 bytes.
pub(super) fn prepare(dtype: &mut Dtype) -> Result<bool, TransferError> {
    let Dtype::Record(fields) = dtype else {
        return Ok(false);
    };
    let mut changed = false;
    for field in fields {
        let element = match &mut field.dtype {
            Dtype::Subarray { dtype, .. } => dtype.as_mut(),
            dtype => dtype,
        };
        if matches!(element, Dtype::FixedText { utf8: true, .. }) {
            *element = Dtype::Text;
            changed = true;
        } else if contains_fixed_utf8(element) {
            return Err(unsupported(&field.name));
        }
    }
    Ok(changed)
}

fn contains_fixed_utf8(dtype: &Dtype) -> bool {
    match dtype {
        Dtype::FixedText { utf8, .. } => *utf8,
        Dtype::Record(fields) => fields.iter().any(|field| contains_fixed_utf8(&field.dtype)),
        Dtype::Subarray { dtype, .. } => contains_fixed_utf8(dtype),
        _ => false,
    }
}

fn unsupported(field: &str) -> TransferError {
    format!("AnnData-compatible HDF5 cannot represent nested fixed UTF-8 in field {field:?}").into()
}

pub(super) fn rewrite(record: &mut ArrayData) -> Result<(), TransferError> {
    let ArrayData::Record { fields, .. } = record else {
        return Err("expected a compound block for AnnData-compatible HDF5".into());
    };
    for (field, data) in fields {
        let data = match data {
            ArrayData::Subarray { values, .. } => values.as_mut(),
            data => data,
        };
        if let ArrayData::FixedText {
            width,
            utf8: true,
            bytes,
        } = data
        {
            *data = decode(*width, bytes).map_err(|error| format!("field {field:?}: {error}"))?;
        }
    }
    Ok(())
}

fn decode(width: usize, bytes: &[u8]) -> Result<ArrayData, TransferError> {
    if width == 0 || !bytes.len().is_multiple_of(width) {
        return Err("invalid fixed UTF-8 block width".into());
    }
    let mut values = capacity(bytes.len() / width)?;
    for value in bytes.chunks_exact(width) {
        let length = value
            .iter()
            .rposition(|&byte| byte != 0)
            .map_or(0, |last| last + 1);
        let value = &value[..length];
        if value.contains(&0) {
            return Err("fixed UTF-8 with an embedded NUL cannot be written as a variable-length HDF5 string".into());
        }
        values.push(std::str::from_utf8(value)?.to_owned());
    }
    Ok(ArrayData::Text(values))
}

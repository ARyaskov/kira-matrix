# Numeric types

Values support bool, u8, u16, u32, u64, i32, i64, f32 and f64. Accumulators widen bool and compact unsigned integers to u64, signed integers to i64, and f32 to f64. Arithmetic can return overflow when the widened dtype is exceeded. Matrix Market streaming totals accumulate in i128.

Index and offset widths are independent u32/u64 types. CLI matrix exchange uses u64 structures internally when required and validates file-specific index range before writing. SciPy NPZ output uses signed i64 indexes and offsets. Exact casts require integer range, preserve fractions for floating targets, and reject values that round during narrowing.

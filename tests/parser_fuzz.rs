use std::io::Cursor;

use kira_matrix::market::{MarketOptions, read_matrix_market};

fn mutations(seed: &[u8], budget: usize, mut check: impl FnMut(&[u8])) {
    let mut state = 94143_u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut bytes = Vec::with_capacity(seed.len());
    for iteration in 0..budget {
        bytes.clear();
        bytes.extend_from_slice(seed);
        if iteration % 4 == 0 {
            bytes.truncate(next() as usize % bytes.len());
        } else {
            for _ in 0..(1 + next() % 7) {
                let position = next() as usize % bytes.len();
                bytes[position] ^= next() as u8;
            }
        }
        check(&bytes);
    }
}

fn budget() -> usize {
    std::env::var("KIRA_MATRIX_FUZZ_CASES")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(256)
}

#[test]
fn mutated_coordinate_records_have_structured_outcomes() {
    let seed = b"%%MatrixMarket matrix coordinate real symmetric\n% description\n3 3 4\n1 1 -3.2\n3 2 1e-7\n3 2 0\n3 3 1.25\n";
    let options = MarketOptions {
        max_entries: 32,
        max_major_dimension: 32,
        ..MarketOptions::default()
    };
    mutations(seed, budget(), |bytes| {
        let _ = read_matrix_market(Cursor::new(bytes), options);
    });
}

#[cfg(feature = "npz")]
#[test]
fn mutated_sparse_archives_have_structured_outcomes() {
    use kira_matrix::npz::{NpzLimits, NpzStorage, read_npz, write_npz};
    use kira_matrix::{DuplicatePolicy, Layout, Shape, SparseMatrix, ZeroPolicy};
    let matrix = SparseMatrix::new(
        Shape::new(2, 3),
        Layout::Csr,
        vec![0_u64, 1, 2],
        vec![0_u32, 2],
        vec![0, (1_u64 << 53) + 1],
    )
    .unwrap();
    let seed = write_npz(Cursor::new(Vec::new()), matrix.view(), NpzStorage::Csr)
        .unwrap()
        .into_inner();
    let limits = NpzLimits {
        archive_bytes: 64 << 10,
        uncompressed_bytes: 64 << 10,
        max_entries: 32,
        max_segments: 32,
        ..NpzLimits::default()
    };
    mutations(&seed, budget(), |bytes| {
        let _ = read_npz(
            Cursor::new(bytes),
            limits,
            DuplicatePolicy::Reject,
            ZeroPolicy::Keep,
        );
    });
}

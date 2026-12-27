use std::num::NonZeroUsize;

use kira_matrix::{
    Axis, CooMatrix, DuplicatePolicy, Index, Layout, Shape, Value, ZeroPolicy,
    dataset::MaskedMatrixView,
};

fn cases<
    I: Index + Sync + std::fmt::Debug,
    P: Index + Sync + std::fmt::Debug,
    T: Value<Sum = u64> + From<u8> + Sync,
>() {
    let mut seed = 2718_u64;
    let mut next = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        seed >> 32
    };
    for case in 0..48 {
        let rows = next() as usize % 9;
        let cols = next() as usize % 11;
        let dense: Vec<Vec<_>> = (0..rows)
            .map(|_| {
                (0..cols)
                    .map(|_| (next() % (1 + case % 17)) as u8)
                    .collect()
            })
            .collect();
        let mut entries = Vec::new();
        let mut mask = Vec::new();
        let mut expected_mask = vec![vec![false; cols]; rows];
        for (row, values) in dense.iter().enumerate() {
            for (col, &value) in values.iter().enumerate() {
                let i = I::from_u64(row as u64).unwrap();
                let j = I::from_u64(col as u64).unwrap();
                if value != 0 || next().is_multiple_of(2) {
                    entries.push((i, j, T::from(value)));
                }
                if next().is_multiple_of(5) {
                    expected_mask[row][col] = true;
                    mask.push((i, j, true));
                }
            }
        }
        entries.reverse();
        let shape = Shape::new(rows as u64, cols as u64);
        let canonical = CooMatrix::new(shape, entries)
            .unwrap()
            .compress(Layout::Csr, DuplicatePolicy::Reject, ZeroPolicy::Keep)
            .unwrap();
        let source = canonical.view().to_layout::<I, P>(Layout::Csr).unwrap();
        let csc = source.view().to_layout::<I, P>(Layout::Csc).unwrap();
        let roundtrip = csc.view().to_layout::<I, P>(Layout::Csr).unwrap();
        assert_eq!(
            source.view().indptr(),
            roundtrip.view().indptr(),
            "case {case}"
        );
        assert_eq!(
            source.view().indices(),
            roundtrip.view().indices(),
            "case {case}"
        );
        let mask = CooMatrix::new(shape, mask)
            .unwrap()
            .compress(Layout::Csc, DuplicatePolicy::Reject, ZeroPolicy::Keep)
            .unwrap();
        let mask = mask.view().to_layout::<I, P>(Layout::Csc).unwrap();
        for view in [source.view(), csc.view()] {
            let row_sums: Vec<_> = dense
                .iter()
                .map(|row| row.iter().map(|&v| u64::from(v)).sum::<u64>())
                .collect();
            let total = row_sums.iter().sum::<u64>();
            assert_eq!(view.sum().unwrap(), total, "case {case}");
            assert_eq!(view.transpose().sum().unwrap(), total, "case {case}");
            assert_eq!(view.sums(Axis::Rows).unwrap(), row_sums, "case {case}");
            assert_eq!(
                view.sums_parallel(Axis::Rows, NonZeroUsize::new(4).unwrap())
                    .unwrap(),
                row_sums,
                "case {case}"
            );

            let rows_identity: Vec<_> = (0..rows as u64).collect();
            let cols_identity: Vec<_> = (0..cols as u64).collect();
            let selected = view
                .select(&rows_identity, &cols_identity, rows * cols)
                .unwrap();
            let selected = selected.view();
            let transposed_twice = view.transpose().transpose();
            for (row, values) in dense.iter().enumerate() {
                for (col, &expected) in values.iter().enumerate() {
                    assert_eq!(
                        selected.get(row as u64, col as u64).unwrap().widen(),
                        u64::from(expected),
                        "case {case} row {row} column {col}"
                    );
                    for actual in [roundtrip.view(), transposed_twice] {
                        assert_eq!(
                            actual.get(row as u64, col as u64).unwrap().widen(),
                            u64::from(expected),
                            "case {case} row {row} column {col}"
                        );
                    }
                }
            }

            let groups: Vec<_> = (0..rows).map(|row| (row % 2) as u64).collect();
            assert_eq!(
                view.group_rows(&groups, 3).unwrap().view().sum().unwrap(),
                total,
                "case {case}"
            );
            let measurement = MaskedMatrixView::new(view, Some(mask.view())).unwrap();
            let grouped = measurement.group_rows(&groups, 3).unwrap();
            for group in 0..3 {
                for col in 0..cols {
                    let mut expected_sum = 0;
                    let mut expected_count = 0;
                    for (row, &label) in groups.iter().enumerate() {
                        if label == group && !expected_mask[row][col] {
                            expected_sum += u64::from(dense[row][col]);
                            expected_count += 1;
                        }
                    }
                    assert_eq!(
                        grouped.observed_count(group, col as u64).unwrap(),
                        expected_count,
                        "case {case}, group {group}, feature {col}"
                    );
                    assert_eq!(
                        grouped.get(group, col as u64).unwrap(),
                        (expected_count != 0).then_some(expected_sum)
                    );
                }
            }
        }
    }
}

#[test]
fn seeded_cases_preserve_sparse_invariants_across_index_widths() {
    cases::<u32, u32, u8>();
    cases::<u64, u64, u64>();
}

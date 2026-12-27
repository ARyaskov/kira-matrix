use kira_matrix::{Axis, Layout, Orientation, Shape, SparseView, observations_as_rows};

#[test]
fn consumers_choose_roles_without_layout_conversion() {
    let matrix = SparseView::new(
        Shape::new(2, 3),
        Layout::Csc,
        &[0u64, 1, 1, 2],
        &[1u32, 0],
        &[3u64, 7],
    )
    .unwrap();
    for role in [Orientation::GenesBySamples, Orientation::GenesByCells] {
        let axis = role.observations().unwrap();
        let rows = observations_as_rows(matrix, axis);
        assert_eq!(rows.shape(), Shape::new(3, 2));
        assert!(std::ptr::eq(rows.data(), matrix.data()));
        assert_eq!(rows.get(2, 0).unwrap(), 7);
        assert_eq!(observations_as_rows(rows, axis).shape(), matrix.shape());
    }
    assert_eq!(
        Orientation::ObservationsByVariables.observations(),
        Some(Axis::Rows)
    );
    assert_eq!(Orientation::Unspecified.observations(), None);
}

#[test]
fn numerical_crates_have_no_workflow_dependencies() {
    for manifest in [
        include_str!("../crates/kira-matrix-core/Cargo.toml"),
        include_str!("../crates/kira-matrix-io/Cargo.toml"),
        include_str!("../crates/kira-matrix-cli/Cargo.toml"),
    ] {
        for line in manifest
            .lines()
            .map(str::trim)
            .filter(|s| s.starts_with("kira-"))
        {
            assert_eq!(
                line.split('=').next().unwrap().trim(),
                "kira-matrix-core",
                "unexpected consumer dependency: {line}"
            );
        }
    }
}

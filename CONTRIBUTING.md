# Contributing

Use the repository's exact Rust toolchain to run the common checks.

```sh
cargo fmt --all --check
cargo clippy --locked --workspace --all-features --all-targets -- -D warnings
cargo test --locked --workspace --all-features
cargo test --locked --workspace --no-default-features
```

The optional HDF5 build needs CMake and a native C compiler. The reference compatibility checks additionally use Python packages pinned in the compatibility workflow.

Validate each numerical operation against independent expected values. For SIMD changes run native AVX2 and Advanced SIMD cases, and test inputs around vector boundaries. For format changes verify both reader and writer with the external implementation. In timing reports include dataset shape, storage, dtype, hardware, output correctness and resource limits.

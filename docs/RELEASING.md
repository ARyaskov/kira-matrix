# Releasing

Releases are triggered by a stable semantic-version tag matching the manifest. Release CI validates the exact toolchain, correctness, crate packaging, SciPy and AnnData compatibility, and lockfile policy. Target-native builds are smoke-tested with an exact count and packaged with SHA-256 receipts. Candidate target support is established by the workflow; only locally executed checks are listed in the engineering report.

The published binary archive contains the default Rust, KIRA, linalg and SciPy NPZ features. Enable the optional Zarr feature for local Zarr v2 and v3 stores. Enable the optional static HDF5 feature for supported H5AD and 10x HDF5 reads. Archives include third-party notices for the default build. The crate tarball includes its feature declarations. Distribute notices from the bundled HDF5 source when building and redistributing the optional HDF5 binary. HDF5 support is not advertised as a feature of the default binary archives.

The repository owner must make the crate name available and configure crates.io Trusted Publishing for this GitHub repository, `.github/workflows/release.yml` and the `crates-io` environment. Follow crates.io's initial setup for a new crate. Configure approval and tag protection for maintainers.

Release CI verifies archived checksums, attests their provenance, uploads them and target-specific CycloneDX 1.7 SBOMs generated from Cargo's locked default-feature dependency graphs to a draft, publishes the immutable Cargo version through OIDC, and then publishes the GitHub release. A rerun checks existing archive bytes before reusing them and checks the crates.io index and verifies the checksum before reusing an existing crate version. Different archive bytes require investigation before the workflow can continue. The workflow never clobbers existing archive assets.

The tag workflow publishes the root package only. Before tagging the root,
make sure its required member versions are available on the registry. The
dependency order is `kira-matrix-core`, then `kira-matrix-io` and
`kira-matrix-cli`, then `kira-scio`, then `kira-matrix`. Registry ownership
and trusted publisher configuration for `kira-scio` must be checked against
the new repository before publishing that member. Existing 0.2 releases
remain available to consumers. Local workspace builds use the path dependencies.

To validate the crate without publishing:

```sh
cargo package --locked
cargo build --locked --release
```

To verify a downloaded archive, run `sha256sum --check ARCHIVE.sha256` or the platform equivalent.

# Releasing

Releases are triggered by a stable semantic-version tag matching the manifest. Release CI validates the exact toolchain, correctness, crate packaging, SciPy and AnnData compatibility, and lockfile policy. Target-native builds are smoke-tested with an exact count and packaged with SHA-256 receipts. Candidate target support is established by the workflow; only locally executed checks are listed in the engineering report.

The published binary archive contains the default Rust, KIRA, linalg and SciPy NPZ features. Enable the optional Zarr feature for local Zarr v2 and v3 stores. Enable the optional static HDF5 feature for supported H5AD and 10x HDF5 reads. Archives include third-party notices for the default build. The crate tarball includes its feature declarations. Distribute notices from the bundled HDF5 source when building and redistributing the optional HDF5 binary. HDF5 support is not advertised as a feature of the default binary archives.

## One-time crates.io setup

[Trusted Publishing](https://crates.io/docs/trusted-publishing) requires an
existing crate. An owner must publish each new name once with an API token.
For a completely new workspace, run `cargo publish --locked --workspace --registry crates-io`
after reviewing the packages. If only some names are new, select those
packages individually with `-p` in dependency order.

Configure a GitHub trusted publisher separately for `kira-matrix-core`,
`kira-matrix-io`, `kira-matrix-cli` and `kira-matrix`. Use repository
`ARyaskov/kira-matrix`, workflow filename `release.yml` and environment
`crates-io`. Protect the environment and release tags. The workflow obtains a
short-lived OIDC token only if a version is missing.

## Tag releases and retries

Only the root version must match the tag. Bump each changed member's version
and update its dependents' requirements and the lockfile before tagging.
The workflow checks each package's own manifest version in the sparse index.
Published versions are immutable and skipped even if the Git revision changed.
A yanked version or an unreadable index stops the release for investigation.

After verifying and attesting the binary archives and uploading them with
their CycloneDX SBOMs to the draft, the workflow publishes missing versions
in this order.

1. `kira-matrix-core`
2. `kira-matrix-io`
3. `kira-matrix-cli`
4. `kira-matrix`

Each upload must appear in the index before the workflow continues. An upload
failure or indexing timeout leaves the release in draft. Check the registry
before rerunning the failed job. Existing GitHub assets are compared byte for
byte and never overwritten. The GitHub release becomes public only after the
crate steps succeed or all versions are already present. The standalone
`kira-scio` crate has its own release process.

Run these checks from the repository root without uploading any crates.

```sh
python3 scripts/publish_crates.py
python3 -m unittest discover -s scripts -p test_publish_crates.py
cargo package --locked --workspace
cargo build --locked --release
```

To verify a downloaded archive, run `sha256sum --check ARCHIVE.sha256` or the platform equivalent.

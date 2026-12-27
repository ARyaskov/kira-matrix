"""Public-path cross-assay tests with independent labels and known missingness."""

import argparse
from pathlib import Path
import subprocess
import tempfile
import sys

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread, mmwrite

from anndata_coverage import observed_mask


def call(binary, command, source, output, *options):
    result = subprocess.run([binary, command, "--input", source, "--output", output, *options],
                            capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr)


def panels_and_spatial(binary, root):
    # Two panels overlap at a measured zero. Neither panel observed the other
    # panel's private gene, even where its numerical value would also be zero.
    left = ad.AnnData(sparse.csr_matrix([[7, 0], [0, 3]], dtype=np.int32),
                      obs=pd.DataFrame({"region": pd.Categorical(["border", "core"])},
                                       index=["spot-2", "spot-1"]),
                      var=pd.DataFrame(index=["A", "B"]))
    left.obsm["spatial"] = np.array([[102.5, 107.25], [300.75, 400.0]])
    right = ad.AnnData(sparse.csr_matrix([[4, 2]], dtype=np.int32),
                       obs=pd.DataFrame({"region": pd.Categorical(["core"])}, index=["spot-3"]), var=pd.DataFrame(index=["C", "B"]))
    a, b = root / "a.h5ad", root / "b.h5ad"
    left.write_h5ad(a)
    right.write_h5ad(b)
    chosen = root / "spatial.zarr"
    call(binary, "select", a, chosen, "--rows", "1,0", "--cols", "1,0")
    result = ad.read_zarr(chosen)
    np.testing.assert_array_equal(result.obsm["spatial"], left.obsm["spatial"][::-1])
    assert list(result.obs_names) == ["spot-1", "spot-2"]
    assert list(result.obs["region"]) == ["core", "border"]
    dest = root / "panels.h5ad"
    call(binary, "vstack", a, dest, "--right", b, "--join", "outer", "--fill-policy", "missing",
         "--missing-export", "compact")
    joined = ad.read_h5ad(dest)
    assert list(joined.var_names) == ["A", "B", "C"]
    np.testing.assert_array_equal(joined.X.toarray(), [[7, 0, 0], [0, 3, 0], [0, 2, 4]])
    np.testing.assert_array_equal(observed_mask(joined), [[1, 1, 0], [1, 1, 0], [0, 1, 1]])


def modalities(binary, root):
    for name in ["Antibody Capture", "Peaks"]:
        directory = root / name
        directory.mkdir()
        # The same display name belongs to unrelated features in the two assays.
        (directory / "features.tsv").write_text(
            f"r1\tshared\tGene Expression\nr2\tR\tGene Expression\nf1\tshared\t{name}\nf2\tF\t{name}\n")
        (directory / "barcodes.tsv").write_text("c2\nc1\n")
        for multiplier in [1, 100]:
            counts = np.array([[3, 0], [1, 0], [0, 1], [1, 3]], dtype=np.int64)
            counts[2:] *= multiplier
            mmwrite(directory / "matrix.mtx", sparse.coo_matrix(counts), symmetry="general")
            output = root / f"{name}-{multiplier}.mtx"
            call(binary, "normalize", directory, output, "--feature-type", "separate",
                 "--input-state", "counts", "--target-sum", "10000")
            expected = [[7500, 0], [2500, 0], [0, 2500], [10000, 7500]]
            np.testing.assert_allclose(mmread(output, spmatrix=True).toarray(), expected, rtol=1e-13)


def sparse_models(binary, root):
    rng = np.random.default_rng(410)
    values = rng.poisson(0.4, size=(63, 50))
    values[:10, :20] += 3
    values[20:30, 20:40] += 2
    path = root / "assay.mtx"
    mmwrite(path, sparse.coo_matrix(values), symmetry="general")
    subprocess.run([sys.executable, Path(__file__).with_name("check_sparse_projection.py"),
                    binary, "--pbmc-mtx", path, "--atac-mtx", path], check=True)


def stream(binary, root, columns):
    # Generate a known total without allocating a length-columns result vector.
    path = root / "ordered.mtx"
    with path.open("w") as output:
        output.write(f"%%MatrixMarket matrix coordinate integer general\n8192 {columns} {columns}\n")
        for col in range(columns):
            output.write(f"{1 + col % 8192} {col + 1} {1 + col % 3}\n")
    out = subprocess.check_output([binary, "sum", "--input", path, "--input-format", "matrix-market",
                                   "--input-state", "counts", "--stream-order", "csc",
                                   "--max-entries", "1", "--max-input-entries", str(columns)])
    quotient, remainder = divmod(columns, 3)
    assert int(out) == quotient * 6 + (0, 1, 3)[remainder]
    print(f"Streaming oracle passed for {columns} synthetic observations", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--columns", type=int, default=1_300_000)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        panels_and_spatial(args.binary, root)
        modalities(args.binary, root)
        sparse_models(args.binary, root)
        stream(args.binary, root, args.columns)


if __name__ == "__main__":
    main()

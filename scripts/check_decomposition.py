"""Compare public sparse PCA and SVD with the dense NumPy SVD oracle."""

import argparse
from hashlib import file_digest
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import scipy
from scipy import sparse
from scipy.io import mmread, mmwrite


def decomposition(binary, source, command, observations, rank, oversampling, iterations, seed):
    completed = subprocess.run(
        [
            binary,
            command,
            "--input", source,
            "--observations", observations,
            "--rank", str(rank),
            "--oversampling", str(oversampling),
            "--power-iterations", str(iterations),
            "--seed", str(seed),
            "--tolerance", "1e-7",
            "--vectors",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    records = {}
    for line in completed.stdout.splitlines():
        key, *values = line.split("\t")
        rows = records.setdefault(key, [])
        if len(values) > 1:
            assert int(values[0]) == len(rows), (key, values[0], len(rows))
            rows.append([float(value) for value in values[1:]])
        else:
            rows.append(values[0])
    return records


def compare(binary, directory, command, matrix, ranks, oversampling, iterations, label):
    mathematical = matrix.toarray()
    if command == "pca":
        mathematical -= mathematical.mean(axis=0)
    exact_left, exact_singular, exact_adjoint = np.linalg.svd(mathematical, full_matrices=False)
    source = directory / "source.mtx"
    for observations, stored in [("rows", matrix), ("columns", matrix.T)]:
        mmwrite(source, stored, field="real", precision=17)
        for rank in ranks:
            assert rank + oversampling < min(matrix.shape)
            for seed in [0, 137]:
                records = decomposition(
                    binary, source, command, observations, rank, oversampling, iterations, seed
                )
                assert records["converged"] == ["true"], records["residual_norm"]
                singular = np.asarray(records["singular_value"]).ravel()
                reported = np.asarray(records["residual_norm"]).ravel()
                left = np.asarray(records["left"])
                right = np.asarray(records["right"])
                assert left.shape == (matrix.shape[0], rank)
                assert right.shape == (matrix.shape[1], rank)
                target = exact_singular[:rank]
                np.testing.assert_allclose(singular, target, rtol=1e-8, atol=0)
                if command == "pca":
                    variance = np.asarray(records["explained_variance"]).ravel()
                    np.testing.assert_allclose(
                        variance, target**2 / (matrix.shape[0] - 1), rtol=2e-8, atol=0
                    )
                residual = np.hypot(
                    np.linalg.norm(mathematical @ right - left * singular, axis=0),
                    np.linalg.norm(mathematical.T @ left - right * singular, axis=0),
                )
                np.testing.assert_allclose(reported, residual, rtol=1e-6, atol=1e-10)
                for vectors, reference in [(left, exact_left), (right, exact_adjoint.T)]:
                    np.testing.assert_allclose(vectors.T @ vectors, np.eye(rank), atol=1e-10)
                    basis = reference[:, :rank]
                    sine = np.linalg.norm(vectors - basis @ (basis.T @ vectors), ord=2)
                    assert sine <= 1e-6, (label, rank, observations, seed, sine)
                relative = np.max(np.abs(singular / target - 1))
                print(
                    f"{label} {command} shape={matrix.shape} {observations=} {rank=} {seed=} "
                    f"maximum_relative_singular_error={relative:.3g} "
                    f"maximum_relative_residual={np.max(residual) / singular[0]:.3g}"
                )


def synthetic_matrix():
    # A sparse rotated spectrum with a repeated leading pair and a nearby
    # third value. Keeping the entire repeated block avoids a nonunique oracle.
    spectrum = np.r_[21, 21, 20.99, np.linspace(17, 4, 37)]
    cols = len(spectrum)
    rows = 2 * cols + 1
    rotation = np.array([[0.6, 0.8], [-0.8, 0.6]])
    right = sparse.block_diag([sparse.coo_array(rotation)] * (cols // 2), format="csr")
    left = sparse.csr_matrix(
        (np.tile([2**-0.5, -2**-0.5], cols), (np.arange(2 * cols), np.repeat(np.arange(cols), 2))),
        shape=(rows, cols),
    )
    return (left @ sparse.diags(spectrum) @ right.T).tocsr()


def pbmc_subset(path):
    with path.open("rb") as raw:
        print(f"PBMC input={path} sha256={file_digest(raw, 'sha256').hexdigest()}")
    # Matrix Market from Cell Ranger stores features by cells. Use a fixed
    # subset of cells, normalize over all genes, then retain variable genes.
    counts = sparse.csr_matrix(mmread(path).T)
    counts.sum_duplicates()
    counts.eliminate_zeros()
    assert np.all(counts.data >= 0)
    cell_totals = np.asarray(counts.sum(axis=1)).ravel()
    eligible = np.flatnonzero(cell_totals)
    selected = np.sort(np.random.default_rng(2026).choice(eligible, size=256, replace=False))
    normalized = counts[selected].astype(np.float64).multiply((1e4 / cell_totals[selected])[:, None])
    normalized = normalized.tocsr()
    normalized.data = np.log1p(normalized.data)
    variance = np.asarray(normalized.power(2).mean(axis=0) - np.square(normalized.mean(axis=0))).ravel()
    genes = np.sort(np.argsort(-variance, kind="stable")[:256])
    return normalized[:, genes]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--pbmc-mtx", type=Path, help="Cell Ranger features-by-cells MTX or MTX.gz")
    args = parser.parse_args()
    print(f"NumPy {np.__version__}, SciPy {scipy.__version__}")
    with tempfile.TemporaryDirectory() as scratch:
        directory = Path(scratch)
        binary = args.binary.resolve()
        matrix = synthetic_matrix()
        compare(binary, directory, "svd", matrix, [2, 3], 9, 35, "synthetic")
        compare(binary, directory, "pca", matrix, [2, 3], 9, 35, "synthetic")
        if args.pbmc_mtx:
            compare(binary, directory, "pca", pbmc_subset(args.pbmc_mtx), [5], 16, 40, "PBMC")


if __name__ == "__main__":
    main()

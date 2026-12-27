"""Compare public sparse decompositions with the dense NumPy SVD oracle."""

import argparse
from hashlib import file_digest
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import scipy
from scipy import sparse
from scipy.io import mmread, mmwrite


def decomposition(binary, source, command, observations, rank=None, oversampling=None,
                  iterations=None, seed=None, tolerance=None):
    flags = [
        binary, command, "--input", source, "--observations", observations, "--vectors",
    ]
    for name, value in [
        ("rank", rank),
        ("oversampling", oversampling),
        ("power-iterations", iterations),
        ("seed", seed),
        ("tolerance", tolerance),
    ]:
        if value is not None:
            flags.extend([f"--{name}", str(value)])
    if command == "lsi":
        flags.extend(["--input-state", "counts"])
    completed = subprocess.run(flags, check=True, capture_output=True, text=True)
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
                    binary, source, command, observations, rank, oversampling, iterations, seed, 1e-7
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


def independently_weight_counts(matrix):
    row_sums = matrix.sum(axis=1, keepdims=True)
    frequencies = np.count_nonzero(matrix, axis=0)
    tf = np.divide(matrix, row_sums, out=np.zeros_like(matrix, dtype=np.float64), where=row_sums > 0)
    idf = 1 + np.log((1 + matrix.shape[0]) / (1 + frequencies))
    return tf * idf * 10_000


def compare_defaults(binary, directory, command, matrix, label, strict, iteration_sweep=False):
    mathematical = matrix.toarray()
    if command == "pca":
        mathematical -= mathematical.mean(axis=0)
    if command == "lsi":
        mathematical = independently_weight_counts(mathematical)
    exact_left, exact_singular, exact_adjoint = np.linalg.svd(mathematical, full_matrices=False)
    reference = exact_singular[:2]
    source = directory / "default-parameters.mtx"
    for observations, stored in [("rows", matrix), ("columns", matrix.T)]:
        mmwrite(source, stored, field="integer" if command == "lsi" else "real", precision=17)
        for iterations in [None, 0, 1, 2, 4, 8, 16] if iteration_sweep else [None]:
            records = decomposition(binary, source, command, observations, iterations=iterations)
            actual = np.asarray(records["singular_value"]).ravel()
            left = np.asarray(records["left"])
            right = np.asarray(records["right"])
            assert actual.shape == (2,)
            assert left.shape == (matrix.shape[0], 2)
            assert right.shape == (matrix.shape[1], 2)
            residual = np.hypot(
                np.linalg.norm(mathematical @ right - left * actual, axis=0),
                np.linalg.norm(mathematical.T @ left - right * actual, axis=0),
            )
            np.testing.assert_allclose(records["residual_norm"], residual[:, None],
                                       rtol=1e-6, atol=1e-9)
            angles = []
            for vectors, basis in [(left, exact_left[:, :2]), (right, exact_adjoint[:2].T)]:
                np.testing.assert_allclose(vectors.T @ vectors, np.eye(2), atol=1e-10)
                angles.append(np.linalg.norm(vectors - basis @ (basis.T @ vectors), ord=2))
            error = np.max(np.abs(actual / reference - 1))
            relative_residual = np.max(residual) / reference[0]
            reconstruction = (left * actual) @ right.T
            optimum_error = np.linalg.norm(exact_singular[2:])
            excess = (np.linalg.norm(mathematical - reconstruction) - optimum_error) / reference[0]
            if command == "pca":
                variance = np.asarray(records["explained_variance"]).ravel()
                np.testing.assert_allclose(variance, actual**2 / (matrix.shape[0] - 1), rtol=1e-14)
            if strict and iterations is None:
                assert records["converged"] == ["true"], records["residual_norm"]
                assert error < 1e-8, (label, command, error)
                assert max(angles) < 1e-7, (label, command, angles)
                assert abs(excess) < 1e-8, (label, command, excess)
            label_iterations = "default" if iterations is None else str(iterations)
            print(
                f"{label} {command} shape={matrix.shape} {observations=} iterations={label_iterations} "
                f"converged={records['converged'][0]} relative_singular_error={error:.3g} "
                f"maximum_principal_angle_sine={max(angles):.3g} "
                f"relative_residual={relative_residual:.3g} relative_excess_reconstruction_error={excess:.3g}"
            )


def controlled_defaults():
    # Wider than the default sketch. The small nonzero singular values are
    # separated from the leading two components by a factor of at least 100.
    cols = 24
    values = np.r_[21.0, 15.0, np.linspace(0.15, 0.01, cols - 2)] / np.sqrt(2)
    return sparse.csr_matrix(
        (np.column_stack([values, -values]).ravel(),
         (np.arange(2 * cols), np.repeat(np.arange(cols), 2))),
        shape=(2 * cols + 1, cols),
    )


def controlled_lsi():
    # The biological count input has 24 features and observations outnumber
    # features. Its two distinct count blocks give an explicit top-2 gap.
    counts = np.zeros((48, 24), dtype=np.int64)
    counts[:25, 0] = 20_000
    counts[25:, 1] = 20_000
    counts[np.arange(22), np.arange(2, 24)] = 1
    return sparse.csr_matrix(counts)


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
    parser.add_argument("--iteration-sweep", action="store_true",
                        help="report accuracy at 0, 1, 2, 4, 8 and 16 additional settings")
    args = parser.parse_args()
    print(f"NumPy {np.__version__}, SciPy {scipy.__version__}")
    with tempfile.TemporaryDirectory() as scratch:
        directory = Path(scratch)
        binary = args.binary.resolve()
        matrix = synthetic_matrix()
        for command in ["svd", "pca"]:
            compare_defaults(binary, directory, command, controlled_defaults(), "well-separated", True)
            compare_defaults(binary, directory, command, matrix, "near-degenerate", False,
                             args.iteration_sweep)
        compare_defaults(binary, directory, "lsi", controlled_lsi(), "well-separated-counts", True)
        compare(binary, directory, "svd", matrix, [2, 3], 9, 35, "synthetic")
        compare(binary, directory, "pca", matrix, [2, 3], 9, 35, "synthetic")
        if args.pbmc_mtx:
            pbmc = pbmc_subset(args.pbmc_mtx)
            compare_defaults(binary, directory, "pca", pbmc, "PBMC", False, args.iteration_sweep)
            compare(binary, directory, "pca", pbmc, [5], 16, 40, "PBMC")


if __name__ == "__main__":
    main()

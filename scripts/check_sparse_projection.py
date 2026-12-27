"""Validate full sparse PCA and LSI and held-out projections against SciPy."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

import numpy as np
import scipy
from scipy import sparse
from scipy.io import mmread, mmwrite
from scipy.sparse.linalg import LinearOperator, svds


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def invoke(command, *arguments, success=True):
    program = [str(value) for value in (command, *arguments)]
    result = subprocess.run(program, capture_output=True, text=True, check=False)
    if success and result.returncode:
        raise RuntimeError(f"command failed ({result.returncode}): {program}\n{result.stderr}")
    if not success:
        assert result.returncode and not result.stdout, (program, result.stdout, result.stderr)
    return result


def counts_matrix(path, observations):
    matrix = sparse.csr_matrix(mmread(path, spmatrix=True), dtype=np.float64)
    if observations == "columns":
        matrix = matrix.T.tocsr()
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    assert np.isfinite(matrix.data).all()
    assert np.all(matrix.data >= 0.0)
    assert np.all(np.floor(matrix.data) == matrix.data)
    return matrix


def divide_rows(matrix):
    totals = np.asarray(matrix.sum(axis=1)).ravel()
    inverse = np.divide(1.0, totals, out=np.zeros_like(totals), where=totals > 0)
    return matrix.multiply(inverse[:, None]).tocsr()


def log_normalize(matrix, target_sum):
    output = divide_rows(matrix)
    output.data = np.log1p(output.data * target_sum)
    return output


def inverse_document_frequency(matrix):
    detected = np.bincount(matrix.indices, minlength=matrix.shape[1])
    return 1.0 + np.log((1.0 + matrix.shape[0]) / (1.0 + detected))


def weight_counts(matrix, idf, scale):
    return divide_rows(matrix).multiply(idf * scale).tocsr()


def matrix_operator(matrix, mean):
    if mean is None:
        return scipy.sparse.linalg.aslinearoperator(matrix)

    def forward(panel):
        return matrix @ panel - (mean @ panel)[None, :]

    def adjoint(panel):
        return matrix.T @ panel - mean[:, None] * panel.sum(axis=0)[None, :]

    return LinearOperator(
        matrix.shape,
        matvec=lambda vector: forward(vector.reshape(-1, 1)).ravel(),
        rmatvec=lambda vector: adjoint(vector.reshape(-1, 1)).ravel(),
        matmat=forward,
        rmatmat=adjoint,
        dtype=np.float64,
    )


def decompose_output(output):
    records = {}
    for line in output.splitlines():
        field, *columns = line.split("\t")
        if len(columns) == 1:
            records[field] = columns[0]
        else:
            values = records.setdefault(field, [])
            assert int(columns[0]) == len(values), line
            values.append([float(value) for value in columns[1:]])
    for field in ("singular_value", "residual_norm", "explained_variance"):
        if field in records:
            records[field] = np.asarray(records[field]).ravel()
    records["left"] = np.asarray(records["left"])
    records["right"] = np.asarray(records["right"])
    return records


def write_matrix(path, matrix, field, observations):
    payload = matrix if observations == "rows" else matrix.T
    mmwrite(path, payload, field=field, precision=17 if field == "real" else None)


def validate_full(args, assay, matrix, directory):
    observations = args.observations
    rank = args.rank
    assert min(matrix.shape) > rank + 1, (matrix.shape, rank)
    if assay == "pca":
        source = log_normalize(matrix, args.scale)
        weighted = source
        mean = np.asarray(source.mean(axis=0)).ravel()
        field, state = "real", "log-transformed"
    else:
        source = matrix
        weighted = weight_counts(matrix, inverse_document_frequency(matrix), args.scale)
        mean = None
        field, state = "integer", "counts"
    operator = matrix_operator(weighted, mean)
    oracle_started = perf_counter()
    left, singular, right = svds(
        operator, k=rank + 1, solver="arpack", tol=1e-12,
        rng=np.random.default_rng(834),
    )
    order = np.argsort(singular)[::-1]
    next_singular = singular[order[rank]]
    order = order[:rank]
    reference_left, expected, reference_right = left[:, order], singular[order], right[order].T
    oracle_seconds = perf_counter() - oracle_started

    path = directory / f"{assay}-full.mtx"
    write_matrix(path, source, field, observations)
    command = [args.binary, assay, "--input", path, "--observations", observations,
               "--max-entries", str(max(1, matrix.nnz)), "--input-state", state, "--vectors", *solver_flags(args)]
    if assay == "lsi":
        command += ["--scale", str(args.scale)]
    started = perf_counter()
    records = decompose_output(invoke(*command).stdout)
    cli_seconds = perf_counter() - started
    assert records["converged"] == "true", records["convergence_status"]
    actual_left, actual, actual_right = records["left"], records["singular_value"], records["right"]
    assert actual_left.shape == (matrix.shape[0], rank)
    assert actual_right.shape == (matrix.shape[1], rank)
    np.testing.assert_allclose(actual, expected, rtol=args.tolerance, atol=0.0)
    av = operator.matmat(actual_right)
    atu = operator.rmatmat(actual_left)
    residual = np.hypot(
        np.linalg.norm(av - actual_left * actual, axis=0),
        np.linalg.norm(atu - actual_right * actual, axis=0),
    )
    np.testing.assert_allclose(records["residual_norm"], residual, rtol=1e-5,
                               atol=2e-12 * expected[0])
    assert np.max(residual / expected) <= args.tolerance * 1.01
    gap = (expected[-1] - next_singular) / expected[0]
    assert gap > 1e-8, f"leading rank-{rank} subspace is ambiguous (relative gap {gap:g})"
    angles = []
    for result, reference in [(actual_left, reference_left), (actual_right, reference_right)]:
        np.testing.assert_allclose(result.T @ result, np.eye(rank), atol=1e-10, rtol=0.0)
        sine = np.linalg.norm(result - reference @ (reference.T @ result), ord=2)
        assert sine <= args.max_subspace_sine, (assay, sine, gap)
        angles.append(float(sine))

    frobenius_sq = float(weighted.data @ weighted.data)
    if mean is not None:
        frobenius_sq -= matrix.shape[0] * float(mean @ mean)
        variance = expected**2 / (matrix.shape[0] - 1)
        np.testing.assert_allclose(records["explained_variance"], variance, rtol=2 * args.tolerance)
    captured = np.einsum("ij,ij->j", actual_left, av)
    reconstruction_sq = frobenius_sq + actual @ actual - 2.0 * (actual @ captured)
    optimal_sq = frobenius_sq - expected @ expected
    np.testing.assert_allclose(reconstruction_sq, optimal_sq, rtol=2 * args.tolerance,
                               atol=2e-12 * frobenius_sq)
    return {
        "observations": source.shape[0],
        "features": source.shape[1],
        "nnz": source.nnz,
        "rank": rank,
        "maximum_relative_singular_error": float(np.max(np.abs(actual / expected - 1))),
        "maximum_relative_residual": float(np.max(residual / expected)),
        "leading_relative_gap": float(gap),
        "left_subspace_sine": angles[0],
        "right_subspace_sine": angles[1],
        "reconstruction_relative_frobenius": float(np.sqrt(max(0.0, reconstruction_sq) / frobenius_sq)),
        "oracle_reconstruction_relative_frobenius": float(np.sqrt(max(0.0, optimal_sq) / frobenius_sq)),
        "oracle_seconds": oracle_seconds,
        "cli_seconds": cli_seconds,
        "managed_bytes": int(records["managed_bytes"]),
        "power_iterations": int(records["power_iterations"]),
        **({"explained_variance": records["explained_variance"].tolist()} if assay == "pca" else {}),
    }


def solver_flags(args):
    return [
        "--rank", str(args.rank), "--oversampling", str(args.oversampling),
        "--power-iterations", str(args.power_iterations),
        "--max-power-iterations", str(args.max_power_iterations),
        "--tolerance", str(args.tolerance),
    ]


def model_loadings(path, features, rank):
    data = path.read_bytes()
    payload = data[:-32]
    assert payload[:8] == b"KIRAPRJ3"
    assert sha256(payload).digest() == data[-32:]
    return np.frombuffer(payload, dtype="<f8", count=features * rank,
                         offset=len(payload) - features * rank * 8).reshape(features, rank)


def validate_holdout(args, assay, matrix, directory):
    holdout = min(args.holdout, max(1, matrix.shape[0] // 10), matrix.shape[0] - args.rank - 1)
    shuffled = np.random.default_rng(93).permutation(matrix.shape[0])
    query_indices, reference_indices = shuffled[:holdout], shuffled[holdout:]
    counts_reference, counts_query = matrix[reference_indices], matrix[query_indices]
    features = [f"feature-{i}" for i in range(matrix.shape[1])]
    ids = [f"observation-{i}" for i in query_indices]
    feature_file = directory / "features.txt"
    feature_file.write_text("\n".join(features) + "\n", encoding="utf-8")
    observation_file = directory / "observations.txt"
    observation_file.write_text("\n".join(ids) + "\n", encoding="utf-8")
    model = directory / f"{assay}.kmp"
    fit_path = directory / f"{assay}-reference.mtx"
    query_path = directory / f"{assay}-heldout.mtx"
    if assay == "pca":
        reference = log_normalize(counts_reference, args.scale)
        query = log_normalize(counts_query, args.scale)
        prefix, field, state = "PC", "real", "log-transformed"
        preprocessing = ["--model-preprocessing", f"normalize-total:{args.scale},log:{np.e}:1"]
    else:
        reference, query = counts_reference, counts_query
        prefix, field, state = "LSI", "integer", "counts"
        preprocessing = []
    write_matrix(fit_path, reference, field, args.observations)
    write_matrix(query_path, query, field, args.observations)
    common = ["--max-entries", str(max(1, matrix.nnz)), "--observations", args.observations, "--input-state", state,
              "--model", model, "--annotation-release", f"validation-{assay}",
              "--model-feature-type", "Gene Expression" if assay == "pca" else "Peaks",
              *preprocessing]
    fit = [args.binary, f"fit-{assay}", "--input", fit_path, "--feature-ids", feature_file,
           *common, *solver_flags(args)]
    if assay == "lsi":
        fit += ["--scale", str(args.scale)]
    invoke(*fit)
    loadings = model_loadings(model, matrix.shape[1], args.rank)
    compute = [args.binary, "project", "--input", query_path, "--observation-ids", observation_file]
    result = invoke(*compute, "--feature-ids", feature_file, *common)
    header, *rows = [line.split("\t") for line in result.stdout.splitlines()]
    assert header == ["observation_id", *(f"{prefix}{i + 1}" for i in range(args.rank))]
    assert [row[0] for row in rows] == ids
    observed = np.asarray([row[1:] for row in rows], dtype=np.float64)
    if assay == "pca":
        expected = matrix_operator(query, np.asarray(reference.mean(axis=0)).ravel()).matmat(loadings)
        different_scale = common[:-2] + ["--model-preprocessing", f"normalize-total:{args.scale * 3},log:{np.e}:1"]
        rejected = invoke(*compute, "--feature-ids", feature_file, *different_scale, success=False)
        assert "preprocessing must match" in rejected.stderr
    else:
        idf = inverse_document_frequency(counts_reference)
        expected = weight_counts(query, idf, args.scale) @ loadings
    np.testing.assert_allclose(observed, expected, rtol=1e-10, atol=1e-11)
    # Change only the two supplied IDs. Matrix coordinates still follow the original order.
    features[0], features[1] = features[1], features[0]
    feature_file.write_text("\n".join(features) + "\n", encoding="utf-8")
    rejected = invoke(*compute, "--feature-ids", feature_file, *common, success=False)
    assert "feature IDs and order" in rejected.stderr
    return {"reference_observations": len(reference_indices), "query_observations": len(query_indices),
            "maximum_absolute_score_error": float(np.max(np.abs(observed - expected))),
            "permuted_feature_ids_rejected": True, "mismatched_pca_scale_rejected": assay == "pca"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--pbmc-mtx", type=Path)
    parser.add_argument("--atac-mtx", type=Path)
    parser.add_argument("--observations", choices=("rows", "columns"), default="columns")
    parser.add_argument("--rank", type=int, default=2)
    parser.add_argument("--oversampling", type=int, default=12)
    parser.add_argument("--power-iterations", type=int, default=4)
    parser.add_argument("--max-power-iterations", type=int, default=64)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    parser.add_argument("--max-subspace-sine", type=float, default=2e-3)
    parser.add_argument("--scale", type=float, default=10_000.0)
    parser.add_argument("--holdout", type=int, default=32)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.pbmc_mtx is None and args.atac_mtx is None:
        parser.error("supply --pbmc-mtx and/or --atac-mtx")
    if args.rank < 1 or args.holdout < 1 or not np.isfinite(args.scale) or args.scale <= 0:
        parser.error("rank, holdout and scale must be positive")
    args.binary = args.binary.resolve()
    report = {"numpy": np.__version__, "scipy": scipy.__version__, "kira_matrix_sha256": digest(args.binary),
              "tolerance": args.tolerance, "max_subspace_sine": args.max_subspace_sine}
    with tempfile.TemporaryDirectory() as scratch:
        for assay, path in [("pca", args.pbmc_mtx), ("lsi", args.atac_mtx)]:
            if path is None:
                continue
            matrix = counts_matrix(path, args.observations)
            report[assay] = {
                "source_sha256": digest(path),
                "source_nnz": matrix.nnz,
                "full": validate_full(args, assay, matrix, Path(scratch)),
                "heldout": validate_holdout(args, assay, matrix, Path(scratch)),
            }
            print(f"{assay.upper()} full sparse decomposition and held-out projection passed", flush=True)
    payload = json.dumps(report, indent=2) + "\n"
    if args.json:
        args.json.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()

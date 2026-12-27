"""Check labelled features-by-observation Matrix Market datasets against SciPy and NumPy."""

import argparse
import gzip
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import scipy

from scipy.io import mmread, mmwrite


def profile(binary, path, assay, feature_types=None):
    with path.open("rb") as source:
        sha = file_digest(source, "sha256").hexdigest()
    matrix = mmread(path, spmatrix=True).tocsc()
    if not np.isfinite(matrix.data).all() or np.any(matrix.data < 0):
        raise ValueError("expected nonnegative finite measurements")
    report = dict(sha256=sha, shape=matrix.shape, nnz=matrix.nnz, assay=assay,
                  scipy=scipy.__version__, numpy=np.__version__, seed=137)
    if assay == "multimodal":
        if feature_types is None:
            raise ValueError("multimodal inputs require a feature table")
        opener = gzip.open if feature_types.suffix == ".gz" else open
        with opener(feature_types, "rt") as stream:
            features = [line.rstrip().split("\t")[2] for line in stream]
        if len(features) != matrix.shape[0] or len(set(features)) < 2:
            raise ValueError("expected one feature type per row and multiple modalities")
        with feature_types.open("rb") as table:
            report["features_sha256"] = file_digest(table, "sha256").hexdigest()
    else:
        features = [assay] * matrix.shape[0]

    # Process in bounded column blocks so the executable is tested with every observation.
    with tempfile.TemporaryDirectory() as scratch:
        directory = Path(scratch)
        source = directory / "matrix.mtx"
        output = directory / "actual.mtx"
        maximum = 0.0
        for start in range(0, matrix.shape[1], 2048):
            counts = matrix[:, start:start + 2048]
            mmwrite(source, counts, symmetry="general")
            args = [binary, "normalize", "--target-sum", "10000", "--input-state",
                    "fractional-counts" if assay == "bulk" else "counts",
                    "--input", source, "--output", output, "--observations", "columns",
                    "--max-entries", str(max(1, counts.nnz))]
            if assay == "multimodal":
                (directory / "features.tsv").write_text("".join(
                    f"f{i}\tf{i}\t{kind}\n" for i, kind in enumerate(features)))
                (directory / "barcodes.tsv").write_text("".join(
                    f"c{i}\n" for i in range(counts.shape[1])))
                args.extend(["--feature-type", "separate"])
            subprocess.run(args, check=True)
            actual = mmread(output, spmatrix=True).tocsr()
            if actual.shape != counts.shape:
                raise AssertionError("output shape differs")
            for kind in sorted(set(features)):
                mask = np.array(features) == kind
                subset = counts[mask].astype(np.float64)
                total = np.asarray(subset.sum(axis=0)).ravel()
                factor = np.divide(1e4, total, out=np.zeros_like(total), where=total > 0)
                diff = (actual[mask] - subset.multiply(factor)).tocsr()
                maximum = max(maximum, float(np.max(np.abs(diff.data), initial=0.0)))
        if maximum > 1e-8:
            raise AssertionError(f"normalization error {maximum}")
        report["max_normalization_error"] = maximum
        report["modalities"] = sorted(set(features))
        if assay == "atac":
            # Keep the dense oracle size bounded. No data-dependent feature selection.
            x = matrix[:512, :256].T.astype(float).tocsr()
            mmwrite(source, x, symmetry="general")
            counts = x.toarray()
            total = counts.sum(axis=1, keepdims=True)
            tf = np.divide(counts, total, out=np.zeros_like(counts), where=total > 0)
            idf = 1 + np.log((1 + x.shape[0]) / (1 + np.count_nonzero(counts, axis=0)))
            expected = 1e4 * tf * idf
            base = ["--input", source, "--observations", "rows", "--input-state", "counts",
                    "--input-format", "matrix-market"]
            subprocess.run([binary, "tfidf", *base, "--output", output], check=True)
            got = mmread(output, spmatrix=True).toarray()
            np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)
            report["max_tfidf_error"] = float(np.max(np.abs(got - expected)))
            reference = np.linalg.svd(expected, compute_uv=False)[:2]
            text = subprocess.check_output([binary, "lsi", *base, "--rank", "2", "--seed", "137",
                                            "--power-iterations", "40", "--oversampling", "16",
                                            "--require-convergence"], text=True)
            singular = [float(line.split()[2]) for line in text.splitlines()
                        if line.startswith("singular_value\t")]
            np.testing.assert_allclose(singular, reference, rtol=1e-7)
            report["max_lsi_relative_error"] = float(np.max(np.abs(singular / reference - 1)))
            report["lsi_shape"] = x.shape
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("assay", choices=["rna", "atac", "multimodal", "spatial", "panel", "bulk"])
    parser.add_argument("matrix", type=Path)
    parser.add_argument("--features", type=Path)
    args = parser.parse_args()
    print(json.dumps(profile(args.binary.resolve(), args.matrix, args.assay, args.features)))

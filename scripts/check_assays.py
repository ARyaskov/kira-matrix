"""Check labelled features-by-observation Matrix Market datasets against SciPy and NumPy."""

import argparse
import gzip
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np
import scipy
from scipy import sparse

from scipy.io import mmread, mmwrite


def require_finite(name, values):
    if not np.isfinite(values).all():
        raise AssertionError(f"{name} must be finite")


def max_absolute_error(name, difference):
    require_finite(f"{name} difference", difference)
    return float(np.max(np.abs(difference), initial=0.0))


def normalization_error(actual, counts, features):
    actual = actual.tocsr()
    if actual.shape != counts.shape:
        raise AssertionError("normalization output shape differs")
    require_finite("normalization output", actual.data)
    maximum = 0.0
    for kind in sorted(set(features)):
        mask = features == kind
        subset = counts[mask].astype(np.float64)
        total = np.asarray(subset.sum(axis=0)).ravel()
        require_finite("normalization totals", total)
        factor = np.divide(1e4, total, out=np.zeros_like(total), where=total > 0)
        require_finite("normalization factors", factor)
        expected = subset.multiply(factor)
        require_finite("normalization reference", expected.data)
        diff = (actual[mask] - expected).tocsr()
        maximum = max(maximum, max_absolute_error("normalization", diff.data))
    return maximum


def read_header(source):
    header = source.readline().lower().split()
    if len(header) != 5 or header[:3] != ["%%matrixmarket", "matrix", "coordinate"]:
        raise ValueError("bounded assay validation requires a coordinate Matrix Market file")
    if header[3] not in {"real", "integer"} or header[4] != "general":
        raise ValueError("bounded assay validation requires real or integer general coordinates")
    for line in source:
        fields = line.split()
        if fields and not fields[0].startswith("%"):
            rows, cols, nnz = map(int, fields)
            if min(rows, cols, nnz) < 0:
                raise ValueError("negative Matrix Market dimensions")
            return rows, cols, nnz, header[3]
    raise ValueError("missing Matrix Market dimensions")


def bounded_blocks(source, rows, cols, records, field, block_columns, max_block_entries):
    """Read a column-sorted source without retaining entries from completed blocks."""
    row_indices = []
    column_indices = []
    values = []
    start = 0
    previous_column = 0
    seen = 0
    parse = int if field == "integer" else float
    dtype = np.int64 if field == "integer" else np.float64

    def block(width):
        return sparse.csc_matrix(
            (np.asarray(values, dtype=dtype), (row_indices, column_indices)),
            shape=(rows, width),
        )

    for line in source:
        parts = line.split()
        if not parts or parts[0].startswith("%"):
            continue
        if len(parts) != 3:
            raise ValueError("expected row, column and measurement for each coordinate")
        row, column = (int(value) - 1 for value in parts[:2])
        if not (0 <= row < rows and 0 <= column < cols):
            raise ValueError("coordinate outside Matrix Market dimensions")
        if column < previous_column:
            raise ValueError("--column-sorted requires nondecreasing Matrix Market column indices")
        seen += 1
        if seen > records:
            raise ValueError("coordinate count exceeds Matrix Market header")
        while column >= start + block_columns:
            yield block(block_columns)
            start += block_columns
            row_indices.clear()
            column_indices.clear()
            values.clear()
        if len(values) >= max_block_entries:
            raise ValueError("block exceeds --max-block-entries, reduce --block-columns")
        value = parse(parts[2])
        if value < 0 or (field == "real" and not np.isfinite(value)):
            raise ValueError("expected nonnegative finite measurements")
        row_indices.append(row)
        column_indices.append(column - start)
        values.append(value)
        previous_column = column
    if seen != records:
        raise ValueError("coordinate count differs from Matrix Market header")
    while start < cols:
        width = min(block_columns, cols - start)
        yield block(width)
        start += width
        row_indices.clear()
        column_indices.clear()
        values.clear()


def run_r_peers(binary, peers):
    if not peers:
        return {}
    script = shutil.which("Rscript")
    if script is None:
        raise RuntimeError("requested R peers require Rscript on PATH")
    packages = {"sce": "SingleCellExperiment", "bpcells": "BPCells"}
    report = {}
    for peer in sorted(set(peers)):
        package = packages[peer]
        expression = f'cat(as.character(packageVersion("{package}")))'
        version = subprocess.run([script, "--vanilla", "-e", expression], capture_output=True, text=True)
        if version.returncode:
            raise RuntimeError(f"requested R peer {package} is unavailable: {version.stderr.strip()}")
        report[package] = version.stdout.strip()
    commands = [sys.executable, Path(__file__).with_name("check_ecosystems.py"), binary]
    for peer in sorted(set(peers)):
        commands.extend(["--r-peer", peer])
    result = subprocess.run(commands, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"R interoperability check failed:\n{result.stdout}\n{result.stderr}")
    return report


def peak_rss():
    if sys.platform not in {"darwin", "linux"}:
        return {}
    import resource
    factor = 1 if sys.platform == "darwin" else 1024
    return {
        "runner_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * factor,
        "largest_child_peak_rss_bytes": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * factor,
    }


def profile(binary, path, assay, feature_types=None, *, column_sorted=False,
            block_columns=2048, max_block_entries=10_000_000, dataset=None, r_peers=()):
    if block_columns < 1 or max_block_entries < 1:
        raise ValueError("block limits must be positive")
    if column_sorted and assay == "atac":
        raise ValueError("the ATAC decomposition check requires the eager reference")
    started = perf_counter()
    peers = run_r_peers(binary, r_peers)
    with path.open("rb") as source:
        sha = file_digest(source, "sha256").hexdigest()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="ascii") as stream:
        if column_sorted:
            rows, cols, records, field = read_header(stream)
            blocks = bounded_blocks(stream, rows, cols, records, field, block_columns, max_block_entries)
            matrix = None
        else:
            matrix = mmread(path, spmatrix=True).tocsc()
            rows, cols = matrix.shape
            records = matrix.nnz
            blocks = (matrix[:, start:start + block_columns] for start in range(0, cols, block_columns))
        report = dict(
            sha256=sha, shape=(rows, cols), source_records=records, assay=assay, dataset=dataset,
            scipy=scipy.__version__, numpy=np.__version__, seed=137, block_columns=block_columns,
            reference_mode="column_sorted" if column_sorted else "eager", r_peer_versions=peers,
        )
        if assay == "multimodal":
            if feature_types is None:
                raise ValueError("multimodal inputs require a feature table")
            annotation_open = gzip.open if feature_types.suffix == ".gz" else open
            with annotation_open(feature_types, "rt", encoding="utf-8") as table:
                features = [line.rstrip("\r\n").split("\t")[2] for line in table]
            if len(features) != rows or len(set(features)) < 2:
                raise ValueError("expected one feature type per row and multiple modalities")
            with feature_types.open("rb") as table:
                report["features_sha256"] = file_digest(table, "sha256").hexdigest()
        else:
            features = [assay] * rows
        report["modalities"] = sorted(set(features))
        perform_checks(binary, assay, matrix, blocks, np.asarray(features), max_block_entries, report)
    report["wall_seconds"] = perf_counter() - started
    report.update(peak_rss())
    return report


def perform_checks(binary, assay, matrix, blocks, features, max_block_entries, report):
    with tempfile.TemporaryDirectory() as scratch:
        directory = Path(scratch)
        source = directory / "matrix.mtx"
        output = directory / "actual.mtx"
        maximum = 0.0
        observations = 0
        nnz = 0
        max_seen_entries = 0
        cli_seconds = 0.0
        if assay == "multimodal":
            (directory / "features.tsv").write_text("".join(
                f"f{i}\tf{i}\t{kind}\n" for i, kind in enumerate(features)
            ), encoding="utf-8")
        for counts in blocks:
            require_finite("input measurements", counts.data)
            if np.any(counts.data < 0):
                raise ValueError("expected nonnegative finite measurements")
            if counts.nnz > max_block_entries:
                raise ValueError("block exceeds --max-block-entries, reduce --block-columns")
            observations += counts.shape[1]
            nnz += counts.nnz
            max_seen_entries = max(max_seen_entries, counts.nnz)
            mmwrite(source, counts, symmetry="general")
            args = [binary, "normalize", "--target-sum", "10000", "--input-state",
                    "fractional-counts" if assay == "bulk" else "counts",
                    "--input", source, "--output", output, "--observations", "columns",
                    "--max-entries", str(max(1, counts.nnz))]
            if assay == "multimodal":
                (directory / "barcodes.tsv").write_text("".join(
                    f"c{i}\n" for i in range(counts.shape[1])), encoding="utf-8")
                args.extend(["--feature-type", "separate"])
            start = perf_counter()
            subprocess.run(args, check=True)
            cli_seconds += perf_counter() - start
            actual = mmread(output, spmatrix=True)
            require_finite("serialized normalization output", actual.data)
            maximum = max(maximum, normalization_error(actual, counts, features))
        if observations != report["shape"][1]:
            raise AssertionError("normalization check did not visit every observation")
        if maximum > 1e-8:
            raise AssertionError(f"normalization error {maximum}")
        report.update(
            max_normalization_error=maximum, observations_checked=observations, nnz=nnz,
            max_block_nnz=max_seen_entries, normalization_cli_seconds=cli_seconds,
        )
        if assay == "atac":
            check_atac(binary, matrix, source, output, report)


def check_atac(binary, matrix, source, output, report):
    # Keep the dense oracle size bounded. No data-dependent feature selection.
    x = matrix[:512, :256].T.astype(float).tocsr()
    mmwrite(source, x, symmetry="general")
    counts = x.toarray()
    total = counts.sum(axis=1, keepdims=True)
    require_finite("TF-IDF totals", total)
    tf = np.divide(counts, total, out=np.zeros_like(counts), where=total > 0)
    require_finite("term frequency", tf)
    idf = 1 + np.log((1 + x.shape[0]) / (1 + np.count_nonzero(counts, axis=0)))
    require_finite("inverse document frequency", idf)
    expected = 1e4 * tf * idf
    require_finite("TF-IDF reference", expected)
    base = ["--input", source, "--observations", "rows", "--input-state", "counts",
            "--input-format", "matrix-market"]
    subprocess.run([binary, "tfidf", *base, "--output", output], check=True)
    got = mmread(output, spmatrix=True).toarray()
    require_finite("TF-IDF output", got)
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)
    report["max_tfidf_error"] = max_absolute_error("TF-IDF", got - expected)
    reference = np.linalg.svd(expected, compute_uv=False)[:2]
    require_finite("LSI reference", reference)
    text = subprocess.check_output([binary, "lsi", *base, "--rank", "2", "--seed", "137",
                                    "--power-iterations", "40", "--oversampling", "16",
                                    "--require-convergence"], text=True)
    singular = np.asarray([float(line.split()[2]) for line in text.splitlines()
                           if line.startswith("singular_value\t")])
    require_finite("LSI output", singular)
    if singular.shape != (2,) or reference.shape != (2,):
        raise AssertionError("expected two singular values")
    np.testing.assert_allclose(singular, reference, rtol=1e-7, atol=1e-12)
    relative = np.divide(
        singular - reference, reference, out=np.zeros_like(reference), where=reference > 0,
    )
    report["max_lsi_relative_error"] = max_absolute_error("LSI relative", relative)
    report["max_lsi_absolute_error"] = max_absolute_error("LSI absolute", singular - reference)
    report["lsi_shape"] = x.shape


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("assay", choices=["rna", "atac", "multimodal", "spatial", "panel", "bulk"])
    parser.add_argument("matrix", type=Path)
    parser.add_argument("--features", type=Path)
    parser.add_argument("--dataset", help="identify the caller-supplied dataset and release")
    parser.add_argument("--column-sorted", action="store_true", help="stream a column-ordered coordinate matrix")
    parser.add_argument("--block-columns", type=int, default=2048)
    parser.add_argument("--max-block-entries", type=int, default=10_000_000)
    parser.add_argument("--r-peer", action="append", choices=["sce", "bpcells"], default=[])
    args = parser.parse_args()
    print(json.dumps(
        profile(
            args.binary.resolve(), args.matrix, args.assay, args.features,
            column_sorted=args.column_sorted, block_columns=args.block_columns,
            max_block_entries=args.max_block_entries, dataset=args.dataset, r_peers=args.r_peer,
        ),
        allow_nan=False,
    ))

"""Check named counts and metadata across the CLI, Scanpy, and optional R peers."""

import argparse
import csv
import gzip
import importlib.metadata
import json
from pathlib import Path
import subprocess
import tempfile

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from scipy.io import mmread, mmwrite


BARCODES = ["0002", "AAAC-1", "0001", "GGTC-1", "EMPTY-1"]
GENES = ["ENSG000004.1", "ENSG000002.4", "ENSG000005.1", "ENSG000001.3"]
SYMBOLS = ["BETA", "MT-CONTROL", "ALPHA", "GAMMA"]
COUNTS = np.array([[0, 6, 0, 2], [2, 1, 5, 0], [7, 0, 2, 8], [0, 2, 3, 1], [0, 0, 0, 0]], dtype=np.uint32)
PEER_SCRIPT = Path(__file__).with_name("check_ecosystems.R")


class Cli:
    def __init__(self, binary):
        self.binary = binary

    def call(self, *arguments):
        return subprocess.run([self.binary, *arguments], capture_output=True, text=True)

    def run(self, *arguments):
        result = self.call(*arguments)
        if result.returncode:
            raise RuntimeError(f"{arguments!r} failed with status {result.returncode}\n{result.stderr}")
        return result.stdout

    def labels(self, axis, *arguments):
        return [json.loads(line) for line in self.run(axis, *arguments).splitlines()]

    def integers(self, *arguments):
        return [int(line) for line in self.run("sum", *arguments).splitlines()]


def check_scanpy(cli, directory):
    dataset = ad.AnnData(
        X=sparse.csr_matrix(np.log1p(COUNTS).astype(np.float32)),
        obs=pd.DataFrame({"condition": pd.Categorical(["a", "b", "b", "a", "b"])}, index=BARCODES),
        var=pd.DataFrame({"gene_ids": GENES, "gene_symbols": SYMBOLS, "mt": [False, True, False, False]}, index=SYMBOLS),
    )
    dataset.layers["counts"] = sparse.csr_matrix(COUNTS)
    source = directory / "scanpy.h5ad"
    dataset.write_h5ad(source)
    slot = ("--input", source, "--layer", "counts")

    obs_metrics, var_metrics = sc.pp.calculate_qc_metrics(
        dataset, use="layers.counts", out=True, qc_vars=["mt"], percent_top=None, log1p=False
    )
    labeled = (*slot, "--input-format", "scio-u64", "--gene-id-column", "gene_ids")
    assert cli.labels("obs", *labeled) == BARCODES
    assert cli.labels("var", *labeled) == GENES
    assert cli.labels("var", *labeled, "--symbols") == SYMBOLS
    for mode in [(), ("--block-entries", "2")]:
        np.testing.assert_array_equal(cli.integers(*slot, "--axis", "rows", *mode), obs_metrics["total_counts"])
        np.testing.assert_array_equal(cli.integers(*slot, "--axis", "columns", *mode), var_metrics["total_counts"])

    detected = directory / "detected.mtx"
    cli.run("binarize", *slot, "--output", detected)
    np.testing.assert_array_equal(cli.integers("--input", detected, "--axis", "rows"), obs_metrics["n_genes_by_counts"])
    np.testing.assert_array_equal(cli.integers("--input", detected, "--axis", "columns"), var_metrics["n_cells_by_counts"])

    mito = directory / "mt.mtx"
    cli.run("slice", *slot, "--cols", "1:2", "--block-entries", "2", "--output", mito)
    mito_totals = cli.integers("--input", mito, "--axis", "rows")
    np.testing.assert_array_equal(mito_totals, obs_metrics["total_counts_mt"])
    totals = np.asarray(obs_metrics["total_counts"], dtype=np.float64)
    expected_pct = np.asarray(obs_metrics["pct_counts_mt"])[totals > 0]
    np.testing.assert_allclose((100 * np.asarray(mito_totals)[totals > 0]) / totals[totals > 0], expected_pct)

    normalized_file = directory / "normalized.h5ad"
    normalized = sc.pp.normalize_total(dataset, use="layers.counts", target_sum=10_000, out=True).normalized
    cli.run("normalize","--input-state","counts", *slot, "--target-sum", "10000", "--output-layer", "kira_normalized", "--output", normalized_file)
    observed = ad.read_h5ad(normalized_file)
    pd.testing.assert_frame_equal(observed.obs, dataset.obs)
    pd.testing.assert_frame_equal(observed.var, dataset.var)
    np.testing.assert_array_equal(observed.X.toarray(), dataset.X.toarray())
    np.testing.assert_array_equal(observed.layers["counts"].toarray(), COUNTS)
    np.testing.assert_allclose(observed.layers["kira_normalized"].toarray(), normalized.toarray(), rtol=2e-7)

    pca_reference = ad.AnnData(X=observed.layers['kira_normalized'].copy())
    sc.pp.pca(pca_reference, n_comps=2, svd_solver="arpack", dtype="float64")
    records = [line.split("\t") for line in cli.run(
        "pca", "--input", normalized_file, "--layer", "kira_normalized",
        "--rank", "2", "--require-convergence", "--vectors",
    ).splitlines()]
    singular = np.array([float(parts[2]) for parts in records if parts[0] == "singular_value"])
    variance = [float(parts[2]) for parts in records if parts[0] == "explained_variance"]
    loadings = np.array([list(map(float, parts[2:])) for parts in records if parts[0] == "right"])
    scores = np.array([list(map(float, parts[2:])) for parts in records if parts[0] == "left"]) * singular
    reference_loadings = pca_reference.varm["PCs"]
    np.testing.assert_allclose(variance, pca_reference.uns["pca"]["variance"], rtol=1e-10)
    np.testing.assert_allclose(loadings @ loadings.T, reference_loadings @ reference_loadings.T, atol=1e-10)
    np.testing.assert_allclose(scores @ scores.T, pca_reference.obsm["X_pca"] @ pca_reference.obsm["X_pca"].T, rtol=1e-10, atol=1e-7)
    print("PASS Scanpy cell/gene QC, per-cell normalization, and PCA against a named H5AD fixture")


def check_noncanonical(cli, directory):
    barcodes = ["0002", "0001"]
    genes = GENES[:3]
    large = 2**53 + 1
    source = directory / "noncanonical.h5ad"
    # The first row is unsorted and has two entries for gene index 2.
    counts = sparse.csr_matrix(
        (np.array([large, 4, 2, 7], dtype=np.uint64), [2, 0, 2, 1], [0, 3, 4]),
        shape=(2, 3),
    )
    ad.AnnData(X=counts, obs=pd.DataFrame(index=barcodes), var=pd.DataFrame(index=genes)).write_h5ad(source)
    with h5py.File(source) as handle:
        np.testing.assert_array_equal(handle["X/indices"], [2, 0, 2, 1])
    raw = ("--input", source, "--input-format", "scio-u64")
    converted = directory / "canonical.npz"
    cli.run("convert", *raw, "--output", converted)
    matrix = sparse.load_npz(converted)
    assert matrix.dtype == np.uint64
    assert matrix.has_canonical_format
    expected = np.array([[4, 0], [0, 7], [large + 2, 0]], dtype=np.uint64)
    np.testing.assert_array_equal(matrix.toarray(), expected)
    assert cli.labels("obs", *raw) == barcodes
    assert cli.labels("var", *raw) == genes
    rejected = cli.call("validate", *raw)
    assert rejected.returncode != 0 and "duplicate" in rejected.stderr.lower(), rejected.stderr
    for dtype in [np.int8, np.int16, np.float32, np.float64]:
        signed = directory / f"{np.dtype(dtype).name}.h5ad"
        values = np.array([[0, -3, 7], [1, 0, 0]], dtype=dtype)
        ad.AnnData(X=sparse.csc_matrix(values)).write_h5ad(signed)
        cli.run("convert", "--input", signed, "--input-format", "scio-f64", "--output", converted)
        output = sparse.load_npz(converted).toarray()
        assert output.dtype == np.float64
        np.testing.assert_array_equal(output, values.T)
        if dtype in (np.int8, np.int16):
            zpath = signed.with_suffix(".zarr")
            ad.AnnData(X=sparse.csc_matrix(values)).write_zarr(zpath)
            archive = signed.with_suffix(".npz")
            sparse.save_npz(archive, sparse.csr_matrix(values))
            for path in (signed, zpath, archive):
                cli.run("convert", "--input", path, "--output", converted)
                result = sparse.load_npz(converted)
                assert result.dtype == np.int32
                np.testing.assert_array_equal(result.toarray(), values)
                if path != archive:
                    assert cli.integers("--input", path, "--block-entries", "1") == [5]
    print("PASS AnnData exact u64 canonicalization, duplicate rejection, and signed/float widening")
    return raw, barcodes, expected


def check_loom(cli, directory):
    source = directory / "counts.loom"
    string = h5py.string_dtype("utf-8")
    with h5py.File(source, "w") as handle:
        handle.create_group("attrs").create_dataset("LOOM_SPEC_VERSION", data="3.0.0", dtype=string)
        handle.create_dataset("matrix", data=COUNTS.T)
        handle.create_group("layers").create_dataset("shifted", data=COUNTS.T * 2)
        handle.create_group("row_attrs").create_dataset("Accession", data=GENES, dtype=string)
        handle["row_attrs"].create_dataset("Gene", data=SYMBOLS, dtype=string)
        handle.create_group("col_attrs").create_dataset("CellID", data=BARCODES, dtype=string)
        handle.create_group("row_graphs")
        handle.create_group("col_graphs")

    output = directory / "loom.npz"
    options = ("--input", source, "--input-format", "scio-u64")
    assert cli.labels("obs", *options) == BARCODES
    assert cli.labels("var", *options) == GENES
    assert cli.labels("var", *options, "--symbols") == SYMBOLS
    for layer, expected in [((), COUNTS.T), (("--layer", "shifted"), 2 * COUNTS.T)]:
        cli.run("convert", *options, *layer, "--output", output)
        matrix = sparse.load_npz(output)
        assert matrix.dtype == np.uint64
        np.testing.assert_array_equal(matrix.toarray(), expected)
    print("PASS Loom 3 main matrix, named layer, and identifiers via typed scio input")


def check_r(cli, directory, peers):
    incoming = directory / "source-mex"
    incoming.mkdir()
    with gzip.open(incoming / "matrix.mtx.gz", "wb") as handle:
        mmwrite(handle, sparse.csc_matrix(COUNTS.T), field="integer")
    with gzip.open(incoming / "features.tsv.gz", "wt", newline="") as handle:
        csv.writer(handle, delimiter="\t", lineterminator="\n").writerows(
            (gene, symbol, "Gene Expression") for gene, symbol in zip(GENES, SYMBOLS, strict=True)
        )
    with gzip.open(incoming / "barcodes.tsv.gz", "wt") as handle:
        handle.write("\n".join(BARCODES) + "\n")

    options = ("--input", incoming, "--input-format", "scio-u64")
    assert cli.labels("var", *options) == GENES
    assert cli.labels("var", *options, "--symbols") == SYMBOLS
    assert cli.labels("obs", *options) == BARCODES

    # Matrix Market has no axis metadata. Write the MEX sidecars separately
    # using the labels obtained from the same CLI input.
    exchange = directory / "exchange-mex"
    exchange.mkdir()
    matrix = exchange / "matrix.mtx"
    cli.run("convert", *options, "--output", matrix)
    with matrix.open("rb") as source, gzip.open(exchange / "matrix.mtx.gz", "wb") as target:
        target.write(source.read())
    with gzip.open(exchange / "features.tsv.gz", "wt", newline="") as handle:
        labels = zip(cli.labels("var", *options), cli.labels("var", *options, "--symbols"), strict=True)
        csv.writer(handle, delimiter="\t", lineterminator="\n").writerows(
            (gene, symbol, "Gene Expression") for gene, symbol in labels
        )
    with gzip.open(exchange / "barcodes.tsv.gz", "wt") as handle:
        handle.write("\n".join(cli.labels("obs", *options)) + "\n")

    subprocess.run(["Rscript", "--vanilla", PEER_SCRIPT, exchange, *peers], check=True)
    roundtrip = exchange / "matrix-r.mtx"
    returned = directory / "matrix-r.npz"
    cli.run("convert", "--input", roundtrip, "--output", returned)
    np.testing.assert_array_equal(sparse.load_npz(returned).toarray(), COUNTS.T)
    labels = (exchange / "axis-r.tsv").read_text().splitlines()
    assert labels == [*GENES, *BARCODES]
    r_crossproduct = mmread(exchange / "crossprod-r.mtx", spmatrix=False).toarray()
    computed = directory / "crossprod.mtx"
    cli.run("crossprod", "--input", roundtrip, "--output", computed)
    np.testing.assert_array_equal(mmread(computed, spmatrix=False).toarray(), r_crossproduct)
    print("PASS R dgCMatrix values, sidecar axes, and cross-product differential")


def check_parquet(cli, directory, raw, barcodes, named_counts):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    # CLI order is authoritative. Deliberately permute complete rows in an
    # external sidecar and use string keys to recover observation order.
    labels = cli.labels("obs", *raw)
    totals = cli.integers(*raw, "--axis", "columns")
    sidecar = pa.table({
        "barcode": pa.array(labels[::-1], type=pa.string()),
        "total_counts": pa.array(totals[::-1], type=pa.uint64()),
        "manual_review": pa.array([True, None], type=pa.bool_()),
    })
    path = directory / "qc-sidecar.parquet"
    pq.write_table(sidecar, path)
    imported = pq.read_table(path)
    assert imported.schema == sidecar.schema
    assert len(imported.column("barcode").unique()) == len(labels)
    positions = pc.index_in(pa.array(labels), value_set=imported.column("barcode"))
    assert positions.null_count == 0
    restored = imported.take(positions)
    assert restored.column("barcode").to_pylist() == barcodes
    assert restored.column("total_counts").to_pylist() == list(map(int, named_counts.sum(axis=0)))
    assert restored.column("manual_review").to_pylist() == [None, True]
    print(f"PASS external Arrow/Parquet {pa.__version__} QC sidecar keyed by CLI barcodes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--r-peer", action="append", default=[], choices=["matrix", "seurat", "sce", "bpcells"])
    parser.add_argument("--parquet", action="store_true", help="exercise an external Arrow/Parquet metadata sidecar")
    args = parser.parse_args()
    print(", ".join(f"{package} {importlib.metadata.version(package)}" for package in ["scanpy", "anndata", "scipy", "numpy", "h5py"]), flush=True)
    cli = Cli(args.binary.resolve())
    with tempfile.TemporaryDirectory() as scratch:
        directory = Path(scratch)
        check_scanpy(cli, directory)
        counts_sidecar = check_noncanonical(cli, directory)
        check_loom(cli, directory)
        if args.r_peer:
            check_r(cli, directory, args.r_peer)
        if args.parquet:
            check_parquet(cli, directory, *counts_sidecar)
    for peer in ["matrix", "seurat", "sce", "bpcells"]:
        if peer not in args.r_peer and (peer != "matrix" or not args.r_peer):
            print(f"SKIP {peer} (--r-peer {peer} was not requested)")
    if not args.parquet:
        print("SKIP external Arrow/Parquet sidecar (--parquet was not requested)")


if __name__ == "__main__":
    main()

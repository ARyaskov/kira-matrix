"""Check feature and observation identity through native AnnData and pseudobulk."""

import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread


def check(binary, root, suffix):
    data = ad.AnnData(
        sparse.csr_matrix(np.array([[5, 0, 7], [0, 11, 3]], dtype=np.int32)),
        obs=pd.DataFrame(index=["b", "a"]),
        var=pd.DataFrame({"gene_ids": ["G2", "G1", "G3"], "symbol": ["X", "X", "Z"],
                          "measurement_unit": ["umi"] * 3, "feature_types": ["Gene Expression"] * 3}, index=["X", "X.1", "Z"]),
    )
    path = root / ("input." + suffix)
    (data.write_h5ad if suffix == "h5ad" else data.write_zarr)(path)
    def ordered(ids):
        return hashlib.sha256(b"".join(len(s).to_bytes(8, "little") + s for s in ids)).hexdigest()

    selected = root / ("selected." + suffix)
    manifest = root / ("selection-" + suffix + ".json")
    subprocess.run([binary, "select", "--input", path, "--output", selected, "--rows", "1,0",
                    "--cols", "2,1", "--provenance", manifest], check=True)
    record = json.loads(manifest.read_text())
    assert record["axes"]["observations_sha256"] == ordered([b"b", b"a"])
    assert record["output_axes"]["observations_sha256"] == ordered([b"a", b"b"])
    assert record["output_axes"]["features_sha256"] == ordered([b"Z", b"X.1"])
    dense = root / ("dense." + suffix)
    copied = root / ("copy." + suffix)
    manifest = root / ("copy-" + suffix + ".json")
    dense_data = data.copy()
    dense_data.X = data.X.toarray()
    (dense_data.write_h5ad if suffix == "h5ad" else dense_data.write_zarr)(dense)
    subprocess.run([binary, "convert", "--input", dense, "--output", copied,
                    "--provenance", manifest], check=True)
    copy = json.loads(manifest.read_text())
    assert copy["output_axes"]["features_sha256"] == ordered([b"X", b"X.1", b"Z"])
    assert copy["output_axes"]["features_sha256"] == copy["axes"]["features_sha256"]
    raw_path = root / ("raw." + suffix)
    raw_result = root / ("raw-out." + suffix)
    raw_manifest = root / ("raw-" + suffix + ".json")
    subset = data[:, :1].copy()
    subset.raw = data
    (subset.write_h5ad if suffix == "h5ad" else subset.write_zarr)(raw_path)
    subprocess.run([binary, "scale", "--input", raw_path, "--output", raw_result,
                    "--layer", "raw/X", "--overwrite-slot", "--factor", "2",
                    "--gene-id-column", "gene_ids", "--provenance", raw_manifest], check=True)
    record = json.loads(raw_manifest.read_text())
    assert record["output_axes"]["features_sha256"] == ordered([b"G2", b"G1", b"G3"])
    meta = root / "meta.tsv"
    meta.write_text("barcode\tsample_id\na\tA\nb\tB\n")
    sample_path = root / ("samples." + suffix)
    sample_data = data.copy()
    sample_data.obs_names = ["c", "c"]
    sample_data.obs["sample_id"] = ["B", "A"]
    (sample_data.write_h5ad if suffix == "h5ad" else sample_data.write_zarr)(sample_path)
    pairs, table = root / "pairs", root / "samples.tsv"
    table.write_text("barcode\tsample_id\nc\tA\nc\tB\n")
    grouped = root / f"sample-{suffix}.mtx"
    args = [binary, "pseudobulk", "--input", sample_path, "--metadata", table, "--output", grouped,
            "--input-state", "counts", "--sample-key", "--cell-ids", pairs]
    pairs.write_text("A\tc\nB\tc\n")
    denied = subprocess.run(args, capture_output=True)
    assert denied.returncode and b"ordered sample IDs differ" in denied.stderr and not grouped.exists()
    pairs.write_text("B\tc\nA\tc\n")
    subprocess.run(args, check=True)
    np.testing.assert_array_equal(mmread(grouped, spmatrix=True).toarray(), [[0, 11, 3], [5, 0, 7]])
    labels = root / "expected.txt"
    for peer in ["kira-scg", "kira-count"]:
        output = root / f"{suffix}-{peer}"
        args = [binary, "pseudobulk", "--input", path, "--bundle", peer, "--output", output,
                "--input-state", "counts", "--metadata", meta,
                "--gene-id-column", "gene_ids", "--gene-symbol-column", "symbol",
                "--feature-ids", labels, "--block-entries", "1"]
        labels.write_text("G1\nG2\nG3\n")
        bad = subprocess.run(args, capture_output=True)
        assert bad.returncode and b"ordered feature IDs differ" in bad.stderr and not output.exists(), bad
        labels.write_text("G2\nG1\nG3\n")
        subprocess.run(args, check=True)
        assert json.loads((output / "metadata.json").read_text())["source_unit"] == "umi"
        if peer == "kira-scg":
            assert (output / "genes.tsv").read_text().splitlines()[1:] == [
                f"{key}\t{symbol}\tGene Expression" for key, symbol in zip(["G2", "G1", "G3"], "XXZ")
            ]
            matrix = output / "counts.mtx"
        else:
            with gzip.open(output / "features.tsv.gz", "rt") as f:
                assert f.read().splitlines() == ["G2", "G1", "G3"]
            matrix = root / (suffix + ".mtx")
            subprocess.run([binary, "convert", "--input", output, "--output", matrix,
                            "--input-state", "counts", "--measurement-unit", "umi"], check=True)
        np.testing.assert_array_equal(mmread(matrix, spmatrix=True).toarray(), [[0, 5], [11, 0], [3, 7]])


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        for fmt in ["h5ad", "zarr"]:
            check(sys.argv[1], Path(tmp), fmt)

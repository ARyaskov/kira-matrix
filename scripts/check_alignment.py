"""Exercise joins and derived layers using independently written sparse AnnData inputs."""
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import anndata as ad
import h5py
import zarr
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread

from anndata_coverage import observed_mask


def exercise(directory, suffix):
    left, right = (directory / (name + suffix) for name in ("left", "right"))
    out = directory / "out.mtx"

    def store(path, names, values, key=None, ids=None, categories=None):
        data = ad.AnnData(sparse.csr_matrix([values], dtype=np.int32))
        data.var_names = names
        data.layers["counts"] = data.X * 2
        if key:
            data.var[key] = pd.Categorical(ids, categories=categories)
        (data.write_h5ad if suffix == ".h5ad" else data.write_zarr)(path)

    def join(*flags, fail=False):
        before = out.read_bytes() if out.exists() else None
        result = subprocess.run([sys.argv[1], "vstack", "--input", left, "--right", right,
                                 "--output", out, *flags], capture_output=True)
        assert (result.returncode != 0) == fail, (flags, result.stderr)
        if fail:
            assert (out.read_bytes() if out.exists() else None) == before
        else:
            return mmread(out, spmatrix=True).toarray()

    store(left, ["a", "b"], [-1, 2])
    for output_suffix in [".zarr", ".h5ad"]:
        invalid = directory / ("invalid" + output_suffix)
        run = subprocess.run([sys.argv[1], "convert", "--input", left, "--output", invalid,
                              "--input-state", "counts"], capture_output=True)
        assert run.returncode and b"measurement" in run.stderr and not invalid.exists(), run
    store(left, ["a", "b", "d"], [1, 2, 3])
    store(right, ["b", "c", "a"], [4, 5, 6])
    join(fail=True)
    np.testing.assert_array_equal(join("--join", "inner", "--block-entries", "1"), [[1, 2], [6, 4]])
    join("--join", "outer", fail=True)
    join("--join", "outer", "--fill-policy", "missing", fail=True)
    np.testing.assert_array_equal(join("--join", "outer", "--fill-policy", "zero"),
                                  [[1, 2, 3, 0], [6, 4, 0, 5]])
    check_annotated_result(directory, suffix, left, right)
    meta = directory / "cells.tsv"
    meta.write_text("barcode\tsample_id\n0\tS1\n")
    for profile in ["kira-count", "kira-scg"]:
        dest = directory / f"{profile}-{suffix[1:]}"
        subprocess.run([sys.argv[1], "pseudobulk", "--input", left, "--input-state", "counts",
                        "--block-entries", "1", "--bundle", profile, "--metadata", meta,
                        "--output", dest], check=True, capture_output=True)
        file = dest / ("counts.mtx" if profile == "kira-scg" else "matrix.mtx.gz")
        np.testing.assert_array_equal(mmread(file, spmatrix=True).toarray(), [[1], [2], [3]])
    np.testing.assert_array_equal(join("--join", "positional"), [[1, 2, 3], [4, 5, 6]])
    join("--join", "outer", "--fill-policy", "zero", "--right-layer", "counts", fail=True)
    join("--join", "inner", "--left-state", "counts", "--right-state", "normalized", fail=True)
    np.testing.assert_array_equal(join("--join", "inner", "--layer", "counts"), [[2, 4], [12, 8]])
    np.testing.assert_array_equal(join("--join", "inner", "--right-layer", "counts",
                                       "--left-state", "counts", "--right-state", "counts"),
                                  [[1, 2], [12, 8]])

    store(right, ["a", "b", "d"], [-2, 0, 1])
    join("--input-state", "counts", fail=True)
    join("--left-state", "counts", "--right-state", "counts", fail=True)
    store(right, ["a", "b", "d"], [2, 0, 1])
    join("--left-state", "counts", "--right-state", "counts", "--input-state", "binary", fail=True)
    names = ("--left-reference", "GRCh38", "--right-reference", "GRCh38")
    join(*names, fail=True)
    join(*names, "--allow-unverified-metadata")
    store(right, ["a", "b", "d"], [2, 0, 1], "genome", ["GRCh37"] * 3)
    join(*names, "--allow-unverified-metadata", fail=True)
    store(left, ["geneX", "geneY"], [3, 11], "ensembl", ["ENSG1", "ENSG2"])
    store(right, ["geneX", "geneY"], [23, 41], "gene_ids", ["ENSG2", "ENSG1"],
          ["ENSG2", "ENSG1"])
    key_flags = ("--left-join-key", "ensembl", "--right-join-key", "gene_ids")
    # The indexes agree but the stable IDs are ordered differently.
    join(*key_flags, fail=True)
    np.testing.assert_array_equal(join("--join", "inner", *key_flags), [[3, 11], [41, 23]])
    join("--join", "positional", *key_flags, fail=True)
    join("--join-key", "not_a_column", fail=True)
    join("--left-unit", "umi", "--right-unit", "reads", fail=True)
    join("--left-reference", "GRCh37", "--right-reference", "GRCh38", fail=True)
    join("--left-feature-type", "RNA", "--right-feature-type", "ADT", fail=True)
    store(right, ["geneX", "geneY"], [23, 41], "gene_ids", ["ENSG1", None])
    join("--join", "inner", *key_flags, fail=True)
    store(right, ["geneX", "geneY"], [23, 41], "gene_ids", ["ENSG1", "ENSG1"])
    join("--join", "inner", *key_flags, fail=True)


def check_annotated_result(directory, suffix, left, right):
    expected = [[1, 2, 3, 0], [6, 4, 0, 5]]
    out = directory / f"joined{suffix}"
    bundle = directory / f"{suffix[1:]}.mtxbundle"
    base = [sys.argv[1], "vstack", "--input", left, "--right", right,
            "--join", "outer", "--fill-policy", "missing", "--block-entries", "1"]
    result = subprocess.run([*base, "--output", out], capture_output=True)
    assert result.returncode != 0 and b"--missing-export" in result.stderr
    assert not out.exists()
    compact = [*base, "--missing-export", "compact"]
    result = subprocess.run([*compact, "--max-entries", "5", "--output", out], capture_output=True)
    assert result.returncode != 0 and not out.exists(), result.stderr
    result = subprocess.run([*compact, "--output", out], capture_output=True, check=True)
    assert b"unavailable measurements" in result.stderr
    data = (ad.read_h5ad if suffix == ".h5ad" else ad.read_zarr)(out)
    np.testing.assert_array_equal(data.X.toarray(), expected)
    assert data.X.dtype == np.int32, data.X.dtype
    assert list(data.obs_names) == ["left:0", "right:0"]
    assert list(data.var_names) == ["a", "b", "d", "c"]
    assert list(data.obs["kira_original_id"]) == ["0", "0"]
    assert list(data.obs["kira_source"]) == ["left", "right"]
    if suffix == ".h5ad":
        for reader in ("scio-u64", "scio-f32", "scio-f64"):
            target = directory / f"{reader}.mtx"
            command = [sys.argv[1], "normalize", "--input", out, "--input-format", reader,
                       "--input-state", "counts", "--target-sum", "10000", "--output", target]
            refused = subprocess.run(command, capture_output=True)
            assert refused.returncode and b"unavailable measurements" in refused.stderr
            assert not target.exists()
            subprocess.run([*command, "--treat-unmeasured-as-zero"], check=True)
            np.testing.assert_allclose(mmread(target, spmatrix=True).toarray().sum(axis=0), [10000, 10000])
    metadata = data.uns["kira_concat"]
    assert metadata["fill_policy"] == "missing" and metadata["stacked_axis"] == "obs"
    np.testing.assert_array_equal(metadata["left"], [True, True, True, False])
    np.testing.assert_array_equal(metadata["right"], [True, True, False, True])
    expected_mask = [[True, True, True, False], [True, True, False, True]]
    np.testing.assert_array_equal(observed_mask(data), expected_mask)
    assert "kira_observed" not in data.layers

    masked = directory / f"joined-mask{suffix}"
    mask_command = [*base, "--output", masked, "--missing-export", "mask-layer"]
    reject = subprocess.run([*mask_command, "--missing-mask-bytes", "7"], capture_output=True)
    assert reject.returncode != 0 and b"--missing-mask-bytes" in reject.stderr
    assert not masked.exists()
    subprocess.run([*mask_command, "--missing-mask-bytes", "8"], check=True)
    with_mask = (ad.read_h5ad if suffix == ".h5ad" else ad.read_zarr)(masked)
    assert with_mask.layers["kira_observed"].dtype == np.bool_
    np.testing.assert_array_equal(with_mask.layers["kira_observed"], expected_mask)

    subset = directory / f"joined-subset{suffix}"
    subprocess.run([sys.argv[1], "select", "--input", masked, "--output", subset,
                    "--rows", "1,0", "--cols", "3,2", "--block-entries", "1"], check=True)
    with_subset = (ad.read_h5ad if suffix == ".h5ad" else ad.read_zarr)(subset)
    np.testing.assert_array_equal(observed_mask(with_subset), [[True, False], [False, True]])
    np.testing.assert_array_equal(with_subset.layers["kira_observed"], [[True, False], [False, True]])

    rejoined = directory / f"rejoined{suffix}"
    rejoin = [sys.argv[1], "vstack", "--input", subset, "--right", subset,
              "--output", rejoined, "--metadata-merge", "drop-explicitly"]
    denied = subprocess.run(rejoin, capture_output=True)
    assert denied.returncode and b"unavailable measurements" in denied.stderr
    assert not rejoined.exists()
    subprocess.run([*rejoin, "--treat-unmeasured-as-zero"], check=True)
    reread = (ad.read_h5ad if suffix == ".h5ad" else ad.read_zarr)(rejoined)
    np.testing.assert_array_equal(reread.uns["kira_concat"]["zero_imputed_inputs"], [True, True])
    np.testing.assert_array_equal(reread.X.toarray(), [[5, 0], [0, 3], [5, 0], [0, 3]])

    left_only = directory / f"left-only{suffix}"
    subprocess.run([sys.argv[1], "select", "--input", masked, "--output", left_only,
                    "--rows", "0", "--cols", "3,0"], check=True)
    third = directory / f"third{suffix}"
    third_panel = ad.AnnData(sparse.csr_matrix([[20, 10]], dtype=np.int32))
    third_panel.var_names = ["a", "c"]
    (third_panel.write_h5ad if suffix == ".h5ad" else third_panel.write_zarr)(third)
    composed = directory / f"composed{suffix}"
    subprocess.run([sys.argv[1], "vstack", "--input", left_only, "--right", third,
                    "--output", composed, "--join", "outer", "--fill-policy", "missing",
                    "--missing-export", "mask-layer", "--metadata-merge", "drop-explicitly"], check=True)
    joined = (ad.read_h5ad if suffix == ".h5ad" else ad.read_zarr)(composed)
    assert list(joined.var_names) == ["c", "a"]
    np.testing.assert_array_equal(joined.X.toarray(), [[0, 1], [10, 20]])
    np.testing.assert_array_equal(observed_mask(joined), [[False, True], [True, True]])
    np.testing.assert_array_equal(joined.layers["kira_observed"], [[False, True], [True, True]])
    assert not np.any(joined.uns["kira_concat"]["zero_imputed_inputs"])

    hleft, hright, hout = (directory / (name + suffix) for name in ("hleft", "hright", "hjoined"))
    for source, target in ((left, hleft), (right, hright)):
        transposed = (ad.read_h5ad if suffix == ".h5ad" else ad.read_zarr)(source).T
        # The transposition fixture needs only the assay and axis IDs.
        transposed = ad.AnnData(transposed.X, obs=transposed.obs, var=transposed.var)
        (transposed.write_h5ad if suffix == ".h5ad" else transposed.write_zarr)(target)
    subprocess.run([sys.argv[1], "hstack", "--input", hleft, "--right", hright,
                    "--join", "outer", "--fill-policy", "missing", "--missing-export", "mask-layer",
                    "--output", hout, "--block-entries", "1"], check=True)
    transposed = (ad.read_h5ad if suffix == ".h5ad" else ad.read_zarr)(hout)
    np.testing.assert_array_equal(transposed.X.toarray(), np.array(expected).T)
    np.testing.assert_array_equal(observed_mask(transposed), np.array(expected_mask).T)
    np.testing.assert_array_equal(transposed.layers["kira_observed"], np.array(expected_mask).T)

    sum_command = [sys.argv[1], "sum", "--input", out]
    unknown = subprocess.run(sum_command, capture_output=True)
    assert unknown.returncode != 0 and b"unavailable measurements" in unknown.stderr
    explicit = subprocess.run([*sum_command, "--treat-unmeasured-as-zero"],
                              capture_output=True, check=True)
    assert int(explicit.stdout) == 21

    subprocess.run([*base, "--output", bundle], check=True)
    np.testing.assert_array_equal(mmread(bundle / "matrix.mtx", spmatrix=True).toarray(), expected)

    def read_tsv(name):
        with (bundle / name).open(newline="", encoding="utf-8") as table:
            return list(csv.reader(table, delimiter="\t"))

    assert read_tsv("obs.tsv") == [["id", "source", "original_id"],
                                   ["left:0", "left", "0"], ["right:0", "right", "0"]]
    assert read_tsv("var.tsv") == [["id"], ["a"], ["b"], ["d"], ["c"]]
    assert read_tsv("coverage.tsv") == [["id", "left_observed", "right_observed"],
                                        ["a", "true", "true"], ["b", "true", "true"],
                                        ["d", "true", "false"], ["c", "false", "true"]]
    assert read_tsv("join.tsv") == [["stacked_axis", "fill_policy"], ["obs", "missing"]]

    for source in (bundle, bundle / "matrix.mtx"):
        command = [sys.argv[1], "sum", "--input", source]
        refused = subprocess.run(command, capture_output=True)
        assert refused.returncode and b"unavailable measurements" in refused.stderr, refused
        accepted = subprocess.run([*command, "--treat-unmeasured-as-zero"],
                                  check=True, capture_output=True)
        assert int(accepted.stdout) == 21
    rhs_out = directory / f"rhs-{suffix[1:]}.mtx"
    numeric = directory / f"numeric-{suffix[1:]}.mtx"
    numeric.write_bytes((bundle / "matrix.mtx").read_bytes())
    rhs = [sys.argv[1], "add", "--input", numeric, "--right", bundle / "matrix.mtx",
           "--output", rhs_out, "--positional"]
    refused = subprocess.run(rhs, capture_output=True)
    assert refused.returncode and b"right operand bundle contains unavailable" in refused.stderr
    assert not rhs_out.exists()
    subprocess.run([*rhs, "--treat-unmeasured-as-zero"], check=True, capture_output=True)
    np.testing.assert_array_equal(mmread(rhs_out, spmatrix=True).toarray(), np.array(expected) * 2)
    variables = subprocess.run([sys.argv[1], "var", "--input", bundle],
                               check=True, capture_output=True, text=True)
    assert variables.stdout.splitlines() == ['"a"', '"b"', '"d"', '"c"']
    (bundle / "join.tsv").write_text("stacked_axis\tfill_policy\nobs\tunknown\n")
    malformed = subprocess.run([sys.argv[1], "sum", "--input", bundle,
                                "--treat-unmeasured-as-zero"], capture_output=True)
    assert malformed.returncode and b"fill policy" in malformed.stderr, malformed
    check_indexed_coverage(out, suffix)


def check_indexed_coverage(path, suffix):
    if suffix == ".h5ad":
        with h5py.File(path, "r+") as handle:
            uns = handle["uns"]
            coverage = uns["kira_concat"]
            for group in (coverage, uns):
                names = sorted(group.keys())
                for index, name in enumerate(names):
                    group.move(name, f"item_{index}")
                group.attrs["encoding-version"] = "0.2.0"
                group.attrs["dict:keys"] = np.array(names, dtype=h5py.string_dtype())
    else:
        root = zarr.open_group(str(path), mode="r+")
        uns = root["uns"]
        coverage = uns["kira_concat"]
        for group, directory in ((coverage, path / "uns" / "kira_concat"), (uns, path / "uns")):
            names = sorted(group.keys())
            group.attrs.update({"encoding-version": "0.2.0", "dict:keys": names})
            for index, name in enumerate(names):
                (directory / name).rename(directory / f"item_{index}")
    command = [sys.argv[1], "sum", "--input", path]
    refused = subprocess.run(command, capture_output=True)
    assert refused.returncode and b"unavailable measurements" in refused.stderr, refused
    accepted = subprocess.run([*command, "--treat-unmeasured-as-zero"],
                              check=True, capture_output=True)
    assert int(accepted.stdout) == 21



def check_transform_layers(directory, suffix):
    source, normalized, replaced, chained, collision = (
        directory / (name + suffix)
        for name in ("layers", "normalized", "replaced", "chained", "collision")
    )
    data = ad.AnnData(sparse.csr_matrix([[1, 3]], dtype=np.int32))
    data.layers["counts"] = data.X.copy()
    data.var["measurement_state"] = ["counts", "counts"]
    data.var["measurement_unit"] = ["umi", "umi"]

    data.obsm["X_pca"] = np.array([[9.0, 8.0]])
    data.uns["annotation"] = "preserve"
    write = data.write_h5ad if suffix == ".h5ad" else data.write_zarr
    read = ad.read_h5ad if suffix == ".h5ad" else ad.read_zarr
    write(source)
    command = [sys.argv[1], "normalize", "--input", source, "--input-state", "counts",
               "--layer", "counts", "--target-sum", "10000"]
    subprocess.run([*command, "--output", normalized], check=True)
    checked = read(normalized)
    np.testing.assert_array_equal(checked.X.toarray(), [[1, 3]])
    np.testing.assert_array_equal(checked.layers["counts"].toarray(), [[1, 3]])
    np.testing.assert_allclose(checked.layers["kira_normalized"].toarray(), [[2500, 7500]])
    np.testing.assert_array_equal(checked.obsm["X_pca"], [[9.0, 8.0]])
    assert checked.uns["annotation"] == "preserve"

    def records(dataset):
        return [json.loads(value.tobytes()) for value in dataset.uns["kira_layer_history"].values()]

    history, = records(checked)
    assert history["operation"] == "normalize"
    assert history["source_slot"] == "layers/counts"
    assert history["target_slot"] == "layers/kira_normalized"
    assert history["replaced_existing_slot"] is False
    assert history["dependent_results_may_be_stale"] is False
    assert "target_sum=10000" in history["parameters"]
    assert history["source_measurement"] == {"state": "counts", "unit": None}
    assert history["target_measurement"] == {"state": "normalized", "unit": None}

    def assert_state(path, layer, intended, *args, succeeds=True):
        command = [sys.argv[1], "sum", "--input", path, "--layer", layer,
                   "--input-state", intended, *args]
        run = subprocess.run(command, capture_output=True)
        assert (run.returncode == 0) == succeeds, run
        if not succeeds:
            assert b"selected AnnData slot" in run.stderr, run
        return run.stdout

    # Integer-looking normalized data must not be accepted as counts.
    assert_state(normalized, "kira_normalized", "counts", succeeds=False)
    assert float(assert_state(normalized, "kira_normalized", "normalized")) == 10000
    assert int(assert_state(normalized, "X", "counts", "--measurement-unit", "umi")) == 4
    assert_state(normalized, "X", "counts", "--measurement-unit", "read", succeeds=False)
    if suffix == ".h5ad":
        assert_state(normalized, "kira_normalized", "counts", "--input-format", "scio-f64", succeeds=False)

    copied = directory / ("normalized-copy" + suffix)
    subprocess.run([sys.argv[1], "convert", "--input", normalized, "--layer", "kira_normalized",
                    "--output-layer", "frozen", "--output", copied], check=True)
    assert_state(copied, "frozen", "counts", succeeds=False)
    assert float(assert_state(copied, "frozen", "normalized")) == 10000
    joined = directory / ("normalized-joined" + suffix)
    subprocess.run([sys.argv[1], "vstack", "--input", normalized, "--right", normalized,
                    "--layer", "kira_normalized", "--input-state", "normalized",
                    "--output", joined], check=True, capture_output=True)
    assert float(assert_state(joined, "X", "normalized")) == 20000
    assert_state(joined, "X", "counts", succeeds=False)

    failed = subprocess.run([*command, "--output", collision, "--output-layer", "counts"],
                            capture_output=True)
    assert failed.returncode != 0 and b"already exists" in failed.stderr
    assert not collision.exists()
    subprocess.run([*command, "--output", replaced, "--overwrite-slot"], check=True)
    checked = read(replaced)
    np.testing.assert_allclose(checked.layers["counts"].toarray(), [[2500, 7500]])
    np.testing.assert_array_equal(read(source).layers["counts"].toarray(), [[1, 3]])
    history, = records(checked)
    assert history["target_slot"] == history["source_slot"] == "layers/counts"
    assert history["replaced_existing_slot"] is True
    assert history["dependent_results_may_be_stale"] is True

    subprocess.run([sys.argv[1], "scale", "--input", normalized,
                    "--layer", "kira_normalized", "--factor", "2", "--output", chained], check=True)
    checked = read(chained)
    np.testing.assert_allclose(checked.layers["kira_scale"].toarray(), [[5000, 15000]])
    assert {record["operation"] for record in records(checked)} == {"normalize", "scale"}


def check_native_modalities(directory, suffix):
    data = ad.AnnData(sparse.csr_matrix([[1, 3]], dtype=np.int32))
    data.var["feature_types"] = pd.Categorical(["Gene Expression", "Antibody Capture"])
    source = directory / ("mixed" + suffix)
    homogeneous = directory / ("rna" + suffix)
    raw_source = directory / ("raw-mixed" + suffix)
    out = directory / ("multimodal-normalized" + suffix)
    out_mtx = directory / ("native-modalities-" + suffix[1:] + ".mtx")
    read = ad.read_h5ad if suffix == ".h5ad" else ad.read_zarr

    def write(dataset, path):
        (dataset.write_h5ad if suffix == ".h5ad" else dataset.write_zarr)(path)

    def normalize(path, output, *options, error=None):
        result = subprocess.run([sys.argv[1], "normalize", "--input", path,
                                 "--input-state", "counts", "--target-sum", "10000",
                                 "--output", output, *options], capture_output=True)
        if error is None:
            assert result.returncode == 0, result.stderr
        else:
            assert result.returncode != 0 and error in result.stderr, result.stderr
            assert not output.exists()

    write(data, source)
    normalize(source, out, error=b"mixed AnnData modalities")
    normalize(source, out, "--feature-type", "Gene Expression", error=b"feature type selection")
    normalize(source, out, "--feature-type", "all")
    np.testing.assert_allclose(read(out).layers["kira_normalized"].toarray(), [[2500, 7500]])
    rna = data[:, :1].copy()
    write(rna, homogeneous)
    normalize(homogeneous, out_mtx)
    np.testing.assert_allclose(mmread(out_mtx, spmatrix=True).toarray(), [[10000]])
    rna.raw = data
    write(rna, raw_source)
    normalize(raw_source, directory / ("raw-mixed-" + suffix[1:] + ".mtx"),
              "--layer", "raw/X", error=b"mixed AnnData modalities")


def check_joined_metadata(directory, suffix):
    left, right, out, dropped = (
        directory / (name + suffix)
        for name in ("metadata-left", "metadata-right", "metadata-out", "metadata-dropped")
    )
    read = ad.read_h5ad if suffix == ".h5ad" else ad.read_zarr

    def store(path, sample, order, types, donor=None):
        value = np.array([[13, 27]], dtype=np.int32)[:, order]
        data = ad.AnnData(sparse.csr_matrix(value))
        data.obs["sample_id"] = [sample]
        data.obs["batch_order"] = pd.Categorical(
            [sample], categories=["sample-b", "sample-a"], ordered=True)
        if donor is not None:
            data.obs["donor"] = pd.Categorical([donor])
        data.var_names = np.array(["geneA", "proteinB"])[order]
        data.var["gene_ids"] = np.array(["ENSG0001", "ADT0002"])[order]
        data.var["feature_types"] = pd.Categorical(np.array(types)[order])
        data.var["annotation_release"] = np.array([7, 11], dtype=np.uint64)[order]
        (data.write_h5ad if suffix == ".h5ad" else data.write_zarr)(path)

    modalities = ["Gene Expression", "Antibody Capture"]
    store(left, "sample-a", [0, 1], modalities, "donor-a")
    store(right, "sample-b", [1, 0], modalities)
    command = [sys.argv[1], "vstack", "--input", left, "--right", right, "--join", "inner"]

    def run(*flags, output=out, error=None):
        result = subprocess.run([*command, "--output", output, *flags], capture_output=True)
        if error:
            assert result.returncode != 0 and error in result.stderr, result.stderr
            assert not output.exists()
        else:
            assert result.returncode == 0, result.stderr

    run(error=b"no metadata at axis key")
    run("--metadata-merge", "require-equal", error=b"require-equal needs the column")
    run("--metadata-merge", "allow-missing")
    merged = read(out)
    assert merged.obs["sample_id"].tolist() == ["sample-a", "sample-b"]
    assert merged.obs["batch_order"].cat.ordered
    assert merged.obs["batch_order"].cat.categories.tolist() == ["sample-b", "sample-a"]
    assert merged.obs["batch_order"].tolist() == ["sample-a", "sample-b"]
    assert merged.obs["donor"].iloc[0] == "donor-a" and pd.isna(merged.obs["donor"].iloc[1])
    assert merged.var["gene_ids"].tolist() == ["ENSG0001", "ADT0002"]
    assert merged.var["feature_types"].tolist() == modalities
    assert merged.var["annotation_release"].dtype == np.uint64
    assert merged.var["annotation_release"].tolist() == [7, 11]
    np.testing.assert_array_equal(merged.X.toarray(), [[13, 27], [13, 27]])

    plan = [sys.argv[1], "normalize", "--input", out, "--input-state", "counts", "--target-sum", "10000",
            "--output", directory / ("normalized-metadata" + suffix)]
    rejected = subprocess.run(plan, capture_output=True)
    assert rejected.returncode != 0 and b"mixed AnnData modalities" in rejected.stderr, rejected.stderr
    subprocess.run([*plan, "--feature-type", "all"], check=True)
    run("--metadata-merge", "drop-explicitly", output=dropped)
    assert list(read(dropped).var.columns) == []
    assert list(read(dropped).obs.columns) == ["kira_original_id", "kira_source"]

    store(right, "sample-b", [1, 0], ["Antibody Capture", "Antibody Capture"], "donor-b")
    run(error=b'conflicting metadata at axis key "geneA"',
        output=directory / ("metadata-conflict" + suffix))
    store(right, "sample-b", [1, 0], modalities, "donor-b")
    run("--metadata-merge", "require-equal", output=directory / ("metadata-equal" + suffix))


def check_join_measurement_schema(directory, suffix):
    left = directory / ("schema-left" + suffix)
    right = directory / ("schema-right" + suffix)
    output = directory / ("schema-" + suffix[1:] + ".mtx")
    left_data = ad.AnnData(sparse.csr_matrix([[1, 2]], dtype=np.int32))
    left_data.var_names = ["a", "b"]
    left_data.var["genome"] = ["GRCh38", "GRCm39"]
    left_data.var["measurement_unit"] = ["read", "read"]
    left_data.var["feature_types"] = ["RNA", "ADT"]
    right_data = left_data[:, [1, 0]].copy()
    right_data.X = sparse.csr_matrix([[5, 8]], dtype=np.int32)
    write = lambda data, path: (data.write_h5ad if suffix == ".h5ad" else data.write_zarr)(path)
    write(left_data, left)
    write(right_data, right)
    command = [sys.argv[1], "vstack", "--input", left, "--right", right,
               "--output", output, "--join", "inner"]
    subprocess.run([*command, "--input-state", "counts", "--measurement-unit", "read"],
                   check=True, capture_output=True)
    np.testing.assert_array_equal(mmread(output, spmatrix=True).toarray(), [[1, 2], [8, 5]])
    refused = subprocess.run([*command, "--input-state", "counts", "--measurement-unit", "umi"],
                             capture_output=True)
    assert refused.returncode and b"measurement_unit" in refused.stderr, refused
    for field in ("genome", "feature_types"):
        wrong = right_data.copy()
        wrong.var[field] = wrong.var[field].to_numpy()[::-1]
        write(wrong, right)
        before = output.read_bytes()
        refused = subprocess.run(command, capture_output=True)
        assert refused.returncode and field.encode() in refused.stderr, refused
        assert output.read_bytes() == before


def check_missing_float_annotations(directory, suffix):
    left, right, output = (directory / (name + suffix) for name in ("nan-left", "nan-right", "nan-out"))
    read = ad.read_h5ad if suffix == ".h5ad" else ad.read_zarr

    def write(path, keys, values):
        data = ad.AnnData(sparse.csr_matrix([[1, 4, 9]], dtype=np.int32))
        data.var_names = keys
        data.var["calibration"] = np.array(values, dtype=np.float32)
        (data.write_h5ad if suffix == ".h5ad" else data.write_zarr)(path)

    write(left, ["missing", "one-sided", "zero"], [np.nan, np.nan, -0.0])
    write(right, ["zero", "one-sided", "missing"], [0.0, 2.5, np.nan])
    command = [sys.argv[1], "vstack", "--input", left, "--right", right, "--join", "inner"]
    strict = subprocess.run([*command, "--output", output, "--metadata-merge", "require-equal"],
                            capture_output=True)
    assert strict.returncode and b"one-sided" in strict.stderr, strict
    subprocess.run([*command, "--output", output, "--metadata-merge", "allow-missing"],
                         check=True, capture_output=True)
    calibrated = read(output).var["calibration"].to_numpy()
    assert calibrated.dtype == np.float32
    np.testing.assert_array_equal(calibrated, [np.nan, 2.5, -0.0])
    assert np.signbit(calibrated[2])
    write(right, ["zero", "one-sided", "missing"], [4.0, 2.5, np.nan])
    conflict = subprocess.run([*command, "--output", directory / ("nan-conflict" + suffix),
                               "--metadata-merge", "allow-missing"], capture_output=True)
    assert conflict.returncode and b'axis key "zero"' in conflict.stderr, conflict


def check_streamed_join(directory, suffix):
    left, right, out = (directory / (name + suffix) for name in ("stream-left", "stream-right", "stream-out"))
    large = 2**53
    lhs = ad.AnnData(sparse.csr_matrix(
        (np.array([large, 0, 13, 17], dtype=np.uint64), [0, 2, 1, 2], [0, 2, 4]),
        shape=(2, 3)))
    lhs.var_names = ["b", "a", "c"]
    rhs = ad.AnnData(sparse.csc_matrix(np.array([[23, large + 1, 29]], dtype=np.uint64)))
    rhs.var_names = ["c", "x", "b"]
    for path, data in ((left, lhs), (right, rhs)):
        (data.write_h5ad if suffix == ".h5ad" else data.write_zarr)(path)
    cmd = [sys.argv[1], "vstack", "--input", left, "--right", right, "--output", out,
           "--join", "outer", "--fill-policy", "zero", "--storage", "csc", "--block-entries", "1"]
    limited = subprocess.run([*cmd, "--max-entries", "6"], capture_output=True)
    assert limited.returncode != 0 and not out.exists(), limited.stderr
    subprocess.run([*cmd, "--max-entries", "7"], check=True)
    read = ad.read_h5ad if suffix == ".h5ad" else ad.read_zarr
    checked = read(out)
    assert list(checked.var_names) == ["b", "a", "c", "x"]
    assert checked.X.format == "csc" and checked.X.has_canonical_format and checked.X.nnz == 7
    assert checked.X.dtype == np.uint64
    np.testing.assert_array_equal(checked.X.toarray(),
                                  np.array([[large, 0, 0, 0], [0, 13, 17, 0],
                                            [29, 0, 23, large + 1]], dtype=np.uint64))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        for suffix in (".h5ad", ".zarr"):
            exercise(Path(tmp), suffix)
            check_transform_layers(Path(tmp), suffix)
            check_native_modalities(Path(tmp), suffix)
            check_joined_metadata(Path(tmp), suffix)
            check_join_measurement_schema(Path(tmp), suffix)
            check_missing_float_annotations(Path(tmp), suffix)
            check_streamed_join(Path(tmp), suffix)
            print(suffix, "ordered, intersected, union and positional joins passed")

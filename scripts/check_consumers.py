#!/usr/bin/env python3
"""Exercise supplied KIRA executables with independently expected small fixtures."""

import argparse
import csv
from decimal import Decimal
import gzip
from importlib.metadata import version
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import tomllib


PEERS = ("kira-count", "kira-scg", "kira-spliceqc")
CORE_GENES = (
    "SNRPC", "SNRPA", "SNRNP70", "SF3A1", "SF3A2", "SF3B1", "PRPF3",
    "PRPF4", "SNRNP200", "PRPF8", "EFTUD2", "SNRNP40", "SF3B2", "SF3B3",
    "SRSF1", "SRSF2", "SRSF3", "HNRNPA1", "HNRNPA2B1", "HNRNPC",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def invoke(binary, *arguments, check=True):
    result = subprocess.run([binary, *map(str, arguments)], capture_output=True, text=True, timeout=60)
    if check and result.returncode:
        raise ValueError(f"{binary.name} {arguments[0]} failed:\n{result.stderr[-3000:]}")
    return result


def read_gzip(path):
    with gzip.open(path, "rt", encoding="utf-8") as file:
        return file.read()


def rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file, delimiter="\t"))


def check_mtx(path, shape, field, entries):
    lines = path.read_text(encoding="utf-8").splitlines()
    parts = lines[0].lower().split()
    require(parts == ["%%matrixmarket", "matrix", "coordinate", field, "general"], str(lines[0]))
    records = [line.split() for line in lines[1:] if line.strip() and not line.startswith("%")]
    require(tuple(map(int, records[0])) == (*shape, len(records) - 1), f"Invalid extent in {path}")
    actual = {}
    for row, col, value in records[1:]:
        coordinate = (int(row), int(col))
        require(1 <= coordinate[0] <= shape[0] and 1 <= coordinate[1] <= shape[1],
                f"Out-of-range coordinate {coordinate}")
        require(coordinate not in actual, f"Duplicate coordinate {coordinate}")
        actual[coordinate] = int(value) if field == "integer" else Decimal(value)
    require(actual == entries, f"{path.name} values differ. Expected {entries}, got {actual}")


def write_mex(root, genes, cells, counts, symbols=None):
    root.mkdir()
    (root / "features.tsv").write_text(
        "".join(f"{gene}\t{symbol}\tGene Expression\n" for gene, symbol in zip(genes, symbols or genes)),
        encoding="utf-8"
    )
    (root / "barcodes.tsv").write_text("".join(f"{cell}\n" for cell in cells), encoding="utf-8")
    entries = [(row + 1, col + 1, value) for (row, col), value in counts.items()]
    (root / "matrix.mtx").write_text(
        f"%%MatrixMarket matrix coordinate integer general\n{len(genes)} {len(cells)} {len(entries)}\n"
        + "".join(f"{row} {col} {value}\n" for row, col, value in entries),
        encoding="utf-8",
    )


def validate_readback(report, features, samples, expected, units):
    """Compare decoded axes and 1-based coordinates without rounding large counts."""
    require(report["features"] == features, "Consumer reordered or renamed features")
    require(report["samples"] == samples, "Consumer reordered or renamed groups")
    require(report["value_units"] == units, "Consumer changed assignment units")
    entries = {}
    for row, col, value in report["entries"]:
        key = row, col
        require(type(row) is int and type(col) is int and key not in entries, "Invalid coordinate")
        require(isinstance(value, (str, Decimal)) or type(value) is int, "Expected exact counts")
        entries[key] = Decimal(value)
    require(entries == expected, "Consumer decoded unexpected counts")


def check_readback(reader, directory, features, samples, expected, units):
    if reader is None:
        print(f"NOT RUN downstream readback of {directory.name}. No reader supplied.", flush=True)
        return
    report = json.loads(invoke(reader, directory).stdout, parse_float=Decimal)
    validate_readback(report, features, samples, expected, units)
    print(f"PASS downstream readback of {directory.name} with {reader.name}.", flush=True)


def check_count(matrix_bin, peer, root, reader=None):
    annotation = root / "genes.gtf"
    annotation.write_text(
        'chr1\tfixture\texon\t101\t200\t.\t+\t.\tgene_id "G1";\n'
        'chr1\tfixture\texon\t150\t250\t.\t+\t.\tgene_id "G2";\n'
        'chr1\tfixture\texon\t301\t400\t.\t+\t.\tgene_id "G3";\n',
        encoding="utf-8",
    )
    samples = [root / "sample-z.sam", root / "sample-a.sam"]
    for sample, positions in zip(samples, [(105, 110, 155), (305,)]):
        sample.write_text(
            "@HD\tVN:1.6\n@SQ\tSN:chr1\tLN:1000\n"
            + "".join(
                f"read-{idx}\t0\tchr1\t{pos}\t60\t10M\t*\t0\t0\tAAAAAAAAAA\tIIIIIIIIII\tNH:i:1\n"
                for idx, pos in enumerate(positions)
            ),
            encoding="utf-8",
        )
    for weighted in (False, True):
        field = "real" if weighted else "integer"
        units = "weighted_assignments" if weighted else "integer_assignments"
        export = root / f"count-{field}"
        extra = ["--assignment", "fractional"] if weighted else []
        invoke(
            peer, "count", "--unit", "alignment", "--bam", samples[0], "--bam", samples[1],
            "--annotation", annotation, "--out-format", "mtx-bundle", "--output", export, *extra,
        )
        columns = read_gzip(export / "samples.tsv.gz").splitlines()
        require(columns == list(map(str, samples)), f"Unexpected sample axis {columns}")
        require(read_gzip(export / "features.tsv.gz").splitlines() == ["G1", "G2", "G3"],
                "Unexpected count feature axis")
        metadata = json.loads((export / "metadata.json").read_text(encoding="utf-8"))
        require(metadata["matrix_field"] == field and metadata["value_units"] == units,
                "Count bundle scale differs")
        converted = root / f"matrix-{field}.mtx"
        mode = "kira-count"
        invoke(matrix_bin, "convert", "--input-format", mode, "--input", export, "--output", converted)
        observed = invoke(matrix_bin, "obs", "--input-format", mode, "--input", export)
        require([json.loads(line) for line in observed.stdout.splitlines()] == columns,
                "Reader changed sample orientation or identity")
        observed = invoke(matrix_bin, "var", "--input-format", mode, "--input", export)
        require([json.loads(line) for line in observed.stdout.splitlines()] == ["G1", "G2", "G3"],
                "Reader changed feature orientation or identity")
        expected = {(1, 1): Decimal("2.5"), (2, 1): Decimal("0.5"), (3, 2): 1} if weighted else {
            (1, 1): 2, (3, 2): 1
        }
        check_mtx(converted, (3, 2), field, expected)
        design = root / f"groups-{field}.tsv"
        design.write_text("barcode\tsample_id\n" + "".join(
            f"{sample}\ts{i}\n" for i, sample in reversed(list(enumerate(columns)))))
        result = root / f"regrouped-{field}"
        invoke(matrix_bin, "pseudobulk", "--input", export, "--bundle", "kira-count",
               "--input-state", "fractional-counts" if weighted else "counts",
               "--metadata", design, "--output", result)
        observed = json.loads((result / "metadata.json").read_text())
        for key in ("schema_version", "shape", "rows", "columns", "value_units", "matrix_field"):
            require(observed[key] == metadata[key], f"Count schema changed at {key}")
        require(read_gzip(result / "features.tsv.gz") == read_gzip(export / "features.tsv.gz"),
                "Count feature labels changed")
        restored = root / f"restored-{field}.mtx"
        invoke(matrix_bin, "convert", "--input", result, "--output", restored)
        check_mtx(restored, (3, 2), field, expected)
        check_readback(reader, result, ["G1", "G2", "G3"], ["pseudobulk_1", "pseudobulk_2"],
                       expected, units)


def check_scg(matrix_bin, peer, root, reader=None):
    mex = root / "scg-input"
    genes, cells = ["g3", "g1", "g2"], ["cell-z", "cell-a"]
    large = 9_007_199_254_740_993
    write_mex(mex, genes, cells, {(0, 0): large, (0, 1): 2, (1, 0): 3, (2, 1): 11})
    metadata = root / "cells.tsv"
    metadata.write_text("barcode\tsample_id\ncell-a\tsample-1\ncell-z\tsample-1\n", encoding="utf-8")
    out = root / "scg-output"
    invoke(
        peer, "pseudobulk", "--input", mex, "--metadata", metadata, "--group-by", "sample_id",
        "--min-cells", 2, "--format", "both", "--out", out,
    )
    require([row["gene_id"] for row in rows(out / "genes.tsv")] == genes, "SCG feature axis differs")
    design = rows(out / "design.tsv")
    require(len(design) == 1 and design[0]["sample_id"] == "sample-1", "SCG sample axis differs")
    require(int(design[0]["library_size"]) == large + 16, "SCG exact library size differs")
    require(int(design[0]["n_cells"]) == 2, "SCG group membership differs")
    matrix = root / "kira-grouped.mtx"
    design = invoke(
        matrix_bin, "pseudobulk", "--input", mex, "--input-state", "counts",
        "--metadata", metadata, "--output", matrix,
    )
    require(design.stdout.splitlines()[1] == "0\tsample-1\t2", "KIRA group membership differs")
    # Both tools preserve genes on rows and replace the cell axis with groups.
    expected = {(1, 1): large + 2, (2, 1): 3, (3, 1): 11}
    bundle = root / "matrix-scg"
    invoke(matrix_bin, "pseudobulk", "--input", mex, "--input-state", "counts",
           "--metadata", metadata, "--output", bundle, "--bundle", "kira-scg")
    for table in ["genes.tsv", "samples.tsv", "design.tsv"]:
        require(rows(bundle / table) == rows(out / table), f"SCG contract differs in {table}")
    for result in (matrix, out / "counts.mtx", bundle / "counts.mtx"):
        check_mtx(result, (3, 1), "integer", expected)
    check_readback(reader, bundle, genes, ["pseudobulk_1"], expected, "integer_assignments")


def read_splice_cache(path):
    contents = path.read_bytes()
    magic, version, n_genes, n_cells, counts, totals, genes, cells = struct.unpack_from(
        "<8sIIIQQQQ", contents
    )
    require(magic == b"KIRAEXP1" and version in (1, 2), f"Unknown splice cache {magic!r} v{version}")
    gene_ids = struct.unpack_from("<Q", contents, 52)[0] if version == 2 else len(contents)

    def strings(start, end):
        data = contents[start:end]
        require(data.endswith(b"\0"), "Truncated splice cache labels")
        return data[:-1].decode("utf-8").split("\0")

    feature_names = strings(genes, cells)
    cell_names = strings(cells, gene_ids)
    require(len(feature_names) == n_genes and len(cell_names) == n_cells, "Splice cache axis lengths differ")
    library_sizes = struct.unpack_from(f"<{n_cells}Q", contents, totals)
    actual = {}
    for feature in feature_names:
        start, length = struct.unpack_from("<QI", contents, counts)
        require(start == counts + 12 and start + 8 * length <= totals, "Invalid splice cache row offsets")
        for col, value in struct.iter_unpack("<II", contents[start:start + 8 * length]):
            require(col < n_cells and (feature, cell_names[col]) not in actual, "Invalid splice cache cell index")
            actual[feature, cell_names[col]] = value
        counts = start + 8 * length
    require(counts == totals, "Splice cache value extent differs")
    identifiers = strings(gene_ids, len(contents)) if version == 2 else None
    require(identifiers is None or len(identifiers) == n_genes, "Splice cache gene ID extent differs")
    return version, feature_names, cell_names, library_sizes, actual, identifiers


def check_spliceqc(matrix_bin, peer, root):
    path = root / "splice-input"
    genes, cells = CORE_GENES, ["cell-z", "cell-a", "cell-b"]
    counts = {(row, col): 100 + 3 * row + col for row in range(len(genes)) for col in range(len(cells))}
    identifiers = [f"feature-{idx:03d}" for idx in range(len(genes))]
    write_mex(path, identifiers, cells, counts, symbols=genes)
    out = root / "splice-output"
    expected = {(genes[row], cells[col]): value for (row, col), value in counts.items()}
    observed = invoke(matrix_bin, "sum", "--input-format", "scio-u64", "--input", path, "--axis", "columns")
    expected_sizes = {cell: sum(expected[gene, cell] for gene in genes) for cell in cells}
    require(list(map(int, observed.stdout.splitlines())) == [expected_sizes[cell] for cell in cells],
            "Matrix reader column totals differ")
    # The fixture has fewer genes than the current CLI's default QC threshold.
    # Place the count threshold at the median independently verified total.
    help_text = invoke(peer, "run", "--help").stdout
    threshold = sorted(expected_sizes.values())[1]
    extra = ["--min-genes", 0, "--min-counts", threshold] if "--min-genes" in help_text else []
    invoke(peer, "run", "--input", path, "--out", out, "--threads", 1, "--tsv", *extra)
    if extra:
        # Current versions remove their private cache after use. Compare public
        # cell results by name since the peer sorts the input barcodes.
        results = rows(out / "cells.tsv")
        require(len(results) == len(cells), "Splice cell count differs")
        flags = {row["cell_name"]: row["low_depth"] for row in results}
        expected_flags = {cell: str(size < threshold).lower() for cell, size in expected_sizes.items()}
        require(flags == expected_flags, f"Splice depth decisions differ: {flags}")
        print("Validated public splice depth flags and barcode identities at the count boundary.")
        if not (out / "expr.bin").exists():
            return
    version, features, barcodes, sizes, actual, stored_ids = read_splice_cache(out / "expr.bin")
    require(sorted(features) == sorted(genes) and sorted(barcodes) == sorted(cells),
            "Splice cache label identities differ")
    require(actual == expected, "Splice cache values differ by named coordinates")
    if stored_ids is not None:
        require(dict(zip(features, stored_ids)) == dict(zip(genes, identifiers)), "Splice cache gene IDs differ")
    require(list(sizes) == [expected_sizes[cell] for cell in barcodes], "Splice cache library sizes differ")
    print(f"Validated sparse KIRAEXP1 v{version} via peer output. The dense expr.bin adapter uses KIRAMTX.")


def check_cross_formats(matrix_bin, root):
    import anndata
    import h5py
    import numpy as np
    from scipy.sparse import csc_matrix, csr_matrix

    writers = ", ".join(f"{name} {version(name)}" for name in ("anndata", "h5py", "scipy"))
    print(f"Cross-format reference writers: {writers}", flush=True)
    genes, cells = ["gene-3", "gene-1", "gene-2"], ["cell-z", "cell-a"]
    large = 4_294_967_295
    counts = {(0, 0): large, (1, 0): 3, (1, 1): 5, (2, 1): 11}
    expected = {(row + 1, col + 1): value for (row, col), value in counts.items()}
    dense = np.zeros((len(genes), len(cells)), dtype=np.uint32)
    for coordinate, value in counts.items():
        dense[coordinate] = value
    mex = root / "same-mex"
    write_mex(mex, genes, cells, counts)
    tenx = root / "same.h5"
    sparse = csc_matrix(dense)
    with h5py.File(tenx, "w") as output:
        matrix = output.create_group("matrix")
        matrix.create_dataset("shape", data=np.array(sparse.shape, dtype=np.uint64))
        matrix.create_dataset("data", data=sparse.data)
        matrix.create_dataset("indices", data=sparse.indices.astype(np.uint32))
        matrix.create_dataset("indptr", data=sparse.indptr.astype(np.uint32))
        matrix.create_dataset("barcodes", data=np.asarray(cells, dtype="S"))
        features = matrix.create_group("features")
        features.create_dataset("id", data=np.asarray(genes, dtype="S"))
        features.create_dataset("name", data=np.asarray(genes, dtype="S"))
        features.create_dataset("feature_type", data=np.asarray(["Gene Expression"] * len(genes), dtype="S"))
    ann = root / "same.h5ad"
    annotations = anndata.AnnData(csr_matrix(dense.T))
    annotations.obs_names = cells
    annotations.var_names = genes
    annotations.layers["counts"] = annotations.X.copy()
    annotations.write_h5ad(ann)
    for index, source in enumerate([mex, tenx, ann]):
        common = ["--input-format", "scio-u64", "--input", source]
        if source == ann:
            common += ["--layer", "counts"]
        for command, labels in [("obs", cells), ("var", genes)]:
            observed = invoke(matrix_bin, command, *common)
            require([json.loads(line) for line in observed.stdout.splitlines()] == labels,
                    f"{source.name} changed {command} labels")
        converted = root / f"cross-format-{index}.mtx"
        invoke(matrix_bin, "convert", *common, "--output", converted)
        check_mtx(converted, dense.shape, "integer", expected)
    direct = root / "cross-format-direct.mtx"
    invoke(matrix_bin, "convert", "--input", ann, "--layer", "counts", "--output", direct)
    check_mtx(direct, dense.T.shape, "integer", {(col, row): value for (row, col), value in expected.items()})
    print("PASS 10x MEX, 10x HDF5, and AnnData named counts with explicit transposition.", flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("--cross-formats", action="store_true", help="compare 10x MEX, 10x HDF5 and H5AD")
    parser.add_argument("--projects", type=Path, default=Path(__file__).resolve().parents[2])
    for peer in PEERS:
        parser.add_argument(f"--{peer}", type=Path, help=f"path to an already built {peer} executable")
    for peer in ("kira-count", "kira-scg"):
        parser.add_argument(f"--{peer}-reader", type=Path,
                            help="consumer executable accepting a bundle path and emitting decoded JSON")
    args = parser.parse_args()
    for name in ["kira_count", "kira_scg"]:
        if getattr(args, name + "_reader") and not getattr(args, name):
            parser.error("a downstream reader also requires its peer producer executable")
    checks = dict(zip(PEERS, (check_count, check_scg, check_spliceqc)))
    matrix = args.matrix.resolve(strict=True)
    print(invoke(matrix, "--version").stdout.strip(), flush=True)
    with tempfile.TemporaryDirectory(prefix="kira-consumers-") as temporary:
        root = Path(temporary)
        if args.cross_formats:
            check_cross_formats(matrix, root)
        for peer in PEERS:
            repo = args.projects / peer
            manifest = repo / "Cargo.toml"
            version = "unavailable"
            if manifest.is_file():
                version = tomllib.loads(manifest.read_text(encoding="utf-8"))["package"]["version"]
            lock = repo / "Cargo.lock"
            dependencies = []
            if lock.is_file():
                packages = tomllib.loads(lock.read_text(encoding="utf-8"))["package"]
                dependencies = [
                    f'{p["name"]} {p["version"]}' for p in packages
                    if p["name"] in ("kira-scio", "kira-matrix", "kira-shared-sc-cache")
                ]
            binary = getattr(args, peer.replace("-", "_"))
            description = f"{peer} checkout {version}, resolved dependencies {dependencies}"
            if binary is None:
                print(f"NOT RUN {description}. No executable supplied.", flush=True)
                continue
            binary = binary.resolve(strict=True)
            reported_version = invoke(binary, "--version").stdout.strip()
            print(f"RUN {description}. Executable {reported_version} at {binary}.", flush=True)
            if version != "unavailable" and not reported_version.endswith(f" {version}"):
                print("VERSION DRIFT. The supplied binary does not identify the inspected checkout.", flush=True)
            peer_root = root / peer
            peer_root.mkdir()
            reader = getattr(args, peer.replace("-", "_") + "_reader", None)
            readers = [reader.resolve(strict=True)] if reader else []
            checks[peer](matrix, binary, peer_root, *readers)
            print(f"PASS {peer} serialized output checks.", flush=True)


if __name__ == "__main__":
    main()

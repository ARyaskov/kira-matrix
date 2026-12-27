"""Compare the public TF-IDF profiles with Signac's RunTFIDF."""

import argparse
from hashlib import file_digest
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy import sparse
from scipy.io import mmread, mmwrite


SIGNAC_ORACLE = r"""
suppressPackageStartupMessages(library(Matrix))
parameters <- commandArgs(trailingOnly = TRUE)
if (length(parameters) == 4L) {
  reference <- getFromNamespace("RunTFIDF.default", "Signac")
  message("Signac ", packageVersion("Signac"))
} else {
  definitions <- parse(file = parameters[[5]])
  reference <- NULL
  for (statement in definitions) {
    if (is.call(statement) &&
        identical(statement[[1]], as.name("<-")) &&
        identical(statement[[2]], as.name("RunTFIDF.default")) &&
        is.call(statement[[3]]) &&
        identical(statement[[3]][[1]], as.name("function"))) {
      reference <- eval(statement[[3]])
      break
    }
  }
  stopifnot(is.function(reference))
}
message("R ", getRversion(), ", Matrix ", packageVersion("Matrix"))
counts <- t(readMM(parameters[[1]]))
for (method in 1:4) {
  for (mode in c("inferred", "supplied")) {
    weights <- if (mode == "supplied") scan(parameters[[4]], quiet = TRUE)
    transformed <- reference(
      object = counts,
      method = method,
      scale.factor = as.double(parameters[[3]]),
      idf = weights,
      verbose = FALSE
    )
    invisible(writeMM(t(transformed), file.path(parameters[[2]], paste0(mode, "-", method, ".mtx"))))
  }
}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument(
        "--signac-source",
        type=Path,
        help="read RunTFIDF.default from a trusted release's R/preprocessing.R",
    )
    parser.add_argument("--skip-lsi", action="store_true", help="allow a build without linalg")
    args = parser.parse_args()
    binary = args.binary.resolve()
    # Includes repeated counts, an empty observation and an undetected feature.
    # Signac's features-by-cells convention is handled inside the R oracle.
    counts = sparse.csr_matrix([[4, 1, 0, 0], [2, 0, 0, 1], [0, 0, 0, 0]], dtype=np.float64)
    options = []
    if args.signac_source:
        path = args.signac_source.resolve()
        with path.open("rb") as source:
            print(f"Signac source={path} sha256={file_digest(source, 'sha256').hexdigest()}")
        options.append(path)
    with tempfile.TemporaryDirectory() as scratch:
        directory = Path(scratch)
        source = directory / "counts.mtx"
        mmwrite(source, counts)
        idf = directory / "idf.txt"
        np.savetxt(idf, [1.5, 2.3, 3.4, 4.5])
        for scale in [10, 10_000]:
            subprocess.run(
                ["Rscript", "--vanilla", "-e", SIGNAC_ORACLE, source, directory, str(scale), idf, *options],
                check=True,
            )
            for method in range(1, 5):
                for mode in ["inferred", "supplied"]:
                    output = directory / "kira.mtx"
                    weight_args = ["--positional", "--idf", idf] if mode == "supplied" else []
                    subprocess.run(
                        [
                            binary, "tfidf", "--input", source, "--output", output,
                            "--input-state", "counts", "--observations", "rows",
                            "--profile", f"signac-{method}", "--scale", str(scale), *weight_args,
                        ],
                        check=True,
                    )
                    expected = mmread(directory / f"{mode}-{method}.mtx").toarray()
                    actual = mmread(output).toarray()
                    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0)
                    print(f"RunTFIDF {method=} {scale=} {mode=} "
                          f"max_abs_error={np.max(np.abs(actual - expected)):.3g}")
                    if args.skip_lsi:
                        continue
                    result = subprocess.run(
                        [
                            binary, "lsi", "--input", source, "--input-state", "counts",
                            "--observations", "rows", "--profile", f"signac-{method}",
                            "--scale", str(scale), "--rank", "2", "--vectors", *weight_args,
                        ],
                        text=True,
                        check=True,
                        capture_output=True,
                    )
                    check_lsi(result.stdout, expected)


def check_lsi(report, expected):
    records = {}
    for line in report.splitlines():
        key, index, *values = line.split("\t")
        if key in {"singular_value", "left", "right"}:
            rows = records.setdefault(key, [])
            assert int(index) == len(rows)
            rows.append([float(value) for value in values])
    left, singular, adjoint = np.linalg.svd(expected, full_matrices=False)
    actual = np.asarray(records["singular_value"]).ravel()
    np.testing.assert_allclose(actual, singular[:2], rtol=1e-12)
    for basis, actual_panel in [(left[:, :2], records["left"]), (adjoint[:2].T, records["right"])]:
        actual_panel = np.asarray(actual_panel)
        np.testing.assert_allclose(actual_panel @ actual_panel.T, basis @ basis.T, atol=1e-10)


if __name__ == "__main__":
    main()

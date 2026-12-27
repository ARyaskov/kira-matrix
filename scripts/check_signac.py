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
if (length(parameters) == 3L) {
  reference <- getFromNamespace("RunTFIDF.default", "Signac")
  message("Signac ", packageVersion("Signac"))
} else {
  definitions <- parse(file = parameters[[4]])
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
for (method in 1:3) {
  transformed <- reference(
    object = counts,
    method = method,
    scale.factor = as.double(parameters[[3]]),
    verbose = FALSE
  )
  invisible(writeMM(t(transformed), file.path(parameters[[2]], paste0(method, ".mtx"))))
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
        for scale in [10, 10_000]:
            subprocess.run(
                ["Rscript", "--vanilla", "-e", SIGNAC_ORACLE, source, directory, str(scale), *options],
                check=True,
            )
            for method in range(1, 4):
                output = directory / "kira.mtx"
                subprocess.run(
                    [
                        binary, "tfidf", "--input", source, "--output", output,
                        "--profile", f"signac-{method}", "--scale", str(scale),
                    ],
                    check=True,
                )
                expected = mmread(directory / f"{method}.mtx").toarray()
                actual = mmread(output).toarray()
                np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0)
                print(f"RunTFIDF method={method} scale={scale} max_abs_error={np.max(np.abs(actual - expected)):.3g}")


if __name__ == "__main__":
    main()

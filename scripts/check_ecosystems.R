suppressPackageStartupMessages(library(Matrix))

args <- commandArgs(trailingOnly = TRUE)
directory <- args[[1]]
peers <- args[-1]
features <- read.delim(
  file.path(directory, "features.tsv.gz"), header = FALSE,
  colClasses = "character", check.names = FALSE
)
barcodes <- read.delim(
  file.path(directory, "barcodes.tsv.gz"), header = FALSE,
  colClasses = "character", check.names = FALSE
)[[1]]
genes <- features[[1]]
counts <- as(as(readMM(file.path(directory, "matrix.mtx")), "generalMatrix"), "CsparseMatrix")
stopifnot(inherits(counts, "dgCMatrix"))
dimnames(counts) <- list(genes, barcodes)
expected <- matrix(c(0, 6, 0, 2, 2, 1, 5, 0, 7, 0, 2, 8, 0, 2, 3, 1, 0, 0, 0, 0), nrow = 4L)
dimnames(expected) <- list(
  c("ENSG000004.1", "ENSG000002.4", "ENSG000005.1", "ENSG000001.3"),
  c("0002", "AAAC-1", "0001", "GGTC-1", "EMPTY-1")
)
stopifnot(identical(as.matrix(counts), expected))
invisible(writeMM(counts, file.path(directory, "matrix-r.mtx")))
writeLines(c(rownames(counts), colnames(counts)), file.path(directory, "axis-r.tsv"))
invisible(writeMM(crossprod(counts), file.path(directory, "crossprod-r.mtx")))
message("PASS R ", getRversion(), " Matrix ", packageVersion("Matrix"))

if ("seurat" %in% peers) {
  loaded <- Seurat::Read10X(directory, gene.column = 1L, unique.features = TRUE)
  stopifnot(identical(as.matrix(loaded), expected))
  object <- Seurat::CreateSeuratObject(loaded, min.cells = 0L, min.features = 0L)
  assay <- SeuratObject::LayerData(object, assay = "RNA", layer = "counts")
  stopifnot(identical(as.matrix(assay), expected))
  message("PASS Seurat ", packageVersion("Seurat"), " Read10X and RNA counts")
}

if ("sce" %in% peers) {
  experiment <- SingleCellExperiment::SingleCellExperiment(assays = list(counts = counts))
  stopifnot(identical(as.matrix(SummarizedExperiment::assay(experiment, "counts")), expected))
  message("PASS SingleCellExperiment ", packageVersion("SingleCellExperiment"), " counts assay")
}

if ("bpcells" %in% peers) {
  storage <- file.path(directory, "bpcells")
  BPCells::write_matrix_dir(counts, dir = storage)
  backed <- BPCells::open_matrix_dir(storage)
  stopifnot(identical(dimnames(backed), dimnames(expected)))
  stopifnot(all(as.matrix(backed) == expected))
  stopifnot(all(BPCells::colSums(backed) == colSums(expected)))
  message("PASS BPCells ", packageVersion("BPCells"), " on-disk matrix and column sums")
}

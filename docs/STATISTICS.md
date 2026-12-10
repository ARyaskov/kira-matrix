# Statistics

Exact integer sums and counts retain their own numerical path. Floating-point moments include implicit zeros and report undefined values separately. Per-axis quantiles use linear interpolation over stored values plus a virtual run of implicit zeros. This avoids allocating that run. Quantile computation can convert physical orientation for segment-local work.

Use `--ddof 1` for sample variance and `--ddof 0` for population variance. Correlation, covariance, rank and top-k are not implemented in this baseline.

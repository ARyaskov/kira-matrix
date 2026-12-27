# Recover the observations-by-variables mask from AnnData join metadata.
# Supply the kira_source column of the stacked observations or variables.
kira_observed_mask <- function(metadata, source, n_obs, n_var,
                               max_bytes = 64 * 1024^2) {
    dims <- c(n_obs, n_var)
    if (any(!is.finite(dims)) || any(dims < 0) ||
        any(dims != floor(dims)) || !is.finite(max_bytes) ||
        max_bytes < 0 || prod(dims) * 4 > max_bytes) {
        stop("observed mask exceeds its uncompressed byte limit or has invalid dimensions")
    }
    policy <- metadata$fill_policy
    if (isTRUE(policy %in% c("zero", "reject"))) {
        return(matrix(TRUE, nrow = n_obs, ncol = n_var))
    }
    if (!identical(policy, "missing")) stop("unknown AnnData fill policy")
    axis <- metadata$stacked_axis
    if (!isTRUE(axis %in% c("obs", "var"))) stop("unknown stacked axis")
    stacked <- if (axis == "obs") n_obs else n_var
    shared <- if (axis == "obs") n_var else n_obs
    if (length(source) != stacked || anyNA(source) ||
        any(!source %in% c("left", "right"))) {
        stop("kira_source must identify left or right for every stacked coordinate")
    }
    source <- as.character(source)
    coverage <- list(left = metadata$left, right = metadata$right)
    if (!all(vapply(coverage, function(flags) {
        is.logical(flags) && is.null(dim(flags)) &&
            length(flags) == shared && !anyNA(flags)
    }, logical(1)))) stop("coverage flags must be boolean vectors matching the shared axis")
    observed <- matrix(FALSE, nrow = n_obs, ncol = n_var)
    for (i in seq_along(source)) {
        if (axis == "obs") {
            observed[i, ] <- coverage[[source[i]]]
        } else {
            observed[, i] <- coverage[[source[i]]]
        }
    }
    observed
}

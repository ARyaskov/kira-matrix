source("scripts/anndata_coverage.R")
metadata <- list(fill_policy = "missing", stacked_axis = "obs",
                 left = c(TRUE, TRUE, FALSE), right = c(FALSE, TRUE, TRUE))
source_ids <- factor(c("right", "left", "right"), levels = c("right", "left"))
expected <- rbind(c(FALSE, TRUE, TRUE), c(TRUE, TRUE, FALSE), c(FALSE, TRUE, TRUE))
actual <- kira_observed_mask(metadata, source_ids, 3L, 3L, max_bytes = 36L)
stopifnot(identical(actual, expected))
metadata$stacked_axis <- "var"
stopifnot(identical(kira_observed_mask(metadata, source_ids, 3L, 3L), t(expected)))
stopifnot(inherits(try(kira_observed_mask(metadata, source_ids, 3L, 3L,
                                        max_bytes = 35L), silent = TRUE), "try-error"))
stopifnot(inherits(try(kira_observed_mask(metadata, c("other", "left", "right"),
                                        3L, 3L), silent = TRUE), "try-error"))

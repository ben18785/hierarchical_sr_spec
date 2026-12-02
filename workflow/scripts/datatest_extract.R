# Raw x-y datasets of the data-adjudicated prior test (rule datatest_extract).
#   Rscript datatest_extract.R <raw_dir> <spec.json> <out.csv>
# spec.json: [{family, pkg, object, x, y, group: [...], filter}] (config datatest.families,
# csv objects left out). pkg "datasets" is R's own datasets package; any other package is
# read from data/ of its source tarball <raw_dir>/<pkg>_<version>.tar.gz (never installed or
# loaded). Output columns: family, object, dataset, x, y (one row per observation; rows with
# non-finite x or y dropped).
suppressMessages(library(jsonlite))
args <- commandArgs(trailingOnly = TRUE)
raw <- args[1]
spec <- fromJSON(args[2], simplifyVector = FALSE)
out <- args[3]
tmp <- tempfile("dt")
dir.create(tmp)
unpacked <- character(0)

get_obj <- function(pkg, obj) {
  if (pkg == "datasets") {
    return(as.data.frame(getExportedValue("datasets", obj)))
  }
  if (!(pkg %in% unpacked)) {
    tb <- Sys.glob(file.path(raw, paste0(pkg, "_*.tar.gz")))
    stopifnot(length(tb) == 1)
    untar(tb, exdir = tmp)
    unpacked <<- c(unpacked, pkg)
  }
  d <- file.path(tmp, pkg, "data")
  f <- file.path(d, paste0(obj, ".rda"))
  if (file.exists(f)) {
    e <- new.env()
    load(f, e)
    return(as.data.frame(e[[obj]]))
  }
  f <- file.path(d, paste0(obj, ".txt"))
  if (file.exists(f)) {
    return(read.table(f, header = TRUE, sep = "", stringsAsFactors = FALSE))
  }
  stop(paste("no data file for", pkg, obj))
}

rows <- list()
for (s in spec) {
  d <- get_obj(s$pkg, s$object)
  if (!is.null(s$filter) && nchar(s$filter) > 0) {
    d <- d[eval(parse(text = s$filter), d), , drop = FALSE]
  }
  miss <- setdiff(c(s$x, s$y, unlist(s$group)), names(d))
  if (length(miss)) {
    cat("SKIPPED", s$object, ": no column", paste(miss, collapse = ","), "; columns:", paste(names(d), collapse = ","), "\n")
    next
  }
  g <- if (length(s$group)) {
    apply(d[, unlist(s$group), drop = FALSE], 1, function(r) paste(trimws(as.character(r)), collapse = "_"))
  } else rep("", nrow(d))
  ds <- ifelse(g == "", paste0(s$family, ":", s$object), paste0(s$family, ":", s$object, ":", g))
  x <- as.numeric(d[[s$x]])
  y <- as.numeric(d[[s$y]])
  ok <- is.finite(x) & is.finite(y)
  rows[[length(rows) + 1]] <- data.frame(family = s$family, object = s$object, dataset = ds[ok], x = x[ok], y = y[ok])
  cat(s$family, s$object, sum(ok), "points,", length(unique(ds[ok])), "datasets\n")
}
res <- do.call(rbind, rows)
res <- res[order(res$dataset, res$x), ]
write.csv(res, out, row.names = FALSE)
cat("R", R.version.string, "\n")

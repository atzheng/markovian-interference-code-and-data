# Fail unless two CSV tables agree: same columns, rows and text, and numbers equal up to rounding.
#
# usage: Rscript scripts/compare_tables.R <table.csv> <expected.csv>
tol <- 1e-9   # relative; floating-point differences between machines are around 1e-16

args <- commandArgs(trailingOnly = TRUE)
read <- function(path) read.csv(path, check.names = FALSE, stringsAsFactors = FALSE)
new <- read(args[1])
old <- read(args[2])
fail <- function(...) {
  message(args[1], " differs from ", args[2], ": ", ...)
  quit(status = 1)
}

if (!identical(names(new), names(old))) fail("columns")
if (nrow(new) != nrow(old)) fail("number of rows")
for (col in names(old)) {
  x <- new[[col]]
  y <- old[[col]]
  same <- if (is.numeric(x) && is.numeric(y)) x == y | abs(x - y) <= tol * abs(y) else x == y
  same <- ifelse(is.na(x) | is.na(y), is.na(x) & is.na(y), same)
  if (!all(same)) fail("column ", col, ", row ", which(!same)[1])
}

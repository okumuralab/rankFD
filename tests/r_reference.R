args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 5) {
  stop("usage: r_reference.R INPUT EFFECT HYPOTHESIS ALPHA CI_METHOD")
}

input_path <- args[[1]]
effect <- args[[2]]
hypothesis <- args[[3]]
alpha <- as.numeric(args[[4]])
ci_method <- args[[5]]

suppressPackageStartupMessages(library(rankFD))
namespace <- asNamespace("rankFD")

input <- read.csv(input_path, stringsAsFactors = FALSE)
group_ids <- sort(unique(input$group))
groups <- lapply(group_ids, function(id) input$value[input$group == id])
sizes <- vapply(groups, length, integer(1))
values <- unlist(groups, use.names = FALSE)
factor_ids <- factor(
  rep(seq_along(groups), sizes),
  levels = seq_along(groups)
)

effects <- get("Effects", envir = namespace)(values, factor_ids, effect)
a <- length(groups)
contrast <- diag(a) - matrix(1 / a, nrow = a, ncol = a)

if (hypothesis == "H0F") {
  wald <- get("Wald", envir = namespace)(
    c(effects$pd), contrast, effects$VH0F
  )
  anova <- get("ANOVATYP", envir = namespace)(
    c(effects$pd), contrast, effects$VH0F, sizes
  )
  kruskal <- get("KWTEST", envir = namespace)(
    c(effects$pd), effects$varKW, sizes
  )
  covariance <- effects$VH0F * effects$N
} else {
  wald <- get("Wald", envir = namespace)(
    c(effects$pd), contrast, effects$VBF / effects$N
  )
  anova <- get("ANOVATYPH0P", envir = namespace)(
    c(effects$pd), contrast, effects$VBF, sizes, effects$dfATS
  )
  kruskal <- numeric(0)
  covariance <- effects$VBF
}

standard_errors <- sqrt(diag(effects$VBF) / effects$N)
confidence_interval <- get("Limits", envir = namespace)(
  c(effects$pd), effects$VBF, alpha, effects$N, ci_method
)

emit <- function(name, values) {
  formatted <- format(
    as.numeric(values),
    digits = 17,
    scientific = TRUE,
    trim = TRUE
  )
  cat(name, "=", paste(formatted, collapse = ","), "\n", sep = "")
}

emit("relative_effects", effects$pd)
emit("standard_errors", standard_errors)
emit("confidence_interval", t(confidence_interval))
emit("covariance", t(covariance))
emit("sample_sizes", sizes)
emit("wald", wald)
emit("anova", anova)
emit("kruskal", kruskal)

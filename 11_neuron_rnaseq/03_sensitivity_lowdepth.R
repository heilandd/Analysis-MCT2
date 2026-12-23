# Sensitivity analysis: the same DESeq2 model (~ genotype * lactate) after dropping the two
# libraries with fewer than 200,000 assigned reads, which correlate least with their replicates
# and dominate PC3; reports the concordance of the log fold changes with the full model.
#
# Inputs:  results/rnaseq/dds.rds, results/rnaseq/DE_<contrast>.csv (01_deseq2.R)
# Outputs: results/rnaseq/DE_sensitivity10_<contrast>.csv,
#          results/rnaseq/DE_sensitivity10_summary.csv

suppressMessages(library(DESeq2))
source("src/common/config.R")
set.seed(1)

MIN_LIBRARY_SIZE <- 2e5

dds <- readRDS(results_path("rnaseq", "dds.rds"))
drop <- colnames(dds)[colSums(counts(dds)) < MIN_LIBRARY_SIZE]
cat("dropping:", drop, "\n")

d2 <- dds[, !colnames(dds) %in% drop]
d2$lactate <- droplevels(d2$lactate)
d2$genotype <- droplevels(d2$genotype)
d2 <- DESeq(d2, quiet = TRUE)
d2L <- d2
d2L$lactate <- relevel(d2L$lactate, "lactate")
design(d2L) <- ~ genotype * lactate
d2L <- DESeq(d2L, quiet = TRUE)

cmp <- list(
  Cre_vs_Ctrl_noLactate = list(d2, "genotype_Cre_vs_Ctrl"),
  Cre_vs_Ctrl_Lactate   = list(d2L, "genotype_Cre_vs_Ctrl"),
  Lactate_vs_none_Ctrl  = list(d2, "lactate_lactate_vs_none"),
  Interaction           = list(d2, "genotypeCre.lactatelactate")
)

summ <- list()
for (nm in names(cmp)) {
  r <- as.data.frame(results(cmp[[nm]][[1]], name = cmp[[nm]][[2]], alpha = 0.05))
  full <- read.csv(results_path("rnaseq", paste0("DE_", nm, ".csv")))
  full <- full[match(rownames(r), full$gene_id), ]
  ok <- !is.na(r$stat) & !is.na(full$stat)
  rho <- cor(r$log2FoldChange[ok], full$log2FC[ok], method = "spearman")
  top <- order(full$p)[1:200]
  sign_conc <- mean(sign(r$log2FoldChange[top]) == sign(full$log2FC[top]), na.rm = TRUE)
  write.csv(data.frame(gene_id = rownames(r), symbol = full$symbol, r),
            results_path("rnaseq", paste0("DE_sensitivity10_", nm, ".csv")), row.names = FALSE)
  summ[[nm]] <- data.frame(
    contrast = nm,
    n_libraries = ncol(d2),
    q_lt_0.05 = sum(r$padj < 0.05, na.rm = TRUE),
    spearman_log2FC_vs_full = round(rho, 3),
    sign_concordance_top200_full = round(sign_conc, 3)
  )
}
summ <- do.call(rbind, summ)
print(summ)
write.csv(summ, results_path("rnaseq", "DE_sensitivity10_summary.csv"), row.names = FALSE)
cat("done:", ncol(d2), "libraries retained of", ncol(dds), "\n")

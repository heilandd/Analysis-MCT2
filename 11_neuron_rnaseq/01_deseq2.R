# Library QC, the DESeq2 model (~ genotype * lactate) and the five contrasts for the nanopore
# bulk RNA-seq of purified cortical neurons (MCT2fl/fl with control or Cre lentivirus, without
# [NL] or with [WL] 10 mM lactate, n = 3 per group, 12 libraries).
#
# CAVEAT: the two culture batches (batch 1 = no lactate, batch 2 = lactate) are perfectly
# confounded with the lactate factor. The lactate main effect therefore cannot be separated from
# the culture batch and is reported as exploratory. The genotype effects within each lactate
# condition and the genotype x lactate interaction are the defensible contrasts.
#
# Inputs:  rnaseq_counts (featureCounts gene-level matrix), rnaseq_gene_annotation (GENCODE
#          gene table with ensembl_gene_id, symbol, gene_biotype, chr)
# Outputs: results/rnaseq/sample_qc.csv, pca.csv, sample_correlation_*.csv,
#          normalized_counts.csv, vst_expression.csv, mct_ldh_counts.csv,
#          DE_<contrast>.csv, DE_summary.csv, dds.rds, vsd.rds, sessionInfo_01_deseq2.txt

suppressMessages({library(DESeq2); library(matrixStats)})
source("src/common/config.R")
set.seed(1)

## ---- counts and annotation ---------------------------------------------------------------
raw <- read.delim(data_path("rnaseq_counts"), check.names = FALSE)
cts <- as.matrix(raw[, 7:ncol(raw)])
rownames(cts) <- raw$Geneid
ann <- read.delim(data_path("rnaseq_gene_annotation"))
ann <- ann[match(sub("\\..*$", "", rownames(cts)), ann$ensembl_gene_id), ]
ann$symbol[is.na(ann$symbol)] <- sub("\\..*$", "", rownames(cts))[is.na(ann$symbol)]
cat("annotated", sum(!is.na(ann$gene_id)), "of", nrow(cts), "genes\n")

## ---- sample table --------------------------------------------------------------------------
smp <- colnames(cts)
batches <- sort(unique(sub("_.*", "", smp)))
col <- data.frame(
  sample   = smp,
  batch    = factor(sub("_.*", "", smp), levels = batches),
  genotype = factor(ifelse(grepl("Cre", smp), "Cre", "Ctrl"), levels = c("Ctrl", "Cre")),
  lactate  = factor(ifelse(grepl("WL", smp), "lactate", "none"), levels = c("none", "lactate")),
  row.names = smp
)
col$group <- factor(paste(col$genotype, col$lactate, sep = "_"),
                    levels = c("Ctrl_none", "Cre_none", "Ctrl_lactate", "Cre_lactate"))
# culture batch and lactate are the same factor; the off-diagonal cells must be empty
stopifnot(all(table(col$batch, col$lactate)[c(1, 4)] == 6))

## ---- library QC ----------------------------------------------------------------------------
qc <- data.frame(
  col,
  library_size        = colSums(cts),
  detected_genes      = colSums(cts > 0),
  genes_ge10          = colSums(cts >= 10),
  frac_protein_coding = colSums(cts[ann$gene_biotype %in% "protein_coding", ]) / colSums(cts),
  frac_mt             = colSums(cts[ann$chr %in% "chrM", ]) / colSums(cts)
)
write.csv(qc, results_path("rnaseq", "sample_qc.csv"), row.names = FALSE)
print(qc[, c("library_size", "detected_genes", "genes_ge10", "frac_protein_coding", "frac_mt")])

## ---- filtering and the model ---------------------------------------------------------------
keep <- rowSums(cts >= 10) >= 3
cat("genes kept (>=10 counts in >=3 libraries):", sum(keep), "\n")
dds <- DESeqDataSetFromMatrix(cts[keep, ], col, design = ~ genotype * lactate)
dds <- DESeq(dds, quiet = TRUE)
vsd <- vst(dds, blind = TRUE)
saveRDS(dds, results_path("rnaseq", "dds.rds"))
saveRDS(vsd, results_path("rnaseq", "vsd.rds"))

## ---- PCA on the 500 most variable genes and sample correlation -----------------------------
m <- assay(vsd)
top <- head(order(rowVars(m), decreasing = TRUE), 500)
pc <- prcomp(t(m[top, ]), scale. = FALSE)
pve <- round(100 * pc$sdev^2 / sum(pc$sdev^2), 1)
pca <- data.frame(col, PC1 = pc$x[, 1], PC2 = pc$x[, 2], PC3 = pc$x[, 3])
write.csv(cbind(pca, PVE1 = pve[1], PVE2 = pve[2], PVE3 = pve[3]),
          results_path("rnaseq", "pca.csv"), row.names = FALSE)
write.csv(cor(m, method = "spearman"),
          results_path("rnaseq", "sample_correlation_spearman_vst.csv"))
write.csv(cor(m[top, ], method = "pearson"),
          results_path("rnaseq", "sample_correlation_pearson_top500.csv"))
cat("PVE:", pve[1:4], "\n")

## ---- normalised and variance-stabilised matrices -------------------------------------------
nc <- counts(dds, normalized = TRUE)
a2 <- ann[keep, ]
write.csv(data.frame(gene_id = rownames(nc), symbol = a2$symbol, biotype = a2$gene_biotype,
                     round(nc, 2), check.names = FALSE),
          results_path("rnaseq", "normalized_counts.csv"), row.names = FALSE)
write.csv(data.frame(gene_id = rownames(m), symbol = a2$symbol, round(m, 4), check.names = FALSE),
          results_path("rnaseq", "vst_expression.csv"), row.names = FALSE)

## ---- knockout validation: monocarboxylate transporters and lactate dehydrogenases ----------
mct <- c(Slc16a7 = "ENSMUSG00000020102", Slc16a1 = "ENSMUSG00000032902",
         Slc16a3 = "ENSMUSG00000025161", Ldha = "ENSMUSG00000063229",
         Ldhb = "ENSMUSG00000030779")
idx <- match(mct, sub("\\..*$", "", rownames(cts)))
val <- do.call(rbind, lapply(seq_along(mct), function(i) {
  g <- rownames(cts)[idx[i]]
  data.frame(symbol = names(mct)[i], gene_id = g, sample = smp,
             col[smp, c("genotype", "lactate", "group")],
             raw = cts[g, ],
             normalized = if (g %in% rownames(nc)) nc[g, ] else cts[g, ] / sizeFactors(dds))
}))
write.csv(val, results_path("rnaseq", "mct_ldh_counts.csv"), row.names = FALSE)
cat("\nSlc16a7 normalised counts by group:\n")
print(tapply(val$normalized[val$symbol == "Slc16a7"], val$group[val$symbol == "Slc16a7"],
             function(x) round(mean(x), 1)))

## ---- contrasts -----------------------------------------------------------------------------
print(resultsNames(dds))
use_apeglm <- requireNamespace("apeglm", quietly = TRUE)
# apeglm shrinks a single coefficient, so each simple effect is obtained by re-levelling.
dds_L <- dds
dds_L$lactate <- relevel(dds_L$lactate, "lactate")
design(dds_L) <- ~ genotype * lactate
dds_L <- DESeq(dds_L, quiet = TRUE)
dds_C <- dds
dds_C$genotype <- relevel(dds_C$genotype, "Cre")
design(dds_C) <- ~ genotype * lactate
dds_C <- DESeq(dds_C, quiet = TRUE)

contrasts <- list(
  Cre_vs_Ctrl_noLactate = list(obj = dds, coef = "genotype_Cre_vs_Ctrl",
                               label = "Cre vs control, no lactate"),
  Cre_vs_Ctrl_Lactate   = list(obj = dds_L, coef = "genotype_Cre_vs_Ctrl",
                               label = "Cre vs control, 10 mM lactate"),
  Lactate_vs_none_Ctrl  = list(obj = dds, coef = "lactate_lactate_vs_none",
                               label = paste("Lactate vs none, control (exploratory;",
                                             "confounded with culture batch)")),
  Lactate_vs_none_Cre   = list(obj = dds_C, coef = "lactate_lactate_vs_none",
                               label = paste("Lactate vs none, Cre (exploratory;",
                                             "confounded with culture batch)")),
  Interaction           = list(obj = dds, coef = "genotypeCre.lactatelactate",
                               label = paste("Interaction genotype x lactate (lactate effect",
                                             "in Cre minus control)"))
)

summ <- list()
for (nm in names(contrasts)) {
  cc <- contrasts[[nm]]
  res <- results(cc$obj, name = cc$coef, alpha = 0.05, independentFiltering = TRUE)
  df <- data.frame(gene_id = rownames(res), symbol = a2$symbol, biotype = a2$gene_biotype,
                   as.data.frame(res), check.names = FALSE)
  if (use_apeglm) {
    sh <- lfcShrink(cc$obj, coef = cc$coef, type = "apeglm", quiet = TRUE)
    df$log2FC_shrunk <- sh$log2FoldChange
    df$lfcSE_shrunk <- sh$lfcSE
  }
  names(df)[names(df) == "log2FoldChange"] <- "log2FC"
  names(df)[names(df) == "pvalue"] <- "p"
  names(df)[names(df) == "padj"] <- "q_FDR"
  df$contrast <- nm
  df <- df[order(df$p), ]
  write.csv(df, results_path("rnaseq", paste0("DE_", nm, ".csv")), row.names = FALSE)
  summ[[nm]] <- data.frame(
    contrast = nm, description = cc$label, coefficient = cc$coef,
    tested = sum(!is.na(df$q_FDR)),
    q_lt_0.05 = sum(df$q_FDR < 0.05, na.rm = TRUE),
    up = sum(df$q_FDR < 0.05 & df$log2FC > 0, na.rm = TRUE),
    down = sum(df$q_FDR < 0.05 & df$log2FC < 0, na.rm = TRUE),
    q_lt_0.10 = sum(df$q_FDR < 0.10, na.rm = TRUE),
    p_lt_0.01 = sum(df$p < 0.01, na.rm = TRUE)
  )
  cat(sprintf("%-24s q<0.05: %4d (up %d / down %d); q<0.10: %d\n", nm, summ[[nm]]$q_lt_0.05,
              summ[[nm]]$up, summ[[nm]]$down, summ[[nm]]$q_lt_0.10))
}
summ <- do.call(rbind, summ)
write.csv(summ, results_path("rnaseq", "DE_summary.csv"), row.names = FALSE)

writeLines(c(capture.output(print(sessionInfo())), "",
             paste("apeglm shrinkage used:", use_apeglm)),
           results_path("rnaseq", "sessionInfo_01_deseq2.txt"))
cat("done:", nrow(summ), "contrasts,", sum(keep), "genes tested\n")

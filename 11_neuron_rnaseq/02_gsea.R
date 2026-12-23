# Gene-set enrichment (fgsea) on the DESeq2 Wald statistics of every contrast, against MSigDB
# Hallmark, GO biological process and the curated neuronal/metabolic sets shipped with this
# folder. Human collections are mapped to mouse orthologues by msigdbr.
#
# Inputs:  results/rnaseq/DE_<contrast>.csv (01_deseq2.R), rnaseq_gene_annotation,
#          analysis/11_neuron_rnaseq/curated_gene_sets.tsv (set name, tab, comma-separated
#          mouse gene symbols)
# Outputs: results/rnaseq/GSEA_<contrast>.csv, GSEA_all_contrasts.csv, sessionInfo_02_gsea.txt

suppressMessages({library(fgsea); library(msigdbr); library(data.table)})
source("src/common/config.R")
set.seed(1)

CURATED_FILE <- file.path("analysis", "11_neuron_rnaseq", "curated_gene_sets.tsv")
CONTRASTS <- c("Cre_vs_Ctrl_noLactate", "Cre_vs_Ctrl_Lactate", "Lactate_vs_none_Ctrl",
               "Lactate_vs_none_Cre", "Interaction")

## ---- gene sets ------------------------------------------------------------------------------
drop_missing <- function(x) unique(x[!is.na(x)])
hall <- msigdbr(species = "Mus musculus", collection = "H")
gobp <- msigdbr(species = "Mus musculus", collection = "C5", subcollection = "GO:BP")
sets_H <- lapply(split(hall$ensembl_gene, hall$gs_name), drop_missing)
sets_GO <- lapply(split(gobp$ensembl_gene, gobp$gs_name), drop_missing)

# curated sets: mouse symbols mapped to Ensembl gene ids through the GENCODE table
ann <- read.delim(data_path("rnaseq_gene_annotation"))
curated_lines <- strsplit(readLines(CURATED_FILE), "\t")
curated_lines <- Filter(function(x) length(x) == 2, curated_lines)
curated_sym <- lapply(curated_lines, function(x) trimws(strsplit(x[2], ",")[[1]]))
names(curated_sym) <- vapply(curated_lines, function(x) x[1], character(1))
sets_cur <- lapply(curated_sym, function(s) drop_missing(ann$ensembl_gene_id[match(s, ann$symbol)]))
cat("gene sets: Hallmark", length(sets_H), "| GO BP", length(sets_GO),
    "| curated", length(sets_cur), "\n")

## ---- enrichment per contrast -------------------------------------------------------------------
run <- function(sets, stats, min_size, max_size, id2sym) {
  r <- fgsea(pathways = sets, stats = stats, minSize = min_size, maxSize = max_size,
             eps = 0, nPermSimple = 10000)
  r$leadingEdge <- vapply(r$leadingEdge, function(x) paste(id2sym[x], collapse = ";"),
                          character(1))
  r[order(r$pval), ]
}

all <- list()
for (cn in CONTRASTS) {
  de <- read.csv(results_path("rnaseq", paste0("DE_", cn, ".csv")))
  de$eid <- sub("\\..*$", "", de$gene_id)
  de <- de[!is.na(de$stat) & !duplicated(de$eid), ]
  id2sym <- setNames(de$symbol, de$eid)
  stats <- sort(setNames(de$stat, de$eid), decreasing = TRUE)
  rH <- run(sets_H, stats, 15, 500, id2sym)
  rH$collection <- "Hallmark"
  rG <- run(sets_GO, stats, 15, 500, id2sym)
  rG$collection <- "GO_BP"
  rC <- run(sets_cur, stats, 8, 500, id2sym)
  rC$collection <- "curated"
  r <- rbind(rH, rG, rC)
  r$contrast <- cn
  fwrite(r, results_path("rnaseq", paste0("GSEA_", cn, ".csv")))
  all[[cn]] <- r
  cat("\n==", cn, "| Hallmark q<0.05:", sum(rH$padj < 0.05),
      "| GO BP q<0.05:", sum(rG$padj < 0.05), "\n")
  n_show <- min(12, sum(rH$padj < 0.25))
  top_H <- as.data.frame(rH[rH$padj < 0.25, c("pathway", "NES", "pval", "padj", "size")])
  print(top_H[seq_len(n_show), ])
  print(as.data.frame(rC[, c("pathway", "NES", "pval", "padj", "size")]))
}
all <- rbindlist(all)
fwrite(all, results_path("rnaseq", "GSEA_all_contrasts.csv"))
writeLines(capture.output(print(sessionInfo())),
           results_path("rnaseq", "sessionInfo_02_gsea.txt"))
cat("\ndone:", nrow(all), "pathway results across", length(CONTRASTS), "contrasts\n")

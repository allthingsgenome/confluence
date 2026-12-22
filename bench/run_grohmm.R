#!/usr/bin/env Rscript
# bench/run_grohmm.R — Bioconductor groHMM 1.44.0 nascent TU baseline runner.
#
# Usage:
#   pixi run -e bench Rscript bench/run_grohmm.R --bams a.bam,b.bam --out out.gtf \
#     [--chroms chr1,chr10,chrX] [--threads 4] [--ltprob-b -200] [--uts 5] \
#     [--window-size 50] [--flip-strand]

suppressPackageStartupMessages({
  library(groHMM)
  library(GenomicAlignments)
  library(GenomicRanges)
  library(Rsamtools)
  library(Seqinfo)
})

parse_args <- function(args) {
  opts <- list(
    bams = character(0),
    out = "",
    chroms = character(0),
    threads = 1L,
    ltprob_b = -200.0,
    uts = 5.0,
    window_size = 50L,
    threshold = 0.1,
    flip_strand = FALSE
  )
  i <- 1L
  while (i <= length(args)) {
    flag <- args[i]
    if (flag == "--bams" && i < length(args)) {
      opts$bams <- strsplit(args[i + 1L], ",", fixed = TRUE)[[1]]
      i <- i + 2L
    } else if (flag == "--out" && i < length(args)) {
      opts$out <- args[i + 1L]
      i <- i + 2L
    } else if (flag == "--chroms" && i < length(args)) {
      opts$chroms <- strsplit(args[i + 1L], ",", fixed = TRUE)[[1]]
      i <- i + 2L
    } else if (flag == "--threads" && i < length(args)) {
      opts$threads <- as.integer(args[i + 1L])
      i <- i + 2L
    } else if (flag == "--ltprob-b" && i < length(args)) {
      opts$ltprob_b <- as.numeric(args[i + 1L])
      i <- i + 2L
    } else if (flag == "--uts" && i < length(args)) {
      opts$uts <- as.numeric(args[i + 1L])
      i <- i + 2L
    } else if (flag == "--window-size" && i < length(args)) {
      opts$window_size <- as.integer(args[i + 1L])
      i <- i + 2L
    } else if (flag == "--threshold" && i < length(args)) {
      opts$threshold <- as.numeric(args[i + 1L])
      i <- i + 2L
    } else if (flag == "--flip-strand") {
      opts$flip_strand <- TRUE
      i <- i + 1L
    } else {
      stop(paste("Unknown or incomplete argument:", flag))
    }
  }
  if (length(opts$bams) == 0 || opts$out == "") {
    stop("Required arguments: --bams <bam1,bam2,...> --out <out.gtf>")
  }
  opts
}

read_bam_granges <- function(bam_path, chroms, flip_strand) {
  flag <- scanBamFlag(
    isUnmappedQuery = FALSE,
    isSecondaryAlignment = FALSE,
    isSupplementaryAlignment = FALSE,
    isDuplicate = FALSE,
    isNotPassingQualityControls = FALSE
  )
  bf <- BamFile(bam_path)
  si <- seqinfo(bf)
  if (length(chroms) > 0) {
    keep_chrs <- intersect(chroms, seqlevels(si))
    if (length(keep_chrs) == 0) {
      return(GRanges())
    }
    which_gr <- GRanges(seqnames = keep_chrs, ranges = IRanges(1L, seqlengths(si)[keep_chrs]))
    param <- ScanBamParam(flag = flag, which = which_gr, mapqFilter = 1L)
  } else {
    param <- ScanBamParam(flag = flag, mapqFilter = 1L)
  }
  ga <- readGAlignments(bf, param = param)
  gr <- granges(ga, use.mcols = FALSE)
  if (length(chroms) > 0) {
    seqlevels(gr, pruning.mode = "coarse") <- intersect(chroms, seqlevels(gr))
  }
  if (flip_strand && length(gr) > 0) {
    s <- as.character(strand(gr))
    s_new <- ifelse(s == "+", "-", ifelse(s == "-", "+", "*"))
    strand(gr) <- s_new
  }
  gr
}

write_gtf <- function(tx_gr, reads_gr, out_path) {
  dir.create(dirname(out_path), recursive = TRUE, showWarnings = FALSE)
  con <- file(out_path, open = "wt")
  on.exit(close(con), add = TRUE)
  writeLines("# groHMM 1.44.0 nascent TU calls", con)
  if (length(tx_gr) == 0) {
    return(invisible(NULL))
  }
  tx_gr <- sort(tx_gr)
  counts <- countOverlaps(tx_gr, reads_gr, ignore.strand = FALSE)
  widths <- pmax(1L, width(tx_gr))
  covs <- round(counts * 50.0 / widths, 3)

  lines <- character(2L * length(tx_gr))
  for (k in seq_along(tx_gr)) {
    chr <- as.character(seqnames(tx_gr)[k])
    st <- start(tx_gr)[k]
    en <- end(tx_gr)[k]
    strnd <- as.character(strand(tx_gr)[k])
    if (!(strnd %in% c("+", "-"))) strnd <- "."
    gid <- sprintf("GROHMM.G%06d", k)
    tid <- sprintf("GROHMM.G%06d.1", k)
    sc <- min(1000L, max(0L, as.integer(round(log1p(covs[k]) * 100.0))))
    attrs_tx <- sprintf(
      'gene_id "%s"; transcript_id "%s"; cov "%.3f"; read_count "%d";',
      gid, tid, covs[k], counts[k]
    )
    attrs_ex <- sprintf(
      'gene_id "%s"; transcript_id "%s"; exon_number "1"; cov "%.3f";',
      gid, tid, covs[k]
    )
    lines[2L * k - 1L] <- paste(chr, "groHMM", "transcript", st, en, sc, strnd, ".", attrs_tx, sep = "\t")
    lines[2L * k]      <- paste(chr, "groHMM", "exon",       st, en, ".", strnd, ".", attrs_ex, sep = "\t")
  }
  writeLines(lines, con)
}

main <- function() {
  opts <- parse_args(commandArgs(trailingOnly = TRUE))
  gr_list <- lapply(opts$bams, function(b) read_bam_granges(b, opts$chroms, opts$flip_strand))
  reads <- do.call(c, gr_list)
  reads <- reads[strand(reads) %in% c("+", "-")]

  if (length(reads) == 0) {
    write_gtf(GRanges(), reads, opts$out)
    return(invisible(NULL))
  }

  # Drop tiny contigs shorter than window_size
  sl <- seqlengths(reads)
  valid_chrs <- names(sl)[!is.na(sl) & sl >= opts$window_size]
  seqlevels(reads, pruning.mode = "coarse") <- intersect(valid_chrs, seqlevelsInUse(reads))

  if (length(reads) == 0) {
    write_gtf(GRanges(), reads, opts$out)
    return(invisible(NULL))
  }

  tx <- GRanges()
  tryCatch({
    res <- detectTranscripts(
      reads = reads,
      LtProbB = opts$ltprob_b,
      UTS = opts$uts,
      size = opts$window_size,
      threshold = opts$threshold,
      debug = FALSE,
      mc.cores = max(1L, opts$threads)
    )
    if (!is.null(res$transcripts)) {
      tx <- res$transcripts
      tx <- tx[width(tx) >= 50L]
    }
  }, error = function(e) {
    message("groHMM warning: ", conditionMessage(e))
  })

  write_gtf(tx, reads, opts$out)
  message(sprintf("groHMM wrote %d nascent TUs to %s", length(tx), opts$out))
}

main()

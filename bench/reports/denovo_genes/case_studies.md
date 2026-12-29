# Verified Confluence-Unique De Novo Gene Case Studies (GRCh38)

Every locus below was verified directly against raw GENCODE v46 GTF (zero same-strand exon overlap),
all valid SOTA baseline multi-exon assemblies on the cohort (`StringTie3` default & total, `Scallop2`,
`PsiCLASS`, `Aletsch` — strictly **0** overlapping multi-exon transcripts in every valid baseline),
raw PacBio Iso-Seq GTFs/BAMs, raw ENCODE CAGE/PRO-cap BEDs, PolyASite 2.0, ENCODE Registry of cCREs V4,
Zoonomia 241-way mammalian `phyloP`, UCSC `hg38.phyloP100way`/`hg38.phastCons100way` + `phastConsElements100way`,
NCBI RefSeq, GRCh38 genome FASTA (canonical splice motifs, upstream PAS hexamer, non-A-tract, ORF), and matched nascent Pol II BAMs.

| Case | Cohort (SOTA ME Missed) | Locus (GRCh38) | Class | Exons / Len | PacBio Iso-Seq | CAGE/PRO-cap TSS | PolyASite TES / PAS | ENCODE cCRE V4 | phyloP100 (241w) / phastCons100 (max ex) | RefSeq | Nascent Pol II | Other Cohorts |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **CS1** | `hepg2_full` (0/5) | `chr15:84,354,308-84,358,515 (+)` | `u` | 4 ex / 2,696 nt | Exact IC (`ENCFF231EVD:ENCLB940BIET000261455`, 1 BAM reads) | n/a | — | — | 0.04 (241w:0.91) / 0.31 (0.40) | `LOC102724093` (`LOC102724093`) | — | 0 exact / 0 locus |
| **CS2** | `hepg2_full` (0/5) | `chr10:76,018,605-76,033,597 (-)` | `i` | 2 ex / 474 nt | Exact IC (`ENCFF382WAU:ENCLB663CCAT000221101`) | 0 bp | `ATTAAA` | `dELS` (30 bp) | 0.29 (241w:0.11) / 0.24 (0.47) | Novel to RefSeq | — | 0 exact / 0 locus |
| **CS3** | `hepg2_full` (0/5) | `chr16:1,940,063-1,944,630 (+)` | `x` | 2 ex / 2,275 nt | Exact IC (`ENCFF382WAU:ENCLB663CCAT000250064`) | n/a | 2 bp / `AATAAA` | `dELS` (0 bp) | -0.26 (241w:-0.08) / 0.04 (0.05) | `LOC124903625` (`XR_007064940.1`) | — | 0 exact / 0 locus |
| **CS4** | `hepg2_full` (0/5) | `chr2:112,582,574-112,584,806 (-)` | `x` | 2 ex / 2,076 nt | Exact IC (`ENCFF382WAU:ENCLB663CCAT000286039`, 1 BAM reads) | 2 bp | 416 bp | `PLS` (139 bp) | -0.17 (241w:-0.09) / 0.02 (0.02) | `LOC101927330` (`XR_923203.3`) | — | 0 exact / 0 locus |
| **CS5** | `k562_test_chrs` (0/3) | `chrX:71,775,293-71,784,707 (-)` | `u` | 3 ex / 4,269 nt | Exact IC (`ENCFF207OOQ:ENCLB986KGXT000311175`, 1 BAM reads) | n/a | — | — | -0.15 (241w:-0.07) / 0.07 (0.26) | `LOC100132741` (`NR_034004.1`) | 26 sense reads | 0 exact / 1 locus |
| **CS6** | `k562_test_chrs` (0/3) | `chr1:43,120,080-43,139,570 (+)` | `u` | 3 ex / 2,533 nt | Exact IC (`ENCFF584GRG:ENCLB743TEQT000212089`, 1 BAM reads) | n/a | 383 bp / `AATAAA` | `dELS` (69 bp) | 0.03 (241w:0.02) / 0.06 (0.15) | Novel to RefSeq | 40 sense reads | 1 exact / 4 locus |
| **CS7** | `a549_test_chrs` (0/4) | `chr1:241,639,809-241,651,234 (+)` | `x` | 2 ex / 325 nt | n/a | 14 bp | — | `PLS` (168 bp) | 0.91 (241w:1.29) / 0.37 (0.55) | Novel to RefSeq | 187 sense reads | 0 exact / 0 locus |
| **CS8** | `a549_test_chrs` (0/4) | `chr1:156,925,774-156,927,769 (-)` | `x` | 2 ex / 393 nt | n/a | 55 bp | 201 bp | `dELS` (0 bp) | 0.91 (241w:1.83) / 0.40 (0.49) | Novel to RefSeq | 128 sense reads | 1 exact / 2 locus |

## CS1: `CONF.G10767.1` in `hepg2_full` (chr15:84,354,308-84,358,515 `+`, class `u`)

- **Genomic coordinates (1-based closed GRCh38)**: `chr15:84354308-84358515` (`+`), 4 exons, spliced length 2,696 nt, genomic span 4,208 bp
- **Exon chain**: `84354308-84354847, 84355114-84355174, 84356211-84356313, 84356524-84358515`
- **Splice motifs (GRCh38 FASTA)**: `GT-AG, GT-AG, GT-AG` (100% canonical)
- **GENCODE v46 context**: Zero same-strand exon overlap; `nearest:ENSG00000259683(unprocessed_pseudogene)(+,31214bp)`
- **SOTA baselines (`stringtie_default, stringtie_total, scallop2, psiclass, aletsch`)**: Strictly **0/5** valid SOTA assemblers reconstruct any overlapping multi-exon transcript (single-exon fragment overlap: `['aletsch']`)
- **PacBio Iso-Seq**: exact_ic=`True` (`ENCFF231EVD:ENCLB940BIET000261455`), junctions=`3/3`, raw PacBio BAM spliced reads=`1`
- **Evolutionary conservation**: Zoonomia 241-way mammalian mean phyloP=`0.9139` (max exon `1.33277`); UCSC 100-way vertebrate mean phyloP=`0.04468` (max exon `0.27165`), mean phastCons=`0.31434` (max exon `0.3965`), phastConsElements100way exonic bp frac=`32.0%`
- **NCBI RefSeq**: Independently annotated as `LOC102724093` (`LOC102724093`, `other`, exact_ic=`False`)
- **Coding potential**: longest canonical ORF = `366 nt` (`121 aa`)
- **Cross-cohort expression**: exact intron chain in `[]`; locus overlap in `[]`
- **Confluence assembly & kinetics metadata**: `{"cov": "1.41", "TPM": "0.23", "FPKM": "0.30", "conf": "0.1988", "samples_active": "2", "identifiability": "1.000", "safe_core_frac": "1.000"}`

## CS2: `CONF.G7710.1` in `hepg2_full` (chr10:76,018,605-76,033,597 `-`, class `i`)

- **Genomic coordinates (1-based closed GRCh38)**: `chr10:76018605-76033597` (`-`), 2 exons, spliced length 474 nt, genomic span 14,993 bp
- **Exon chain**: `76018605-76018878, 76033398-76033597`
- **Splice motifs (GRCh38 FASTA)**: `GT-AG` (100% canonical)
- **GENCODE v46 context**: Zero same-strand exon overlap; `LRMDA`
- **SOTA baselines (`stringtie_default, stringtie_total, scallop2, psiclass, aletsch`)**: Strictly **0/5** valid SOTA assemblers reconstruct any overlapping multi-exon transcript (single-exon fragment overlap: `['psiclass', 'aletsch']`)
- **PacBio Iso-Seq**: exact_ic=`True` (`ENCFF382WAU:ENCLB663CCAT000221101`), junctions=`1/1`, raw PacBio BAM spliced reads=`0`
- **5′ Cap (CAGE/PRO-cap)**: `0 bp` from TSS (`ENCFF373BNI:chr10:76033095-76033619(-)`)
- **ENCODE cCRE V4**: `dELS` (`EH38E2909755`, `chr10:76033627-76033975`, distance `30 bp` to 5′ TSS)
- **Evolutionary conservation**: Zoonomia 241-way mammalian mean phyloP=`0.11192` (max exon `0.36642`); UCSC 100-way vertebrate mean phyloP=`0.29184` (max exon `0.9117`), mean phastCons=`0.24253` (max exon `0.47457`), phastConsElements100way exonic bp frac=`19.8%`
- **NCBI RefSeq**: Unannotated in both GENCODE v46 and NCBI RefSeq
- **Coding potential**: longest canonical ORF = `126 nt` (`41 aa`)
- **Cross-cohort expression**: exact intron chain in `[]`; locus overlap in `[]`
- **Confluence assembly & kinetics metadata**: `{"cov": "4.56", "TPM": "0.67", "FPKM": "1.18", "conf": "0.2723", "samples_active": "2", "identifiability": "1.000", "safe_core_frac": "1.000"}`

## CS3: `CONF.G10918.1` in `hepg2_full` (chr16:1,940,063-1,944,630 `+`, class `x`)

- **Genomic coordinates (1-based closed GRCh38)**: `chr16:1940063-1944630` (`+`), 2 exons, spliced length 2,275 nt, genomic span 4,568 bp
- **Exon chain**: `1940063-1940691, 1942985-1944630`
- **Splice motifs (GRCh38 FASTA)**: `GT-AG` (100% canonical)
- **GENCODE v46 context**: Zero same-strand exon overlap; `MSRB1`
- **SOTA baselines (`stringtie_default, stringtie_total, scallop2, psiclass, aletsch`)**: Strictly **0/5** valid SOTA assemblers reconstruct any overlapping multi-exon transcript (single-exon fragment overlap: `['psiclass', 'aletsch']`)
- **PacBio Iso-Seq**: exact_ic=`True` (`ENCFF382WAU:ENCLB663CCAT000250064`), junctions=`1/1`, raw PacBio BAM spliced reads=`0`
- **3′ PolyA (PolyASite 2.0)**: `2 bp` from TES (`16:1944632:+ (chr16:1944612-1944638)`, PAS=`AATAAA`, downstream 20bp A-count=`4`)
- **ENCODE cCRE V4**: `dELS` (`EH38E3162541`, `chr16:1939950-1940133`, distance `0 bp` to 5′ TSS)
- **Evolutionary conservation**: Zoonomia 241-way mammalian mean phyloP=`-0.08073` (max exon `0.01555`); UCSC 100-way vertebrate mean phyloP=`-0.26125` (max exon `-0.24989`), mean phastCons=`0.03925` (max exon `0.05135`), phastConsElements100way exonic bp frac=`2.5%`
- **NCBI RefSeq**: Independently annotated as `LOC124903625` (`XR_007064940.1`, `predicted_ncrna`, exact_ic=`False`)
- **Coding potential**: longest canonical ORF = `519 nt` (`172 aa`)
- **Cross-cohort expression**: exact intron chain in `[]`; locus overlap in `[]`
- **Confluence assembly & kinetics metadata**: `{"cov": "4.28", "TPM": "0.51", "FPKM": "0.78", "conf": "0.3973", "samples_active": "2", "identifiability": "1.000", "safe_core_frac": "1.000"}`

## CS4: `CONF.G2123.1` in `hepg2_full` (chr2:112,582,574-112,584,806 `-`, class `x`)

- **Genomic coordinates (1-based closed GRCh38)**: `chr2:112582574-112584806` (`-`), 2 exons, spliced length 2,076 nt, genomic span 2,233 bp
- **Exon chain**: `112582574-112584513, 112584671-112584806`
- **Splice motifs (GRCh38 FASTA)**: `GT-AG` (100% canonical)
- **GENCODE v46 context**: Zero same-strand exon overlap; `CHCHD5`
- **SOTA baselines (`stringtie_default, stringtie_total, scallop2, psiclass, aletsch`)**: Strictly **0/5** valid SOTA assemblers reconstruct any overlapping multi-exon transcript (single-exon fragment overlap: `['psiclass', 'aletsch']`)
- **PacBio Iso-Seq**: exact_ic=`True` (`ENCFF382WAU:ENCLB663CCAT000286039`), junctions=`1/1`, raw PacBio BAM spliced reads=`1`
- **5′ Cap (CAGE/PRO-cap)**: `2 bp` from TSS (`ENCFF241CGD:chr2:112584808-112584815(-)`)
- **3′ PolyA (PolyASite 2.0)**: `416 bp` from TES (`2:112582990:- (chr2:112582984-112583013)`, PAS=`none`, downstream 20bp A-count=`6`)
- **ENCODE cCRE V4**: `PLS` (`EH38E3365385`, `chr2:112584318-112584667`, distance `139 bp` to 5′ TSS)
- **Evolutionary conservation**: Zoonomia 241-way mammalian mean phyloP=`-0.09197` (max exon `-0.07969`); UCSC 100-way vertebrate mean phyloP=`-0.16903` (max exon `-0.16205`), mean phastCons=`0.02226` (max exon `0.02377`), phastConsElements100way exonic bp frac=`1.0%`
- **NCBI RefSeq**: Independently annotated as `LOC101927330` (`XR_923203.3`, `predicted_ncrna`, exact_ic=`True`)
- **Coding potential**: longest canonical ORF = `147 nt` (`48 aa`)
- **Cross-cohort expression**: exact intron chain in `[]`; locus overlap in `[]`
- **Confluence assembly & kinetics metadata**: `{"cov": "3.03", "TPM": "0.53", "FPKM": "0.68", "conf": "0.5649", "samples_active": "2", "identifiability": "1.000", "safe_core_frac": "1.000"}`

## CS5: `CONF.G3310.2` in `k562_test_chrs` (chrX:71,775,293-71,784,707 `-`, class `u`)

- **Genomic coordinates (1-based closed GRCh38)**: `chrX:71775293-71784707` (`-`), 3 exons, spliced length 4,269 nt, genomic span 9,415 bp
- **Exon chain**: `71775293-71778903, 71780531-71780753, 71784273-71784707`
- **Splice motifs (GRCh38 FASTA)**: `GT-AG, GT-AG` (100% canonical)
- **GENCODE v46 context**: Zero same-strand exon overlap; `nearest:ENSG00000224617(processed_pseudogene)(-,4679bp)`
- **SOTA baselines (`stringtie_default, stringtie_total, psiclass`)**: Strictly **0/3** valid SOTA assemblers reconstruct any overlapping multi-exon transcript (single-exon fragment overlap: `['aletsch']`)
- **PacBio Iso-Seq**: exact_ic=`True` (`ENCFF207OOQ:ENCLB986KGXT000311175`), junctions=`2/2`, raw PacBio BAM spliced reads=`1`
- **Evolutionary conservation**: Zoonomia 241-way mammalian mean phyloP=`-0.07324` (max exon `0.05171`); UCSC 100-way vertebrate mean phyloP=`-0.14647` (max exon `0.08443`), mean phastCons=`0.07048` (max exon `0.2596`), phastConsElements100way exonic bp frac=`2.9%`
- **NCBI RefSeq**: Independently annotated as `LOC100132741` (`NR_034004.1`, `curated_ncrna`, exact_ic=`True`)
- **Matched Nascent Pol II**: `26` strand-matched reads (GRO-seq (GSM1480325, orthogonal to all assemblers))
- **Coding potential**: longest canonical ORF = `285 nt` (`94 aa`)
- **Cross-cohort expression**: exact intron chain in `[]`; locus overlap in `['testis_test_chrs']`
- **Confluence assembly & kinetics metadata**: `{"cov": "3.62", "TPM": "1.96", "FPKM": "3.80", "conf": "0.7868", "samples_active": "4", "identifiability": "1.000", "safe_core_frac": "1.000"}`

## CS6: `CONF.G619.1` in `k562_test_chrs` (chr1:43,120,080-43,139,570 `+`, class `u`)

- **Genomic coordinates (1-based closed GRCh38)**: `chr1:43120080-43139570` (`+`), 3 exons, spliced length 2,533 nt, genomic span 19,491 bp
- **Exon chain**: `43120080-43120272, 43135783-43135873, 43137322-43139570`
- **Splice motifs (GRCh38 FASTA)**: `GT-AG, GT-AG` (100% canonical)
- **GENCODE v46 context**: Zero same-strand exon overlap; `nearest:CFAP144(protein_coding)(+,5583bp)`
- **SOTA baselines (`stringtie_default, stringtie_total, psiclass`)**: Strictly **0/3** valid SOTA assemblers reconstruct any overlapping multi-exon transcript (single-exon fragment overlap: `['stringtie_default', 'stringtie_total', 'aletsch']`)
- **PacBio Iso-Seq**: exact_ic=`True` (`ENCFF584GRG:ENCLB743TEQT000212089`), junctions=`2/2`, raw PacBio BAM spliced reads=`1`
- **3′ PolyA (PolyASite 2.0)**: `383 bp` from TES (`1:43139953:+ (chr1:43139931-43139954)`, PAS=`AATAAA`, downstream 20bp A-count=`4`)
- **ENCODE cCRE V4**: `dELS` (`EH38E3963196`, `chr1:43120149-43120435`, distance `69 bp` to 5′ TSS)
- **Evolutionary conservation**: Zoonomia 241-way mammalian mean phyloP=`0.02263` (max exon `0.03525`); UCSC 100-way vertebrate mean phyloP=`0.03295` (max exon `0.09827`), mean phastCons=`0.06498` (max exon `0.15043`), phastConsElements100way exonic bp frac=`0.0%`
- **NCBI RefSeq**: Unannotated in both GENCODE v46 and NCBI RefSeq
- **Matched Nascent Pol II**: `40` strand-matched reads (GRO-seq (GSM1480325, orthogonal to all assemblers))
- **Coding potential**: longest canonical ORF = `342 nt` (`113 aa`)
- **Cross-cohort expression**: exact intron chain in `['a549_test_chrs']`; locus overlap in `['h1_hesc_test_chrs', 'a549_test_chrs', 'hepg2_full', 'hetero_panel_n12']`
- **Confluence assembly & kinetics metadata**: `{"cov": "4.01", "TPM": "2.88", "FPKM": "6.21", "conf": "0.6066", "samples_active": "4", "identifiability": "1.000", "safe_core_frac": "1.000"}`

## CS7: `CONF.G1989.1` in `a549_test_chrs` (chr1:241,639,809-241,651,234 `+`, class `x`)

- **Genomic coordinates (1-based closed GRCh38)**: `chr1:241639809-241651234` (`+`), 2 exons, spliced length 325 nt, genomic span 11,426 bp
- **Exon chain**: `241639809-241640023, 241651125-241651234`
- **Splice motifs (GRCh38 FASTA)**: `GT-AG` (100% canonical)
- **GENCODE v46 context**: Zero same-strand exon overlap; `OPN3`
- **SOTA baselines (`stringtie_default, stringtie_total, scallop2, psiclass`)**: Strictly **0/4** valid SOTA assemblers reconstruct any overlapping multi-exon transcript (single-exon fragment overlap: `['aletsch']`)
- **5′ Cap (CAGE/PRO-cap)**: `14 bp` from TSS (`ENCFF554NVI:chr1:241639823-241639911(+)`)
- **ENCODE cCRE V4**: `PLS` (`EH38E2877475`, `chr1:241639977-241640180`, distance `168 bp` to 5′ TSS)
- **Evolutionary conservation**: Zoonomia 241-way mammalian mean phyloP=`1.29236` (max exon `1.89746`); UCSC 100-way vertebrate mean phyloP=`0.90652` (max exon `1.38727`), mean phastCons=`0.36688` (max exon `0.55213`), phastConsElements100way exonic bp frac=`35.7%`
- **NCBI RefSeq**: Unannotated in both GENCODE v46 and NCBI RefSeq
- **Matched Nascent Pol II**: `187` strand-matched reads (PRO-seq (ENCODE 6 BAMs, reverse-complement; orthogonal to confluence_rna & all SOTA))
- **Coding potential**: longest canonical ORF = `36 nt` (`11 aa`)
- **Cross-cohort expression**: exact intron chain in `[]`; locus overlap in `[]`
- **Confluence assembly & kinetics metadata**: `{"cov": "0.80", "TPM": "1.67", "FPKM": "1.98", "conf": "0.1941", "samples_active": "4", "identifiability": "1.000", "safe_core_frac": "1.000", "nascent_matched": "true", "relative_half_life": "0.099", "cotx_splicing_eff": "0.963", "tss_support": "nascent_pause"}`

## CS8: `CONF.G1410.1` in `a549_test_chrs` (chr1:156,925,774-156,927,769 `-`, class `x`)

- **Genomic coordinates (1-based closed GRCh38)**: `chr1:156925774-156927769` (`-`), 2 exons, spliced length 393 nt, genomic span 1,996 bp
- **Exon chain**: `156925774-156925853, 156927457-156927769`
- **Splice motifs (GRCh38 FASTA)**: `GT-AG` (100% canonical)
- **GENCODE v46 context**: Zero same-strand exon overlap; `LRRC71`
- **SOTA baselines (`stringtie_default, stringtie_total, scallop2, psiclass`)**: Strictly **0/4** valid SOTA assemblers reconstruct any overlapping multi-exon transcript (single-exon fragment overlap: `['aletsch']`)
- **5′ Cap (CAGE/PRO-cap)**: `55 bp` from TSS (`ENCFF554NVI:chr1:156927824-156927840(-)`)
- **3′ PolyA (PolyASite 2.0)**: `201 bp` from TES (`1:156925975:- (chr1:156925975-156925975)`, PAS=`none`, downstream 20bp A-count=`5`)
- **ENCODE cCRE V4**: `dELS` (`EH38E2841371`, `chr1:156927763-156928087`, distance `0 bp` to 5′ TSS)
- **Evolutionary conservation**: Zoonomia 241-way mammalian mean phyloP=`1.8279` (max exon `2.3049`); UCSC 100-way vertebrate mean phyloP=`0.90589` (max exon `1.18446`), mean phastCons=`0.40194` (max exon `0.49428`), phastConsElements100way exonic bp frac=`40.2%`
- **NCBI RefSeq**: Unannotated in both GENCODE v46 and NCBI RefSeq
- **Matched Nascent Pol II**: `128` strand-matched reads (PRO-seq (ENCODE 6 BAMs, reverse-complement; orthogonal to confluence_rna & all SOTA))
- **Coding potential**: longest canonical ORF = `6 nt` (`1 aa`)
- **Cross-cohort expression**: exact intron chain in `['hct116_test_chrs']`; locus overlap in `['hct116_test_chrs', 'testis_test_chrs']`
- **Confluence assembly & kinetics metadata**: `{"cov": "0.73", "TPM": "1.15", "FPKM": "1.33", "conf": "0.1770", "samples_active": "4", "identifiability": "1.000", "safe_core_frac": "1.000", "nascent_matched": "true", "relative_half_life": "0.068", "cotx_splicing_eff": "0.895", "tss_support": "nascent_pause"}`

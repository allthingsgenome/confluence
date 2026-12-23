//! Deterministic GTF2 and quantification TSV writers (<out>.gtf, <out>.nascent.gtf, <out>.quant.tsv, --write-candidates).

pub mod ep_links;
pub mod gtf;
pub mod kinetics;
pub mod quant;

pub use ep_links::{infer_ep_regulatory_links, write_ep_links_tsv, DEFAULT_EP_MAX_DIST_BP};
pub use gtf::{write_candidates_gtf, write_mature_gtf, write_nascent_gtf};
pub use kinetics::write_kinetics_tsv;
pub use quant::{write_nascent_quant_tsv, write_quant_tsv};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::score::ScoredNascentTu;
    use crate::types::{
        CandidateTranscript, ChromRegistry, NascentTu, ScoredTranscript, Strand, TssSupport,
        TuClass, PATH_GLOBAL_DIM, PATH_TOKEN_DIM,
    };
    use std::fs;
    use tempfile::TempDir;

    fn sample_registry() -> ChromRegistry {
        let mut reg = ChromRegistry::new();
        reg.get_or_insert("chr1", 1_000_000);
        reg.get_or_insert("chr2", 500_000);
        reg
    }

    #[test]
    fn write_mature_candidates_and_quant_schemas() {
        let dir = TempDir::new().unwrap();
        let reg = sample_registry();

        let mut g_passed = [0.0_f32; PATH_GLOBAL_DIM];
        for (i, slot) in g_passed.iter_mut().enumerate() {
            *slot = (i as f32) * 0.25;
        }
        let mut t_passed = vec![[0.0_f32; PATH_TOKEN_DIM]; 2];
        for (r, row) in t_passed.iter_mut().enumerate() {
            for (c_idx, slot) in row.iter_mut().enumerate() {
                *slot = (r * PATH_TOKEN_DIM + c_idx) as f32 * 0.1;
            }
        }

        let passed = ScoredTranscript {
            candidate: CandidateTranscript {
                chrom_id: 0,
                start: 100,
                end: 500,
                strand: Strand::Plus,
                exons: vec![(100, 200), (400, 500)],
                introns: vec![(200, 400)],
                weights_per_sample: vec![12.0, 24.0],
                present_prob_per_sample: vec![0.95, 0.98],
                samples_active: 2,
                delta_mdl_on_removal: -10.0,
                p_tss: 0.9,
                p_tes: 0.85,
                alt_tss: vec![120],
                alt_tes: vec![490],
                is_guide_seeded: true,
                reference_id: Some("ENST0001".to_string()),
                ref_gene_name: Some("GENE1".to_string()),
                nascent_matched: true,
                nascent_rate: 4.5,
                pause_index: 7.25,
                ttz_end: Some(800),
                tss_support: TssSupport::NascentPause,
                nascent_tss: Some(102),
                token_features: t_passed.clone(),
                global_features: g_passed,
                locus_bg_ratio: 1.25,
                cov_mean: 18.0,
                fpkm: 36.0,
                tpm_mean: 1_000_000.0,
                tpm_per_sample: vec![1_000_000.0, 1_000_000.0],
                ..Default::default()
            },
            raw_logit: 2.0,
            adj_logit: 2.0,
            conf: 0.8808,
            passed_cutoff: true,
            gene_id: "CONF.G1".to_string(),
            transcript_id: "CONF.G1.1".to_string(),
        };

        let failed = ScoredTranscript {
            candidate: CandidateTranscript {
                chrom_id: 1,
                start: 1000,
                end: 1400,
                strand: Strand::Minus,
                exons: vec![(1000, 1400)],
                introns: Vec::new(),
                weights_per_sample: vec![1.0, 0.0],
                present_prob_per_sample: vec![0.2, 0.0],
                samples_active: 0,
                delta_mdl_on_removal: -0.5,
                p_tss: 0.3,
                p_tes: 0.3,
                alt_tss: Vec::new(),
                alt_tes: Vec::new(),
                is_guide_seeded: false,
                reference_id: None,
                ref_gene_name: None,
                nascent_matched: false,
                nascent_rate: 0.0,
                pause_index: 0.0,
                ttz_end: None,
                tss_support: TssSupport::RnaOnly,
                nascent_tss: None,
                token_features: Vec::new(),
                global_features: [0.0; PATH_GLOBAL_DIM],
                locus_bg_ratio: 1.0,
                cov_mean: 0.5,
                fpkm: 1.0,
                tpm_mean: 0.0,
                tpm_per_sample: vec![0.0, 0.0],
                ..Default::default()
            },
            raw_logit: -1.5,
            adj_logit: -1.5,
            conf: 0.1824,
            passed_cutoff: false,
            gene_id: "CONF.G2".to_string(),
            transcript_id: "CONF.G2.1".to_string(),
        };

        let all = vec![passed, failed];
        let mature_path = dir.path().join("sub/out.gtf");
        let cand_path = dir.path().join("sub/cands.gtf");
        let quant_path = dir.path().join("sub/out.quant.tsv");

        write_mature_gtf(&mature_path, &all, &reg, true).unwrap();
        write_candidates_gtf(&cand_path, &all, &reg, true).unwrap();
        write_quant_tsv(
            &quant_path,
            &all,
            &reg,
            &["repA".to_string(), "repB".to_string()],
        )
        .unwrap();

        let gtf_text = fs::read_to_string(&mature_path).unwrap();
        let gtf_lines: Vec<&str> = gtf_text.lines().collect();
        assert_eq!(gtf_lines.len(), 3); // 1 transcript + 2 exons (failed excluded)
        let cols: Vec<&str> = gtf_lines[0].split('\t').collect();
        assert_eq!(cols.len(), 9);
        assert_eq!(cols[0], "chr1");
        assert_eq!(cols[1], "confluence");
        assert_eq!(cols[2], "transcript");
        assert_eq!(cols[3], "101"); // 1-based [start+1, end]
        assert_eq!(cols[4], "500");
        assert_eq!(cols[5], "881"); // round(0.8808 * 1000)
        assert_eq!(cols[6], "+");
        assert_eq!(cols[7], ".");
        assert!(cols[8].contains("gene_id \"CONF.G1\";"));
        assert!(cols[8].contains("transcript_id \"CONF.G1.1\";"));
        assert!(cols[8].contains("alt_tss \"121\";"));
        assert!(cols[8].contains("alt_tes \"490\";"));
        assert!(cols[8].contains("nascent_matched \"true\";"));
        assert!(cols[8].contains("ttz_end \"800\";"));
        assert!(cols[8].contains("tss_support \"nascent_pause\";"));
        assert!(cols[8].contains("reference_id \"ENST0001\";"));
        assert!(cols[8].contains("ref_gene_name \"GENE1\";"));
        assert!(cols[8].contains("nascent_tss \"103\";"));

        let ex1_cols: Vec<&str> = gtf_lines[1].split('\t').collect();
        assert_eq!(ex1_cols[2], "exon");
        assert_eq!(ex1_cols[3], "101");
        assert_eq!(ex1_cols[4], "200");
        assert_eq!(ex1_cols[5], ".");
        assert!(ex1_cols[8].contains("exon_number \"1\";"));
        assert!(ex1_cols[8].contains("reference_id \"ENST0001\";"));

        assert!(!gtf_text.contains("delta_mdl \""));
        assert!(!gtf_text.contains("#!feat"));

        let cand_text = fs::read_to_string(&cand_path).unwrap();
        assert_eq!(cand_text.lines().count(), 6); // passed (1+2+#!feat) + failed (1+1, empty token_features)
        assert!(cand_text.contains("delta_mdl \"-10.0000\";"));
        assert!(cand_text.contains("delta_mdl \"-0.5000\";"));

        let feat_lines: Vec<&str> = cand_text
            .lines()
            .filter(|l| l.starts_with("#!feat\t"))
            .collect();
        assert_eq!(feat_lines.len(), 1);
        let fcols: Vec<&str> = feat_lines[0].split('\t').collect();
        assert_eq!(fcols.len(), 5);
        assert_eq!(fcols[0], "#!feat");
        assert_eq!(fcols[1], "CONF.G1.1");
        assert!((fcols[2].parse::<f32>().unwrap() - 1.25).abs() < 1e-5);
        let g_parsed: Vec<f32> = fcols[3].split(',').map(|s| s.parse().unwrap()).collect();
        assert_eq!(g_parsed.len(), PATH_GLOBAL_DIM);
        for (i, &gv) in g_parsed.iter().enumerate() {
            assert!((gv - g_passed[i]).abs() < 1e-5);
        }
        let t_parsed: Vec<f32> = fcols[4].split(',').map(|s| s.parse().unwrap()).collect();
        assert_eq!(t_parsed.len(), 2 * PATH_TOKEN_DIM);
        for (idx, &tv) in t_parsed.iter().enumerate() {
            let expected = t_passed[idx / PATH_TOKEN_DIM][idx % PATH_TOKEN_DIM];
            assert!((tv - expected).abs() < 1e-5);
        }

        let quant_text = fs::read_to_string(&quant_path).unwrap();
        let q_lines: Vec<&str> = quant_text.lines().collect();
        assert_eq!(q_lines.len(), 2); // header + 1 passed transcript
        assert_eq!(
            q_lines[0],
            "transcript_id\tgene_id\tchrom\tstrand\tnum_exons\tlength\tcov_mean\ttpm_mean\tconf\tsamples_active\trepA_tpm\trepA_prob\trepB_tpm\trepB_prob"
        );
        let row: Vec<&str> = q_lines[1].split('\t').collect();
        assert_eq!(row[0], "CONF.G1.1");
        assert_eq!(row[4], "2");
        assert_eq!(row[5], "200");
    }

    #[test]
    fn write_nascent_gtf_and_nascent_quant() {
        let dir = TempDir::new().unwrap();
        let reg = sample_registry();

        let tus = vec![ScoredNascentTu {
            tu: NascentTu {
                chrom_id: 0,
                start: 1000,
                end: 1800,
                strand: Strand::Minus,
                tu_class: TuClass::DivergentPrompt,
                nascent_rate: 3.125,
                pause_index: 5.5,
                ttz_end: Some(1000),
                conf: 0.9123,
                paired_gene_id: Some("CONF.G1".to_string()),
                per_sample_rate: vec![2.5, 3.75],
                per_sample_prob: vec![0.92, 0.99],
                samples_active: 2,
                ..Default::default()
            },
            gene_id: "CONF.NG1".to_string(),
            transcript_id: "CONF.NG1.1".to_string(),
        }];

        let ngtf_path = dir.path().join("out.nascent.gtf");
        let nquant_path = dir.path().join("out.nascent.quant.tsv");

        write_nascent_gtf(&ngtf_path, &tus, &reg).unwrap();
        write_nascent_quant_tsv(
            &nquant_path,
            &tus,
            &reg,
            &["pro1".to_string(), "pro2".to_string()],
        )
        .unwrap();

        let ngtf = fs::read_to_string(&ngtf_path).unwrap();
        let lines: Vec<&str> = ngtf.lines().collect();
        assert_eq!(lines.len(), 2);
        let tcols: Vec<&str> = lines[0].split('\t').collect();
        assert_eq!(tcols[3], "1001");
        assert_eq!(tcols[4], "1800");
        assert_eq!(tcols[5], "912");
        assert_eq!(tcols[6], "-");
        assert!(tcols[8].contains("tu_class \"divergent_prompt\";"));
        assert!(tcols[8].contains("paired_gene_id \"CONF.G1\";"));

        let nq = fs::read_to_string(&nquant_path).unwrap();
        let nq_lines: Vec<&str> = nq.lines().collect();
        assert_eq!(nq_lines.len(), 2);
        assert_eq!(
            nq_lines[0],
            "transcript_id\tgene_id\tchrom\tstrand\ttu_class\tlength\tnascent_rate_mean\tconf\tsamples_active\tpro1_rate\tpro1_prob\tpro2_rate\tpro2_prob"
        );
        let nrow: Vec<&str> = nq_lines[1].split('\t').collect();
        assert_eq!(nrow[4], "divergent_prompt");
        assert_eq!(nrow[5], "800");
    }
}

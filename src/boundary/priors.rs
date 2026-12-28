//! Optional FASTA exact-Bayes sequence priors.
//!
//! Used strictly as post-neural Bayes log-odds updates when `-f/--fasta` is provided,
//! maintaining zero raw DNA sequence coupling inside the neural networks.

use crate::io::FastaStore;
use crate::nn::sigmoid;
use crate::types::Strand;

const LOGODDS_GT_AG: f32 = 2.5;
const LOGODDS_GC_AG: f32 = 1.0;
const LOGODDS_AT_AC: f32 = 0.5;
const LOGODDS_NON_CANONICAL: f32 = -3.5;

const LOGODDS_AATAAA: f32 = 2.2;
const LOGODDS_ATTAAA: f32 = 1.6;
const LOGODDS_POLYA_VARIANT: f32 = 0.8;
const LOGODDS_ATRACT_PENALTY: f32 = -4.0;

pub const TOTAL_RNA_PRE_MRNA_MIN: f32 = 0.08;
pub const TTZ_CLEAVAGE_SUPPORT_DIST_BP: u32 = 500;
pub const TTZ_MIN_DROPOFF: f32 = 0.40;

const POLYA_VARIANTS: [&[u8; 6]; 11] = [
    b"AGTAAA", b"TATAAA", b"CATAAA", b"GATAAA", b"AATATA", b"AATACA", b"AATAGA", b"ACTAAA",
    b"AAGAAA", b"AATGAA", b"TTTAAA",
];

const POLYA_VARIANTS_RC: [&[u8; 6]; 11] = [
    b"TTTACT", b"TTTATA", b"TTTATG", b"TTTATC", b"TATATT", b"TGTATT", b"TCTATT", b"TTTAGT",
    b"TTTCTT", b"TTCATT", b"TTTAAA",
];

/// Exact-Bayes FASTA sequence log-odds priors for splice sites and 3' cleavage sites.
pub struct FastaPriors;

impl FastaPriors {
    /// Returns canonical splice dinucleotide log-odds for intron `[donor, acceptor)`:
    /// - `GT-AG`: `+2.5`
    /// - `GC-AG`: `+1.0`
    /// - `AT-AC`: `+0.5`
    /// - non-canonical: `-3.5`
    /// - `0.0` when `fasta` is `None` or sequence coordinates cannot be fetched.
    pub fn splice_dinucleotide_logodds(
        fasta: Option<&FastaStore>,
        chrom_id: usize,
        donor: u32,
        acceptor: u32,
        strand: Strand,
    ) -> f32 {
        let Some(fa) = fasta else {
            return 0.0;
        };
        if acceptor < donor.saturating_add(4) {
            return LOGODDS_NON_CANONICAL;
        }
        let Some(left_di) = fa.get_seq(chrom_id, donor, donor + 2) else {
            return 0.0;
        };
        let Some(right_di) = fa.get_seq(chrom_id, acceptor - 2, acceptor) else {
            return 0.0;
        };
        if left_di.len() < 2 || right_di.len() < 2 {
            return 0.0;
        }

        let score_pair = |d5: [u8; 2], a3: [u8; 2]| -> f32 {
            match (&d5, &a3) {
                (b"GT", b"AG") => LOGODDS_GT_AG,
                (b"GC", b"AG") => LOGODDS_GC_AG,
                (b"AT", b"AC") => LOGODDS_AT_AC,
                _ => LOGODDS_NON_CANONICAL,
            }
        };

        match strand {
            Strand::Plus => score_pair([left_di[0], left_di[1]], [right_di[0], right_di[1]]),
            Strand::Minus => {
                let d5 = [revcomp_base(right_di[1]), revcomp_base(right_di[0])];
                let a3 = [revcomp_base(left_di[1]), revcomp_base(left_di[0])];
                score_pair(d5, a3)
            }
            Strand::Unstranded => {
                let plus_s = score_pair([left_di[0], left_di[1]], [right_di[0], right_di[1]]);
                let d5 = [revcomp_base(right_di[1]), revcomp_base(right_di[0])];
                let a3 = [revcomp_base(left_di[1]), revcomp_base(left_di[0])];
                let minus_s = score_pair(d5, a3);
                plus_s.max(minus_s)
            }
        }
    }

    /// Checks `[-40, -10]` upstream of `tes_pos` on the transcript strand for polyA hexamers:
    /// - `AATAAA`: `+2.2`
    /// - `ATTAAA`: `+1.6`
    /// - top 11 canonical variants (`AGTAAA`, `TATAAA`, `CATAAA`, `GATAAA`, `AATATA`,
    ///   `AATACA`, `AATAGA`, `ACTAAA`, `AAGAAA`, `AATGAA`, `TTTAAA`): `+0.8`
    /// - `0.0` if none or when `fasta` is `None`.
    pub fn polya_hexamer_logodds(
        fasta: Option<&FastaStore>,
        chrom_id: usize,
        tes_pos: u32,
        strand: Strand,
    ) -> f32 {
        let Some(fa) = fasta else {
            return 0.0;
        };
        let seq = match strand {
            Strand::Plus => {
                let s = tes_pos.saturating_sub(40);
                let e = tes_pos.saturating_sub(10);
                if e < s + 6 {
                    return 0.0;
                }
                match fa.get_seq(chrom_id, s, e) {
                    Some(v) => v,
                    None => return 0.0,
                }
            }
            Strand::Minus => {
                let s = tes_pos.saturating_add(10);
                let e = tes_pos.saturating_add(40);
                let raw = match fa.get_seq(chrom_id, s, e) {
                    Some(v) => v,
                    None => return 0.0,
                };
                revcomp_seq(&raw)
            }
            Strand::Unstranded => return 0.0,
        };

        if seq.len() < 6 {
            return 0.0;
        }

        let mut best = 0.0_f32;
        for w in seq.windows(6) {
            if w == b"AATAAA" {
                return LOGODDS_AATAAA;
            } else if w == b"ATTAAA" {
                best = best.max(LOGODDS_ATTAAA);
            } else if POLYA_VARIANTS.iter().any(|&v| v == w) {
                best = best.max(LOGODDS_POLYA_VARIANT);
            }
        }
        best
    }

    /// Returns `-4.0` if `[0, +25]` downstream of `tes_pos` on the transcript strand
    /// contains `>= 6 A` in an 8-bp window or `>= 12 A` in an 18-bp window without
    /// an upstream polyA hexamer; otherwise `0.0`.
    pub fn internal_priming_atract_penalty(
        fasta: Option<&FastaStore>,
        chrom_id: usize,
        tes_pos: u32,
        strand: Strand,
    ) -> f32 {
        let Some(fa) = fasta else {
            return 0.0;
        };
        if strand == Strand::Unstranded {
            return 0.0;
        }
        if Self::polya_hexamer_logodds(Some(fa), chrom_id, tes_pos, strand) > 0.0 {
            return 0.0;
        }

        let seq = match strand {
            Strand::Plus => {
                let s = tes_pos;
                let e = tes_pos.saturating_add(25);
                match fa.get_seq(chrom_id, s, e) {
                    Some(v) => v,
                    None => return 0.0,
                }
            }
            Strand::Minus => {
                let s = tes_pos.saturating_sub(25);
                let e = tes_pos;
                if e <= s {
                    return 0.0;
                }
                let raw = match fa.get_seq(chrom_id, s, e) {
                    Some(v) => v,
                    None => return 0.0,
                };
                revcomp_seq(&raw)
            }
            Strand::Unstranded => return 0.0,
        };

        if has_atract(&seq) {
            LOGODDS_ATRACT_PENALTY
        } else {
            0.0
        }
    }

    /// Gated variant of `internal_priming_atract_penalty`: suppresses `-4.0` to `0.0` when `suppress_atract` is true.
    #[inline]
    pub fn internal_priming_atract_penalty_gated(
        fasta: Option<&FastaStore>,
        chrom_id: usize,
        tes_pos: u32,
        strand: Strand,
        suppress_atract: bool,
    ) -> f32 {
        if suppress_atract {
            0.0
        } else {
            Self::internal_priming_atract_penalty(fasta, chrom_id, tes_pos, strand)
        }
    }

    /// Combined FASTA TES log-odds update (`polya_hexamer_logodds + internal_priming_atract_penalty`).
    #[inline]
    pub fn tes_logodds(
        fasta: Option<&FastaStore>,
        chrom_id: usize,
        tes_pos: u32,
        strand: Strand,
    ) -> f32 {
        Self::tes_logodds_gated(fasta, chrom_id, tes_pos, strand, false)
    }

    /// Gated combined FASTA TES log-odds update: preserves polyA hexamer boost (`+2.2`/`+1.6`/`+0.8`),
    /// and suppresses the `-4.0` A-tract penalty when `suppress_atract` is true.
    #[inline]
    pub fn tes_logodds_gated(
        fasta: Option<&FastaStore>,
        chrom_id: usize,
        tes_pos: u32,
        strand: Strand,
        suppress_atract: bool,
    ) -> f32 {
        if fasta.is_none() || strand == Strand::Unstranded {
            return 0.0;
        }
        let poly = Self::polya_hexamer_logodds(fasta, chrom_id, tes_pos, strand);
        if poly > 0.0 {
            poly
        } else if suppress_atract {
            0.0
        } else {
            Self::internal_priming_atract_penalty(fasta, chrom_id, tes_pos, strand)
        }
    }

    /// Zero-allocation slice-based variant of `tes_logodds` operating on a pre-fetched
    /// uppercase contig slice `seq` covering genomic coordinates `[seq_start, seq_start + seq.len())`.
    /// Callers must ensure `seq_start <= tes_pos.saturating_sub(40)` and that `seq` extends to
    /// `min(chrom_len, tes_pos + 40)` for bit-exact parity with `tes_logodds`.
    #[inline]
    pub fn tes_logodds_in_slice(seq: &[u8], seq_start: u32, tes_pos: u32, strand: Strand) -> f32 {
        Self::tes_logodds_in_slice_gated(seq, seq_start, tes_pos, strand, false)
    }

    /// Gated zero-allocation slice-based variant of `tes_logodds`: preserves polyA hexamer boost,
    /// and suppresses the `-4.0` A-tract penalty when `suppress_atract` is true.
    #[inline]
    pub fn tes_logodds_in_slice_gated(
        seq: &[u8],
        seq_start: u32,
        tes_pos: u32,
        strand: Strand,
        suppress_atract: bool,
    ) -> f32 {
        if strand == Strand::Unstranded {
            return 0.0;
        }
        let seq_end = seq_start.saturating_add(u32::try_from(seq.len()).unwrap_or(u32::MAX));
        match strand {
            Strand::Plus => {
                let ps = tes_pos.saturating_sub(40);
                let pe = tes_pos.saturating_sub(10);
                if pe >= ps + 6 && ps >= seq_start && ps < seq_end {
                    let lo = (ps - seq_start) as usize;
                    let hi = (pe.min(seq_end) - seq_start) as usize;
                    if hi - lo >= 6 {
                        let poly = score_polya_forward(&seq[lo..hi]);
                        if poly > 0.0 {
                            return poly;
                        }
                    }
                }
                if !suppress_atract {
                    let as_ = tes_pos;
                    let ae = tes_pos.saturating_add(25);
                    if as_ < ae && as_ >= seq_start && as_ < seq_end {
                        let lo = (as_ - seq_start) as usize;
                        let hi = (ae.min(seq_end) - seq_start) as usize;
                        if has_atract_base(&seq[lo..hi], b'A') {
                            return LOGODDS_ATRACT_PENALTY;
                        }
                    }
                }
                0.0
            }
            Strand::Minus => {
                let ps = tes_pos.saturating_add(10);
                let pe = tes_pos.saturating_add(40);
                if ps < pe && ps >= seq_start && ps < seq_end {
                    let lo = (ps - seq_start) as usize;
                    let hi = (pe.min(seq_end) - seq_start) as usize;
                    if hi - lo >= 6 {
                        let poly = score_polya_revcomp(&seq[lo..hi]);
                        if poly > 0.0 {
                            return poly;
                        }
                    }
                }
                if !suppress_atract {
                    let as_ = tes_pos.saturating_sub(25);
                    let ae = tes_pos;
                    if as_ < ae && as_ >= seq_start && as_ < seq_end {
                        let lo = (as_ - seq_start) as usize;
                        let hi = (ae.min(seq_end) - seq_start) as usize;
                        if has_atract_base(&seq[lo..hi], b'T') {
                            return LOGODDS_ATRACT_PENALTY;
                        }
                    }
                }
                0.0
            }
            Strand::Unstranded => 0.0,
        }
    }

    /// Updates a candidate TES probability via exact Bayes logit update using a pre-fetched
    /// uppercase contig slice covering `[seq_start, seq_start + seq.len())`.
    #[inline]
    pub fn adjust_tes_prob_in_slice(
        seq: &[u8],
        seq_start: u32,
        tes_pos: u32,
        strand: Strand,
        p_tes: f32,
    ) -> f32 {
        Self::adjust_tes_prob_in_slice_gated(seq, seq_start, tes_pos, strand, p_tes, false)
    }

    /// Gated variant of `adjust_tes_prob_in_slice` suppressing the `-4.0` A-tract penalty when
    /// `suppress_atract` is true while retaining canonical/variant polyA hexamer boosts.
    #[inline]
    pub fn adjust_tes_prob_in_slice_gated(
        seq: &[u8],
        seq_start: u32,
        tes_pos: u32,
        strand: Strand,
        p_tes: f32,
        suppress_atract: bool,
    ) -> f32 {
        let delta =
            Self::tes_logodds_in_slice_gated(seq, seq_start, tes_pos, strand, suppress_atract);
        if delta == 0.0 {
            return p_tes;
        }
        let p = p_tes.clamp(1e-6, 1.0 - 1e-6);
        let logit = (p / (1.0 - p)).ln();
        sigmoid(logit + delta)
    }

    /// Updates a TES logit by adding the FASTA polyA + A-tract log-odds.
    #[inline]
    pub fn adjust_tes_logit(
        fasta: Option<&FastaStore>,
        chrom_id: usize,
        tes_pos: u32,
        strand: Strand,
        tes_logit: f32,
    ) -> f32 {
        tes_logit + Self::tes_logodds(fasta, chrom_id, tes_pos, strand)
    }

    /// Updates a candidate TES probability via exact Bayes logit update when `-f` is present.
    #[inline]
    pub fn adjust_tes_prob(
        fasta: Option<&FastaStore>,
        chrom_id: usize,
        tes_pos: u32,
        strand: Strand,
        p_tes: f32,
    ) -> f32 {
        let delta = Self::tes_logodds(fasta, chrom_id, tes_pos, strand);
        if delta == 0.0 {
            return p_tes;
        }
        let p = p_tes.clamp(1e-6, 1.0 - 1e-6);
        let logit = (p / (1.0 - p)).ln();
        sigmoid(logit + delta)
    }
}

#[inline]
fn revcomp_base(b: u8) -> u8 {
    match b {
        b'A' | b'a' => b'T',
        b'T' | b't' => b'A',
        b'C' | b'c' => b'G',
        b'G' | b'g' => b'C',
        _ => b'N',
    }
}

fn revcomp_seq(seq: &[u8]) -> Vec<u8> {
    seq.iter().rev().map(|&b| revcomp_base(b)).collect()
}

#[inline]
fn score_polya_forward(seq: &[u8]) -> f32 {
    let mut best = 0.0_f32;
    for w in seq.windows(6) {
        // Every canonical and variant forward polyA hexamer ends with 'A'.
        if w[5] != b'A' {
            continue;
        }
        if w == b"AATAAA" {
            return LOGODDS_AATAAA;
        } else if w == b"ATTAAA" {
            best = best.max(LOGODDS_ATTAAA);
        } else if POLYA_VARIANTS.iter().any(|&v| v == w) {
            best = best.max(LOGODDS_POLYA_VARIANT);
        }
    }
    best
}

#[inline]
fn score_polya_revcomp(seq: &[u8]) -> f32 {
    let mut best = 0.0_f32;
    for w in seq.windows(6) {
        // Every canonical and variant reverse-complement polyA hexamer starts with 'T'.
        if w[0] != b'T' {
            continue;
        }
        if w == b"TTTATT" {
            return LOGODDS_AATAAA;
        } else if w == b"TTTAAT" {
            best = best.max(LOGODDS_ATTAAA);
        } else if POLYA_VARIANTS_RC.iter().any(|&v| v == w) {
            best = best.max(LOGODDS_POLYA_VARIANT);
        }
    }
    best
}

fn has_atract(seq: &[u8]) -> bool {
    has_atract_base(seq, b'A')
}

#[inline]
fn has_atract_base(seq: &[u8], target: u8) -> bool {
    let n = seq.len();
    if n < 6 {
        return false;
    }
    let mut c8 = 0u32;
    let mut c18 = 0u32;
    for i in 0..n {
        let hit = (seq[i] == target) as u32;
        c8 += hit;
        if i >= 8 {
            c8 -= (seq[i - 8] == target) as u32;
        }
        if c8 >= 6 {
            return true;
        }
        c18 += hit;
        if i >= 18 {
            c18 -= (seq[i - 18] == target) as u32;
        }
        if c18 >= 12 {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::FastaStore;
    use std::io::Write;
    use tempfile::TempDir;

    #[test]
    fn tes_logodds_in_slice_matches_tes_logodds_bit_for_bit() {
        let dir = TempDir::new().unwrap();
        let fa_path = dir.path().join("edge.fa");
        let fai_path = dir.path().join("edge.fa.fai");

        let mut seq = vec![b'C'; 220];
        // Near start (tes_pos = 18..55): A-tract / polyA on Plus & Minus
        seq[10..18].copy_from_slice(b"TTTTTTTT");
        seq[60..66].copy_from_slice(b"AATAAA");
        seq[80..86].copy_from_slice(b"AAGAAA");
        seq[115..123].copy_from_slice(b"AAAAAAAA");
        // Near chrom end (len=220)
        seq[190..196].copy_from_slice(b"TTTATT");
        seq[214..220].copy_from_slice(b"AAAAAA");

        {
            let mut f = std::fs::File::create(&fa_path).unwrap();
            writeln!(f, ">chr1").unwrap();
            f.write_all(&seq).unwrap();
            writeln!(f).unwrap();
        }
        {
            let mut f = std::fs::File::create(&fai_path).unwrap();
            writeln!(
                f,
                "chr1\t{}\t6\t{}\t{}",
                seq.len(),
                seq.len(),
                seq.len() + 1
            )
            .unwrap();
        }
        let fasta = FastaStore::open(&fa_path).unwrap();

        for pos in 0..240_u32 {
            for strand in [Strand::Plus, Strand::Minus, Strand::Unstranded] {
                let ref_lo = FastaPriors::tes_logodds(Some(&fasta), 0, pos, strand);
                let sl_lo = FastaPriors::tes_logodds_in_slice(&seq, 0, pos, strand);
                assert_eq!(
                    ref_lo.to_bits(),
                    sl_lo.to_bits(),
                    "tes_logodds mismatch at pos={pos} strand={strand:?}: ref={ref_lo} slice={sl_lo}"
                );
                let ref_p = FastaPriors::adjust_tes_prob(Some(&fasta), 0, pos, strand, 0.37);
                let sl_p = FastaPriors::adjust_tes_prob_in_slice(&seq, 0, pos, strand, 0.37);
                assert_eq!(ref_p.to_bits(), sl_p.to_bits());
            }
        }

        // Also test sub-slice fetch starting at span_start.saturating_sub(40)
        let span_s = 70_u32;
        let span_e = 160_u32;
        let slice_s = span_s.saturating_sub(40);
        let sub = fasta.get_seq(0, slice_s, span_e + 40).unwrap();
        for pos in span_s..span_e {
            for strand in [Strand::Plus, Strand::Minus] {
                let ref_lo = FastaPriors::tes_logodds(Some(&fasta), 0, pos, strand);
                let sl_lo = FastaPriors::tes_logodds_in_slice(&sub, slice_s, pos, strand);
                assert_eq!(ref_lo.to_bits(), sl_lo.to_bits());
            }
        }
    }

    #[test]
    fn polya_variants_include_tttaaa_and_aataga_with_rc_parity() {
        assert_eq!(POLYA_VARIANTS.len(), 11);
        assert_eq!(POLYA_VARIANTS_RC.len(), 11);
        for (fwd, rc) in POLYA_VARIANTS.iter().zip(POLYA_VARIANTS_RC.iter()) {
            assert_eq!(revcomp_seq(*fwd), rc.to_vec());
        }

        // Verify TTTAAA and AATAGA on both strands in [-40, -10] suppress downstream A-tract
        for (hex, rc_hex) in [(b"TTTAAA", b"TTTAAA"), (b"AATAGA", b"TCTATT")] {
            let mut seq_p = vec![b'C'; 200];
            seq_p[75..81].copy_from_slice(hex); // [-25, -19] before tes_pos=100
            seq_p[102..110].copy_from_slice(b"AAAAAAAA"); // downstream A-tract at [100, 125)
            assert_eq!(
                FastaPriors::tes_logodds_in_slice(&seq_p, 0, 100, Strand::Plus),
                LOGODDS_POLYA_VARIANT
            );

            let mut seq_m = vec![b'C'; 200];
            seq_m[78..86].copy_from_slice(b"TTTTTTTT"); // downstream A-tract on Minus at [75, 100)
            seq_m[120..126].copy_from_slice(rc_hex); // [+20, +26] -> [-26, -20] on Minus
            assert_eq!(
                FastaPriors::tes_logodds_in_slice(&seq_m, 0, 100, Strand::Minus),
                LOGODDS_POLYA_VARIANT
            );
        }
    }

    #[test]
    fn gated_tes_logodds_suppresses_atract_only_when_gated_and_preserves_polya_boost() {
        let mut seq = vec![b'C'; 200];
        // TES=100 Plus: downstream A-tract at [102, 110), NO polyA hexamer
        seq[102..110].copy_from_slice(b"AAAAAAAA");
        assert_eq!(
            FastaPriors::tes_logodds_in_slice_gated(&seq, 0, 100, Strand::Plus, false),
            LOGODDS_ATRACT_PENALTY
        );
        assert_eq!(
            FastaPriors::tes_logodds_in_slice_gated(&seq, 0, 100, Strand::Plus, true),
            0.0
        );
        let p_pen =
            FastaPriors::adjust_tes_prob_in_slice_gated(&seq, 0, 100, Strand::Plus, 0.5, false);
        let p_sup =
            FastaPriors::adjust_tes_prob_in_slice_gated(&seq, 0, 100, Strand::Plus, 0.5, true);
        assert!(p_pen < 0.05);
        assert!((p_sup - 0.5).abs() < 1e-6);

        // With canonical polyA hexamer, gated mode still preserves the +2.2 boost
        seq[70..76].copy_from_slice(b"AATAAA");
        assert_eq!(
            FastaPriors::tes_logodds_in_slice_gated(&seq, 0, 100, Strand::Plus, true),
            LOGODDS_AATAAA
        );
        let p_boost =
            FastaPriors::adjust_tes_prob_in_slice_gated(&seq, 0, 100, Strand::Plus, 0.5, true);
        assert!(p_boost > 0.85);
    }
}

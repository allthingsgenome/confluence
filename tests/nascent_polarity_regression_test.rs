mod common;

use common::make_aligned_read;
use confluence::calibrate::NascentCalibAccumulator;
use confluence::types::{ChromRegistry, NascentPolarity, RawOrient, Strand};

/// Regression test for `infer_polarity_nascent_only` (`src/calibrate/nascent.rs`):
/// When `N=0` nascent-only BAMs contain paused gene bodies >= 5 kb (such as
/// `sim/out/data/nascent_only_n0/pro_rep1.bam`), interior/3'-end gene-body 10-bp bins
/// spaced >= 500 bp apart fill the 150-bin cap and have `left_same >> right_same`
/// (pointing back toward the upstream pause peak/body), overwhelming the true
/// promoter-proximal pause peaks and inverting `Sense` polarity to `AntisenseR1`.
#[test]
fn nascent_only_sense_polarity_survives_long_paused_gene_bodies() {
    let mut reg = ChromRegistry::new();
    let chr2 = reg.get_or_insert("chr2", 200_000);

    let mut acc = NascentCalibAccumulator::new("pro_sense_long_bodies", false);

    // 6 paused gene bodies of 5.5 kb alternating + and - strands, all Sense-encoded
    // (R1Fwd on Plus TUs, R1Rev on Minus TUs), mirroring `sim/generate.py::nascent_only_n0`.
    for g in 0..6u32 {
        let base = 10_000 + g * 25_000;
        let len = 5_500u32;
        let is_plus = g % 2 == 0;
        let orient = if is_plus {
            RawOrient::R1Fwd
        } else {
            RawOrient::R1Rev
        };
        let strand = if is_plus { Strand::Plus } else { Strand::Minus };

        // Sharp 3'-end pause spike ~42 bp downstream of TSS
        let pause_reads = 220u32;
        for i in 0..pause_reads {
            let rlen = 28 + (i % 18);
            let (s, e) = if is_plus {
                let end_pos = base + 42;
                (end_pos - rlen, end_pos)
            } else {
                let start_pos = base + len - 42;
                (start_pos, start_pos + rlen)
            };
            acc.observe_read(&make_aligned_read(chr2, s, &[(s, e)], orient, Some(strand)));
        }

        // Uniform elongation body across the 5.5 kb TU (~0.22 reads/bp)
        let mut pos = base;
        while pos + 35 <= base + len {
            acc.observe_read(&make_aligned_read(
                chr2,
                pos,
                &[(pos, pos + 35)],
                orient,
                Some(strand),
            ));
            pos += 5;
        }
    }

    let summary = acc.finalize(&[], &reg);
    assert_eq!(
        summary.calibration.polarity,
        NascentPolarity::Sense,
        "Expected Sense polarity on Sense-encoded 5.5 kb paused PRO-seq gene bodies, got {:?}",
        summary.calibration.polarity
    );
}

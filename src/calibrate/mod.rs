//! Pass 1 per-sample RNA & nascent self-calibration and sample affinity matrix.

pub mod affinity;
pub mod nascent;
pub mod rna;

pub use affinity::compute_sample_affinity;
pub use nascent::{
    build_merged_rna_targets_arc, NascentCalibAccumulator, NascentCalibSummary,
    RnaTargetIntervalsByChrom,
};
pub use rna::{CalibGeneLocus, RnaCalibAccumulator, RnaCalibSummary};

use crate::types::{ChromRegistry, CohortCalibration};

/// Assemble a complete `CohortCalibration` from finalized per-sample RNA and nascent
/// summaries, releasing transient dense bin vectors afterward.
pub fn finalize_cohort_calibration(
    rna_summaries: &mut [RnaCalibSummary],
    nasc_summaries: &mut [NascentCalibSummary],
    chrom_registry: &ChromRegistry,
) -> CohortCalibration {
    let affinity = compute_sample_affinity(rna_summaries, nasc_summaries, chrom_registry);

    for rs in rna_summaries.iter_mut() {
        rs.clear_dense_bins();
    }
    for ns in nasc_summaries.iter_mut() {
        ns.clear_dense_bins();
    }

    CohortCalibration {
        rna: rna_summaries
            .iter()
            .map(|s| s.calibration.clone())
            .collect(),
        nascent: nasc_summaries
            .iter()
            .map(|s| s.calibration.clone())
            .collect(),
        affinity,
        ..Default::default()
    }
}

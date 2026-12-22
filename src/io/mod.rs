//! Streaming BAM/CRAM/FASTA/GTF (noodles) and BigWig/bedGraph (bigtools) I/O.

pub mod align;
pub mod fasta;
pub mod gtf;
pub mod nascent_track;
pub mod spec;

pub use align::{build_chrom_registry, AlignmentStream};
pub use fasta::FastaStore;
pub use gtf::load_guide_gtf;
pub use nascent_track::{NascentTrackReader, TrackInterval};
pub use spec::{parse_nascent_specs, parse_rna_specs};

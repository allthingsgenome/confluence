//! Streaming BAM/CRAM/FASTA/GTF (noodles) and BigWig/bedGraph (bigtools) I/O.

pub mod align;
pub mod fasta;
pub mod gtf;
pub mod nascent_track;
pub mod spec;

pub use align::{
    build_chrom_registry, build_chrom_registry_with_long, fnv1a_hash_64, register_long_read_chroms,
    AlignmentStream,
};
pub use fasta::FastaStore;
pub use gtf::load_guide_gtf;
pub use nascent_track::{NascentTrackReader, TrackInterval};
pub use spec::{parse_long_specs, parse_nascent_specs, parse_rna_specs};

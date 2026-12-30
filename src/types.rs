use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::path::PathBuf;

/// Fast deterministic non-cryptographic hasher (FxHash-style) for internal integer/tuple keys.
#[derive(Default)]
pub struct FastHasher(u64);

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h = (h.rotate_left(5) ^ (b as u64)).wrapping_mul(0x517cc1b727220a95);
        }
        self.0 = h;
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.0 = (self.0.rotate_left(5) ^ (i as u64)).wrapping_mul(0x517cc1b727220a95);
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.0 = (self.0.rotate_left(5) ^ (i as u64)).wrapping_mul(0x517cc1b727220a95);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0.rotate_left(5) ^ (i as u64)).wrapping_mul(0x517cc1b727220a95);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517cc1b727220a95);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.0 = (self.0.rotate_left(5) ^ (i as u64)).wrapping_mul(0x517cc1b727220a95);
    }
}

pub type FastHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FastHasher>>;

// ---------------------------------------------------------------------------
// Global Architectural Constants
// ---------------------------------------------------------------------------

pub const TILE_SIZE: u32 = 2_000_000;
pub const MAX_PHASING_SPAN_EXONS: usize = 6;
pub const BEAM_WIDTH: usize = 16;
pub const NUM_BOUNDARY_CHANNELS: usize = 24;
pub const PATH_TOKEN_DIM: usize = 12;
pub const PATH_GLOBAL_DIM: usize = 48;
pub const COARSE_BIN_SIZE: u32 = 10;
pub const FINE_HALF_WINDOW: u32 = 256;
pub const FINE_WINDOW_LEN: usize = 513;
pub const BOUNDARY_BRIDGE_MARGIN: u32 = 10;
pub const BOUNDARY_PEAK_THRESHOLD: f32 = 0.15;
pub const MAX_LOCUS_PATHS_CAP: usize = 512;

// ---------------------------------------------------------------------------
// Core Enumerations
// ---------------------------------------------------------------------------

#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
)]
pub enum Strand {
    Plus,
    Minus,
    #[default]
    Unstranded,
}

impl Strand {
    #[inline]
    pub fn to_gtf_char(self) -> char {
        match self {
            Strand::Plus => '+',
            Strand::Minus => '-',
            Strand::Unstranded => '.',
        }
    }

    #[inline]
    pub fn flip(self) -> Self {
        match self {
            Strand::Plus => Strand::Minus,
            Strand::Minus => Strand::Plus,
            Strand::Unstranded => Strand::Unstranded,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StrandMode {
    Rf,
    Fr,
    Unstranded,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(u8)]
pub enum RawOrient {
    R1Fwd = 0,
    R1Rev = 1,
    R2Fwd = 2,
    R2Rev = 3,
}

impl RawOrient {
    #[inline]
    pub fn as_index(self) -> usize {
        self as usize
    }

    #[inline]
    pub fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(RawOrient::R1Fwd),
            1 => Some(RawOrient::R1Rev),
            2 => Some(RawOrient::R2Fwd),
            3 => Some(RawOrient::R2Rev),
            _ => None,
        }
    }

    #[inline]
    pub fn resolve_strand(self, mode: StrandMode) -> Strand {
        match mode {
            StrandMode::Unstranded => Strand::Unstranded,
            StrandMode::Rf => match self {
                RawOrient::R1Fwd | RawOrient::R2Rev => Strand::Minus,
                RawOrient::R1Rev | RawOrient::R2Fwd => Strand::Plus,
            },
            StrandMode::Fr => match self {
                RawOrient::R1Fwd | RawOrient::R2Rev => Strand::Plus,
                RawOrient::R1Rev | RawOrient::R2Fwd => Strand::Minus,
            },
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NascentPolarity {
    Sense,
    AntisenseR1,
    PairedTrack,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NascentResolution {
    SingleNt3Prime,
    FragmentBody,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum NascentState {
    Background = 0,
    PauseInitiation = 1,
    ElongatingBody = 2,
    UnstableDivergentTu = 3,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum TuClass {
    DivergentPrompt,
    BidirectionalErna,
    UnidirectionalErna,
    AntisenseTu,
    IntergenicTu,
    NascentTu,
}

impl TuClass {
    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            TuClass::DivergentPrompt => "divergent_prompt",
            TuClass::BidirectionalErna => "bidirectional_erna",
            TuClass::UnidirectionalErna => "unidirectional_erna",
            TuClass::AntisenseTu => "antisense_tu",
            TuClass::IntergenicTu => "intergenic_tu",
            TuClass::NascentTu => "nascent_tu",
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TssSupport {
    NascentPause,
    NascentDivergent,
    RnaOnly,
}

impl TssSupport {
    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            TssSupport::NascentPause => "nascent_pause",
            TssSupport::NascentDivergent => "nascent_divergent",
            TssSupport::RnaOnly => "rna_only",
        }
    }
}

// ---------------------------------------------------------------------------
// Input Descriptors
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RnaInputSpec {
    pub sample_name: String,
    pub path: PathBuf,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NascentInputKind {
    Bam(PathBuf),
    Cram(PathBuf),
    PairedTracks { plus: PathBuf, minus: PathBuf },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NascentInputSpec {
    pub sample_name: String,
    pub kind: NascentInputKind,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LongReadInputSpec {
    pub sample_name: String,
    pub path: PathBuf,
}

// ---------------------------------------------------------------------------
// Canonical Chromosome Registry
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ChromRegistry {
    pub chroms: Vec<(String, u32)>,
    pub name_to_id: HashMap<String, usize>,
}

impl ChromRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get_or_insert(&mut self, name: &str, len: u32) -> usize {
        if let Some(&id) = self.name_to_id.get(name) {
            if len > self.chroms[id].1 {
                self.chroms[id].1 = len;
            }
            id
        } else {
            let id = self.chroms.len();
            self.chroms.push((name.to_string(), len));
            self.name_to_id.insert(name.to_string(), id);
            id
        }
    }

    #[inline]
    pub fn get_id(&self, name: &str) -> Option<usize> {
        self.name_to_id.get(name).copied()
    }

    #[inline]
    pub fn name(&self, chrom_id: usize) -> Option<&str> {
        self.chroms.get(chrom_id).map(|(n, _)| n.as_str())
    }

    #[inline]
    pub fn len_of(&self, chrom_id: usize) -> Option<u32> {
        self.chroms.get(chrom_id).map(|(_, l)| *l)
    }

    #[inline]
    pub fn num_chroms(&self) -> usize {
        self.chroms.len()
    }
}

// ---------------------------------------------------------------------------
// Alignment & Junction Primitives (0-based half-open [start, end))
// ---------------------------------------------------------------------------

/// Pack `(ref_code: 0..4, alt_code: 0..5, qoff)` into a single `u16` for zero-alloc SNV streaming.
/// `alt_code == 4` marks an ambiguous/low-quality non-reference base so the read is not counted as REF.
#[inline]
pub fn pack_snv_call(ref_code: u8, alt_code: u8, qoff: usize) -> u16 {
    let r = (ref_code & 0x03) as u16;
    let a = (alt_code.min(4) & 0x07) as u16;
    let q = (qoff.min(2047) as u16) << 5;
    q | (r << 3) | a
}

/// Unpack a packed SNV call into `(ref_code: 0..4, alt_code: 0..5, qoff: 0..=2047)`.
#[inline]
pub fn unpack_snv_call(packed: u16) -> (u8, u8, u16) {
    let alt_code = (packed & 0x07) as u8;
    let ref_code = ((packed >> 3) & 0x03) as u8;
    let qoff = packed >> 5;
    (ref_code, alt_code, qoff)
}

/// Map an uppercase/lowercase DNA base byte to `0=A, 1=C, 2=G, 3=T`, or `None` for non-ACGT.
#[inline]
pub fn dna_base_to_code(b: u8) -> Option<u8> {
    match b {
        b'A' | b'a' => Some(0),
        b'C' | b'c' => Some(1),
        b'G' | b'g' => Some(2),
        b'T' | b't' => Some(3),
        _ => None,
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AlignedRead {
    pub chrom_id: usize,
    pub start: u32,
    pub end: u32,
    pub blocks: SmallVec<[(u32, u32); 4]>,
    pub introns: SmallVec<[(u32, u32); 3]>,
    pub left_overhangs: SmallVec<[u16; 3]>,
    pub right_overhangs: SmallVec<[u16; 3]>,
    pub raw_orient: RawOrient,
    pub is_paired: bool,
    pub is_proper_pair: bool,
    pub mate_chrom_id: Option<usize>,
    pub mate_start: Option<u32>,
    pub tlen: i32,
    pub mapq: u8,
    pub nh: u16,
    pub is_secondary: bool,
    pub xs_strand: Option<Strand>,
    pub mismatches: u16,
    /// Deterministic FNV-1a 64-bit hash of alignment QNAME (0 when absent in synthetic tests).
    #[serde(default)]
    pub qname_hash: u64,
    /// Trailing A-rich soft-clip length at right alignment end (direct 3' polyA signal on '+' strand).
    #[serde(default)]
    pub polya_softclip_3p: u16,
    /// Leading T-rich soft-clip length at left alignment end (direct 3' polyA signal on '-' strand).
    #[serde(default)]
    pub polya_softclip_5p: u16,
    /// Interior non-reference/lowQ SNV base calls `(genomic_pos, packed_call)` populated when `-f` FASTA is supplied.
    #[serde(default)]
    pub snv_calls: SmallVec<[(u32, u16); 2]>,
    /// True iff this read passed unique high-MAPQ & low-mismatch eligibility for SNV phasing (only when `-f` is supplied).
    #[serde(default)]
    pub snv_eligible: bool,
    /// Total CIGAR insertion + deletion bases (populated in long-read mode for Pass-1 noise calibration).
    #[serde(default)]
    pub indel_bp: u32,
}

impl Default for AlignedRead {
    fn default() -> Self {
        Self {
            chrom_id: 0,
            start: 0,
            end: 0,
            blocks: SmallVec::new(),
            introns: SmallVec::new(),
            left_overhangs: SmallVec::new(),
            right_overhangs: SmallVec::new(),
            raw_orient: RawOrient::R1Fwd,
            is_paired: false,
            is_proper_pair: false,
            mate_chrom_id: None,
            mate_start: None,
            tlen: 0,
            mapq: 60,
            nh: 1,
            is_secondary: false,
            xs_strand: None,
            mismatches: 0,
            qname_hash: 0,
            polya_softclip_3p: 0,
            polya_softclip_5p: 0,
            snv_calls: SmallVec::new(),
            snv_eligible: false,
            indel_bp: 0,
        }
    }
}

impl AlignedRead {
    #[inline]
    pub fn weight(&self) -> f32 {
        1.0 / (self.nh.max(1) as f32)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct JunctionKey {
    pub donor: u32,
    pub acceptor: u32,
    pub strand: Strand,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct RawJunctionKey {
    pub donor: u32,
    pub acceptor: u32,
    pub xs_strand: Option<Strand>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct JunctionStats {
    pub unique_cnt: f32,
    pub multi_wt: f32,
    pub orient_counts: [f32; 4],
    pub max_left_overhang: u16,
    pub max_right_overhang: u16,
    pub overhang_hist: [u16; 8],
    pub mismatch_sum: f32,
    pub read_count: u32,
}

impl JunctionStats {
    #[inline]
    pub fn total_weight(&self) -> f32 {
        self.unique_cnt + self.multi_wt
    }

    pub fn merge(&mut self, other: &Self) {
        self.unique_cnt += other.unique_cnt;
        self.multi_wt += other.multi_wt;
        for i in 0..4 {
            self.orient_counts[i] += other.orient_counts[i];
        }
        self.max_left_overhang = self.max_left_overhang.max(other.max_left_overhang);
        self.max_right_overhang = self.max_right_overhang.max(other.max_right_overhang);
        for i in 0..8 {
            self.overhang_hist[i] = self.overhang_hist[i].saturating_add(other.overhang_hist[i]);
        }
        self.mismatch_sum += other.mismatch_sum;
        self.read_count = self.read_count.saturating_add(other.read_count);
    }
}

// ---------------------------------------------------------------------------
// Pass 1 Self-Calibration Contracts
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JunctionErrorModel {
    pub fpr_by_overhang: [f32; 16],
    pub mismatch_odds_slope: f32,
}

impl Default for JunctionErrorModel {
    fn default() -> Self {
        Self {
            fpr_by_overhang: [0.01; 16],
            mismatch_odds_slope: 0.5,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RnaCalibration {
    pub sample_name: String,
    pub strand_mode: StrandMode,
    pub is_paired_end: bool,
    pub insert_median: f32,
    pub insert_mad: f32,
    pub insert_p99: f32,
    pub mu_bg: f32,
    pub alpha_bg: f32,
    pub pre_mrna_ratio: f32,
    pub junction_error_model: JunctionErrorModel,
    pub norm_factor: f32,
    pub mapped_bp: f64,
    /// Sum of reference lengths (bp) of active chromosomes observing aligned primary reads in Pass 1.
    /// Zero in legacy serialized JSONs or synthetic unit tests lacking genomic contig calibration.
    #[serde(default)]
    pub active_chrom_bp: f64,
}

impl Default for RnaCalibration {
    fn default() -> Self {
        Self {
            sample_name: String::new(),
            strand_mode: StrandMode::Unstranded,
            is_paired_end: false,
            insert_median: 200.0,
            insert_mad: 50.0,
            insert_p99: 400.0,
            mu_bg: 0.05,
            alpha_bg: 1.0,
            pre_mrna_ratio: 0.02,
            junction_error_model: JunctionErrorModel::default(),
            norm_factor: 1.0,
            mapped_bp: 0.0,
            active_chrom_bp: 0.0,
        }
    }
}

impl RnaCalibration {
    /// Unbiased per-sample sequencing depth (`mapped_bp / active_chrom_bp`, in genomic bp/bp)
    /// when Pass-1 observed aligned reads across known active chromosomes.
    /// Invariant to chromosome slicing (`chr12` vs `chr1,10,X` vs whole genome) and genome size.
    #[inline]
    pub fn effective_active_depth(&self) -> Option<f32> {
        if self.active_chrom_bp.is_finite()
            && self.active_chrom_bp > 0.0
            && self.mapped_bp.is_finite()
            && self.mapped_bp > 0.0
        {
            Some((self.mapped_bp / self.active_chrom_bp) as f32)
        } else {
            None
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NascentCalibration {
    pub sample_name: String,
    pub polarity: NascentPolarity,
    pub resolution: NascentResolution,
    pub noise_floor: f32,
    pub active_uq_norm: f32,
    pub total_signal: f64,
}

impl Default for NascentCalibration {
    fn default() -> Self {
        Self {
            sample_name: String::new(),
            polarity: NascentPolarity::Sense,
            resolution: NascentResolution::FragmentBody,
            noise_floor: 0.01,
            active_uq_norm: 1.0,
            total_signal: 0.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LongReadCalibration {
    pub sample_name: String,
    pub read_count: u64,
    pub median_read_len: f32,
    pub spliced_frac: f32,
    pub polya_frac: f32,
    pub is_direct_rna: bool,
    /// Mean alignment edit-distance rate (`sum(NM) / sum(aligned_bp)`).
    #[serde(default)]
    pub mean_error_rate: f32,
    /// Mean CIGAR indel rate (`sum(I+D bp) / sum(aligned_bp)`).
    #[serde(default)]
    pub mean_indel_rate: f32,
    /// Fraction of primary long reads lacking strand (`ts`/`XS`/poly(A) clip).
    #[serde(default)]
    pub unstranded_frac: f32,
    /// Fraction of sampled unique splice junctions with single-read support (`count == 1`).
    #[serde(default)]
    pub junc_singleton_frac: f32,
    /// Fraction of sampled unique splice junctions within `±15 bp` of a strictly higher-support junction.
    #[serde(default)]
    pub junc_jitter_frac: f32,
    /// Fraction of sampled spliced junction observations whose dinucleotides on the assigned strand
    /// are non-canonical (not GT-AG / GC-AG / AT-AC), populated when `-f` FASTA is supplied.
    #[serde(default)]
    pub noncanon_junc_frac: f32,
    /// Fraction of sampled spliced junction observations that are reverse-complement canonical
    /// (`CT-AC` / `CT-GC` / `GT-AT`) on the assigned strand, indicating antisense/unoriented `-u f`
    /// strand contamination when `-f` FASTA is supplied.
    #[serde(default)]
    pub antisense_flip_junc_frac: f32,
}

impl Default for LongReadCalibration {
    fn default() -> Self {
        Self {
            sample_name: String::new(),
            read_count: 0,
            median_read_len: 1500.0,
            spliced_frac: 0.0,
            polya_frac: 0.0,
            is_direct_rna: false,
            mean_error_rate: 0.0,
            mean_indel_rate: 0.0,
            unstranded_frac: 0.0,
            junc_singleton_frac: 0.0,
            junc_jitter_frac: 0.0,
            noncanon_junc_frac: 0.0,
            antisense_flip_junc_frac: 0.0,
        }
    }
}

impl LongReadCalibration {
    /// Returns true when Pass-1 FASTA splice-motif inspection detected elevated non-canonical
    /// junction rates or reverse-complement (`CT-AC`) antisense-strand contamination (e.g. raw
    /// unoriented cDNA aligned with `minimap2 -u f`).
    #[inline]
    pub fn has_noncanon_junction_noise(&self) -> bool {
        self.noncanon_junc_frac >= 0.08 || self.antisense_flip_junc_frac >= 0.05
    }

    /// Returns true when Pass-1 FASTA splice-motif inspection detected reverse-complement
    /// canonical (`CT-AC` / `CT-GC` / `GT-AT`) antisense-strand contamination.
    #[inline]
    pub fn has_antisense_flip_contamination(&self) -> bool {
        self.antisense_flip_junc_frac >= 0.05
    }

    /// Returns true when Pass-1 error/indel/junction-jitter/motif statistics indicate a noisy
    /// long-read protocol (e.g. ONT cDNA/dRNA or corrupted non-canonical PacBio) rather than
    /// clean PacBio HiFi or Sequel Iso-Seq (`~0.1-0.9%` indel, `>98%` canonical).
    #[inline]
    pub fn is_noisy_long_read(&self) -> bool {
        self.mean_error_rate >= 0.018
            || self.mean_indel_rate >= 0.015
            || self.has_noncanon_junction_noise()
            || (self.junc_singleton_frac >= 0.55 && self.junc_jitter_frac >= 0.14)
            || (self.unstranded_frac >= 0.35 && self.junc_singleton_frac >= 0.50)
    }

    /// Continuous noise severity in `[0.0, 1.0]` combining edit/indel rate, junction jitter,
    /// and non-canonical / antisense-flip junction contamination.
    #[inline]
    pub fn noise_severity(&self) -> f32 {
        let err_s = ((self.mean_error_rate - 0.010) / 0.025).clamp(0.0, 1.0);
        let ind_s = ((self.mean_indel_rate - 0.008) / 0.020).clamp(0.0, 1.0);
        let j_s = if self.junc_singleton_frac >= 0.50 {
            ((self.junc_jitter_frac - 0.10) / 0.12).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let nc_s = ((self.noncanon_junc_frac - 0.04) / 0.15).clamp(0.0, 1.0);
        let af_s = ((self.antisense_flip_junc_frac - 0.02) / 0.10).clamp(0.0, 1.0);
        err_s.max(ind_s).max(j_s).max(nc_s).max(af_s)
    }

    /// Excess sequencing noise above clean PacBio HiFi/Iso-Seq in `[0.0, 1.0]`:
    /// `0.0` for clean HiFi (`noise_severity <= 0.30`), rising smoothly to `1.0` for noisy ONT.
    /// Also accounts for short 3'-anchored pore-truncated direct-RNA libraries (`polya_frac >= 0.50`,
    /// `median_read_len < 1200`, `mean_indel_rate >= 0.009`), which exhibit elevated 5'-truncation
    /// and splice-artifact rates even when basecalling error is ~1.3% (e.g. ONT SQK-RNA004).
    #[inline]
    pub fn excess_noise_weight(&self) -> f32 {
        let base = ((self.noise_severity() - 0.30) / 0.55).clamp(0.0, 1.0);
        if self.is_direct_rna
            && self.polya_frac >= 0.50
            && self.mean_indel_rate >= 0.009
            && self.median_read_len < 1200.0
        {
            base.max(0.50)
        } else {
            base
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SampleAffinityMatrix {
    pub num_rna: usize,
    pub num_nascent: usize,
    pub affinity: Vec<Vec<f32>>,
    pub matched: Vec<Vec<bool>>,
    pub beta_nasc: Vec<Vec<f32>>,
    pub null_p99: f32,
    /// Symmetric N x N RNA-RNA rank correlation matrix preserved for replicate-cluster regularization.
    #[serde(default)]
    pub rna_rna_corr: Vec<Vec<f32>>,
}

impl SampleAffinityMatrix {
    pub fn new(num_rna: usize, num_nascent: usize) -> Self {
        let mut rna_rna_corr = vec![vec![0.0; num_rna]; num_rna];
        for (i, row) in rna_rna_corr.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        Self {
            num_rna,
            num_nascent,
            affinity: vec![vec![0.0; num_nascent]; num_rna],
            matched: vec![vec![false; num_nascent]; num_rna],
            beta_nasc: vec![vec![0.0; num_nascent]; num_rna],
            null_p99: 0.0,
            rna_rna_corr,
        }
    }

    #[inline]
    pub fn is_matched(&self, rna_idx: usize, nasc_idx: usize) -> bool {
        self.matched
            .get(rna_idx)
            .and_then(|row| row.get(nasc_idx))
            .copied()
            .unwrap_or(false)
    }

    pub fn matched_tracks(&self, rna_idx: usize) -> Vec<usize> {
        match self.matched.get(rna_idx) {
            Some(row) => row
                .iter()
                .enumerate()
                .filter_map(|(m, &ok)| if ok { Some(m) } else { None })
                .collect(),
            None => Vec::new(),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CohortCalibration {
    pub rna: Vec<RnaCalibration>,
    pub nascent: Vec<NascentCalibration>,
    pub affinity: SampleAffinityMatrix,
    #[serde(default)]
    pub long_reads: Vec<LongReadCalibration>,
    /// True when running standalone long-read mode (`--long` without `--rna`), even when
    /// CLI attaches a synthetic pooled `rna[0]` entry for downstream NMF-Flow/quant compatibility.
    #[serde(default)]
    pub is_pure_long_read: bool,
}

impl CohortCalibration {
    #[inline]
    pub fn num_rna(&self) -> usize {
        self.rna.len()
    }

    #[inline]
    pub fn num_nascent(&self) -> usize {
        self.nascent.len()
    }

    /// Returns `true` strictly in standalone long-read mode (`--long` without `--rna`),
    /// and `false` for all short-read (`--rna`) and hybrid (`--rna --long`) cohorts.
    #[inline]
    pub fn is_pure_long_read(&self) -> bool {
        self.is_pure_long_read || (self.rna.is_empty() && !self.long_reads.is_empty())
    }

    /// Read-count-weighted excess long-read noise severity in `[0.0, 1.0]` across Pass-1
    /// calibrated long-read inputs (0.0 for clean HiFi, ~1.0 for noisy ONT).
    #[inline]
    pub fn pure_lr_pooled_noise_weight(&self) -> f32 {
        if self.long_reads.is_empty() {
            return 0.0;
        }
        let mut w_sum = 0.0_f64;
        let mut n_sum = 0.0_f64;
        for lc in &self.long_reads {
            let wt = (lc.read_count.max(1)) as f64;
            w_sum += wt;
            n_sum += wt * (lc.excess_noise_weight() as f64);
        }
        if w_sum > 0.0 {
            (n_sum / w_sum).clamp(0.0, 1.0) as f32
        } else {
            0.0
        }
    }

    #[inline]
    pub fn num_long_reads(&self) -> usize {
        self.long_reads.len()
    }

    /// Reference sequencing depth (`mapped_bp / active_chrom_bp`) above which low-depth
    /// adaptive relaxation is strictly zero (~45–50M human reads -> ~1.50 bp/bp).
    pub const LOW_DEPTH_REF_BP_PER_BP: f32 = 1.50;

    /// Total cohort active-chromosome sequencing depth (`sum_s mapped_bp_s / active_chrom_bp_s`)
    /// when Pass-1 calibration populated `active_chrom_bp > 0` for at least one RNA sample.
    #[inline]
    pub fn effective_cohort_depth(&self) -> Option<f32> {
        let mut sum = 0.0_f64;
        let mut any = false;
        for rc in &self.rna {
            if let Some(d) = rc.effective_active_depth() {
                sum += d as f64;
                any = true;
            }
        }
        if any {
            Some(sum as f32)
        } else {
            None
        }
    }

    /// Logarithmic depth deficit `ln(LOW_DEPTH_REF / cohort_depth).max(0.0)`:
    /// strictly `0.0` at normal/deep cohorts (`>= 1.50` bp/bp) and in synthetic tests without
    /// `active_chrom_bp`, rising smoothly as `ln(1.50 / d)` for shallow/downsampled cohorts.
    #[inline]
    pub fn low_depth_deficit(&self) -> f32 {
        match self.effective_cohort_depth() {
            Some(d) if d.is_finite() && d < Self::LOW_DEPTH_REF_BP_PER_BP => {
                (Self::LOW_DEPTH_REF_BP_PER_BP / d.max(0.01)).ln().max(0.0)
            }
            _ => 0.0,
        }
    }

    /// Smooth normalized low-depth weight in `[0.0, 1.0]` (`0.0` at `>= 1.50` bp/bp,
    /// saturating smoothly at `1.0` near `0.05` bp/bp ~ 1–2% depth).
    #[inline]
    pub fn low_depth_alpha(&self) -> f32 {
        let deficit = self.low_depth_deficit();
        if deficit <= 0.0 {
            return 0.0;
        }
        // ln(1.50 / 0.05) = ln(30) ≈ 3.4012
        (deficit / 30.0_f32.ln()).clamp(0.0, 1.0)
    }

    /// Returns true iff at least one RNA sample `s` with expression > 2 * mu_bg_s
    /// at the locus has a matched nascent track `m` with locus signal > noise_floor_m
    /// (or when N == 0, if any nascent track has signal > noise_floor_m).
    pub fn has_nascent_locus(&self, rna_locus_cov: &[f32], nasc_locus_signal: &[f32]) -> bool {
        if self.nascent.is_empty() {
            return false;
        }
        if self.rna.is_empty() {
            return self
                .nascent
                .iter()
                .enumerate()
                .any(|(m, nc)| nasc_locus_signal.get(m).copied().unwrap_or(0.0) > nc.noise_floor);
        }
        for (s, rc) in self.rna.iter().enumerate() {
            let cov = rna_locus_cov.get(s).copied().unwrap_or(0.0);
            if cov > 2.0 * rc.mu_bg {
                for (m, nc) in self.nascent.iter().enumerate() {
                    if self.affinity.is_matched(s, m)
                        && nasc_locus_signal.get(m).copied().unwrap_or(0.0) > nc.noise_floor
                    {
                        return true;
                    }
                }
            }
        }
        false
    }
}

// ---------------------------------------------------------------------------
// Streaming Tile Sketches & Cross-Tile Merging Contracts
// ---------------------------------------------------------------------------

/// Verified per-sample heterozygous SNV site inside a 2 Mb tile (populated only with `-f` FASTA).
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
)]
pub struct TileSnvSite {
    pub pos: u32,
    /// 0=A, 1=C, 2=G, 3=T
    pub ref_base: u8,
    /// 0=A, 1=C, 2=G, 3=T
    pub alt_base: u8,
    pub ref_cnt: u32,
    pub alt_cnt: u32,
}

/// Direct read/mate link between a verified het SNV and a splice junction in `SampleTileSketch.junctions`.
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
)]
pub struct TileSnvJuncLink {
    pub snv_pos: u32,
    pub junc_idx: u32,
    pub ref_cnt: u32,
    pub alt_cnt: u32,
}

/// Direct read/mate co-occurrence between two verified het SNVs `(pos1 < pos2)` for haplotype chaining.
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
)]
pub struct TileSnvPairLink {
    pub pos1: u32,
    pub pos2: u32,
    pub c00: u32,
    pub c01: u32,
    pub c10: u32,
    pub c11: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SampleTileSketch {
    /// 4 orientation-raw RLE coverage intervals `[start, end, depth)` indexed by `RawOrient as usize`.
    pub cov_rle: [Vec<(u32, u32, f32)>; 4],
    /// 10-bp quantized, 20-bp end-trimmed proper-pair unspliced fragment-span RLE per `RawOrient`.
    #[serde(default)]
    pub frag_span_rle: [Vec<(u32, u32, f32)>; 4],
    /// Sparse aggregated 3' trailing poly(A) soft-clip positions (`>= 6 bp, >= 80% A`) for `+` strand.
    #[serde(default)]
    pub polya_clips_plus: Vec<(u32, RawOrient, f32)>,
    /// Sparse aggregated 5' leading poly(T) soft-clip positions (`>= 6 bp, >= 80% T`) for `-` strand.
    #[serde(default)]
    pub polya_clips_minus: Vec<(u32, RawOrient, f32)>,
    /// Aggregated sorted 5'-end read counts `(pos, raw_orient, count)`.
    pub starts_5p: Vec<(u32, RawOrient, f32)>,
    /// Aggregated sorted 3'-end read counts `(pos, raw_orient, count)`.
    pub ends_3p: Vec<(u32, RawOrient, f32)>,
    /// Deterministically sorted raw splice junctions.
    pub junctions: Vec<(RawJunctionKey, JunctionStats)>,
    /// Phased multi-junction / mate-pair subpaths: `(junction_indices_in_tile, count)`.
    pub phased_subpaths: Vec<(SmallVec<[u32; 4]>, u32)>,
    /// Verified heterozygous SNV sites in this tile (empty when `-f` FASTA is omitted).
    #[serde(default)]
    pub snv_sites: Vec<TileSnvSite>,
    /// Verified `(het_snv, junction_idx)` allele counts (empty when `-f` FASTA is omitted).
    #[serde(default)]
    pub snv_junc_links: Vec<TileSnvJuncLink>,
    /// Verified `(het_snv_1, het_snv_2)` haplotype co-occurrence counts (empty when `-f` FASTA is omitted).
    #[serde(default)]
    pub snv_pair_links: Vec<TileSnvPairLink>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct NascentTileSketch {
    /// 1-bp active islands for raw plus/minus 5', 3', and body signals.
    pub plus_5p_1bp: Vec<(u32, f32)>,
    pub minus_5p_1bp: Vec<(u32, f32)>,
    pub plus_3p_1bp: Vec<(u32, f32)>,
    pub minus_3p_1bp: Vec<(u32, f32)>,
    pub plus_body_1bp: Vec<(u32, f32)>,
    pub minus_body_1bp: Vec<(u32, f32)>,
    /// RLE-compressed active body islands `[start, end, depth)` used to avoid 1-bp tuple blowup.
    #[serde(default)]
    pub plus_body_rle: Vec<(u32, u32, f32)>,
    #[serde(default)]
    pub minus_body_rle: Vec<(u32, u32, f32)>,
    /// 10-bp background/summary bins `(bin_start, mean_or_sum_signal)`.
    pub plus_5p_10bp: Vec<(u32, f32)>,
    pub minus_5p_10bp: Vec<(u32, f32)>,
    pub plus_3p_10bp: Vec<(u32, f32)>,
    pub minus_3p_10bp: Vec<(u32, f32)>,
    pub plus_body_10bp: Vec<(u32, f32)>,
    pub minus_body_10bp: Vec<(u32, f32)>,
}

/// Collapsed full-length long-read isoform chain inside a tile/locus.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LongReadChain {
    pub start: u32,
    pub end: u32,
    pub strand: Strand,
    pub introns: SmallVec<[(u32, u32); 6]>,
    pub support: f32,
    pub polya_support: f32,
    pub five_prime_complete: f32,
    pub is_internal_priming_suspect: bool,
}

/// Per-tile long-read alignment sketch (PacBio HiFi / ONT cDNA / Direct RNA).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LongReadTileSketch {
    pub chains: Vec<LongReadChain>,
    pub junctions: Vec<(RawJunctionKey, JunctionStats)>,
    pub tss_ends: Vec<(u32, Strand, f32)>,
    pub tes_ends: Vec<(u32, Strand, f32)>,
    /// Verified poly(A)-soft-clipped 3' termini `(pos, strand, weight)` (strand-matched `>= 6 bp` poly(A)/(T) clip).
    #[serde(default)]
    pub polya_tes_ends: Vec<(u32, Strand, f32)>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TileSketch {
    pub chrom_id: usize,
    pub tile_idx: u32,
    pub start: u32,
    pub end: u32,
    pub rna_samples: Vec<SampleTileSketch>,
    pub nascent_samples: Vec<NascentTileSketch>,
    #[serde(default)]
    pub long_read_samples: Vec<LongReadTileSketch>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct CrossTileBridge {
    pub chrom_id: usize,
    pub boundary_pos: u32,
    pub has_spanning_junction: bool,
    pub has_boundary_cov: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TileGroup {
    pub chrom_id: usize,
    pub start: u32,
    pub end: u32,
    pub tile_indices: Vec<u32>,
    pub rna_samples: Vec<SampleTileSketch>,
    pub nascent_samples: Vec<NascentTileSketch>,
    #[serde(default)]
    pub long_read_samples: Vec<LongReadTileSketch>,
}

// ---------------------------------------------------------------------------
// BoundaryNet, Gene Splitter, & Nascent TU Contracts
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BoundaryStrandPreds {
    pub strand: Strand,
    pub start: u32,
    pub end: u32,
    pub bin_size: u32,
    pub p_tss_coarse: Vec<f32>,
    pub p_tes_coarse: Vec<f32>,
    pub p_ttz_coarse: Vec<f32>,
    pub p_split_coarse: Vec<f32>,
    pub state_probs_coarse: Vec<[f32; 4]>,
    pub refined_tss: Vec<(u32, f32)>,
    pub refined_tes: Vec<(u32, f32)>,
    pub refined_split: Vec<(u32, f32)>,
}

/// Joint two-strand NDR & Pol II kinetic state metadata for decoded nascent TUs.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct NdrTuMeta {
    pub ndr_center: Option<u32>,
    pub ndr_width: u32,
    pub is_paused_only: bool,
    pub ttz_start: Option<u32>,
    pub paired_arm_id: Option<String>,
    pub symmetry_score: f32,
}

/// Enhancer-promoter nascent regulatory link inferred from co-variation + distance decay.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EpRegulatoryLink {
    pub tu_gene_id: String,
    pub tu_transcript_id: String,
    pub tu_class: TuClass,
    pub target_gene_id: String,
    pub target_transcript_id: String,
    pub chrom_id: usize,
    pub tu_tss: u32,
    pub target_tss: u32,
    pub distance_bp: u32,
    pub corr: f32,
    pub activity_score: f32,
    pub n_samples: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NascentTu {
    pub chrom_id: usize,
    pub start: u32,
    pub end: u32,
    pub strand: Strand,
    pub tu_class: TuClass,
    pub nascent_rate: f32,
    pub pause_index: f32,
    pub ttz_end: Option<u32>,
    pub conf: f32,
    pub paired_gene_id: Option<String>,
    pub per_sample_rate: Vec<f32>,
    pub per_sample_prob: Vec<f32>,
    pub samples_active: usize,
    #[serde(default)]
    pub ndr_meta: Option<NdrTuMeta>,
}

impl Default for NascentTu {
    fn default() -> Self {
        Self {
            chrom_id: 0,
            start: 0,
            end: 0,
            strand: Strand::Plus,
            tu_class: TuClass::NascentTu,
            nascent_rate: 0.0,
            pause_index: 0.0,
            ttz_end: None,
            conf: 0.0,
            paired_gene_id: None,
            per_sample_rate: Vec::new(),
            per_sample_prob: Vec::new(),
            samples_active: 0,
            ndr_meta: None,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BoundaryOutput {
    pub plus: Option<BoundaryStrandPreds>,
    pub minus: Option<BoundaryStrandPreds>,
    pub nascent_tus: Vec<NascentTu>,
    pub split_points_plus: Vec<u32>,
    pub split_points_minus: Vec<u32>,
}

// ---------------------------------------------------------------------------
// Guide Annotation, Cohort Splice Graph, Flow, & Scorer Contracts
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GuideTranscript {
    pub chrom_id: usize,
    pub start: u32,
    pub end: u32,
    pub strand: Strand,
    pub reference_id: String,
    pub ref_gene_name: String,
    pub exons: Vec<(u32, u32)>,
    pub introns: Vec<(u32, u32)>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExonNode {
    pub id: usize,
    pub start: u32,
    pub end: u32,
    pub is_tss_candidate: bool,
    pub is_tes_candidate: bool,
    pub p_tss: f32,
    pub p_tes: f32,
    pub cov_per_sample: Vec<f32>,
    pub cov_cv_per_sample: Vec<f32>,
    pub adj_intron_cov_per_sample: Vec<f32>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EdgeKind {
    Contiguous,
    Splice,
    RetainedIntron,
    SourceToExon,
    ExonToSink,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GraphEdge {
    pub id: usize,
    pub from: usize,
    pub to: usize,
    pub kind: EdgeKind,
    pub cov_per_sample: Vec<f32>,
    pub eff_len: f32,
    pub overhang_entropy: f32,
    pub junc_canonical_logodds: f32,
    pub junc_active_sample_frac: f32,
    pub junc_support: f32,
    pub junc_phasing_ratio: f32,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PhasedSubpath {
    pub edge_seq: SmallVec<[usize; 6]>,
    pub counts_per_sample: Vec<f32>,
    /// True when paired-end mates span an unsequenced intervening exon/intron gap.
    #[serde(default)]
    pub is_gapped: bool,
    /// True when derived from a full-length long read (PacBio/ONT).
    #[serde(default)]
    pub is_long_read: bool,
    /// True when derived from heterozygous SNV cis-haplotype phasing (`-f` FASTA).
    #[serde(default)]
    pub is_snv_phased: bool,
    /// Intervening exonic/genomic span (bp) between first and last edge for fragment-spanning scaling.
    #[serde(default)]
    pub expected_span_bp: u32,
}

/// Statistically proven trans-haplotype incompatibility between two splice edges `(edge_a, edge_b)`
/// linked to opposite alleles of the same phased diploid SNV block in sample(s) `s`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SnvTransConflict {
    pub edge_a: usize,
    pub edge_b: usize,
    pub counts_per_sample: Vec<f32>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SpliceGraph {
    pub chrom_id: usize,
    pub start: u32,
    pub end: u32,
    pub strand: Strand,
    pub source_node: usize,
    pub sink_node: usize,
    pub exons: Vec<ExonNode>,
    pub edges: Vec<GraphEdge>,
    pub phased_subpaths: Vec<PhasedSubpath>,
    pub guide_transcripts: Vec<GuideTranscript>,
    pub has_nascent_locus: bool,
    pub locus_bg_per_sample: Vec<f32>,
    pub nascent_rate_locus: f32,
    pub pause_index_locus: f32,
    pub ttz_end_locus: Option<u32>,
    pub tss_pause_dist_locus: f32,
    /// Per-edge (len == edges.len()) x per-nascent-track resolved nascent signal for coupled kinetics.
    #[serde(default)]
    pub nascent_intron_rate_per_edge: Vec<Vec<f32>>,
    /// Per-exon-node isoform-specific nascent TSS pause signal.
    #[serde(default)]
    pub nascent_tss_pause_per_node: Vec<f32>,
    /// Per-exon-node isoform-specific downstream nascent TTZ cleavage drop score.
    #[serde(default)]
    pub nascent_ttz_drop_per_node: Vec<f32>,
    /// Snapped, nascent-filtered long-read chains overlapping this locus.
    #[serde(default)]
    pub long_read_chains: Vec<LongReadChain>,
    /// Per-locus trans-haplotype splice-edge incompatibilities inferred from heterozygous SNV blocks.
    #[serde(default)]
    pub snv_trans_conflicts: Vec<SnvTransConflict>,
    /// Per-exon-node x per-RNA-sample mean sense coverage in the 100 bp immediately upstream
    /// of each exon's biological 5' end (Stage 2 `g[44]` `cov_rise_steepness_5p`).
    #[serde(default)]
    pub exon_upstream_5p_cov: Vec<Vec<f32>>,
    /// Per-exon-node x per-RNA-sample mean sense coverage in the first `min(100, exon_len)` bp
    /// inside each exon's biological 5' end (Stage 2 `g[44]` `cov_rise_steepness_5p`).
    #[serde(default)]
    pub exon_first100_5p_cov: Vec<Vec<f32>>,
    /// Per-exon-node x per-RNA-sample strand-resolved 3' poly(A)/poly(T) soft-clip weight
    /// within `±15 bp` of each exon's biological 3' end (Stage 2 `g[42]` `polya_clip_density_3p`).
    #[serde(default)]
    pub exon_polya_clip_3p: Vec<Vec<f32>>,
    /// True strictly when this graph was constructed in standalone long-read mode (`n_rna == 0`)
    /// via `build_long_read_splice_graphs` (always `false` in short-read and hybrid modes).
    #[serde(default)]
    pub is_pure_long_read: bool,
    /// True strictly in standalone `--long -G` mode when at least one same-strand `-G` reference
    /// guide overlaps this locus (always `false` in de novo, unannotated novel genes such as
    /// `tusco_novel`, short-read, and hybrid modes).
    #[serde(default)]
    pub has_guide_locus_overlap: bool,
}

/// Isoform-resolved coupled nascent-mature kinetic metrics (Track C Pillar 1).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct IsoformKineticMetrics {
    pub synthesis_rate: f32,
    pub relative_half_life: f32,
    pub cotx_splicing_eff: f32,
    pub pause_release_ratio: f32,
    pub per_sample_synthesis: Vec<f32>,
    pub per_sample_half_life: Vec<f32>,
}

/// Mathematical safety & bubble identifiability certificate from Safe-NMF-Flow (Track C Pillar 2).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IdentifiabilityCert {
    pub identifiability_score: f32,
    pub safe_core_frac: f32,
    pub phased_bubbles: u16,
    pub total_bubbles: u16,
    pub solver_exact: bool,
    /// Number of bubbles certified via heterozygous SNV haplotype phasing.
    #[serde(default)]
    pub snv_phased_bubbles: u16,
    /// Cumulative SNV cis-haplotype support across bubble transitions along this path.
    #[serde(default)]
    pub snv_haplotype_support: f32,
}

impl Default for IdentifiabilityCert {
    fn default() -> Self {
        Self {
            identifiability_score: 1.0,
            safe_core_frac: 1.0,
            phased_bubbles: 0,
            total_bubbles: 0,
            solver_exact: false,
            snv_phased_bubbles: 0,
            snv_haplotype_support: 0.0,
        }
    }
}

mod serde_path_global {
    use super::PATH_GLOBAL_DIM;
    use serde::de::{self, SeqAccess, Visitor};
    use serde::ser::SerializeTuple;
    use serde::{Deserializer, Serializer};
    use std::fmt;

    pub fn serialize<S>(arr: &[f32; PATH_GLOBAL_DIM], serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut tup = serializer.serialize_tuple(PATH_GLOBAL_DIM)?;
        for elem in arr {
            tup.serialize_element(elem)?;
        }
        tup.end()
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<[f32; PATH_GLOBAL_DIM], D::Error>
    where
        D: Deserializer<'de>,
    {
        struct ArrVisitor;

        impl<'de> Visitor<'de> for ArrVisitor {
            type Value = [f32; PATH_GLOBAL_DIM];

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "an array of {PATH_GLOBAL_DIM} f32 values")
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let mut arr = [0.0_f32; PATH_GLOBAL_DIM];
                for (i, slot) in arr.iter_mut().enumerate() {
                    *slot = seq
                        .next_element()?
                        .ok_or_else(|| de::Error::invalid_length(i, &self))?;
                }
                Ok(arr)
            }
        }

        deserializer.deserialize_tuple(PATH_GLOBAL_DIM, ArrVisitor)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CandidateTranscript {
    pub chrom_id: usize,
    pub start: u32,
    pub end: u32,
    pub strand: Strand,
    pub exons: Vec<(u32, u32)>,
    pub introns: Vec<(u32, u32)>,
    pub weights_per_sample: Vec<f32>,
    pub present_prob_per_sample: Vec<f32>,
    pub samples_active: usize,
    pub delta_mdl_on_removal: f32,
    pub p_tss: f32,
    pub p_tes: f32,
    pub alt_tss: Vec<u32>,
    pub alt_tes: Vec<u32>,
    pub is_guide_seeded: bool,
    pub reference_id: Option<String>,
    pub ref_gene_name: Option<String>,
    pub nascent_matched: bool,
    pub nascent_rate: f32,
    pub pause_index: f32,
    pub ttz_end: Option<u32>,
    pub tss_support: TssSupport,
    pub nascent_tss: Option<u32>,
    pub token_features: Vec<[f32; PATH_TOKEN_DIM]>,
    #[serde(with = "serde_path_global")]
    pub global_features: [f32; PATH_GLOBAL_DIM],
    pub locus_bg_ratio: f32,
    pub cov_mean: f32,
    pub fpkm: f32,
    pub tpm_mean: f32,
    pub tpm_per_sample: Vec<f32>,
    #[serde(default)]
    pub kinetics: Option<IsoformKineticMetrics>,
    #[serde(default)]
    pub identifiability: IdentifiabilityCert,
    #[serde(default)]
    pub long_read_support: f32,
    /// Per-long-read-sample full-length chain support (populated only in multi-sample
    /// standalone `--long` cohorts where `n_long > 1` so locus-depth calibration preserves
    /// 1-of-N cell-type-specific isoforms).
    #[serde(default)]
    pub lr_support_per_sample: Vec<f32>,
    /// Per-long-read-sample total locus read support (including partial/5'-truncated chains
    /// overlapping the locus; populated only when `n_rna == 0 && n_long > 1`).
    #[serde(default)]
    pub lr_locus_depth_per_sample: Vec<f32>,
    /// True strictly in standalone `--long -G` mode when the source locus overlapped at least
    /// one same-strand `-G` guide transcript (`false` for wholly unannotated novel genes such
    /// as `tusco_novel`, all de novo runs, and all short-read/hybrid runs).
    #[serde(default)]
    pub overlaps_guide_locus: bool,
}

impl Default for CandidateTranscript {
    fn default() -> Self {
        Self {
            chrom_id: 0,
            start: 0,
            end: 0,
            strand: Strand::Plus,
            exons: Vec::new(),
            introns: Vec::new(),
            weights_per_sample: Vec::new(),
            present_prob_per_sample: Vec::new(),
            samples_active: 0,
            delta_mdl_on_removal: 0.0,
            p_tss: 0.0,
            p_tes: 0.0,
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
            cov_mean: 0.0,
            fpkm: 0.0,
            tpm_mean: 0.0,
            tpm_per_sample: Vec::new(),
            kinetics: None,
            identifiability: IdentifiabilityCert::default(),
            long_read_support: 0.0,
            lr_support_per_sample: Vec::new(),
            lr_locus_depth_per_sample: Vec::new(),
            overlaps_guide_locus: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScoredTranscript {
    pub candidate: CandidateTranscript,
    pub raw_logit: f32,
    pub adj_logit: f32,
    pub conf: f32,
    pub passed_cutoff: bool,
    pub gene_id: String,
    pub transcript_id: String,
}

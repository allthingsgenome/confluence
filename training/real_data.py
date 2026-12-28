"""Real BAM / BigWig / FASTA / GTF calibration and feature extraction for training shards.

Strictly excludes TEST_CHROMS (chr1, chr10, chrX) and EXCLUDED_CELL_LINES (GM12878, HepG2).
Mirrors src/calibrate/{rna,nascent}.rs, src/sketch/nascent.rs, src/boundary/features.rs,
and src/score/features.rs for real ENCODE RNA-seq + PRO-seq / GRO-seq cohorts.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from training.features import (
    COARSE_BIN_SIZE,
    FINE_HALF_WINDOW,
    FINE_WINDOW_LEN,
    PATH_DEPTH_NORM_DIM,
    PATH_GLOBAL_BASE_DIM,
    PATH_GLOBAL_DIM,
    PATH_GLOBAL_EXTENDED_DIM,
    PATH_GLOBAL_LOCUS_DIM,
    PATH_TOKEN_DIM,
    TRAIN_CHROMS,
    VAL_CHROMS,
    assert_allowed_cell_line as _features_assert_allowed_cell_line,
    assert_not_test_chrom as _features_assert_not_test_chrom,
    classify_chrom_split,
    compute_depth_normalized_features,
    extract_boundary_coarse_features,
    extract_boundary_fine_features,
    extract_path_scorer_features,
    fasta_pas_vs_atract_contrast,
    normalize_chrom_name,
    partition_loci_sweepline,
    populate_locus_relative_features,
)

COARSE_TSS_TES_SIGMA_BINS = 0.85
FINE_TSS_TES_SIGMA_BP = 3.0
BOUNDARY_FINE_WINDOWS_CAP = 6
TOTAL_RNA_PRE_MRNA_MIN = 0.08
DOWNSAMPLE_FRACS: Tuple[float, ...] = (0.01, 0.02, 0.05, 0.10, 0.25)
DEFAULT_DOWNSAMPLE_SEED = 42

_EXTRA_HELDOUT_TOKENS = frozenset(
    {
        "gm12878",
        "hepg2",
        "brain_cortex",
        "frontal_cortex",
        "heart",
        "liver",
        "mcf-7",
        "imr-90",
        "h1-hesc",
        "sk-n-sh",
        "mouse_mesc",
        "drosophila_s2",
    }
)


def assert_not_test_chrom(chrom: str, context: str = "shard") -> str:
    """Anti-leakage guard raising ValueError on test chroms (chr1, chr10, chrX) or excluded species."""
    try:
        return _features_assert_not_test_chrom(chrom, context=context)
    except AssertionError as exc:
        raise ValueError(str(exc)) from exc


def assert_allowed_cell_line(cell_line: Optional[str], context: str = "train/val") -> None:
    """Anti-leakage guard raising ValueError on held-out cell lines, tissues, or species."""
    if not cell_line:
        return
    try:
        _features_assert_allowed_cell_line(cell_line, context=context)
    except AssertionError as exc:
        raise ValueError(str(exc)) from exc
    low = cell_line.strip().lower()
    norm_path = low.replace("\\", "/")
    if "bench/data/depth_downsampling" in norm_path:
        raise ValueError(
            f"ANTI-LEAKAGE VIOLATION: refused held-out benchmark path '{cell_line}' in {context}"
        )
    for tok in _EXTRA_HELDOUT_TOKENS:
        if tok in low:
            raise ValueError(
                f"ANTI-LEAKAGE VIOLATION: excluded cell line/tissue '{tok}' ('{cell_line}') in {context}"
            )


def deterministic_keep_qname(
    qname: Optional[str],
    frac: float,
    seed: int = DEFAULT_DOWNSAMPLE_SEED,
) -> bool:
    """Deterministic, paired-end-safe, strictly nested read-name subsampling filter.

    R1 and R2 mates share the same QNAME so pairs are always kept or dropped together,
    and for any `0 < f1 < f2 <= 1` the kept read sets satisfy `S(f1) ⊆ S(f2)`.
    """
    if frac >= 1.0:
        return True
    if frac <= 0.0 or not qname:
        return False
    digest = hashlib.blake2b(f"{int(seed)}:{qname}".encode("utf-8"), digest_size=8).digest()
    u = int.from_bytes(digest, "little") / float(1 << 64)
    return u < float(frac)


def format_downsample_tag(frac: float) -> str:
    """Format a downsampling fraction like `0.05 -> '5pct'` or `0.025 -> '2p5pct'`."""
    pct = float(frac) * 100.0
    if abs(pct - round(pct)) < 1e-6:
        return f"{int(round(pct))}pct"
    s = f"{pct:.4f}".rstrip("0").rstrip(".")
    return f"{s.replace('.', 'p')}pct"


def parse_downsample_fracs(raw: Optional[Sequence[float] | str]) -> List[float]:
    """Parse and validate a list/CSV of read-downsampling fractions in `(0.0, 1.0)`."""
    if raw is None:
        return []
    items: List[str | float]
    if isinstance(raw, str):
        items = [tok.strip() for tok in raw.split(",") if tok.strip()]
    else:
        items = list(raw)
    out: List[float] = []
    seen: set[int] = set()
    for item in items:
        val = float(item)
        if not math.isfinite(val) or val <= 0.0 or val >= 1.0:
            raise ValueError(
                f"Downsample fraction must be strictly in (0, 1), got {item!r}"
            )
        key = int(round(val * 1_000_000))
        if key not in seen:
            seen.add(key)
            out.append(val)
    out.sort()
    return out


def scale_rna_calib_for_downsample(calib: Dict[str, Any], frac: float) -> Dict[str, Any]:
    """Scale Pass-1 RNA calibration linearly for an in-memory downsampling fraction `frac`."""
    f = max(1e-4, min(1.0, float(frac)))
    scaled = dict(calib)
    scaled["norm_factor"] = max(1.0, float(calib.get("norm_factor", 10.0)) * f)
    scaled["mu_bg"] = max(1e-5, float(calib.get("mu_bg", 0.05)) * f)
    if "mapped_bp" in calib:
        scaled["mapped_bp"] = max(0.0, float(calib.get("mapped_bp", 0.0)) * f)
    # active_chrom_bp is a genomic reference span invariant to read downsampling.
    if "active_chrom_bp" in calib:
        scaled["active_chrom_bp"] = max(0.0, float(calib.get("active_chrom_bp", 0.0)))
    return scaled


def downsample_bam_train_val(
    src_bam: str | Path,
    dst_bam: str | Path,
    frac: float,
    *,
    seed: int = DEFAULT_DOWNSAMPLE_SEED,
    allowed_chroms: Optional[Iterable[str]] = None,
    force: bool = False,
) -> Path:
    """Create a deterministic, paired-end-safe, anti-leakage downsampled BAM (+ `.bai`).

    Strictly refuses held-out cell lines/paths and strips all contigs outside
    `allowed_chroms` (defaults to `TRAIN_CHROMS | VAL_CHROMS`, asserting zero `TEST_CHROMS`).
    """
    import pysam

    src = Path(src_bam)
    dst = Path(dst_bam)
    assert_allowed_cell_line(str(src), "downsample_bam_train_val:src")
    if not math.isfinite(frac) or frac <= 0.0 or frac > 1.0:
        raise ValueError(f"downsample_bam_train_val frac must be in (0, 1], got {frac!r}")

    chrom_pool = (
        TRAIN_CHROMS | VAL_CHROMS
        if allowed_chroms is None
        else frozenset(normalize_chrom_name(str(c)) for c in allowed_chroms)
    )
    for ch in chrom_pool:
        assert_not_test_chrom(ch, "downsample_bam_train_val:allowed_chroms")

    bai = Path(f"{dst}.bai")
    if dst.exists() and bai.exists() and not force:
        with pysam.AlignmentFile(str(dst), "rb") as chk:
            for st in chk.get_index_statistics():
                if st.mapped > 0:
                    assert_not_test_chrom(st.contig, "downsample_bam_train_val:cached")
        return dst

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_bam = dst.with_suffix(".tmp.bam")
    with pysam.AlignmentFile(str(src), "rb") as fin:
        selected_refs: List[str] = []
        for ref in fin.references:
            norm_ref = normalize_chrom_name(ref)
            if norm_ref in chrom_pool:
                assert_not_test_chrom(norm_ref, "downsample_bam_train_val:ref")
                selected_refs.append(ref)
        with pysam.AlignmentFile(str(tmp_bam), "wb", header=fin.header) as fout:
            for ref in selected_refs:
                for read in fin.fetch(ref):
                    if deterministic_keep_qname(read.query_name, frac, seed):
                        fout.write(read)
    tmp_bam.replace(dst)
    pysam.index(str(dst))
    return dst


def expand_downsampled_cohorts(
    cohorts: Sequence[Dict[str, Any]],
    *,
    downsample_fracs: Optional[Sequence[float] | str] = None,
    downsample_seed: int = DEFAULT_DOWNSAMPLE_SEED,
    downsample_cache_dir: Optional[Path | str] = None,
    confluence_bin: Optional[Path | str] = None,
    threads: int = 4,
) -> List[Dict[str, Any]]:
    """Expand train/val cohorts with deterministic 1%-25% read-downsampled copies.

    Enforces strict anti-leakage on all input cohorts and generated BAMs/GTFs.
    Supports:
      1. Pre-generated `downsampled_candidates_gtf` / `downsampled_rust_calib_json` dicts
         keyed by tag (`'5pct'`) or float string (`'0.05'`).
      2. On-demand materialization via `downsample_bam_train_val` + `confluence --dump-calib
         --write-candidates` when both `downsample_cache_dir` and `confluence_bin` are set.
      3. Zero-disk in-memory read-level downsampling inside `extract_real_boundary_samples`
         and `extract_real_scorer_samples` when no downsampled BAM/GTF is materialized.
    """
    global_fracs = parse_downsample_fracs(downsample_fracs)
    cache_root = Path(downsample_cache_dir) if downsample_cache_dir is not None else None
    conf_bin = Path(confluence_bin) if confluence_bin is not None else None

    expanded: List[Dict[str, Any]] = []
    for raw_cohort in cohorts:
        _validate_cohort_anti_leakage(raw_cohort, context="expand_downsampled_cohorts")
        expanded.append(dict(raw_cohort))

        cohort_fracs = (
            parse_downsample_fracs(raw_cohort.get("downsample_fracs"))
            if raw_cohort.get("downsample_fracs") is not None
            else global_fracs
        )
        if not cohort_fracs:
            continue

        rna_bams = [Path(p) for p in raw_cohort.get("rna_bams") or []]
        if not rna_bams:
            continue

        seed = int(raw_cohort.get("downsample_seed", downsample_seed))
        base_group = str(raw_cohort.get("group") or raw_cohort.get("cell_line") or "cohort")
        ds_cands_map = dict(raw_cohort.get("downsampled_candidates_gtf") or {})
        ds_calib_map = dict(raw_cohort.get("downsampled_rust_calib_json") or {})
        c_cache_dir = (
            Path(raw_cohort["downsample_cache_dir"])
            if raw_cohort.get("downsample_cache_dir")
            else cache_root
        )
        c_conf_bin = (
            Path(raw_cohort["confluence_bin"])
            if raw_cohort.get("confluence_bin")
            else conf_bin
        )

        for frac in cohort_fracs:
            tag = format_downsample_tag(frac)
            ds_cohort = dict(raw_cohort)
            ds_cohort["group"] = f"{base_group}_ds{tag}"
            ds_cohort["downsample_frac"] = float(frac)
            ds_cohort["downsample_seed"] = seed
            ds_cohort["downsample_fracs"] = None
            ds_cohort["expand_total_rna"] = False

            pre_cand = ds_cands_map.get(tag) or ds_cands_map.get(str(frac))
            pre_calib = ds_calib_map.get(tag) or ds_calib_map.get(str(frac))

            if pre_cand:
                assert_allowed_cell_line(str(pre_cand), f"expand_downsampled_cohorts:{tag}")
                ds_cohort["candidates_gtf"] = str(pre_cand)
                ds_cohort["already_downsampled_bams"] = True
                if pre_calib:
                    assert_allowed_cell_line(str(pre_calib), f"expand_downsampled_cohorts:{tag}")
                    ds_cohort["rust_calib_json"] = str(pre_calib)
            elif c_cache_dir is not None and c_conf_bin is not None:
                ds_dir = c_cache_dir / f"{base_group}_seed{seed}_{tag}"
                ds_dir.mkdir(parents=True, exist_ok=True)
                ds_bams: List[Path] = []
                for bi, bpath in enumerate(rna_bams):
                    out_bam = ds_dir / f"rna_{bi:02d}_{bpath.stem}_{tag}.bam"
                    ds_bams.append(
                        downsample_bam_train_val(bpath, out_bam, frac, seed=seed)
                    )
                ds_cohort["rna_bams"] = [str(p) for p in ds_bams]
                ds_cohort["already_downsampled_bams"] = True
                ds_cohort.pop("rna_calibs", None)

                cands_out = ds_dir / f"candidates_{tag}.gtf"
                calib_out = ds_dir / f"calib_{tag}.json"
                out_prefix = ds_dir / f"assembled_{tag}"
                base_cmd: List[str] = [str(c_conf_bin)]
                for db in ds_bams:
                    base_cmd.extend(["--rna", str(db)])
                for nb in raw_cohort.get("nascent_bams") or []:
                    nb_p = nb["path"] if isinstance(nb, dict) else nb
                    if nb_p:
                        base_cmd.extend(["--nascent", str(nb_p)])
                if raw_cohort.get("fasta"):
                    base_cmd.extend(["-f", str(raw_cohort["fasta"])])
                base_cmd.extend(["-t", str(max(1, int(threads)))])
                if not calib_out.exists():
                    subprocess.run(
                        base_cmd + ["--dump-calib", str(calib_out), "-o", str(out_prefix)],
                        check=True,
                    )
                if not cands_out.exists():
                    subprocess.run(
                        base_cmd
                        + ["--write-candidates", str(cands_out), "-o", str(out_prefix)],
                        check=True,
                    )
                ds_cohort["candidates_gtf"] = str(cands_out)
                ds_cohort["rust_calib_json"] = str(calib_out)
            else:
                ds_cohort["already_downsampled_bams"] = False

            expanded.append(ds_cohort)

    return expanded


def _validate_cohort_anti_leakage(
    cohort: Dict[str, Any],
    *,
    tx_by_chrom: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    rna_bams: Sequence[Path | str] = (),
    nasc_sources: Sequence[Dict[str, Any]] = (),
    context: str = "real_data",
) -> None:
    for key in ("cell_line", "group", "name", "cohort", "id"):
        val = cohort.get(key)
        if val is not None:
            assert_allowed_cell_line(str(val), f"{context}:{key}")
    for key in ("truth_gtf", "candidates_gtf", "rust_calib_json", "procap_bed", "polyasite_bed", "fasta"):
        val = cohort.get(key)
        if val:
            assert_allowed_cell_line(str(val), f"{context}:{key}")
    for bp in list(rna_bams) + list(cohort.get("rna_bams") or []):
        assert_allowed_cell_line(str(bp), f"{context}:rna_bam")
    for src in list(nasc_sources) + list(cohort.get("nascent_bams") or []):
        if isinstance(src, dict):
            for k in ("path", "plus", "minus"):
                if src.get(k):
                    assert_allowed_cell_line(str(src[k]), f"{context}:nascent_{k}")
        elif src:
            assert_allowed_cell_line(str(src), f"{context}:nascent")
    for ch in cohort.get("chroms") or ():
        assert_not_test_chrom(str(ch), f"{context}:cohort_chroms")
    if tx_by_chrom is not None:
        for ch in tx_by_chrom.keys():
            assert_not_test_chrom(str(ch), f"{context}:tx_by_chrom")


_STRAND_MODE_MAP = {
    "rf": "rf",
    "fr": "fr",
    "unstranded": "unstranded",
}

_NASC_POLARITY_MAP = {
    "sense": "sense",
    "antisenser1": "antisense_r1",
    "antisense_r1": "antisense_r1",
    "pairedtrack": "paired_track",
    "paired_track": "paired_track",
}

_NASC_RESOLUTION_MAP = {
    "singlent3prime": "single_nt",
    "single_nt": "single_nt",
    "fragmentbody": "fragment_body",
    "fragment_body": "fragment_body",
}


def load_rust_calibration_json(json_path: str | Path) -> Dict[str, Any]:
    """Parse `confluence --dump-calib <json>` output into Python calibration dicts."""
    p = Path(json_path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in Rust calibration file {p}")

    rna_out: List[Dict[str, Any]] = []
    for idx, rc in enumerate(raw.get("rna") or []):
        norm_f = float(rc["norm_factor"])
        mu_bg = float(rc["mu_bg"])
        pre_r = float(rc.get("pre_mrna_ratio", 0.02))
        if not (math.isfinite(norm_f) and math.isfinite(mu_bg) and math.isfinite(pre_r)):
            raise ValueError(f"Non-finite RNA calibration value in {p} at index {idx}")
        sm_raw = str(rc.get("strand_mode", "Rf")).strip().lower()
        rna_out.append(
            {
                "sample_name": str(rc.get("sample_name", "")),
                "strand_mode": _STRAND_MODE_MAP.get(sm_raw, "rf"),
                "norm_factor": norm_f,
                "mu_bg": mu_bg,
                "pre_mrna_ratio": pre_r,
                "alpha_bg": float(rc.get("alpha_bg", 1.0)),
                "is_paired_end": bool(rc.get("is_paired_end", False)),
                "insert_median": float(rc.get("insert_median", 200.0)),
                "insert_mad": float(rc.get("insert_mad", 50.0)),
                "insert_p99": float(rc.get("insert_p99", 400.0)),
                "mapped_bp": float(rc.get("mapped_bp", 0.0)),
                "active_chrom_bp": float(rc.get("active_chrom_bp", 0.0)),
            }
        )

    nasc_out: List[Dict[str, Any]] = []
    for idx, nc in enumerate(raw.get("nascent") or []):
        uq = float(nc["active_uq_norm"])
        nf = float(nc["noise_floor"])
        if not (math.isfinite(uq) and math.isfinite(nf)):
            raise ValueError(f"Non-finite nascent calibration value in {p} at index {idx}")
        pol_key = str(nc.get("polarity", "Sense")).strip().lower()
        res_key = str(nc.get("resolution", "FragmentBody")).strip().lower()
        nasc_out.append(
            {
                "sample_name": str(nc.get("sample_name", "")),
                "polarity": _NASC_POLARITY_MAP.get(pol_key, "sense"),
                "resolution": _NASC_RESOLUTION_MAP.get(res_key, "fragment_body"),
                "active_uq_norm": uq,
                "noise_floor": nf,
                "total_signal": float(nc.get("total_signal", 0.0)),
            }
        )

    return {
        "rna": rna_out,
        "nascent": nasc_out,
        "affinity": raw.get("affinity", {}),
    }


def _match_calib_entry(
    entries: Sequence[Dict[str, Any]],
    target_path: Path,
    used_indices: set[int],
) -> Optional[Dict[str, Any]]:
    stem = target_path.stem
    name = target_path.name
    for idx, ent in enumerate(entries):
        if idx in used_indices:
            continue
        sn = str(ent.get("sample_name", ""))
        if sn and (sn == name or sn == stem or stem in sn or sn in stem):
            used_indices.add(idx)
            return ent
    return None


def resolve_calibs_from_rust_json(
    rust_calib_json: str | Path,
    rna_bams: Sequence[Path],
    nasc_sources: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Match Rust `--dump-calib` RNA & nascent entries onto `rna_bams` and `nasc_sources`."""
    parsed = load_rust_calibration_json(rust_calib_json)
    rust_rna = parsed["rna"]
    rust_nasc = parsed["nascent"]

    resolved_rna: List[Dict[str, Any]] = []
    if len(rna_bams) == 0:
        resolved_rna = list(rust_rna)
    elif len(rust_rna) == len(rna_bams):
        resolved_rna = [dict(c) for c in rust_rna]
    else:
        used: set[int] = set()
        for bpath in rna_bams:
            ent = _match_calib_entry(rust_rna, Path(bpath), used)
            if ent is None:
                raise ValueError(
                    f"Could not match RNA BAM '{bpath}' to entries in Rust calibration JSON {rust_calib_json}"
                )
            resolved_rna.append(dict(ent))

    resolved_nasc: List[Dict[str, Any]] = []
    if len(nasc_sources) == 0:
        resolved_nasc = []
    elif len(rust_nasc) == len(nasc_sources):
        for src, nc in zip(nasc_sources, rust_nasc):
            merged = dict(src)
            merged.update(
                {
                    "polarity": nc["polarity"],
                    "resolution": nc["resolution"],
                    "active_uq_norm": nc["active_uq_norm"],
                    "noise_floor": nc["noise_floor"],
                }
            )
            resolved_nasc.append(merged)
    else:
        used_n: set[int] = set()
        for src in nasc_sources:
            p_str = str(src.get("path") or src.get("plus") or "")
            ent = _match_calib_entry(rust_nasc, Path(p_str), used_n) if p_str else None
            if ent is None:
                raise ValueError(
                    f"Could not match nascent source '{p_str}' to entries in Rust calibration JSON {rust_calib_json}"
                )
            merged = dict(src)
            merged.update(
                {
                    "polarity": ent["polarity"],
                    "resolution": ent["resolution"],
                    "active_uq_norm": ent["active_uq_norm"],
                    "noise_floor": ent["noise_floor"],
                }
            )
            resolved_nasc.append(merged)

    return resolved_rna, resolved_nasc


def is_total_rna_sample(bam_path: Path | str, calib: Optional[Dict[str, Any]] = None) -> bool:
    """Return True if sample is rRNA-depleted total-RNA via pre_mrna_ratio or path naming."""
    if calib is not None and float(calib.get("pre_mrna_ratio", 0.0)) >= TOTAL_RNA_PRE_MRNA_MIN:
        return True
    p_low = str(bam_path).lower()
    return ("rna_total" in p_low) or ("total_rna" in p_low)


def expand_boundary_total_rna_groups(cohorts: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Expand mixed cohorts (A549, HCT116, K562, testis, etc.) with pure `rna_total` groups.

    Ensures pure total-RNA windows are explicitly trained alongside mixed polyA+/total cohorts
    while strictly enforcing anti-leakage checks.
    """
    expanded: List[Dict[str, Any]] = []
    for cohort in cohorts:
        _validate_cohort_anti_leakage(cohort, context="expand_boundary_total_rna_groups")
        expanded.append(dict(cohort))
        rna_bams = list(cohort.get("rna_bams") or [])
        rna_calibs = list(cohort.get("rna_calibs") or [])
        if not rna_bams:
            continue
        total_indices = [
            i
            for i, bp in enumerate(rna_bams)
            if is_total_rna_sample(bp, rna_calibs[i] if i < len(rna_calibs) else None)
        ]
        if total_indices and len(total_indices) < len(rna_bams):
            pure = dict(cohort)
            pure["rna_bams"] = [rna_bams[i] for i in total_indices]
            if rna_calibs:
                pure["rna_calibs"] = [rna_calibs[i] for i in total_indices]
            pure["pure_total_rna"] = True
            base_group = str(cohort.get("group") or cohort.get("cell_line") or "cohort")
            pure["group"] = f"{base_group}_pure_rna_total"
            expanded.append(pure)
    return expanded


# ---------------------------------------------------------------------------
# Persistent BAM / BigWig Handle Cache & FASTA Provider
# ---------------------------------------------------------------------------


class HandleCache:
    """Caches opened pysam.AlignmentFile and pyBigWig handles across loci/candidates."""

    def __init__(self) -> None:
        self._bams: Dict[str, Any] = {}
        self._bws: Dict[str, Any] = {}

    def get_bam(self, path: str | Path) -> Any:
        key = str(path)
        sam = self._bams.get(key)
        if sam is None:
            import pysam

            sam = pysam.AlignmentFile(key, "rb")
            self._bams[key] = sam
        return sam

    def get_bw(self, path: str | Path) -> Any:
        key = str(path)
        bw = self._bws.get(key)
        if bw is None:
            import pyBigWig

            bw = pyBigWig.open(key)
            self._bws[key] = bw
        return bw

    def close(self) -> None:
        for sam in self._bams.values():
            try:
                sam.close()
            except Exception:
                pass
        self._bams.clear()
        for bw in self._bws.values():
            try:
                bw.close()
            except Exception:
                pass
        self._bws.clear()

    def __enter__(self) -> "HandleCache":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()


class FastaProvider:
    """Thread-safe / lazy pysam FastaFile wrapper returning uppercase sequences."""

    def __init__(self, fasta_path: Path) -> None:
        import pysam

        self.path = Path(fasta_path)
        self._fa = pysam.FastaFile(str(self.path))
        self._refs = set(self._fa.references)

    def _resolve_ref(self, chrom: str) -> Optional[str]:
        if chrom in self._refs:
            return chrom
        alt = chrom.removeprefix("chr") if chrom.startswith("chr") else f"chr{chrom}"
        return alt if alt in self._refs else None

    def __call__(self, chrom: str, start: int, end: int) -> str:
        if end <= start or start < 0:
            return ""
        ref = self._resolve_ref(chrom)
        if ref is None:
            return ""
        ref_len = self._fa.get_reference_length(ref)
        s = max(0, start)
        e = min(ref_len, end)
        if e <= s:
            return ""
        return self._fa.fetch(ref, s, e).upper()

    def close(self) -> None:
        self._fa.close()


# ---------------------------------------------------------------------------
# GTF / BED Parsers (.gtf/.gtf.gz, .bed/.bed.gz)
# ---------------------------------------------------------------------------


def _open_text_auto(path: Path):
    if path.suffix == ".gz" or path.name.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def extract_gtf_attr(attrs: str, key: str) -> Optional[str]:
    needle = f'{key} "'
    idx = attrs.find(needle)
    if idx != -1:
        s = idx + len(needle)
        e = attrs.find('"', s)
        if e != -1:
            return attrs[s:e]
    needle2 = f"{key}="
    idx2 = attrs.find(needle2)
    if idx2 != -1:
        s = idx2 + len(needle2)
        e = attrs.find(";", s)
        return (attrs[s:e] if e != -1 else attrs[s:]).strip('"')
    return None


def parse_gtf_feat_comments(
    gtf_path: Path,
    *,
    allowed_tids: Optional[Iterable[str]] = None,
) -> Dict[str, Tuple[float, np.ndarray, np.ndarray]]:
    """Parse Rust `#!feat\\t<transcript_id>\\t<bg_ratio>\\t<g0,...,gK>\\t<t0_0,...,tN_11>` comments.

    Supports 36-dim and extended 48-dim vectors directly and pads narrower 22-dim or 29-dim
    vectors to 36-dim with default mechanistic identifiability slots (`g[29:32] = 1.0`).
    """
    allowed_set = set(allowed_tids) if allowed_tids is not None else None
    feats: Dict[str, Tuple[float, np.ndarray, np.ndarray]] = {}
    valid_shapes = (
        (PATH_GLOBAL_BASE_DIM,),
        (PATH_GLOBAL_LOCUS_DIM,),
        (PATH_GLOBAL_DIM,),
        (PATH_GLOBAL_EXTENDED_DIM,),
    )
    with _open_text_auto(gtf_path) as fh:
        for line in fh:
            if not line.startswith("#!feat\t"):
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 5:
                raise ValueError(f"Malformed #!feat line in {gtf_path}: expected >=5 tab columns, got {len(parts)}")
            tid = parts[1]
            if allowed_set is not None and tid not in allowed_set:
                continue
            bg_ratio = float(parts[2])
            if not math.isfinite(bg_ratio):
                raise ValueError(f"Non-finite bg_ratio in #!feat for {tid}: {parts[2]!r}")
            g_raw = np.fromstring(parts[3], sep=",", dtype=np.float32)
            if g_raw.shape not in valid_shapes or not np.all(np.isfinite(g_raw)):
                raise ValueError(
                    f"Malformed #!feat global vector for {tid}: expected finite len "
                    f"{PATH_GLOBAL_BASE_DIM}, {PATH_GLOBAL_LOCUS_DIM}, {PATH_GLOBAL_DIM}, "
                    f"or {PATH_GLOBAL_EXTENDED_DIM}, got {g_raw.shape}"
                )
            if g_raw.shape in ((PATH_GLOBAL_DIM,), (PATH_GLOBAL_EXTENDED_DIM,)):
                g = g_raw
            else:
                g = np.zeros(PATH_GLOBAL_DIM, dtype=np.float32)
                g[: g_raw.shape[0]] = g_raw
                g[PATH_GLOBAL_LOCUS_DIM : PATH_GLOBAL_LOCUS_DIM + 3] = 1.0
            t_flat = np.fromstring(parts[4], sep=",", dtype=np.float32)
            if t_flat.size < PATH_TOKEN_DIM or (t_flat.size % PATH_TOKEN_DIM) != 0 or not np.all(np.isfinite(t_flat)):
                raise ValueError(
                    f"Malformed #!feat token vector for {tid}: size {t_flat.size} invalid or non-finite"
                )
            tokens = t_flat.reshape(-1, PATH_TOKEN_DIM)
            feats[tid] = (bg_ratio, g, tokens)
    return feats


def parse_gtf_transcripts(
    gtf_path: Path,
    *,
    reject_test_chroms: bool = False,
    allowed_chroms: Optional[Iterable[str]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Parse GTF2 (.gtf or .gtf.gz) into per-chromosome transcript dicts (0-based half-open exons)."""
    allowed_set = set(allowed_chroms) if allowed_chroms is not None else None
    tx_map: Dict[Tuple[str, str, str], Dict[str, Any]] = {}

    with _open_text_auto(gtf_path) as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 9:
                continue
            chrom, _src, feat, start_s, end_s, _score, strand, _frame, attrs_s = cols
            if feat not in ("exon", "transcript"):
                continue
            chrom_n = normalize_chrom_name(chrom)
            if reject_test_chroms:
                assert_not_test_chrom(chrom_n, f"gtf:{gtf_path.name}")
            if allowed_set is not None and chrom_n not in allowed_set:
                continue
            tid = extract_gtf_attr(attrs_s, "transcript_id")
            gid = extract_gtf_attr(attrs_s, "gene_id") or tid
            if not tid:
                continue
            key = (chrom_n, strand, tid)
            rec = tx_map.setdefault(
                key,
                {
                    "chrom": chrom_n,
                    "strand": strand,
                    "transcript_id": tid,
                    "gene_id": gid,
                    "gene_type": "",
                    "transcript_type": "",
                    "exons": [],
                    "attrs": {},
                },
            )
            gt = extract_gtf_attr(attrs_s, "gene_type") or extract_gtf_attr(attrs_s, "gene_biotype")
            tt = extract_gtf_attr(attrs_s, "transcript_type") or extract_gtf_attr(attrs_s, "transcript_biotype")
            if gt and not rec["gene_type"]:
                rec["gene_type"] = gt
                rec["attrs"]["gene_type"] = gt
            if tt and not rec["transcript_type"]:
                rec["transcript_type"] = tt
                rec["attrs"]["transcript_type"] = tt
            if feat == "transcript":
                for ak in (
                    "cov",
                    "TPM",
                    "conf",
                    "p_tss",
                    "p_tes",
                    "delta_mdl",
                    "nascent_rate",
                    "pause_index",
                    "ttz_end",
                    "samples_active",
                    "is_guide_seeded",
                    "reference_id",
                    "gene_type",
                    "transcript_type",
                    "gene_biotype",
                    "transcript_biotype",
                ):
                    av = extract_gtf_attr(attrs_s, ak)
                    if av is not None:
                        rec["attrs"][ak] = av
            else:
                start0 = max(0, int(start_s) - 1)
                end0 = int(end_s)
                if end0 > start0:
                    rec["exons"].append((start0, end0))

    by_chrom: Dict[str, List[Dict[str, Any]]] = {}
    for rec in tx_map.values():
        if not rec["exons"]:
            continue
        rec["exons"].sort()
        rec["start"] = rec["exons"][0][0]
        rec["end"] = rec["exons"][-1][1]
        rec["introns"] = [
            (rec["exons"][i][1], rec["exons"][i + 1][0])
            for i in range(len(rec["exons"]) - 1)
        ]
        by_chrom.setdefault(rec["chrom"], []).append(rec)

    for chrom in by_chrom:
        by_chrom[chrom].sort(key=lambda r: (r["start"], r["end"], r["transcript_id"]))
    return by_chrom


def parse_bed_sites(bed_path: Optional[Path]) -> Dict[str, Dict[str, np.ndarray]]:
    """Parse BED3/6 (.bed or .bed.gz) peak summits per `(chrom, strand)`."""
    if bed_path is None or not bed_path.exists():
        return {}
    buckets: Dict[Tuple[str, str], List[int]] = {}
    with _open_text_auto(bed_path) as fh:
        for line in fh:
            if not line or line.startswith("#") or line.startswith("track"):
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 3:
                continue
            chrom = normalize_chrom_name(cols[0])
            s = int(cols[1])
            e = int(cols[2])
            strand = cols[5] if len(cols) >= 6 and cols[5] in ("+", "-") else "+"
            mid = (s + e) // 2
            buckets.setdefault((chrom, strand), []).append(mid)
    out: Dict[str, Dict[str, np.ndarray]] = {}
    for (chrom, strand), pts in buckets.items():
        out.setdefault(chrom, {})[strand] = np.sort(np.asarray(pts, dtype=np.int64))
    return out


# ---------------------------------------------------------------------------
# Real BAM / BigWig Signal Extraction (pysam / pyBigWig)
# ---------------------------------------------------------------------------


def _resolve_sam_ref(sam: Any, chrom: str) -> Optional[str]:
    if chrom in sam.references:
        return chrom
    alt = chrom.removeprefix("chr") if chrom.startswith("chr") else f"chr{chrom}"
    return alt if alt in sam.references else None


def _read_raw_orient(read: Any) -> int:
    """0=R1Fwd, 1=R1Rev, 2=R2Fwd, 3=R2Rev matching src/types.rs::RawOrient."""
    is_r2 = read.is_paired and read.is_read2
    if not is_r2:
        return 1 if read.is_reverse else 0
    return 3 if read.is_reverse else 2


def _resolve_read_strand(raw_orient: int, mode: str, target_strand: str) -> str:
    if mode == "unstranded":
        return target_strand
    if mode == "rf":
        return "-" if raw_orient in (0, 3) else "+"
    return "+" if raw_orient in (0, 3) else "-"


def extract_rna_bam_window(
    bam_paths: Sequence[Path],
    chrom: str,
    win_start: int,
    win_end: int,
    strand: str,
    strand_modes: Sequence[str],
    bin_size: int,
    cache: Optional[HandleCache] = None,
    *,
    downsample_frac: float = 1.0,
    downsample_seed: int = DEFAULT_DOWNSAMPLE_SEED,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract `[N, n_bins]` sense_cov, anti_cov, 5p, 3p, donor, acceptor via pysam."""
    n_rna = len(bam_paths)
    span = win_end - win_start
    n_bins = (span + bin_size - 1) // bin_size
    sense_cov = np.zeros((n_rna, n_bins), dtype=np.float32)
    anti_cov = np.zeros((n_rna, n_bins), dtype=np.float32)
    s5p = np.zeros((n_rna, n_bins), dtype=np.float32)
    e3p = np.zeros((n_rna, n_bins), dtype=np.float32)
    donors = np.zeros((n_rna, n_bins), dtype=np.float32)
    acceptors = np.zeros((n_rna, n_bins), dtype=np.float32)

    local_cache = HandleCache() if cache is None else None
    hc = cache if cache is not None else local_cache
    assert hc is not None
    try:
        for s_idx, bpath in enumerate(bam_paths):
            mode = strand_modes[s_idx] if s_idx < len(strand_modes) else "rf"
            sc_bp = np.zeros(span, dtype=np.float32)
            ac_bp = np.zeros(span, dtype=np.float32)
            sam = hc.get_bam(bpath)
            ref_name = _resolve_sam_ref(sam, chrom)
            if ref_name is None:
                continue
            ref_len = sam.get_reference_length(ref_name)
            qs = max(0, win_start)
            qe = min(ref_len, win_end)
            if qe <= qs:
                continue
            for read in sam.fetch(ref_name, qs, qe):
                if (
                    read.is_unmapped
                    or read.is_secondary
                    or read.is_supplementary
                    or read.is_qcfail
                    or read.is_duplicate
                    or read.mapping_quality < 1
                ):
                    continue
                if downsample_frac < 1.0 and not deterministic_keep_qname(
                    read.query_name, downsample_frac, downsample_seed
                ):
                    continue
                nh = read.get_tag("NH") if read.has_tag("NH") else 1
                w = 1.0 / max(1, int(nh))
                ro = _read_raw_orient(read)
                r_strand = _resolve_read_strand(ro, mode, strand)
                is_sense = r_strand == strand

                blocks = read.get_blocks()
                for bs, be in blocks:
                    cs = max(win_start, bs) - win_start
                    ce = min(win_end, be) - win_start
                    if cs < ce:
                        if is_sense:
                            sc_bp[cs:ce] += w
                        else:
                            ac_bp[cs:ce] += w

                rs = read.reference_start
                re_pos = read.reference_end
                if rs is not None and re_pos is not None and re_pos > rs and is_sense:
                    p5 = rs if r_strand == "+" else (re_pos - 1)
                    p3 = (re_pos - 1) if r_strand == "+" else rs
                    if win_start <= p5 < win_end:
                        s5p[s_idx, (p5 - win_start) // bin_size] += w
                    if win_start <= p3 < win_end:
                        e3p[s_idx, (p3 - win_start) // bin_size] += w

                if len(blocks) >= 2 and (is_sense or mode == "unstranded"):
                    for bi in range(len(blocks) - 1):
                        left_end = blocks[bi][1]
                        right_start = blocks[bi + 1][0]
                        d_pos, a_pos = (
                            (right_start, left_end) if strand == "-" else (left_end, right_start)
                        )
                        if win_start <= d_pos < win_end:
                            donors[s_idx, (d_pos - win_start) // bin_size] += w
                        if win_start <= a_pos < win_end:
                            acceptors[s_idx, (a_pos - win_start) // bin_size] += w

            if bin_size == 1:
                sense_cov[s_idx] = sc_bp
                anti_cov[s_idx] = ac_bp
            else:
                for b in range(n_bins):
                    b0 = b * bin_size
                    b1 = min(span, b0 + bin_size)
                    if b1 > b0:
                        sense_cov[s_idx, b] = float(np.mean(sc_bp[b0:b1]))
                        anti_cov[s_idx, b] = float(np.mean(ac_bp[b0:b1]))
    finally:
        if local_cache is not None:
            local_cache.close()

    return sense_cov, anti_cov, s5p, e3p, donors, acceptors


def extract_nascent_window(
    nasc_sources: Sequence[Dict[str, Any]],
    chrom: str,
    win_start: int,
    win_end: int,
    strand: str,
    bin_size: int,
    cache: Optional[HandleCache] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract `[M, n_bins]` sense and antisense nascent signal from BAMs and/or paired BigWigs."""
    m_cnt = len(nasc_sources)
    span = win_end - win_start
    n_bins = (span + bin_size - 1) // bin_size
    sense = np.zeros((m_cnt, n_bins), dtype=np.float32)
    anti = np.zeros((m_cnt, n_bins), dtype=np.float32)

    local_cache = HandleCache() if cache is None else None
    hc = cache if cache is not None else local_cache
    assert hc is not None
    try:
        for m_idx, src in enumerate(nasc_sources):
            kind = src.get("kind", "bw")
            if kind == "bw":
                plus_bw = str(src["plus"])
                minus_bw = str(src["minus"])
                s_path, a_path = (plus_bw, minus_bw) if strand == "+" else (minus_bw, plus_bw)
                for path_str, dst in ((s_path, sense), (a_path, anti)):
                    bw = hc.get_bw(path_str)
                    chroms = bw.chroms()
                    c_name = chrom if chrom in chroms else chrom.removeprefix("chr")
                    if c_name not in chroms:
                        continue
                    clen = int(chroms[c_name])
                    qs = max(0, win_start)
                    qe = min(clen, win_end)
                    if qe <= qs:
                        continue
                    vals = np.abs(np.nan_to_num(bw.values(c_name, qs, qe, numpy=True), nan=0.0))
                    buf = np.zeros(span, dtype=np.float32)
                    buf[qs - win_start : qe - win_start] = vals
                    if bin_size == 1:
                        dst[m_idx] = buf
                    else:
                        for b in range(n_bins):
                            b0 = b * bin_size
                            b1 = min(span, b0 + bin_size)
                            if b1 > b0:
                                dst[m_idx, b] = float(np.mean(buf[b0:b1]))
            else:
                bpath = str(src["path"])
                polarity = src.get("polarity", "antisense_r1")
                resolution = src.get("resolution", "single_nt")

                s_bp = np.zeros(span, dtype=np.float32)
                a_bp = np.zeros(span, dtype=np.float32)
                sam = hc.get_bam(bpath)
                ref_name = _resolve_sam_ref(sam, chrom)
                if ref_name is None:
                    continue
                ref_len = sam.get_reference_length(ref_name)
                qs = max(0, win_start)
                qe = min(ref_len, win_end)
                if qe <= qs:
                    continue
                for read in sam.fetch(ref_name, qs, qe):
                    if (
                        read.is_unmapped
                        or read.is_secondary
                        or read.is_supplementary
                        or read.is_qcfail
                        or read.is_duplicate
                        or read.mapping_quality < 1
                    ):
                        continue
                    nh = read.get_tag("NH") if read.has_tag("NH") else 1
                    w = 1.0 / max(1, int(nh))
                    ro = _read_raw_orient(read)
                    is_raw_plus = ro in (0, 3)

                    tx_strand = ("+" if is_raw_plus else "-") if polarity == "sense" else ("-" if is_raw_plus else "+")
                    is_sense = tx_strand == strand

                    if resolution == "single_nt":
                        rs = read.reference_start
                        re_pos = read.reference_end
                        if rs is None or re_pos is None or re_pos <= rs:
                            continue
                        right_base = re_pos - 1
                        if polarity == "sense":
                            pos_3p = right_base if is_raw_plus else rs
                        else:
                            pos_3p = rs if is_raw_plus else right_base
                        if win_start <= pos_3p < win_end:
                            if is_sense:
                                s_bp[pos_3p - win_start] += w
                            else:
                                a_bp[pos_3p - win_start] += w
                    else:
                        blocks = read.get_blocks()
                        for bs, be in blocks:
                            cs = max(win_start, bs) - win_start
                            ce = min(win_end, be) - win_start
                            if cs < ce:
                                if is_sense:
                                    s_bp[cs:ce] += w
                                else:
                                    a_bp[cs:ce] += w

                if bin_size == 1:
                    sense[m_idx] = s_bp
                    anti[m_idx] = a_bp
                else:
                    for b in range(n_bins):
                        b0 = b * bin_size
                        b1 = min(span, b0 + bin_size)
                        if b1 > b0:
                            sense[m_idx, b] = float(np.mean(s_bp[b0:b1]))
                            anti[m_idx, b] = float(np.mean(a_bp[b0:b1]))
    finally:
        if local_cache is not None:
            local_cache.close()

    return sense, anti


# ---------------------------------------------------------------------------
# Fast Pass-1 Style Calibration on Sampled Train Loci
# ---------------------------------------------------------------------------


def _sample_calib_loci(
    tx_by_chrom: Dict[str, List[Dict[str, Any]]],
    max_loci: int = 80,
) -> List[Dict[str, Any]]:
    pool: List[Dict[str, Any]] = []
    for ch, txs in sorted(tx_by_chrom.items()):
        if ch in TRAIN_CHROMS:
            for t in txs:
                if len(t["introns"]) >= 1 and 200 <= (t["end"] - t["start"]) <= 120_000:
                    pool.append(t)
    if not pool:
        for ch, txs in sorted(tx_by_chrom.items()):
            if ch in VAL_CHROMS:
                for t in txs:
                    if len(t["introns"]) >= 1:
                        pool.append(t)
    if len(pool) <= max_loci:
        return pool
    step = max(1, len(pool) // max_loci)
    return pool[::step][:max_loci]


def calibrate_rna_bam(
    bam_path: Path,
    loci: Sequence[Dict[str, Any]],
    cache: Optional[HandleCache] = None,
    *,
    downsample_frac: float = 1.0,
    downsample_seed: int = DEFAULT_DOWNSAMPLE_SEED,
) -> Dict[str, Any]:
    """Infer strand_mode, norm_factor, mu_bg, pre_mrna_ratio, mapped_bp, and active_chrom_bp."""
    rf_agree = 0.0
    fr_agree = 0.0
    total_xs = 0.0

    exon_cov_vals: List[float] = []
    bg_vals: List[float] = []
    pre_ratios: List[float] = []
    mapped_bp_est = 0.0
    active_chrom_bp_est = 0.0

    local_cache = HandleCache() if cache is None else None
    hc = cache if cache is not None else local_cache
    assert hc is not None
    try:
        sam = hc.get_bam(bam_path)
        read_len_sum = 0.0
        read_len_cnt = 0
        for loc in loci:
            ref = _resolve_sam_ref(sam, loc["chrom"])
            if ref is None:
                continue
            ref_len = sam.get_reference_length(ref)
            ls = max(0, loc["start"])
            le = min(ref_len, loc["end"])
            if le <= ls:
                continue

            span = le - ls
            cov = np.zeros(span, dtype=np.float32)
            for read in sam.fetch(ref, ls, le):
                if (
                    read.is_unmapped
                    or read.is_secondary
                    or read.is_supplementary
                    or read.is_qcfail
                    or read.is_duplicate
                    or read.mapping_quality < 1
                ):
                    continue
                if downsample_frac < 1.0 and not deterministic_keep_qname(
                    read.query_name, downsample_frac, downsample_seed
                ):
                    continue
                nh = read.get_tag("NH") if read.has_tag("NH") else 1
                w = 1.0 / max(1, int(nh))
                ro = _read_raw_orient(read)
                blk_bp = 0
                for bs, be in read.get_blocks():
                    blk_bp += max(0, be - bs)
                    cs = max(ls, bs) - ls
                    ce = min(le, be) - ls
                    if cs < ce:
                        cov[cs:ce] += w
                if blk_bp > 0:
                    read_len_sum += float(blk_bp)
                    read_len_cnt += 1

                if len(read.blocks) >= 2:
                    xs: Optional[str] = None
                    if read.has_tag("XS"):
                        tag_xs = str(read.get_tag("XS"))
                        if tag_xs in ("+", "-"):
                            xs = tag_xs
                    elif loc["strand"] in ("+", "-") and loc["introns"]:
                        blks = read.blocks
                        loc_intron_set = set(loc["introns"])
                        for bi in range(len(blks) - 1):
                            if (blks[bi][1], blks[bi + 1][0]) in loc_intron_set:
                                xs = loc["strand"]
                                break
                    if xs is not None:
                        rf_plus = ro in (1, 2)
                        if (xs == "+" and rf_plus) or (xs == "-" and not rf_plus):
                            rf_agree += w
                        else:
                            fr_agree += w
                        total_xs += w

            ex_means: List[float] = []
            for es, ee in loc["exons"]:
                cs = max(0, es - ls)
                ce = min(span, ee - ls)
                if ce > cs:
                    m = float(np.mean(cov[cs:ce]))
                    ex_means.append(m)
                    if m >= 1.0:
                        exon_cov_vals.append(m)

            in_means: List[float] = []
            for ds, as_ in loc["introns"]:
                if as_ - ds >= 100:
                    cs = max(0, ds + 50 - ls)
                    ce = min(span, as_ - 50 - ls)
                    if ce > cs:
                        in_means.append(float(np.mean(cov[cs:ce])))

            if ex_means:
                em = float(np.mean(ex_means))
                if em >= 1.0 and in_means:
                    pre_ratios.append(max(1e-4, min(0.95, float(np.mean(in_means)) / em)))

            fl_s = max(0, ls - 2000)
            fl_e = max(0, ls - 1000)
            if fl_e > fl_s:
                fc = 0.0
                for read in sam.fetch(ref, fl_s, fl_e):
                    if not (read.is_unmapped or read.is_secondary or read.is_supplementary):
                        if downsample_frac < 1.0 and not deterministic_keep_qname(
                            read.query_name, downsample_frac, downsample_seed
                        ):
                            continue
                        fc += float(
                            min(fl_e, read.reference_end or fl_e)
                            - max(fl_s, read.reference_start or fl_s)
                        )
                bg_vals.append(fc / float(fl_e - fl_s))

        mean_rl = (read_len_sum / float(read_len_cnt)) if read_len_cnt > 0 else 100.0
        try:
            idx_stats = sam.get_index_statistics()
            total_mapped = sum(int(st.mapped) for st in idx_stats)
            if total_mapped > 0:
                min_active = max(1.0, 1e-4 * float(total_mapped))
                mapped_bp_est = float(total_mapped) * mean_rl * float(max(0.0, min(1.0, downsample_frac)))
                for st in idx_stats:
                    if float(st.mapped) >= min_active:
                        active_chrom_bp_est += float(sam.get_reference_length(st.contig))
        except Exception:
            pass
    finally:
        if local_cache is not None:
            local_cache.close()

    if total_xs >= 5.0:
        if rf_agree / total_xs >= 0.85:
            strand_mode = "rf"
        elif fr_agree / total_xs >= 0.85:
            strand_mode = "fr"
        else:
            strand_mode = "unstranded"
    else:
        strand_mode = "rf"

    norm_factor = max(1.0, float(np.median(exon_cov_vals))) if exon_cov_vals else 10.0
    mu_bg = float(np.clip(np.percentile(bg_vals, 30), 1e-4, 5.0)) if bg_vals else 0.05
    pre_mrna_ratio = float(np.clip(np.median(pre_ratios), 1e-4, 0.95)) if pre_ratios else 0.02

    return {
        "strand_mode": strand_mode,
        "norm_factor": norm_factor,
        "mu_bg": mu_bg,
        "pre_mrna_ratio": pre_mrna_ratio,
        "mapped_bp": mapped_bp_est,
        "active_chrom_bp": active_chrom_bp_est,
    }


def calibrate_nascent_source(
    src: Dict[str, Any],
    loci: Sequence[Dict[str, Any]],
    cache: Optional[HandleCache] = None,
) -> Dict[str, Any]:
    """Auto-detect polarity (for BAM), resolution, active_uq_norm, and noise_floor."""
    out = dict(src)
    kind = out.get("kind", "bw")

    local_cache = HandleCache() if cache is None else None
    hc = cache if cache is not None else local_cache
    assert hc is not None
    try:
        if kind == "bam":
            bpath = str(out["path"])
            pol = out.get("polarity", "auto")
            res = out.get("resolution", "auto")
            sam = hc.get_bam(bpath)

            if pol == "auto":
                cross_corr = 0.0
                for loc in loci[:60]:
                    ref = _resolve_sam_ref(sam, loc["chrom"])
                    if ref is None:
                        continue
                    ref_len = sam.get_reference_length(ref)
                    ls = max(0, loc["start"])
                    le = min(ref_len, loc["end"])
                    if le <= ls:
                        continue
                    fwd_cnt = 0.0
                    rev_cnt = 0.0
                    for read in sam.fetch(ref, ls, le):
                        if read.is_unmapped or read.is_secondary or read.is_supplementary or read.mapping_quality < 1:
                            continue
                        ro = _read_raw_orient(read)
                        if ro in (0, 3):
                            fwd_cnt += 1.0
                        else:
                            rev_cnt += 1.0
                    sign = 1.0 if loc["strand"] == "+" else -1.0
                    cross_corr += sign * (fwd_cnt - rev_cnt)
                pol = "sense" if cross_corr >= 0.0 else "antisense_r1"
            out["polarity"] = pol

            if res == "auto":
                ac_list: List[float] = []
                kurt_list: List[float] = []
                for loc in loci[:25]:
                    ref = _resolve_sam_ref(sam, loc["chrom"])
                    if ref is None:
                        continue
                    ref_len = sam.get_reference_length(ref)
                    ws = max(0, (loc["start"] if loc["strand"] == "+" else loc["end"]) - 500)
                    we = min(ref_len, ws + 2048)
                    if we - ws < 256:
                        continue
                    buf = np.zeros(we - ws, dtype=np.float32)
                    for read in sam.fetch(ref, ws, we):
                        if read.is_unmapped or read.is_secondary or read.is_supplementary or read.mapping_quality < 1:
                            continue
                        ro = _read_raw_orient(read)
                        is_raw_plus = ro in (0, 3)
                        rs, re_pos = read.reference_start, read.reference_end
                        if rs is None or re_pos is None or re_pos <= rs:
                            continue
                        p = (re_pos - 1 if is_raw_plus else rs) if pol == "sense" else (rs if is_raw_plus else re_pos - 1)
                        if ws <= p < we:
                            buf[p - ws] += 1.0
                    if float(np.sum(buf)) >= 10.0:
                        m = float(np.mean(buf))
                        d = buf - m
                        v = float(np.mean(d * d))
                        if v > 1e-12:
                            kurt_list.append(float(np.mean(d**4)) / (v * v))
                            ac_list.append(float(np.mean(d[:-1] * d[1:])) / v)
                mean_ac = float(np.mean(ac_list)) if ac_list else 0.2
                mean_k = float(np.mean(kurt_list)) if kurt_list else 8.0
                res = "single_nt" if (mean_ac < 0.45 and mean_k > 4.0) else "fragment_body"
            out["resolution"] = res
        else:
            out.setdefault("polarity", "paired_track")
            out.setdefault("resolution", "fragment_body")

        nz_bins: List[np.ndarray] = []
        for loc in loci[:40]:
            ws = max(0, (loc["start"] // COARSE_BIN_SIZE) * COARSE_BIN_SIZE)
            we = min(ws + 5120, ((loc["end"] + COARSE_BIN_SIZE - 1) // COARSE_BIN_SIZE) * COARSE_BIN_SIZE)
            if we <= ws:
                continue
            s_arr, _ = extract_nascent_window(
                [out], loc["chrom"], ws, we, loc["strand"], COARSE_BIN_SIZE, cache=hc
            )
            pos = s_arr[0][s_arr[0] > 0.0]
            if pos.size > 0:
                nz_bins.append(pos)
    finally:
        if local_cache is not None:
            local_cache.close()

    if nz_bins:
        all_nz = np.concatenate(nz_bins)
        uq = max(1e-3, float(np.percentile(all_nz, 75)))
        q25 = float(np.percentile(all_nz, 25))
        noise = float(np.clip(q25 * 0.1, 1e-4, max(1e-4, 0.25 * uq)))
    else:
        uq, noise = 1.0, 0.01

    out["active_uq_norm"] = uq
    out["noise_floor"] = noise
    return out


# ---------------------------------------------------------------------------
# Real BoundaryNet Shard Extraction (Expression-Gated, Coarse + Fine)
# ---------------------------------------------------------------------------


def _cluster_loci_for_splits(
    txs: Sequence[Dict[str, Any]],
    strand: str,
    merge_gap: int = 2200,
) -> List[Dict[str, Any]]:
    st_txs = [t for t in txs if t["strand"] == strand]
    if not st_txs:
        return []

    genes: List[Dict[str, Any]] = []
    for t in st_txs:
        if not genes or t["start"] > genes[-1]["end"]:
            genes.append({"start": t["start"], "end": t["end"], "txs": [t]})
        else:
            genes[-1]["end"] = max(genes[-1]["end"], t["end"])
            genes[-1]["txs"].append(t)

    clusters: List[Dict[str, Any]] = []
    for g in genes:
        if not clusters or g["start"] > clusters[-1]["end"] + merge_gap:
            clusters.append({"start": g["start"], "end": g["end"], "genes": [g]})
        else:
            clusters[-1]["end"] = max(clusters[-1]["end"], g["end"])
            clusters[-1]["genes"].append(g)
    return clusters


def _has_local_signal(
    rna_mean_10bp: Optional[np.ndarray],
    nasc_mean_10bp: Optional[np.ndarray],
    ws: int,
    q_start: int,
    q_end: int,
    n_bins: int,
    mean_nnoise: float,
    mean_nnorm: float = 1.0,
) -> bool:
    b0 = max(0, (q_start - ws) // COARSE_BIN_SIZE)
    b1 = min(n_bins, max(b0 + 1, (q_end - ws + COARSE_BIN_SIZE - 1) // COARSE_BIN_SIZE))
    if b1 <= b0:
        return False
    if rna_mean_10bp is not None and float(np.max(rna_mean_10bp[b0:b1])) >= 1.0:
        return True
    if nasc_mean_10bp is not None:
        seg = nasc_mean_10bp[b0:b1]
        min_peak = max(2.5 * mean_nnoise, 0.25 * mean_nnorm)
        min_bin = max(1.5 * mean_nnoise, 0.12 * mean_nnorm)
        if float(np.max(seg)) >= min_peak and int(np.sum(seg >= min_bin)) >= 2:
            return True
    return False


def _has_tss_local_evidence(
    tss_pos: int,
    strand: str,
    rna_mean_10bp: Optional[np.ndarray],
    nasc_mean_10bp: Optional[np.ndarray],
    ws: int,
    n_bins: int,
    mean_nnoise: float,
    mean_nnorm: float,
) -> bool:
    if rna_mean_10bp is not None:
        q_s, q_e = (tss_pos, tss_pos + 250) if strand == "+" else (tss_pos - 250, tss_pos)
        b0 = max(0, (q_s - ws) // COARSE_BIN_SIZE)
        b1 = min(n_bins, max(b0 + 1, (q_e - ws + COARSE_BIN_SIZE - 1) // COARSE_BIN_SIZE))
        if b1 > b0 and float(np.max(rna_mean_10bp[b0:b1])) >= 1.0:
            return True
    if nasc_mean_10bp is not None:
        q_s, q_e = (tss_pos - 30, tss_pos + 300) if strand == "+" else (tss_pos - 300, tss_pos + 30)
        b0 = max(0, (q_s - ws) // COARSE_BIN_SIZE)
        b1 = min(n_bins, max(b0 + 1, (q_e - ws + COARSE_BIN_SIZE - 1) // COARSE_BIN_SIZE))
        if b1 > b0:
            seg = nasc_mean_10bp[b0:b1]
            min_peak = max(2.5 * mean_nnoise, 0.25 * mean_nnorm)
            min_bin = max(1.5 * mean_nnoise, 0.12 * mean_nnorm)
            if float(np.max(seg)) >= min_peak and int(np.sum(seg >= min_bin)) >= 2:
                return True
    return False


def _has_tes_local_evidence(
    tes_pos: int,
    strand: str,
    rna_mean_10bp: Optional[np.ndarray],
    ws: int,
    n_bins: int,
) -> bool:
    if rna_mean_10bp is None:
        return False
    q_s, q_e = (tes_pos - 250, tes_pos + 50) if strand == "+" else (tes_pos - 50, tes_pos + 250)
    b0 = max(0, (q_s - ws) // COARSE_BIN_SIZE)
    b1 = min(n_bins, max(b0 + 1, (q_e - ws + COARSE_BIN_SIZE - 1) // COARSE_BIN_SIZE))
    return b1 > b0 and float(np.max(rna_mean_10bp[b0:b1])) >= 1.0


def _has_polyasite_dropoff(
    rna_eff_10bp: Optional[np.ndarray],
    ws: int,
    pos: int,
    strand: str,
    n_bins: int,
) -> bool:
    """Require a sample-local 3' RNA dropoff for unannotated PolyASite atlas entries."""
    if rna_eff_10bp is None:
        return False
    if strand == "+":
        u0, u1 = pos - 150, pos
        d0, d1 = pos + 20, pos + 170
    else:
        u0, u1 = pos, pos + 150
        d0, d1 = pos - 170, pos - 20
    ub0 = max(0, (u0 - ws) // COARSE_BIN_SIZE)
    ub1 = min(n_bins, max(ub0 + 1, (u1 - ws + COARSE_BIN_SIZE - 1) // COARSE_BIN_SIZE))
    db0 = max(0, (d0 - ws) // COARSE_BIN_SIZE)
    db1 = min(n_bins, max(db0 + 1, (d1 - ws + COARSE_BIN_SIZE - 1) // COARSE_BIN_SIZE))
    if ub1 <= ub0:
        return False
    up_max = float(np.max(rna_eff_10bp[ub0:ub1]))
    if up_max < 1.0:
        return False
    up_mean = float(np.mean(rna_eff_10bp[ub0:ub1]))
    dn_mean = float(np.mean(rna_eff_10bp[db0:db1])) if db1 > db0 else 0.0
    return up_mean >= max(0.5, 1.5 * dn_mean)


def apply_gaussian_peak(
    arr: np.ndarray,
    center: float,
    sigma: float,
    radius: Optional[int] = None,
) -> None:
    """Apply a peak=1.0 Gaussian target exp(-0.5 * (dx / sigma)^2) via elementwise max."""
    n = int(arr.shape[0])
    if n == 0 or sigma <= 0.0:
        return
    c_idx = int(round(center))
    rad = int(math.ceil(4.0 * sigma)) if radius is None else int(radius)
    lo = max(0, c_idx - rad)
    hi = min(n, c_idx + rad + 1)
    if hi <= lo:
        return
    dx = np.arange(lo, hi, dtype=np.float32) - np.float32(center)
    vals = np.exp(-0.5 * (dx / np.float32(sigma)) ** 2).astype(np.float32)
    np.maximum(arr[lo:hi], vals, out=arr[lo:hi])


def _select_fine_windows_round_robin(
    fine_targets: Sequence[Tuple[int, str]],
    max_windows: int = BOUNDARY_FINE_WINDOWS_CAP,
    min_dist: int = 300,
) -> List[Tuple[int, str]]:
    """Select up to `max_windows` non-overlapping fine windows round-robin across ('split', 'tss', 'tes')."""
    buckets: Dict[str, List[int]] = {
        k: [pos for pos, kind in fine_targets if kind == k]
        for k in ("split", "tss", "tes")
    }
    chosen: List[Tuple[int, str]] = []
    while len(chosen) < max_windows:
        added = False
        for kind in ("split", "tss", "tes"):
            lst = buckets[kind]
            while lst:
                center_bp = lst.pop(0)
                if any(abs(center_bp - c0) < min_dist for c0, _ in chosen):
                    continue
                if center_bp - FINE_HALF_WINDOW < 0:
                    continue
                chosen.append((center_bp, kind))
                added = True
                break
            if len(chosen) >= max_windows:
                break
        if not added:
            break
    return chosen


def _is_transcript_expressed(
    t: Dict[str, Any],
    rna_mean_10bp: Optional[np.ndarray],
    nasc_mean_10bp: Optional[np.ndarray],
    ws: int,
    we: int,
    n_bins: int,
    mean_nnoise: float,
    mean_nnorm: float = 1.0,
) -> bool:
    if rna_mean_10bp is not None:
        arr = np.asarray(rna_mean_10bp)
        if arr.ndim == 2:
            per_sample_exons: List[List[float]] = [[] for _ in range(arr.shape[0])]
            for es, ee in t["exons"]:
                cs = max(ws, es)
                ce = min(we, ee)
                if ce <= cs:
                    continue
                b0 = max(0, (cs - ws) // COARSE_BIN_SIZE)
                b1 = min(n_bins, max(b0 + 1, (ce - ws + COARSE_BIN_SIZE - 1) // COARSE_BIN_SIZE))
                if b1 > b0:
                    means_s = np.mean(arr[:, b0:b1], axis=1)
                    for s_idx in range(arr.shape[0]):
                        per_sample_exons[s_idx].append(float(means_s[s_idx]))
            sample_means = [float(np.mean(vals)) for vals in per_sample_exons if vals]
            if sample_means and max(sample_means) >= 1.0:
                return True
        else:
            exon_vals: List[float] = []
            for es, ee in t["exons"]:
                cs = max(ws, es)
                ce = min(we, ee)
                if ce <= cs:
                    continue
                b0 = max(0, (cs - ws) // COARSE_BIN_SIZE)
                b1 = min(n_bins, max(b0 + 1, (ce - ws + COARSE_BIN_SIZE - 1) // COARSE_BIN_SIZE))
                if b1 > b0:
                    exon_vals.append(float(np.mean(arr[b0:b1])))
            if exon_vals and float(np.mean(exon_vals)) >= 1.0:
                return True

    if nasc_mean_10bp is not None:
        cs = max(ws, t["start"])
        ce = min(we, t["end"])
        if ce > cs:
            b0 = max(0, (cs - ws) // COARSE_BIN_SIZE)
            b1 = min(n_bins, max(b0 + 1, (ce - ws + COARSE_BIN_SIZE - 1) // COARSE_BIN_SIZE))
            if b1 > b0:
                seg = nasc_mean_10bp[b0:b1]
                min_peak = max(2.5 * mean_nnoise, 0.25 * mean_nnorm)
                min_bin = max(1.5 * mean_nnoise, 0.12 * mean_nnorm)
                min_mean = max(1.5 * mean_nnoise, 0.10 * mean_nnorm)
                if float(np.max(seg)) >= min_peak and (
                    float(np.mean(seg)) >= min_mean or float(np.mean(seg >= min_bin)) >= 0.15
                ):
                    return True
    return False


def extract_real_boundary_samples(
    *,
    cohort: Dict[str, Any],
    tx_by_chrom: Dict[str, List[Dict[str, Any]]],
    rna_bams: Sequence[Path],
    rna_calibs: Sequence[Dict[str, Any]],
    nasc_sources: Sequence[Dict[str, Any]],
    procap: Dict[str, Dict[str, np.ndarray]],
    polyasite: Dict[str, Dict[str, np.ndarray]],
    rng: np.random.Generator,
    sample_regime_fn: Callable[[np.random.Generator, bool], str],
    depth_dropout_fn: Callable[[np.ndarray, np.random.Generator, float], np.ndarray],
    coarse_window_bins: int = 512,
    max_loci: Optional[int] = None,
    cache: Optional[HandleCache] = None,
    rust_calib_json: Optional[Path] = None,
) -> Tuple[
    Dict[str, List[Dict[str, np.ndarray]]],
    Dict[str, List[Dict[str, np.ndarray]]],
]:
    coarse_by_split: Dict[str, List[Dict[str, np.ndarray]]] = {"train": [], "val": []}
    fine_by_split: Dict[str, List[Dict[str, np.ndarray]]] = {"train": [], "val": []}

    _validate_cohort_anti_leakage(
        cohort,
        tx_by_chrom=tx_by_chrom,
        rna_bams=rna_bams,
        nasc_sources=nasc_sources,
        context="real_boundary",
    )

    calib_json_path = rust_calib_json if rust_calib_json is not None else cohort.get("rust_calib_json")
    if calib_json_path:
        rna_calibs, nasc_sources = resolve_calibs_from_rust_json(
            calib_json_path, rna_bams, nasc_sources
        )
    else:
        rna_calibs = [
            {
                **c,
                "pre_mrna_ratio": float(
                    c.get(
                        "pre_mrna_ratio",
                        0.10 if (i < len(rna_bams) and is_total_rna_sample(rna_bams[i], c)) else 0.02,
                    )
                ),
            }
            for i, c in enumerate(rna_calibs)
        ]

    total_rna_indices = [
        i
        for i, bp in enumerate(rna_bams)
        if is_total_rna_sample(bp, rna_calibs[i] if i < len(rna_calibs) else None)
    ]

    win_bp = coarse_window_bins * COARSE_BIN_SIZE
    pad_bp = 2000
    pad_bins = pad_bp // COARSE_BIN_SIZE

    local_cache = HandleCache() if cache is None else None
    hc = cache if cache is not None else local_cache
    assert hc is not None

    # Collect clusters per chromosome across ALL TRAIN_CHROMS | VAL_CHROMS, then
    # interleave round-robin across chromosomes (shuffled deterministically within each
    # chromosome when max_loci is set) so max_loci preserves proportional chr8/chr12 Val
    # and all 18 Train chromosomes rather than exhausting the cap on the first chrom.
    per_chrom_clusters: Dict[str, List[Tuple[str, str, str, Dict[str, Any], Optional[int]]]] = {}
    genes_by_chrom_strand: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    gene_tss_by_chrom_strand: Dict[Tuple[str, str], np.ndarray] = {}
    for chrom, txs in sorted(tx_by_chrom.items()):
        norm_c = normalize_chrom_name(chrom)
        if norm_c not in TRAIN_CHROMS and norm_c not in VAL_CHROMS:
            continue
        split = classify_chrom_split(norm_c)
        if split is None:
            continue
        items: List[Tuple[str, str, str, Dict[str, Any], Optional[int]]] = []
        for strand in ("+", "-"):
            strand_clusters = _cluster_loci_for_splits(txs, strand, merge_gap=2000)
            all_g: List[Dict[str, Any]] = []
            tss_list: List[int] = []
            for cl in strand_clusters:
                for g in cl["genes"]:
                    all_g.append(g)
                    for t in g["txs"]:
                        tss_list.append(int(t["start"] if strand == "+" else t["end"]))
                items.append((norm_c, split, strand, cl, None))
            genes_by_chrom_strand[(norm_c, strand)] = all_g
            gene_tss_by_chrom_strand[(norm_c, strand)] = (
                np.array(sorted(set(tss_list)), dtype=np.int64)
                if tss_list
                else np.zeros(0, dtype=np.int64)
            )
        # Also include ~15% opposite-strand promoter probes (when nascent data exists) so
        # true sense-strand divergent PROMPTs (State 3) are cleanly represented on their own strand.
        if len(nasc_sources) > 0:
            for strand in ("+", "-"):
                opp_strand = "-" if strand == "+" else "+"
                opp_tsss = gene_tss_by_chrom_strand.get((norm_c, opp_strand))
                if opp_tsss is not None and len(opp_tsss) > 0:
                    step = max(1, len(opp_tsss) // max(1, len(genes_by_chrom_strand.get((norm_c, strand), [])) // 5))
                    for opp_tss in opp_tsss[::step]:
                        items.append((norm_c, split, strand, {"genes": []}, int(opp_tss)))
        if items:
            if max_loci is not None and len(items) > 1:
                perm = rng.permutation(len(items))
                items = [items[int(idx)] for idx in perm]
            per_chrom_clusters[norm_c] = items

    ordered_clusters: List[Tuple[str, str, str, Dict[str, Any], Optional[int]]] = []
    if max_loci is not None and len(per_chrom_clusters) > 1:
        chrom_keys = sorted(per_chrom_clusters.keys())
        max_len = max(len(per_chrom_clusters[ck]) for ck in chrom_keys)
        for idx in range(max_len):
            for ck in chrom_keys:
                lst = per_chrom_clusters[ck]
                if idx < len(lst):
                    ordered_clusters.append(lst[idx])
    else:
        for ck in sorted(per_chrom_clusters.keys()):
            ordered_clusters.extend(per_chrom_clusters[ck])

    processed = 0
    try:
        for norm_c, split, strand, cl, div_probe_tss in ordered_clusters:
            if max_loci is not None and processed >= max_loci:
                break

            if div_probe_tss is not None:
                mid = div_probe_tss
            else:
                genes = cl["genes"]
                if len(genes) >= 2:
                    mid = (genes[0]["end"] + genes[1]["start"]) // 2
                else:
                    g = genes[0]
                    choice = processed % 3
                    if choice == 0:
                        mid = g["start"] if strand == "+" else g["end"]
                    elif choice == 1:
                        mid = g["end"] if strand == "+" else g["start"]
                    else:
                        mid = (g["start"] + g["end"]) // 2

            ws = max(0, ((mid - win_bp // 2) // COARSE_BIN_SIZE) * COARSE_BIN_SIZE)
            we = ws + win_bp

            if div_probe_tss is not None:
                # Gather all sense-strand genes overlapping [ws, we) so active sense genes are never mislabeled.
                all_sense_genes = genes_by_chrom_strand.get((norm_c, strand), [])
                genes = [g for g in all_sense_genes if g["end"] > ws and g["start"] < we]
            else:
                genes = cl["genes"]

            regime = sample_regime_fn(rng, True)
            if div_probe_tss is not None and regime == "rna_only":
                regime = "matched_joint" if len(rna_bams) > 0 else "nascent_only"
            use_rna = (regime != "nascent_only") and len(rna_bams) > 0
            use_nasc = (regime != "rna_only") and len(nasc_sources) > 0

            if use_rna:
                if (
                    total_rna_indices
                    and len(total_rna_indices) < len(rna_bams)
                    and float(rng.random()) < 0.50
                ):
                    k_tot = int(rng.integers(1, len(total_rna_indices) + 1))
                    r_idx = rng.choice(total_rna_indices, size=k_tot, replace=False)
                else:
                    k_rna = int(rng.integers(1, len(rna_bams) + 1))
                    r_idx = rng.choice(len(rna_bams), size=k_rna, replace=False)
                sub_bams = [rna_bams[i] for i in r_idx]
                sub_modes = [rna_calibs[i]["strand_mode"] for i in r_idx]
                sub_norms = [rna_calibs[i]["norm_factor"] for i in r_idx]
                sub_bgs = [rna_calibs[i]["mu_bg"] for i in r_idx]
                sub_pre_mrna = [
                    float(rna_calibs[i].get("pre_mrna_ratio", 0.02)) for i in r_idx
                ]
                sc_raw, ac_raw, s5p_raw, e3p_raw, don_raw, acc_raw = extract_rna_bam_window(
                    sub_bams, norm_c, ws, we, strand, sub_modes, COARSE_BIN_SIZE, cache=hc
                )
            else:
                r_idx = np.zeros(0, dtype=np.int64)
                sub_bams, sub_modes, sub_norms, sub_bgs, sub_pre_mrna = [], [], None, None, None
                sc_raw = ac_raw = s5p_raw = e3p_raw = don_raw = acc_raw = None

            if use_nasc:
                k_nasc = (
                    1
                    if (regime == "partial_nascent" and len(nasc_sources) > 1)
                    else len(nasc_sources)
                )
                n_idx = rng.choice(len(nasc_sources), size=k_nasc, replace=False)
                sub_nasc = [nasc_sources[i] for i in n_idx]
                sub_nnorms = [float(s["active_uq_norm"]) for s in sub_nasc]
                sub_nnoise = [float(s["noise_floor"]) for s in sub_nasc]
                is_single_nt = any(s.get("resolution") == "single_nt" for s in sub_nasc)
                ext_ws = max(0, ws - pad_bins * COARSE_BIN_SIZE)
                ext_we = we + pad_bins * COARSE_BIN_SIZE
                left_off = (ws - ext_ws) // COARSE_BIN_SIZE
                ns_ext_raw, _ = extract_nascent_window(
                    sub_nasc, norm_c, ext_ws, ext_we, strand, COARSE_BIN_SIZE, cache=hc
                )
                _, na_raw = extract_nascent_window(
                    sub_nasc, norm_c, ws, we, strand, COARSE_BIN_SIZE, cache=hc
                )
            else:
                sub_nasc, sub_nnorms, sub_nnoise = [], None, []
                is_single_nt = False
                ns_ext_raw = na_raw = None
                left_off = 0

            mean_nnoise = float(np.mean(sub_nnoise)) if sub_nnoise else 0.01
            mean_nnorm = float(np.mean(sub_nnorms)) if sub_nnorms else 1.0
            rna_mean_10bp = np.mean(sc_raw, axis=0) if sc_raw is not None else None
            if sc_raw is not None and sub_bgs is not None:
                eff_floors = np.maximum(1.0, 2.0 * np.asarray(sub_bgs, dtype=np.float32))[:, None]
                sc_eff = sc_raw / eff_floors
                rna_eff_10bp = np.max(sc_eff, axis=0)
            else:
                sc_eff = sc_raw
                rna_eff_10bp = np.max(sc_raw, axis=0) if sc_raw is not None else None
            nasc_mean_10bp = (
                np.mean(ns_ext_raw[:, left_off : left_off + coarse_window_bins], axis=0)
                if ns_ext_raw is not None
                else None
            )
            if ns_ext_raw is not None and sub_nnorms:
                nnorms_arr = np.maximum(1e-3, np.asarray(sub_nnorms, dtype=np.float32))[:, None]
                nasc_sense_max_10bp: Optional[np.ndarray] = np.max(
                    ns_ext_raw[:, left_off : left_off + coarse_window_bins] / nnorms_arr,
                    axis=0,
                )
            else:
                nasc_sense_max_10bp = None

            # Expression gating at cluster level: skip 95% of silent windows
            rna_silent = (not use_rna) or (float(np.max(rna_eff_10bp)) < 1.5)
            nasc_min_win_peak = max(2.0 * mean_nnoise, 0.25 * mean_nnorm)
            nasc_silent = (not use_nasc) or (float(np.max(nasc_mean_10bp)) < nasc_min_win_peak)
            is_silent_cluster = rna_silent and nasc_silent
            if is_silent_cluster and rng.random() >= 0.05:
                continue

            processed += 1

            # Apply read-level downsampling (when cohort specifies downsample_frac < 1.0 on
            # full-depth BAMs) OR Poisson depth dropout to input features ONLY after full-depth
            # truth expression gating so ground-truth labels remain clean and unbiased.
            ds_frac = float(cohort.get("downsample_frac", 1.0))
            ds_seed = int(cohort.get("downsample_seed", DEFAULT_DOWNSAMPLE_SEED))
            already_ds_bams = bool(cohort.get("already_downsampled_bams", False))
            use_read_ds = use_rna and (ds_frac < 1.0) and (not already_ds_bams)

            if use_rna:
                if use_read_ds:
                    df_r = ds_frac
                    sc, ac, s5p, e3p, don, acc = extract_rna_bam_window(
                        sub_bams,
                        norm_c,
                        ws,
                        we,
                        strand,
                        sub_modes,
                        COARSE_BIN_SIZE,
                        cache=hc,
                        downsample_frac=ds_frac,
                        downsample_seed=ds_seed,
                    )
                    sub_norms_eff = [max(1.0, float(n) * ds_frac) for n in sub_norms]
                    sub_bgs_eff = [max(1e-5, float(b) * ds_frac) for b in sub_bgs]
                elif already_ds_bams and ds_frac < 1.0:
                    df_r = 1.0
                    sc, ac, s5p, e3p, don, acc = sc_raw, ac_raw, s5p_raw, e3p_raw, don_raw, acc_raw
                    sub_norms_eff = [max(1.0, float(n)) for n in sub_norms]
                    sub_bgs_eff = list(sub_bgs)
                else:
                    df_r = float(rng.uniform(0.1, 1.0))
                    sc = depth_dropout_fn(sc_raw, rng, df_r)
                    ac = depth_dropout_fn(ac_raw, rng, df_r)
                    s5p = depth_dropout_fn(s5p_raw, rng, df_r)
                    e3p = depth_dropout_fn(e3p_raw, rng, df_r)
                    don = depth_dropout_fn(don_raw, rng, df_r)
                    acc = depth_dropout_fn(acc_raw, rng, df_r)
                    df_r_scale = max(0.1, df_r)
                    sub_norms_eff = [float(n) * df_r_scale for n in sub_norms]
                    sub_bgs_eff = list(sub_bgs)
            else:
                sc = ac = s5p = e3p = don = acc = None
                df_r = 1.0
                sub_norms_eff = None
                sub_bgs_eff = None

            if use_nasc:
                df_n = float(rng.uniform(0.1, 1.0))
                ns_ext = depth_dropout_fn(ns_ext_raw, rng, df_n)
                na = depth_dropout_fn(na_raw, rng, df_n)
                df_n_scale = max(0.1, df_n)
                sub_nnorms_eff = [float(n) * df_n_scale for n in sub_nnorms]
            else:
                ns_ext = na = None
                df_n = 1.0
                sub_nnorms_eff = None

            cx = extract_boundary_coarse_features(
                n_bins=coarse_window_bins,
                strand=strand,
                rna_sense_cov_bins=sc,
                rna_anti_cov_bins=ac,
                rna_starts_5p_bins=s5p,
                rna_ends_3p_bins=e3p,
                rna_donors_bins=don,
                rna_acceptors_bins=acc,
                rna_norms=sub_norms_eff,
                rna_mu_bgs=sub_bgs_eff,
                rna_pre_mrna_ratios=sub_pre_mrna,
                nasc_sense_ext_bins=ns_ext,
                nasc_anti_bins=na,
                nasc_ext_offset=left_off,
                nasc_norms=sub_nnorms_eff,
                has_nascent=use_nasc,
                is_single_nt_proseq=is_single_nt,
                canonical_5p_to_3p=True,
            )

            c_tss = np.zeros(coarse_window_bins, dtype=np.float32)
            c_tes = np.zeros(coarse_window_bins, dtype=np.float32)
            c_ttz = np.zeros(coarse_window_bins, dtype=np.float32)
            c_split = np.zeros(coarse_window_bins, dtype=np.float32)
            c_state = np.zeros(coarse_window_bins, dtype=np.int64)
            c_state_mask = np.ones(coarse_window_bins, dtype=np.float32)

            if is_silent_cluster:
                if rna_eff_10bp is not None:
                    c_state_mask[(c_state == 0) & (rna_eff_10bp >= 1.0)] = 0.0
                if nasc_sense_max_10bp is not None:
                    c_state_mask[(c_state == 0) & (nasc_sense_max_10bp > 3.0)] = 0.0
                if strand == "-":
                    c_state_mask = c_state_mask[::-1].copy()
                # Negative-only silent example (all zero labels, no fine positives)
                coarse_by_split[split].append(
                    {
                        "coarse_x": cx.astype(np.float32),
                        "coarse_tss": c_tss,
                        "coarse_tes": c_tes,
                        "coarse_ttz": c_ttz,
                        "coarse_split": c_split,
                        "coarse_state": c_state,
                        "coarse_state_mask": c_state_mask,
                        "coarse_has_nascent": np.float32(1.0 if use_nasc else 0.0),
                        "chrom": norm_c,
                    }
                )
                continue

            tss_sites = procap.get(norm_c, {}).get(strand)
            tes_sites = polyasite.get(norm_c, {}).get(strand)
            opp_strand = "-" if strand == "+" else "+"
            opp_gene_tsss = gene_tss_by_chrom_strand.get((norm_c, opp_strand))

            fine_targets: List[Tuple[int, str]] = []
            gene_active: List[bool] = [False] * len(genes)

            for gi, g in enumerate(genes):
                for t in g["txs"]:
                    if not _is_transcript_expressed(
                        t,
                        sc_eff,
                        nasc_mean_10bp,
                        ws,
                        we,
                        coarse_window_bins,
                        mean_nnoise,
                        mean_nnorm,
                    ):
                        continue
                    tss_pos = t["start"] if strand == "+" else t["end"]
                    tes_pos = t["end"] if strand == "+" else t["start"]
                    tss_in_win = ws <= tss_pos < we
                    if tss_in_win and not _has_tss_local_evidence(
                        tss_pos,
                        strand,
                        rna_eff_10bp,
                        nasc_mean_10bp,
                        ws,
                        coarse_window_bins,
                        mean_nnoise,
                        mean_nnorm,
                    ):
                        continue
                    gene_active[gi] = True
                    if tss_in_win:
                        tb = (tss_pos - ws) // COARSE_BIN_SIZE
                        apply_gaussian_peak(c_tss, float(tb), COARSE_TSS_TES_SIGMA_BINS)
                        fine_targets.append((tss_pos, "tss"))
                    if ws <= tes_pos < we and _has_tes_local_evidence(
                        tes_pos, strand, rna_eff_10bp, ws, coarse_window_bins
                    ):
                        eb = (tes_pos - ws) // COARSE_BIN_SIZE
                        apply_gaussian_peak(c_tes, float(eb), COARSE_TSS_TES_SIGMA_BINS)
                        fine_targets.append((tes_pos, "tes"))

                    if strand == "+":
                        p_s = max(ws, tss_pos)
                        p_e = min(we, tss_pos + 150)
                        ttz_pos = _estimate_ttz_bin(
                            nasc_mean_10bp, ws, tes_pos, strand, mean_nnoise, coarse_window_bins
                        )
                        b_s = max(ws, tss_pos + 150)
                        b_e = min(we, ttz_pos)
                        if ws <= ttz_pos < we and ttz_pos > tes_pos:
                            tbz = (ttz_pos - ws) // COARSE_BIN_SIZE
                            c_ttz[max(0, tbz - 1) : min(coarse_window_bins, tbz + 2)] = 1.0
                    else:
                        p_s = max(ws, tss_pos - 150)
                        p_e = min(we, tss_pos)
                        ttz_pos = _estimate_ttz_bin(
                            nasc_mean_10bp, ws, tes_pos, strand, mean_nnoise, coarse_window_bins
                        )
                        b_s = max(ws, ttz_pos)
                        b_e = min(we, tss_pos - 150)
                        if ws <= ttz_pos < we and ttz_pos < tes_pos:
                            tbz = (ttz_pos - ws) // COARSE_BIN_SIZE
                            c_ttz[max(0, tbz - 1) : min(coarse_window_bins, tbz + 2)] = 1.0

                    if b_e > b_s:
                        bs0 = (b_s - ws) // COARSE_BIN_SIZE
                        bs1 = min(coarse_window_bins, (b_e - ws + COARSE_BIN_SIZE - 1) // COARSE_BIN_SIZE)
                        body_ok = True
                        if nasc_mean_10bp is not None and rna_mean_10bp is None and bs1 > bs0:
                            bseg = nasc_mean_10bp[bs0:bs1]
                            min_b = max(1.5 * mean_nnoise, 0.12 * mean_nnorm)
                            body_ok = float(np.max(bseg)) >= max(2.5 * mean_nnoise, 0.25 * mean_nnorm) and (
                                float(np.mean(bseg)) >= max(1.5 * mean_nnoise, 0.10 * mean_nnorm)
                                or float(np.mean(bseg >= min_b)) >= 0.15
                            )
                        if body_ok:
                            c_state[bs0:bs1] = 2
                    if p_e > p_s:
                        ps0 = (p_s - ws) // COARSE_BIN_SIZE
                        ps1 = min(coarse_window_bins, (p_e - ws + COARSE_BIN_SIZE - 1) // COARSE_BIN_SIZE)
                        c_state[ps0:ps1] = 1

            # Label true sense-strand unstable divergent PROMPTs (State 3) upstream of
            # opposite-strand GENCODE TSSs ONLY where actual sense nascent signal is active
            # and not already covered by a sense mature gene.
            if nasc_mean_10bp is not None and opp_gene_tsss is not None and len(opp_gene_tsss) > 0:
                min_bin_u = max(1.5 * mean_nnoise, 0.15 * mean_nnorm)
                min_pk_u = max(2.5 * mean_nnoise, 0.30 * mean_nnorm)
                lo_opp = int(np.searchsorted(opp_gene_tsss, ws - 1000, side="left"))
                hi_opp = int(np.searchsorted(opp_gene_tsss, we + 1000, side="right"))
                for opp_tss_val in opp_gene_tsss[lo_opp:hi_opp]:
                    opp_tss = int(opp_tss_val)
                    if strand == "+":
                        # Opposite Minus gene transcribes leftward; sense Plus PROMPT goes rightward
                        div_s = max(ws, opp_tss + 50)
                        div_e = min(we, opp_tss + 1000)
                    else:
                        # Opposite Plus gene transcribes rightward; sense Minus PROMPT goes leftward
                        div_s = max(ws, opp_tss - 1000)
                        div_e = min(we, opp_tss - 50)
                    if div_e - div_s < 150:
                        continue
                    ds0 = (div_s - ws) // COARSE_BIN_SIZE
                    ds1 = min(coarse_window_bins, (div_e - ws + COARSE_BIN_SIZE - 1) // COARSE_BIN_SIZE)
                    if ds1 - ds0 < 15:
                        continue
                    bg_mask = c_state[ds0:ds1] == 0
                    if rna_eff_10bp is not None:
                        bg_mask = bg_mask & (rna_eff_10bp[ds0:ds1] < 1.0)
                    act_rel = np.flatnonzero(bg_mask & (nasc_mean_10bp[ds0:ds1] >= min_bin_u))
                    if act_rel.size >= 4:
                        span_s = ds0 + int(act_rel[0])
                        span_e = ds0 + int(act_rel[-1]) + 1
                        if (span_e - span_s) >= 15 and float(np.max(nasc_mean_10bp[span_s:span_e])) >= min_pk_u:
                            fill_mask = c_state[span_s:span_e] == 0
                            c_state[span_s:span_e][fill_mask] = 3
                            tss_b_u = span_s if strand == "+" else (span_e - 1)
                            apply_gaussian_peak(c_tss, float(tss_b_u), COARSE_TSS_TES_SIGMA_BINS)

            # PRO-cap / PolyASite BED additions: ONLY mark if local RNA/nascent signal within ±150 bp
            for arr, tgt, kind in ((tss_sites, c_tss, "tss"), (tes_sites, c_tes, "tes")):
                if arr is not None and len(arr) > 0:
                    if kind == "tes" and rna_eff_10bp is None:
                        continue
                    lo = int(np.searchsorted(arr, ws, side="left"))
                    hi = int(np.searchsorted(arr, we, side="left"))
                    for p in arr[lo:hi]:
                        pi = int(p)
                        has_ev = (
                            _has_polyasite_dropoff(
                                rna_eff_10bp, ws, pi, strand, coarse_window_bins
                            )
                            if kind == "tes"
                            else _has_local_signal(
                                rna_eff_10bp,
                                nasc_mean_10bp,
                                ws,
                                pi - 150,
                                pi + 150,
                                coarse_window_bins,
                                mean_nnoise,
                                mean_nnorm,
                            )
                        )
                        if has_ev:
                            tb_p = (pi - ws) // COARSE_BIN_SIZE
                            apply_gaussian_peak(tgt, float(tb_p), COARSE_TSS_TES_SIGMA_BINS)
                            fine_targets.append((pi, kind))
                            # Also label active unannotated sense nascent eRNA/PROMPT starting at PRO-cap peak as State 3
                            if (
                                kind == "tss"
                                and nasc_mean_10bp is not None
                                and c_state[tb_p] == 0
                                and (
                                    rna_eff_10bp is None
                                    or float(np.max(rna_eff_10bp[max(0, tb_p - 5) : min(coarse_window_bins, tb_p + 6)])) < 1.0
                                )
                            ):
                                min_bin_u = max(1.5 * mean_nnoise, 0.15 * mean_nnorm)
                                min_pk_u = max(2.5 * mean_nnoise, 0.30 * mean_nnorm)
                                if strand == "+":
                                    u_s = tb_p
                                    u_e = min(coarse_window_bins, tb_p + 120)
                                    seg_u = nasc_mean_10bp[u_s:u_e]
                                    st_u = c_state[u_s:u_e]
                                    end_off = 0
                                    gap_run = 0
                                    act_cnt = 0
                                    for idx_u in range(len(seg_u)):
                                        if st_u[idx_u] != 0:
                                            break
                                        if seg_u[idx_u] >= min_bin_u:
                                            end_off = idx_u + 1
                                            gap_run = 0
                                            act_cnt += 1
                                        else:
                                            gap_run += 1
                                            if gap_run > 20:
                                                break
                                    if end_off >= 15 and act_cnt >= 4 and float(np.max(seg_u[:end_off])) >= min_pk_u:
                                        c_state[u_s : u_s + end_off] = 3
                                else:
                                    u_e = tb_p + 1
                                    u_s = max(0, u_e - 120)
                                    seg_u = nasc_mean_10bp[u_s:u_e][::-1]
                                    st_u = c_state[u_s:u_e][::-1]
                                    end_off = 0
                                    gap_run = 0
                                    act_cnt = 0
                                    for idx_u in range(len(seg_u)):
                                        if st_u[idx_u] != 0:
                                            break
                                        if seg_u[idx_u] >= min_bin_u:
                                            end_off = idx_u + 1
                                            gap_run = 0
                                            act_cnt += 1
                                        else:
                                            gap_run += 1
                                            if gap_run > 20:
                                                break
                                    if end_off >= 15 and act_cnt >= 4 and float(np.max(seg_u[:end_off])) >= min_pk_u:
                                        c_state[u_e - end_off : u_e] = 3

            # Inter-gene split labels: ONLY if BOTH genes active AND valley or distinct peaks
            sig_track = rna_eff_10bp if rna_eff_10bp is not None else nasc_mean_10bp
            for gi in range(len(genes) - 1):
                if not (gene_active[gi] and gene_active[gi + 1]):
                    continue
                gap_s = genes[gi]["end"]
                gap_e = genes[gi + 1]["start"]
                if 0 < (gap_e - gap_s) <= 2000:
                    s_mid = (gap_s + gap_e) // 2
                    if ws <= s_mid < we and sig_track is not None:
                        g1_b0 = max(0, (max(ws, gap_s - 300) - ws) // COARSE_BIN_SIZE)
                        g1_b1 = min(coarse_window_bins, max(g1_b0 + 1, (gap_s - ws) // COARSE_BIN_SIZE))
                        gap_b0 = max(0, (gap_s - ws) // COARSE_BIN_SIZE)
                        gap_b1 = min(coarse_window_bins, max(gap_b0 + 1, (gap_e - ws) // COARSE_BIN_SIZE))
                        g2_b0 = max(0, (gap_e - ws) // COARSE_BIN_SIZE)
                        g2_b1 = min(coarse_window_bins, max(g2_b0 + 1, (min(we, gap_e + 300) - ws) // COARSE_BIN_SIZE))
                        g1_pk = float(np.max(sig_track[g1_b0:g1_b1])) if g1_b1 > g1_b0 else 0.0
                        g2_pk = float(np.max(sig_track[g2_b0:g2_b1])) if g2_b1 > g2_b0 else 0.0
                        gap_min = float(np.min(sig_track[gap_b0:gap_b1])) if gap_b1 > gap_b0 else 0.0
                        thresh_pk = 1.0 if rna_eff_10bp is not None else (1.5 * mean_nnoise)
                        has_valley = gap_min < 0.75 * min(g1_pk, g2_pk)
                        has_distinct_peaks = (g1_pk >= thresh_pk) and (g2_pk >= thresh_pk)
                        if has_valley or has_distinct_peaks:
                            sb = (s_mid - ws) // COARSE_BIN_SIZE
                            c_split[max(0, sb - 1) : min(coarse_window_bins, sb + 2)] = 1.0
                            fine_targets.append((s_mid, "split"))

            # Mask unannotated expressed RNA and genuine strong unannotated nascent peaks (> 3.0x norm)
            # out of State 0 Background loss, keeping low/moderate nascent background (<= 3.0) as hard negatives.
            if rna_eff_10bp is not None:
                c_state_mask[(c_state == 0) & (rna_eff_10bp >= 1.0)] = 0.0
            if nasc_sense_max_10bp is not None:
                c_state_mask[(c_state == 0) & (nasc_sense_max_10bp > 3.0)] = 0.0

            if strand == "-":
                c_tss = c_tss[::-1].copy()
                c_tes = c_tes[::-1].copy()
                c_ttz = c_ttz[::-1].copy()
                c_split = c_split[::-1].copy()
                c_state = c_state[::-1].copy()
                c_state_mask = c_state_mask[::-1].copy()

            parent_coarse_idx = len(coarse_by_split[split])
            coarse_by_split[split].append(
                {
                    "coarse_x": cx.astype(np.float32),
                    "coarse_tss": c_tss,
                    "coarse_tes": c_tes,
                    "coarse_ttz": c_ttz,
                    "coarse_split": c_split,
                    "coarse_state": c_state,
                    "coarse_state_mask": c_state_mask,
                    "coarse_has_nascent": np.float32(1.0 if use_nasc else 0.0),
                    "chrom": norm_c,
                }
            )

            chosen_fine = _select_fine_windows_round_robin(
                fine_targets, max_windows=BOUNDARY_FINE_WINDOWS_CAP, min_dist=300
            )

            for center_bp, _kind in chosen_fine:
                fws = center_bp - FINE_HALF_WINDOW
                fwe = fws + FINE_WINDOW_LEN
                if use_rna:
                    if use_read_ds:
                        fsc, fac, fs5p, fe3p, fdon, facc = extract_rna_bam_window(
                            sub_bams,
                            norm_c,
                            fws,
                            fwe,
                            strand,
                            sub_modes,
                            1,
                            cache=hc,
                            downsample_frac=ds_frac,
                            downsample_seed=ds_seed,
                        )
                    elif already_ds_bams and ds_frac < 1.0:
                        fsc, fac, fs5p, fe3p, fdon, facc = extract_rna_bam_window(
                            sub_bams, norm_c, fws, fwe, strand, sub_modes, 1, cache=hc
                        )
                    else:
                        fsc, fac, fs5p, fe3p, fdon, facc = extract_rna_bam_window(
                            sub_bams, norm_c, fws, fwe, strand, sub_modes, 1, cache=hc
                        )
                        fsc = depth_dropout_fn(fsc, rng, df_r)
                        fac = depth_dropout_fn(fac, rng, df_r)
                        fs5p = depth_dropout_fn(fs5p, rng, df_r)
                        fe3p = depth_dropout_fn(fe3p, rng, df_r)
                        fdon = depth_dropout_fn(fdon, rng, df_r)
                        facc = depth_dropout_fn(facc, rng, df_r)
                else:
                    fsc = fac = fs5p = fe3p = fdon = facc = None

                if use_nasc:
                    f_ext_ws = max(0, fws - 2000)
                    f_ext_we = fwe + 2000
                    f_left = fws - f_ext_ws
                    fns_ext, _ = extract_nascent_window(
                        sub_nasc, norm_c, f_ext_ws, f_ext_we, strand, 1, cache=hc
                    )
                    _, fna = extract_nascent_window(
                        sub_nasc, norm_c, fws, fwe, strand, 1, cache=hc
                    )
                    fns_ext = depth_dropout_fn(fns_ext, rng, df_n)
                    fna = depth_dropout_fn(fna, rng, df_n)
                else:
                    fns_ext = fna = None
                    f_left = 0

                fx = extract_boundary_fine_features(
                    win_len=FINE_WINDOW_LEN,
                    strand=strand,
                    rna_sense_cov_1bp=fsc,
                    rna_anti_cov_1bp=fac,
                    rna_starts_5p_1bp=fs5p,
                    rna_ends_3p_1bp=fe3p,
                    rna_donors_1bp=fdon,
                    rna_acceptors_1bp=facc,
                    rna_norms=sub_norms_eff,
                    rna_mu_bgs=sub_bgs_eff,
                    rna_pre_mrna_ratios=sub_pre_mrna,
                    nasc_sense_ext_1bp=fns_ext,
                    nasc_anti_1bp=fna,
                    nasc_ext_offset=f_left,
                    nasc_norms=sub_nnorms_eff,
                    has_nascent=use_nasc,
                    is_single_nt_proseq=is_single_nt,
                    canonical_5p_to_3p=True,
                )

                ftss = np.zeros(FINE_WINDOW_LEN, dtype=np.float32)
                ftes = np.zeros(FINE_WINDOW_LEN, dtype=np.float32)
                fsplit = np.zeros(FINE_WINDOW_LEN, dtype=np.float32)

                for pos_bp, pk in fine_targets:
                    if fws <= pos_bp < fwe:
                        off = pos_bp - fws
                        if pk == "tss":
                            apply_gaussian_peak(ftss, float(off), FINE_TSS_TES_SIGMA_BP)
                        elif pk == "tes":
                            apply_gaussian_peak(ftes, float(off), FINE_TSS_TES_SIGMA_BP)
                        elif pk == "split":
                            lo = max(0, off - 5)
                            hi = min(FINE_WINDOW_LEN, off + 6)
                            fsplit[lo:hi] = 1.0

                if strand == "-":
                    ftss = ftss[::-1].copy()
                    ftes = ftes[::-1].copy()
                    fsplit = fsplit[::-1].copy()

                b_genomic = max(0, min(coarse_window_bins - 1, (center_bp - ws) // COARSE_BIN_SIZE))
                center_bin_canon = (
                    (coarse_window_bins - 1 - b_genomic) if strand == "-" else b_genomic
                )

                fine_by_split[split].append(
                    {
                        "fine_x": fx.astype(np.float32),
                        "fine_tss": ftss,
                        "fine_tes": ftes,
                        "fine_split": fsplit,
                        "parent_coarse_idx": np.int32(parent_coarse_idx),
                        "center_bin": np.int32(center_bin_canon),
                        "chrom": norm_c,
                    }
                )
    finally:
        if local_cache is not None:
            local_cache.close()

    return coarse_by_split, fine_by_split


def _estimate_ttz_bin(
    nasc_10bp: Optional[np.ndarray],
    ws: int,
    tes_pos: int,
    strand: str,
    noise_floor: float,
    n_bins: int,
) -> int:
    """Locate downstream nascent termination drop-off using 100-bp smoothed 10-bp bins."""
    if nasc_10bp is None:
        return tes_pos + 400 if strand == "+" else max(0, tes_pos - 400)
    kernel = np.ones(10, dtype=np.float32) / 10.0
    smoothed = np.convolve(nasc_10bp.astype(np.float32), kernel, mode="same")
    tes_b = (tes_pos - ws) // COARSE_BIN_SIZE
    if strand == "+":
        b0 = max(0, min(n_bins - 1, tes_b))
        b1 = min(n_bins, b0 + 400)
        body_slice = smoothed[max(0, b0 - 30) : max(1, b0)]
        body_lvl = float(np.mean(body_slice)) if body_slice.size > 0 else 0.0
        thresh = max(noise_floor, 0.15 * body_lvl)
        quiet_run = 0
        seen_active = False
        for b in range(b0, b1):
            if float(smoothed[b]) > thresh:
                seen_active = True
                quiet_run = 0
            else:
                quiet_run += 1
                if seen_active and quiet_run >= 10:
                    return ws + max(b0 + 1, b - 9) * COARSE_BIN_SIZE
        return tes_pos + 200
    else:
        b0 = max(0, min(n_bins - 1, tes_b))
        b1 = max(0, b0 - 400)
        body_slice = smoothed[b0 : min(n_bins, b0 + 30)]
        body_lvl = float(np.mean(body_slice)) if body_slice.size > 0 else 0.0
        thresh = max(noise_floor, 0.15 * body_lvl)
        quiet_run = 0
        seen_active = False
        for b in range(b0, b1 - 1, -1):
            if float(smoothed[b]) > thresh:
                seen_active = True
                quiet_run = 0
            else:
                quiet_run += 1
                if seen_active and quiet_run >= 10:
                    return ws + min(b0 - 1, b + 9) * COARSE_BIN_SIZE
        return max(0, tes_pos - 200)


# ---------------------------------------------------------------------------
# Real PathScorerNet Shard Extraction (--write-candidates + truth GTF)
# ---------------------------------------------------------------------------


def _single_exon_jaccard(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    if inter == 0:
        return 0.0
    union = max(a[1], b[1]) - min(a[0], b[0])
    return float(inter) / float(max(1, union))


def _single_exon_reciprocal_overlap(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    if inter == 0:
        return 0.0
    len_a = max(1, a[1] - a[0])
    len_b = max(1, b[1] - b[0])
    return float(inter) / float(max(len_a, len_b))


def _classify_biotype_dict(tx: Dict[str, Any]) -> str:
    attrs = tx.get("attrs") or {}
    gt = str(tx.get("gene_type") or attrs.get("gene_type") or attrs.get("gene_biotype") or "").strip()
    tt = str(tx.get("transcript_type") or attrs.get("transcript_type") or attrs.get("transcript_biotype") or "").strip()
    if gt.lower() == "lncrna" or tt.lower() == "lncrna":
        return "lncRNA"
    if gt.lower() == "protein_coding" or (not gt and tt.lower() == "protein_coding"):
        return "protein_coding"
    return "other"


def _biotype_weight(biotype: str) -> float:
    return 2.0 if biotype == "lncRNA" else 1.0


def _label_candidate_vs_truth(
    cand: Dict[str, Any],
    truth_intron_chains: Any,
    truth_single_exons: Dict[Tuple[str, str], Sequence[Any]],
    *,
    pacbio_intron_chains: Optional[set[Tuple[str, str, Tuple[Tuple[int, int], ...]]]] = None,
) -> Tuple[float, float]:
    """Label a scorer candidate against GENCODE truth & PacBio Iso-Seq chains.

    Returns `(label, sample_weight)`:
      - Multi-exon (`len(introns) >= 1`): exact intron-chain match -> `(1.0, 1.0)` (or dict weight);
        GENCODE-negative matching PacBio Iso-Seq intron chain -> `(0.0, 0.0)` (masked);
        other GENCODE-negative -> `(0.0, 1.0)`.
      - Single-exon (`len(introns) == 0`): reciprocal overlap `ov / max(len_p, len_r)`:
        `>= 0.50` -> `(1.0, 1.0)` (or entry weight);
        `[0.20, 0.50)` or `>= 80%` subfragment of giant `>= 5 kb` SE -> `(0.0, 0.0)` (masked);
        `< 0.20` -> `(0.0, 1.0)`.
    """
    exons = cand.get("exons") or []
    if not exons:
        return 0.0, 0.0
    chrom = cand["chrom"]
    strand = cand["strand"]
    introns = tuple(cand["introns"])
    strands = ("+", "-") if strand == "." else (strand,)

    if len(introns) >= 1:
        is_dict = isinstance(truth_intron_chains, dict)
        best_w = -1.0
        for st in strands:
            key = (chrom, st, introns)
            if is_dict:
                meta = truth_intron_chains.get(key)
                if meta is not None:
                    w = float(meta.get("weight", 1.0)) if isinstance(meta, dict) else float(meta)
                    if w > best_w:
                        best_w = w
            elif key in truth_intron_chains:
                best_w = max(best_w, 1.0)
        if best_w >= 0.0:
            return 1.0, best_w

        if pacbio_intron_chains:
            for st in strands:
                if (chrom, st, introns) in pacbio_intron_chains:
                    return 0.0, 0.0
        return 0.0, 1.0

    c_span = exons[0]
    c_len = max(1, int(c_span[1]) - int(c_span[0]))
    max_ov = 0.0
    best_pos_key = (-1.0, -1.0)
    giant_se_contained = False
    for st in strands:
        for entry in truth_single_exons.get((chrom, st), ()):
            if isinstance(entry, dict):
                t_span = tuple(entry["span"])
                t_w = float(entry.get("weight", 1.0))
            elif len(entry) >= 3:
                t_span = (int(entry[0]), int(entry[1]))
                t_w = float(entry[2])
            else:
                t_span = (int(entry[0]), int(entry[1]))
                t_w = 1.0
            ov = _single_exon_reciprocal_overlap(c_span, t_span)
            if ov > max_ov:
                max_ov = ov
            if ov >= 0.50 and (t_w, ov) > best_pos_key:
                best_pos_key = (t_w, ov)
            t_len = max(1, int(t_span[1]) - int(t_span[0]))
            if c_len >= 1000 and t_len >= 5000:
                ov_bp = max(0, min(int(c_span[1]), int(t_span[1])) - max(int(c_span[0]), int(t_span[0])))
                if (ov_bp / float(c_len)) >= 0.80:
                    giant_se_contained = True

    if max_ov >= 0.50:
        return 1.0, float(best_pos_key[0])
    if max_ov >= 0.20 or giant_se_contained:
        return 0.0, 0.0
    return 0.0, 1.0


def _overhang_bucket(min_overhang: int) -> int:
    """Exact mirror of `src/sketch/rna.rs::overhang_bucket` (8 histogram bins)."""
    if min_overhang <= 1:
        return 0
    if min_overhang <= 3:
        return 1
    if min_overhang <= 5:
        return 2
    if min_overhang <= 7:
        return 3
    if min_overhang <= 11:
        return 4
    if min_overhang <= 15:
        return 5
    if min_overhang <= 23:
        return 6
    return 7


def _measure_candidate_bam_stats(
    cand: Dict[str, Any],
    rna_bams: Sequence[Path],
    rna_calibs: Sequence[Dict[str, Any]],
    cache: Optional[HandleCache] = None,
    *,
    downsample_frac: float = 1.0,
    downsample_seed: int = DEFAULT_DOWNSAMPLE_SEED,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    List[float],
    List[float],
    List[float],
    List[float],
    List[float],
    List[float],
    np.ndarray,
    float,
    float,
]:
    """Extract per-exon cov, cv, adj_intron_cov, junction stats, locus_bg, and flank coverage drops."""
    exons = cand["exons"]
    k = len(exons)
    n_rna = len(rna_bams)
    chrom = cand["chrom"]
    strand = cand["strand"]
    tx_s = exons[0][0]
    tx_e = exons[-1][1]

    exon_cov = np.zeros((k, n_rna), dtype=np.float32)
    exon_cov_cv = np.zeros((k, n_rna), dtype=np.float32)
    exon_adj_intron = np.zeros((k, n_rna), dtype=np.float32)
    junc_counts = np.zeros((max(0, k - 1), n_rna), dtype=np.float32)
    junc_overhangs: List[List[int]] = [[] for _ in range(max(0, k - 1))]
    locus_bg = np.array([float(c["mu_bg"]) for c in rna_calibs], dtype=np.float32)
    left_flank_cov = np.zeros(n_rna, dtype=np.float32)
    right_flank_cov = np.zeros(n_rna, dtype=np.float32)

    intron_set = {(exons[i][1], exons[i + 1][0]): i for i in range(k - 1)}
    fl_w = 200
    span_s = max(0, tx_s - fl_w)
    span_e = tx_e + fl_w

    local_cache = HandleCache() if cache is None else None
    hc = cache if cache is not None else local_cache
    assert hc is not None
    try:
        for s_idx, bpath in enumerate(rna_bams):
            mode = rna_calibs[s_idx]["strand_mode"]
            sam = hc.get_bam(bpath)
            ref = _resolve_sam_ref(sam, chrom)
            if ref is None:
                continue
            ref_len = sam.get_reference_length(ref)
            qs = max(0, span_s)
            qe = min(ref_len, span_e)
            if qe <= qs:
                continue

            exon_bufs = [np.zeros(max(1, ee - es), dtype=np.float32) for es, ee in exons]
            intron_means: List[float] = [0.0] * max(0, k - 1)
            intron_bufs = [
                np.zeros(max(1, exons[i + 1][0] - exons[i][1]), dtype=np.float32)
                for i in range(k - 1)
            ]
            left_s = max(0, tx_s - fl_w)
            left_len = max(1, tx_s - left_s)
            right_e = min(ref_len, tx_e + fl_w)
            right_len = max(1, right_e - tx_e)
            left_bp = 0.0
            right_bp = 0.0

            for read in sam.fetch(ref, qs, qe):
                if (
                    read.is_unmapped
                    or read.is_secondary
                    or read.is_supplementary
                    or read.is_qcfail
                    or read.is_duplicate
                    or read.mapping_quality < 1
                ):
                    continue
                if downsample_frac < 1.0 and not deterministic_keep_qname(
                    read.query_name, downsample_frac, downsample_seed
                ):
                    continue
                ro = _read_raw_orient(read)
                r_strand = _resolve_read_strand(ro, mode, strand)
                if strand != "." and mode != "unstranded" and r_strand != strand:
                    continue
                nh = read.get_tag("NH") if read.has_tag("NH") else 1
                w = 1.0 / max(1, int(nh))
                blocks = read.get_blocks()

                for bs, be in blocks:
                    if bs < tx_s and be > left_s:
                        left_bp += w * float(min(tx_s, be) - max(left_s, bs))
                    if bs < right_e and be > tx_e:
                        right_bp += w * float(min(right_e, be) - max(tx_e, bs))
                    for ei, (es, ee) in enumerate(exons):
                        cs = max(es, bs)
                        ce = min(ee, be)
                        if cs < ce:
                            exon_bufs[ei][cs - es : ce - es] += w
                    for ii in range(k - 1):
                        is_, ie = exons[ii][1], exons[ii + 1][0]
                        cs = max(is_, bs)
                        ce = min(ie, be)
                        if cs < ce:
                            intron_bufs[ii][cs - is_ : ce - is_] += w

                for bi in range(len(blocks) - 1):
                    pair = (blocks[bi][1], blocks[bi + 1][0])
                    if pair in intron_set:
                        ji = intron_set[pair]
                        junc_counts[ji, s_idx] += w
                        lo = blocks[bi][1] - blocks[bi][0]
                        ro_h = blocks[bi + 1][1] - blocks[bi + 1][0]
                        junc_overhangs[ji].append(_overhang_bucket(min(lo, ro_h)))

            left_flank_cov[s_idx] = left_bp / float(left_len)
            right_flank_cov[s_idx] = right_bp / float(right_len)
            for ei in range(k):
                eb = exon_bufs[ei]
                mu = float(np.mean(eb))
                exon_cov[ei, s_idx] = mu
                if eb.size > 1:
                    exon_cov_cv[ei, s_idx] = float(np.std(eb)) / (mu + 1e-3)
            for ii in range(k - 1):
                ib = intron_bufs[ii]
                if ib.size > 100:
                    intron_means[ii] = float(np.mean(ib[50:-50]))
                else:
                    intron_means[ii] = float(np.mean(ib))
            for ei in range(k):
                adj = []
                if ei > 0:
                    adj.append(intron_means[ei - 1])
                if ei < k - 1:
                    adj.append(intron_means[ei])
                exon_adj_intron[ei, s_idx] = float(np.mean(adj)) if adj else locus_bg[s_idx]
    finally:
        if local_cache is not None:
            local_cache.close()

    weights = np.mean(exon_cov, axis=0) if k > 0 else np.zeros(n_rna, dtype=np.float32)
    present_probs = np.zeros(n_rna, dtype=np.float32)
    for s in range(n_rna):
        mu_bg = max(1e-4, float(rna_calibs[s]["mu_bg"]))
        snr = float(weights[s]) / mu_bg
        present_probs[s] = float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, snr - 2.0)))))

    # Unconditional RNA edge drop-off SNR at left/right transcript boundaries
    mean_bg = max(0.05, float(np.mean(locus_bg))) if n_rna > 0 else 0.05
    c_first = float(np.mean(exon_cov[0])) if k > 0 else 0.0
    c_last = float(np.mean(exon_cov[-1])) if k > 0 else 0.0
    lf = float(np.mean(left_flank_cov)) if n_rna > 0 else 0.0
    rf = float(np.mean(right_flank_cov)) if n_rna > 0 else 0.0
    left_snr = (c_first - lf) / max(0.2, lf + mean_bg)
    right_snr = (c_last - rf) / max(0.2, rf + mean_bg)

    j_sup: List[float] = []
    j_ent: List[float] = []
    j_phase: List[float] = []
    j_act: List[float] = []
    for ji in range(max(0, k - 1)):
        tot = float(np.sum(junc_counts[ji]))
        j_sup.append(tot)
        if len(junc_overhangs[ji]) > 1:
            counts = np.bincount(np.asarray(junc_overhangs[ji], dtype=np.int64), minlength=8)
            p = counts[counts > 0].astype(np.float64)
            p /= np.sum(p)
            h_val = float(-np.sum(p * np.log(p)))
            j_ent.append(float(max(0.0, min(1.0, h_val / math.log(8.0)))))
        else:
            j_ent.append(0.0)
        j_phase.append(1.0 if tot >= 2.0 else 0.0)
        j_act.append(float(np.mean(junc_counts[ji] >= 1.0)) if n_rna > 0 else 0.0)

    return (
        exon_cov,
        exon_cov_cv,
        exon_adj_intron,
        j_sup,
        j_ent,
        j_phase,
        j_act,
        weights.tolist(),
        present_probs.tolist(),
        locus_bg,
        left_snr,
        right_snr,
    )


def _compute_candidate_nascent_and_priors(
    *,
    cand: Dict[str, Any],
    sub_nasc: Sequence[Dict[str, Any]],
    use_nasc: bool,
    weights: Sequence[float],
    exon_cov: np.ndarray,
    exon_adj_in: np.ndarray,
    locus_bg: np.ndarray,
    redundant_with_higher_cov_sibling: bool,
    left_snr: float,
    right_snr: float,
    cache: HandleCache,
) -> Tuple[float, float, Optional[int], Optional[float], float, float, float]:
    """Compute nascent metrics & boundary/MDL priors strictly from observables (ZERO label leakage)."""
    exons = cand["exons"]
    chrom = cand["chrom"]
    strand = cand["strand"]
    attrs = cand.get("attrs", {})
    tx_s, tx_e = exons[0][0], exons[-1][1]

    nasc_rate = 0.0
    pause_idx = 0.0
    ttz_end: Optional[int] = None
    tss_pause_dist: Optional[float] = None
    nasc_pause_boost = 0.0

    if use_nasc and strand in ("+", "-") and len(sub_nasc) > 0:
        ws = max(0, ((tx_s - 500) // COARSE_BIN_SIZE) * COARSE_BIN_SIZE)
        we = ((tx_e + 2000 + COARSE_BIN_SIZE - 1) // COARSE_BIN_SIZE) * COARSE_BIN_SIZE
        ns, _ = extract_nascent_window(sub_nasc, chrom, ws, we, strand, COARSE_BIN_SIZE, cache=cache)
        nnorms = np.asarray([max(1e-3, float(s["active_uq_norm"])) for s in sub_nasc])[:, None]
        mean_ns = np.mean(ns / nnorms, axis=0)
        mean_nf = float(np.mean([float(s["noise_floor"]) / max(1e-3, float(s["active_uq_norm"])) for s in sub_nasc]))
        tss_pos = tx_s if strand == "+" else tx_e
        tes_pos = tx_e if strand == "+" else tx_s
        tss_b = max(0, min(len(mean_ns) - 1, (tss_pos - ws) // COARSE_BIN_SIZE))

        if strand == "+":
            p_slice = mean_ns[tss_b : min(len(mean_ns), tss_b + 15)]
            b_slice = mean_ns[min(len(mean_ns), tss_b + 15) : min(len(mean_ns), (tx_e - ws) // COARSE_BIN_SIZE)]
        else:
            p_slice = mean_ns[max(0, tss_b - 15) : tss_b + 1]
            b_slice = mean_ns[max(0, (tx_s - ws) // COARSE_BIN_SIZE) : max(0, tss_b - 15)]

        nasc_rate = float(np.mean(b_slice)) if b_slice.size > 0 else float(np.mean(mean_ns))
        p_peak = float(np.max(p_slice)) if p_slice.size > 0 else 0.0
        pause_idx = p_peak / max(0.05, nasc_rate)
        if p_slice.size > 0 and p_peak > max(0.1, 1.5 * mean_nf):
            peak_off = int(np.argmax(p_slice))
            tss_pause_dist = float((peak_off if strand == "+" else (len(p_slice) - 1 - peak_off)) * COARSE_BIN_SIZE)
            nasc_pause_boost = 0.5 * math.log1p(pause_idx)
        ttz_end = _estimate_ttz_bin(mean_ns, ws, tes_pos, strand, mean_nf, len(mean_ns))

    tss_snr = (right_snr if strand == "-" else left_snr) + nasc_pause_boost
    tes_snr = left_snr if strand == "-" else right_snr

    if "p_tss" in attrs:
        p_tss = float(attrs["p_tss"])
    else:
        p_tss = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, 0.8 * tss_snr - 0.5))))

    if "p_tes" in attrs:
        p_tes = float(attrs["p_tes"])
    else:
        p_tes = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, 0.8 * tes_snr - 0.5))))

    if "delta_mdl" in attrs:
        try:
            val = float(attrs["delta_mdl"])
            delta_mdl = val if math.isfinite(val) else 0.0
        except ValueError:
            delta_mdl = 0.0
    else:
        # Purely label-free observable NLL-gain proxy avoiding k=1 sign inversion
        mean_ex = float(np.mean(exon_cov)) if exon_cov.size > 0 else 0.0
        mean_in = float(np.mean(exon_adj_in)) if exon_adj_in.size > 0 else 0.0
        mean_bg_l = float(np.mean(locus_bg)) if locus_bg.size > 0 else 0.05
        contrast_ratio = mean_ex / max(0.05, mean_in + mean_bg_l)
        contrast_factor = min(2.0, max(0.05, math.log1p(contrast_ratio) / math.log1p(10.0)))
        exon_len_sum = float(sum(max(0, ee - es) for es, ee in exons))
        w_sum = float(sum(max(0.0, float(w)) for w in weights))
        red_factor = 0.15 if redundant_with_higher_cov_sibling else 1.0
        delta_mdl = -w_sum * (exon_len_sum / 200.0) * contrast_factor * red_factor

    return nasc_rate, pause_idx, ttz_end, tss_pause_dist, p_tss, p_tes, delta_mdl


def _compute_cohort_tpm_per_sample(
    weights: Sequence[float],
    attrs: Dict[str, str],
    total_gtf_cov: float,
) -> List[float]:
    n_rna = len(weights)
    if n_rna == 0:
        return []
    pos_w = [max(0.0, float(w)) for w in weights]
    mean_all_w = sum(pos_w) / float(n_rna)
    if "TPM" in attrs and mean_all_w > 0.0:
        try:
            cand_tpm = max(0.0, float(attrs["TPM"]))
            if math.isfinite(cand_tpm):
                return [cand_tpm * (w / mean_all_w) for w in pos_w]
        except ValueError:
            pass
    denom = max(1.0, total_gtf_cov) if total_gtf_cov > 0.0 else max(1.0, sum(pos_w))
    return [(w / denom) * 1_000_000.0 for w in pos_w]


def _is_redundant_with_higher_cov_sibling(
    cand: Dict[str, Any],
    chrom_cands: Sequence[Dict[str, Any]],
    weights: Sequence[float],
) -> bool:
    """Purely label-free check on candidate-list overlap: cov < 0.35 * max_overlapping_cand_cov."""
    attrs = cand.get("attrs", {})
    cand_cov = float(attrs["cov"]) if "cov" in attrs else (float(np.mean(weights)) if len(weights) > 0 else 0.0)
    tx_s = cand["start"]
    tx_e = cand["end"]
    strand = cand["strand"]
    tid = cand.get("transcript_id")
    max_ov_cov = 0.0
    for other in chrom_cands:
        if other.get("transcript_id") == tid:
            continue
        if strand != "." and other["strand"] != "." and other["strand"] != strand:
            continue
        if other["start"] < tx_e and other["end"] > tx_s:
            o_cov = float(other.get("attrs", {}).get("cov", 0.0))
            if o_cov > max_ov_cov:
                max_ov_cov = o_cov
    return max_ov_cov > 0.0 and cand_cov < 0.35 * max_ov_cov


def _compute_locus_bg_ratio_matched(
    weights: Sequence[float],
    locus_bg: np.ndarray,
    rna_mu_bgs: Sequence[float],
    *,
    strand: str = ".",
    exons: Sequence[Tuple[int, int]] = (),
    probs: Optional[Sequence[float]] = None,
    junc_supports: Optional[Sequence[float]] = None,
) -> float:
    """Match Rust `compute_locus_bg_ratio` (`src/score/features.rs:830-869`)."""
    if strand not in (".", "Unstranded", "unstranded", "") and len(exons) >= 2:
        if junc_supports is None or any(float(js) > 0.0 for js in junc_supports):
            return 1.0
    n_rna = len(rna_mu_bgs)
    if len(weights) == 0 or n_rna == 0 or len(locus_bg) == 0:
        return 1.0

    active = [
        s
        for s in range(n_rna)
        if (
            (probs is not None and s < len(probs) and float(probs[s]) >= 0.5)
            or (s < len(weights) and max(0.0, float(weights[s])) >= 0.25)
        )
    ]
    indices = active if active else list(range(n_rna))

    ratios: List[float] = []
    for s in indices:
        w_s = max(0.0, float(weights[s])) if s < len(weights) else 0.0
        loc_bg = float(locus_bg[s]) if s < len(locus_bg) else 0.0
        gen_bg = max(0.05, float(rna_mu_bgs[s]))
        if (not math.isfinite(loc_bg)) or loc_bg <= 0.0 or w_s >= 4.0 * loc_bg or loc_bg <= 2.0 * gen_bg:
            ratios.append(1.0)
        else:
            ratios.append(max(1.0, loc_bg / gen_bg))
    return max(1.0, float(np.median(ratios))) if ratios else 1.0


def extract_real_scorer_samples(
    *,
    cohort: Dict[str, Any],
    candidates_gtf: Path,
    truth_by_chrom: Dict[str, List[Dict[str, Any]]],
    rna_bams: Sequence[Path],
    rna_calibs: Sequence[Dict[str, Any]],
    nasc_sources: Sequence[Dict[str, Any]],
    fasta_provider: Optional[FastaProvider],
    rng: np.random.Generator,
    sample_regime_fn: Callable[[np.random.Generator, bool], str],
    max_candidates: Optional[int] = None,
    augment_hard_negatives: bool = True,
    cache: Optional[HandleCache] = None,
    rust_calib_json: Optional[Path | str] = None,
    pacbio_gtfs: Optional[Sequence[Path | str] | Path | str] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Build real PathScorerNet shards from `confluence --write-candidates` GTF + real BAMs + truth."""
    assert_allowed_cell_line(cohort.get("cell_line"), "real_scorer")
    _validate_cohort_anti_leakage(
        cohort,
        rna_bams=rna_bams,
        nasc_sources=nasc_sources,
        context="real_scorer",
    )
    cands_by_chrom = parse_gtf_transcripts(candidates_gtf, reject_test_chroms=True)
    for ch in cands_by_chrom.keys():
        assert_not_test_chrom(ch, "real_scorer:cands_by_chrom")

    calib_json_path = rust_calib_json if rust_calib_json is not None else cohort.get("rust_calib_json")
    if calib_json_path:
        rna_calibs, nasc_sources = resolve_calibs_from_rust_json(calib_json_path, rna_bams, nasc_sources)
    else:
        rna_calibs = [
            {
                **c,
                "pre_mrna_ratio": float(
                    c.get(
                        "pre_mrna_ratio",
                        TOTAL_RNA_PRE_MRNA_MIN
                        if (i < len(rna_bams) and is_total_rna_sample(rna_bams[i], c))
                        else 0.02,
                    )
                ),
            }
            for i, c in enumerate(rna_calibs)
        ]

    truth_intron_chains: Dict[Tuple[str, str, Tuple[Tuple[int, int], ...]], Dict[str, Any]] = {}
    truth_single_exons: Dict[Tuple[str, str], List[Tuple[int, int, float]]] = {}
    for ch, txs in truth_by_chrom.items():
        if ch not in TRAIN_CHROMS and ch not in VAL_CHROMS:
            continue
        for t in txs:
            biotype = _classify_biotype_dict(t)
            # Uniform 1.0 weight for valid TPs/FPs (no 1/sqrt(n_iso) high-isoform downweighting),
            # (preserving 0.0 masking for PacBio novel chains & partial/giant SE overlaps).
            cand_w = 1.0
            if len(t["introns"]) >= 1:
                key = (ch, t["strand"], tuple(t["introns"]))
                if key not in truth_intron_chains:
                    truth_intron_chains[key] = {"weight": cand_w, "biotype": biotype}
            else:
                truth_single_exons.setdefault((ch, t["strand"]), []).append(
                    (t["exons"][0][0], t["exons"][0][1], cand_w)
                )

    pb_raw = pacbio_gtfs if pacbio_gtfs is not None else (cohort.get("pacbio_gtfs") or cohort.get("pacbio_gtf"))
    if pb_raw is None:
        pb_paths: List[Path] = []
    elif isinstance(pb_raw, (str, Path)):
        pb_paths = [Path(pb_raw)]
    else:
        pb_paths = [Path(p) for p in pb_raw if p]

    pacbio_intron_chains: set[Tuple[str, str, Tuple[Tuple[int, int], ...]]] = set()
    for pb_path in pb_paths:
        pb_by_chrom = parse_gtf_transcripts(pb_path, allowed_chroms=TRAIN_CHROMS | VAL_CHROMS)
        for ch, pb_txs in pb_by_chrom.items():
            for pt in pb_txs:
                if len(pt["introns"]) >= 1:
                    pacbio_intron_chains.add((ch, pt["strand"], tuple(pt["introns"])))

    ds_frac = float(cohort.get("downsample_frac", 1.0))
    ds_seed = int(cohort.get("downsample_seed", DEFAULT_DOWNSAMPLE_SEED))
    already_ds_bams = bool(cohort.get("already_downsampled_bams", False))
    use_in_memory_ds = (ds_frac < 1.0) and (not already_ds_bams) and (len(rna_bams) > 0)
    if use_in_memory_ds:
        rna_calibs = [scale_rna_calib_for_downsample(c, ds_frac) for c in rna_calibs]

    out: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": []}
    rna_norms = [float(c["norm_factor"]) for c in rna_calibs]
    rna_mu_bgs = [float(c["mu_bg"]) for c in rna_calibs]
    rna_mapped_bps = [float(c.get("mapped_bp", 0.0)) for c in rna_calibs]
    rna_active_chrom_bps = [float(c.get("active_chrom_bp", 0.0)) for c in rna_calibs]
    rna_pre_mrna_ratios = [
        float(
            c.get(
                "pre_mrna_ratio",
                TOTAL_RNA_PRE_MRNA_MIN
                if (i < len(rna_bams) and is_total_rna_sample(rna_bams[i], c))
                else 0.02,
            )
        )
        for i, c in enumerate(rna_calibs)
    ]

    # Cohort-wide total coverage from full cands_by_chrom before subsampling
    total_gtf_cov = 0.0
    all_cands: List[Tuple[str, Dict[str, Any]]] = []
    for ch, c_list in sorted(cands_by_chrom.items()):
        sp = classify_chrom_split(ch)
        for c in c_list:
            total_gtf_cov += max(0.0, float(c.get("attrs", {}).get("cov", 0.0)))
            if sp is not None:
                all_cands.append((sp, c))

    # Partition into connected overlapping (chrom, strand, [start, end)) loci BEFORE any subsampling
    flat_cands = [c for _, c in all_cands]
    _, raw_groups = partition_loci_sweepline(flat_cands)

    # Label-free whole-locus stratification without the legacy 25% SE-only subsampling cap
    if max_candidates is not None and len(all_cands) > max_candidates:
        multi_groups = [g for g in raw_groups if any(len(all_cands[i][1]["exons"]) >= 2 for i in g)]
        single_groups = [g for g in raw_groups if not any(len(all_cands[i][1]["exons"]) >= 2 for i in g)]

        n_single_cands = sum(len(g) for g in single_groups)
        target_single_cands = min(n_single_cands, int(round(0.40 * max_candidates)))
        target_multi_cands = max(0, max_candidates - target_single_cands)
        sel_groups: List[List[int]] = []
        used_cands = 0

        def _take_whole_loci(pool: List[List[int]], budget: int) -> None:
            nonlocal used_cands
            if not pool or budget <= 0:
                return
            avg_sz = max(1.0, sum(len(g) for g in pool) / float(len(pool)))
            est_loci = max(1, int(round(budget / avg_sz)))
            step = max(1, len(pool) // est_loci)
            taken_here = 0
            for g in pool[::step]:
                if taken_here > 0 and taken_here + len(g) > budget:
                    continue
                sel_groups.append(g)
                taken_here += len(g)
                used_cands += len(g)
                if taken_here >= budget:
                    break

        _take_whole_loci(single_groups, target_single_cands)
        _take_whole_loci(multi_groups, max(target_multi_cands, max_candidates - used_cands))
        if used_cands < max_candidates:
            chosen_ids = {id(g) for g in sel_groups}
            for g in single_groups + multi_groups:
                if id(g) in chosen_ids:
                    continue
                if used_cands > 0 and used_cands + len(g) > max_candidates:
                    continue
                sel_groups.append(g)
                chosen_ids.add(id(g))
                used_cands += len(g)
                if used_cands >= max_candidates:
                    break
        sel_groups.sort(key=lambda g: (all_cands[g[0]][1]["chrom"], all_cands[g[0]][1]["start"]))
        selected_groups = sel_groups
    else:
        selected_groups = raw_groups

    selected_tids = (all_cands[i][1]["transcript_id"] for g in selected_groups for i in g)
    feat_map = (
        {}
        if use_in_memory_ds
        else parse_gtf_feat_comments(
            candidates_gtf,
            allowed_tids=selected_tids,
        )
    )

    target_gdim = (
        PATH_GLOBAL_EXTENDED_DIM
        if any(v[1].shape == (PATH_GLOBAL_EXTENDED_DIM,) for v in feat_map.values())
        else PATH_GLOBAL_DIM
    )

    def _upgrade_to_target_gdim(
        g_in: np.ndarray,
        dn_in: np.ndarray,
        bg_r: float,
        *,
        chrom_s: str,
        start_i: int,
        end_i: int,
        strand_s: str,
        seq_p: Optional[Any],
    ) -> np.ndarray:
        if g_in.shape[0] == target_gdim:
            return g_in
        g_out = np.zeros(target_gdim, dtype=np.float32)
        g_out[: g_in.shape[0]] = g_in
        if target_gdim == PATH_GLOBAL_EXTENDED_DIM:
            g_out[36:40] = dn_in[:4]
            if seq_p is not None:
                g_out[43] = fasta_pas_vs_atract_contrast(seq_p, chrom_s, start_i, end_i, strand_s)
            bg_c = min(1e9, max(1.0, float(bg_r))) if math.isfinite(bg_r) else 1.0
            g_out[46] = np.float32(math.log(bg_c))
            g_out[47] = np.float32(math.log1p(float(len(rna_calibs))))
        return g_out

    local_cache: Optional[HandleCache] = None
    hc = cache
    try:
        for locus_lid, grp in enumerate(selected_groups):
            # Locus-level modality dropout (all siblings in a locus share cohort modality)
            regime = sample_regime_fn(rng, False)
            use_fasta_locus = bool(rng.random() < 0.75)
            sp = all_cands[grp[0]][0]
            locus_recs: List[Dict[str, Any]] = []

            for cand_idx in grp:
                cand_sp, cand = all_cands[cand_idx]
                assert cand_sp == sp
                y_lbl, sample_w = _label_candidate_vs_truth(
                    cand,
                    truth_intron_chains,
                    truth_single_exons,
                    pacbio_intron_chains=pacbio_intron_chains,
                )
                is_pos = y_lbl >= 0.5
                exons = cand["exons"]
                chrom = cand["chrom"]
                strand = cand["strand"]
                attrs = cand.get("attrs", {})
                tid = cand["transcript_id"]

                if tid in feat_map:
                    bg_ratio, gfeats_raw, tokens_raw = feat_map[tid]
                    if gfeats_raw.shape not in ((PATH_GLOBAL_DIM,), (PATH_GLOBAL_EXTENDED_DIM,)):
                        raise ValueError(
                            f"#!feat global_feats shape mismatch for {tid}: {gfeats_raw.shape} not in (({PATH_GLOBAL_DIM},), ({PATH_GLOBAL_EXTENDED_DIM},))"
                        )
                    if tokens_raw.shape != (len(exons), PATH_TOKEN_DIM):
                        raise ValueError(
                            f"#!feat tokens shape mismatch for {tid}: {tokens_raw.shape} != ({len(exons)}, {PATH_TOKEN_DIM})"
                        )
                    tokens = tokens_raw.astype(np.float32, copy=True)
                    gfeats = gfeats_raw.astype(np.float32, copy=True)

                    if regime == "rna_only" and float(gfeats[17]) > 0.5:
                        gfeats[13:18] = 0.0
                        gfeats[34:36] = 0.0
                    if (not use_fasta_locus) and float(gfeats[18]) > 0.5:
                        gfeats[11] = 0.0
                        gfeats[12] = 0.0
                        gfeats[18] = 0.0
                        tokens[:, 9] = 0.0
                        if gfeats.shape[0] >= 44:
                            gfeats[40] = 0.0
                            gfeats[41] = 0.0
                            gfeats[43] = 0.0

                    exon_coords = np.asarray(exons, dtype=np.int32).reshape(len(exons), 2)
                    if gfeats.shape[0] == PATH_GLOBAL_EXTENDED_DIM:
                        dn_feats = gfeats[36:40].copy()
                    else:
                        j_sup_feat = [
                            max(0.0, math.expm1(float(tokens[ei, 7])))
                            for ei in range(max(0, len(exons) - 1))
                        ]
                        if rna_calibs:
                            cov_proxy_s = [
                                max(0.0, math.expm1(float(gfeats[4]))) * max(1.0, float(n))
                                for n in rna_norms
                            ]
                            probs_proxy_s = [1.0] * len(rna_calibs)
                            loc_bg_proxy = [
                                max(0.05, float(b)) * max(1.0, float(bg_ratio))
                                for b in rna_mu_bgs
                            ]
                            dn_feats = compute_depth_normalized_features(
                                num_exons=len(exons),
                                junc_supports=j_sup_feat,
                                weights_per_sample=cov_proxy_s,
                                present_prob_per_sample=probs_proxy_s,
                                rna_norms=rna_norms,
                                locus_bg_per_sample=loc_bg_proxy,
                                rna_mu_bgs=rna_mu_bgs,
                                rna_mapped_bps=rna_mapped_bps,
                                rna_active_chrom_bps=rna_active_chrom_bps,
                            )
                        else:
                            dn_feats = np.zeros(PATH_DEPTH_NORM_DIM, dtype=np.float32)
                        gfeats = _upgrade_to_target_gdim(
                            gfeats,
                            dn_feats,
                            bg_ratio,
                            chrom_s=chrom,
                            start_i=exons[0][0],
                            end_i=exons[-1][1],
                            strand_s=strand,
                            seq_p=fasta_provider if use_fasta_locus else None,
                        )
                    locus_recs.append(
                        {
                            "tokens": tokens,
                            "global_feats": gfeats,
                            "depth_norm_feats": dn_feats,
                            "locus_bg_ratio": np.float32(bg_ratio),
                            "label": np.float32(y_lbl),
                            "sample_weight": np.float32(sample_w),
                            "chrom": chrom,
                            "strand": strand,
                            "exons": exons,
                            "exon_coords": exon_coords,
                            "introns": cand["introns"],
                            "locus_id": int(locus_lid),
                        }
                    )
                    continue

                if hc is None:
                    local_cache = HandleCache()
                    hc = local_cache

                (
                    ex_cov,
                    ex_cv,
                    ex_adj_in,
                    j_sup,
                    j_ent,
                    j_phase,
                    j_act,
                    weights,
                    probs,
                    locus_bg,
                    left_snr,
                    right_snr,
                ) = (
                    _measure_candidate_bam_stats(
                        cand,
                        rna_bams,
                        rna_calibs,
                        cache=hc,
                        downsample_frac=ds_frac,
                        downsample_seed=ds_seed,
                    )
                    if use_in_memory_ds
                    else _measure_candidate_bam_stats(cand, rna_bams, rna_calibs, cache=hc)
                )

                use_nasc = (regime != "rna_only") and len(nasc_sources) > 0
                use_fasta = (fasta_provider is not None) and use_fasta_locus
                seq_prov = fasta_provider if use_fasta else None
                sub_nasc = (
                    [nasc_sources[0]]
                    if (use_nasc and regime == "partial_nascent" and len(nasc_sources) > 1)
                    else (list(nasc_sources) if use_nasc else [])
                )

                redundant = _is_redundant_with_higher_cov_sibling(
                    cand, cands_by_chrom.get(chrom, ()), weights
                )
                nasc_rate, pause_idx, ttz_end, tss_pause_dist, p_tss, p_tes, delta_mdl = (
                    _compute_candidate_nascent_and_priors(
                        cand=cand,
                        sub_nasc=sub_nasc,
                        use_nasc=use_nasc,
                        weights=weights,
                        exon_cov=ex_cov,
                        exon_adj_in=ex_adj_in,
                        locus_bg=locus_bg,
                        redundant_with_higher_cov_sibling=redundant,
                        left_snr=left_snr,
                        right_snr=right_snr,
                        cache=hc,
                    )
                )
                tpm_per_sample = _compute_cohort_tpm_per_sample(weights, attrs, total_gtf_cov)

                tokens, gfeats = extract_path_scorer_features(
                    chrom=chrom,
                    strand=strand,
                    exons=exons,
                    exon_cov=ex_cov,
                    exon_cov_cv=ex_cv,
                    exon_adj_intron_cov=ex_adj_in,
                    junc_supports=j_sup,
                    junc_overhang_entropies=j_ent,
                    junc_phasing_ratios=j_phase,
                    junc_active_sample_fracs=j_act,
                    weights_per_sample=weights,
                    present_prob_per_sample=probs,
                    tpm_per_sample=tpm_per_sample,
                    rna_norms=rna_norms,
                    locus_bg_per_sample=locus_bg.tolist(),
                    delta_mdl_on_removal=delta_mdl,
                    p_tss=p_tss,
                    p_tes=p_tes,
                    has_nascent_locus=use_nasc,
                    nascent_rate=nasc_rate,
                    pause_index=pause_idx,
                    ttz_end=ttz_end,
                    locus_start=exons[0][0],
                    locus_end=exons[-1][1],
                    tss_pause_dist=tss_pause_dist,
                    is_guide_seeded=False,
                    seq_provider=seq_prov,
                    rna_pre_mrna_ratios=rna_pre_mrna_ratios,
                    rna_mu_bgs=rna_mu_bgs,
                )

                bg_ratio = _compute_locus_bg_ratio_matched(
                    weights,
                    locus_bg,
                    rna_mu_bgs,
                    strand=strand,
                    exons=exons,
                    probs=probs,
                    junc_supports=j_sup,
                )
                dn_feats = compute_depth_normalized_features(
                    num_exons=len(exons),
                    junc_supports=j_sup,
                    weights_per_sample=weights,
                    present_prob_per_sample=probs,
                    rna_norms=rna_norms,
                    locus_bg_per_sample=locus_bg.tolist(),
                    rna_mu_bgs=rna_mu_bgs,
                    rna_mapped_bps=rna_mapped_bps,
                    rna_active_chrom_bps=rna_active_chrom_bps,
                )
                gfeats = _upgrade_to_target_gdim(
                    gfeats,
                    dn_feats,
                    bg_ratio,
                    chrom_s=chrom,
                    start_i=exons[0][0],
                    end_i=exons[-1][1],
                    strand_s=strand,
                    seq_p=seq_prov,
                )
                exon_coords = np.asarray(exons, dtype=np.int32).reshape(len(exons), 2)
                locus_recs.append(
                    {
                        "tokens": tokens,
                        "global_feats": gfeats,
                        "depth_norm_feats": dn_feats,
                        "locus_bg_ratio": np.float32(bg_ratio),
                        "label": np.float32(y_lbl),
                        "sample_weight": np.float32(sample_w),
                        "chrom": chrom,
                        "strand": strand,
                        "exons": exons,
                        "exon_coords": exon_coords,
                        "introns": cand["introns"],
                        "locus_id": int(locus_lid),
                    }
                )

                # Optional structured hard-negative perturbation measured from the decoy's own coordinates
                if augment_hard_negatives and is_pos and len(exons) >= 2 and rng.random() < 0.35:
                    neg_exons = (
                        [(exons[0][0], exons[1][1])] + list(exons[2:])
                        if len(exons) >= 3
                        else [(exons[0][0], exons[1][0] + 100)]
                    )
                    neg_introns = [
                        (neg_exons[i][1], neg_exons[i + 1][0]) for i in range(len(neg_exons) - 1)
                    ]
                    neg_cand = {
                        "chrom": chrom,
                        "strand": strand,
                        "start": neg_exons[0][0],
                        "end": neg_exons[-1][1],
                        "exons": neg_exons,
                        "introns": neg_introns,
                        "attrs": {},
                    }
                    neg_y, neg_w = _label_candidate_vs_truth(
                        neg_cand,
                        truth_intron_chains,
                        truth_single_exons,
                        pacbio_intron_chains=pacbio_intron_chains,
                    )
                    if neg_y >= 0.5:
                        continue
                    (
                        n_cov,
                        n_cv,
                        n_adj_in,
                        nj_sup,
                        nj_ent,
                        nj_phase,
                        nj_act,
                        nw,
                        np_p,
                        nlb,
                        n_lsnr,
                        n_rsnr,
                    ) = (
                        _measure_candidate_bam_stats(
                            neg_cand,
                            rna_bams,
                            rna_calibs,
                            cache=hc,
                            downsample_frac=ds_frac,
                            downsample_seed=ds_seed,
                        )
                        if use_in_memory_ds
                        else _measure_candidate_bam_stats(
                            neg_cand, rna_bams, rna_calibs, cache=hc
                        )
                    )
                    n_red = _is_redundant_with_higher_cov_sibling(
                        neg_cand, cands_by_chrom.get(chrom, ()), nw
                    )
                    nn_rate, np_idx, n_ttz, n_pdist, np_tss, np_tes, n_dmdl = (
                        _compute_candidate_nascent_and_priors(
                            cand=neg_cand,
                            sub_nasc=sub_nasc,
                            use_nasc=use_nasc,
                            weights=nw,
                            exon_cov=n_cov,
                            exon_adj_in=n_adj_in,
                            locus_bg=nlb,
                            redundant_with_higher_cov_sibling=n_red,
                            left_snr=n_lsnr,
                            right_snr=n_rsnr,
                            cache=hc,
                        )
                    )
                    n_tpm = _compute_cohort_tpm_per_sample(nw, {}, total_gtf_cov)
                    ntok, ngf = extract_path_scorer_features(
                        chrom=chrom,
                        strand=strand,
                        exons=neg_exons,
                        exon_cov=n_cov,
                        exon_cov_cv=n_cv,
                        exon_adj_intron_cov=n_adj_in,
                        junc_supports=nj_sup,
                        junc_overhang_entropies=nj_ent,
                        junc_phasing_ratios=nj_phase,
                        junc_active_sample_fracs=nj_act,
                        weights_per_sample=nw,
                        present_prob_per_sample=np_p,
                        tpm_per_sample=n_tpm,
                        rna_norms=rna_norms,
                        locus_bg_per_sample=nlb.tolist(),
                        delta_mdl_on_removal=n_dmdl,
                        p_tss=np_tss,
                        p_tes=np_tes,
                        has_nascent_locus=use_nasc,
                        nascent_rate=nn_rate,
                        pause_index=np_idx,
                        ttz_end=n_ttz,
                        locus_start=neg_exons[0][0],
                        locus_end=neg_exons[-1][1],
                        tss_pause_dist=n_pdist,
                        is_guide_seeded=False,
                        seq_provider=seq_prov,
                        rna_pre_mrna_ratios=rna_pre_mrna_ratios,
                        rna_mu_bgs=rna_mu_bgs,
                    )
                    n_bg_ratio = _compute_locus_bg_ratio_matched(
                        nw,
                        nlb,
                        rna_mu_bgs,
                        strand=strand,
                        exons=neg_exons,
                        probs=np_p,
                        junc_supports=nj_sup,
                    )
                    n_dn_feats = compute_depth_normalized_features(
                        num_exons=len(neg_exons),
                        junc_supports=nj_sup,
                        weights_per_sample=nw,
                        present_prob_per_sample=np_p,
                        rna_norms=rna_norms,
                        locus_bg_per_sample=nlb.tolist(),
                        rna_mu_bgs=rna_mu_bgs,
                        rna_mapped_bps=rna_mapped_bps,
                        rna_active_chrom_bps=rna_active_chrom_bps,
                    )
                    ngf = _upgrade_to_target_gdim(
                        ngf,
                        n_dn_feats,
                        n_bg_ratio,
                        chrom_s=chrom,
                        start_i=neg_exons[0][0],
                        end_i=neg_exons[-1][1],
                        strand_s=strand,
                        seq_p=seq_prov,
                    )
                    neg_exon_coords = np.asarray(neg_exons, dtype=np.int32).reshape(len(neg_exons), 2)
                    locus_recs.append(
                        {
                            "tokens": ntok,
                            "global_feats": ngf,
                            "depth_norm_feats": n_dn_feats,
                            "locus_bg_ratio": np.float32(n_bg_ratio),
                            "label": np.float32(neg_y),
                            "sample_weight": np.float32(neg_w),
                            "chrom": chrom,
                            "strand": strand,
                            "exons": neg_exons,
                            "exon_coords": neg_exon_coords,
                            "introns": neg_introns,
                            "locus_id": int(locus_lid),
                        }
                    )

            populate_locus_relative_features(locus_recs)
            out[sp].extend(locus_recs)
    finally:
        if local_cache is not None:
            local_cache.close()

    return out

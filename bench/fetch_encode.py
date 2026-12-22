#!/usr/bin/env python3
"""
bench/fetch_encode.py — Transparent, resumable, MD5-verified ENCODE, GENCODE, and PolyASite 2.0 downloader.

Downloads and indexes:
  - GRCh38 / GRCm39 / dm6 reference FASTA (+ .fai), GENCODE v46 / M33 / dm6 GTF, and PolyASite 2.0 BED
  - ENCODE cohorts: HCT116, A549, K562, held-out GM12878 & HepG2, and heterogeneous N=8-16 ENCODE panel
  - Optional chromosome subsetting (e.g., --subset-chrs chr1,chr10,chrX) using samtools on $PATH (or $CONFLUENCE_APPTAINER_DIR/samtools_1.25.sif)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ENCODE_BASE = "https://www.encodeproject.org"
APPTAINER_DIR = Path(os.environ["CONFLUENCE_APPTAINER_DIR"]) if os.environ.get("CONFLUENCE_APPTAINER_DIR") else None
SAMTOOLS_SIF = APPTAINER_DIR / "samtools_1.25.sif" if APPTAINER_DIR else None
SEQOUT_SIF = APPTAINER_DIR / "seqout_0.3.0.sif" if APPTAINER_DIR else None
DEFAULT_MANIFEST = Path(__file__).resolve().parent / "manifests" / "datasets.json"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "data"


def _validate_http_url(url: str) -> None:
    scheme = urllib.parse.urlparse(url).scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme {scheme!r} for URL: {url}")


def http_get_json(url: str, timeout: int = 30) -> dict[str, Any]:
    _validate_http_url(url)
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "confluence-bench/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def compute_md5(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def verify_file_md5(path: Path, expected_md5: str | None) -> bool:
    if not path.exists():
        return False
    if not expected_md5:
        return path.stat().st_size > 0
    return compute_md5(path).lower() == expected_md5.lower()


def get_remote_size(url: str, timeout: int = 15) -> int | None:
    try:
        _validate_http_url(url)
        req = urllib.request.Request(
            url,
            method="HEAD",
            headers={"User-Agent": "confluence-bench/1.0"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            cl = resp.headers.get("Content-Length")
            return int(cl) if cl and cl.isdigit() else None
    except Exception:
        return None


def verify_gzip_integrity(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    gzip_bin = shutil.which("gzip")
    if gzip_bin:
        res = subprocess.run([gzip_bin, "-t", str(path)], capture_output=True)
        return res.returncode == 0
    try:
        with gzip.open(path, "rb") as fh:
            while fh.read(4 * 1024 * 1024):
                pass
        return True
    except Exception:
        return False


def is_existing_complete(
    dest: Path,
    expected_md5: str | None = None,
    expected_size: int | None = None,
) -> bool:
    if not dest.exists() or dest.stat().st_size == 0:
        return False
    # Never treat a file with an active aria2 control file as finished
    if Path(str(dest) + ".aria2").exists():
        return False
    if expected_md5:
        return verify_file_md5(dest, expected_md5)
    if expected_size is not None and expected_size > 0:
        if dest.stat().st_size != expected_size:
            return False
    if dest.name.endswith(".gz"):
        return verify_gzip_integrity(dest)
    return expected_size is not None


def aria2c_prefix(dest_dir: Path) -> list[str] | None:
    aria2c = shutil.which("aria2c")
    if aria2c:
        return [aria2c]
    if SEQOUT_SIF and SEQOUT_SIF.exists() and shutil.which("apptainer"):
        resolved_dir = str(dest_dir.resolve())
        return [
            "apptainer",
            "exec",
            "--bind",
            f"{resolved_dir}:{resolved_dir}",
            str(SEQOUT_SIF),
            "aria2c",
        ]
    return None


def download_file(
    url: str,
    dest: Path,
    expected_md5: str | None = None,
    expected_size: int | None = None,
    connections: int = 8,
    max_outer_retries: int = 4,
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if expected_md5 is None and (expected_size is None or expected_size <= 0):
        expected_size = get_remote_size(url)

    if is_existing_complete(dest, expected_md5=expected_md5, expected_size=expected_size):
        tag = "MD5 verified" if expected_md5 else f"verified size={dest.stat().st_size}"
        print(f"[ok] {dest} ({tag})")
        return

    a2_prefix = aria2c_prefix(dest.parent)
    curl = shutil.which("curl")
    last_err: Exception | None = None

    for attempt in range(1, max_outer_retries + 1):
        try:
            if a2_prefix is not None:
                cmd = [
                    *a2_prefix,
                    "-x", str(connections),
                    "-s", str(connections),
                    "-k", "4M",
                    "-c",
                    "--max-tries=8",
                    "--retry-wait=5",
                    "--allow-overwrite=true",
                    "--auto-file-renaming=false",
                    "--connect-timeout=30",
                    "--timeout=60",
                    "--lowest-speed-limit=10K",
                    "--file-allocation=none",
                    "--summary-interval=30",
                    "--dir", str(dest.parent),
                    "--out", dest.name,
                ]
                if expected_md5:
                    cmd.append(f"--checksum=md5={expected_md5}")
                cmd.append(url)
                print(f"[aria2c attempt {attempt}/{max_outer_retries}] {url} -> {dest}")
                subprocess.run(cmd, check=True)
            elif curl:
                cmd = [
                    curl,
                    "-fL",
                    "-C", "-",
                    "--retry", "8",
                    "--retry-delay", "5",
                    "--retry-all-errors",
                    "--speed-limit", "10240",
                    "--speed-time", "30",
                    "--connect-timeout", "30",
                    "-o", str(dest),
                    url,
                ]
                print(f"[curl attempt {attempt}/{max_outer_retries}] {url} -> {dest}")
                subprocess.run(cmd, check=True)
            else:
                _validate_http_url(url)
                print(f"[urllib attempt {attempt}/{max_outer_retries}] {url} -> {dest}")
                with urllib.request.urlopen(url, timeout=120) as r, dest.open("wb") as out:
                    shutil.copyfileobj(r, out, length=4 * 1024 * 1024)

            if expected_md5 and not verify_file_md5(dest, expected_md5):
                actual = compute_md5(dest) if dest.exists() else "missing"
                raise RuntimeError(f"MD5 mismatch for {dest}: expected {expected_md5}, got {actual}")
            if expected_size is not None and expected_size > 0 and dest.stat().st_size != expected_size:
                raise RuntimeError(
                    f"Size mismatch for {dest}: expected {expected_size}, got {dest.stat().st_size}"
                )
            if dest.name.endswith(".gz") and not verify_gzip_integrity(dest):
                raise RuntimeError(f"Corrupt gzip stream in {dest}")
            return
        except Exception as exc:
            last_err = exc
            print(f"[warn] Download attempt {attempt}/{max_outer_retries} failed for {dest.name}: {exc}", file=sys.stderr)
            if attempt == 1 and a2_prefix is not None and curl is not None and attempt < max_outer_retries:
                # Keep aria2c for retry 2; on final fallback attempt allow curl if aria2c keeps failing
                pass
            if attempt >= max_outer_retries - 1 and a2_prefix is not None and curl is not None:
                a2_prefix = None
            if attempt < max_outer_retries:
                time.sleep(min(30, 5 * attempt))

    raise RuntimeError(f"Failed to download {url} -> {dest} after {max_outer_retries} attempts: {last_err}")


def run_samtools(args: list[str]) -> None:
    if SAMTOOLS_SIF and SAMTOOLS_SIF.exists() and shutil.which("apptainer"):
        cmd = ["apptainer", "exec", str(SAMTOOLS_SIF), "samtools", *args]
    elif shutil.which("samtools"):
        cmd = ["samtools", *args]
    else:
        raise RuntimeError(
            "samtools not found on PATH (or set CONFLUENCE_APPTAINER_DIR containing samtools_1.25.sif)"
        )
    subprocess.run(cmd, check=True)


def decompress_gz(gz_path: Path, out_path: Path) -> None:
    if out_path.exists() and out_path.stat().st_size > 0:
        return
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    print(f"[gunzip] {gz_path} -> {out_path}")
    with gzip.open(gz_path, "rb") as src, tmp_path.open("wb") as dst:
        shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
    tmp_path.replace(out_path)


def normalize_polyasite_chr(bed_gz: Path, out_bed_gz: Path) -> None:
    """Ensure UCSC-style chr prefix (chr1..chr22, chrX, chrY, chrM) for PolyASite 2.0 BED."""
    if out_bed_gz.exists() and out_bed_gz.stat().st_size > 0:
        return
    tmp = out_bed_gz.with_suffix(".tmp.gz")
    print(f"[normalize-chr] {bed_gz} -> {out_bed_gz}")
    with gzip.open(bed_gz, "rt") as fin, gzip.open(tmp, "wt") as fout:
        for line in fin:
            if not line or line.startswith("#") or line.startswith("track"):
                fout.write(line)
                continue
            parts = line.rstrip("\n").split("\t")
            if parts:
                c = parts[0]
                if c == "MT":
                    c = "chrM"
                elif not c.startswith("chr") and (c.isdigit() or c in {"X", "Y", "M", "2L", "2R", "3L", "3R", "4"}):
                    c = "chr" + c
                parts[0] = c
            fout.write("\t".join(parts) + "\n")
    tmp.replace(out_bed_gz)


def _annotation_rank(file_rec: dict[str, Any]) -> tuple[int, str, str]:
    ann = str(file_rec.get("genome_annotation") or "")
    digits = "".join(ch for ch in ann if ch.isdigit())
    ver = int(digits) if digits else -1
    return (ver, str(file_rec.get("date_created") or ""), str(file_rec.get("accession") or ""))


def select_encode_files(
    exp_json: dict[str, Any],
    assay_role: str,
    assembly: str = "GRCh38",
    max_replicates: int | None = None,
    include_bigwig: bool = False,
    prefer_latest_annotation: bool = False,
) -> list[dict[str, Any]]:
    files = exp_json.get("files", [])
    released = [
        f for f in files
        if f.get("status") == "released" and f.get("assembly") == assembly
    ]

    def _maybe_dedup_bams(bams: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not prefer_latest_annotation:
            return bams
        by_rep: dict[tuple[tuple[Any, ...], tuple[Any, ...]], dict[str, Any]] = {}
        for f in bams:
            bio = tuple(f.get("biological_replicates") or [])
            tech = tuple(f.get("technical_replicates") or [f.get("accession")])
            key = (bio, tech)
            prev = by_rep.get(key)
            if prev is None or _annotation_rank(f) > _annotation_rank(prev):
                by_rep[key] = f
        return list(by_rep.values())

    selected: list[dict[str, Any]] = []
    if assay_role in ("rna_polya", "rna_total"):
        bams = _maybe_dedup_bams(
            [f for f in released if f.get("file_format") == "bam" and f.get("output_type") == "alignments"]
        )
        selected.extend(bams[:max_replicates] if max_replicates else bams)
    elif assay_role == "proseq":
        bams = [f for f in released if f.get("file_format") == "bam" and f.get("output_type") == "alignments"]
        if not bams:
            bams = [f for f in released if f.get("file_format") == "bam" and f.get("output_type") == "unfiltered alignments"]
        bams = _maybe_dedup_bams(bams)
        selected.extend(bams[:max_replicates] if max_replicates else bams)
        if include_bigwig:
            bws = [
                f for f in released
                if f.get("file_format") == "bigWig"
                and "unique reads" in (f.get("output_type") or "")
                and ("plus" in (f.get("output_type") or "") or "minus" in (f.get("output_type") or ""))
            ]
            selected.extend(bws)
    elif assay_role in ("procap", "cage", "grocap"):
        beds = [
            f for f in released
            if f.get("file_format") == "bed"
            and any(k in (f.get("output_type") or "") for k in ("transcription start sites", "bidirectional", "unidirectional", "divergent"))
        ]
        selected.extend(beds)
        if not beds:
            bams = [f for f in released if f.get("file_format") == "bam" and f.get("output_type") == "alignments"]
            selected.extend(bams[:max_replicates] if max_replicates else bams)
        if include_bigwig or not beds:
            bws = [f for f in released if f.get("file_format") == "bigWig" and "unique reads" in (f.get("output_type") or "")]
            selected.extend(bws)
    elif assay_role == "pacbio":
        gtfs = [f for f in released if f.get("file_format") == "gtf"]
        bams = [f for f in released if f.get("file_format") == "bam" and f.get("output_type") == "alignments"]
        selected.extend(gtfs)
        selected.extend(bams[:max_replicates] if max_replicates else bams)

    # Deduplicate by accession deterministically
    seen: set[str] = set()
    uniq: list[dict[str, Any]] = []
    for f in selected:
        acc = f.get("accession")
        if acc and acc not in seen:
            seen.add(acc)
            uniq.append(f)
    return uniq


def resolve_experiment(
    acc: str,
    assay_role: str,
    max_replicates: int | None = None,
    include_bigwig: bool = False,
    prefer_latest_annotation: bool = False,
) -> dict[str, Any]:
    url = f"{ENCODE_BASE}/experiments/{acc}/?format=json"
    d = http_get_json(url)
    chosen = select_encode_files(
        d,
        assay_role,
        max_replicates=max_replicates,
        include_bigwig=include_bigwig,
        prefer_latest_annotation=prefer_latest_annotation,
    )
    records = []
    for f in chosen:
        href = f.get("href", "")
        dl_url = href if href.startswith("http") else f"{ENCODE_BASE}{href}"
        ext = Path(href).name.split(".", 1)[1] if "." in Path(href).name else f.get("file_format", "dat")
        records.append({
            "file_accession": f.get("accession"),
            "file_format": f.get("file_format"),
            "output_type": f.get("output_type"),
            "assembly": f.get("assembly"),
            "file_size": int(f.get("file_size") or 0),
            "md5sum": f.get("md5sum"),
            "url": dl_url,
            "filename": f"{f.get('accession')}.{ext}",
            "biological_replicates": f.get("biological_replicates", []),
        })
    return {
        "experiment": acc,
        "assay_role": assay_role,
        "assay_title": d.get("assay_title"),
        "biosample": d.get("biosample_ontology", {}).get("term_name"),
        "status": d.get("status"),
        "files": records,
    }


def subset_bam(bam_path: Path, chrs: list[str], out_bam: Path, threads: int = 4) -> None:
    out_bam.parent.mkdir(parents=True, exist_ok=True)
    bai = Path(str(bam_path) + ".bai")
    if not bai.exists():
        print(f"[samtools index] {bam_path}")
        run_samtools(["index", "-@", str(threads), str(bam_path)])
    if out_bam.exists() and Path(str(out_bam) + ".bai").exists():
        print(f"[ok] subset exists: {out_bam}")
        return
    tmp_bam = out_bam.with_suffix(".tmp.bam")
    print(f"[samtools view] {bam_path} ({','.join(chrs)}) -> {out_bam}")
    run_samtools(["view", "-@", str(threads), "-b", "-o", str(tmp_bam), str(bam_path), *chrs])
    tmp_bam.replace(out_bam)
    run_samtools(["index", "-@", str(threads), str(out_bam)])


def iter_cohort_experiments(cohort_name: str, cohort_cfg: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Returns list of (member_name, assay_role, experiment_accession)."""
    items: list[tuple[str, str, str]] = []
    if "experiments" in cohort_cfg:
        member = cohort_cfg.get("cell_line", cohort_name)
        for role, accs in cohort_cfg["experiments"].items():
            for acc in accs:
                items.append((member, role, acc))
    if "members" in cohort_cfg:
        for m in cohort_cfg["members"]:
            mname = m["name"]
            for role in ("rna_polya", "rna_total", "proseq", "procap", "cage", "grocap", "pacbio"):
                for acc in m.get(role, []):
                    items.append((mname, role, acc))
    return items


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fetch ENCODE, GENCODE, and PolyASite 2.0 benchmark datasets with resume and MD5 verification."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Path to datasets.json")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory (default: bench/data)")
    parser.add_argument(
        "--cohort",
        action="append",
        default=[],
        help="Cohort(s) to process: references, hct116, a549, k562, gm12878, hepg2, hetero_panel, or all",
    )
    parser.add_argument(
        "--assays",
        nargs="+",
        default=None,
        help="Filter assay roles (e.g., rna_polya rna_total proseq procap cage grocap pacbio)",
    )
    parser.add_argument("--max-replicates", type=int, default=None, help="Max BAM files per ENCODE experiment")
    parser.add_argument("--include-bigwig", action="store_true", help="Also download PRO-seq/PRO-cap/CAGE BigWig files")
    parser.add_argument("--subset-chrs", type=str, default=None, help="Comma-separated chromosomes to slice BAMs (e.g., chr1,chr10,chrX)")
    parser.add_argument("--keep-full", action="store_true", help="Keep full BAMs after --subset-chrs slicing (default: keep)")
    parser.add_argument("--threads", type=int, default=4, help="Threads for samtools indexing/slicing")
    parser.add_argument("--parallel-downloads", type=int, default=2, help="Number of files to download concurrently")
    parser.add_argument("--dry-run", "--inspect", dest="dry_run", action="store_true", help="Resolve metadata and print sizes/MD5s without downloading")
    parser.add_argument("--verify-only", action="store_true", help="Verify MD5 checksums of existing downloads without downloading")
    parser.add_argument("--resolved-out", type=Path, default=None, help="Optional path to write resolved manifest JSON (default: <out-dir>/resolved_encode_manifest.json)")
    args = parser.parse_args()

    with args.manifest.open() as fh:
        manifest = json.load(fh)

    all_cohorts = list(manifest["human_cohorts"].keys())
    selected_cohorts = args.cohort or ["references", "gm12878"]
    if "all" in selected_cohorts:
        selected_cohorts = ["references", *all_cohorts]

    chrs = [c.strip() for c in args.subset_chrs.split(",") if c.strip()] if args.subset_chrs else []
    assay_filter = set(args.assays) if args.assays else None

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved: dict[str, Any] = {"references": {}, "cohorts": {}}
    total_bytes = 0

    download_tasks: list[tuple[str, Path, str | None, int | None, str]] = []
    post_ref_actions: list[tuple[str, Path, Path, Path | None]] = []
    bam_post_actions: list[tuple[Path, Path | None]] = []

    if "references" in selected_cohorts:
        ref_dir = out_dir / "references"
        for ref_key, ref_cfg in manifest["references"].items():
            ref_sub = ref_dir / ref_key
            fa_gz = ref_sub / Path(ref_cfg["genome_fasta_gz"]).name
            fa_path = ref_sub / Path(ref_cfg["genome_fasta_gz"]).name.removesuffix(".gz")
            gtf_gz = ref_sub / Path(ref_cfg["annotation_gtf_gz"]).name
            gtf_path = ref_sub / Path(ref_cfg["annotation_gtf_gz"]).name.removesuffix(".gz")
            ref_entry: dict[str, Any] = {
                "genome_fasta_gz": str(fa_gz),
                "genome_fasta": str(fa_path),
                "annotation_gtf_gz": str(gtf_gz),
                "annotation_gtf": str(gtf_path),
            }
            pa_gz: Path | None = None
            pa_chr: Path | None = None
            if "polyasite_bed_gz" in ref_cfg:
                pa_gz = ref_sub / Path(ref_cfg["polyasite_bed_gz"]).name
                pa_chr = ref_sub / (Path(ref_cfg["polyasite_bed_gz"]).name.replace(".bed.gz", ".chr.bed.gz"))
                ref_entry["polyasite_bed_gz"] = str(pa_gz)
                ref_entry["polyasite_chr_bed_gz"] = str(pa_chr)

            resolved["references"][ref_key] = ref_entry
            if args.dry_run:
                print(f"[inspect ref] {ref_key}: fasta={ref_cfg['genome_fasta_gz']} | gtf={ref_cfg['annotation_gtf_gz']}")
                continue
            if args.verify_only:
                for p in (fa_gz, gtf_gz):
                    print(f"[verify] {p}: exists={p.exists()} size={p.stat().st_size if p.exists() else 0}")
                continue

            download_tasks.append((ref_cfg["genome_fasta_gz"], fa_gz, None, None, f"ref:{ref_key}:fasta"))
            download_tasks.append((ref_cfg["annotation_gtf_gz"], gtf_gz, None, None, f"ref:{ref_key}:gtf"))
            post_ref_actions.append(("fasta", fa_gz, fa_path, None))
            post_ref_actions.append(("gtf", gtf_gz, gtf_path, None))
            if "polyasite_bed_gz" in ref_cfg and pa_gz is not None and pa_chr is not None:
                download_tasks.append((ref_cfg["polyasite_bed_gz"], pa_gz, None, None, f"ref:{ref_key}:polyasite"))
                post_ref_actions.append(("polyasite", pa_gz, pa_chr, None))

    for cname in selected_cohorts:
        if cname == "references":
            continue
        if cname not in manifest["human_cohorts"]:
            print(f"[warn] Unknown cohort '{cname}', skipping", file=sys.stderr)
            continue
        ccfg = manifest["human_cohorts"][cname]
        prefer_latest = bool(ccfg.get("prefer_latest_annotation", False))
        resolved["cohorts"][cname] = []
        exp_items = iter_cohort_experiments(cname, ccfg)
        for member, role, acc in exp_items:
            if assay_filter and role not in assay_filter:
                continue
            try:
                info = resolve_experiment(
                    acc,
                    role,
                    max_replicates=args.max_replicates,
                    include_bigwig=args.include_bigwig,
                    prefer_latest_annotation=prefer_latest,
                )
            except urllib.error.URLError as exc:
                print(f"[error] Failed to query ENCODE {acc}: {exc}", file=sys.stderr)
                continue

            info["member"] = member
            local_files = []
            for frec in info["files"]:
                total_bytes += frec["file_size"]
                dest = out_dir / "encode" / cname / member / role / acc / frec["filename"]
                frec["local_path"] = str(dest)
                sub_dest: Path | None = None
                if chrs and frec["file_format"] == "bam":
                    sub_dest = out_dir / "subsets" / "_".join(chrs) / cname / member / role / acc / frec["filename"]
                    frec["subset_path"] = str(sub_dest)

                if args.dry_run:
                    sz_gb = frec["file_size"] / 1e9
                    print(
                        f"  [{cname}/{member}] {acc} ({role}) -> {frec['filename']} "
                        f"({frec['output_type']}, {sz_gb:.2f} GB, md5={frec['md5sum']})"
                    )
                elif args.verify_only:
                    ok = verify_file_md5(dest, frec["md5sum"])
                    print(f"  [verify] {dest}: {'PASS' if ok else 'FAIL/MISSING'}")
                else:
                    download_tasks.append((
                        frec["url"],
                        dest,
                        frec["md5sum"],
                        frec["file_size"] or None,
                        f"{cname}/{member}/{acc}/{frec['filename']}",
                    ))
                    if frec["file_format"] == "bam":
                        bam_post_actions.append((dest, sub_dest))
                local_files.append(frec)

            info["files"] = local_files
            resolved["cohorts"][cname].append(info)

    resolved_path = args.resolved_out if args.resolved_out is not None else (out_dir / "resolved_encode_manifest.json")
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    with resolved_path.open("w") as fh:
        json.dump(resolved, fh, indent=2)

    failures: list[str] = []
    if download_tasks and not args.dry_run and not args.verify_only:
        n_workers = max(1, args.parallel_downloads)
        if n_workers == 1:
            for url, dest, md5, sz, label in download_tasks:
                try:
                    download_file(url, dest, expected_md5=md5, expected_size=sz)
                except Exception as exc:
                    print(f"[error] {label}: {exc}", file=sys.stderr)
                    failures.append(f"{label}: {exc}")
        else:
            print(f"[download] Starting {len(download_tasks)} file(s) with {n_workers} parallel workers")
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                fut_map = {
                    pool.submit(download_file, url, dest, md5, sz): label
                    for url, dest, md5, sz, label in download_tasks
                }
                for fut in as_completed(fut_map):
                    label = fut_map[fut]
                    try:
                        fut.result()
                    except Exception as exc:
                        print(f"[error] {label}: {exc}", file=sys.stderr)
                        failures.append(f"{label}: {exc}")

        for kind, src_gz, out_p, _ in post_ref_actions:
            if not src_gz.exists():
                continue
            if kind == "fasta":
                decompress_gz(src_gz, out_p)
                if not Path(str(out_p) + ".fai").exists():
                    print(f"[samtools faidx] {out_p}")
                    run_samtools(["faidx", str(out_p)])
            elif kind == "gtf":
                decompress_gz(src_gz, out_p)
            elif kind == "polyasite":
                normalize_polyasite_chr(src_gz, out_p)

        for bam_dest, sub_dest in bam_post_actions:
            if not bam_dest.exists():
                continue
            if not Path(str(bam_dest) + ".bai").exists():
                run_samtools(["index", "-@", str(args.threads), str(bam_dest)])
            if chrs and sub_dest is not None:
                subset_bam(bam_dest, chrs, sub_dest, threads=args.threads)

    print(f"\n[summary] Resolved ENCODE total size: {total_bytes / 1e9:.2f} GB")
    print(f"[summary] Resolved manifest written to: {resolved_path}")
    if failures:
        print(f"[error] {len(failures)} download(s) failed:", file=sys.stderr)
        for fmsg in failures:
            print(f"  - {fmsg}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

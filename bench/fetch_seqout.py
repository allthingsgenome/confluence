#!/usr/bin/env python3
"""
bench/fetch_seqout.py — Query, inspect, download, and align zero-shot unseen species & GEO datasets via seqout.

Resolves external tools directly from `$PATH` (or optionally from Apptainer containers inside
`$CONFLUENCE_APPTAINER_DIR`: `seqout_0.3.0.sif`, `fastp_1.4.0.sif`, `star_2.7.11b.sif`,
`bowtie2_2.5.5.sif`, `samtools_1.25.sif`).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

APPTAINER_DIR = Path(os.environ["CONFLUENCE_APPTAINER_DIR"]) if os.environ.get("CONFLUENCE_APPTAINER_DIR") else None
SEQOUT_SIF = APPTAINER_DIR / "seqout_0.3.0.sif" if APPTAINER_DIR else None
STAR_SIF = APPTAINER_DIR / "star_2.7.11b.sif" if APPTAINER_DIR else None
BOWTIE2_SIF = APPTAINER_DIR / "bowtie2_2.5.5.sif" if APPTAINER_DIR else None
SAMTOOLS_SIF = APPTAINER_DIR / "samtools_1.25.sif" if APPTAINER_DIR else None
FASTP_SIF = APPTAINER_DIR / "fastp_1.4.0.sif" if APPTAINER_DIR else None

DEFAULT_MANIFEST = Path(__file__).resolve().parent / "manifests" / "datasets.json"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "data" / "seqout"


def apptainer_cmd(sif: Path | None, inner: list[str], binds: list[Path] | None = None) -> list[str]:
    if sif is not None and sif.exists() and shutil.which("apptainer"):
        cmd = ["apptainer", "exec"]
        seen_binds: set[str] = set()
        for p in binds or []:
            rp = str(p.resolve())
            if rp not in seen_binds:
                seen_binds.add(rp)
                cmd.extend(["--bind", f"{rp}:{rp}"])
        cmd.append(str(sif))
        cmd.extend(inner)
        return cmd
    if inner and shutil.which(inner[0]):
        return list(inner)
    hint = f" (or set CONFLUENCE_APPTAINER_DIR containing {sif.name})" if sif else ""
    raise FileNotFoundError(f"Required tool '{inner[0] if inner else '?'}' not found on PATH{hint}")


def inspect_and_resolve_study(
    gse: str,
    target_gsms: list[str],
    srp_hint: str | None = None,
) -> dict[str, Any]:
    """Query seqout inside seqout_0.3.0.sif to resolve GSM -> SRR -> FASTQ sizes/URLs."""
    py_code = r"""
import json, sys
from seqout import connect

gse = sys.argv[1]
target_gsms = set(json.loads(sys.argv[2]))
srp_hint = sys.argv[3] if sys.argv[3] != "NONE" else None

with connect() as sq:
    ds = sq.get(gse)
    srp = srp_hint or ds.sra
    st = ds.sample_table
    # Find sample accession & title columns
    acc_col = next((c for c in st.columns if c.endswith(".accession") or c == "sample_accession"), None)
    title_col = next((c for c in st.columns if c.endswith(".title") or c == "sample_title"), None)
    gsm_titles = {}
    if acc_col:
        for _, row in st.iterrows():
            acc = str(row[acc_col])
            if not target_gsms or acc in target_gsms:
                gsm_titles[acc] = str(row[title_col]) if title_col else acc

    # Map GSM -> SRR via ds.experiments + ds.runs, falling back to sq.convert(gsm)
    gsm_to_srrs = {gsm: [] for gsm in sorted(gsm_titles.keys())}
    runs_obj = sq.fetch_study_runs(srp, full=True) if srp else None
    run_files = runs_obj.files("fastq") if runs_obj else []
    try:
        exp_df = ds.experiments.to_df() if ds.experiments else None
        runs_df = ds.runs.to_df() if ds.runs else None
        srx_to_gsm = {}
        if exp_df is not None and len(exp_df):
            for _, row in exp_df.iterrows():
                srx = str(row.get("accession", ""))
                ttl = str(row.get("title", ""))
                for gsm in gsm_to_srrs:
                    if ttl.startswith(gsm + ":") or gsm in ttl:
                        srx_to_gsm[srx] = gsm
                        break
        if runs_df is not None and len(runs_df):
            for _, row in runs_df.iterrows():
                srr = str(row.get("run_accession", ""))
                srx = str(row.get("experiment_accession", ""))
                alias = str(row.get("run_alias", ""))
                gsm = srx_to_gsm.get(srx)
                if not gsm:
                    for g in gsm_to_srrs:
                        if g in alias:
                            gsm = g
                            break
                if gsm and srr.startswith(("SRR", "ERR", "DRR")):
                    gsm_to_srrs[gsm].append(srr)
    except Exception:
        pass

    for gsm in sorted(gsm_to_srrs.keys()):
        if not gsm_to_srrs[gsm]:
            try:
                conv = sq.convert([gsm])
                df = conv.to_df() if hasattr(conv, "to_df") else None
                if df is not None and len(df):
                    for col in df.columns:
                        for v in df[col].dropna().tolist():
                            sv = str(v)
                            if sv.startswith(("SRR", "ERR", "DRR")):
                                gsm_to_srrs[gsm].append(sv)
            except Exception:
                pass
        gsm_to_srrs[gsm] = sorted(set(gsm_to_srrs[gsm]))

    target_srrs = {s for srrs in gsm_to_srrs.values() for s in srrs}
    fq_rows = []
    for rf in run_files:
        r_acc = getattr(rf, "run", None) or (rf.get("run") if isinstance(rf, dict) else None)
        if target_gsms and r_acc not in target_srrs:
            continue
        fq_rows.append({
            "run": r_acc,
            "name": getattr(rf, "name", None) or (rf.get("name") if isinstance(rf, dict) else ""),
            "bytes": int(getattr(rf, "bytes", 0) or (rf.get("bytes", 0) if isinstance(rf, dict) else 0)),
            "url": getattr(rf, "url", None) or (rf.get("url") if isinstance(rf, dict) else ""),
            "md5": getattr(rf, "md5", None) or (rf.get("md5") if isinstance(rf, dict) else None),
        })

    out = {
        "gse": gse,
        "srp": srp,
        "title": getattr(ds.meta, "title", ""),
        "gsm_titles": gsm_titles,
        "gsm_to_srrs": gsm_to_srrs,
        "fastq_files": fq_rows,
        "total_bytes": sum(x["bytes"] for x in fq_rows),
    }
    print(json.dumps(out))
"""
    cmd = apptainer_cmd(
        SEQOUT_SIF,
        ["python3", "-c", py_code, gse, json.dumps(target_gsms), srp_hint or "NONE"],
    )
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return json.loads(res.stdout.strip().splitlines()[-1])


def compute_md5(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def verify_gzip_integrity(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    gzip_bin = shutil.which("gzip")
    if gzip_bin:
        return subprocess.run([gzip_bin, "-t", str(path)], capture_output=True).returncode == 0
    try:
        with gzip.open(path, "rb") as fh:
            while fh.read(4 * 1024 * 1024):
                pass
        return True
    except Exception:
        return False


def is_fastq_complete(path: Path, expected_md5: str | None = None, expected_bytes: int | None = None) -> bool:
    if not path.exists() or path.stat().st_size == 0 or Path(str(path) + ".aria2").exists():
        return False
    if expected_bytes is not None and expected_bytes > 0 and path.stat().st_size != expected_bytes:
        return False
    if expected_md5:
        return compute_md5(path).lower() == expected_md5.lower()
    return verify_gzip_integrity(path)


def normalize_ena_urls(raw_url: str) -> list[str]:
    u = raw_url.strip()
    if u.startswith(("https://", "http://", "ftp://")):
        return [u]
    # ENA fastq_ftp omits scheme; prefer https:// (TLS + range requests) then ftp://
    return [f"https://{u}", f"ftp://{u}"]


def download_one_fastq(
    raw_url: str,
    dest: Path,
    expected_md5: str | None = None,
    expected_bytes: int | None = None,
    connections: int = 8,
    max_outer_retries: int = 4,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if is_fastq_complete(dest, expected_md5=expected_md5, expected_bytes=expected_bytes):
        print(f"[ok] {dest} (verified)")
        return dest

    host_aria2c = shutil.which("aria2c")
    curl = shutil.which("curl")
    urls = normalize_ena_urls(raw_url)
    last_err: Exception | None = None

    for candidate_url in urls:
        for attempt in range(1, max_outer_retries + 1):
            try:
                if host_aria2c or (SEQOUT_SIF and SEQOUT_SIF.exists() and shutil.which("apptainer")):
                    prefix = (
                        [host_aria2c]
                        if host_aria2c
                        else apptainer_cmd(SEQOUT_SIF, ["aria2c"], binds=[dest.parent])
                    )
                    cmd = [
                        *prefix,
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
                    cmd.append(candidate_url)
                    print(f"[aria2c attempt {attempt}/{max_outer_retries}] {candidate_url} -> {dest}")
                    subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL)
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
                        candidate_url,
                    ]
                    print(f"[curl attempt {attempt}/{max_outer_retries}] {candidate_url} -> {dest}")
                    subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL)
                else:
                    raise RuntimeError("Neither aria2c (host/seqout_0.3.0.sif) nor curl available")

                if expected_bytes is not None and expected_bytes > 0 and dest.stat().st_size != expected_bytes:
                    raise RuntimeError(f"Size mismatch for {dest}: expected {expected_bytes}, got {dest.stat().st_size}")
                if expected_md5 and compute_md5(dest).lower() != expected_md5.lower():
                    raise RuntimeError(f"MD5 mismatch for {dest}: expected {expected_md5}")
                if dest.name.endswith(".gz") and not verify_gzip_integrity(dest):
                    raise RuntimeError(f"Corrupt gzip stream in {dest}")
                return dest
            except Exception as exc:
                last_err = exc
                print(f"[warn] FASTQ download attempt {attempt}/{max_outer_retries} ({candidate_url}) failed: {exc}", file=sys.stderr)
                if attempt < max_outer_retries:
                    time.sleep(min(20, 4 * attempt))

    raise RuntimeError(f"Failed to download FASTQ {raw_url} -> {dest}: {last_err}")


def download_srr_fastqs(
    srr: str,
    out_dir: Path,
    fastq_files: list[dict[str, Any]] | None = None,
    srp: str | None = None,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    run_rows = [rf for rf in (fastq_files or []) if rf.get("run") == srr and rf.get("url")]

    if run_rows:
        downloaded: list[Path] = []
        out_root = out_dir.resolve()
        for rf in run_rows:
            raw_name = rf.get("name") or Path(rf["url"]).name
            fname = Path(str(raw_name)).name
            if not fname or fname in (".", ".."):
                raise ValueError(f"Unsafe remote FASTQ filename: {raw_name!r}")
            dest = (out_root / fname).resolve()
            if not dest.is_relative_to(out_root):
                raise ValueError(f"Path traversal detected for FASTQ filename: {raw_name!r}")
            downloaded.append(
                download_one_fastq(
                    rf["url"],
                    dest,
                    expected_md5=rf.get("md5"),
                    expected_bytes=rf.get("bytes"),
                )
            )
        return sorted(downloaded)

    # Non-interactive Python API fallback via seqout_0.3.0.sif (never calls interactive CLI)
    if not srp:
        raise RuntimeError(f"No FASTQ URLs resolved for {srr} and no SRP fallback available")
    py_dl = r"""
import sys
from pathlib import Path
from seqout import connect

srp, srr, out_dir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
with connect() as sq:
    runs = sq.fetch_study_runs(srp, full=True)
    files = [rf for rf in runs.files("fastq") if rf.run == srr]
    if not files:
        raise RuntimeError(f"No fastq files found in {srp} for {srr}")
    sq.download_files(
        [rf.url for rf in files],
        out_dir,
        names=[rf.name for rf in files],
        md5s=[rf.md5 for rf in files],
        with_pbar=False,
    )
"""
    cmd = apptainer_cmd(SEQOUT_SIF, ["python3", "-c", py_dl, srp, srr, str(out_dir)], binds=[out_dir])
    print(f"[seqout non-interactive download] {srr} -> {out_dir}")
    subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL)
    return sorted(out_dir.glob(f"{srr}*.fastq.gz")) + sorted(out_dir.glob(f"{srr}*.fq.gz"))


def group_paired_fastqs(fqs: list[Path]) -> tuple[list[Path], list[Path] | None]:
    r1 = [p for p in fqs if "_1." in p.name or "_R1" in p.name]
    r2 = [p for p in fqs if "_2." in p.name or "_R2" in p.name]
    if r1 and r2 and len(r1) == len(r2):
        return sorted(r1), sorted(r2)
    return sorted(fqs), None


def infer_star_sa_index_nbases(fasta_path: Path) -> int:
    fai = Path(str(fasta_path) + ".fai")
    if not fai.exists():
        subprocess.run(
            apptainer_cmd(SAMTOOLS_SIF, ["samtools", "faidx", str(fasta_path)], binds=[fasta_path.parent]),
            check=True,
        )
    genome_len = 0
    with fai.open() as fh:
        for line in fh:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                genome_len += int(parts[1])
    if genome_len <= 0:
        return 14
    return min(14, max(4, int(math.floor(math.log2(genome_len) / 2.0) - 1)))


def ensure_star_index(fasta: Path, gtf: Path, index_dir: Path, threads: int) -> None:
    if (index_dir / "SAindex").exists():
        return
    index_dir.mkdir(parents=True, exist_ok=True)
    sa_nbases = infer_star_sa_index_nbases(fasta)
    print(f"[STAR genomeGenerate] {index_dir} (genomeSAindexNbases={sa_nbases})")
    cmd = apptainer_cmd(
        STAR_SIF,
        [
            "STAR",
            "--runThreadN", str(threads),
            "--runMode", "genomeGenerate",
            "--genomeDir", str(index_dir),
            "--genomeFastaFiles", str(fasta),
            "--sjdbGTFfile", str(gtf),
            "--genomeSAindexNbases", str(sa_nbases),
        ],
        binds=[fasta.parent, gtf.parent, index_dir],
    )
    subprocess.run(cmd, check=True)


def ensure_bowtie2_index(fasta: Path, index_prefix: Path, threads: int) -> None:
    if Path(str(index_prefix) + ".1.bt2").exists() or Path(str(index_prefix) + ".1.bt2l").exists():
        return
    index_prefix.parent.mkdir(parents=True, exist_ok=True)
    print(f"[bowtie2-build] {fasta} -> {index_prefix}")
    cmd = apptainer_cmd(
        BOWTIE2_SIF,
        ["bowtie2-build", "--threads", str(threads), str(fasta), str(index_prefix)],
        binds=[fasta.parent, index_prefix.parent],
    )
    subprocess.run(cmd, check=True)


def trim_with_fastp(
    r1: Path,
    r2: Path | None,
    out_dir: Path,
    threads: int,
) -> tuple[Path, Path | None]:
    out_dir.mkdir(parents=True, exist_ok=True)
    out1 = out_dir / r1.name.replace(".fastq.gz", ".trimmed.fastq.gz")
    if r2 is not None:
        out2 = out_dir / r2.name.replace(".fastq.gz", ".trimmed.fastq.gz")
        if out1.exists() and out2.exists():
            return out1, out2
        cmd = apptainer_cmd(
            FASTP_SIF,
            [
                "fastp", "-w", str(threads),
                "-i", str(r1), "-I", str(r2),
                "-o", str(out1), "-O", str(out2),
                "--json", str(out_dir / f"{r1.stem}.fastp.json"),
                "--html", str(out_dir / f"{r1.stem}.fastp.html"),
            ],
            binds=[r1.parent, out_dir],
        )
        subprocess.run(cmd, check=True)
        return out1, out2
    if out1.exists():
        return out1, None
    cmd = apptainer_cmd(
        FASTP_SIF,
        [
            "fastp", "-w", str(threads),
            "-i", str(r1), "-o", str(out1),
            "--json", str(out_dir / f"{r1.stem}.fastp.json"),
            "--html", str(out_dir / f"{r1.stem}.fastp.html"),
        ],
        binds=[r1.parent, out_dir],
    )
    subprocess.run(cmd, check=True)
    return out1, None


def align_star(
    r1_list: list[Path],
    r2_list: list[Path] | None,
    index_dir: Path,
    out_bam: Path,
    threads: int,
) -> None:
    if out_bam.exists() and Path(str(out_bam) + ".bai").exists():
        print(f"[ok] STAR BAM exists: {out_bam}")
        return
    out_bam.parent.mkdir(parents=True, exist_ok=True)
    prefix = out_bam.parent / (out_bam.stem + ".star_")
    read_files = [",".join(str(p) for p in r1_list)]
    if r2_list:
        read_files.append(",".join(str(p) for p in r2_list))
    binds = [index_dir, out_bam.parent] + [p.parent for p in r1_list] + ([p.parent for p in r2_list] if r2_list else [])
    cmd = apptainer_cmd(
        STAR_SIF,
        [
            "STAR",
            "--runThreadN", str(threads),
            "--genomeDir", str(index_dir),
            "--readFilesIn", *read_files,
            "--readFilesCommand", "gzip -dc",
            "--outSAMtype", "BAM", "SortedByCoordinate",
            "--outSAMstrandField", "intronMotif",
            "--outSAMattributes", "NH", "HI", "AS", "nM", "NM", "XS",
            "--outFileNamePrefix", str(prefix),
        ],
        binds=binds,
    )
    print(f"[STAR] -> {out_bam}")
    subprocess.run(cmd, check=True)
    star_bam = Path(str(prefix) + "Aligned.sortedByCoord.out.bam")
    star_bam.replace(out_bam)
    subprocess.run(
        apptainer_cmd(SAMTOOLS_SIF, ["samtools", "index", "-@", str(threads), str(out_bam)], binds=[out_bam.parent]),
        check=True,
    )


def align_bowtie2(
    r1_list: list[Path],
    r2_list: list[Path] | None,
    index_prefix: Path,
    out_bam: Path,
    threads: int,
) -> None:
    if out_bam.exists() and Path(str(out_bam) + ".bai").exists():
        print(f"[ok] Bowtie2 BAM exists: {out_bam}")
        return
    out_bam.parent.mkdir(parents=True, exist_ok=True)
    r1_arg = ",".join(str(p) for p in r1_list)
    bt2_inner = ["bowtie2", "-p", str(max(1, threads - 2)), "--very-sensitive", "-x", str(index_prefix)]
    if r2_list:
        bt2_inner.extend(["-1", r1_arg, "-2", ",".join(str(p) for p in r2_list)])
    else:
        bt2_inner.extend(["-U", r1_arg])

    binds = [index_prefix.parent, out_bam.parent] + [p.parent for p in r1_list] + ([p.parent for p in r2_list] if r2_list else [])
    sam_threads = max(1, min(4, threads))
    tmp_bam = out_bam.with_suffix(".tmp.bam")
    bt2_cmd = apptainer_cmd(BOWTIE2_SIF, bt2_inner, binds=binds)
    sam_cmd = apptainer_cmd(SAMTOOLS_SIF, ["samtools", "sort", "-@", str(sam_threads), "-o", str(tmp_bam), "-"], binds=binds)
    print(f"[bowtie2 + samtools sort] -> {out_bam}")
    bt2_proc = subprocess.Popen(bt2_cmd, stdout=subprocess.PIPE)
    assert bt2_proc.stdout is not None
    sam_proc = subprocess.Popen(sam_cmd, stdin=bt2_proc.stdout)
    bt2_proc.stdout.close()
    sam_rc = sam_proc.wait()
    bt2_rc = bt2_proc.wait()
    if bt2_rc != 0:
        raise subprocess.CalledProcessError(bt2_rc, bt2_cmd)
    if sam_rc != 0:
        raise subprocess.CalledProcessError(sam_rc, sam_cmd)
    tmp_bam.replace(out_bam)
    subprocess.run(
        apptainer_cmd(SAMTOOLS_SIF, ["samtools", "index", "-@", str(threads), str(out_bam)], binds=[out_bam.parent]),
        check=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect, download, and align zero-shot Mouse mESC / Drosophila S2 / GEO datasets via seqout."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--ref-dir", type=Path, default=DEFAULT_OUT_DIR.parent / "references")
    parser.add_argument(
        "--dataset",
        action="append",
        default=[],
        help="Dataset(s) from seqout_datasets: mouse_mesc, drosophila_s2, human_geo_groseq, or all",
    )
    parser.add_argument("--max-samples", type=int, default=None, help="Cap number of GSM samples per study")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--trim", action="store_true", help="Trim FASTQs with fastp_1.4.0.sif prior to alignment")
    parser.add_argument("--subset-chrs", type=str, default=None, help="Optional comma-separated chromosomes to slice aligned BAMs")
    parser.add_argument("--dry-run", "--inspect", dest="dry_run", action="store_true", help="Inspect study manifests and FASTQ sizes via seqout without downloading")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-align", action="store_true")
    args = parser.parse_args()

    with args.manifest.open() as fh:
        manifest = json.load(fh)

    seqout_cfgs = manifest["seqout_datasets"]
    chosen = args.dataset or ["drosophila_s2", "mouse_mesc"]
    if "all" in chosen:
        chosen = list(seqout_cfgs.keys())

    args.out_dir.mkdir(parents=True, exist_ok=True)
    resolved: dict[str, Any] = {}
    chrs = [c.strip() for c in args.subset_chrs.split(",") if c.strip()] if args.subset_chrs else []

    for dkey in chosen:
        if dkey not in seqout_cfgs:
            print(f"[warn] Unknown seqout dataset '{dkey}'", file=sys.stderr)
            continue
        dcfg = seqout_cfgs[dkey]
        ref_key = dcfg["reference"]
        ref_cfg = manifest["references"][ref_key]
        ref_sub = args.ref_dir / ref_key
        fasta = ref_sub / Path(ref_cfg["genome_fasta_gz"]).name.removesuffix(".gz")
        gtf = ref_sub / Path(ref_cfg["annotation_gtf_gz"]).name.removesuffix(".gz")

        resolved[dkey] = {"species": dcfg["species"], "reference": ref_key, "rna_bams": [], "nascent_bams": []}
        studies = [(s, "rna") for s in dcfg.get("rna", [])] + [(s, "nascent") for s in dcfg.get("nascent", [])]

        for scfg, kind in studies:
            gsms = scfg.get("gsms", [])
            if args.max_samples:
                gsms = gsms[:args.max_samples]
            info = inspect_and_resolve_study(scfg["gse"], gsms, srp_hint=scfg.get("srp"))
            gb = info["total_bytes"] / 1e9
            print(f"[{dkey}/{kind}] {scfg['gse']} ({info['srp']}) | samples={len(info['gsm_titles'])} | fastq={gb:.2f} GB")
            for gsm, srrs in info["gsm_to_srrs"].items():
                print(f"    {gsm} ({info['gsm_titles'].get(gsm, '')}) -> {srrs}")

            if args.dry_run:
                continue

            if not args.skip_align:
                if not fasta.exists() or not gtf.exists():
                    raise FileNotFoundError(
                        f"Missing reference files for {ref_key}: {fasta} / {gtf}. "
                        f"Run bench/fetch_encode.py --cohort references first."
                    )
                if kind == "rna":
                    star_idx = args.out_dir / "indexes" / ref_key / "star"
                    ensure_star_index(fasta, gtf, star_idx, args.threads)
                else:
                    bt2_idx = args.out_dir / "indexes" / ref_key / "bowtie2" / ref_key
                    ensure_bowtie2_index(fasta, bt2_idx, args.threads)

            for gsm, srrs in info["gsm_to_srrs"].items():
                fq_dir = args.out_dir / dkey / kind / scfg["gse"] / gsm / "fastq"
                sample_r1: list[Path] = []
                sample_r2: list[Path] = []
                for srr in srrs:
                    if not args.skip_download:
                        fqs = download_srr_fastqs(
                            srr,
                            fq_dir,
                            fastq_files=info.get("fastq_files"),
                            srp=info.get("srp"),
                        )
                    else:
                        fqs = sorted(fq_dir.glob(f"{srr}*.f*q.gz"))
                    r1s, r2s = group_paired_fastqs(fqs)
                    if args.trim and r1s:
                        trim_dir = fq_dir.parent / "trimmed"
                        if r2s:
                            tr1, tr2 = [], []
                            for a, b in zip(r1s, r2s):
                                t1, t2 = trim_with_fastp(a, b, trim_dir, args.threads)
                                tr1.append(t1)
                                if t2:
                                    tr2.append(t2)
                            r1s, r2s = tr1, tr2
                        else:
                            r1s = [trim_with_fastp(a, None, trim_dir, args.threads)[0] for a in r1s]
                    sample_r1.extend(r1s)
                    if r2s:
                        sample_r2.extend(r2s)

                if args.skip_align or not sample_r1:
                    continue

                bam_out = args.out_dir / dkey / kind / scfg["gse"] / gsm / f"{gsm}.sorted.bam"
                r2_arg = sample_r2 if sample_r2 and len(sample_r2) == len(sample_r1) else None
                if kind == "rna":
                    align_star(sample_r1, r2_arg, args.out_dir / "indexes" / ref_key / "star", bam_out, args.threads)
                    resolved[dkey]["rna_bams"].append(str(bam_out))
                else:
                    align_bowtie2(sample_r1, r2_arg, args.out_dir / "indexes" / ref_key / "bowtie2" / ref_key, bam_out, args.threads)
                    resolved[dkey]["nascent_bams"].append(str(bam_out))

                if chrs and bam_out.exists():
                    sub_bam = bam_out.with_name(f"{gsm}.{'_'.join(chrs)}.bam")
                    if not sub_bam.exists():
                        subprocess.run(
                            apptainer_cmd(
                                SAMTOOLS_SIF,
                                ["samtools", "view", "-@", str(args.threads), "-b", "-o", str(sub_bam), str(bam_out), *chrs],
                                binds=[bam_out.parent],
                            ),
                            check=True,
                        )
                        subprocess.run(
                            apptainer_cmd(SAMTOOLS_SIF, ["samtools", "index", "-@", str(args.threads), str(sub_bam)], binds=[bam_out.parent]),
                            check=True,
                        )

    out_manifest = args.out_dir / "resolved_seqout_manifest.json"
    with out_manifest.open("w") as fh:
        json.dump(resolved, fh, indent=2)
    print(f"[summary] Wrote {out_manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

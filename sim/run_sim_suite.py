#!/usr/bin/env python3
"""
Canonical synthetic multi-sample RNA+nascent validation gate & benchmark runner.

Canonical invocation:
  pixi run -e bench python3 sim/run_sim_suite.py --bin target/release/confluence
"""

from __future__ import annotations

import argparse
import json
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Ensure repo root is on sys.path so `from sim import ...` works regardless of cwd
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.eval_sim import (  # noqa: E402
    derive_sample_names,
    evaluate_predictions,
    parse_gnu_time_rss_mb,
    validate_confluence_gtf,
    validate_quant_tsv,
)
from sim.generate import SCENARIOS, generate_all  # noqa: E402


def read_fai_lengths(fai_path: Optional[Path]) -> Optional[Dict[str, int]]:
    if not fai_path or not fai_path.exists():
        return None
    out: Dict[str, int] = {}
    for line in fai_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        cols = line.split("\t")
        if len(cols) >= 2:
            out[cols[0]] = int(cols[1])
    return out


def build_confluence_cmd(
    bin_path: Path,
    run_cfg: dict,
    out_prefix: Path,
    threads: int,
    write_candidates: Optional[Path] = None,
) -> List[str]:
    cmd = [str(bin_path), "-o", str(out_prefix), "-t", str(threads)]
    if run_cfg["rna"]:
        cmd += ["--rna", ",".join(run_cfg["rna"])]
    for ns in run_cfg["nascent"]:
        cmd += ["--nascent", ns]
    if run_cfg.get("fasta"):
        cmd += ["-f", run_cfg["fasta"]]
    if run_cfg.get("guide"):
        cmd += ["-G", run_cfg["guide"]]
    if write_candidates is not None:
        cmd += ["--write-candidates", str(write_candidates)]
    return cmd


def _find_gnu_time() -> Optional[str]:
    """Locate GNU time (`-v` capable), avoiding BSD `/usr/bin/time` on macOS."""
    for cand in (shutil.which("gtime"), "/usr/bin/time", shutil.which("time")):
        if not cand or not Path(cand).exists():
            continue
        try:
            chk = subprocess.run([cand, "--version"], capture_output=True, text=True, timeout=5)
            if "GNU" in (chk.stdout + chk.stderr):
                return cand
        except Exception:
            continue
    return None


_GNU_TIME_BIN: Optional[str] = _find_gnu_time()


def run_timed(cmd: List[str]) -> Tuple[int, float, Optional[float], str]:
    """Run command with GNU `time -v` if present, returning (rc, wall_s, peak_rss_mb, stderr)."""
    t0 = time.perf_counter()
    if _GNU_TIME_BIN:
        res = subprocess.run([_GNU_TIME_BIN, "-v", *cmd], capture_output=True, text=True)
        wall = time.perf_counter() - t0
        rss_mb = parse_gnu_time_rss_mb(res.stderr)
        return res.returncode, wall, rss_mb, res.stderr
    res = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    raw_rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    rss_mb = raw_rss / (1024.0 * 1024.0) if sys.platform == "darwin" else raw_rss / 1024.0
    return res.returncode, wall, round(rss_mb, 2), res.stderr


def check_run(
    bin_path: Path,
    sc_name: str,
    sc_info: dict,
    run_cfg: dict,
    work_dir: Path,
    det_threads: int,
    max_rss_mb: float,
) -> dict:
    run_name = run_cfg["name"]
    run_dir = work_dir / "runs" / run_name
    if run_dir.exists():
        shutil.rmtree(run_dir)
    (run_dir / "t1").mkdir(parents=True, exist_ok=True)
    (run_dir / "tN").mkdir(parents=True, exist_ok=True)
    (run_dir / "cands").mkdir(parents=True, exist_ok=True)

    p_t1 = run_dir / "t1" / "out"
    p_tN = run_dir / "tN" / "out"
    p_wc = run_dir / "cands" / "out"
    cands_gtf = run_dir / "cands" / "out.cands.gtf"

    rc1, wall1, rss1, err1 = run_timed(build_confluence_cmd(bin_path, run_cfg, p_t1, threads=1))
    rcN, wallN, rssN, errN = run_timed(build_confluence_cmd(bin_path, run_cfg, p_tN, threads=det_threads))
    rcC, wallC, rssC, errC = run_timed(
        build_confluence_cmd(bin_path, run_cfg, p_wc, threads=det_threads, write_candidates=cands_gtf)
    )

    gate_errors: List[str] = []
    for tag, rc, err in (("t=1", rc1, err1), (f"t={det_threads}", rcN, errN), ("--write-candidates", rcC, errC)):
        if rc != 0:
            gate_errors.append(f"{run_name} ({tag}) exited with rc={rc}: {err.strip()[:400]}")

    peak_rss = max([r for r in (rss1, rssN, rssC) if r is not None], default=0.0)
    if peak_rss > max_rss_mb:
        gate_errors.append(f"{run_name}: peak RSS {peak_rss:.1f} MB > limit {max_rss_mb:.1f} MB")

    nascent_only = len(run_cfg["rna"]) == 0
    has_nascent = len(run_cfg["nascent"]) > 0
    emit_nascent_gtf = (not nascent_only) and has_nascent

    # Determinism (-t 1 vs -t N) and --write-candidates invariance
    exts = [".gtf", ".quant.tsv"] + ([".nascent.gtf"] if emit_nascent_gtf else [])
    det_ok = True
    wc_inv_ok = True
    if not gate_errors:
        for ext in exts:
            f1 = Path(str(p_t1) + ext)
            fN = Path(str(p_tN) + ext)
            fC = Path(str(p_wc) + ext)
            if not f1.exists() or not fN.exists():
                gate_errors.append(f"{run_name}: missing output {ext}")
                det_ok = False
                continue
            b1, bN = f1.read_bytes(), fN.read_bytes()
            if b1 != bN:
                gate_errors.append(f"{run_name}: non-deterministic {ext} between -t 1 and -t {det_threads}")
                det_ok = False
            if not fC.exists() or fC.read_bytes() != bN:
                gate_errors.append(f"{run_name}: --write-candidates altered {ext}")
                wc_inv_ok = False

    # Schema checks
    fai_path = Path(sc_info["fasta"] + ".fai") if sc_info.get("fasta") else None
    chrom_lengths = read_fai_lengths(fai_path)
    gtf_N = Path(str(p_tN) + ".gtf")
    quant_N = Path(str(p_tN) + ".quant.tsv")
    ngtf_N = Path(str(p_tN) + ".nascent.gtf")

    if not gate_errors:
        if nascent_only:
            txs, g_errs = validate_confluence_gtf(gtf_N, kind="nascent", chrom_lengths=chrom_lengths)
            gate_errors.extend(g_errs)
            n_names = derive_sample_names(run_cfg["nascent"], is_nascent=True)
            q_errs, _ = validate_quant_tsv(quant_N, txs, n_names, nascent_only=True)
            gate_errors.extend(q_errs)
            # In N=0 mode, <out>.nascent.gtf must NOT be emitted
            if ngtf_N.exists():
                gate_errors.append(f"{run_name}: unexpected {ngtf_N.name} emitted in N=0 mode")
        else:
            txs, g_errs = validate_confluence_gtf(
                gtf_N, kind="mature", has_nascent=has_nascent, chrom_lengths=chrom_lengths
            )
            gate_errors.extend(g_errs)
            r_names = derive_sample_names(run_cfg["rna"], is_nascent=False)
            q_errs, _ = validate_quant_tsv(quant_N, txs, r_names, nascent_only=False)
            gate_errors.extend(q_errs)
            if emit_nascent_gtf:
                _, ng_errs = validate_confluence_gtf(ngtf_N, kind="nascent", chrom_lengths=chrom_lengths)
                gate_errors.extend(ng_errs)
            elif ngtf_N.exists():
                gate_errors.append(f"{run_name}: unexpected {ngtf_N.name} emitted when M=0")

        # --write-candidates schema & superset check
        cand_txs, c_errs = validate_confluence_gtf(
            cands_gtf, kind="candidates", has_nascent=has_nascent, chrom_lengths=chrom_lengths
        )
        gate_errors.extend(c_errs)
        if not nascent_only:
            emitted_sigs = {(t.chrom, t.strand, tuple(t.exons)) for t in txs}
            cand_sigs = {(t.chrom, t.strand, tuple(t.exons)) for t in cand_txs}
            if not emitted_sigs.issubset(cand_sigs):
                missing_n = len(emitted_sigs - cand_sigs)
                gate_errors.append(f"{run_name}: --write-candidates missing {missing_n} emitted transcripts")

    metrics = {}
    if gtf_N.exists():
        metrics = evaluate_predictions(
            gtf_N,
            Path(sc_info["truth_gtf"]),
            cand_gtf=cands_gtf if not nascent_only else None,
            nascent_gtf=ngtf_N if emit_nascent_gtf else None,
            guide_gtf=Path(run_cfg["guide"]) if run_cfg.get("guide") else None,
            nascent_only=nascent_only,
            run_gffcompare=True,
        )

    passed = len(gate_errors) == 0
    return {
        "scenario": sc_name,
        "run": run_name,
        "n_rna": len(run_cfg["rna"]),
        "n_nascent": len(run_cfg["nascent"]),
        "has_fasta": bool(run_cfg.get("fasta")),
        "has_guide": bool(run_cfg.get("guide")),
        "passed_structural_gate": passed,
        "determinism_ok": det_ok,
        "write_candidates_inv_ok": wc_inv_ok,
        "wall_t1_s": round(wall1, 3),
        "wall_tN_s": round(wallN, 3),
        "peak_rss_mb": peak_rss,
        "gate_errors": gate_errors[:20],
        "metrics": metrics,
    }


def print_summary_table(results: List[dict], det_threads: int) -> None:
    hdr = (
        f"{'Run':<20} {'N/M':>5} {'Gate':>6} {'Det':>5} {'WC':>4} "
        f"{'RSS(MB)':>8} {'tN(s)':>6} {'Emit/Cand':>11} {'IC-F1(emit/cand)':>17} {'Nasc-F1':>8}"
    )
    print("\n" + hdr)
    print("-" * len(hdr))
    for r in results:
        nm = f"{r['n_rna']}/{r['n_nascent']}"
        gate = "PASS" if r["passed_structural_gate"] else "FAIL"
        det = "OK" if r["determinism_ok"] else "ERR"
        wc = "OK" if r["write_candidates_inv_ok"] else "ERR"
        m = r.get("metrics", {})
        if r["n_rna"] == 0:
            ec = f"{m.get('n_pred', 0)}/{m.get('n_truth', 0)}"
            ic_str = "-"
            nf1 = f"{m.get('f1', 0.0):.3f}"
        else:
            em = m.get("emitted", {})
            ca = m.get("candidates") or {}
            ec = f"{em.get('n_pred_total', 0)}/{ca.get('n_pred_total', 0)}"
            ic_str = f"{em.get('intron_chain_f1', 0.0):.3f}/{ca.get('intron_chain_f1', 0.0):.3f}"
            ntu = m.get("nascent_tus")
            nf1 = f"{ntu.get('f1', 0.0):.3f}" if ntu else "-"
        print(
            f"{r['run']:<20} {nm:>5} {gate:>6} {det:>5} {wc:>4} "
            f"{r['peak_rss_mb']:>8.1f} {r['wall_tN_s']:>6.2f} {ec:>11} {ic_str:>17} {nf1:>8}"
        )
    print(f"(Determinism checked: -t 1 vs -t {det_threads}; RSS limit: 4096.0 MB; weights: current embedded CFLW)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run confluence synthetic E2E suite & Pre-Training Structural Gate.")
    parser.add_argument("--bin", type=Path, default=Path("target/release/confluence"), help="Path to confluence binary")
    parser.add_argument("--out-dir", type=Path, default=Path("sim/out"), help="Working/output directory")
    parser.add_argument("--scenarios", nargs="*", default=list(SCENARIOS), choices=list(SCENARIOS))
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--det-threads", type=int, default=4, help="Thread count compared against -t 1")
    parser.add_argument("--max-rss-mb", type=float, default=4096.0)
    parser.add_argument("--skip-generate", action="store_true", help="Reuse existing sim/out/data/manifest.json")
    args = parser.parse_args()

    bin_path = args.bin.resolve()
    if not bin_path.exists():
        raise SystemExit(f"confluence binary not found: {bin_path}")

    data_dir = args.out_dir / "data"
    if args.skip_generate and (data_dir / "manifest.json").exists():
        manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    else:
        manifest = generate_all(data_dir, scenarios=args.scenarios, seed=args.seed)

    results: List[dict] = []
    for sc in args.scenarios:
        sc_info = manifest["scenarios"][sc]
        for run_cfg in sc_info["runs"]:
            res = check_run(
                bin_path=bin_path,
                sc_name=sc,
                sc_info=sc_info,
                run_cfg=run_cfg,
                work_dir=args.out_dir,
                det_threads=args.det_threads,
                max_rss_mb=args.max_rss_mb,
            )
            results.append(res)

    all_passed = all(r["passed_structural_gate"] for r in results)
    summary = {
        "binary": str(bin_path),
        "det_threads": args.det_threads,
        "max_rss_mb": args.max_rss_mb,
        "all_passed_structural_gate": all_passed,
        "runs": results,
    }
    summary_path = args.out_dir / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print_summary_table(results, args.det_threads)
    print(f"\nFull JSON report written to {summary_path}")

    if not all_passed:
        print("\nGATE FAILURES:")
        for r in results:
            if not r["passed_structural_gate"]:
                for e in r["gate_errors"]:
                    print(f"  - [{r['run']}] {e}")
        raise SystemExit(1)

    print("\nALL PRE-TRAINING STRUCTURAL GATE CHECKS PASSED.")


if __name__ == "__main__":
    main()

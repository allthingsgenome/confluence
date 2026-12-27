#!/usr/bin/env python3
"""Non-interactive GCP Compute Engine GPU training runner for Confluence.

Provisions an ephemeral GPU VM (default: NVIDIA L4 on `g2-standard-8`), uploads a
compact tarball of `training/` + prepared train/val shards, streams `train_boundary.py`
or `train_scorer.py` live with `PYTHONUNBUFFERED=1`, downloads `*_best.pt`, `*_last.pt`,
and `train.log`, and ALWAYS runs `stop` or `delete --delete-disks=all` in `finally`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_PROJECT = os.environ.get("CONFLUENCE_GCP_PROJECT", "")
DEFAULT_ZONE = "us-central1-a"
DEFAULT_FALLBACK_ZONES = (
    "us-central1-b,us-central1-c,"
    "us-east4-a,us-east4-c,"
    "us-east1-b,us-east1-c,us-east1-d,"
    "us-west1-a,us-west1-b,us-west1-c,"
    "us-west4-a,us-west4-c"
)
DEFAULT_MACHINE_TYPE = "g2-standard-8"
DEFAULT_IMAGE_FAMILY = "pytorch-2-9-cu129-ubuntu-2404-nvidia-580"
DEFAULT_IMAGE_PROJECT = "deeplearning-platform-release"
DEFAULT_BOOT_DISK_SIZE = "100GB"
DEFAULT_BOOT_DISK_TYPE = "pd-balanced"
DEFAULT_MAX_RUN_DURATION = "90m"
DEFAULT_INSTANCE_TERMINATION_ACTION = "DELETE"
DEFAULT_MAINTENANCE_POLICY = "TERMINATE"
DEFAULT_LABELS = "purpose=confluence-train"

REMOTE_TARBALL = "confluence_job.tar.gz"
REMOTE_WORK_DIR = "$HOME/confluence_work"
REMOTE_OUT_REL = "confluence_work/out"
REMOTE_SHARDS_ARG = "shards"
REMOTE_OUT_ARG = "out"
REMOTE_INIT_ARG_DIR = "init_weights"

TASK_CONFIG: Dict[str, Dict[str, Any]] = {
    "boundary": {
        "script": "training/train_boundary.py",
        "shard_prefixes": ("boundary_train_", "boundary_val_"),
        "artifacts": ("boundary_best.pt", "boundary_last.pt", "train.log"),
    },
    "scorer": {
        "script": "training/train_scorer.py",
        "shard_prefixes": ("scorer_train_", "scorer_val_"),
        "artifacts": ("scorer_best.pt", "scorer_last.pt", "train.log"),
    },
}

EXCLUDED_TEST_CHROMS = frozenset({"chr1", "chr10", "chrx", "1", "10", "x"})

CAPACITY_ERROR_PATTERNS = (
    "ZONE_RESOURCE_POOL_EXHAUSTED",
    "RESOURCE_POOL_EXHAUSTED",
    "does not have enough resources available",
    "stockout",
    "not available in zone",
    "QUOTA_EXCEEDED",
)


def default_vm_name(task: str, now: Optional[dt.datetime] = None) -> str:
    ts = (now or dt.datetime.now(dt.timezone.utc)).strftime("%Y%m%d-%H%M%S")
    clean_task = re.sub(r"[^a-z0-9-]", "-", task.lower()).strip("-") or "job"
    return f"confluence-train-{clean_task}-{ts}"[:63].rstrip("-")


def parse_zone_candidates(primary_zone: str, fallback_zones: str) -> List[str]:
    zones: List[str] = []
    for raw in [primary_zone, *(fallback_zones.split(",") if fallback_zones else [])]:
        z = raw.strip()
        if z and z not in zones:
            zones.append(z)
    if not zones:
        raise ValueError("At least one GCP zone must be specified")
    return zones


def is_zone_capacity_error(output: str) -> bool:
    low = output.lower()
    for pat in CAPACITY_ERROR_PATTERNS:
        if pat.lower() in low:
            return True
    return False


def build_create_instance_cmd(
    args: argparse.Namespace,
    *,
    vm_name: str,
    zone: str,
) -> List[str]:
    provisioning_model = "SPOT" if args.spot else "STANDARD"
    cmd = [
        args.gcloud_bin,
        "compute",
        "instances",
        "create",
        vm_name,
        f"--project={args.project}",
        f"--zone={zone}",
        f"--machine-type={args.machine_type}",
        f"--image-family={args.image_family}",
        f"--image-project={args.image_project}",
        f"--boot-disk-size={args.boot_disk_size}",
        f"--boot-disk-type={args.boot_disk_type}",
        f"--max-run-duration={args.max_run_duration}",
        f"--instance-termination-action={DEFAULT_INSTANCE_TERMINATION_ACTION}",
        f"--maintenance-policy={DEFAULT_MAINTENANCE_POLICY}",
        "--no-restart-on-failure",
        f"--provisioning-model={provisioning_model}",
        f"--labels={args.labels}",
    ]
    if not getattr(args, "external_ip", False):
        cmd.append("--no-address")
    cmd.append("--quiet")
    return cmd


def build_ssh_cmd(
    args: argparse.Namespace,
    *,
    vm_name: str,
    zone: str,
    remote_cmd: str,
    keepalive: bool = False,
) -> List[str]:
    cmd = [
        args.gcloud_bin,
        "compute",
        "ssh",
        vm_name,
        f"--project={args.project}",
        f"--zone={zone}",
        "--strict-host-key-checking=no",
    ]
    if not getattr(args, "external_ip", False):
        cmd.append("--tunnel-through-iap")
    cmd.append("--quiet")
    if keepalive:
        cmd.extend(
            [
                "--ssh-flag=-o",
                "--ssh-flag=ServerAliveInterval=30",
                "--ssh-flag=-o",
                "--ssh-flag=ServerAliveCountMax=10",
            ]
        )
    cmd.append(f"--command={remote_cmd}")
    return cmd


def build_scp_upload_cmd(
    args: argparse.Namespace,
    *,
    vm_name: str,
    zone: str,
    local_path: Path,
    remote_path: str = REMOTE_TARBALL,
) -> List[str]:
    cmd = [
        args.gcloud_bin,
        "compute",
        "scp",
        f"--project={args.project}",
        f"--zone={zone}",
        "--strict-host-key-checking=no",
        "--compress",
    ]
    if not getattr(args, "external_ip", False):
        cmd.append("--tunnel-through-iap")
    cmd.extend(["--quiet", str(local_path), f"{vm_name}:{remote_path}"])
    return cmd


def build_scp_download_cmd(
    args: argparse.Namespace,
    *,
    vm_name: str,
    zone: str,
    remote_path: str,
    local_dest: Path,
) -> List[str]:
    cmd = [
        args.gcloud_bin,
        "compute",
        "scp",
        f"--project={args.project}",
        f"--zone={zone}",
        "--strict-host-key-checking=no",
        "--compress",
    ]
    if not getattr(args, "external_ip", False):
        cmd.append("--tunnel-through-iap")
    cmd.extend(["--quiet", f"{vm_name}:{remote_path}", str(local_dest)])
    return cmd


def build_cleanup_cmd(
    args: argparse.Namespace,
    *,
    vm_name: str,
    zone: str,
) -> List[str]:
    if args.cleanup == "delete":
        return [
            args.gcloud_bin,
            "compute",
            "instances",
            "delete",
            vm_name,
            f"--project={args.project}",
            f"--zone={zone}",
            "--delete-disks=all",
            "--quiet",
        ]
    return [
        args.gcloud_bin,
        "compute",
        "instances",
        "stop",
        vm_name,
        f"--project={args.project}",
        f"--zone={zone}",
        "--quiet",
    ]


def build_readiness_probe_script(task: str) -> str:
    """Shell snippet that verifies nvidia-smi and finds a CUDA-capable Python."""
    _ = task
    py_check = (
        "import torch; "
        "assert torch.cuda.is_available(), 'CUDA unavailable'; "
        "print('CUDA_OK', torch.__version__, torch.cuda.get_device_name(0))"
    )
    return (
        "set -e; "
        "GPU_INFO=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n 1); "
        "echo \"CONFLUENCE_GPU=${GPU_INFO}\"; "
        "CANDIDATES=\"$(command -v python3 || true) /opt/conda/bin/python /opt/conda/bin/python3 "
        "/opt/pytorch/bin/python /opt/pytorch/bin/python3 /opt/venv/bin/python /usr/local/bin/python3 /usr/bin/python3\"; "
        "for env_py in /opt/conda/envs/*/bin/python /opt/deeplearning/*/bin/python /opt/venv/*/bin/python; do "
        "  if [ -x \"$env_py\" ]; then CANDIDATES=\"$CANDIDATES $env_py\"; fi; "
        "done; "
        "FOUND=\"\"; "
        "for py in $CANDIDATES; do "
        f"  if [ -x \"$py\" ] && \"$py\" -c {shlex.quote(py_check)} >/dev/null 2>&1; then "
        "    FOUND=\"$py\"; break; "
        "  fi; "
        "done; "
        "if [ -z \"$FOUND\" ] && command -v conda >/dev/null 2>&1; then "
        "  CONDA_BASE=$(conda info --base 2>/dev/null || true); "
        "  for py in \"$CONDA_BASE/bin/python\" \"$CONDA_BASE\"/envs/*/bin/python; do "
        f"    if [ -x \"$py\" ] && \"$py\" -c {shlex.quote(py_check)} >/dev/null 2>&1; then "
        "      FOUND=\"$py\"; break; "
        "    fi; "
        "  done; "
        "fi; "
        "if [ -z \"$FOUND\" ]; then "
        "  echo 'CONFLUENCE_PYTHON_NOT_FOUND' >&2; exit 42; "
        "fi; "
        "echo \"CONFLUENCE_PYTHON=${FOUND}\""
    )


def parse_readiness_output(stdout: str) -> Tuple[Optional[str], Optional[str]]:
    py_path: Optional[str] = None
    gpu_info: Optional[str] = None
    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith("CONFLUENCE_PYTHON="):
            py_path = line.split("=", 1)[1].strip()
        elif line.startswith("CONFLUENCE_GPU="):
            gpu_info = line.split("=", 1)[1].strip()
    return py_path, gpu_info


def build_training_passthrough_args(
    args: argparse.Namespace,
    *,
    remote_init_path: Optional[str] = None,
) -> List[str]:
    out: List[str] = []
    if args.epochs is not None:
        out.extend(["--epochs", str(args.epochs)])
    if args.task == "boundary":
        if args.batch_size is not None:
            out.extend(["--batch-size", str(args.batch_size)])
    else:
        if args.batch_loci is not None:
            out.extend(["--batch-loci", str(args.batch_loci)])
        elif args.batch_size is not None:
            out.extend(["--batch-loci", str(args.batch_size)])
    if args.lr is not None:
        out.extend(["--lr", str(args.lr)])
    if args.patience is not None:
        out.extend(["--patience", str(args.patience)])
    if args.num_workers is not None:
        out.extend(["--num-workers", str(args.num_workers)])
    if args.seed is not None:
        out.extend(["--seed", str(args.seed)])
    if remote_init_path is not None:
        flag = "--init-cflw" if args.task == "boundary" else "--init-from"
        out.extend([flag, remote_init_path])
    for chunk in args.extra_args or []:
        out.extend(shlex.split(chunk))
    return out


def build_remote_train_command(
    task: str,
    *,
    remote_python: str,
    train_args: Sequence[str],
) -> str:
    script = TASK_CONFIG[task]["script"]
    py_q = shlex.quote(remote_python)
    cli_parts = [
        py_q,
        "-u",
        shlex.quote(script),
        "--shard-dir",
        REMOTE_SHARDS_ARG,
        "--out-dir",
        REMOTE_OUT_ARG,
        *(shlex.quote(a) for a in train_args),
    ]
    train_cmd = " ".join(cli_parts)
    dep_check = (
        f"{py_q} -c 'import numpy' >/dev/null 2>&1 || "
        f"{py_q} -m pip install --quiet --break-system-packages numpy; "
    )
    return (
        "set -eo pipefail; "
        f"rm -rf \"{REMOTE_WORK_DIR}\" && mkdir -p \"{REMOTE_WORK_DIR}/{REMOTE_OUT_ARG}\"; "
        f"tar -xzf \"$HOME/{REMOTE_TARBALL}\" -C \"{REMOTE_WORK_DIR}\"; "
        f"cd \"{REMOTE_WORK_DIR}\"; "
        f"{dep_check}"
        f"PYTHONUNBUFFERED=1 {train_cmd} 2>&1 | tee {REMOTE_OUT_ARG}/train.log"
    )


def _audit_shard_manifest_anti_leakage(manifest_path: Path) -> None:
    if not manifest_path.is_file():
        return
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    for shard in data.get("shards") or []:
        for ch in shard.get("chroms") or []:
            if str(ch).strip().lower() in EXCLUDED_TEST_CHROMS:
                raise ValueError(
                    f"ANTI-LEAKAGE VIOLATION: test chrom '{ch}' found in {manifest_path} ({shard.get('path')})"
                )


def pack_job_tarball(
    repo_root: Path,
    shard_dir: Path,
    task: str,
    dest_tar_gz: Path,
    *,
    init_weights: Optional[Path] = None,
) -> Dict[str, Any]:
    training_dir = repo_root / "training"
    if not training_dir.is_dir():
        raise FileNotFoundError(f"Expected training/ directory at {training_dir}")
    if not shard_dir.is_dir():
        raise FileNotFoundError(f"Shard directory does not exist: {shard_dir}")

    _audit_shard_manifest_anti_leakage(shard_dir / "manifest.json")

    train_prefix, val_prefix = TASK_CONFIG[task]["shard_prefixes"]
    train_shards = sorted(shard_dir.glob(f"{train_prefix}*.npz"))
    val_shards = sorted(shard_dir.glob(f"{val_prefix}*.npz"))
    if not train_shards or not val_shards:
        raise FileNotFoundError(
            f"Expected {train_prefix}*.npz and {val_prefix}*.npz in {shard_dir}"
        )

    py_files = sorted(p for p in training_dir.glob("*.py") if p.is_file())
    if not py_files:
        raise FileNotFoundError(f"No Python files found in {training_dir}")

    if init_weights is not None and not init_weights.is_file():
        raise FileNotFoundError(f"Init weights file does not exist: {init_weights}")

    with tarfile.open(dest_tar_gz, "w:gz") as tf:
        for p in py_files:
            tf.add(p, arcname=f"training/{p.name}")
        for sp in train_shards + val_shards:
            tf.add(sp, arcname=f"shards/{sp.name}")
        manifest_file = shard_dir / "manifest.json"
        if manifest_file.is_file():
            tf.add(manifest_file, arcname="shards/manifest.json")
        if init_weights is not None:
            tf.add(init_weights, arcname=f"init_weights/{init_weights.name}")

    return {
        "tarball": str(dest_tar_gz),
        "bytes": dest_tar_gz.stat().st_size,
        "num_py_files": len(py_files),
        "num_train_shards": len(train_shards),
        "num_val_shards": len(val_shards),
        "remote_init_path": (
            f"{REMOTE_INIT_ARG_DIR}/{init_weights.name}" if init_weights is not None else None
        ),
    }


def _fmt_cmd(cmd: Sequence[str]) -> str:
    return " ".join(shlex.quote(c) for c in cmd)


def _create_vm_with_fallback(
    args: argparse.Namespace,
    *,
    vm_name: str,
    zones: Sequence[str],
) -> str:
    last_err = ""
    for idx, zone in enumerate(zones):
        cmd = build_create_instance_cmd(args, vm_name=vm_name, zone=zone)
        print(f"[gcp_train] Creating VM '{vm_name}' in zone '{zone}'...", flush=True)
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            print(f"[gcp_train] Created VM '{vm_name}' in zone '{zone}'.", flush=True)
            return zone
        combined = f"{proc.stdout}\n{proc.stderr}".strip()
        last_err = combined
        if idx + 1 < len(zones) and is_zone_capacity_error(combined):
            print(
                f"[gcp_train] Zone '{zone}' exhausted/unavailable; retrying fallback zone '{zones[idx + 1]}'...",
                file=sys.stderr,
                flush=True,
            )
            continue
        raise RuntimeError(
            f"Failed to create VM '{vm_name}' in zone '{zone}' (exit {proc.returncode}): {combined}"
        )
    raise RuntimeError(f"Failed to create VM '{vm_name}' across all zones {list(zones)}: {last_err}")


def _wait_for_ssh_and_gpu(
    args: argparse.Namespace,
    *,
    vm_name: str,
    zone: str,
) -> Tuple[str, str]:
    probe_script = build_readiness_probe_script(args.task)
    cmd = build_ssh_cmd(args, vm_name=vm_name, zone=zone, remote_cmd=probe_script)
    deadline = time.monotonic() + max(10, int(args.ssh_timeout))
    attempt = 0
    last_msg = ""
    while time.monotonic() < deadline:
        attempt += 1
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=45, check=False)
        except subprocess.TimeoutExpired:
            last_msg = "SSH probe timed out"
            time.sleep(max(1, int(args.ssh_poll_interval)))
            continue
        if proc.returncode == 0:
            py_path, gpu_info = parse_readiness_output(proc.stdout)
            if py_path:
                print(
                    f"[gcp_train] VM ready (attempt {attempt}): GPU={gpu_info or 'detected'} python={py_path}",
                    flush=True,
                )
                return py_path, gpu_info or ""
            last_msg = f"Probe returned 0 but did not report CONFLUENCE_PYTHON: {proc.stdout.strip()}"
        else:
            last_msg = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or ["unknown error"]
            last_msg = last_msg[0]
        print(
            f"[gcp_train] Waiting for SSH/CUDA readiness on '{vm_name}' (attempt {attempt}): {last_msg}",
            flush=True,
        )
        time.sleep(max(1, int(args.ssh_poll_interval)))
    raise TimeoutError(
        f"VM '{vm_name}' in zone '{zone}' did not become SSH+CUDA ready within {args.ssh_timeout}s: {last_msg}"
    )


def _download_artifacts(
    args: argparse.Namespace,
    *,
    vm_name: str,
    zone: str,
) -> List[Path]:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    downloaded: List[Path] = []
    for fname in TASK_CONFIG[args.task]["artifacts"]:
        remote_file = f"{REMOTE_OUT_REL}/{fname}"
        local_file = args.out_dir / fname
        cmd = build_scp_download_cmd(
            args,
            vm_name=vm_name,
            zone=zone,
            remote_path=remote_file,
            local_dest=local_file,
        )
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)
        if proc.returncode == 0 and local_file.is_file():
            downloaded.append(local_file)
            print(
                f"[gcp_train] Downloaded {fname} -> {local_file} ({local_file.stat().st_size} bytes)",
                flush=True,
            )
        else:
            detail = (proc.stderr or proc.stdout).strip()
            print(
                f"[gcp_train] Note: could not download {remote_file} (exit {proc.returncode}): {detail}",
                file=sys.stderr,
                flush=True,
            )
    return downloaded


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gcp_train.py",
        description="Run Confluence BoundaryNet or PathScorerNet training on an ephemeral GCP Compute Engine GPU VM.",
    )
    parser.add_argument("--task", choices=("boundary", "scorer"), required=True, help="Training task")
    parser.add_argument("--shard-dir", type=Path, required=True, help="Local directory containing prepared shards")
    parser.add_argument("--out-dir", type=Path, required=True, help="Local output directory for downloaded checkpoints & logs")
    parser.add_argument("--vm-name", type=str, default=None, help="VM name (default: confluence-train-<task>-<timestamp>)")
    parser.add_argument(
        "--project",
        type=str,
        default=None,
        help="GCP project ID (or set CONFLUENCE_GCP_PROJECT environment variable)",
    )
    parser.add_argument("--zone", type=str, default=DEFAULT_ZONE, help=f"Primary GCP zone (default: {DEFAULT_ZONE})")
    parser.add_argument(
        "--fallback-zones",
        type=str,
        default=DEFAULT_FALLBACK_ZONES,
        help=f"Comma-separated fallback zones on capacity exhaustion (default: {DEFAULT_FALLBACK_ZONES})",
    )
    parser.add_argument(
        "--machine-type",
        type=str,
        default=DEFAULT_MACHINE_TYPE,
        help=f"GCE machine type (default: {DEFAULT_MACHINE_TYPE})",
    )
    parser.add_argument(
        "--image-family",
        type=str,
        default=DEFAULT_IMAGE_FAMILY,
        help=f"VM image family (default: {DEFAULT_IMAGE_FAMILY})",
    )
    parser.add_argument(
        "--image-project",
        type=str,
        default=DEFAULT_IMAGE_PROJECT,
        help=f"VM image project (default: {DEFAULT_IMAGE_PROJECT})",
    )
    parser.add_argument("--boot-disk-size", type=str, default=DEFAULT_BOOT_DISK_SIZE)
    parser.add_argument("--boot-disk-type", type=str, default=DEFAULT_BOOT_DISK_TYPE)
    parser.add_argument("--max-run-duration", type=str, default=DEFAULT_MAX_RUN_DURATION)
    parser.add_argument("--labels", type=str, default=DEFAULT_LABELS)
    parser.add_argument("--spot", action="store_true", help="Use SPOT provisioning model instead of STANDARD")
    parser.add_argument(
        "--external-ip",
        action="store_true",
        help="Assign an external IP and connect directly instead of --no-address + --tunnel-through-iap",
    )
    parser.add_argument(
        "--cleanup",
        choices=("stop", "delete"),
        default="stop",
        help="Cleanup action in finally block: stop (default) or delete (--delete-disks=all)",
    )
    parser.add_argument("--ssh-timeout", type=int, default=300, help="Seconds to wait for SSH + CUDA readiness")
    parser.add_argument("--ssh-poll-interval", type=int, default=10, help="Seconds between SSH readiness polls")
    parser.add_argument("--train-timeout", type=int, default=5100, help="Outer wall-clock timeout (s) for remote training")
    parser.add_argument("--gcloud-bin", type=str, default="gcloud", help="Path to gcloud CLI executable")
    parser.add_argument("--dry-run", action="store_true", help="Print planned gcloud commands and exit 0 without touching GCP")

    # Training passthrough arguments
    parser.add_argument("--epochs", type=int, default=None, help="Forwarded --epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Forwarded --batch-size (boundary) or --batch-loci (scorer)")
    parser.add_argument("--batch-loci", type=int, default=None, help="Forwarded --batch-loci (scorer)")
    parser.add_argument("--lr", type=float, default=None, help="Forwarded --lr")
    parser.add_argument("--patience", type=int, default=None, help="Forwarded --patience")
    parser.add_argument("--num-workers", type=int, default=None, help="Forwarded --num-workers")
    parser.add_argument("--seed", type=int, default=None, help="Forwarded --seed")
    parser.add_argument(
        "--init-weights",
        type=Path,
        default=None,
        help="Optional local checkpoint/CFLW file packed and passed via --init-cflw (boundary) or --init-from (scorer)",
    )
    parser.add_argument(
        "--extra-args",
        action="append",
        default=[],
        help="Additional CLI arguments forwarded verbatim to the training script (repeatable)",
    )
    return parser


def build_dry_run_plan(args: argparse.Namespace) -> Dict[str, Any]:
    vm_name = args.vm_name or default_vm_name(args.task)
    zones = parse_zone_candidates(args.zone, args.fallback_zones)
    primary_zone = zones[0]
    remote_init_path = (
        f"{REMOTE_INIT_ARG_DIR}/{args.init_weights.name}" if args.init_weights is not None else None
    )
    train_args = build_training_passthrough_args(args, remote_init_path=remote_init_path)
    create_cmds = [build_create_instance_cmd(args, vm_name=vm_name, zone=z) for z in zones]
    probe_cmd = build_ssh_cmd(
        args,
        vm_name=vm_name,
        zone=primary_zone,
        remote_cmd=build_readiness_probe_script(args.task),
    )
    upload_cmd = build_scp_upload_cmd(
        args,
        vm_name=vm_name,
        zone=primary_zone,
        local_path=Path("<tmp>/confluence_job.tar.gz"),
    )
    train_cmd = build_ssh_cmd(
        args,
        vm_name=vm_name,
        zone=primary_zone,
        remote_cmd=build_remote_train_command(
            args.task,
            remote_python="<discovered_cuda_python>",
            train_args=train_args,
        ),
        keepalive=True,
    )
    download_cmds = [
        build_scp_download_cmd(
            args,
            vm_name=vm_name,
            zone=primary_zone,
            remote_path=f"{REMOTE_OUT_REL}/{fname}",
            local_dest=args.out_dir / fname,
        )
        for fname in TASK_CONFIG[args.task]["artifacts"]
    ]
    cleanup_cmd = build_cleanup_cmd(args, vm_name=vm_name, zone=primary_zone)
    return {
        "vm_name": vm_name,
        "zones": zones,
        "task": args.task,
        "create_cmds": create_cmds,
        "probe_cmd": probe_cmd,
        "upload_cmd": upload_cmd,
        "train_cmd": train_cmd,
        "download_cmds": download_cmds,
        "cleanup_cmd": cleanup_cmd,
    }


def _resolve_project(args: argparse.Namespace) -> str:
    proj = (args.project or os.environ.get("CONFLUENCE_GCP_PROJECT") or "").strip()
    if not proj:
        raise ValueError(
            "GCP project ID is required: pass --project <GCP_PROJECT_ID> or set CONFLUENCE_GCP_PROJECT"
        )
    args.project = proj
    return proj


def run_gcp_training(args: argparse.Namespace) -> int:
    _resolve_project(args)
    if args.dry_run:
        plan = build_dry_run_plan(args)
        print(f"[dry-run] task={plan['task']} vm={plan['vm_name']} zones={','.join(plan['zones'])}")
        for idx, cmd in enumerate(plan["create_cmds"]):
            label = "create (primary)" if idx == 0 else f"create (fallback #{idx})"
            print(f"[dry-run] {label}: {_fmt_cmd(cmd)}")
        print(f"[dry-run] probe: {_fmt_cmd(plan['probe_cmd'])}")
        print(f"[dry-run] upload: {_fmt_cmd(plan['upload_cmd'])}")
        print(f"[dry-run] train: {_fmt_cmd(plan['train_cmd'])}")
        for dl in plan["download_cmds"]:
            print(f"[dry-run] download: {_fmt_cmd(dl)}")
        print(f"[dry-run] cleanup ({args.cleanup}): {_fmt_cmd(plan['cleanup_cmd'])}")
        return 0

    vm_name = args.vm_name or default_vm_name(args.task)
    zones = parse_zone_candidates(args.zone, args.fallback_zones)
    repo_root = Path(__file__).resolve().parent.parent

    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _on_sigterm(signum: int, _frame: Any) -> None:
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _on_sigterm)

    active_zone: Optional[str] = None
    train_rc = 1
    prev_env = {
        k: os.environ.get(k)
        for k in ("PYTHONPATH", "CLOUDSDK_PYTHON", "CLOUDSDK_PYTHON_SITEPACKAGES")
    }
    tmp_dir_obj = tempfile.TemporaryDirectory(prefix="confluence_gcp_")
    try:
        tmp_dir = tmp_dir_obj.name
        if not getattr(args, "external_ip", False):
            site_dir = Path(tmp_dir) / "iap_site"
            site_dir.mkdir(parents=True, exist_ok=True)
            (site_dir / "sitecustomize.py").write_text(
                "import socket as _socket\n"
                "_orig_gai = _socket.getaddrinfo\n"
                "def _ipv4_first_gai(host, port, family=0, type=0, proto=0, flags=0):\n"
                "    res = _orig_gai(host, port, family, type, proto, flags)\n"
                "    if family == 0:\n"
                "        v4 = [r for r in res if r[0] == _socket.AF_INET]\n"
                "        if v4:\n"
                "            return v4\n"
                "    return res\n"
                "_socket.getaddrinfo = _ipv4_first_gai\n",
                encoding="utf-8",
            )
            prev_pp = os.environ.get("PYTHONPATH", "")
            os.environ["PYTHONPATH"] = f"{site_dir}{os.pathsep}{prev_pp}" if prev_pp else str(site_dir)
            if not os.environ.get("CLOUDSDK_PYTHON"):
                os.environ["CLOUDSDK_PYTHON"] = sys.executable
            os.environ["CLOUDSDK_PYTHON_SITEPACKAGES"] = "1"

        tar_path = Path(tmp_dir) / "confluence_job.tar.gz"
        pack_info = pack_job_tarball(
            repo_root,
            args.shard_dir,
            args.task,
            tar_path,
            init_weights=args.init_weights,
        )
        print(
            f"[gcp_train] Packed {pack_info['num_py_files']} training/*.py + "
            f"{pack_info['num_train_shards']} train / {pack_info['num_val_shards']} val shards "
            f"({pack_info['bytes'] / (1024 * 1024):.2f} MiB)",
            flush=True,
        )

        active_zone = _create_vm_with_fallback(args, vm_name=vm_name, zones=zones)
        remote_python, _ = _wait_for_ssh_and_gpu(args, vm_name=vm_name, zone=active_zone)

        upload_cmd = build_scp_upload_cmd(
            args,
            vm_name=vm_name,
            zone=active_zone,
            local_path=tar_path,
        )
        print(f"[gcp_train] Uploading job archive to {vm_name}:{REMOTE_TARBALL}...", flush=True)
        up_proc = subprocess.run(upload_cmd, check=False)
        if up_proc.returncode != 0:
            raise RuntimeError(f"gcloud compute scp upload failed with exit code {up_proc.returncode}")

        train_args = build_training_passthrough_args(
            args,
            remote_init_path=pack_info["remote_init_path"],
        )
        remote_train_cmd = build_remote_train_command(
            args.task,
            remote_python=remote_python,
            train_args=train_args,
        )
        ssh_train_cmd = build_ssh_cmd(
            args,
            vm_name=vm_name,
            zone=active_zone,
            remote_cmd=remote_train_cmd,
            keepalive=True,
        )
        print(f"[gcp_train] Launching remote {args.task} training on {vm_name}...", flush=True)
        tr_proc = subprocess.run(
            ssh_train_cmd,
            timeout=max(60, int(args.train_timeout)),
            check=False,
        )
        train_rc = int(tr_proc.returncode)
        print(f"[gcp_train] Remote training exited with code {train_rc}.", flush=True)
        return train_rc
    finally:
        if active_zone is not None:
            try:
                _download_artifacts(args, vm_name=vm_name, zone=active_zone)
            except Exception as exc:
                print(f"[gcp_train] Warning: artifact download failed: {exc}", file=sys.stderr, flush=True)
            cleanup_cmd = build_cleanup_cmd(args, vm_name=vm_name, zone=active_zone)
            print(
                f"[gcp_train] Running cleanup ({args.cleanup}) on VM '{vm_name}' ({active_zone})...",
                flush=True,
            )
            cl_proc = subprocess.run(cleanup_cmd, capture_output=True, text=True, check=False)
            if cl_proc.returncode != 0:
                detail = (cl_proc.stderr or cl_proc.stdout).strip()
                print(
                    f"[gcp_train] ERROR: cleanup failed (exit {cl_proc.returncode}): {detail}",
                    file=sys.stderr,
                    flush=True,
                )
            else:
                print(f"[gcp_train] Cleanup ({args.cleanup}) succeeded for '{vm_name}'.", flush=True)
        for k, v in prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        tmp_dir_obj.cleanup()
        signal.signal(signal.SIGTERM, prev_sigterm)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return run_gcp_training(args)


if __name__ == "__main__":
    raise SystemExit(main())

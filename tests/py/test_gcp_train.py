from __future__ import annotations

import json
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any, List
from unittest import mock

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training import gcp_train  # noqa: E402


def _make_dummy_shards(shard_dir: Path, task: str, *, include_test_chrom: bool = False) -> None:
    shard_dir.mkdir(parents=True, exist_ok=True)
    if task == "boundary":
        np.savez_compressed(shard_dir / "boundary_train_000.npz", coarse_chroms=np.array(["chr2"]))
        np.savez_compressed(shard_dir / "boundary_val_000.npz", coarse_chroms=np.array(["chr8"]))
        chroms = ["chr1"] if include_test_chrom else ["chr2"]
    else:
        np.savez_compressed(shard_dir / "scorer_train_000.npz", chroms=np.array(["chr2"]))
        np.savez_compressed(shard_dir / "scorer_val_000.npz", chroms=np.array(["chr8"]))
        chroms = ["chrX"] if include_test_chrom else ["chr2"]
    manifest = {
        "shards": [
            {"task": task, "split": "train", "path": f"{task}_train_000.npz", "chroms": chroms},
            {"task": task, "split": "val", "path": f"{task}_val_000.npz", "chroms": ["chr8"]},
        ]
    }
    (shard_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


@pytest.mark.parametrize("task", ["boundary", "scorer"])
def test_dry_run_exits_zero_without_invoking_gcloud(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], task: str
) -> None:
    shard_dir = tmp_path / "shards"
    out_dir = tmp_path / "out"
    with mock.patch("subprocess.run") as m_run:
        rc = gcp_train.main(
            [
                "--task",
                task,
                "--shard-dir",
                str(shard_dir),
                "--out-dir",
                str(out_dir),
                "--vm-name",
                f"confluence-train-{task}-test",
                "--project",
                "example-gcp-project",
                "--epochs",
                "15",
                "--batch-size",
                "32",
                "--lr",
                "0.001",
                "--extra-args",
                "--patience 5",
                "--dry-run",
            ]
        )
    assert rc == 0
    m_run.assert_not_called()
    stdout = capsys.readouterr().out
    assert f"[dry-run] task={task}" in stdout
    assert "--project=example-gcp-project" in stdout
    assert "--zone=us-central1-a" in stdout
    assert "--zone=us-central1-b" in stdout
    assert "--zone=us-central1-c" in stdout
    assert "--machine-type=g2-standard-8" in stdout
    assert "--image-family=pytorch-2-9-cu129-ubuntu-2404-nvidia-580" in stdout
    assert "--image-project=deeplearning-platform-release" in stdout
    assert "--boot-disk-size=100GB" in stdout
    assert "--boot-disk-type=pd-balanced" in stdout
    assert "--max-run-duration=90m" in stdout
    assert "--instance-termination-action=DELETE" in stdout
    assert "--maintenance-policy=TERMINATE" in stdout
    assert "--no-restart-on-failure" in stdout
    assert "--provisioning-model=STANDARD" in stdout
    assert "--labels=purpose=confluence-train" in stdout
    assert "--quiet" in stdout
    assert "PYTHONUNBUFFERED=1" in stdout
    assert f"training/train_{task}.py" in stdout
    assert f"{task}_best.pt" in stdout
    assert f"{task}_last.pt" in stdout
    assert "train.log" in stdout
    assert "instances stop" in stdout


def test_command_construction_defaults_spot_and_cleanup_delete(tmp_path: Path) -> None:
    parser = gcp_train.build_parser()
    args_std = parser.parse_args(
        [
            "--task",
            "boundary",
            "--shard-dir",
            str(tmp_path / "shards"),
            "--out-dir",
            str(tmp_path / "out"),
            "--vm-name",
            "confluence-train-boundary-unit",
            "--project",
            "example-gcp-project",
        ]
    )
    create_std = gcp_train.build_create_instance_cmd(args_std, vm_name="confluence-train-boundary-unit", zone="us-central1-a")
    assert "--provisioning-model=STANDARD" in create_std
    assert "--no-address" in create_std
    assert "--quiet" in create_std

    ssh_std = gcp_train.build_ssh_cmd(
        args_std, vm_name="confluence-train-boundary-unit", zone="us-central1-a", remote_cmd="echo ok"
    )
    assert "--tunnel-through-iap" in ssh_std

    stop_cmd = gcp_train.build_cleanup_cmd(args_std, vm_name="confluence-train-boundary-unit", zone="us-central1-a")
    assert stop_cmd[:4] == ["gcloud", "compute", "instances", "stop"]
    assert "--quiet" in stop_cmd

    args_del = parser.parse_args(
        [
            "--task",
            "scorer",
            "--shard-dir",
            str(tmp_path / "shards"),
            "--out-dir",
            str(tmp_path / "out"),
            "--vm-name",
            "confluence-train-scorer-unit",
            "--project",
            "example-gcp-project",
            "--spot",
            "--cleanup",
            "delete",
            "--epochs",
            "25",
            "--batch-loci",
            "24",
            "--lr",
            "0.0015",
            "--extra-args",
            "--focal-gamma 1.5 --rank-weight 0.4",
        ]
    )
    create_spot = gcp_train.build_create_instance_cmd(args_del, vm_name="confluence-train-scorer-unit", zone="us-central1-b")
    assert "--provisioning-model=SPOT" in create_spot
    assert "--zone=us-central1-b" in create_spot
    assert "--quiet" in create_spot

    del_cmd = gcp_train.build_cleanup_cmd(args_del, vm_name="confluence-train-scorer-unit", zone="us-central1-b")
    assert del_cmd == [
        "gcloud",
        "compute",
        "instances",
        "delete",
        "confluence-train-scorer-unit",
        "--project=example-gcp-project",
        "--zone=us-central1-b",
        "--delete-disks=all",
        "--quiet",
    ]

    passthrough = gcp_train.build_training_passthrough_args(args_del)
    assert passthrough == [
        "--epochs",
        "25",
        "--batch-loci",
        "24",
        "--lr",
        "0.0015",
        "--focal-gamma",
        "1.5",
        "--rank-weight",
        "0.4",
    ]

    scp_up = gcp_train.build_scp_upload_cmd(
        args_del,
        vm_name="confluence-tb-scorer-unit",
        zone="us-central1-b",
        local_path=tmp_path / "job.tar.gz",
    )
    assert "--compress" in scp_up
    assert "--quiet" in scp_up

    remote_cmd = gcp_train.build_remote_train_command(
        "scorer",
        remote_python="/opt/conda/bin/python",
        train_args=passthrough,
    )
    assert "PYTHONUNBUFFERED=1 /opt/conda/bin/python -u training/train_scorer.py" in remote_cmd
    assert "tee out/train.log" in remote_cmd
    assert "--shard-dir shards --out-dir out" in remote_cmd


def test_no_forbidden_metrics_attribution_env_in_source() -> None:
    src = Path(gcp_train.__file__).read_text(encoding="utf-8")
    assert "CLOUDSDK_METRICS_REQUEST_ATTRIBUTION" not in src


def test_missing_project_raises_clear_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CONFLUENCE_GCP_PROJECT", raising=False)
    with pytest.raises(ValueError, match="GCP project ID is required"):
        gcp_train.main(
            [
                "--task",
                "boundary",
                "--shard-dir",
                str(tmp_path / "shards"),
                "--out-dir",
                str(tmp_path / "out"),
                "--dry-run",
            ]
        )


def test_pack_job_tarball_and_anti_leakage_rejection(tmp_path: Path) -> None:
    repo_root = Path(gcp_train.__file__).resolve().parent.parent
    shard_dir = tmp_path / "ok_shards"
    _make_dummy_shards(shard_dir, "boundary", include_test_chrom=False)

    tar_out = tmp_path / "job.tar.gz"
    info = gcp_train.pack_job_tarball(repo_root, shard_dir, "boundary", tar_out)
    assert info["num_train_shards"] == 1
    assert info["num_val_shards"] == 1
    with tarfile.open(tar_out, "r:gz") as tf:
        names = set(tf.getnames())
    assert "training/train_boundary.py" in names
    assert "shards/boundary_train_000.npz" in names
    assert "shards/boundary_val_000.npz" in names
    assert "shards/manifest.json" in names

    bad_dir = tmp_path / "bad_shards"
    _make_dummy_shards(bad_dir, "scorer", include_test_chrom=True)
    with pytest.raises(ValueError, match="ANTI-LEAKAGE VIOLATION"):
        gcp_train.pack_job_tarball(repo_root, bad_dir, "scorer", tmp_path / "bad.tar.gz")


def test_fallback_zone_and_finally_delete_on_mocked_execution(tmp_path: Path) -> None:
    shard_dir = tmp_path / "shards"
    out_dir = tmp_path / "out"
    _make_dummy_shards(shard_dir, "boundary")

    calls: List[List[str]] = []

    def fake_run(cmd: List[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(list(cmd))
        if cmd[:4] == ["gcloud", "compute", "instances", "create"]:
            if "--zone=us-central1-a" in cmd:
                return subprocess.CompletedProcess(
                    cmd, 1, "", "ERROR: ZONE_RESOURCE_POOL_EXHAUSTED in us-central1-a"
                )
            return subprocess.CompletedProcess(cmd, 0, "CREATED", "")
        if cmd[:3] == ["gcloud", "compute", "ssh"] and any("CONFLUENCE_PYTHON" in c for c in cmd):
            return subprocess.CompletedProcess(
                cmd,
                0,
                "CONFLUENCE_GPU=NVIDIA L4, 23034 MiB\nCONFLUENCE_PYTHON=/opt/conda/bin/python\n",
                "",
            )
        if cmd[:3] == ["gcloud", "compute", "scp"] and ":confluence_work/out/" in cmd[-2]:
            dest = Path(cmd[-1])
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"ok")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    with mock.patch("subprocess.run", side_effect=fake_run):
        rc = gcp_train.main(
            [
                "--task",
                "boundary",
                "--shard-dir",
                str(shard_dir),
                "--out-dir",
                str(out_dir),
                "--vm-name",
                "confluence-train-boundary-mock",
                "--project",
                "example-gcp-project",
                "--cleanup",
                "delete",
                "--epochs",
                "2",
            ]
        )

    assert rc == 0
    assert (out_dir / "boundary_best.pt").is_file()
    assert (out_dir / "boundary_last.pt").is_file()
    assert (out_dir / "train.log").is_file()
    # Verified fallback from us-central1-a -> us-central1-b and delete --delete-disks=all in finally
    create_calls = [c for c in calls if c[:4] == ["gcloud", "compute", "instances", "create"]]
    assert len(create_calls) == 2
    assert "--zone=us-central1-a" in create_calls[0]
    assert "--zone=us-central1-b" in create_calls[1]
    assert all("--quiet" in c for c in calls)
    del_calls = [c for c in calls if c[:4] == ["gcloud", "compute", "instances", "delete"]]
    assert len(del_calls) == 1
    assert "--zone=us-central1-b" in del_calls[0]
    assert "--delete-disks=all" in del_calls[0]


def test_finally_downloads_logs_and_stops_vm_on_training_failure(tmp_path: Path) -> None:
    shard_dir = tmp_path / "shards"
    out_dir = tmp_path / "out_fail"
    _make_dummy_shards(shard_dir, "scorer")
    init_pt = tmp_path / "seed_scorer.pt"
    init_pt.write_bytes(b"weights")

    calls: List[List[str]] = []

    def fake_run(cmd: List[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(list(cmd))
        if cmd[:3] == ["gcloud", "compute", "ssh"] and any("CONFLUENCE_PYTHON" in c for c in cmd):
            return subprocess.CompletedProcess(
                cmd,
                0,
                "CONFLUENCE_GPU=NVIDIA L4, 23034 MiB\nCONFLUENCE_PYTHON=/opt/pytorch/bin/python\n",
                "",
            )
        if cmd[:3] == ["gcloud", "compute", "ssh"] and any("train_scorer.py" in c for c in cmd):
            return subprocess.CompletedProcess(cmd, 1, "", "OOM")
        if cmd[:3] == ["gcloud", "compute", "scp"] and ":confluence_work/out/train.log" in cmd[-2]:
            dest = Path(cmd[-1])
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text("remote failure log\n", encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[:3] == ["gcloud", "compute", "scp"] and ":confluence_work/out/" in cmd[-2]:
            return subprocess.CompletedProcess(cmd, 1, "", "No such file")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    with mock.patch("subprocess.run", side_effect=fake_run):
        rc = gcp_train.main(
            [
                "--task",
                "scorer",
                "--shard-dir",
                str(shard_dir),
                "--out-dir",
                str(out_dir),
                "--vm-name",
                "confluence-train-scorer-fail",
                "--project",
                "example-gcp-project",
                "--init-weights",
                str(init_pt),
            ]
        )

    assert rc == 1
    assert (out_dir / "train.log").is_file()
    train_calls = [c for c in calls if c[:3] == ["gcloud", "compute", "ssh"] and any("train_scorer.py" in x for x in c)]
    assert len(train_calls) == 1
    assert any("--init-from init_weights/seed_scorer.pt" in x for x in train_calls[0])
    stop_calls = [c for c in calls if c[:4] == ["gcloud", "compute", "instances", "stop"]]
    assert len(stop_calls) == 1
    assert "--quiet" in stop_calls[0]

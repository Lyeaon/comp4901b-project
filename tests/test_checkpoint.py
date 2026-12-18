"""Checkpoint persistence helpers (W&B Artifacts, no network in tests).

The Kaggle CoT run was killed at the 12 h cap with only the last two
`checkpoint-*` dirs on disk; this module is how those dirs get off the box and
back into the next session. The W&B calls are mocked/skipped here so the layout,
naming and integrity logic are testable on the Mac.
"""
import json

import pytest

from vrag import checkpoint as ck


def _ckpt(root, step, *, base="unsloth/Qwen2.5-Coder-1.5B-Instruct-bnb-4bit"):
    d = root / f"checkpoint-{step}"
    d.mkdir(parents=True)
    (d / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": base, "r": 16}), encoding="utf-8"
    )
    (d / "adapter_model.safetensors").write_bytes(b"weights")
    (d / "optimizer.pt").write_bytes(b"optimizer")
    (d / "trainer_state.json").write_text(
        json.dumps({"global_step": step, "epoch": 0.9,
                    "log_history": [{"step": step, "loss": 0.69}]}),
        encoding="utf-8",
    )
    return d


def test_sha256_matches_hashlib(tmp_path):
    import hashlib

    f = tmp_path / "x.bin"
    f.write_bytes(b"abc")
    assert ck.sha256_file(f) == hashlib.sha256(b"abc").hexdigest()


def test_checkpoint_step_from_name_and_state(tmp_path):
    d = _ckpt(tmp_path, 1400)
    assert ck.checkpoint_step(d) == 1400
    weird = tmp_path / "adapter"
    weird.mkdir()
    (weird / "trainer_state.json").write_text('{"global_step": 42}', encoding="utf-8")
    assert ck.checkpoint_step(weird) == 42
    assert ck.checkpoint_step(tmp_path / "nothing") is None


def test_run_name_for():
    assert ck.run_name_for("/x/runs/sft_cot/checkpoint-1400") == "sft_cot"
    assert ck.run_name_for("/x/runs/sft_cot") == "sft_cot"


def test_resolve_checkpoint_by_step_and_latest(tmp_path):
    _ckpt(tmp_path / "run", 100)
    _ckpt(tmp_path / "run", 300)
    run = tmp_path / "run"
    assert ck.resolve_checkpoint(run, 100).name == "checkpoint-100"
    assert ck.resolve_checkpoint(run).name == "checkpoint-300"  # latest
    # a checkpoint dir is accepted directly
    assert ck.resolve_checkpoint(run / "checkpoint-100") == run / "checkpoint-100"
    with pytest.raises(SystemExit, match="does not exist"):
        ck.resolve_checkpoint(run, 999)


def test_resolve_rejects_empty_run(tmp_path):
    with pytest.raises(SystemExit, match="no checkpoint"):
        ck.resolve_checkpoint(tmp_path)
    with pytest.raises(SystemExit, match="no such"):
        ck.resolve_checkpoint(tmp_path / "missing")


def test_upload_interval_defaults_to_save_steps():
    class C(dict):
        pass

    assert ck.upload_interval(C(save_steps=100)) == 100
    assert ck.upload_interval(C(save_steps=100, checkpoint_upload_steps=0)) == 100
    assert ck.upload_interval(C(save_steps=100, checkpoint_upload_steps=200)) == 200
    assert ck.upload_interval(C()) == 100


def test_manifest_detects_tampering(tmp_path):
    d = _ckpt(tmp_path, 10)
    m = ck.write_manifest(d)
    assert "adapter_model.safetensors" in m["files"]
    assert "manifest.json" not in m["files"]
    ok, problems = ck.verify_manifest(d)
    assert ok and problems == []

    (d / "adapter_model.safetensors").write_bytes(b"changed")
    ok, problems = ck.verify_manifest(d)
    assert not ok
    assert any("sha256" in p for p in problems)


def test_verify_manifest_without_manifest_is_ok(tmp_path):
    d = _ckpt(tmp_path, 10)
    assert ck.verify_manifest(d) == (True, [])


def test_find_adapter_dir_root_and_nested(tmp_path):
    d = _ckpt(tmp_path, 10)
    assert ck.find_adapter_dir(d) == d
    nested = tmp_path / "artifact"
    nested.mkdir()
    import shutil

    shutil.copytree(d, nested / "checkpoint-10")
    assert ck.find_adapter_dir(nested) == nested / "checkpoint-10"
    empty = tmp_path / "empty"
    empty.mkdir()
    assert ck.find_adapter_dir(empty) is None


def test_push_dry_run_lists_files_and_does_not_upload(tmp_path, capsys):
    run = tmp_path / "runs" / "sft_cot"
    _ckpt(run, 1400)
    out = ck.push(run, step=1400, dry_run=True)
    assert out["dry_run"] is True
    assert out["artifact"] == "sft_cot-ckpt"
    assert out["step"] == 1400
    text = capsys.readouterr().out
    assert "adapter_model.safetensors" in text
    assert "optimizer.pt" in text


def test_push_adapter_only_dry_run(tmp_path, capsys):
    run = tmp_path / "runs" / "sft_cot"
    _ckpt(run, 1400)
    ck.push(run, step=1400, adapter_only=True, dry_run=True)
    text = capsys.readouterr().out
    assert "adapter_model.safetensors" in text
    assert "optimizer.pt" not in text


def test_pull_requires_step_or_latest():
    with pytest.raises(SystemExit, match="--step N or --latest"):
        ck.pull("sft_cot", dest="/tmp/x")


def test_cli_routes_ckpt_push_dry_run(tmp_path, capsys):
    from vrag.cli import main

    run = tmp_path / "runs" / "sft_cot"
    _ckpt(run, 1400)
    rc = main(["ckpt", "push", "--run", str(run), "--step", "1400", "--dry-run"])
    assert rc == 0
    assert "sft_cot-ckpt" in capsys.readouterr().out


# --- trainer integration (background uploader, no W&B) ------------------------

def test_uploader_stages_files_and_manifest(tmp_path):
    run = tmp_path / "runs" / "sft_cot"
    ckpt = _ckpt(run, 100)
    up = ck.CheckpointUploader(run_name="train-sft-cot", interval=100,
                               staging_root=tmp_path / "stage")
    stage = up._stage_checkpoint(ckpt, 100)
    assert stage.parent == tmp_path / "stage"
    assert stage.name.startswith("step-100-")
    assert (stage / "adapter_model.safetensors").read_bytes() == b"weights"
    assert (stage / "manifest.json").is_file()
    ok, problems = ck.verify_manifest(stage)
    assert ok and problems == []


def test_uploader_respects_interval(tmp_path):
    run = tmp_path / "runs" / "sft_cot"
    ckpt = _ckpt(run, 150)
    up = ck.CheckpointUploader(run_name="r", interval=100,
                               staging_root=tmp_path / "stage")
    up._start = lambda: None  # no thread in this test
    assert up.enqueue(ckpt, 150) is False
    assert not (tmp_path / "stage" / "step-150").exists()
    assert up.enqueue(ckpt, 200) is True


def test_uploader_coalesces_pending_and_flush_is_idempotent(tmp_path):
    run = tmp_path / "runs" / "sft_cot"
    c100 = _ckpt(run, 100)
    c200 = _ckpt(run, 200)
    done = []

    up = ck.CheckpointUploader(run_name="r", interval=100,
                               staging_root=tmp_path / "stage")
    up._start = lambda: None
    up._upload = lambda step, stage, aliases: done.append((step, aliases))
    assert up.enqueue(c100, 100) is True
    assert up.enqueue(c200, 200) is True
    # the step-100 staging dir is dropped: step 200 supersedes it
    assert not list((tmp_path / "stage").glob("step-100-*"))
    assert len(list((tmp_path / "stage").glob("step-200-*"))) == 1
    # no thread was started, so flush() is a no-op and safe to repeat
    up.flush()
    up.close()
    assert up.errors == []


def test_uploader_flush_drains_queue_and_uploads(tmp_path):
    run = tmp_path / "runs" / "sft_cot"
    ckpt = _ckpt(run, 300)
    seen = []

    up = ck.CheckpointUploader(run_name="r", interval=100,
                               staging_root=tmp_path / "stage")

    def fake_upload(step, stage, aliases):
        seen.append((step, list(aliases), (stage / "adapter_model.safetensors").is_file()))

    up._upload = fake_upload
    up.enqueue(ckpt, 300)
    up.flush()
    assert seen == [(300, [], True)]
    up.flush()  # idempotent


def test_callback_saves_final_alias_and_skips_missing_dir(tmp_path):
    from types import SimpleNamespace

    from transformers import TrainerCallback

    run = tmp_path / "runs" / "sft_cot"
    _ckpt(run, 100)
    _ckpt(run, 200)
    calls = []

    up = ck.CheckpointUploader(run_name="r", interval=100,
                               staging_root=tmp_path / "stage")
    up._start = lambda: None
    up.enqueue = lambda ckpt, step, aliases=None: calls.append((str(ckpt), step, aliases)) or True
    cb = ck.CheckpointCallback(up)
    assert isinstance(cb, TrainerCallback)
    args = SimpleNamespace(output_dir=str(run))
    control = SimpleNamespace()
    cb.on_epoch_begin(args, SimpleNamespace(global_step=0), control)
    cb.on_save(args, SimpleNamespace(global_step=999), None)  # no checkpoint-999
    assert calls == []
    cb.on_save(args, SimpleNamespace(global_step=200), None)
    assert calls[-1][1] == 200 and calls[-1][2] is None
    cb.on_train_end(args, SimpleNamespace(global_step=200), None)
    assert calls[-1][1] == 200 and calls[-1][2] == ["final"]


def test_stage_checkpoint_same_step_uses_unique_dirs(tmp_path):
    """The final save and on_train_end must not share a staging path.

    Regression for the GRPO run whose step-200 upload failed with
    ``Path is not a file: .../step-200/manifest.json``.
    """
    run = tmp_path / "runs" / "grpo_cot"
    ckpt = _ckpt(run, 200)
    up = ck.CheckpointUploader(run_name="r", interval=100,
                               staging_root=tmp_path / "stage")
    first = up._stage_checkpoint(ckpt, 200)
    second = up._stage_checkpoint(ckpt, 200)
    assert first != second
    assert first.name.startswith("step-200-")
    assert second.name.startswith("step-200-")
    assert (first / "manifest.json").is_file()
    assert (second / "manifest.json").is_file()


def test_callback_tags_final_at_save_time_and_skips_reenqueue(tmp_path):
    from types import SimpleNamespace

    run = tmp_path / "runs" / "grpo_cot"
    _ckpt(run, 200)
    calls = []

    up = ck.CheckpointUploader(run_name="r", interval=100,
                               staging_root=tmp_path / "stage")
    up.ensure_run = lambda: None
    up.enqueue = lambda ckpt, step, aliases=None: calls.append(
        (step, aliases)) or True
    up.flush = lambda: calls.append(("flush", None))
    cb = ck.CheckpointCallback(up)
    args = SimpleNamespace(output_dir=str(run))

    cb.on_train_begin(args, SimpleNamespace(global_step=0, max_steps=200),
                      SimpleNamespace())
    cb.on_save(args, SimpleNamespace(global_step=200), None)
    cb.on_train_end(args, SimpleNamespace(global_step=200), None)

    # `final` is attached to the periodic save, and on_train_end does not
    # enqueue step 200 a second time.
    assert calls == [(200, ["final"]), ("flush", None)]


def test_uploader_records_upload_errors_and_does_not_raise(tmp_path):
    run = tmp_path / "runs" / "sft_cot"
    ckpt = _ckpt(run, 100)
    up = ck.CheckpointUploader(run_name="r", interval=100,
                               staging_root=tmp_path / "stage")

    def boom(step, stage, aliases):
        raise RuntimeError("network down")

    up._upload = boom
    up.enqueue(ckpt, 100)
    up.flush()  # must not propagate the upload failure
    assert up.errors and up.errors[0][0] == 100
    assert "network down" in up.errors[0][1]

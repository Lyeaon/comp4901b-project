# Kaggle / Colab driver

One cell per step. All logic lives in the `vrag` package; this file only calls it,
so the same commands work locally, on Colab and on Kaggle.

```python
# 0a. mount the two private datasets built by scripts/make_kaggle_bundle.sh
#     (attach <user>/vrag-code and <user>/vrag-data; restart the session after
#      uploading a new dataset version so the mount refreshes)
#
#     Kaggle AUTO-EXTRACTS an uploaded zip, so the mount already contains the
#     tree -- there is no .zip to unzip:
#       /kaggle/input/datasets/<user>/vrag-code/   -> src/ configs/ scripts/ tests/
#       /kaggle/input/datasets/<user>/vrag-data/   -> data/ third_party/
USER = "lyeaon"
!mkdir -p /kaggle/working/project
!rsync -a /kaggle/input/datasets/{USER}/vrag-code/ /kaggle/working/project/
!ln -sfn /kaggle/input/datasets/{USER}/vrag-data/data        /kaggle/working/project/data
!ln -sfn /kaggle/input/datasets/{USER}/vrag-data/third_party /kaggle/working/project/third_party
%cd /kaggle/working/project
```

```python
# 0b. env that must live in the *kernel* (exports inside `!bash` do not persist)
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["PATH"] = "/opt/iverilog/bin:" + os.environ["PATH"]
os.environ["VRAG_IVERILOG"] = "/opt/iverilog/bin/iverilog"
os.environ["VRAG_VVP"] = "/opt/iverilog/bin/vvp"
```

```python
# 0. setup (once per session)
!bash scripts/kaggle_setup.sh
```

```python
# 1. raw data: the data dataset already ships the SFT parquets, data/kb/ and
#    third_party/verilog-eval. Only fetch the 2.2 GB corpus if you need to
#    rebuild the parquets:
# !vrag download
# !vrag inspect
```

```python
# 2. rebuild datasets only if they are missing from the data dataset.
#    The mounts are READ-ONLY: always write with --out into /kaggle/working.
# !vrag sft-prep --limit 100000 --max-tokens 2048 --out /kaggle/working/sft_code_only.parquet
# !vrag sft-prep --format cot --limit 100000 --max-tokens 8192 --out /kaggle/working/sft_cot.parquet
# !vrag sft-stratify --src /kaggle/working/sft_cot.parquet --per-bucket 3000 \
#     --out /kaggle/working/sft_cot_strat12k.parquet
# !vrag grpo-prep --limit 3033 --workers 4
# !vrag grpo-prep --split val --workers 4
# !vrag data-audit --out /kaggle/working/contamination.json --md /kaggle/working/contamination.md
# !vrag kb-build
```

```python
# 3a. smoke test first: 200 rows, 5 steps (~2 min). It must print
#     dtype=auto -> float16 (bf16_supported=False) before step 0.
!vrag sft --config configs/sft_kaggle.yaml --limit 200 --max-steps 5   # code-only smoke only
```

```python
# 3. SFT (T4: fp16 automatically; max_steps caps the session cost)
!vrag sft --config configs/sft_cot_kaggle.yaml      # CoT arm, 12k stratified, 8k seq, 1,400 steps (~12 h)
```

```python
# 3b. a new session wipes /kaggle/working. Restore the last checkpoint from W&B
#     Artifacts instead of retraining. Training uploads every save_steps
#     automatically (checkpoint_upload: wandb), and the artifact keeps the
#     optimizer/scheduler state so --resume works too.
#     Collections: train-sft-cot-ckpt, train-sft-code-ckpt, train-grpo-cot-ckpt.
#     Aliases: step-<N>, latest (plus final after a clean finish).
!vrag ckpt pull --run-name train-sft-cot --step 1400 --dest runs/sft_cot
# !vrag ckpt pull --run-name train-sft-cot --latest --dest runs/sft_cot
# !vrag ckpt list --run-name train-sft-cot        # versions + aliases
```

```python
# 3c. merge a checkpoint left behind by a session that hit the 12 h cap.
#     Costs minutes and does not retrain; reads train_meta.json for max_seq.
!vrag sft-merge --checkpoint runs/sft_cot/checkpoint-1400
# -> runs/sft_cot/merged (fp16) + merge_meta.json
```

```python
# 4. evaluation matrix, then paired analysis.
#    Base is already complete (468/468) and pinned to max_tokens=1024; a new
#    session pulls its snapshot and skips it. The CoT SFT arm (E4/E5/E11) is
#    the expensive one: 156 x 3 CoT generations at ~30 tok/s is 15-25 h on a
#    T4, so it will hit the 12 h cap. Do not restart from zero: re-run the SAME
#    cell in the next session and it pulls eval-sft_cot-preds:latest first,
#    then continues. A snapshot is uploaded every 10 rows, so at most 10
#    predictions are lost.
!vrag eval-matrix --config configs/eval_matrix.yaml --only sft_cot --progress-every 10
# base, if it ever needs a manual re-run:
# !vrag eval-matrix --config configs/eval_matrix.yaml --only base
# force a clean CoT run, ignoring the snapshot:
# !vrag eval-matrix --config configs/eval_matrix.yaml --only sft_cot --force
```

The code-only SFT and `vrag smoke grpo` are debugging/ablation paths only. The
reported SFT arm is the CoT arm (checkpoint-1400), a deviation from the
proposal's code-only SFT (WORK.md §5.19); do not report the code-only smoke as a
result. `configs/grpo_kaggle.yaml` is the conditional CoT GRPO config: it starts
from `runs/sft_cot/merged`, uses `prompt_format: cot`, and allows 12,288
completion tokens so the final code is not cut off by the old 512-token debug
cap. It trained 200/200 steps; step-200 is in W&B as `train-grpo-cot-ckpt` v20
(`latest`/`final`). A one-step Unsloth/MLX smoke passed on the Mac but had zero
loss/gradient; it proves plumbing only.

Evaluation (E7/E8, `none,rag` only). A fresh session must rebuild the SFT merged
model first: the GRPO adapter's `base_model_name_or_path` is
`runs/sft_cot/merged`.

```bash
# 1. rebuild the base the GRPO adapter was trained on
vrag ckpt pull --run-name train-sft-cot --step 1400 --dest runs/sft_cot
vrag sft-merge --checkpoint runs/sft_cot/checkpoint-1400 --out runs/sft_cot/merged

# 2. merge the GRPO adapter (`sft-merge` is a historical name; generic PEFT merge)
vrag ckpt pull --run-name train-grpo-cot --step 200 --dest runs/grpo_cot
vrag sft-merge --checkpoint runs/grpo_cot/checkpoint-200 \
  --out runs/grpo_cot/merged --max-seq 16384

# 3. evaluate; snapshots every 5 rows so a 12 h cap loses little
vrag eval-matrix --config configs/eval_matrix.yaml \
  --only sft_grpo --no-analyze --progress-every 5
```

`--max-seq 16384` is required: `ckpt pull` does not fetch `train_meta.json`, so
`infer_max_seq()` falls back to 8192 while GRPO trained at 16384. This is the
merge/context length, separate from the eval entry's `max_tokens: 12288`
(generation budget). The eval config needs no change: `sft_grpo` already points
at `runs/grpo_cot/merged` with `prompt_format: cot` and `conditions: [none, rag]`.

Notes
- Save outputs to `/kaggle/working` (20 GB cap); sessions are killed at 12 h
  without warning. Checkpoints are uploaded to W&B (`COMP4901B-project`,
  `<run>-ckpt` collection) every `save_steps`, so recovery is
  `vrag ckpt pull` rather than a retrain. Upload failures are warnings only.
- Evaluation predictions are also uploaded (`eval-<label>-preds`, aliases
  `latest`/`step-<n>`/`final`). A killed CoT eval resumes when the same
  `eval-matrix` cell is re-run in a new session; `--force` discards the
  snapshot, `--no-wandb-resume` skips the pull.
- Run names: `train-sft-code`, `train-sft-cot`, `train-grpo-cot` for training;
  `eval-base`, `eval-sft`, ... for the matrix; `analysis-main` for the stats.
- The `data/` and `third_party/` mounts are read-only symlinks into
  `/kaggle/input`. Any command that writes into them (`sft-prep`,
  `sft-stratify`, `data-audit`, `grpo-prep`) needs an explicit
  `--out /kaggle/working/...`.
- Set `CUDA_VISIBLE_DEVICES=0` in Python before importing torch: the
  `export` inside `scripts/kaggle_setup.sh` runs in a subshell and does not
  reach the kernel (Unsloth then reports "Num GPUs = 2").
- Re-uploading a dataset creates a new version, but the running session keeps
  the old mount; restart the session to pick up new code.
- If an older notebook used `/kaggle/input/<slug>/` instead of
  `/kaggle/input/datasets/<user>/<slug>/`, both paths point at the same
  extracted tree; the `/datasets/` form is the one Kaggle documents today.

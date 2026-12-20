# Retrieval Meets Fine-Tuning

Code for the COMP 4901B project **"Retrieval Meets Fine-Tuning: Investigating
Complementarity for Verilog Code Generation"**.

The planned comparison is evaluated on VerilogEval v2 spec-to-RTL:

|  | no context | retrieved context | random context (control) |
|---|---:|---:|---:|
| base model | 10.90% (E1) | 5.13% (E2) | 8.33% (E10) |
| SFT (CoT; checkpoint-1400) | 24.36% (E4) | 17.95% (E5) | 19.87% (E11) |
| SFT + GRPO (conditional) | 23.72% (E7) | 16.67% (E8) | — |

The SFT arm is CoT SFT on 12k stratified rows (checkpoint-1400), a deviation
from the proposal's 1–3k code-only SFT; the code-only arm is not run. The
proposal leaves random context unevaluated for RL. See WORK.md §5.19.

Code-only SFT is a debug-only path and is not run as an arm. The conditional GRPO
config starts from the merged CoT SFT checkpoint, uses the matching CoT prompt,
and writes to `runs/grpo_cot`; training finished 200/200 steps (step-200 is in
W&B as `train-grpo-cot-ckpt` v20, `latest`/`final`) and E7/E8 evaluation is
complete.

Everything is driven by one CLI (`vrag`), so the same code runs on macOS (plumbing
and small smoke tests), Kaggle and Colab (real training/evaluation).

> Scope guardrail: code-only SFT is a debugging / ablation path only. It exists to
> keep training simple, reduce token overhead, and improve local
> smoke-testability; it is not a result and must not be presented as evidence for
> the paper's main claims. The proposal's primary claims are about
> retrieval-supported generation and the CoT-based comparison, so the reported
> SFT arm is CoT SFT (WORK.md §5.19).

## Status

Implemented and sanity-checked locally: data pipeline,
differential-testbench reward, VerilogEval evaluator + validation, attributable
BM25 knowledge base (101 chunks, CC BY 4.0), paired analysis, environment
preflight, RL learnable-band pilot, eval-matrix runner. A real CoT SFT run
reached step 1,437/2,500 before the Kaggle session limit; checkpoint-1400 is
merged and its evaluation is done (predictions in W&B). Conditional GRPO then
trained 200/200 steps from the merged SFT model; step-200 is in W&B as
`train-grpo-cot-ckpt` v20 (`latest`/`final`), and its E7/E8 evaluation is
complete. A bounded one-step Unsloth/MLX GRPO smoke ran on this Mac to check the
training path only; it had zero loss/gradient and is not a result.
Initial relevance labels are now populated for 30 KB tasks;
their audit metrics are provisional until the judgments are reviewed. Full log,
measured numbers, bugs and limitations:
[`WORK.md`](WORK.md).

## Evaluation results

Pass@1 from the finished W&B evaluation runs (156 tasks per condition):

| Model | Metric | no context | retrieved context | random context |
|---|---|---:|---:|---:|
| Base | Pass@1 / no-code / truncated | 10.90% / 1.92% / 1.92% | 5.13% / 3.21% / 3.21% | 8.33% / 4.49% / 4.49% |
| CoT SFT, checkpoint-1400 | Pass@1 / no-code / truncated | 24.36% / 26.28% / 26.28% | 17.95% / 27.56% / 26.92% | 19.87% / 23.72% / 23.08% |
| CoT SFT + GRPO | Pass@1 / no-code / truncated | 23.72% / 25.00% / 25.00% | 16.67% / 25.00% / 25.00% | — |

Relative to base, CoT SFT improves pass@1 by 13.46 percentage points with no
context, 12.82 points with retrieved context, and 11.54 points with random
context. SFT+GRPO improves over base by 12.82 points without context and 11.54
points with retrieved context. In this run, GRPO remains slightly below the
SFT checkpoint before RL: 0.64 points without context and 1.28 points with RAG.

**GRPO interpretation.** The conditional GRPO run is a useful negative result:
it improved over the base model but did not improve on the stronger CoT SFT
checkpoint. Training recorded 110/200 steps with reward 0 and 122/200 steps
with gradient norm 0. Overall mean reward was 0.135, versus 0.30 on
non-zero-reward steps, and late training skipped approximately 75% of rows due
to zero advantage. This indicates severe reward sparsity and limited useful
gradient signal, so the measured performance drop is consistent with over-
optimization or mild forgetting rather than a retrieval-specific failure.

Paired row-level transitions from the SFT and GRPO prediction artifacts
(156 tasks per condition):

| Condition | pass→pass | pass→fail | fail→pass | fail→fail | Net pass change | no-code: SFT→GRPO | truncated: SFT→GRPO |
|---|---:|---:|---:|---:|---:|---:|---:|
| no context | 26 | 12 | 11 | 107 | -1 | 41→39 | 41→39 |
| RAG | 19 | 9 | 7 | 121 | -2 | 43→39 | 42→39 |

The result is a small two-way exchange of outcomes rather than a large
one-directional collapse: GRPO lost 12 SFT passes but gained 11 new passes
without context, and lost 9 while gaining 7 with RAG. No-code and truncated
counts both decreased in the paired data, so the lower pass@1 is not explained
by more truncated or no-code completions. The remaining failure transition is
distributed across compile, timeout, and functional-simulation outcomes.

Failure-source counts (SFT → GRPO):

| Condition | pass | compile error | functional failure | no-code | timeout |
|---|---:|---:|---:|---:|---:|
| no context | 38→37 | 27→28 | 50→52 | 41→39 | 0→0 |
| RAG | 28→26 | 31→51 | 54→39 | 43→39 | 0→1 |

Without context, the failure sources changed little. With RAG, compile errors
increased by 20 while functional failures decreased by 15 and no-code outputs
decreased by 4; GRPO also produced one timeout. Thus the RAG drop is accompanied
by a shift from functional failures toward compile failures, not simply a
uniform loss in model quality.

The result references are the finished W&B runs
[`eval-base`](https://forge.coreweave.com/wandb/comp4901b-project/group-project/runs/flx7amz9),
[`eval-sft_cot`](https://forge.coreweave.com/wandb/comp4901b-project/group-project/runs/0zkjdi0i),
and [`eval-sft_grpo`](https://forge.coreweave.com/wandb/comp4901b-project/group-project/runs/43gp9fsh).

## Quickstart (macOS, plumbing only)

The installed Unsloth detects Apple Silicon's MLX backend. A tiny GRPO smoke
completed locally, but it does not validate reward learnability or model quality.
The proposal run uses 8 completions with a 12,288-token CoT budget and should be
trained on Kaggle/Colab; the local smoke is only a plumbing check.

```bash
bash scripts/mac_setup.sh        # builds iverilog v12, creates .venv, installs
source .venv/bin/activate

vrag preflight --check-lmstudio --write env.txt
vrag download                    # CodeV-R1 + VerilogEval
vrag inspect
vrag sft-prep --limit 100000 --max-tokens 2048        # code-only debug/ablation only; out of scope
vrag sft-prep --format cot --limit 100000 --max-tokens 8192   # CoT arm
vrag sft-stratify --src data/sft_cot.parquet --per-bucket 3000  # 12k subset
vrag grpo-prep --limit 3033 --workers 8
vrag grpo-prep --split val --workers 8
vrag kb-fetch                    # pinned learn_verilog @ CC BY 4.0
vrag kb-build                    # build chunks.jsonl + audit
vrag data-audit                  # train <-> VerilogEval overlap (report only)
python -m vrag.eval_validate --workers 8
```

`data-audit` writes `data/contamination.{json,md}` and never drops rows: the SFT
corpus is a subset of CodeV-R1 and must stay comparable to its published numbers.

Run a small end-to-end evaluation against LM Studio
(`qwen2.5-coder-1.5b-instruct-mlx` on `localhost:1234`):

```bash
vrag eval --backend lmstudio --limit 6 --conditions none,rag,random
```

## Presentation demo UI

Install the optional UI dependency and launch the local Gradio app:

```bash
source .venv/bin/activate
pip install 'gradio>=5,<7'
vrag demo --checkpoint runs/sft_cot/checkpoint-1400
```

The UI can download checkpoint-1400 from W&B with its **Download checkpoint-1400**
button. The default W&B namespace is `lyeaon-team/COMP4901B-project`.
After download, click **Load model**, choose a VerilogEval example, and optionally
enable BM25 RAG. The app shows retrieved evidence, generated Verilog, and
Icarus v12 syntax or functional-simulation status. The full model completion,
including `<think>` reasoning and `<answer>` code, streams into the UI while
generation is running.

## GPU workflow (Kaggle / Colab)

Upload **two private datasets** from the Mac — code (~0.4 MB) and data (~450 MB) —
so a code fix never re-uploads the parquets:

```bash
# on the Mac (needs ~/.kaggle/kaggle.json)
bash scripts/make_kaggle_bundle.sh                 # both datasets, private
bash scripts/make_kaggle_bundle.sh --only code     # after a source change
bash scripts/make_kaggle_bundle.sh --only data     # after rebuilding parquets
```

Then in the Kaggle notebook (attach both; restart the session after a new
dataset version so the mount refreshes). **Kaggle auto-extracts an uploaded
zip**, so the mount already contains the tree — do not `unzip` again:

```bash
# /kaggle/input/datasets/<user>/vrag-code/   -> src/ configs/ scripts/ tests/
# /kaggle/input/datasets/<user>/vrag-data/   -> data/ third_party/
mkdir -p /kaggle/working/project
rsync -a /kaggle/input/datasets/<user>/vrag-code/ /kaggle/working/project/
ln -sfn /kaggle/input/datasets/<user>/vrag-data/data        /kaggle/working/project/data
ln -sfn /kaggle/input/datasets/<user>/vrag-data/third_party /kaggle/working/project/third_party
cd /kaggle/working/project
```

The `data/` and `third_party/` mounts are read-only. Commands that write into
`data/` need an explicit target, e.g.
`vrag sft-prep ... --out /kaggle/working/sft_code_only.parquet` or
`vrag data-audit --out /kaggle/working/contamination.json --md /kaggle/working/contamination.md`.

Set `CUDA_VISIBLE_DEVICES` from **Python** (`os.environ[...] = "0"`): exports
inside `!bash ...` do not survive into the kernel.

Then run the proposal-relevant CoT path and evaluations:

```bash
bash scripts/kaggle_setup.sh     # iverilog v12 via micromamba, unsloth
vrag preflight --write env.txt   # must print the resolved dtype (float16 on T4)

# recover a checkpoint from an earlier session (W&B Artifacts, keeps optimizer state)
vrag ckpt pull --run-name train-sft-cot --step 1400 --dest runs/sft_cot

vrag sft --config configs/sft_kaggle.yaml --limit 200 --max-steps 5   # debug-only; not the SFT arm
vrag sft --config configs/sft_cot_kaggle.yaml      # SFT arm: CoT, 12k stratified subset, 8k seq
vrag sft-merge --checkpoint runs/sft_cot/checkpoint-1400 --out runs/sft_cot/merged
vrag eval-matrix --config configs/eval_matrix.yaml --only base,sft_cot
```

The code-only command (`configs/sft_kaggle.yaml`) is retained as a debugging
path only; the reported SFT arm is the CoT arm (checkpoint-1400), a deviation
from the proposal's 1–3k code-only SFT (WORK.md §5.19). The conditional GRPO arm
(E7/E8) is configured in `configs/grpo_kaggle.yaml` to start from
`runs/sft_cot/merged` with `prompt_format: cot`. It trained 200/200 steps; the
result is evaluated as `sft_grpo` under `none,rag` only. `vrag smoke grpo`
remains a tiny debug/plumbing path, not the training command.

A fresh session must rebuild the SFT merged model before merging GRPO, because
the GRPO adapter records `base_model_name_or_path: runs/sft_cot/merged`:

```bash
# 1. rebuild the base the GRPO adapter was trained on
vrag ckpt pull --run-name train-sft-cot --step 1400 --dest runs/sft_cot
vrag sft-merge --checkpoint runs/sft_cot/checkpoint-1400 --out runs/sft_cot/merged

# 2. merge the GRPO adapter (`sft-merge` is a historical name; it is a generic PEFT merge)
vrag ckpt pull --run-name train-grpo-cot --step 200 --dest runs/grpo_cot
vrag sft-merge --checkpoint runs/grpo_cot/checkpoint-200 \
  --out runs/grpo_cot/merged --max-seq 16384

# 3. E7/E8 only
vrag eval-matrix --config configs/eval_matrix.yaml \
  --only sft_grpo --no-analyze --progress-every 5
```

`--max-seq 16384` is required: `ckpt pull` does not fetch `train_meta.json`, so
`infer_max_seq()` would otherwise fall back to 8192 while GRPO trained at
16384. This is the merge/context length; it is independent of the eval entry's
`max_tokens: 12288` (generation budget).

Each dataset is a single zip because the Kaggle CLI's default `--dir-mode skip`
silently drops subdirectories. The script installs `kaggle` + `six` if needed,
never passes `--public`, and creates a new version when the dataset exists.
Flags: `--only code|data|both`, `--no-upload`, `--no-data`, `--include-codev`,
`--allow-missing-data`, `--single` (legacy one-bundle mode).

The default `eval_matrix.yaml` defines the base, SFT, and conditional SFT+GRPO
models. Base is evaluated under E1/E2/E10; the CoT SFT arm under E4/E5/E11; GRPO
under E7/E8 (`none,rag` only, matching the proposal's conditional RL table). The
paired analysis runs automatically. The GRPO entry points at
`runs/grpo_cot/merged`; both training and E7/E8 evaluation are complete.

## Tracking and checkpoint recovery

Everything logs to one W&B project, **`group-project`** (entity
`comp4901b-project`), with distinct run names:

| Run | Job |
|---|---|
| `train-sft-cot` | SFT arm (CoT) training |
| `train-sft-code` | legacy code-only debug/ablation training; not run |
| `train-grpo-cot` | conditional CoT GRPO training (E7/E8); 200/200 steps, step-200 recovered |
| `eval-base`, `eval-sft_cot`, `eval-sft_grpo` | eval runs for E1/E2/E10, E4/E5/E11, E7/E8; all finished |
| `eval-sft` | legacy code-only debug/ablation run; not run |
| `analysis-main` | paired statistics (+ `analysis.json`/`analysis.md` artifact) |
| `<run>-ckpt` artifact collection | checkpoints, one version per step |
| `eval-<label>-preds` artifact collection | evaluation predictions, one version per snapshot |

Kaggle wipes `/kaggle/working` between sessions, so the trainers upload a full
checkpoint (adapter + optimizer + scheduler + trainer state) every
`save_steps` in a background thread. Recovery in the next session is:

```bash
vrag ckpt list --run-name train-sft-cot
vrag ckpt pull --run-name train-sft-cot --step 1400 --dest runs/sft_cot
vrag sft-merge --checkpoint runs/sft_cot/checkpoint-1400
```

Each artifact version carries a `manifest.json` (size + sha256 per file) and
`pull` verifies it. Aliases: `step-<N>`, `latest`, `final`. Upload failures are
warnings only, never a reason to kill a 12 h run. Set
`checkpoint_upload_steps` above `save_steps` to upload less often, or
`report_to: none` / `checkpoint_upload: none` for an offline smoke test.

Evaluation results are persisted the same way, because CoT evaluation can also
outlast the session cap. `eval-matrix` uploads `predictions.jsonl` to
`eval-<label>-preds` every `--progress-every` rows (10 for CoT) and pulls
`latest` back at the start of the next session, so re-running the same cell
continues instead of restarting. Each version also carries `metrics.json` and
`progress.json`; a snapshot produced with a different `prompt_format` or
`max_tokens` is not merged. `--no-wandb-resume` forces a fresh run.

```bash
vrag eval-push --label sft_cot --run-dir runs/matrix/sft_cot \
    --project group-project --entity comp4901b-project --max-tokens 12288
vrag eval-pull --label sft_cot --dest runs/matrix/sft_cot
```

## Commands

| Command | Purpose |
|---|---|
| `vrag preflight` | check iverilog/TRL/configs, write `env.txt` |
| `vrag download` | CodeV-R1 parquet/jsonl + VerilogEval repo |
| `vrag inspect` | dataset sizes and token distributions |
| `vrag sft-prep` | build SFT targets (`--format code` strips CoT, `--format cot` keeps it) |
| `vrag sft-stratify` | length-stratified 12k subset of the CoT parquet |
| `vrag data-audit` | train↔VerilogEval contamination report (never drops rows) |
| `vrag grpo-prep` | build + gate RL tasks (golden must pass) |
| `vrag kb-fetch` | download the pinned `learn_verilog` corpus (CC BY 4.0) |
| `vrag kb-build` | clean/split/dedupe/decontaminate, then audit retrieval |
| `vrag kb-audit` | retrieval, harm and contamination report (`--write-labels 30`) |
| `vrag eval` | one model × conditions → `predictions.jsonl` |
| `vrag eval-matrix` | all configured models, then analysis |
| `vrag eval-push\|eval-pull` | prediction snapshots via W&B Artifacts (`eval-<label>-preds`) |
| `vrag analysis` | paired bootstrap, McNemar, 2×2 interaction |
| `vrag rl-pilot` | learnable-band selection + GO/ABORT |
| `vrag sft` / `vrag grpo` | Unsloth trainers (CUDA or MLX; full CoT GRPO is a GPU run) |
| `vrag sft-merge` | merge a saved LoRA checkpoint to fp16 (GPU, minutes; no retrain) |
| `vrag ckpt push\|pull\|list` | checkpoint persistence via W&B Artifacts (`<run>-ckpt`, aliases `step-N`/`latest`) |
| `vrag smoke` | doctor / reward-gate / probe / reward-check / sft / grpo |

## Layout

```
src/vrag/
  paths.py config.py prompts.py
  tbgen.py        differential testbench generator
  sandbox.py      iverilog/vvp with timeout + process-group kill
  reward.py       functional reward (memoised, threaded)
  retrieval.py    BM25 + length-matched random control
  kb_fetch.py     pinned-commit fetch of learn_verilog (text only)
  kb_build_v2.py  clean -> split -> dedupe -> decontaminate -> manifest
  kb_build.py     retrieval/harm/contamination audit, labelling sheet
  eval_verilogeval.py eval_validate.py analysis.py
  eval_matrix.py  preflight.py rl_pilot.py
  train_sft.py train_grpo.py checkpoint.py
  data/           download, inspect, sft_prep, stratify, grpo_prep
configs/          sft_kaggle.yaml, sft_cot_kaggle.yaml, grpo_kaggle.yaml, eval_matrix.yaml
                  eval_matrix_smoke.yaml (LM Studio, 3 problems)
scripts/          mac_setup.sh, kaggle_setup.sh, make_kaggle_bundle.sh
data/kb/          101 attributable chunks + SOURCES.md, NOTICE, manifest.json
data/kb_src/      pinned upstream files (learn_verilog @ <sha>)
data/sft_*.parquet code-only, full CoT, and 12k stratified CoT sets
tests/            129 unit tests (no GPU, no iverilog)
```

## Knowledge base (attributable, CC BY 4.0)

`data/kb/` is generated from
[`universal-verification-methodology/learn_verilog`](https://github.com/universal-verification-methodology/learn_verilog)
at a pinned commit (`bb8356b3…`), which is licensed CC BY 4.0. Every chunk in
`chunks.jsonl` carries `source_path`, `source_url`, `license` and `commit`;
`SOURCES.md`, `NOTICE` and `LICENSE-learn_verilog` record the attribution and
the modifications (sectioning, lab-navigation removal, dedupe, decontamination).

```bash
vrag kb-fetch                 # network; caches data/kb_src/learn_verilog/<sha>
vrag kb-build                 # offline build + audit -> data/kb/, data/kb_index.json
vrag kb-audit --write-labels 30   # 30-task relevance sheet -> data/kb_labels.md
```

`data/kb_labels.json` contains initial relevance judgments for all 30 tasks,
also shown in `data/kb_labels.md`. The latest audit reports P@3=0.29,
R@3=0.29, and MRR=0.44 on this stratified sample. These first-pass labels are
subjective, not blinded from the displayed BM25 results, and should be
independently reviewed before treating the metrics as final evidence of
retrieval quality.

The 30 labeled tasks are an audit sample only: their labels do not gate or
limit retrieval. During evaluation, BM25 retrieves context independently for
every prompt in the evaluation set (156 by default); the other 126 prompts are
retrieved for normally but have no manual relevance labels. These relevance
metrics therefore describe only the labeled sample, not all evaluation prompts
or whether RAG improves generated RTL.

Current audit (`vrag kb-build`): 101 chunks from 20 files, ~10.5k estimated
tokens (p50 102), 43/101 distinct top-1 over the 156 evaluation prompts, 0
zero-scoring queries, max 8-gram Jaccard against VerilogEval 0.037 (0 flagged).
The **harm** metric — a retrieved code template declares `clk`/`rst` although
the spec has neither — flags 9/9 tasks. Attribution is solid; retrieval is
still the bottleneck. Details: `WORK.md` §5.10.

Retrieval is BM25 over a Verilog-aware tokenizer (generic words such as
`module`, `input`, `wire` are stopwords). The random-context control draws from
the same corpus and matches the retrieved token budget.

## Design decisions worth knowing

- **Code-only SFT is not run.** It is retained for lightweight smoke tests and
  debugging only. The reported SFT arm is CoT SFT (checkpoint-1400), a deviation
  from the proposal's code-only SFT (WORK.md §5.19); its evaluation is done.
- **The GRPO reward is differential testing.** The RL dataset ships no
  testbenches, so the golden module and the candidate are simulated side by side
  with generated stimulus and compared with `!==`.
- **iverilog v12 is required.** v13 cannot elaborate the VerilogEval
  testbenches; `scripts/mac_setup.sh` vendors a patched v12 build.
- **Prob099 is unwinnable** (its testbench references ports the reference lacks)
  and is excluded from the analysis denominator.
- **Statistical power is limited**: 155 tasks resolve roughly 7–10 pp effects.
  The analysis reports an MDE for every comparison.
- **Trainer code is TRL-version agnostic.** Unsloth pins its own TRL, which may
  disagree with the local 1.17.1 on `tokenizer=`/`processing_class=`,
  `max_seq_length`/`max_length`, `max_prompt_length`, and `loss_type="dr_grpo"`.
  `vrag.config` filters configs against the installed dataclasses/signatures and
  drops unsupported options with a printed warning instead of crashing the run.

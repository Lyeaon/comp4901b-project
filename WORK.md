# WORK.md

Living log for the COMP 4901B project **"Retrieval Meets Fine-Tuning"**.
Everything below was actually executed on this machine (MacBook Air M2, 16 GB,
macOS arm64) unless marked otherwise.

Last updated: 2026-11-23.

---

## 1. Status at a glance

| Piece | State | Evidence |
|---|---|---|
| Data acquisition (CodeV-R1 + VerilogEval) | done | §4 |
| Dataset inspection + numbers | done | §5.1 |
| Code-only SFT dataset builder | done | 84,344 rows kept from full 87,321, §5.2 |
| CoT SFT dataset + stratified subset | done | 55,156 rows (8k cap) / 12,000 stratified, §5.2 |
| Differential testbench generator | done, 84.7 % task yield | §5.3 |
| GRPO reward function | implemented; golden and malformed-output rewards verified | golden 10/10; direct pass/fail callback 1.0/0.0, §5.6, §5.8 |
| VerilogEval evaluator + validation | done | 155/156 refs pass, §5.4 |
| Knowledge base (BM25 corpus) | built; initial 30-task labels audited, review recommended | 101 attributable chunks; P@3=.29, R@3=.29, MRR=.44, §5.10 |
| Paired analysis pipeline | done | `vrag analysis`, §5.9 |
| Eval-matrix runner | config covers E1/E2/E10 (base), E4/E5/E11 (CoT SFT), E7/E8 (conditional GRPO); GRPO trained 200/200 steps, evaluation pending | `vrag eval-matrix`, §5.11, §5.17 |
| Environment preflight + `env.txt` | done | 35 checks, §5.11 |
| RL learnable-band pilot | logic tested; not run against the real SFT-CoT checkpoint | `vrag rl-pilot`, §5.12 |
| Private Kaggle datasets (code + data) | done; code bundle re-uploaded 2026-11-16 | 393 KB + 449 MB zips, §5.13 |
| Kaggle SFT dtype fix (bf16/fp16) | done, verified on T4 | `dtype=auto -> float16`, §5.14 |
| GRPO validation split | done | 87/100 gated, §5.3 |
| Data lineage + build stats sidecars | done | `data/sft_*.stats.json`, §5.15 |
| Contamination audit (train ↔ VerilogEval) | done, report only | 3/84,344 code rows near-dup, §5.15 |
| Local SFT smoke (MPS) | done | loss 1.16 → 0.83, §5.7 |
| Legacy local GRPO smoke (PyTorch/MPS) | done, degenerate as predicted | §5.8 |
| Unsloth MLX GRPO smoke (M2, 16 GB) | one step completed; plumbing only, zero loss/gradient | 2 prompts × 2 generations, 256-token cap, 27 s, 2.43 GB peak, §5.8 |
| Unsloth SFT trainer, code-only arm | written; **not run** (decision: no code-only SFT) | §5.19, §7 |
| Unsloth SFT trainer, CoT arm | **partial: 1,437/2,500 steps, 0.95 epoch, ckpt-1400 kept** | §5.16 |
| `vrag sft-merge` (recover a killed run) | done, unit-tested | `tests/test_sft_merge.py` |
| Checkpoint persistence (W&B Artifacts) | done, push/pull verified on ckpt-1400 and GRPO step-200 | `vrag ckpt push\|pull\|list`, §5.17 |
| Eval prediction persistence (W&B Artifacts) | done, push/pull + cross-session resume verified on base | `vrag eval-push\|eval-pull`, §5.18 |
| W&B run naming (`COMP4901B-project`) | done | `train-sft-*`, `eval-*`, `analysis-main`, §5.17 |
| Unsloth GRPO trainer | conditional config starts from merged CoT SFT (checkpoint-1400), `max_steps=200`; real 200/200-step run finished (step-200 recovered), evaluation pending | `configs/grpo_kaggle.yaml`, §5.8, §5.17, §5.19, §7 |
| Full eval matrix | base done (468/468); CoT SFT done (per user); GRPO pending | §5.18, §10 |
| E4/E5/E11 CoT SFT evaluation | **done (confirmed by user, not re-run here)**; predictions in W&B `eval-sft_cot-preds` | §5.16, §5.18 |

---

## 2. Environment decisions (and why)

**Unsloth does not run on Apple Silicon.** Unsloth Core requires Linux/Windows
plus an NVIDIA/AMD/Intel GPU. On macOS the supported path is **Unsloth Desktop**
(MLX backend), which covers SFT + inference + GGUF export but has **no GRPO
entry point**. Therefore:

| Machine | Role | Tool |
|---|---|---|
| MacBook Air M2 | plumbing, evaluator, reward, prompt/data validation | plain `transformers` + `peft` + `trl` on MPS |
| MacBook Air M2 | local SFT trial / demo | **Unsloth Desktop** (MLX) |
| Kaggle T4 (2×, 20 h/week) | real SFT + GRPO + evaluation | Unsloth Core + TRL (+ vLLM if it works) |
| Colab | interactive debugging, Pro GPU if needed | same code, same CLI |

**iverilog must be v12.** Homebrew installs **13.0**, and v13 cannot elaborate
the VerilogEval v2 testbenches (`Unable to bind wire/reg/memory 'tb_mismatch'`).
We build v12 from source into `third_party/iverilog12` with one patch:
`driver/main.c` needs `#include <mach-o/dyld.h>` on modern macOS.
On Kaggle, `apt` gives v11 (too old) so `scripts/kaggle_setup.sh` uses
`micromamba ... iverilog=12`.

**Python.** `python3.11` + `.venv`. Installed `transformers 5.22.2`, `trl 1.17.1`,
`torch` (MPS). Two consequences discovered the hard way:

* `apply_chat_template(..., tokenize=True)` now returns a `BatchEncoding`, not a
  list of ids. Always pass `return_dict=False` (or index `["input_ids"]`).
* TRL 1.x removed `GRPOConfig.max_prompt_length` and renamed
  `SFTConfig.max_seq_length` to `max_length`; `SFTTrainer`/`GRPOTrainer` also
  took `tokenizer=` before 1.x and `processing_class=` after. `vrag.config`
  (`build_config`, `build_sft_config`, `build_grpo_config`,
  `trainer_tokenizer_kw`) filters against the installed signatures so the same
  trainer code runs on TRL 0.2x (Unsloth's pin) and 1.x. `build_grpo_config`
  also drops `loss_type="dr_grpo"` when the installed trainer does not
  implement it.

---

## 3. Design decisions

1. **SFT targets are code-only, reasoning stripped.**
   CodeV-R1 SFT responses are DeepSeek-R1 long CoT: p50 **5,837** tokens,
   p90 **11,162** (measured, §5.1). Training on those and evaluating with a
   code-only prompt measures format transfer, not Verilog ability. We keep only
   the `<answer>```verilog … ```</answer>` block. Effect: median target
   636 tokens, 3 epochs on a T4 becomes affordable (~30–60 min instead of hours).
   This branch is intentionally a debugging / ablation path; it is not run as
   an arm and must not be reported. It is useful for local smoke tests and fast
   SFT sanity checks, but it is not a proposal result and should not be used to
   support the paper's central claims. The reported SFT arm is CoT (deviation
   from the proposal's code-only SFT, §5.19). Only the CoT-based config in
   `configs/grpo_kaggle.yaml` is in scope; the code-only/local smoke path is an
   ablation and must not be reported.

2. **The GRPO reward is differential testing.** CodeV-R1 ships **no testbenches**
   — only golden code + port metadata. So `tbgen.py` instantiates golden and
   candidate side by side, drives identical stimulus, and compares outputs with
   `!==` (X-safe) plus `$isunknown` guards. Sequential designs get a clock and a
   reset sequence; combinational ones get 24 random vectors.

3. **The mutant check is not a gate.** A single-edit mutation is often
   semantically neutral, so requiring "mutant must fail" rejected 1/3 of valid
   tasks for the wrong reason. It is now opt-in (`--mutant`) and used only as a
   diagnostic in evaluator validation.

4. **`Mismatches:` is parsed before `TIMEOUT`.** Several VerilogEval testbenches
   print their own `TIMEOUT` guard at `#1000000 ps` *after* the stimulus finished
   successfully. Reading `TIMEOUT` first misclassified valid passes as timeouts.

5. **`device_map={"": 0}` and `remove_unused_columns=False` are hard-coded** in
   the GPU trainers. The first avoids the Kaggle `T4 x2` bitsandbytes sharding
   bug; the second is required or `task_id`/`meta`/`golden` never reach the
   reward function and every reward is silently 0.

---

## 4. Repository layout

```
src/vrag/
  paths.py            paths + iverilog resolution (vendored v12 first)
  config.py           YAML config + build_config() for TRL version drift
  prompts.py          the single system prompt used by train and eval
  tbgen.py            differential testbench generator + module namespacing
  sandbox.py          subprocess iverilog/vvp with timeout + process-group kill
  reward.py           TRL-compatible reward (memoised, threaded)
  retrieval.py        BM25 (Verilog-aware tokenizer) + random-context control
  kb_fetch.py         pinned-commit fetch of learn_verilog (text files only)
  kb_build_v2.py      clean -> split -> dedupe -> decontaminate -> manifest
  kb_build.py         KB audit: retrieval, harm, contamination, labels
  eval_verilogeval.py condition matrix (none/rag/random) -> predictions.jsonl
  eval_validate.py    harness validation: refs pass, mutants rejected
  eval_matrix.py      run every model x condition, then analyse
  analysis.py         paired stats: 2x2 table, bootstrap, McNemar, interaction
  preflight.py        env/config checks, writes env.txt
  rl_pilot.py         learnable-band selection + GO/ABORT
  train_sft.py        Unsloth QLoRA SFT (Kaggle)
  train_grpo.py       Unsloth GRPO + functional reward (Kaggle)
  local_smoke.py      doctor / reward-gate / probe / reward-check / sft / grpo
  cli.py              `vrag <command>`
  data/
    download.py       HF snapshot + VerilogEval clone
    inspect.py        the three numbers that drive all configs
    sft_prep.py       code-only / CoT parquet + length stratification
    stratify.py       length-stratified CoT subset (12k rows)
    grpo_prep.py      RL prompts -> meta + golden + gate
configs/              sft_kaggle.yaml, sft_cot_kaggle.yaml, grpo_kaggle.yaml, eval_matrix.yaml
scripts/              mac_setup.sh, kaggle_setup.sh, make_kaggle_bundle.sh
tests/                81 unit tests (no GPU, no iverilog needed)
data/sft_code_only.parquet      84,344 code-only rows (cap 2048)
data/sft_cot.parquet            55,156 CoT rows (cap 8192)
data/sft_cot_strat12k.parquet   12,000 length-stratified CoT rows
data/kb/              101 attributable chunks + SOURCES.md, NOTICE, manifest.json
data/kb_src/          pinned upstream text files (learn_verilog @ <sha>)
data/kb_index.json    retrieval/harm/contamination audit
data/kb_labels.md     30-task relevance labelling sheet
runs/                 predictions.jsonl + metrics.json per run
README.md             quickstart + command table
env.txt               generated by `vrag preflight` (versions + checks)
```

Every run writes `runs/<id>/predictions.jsonl` with one line per
`(problem, condition)` and a `metrics.json`. Analysis should read only those.

---

## 5. Measured results

### 5.1 Dataset inspection (`vrag inspect`)

```
[VE]  problems=156  tests=156  refs=156
[RL/train] rows=3033 unique_ids=3033 sequential=1365 combinational=1668 with_reset=808
[RL/val]   rows=100  unique_ids=100  sequential=48   combinational=52   with_reset=28
[RL]  has testbench in payload: NO (only golden code + port metadata)
[SFT] prompt   tokens p50=333  p90=529   max=1781
[SFT] response tokens p50=5837 p90=11162 max=17613
[SFT] has <answer>: 2000/2000, has module..endmodule: 2000/2000
```

These are the numbers that justify the code-only SFT decision and the
combinational fallback for RL.

### 5.2 SFT dataset (`vrag sft-prep`)

The full 2.1 GB / 87,321-row jsonl is downloaded. Two target formats are built
from the same file:

| format | assistant target | system prompt | sequence cap | kept |
|---|---|---|---|---|
| `code` | extracted `<answer>` module only | `SYSTEM_SFT` | 2,048 | see below |
| `cot` | full `thinking + <answer>` response | `SYSTEM_COT` | 8,192 | see below |

**Token distribution** (real Qwen2.5-Coder-1.5B tokenizer, reservoir sample of
5,000 rows; not a chars/4 estimate):

| measurement | mean | p10 | p50 | p90 | p99 | max |
|---|---|---|---|---|---|---|
| prompt only | 378 | 217 | 349 | 558 | 954 | 2,057 |
| response (`think` + `<answer>`) | 6,308 | 1,681 | 6,036 | 11,361 | 15,445 | 24,548 |
| SFT full, code-only | 842 | 400 | 753 | 1,395 | 2,237 | 3,807 |
| SFT full, CoT | 6,835 | 2,159 | 6,563 | 11,990 | 16,060 | 25,084 |

Split of the CoT response:

| span | mean | p50 | p90 | p99 | max |
|---|---|---|---|---|---|
| `think` | 5,881 | 5,512 | 10,784 | 14,728 | 21,667 |
| `<answer>` | 419 | 333 | 847 | 1,506 | 2,919 |
| code in fence | 411 | 327 | 837 | 1,487 | 2,911 |

`think` is **92.5%** of the response on average (p50 93.6%). The code is only
~330 tokens; the rest is reasoning. This is why a CoT arm's assistant-only loss
is dominated by reasoning tokens, and why `reasoning_tokens` is recorded
separately from `pass@1`.

Keep rate at different caps:

| cap | code-only | CoT |
|---|---|---|
| 1,024 | 73.3% | 1.1% |
| 2,048 | 98.4% | 9.1% |
| 4,096 | 100% | 29.3% |
| 8,192 | 100% | 64.5% |
| 12,288 | 100% | 91.2% |
| 16,384 | 100% | 99.2% |

Consequences for the dual-arm design:

- The code-only arm moves from 1,024 to **2,048**: at 1,024 only 73.3% of rows
  survived, at 2,048 98.4% do, for 2x sequence cost. The built parquet has
  **84,344 rows** (p50 744).
- The CoT arm trains at **8,192** (64.5% of raw rows) and is evaluated at
  **12,288** (91.2%). Eval truncation hits the `think` span before the code, so
  a truncated sample is `no_code`, not `compile_error`; the two are counted
  separately in `predictions.jsonl`.
- 2,500 steps x 8 = 20k examples is ~0.24 epoch over the 84k code-only rows.

**Why not train the CoT arm on short examples for more epochs?** Short CoT is
also *easy* CoT. The `think`/`code` token correlation is **0.519**, and a 2k
cap leaves **55.6% combinational** rows (vs 38.2% in the full sample), with a
median code length of only 91 tokens. More epochs over that subset repeats the
easy distribution; it does not add hard examples. A 12h T4 can process roughly
100M tokens, while the full CoT set is ~600M, so the goal is a *representative*
subset, not the cheapest one.

`vrag sft-stratify` therefore samples 3,000 rows from each length bucket:

| bucket (full-seq tokens) | available | sampled | bucket mean tokens |
|---|---|---|---|
| 0–2,048 | 7,338 | 3,000 | 1,494 |
| 2,048–4,096 | 16,644 | 3,000 | 3,064 |
| 4,096–6,144 | 15,631 | 3,000 | 5,118 |
| 6,144–8,192 | 15,543 | 3,000 | 7,176 |

Result: `data/sft_cot_strat12k.parquet`, **12,000 rows / ~50.5M tokens**, p50
4,096. At ~2,500 tok/s that is ~5.6h per epoch, so `configs/sft_cot_kaggle.yaml`
uses **2,500 steps** (20k samples, 1.67 epochs); raise to 3,000 for 2 epochs if
throughput allows. The subset is 12k/55k = 22% of the CoT parquet and the
bucket balancing over-weights the short bucket (25% vs 13.3% natural), so it is
a stratified subset, not full-data training.

The parquet -> chat-text step was also validated locally with the real
`Qwen/Qwen2.5-Coder-1.5B-Instruct` tokenizer. This check caught a bug that
would only have appeared on Kaggle: `pd.read_parquet` returns `messages` as a
numpy array of structs, which transformers 5.x rejects in
`apply_chat_template`; `prompts.as_messages()` now normalises it (§6, bug 12).

### 5.3 GRPO dataset + reward gate (`vrag grpo-prep`)

Full RL split, 8 workers:

```
gate: ok=2569  golden_all_x=188  golden_compile_error=204
      golden_functional_fail=65  no_module=6  golden_sim_error=1
kept=2569 / 3033  (84.7 %)
```

Interpretation: 15 % of RL prompts cannot be tested by an automatically
generated testbench (uninitialised state, helper modules, non-synthesizable
style). They are dropped, not rewarded 0 — dropping is the conservative choice.

The 30-task pilot took **1.0 s**; the full split (3,033 tasks) took **19.4 s**
wall-clock on the M2 with 8 workers.

Validation split (`--split val`, 100 tasks):

```
gate: ok=87  golden_functional_fail=3  golden_compile_error=7  golden_all_x=3
kept=87 / 100
```

So the RL validation set is 87 tasks. It is used only for the RL pilot/abort
decision, never for the headline VerilogEval numbers.

### 5.4 Evaluator validation (`python -m vrag.eval_validate`)

```
refs pass:     155/156
invalid tasks: 1  ['Prob099']
harness errors: 0
mutants detected: 102/155 of passing refs
```

* **Prob099 is an unwinnable task.** Its testbench instantiates ports `Y2`/`Y4`
  that the shipped `_ref.sv` does not have (`port ''Y2'' is not a port of good1`).
  The reference itself cannot pass. It must be excluded from the denominator, or
  reported separately. This is a benchmark defect, not our bug.
* The remaining 155 references pass, which is the acceptance criterion the
  proposal promises ("validate the evaluator with correct and deliberately
  incorrect RTL").
* 102/155 mutants are detected; the other 53 are single-edit mutations that
  happen to be semantically neutral (e.g. changing a constant in an unused
  branch). This is expected and is why mutants are a diagnostic, not a gate.

### 5.5 End-to-end eval against LM Studio

Backend: LM Studio local server, model `qwen2.5-coder-1.5b-instruct-mlx`.

6 problems × 2 conditions:

| condition | pass | compile_error | functional_fail |
|---|---|---|---|
| none | 2/6 | 4 | 0 |
| rag (BM25, k=3) | 3/6 | 0 | 3 |

Anecdote worth keeping: for `Prob001` (spec has only an output `zero`), the
**RAG** condition made the model hallucinate a `clk`/`rst_n` interface, because
the retrieved documentation talks about clocks and resets. That is precisely the
"retrieval distracts the model" failure mode the proposal hypothesises — and it
is a reason the random-context control matters.

### 5.6 Reward function sanity (`vrag smoke reward-check`)

| input | reward |
|---|---|
| golden vs golden, 10 tasks | **10/10 = 1.0** |
| base model rollouts, 2 tasks × 3 samples | **0/6** |

So the reward is satisfiable (not a broken harness) and the base 1.5B model gets
nothing. This is the reward-sparsity risk in the proposal, now measured.

### 5.7 Local SFT smoke (MPS)

`vrag smoke sft --n 8 --max-steps 5` on `Qwen2.5-Coder-0.5B-Instruct`, fp32, MPS:

```
step 1 loss=1.1613  step 2 loss=0.6292  step 3 loss=0.4274
step 4 loss=0.3620  step 5 loss=0.8256   (9.7 s total)
```

Prompt tokens are masked (`-100`), only the completion contributes to the loss.
This validates the data format and the masking, not learning.

### 5.8 Local GRPO smoke

The historical, code-format `vrag smoke grpo --n 2 --max-steps 1` path uses a
0.5B model, 2 generations, and 96 completion tokens. It is not the proposal CoT
trainer:

```
step_time=13.7s  reward=0  rewards/reward_fn/mean=0  reward_std=0
frac_reward_zero_std=1  completions/clipped_ratio=1  num_tokens=1094
```

Two findings:

1. `frac_reward_zero_std = 1` — every group has identical reward, so that
   smoke has **no gradient**. This is the "1.5B may receive almost no positive
   rewards" risk from the proposal, reproduced on the legacy small-model path.
2. `clipped_ratio = 1` — all rollouts hit the completion cap, i.e. the base model
   does not stop after the code. This finding applies to that 96-token smoke,
   not to proposal CoT training.

The proposal trainer was separately exercised through the installed Unsloth
MLX backend on this MacBook Air M2 (16 GB; Unsloth 2026.11.4). Runtime facts:
MLX was selected, MPS was available, CUDA and vLLM were not. A temporary config
loaded the local merged CoT SFT model, used the CoT prompt, two real gated tasks,
two completions, a 256-token smoke cap, and one training step. It completed in
27 seconds with a 2.43 GB reported peak; the runner disabled vLLM and used native
MLX sampling. Loss and gradient were both zero, so this is strictly a loader /
prompt / trainer / save-path smoke, not a useful update or training result.

The differential reward callback was also exercised directly on task 90678:
the golden implementation returned `1.0`, and a no-module completion returned
`0.0`. This confirms the callback and simulator plumbing, but does not establish
that model rollouts produce a learnable reward distribution. The full config
uses 12,288 completion tokens to match the CoT evaluation budget and still needs
the real learnable-band pilot before a GPU training run.

### 5.9 Analysis pipeline (`vrag analysis`)

`analysis.py` reads any number of `predictions.jsonl` run directories and emits
`analysis.json` + a paper-ready `analysis.md`. It implements:

* pass@1 per cell with Wilson 95% CIs;
* **paired** bootstrap over task ids (10k resamples by default), so the same
  155 problems are compared in every cell;
* exact two-sided McNemar for each paired comparison;
* the 2×2 interaction `(SFT+rag − SFT+none) − (base+rag − base+none)`;
* a per-category breakdown (sequential vs combinational, inferred from the spec);
* an approximate MDE per comparison (`2.8·√d/n`), so the report can state what
  effect size the benchmark could have detected.

Dry run on the 6-problem LM Studio probe (base, `none` vs `rag`):

```
rag-base @ base   Δ = +16.7 pp   95% CI [+0.0, +50.0]
                  p_bootstrap=0.656  p_McNemar=1.000  MDE=46.7 pp
```

The CI is useless at n=6, which is exactly why the real runs use all 155 tasks.
`Prob099` is excluded from the denominator by default (benchmark defect, §5.4).

### 5.10 Knowledge base: an attributable CC BY 4.0 corpus

`vrag kb-fetch` downloads only the text files of
[`universal-verification-methodology/learn_verilog`](https://github.com/universal-verification-methodology/learn_verilog)
at commit `bb8356b3b8fb6086bb5c51b9f5ce6343776d2041` (61 files, 115.8 KiB;
audio/video/slides are skipped). The repository `LICENSE` body is CC BY 4.0.
`vrag kb-build` then:

1. strips CRLF, badges, navigation links, images, media/file tables and the
   `**Module id:**` metadata;
2. removes lab-navigation sentences ("open this module's examples folder", "run
   a syntax-only compile") outside fenced code, and `// iverilog -t null`
   comments inside code;
3. splits on `##` headings, drops `Slide N — ` prefixes, and drops the
   browser-lab / "your turn" slides;
4. merges sections under 40 tokens and splits sections over 400 tokens;
5. dedupes exact and near-duplicates (8-gram Jaccard > 0.8); example `.v` files
   are collected before transcripts so the authoritative file survives;
6. decontaminates against VerilogEval: code chunks vs `*_ref.sv`, prose chunks
   vs `*_prompt.txt` (8-gram Jaccard threshold 0.7);
7. writes `chunks.jsonl`, `manifest.json`, `SOURCES.md`, `NOTICE` and a copy of
   the upstream licence.

Every chunk carries `source_path`, `source_url` (blob URL at the pinned
commit), `license`, `commit`, `kind` (`prose`/`code`) and a stable id. There is
no other corpus in the repository: `chunk_files()` reads `chunks.jsonl` only,
and `vrag preflight` fails if it is missing.

**Result.**

```
chunks=101  modules=21  files=20  kinds={prose: 78, code: 23}
~tokens total=10,471  p50/chunk=102
queries=156  k=3
distinct top1 chunks=43/101
queries with zero-scoring top1: 0
never retrieved: 27
harm: clock injected on 9 tasks, reset on 9
contamination: max 8-gram Jaccard=0.037, flagged=0
```

The harm metric counts tasks where the spec has no clock/reset but a retrieved
code template declares one as a port. The corpus is traceable but **attribution
is not a retrieval fix**: BM25 still pulls the clocked counter/shift/FSM
examples into combinational specs, which is the failure mode §5.5 saw. The
corpus is not task-specific enough to claim a RAG effect yet. Initial relevance
judgments have now been filled for the 30-task stratified sheet and the audit
reports P@3=0.29, R@3=0.29, MRR=0.44. These are first-pass, subjective labels
and should be reviewed before being treated as final retrieval-quality
evidence; the retrieval ablation remains on the roadmap (§8.4).

The 30 labeled tasks are only an audit sample; labels do not gate retrieval.
`eval_verilogeval.evaluate()` retrieves BM25 context for every prompt in the
evaluation set (156 by default). The remaining prompts are retrieved for
normally but have no manual relevance judgments, so these metrics apply only
to the labeled sample and do not measure downstream generation benefit.

**Retrieval changes.** `BM25Index` now uses a Verilog-aware tokenizer that drops
generic words (`module`, `input`, `output`, `wire`, `reg`, `always`, …) before
scoring; this raised distinct top-1 from 35 → 43 on this corpus. The benchmark
preamble is still stripped by `clean_query()`.

**Audit additions** (`vrag kb-audit`):

* precision@k / recall@k / MRR from the 30-task audit sample in
  `data/kb_labels.json`; the paired sheet (`data/kb_labels.md`) shows the spec
  first and BM25 top-3 last to reduce anchoring. Labels are first-pass and
  should be reviewed before final reporting. Retrieval itself is run on every
  evaluation prompt and is independent of whether that prompt is labeled;
* **harm**: counts tasks where the spec has no clock/reset but a retrieved
  *code template* declares a `clk`/`rst` port — the failure mode seen in §5.5;
* **contamination**: max 8-gram Jaccard per chunk against the benchmark;
* provenance and KB hash in `data/kb_index.json`, `env.txt` and every eval
  run's `metrics.json`.

**Caveat.** `learn_verilog` is an introductory IEEE 1364 course. It covers
language semantics, counters, shift registers, FSM/datapath and lint, but not
RAM/FIFO/CDC/AXI or a catalogue of combinational patterns. The 30-task
labelling sheet is the honest way to measure how much that matters; do not
extrapolate DeepV-style code-corpus gains to a 1.5B model (see §8).

### 5.11 Preflight and the eval-matrix runner

`vrag preflight --write env.txt` performs 33 checks and snapshots the
environment (including the resolved SFT/GRPO `dtype`). Current local result:
**30 pass, 3 warn, 0 fail**; the warnings are only the optional GPU packages
(`unsloth`, `vllm`, `bitsandbytes`). On a T4 the dtype lines must read
`auto -> float16 (gpu_bf16=False)`, otherwise the run will hit the §5.14 crash.

```
python 3.11.3   torch 2.15.0 (mps=True)   transformers 5.22.2
trl 1.17.1      peft 0.21.2               datasets 5.2.0   accelerate 1.15.0
iverilog 12.0 (vendored third_party/iverilog12)
```

It also verifies that the installed TRL accepts every config key, and that
`loss_type="dr_grpo"` is actually implemented in `GRPOTrainer` (it is in TRL
1.17.1; Unsloth's Kaggle pin still needs the same check at runtime).

The trainers themselves go through the compatibility shims in `config.py`
(`build_sft_config`, `build_grpo_config`, `trainer_tokenizer_kw`), which were
tested against both the installed TRL 1.17.1 and fake 0.2x-style dataclasses
(`tests/test_config_compat.py`). With TRL 1.17.1 the GRPO shim prints
`ignoring unsupported fields ['max_prompt_length']` — that field no longer
exists, and prompt truncation is handled by the dataset/tokenizer instead.

`vrag eval-matrix --config configs/eval_matrix.yaml` runs the configured
evaluation matrix in one command: base and CoT SFT on `none,rag,random`
(E1/E2/E10 and E4/E5/E11), plus conditional CoT SFT+GRPO on `none,rag`
(E7/E8), then `analysis.py` over the runs.
Complete run directories are skipped, and a
partially written `predictions.jsonl` resumes at the first missing
`(problem, condition)` pair (a half-written trailing line is truncated first).
The default config contains E1/E2/E10 (base), E4/E5/E11 (`sft_cot`, the CoT SFT
arm on checkpoint-1400; evaluation done), and E7/E8 (`sft_grpo`, conditional
CoT SFT+GRPO on `none,rag`; 200-step training done, evaluation pending). The
code-only `sft` and `sft_rl`
debug entries are intentionally excluded from this config; code-only SFT is not
run (decision, see §5.19). Each entry can override `max_tokens` and set
`prompt_format: cot`; the CoT entry uses 12,288 tokens so the `think` span is not
cut off before the code. `predictions.jsonl` records `truncated`,
`has_answer`, `reasoning_tokens` and `answer_tokens`, and `analysis.md` prints a
per-run diagnostics table.

### 5.12 RL learnable-band pilot (`vrag rl-pilot`)

GRPO only updates when the N rollouts for a prompt disagree. The pilot draws N
rollouts from the SFT policy, counts passes per task, and keeps the **learnable
band** `1 ≤ passes ≤ N−1`. It returns `GO` only if the band has at least
`--min-band` tasks (default 30) and the within-band reward variance is non-zero;
otherwise it returns `ABORT` with the reason.

The selection logic is unit-tested on synthetic rollouts (all-pass and all-fail
tasks are excluded, a 2/4 task is kept, small bands abort). It has **not** been
run against a real SFT checkpoint yet — that requires the GPU run. The base-model
`reward-check` already shows the degenerate case (0/6), which is exactly what the
pilot is designed to catch before wasting RL hours.

The pilot now defaults to the proposal arm: `--prompt-format cot`,
`runs/sft_cot/merged`, and a 12,288-token budget (512 for `code`), so its prompts
and generation budget match `configs/grpo_kaggle.yaml`. Rollouts record
`prompt_format` and `max_tokens`; appending a different format to an existing
file is refused instead of silently mixing provenance. A local one-task smoke on
the M2 (256 tokens, deliberately truncated) produced `no_module`/reward 0 with
empty code — the truncated reasoning block is no longer graded as an answer.

Real pilot (GPU, after merge):

```bash
vrag rl-pilot generate --backend hf --model runs/sft_cot/merged \
    --split train --n 8 --limit 50 --prompt-format cot
vrag rl-pilot report --rollouts runs/rl_pilot/rollouts_cot.jsonl --n 8
```

### 5.13 Private Kaggle datasets: code + data (`scripts/make_kaggle_bundle.sh`)

Kaggle sessions are ephemeral, so the source and the artefacts have to be
attached as Datasets. Two CLI behaviours make the obvious command wrong:

- `kaggle datasets create` defaults to `--dir-mode skip`, which **silently drops
  every subdirectory**. A bundle with `src/`, `data/`, `third_party/` uploads
  only the root files.
- `--dir-mode zip` does not preserve directories either; it uploads
  `src.zip`, `data.zip`, `third_party.zip` separately.

The script therefore rsyncs into two staging directories, zips the *contents* of
each into one archive, and uploads them as two private datasets:

| Dataset | Contents | Measured |
|---|---|---|
| `<user>/vrag-code` | `src/`, `configs/`, `scripts/`, `tests/`, docs | **393 KB zip, 74 files** |
| `<user>/vrag-data` | 3 SFT parquets, 2 GRPO parquets, `data/kb/`, labels, `third_party/verilog-eval` | **449 MB zip, 1,185 files** |

Two datasets because a one-line code fix then costs a 0.4 MB upload instead of
450 MB. The data side is an explicit rsync **whitelist**, so a stray 2 GB
artefact cannot sneak in; `data/codev_r1` (2.1 GB raw jsonl) is opt-in with
`--include-codev`. Excluded everywhere: `.venv`, `runs`, `data/kb_src`,
`third_party/iverilog12` (macOS binaries), caches, `env.txt`.

**The exclude patterns must be anchored.** The first version used
`--exclude 'data'`, and rsync matches an unanchored pattern at *every* depth, so
the code dataset silently shipped **zero** files under `src/vrag/data/`
(`download.py`, `sft_prep.py`, `stratify.py`, `audit.py`, …). Training still
worked because `train_sft` does not import that package, but `sft-prep`,
`inspect`, `data-audit` and `grpo-prep` all died with `ModuleNotFoundError`.
The fix is `--exclude '/data'` (leading slash = repo root only), same for
`third_party`, plus a post-build `verify_zips()` assertion that fails the build
if the code zip lacks `src/vrag/data/audit.py` or either zip leaks the other
side's tree.

Notebook: Kaggle **auto-extracts an uploaded zip**, so the mount root is already
the zip root — there is nothing to `unzip`:

```bash
# /kaggle/input/datasets/<user>/vrag-code/   -> src/ configs/ scripts/ tests/
# /kaggle/input/datasets/<user>/vrag-data/   -> data/ third_party/
mkdir -p /kaggle/working/project
rsync -a /kaggle/input/datasets/<user>/vrag-code/ /kaggle/working/project/
ln -sfn /kaggle/input/datasets/<user>/vrag-data/data        /kaggle/working/project/data
ln -sfn /kaggle/input/datasets/<user>/vrag-data/third_party /kaggle/working/project/third_party
cd /kaggle/working/project && bash scripts/kaggle_setup.sh
```

Because `data/` and `third_party/` are symlinks into a read-only mount, every
command that writes into them needs an explicit `--out`:
`vrag sft-prep … --out /kaggle/working/sft_code_only.parquet`,
`vrag sft-stratify … --out /kaggle/working/sft_cot_strat12k.parquet`,
`vrag data-audit --out /kaggle/working/contamination.json --md /kaggle/working/contamination.md`.

Privacy: `kaggle datasets create` sets `request.is_private = not public`, and
the script never passes `--public`, so both datasets are private. It re-runs
`kaggle datasets version` when an id already exists, which keeps it private.
Flags: `--only code|data|both`, `--no-upload`, `--no-data`, `--include-codev`,
`--allow-missing-data`, and `--single` (legacy one-bundle mode).

One dependency bug is handled explicitly: **kaggle 2.2.5 imports `six` without
declaring it** in `Requires-Dist`, so `pip install kaggle` alone leaves
`import kaggle` broken. The script installs `kaggle six`; `requirements-mac.txt`
pins both.

### 5.14 First Kaggle SFT attempt: the bf16/fp16 crash

The first real T4 run (`vrag sft --config configs/sft_kaggle.yaml`, 2026-11-12)
died at **step 0** after 682 s:

```
611s  Num examples = 84,344 | Epochs = 1 | Total steps = 2,500
245s  Unsloth: the model has bfloat16 layers on GPU 0 (Tesla T4), which has
      no native bfloat16 ... Load with dtype = torch.float16
682s  NotImplementedError: "_amp_foreach_non_finite_check_and_unscale_cuda"
      not implemented for 'BFloat16'
```

Cause: `build_model` passed `dtype=None`, so Unsloth loaded **bf16 weights**,
while `SFTConfig` ran with `fp16=True` (T4 has no bf16). GradScaler then tried
to unscale bf16 gradients in the first `clip_grad_norm`. No checkpoint had been
written (`save_steps=100`), so there was nothing to resume.

Fix (`train_sft.py`, also applied to `train_grpo.py`):

- `resolve_dtype(name, bf16_ok, torch)` — `auto` → `float16` on T4,
  `bfloat16` on Ampere+; `float16`/`bfloat16` override; invalid values raise.
- `amp_flags(dtype, torch)` derives `fp16`/`bf16` from the **weight dtype**, so
  the two can no longer disagree.
- A guard after load fails in ~1 s if the loaded dtype differs.
- `configs/*.yaml` now state `dtype: auto`; `preflight` resolves it per config
  and FAILs if a config forces bf16 on a GPU without it.
- `vrag sft --limit N` tokenizes only N rows, so the smoke test is ~2 min
  instead of ~11 min.

Two secondary findings from the same log:

- `[config] SFTConfig: ignoring unsupported fields ['warmup_ratio']` on Kaggle's
  TRL 1.15.0 → the requested 3 % warmup silently became 0. The trainer now also
  sets `warmup_steps = 3 % × max_steps` (HF prefers `warmup_steps` when > 0).
- `Num GPUs = 2` despite `CUDA_VISIBLE_DEVICES=0` in `kaggle_setup.sh`: the
  `export` runs in a `!bash` subshell and never reaches the kernel. Set it via
  `os.environ` in Python instead.

Also observed: tokenize + label + truncate of 84,344 rows took ~455 s with
`num_proc=2`, and `train_on_responses_only` prints a "Dropping fully masked
examples" pass whose final count is not visible in the log — the trainer now
prints `rows after response-only masking: kept/total` and aborts if zero.

### 5.15 Data lineage and contamination (report only)

**What is processed, what is upstream.** Everything the trainers consume is
derived; only the VerilogEval harness is byte-identical upstream.

| Artefact | Rows | Derivation | Cap |
|---|---:|---|---:|
| `data/codev_r1/codev_r1_sft.jsonl` | 87,321 | upstream CodeV-R1 release (2.1 GB, **not uploaded**) | — |
| `data/sft_code_only.parquet` | 84,344 | `<answer>` → fenced block → module/`endmodule` balanced; `SYSTEM_SFT`; dedupe on normalized prompt | 2,048 |
| `data/sft_cot.parquet` | 55,156 | full `thinking + <answer>` verbatim, upstream `SYSTEM_COT`; code only validates the row | 8,192 |
| `data/sft_cot_strat12k.parquet` | 12,000 | 4 length buckets × 3,000 from the CoT parquet, seed 3407 | 8,192 |
| `data/grpo_train.parquet` / `_val` | 2,569 / 87 | CodeV-R1 RL split, golden must compile **and** pass the generated testbench | — |
| `data/kb/chunks.jsonl` | 101 | `learn_verilog` @`bb8356b`, clean → split → dedupe → decontaminate | — |
| `third_party/verilog-eval/**` | 156 tasks | upstream harness, unmodified | — |

Each SFT parquet now has a `<name>.stats.json` sidecar with the build inputs,
the drop reasons (`no_code`, `dup`, `too_long`, `too_short`), token quantiles
and the `src_index` provenance. `sft-prep`/`sft-stratify --stats-only`
regenerate a sidecar **without rewriting the parquet**, and abort if the
recomputed `src_index` set differs from the file on disk. This keeps the
shipped parquet byte-identical to the CodeV-R1 subset while still making the
lineage auditable.

Measured build accounting (`--stats-only`, `src_index_match=True` for all three
files, so the shipped parquets are unchanged):

| build | read | `no_code` | `dup` | `too_long` | `too_short` | kept | tokens p50 / max |
|---|---:|---:|---:|---:|---:|---:|---|
| `sft_code_only` | 87,321 | 1,766 | 0 | 1,211 | 0 | 84,344 | 744 / 2,048 |
| `sft_cot` | 87,321 | 1,766 | 0 | 30,399 | 0 | 55,156 | 4,566 / 8,192 |
| `sft_cot_strat12k` | 55,156 | — | — | — | — | 12,000 | 4,096 / 8,192 |

`too_long` dominates the CoT arm: 34.8 % of the raw rows have a full
`thinking + <answer>` sequence above 8,192 tokens, which is why the arm uses the
length-stratified subset rather than short rows with many epochs.

**Contamination audit (`vrag data-audit`).** Report only: it never drops or
rewrites a row, because the SFT corpus has to stay comparable to CodeV-R1's
published numbers. Similarity is 8-gram containment/Jaccard over normalised
text, prompt-vs-prompt and target-code-vs-`*_ref.sv`. A row counts as a
near-duplicate only when containment ≥ 0.70 **and** Jaccard ≥ 0.50; containment
alone over-flags the one-line benchmark modules (Prob011 `norgate` has 6
shingles, Prob022 `mux2to1` has 9).

| source | mode | rows | exact | flagged | max containment | max Jaccard |
|---|---|---:|---:|---:|---:|---:|
| `sft_code_only` | prompt | 84,344 | 0 | 0 | 0.084 | 0.048 |
| `sft_code_only` | code | 84,344 | 0 | **3** | 0.889 | 0.762 |
| `sft_cot` | prompt | 55,156 | 0 | 0 | 0.084 | 0.048 |
| `sft_cot` | code | 55,156 | 0 | **2** | 0.800 | 0.636 |
| `sft_cot_strat12k` | prompt | 12,000 | 0 | 0 | 0.044 | 0.021 |
| `sft_cot_strat12k` | code | 12,000 | 0 | **1** | 0.778 | 0.636 |
| `grpo_train` | prompt / code | 2,569 | 0 | 0 | 0.069 / 0.407 | 0.021 / 0.128 |
| `grpo_val` | prompt / code | 87 | 0 | 0 | 0.007 / 0.031 | 0.003 / 0.011 |

The three flagged training rows are genuine duplicates of two trivial eval
modules, verified by reading both sides:

| `src_index` | eval problem | containment | Jaccard | what it is |
|---:|---|---:|---:|---|
| 3,607 | Prob004 `vector2` | 0.889 | 0.762 | byte-swap `{in[7:0], in[15:8], in[23:16], in[31:24]}` |
| 22,966 | Prob022 `mux2to1` | 0.778 | 0.636 | `assign out = sel ? b : a` |
| 62,187 | Prob022 `mux2to1` | 0.778 | 0.636 | same, renamed `Mux` |

No **prompt** leaks: the highest prompt containment is 0.084 (15 shared
8-grams out of 179 for Prob108), i.e. generic specification phrasing. So the
model has seen solutions, not the benchmark's wording. 3,571 code rows (4.2%)
share at least one 8-gram with some reference module, but almost all of that is
`module`/`input`/`output`/`assign` boilerplate: only 19 rows clear containment
0.70, and 16 of those fall below Jaccard 0.50 against 6–18-shingle refs
(Prob011/042/050/083). Full list in `data/contamination.md`; raw numbers in
`data/contamination.json`.

Consequence for the results: Prob004 and Prob022 are *seen* tasks. Report E1/E2
both over all 155 tasks and with those two excluded (§9.7); do not silently
filter the training set.

### 5.16 First CoT SFT run (Kaggle T4, 2026-11-13): throughput and early stop

The CoT arm (`configs/sft_cot_kaggle.yaml`, 12k stratified rows, `max_seq=8192`,
batch 1 × grad_accum 8, `max_steps=2500`) ran on a single T4 and was **killed by
the 12 h session cap**, not by an error:

| Metric | Measured |
|---|---|
| Steps completed | **1,437 / 2,500** (last checkpoint `checkpoint-1400`) |
| Wall clock | 11 h 53 m → **29.8 s/step** |
| Throughput | **~1.1k tok/s** (config had assumed ~2.5k) |
| Progress | epoch **0.953** (1,500 steps = 1 epoch at bs 8) |
| Full 2,500 steps would need | **~21 h** → impossible in one session |
| Token budget | 12,000 rows ≈ 50.5M tokens ≈ **12.8 h/epoch** |

Loss (logged every 10 steps, 10-point rolling mean): 1.19 → 0.977 (steps 1–100)
→ 0.775 (201–300) → 0.719 (301–500) → 0.711 (501–700) → **0.694 (701–900)** →
0.695 (1,101–1,430). It is flat from ~step 1,100 while the cosine LR is still at
8.2e-5 of a 2e-4 peak, so the remaining 1,100 steps would mostly anneal the LR.

Decision: **stop at 1,400 steps** (`max_steps: 1400` in the config) and merge
`checkpoint-1400` with `vrag sft-merge` instead of spending another ~9 h. The
adapter is recoverable from the notebook output, so no retraining is needed.
E4/E5/E11 (CoT SFT evaluation) is **done** (confirmed by the user on
2026-11-22; not re-run here). The cost estimate still stands: 156 × 3
generations at ~6.5k tokens and ~30–40 tok/s is 15–25 h on a T4, i.e. more
expensive than the training run. It was resumed across sessions through W&B
prediction snapshots (§5.18); the first session hit the 12 h cap at 325 rows and
later sessions completed the matrix.

### 5.17 Checkpoint persistence and W&B run layout

`/kaggle/working` is wiped when a session restarts, so a 12 h run that dies at
the cap loses its checkpoints unless they were shipped off the box. The CoT run
survived only because the notebook output happened to be kept; that is not a
reproducible recovery path. `vrag ckpt` now makes it one:

```bash
# Mac, after a run (or from any dir that has the checkpoint):
vrag ckpt push --run runs/sft_cot --step 1400 --run-name train-sft-cot \
    --project COMP4901B-project --entity lyeaon-team
vrag ckpt list --run-name train-sft-cot      # v0 step=1400 latest,step-1400

# Next Kaggle session, before merging/resuming:
vrag ckpt pull --run-name train-sft-cot --step 1400 --dest runs/sft_cot
vrag sft-merge --checkpoint runs/sft_cot/checkpoint-1400
```

Layout: one artifact collection per run (`<run-name>-ckpt`), one version per
checkpoint, aliases `step-<N>` + `latest` (plus `final`, attached to the last
save and, when the run ends off-interval, by `on_train_end`). Every version
carries a `manifest.json` with size + sha256 per file; `pull` verifies it and
exits non-zero on a mismatch. Optimizer, scheduler, scaler and RNG state are
kept **by default** (123.4 MB vs 81 MB for adapter-only) so `--resume` still
works; `--adapter-only` is opt-in.

Trainer integration (`train_sft.py`, `train_grpo.py`):

* `checkpoint_upload: wandb` installs a `CheckpointCallback`. On each
  `save_steps` the checkpoint is hardlinked/copied into a staging dir, a manifest
  is written, and the staged copy is queued for a background thread.
* The queue holds **one** pending checkpoint: if uploads fall behind, the older
  pending step is dropped (it is superseded anyway). `on_train_end` enqueues the
  latest checkpoint with `final` only when the last save did not already carry
  it, then `flush()` drains the queue; `flush()` is also called in a `finally:`
  around `trainer.train`.
* Every enqueue stages into its own `step-<N>-<rand>/` directory. A shared
  `step-<N>` path let `on_train_end` delete the manifest of an upload that was
  still in flight; that is how GRPO's step-200 was lost (see below).
* Upload errors are **WARN only** — a flaky W&B endpoint must never kill a 12 h
  run.
* `checkpoint_upload_steps: 0` means "same as `save_steps`"; set it larger to
  upload less often than you save.
* `train_meta.json` is written **before** training starts, so `sft-merge` knows
  the real `max_seq` even if the session is killed.

Measured on the real `checkpoint-1400` (local Mac → W&B):

| Item | Value |
|---|---|
| Files | 12 (adapter 73.9 MB + optimizer 38.0 MB + tokenizer 11.4 MB + state) |
| Payload | 123,371,609 B; artifact size 123,373,315 B |
| Version / aliases | `v0`, `step-1400`, `latest` |
| Pull-back check | `manifest ok`; sha256 of `adapter_model.safetensors`, `optimizer.pt`, `trainer_state.json` identical to the local files |

#### GRPO `checkpoint-200` recovery (2026-11-23)

The conditional GRPO run finished all 200 steps, but neither step-200 upload
reached W&B:

```
[ckpt] WARNING: upload failed at step 200: ValueError:
       Path is not a file: 'runs/grpo_cot/.ckpt_upload/step-200/manifest.json'
[ckpt] WARNING: final upload skipped: FileNotFoundError: ... same path
```

Cause: `on_save(200)` and `on_train_end` both staged the same `step-200`
directory; the second `rmtree` deleted the manifest while the first upload was
still reading it. `train-grpo-cot-ckpt` therefore stopped at `v19`
(`step-190`, `latest`), and `ckpt pull --latest` would have returned step-190.

Fix (`src/vrag/checkpoint.py`): unique staging dir per enqueue
(`step-<N>-<rand>/`), and the last save is tagged `final` immediately instead
of re-enqueuing the same step from `on_train_end`. Regression tests:
`test_stage_checkpoint_same_step_uses_unique_dirs`,
`test_callback_tags_final_at_save_time_and_skips_reenqueue`.

Recovery from the Mac copy at `~/Downloads/temp/project/runs/grpo_cot/checkpoint-200`:

| Item | Value |
|---|---|
| Files / payload | 12 files, 124,562,574 B |
| State | `global_step=200`, `max_steps=200`, `epoch=0.1558` |
| Upload | `v20`, aliases `step-200`, `latest`, `final`; digest `434e3c47…`; source run `3hdhbp14` |
| Pull-back check | `manifest ok`; sha256 of adapter, optimizer, scheduler and `trainer_state.json` identical to the local copy |

Training health (from `trainer_state.json`): 110/200 steps had reward 0 and
122/200 had `grad_norm=0`; overall mean reward 0.135, non-zero-step mean 0.30,
max 1.0. Non-zero steps per 50-step window: 18, 25, 27, 20. With four
generations per prompt, late steps skipped ~75 % of rows as zero-advantage.
This is genuine reward sparsity for a 1.5B model on binary functional
correctness, not a logging bug; the config is unchanged (documented as a
limitation in §8).

Merging and evaluating the GRPO checkpoint:

* `sft-merge` is a **generic PEFT merge** despite the name: it reads
  `adapter_config.json`, loads the base it names, and calls
  `save_pretrained_merged`. It works on the GRPO adapter unchanged.
* The GRPO adapter records `base_model_name_or_path: runs/sft_cot/merged`, a
  relative path. A fresh Kaggle session must therefore pull SFT checkpoint-1400
  and merge it **before** merging GRPO.
* `--max-seq 16384` must be passed explicitly. `ckpt pull` fetches only the 12
  checkpoint files, not `train_meta.json`; `infer_max_seq()` then falls back to
  8192, while GRPO trained at 16384. This is the merge/context length, separate
  from the eval entry's `max_tokens: 12288` (generation budget).
* `configs/eval_matrix.yaml` needs no change: `sft_grpo` already points at
  `runs/grpo_cot/merged`, `prompt_format: cot`, `max_tokens: 12288`,
  `conditions: [none, rag]` (E7/E8).

```bash
vrag ckpt pull --run-name train-sft-cot --step 1400 --dest runs/sft_cot
vrag sft-merge --checkpoint runs/sft_cot/checkpoint-1400 --out runs/sft_cot/merged
vrag ckpt pull --run-name train-grpo-cot --step 200 --dest runs/grpo_cot
vrag sft-merge --checkpoint runs/grpo_cot/checkpoint-200 \
    --out runs/grpo_cot/merged --max-seq 16384
vrag eval-matrix --config configs/eval_matrix.yaml \
    --only sft_grpo --no-analyze --progress-every 5
```

W&B layout (project **`COMP4901B-project`**, entity `lyeaon-team`):

| Run name | Job | Produced by |
|---|---|---|
| `train-sft-cot`, `train-sft-code`, `train-grpo-cot` | train | `run_name` in the config |
| `eval-base`, `eval-sft_cot` | eval for E1/E2/E10 and E4/E5/E11 | `eval_matrix._log_run` |
| `eval-sft`, `eval-sft_rl` | legacy code-only debug/ablation eval, not run | `eval_matrix._log_run` |
| `analysis-main` | analysis | `analysis --wandb` (also logs `analysis.json`/`analysis.md` as an artifact) |
| `<run>-ckpt` collections | checkpoint | `CheckpointUploader` / `vrag ckpt push` |

The legacy CoT run (`solar-bush-1`, id `qd361n8y`) still lives in the old
project `vrag-sft-cot`; W&B cannot move a run between projects, so it is kept
as legacy and referenced from the new artifact metadata (`source_run`).
`report_to` / `wandb_project` are config keys now, so `report_to: none` is a
valid offline mode for a smoke test.

### 5.18 Evaluation prediction snapshots (cross-session resume)

A checkpoint is not the only thing a 12 h cap destroys: `predictions.jsonl` is
the *result*, and for CoT it is expensive to regenerate (156 tasks × 3
conditions × ~6.5k tokens ≈ 15–25 h on a T4, i.e. at least two sessions). If the
session dies at 90%, the next one would start from zero. `vrag eval-matrix`
therefore treats predictions like checkpoints:

```bash
# automatic during eval-matrix (no flags needed)
vrag eval-matrix --config configs/eval_matrix.yaml --only sft_cot \
    --progress-every 10

# manual, e.g. from the Mac after copying a run dir off the box
vrag eval-push --label base --run-dir runs/matrix/base \
    --project COMP4901B-project --entity lyeaon-team --max-tokens 1024
vrag eval-pull --label base --dest runs/matrix/base
```

Layout: one collection per model label (`eval-<label>-preds`, type
`eval-predictions`), one version per snapshot, aliases `latest` and
`step-<n_done>` (plus `final` when `n_done == expected`). Each version carries
`predictions.jsonl`, `metrics.json` when it exists, and a `progress.json` with
`n_done`/`expected`/`complete`, the per-condition partial pass@1, and the
provenance (`prompt_format`, `max_tokens`).

* `EvalTracker` starts one `eval-<label>` W&B run before generation, snapshots
  every `progress_every` new rows, logs the metrics summary to the run, and
  uploads a final snapshot in `finish()`. Snapshot failures are **WARN only**.
* `eval-matrix` pulls `eval-<label>-preds:latest` **before** its skip check, so
  a new session resumes from the snapshot and then skips the arm if it is
  already complete. A complete *local* run skips without touching the network.
* `pull` refuses to merge when the snapshot's `prompt_format` or `max_tokens`
  differs from the current config: mixing a 1024-token base row with a
  2048-token row would silently invalidate the comparison. `--force` (matrix)
  or `--replace` (CLI) discards the snapshot instead.
* Local rows win on conflict; the merge is keyed by
  `(problem_id, condition)` and rewritten atomically. A half-written tail line
  is not counted.
* `--no-wandb-resume` disables the pull for a deliberately fresh run.

Measured on the completed base arm (2026-11-15):

| Item | Value |
|---|---|
| Rows | 468/468 (156 × `none,rag,random`) |
| Artifact | `COMP4901B-project/eval-base-preds` `v0` |
| Aliases | `latest`, `step-468`, `final` |
| W&B run | `eval-base`, attached to the original run id `flx7amz9` (`resume="allow"`) |
| Payload | 829 KB plaintext jsonl + metrics + progress |
| Pull-back check | sha256 `78821870475b…269e8924` identical to local |
| Cross-session test | fresh `out_root` → pulled 468 rows → `468/468 predictions, skipping` |

`configs/eval_matrix.yaml` pins `max_tokens: 1024` on the base entry so the
already-finished arm keeps its provenance and resumes cleanly; the CoT arms use
12,288. Base results in this configuration: none **10.9%** (17/156), rag
**5.1%** (8/156), random **8.3%** (13/156).

### 5.19 Deviations from the proposal (decisions, 2026-11-16)

The proposal's experiment table is the reference for labels and settings:

| Model | No context | Static RAG | Random context |
|---|---|---|---|
| Base | E1 | E2 | E10 |
| SFT | E4 | E5 | E11 |
| SFT + RL (conditional) | E7 | E8 | — |

What is implemented and what differs:

| Item | Proposal | Implemented | Status |
|---|---|---|---|
| Experiment labels | E4/E5/E11 (SFT), E7/E8 (RL) | CoT SFT = E4/E5/E11; GRPO = E7/E8 | aligned |
| SFT data | 1,000–3,000 code-only examples | 12,000 CoT rows (length-stratified from 55,156), `max_seq=8192` | deviation |
| SFT output | code-only rules | `SYSTEM_COT` (reasoning + `<answer>`) | deviation / prompt confound |
| SFT schedule | 1–2 epochs | `max_steps=1400` ≈ 0.95 epoch, checkpoint-1400 | deviation |
| QLoRA | 4-bit, r16, α32, bs1, lr 2e-4 | same (`load_in_4bit`, `lora_r=16`, `lora_alpha=32`, `batch=1`, `lr=2e-4`) | aligned |
| RL prompts | 200–500 | 2,569 train / 87 val | deviation (more data) |
| RL method | GRPO or RLOO pilot | GRPO only, `max_steps=200` | choice, documented |
| RL eval | E7/E8 = none + RAG; random — | `sft_grpo.conditions: [none, rag]` | aligned |
| Reward | 0/1; compile-only ablation | 0/1 main; `SHAPED` graded partial credit | main aligned, ablation differs |
| Retrieval | BM25 k=3 or 5 | k=3 | aligned |
| Evaluation | greedy, 10k paired bootstrap, iverilog v12 | same | aligned |

Decisions:

1. **The SFT arm is CoT SFT**, trained on the 12k stratified subset for 1,400
   steps (0.95 epoch), and evaluated from `runs/sft_cot/merged`
   (checkpoint-1400). No retraining and no config change: this is the arm
   reported as E4/E5/E11.
2. **No code-only SFT.** `configs/sft_kaggle.yaml` remains a debug-only path and
   its outputs are not reported. The proposal's 1–3k code-only SFT is therefore
   a documented deviation, not a missing arm that will be filled later.
3. **RL is conditional and GRPO-only**, starting from the merged CoT SFT
   checkpoint, `max_steps=200`, `prompt_format: cot`. E7/E8 are evaluated on
   `none,rag` only; the proposal's "—" for random is respected.
4. **Prompt-format confound.** Base uses the code prompt, SFT/GRPO use the CoT
   prompt, so base-vs-SFT differences include the output-format change. The
   proposal asked all models to share code-only output rules. A `base_cot`
   entry (same `SYSTEM_COT` prompt, base model) is the cheapest way to quantify
   this; it is optional and not part of the six core cells.
5. **Historical labels.** E12 and E9 were internal aliases for the CoT SFT and
   the random-context RL control. They are not in the proposal table and are
   replaced by E4/E5/E11 and E7/E8; existing W&B run/artifact names
   (`eval-sft_cot`, `eval-sft_cot-preds`) are unchanged.

The six core experiments are E1/E2/E10 + E4/E5/E11. E7/E8 are the conditional
extension and can be reported as "not run" without invalidating the core result.

---

## 6. Bugs found and fixed during implementation

| # | Symptom | Cause | Fix |
|---|---|---|---|
| 1 | `sft-prep` kept 0 rows | `code.count("module")` also counts inside `"endmodule"` | word-boundary regex |
| 2 | `too_short` for every row | `apply_chat_template(tokenize=True)` returns `BatchEncoding` in transformers 5.x | `return_dict=False` |
| 3 | `grpo-prep` 14/30 compile errors | clocks/resets are in `inputs` *and* declared again as `reg` | skip clk/rst when declaring inputs |
| 4 | every eval was `sim_error` | parser read `parts[4]` (=`"samples"`) instead of `parts[3]` | index fix + regression tests |
| 5 | `pass@1 = 1.2` | `pass` counted twice (status increment + explicit increment) | removed double count |
| 6 | valid passes reported as timeouts | testbench's own `TIMEOUT` guard printed after a successful run | parse `Mismatches:` first |
| 7 | 1/3 of valid RL tasks rejected | neutral mutations counted as failures | mutant gate now opt-in |
| 8 | `GRPOConfig(max_prompt_length=…)` TypeError | TRL 1.x removed the field | `build_config()` filters by dataclass fields |
| 9 | iverilog v12 would not build on macOS | missing `#include <mach-o/dyld.h>` | patched `driver/main.c` |
| 10 | resumed eval corrupted the next record | killed session left a half-written final line, appended onto it | truncate to last newline before appending |
| 11 | trainers would fail on Kaggle if Unsloth pins older TRL | `tokenizer=`, `max_length=`, `loss_type="dr_grpo"` differ across TRL versions | signature shims in `config.py` + `tests/test_config_compat.py` |
| 12 | `train_sft` would crash on the first row (only on Kaggle) | parquet returns `messages` as a numpy array of structs; transformers 5.x `apply_chat_template` rejects it | `prompts.as_messages()` + `train_sft.render_texts()`; regression test uses a strict fake tokenizer |
| 13 | Kaggle SFT died at step 0: `_amp_foreach_non_finite_check_and_unscale_cuda not implemented for 'BFloat16'` | `build_model(dtype=None)` loaded bf16 weights on a T4 while the trainer ran `fp16=True` | `resolve_dtype()` + `amp_flags()` derive both from one dtype; guard after load; `dtype: auto` in configs; preflight check; `tests/test_dtype_policy.py` |
| 14 | LR warmup silently disabled on Kaggle | TRL 1.15 `SFTConfig` has no `warmup_ratio` field; `build_config` dropped it | also set `warmup_steps = 3 % × max_steps` (HF prefers steps when > 0) |
| 15 | code dataset shipped **zero** files under `src/vrag/data/` | rsync `--exclude 'data'` is unanchored and matches at every depth | `--exclude '/data'` (root only), same for `third_party`; `verify_zips()` fails the build if `src/vrag/data/audit.py` is missing |
| 16 | module-level `import unsloth` broke local tests | Unsloth is GPU-only and not installed on the Mac | keep the import at module top (Unsloth must patch `transformers`/`torch` before they load) but tolerate only `ModuleNotFoundError: unsloth`; GPU entry points fail fast with `UNSLOTH_HINT` |
| 17 | a killed run left **no `train_meta.json`**, so `sft-merge` fell back to 8192 (right for CoT, wrong for the 2048 code arm) | meta was written *after* `trainer.train` | write `train_meta.json` before training; `merge` still falls back with a printed warning for legacy runs |
| 18 | checkpoint upload could read a file being rewritten/deleted by `save_total_limit` | the uploader read the live `checkpoint-*` dir from a thread while the trainer rotated it | hardlink/copy into a staging dir + manifest first; queue size 1 with coalescing; upload failures are WARN only |
| 19 | CoT scoring would grade a scratch module from the reasoning block, not the final answer | `reward.extract` scored the **first** fenced block, which is usually the reasoning draft; `extract_code` had the same fallback | both strip `<answer>…</answer>` first, grade the tail after `</think>` if the tags are missing, and return empty/None for a truncated CoT; regression tests in `test_grpo_config.py` and `test_eval_extract.py` |
| 20 | GRPO `checkpoint-200` never reached W&B; `pull --latest` returned step-190 | `on_save(200)` and `on_train_end` both staged `step-200`; the second `rmtree` deleted the first upload's `manifest.json` mid-read | unique per-enqueue staging dir; tag `final` on the last save and skip the duplicate `on_train_end` enqueue; regression tests in `test_checkpoint.py`; step-200 pushed manually and sha256-verified |

---

## 7. How to run

### Mac (plumbing only)

```bash
bash scripts/mac_setup.sh          # builds iverilog v12, venv, editable install
source .venv/bin/activate

vrag preflight --check-lmstudio --write env.txt
vrag smoke doctor                  # iverilog version, LM Studio models, data
vrag download                      # CodeV-R1 (2.1 GB) + VerilogEval
vrag inspect
vrag sft-prep --limit 100000 --max-tokens 2048
vrag sft-prep --format cot --limit 100000 --max-tokens 8192
vrag sft-stratify --src data/sft_cot.parquet --per-bucket 3000
vrag grpo-prep --limit 3033 --workers 8
vrag grpo-prep --split val --workers 8
vrag kb-fetch                      # pinned learn_verilog, CC BY 4.0
vrag kb-build                      # chunks.jsonl + audit
python -m vrag.eval_validate --workers 8
vrag smoke reward-gate --limit 30
vrag eval --backend lmstudio --limit 20 --conditions none,rag,random
vrag smoke sft --n 8 --max-steps 5
```

For a real local SFT trial (MLX, not Unsloth Core): export
`data/sft_code_only.parquet` to JSONL, drag into Unsloth Desktop, r=16, 1 epoch,
batch 1. Expect the model to answer with a bare ```verilog block.

### Kaggle / Colab

Build and upload the two private datasets from the Mac (needs Kaggle
credentials in `~/.kaggle/kaggle.json`):

```bash
bash scripts/make_kaggle_bundle.sh                 # code (~0.4 MB) + data (~449 MB)
bash scripts/make_kaggle_bundle.sh --only code     # after a source change
bash scripts/make_kaggle_bundle.sh --only data     # after rebuilding parquets
```

Then in a fresh Kaggle notebook with both datasets attached. Kaggle
**auto-extracts an uploaded zip**, so the mount already holds the tree — do not
`unzip`:

```bash
# /kaggle/input/datasets/<user>/vrag-code/   -> src/ configs/ scripts/ tests/
# /kaggle/input/datasets/<user>/vrag-data/   -> data/ third_party/
mkdir -p /kaggle/working/project
rsync -a /kaggle/input/datasets/<user>/vrag-code/ /kaggle/working/project/
ln -sfn /kaggle/input/datasets/<user>/vrag-data/data        /kaggle/working/project/data
ln -sfn /kaggle/input/datasets/<user>/vrag-data/third_party /kaggle/working/project/third_party
cd /kaggle/working/project
bash scripts/kaggle_setup.sh
vrag preflight --write env.txt          # must show "dtype: auto -> float16"
vrag ckpt pull --run-name train-sft-cot --step 1400 --dest runs/sft_cot  # recover
vrag sft  --config configs/sft_kaggle.yaml --limit 200 --max-steps 5   # code-only smoke only
vrag sft  --config configs/sft_cot_kaggle.yaml      # CoT arm, 8k seq, 1,400 steps
vrag sft-merge --checkpoint runs/sft_cot/checkpoint-1400   # recover a killed run
vrag eval-matrix --config configs/eval_matrix.yaml --only base,sft_cot
```

The code-only SFT arm and legacy code-only RL-pilot workflow are debug-only;
do not use their outputs as results. The reported SFT arm is CoT SFT
(checkpoint-1400), a deviation from the proposal's code-only SFT (§5.19).
`configs/grpo_kaggle.yaml` is the conditional CoT GRPO config (E7/E8). Its local
one-step MLX smoke validates plumbing only; run the learnable-band pilot before
GPU training and evaluate the final `runs/grpo_cot/merged` checkpoint.

`scripts/kaggle_setup.sh` installs iverilog v12 via micromamba. Set
`CUDA_VISIBLE_DEVICES=0` from Python (`os.environ`) — the `export` inside the
setup script runs in a subshell and does not reach the kernel. Sessions are
ephemeral and capped at 12 h. **Checkpoints are uploaded to W&B automatically**
every `save_steps` (default, `checkpoint_upload: wandb`), so a killed session is
recovered with `vrag ckpt pull` instead of re-training (§5.17). A new dataset
version is not visible until the session is restarted.

The `data/` and `third_party/` symlinks point into a **read-only** mount, so
`sft-prep`, `sft-stratify`, `data-audit` and `grpo-prep` need an explicit
`--out /kaggle/working/...`. The E4/E5/E11 evaluation (`sft_cot`) is done;
predictions are in `eval-sft_cot-preds` (§5.16, §5.18).

---

## 8. Known limitations / open risks

1. **The raw SFT corpus is local but not attached to Kaggle.** The 2.1 GB
   `codev_r1_sft.jsonl` stays on the Mac; the three derived parquets
   (`data/sft_code_only.parquet`, 84,344 rows, cap 2,048;
   `data/sft_cot.parquet`, 55,156 rows, cap 8,192;
   `data/sft_cot_strat12k.parquet`, 12,000 rows) plus the GRPO parquets and
   `data/kb/` are in the private `lyeaon/vrag-data` dataset (§5.13). Only
   rebuilding the parquets needs `vrag download` (`--include-codev`).
2. **The knowledge base is 101 attributable chunks** (`data/kb/`, §5.10),
   inside the proposal's 100–300 range. It is licence-clean and traceable, but
   retrieval is still concentrated (43 distinct top-1 chunks for 156 queries, 27
   never retrieved at k=3) and the harm metric flags 9/9 tasks where a
   clocked template is pulled into a combinational spec. The RAG arm must be
   justified by the relevance audit (`vrag kb-audit --write-labels 30`), not by
   corpus size or attribution alone.
3. **The corpus is introductory.** `learn_verilog` covers IEEE 1364 semantics,
   counters, shift registers, FSM/datapath and lint, but not RAM/FIFO/CDC/AXI or
   a catalogue of combinational patterns. The 30-task labelling sheet is the
   measurement that decides whether that gap matters; do not import DeepV's
   code-corpus gains (GPT-5, full modules in context) into a 1.5B model with a
   1–1.5k-token budget.
4. **BM25 only.** Embedding retrieval is not implemented. The concentration in
   §5.10 makes this the obvious next ablation: BM25 vs dense retrieval, same
   context budget.
5. **`random` context matching is by `len(text)//4`,** not by the real tokenizer,
   to keep the LM Studio backend dependency-free. Switch to the Qwen tokenizer
   for the final runs and record the exact budget.
6. **Analysis is implemented but only dry-run at n=6** (§5.9). It must be run on
   the full 155-task matrix before any claim is made.
7. **Power:** with 156 tasks (155 usable), the paired CI can only resolve
   effects of roughly 7–10 percentage points unless the discordance rate is low.
   Pre-register the primary endpoint and report the MDE from the pilot.
8. **Prob099 must be excluded** from the denominator (see §5.4).
9. **The legacy small-model GRPO smoke is degenerate** (§5.8). The separate
   one-step Unsloth/MLX smoke also had zero loss/gradient; neither is evidence
   of learning or evaluation quality.
10. **Unsloth's TRL pin vs. our TRL 1.x** — the Kaggle image will install
    Unsloth's version. The config shims handle renamed/removed fields and both
    tokenizer argument names, and drop `loss_type="dr_grpo"` if the installed
    trainer does not implement it (it falls back to the TRL default, so the run
    still proceeds). `vrag preflight` reports which branch was taken; record that
    in `env.txt` on the first Kaggle run.
11. **vLLM on T4** is untested. If `fast_inference=True` fails, retry with
    `use_vllm: false`; the reward path is identical.
12. **The Kaggle data mount is read-only.** `data/` and `third_party/` are
    symlinks into `/kaggle/input`, so `sft-prep` / `sft-stratify` /
    `data-audit` / `grpo-prep` fail with a permission error unless given
    `--out /kaggle/working/...`. Training and evaluation only read, so they are
    unaffected.
13. **CoT evaluation is more expensive than CoT training.** E4/E5/E11 is 156
    tasks × 3 conditions × ~6.5k generated tokens; at the measured T4 HF decode
    rate (~30–40 tok/s single stream) that is 15–25 h, i.e. two sessions. The
    first session reached 325/468 and later sessions completed the matrix;
    prediction snapshots made that resumption possible (§5.18). The same budget
    problem applies to the GRPO evaluation, so use vLLM / batched generate or a
    compute-limited 50-task subsample, reported as such.
14. **GRPO's reward is too sparse at 1.5B.** Step-200 logs show 110/200 steps
    with reward 0 and 122/200 with zero gradient; late steps skipped ~75 % of
    rows as zero-advantage (§5.17). The run still moved (27/50 non-zero steps in
    the third window), but it is close to SFT and must not be read as a strong
    RL effect. A shaped or compile-only reward is the obvious ablation, not a
    silent config change.

---

## 9. Next steps (ordered)

1. ~~Expand `data/kb/` to 100–300 chunks~~ — done: 101 attributable chunks
   (CC BY 4.0, pinned commit), `SOURCES.md` + `NOTICE` + `manifest.json`,
   audit in §5.10. Initial judgments are filled for the 30-task relevance
   sheet; independently review them before final reporting. Decide whether to
   add a dense-retrieval ablation (see §8.3–8.4).
2. ~~Write `analysis.py`~~ — done (§5.9, `vrag analysis`). Remaining: run it on
   the full 155-task matrix once the GPU runs exist.
3. Kaggle: `bash scripts/make_kaggle_bundle.sh --only code|data` (two private
   datasets, §5.13) → **rsync** `vrag-code` into `/kaggle/working/project` and
   **symlink** `vrag-data/data` + `vrag-data/third_party` (Kaggle auto-extracts;
   no `unzip`) → `vrag preflight` (must show `dtype: auto -> float16`) → smoke
   test with `vrag sft --config configs/sft_kaggle.yaml --limit 200 --max-steps 5`
   (debug-only; the reported SFT arm is CoT, see §5.19). The CoT arm is already
   trained to 1,400 steps (§5.16); `vrag ckpt pull --run-name train-sft-cot
   --step 1400 --dest runs/sft_cot` then merge with `vrag sft-merge
   --checkpoint runs/sft_cot/checkpoint-1400`. E4/E5/E11 evaluation is done; do
   not substitute the code-only arm. The bf16/fp16 crash that blocked the first
   attempt is fixed (§5.14); checkpoints now survive the session cap (§5.17),
   and the CoT evaluation itself resumed from W&B prediction snapshots across
   sessions (§5.18).
4. GRPO is the conditional matrix arm (E7/E8, `none,rag` only). Training
   finished 200/200 steps and step-200 is now in W&B (`v20`, `latest`/`final`,
   §5.17); evaluation is the remaining step.
   `configs/grpo_kaggle.yaml` starts from `runs/sft_cot/merged`, uses the CoT
   prompt, and writes to `runs/grpo_cot`; it aligns the completion cap with the
   12,288-token evaluation budget. Pull `train-grpo-cot-ckpt:step-200`, merge to
   `runs/grpo_cot/merged` with `--max-seq 16384`, and evaluate E7/E8. The
   one-step Mac MLX smoke is plumbing-only. CoT extraction (reward and eval) now
   scores `<answer>` rather than the first fence, so a reasoning draft cannot
   earn the reward or a pass (§6 #19).
5. ~~Freeze versions in `env.txt`~~ — done (§5.11). Re-run `vrag preflight
   --write env.txt` on the first Kaggle session, because Unsloth uses a native
   MLX backend locally and a CUDA backend on Kaggle, with backend-specific TRL
   compatibility behavior.
6. Contamination: report E1/E2 both over all 155 tasks and excluding the three
   near-duplicate training targets (Prob004, Prob022), and say so explicitly in
   the results table. The audit is report-only by design (§5.15); do not drop
   the rows, because the SFT set must stay comparable to CodeV-R1.

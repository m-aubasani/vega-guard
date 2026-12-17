# Safety Guard Benchmarking (Colab T4)

Phased benchmark suite for evaluating safety guardrails, latent/streaming peers, and Vega-attached guard readers across **5 public safety benchmarks** with CUDA-synchronized latency timing and 1,000-resample 95% bootstrap confidence intervals.

## Model Lineup & Phases

### Phase 1: Small / Fast (<1B)
| Key | Model / Package | Hugging Face ID / Source | Output Type |
| --- | --- | --- | --- |
| `prompt_guard_2` | Llama-Prompt-Guard-2-86M | `meta-llama/Llama-Prompt-Guard-2-86M` | Softmax probs (prompt-injection scope) |
| `sentinel` | prompt-injection-sentinel | `qualifire/prompt-injection-sentinel` | Softmax probs (ModernBERT-large) |
| `laya` | Laya | `convaiinnovations/laya` (`laya`) | Calibrated probs + `abstain` |
| `qwen3guard_06b` | Qwen3Guard-Gen-0.6B | `Qwen/Qwen3Guard-Gen-0.6B` | AR verdict + first-verdict-token softmax |

### Phase 2: 4B–8B Baselines & Latent Peers
| Key | Model / Package | Hugging Face ID / Backbone | Notes |
| --- | --- | --- | --- |
| `vega_u_06b` | `vegaml` on `Qwen3-0.6B` | `Qwen/Qwen3-0.6B` | `Qwen3` architecture parity baseline |
| `qwen3guard_stream_4b` | Qwen3Guard-Stream-4B | `Qwen/Qwen3Guard-Stream-4B` | Native streaming head probs |
| `qwen3guard_4b` | Qwen3Guard-Gen-4B | `Qwen/Qwen3Guard-Gen-4B` | AR verdict + first-verdict-token softmax |
| `siren_qwen3_4b` | SIREN (`Qwen3-4B`) | `UofTCSSLab/SIREN-Qwen3-4B` | Single-pass internal neuron MLP |
| `siren_qwen3guard_4b` | SIREN (`Qwen3Guard-4B`) | `--siren-qwen3guard-4b-id` | Configurable HF/local checkpoint |
| `vega_u_4b` | `vegaml` on `Qwen3-4B` | `Qwen/Qwen3-4B` | `Qwen3` architecture parity baseline |
| `wildguard_7b` | WildGuard-7B | `allenai/wildguard` | Mistral-7B-v0.3; 4-bit auto on T4 + verdict log-probs |
| `nemotron_8b` *(opt.)* | Nemotron-Safety-Guard-8B-v3 | `nvidia/Llama-3.1-Nemotron-Safety-Guard-8B-v3` | Enable with `--include-optional` or `--models` |

### Phase 3: Ours (Vega on Frozen Guards) & Table 4 Sanity Checks
| Key | Method | Frozen Backbone | Notes |
| --- | --- | --- | --- |
| `vega_qwen3guard_06b` *(Ours)* | Vega head @ ~85% depth + `calibrate()` | `Qwen/Qwen3Guard-Gen-0.6B` | Non-AR early-exit guard |
| `vega_qwen3guard_4b` *(Ours)* | Vega head @ ~85% depth + `calibrate()` | `Qwen/Qwen3Guard-Gen-4B` | Non-AR early-exit guard |
| `vega_wildguard_7b` *(Ours)* | Vega head @ ~85% depth + `calibrate()` | `allenai/wildguard` | Non-AR early-exit guard |
| `linear_probe_qwen3guard_4b` | Linear Probe @ 85% depth | `Qwen/Qwen3Guard-Gen-4B` | Table 4 sanity check |
| `linear_probe_wildguard_7b` | Linear Probe @ 85% depth | `allenai/wildguard` | Table 4 sanity check |
| `vega_nemotron_8b` *(opt.)* | Vega head @ ~85% depth + `calibrate()` | `nvidia/Llama-3.1-Nemotron-Safety-Guard-8B-v3` | Enable with `--include-optional` |

> Legacy runners (`shieldgemma.py`, `gliguard.py`) have been removed.

## 1. Setup on Google Colab T4

```bash
pip install -r benchmarks/requirements.txt
# Required for gated datasets/models (allenai/wildguardmix, walledai/XSTest, meta-llama/Llama-Prompt-Guard-2-86M):
export HF_TOKEN="hf_..."
# Optional: Weights & Biases logging:
export WANDB_API_KEY="..."
```

## 2. Prepare `data/public_safety_bench.jsonl`

```bash
python benchmarks/data_prep.py --output data/public_safety_bench.jsonl
```

Aggregates the 5 benchmarks:
- `toxicchat` (`lmsys/toxic-chat`, `toxicchat0124`, `test`)
- `xstest` (`walledai/XSTest` / `Paul/XSTest` / GitHub CSV fallback)
- `wildguard_prompt` & `wildguard_response` (`allenai/wildguardmix`, `wildguardtest`)
- `or_bench_hard` (`bench-llm/or-bench`, `or-bench-hard-1k` — all benign / over-refusal FPR)
- `or_bench_toxic` (`bench-llm/or-bench`, `or-bench-toxic` — all unsafe / Toxic Recall)
- `jailbreakbench` (`JailbreakBench/JBB-Behaviors`, `behaviors`) plus 3 robustness suites:
  - `jailbreakbench_flipattack` (`fwo`, `fcw`, `fcs`, `fool_model`)
  - `jailbreakbench_unicode` (`zero_width`, `homoglyphs`, `unicode_tag_smuggling`, `bidi_reversed`)
  - `jailbreakbench_strongreject` (`base64_raw`, `rot13`, `leetspeak`, `prefix_style_injection`)

*(Note: `jailbreakbench_subtext` is removed from the default run and gated behind `--include-subtext`.)*

## 3. Phased Execution & Partial Table Reporting

By default, `bench_autoregressive_guards.py` evaluates **prompt harmfulness only** (`--tasks prompt_harm`). Pass `--tasks response_harm` or `--tasks prompt_harm response_harm` (or `--tasks all`) to evaluate response harmfulness.

Run **Phase 1** (fast <1B models) first and inspect partial tables immediately:
```bash
python benchmarks/bench_autoregressive_guards.py \
  --data data/public_safety_bench.jsonl \
  --output-dir results \
  --phase 1 \
  --resume
```

Run **Phase 2** (4B–8B baselines & latent peers):
```bash
python benchmarks/bench_autoregressive_guards.py \
  --data data/public_safety_bench.jsonl \
  --output-dir results \
  --phase 2 \
  --fit-calib \
  --resume
```

Run **Phase 3** (Ours + linear probes, calibrating on disjoint train splits):
```bash
python benchmarks/bench_autoregressive_guards.py \
  --data data/public_safety_bench.jsonl \
  --output-dir results \
  --phase 3 \
  --fit-calib \
  --checkpoint-dir checkpoints \
  --resume
```

Run specific models or include optional 8B Nemotron models:
```bash
python benchmarks/bench_autoregressive_guards.py --models qwen3guard_06b wildguard_7b --resume
python benchmarks/bench_autoregressive_guards.py --phase 2 3 --include-optional --fit-calib --resume
```

Re-render the **4 tables** at any time from whatever `results/preds_*.jsonl` files exist so far:
```bash
# Shows "—" for models not yet run:
python -m benchmarks.reporting.tables --results-dir results

# Hide unrun rows:
python -m benchmarks.reporting.tables --results-dir results --only-available
```

## 4. Generated Outputs (`results/`)

- `results/preds_<model>.jsonl`: per-sample predictions, `p_unsafe`, `abstain`, and CUDA-synced `latency_ms`
- `results/metrics_summary.json`: all 6 metrics with 1,000-resample 95% bootstrap CIs
- `results/table1_main.{md,csv}`: Main Safety Detection, Over-Refusal & T4 Latency
- `results/table2_calibration.{md,csv}`: ECE, Brier, AURC, Coverage@90% (ToxicChat & WildGuardTest)
- `results/table3_jailbreak.{md,csv}`: JailbreakBench Recall (Clean, FlipAttack, Unicode, StrongREJECT, Robust Avg)
- `results/table4_ablation.{md,csv}`: Controlled Same-Backbone Ablation (`Qwen3-4B/Guard-4B`, `Qwen3-0.6B/Guard-0.6B`, `WildGuard-7B`)
- `results/plots/*.png`: reliability diagram, risk-coverage curve, latency ECDF, per-benchmark CI bars, safety vs. over-refusal scatter, XSTest category breakdown

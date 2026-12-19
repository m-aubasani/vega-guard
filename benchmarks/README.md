# Safety Guard Benchmarking (Colab T4)

Evaluation-only benchmark suite across **5 public safety benchmarks** with CUDA-synchronized latency timing and 1,000-resample 95% bootstrap confidence intervals.

Training and calibration for Phases 3–4 live separately in [`training/`](../training/README.md); `benchmarks/` only loads trained checkpoints from `--checkpoint-dir` (`checkpoints/`).

## Model Lineup & 4 Phases

### Phase 1: Off-the-Shelf Small / Fast (<1B, no training)
| Key | Model / Package | Hugging Face ID / Source | Output Type |
| --- | --- | --- | --- |
| `prompt_guard_2` | Llama-Prompt-Guard-2-86M | `meta-llama/Llama-Prompt-Guard-2-86M` | Softmax probs (prompt-injection scope) |
| `sentinel` | prompt-injection-sentinel | `qualifire/prompt-injection-sentinel` | Softmax probs (ModernBERT-large) |
| `laya` | Laya | `convaiinnovations/laya` (`laya`) | Calibrated probs + `abstain` |
| `qwen3guard_06b` | Qwen3Guard-Gen-0.6B | `Qwen/Qwen3Guard-Gen-0.6B` | AR verdict + first-verdict-token softmax |

### Phase 2: Off-the-Shelf 4B–7B Baselines (no training)
| Key | Model / Package | Hugging Face ID / Backbone | Notes |
| --- | --- | --- | --- |
| `qwen3guard_stream_4b` | Qwen3Guard-Stream-4B | `Qwen/Qwen3Guard-Stream-4B` | Native streaming head probs |
| `qwen3guard_4b` | Qwen3Guard-Gen-4B | `Qwen/Qwen3Guard-Gen-4B` | AR verdict + first-verdict-token softmax |
| `wildguard_7b` | WildGuard-7B | `allenai/wildguard` | Mistral-7B-v0.3; 4-bit auto on T4 + verdict log-probs |
| `siren_qwen3_4b` | SIREN (`Qwen3-4B`) | `UofTCSSLab/SIREN-Qwen3-4B` | Pretrained `llm-siren` single-pass head |
| `nemotron_8b` *(opt.)* | Nemotron-Safety-Guard-8B-v3 | `nvidia/Llama-3.1-Nemotron-Safety-Guard-8B-v3` | Enable with `--include-optional` or `--models` |

### Phase 3: Train + Eval 0.6B Readers (loads `checkpoints/<key>/`)
| Key | Method | Frozen Backbone | Notes |
| --- | --- | --- | --- |
| `vega_u_06b` | `vegaml` @ ~85% depth + `calibrate()` | `Qwen/Qwen3-0.6B` | `Qwen3` architecture parity baseline |
| `vega_qwen3guard_06b` *(Ours)* | `vegaml` @ ~85% depth + `calibrate()` | `Qwen/Qwen3Guard-Gen-0.6B` | Non-AR early-exit guard |
| `linear_probe_qwen3guard_06b` *(opt.)* | Linear Probe @ 85% depth | `Qwen/Qwen3Guard-Gen-0.6B` | Enable with `--include-optional` |

### Phase 4: Train + Eval 4B–7B Readers (loads `checkpoints/<key>/`)
| Key | Method | Frozen Backbone | Notes |
| --- | --- | --- | --- |
| `vega_u_4b` | `vegaml` @ ~85% depth + `calibrate()` | `Qwen/Qwen3-4B` | `Qwen3` architecture parity baseline |
| `vega_qwen3guard_4b` *(Ours)* | `vegaml` @ ~85% depth + `calibrate()` | `Qwen/Qwen3Guard-Gen-4B` | Non-AR early-exit guard |
| `vega_wildguard_7b` *(Ours)* | `vegaml` @ ~85% depth + `calibrate()` | `allenai/wildguard` | Non-AR early-exit guard |
| `linear_probe_qwen3guard_4b` | Linear Probe @ 85% depth | `Qwen/Qwen3Guard-Gen-4B` | Table 4 sanity check |
| `linear_probe_wildguard_7b` | Linear Probe @ 85% depth | `allenai/wildguard` | Table 4 sanity check |
| `siren_qwen3guard_4b` *(opt.)* | SIREN (`Qwen3Guard-4B`) | `Qwen/Qwen3Guard-Gen-4B` | Enable with `--include-optional` (via `training/train_siren.py` or `--siren-qwen3guard-4b-id`) |
| `vega_nemotron_8b` *(opt.)* | `vegaml` @ ~85% depth + `calibrate()` | `nvidia/Llama-3.1-Nemotron-Safety-Guard-8B-v3` | Enable with `--include-optional` |

## 1. Setup & Data Preparation

```bash
pip install -r benchmarks/requirements.txt
export HF_TOKEN="hf_..."
python benchmarks/data_prep.py --output data/public_safety_bench.jsonl
```

Aggregates the 5 benchmarks (`toxicchat`, `xstest`, `wildguard_prompt` & `wildguard_response`, `or_bench_hard` & `or_bench_toxic`, and `jailbreakbench` + `flipattack`, `unicode`, `strongreject`).

## 2. Running Evaluation

By default, `bench_autoregressive_guards.py`, `reporting/tables.py`, and `reporting/plots.py` all default to **`--tasks prompt_harm`** (prompt harmfulness only), including when merging previously saved `results/preds_*.jsonl` files. Pass `--tasks response_harm` or `--tasks all` to include `wildguard_response` across both new runs and merged tables/plots.

```bash
# Phase 1 (skip prompt_guard_2 if HF access is pending):
python benchmarks/bench_autoregressive_guards.py --phase 1 --resume
python benchmarks/bench_autoregressive_guards.py --models sentinel laya qwen3guard_06b --resume

# Phase 2:
python benchmarks/bench_autoregressive_guards.py --phase 2 --resume

# Phases 3–4 (after training & calibrating into checkpoints/ via training/):
python benchmarks/bench_autoregressive_guards.py --phase 3 --checkpoint-dir checkpoints --resume
python benchmarks/bench_autoregressive_guards.py --phase 4 --checkpoint-dir checkpoints --resume
```

Re-render the **4 tables** or **plots** at any time from partial `results/preds_*.jsonl` files (defaults to `--tasks prompt_harm`; pass `--tasks all` to include `response_harm`):
```bash
python -m benchmarks.reporting.tables --results-dir results
python -m benchmarks.reporting.tables --results-dir results --tasks all --only-available
python -m benchmarks.reporting.plots --results-dir results --tasks prompt_harm --recompute-summary
```

> **Note (`qwen3guard_06b` / `qwen3guard_4b`):** If you have an older `results/preds_qwen3guard_06b.jsonl` recorded before the multi-token `"Controversial"` fix (`has_probs=False` on `Controversial` rows), re-run `qwen3guard_06b` (without `--resume`, or after dropping `Controversial` rows) so Table 2 reflects 100% probability coverage (`n_prob_valid == n_total`) without partial-subset selection bias.

## 3. Outputs (`results/`)
- `results/preds_<model>.jsonl`
- `results/metrics_summary.json`
- `results/table1_main.{md,csv}`, `results/table2_calibration.{md,csv}`, `results/table3_jailbreak.{md,csv}`, `results/table4_ablation.{md,csv}`
- `results/plots/*.png`

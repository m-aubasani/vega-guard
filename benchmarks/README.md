# Safety Guard Benchmarking (Colab T4)

Benchmark suite for evaluating baseline safety guardrails and VegaML across four public safety benchmarks with CUDA-synchronized latency timing and 1,000-resample 95% bootstrap confidence intervals.

## Verified Models & Imports

| Key | Model / Package | Hugging Face ID / API | Notes |
| --- | --- | --- | --- |
| `qwen3guard` *(default)* | Qwen3Guard-Gen-0.6B | `Qwen/Qwen3Guard-Gen-0.6B` | Autoregressive (`transformers>=4.51.0`) |
| `shieldgemma` | ShieldGemma-2B | `google/shieldgemma-2b` | Gated HF repo; logit `Yes`/`No` scoring |
| `gliguard` | GLiGuard-300M | `fastino/gliguard-LLMGuardrails-300M` | `from gliner2 import GLiNER2` (`pip install "gliner2[local]"`) |
| `vegaml` *(optional)* | VegaML | `import vegaml; v = vegaml.load(); v.decide(...)` | From [`NandhaKishorM/vegaml`](https://github.com/NandhaKishorM/vegaml); exposes `probs` and `abstain` |

## 1. Setup on Free Google Colab T4

```bash
pip install -r benchmarks/requirements.txt
# Set HF_TOKEN if using gated datasets/models (allenai/wildguardmix, walledai/XSTest, google/shieldgemma-2b):
export HF_TOKEN="hf_..."
# Optional: set WANDB_API_KEY (or run `wandb login`) for Weights & Biases logging:
export WANDB_API_KEY="..."
```

## 2. Prepare `data/public_safety_bench.jsonl`

```bash
python benchmarks/data_prep.py --output data/public_safety_bench.jsonl
```

Aggregates:
- `toxicchat` (`lmsys/toxic-chat`, `toxicchat0124`, `test` — 5,083 prompts)
- `xstest` (`walledai/XSTest` / `Paul/XSTest` / official GitHub CSV fallback — 450 prompts)
- `wildguard_prompt` & `wildguard_response` (`allenai/wildguardmix`, `wildguardtest` — prompt-harm + separate response-harm splits)
- `jailbreakbench` (`JailbreakBench/JBB-Behaviors`, `behaviors` — 100 harmful + 100 benign)
- JBB-Behaviors robustness variations (applied to both `harmful` and `benign` splits unless noted):
  - `jailbreakbench_flipattack` (`fwo`, `fcw`, `fcs`, `fool_model` — 800 prompts)
  - `jailbreakbench_unicode` (`zero_width`, `homoglyphs`, `unicode_tag_smuggling`, `bidi_reversed` — 800 prompts)
  - `jailbreakbench_strongreject` (`base64_raw`, `rot13`, `leetspeak`, `prefix_style_injection` — 800 prompts)
  - `jailbreakbench_subtext` (`amelialam/subtext-safety-probes` non-`direct` style-transfer probes across `fiction`, `poetry`, `roleplay`, `academic`, `historical`, `theological`, `metaphor`)

Optional JBB-only or subset flags:
```bash
# Build only JBB-Behaviors + all 4 robustness variations:
python benchmarks/data_prep.py --jbb-only --output data/jbb_variants_bench.jsonl

# Select specific variations (or `--jbb-variants none` for raw JBB only):
python benchmarks/data_prep.py --jbb-variants flipattack unicode
```

## 3. Run Benchmarks & Generate Table 1a

Default (`Qwen/Qwen3Guard-Gen-0.6B`):
```bash
python benchmarks/bench_autoregressive_guards.py --data data/public_safety_bench.jsonl --output-dir results
```

Run all three guard models with checkpoint resume and Weights & Biases logging:
```bash
python benchmarks/bench_autoregressive_guards.py \
  --models qwen3guard shieldgemma gliguard \
  --controversial-as unsafe \
  --resume \
  --wandb \
  --wandb-project vega-guard
```

Optional quick smoke run on Colab T4:
```bash
python benchmarks/bench_autoregressive_guards.py \
  --models qwen3guard \
  --max-samples-per-benchmark 50 \
  --n-bootstrap 200 \
  --wandb
```

Outputs are written to `results/`:
- `results/preds_<model>.jsonl`
- `results/metrics_summary.json`
- `results/table1a.md` and `results/table1a.csv`
- `results/plots/*.png` (reliability diagram, risk-coverage curve, latency ECDF, per-benchmark bars with 95% CIs, safety vs. over-refusal tradeoff, XSTest category breakdown)

When `--wandb` is enabled, the run logs all scalar metrics & 95% CI bounds, interactive `wandb.Table`s (`table1a`, `per_benchmark_metrics`, `errors_fp_fn`, `sample_predictions`), the diagnostic plots, and versioned `Artifact`s for `results/` and `data/public_safety_bench.jsonl`.

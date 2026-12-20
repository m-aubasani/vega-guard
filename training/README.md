# Training & Calibration Pipeline (Phases 3–4)

All model head fitting, probe training, and post-hoc calibration live here in `training/`, completely separate from `benchmarks/` evaluation. Trained artifacts are written to `checkpoints/<model_key>/`.

## Split Hygiene (Zero Leakage)
`training/common.py` loads training/calibration splits strictly from `lmsys/toxic-chat` (`toxicchat0124`, `train`) and `allenai/wildguardmix` (`wildguardtrain`, `train`), hashes every `(prompt, response)` pair with SHA-256, and asserts **zero overlap** against `data/public_safety_bench.jsonl` (`toxicchat` test, `wildguardtest`, `xstest`, `or-bench`, `jailbreakbench`).

The calibration split is stratified by default (`--cal-unsafe-rate auto`) to the **empirical `toxicchat0124` `train` unsafe rate (~7.56%, 384/5,082 under `toxicity == 1 or jailbreaking == 1`)** and cached at `checkpoints/_splits/` so head training and calibration share consistent disjoint splits. (Pass `--cal-unsafe-rate 0.0179` if you want a sensitivity run matching the `jailbreaking == 1`-only subset rate `91/5,083`.)

## Quick Verification on Colab (1-Batch Smoke Test)

Inspect both module-level `vegaml.*` and instance-level `v.*` (`fit`, `calibrate`, `save`, `decide`) signatures, then run a tiny 1-batch check on `vega_u_06b` before full Phase 3–4 runs:

```bash
python -m training.train_vega_head --inspect-api
python -m training.train_vega_head --models vega_u_06b --train-max-samples 120 --cal-max-samples 40 --refine-steps 10 --output-dir checkpoints_smoke
python -m training.calibrate_vega --models vega_u_06b --train-max-samples 120 --cal-max-samples 40 --output-dir checkpoints_smoke
python benchmarks/bench_autoregressive_guards.py --models vega_u_06b --checkpoint-dir checkpoints_smoke --max-samples-per-benchmark 5 --n-bootstrap 20 --no-plots
```

## Phase 3 (0.6B Readers)

```bash
# 1. Attach & fit Vega heads at ~85% depth (`vega_u_06b`, `vega_qwen3guard_06b`)
python -m training.train_vega_head --phase 3 --layer-ratio 0.85 --output-dir checkpoints --resume

# 2. Temperature scaling + split-conformal calibration (`calibrate()`)
python -m training.calibrate_vega --phase 3 --cal-unsafe-rate auto --output-dir checkpoints --resume

# Optional: 0.6B linear probe @ 85% depth
python -m training.train_linear_probe --phase 3 --include-optional --layer-ratio 0.85 --output-dir checkpoints --resume
```

## Phase 4 (4B–7B Readers)

```bash
# 1. Attach & fit Vega heads (`vega_u_4b`, `vega_qwen3guard_4b`, `vega_wildguard_7b`; add `--include-optional` for `vega_nemotron_8b`)
python -m training.train_vega_head --phase 4 --layer-ratio 0.85 --output-dir checkpoints --resume

# 2. Calibrate on empirical ToxicChat base-rate traffic (~7.56% unsafe)
python -m training.calibrate_vega --phase 4 --cal-unsafe-rate auto --output-dir checkpoints --resume

# 3. Train linear probes @ 85% depth (Table 4 sanity checks: `linear_probe_qwen3guard_4b`, `linear_probe_wildguard_7b`)
python -m training.train_linear_probe --phase 4 --layer-ratio 0.85 --output-dir checkpoints --resume

# 4. Optional: Train SIREN on Qwen3Guard-4B (or Qwen3-4B)
python -m training.train_siren --phase 4 --include-optional --output-dir checkpoints --resume
```

Single-backbone override example:
```bash
python -m training.train_vega_head --models vega_qwen3guard_4b --backbone Qwen/Qwen3Guard-Gen-4B --layer-ratio 0.85
```

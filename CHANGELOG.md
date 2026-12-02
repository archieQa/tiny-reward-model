# Changelog

## 0.1.0 · 2026-12-02
- Data: Anthropic HH-RLHF `helpful-base`, cleaned, deduplicated, split train/dev/test with no prompt shared between train and test.
- Baselines: random, length-only, prompt-overlap.
- Model: MiniLM-L6 encoder (mean pooling) + MLP reward head, Bradley-Terry loss.
- Hand-written training loop: AdamW with separate encoder/head learning rates, warmup + cosine, gradient clipping, early stopping on dev accuracy with best-state restore, fixed seeds.
- Runs: frozen encoder (`head`) and end-to-end fine-tuning of the last 2, 4 and 6 encoder layers.
- Evaluation: pairwise accuracy with bootstrap 95% CI, calibration (ECE), accuracy split by which answer is longer.
- Probes: polite padding, confident preamble, bullet points, repeated answer; each reports how often it raises the reward and how often it flips a correct pair, plus real flipped examples.
- Report: `results/summary.json`, three charts and the README numbers, all generated.

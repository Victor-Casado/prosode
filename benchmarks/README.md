# Prosode Blind Voice & Detector Evaluation Dataset (Dec 2026)

Machine-readable benchmark results comparing frontier RLHF chat prompts against private 3-minute pre-RLHF `Qwen3.5-9B-Base` voice LoRA adapters trained on 20 to 200 real single-channel writing samples.

- **Full Interactive Report & Charts:** https://prosode.dev/benchmarks
- **Raw JSON Endpoint:** https://prosode.dev/benchmarks/data.json
- **Local Browser Slop & Burstiness Checker:** https://prosode.dev/tools/slop-checker
- **Prompt Bloat vs. Voice Fine-Tuning Calculator:** https://prosode.dev/tools/prompt-vs-finetune-calculator

## Summary Metrics

| Metric | Frontier RLHF Baseline | Prosode Pre-RLHF Voice LoRA |
| --- | --- | --- |
| Imbue Qwen3-4B Detector (avg AI probability) | 88.1% | 24.9% (5.6% to 12.4% on top voices) |
| Fast-DetectGPT Curvature | -4.06 | -0.40 (human reference band) |
| Binoculars Cross-Perplexity | 1.224 | 0.985 |
| Live Pangram 4.1 (204-word technical essay) | N/A | 100% human |
| Live Pangram 4.1 (blunt founder memo) | N/A | 83% human |
| `sam-paech/slop-score` Corpus Score (10-case marketing suite) | 27.1 | 17.1 (-36.9%) |
| Mechanical AI Vocabulary | Baseline | -67% |
| Extracted Source Facts Preserved | 40 facts | 39 / 40 (97.5%) |
| 4-Gram Overlap vs. Starting Draft | N/A | 2.2% |

See [`data.json`](./data.json) in this folder for structured JSON output.

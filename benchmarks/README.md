# Prosode Blind Voice & Detector Evaluation Dataset (Dec 2026)

Machine-readable benchmark dataset comparing frontier RLHF chat prompts, paraphrase fine-tunes, and private pre-RLHF `Qwen/Qwen3.5-9B-Base` voice LoRA adapters trained on 20 to 200 real single-channel writing samples (`v3_human_faithful_r32_400pre2022_choppy_lossless`, zero phrase blacklists, zero post-hoc synonym swaps).

- **Full Interactive Report & Charts:** https://prosode.dev/benchmarks
- **Markdown Report:** https://prosode.dev/benchmarks/index.md
- **Raw JSON Endpoint:** https://prosode.dev/benchmarks/data.json
- **Local Browser Slop & Burstiness Checker:** https://prosode.dev/tools/slop-checker
- **Prompt Bloat vs. Voice Fine-Tuning Calculator:** https://prosode.dev/tools/prompt-vs-finetune-calculator
- **Humanizer vs. Voice Fine-Tuning Guide:** https://prosode.dev/blog/ai-humanizers-vs-personal-voice-fine-tuning

## Aggregate Summary Metrics

Evaluated across 4 private voice adapters and 8 held-out drafts (`v3_human_ab.json` + `v3_human_cd.json`), live Pangram 4.1 long-form scans, and a 10-case `sam-paech/slop-score` audit:

| Metric | Frontier RLHF Baseline | Prosode Pre-RLHF Voice LoRA |
| --- | --- | --- |
| Imbue Qwen3-4B Detector (avg AI probability) | 88.1% | 24.9% (5.6% to 12.4% on top drafts) |
| Fast-DetectGPT Curvature (z-score) | -4.06 | -0.40 (human reference band) |
| Binoculars Cross-Perplexity Ratio | 1.224 | 0.985 |
| Live Pangram 4.1 (204-word technical essay) | N/A | 100% human |
| Live Pangram 4.1 (blunt founder memo) | N/A | 83% human |
| `sam-paech/slop-score` Corpus Score (10-case marketing suite) | 27.1 | 17.1 (-36.9%) |
| Mean Slop Score per Draft | 12.2 | 7.4 (-39.3%) |
| Mechanical AI Vocabulary | Baseline | -67% |
| Em-Dashes / Negation-Contrast Constructions | 3 / Present | 0 / 0 |
| Extracted Source Facts Preserved | 40 facts | 39 / 40 (97.5%) |
| Average Anchor Recall | Target entities & numbers | 95.0% (94.8% exact across 4-voice suite) |
| 4-Gram Overlap vs. Starting Draft | N/A | 2.2% (2.24% exact mean) |

## Per-Voice Breakdown (`Qwen/Qwen3.5-9B-Base`)

| Voice Channel (`key`) | Train Blocks / Examples | Train Time | Final Loss | Imbue AI % (RLHF to LoRA) | Fast-DetectGPT z (RLHF to LoRA) | Binoculars (RLHF to LoRA) | Anchor Recall | 4-Gram Overlap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Founder memo (`founder_blunt`) | 210 / 1,030 | 275.1s | 1.0700 | 99.6% to 23.4% (5.6% best) | -3.66 to -0.22 | 1.209 to 0.980 | 100.0% | 2.99% |
| Technical essay (`clear_essay`) | 185 / 955 | 249.1s | 0.9067 | 99.9% to 18.9% (12.4% best) | -3.74 to +0.15 | 1.215 to 0.977 | 100.0% | 0.91% |
| Product launch (`craft_launch`) | 210 / 1,030 | 267.7s | 1.0078 | 88.2% to 38.3% (30.5% best) | -3.94 to -0.65 | 1.202 to 0.995 | 100.0% | 3.44% |
| Direct email (`direct_note`) | 210 / 1,030 | 264.8s | 0.9784 | 64.6% to 18.9% (8.0% best) | -4.90 to -0.87 | 1.269 to 0.987 | 79.2% | 1.62% |
| **4-Voice Mean (8 held-out drafts)** | **185-210 / 955-1,030** | **264.2s** | **0.9907** | **88.1% to 24.9%** | **-4.06 to -0.40** | **1.224 to 0.985** | **94.8%** | **2.24%** |

## Pure Pre-RLHF SFT vs. Faithfulness DPO Ablation (`clear_essay`, best-of-6)

Across 10 held-out prompts (`exp_faithfulness_dpo_v3.json`, 56 mined preference pairs from 256 candidates), preference optimization degraded curvature relative to pure base-weight SFT paired with inference-time anchor verification:

| Ablation Arm | Anchor Recall | Zero Hallucination | Fast-DetectGPT z | Human-Zone % | Binoculars |
| --- | --- | --- | --- | --- | --- |
| Pure Pre-RLHF SFT Control | 92.3% | 80.0% | -0.141 | 70.0% | 0.9621 |
| Faithfulness DPO (`beta=0.30`) | 92.0% | 80.0% | -0.676 | 50.0% | 0.9914 |
| Faithfulness DPO (`beta=0.50`) | 93.0% | 60.0% | -0.560 | 70.0% | 0.9933 |
| ReST-EM SFT (28 winners) | 90.1% | 90.0% | -0.440 | 60.0% | 0.9796 |

## Verbatim Side-by-Side Samples

Two complete, unedited side-by-side pairs from `v3_human_ab.json` (`founder_blunt` / `small_teams` with Imbue `99.98% -> 5.55%` and `clear_essay` / `coordination_tax` with Imbue `99.97% -> 12.41%`) are included in [`data.json`](./data.json) under `verbatim_sample_outputs` and rendered side-by-side at https://prosode.dev/benchmarks#samples.

## Known Limitations

- **Very short 1-sentence replies:** Brief replies leave minimal room for cadence and can drop dense named anchors (`direct_note` posted 79.2% anchor recall; `prosode_email_reply_v2` posted 42.9% under a dense 6-fact short reply prompt in the 6-voice live MCP audit).
- **Mixed-channel datasets:** Mixing emails, social posts, and long-form essays inside one adapter averages out voice cadence. Keep one adapter per channel.
- **Small corpora (<20 clean samples):** After Cleanroom quarantine strips short, duplicate, and synthetic slop entries, training below 20 clean documents risks repetitive openers and narrow phrasing.
- **Latency:** Warm GPU inference with K-candidate verification ran 8.4s to 16.5s across 6 live MCP voices (`8,399ms` to `16,478ms`), with additional cold-start time on idle serverless GPUs.
- **Reasoning scope:** Keep research, code synthesis, and factual verification inside a frontier model upstream; hand clean factual notes to the 9B voice adapter for final prose rendering.

See [`data.json`](./data.json) in this folder for full structured JSON output.

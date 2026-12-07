# Prosode Benchmarks and Verification

All metrics below are measured on unseen held-out prompts against raw frontier chat drafts, using pure pre-RLHF `Qwen/Qwen3.5-9B-Base` voice LoRAs (`human_faithful_v3`) paired with inference-time `cross-encoder/nli-deberta-v3-small` semantic fact reranking.

## 1. Multi-Detector Blind Evaluation

| Detector / Metric | Raw Frontier AI Draft | Prosode Voice Adapter |
| --- | --- | --- |
| **Pangram 4.1** (274-word held-out `clear_essay`, 0 edits) | 100% AI | **100% Human Written** |
| **Imbue Qwen3-4B AI Detector** (mean AI probability) | 88.1% AI | **24.9% AI** |
| **Fast-DetectGPT** (curvature score, higher is more human) | -4.06 | **-0.40** |
| **Binoculars** (score, lower is more human) | 1.224 | **0.985** |

## 2. Slop Score, Cadence, and Hallucination Audit

| Metric | Raw AI Draft | Prosode Voice Adapter | Notes |
| --- | --- | --- | --- |
| **`sam-paech/slop-score`** (0-100, lower is better) | 27.6 | **13.2** | `n=90` unseen (matches target human baseline 12.6); startup `n=10`: `27.1 -> 6.7` (-75%); `clear_essay` post: **1.2** |
| **Mechanical AI words & contrast patterns / 1k** | 4.48 / 1k | **0.00 / 1k** | -100% on startup `n=10` (`17.5 -> 8.3` on `n=90`), 0.00 contrast patterns |
| **Sentence-length burstiness (std dev)** | 4.1 w | **10.0 w** | Startup `n=10` (`n=90`: `7.2 -> 11.1`) |
| **Exact facts kept (`extract_facts`)** | baseline | **97.5%** | 39 of 40 numbers, URLs, and dates preserved; 10/10 entity-clean on startup |
| **Hallucinated URLs, dollars, or stats** | baseline | **0 / 8** | Zero invented links, prices, or metrics across all 8 held-out drafts |
| **Semantic Match** | baseline | **0.91 cos** | Same meaning, fresh syntax (2.2% 4-gram overlap with source) |

## 3. Verbatim Pangram 4.1 Output (`clear_essay`, 0 Edits)

See [`clear_essay_pangram_4_1.txt`](./clear_essay_pangram_4_1.txt) for the exact 274-word unedited adapter output scored **100% Human Written** on live Pangram 4.1 (`slop-score = 1.2`).

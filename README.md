<p align="center">
  <a href="https://prosode.dev">
    <img src="assets/social-preview.png" alt="Prosode - Private voice LoRAs for your AI agent" width="100%" />
  </a>
</p>

<p align="center">
  <a href="./LICENSE"><img src="https://img.shields.io/badge/license-MIT-0E6245?style=flat-square" alt="MIT License" /></a>
  <a href="https://prosode.dev"><img src="https://img.shields.io/badge/hosted%20cloud-prosode.dev-111210?style=flat-square" alt="Hosted Cloud" /></a>
  <a href="https://prosode.dev/v1/mcp"><img src="https://img.shields.io/badge/MCP-Streamable%20HTTP%20%2B%20Stdio-0E6245?style=flat-square" alt="MCP Native" /></a>
  <a href="./benchmarks/README.md"><img src="https://img.shields.io/badge/Pangram%204.1-100%25%20Human%20Written-0E6245?style=flat-square" alt="Pangram 4.1 100% Human" /></a>
  <a href="https://huggingface.co/Qwen/Qwen3.5-9B-Base"><img src="https://img.shields.io/badge/base-Qwen3.5--9B--Base%20(pre--RLHF)-575A54?style=flat-square" alt="Pure Pre-RLHF Base" /></a>
</p>

# Prosode

**Private voice LoRAs trained on pure pre-RLHF base models, wired straight into your coding agent over MCP.**

Prosode trains a small private LoRA adapter on 20-200 examples of how *you* actually write (~3 min on an H100/H200) and pairs it with inference-time NLI semantic fact reranking (`cross-encoder/nli-deberta-v3-small`). Your frontier coding agent handles the reasoning and exact technical facts; Prosode translates the draft 1-to-1 into your real voice with zero invented numbers, URLs, or claims.

---

## Why This Exists: The Agent-to-Human Voice Layer

If you ship software with Claude Code, Cursor, or Codex, you have probably become the human bridge between your coding agent and your PM, engineering team, or clients. Your agent understands the stack trace, knows the exact question that needs answering, and drafts the Slack message or email. Then you read it and realize it screams AI slop and will immediately trip your PM's or client's spidey-sense.

The same thing happens on outbound cold email replies, founder updates, PR descriptions, and essays. Prompting a frontier chat model with "sound casual, write like me, no fluff" does not fix it because **RLHF post-training permanently narrows the model's token distribution and flattens sentence-length burstiness**.

Prosode fixes this at the weight level:
1. **Pure pre-RLHF base weights only** (`Qwen/Qwen3.5-9B-Base` default, or `google/gemma-4-E4B`; never `-Instruct` or `-Chat`).
2. **Pre-2022 human prose foundation** mixed with your 20-200 cleaned samples so natural human cadence survives fine-tuning.
3. **Zero-Orphan Cleanroom + choppy lossless notes** so zero synthetic chat phrasing enters training while 100% of numbers, URLs, and entities stay intact.
4. **K=6 candidate sampling + DeBERTa-v3 NLI semantic fact reranking** at inference time so your agent's facts survive verbatim in your voice.

---

## Skip the GPU Setup: Hosted Prosode Cloud (1st Voice Free)

This entire repo is MIT open source so you can audit every line or self-host on your own GPUs. If you just want your coding agent speaking in your voice in 3 minutes without provisioning an H100/H200, use **[prosode.dev](https://prosode.dev)**:

- **1st custom voice free** (+ $1 API credits included, free Gen-2 polish retrain)
- **Zero-key Browser OAuth 2.1** over Streamable HTTP MCP
- **~3 min hosted training** on isolated GPUs, **2-5s warm inference**, 32k context
- **$10 flat** per additional voice, **$0.40 / 1M input** and **$1.50 / 1M output** tokens

### Connect in One Command

**Claude Code**
```bash
claude mcp add --transport http prosode https://prosode.dev/v1/mcp
```

**Codex CLI**
```bash
codex mcp add prosode --url https://prosode.dev/v1/mcp
```

**Cursor (`.cursor/mcp.json`)**
```json
{
  "mcpServers": {
    "prosode": {
      "type": "http",
      "url": "https://prosode.dev/v1/mcp"
    }
  }
}
```

---

## Agent-First Setup (Zero Manual Work)

Nobody wants to manually collect 50 writing samples, clean JSONL, or wire configs by hand. This repo ships with native [`SKILL.md`](./SKILL.md), [`AGENTS.md`](./AGENTS.md), [`CLAUDE.md`](./CLAUDE.md), and [`llms.txt`](./llms.txt) instructions designed to be driven end-to-end by your coding agent.

Paste this into **Claude Code**, **Cursor**, **Codex**, or **Antigravity**:

> Read `SKILL.md` in `https://github.com/jordan-gibbs/prosode` (or this local clone). Connect Prosode MCP (use hosted `https://prosode.dev/v1/mcp` if I don't have a 24GB+ CUDA GPU attached, or self-host locally if I do). Help me gather 30-100 real messages I wrote for one channel, preview them with the cleanroom filter, train my private voice LoRA, and start using `draft_in_voice` whenever you draft human-facing messages for me.

---

## Self-Hosted (MIT) vs. Prosode Cloud

| Capability | Self-Hosted (This Repo, MIT) | Hosted Cloud ([prosode.dev](https://prosode.dev)) |
| --- | --- | --- |
| **License & Source** | 100% MIT open source (engine + MCP + Worker) | Runs the exact same open-source pipeline |
| **GPU Requirement** | Bring your own CUDA GPU (24GB+ VRAM / H100/H200) | Managed cold/warm GPUs (zero setup) |
| **MCP Integration** | Local stdio (`mcp/local_mcp_server.py`) or self-hosted Worker | 1-command Streamable HTTP + Browser OAuth 2.1 |
| **Training Speed** | ~3 min on H100/H200 (slower on consumer GPUs) | ~3 min managed training |
| **Warm Inference** | vLLM 0.21 + PEFT fallback (2-5s warm) | 2-5s warm, scales to $0/hr idle |
| **Cloud Edit Flywheel** | Self-managed JSONL + retrain | Built-in `save_voice_edit` + free Gen-2 retrain |
| **Cost** | Your GPU / cloud bill | 1st voice free + $1 credits, $10 extra voices, $0.40/$1.50 per 1M tokens |

---

## How the Pipeline Works

<p align="center">
  <img src="assets/pipeline-architecture.png" alt="Prosode 4-stage voice adapter pipeline" width="100%" />
</p>

1. **Zero-Orphan Cleanroom (`engine/cleanroom.py`)**: Strips signatures, newsletter CTAs, reply openers, quote blocks, AI pastes, and broken media references ("look at the screenshot below") so only clean standalone human prose enters training.
2. **Choppy Lossless Notes + Pure Pre-RLHF LoRA (`engine/daytona_train_job.py`)**: Extracts 4-9 word shorthand fact bullets using `Qwen/Qwen3-4B` with deterministic anchor preservation (100% of URLs, `$`, `%`, `@handles`, numbers), mixes with 400 pre-2022 human passages (`cc_news` + `c4`), and trains a LoRA (`r=16, alpha=32`) on pure `Qwen/Qwen3.5-9B-Base`.
3. **1-to-1 Voice Translation + K=6 NLI Fact Reranking (`engine/daytona_infer_server.py`)**: Your frontier agent writes complete, accurate `source_text`. Prosode strips synthetic phrasing into lossless notes, samples `K=6` candidates from the pure base + LoRA adapter, and selects the winner with `cross-encoder/nli-deberta-v3-small` semantic entailment + exact anchor verification.
4. **Zero-AI-Rewrite Revisions (`/revise`)**: Never rewrite Prosode's output with a frontier chat LLM (that re-injects RLHF token distributions). Use `mode="atomic"` for instant word/number patches, or `mode="reroll_span"` with positive `replacement_facts` to re-roll a single paragraph in the trained voice.

---

## Verified Benchmarks

Every metric below was measured on unseen held-out prompts against raw frontier chat drafts (full methodology and raw artifacts in [`benchmarks/README.md`](./benchmarks/README.md)).

<p align="center">
  <img src="assets/benchmark-detectors.png" alt="Multi-detector blind evaluation results" width="100%" />
</p>

<p align="center">
  <img src="assets/benchmark-slop.png" alt="Slop score, burstiness, and hallucination audit" width="100%" />
</p>

| Metric | Raw Frontier AI Draft | Prosode Voice Adapter |
| --- | --- | --- |
| **Pangram 4.1** (274-word held-out `clear_essay`, 0 edits) | 100% AI | **100% Human Written** |
| **Imbue Qwen3-4B AI Detector** | 88.1% AI | **24.9% AI** |
| **Fast-DetectGPT** (higher = more human) | -4.06 | **-0.40** |
| **Binoculars** (lower = more human) | 1.224 | **0.985** |
| **`sam-paech/slop-score`** (`n=90` unseen; startup `n=10`) | 27.6 (startup: 27.1) | **13.2** (startup: **6.7**, -75%) |
| **Mechanical AI words & contrast patterns / 1k** | 4.48 / 1k | **0.00 / 1k** |
| **Sentence-length burstiness (std dev)** | 4.1 w | **10.0 w** |
| **Exact facts kept (`extract_facts`)** | baseline | **97.5%** (39/40) |
| **Hallucinated URLs, dollars, or stats** | baseline | **0 / 8** |
| **Semantic Match** (2.2% 4-gram overlap) | baseline | **0.91 cos** |

Read the unedited 274-word output scored **100% Human Written** on Pangram 4.1 (`slop-score = 1.2`) in [`benchmarks/clear_essay_pangram_4_1.txt`](./benchmarks/clear_essay_pangram_4_1.txt).

---

## Self-Host Quickstart (Local CUDA GPU)

Requires Python 3.10+ and a CUDA GPU (24GB+ VRAM recommended for `Qwen/Qwen3.5-9B-Base` bf16 training and vLLM serving; no Daytona or Cloudflare account needed for local runs).

### 1. Install and Run CPU Unit Tests

```bash
git clone https://github.com/jordan-gibbs/prosode.git
cd prosode
pip install -r engine/requirements.txt
pytest engine/test_backend.py -v
```

### 2. Clean Your Writing Samples

Prepare a `.jsonl` file (`{"text": "..."}` per line) or blank-line-separated `.txt` with 20-200 real examples from one channel:

```bash
python engine/prosode_cli.py clean samples.jsonl
```

### 3. Train Your Private Voice LoRA

```bash
python engine/prosode_cli.py train \
  --voice pm_slack \
  --samples samples.jsonl \
  --voice-desc "Direct engineer messaging a PM on Slack, concise and concrete" \
  --output ./adapters/pm_slack
```

### 4. Serve Multi-LoRA Inference + NLI Reranking

```bash
export PROSODE_INTERNAL_SECRET="local-dev-secret"
python engine/prosode_cli.py serve --port 8000
```

### 5. Draft via CLI or Local Stdio MCP

```bash
python engine/prosode_cli.py draft \
  --adapter ./adapters/pm_slack \
  --text "The Stripe webhook retry bug in PR #412 is caused by duplicate event IDs on checkout.session.completed. I added an idempotency key in D1 and want to confirm whether we should backfill the 14 failed events from Tuesday before deploying at 3pm ET."
```

Or connect Claude Code / Cursor directly to your local GPU via [`mcp/local_mcp_server.py`](./mcp/local_mcp_server.py) (see [`mcp/claude-code.md`](./mcp/claude-code.md)).

---

## Full Production Stack (`server/`)

This repository also open-sources the complete multi-tenant Cloudflare Worker control plane in [`server/`](./server/):
- Streamable HTTP MCP server with Browser OAuth 2.1 + PKCE (`server/src/mcp.js`, `server/src/oauth.js`)
- REST API (`/v1/draft`, `/v1/revise`, `/v1/chat/completions`, `/v1/voices`)
- D1 SQLite schema & migrations (`server/migrations/`)
- Daytona Cold-GPU orchestration (`server/src/daytona.js`, scales to $0/hr idle)
- Studio web UI (`server/public/app.html`)

See [`server/SECRETS_CHECKLIST.md`](./server/SECRETS_CHECKLIST.md) and [`server/wrangler.example.jsonc`](./server/wrangler.example.jsonc) to deploy your own cloud instance.

---

## Repository Structure

```text
prosode/
├── SKILL.md                  # Agent Skill (Claude Code, Cursor, Codex, Antigravity)
├── AGENTS.md                 # Autonomous coding agent guide & invariants
├── CLAUDE.md                 # Claude Code quickstart
├── llms.txt                  # Machine-readable repository & MCP index
├── .mcp.json                 # Drop-in Hosted Prosode Cloud MCP config
├── engine/
│   ├── cleanroom.py          # Zero-Orphan Cleanroom, human_faithful_v3, K=6 guards
│   ├── daytona_train_job.py  # Pure pre-RLHF LoRA trainer (local GPU or Daytona + R2)
│   ├── daytona_infer_server.py # vLLM 0.21 + PEFT multi-LoRA server + DeBERTa-v3 NLI
│   ├── prosode_cli.py        # 1-command local CLI (clean/train/serve/draft/revise)
│   └── test_backend.py       # CPU verification suite
├── mcp/
│   ├── local_mcp_server.py   # Zero-dependency stdio MCP bridge for local GPUs
│   ├── claude-code.md        # Hosted + local setup commands
│   └── cursor-mcp.json       # Drop-in Cursor config
├── server/                   # Full Cloudflare Worker + D1 + R2 + OAuth 2.1 + Studio UI
├── benchmarks/               # Multi-detector evals & verbatim Pangram 4.1 essay
└── assets/                   # Social preview & benchmark visuals
```

## License

MIT License. See [`LICENSE`](./LICENSE). Built by [Jordan Gibbs](https://github.com/jordan-gibbs) for [Prosode](https://prosode.dev).

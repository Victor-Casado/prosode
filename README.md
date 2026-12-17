<p align="center">
  <a href="https://prosode.dev">
    <img src="assets/social-preview.png" alt="Prosode - Private writing-style LoRAs for your coding agent" width="100%" />
  </a>
</p>

<p align="center">
  <a href="./LICENSE"><img src="https://img.shields.io/badge/license-MIT-0E6245?style=flat-square" alt="MIT License" /></a>
  <a href="https://github.com/jordan-gibbs/prosode/actions/workflows/ci.yml"><img src="https://github.com/jordan-gibbs/prosode/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://prosode.dev"><img src="https://img.shields.io/badge/hosted%20cloud-prosode.dev-111210?style=flat-square" alt="Hosted Cloud" /></a>
  <a href="https://prosode.dev/v1/mcp"><img src="https://img.shields.io/badge/MCP-Streamable%20HTTP%20%2B%20Stdio-0E6245?style=flat-square" alt="MCP Native" /></a>
  <a href="https://glama.ai/mcp/servers/jordan-gibbs/prosode"><img src="https://glama.ai/mcp/servers/jordan-gibbs/prosode/badges/score.svg" alt="Prosode MCP server on Glama" /></a>
  <a href="https://www.tensorblock.co/mcp/servers/github-jordan-gibbs-prosode-d7259e3d"><img src="https://mcp-index.tensorblock.co/v1/servers/github-jordan-gibbs-prosode-d7259e3d/badge.svg" alt="Indexed on TensorBlock MCP Index" /></a>
  <a href="./benchmarks/README.md"><img src="https://img.shields.io/badge/Pangram%204.1-100%25%20Human%20Written-0E6245?style=flat-square" alt="Pangram 4.1 100% Human" /></a>
  <a href="https://huggingface.co/Qwen/Qwen3.5-9B-Base"><img src="https://img.shields.io/badge/base-Qwen3.5--9B--Base%20(pre--RLHF)-575A54?style=flat-square" alt="Pure Pre-RLHF Base" /></a>
</p>

# Prosode

We built Prosode V2, a two-layer writing-style system that pairs a **100% pure-user pre-RLHF LoRA** (`prosode_v2_pure_user` on `Qwen/Qwen3.5-9B-Base`, **zero generic default-tone dilution**, trained in ~45-60s on an H100 or H200) with an auto-distilled **Cloud Voice Playbook** (post anatomy, verbatim structural exemplars, and persistent custom rules).

It pairs each adapter with inference-time NLI semantic fact reranking (`cross-encoder/nli-deberta-v3-small` for English; `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` for multilingual) and exposes the model over MCP (`https://prosode.dev/v1/mcp`) and REST. Your coding agent loads the Voice Playbook, supplies choppy factual notes (with exact numbers, ticket IDs, and URLs), and Prosode renders the final prose in your real writing style with zero invented claims.

<p align="center">
  <img src="assets/human-agent-model.png" alt="Split reasoning from prose rendering: Human knows what to say, Agent brings the facts, Fine-tuned model renders your writing style" width="100%" />
</p>

## Quickstart (3 Minutes, First Model Fine-Tune Free)

Connect the hosted Streamable HTTP MCP (`https://prosode.dev/v1/mcp`, Browser OAuth 2.1) or jump to [Self-Hosting](#self-hosting) to run on your own CUDA GPU.

```bash
# Claude Code
claude mcp add --transport http prosode https://prosode.dev/v1/mcp

# Codex CLI
codex mcp add prosode --url https://prosode.dev/v1/mcp
codex mcp login prosode

# Gemini CLI
gemini extensions install https://github.com/jordan-gibbs/prosode
```

For **T3 Code** (Settings / MCP Gateway), **Claude** (Settings -> Connectors -> Add custom connector), **Cursor**, **Windsurf**, or **Cline**, point your MCP client at `https://prosode.dev/v1/mcp` or drop [`.mcp.json`](./.mcp.json) into your workspace.

## Agent-Driven Setup

We include [`SKILL.md`](./SKILL.md), [`AGENTS.md`](./AGENTS.md), [`CLAUDE.md`](./CLAUDE.md), [`GEMINI.md`](./GEMINI.md), and [`llms.txt`](./llms.txt) so coding agents handle the entire setup process, from gathering example messages to training and calling the model.

Point Claude Code, Cursor, Codex, Gemini CLI, or Antigravity at the repository and the agent will do the rest: gather 20 to 200 real messages for one channel, run the cleanroom filter, train your LoRA adapter, and wire up `draft_in_voice`.

> Read `SKILL.md` in `https://github.com/jordan-gibbs/prosode`. Set up Prosode locally if a 24GB+ CUDA GPU is available (or connect the hosted MCP if not), help me collect 30-100 real messages for one channel, train my writing-style LoRA, and route human-facing drafts through `draft_in_voice`.

## How It Works (Prosode V2 Two-Layer Architecture)

<p align="center">
  <img src="assets/pipeline-architecture.png" alt="Prosode 4-stage pipeline" width="100%" />
</p>

1. **Zero-Orphan Cleanroom ([`engine/cleanroom.py`](./engine/cleanroom.py)):** Filters 20 to 200 single-format samples, dropping email signatures, quoted threads, newsletter CTAs, AI pastes, and broken media references while preserving inline factual URLs and bypassing cleanroom length filters for user-approved `voice_edits`.
2. **100% Pure-User Pre-RLHF Training + Auto-Distilled Playbook ([`engine/daytona_train_job.py`](./engine/daytona_train_job.py)):** Extracts lossless 5 to 14 word choppy fact bullets, adds a **30% shuffled bullet-order view** so the model does not overfit input ordering, and trains a **100% pure-user LoRA** (`prosode_v2_pure_user`, **zero generic default-tone dilution**) with an adaptive step budget on pure pre-RLHF `Qwen/Qwen3.5-9B-Base` (~45-60s GPU training, 3.7x faster than V1). In the same Stage 1 pass, Prosode auto-distills a **Cloud Voice Playbook** (post anatomy, bullet-prep rules, verbatim exemplars, and persistent `custom_rules` accessible via `get_voice_playbook`, `update_voice_playbook`, and `GET`/`PATCH /v1/voices/:id/playbook`) that survives Generation-2+ retrains.
3. **Multi-LoRA + NLI Inference & Zero-AI-Rewrite Revisions ([`engine/daytona_infer_server.py`](./engine/daytona_infer_server.py)):** Samples `K=6` candidates through vLLM or PEFT (~2-5s warm GPU pass) and scores them with `DeBERTa-v3` / `mDeBERTa` NLI + exact anchor and polarity checks. Edits go through `/revise` using instant edge `atomic` patches, `delete_sentences`, or targeted `reroll_span` regeneration from positive `replacement_facts` so no RLHF chat model ever rewrites the final text.

### Prosode V2 Verified H200 Bakeoff (vs. V1)

In our blind multi-detector H200 bakeoff comparing V2 Pure-User 9B + Cloud Voice Playbook against V1 9B across unseen 2026 prompts:
- **Blind Voice Authenticity:** `5.95 -> 6.81` (**+0.86**)
- **Blind Structure:** `5.75 -> 6.55` (**+0.80**)
- **Blind Overall:** `6.81 -> 7.41` (**+0.60**)
- **Slop Tells:** `0.40 -> 0.10` (**4x fewer slop tells**)
- **Anchor Recall / Zero Hallucination:** **99.3% anchor recall**, **100.0% zero hallucination**
- **Training Loop Speed:** **38.7s** vs. **144.4s** (**3.7x faster**, ~45-60s GPU training across corpus sizes)

### 5 Universal Pre-RLHF Agent Guardrails

When calling `draft_in_voice` from Claude Code, Codex, Cursor, Gemini CLI, or custom scripts (after loading `get_voice_playbook`):
1. **Pass choppy 5-12 word telegraphic fragments in `notes`** (never pre-written full sentences, which cause verbatim echoing).
2. **Include an explicit subject (`I`, `you`, `they`, `@handle`, or exact name) on every bullet** so POV never flips.
3. **Define unfamiliar product/brand names or jargon in `glossary`** (e.g. `{"Pangram": "an AI text detector"}`).
4. **Keep formats strictly separate per voice** (e.g. X replies separate from standalone X posts; Reddit comments separate from long essays).
5. **Pass `return_candidates: 2+` (`4` for non-English) and inspect `faithfulness.issues` / `dropped_bullets` before showing the user** (pick an alternate candidate or patch with `revise_in_voice` `atomic`/`delete_sentences`/`reroll_span`).

## Test It on Pangram Yourself (10 Seconds)

Copy the raw, unedited 274-word Prosode output below (`clear_essay`, 0 edits, `slop-score = 1.2`) and paste it directly into [Pangram 4.1](https://www.pangram.com/) (`benchmarks/clear_essay_pangram_4_1.txt`, scored **100% Human Written**):

```text
So I decided to see if I could make a chat model write in my voice.

My initial attempts were disappointing. I tried prompting frontier chat models to write in my voice, using a style guide and even a page of dozens of examples. But the writing still sounded synthetic.

The reason is that the post-training for chat models includes a step where they're fine-tuned to have a smooth, helpful, agreeable voice. This is done by looking at the probability distribution over tokens and smoothing it to make sure the response doesn't jump around too much. So whatever voice the model has before post-training gets overwritten with the voice of a generic polite assistant. I tried fine-tuning on pairs of AI-generated text and human paraphrases, which should give similar results to using a style guide plus examples, but even that didn't work. The paraphrase adapters all sound like chat models; you can hear the same underlying sentence structure as the original AI-generated text, and Pangram 4.1 scores confirm it.

But after trying a couple different variants, I finally figured out what would work, and it's surprisingly simple. There are two changes:

1. Use pure pre-RLHF base weights, like Qwen3.5-9B-Base. Don't use a chat model at all.

2. Use a very small LoRA trained on a relatively small number of real samples, 20 to 200.

These two changes fix the problem. You get something that sounds human. A small LoRA on 20 to 200 real samples captures the variance in human writing in about 3 minutes of training time.
```

## Benchmarks

<details>
<summary>See verbatim before/after sample (Imbue 99.98% AI to 5.55% AI, 100% anchor recall, 0 hallucinations)</summary>

**Frontier RLHF baseline (Imbue 99.98% AI, Fast-DetectGPT z = -4.20):**
> Adding more engineers rarely accelerates a software roadmap the way leadership expects. A four-person team shipping directly to customers often outpaces a thirty-person department bogged down by weekly status meetings, quarterly alignment decks, and cross-functional sign-offs.
>
> The underlying tradeoff is straightforward: every extra layer of coordination slows down decision-making and dilutes ownership. Keeping teams small forces sharper priorities, cuts release cycles from six weeks down to three days, and ensures the people building the product hear customer feedback firsthand.

**Prosode pre-RLHF LoRA (`founder_blunt`, Imbue 5.55% AI, Fast-DetectGPT z = -0.09, 100% anchor recall, 2.01% 4-gram overlap):**
> A four-person product team can move faster, and be more effective, than a thirty-person department full of people who have to work in sync to get anything done.
>
> Imagine having to huddle up once a week to get status, once a quarter to line up alignment with a deck, or needing to get multiple functionaries to sign off on something before it can move forward. That's a lot of coordination, and it's a lot of time before something gets done. And the more that has to go right for something to happen, the less that can happen.
>
> Every extra layer of coordination is a dilution of ownership and a reduction in power. Great product teams know this, and they take it to the extreme by cutting their release cycles down to just three days, and getting rid of all the unnecessary ceremony. Customers get heard, and their feedback is felt, directly by the people building the software.

</details>

<p align="center">
  <img src="assets/benchmark-detectors.png" alt="Multi-detector blind evaluation results" width="100%" />
</p>

<p align="center">
  <img src="assets/benchmark-slop.png" alt="Slop score, burstiness, and hallucination audit" width="100%" />
</p>

Full numbers and the verbatim 274-word output scored **100% Human Written** on Pangram 4.1 (`slop-score = 1.2`, 0 edits) live in [`benchmarks/README.md`](./benchmarks/README.md) and [`benchmarks/clear_essay_pangram_4_1.txt`](./benchmarks/clear_essay_pangram_4_1.txt).

**Live Tools & Reports:** [Interactive Benchmarks](https://prosode.dev/benchmarks) | [Free Browser Slop Checker](https://prosode.dev/tools/slop-checker) | [Prompt vs. Fine-Tune Calculator](https://prosode.dev/tools/prompt-vs-finetune-calculator) | [Hugging Face Dataset](https://huggingface.co/datasets/polonuim210/prosode-pre-rlhf-voice-lora-eval)

## Self-Hosting

Requires Python 3.10+ and a CUDA GPU (24GB+ VRAM recommended for `Qwen/Qwen3.5-9B-Base` bf16 training and serving).

```bash
git clone https://github.com/jordan-gibbs/prosode.git
cd prosode
pip install -r engine/requirements.txt
pytest engine/test_backend.py engine/test_v2_engine_local.py -v

# Clean samples, train a V2 pure-user LoRA + Playbook, inspect Playbook, and serve locally
python engine/prosode_cli.py clean samples.jsonl
python engine/prosode_cli.py train --voice my_style --samples samples.jsonl --output ./adapters/my_style
python engine/prosode_cli.py playbook --adapter ./adapters/my_style
export PROSODE_INTERNAL_SECRET="local-dev-secret"
python engine/prosode_cli.py serve --port 8000

# Draft from choppy notes via CLI (or attach mcp/local_mcp_server.py for local stdio MCP)
python engine/prosode_cli.py draft --adapter ./adapters/my_style --notes "- I merged PR #412\n- It fixes the Stripe webhook retry bug\n- P95 latency dropped 40%" --return-candidates 2 --json
```

For local stdio MCP configs see [`mcp/claude-code.md`](./mcp/claude-code.md). For the full multi-tenant Cloudflare Worker + D1 + R2 + OAuth 2.1 control plane and `/app` Studio UI, see [`server/SECRETS_CHECKLIST.md`](./server/SECRETS_CHECKLIST.md).

### Low-VRAM (8GB+ GPU)

`--backend llamacpp` and `--low-vram` are experimental. So far they've been tested on one card, an RTX 4060 Laptop GPU (8 GB), under Windows with llama.cpp in WSL.

Drafting sends the 6 candidates to [llama.cpp](https://github.com/ggml-org/llama.cpp)'s `llama-server`, which holds a 4-bit GGUF of the base model (about 6.5 GB) and loads every voice as a GGUF LoRA. Each draft took 12 to 38 s on the RTX 4060. Training runs a 4-bit QLoRA that holds about 4.7 GB between steps, and voices of 77 to 95 samples took 1.4 to 2.9 hours each.

```bash
pip install bitsandbytes

# Train in 4-bit, then write ./adapters/my_style/adapter.gguf with llama.cpp's converter
python engine/prosode_cli.py train --voice my_style --samples samples.jsonl --output ./adapters/my_style \
  --low-vram --gguf --llamacpp-dir /path/to/llama.cpp
# For a voice trained earlier: python engine/prosode_cli.py to-gguf ./adapters/my_style --llamacpp-dir /path/to/llama.cpp

# Start llama-server with a 4-bit GGUF of the base and every voice in ./adapters
LLAMA_SERVER=/path/to/llama-server engine/llamacpp_serve.sh qwen3.5-9b-base-Q4_K_M.gguf ./adapters

# Serve against llama-server, then draft as above
python engine/prosode_cli.py serve --port 8000 --backend llamacpp
```

Make the 4-bit base once with llama.cpp's `convert_hf_to_gguf.py`, then `llama-quantize <bf16.gguf> <out.gguf> Q4_K_M`. Restart llama-server after adding a voice so it loads the new `adapter.gguf`.

## Hosted Option

The full stack is MIT open source so you can audit every file or self-host on your own CUDA GPU.

If you want your coding agent writing in your style in 3 minutes, without provisioning an H100 or H200, [prosode.dev](https://prosode.dev) runs the exact same pipeline as a managed service.

Your first writing-style model fine-tune is free, with a free Gen-2 polish retrain. Additional writing-style models cost $10 flat. Inference is $1.20 per 1M input tokens and $4.50 per 1M output tokens over Browser OAuth 2.1 MCP.

```text
prosode/
├── SKILL.md, AGENTS.md, CLAUDE.md, llms.txt   # Agent-driven setup instructions
├── engine/                                    # Cleanroom, LoRA trainer, vLLM/PEFT + NLI server, CLI, tests
├── mcp/                                       # Zero-dependency local stdio MCP bridge & client configs
├── server/                                    # Cloudflare Worker API, OAuth 2.1 MCP, D1 migrations, Studio UI
└── benchmarks/                                # Detector evaluations & verbatim Pangram 4.1 essay
```

## License

MIT. See [`LICENSE`](./LICENSE). Prose sections in this README were drafted with Prosode (`prosode_craft_launch`).

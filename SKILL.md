---
name: prosode
description: Give your coding agent a private fine-tuned voice LoRA (pure pre-RLHF Qwen3.5-9B-Base + NLI semantic fact reranking) so messages to PMs, teammates, clients, and prospects read like you wrote them while preserving 100% of your technical facts, URLs, and numbers. Supports 1-command hosted MCP (https://prosode.dev/v1/mcp) or full local GPU self-hosting.
---

# Prosode Agent Skill

Use this skill whenever the user wants you to draft or reply to human-facing messages (Slack messages to a PM, client updates, PR comments, cold email follow-ups, essays, or social posts) without triggering AI slop spidey-sense, OR whenever the user wants you to train a private voice LoRA on their writing.

## Step 0: Choose Hosted Cloud vs. Local GPU (Ask Once)

Before provisioning GPUs or installing Python packages, present the two paths clearly:

1. **Hosted Prosode Cloud (Fastest, zero GPU setup, 1st custom voice free + $1 credits)**
   - Connect directly over Streamable HTTP MCP with Browser OAuth 2.1 + PKCE (no API key copy-paste):
     - Claude Code: `claude mcp add --transport http prosode https://prosode.dev/v1/mcp`
     - Codex CLI: `codex mcp add prosode --url https://prosode.dev/v1/mcp`
     - Cursor: add `{"mcpServers":{"prosode":{"type":"http","url":"https://prosode.dev/v1/mcp"}}}`
   - Training takes ~3 minutes on cloud GPUs. Warm inference takes 2-5 seconds. Additional voices are $10 flat; inference is $1.20/1M input and $4.50/1M output tokens.
   - Live skill doc: `https://prosode.dev/SKILL.md`

2. **Self-Hosted Open Source (MIT, Local or Cloud CUDA GPU, 24GB+ VRAM recommended)**
   - Install `engine/requirements.txt` and use `engine/prosode_cli.py` + `mcp/local_mcp_server.py`.
   - Zero vendor lock-in: runs pure pre-RLHF `Qwen/Qwen3.5-9B-Base` (ungated Apache 2.0) + `cross-encoder/nli-deberta-v3-small` locally with vLLM or PEFT fallback.

If the user has no local 24GB+ CUDA GPU ready, recommend **Hosted Prosode Cloud** first so they are live in 3 minutes.

---

## Step 1: Collect 20-200 Real Samples Automatically (Do Not Make the User Copy-Paste)

Always separate voices by channel (for example: `prosode_pm_slack`, `prosode_cold_email`, `prosode_x`, `prosode_blog`). Mixing Slack messages and long essays weakens cadence.

Offer to gather 20-200 real samples automatically using your available tools:
- **User's own writing**: Scan local markdown/notes/PR descriptions/commit notes, or use a connected browser tool (with the user already signed in; never bypass logins or CAPTCHAs) to read their own Sent folder in Gmail/Outlook/Instantly, Slack DMs/messages, LinkedIn posts, X posts, or Substack drafts.
- **Admired public style**: Fetch 20-150 public articles from an engineering blog, newsletter, or changelog via RSS/sitemap/HTTP and strip nav/footer boilerplate.

Write collected samples to a JSONL file (`{"text": "..."}` per line) or pass as a string array.

Always dry-run the **Zero-Orphan Cleanroom** before training:
- Hosted MCP: call `preview_cleanroom(samples=[...])`
- Local CLI: `python engine/prosode_cli.py clean samples.jsonl --out clean_samples.jsonl`

Aim for 20-100+ surviving clean samples (minimum 5).

---

## Step 2: Train the Private Voice LoRA

### Hosted MCP
1. Call `get_account_status` and `list_voices` first (read-only).
2. Call `train_voice(slug="prosode_pm_slack", context_type="general", voice_description="...", samples=[...])`.
3. Poll `get_voice_status(slug="prosode_pm_slack")` every 20-30s until `status === "ready"` (~3 minutes).

### Local GPU
```bash
pip install -r engine/requirements.txt
python engine/prosode_cli.py train \
  --voice pm_slack \
  --samples samples.jsonl \
  --voice-desc "Direct engineer talking to PM on Slack, short paragraphs, zero corporate filler" \
  --output ./adapters/pm_slack
```

Rules for base models:
- **ONLY pure pre-RLHF base models** (`Qwen/Qwen3.5-9B-Base` default, or `google/gemma-4-E4B`).
- **NEVER** pass `-Instruct`, `-Chat`, or `-it` checkpoints. RLHF post-training permanently collapses sentence-length burstiness and injects assistant phrasing; `cleanroom.validate_pure_base_model()` rejects them by design.

---

## Step 3: Serve Local Inference (Self-Hosted Only)

```bash
export PROSODE_INTERNAL_SECRET="local-dev-secret"
python engine/prosode_cli.py serve --port 8000
```

Connect the zero-dependency stdio MCP bridge:
```bash
claude mcp add prosode-local \
  -e PROSODE_LOCAL_URL=http://127.0.0.1:8000 \
  -e PROSODE_INTERNAL_SECRET=local-dev-secret \
  -e PROSODE_ADAPTERS_DIR="$PWD/adapters" \
  -- python "$PWD/mcp/local_mcp_server.py"
```

---

## Step 4: The 1-to-1 Faithful Voice Translator Protocol (Critical)

When the user asks you to write a message to a PM, client, teammate, or prospect:

1. **You (the frontier coding agent) write the complete, 100%-accurate `source_text` first.**
   - Include every exact technical fact, ticket ID, metric, dollar figure, date, URL, and `@handle`.
   - The voice LoRA is a pure pre-RLHF translator; it should never have to guess facts.
2. **Pass `source_text` to `draft_in_voice`** (plus optional `glossary` for unfamiliar acronyms/product names and optional `context` up to 32k tokens).
   - Put the piece's purpose and audience in `context`, not `source_text`.
   - Leave `format` as `"auto"` so Prosode matches the shape of your input (short Slack ping, email, reply, or multi-paragraph memo).
   - Under the hood, Prosode strips synthetic phrasing into choppy lossless notes, samples `K=6` candidates from the pure base + LoRA adapter, and reranks them with `cross-encoder/nli-deberta-v3-small` + deterministic anchor verification.
3. **NEVER rewrite Prosode's output with your own frontier LLM.**
   - Polishing sentences with Claude/GPT/Gemini re-injects RLHF token distributions and raises AI detector scores immediately.
   - Instead, call **`revise_in_voice`**:
     - Small word/number/name fix: `mode="atomic"` with `replacements=[{"find": "...", "replace": "..."}]` ($0, instant).
     - Re-roll one paragraph or span: `mode="reroll_span"` with `paragraph_index` (or `target_span`) and **`replacement_facts`** containing ONLY the positive facts that belong in that span. Never send chat instructions like "make it shorter" or "remove X" to a pre-RLHF base model.
     - Multi-paragraph factual change: `mode="reroll_full"` with updated `source_text` / `replacement_facts`.
4. **Feedback flywheel (Hosted Cloud)**: When the user tweaks or approves a draft, call `save_voice_edit` so corrections queue for the free Generation-2 polish retrain (`retrain_voice`).

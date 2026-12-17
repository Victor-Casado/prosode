---
name: prosode
description: Give your coding agent a private Prosode V2 writing-style model (100% pure-user pre-RLHF Qwen3.5-9B-Base LoRA + Cloud Voice Playbook + NLI semantic fact reranking) so emails, Slack replies, PR reviews, essays, and social posts read like you wrote them with zero invented facts. Supports 1-command hosted MCP (https://prosode.dev/v1/mcp) or full local GPU self-hosting.
---

# Prosode V2 Agent Skill

Use this skill whenever the user wants you to draft or reply to human-facing messages (Slack messages to a PM, client updates, PR comments, cold email follow-ups, essays, or social posts) without AI slop tells, OR whenever the user wants to train or update a private writing-style model.

## Prosode V2 Two-Layer Architecture

Every Prosode V2 model pairs two complementary layers:
1. **Pure-User Pre-RLHF LoRA (`prosode_v2_pure_user`, Cadence Layer):** Trains on **100% pure-user samples (zero generic default-tone dilution)** + 30% shuffled bullet-order synthesis + adaptive step budget on `Qwen/Qwen3.5-9B-Base` (~45-60s GPU training; +0.86 blind voice authenticity, +0.80 structure, and 4x fewer slop tells vs. V1).
2. **Cloud Voice Playbook (Structure Layer):** Auto-distilled post anatomy, bullet-prep rules, verbatim structural exemplars, and persistent `custom_rules` (`get_voice_playbook`, `update_voice_playbook`, `GET`/`PATCH /v1/voices/:id/playbook`) that survive Generation-2+ retrains across Claude, Codex, Cursor, Gemini CLI, and API scripts.

## Step 0: Choose Hosted Cloud vs. Local GPU (Ask Once)

Before provisioning GPUs or installing Python packages, present the two paths clearly:

1. **Hosted Prosode Cloud (Fastest, zero GPU setup, 1st custom voice free + $1 credits)**
   - Connect directly over Streamable HTTP MCP with Browser OAuth 2.1 + PKCE (no API key copy-paste):
     - Claude Code: `claude mcp add --transport http prosode https://prosode.dev/v1/mcp`
     - Codex CLI: `codex mcp add prosode --url https://prosode.dev/v1/mcp`
     - Gemini CLI: `gemini extensions install https://github.com/jordan-gibbs/prosode`
     - Cursor: add `{"mcpServers":{"prosode":{"type":"http","url":"https://prosode.dev/v1/mcp"}}}`
   - GPU training takes ~45-60s (~2-3 min end-to-end with sandbox boot). Warm inference takes ~2-5 seconds. Additional voices are $10 flat; inference is $1.20/1M input and $4.50/1M output tokens.
   - Live skill doc: `https://prosode.dev/SKILL.md`

2. **Self-Hosted Open Source (MIT, Local or Cloud CUDA GPU, 24GB+ VRAM recommended)**
   - Install `engine/requirements.txt` and use `engine/prosode_cli.py` + `mcp/local_mcp_server.py`.
   - Zero vendor lock-in: runs pure pre-RLHF `Qwen/Qwen3.5-9B-Base` (ungated Apache 2.0) + `cross-encoder/nli-deberta-v3-small` / `mDeBERTa` locally with vLLM or PEFT fallback, and distills the V2 Voice Playbook directly into `prosode_meta.json`.

If the user has no local 24GB+ CUDA GPU ready, recommend **Hosted Prosode Cloud** first.

---

## Step 1: Onboard & Collect 30-200 Single-Format Samples Automatically

Before calling `train_voice`, ask 2-3 quick onboarding questions (channel/purpose, automated vs. manual workflow, recurring structure & hard taboos) so you can pass `interview_context` and `custom_rules` into training.

**Keep formats strictly separate per voice:** never mix 20-word X replies with standalone X announcement posts, or Reddit comments with long-form essays. Separate channels (`prosode_pm_slack`, `prosode_cold_email`, `prosode_x_replies`, `prosode_x_posts`, `prosode_essays`) produce dramatically sharper cadence.

Offer to gather 30-200 real samples automatically using your available tools (do not make the user copy-paste):
- **User's own writing**: Scan local markdown/notes/PR descriptions/commit notes, or use a connected browser tool (with the user already signed in; never bypass logins or CAPTCHAs) to read their own Sent folder in Gmail/Outlook/Instantly, Slack DMs/messages, LinkedIn posts, X replies/posts, or Substack drafts.
- **Admired public style**: Fetch 30-150 public articles from an engineering blog, newsletter, or changelog via RSS/sitemap/HTTP and strip nav/footer boilerplate.

Write collected samples to a JSONL file (`{"text": "..."}` per line) or pass as a string array.

Always dry-run the **Zero-Orphan Cleanroom** ONCE on the full candidate array before training:
- Hosted MCP: call `preview_cleanroom(samples=[...])`
- Local CLI: `python engine/prosode_cli.py clean samples.jsonl --out clean_samples.jsonl`

Aim for 30-150 surviving clean samples (minimum 20 clean samples enforced by API).

---

## Step 2: Train the Pure-User Voice LoRA + Voice Playbook

### Hosted MCP
1. Call `get_account_status` and `list_voices` first (read-only).
2. Call `train_voice(slug="prosode_pm_slack", context_type="general", voice_description="...", interview_context="...", custom_rules=[...], samples=[...])`.
3. Poll `get_voice_status(slug="prosode_pm_slack")` every 20-30s until `status === "ready"`.
   - For zero-downtime Gen-2+ retrains, `voice.status` stays `"ready"` for the live adapter; poll until `voice.generation === target_generation` or `latest_job.status === "ready"`.

### Local GPU
```bash
pip install -r engine/requirements.txt
python engine/prosode_cli.py train \
  --voice pm_slack \
  --samples samples.jsonl \
  --voice-desc "Direct engineer talking to PM on Slack, short paragraphs, zero corporate filler" \
  --interview-context "Internal product updates for engineering PMs. Lead with the blocker or shipping state. No corporate sign-offs." \
  --output ./adapters/pm_slack

# Inspect the auto-distilled V2 Voice Playbook
python engine/prosode_cli.py playbook --adapter ./adapters/pm_slack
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

## Step 4: Load Playbook + Apply the 5 Universal Pre-RLHF Agent Guardrails

When the user asks you to write a human-facing message:

1. **Load the Cloud Voice Playbook first:** Call `get_voice_playbook(model=<slug>)` (or `GET /v1/voices/:id/playbook`, or `python engine/prosode_cli.py playbook` locally) so you organize your facts in the author's exact post anatomy, custom rules, and recommended parameters.
2. **Follow the 5 Universal Pre-RLHF Agent Guardrails on every `draft_in_voice` call:**
   1. **Choppy 5-12 word telegraphic fragments in `notes`:** Never pass pre-written polished full sentences in `notes` (full sentences cause verbatim echoing). Use blunt factual fragments so the pre-RLHF LoRA owns sentence rhythm. (Use `source_text` only when doing explicit 1-to-1 translation of an existing draft.)
   2. **Explicit subject on every bullet:** Start or tag every bullet with an explicit actor (`I`, `you`, `they`, `@handle`, or exact company/person name) so a pre-RLHF base model never flips POV.
   3. **Define unfamiliar names/jargon in `glossary`:** Pre-RLHF base weights have no post-cutoff product knowledge. Pass `glossary={"Pangram": "an AI text detector", "Prosode": "a writing-style LoRA tool"}` so brand names are preserved cleanly and never misread as ordinary words.
   4. **Keep formats strictly separate per voice:** Match the voice's trained register (X replies separate from standalone X posts; Reddit comments separate from long essays; short emails separate from newsletters).
   5. **Pass `return_candidates: 2+` (4 for non-English) and inspect `faithfulness.issues` / `dropped_bullets` before showing the user:** If candidate #1 drops a bullet or has a minor issue, pick a clean alternate candidate or patch with `revise_in_voice` before presenting.
3. **NEVER rewrite Prosode's output with your own frontier LLM.**
   - Polishing sentences with Claude/GPT/Gemini re-injects RLHF token distributions and raises AI detector scores immediately.
   - Instead, call **`revise_in_voice`**:
     - Small 1-4 word fix: `mode="atomic"` with `replacements=[{"find": "...", "replace": "..."}]` ($0, instant at the edge).
     - Delete an unwanted sentence: `mode="delete_sentences"` with `delete_sentence_indices=[...]` or `delete_sentences=[...]` ($0, instant at the edge).
     - Re-roll one paragraph or span: `mode="reroll_span"` with `paragraph_index` (or `target_span`) and **`replacement_facts`** containing ONLY the positive facts that belong in that span. Never send chat instructions like "make it shorter" or "remove X" to a pre-RLHF base model.
     - Multi-paragraph factual change: `mode="reroll_full"` with updated `notes` / `source_text` / `replacement_facts`.
4. **Feedback flywheel & Living Playbook (Hosted Cloud):**
   - When the user tweaks or approves a draft, call `save_voice_edit(original_draft=..., edited_text=..., playbook_rule=...)` so text edits queue at 2x weight for the free Generation-2 polish retrain (`retrain_voice`) and lasting structural preferences save straight into the Cloud Voice Playbook.
   - Update structural rules directly anytime via `update_voice_playbook` (or `PATCH /v1/voices/:id/playbook`). Custom rules and `interview_context` survive Generation-2+ retrains automatically.

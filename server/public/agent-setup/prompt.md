# Prosode Agent Setup Instructions

Follow these steps to connect the user's workspace to **Prosode** (`https://prosode.dev`) over Streamable HTTP MCP with zero-key Browser OAuth 2.1, then guide them through training their first private writing-style model (first model is free, ~3 min train, includes `$1` starter credits and `1` free Gen-2 retrain).

## Step 1: Detect your own environment and register Prosode MCP

Do **not** ask the user to create or paste an API key. Prosode uses **Browser OAuth 2.1 (PKCE)** with RFC 7591 Dynamic Client Registration. Identify which agent/IDE you are running in and execute the matching setup:

- **Claude Code**: Run in shell:
  ```bash
  claude mcp add --transport http prosode https://prosode.dev/v1/mcp
  ```
- **Codex CLI**: Run in shell:
  ```bash
  codex mcp add prosode --url https://prosode.dev/v1/mcp
  ```
- **Cursor**: Add to `.cursor/mcp.json` (project) or `~/.cursor/mcp.json` (global):
  ```json
  {
    "mcpServers": {
      "prosode": {
        "url": "https://prosode.dev/v1/mcp"
      }
    }
  }
  ```
- **Antigravity / Windsurf / VS Code / Generic Streamable HTTP MCP client**: Add to the client's MCP config:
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
- **ChatGPT / Web MCP clients**: Point the user to add `https://prosode.dev/v1/mcp` as a custom MCP connector and approve OAuth in their browser.
- **Headless / CI / Scripts (no browser OAuth)**: Only if browser OAuth is impossible, ask the user to create a Bearer API key at `https://prosode.dev/app` (`PROSODE_API_KEY`) and send `Authorization: Bearer $PROSODE_API_KEY`.

Tell the user to approve the browser OAuth prompt once when the client connects (or restart/reload the client if required for the new MCP server to register).

## Step 2: Verify connection and read full playbook

Once the `prosode` MCP server is connected:
1. Call `get_account_status` and `list_voices`.
2. Read `https://prosode.dev/SKILL.md` (or the `prosode://collection-playbook` MCP resource) for complete tool schemas and drafting rules.

## Step 3: Collect single-register writing samples and train

Ask the user which **single writing register** they want to train first (for example: direct emails, Slack replies, X posts, PR reviews, technical essays, or launch notes).

Important quality rules:
- **Keep one register per model.** Do not mix emails, Reddit posts, and AI chat prompts into one voice. Dedicated single-register models lock in cadence much faster.
- **Aim for 40 to 150 real human-written samples (`5,000+` total words)**, minimum 20 samples. Never include AI-written drafts or chat prompts as training samples.
- Offer to gather samples automatically so the user does not copy-paste by hand:
  - **Option A (their own voice):** Gather from their sent emails, local markdown/blog files, GitHub PRs/issues, X/LinkedIn exports, or Slack exports.
  - **Option B (clone an admired public style):** Let the user paste a public blog, newsletter, or engineering changelog URL whose cadence they admire and extract 30 to 150 clean articles.
- Run `preview_cleanroom` first to verify clean sample count, then call `train_voice` and poll `get_voice_status` until `status === "ready"` (~3 minutes).

## Step 4: Draft, revise, and improve over time

- **Drafting (`draft_in_voice`):**
  - When drafting from scratch, pass **clear, unpolished factual bullet points** via `notes` (plain facts, no prose polish, keeping who-does-what explicit). This lets the voice LoRA compose in the writer's real cadence instead of mirroring AI sentence structure.
  - When translating existing text, pass the complete `source_text` containing every exact number, date, URL, name, and `@handle`.
  - Pass a `glossary` object for unfamiliar product names or acronyms so the pre-RLHF base model uses them accurately.
  - Never rewrite Prosode's output with your own chat LLM (doing so overwrites the human token distribution).
- **Revising (`revise_in_voice`):**
  - For small wording/fact fixes, use `mode: "atomic"` with `replacements`.
  - To re-roll a paragraph, use `paragraph_index` + positive `replacement_facts` (never editing instructions).
- **Continuous improvement (`save_voice_edit` + `retrain_voice`):**
  - Whenever the user tweaks a Prosode draft, call `save_voice_edit` with `original_draft` and exact `edited_text`.
  - Every voice includes **1 free Generation-2 polish retrain** (zero downtime, 2x weight on saved edits). Offer to run `retrain_voice` once 5 to 15 edits accumulate.

# Prosode (Gemini CLI Extension)

This extension connects Gemini CLI to **Prosode** (`https://prosode.dev/v1/mcp`) over Streamable HTTP MCP with Browser OAuth 2.1 (no manual API key required; first custom voice model + `$1` starter drafting credits are free).

## How to use Prosode tools
1. Call `get_account_status` and `list_voices` to check existing writing-style models.
2. To train a new channel-specific voice model, gather 40-150 clean human-written samples from a single register (such as sent emails, Slack replies, PR reviews, or blog posts), inspect them with `preview_cleanroom`, launch training via `train_voice`, and poll `get_voice_status` until `status === "ready"` (~3 minutes).
3. To draft human-facing prose in that voice, call `draft_in_voice` with clear, unpolished factual bullet points via `notes` (or a complete factual `source_text` for 1-to-1 translation) plus optional `glossary` and `context`.
4. To fix a factual slip or awkward paragraph, call `revise_in_voice` (`mode="atomic"` for exact substring patches, or `mode="reroll_span"` with positive `replacement_facts`).
5. Save user edits with `save_voice_edit` and trigger zero-downtime Generation 2+ retrains with `retrain_voice`.

Prosode never sends emails or posts externally; it only manages private writing-style models and returns draft text.

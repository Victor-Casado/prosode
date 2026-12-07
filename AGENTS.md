# AGENTS.md - Prosode Repository Guide for Autonomous Coding Agents

This repository contains the complete MIT-licensed **Prosode** voice LoRA stack:
- `engine/`: Pure pre-RLHF `Qwen/Qwen3.5-9B-Base` LoRA training (`daytona_train_job.py`), Zero-Orphan Cleanroom + `human_faithful_v3` prompt/candidate guards (`cleanroom.py`), multi-LoRA vLLM/PEFT + DeBERTa-v3 NLI reranking server (`daytona_infer_server.py`), and local CLI (`prosode_cli.py`).
- `mcp/`: Zero-dependency stdio MCP bridge (`local_mcp_server.py`) plus ready-made configs for Hosted Prosode Cloud (`https://prosode.dev/v1/mcp`).
- `server/`: Full Cloudflare Worker control plane + D1 SQLite migrations + R2 adapter storage + OAuth 2.1 Streamable HTTP MCP server + `/app` Studio UI.
- `benchmarks/`: Verified multi-detector evaluation results and the verbatim 274-word Pangram 4.1 essay (`clear_essay_pangram_4_1.txt`).

## First-Time Agent Flow

Read [`SKILL.md`](./SKILL.md) before taking action.

1. **If the user just wants a working private voice right now (recommended when no 24GB+ CUDA GPU is attached)**:
   - Connect them to Hosted Prosode Cloud MCP (`https://prosode.dev/v1/mcp`, Browser OAuth 2.1, 1st custom voice free + $1 credits):
     - Claude Code: `claude mcp add --transport http prosode https://prosode.dev/v1/mcp`
     - Codex CLI: `codex mcp add prosode --url https://prosode.dev/v1/mcp`
2. **If the user wants to self-host on their own GPU**:
   - Install dependencies: `pip install -r engine/requirements.txt`
   - Verify CPU tests pass: `pytest engine/test_backend.py -v`
   - Clean samples: `python engine/prosode_cli.py clean samples.jsonl`
   - Train LoRA: `python engine/prosode_cli.py train --voice my_voice --samples samples.jsonl --output ./adapters/my_voice`
   - Serve locally: `python engine/prosode_cli.py serve --port 8000`
   - Draft in voice: `python engine/prosode_cli.py draft --adapter ./adapters/my_voice --text "..."`
3. **If the user wants to self-host the full Cloudflare Worker SaaS / team control plane**:
   - Follow `server/SECRETS_CHECKLIST.md` starting from `server/wrangler.example.jsonc`.

## Engineering Invariants (Do Not Break)

1. **Pure Pre-RLHF Base Models Only**: Default `Qwen/Qwen3.5-9B-Base` (or `google/gemma-4-E4B`). Never swap to `-Instruct`, `-Chat`, or `-it` weights.
2. **1-to-1 Faithful Voice Translation**: Always write complete factual `source_text` first, then pass it to Prosode. Never rewrite Prosode outputs with an RLHF chat model; use `/revise` (`atomic`, `reroll_span`, or `reroll_full` with positive `replacement_facts`).
3. **Verification**: Run `pytest engine/test_backend.py -v` after editing anything in `engine/`.

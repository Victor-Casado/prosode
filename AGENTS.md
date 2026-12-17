# AGENTS.md - Prosode V2 Repository Guide for Autonomous Coding Agents

This repository contains the complete MIT-licensed **Prosode V2** writing-style LoRA stack:
- `engine/`: Pure-user pre-RLHF `Qwen/Qwen3.5-9B-Base` LoRA training with zero generic default-tone dilution, 30% shuffled bullet-order synthesis, adaptive step budget, and GPU Voice Playbook distillation (`daytona_train_job.py`), Zero-Orphan Cleanroom + `prosode_v2_pure_user` prompt/candidate guards (`cleanroom.py`), multi-LoRA vLLM/PEFT + NLI (`DeBERTa-v3` / `mDeBERTa`) reranking server (`daytona_infer_server.py`), local CLI (`prosode_cli.py`), and CPU unit test suites (`test_backend.py`, `test_v2_engine_local.py`).
- `mcp/`: Zero-dependency stdio MCP bridge (`local_mcp_server.py`) with local Voice Playbook lookup + ready-made configs for Hosted Prosode Cloud (`https://prosode.dev/v1/mcp`).
- `server/`: Full Cloudflare Worker control plane + D1 SQLite migrations + R2 adapter storage + OAuth 2.1 Streamable HTTP MCP server + `/app` Studio UI.
- `benchmarks/`: Verified multi-detector evaluation results and the verbatim 274-word Pangram 4.1 essay (`clear_essay_pangram_4_1.txt`).

## First-Time Agent Flow

Read [`SKILL.md`](./SKILL.md) before taking action.

1. **If the user just wants a working private voice right now (recommended when no 24GB+ CUDA GPU is attached)**:
   - Connect them to Hosted Prosode Cloud MCP (`https://prosode.dev/v1/mcp`, Browser OAuth 2.1, 1st custom voice free + $1 credits):
     - Claude Code: `claude mcp add --transport http prosode https://prosode.dev/v1/mcp`
     - Codex CLI: `codex mcp add prosode --url https://prosode.dev/v1/mcp`
     - Gemini CLI: `gemini extensions install https://github.com/jordan-gibbs/prosode`
   - Use Cloud Voice Playbooks (`get_voice_playbook`, `update_voice_playbook`, `GET`/`PATCH /v1/voices/:id/playbook`, `train_voice(interview_context, custom_rules)`, `save_voice_edit(playbook_rule)`).
2. **If the user wants to self-host on their own GPU**:
   - Install dependencies: `pip install -r engine/requirements.txt`
   - Verify CPU tests pass: `pytest engine/test_backend.py engine/test_v2_engine_local.py -v`
   - Clean samples: `python engine/prosode_cli.py clean samples.jsonl`
   - Train V2 pure-user LoRA + Playbook: `python engine/prosode_cli.py train --voice my_voice --samples samples.jsonl --output ./adapters/my_voice`
   - Inspect distilled Playbook: `python engine/prosode_cli.py playbook --adapter ./adapters/my_voice`
   - Serve locally: `python engine/prosode_cli.py serve --port 8000`
   - Draft in voice: `python engine/prosode_cli.py draft --adapter ./adapters/my_voice --notes "- I cut GPU spend 70%\n- Our cold boot is now 18s" --return-candidates 2`
3. **If the user wants to self-host the full Cloudflare Worker SaaS / team control plane**:
   - Follow `server/SECRETS_CHECKLIST.md` starting from `server/wrangler.example.jsonc`.

## Engineering Invariants (Do Not Break)

1. **Pure Pre-RLHF Base Models Only**: Default `Qwen/Qwen3.5-9B-Base` (or `google/gemma-4-E4B`). Never swap to `-Instruct`, `-Chat`, or `-it` weights.
2. **100% Pure-User Training (`prosode_v2_pure_user`)**: Keep zero generic default-tone dilution, 30% shuffled bullet-order synthesis, 2x `voice_edit` upsampling (never 4x double-counted), and adaptive step budgeting (~45-60s GPU training).
3. **5 Universal Pre-RLHF Agent Guardrails**:
   - Pass choppy 5-12 word telegraphic fragments in `notes` (never pre-written full sentences, which cause verbatim echoing).
   - Include an explicit subject (`I`, `you`, `they`, `@handle`, or exact name) on every bullet so POV never flips.
   - Define unfamiliar product/brand names or jargon in `glossary` (e.g. `{"Pangram": "an AI text detector"}`).
   - Keep formats strictly separate per voice (e.g., X replies separate from standalone X posts; Reddit comments separate from long essays).
   - Pass `return_candidates: 2+` (4 for non-English) and inspect `faithfulness.issues` / `dropped_bullets` before showing the user; revise via `/revise` (`atomic`, `delete_sentences`, `reroll_span` with positive `replacement_facts`), never by rewriting Prosode output with an RLHF chat model.
4. **Verification**: Run `pytest engine/test_backend.py engine/test_v2_engine_local.py -v` after editing anything in `engine/`.

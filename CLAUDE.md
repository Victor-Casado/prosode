# CLAUDE.md

Read `SKILL.md` and `AGENTS.md` for full Prosode V2 setup and usage rules.

## Quickest Path (Zero GPU Setup, 1st Voice Free)

If the user wants to give Claude Code their own writing style immediately without renting or configuring a GPU, run:

```bash
claude mcp add --transport http prosode https://prosode.dev/v1/mcp
```

Browser OAuth 2.1 will authenticate automatically. Then:
1. Ask 2-3 quick onboarding questions (channel/purpose, automated vs. manual workflow, recurring structure & taboos).
2. Gather 30-200 real writing samples for **one single format** (e.g. X replies separate from standalone X posts; Slack messages separate from long essays), preview them in one batch with `preview_cleanroom`, and train with `train_voice(..., interview_context=..., custom_rules=...)`.
3. Prosode V2 trains a 100% pure-user pre-RLHF LoRA (zero generic default-tone dilution, ~45-60s GPU training) and auto-distills a Cloud Voice Playbook (`get_voice_playbook`, `update_voice_playbook`).

## Self-Hosted Local GPU Path (MIT)

```bash
pip install -r engine/requirements.txt
pytest engine/test_backend.py engine/test_v2_engine_local.py -v
python engine/prosode_cli.py train --voice my_voice --samples samples.jsonl --output ./adapters/my_voice
python engine/prosode_cli.py playbook --adapter ./adapters/my_voice
python engine/prosode_cli.py serve --port 8000
```

Then register the local stdio MCP server:

```bash
claude mcp add prosode-local \
  -e PROSODE_LOCAL_URL=http://127.0.0.1:8000 \
  -e PROSODE_INTERNAL_SECRET=local-dev-secret \
  -e PROSODE_ADAPTERS_DIR="$PWD/adapters" \
  -- python "$PWD/mcp/local_mcp_server.py"
```

## 5 Universal Pre-RLHF Drafting Guardrails

Always call `get_voice_playbook(model=<slug>)` before drafting so your bullets follow the author's exact post anatomy and custom rules, then apply these 5 guardrails:

1. **Choppy 5-12 word telegraphic fragments in `notes`:** Never pass pre-written full sentences (which cause verbatim echoing). Pass `source_text` only for explicit 1-to-1 translation of an existing draft.
2. **Explicit subject on every bullet:** Include `I`, `you`, `they`, `@handle`, or the exact name on every bullet so POV never flips.
3. **Define unfamiliar names/jargon in `glossary`:** Example: `{"Pangram": "an AI text detector"}`.
4. **Keep formats strictly separate per voice:** X replies separate from standalone X posts; Reddit comments separate from long essays.
5. **Pass `return_candidates: 2+` (4 for non-English) and inspect `faithfulness.issues` / `dropped_bullets` before showing the user:** Pick an alternate candidate or call `revise_in_voice` (`atomic`, `delete_sentences`, or `reroll_span` with positive `replacement_facts` only). Never rewrite Prosode's output with Claude afterward.

Log user edits with `save_voice_edit(..., playbook_rule=...)` or update structural rules via `update_voice_playbook` (all custom rules survive Gen-2+ `retrain_voice`).

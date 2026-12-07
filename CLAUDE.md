# CLAUDE.md

Read `SKILL.md` and `AGENTS.md` for full setup and usage rules.

## Quickest Path (Zero GPU Setup, 1st Voice Free)

If the user wants to give Claude Code their own writing voice immediately without renting or configuring a GPU, run:

```bash
claude mcp add --transport http prosode https://prosode.dev/v1/mcp
```

Browser OAuth 2.1 will authenticate automatically. Then help the user gather 20-200 real writing samples for one channel (e.g. Slack messages to a PM, client emails, or X posts), preview them with `preview_cleanroom`, and train with `train_voice`.

## Self-Hosted Local GPU Path (MIT)

```bash
pip install -r engine/requirements.txt
pytest engine/test_backend.py -v
python engine/prosode_cli.py train --voice my_voice --samples samples.jsonl --output ./adapters/my_voice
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

## Critical Drafting Rule

1. Draft the complete, 100%-accurate `source_text` yourself first (every number, URL, ticket ID, and fact).
2. Call `draft_in_voice` to translate it into the user's fine-tuned voice LoRA.
3. Never rewrite Prosode's output with Claude afterward. For edits, call `revise_in_voice` (`atomic` replacements or `reroll_span` with positive `replacement_facts` only).

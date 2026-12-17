# Connecting Claude Code, Codex CLI, Gemini CLI, and Cursor to Prosode V2

## Option A: Hosted Prosode Cloud (Zero GPU Setup, 1st Voice Free)

No API key to copy. Browser OAuth 2.1 + PKCE handles sign-in automatically. Includes 100% pure-user V2 LoRA training (~45-60s GPU training) and Cloud Voice Playbooks (`get_voice_playbook`, `update_voice_playbook`, `GET`/`PATCH /v1/voices/:id/playbook`).

### Claude Code
```bash
claude mcp add --transport http prosode https://prosode.dev/v1/mcp
```

### Codex CLI
```bash
codex mcp add prosode --url https://prosode.dev/v1/mcp
codex mcp login prosode
```

### Gemini CLI
```bash
gemini extensions install https://github.com/jordan-gibbs/prosode
```

### Cursor (`.cursor/mcp.json`)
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

## Option B: Self-Hosted Local GPU (Stdio MCP)

1. Train a V2 pure-user LoRA + auto-distilled Playbook and start your local inference server:
```bash
python engine/prosode_cli.py train --voice my_style --samples samples.jsonl --output ./adapters/my_style
python engine/prosode_cli.py playbook --adapter ./adapters/my_style
export PROSODE_INTERNAL_SECRET="local-dev-secret"
python engine/prosode_cli.py serve --port 8000
```

2. Register the zero-dependency local stdio MCP bridge in Claude Code (exposes `list_local_voices`, `get_voice_playbook`, `preview_cleanroom`, `draft_in_voice`, and `revise_in_voice`):
```bash
claude mcp add prosode-local \
  -e PROSODE_LOCAL_URL=http://127.0.0.1:8000 \
  -e PROSODE_INTERNAL_SECRET=local-dev-secret \
  -e PROSODE_ADAPTERS_DIR="$PWD/adapters" \
  -- python "$PWD/mcp/local_mcp_server.py"
```

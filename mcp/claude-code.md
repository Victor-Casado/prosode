# Connecting Claude Code, Codex CLI, and Cursor to Prosode

## Option A: Hosted Prosode Cloud (Zero GPU Setup, 1st Voice Free)

No API key to copy. Browser OAuth 2.1 + PKCE handles sign-in automatically.

### Claude Code
```bash
claude mcp add --transport http prosode https://prosode.dev/v1/mcp
```

### Codex CLI
```bash
codex mcp add prosode --url https://prosode.dev/v1/mcp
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

1. Start your local Prosode inference server:
```bash
export PROSODE_INTERNAL_SECRET="local-dev-secret"
python engine/prosode_cli.py serve --port 8000
```

2. Register the zero-dependency local stdio MCP bridge in Claude Code:
```bash
claude mcp add prosode-local \
  -e PROSODE_LOCAL_URL=http://127.0.0.1:8000 \
  -e PROSODE_INTERNAL_SECRET=local-dev-secret \
  -e PROSODE_ADAPTERS_DIR="$PWD/adapters" \
  -- python "$PWD/mcp/local_mcp_server.py"
```

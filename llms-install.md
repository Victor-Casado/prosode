# Installing Prosode MCP in Cline

Prosode is a remote Streamable HTTP MCP server at `https://prosode.dev/v1/mcp` supporting Browser OAuth 2.1 (PKCE) with Dynamic Client Registration. No manual API key is required (first custom voice model and `$1` in starter drafting credits are free).

## Cline MCP Configuration

Add the following entry to your Cline MCP settings file (`cline_mcp_settings.json`):

```json
{
  "mcpServers": {
    "prosode": {
      "type": "streamableHttp",
      "url": "https://prosode.dev/v1/mcp"
    }
  }
}
```

## First-Time Connection
1. Save the configuration and reload MCP servers in Cline.
2. Approve the Browser OAuth 2.1 prompt in your browser (new accounts are created during OAuth with 1 free custom voice model and `$1` starter credits).
3. Verify the connection by calling `get_account_status` and `list_voices`.
4. Read `https://prosode.dev/SKILL.md` for full sample-collection, drafting, and revision workflows.

## Headless / API Key Fallback
If your environment cannot open a browser for OAuth, generate a Bearer key (`prs_live_...`) at `https://prosode.dev/app` and add:

```json
{
  "mcpServers": {
    "prosode": {
      "type": "streamableHttp",
      "url": "https://prosode.dev/v1/mcp",
      "headers": {
        "Authorization": "Bearer YOUR_PROSODE_API_KEY"
      }
    }
  }
}
```

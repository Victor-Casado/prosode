# Installing Prosode V2 MCP in Cline

Prosode V2 is a remote Streamable HTTP MCP server at `https://prosode.dev/v1/mcp` supporting Browser OAuth 2.1 (PKCE) with Dynamic Client Registration. No manual API key is required (first custom writing-style model and `$1` in starter drafting credits are free).

Each voice pairs a **100% pure-user pre-RLHF LoRA** (zero generic default-tone dilution, ~45-60s GPU training) with a **Cloud Voice Playbook** (`get_voice_playbook`, `update_voice_playbook`, `GET`/`PATCH /v1/voices/:id/playbook`) that survives Gen-2+ retrains.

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
4. Read `https://prosode.dev/SKILL.md` for full Prosode V2 onboarding (`train_voice(interview_context, custom_rules)`), Cloud Voice Playbook loading (`get_voice_playbook`), the 5 Pre-RLHF Agent Guardrails (choppy 5-12 word `notes`, explicit subject per bullet, `glossary` for unfamiliar names, one format per voice, `return_candidates: 2+` with `faithfulness.issues` inspection), and `revise_in_voice` (`atomic`/`delete_sentences`/`reroll_span`) workflows.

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

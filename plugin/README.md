# Prosode Plugin for Claude

With Prosode, you can connect Claude to your private fine-tuned writing-style model, trained on your past writing across channels like personal emails, Slack replies, PR reviews, newsletters, X posts, and essays.

## What this plugin includes

- **Remote MCP server** (`https://prosode.dev/v1/mcp`) with browser OAuth 2.1 sign-in (no API key setup required).
- **Prosode skill** (`skills/prosode/SKILL.md`) that guides Claude on checking workspace status, keeping one voice model per writing register, drafting from factual bullet points via `draft_in_voice`, applying surgical edits via `revise_in_voice`, and saving edits for Generation 2+ retraining.

## Workspace scope and deletions

Your workspace determines what Prosode tools can do: they can create and retrain voices in your workspace, save your edits, and use your data to train voice models. You can also permanently delete any custom voice models and their associated adapter weights inside your workspace (using the `delete_voice` tool). Prosode does not send emails, publish posts, process payments, or modify external accounts.

## Links

- Website: https://prosode.dev
- Documentation: https://prosode.dev/docs
- Support: https://prosode.dev/support
- Privacy policy: https://prosode.dev/privacy

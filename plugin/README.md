# Prosode V2 Plugin for Claude

With Prosode V2, you can connect Claude to your private two-layer writing-style model: a **100% pure-user pre-RLHF LoRA** (zero generic default-tone dilution, ~45-60s GPU training) paired with a **Cloud Voice Playbook** (auto-distilled post anatomy, verbatim exemplars, and persistent custom rules) across channels like personal emails, Slack replies, PR reviews, newsletters, X replies, X posts, and essays.

## What this plugin includes

- **Remote MCP server** (`https://prosode.dev/v1/mcp`) with browser OAuth 2.1 sign-in (no API key setup required).
- **Prosode V2 skill** (`skills/prosode/SKILL.md`) that guides Claude on onboarding (`train_voice(interview_context, custom_rules)`), keeping formats strictly separate per voice, loading Cloud Voice Playbooks (`get_voice_playbook`, `update_voice_playbook`), applying the 5 Pre-RLHF Agent Guardrails (choppy 5-12 word `notes`, explicit subjects, `glossary`, format separation, `return_candidates: 2+` with faithfulness inspection), surgical edits via `revise_in_voice` (`atomic`/`delete_sentences`/`reroll_span`), and saving edits + `playbook_rule` entries for Generation 2+ retraining.

## Workspace scope and deletions

Your workspace determines what Prosode tools can do: they can create and retrain voices in your workspace, read and update Cloud Voice Playbooks, save your edits, and use your data to train voice models. You can also permanently delete any custom voice models and their associated adapter weights inside your workspace (using the `delete_voice` tool). Prosode does not send emails, publish posts, process payments, or modify external accounts.

## Links

- Website: https://prosode.dev
- Documentation: https://prosode.dev/docs
- Support: https://prosode.dev/support
- Privacy policy: https://prosode.dev/privacy

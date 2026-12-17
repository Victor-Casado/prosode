# Prosode V2 (Gemini CLI Extension)

This extension connects Gemini CLI to **Prosode V2** (`https://prosode.dev/v1/mcp`) over Streamable HTTP MCP with Browser OAuth 2.1 (no manual API key required; first custom writing-style model + `$1` starter drafting credits are free).

Prosode V2 pairs two cloud layers per model: (1) a **100% pure-user pre-RLHF LoRA** (`prosode_v2_pure_user`, zero generic default-tone dilution, ~45-60s GPU training) for cadence, and (2) a **Cloud Voice Playbook** (`get_voice_playbook`, `update_voice_playbook`) storing auto-distilled post anatomy, verbatim exemplars, and persistent `custom_rules` that survive Gen-2+ retrains.

## How to use Prosode V2 tools

1. **Check workspace state:** Call `get_account_status` and `list_voices` to inspect existing writing-style models and compact `playbook_summary` metadata.
2. **Train one format per voice:** Ask 2-3 quick onboarding questions (channel, audience, recurring structure & taboos), gather 30-150 clean human-written samples from **one single format** (keep X replies separate from standalone X posts, and Reddit comments separate from long essays; minimum 20 clean samples), inspect them in one batch with `preview_cleanroom`, launch training via `train_voice(..., interview_context=..., custom_rules=...)`, and poll `get_voice_status` until `status === "ready"`.
3. **Load Playbook & draft with the 5 Pre-RLHF Guardrails:**
   - Call `get_voice_playbook(model=<slug>)` first so your facts follow the author's real post anatomy and custom rules.
   - Pass **choppy 5-12 word telegraphic fragments** in `notes` (never pre-written full sentences, which cause verbatim echoing), or a complete factual `source_text` for explicit 1-to-1 translation.
   - Include an **explicit subject** (`I`, `you`, `they`, `@handle`, or exact name) on every bullet so POV never flips.
   - Define unfamiliar product/brand names or jargon in **`glossary`** (e.g. `{"Pangram": "an AI text detector"}`).
   - Pass **`return_candidates: 2+`** (`4` for non-English) and inspect `faithfulness.issues` / `dropped_bullets` before showing the draft to the user.
4. **Revise without AI rewriting:** Call `revise_in_voice` (`mode="atomic"` for 1-4 word patches, `mode="delete_sentences"` to drop an unwanted sentence, or `mode="reroll_span"` with positive `replacement_facts` only). Never rewrite Prosode output with Gemini.
5. **Grow Cloud Memory:** Save user edits with `save_voice_edit(..., playbook_rule=...)` or update structural rules directly via `update_voice_playbook`, and trigger zero-downtime Generation 2+ retrains with `retrain_voice` (custom rules are preserved automatically; poll until `voice.generation === target_generation`).

Prosode never sends emails or posts externally; it only manages private writing-style models and returns draft text.

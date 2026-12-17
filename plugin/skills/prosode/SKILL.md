---
name: prosode
description: Use when the user asks to write, draft, reply to, or polish human-facing text (emails, Slack replies, PR reviews, X posts, newsletters, launch notes, or essays) in their real writing style, or to train/update a Prosode V2 voice model and Cloud Voice Playbook.
---

# Prosode V2 Writing-Style Skill

Prosode V2 pairs two layers per model: (1) a **100% pure-user pre-RLHF LoRA** (`prosode_v2_pure_user` on `Qwen/Qwen3.5-9B-Base`, **zero generic default-tone dilution**, 30% shuffled bullet-order synthesis, adaptive step budget, ~45-60s GPU training) and (2) a **Cloud Voice Playbook** (auto-distilled post anatomy, verbatim exemplars, and persistent `custom_rules` that survive Gen-2+ retrains).

## When to call Prosode

Reach for the Prosode MCP tools whenever:
- The user wants an email, Slack reply, customer response, PR comment, social post, or essay written in their own writing style instead of generic chat-model prose.
- The user wants to train a new single-format writing-style model, update its Cloud Voice Playbook, or retrain it from their edits.

Prosode only drafts and manages writing-style models and playbooks inside the user's workspace. It never sends emails or publishes posts externally.

## Recommended V2 Workflow

1. **Check workspace state first:** Call `get_account_status` and `list_voices` (read-only) to inspect existing ready models, `playbook_summary`, and free-voice availability.
2. **Onboard & keep formats strictly separate per voice:** Before calling `train_voice`, ask 2-3 quick setup questions (channel/purpose, automated vs. manual workflow, recurring structure & hard taboos). Never mix 20-word X replies with standalone X posts, or Reddit comments with long essays. Aim for 30 to 150 real human-written samples (minimum 20 clean samples) from a single format. Run `preview_cleanroom` once, then `train_voice(..., interview_context=..., custom_rules=...)`, and poll `get_voice_status` every 20-30s until `status === "ready"`.
3. **Load Cloud Voice Playbook & draft with the 5 Universal Pre-RLHF Guardrails:**
   - Call `get_voice_playbook(model=<slug>)` before drafting so your bullets follow the author's exact post anatomy, custom rules, and recommended parameters.
   - **Choppy 5-12 word telegraphic fragments in `notes`:** Never pass pre-written polished full sentences (which cause verbatim echoing). Pass `source_text` only for explicit 1-to-1 translation of an existing draft.
   - **Explicit subject on every bullet:** Name `I`, `you`, `they`, `@handle`, or the exact person/company on every bullet so POV never flips.
   - **Define unfamiliar names/jargon in `glossary`:** Example: `{"Pangram": "an AI text detector"}`.
   - **Pass `return_candidates: 2+` (4 for non-English) and inspect `faithfulness.issues` / `dropped_bullets` before showing the user:** If candidate #1 drops a bullet or drifts, pick a clean alternate candidate or patch with `revise_in_voice`.
   - If the response returns `warming: true`, retry every 15 seconds until the inference engine finishes cold start (~60-150s cold; ~2-5s warm).
4. **Targeted edits with `revise_in_voice` (zero AI rewriting):**
   - For 1-4 word factual/pronoun/punctuation fixes: `revise_in_voice(mode="atomic", replacements=[{find, replace}])` ($0, instant).
   - To remove an unwanted sentence: `revise_in_voice(mode="delete_sentences", delete_sentence_indices=[...])` or `delete_sentences=[...]` ($0, instant).
   - For paragraph-level fixes: `revise_in_voice(mode="reroll_span", paragraph_index=..., replacement_facts=...)` with positive factual bullets only (never chat instructions like "make it shorter").
   - Never rewrite Prosode output with a chat LLM, which overwrites the pre-RLHF token distribution.
5. **Save edits & Playbook rules for Gen-2+ retraining:** Whenever the user edits or approves a draft, call `save_voice_edit(..., playbook_rule=...)` or update structural rules directly via `update_voice_playbook` (`PATCH /v1/voices/:id/playbook`). Saved edits get 2x weight and custom rules survive zero-downtime `retrain_voice` (1 free Generation-2 polish retrain per voice; poll until `voice.generation === target_generation`).

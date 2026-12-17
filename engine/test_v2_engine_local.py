#!/usr/bin/env python3
"""Fast local verification tests for Prosode V2 GPU Engine & Cloud Voice Playbook Distiller."""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import cleanroom  # noqa: E402
import daytona_infer_server  # noqa: E402
import daytona_train_job  # noqa: E402


def test_shuffle_note_bullets_preserves_anchors_and_changes_order() -> None:
    notes = "\n".join([
        "- Qwen3.5-9B-Base trained on 88 real posts",
        "- spend dropped from $1.4M to $410k in 9 weeks",
        "- latency fell 35% after moving to Daytona H200",
        "- link https://prosode.dev/v2 and ping @jordan_g",
    ])
    rng = random.Random(42)
    shuffled = cleanroom.shuffle_note_bullets(notes, rng)
    assert shuffled != notes, "Expected >=3 bullets to change order"
    assert sorted(shuffled.splitlines()) == sorted(notes.splitlines()), "Exact bullet text must be preserved"
    for anchor in ("Qwen3.5-9B-Base", "88", "$1.4M", "$410k", "35%", "https://prosode.dev/v2", "@jordan_g"):
        assert anchor in shuffled, f"Missing anchor after shuffle: {anchor}"

    # Deterministic given same seed
    assert cleanroom.shuffle_note_bullets(notes, random.Random(42)) == shuffled

    # < 3 bullets must remain untouched
    two_bullets = "- first fact $50\n- second fact https://example.com"
    assert cleanroom.shuffle_note_bullets(two_bullets, random.Random(7)) == two_bullets


def test_clean_corpus_preserves_voice_edit_bypass_and_metadata() -> None:
    raw = [
        {
            "id": "edt_001",
            "source": "voice_edit",
            "verdict": "edited",
            "edit_note": "Never start with throat-clearing; lead with the exact latency number.",
            "text": '"Porch Screen" starts with dry guitar and 18ms punchy transients — never muddy.',
        },
        {
            "id": "post_001",
            "format": "x_post",
            "text": "Moving our inference queue to cold-on-demand GPUs dropped idle spend from $920 to $0 in one afternoon.",
        },
    ]
    report = cleanroom.clean_corpus(raw)
    assert report["kept_count"] == 2
    edit_rec = next(s for s in report["samples"] if s["id"] == "edt_001")
    assert edit_rec["source"] == "voice_edit"
    assert edit_rec["edit_note"] == "Never start with throat-clearing; lead with the exact latency number."
    assert edit_rec["verdict"] == "edited"
    assert "—" not in edit_rec["text"]


def test_adaptive_epoch_step_budget_across_corpus_sizes() -> None:
    for n in (20, 35, 50, 60, 88, 110, 150, 220):
        samples = [
            {
                "id": f"s_{i:03d}",
                "format": "x_post",
                "words": 45 + (i % 30),
                "text": f"Sample {i} explains how cold GPU routing cut costs by {10 + (i % 40)}% on build {i}.",
            }
            for i in range(n)
        ]
        notes = [
            f"- sample {i} cold GPU routing\n- cost cut {10 + (i % 40)}%\n- build {i} shipped fast\n- zero idle spend"
            for i in range(n)
        ]
        pool = daytona_train_job.build_v2_sft_pool(
            samples,
            notes,
            voice_desc="Direct founder X voice",
            default_fmt="x_post",
            seed=2026,
            pre2022=[],
            explicit_epochs=None,
        )
        sched = pool["schedule"]
        assert sched["pool_repeat"] == 1, f"NEVER duplicate base samples >1x (n={n} got repeat={sched['pool_repeat']})"
        expected_epochs = 3 if n < 110 else 2
        expected_eff_bsz = 4 if n < 60 else 8
        expected_lr = 4.5e-5 if n < 55 else (6.5e-5 if n < 60 else (7.5e-5 if n < 110 else 9.0e-5))
        expected_r = 16 if n < 60 else 32
        assert sched["epochs"] == expected_epochs, f"n={n}: expected epochs={expected_epochs}, got {sched['epochs']}"
        assert sched["eff_bsz"] == expected_eff_bsz, f"n={n}: expected eff_bsz={expected_eff_bsz}, got {sched['eff_bsz']}"
        assert abs(sched["learning_rate"] - expected_lr) < 1e-9, f"n={n}: expected lr={expected_lr}, got {sched['learning_rate']}"
        assert sched["lora_r"] == expected_r, f"n={n}: expected lora_r={expected_r}, got {sched['lora_r']}"
        assert len(pool["sft_examples"]) == pool["base_pool_size"]
        assert pool["shuffled_pairs"] == int(round(n * 0.30)), f"n={n} shuffled_pairs={pool['shuffled_pairs']}"
        print(
            f"  [schedule n={n:3d}] base_pool={pool['base_pool_size']:3d} shuffled={pool['shuffled_pairs']:2d} "
            f"repeat={sched['pool_repeat']} eff_bsz={sched['eff_bsz']:2d} epochs={sched['epochs']} "
            f"lr={sched['learning_rate']:.1e} total_steps={sched['total_steps']}"
        )


def test_voice_edit_2x_weighting_and_no_4x_double_count() -> None:
    # Case 1: Single voice_edit item -> gets 2x
    samples_single = [
        {"id": "s_1", "words": 20, "text": "Normal post one about latency budgets and fast cold starts."},
        {"id": "edt_abc", "source": "voice_edit", "words": 20, "text": "Edited post one about sharp openers and concrete numbers."},
    ]
    notes_single = ["- normal post one\n- fast cold starts", "- edited post one\n- concrete numbers"]
    pool_single = daytona_train_job.build_v2_sft_pool(
        samples_single, notes_single, voice_desc="Test", shuffle_ratio=0.0, explicit_epochs=2
    )
    assert pool_single["base_pool_size"] == 3  # 1 normal + 2x voice_edit

    # Case 2: Already pre-weighted _w1/_w2 from Worker retrainVoice -> stays 2x (NOT 4x!)
    samples_preweighted = [
        {"id": "s_1", "words": 20, "text": "Normal post one about latency budgets and fast cold starts."},
        {"id": "edt_abc_w1", "source": "voice_edit", "words": 20, "text": "Edited post one about sharp openers and concrete numbers."},
        {"id": "edt_abc_w2", "source": "voice_edit", "words": 20, "text": "Edited post one about sharp openers and concrete numbers."},
    ]
    notes_pre = ["- normal post one\n- fast cold starts", "- edited post one\n- concrete numbers", "- edited post one\n- concrete numbers"]
    pool_pre = daytona_train_job.build_v2_sft_pool(
        samples_preweighted, notes_pre, voice_desc="Test", shuffle_ratio=0.0, explicit_epochs=2
    )
    assert pool_pre["base_pool_size"] == 3  # 1 normal + 2 total voice_edit copies


def test_playbook_sanitizer_real_excerpts_fallback_and_js_parity() -> None:
    en_samples = [
        {
            "id": f"p_{i}",
            "words": 20 + i * 6,
            "text": (
                f"I cut my fine-tuning runtime from {4 + i} minutes to 78 seconds by removing 400 wire-news passages. "
                f"Pure user data keeps my sentence cadence sharp without diluting opening hooks on build {i}."
            ),
        }
        for i in range(12)
    ]
    en_samples.append({
        "id": "edt_99",
        "source": "voice_edit",
        "edit_note": "Never use generic greetings; open straight with the metric.",
        "words": 26,
        "text": "I dropped pre-2022 news mixing completely and saw instant rhythm recovery across all 12 benchmark prompts.",
    })

    # 1. LLM output with a FABRICATED excerpt + a valid sample_index -> sanitizer must ground BOTH to real corpus text!
    fake_llm_json = """```json
    {
      "version": "v2",
      "channel": "x_post",
      "purpose": "Punchy builder posts sharing concrete ML engineering metrics and shipping tradeoffs.",
      "anatomy": [
        {"beat": "Metric Hook", "goal": "Open with the exact runtime or cost delta.", "typical_length": "1 sentence"},
        {"beat": "Mechanism", "goal": "Name the exact architectural change that caused it.", "typical_length": "1-2 sentences"}
      ],
      "bullet_prep_rules": [
        "Lead with the before/after number before naming the mechanism.",
        "Keep bullets telegraphic and include exact model/hardware names."
      ],
      "signature_moves": ["Opens in first person with measured deltas."],
      "taboos": ["Never open with generic SaaS hype or throat-clearing."],
      "exemplars": [
        {"sample_index": 2, "label": "Short Metric Drop", "beat_breakdown": "Metric Hook -> Mechanism"},
        {"label": "Hallucinated Quote Test", "beat_breakdown": "Hook -> Proof", "excerpt": "THIS QUOTE WAS TOTALLY FABRICATED BY THE MODEL AND DOES NOT EXIST IN CORPUS."}
      ],
      "recommended_params": {
        "mode": "notes",
        "format": "x_post",
        "target_words_min": 999,
        "target_words_max": 5,
        "person": "we",
        "return_candidates": 4,
        "temperature": 0.85
      }
    }
    ```"""

    pb, used_llm = daytona_train_job.sanitize_distilled_playbook(
        fake_llm_json,
        en_samples,
        voice_id="founder_x",
        voice_desc="Direct founder X posts on ML infra",
        context_type="x_post",
        interview_context={"audience": "AI engineers", "avoid": ["em-dashes", "SaaS fluff"]},
    )
    assert used_llm is True
    assert pb["version"] == "v2"
    assert pb["channel"] == "x_post"
    assert pb["recommended_params"]["return_candidates"] == 2  # English voice -> 2
    assert pb["recommended_params"]["person"] == "I"  # Dominant corpus pronoun overrides hallucinated "we"
    assert pb["recommended_params"]["target_words_min"] < pb["recommended_params"]["target_words_max"]
    assert pb["recommended_params"]["target_words_max"] < 200  # Calibrated to corpus p20-p85, NOT LLM's 999/5!

    real_corpus_blob = "\n".join(s["text"] for s in en_samples)
    for ex in pb["exemplars"]:
        assert "FABRICATED" not in ex["excerpt"]
        assert len(ex["excerpt"]) <= 280
        prefix = ex["excerpt"].rstrip("…")[:60]
        assert prefix in real_corpus_blob, f"Exemplar excerpt not grounded in real corpus: {ex['excerpt']}"

    md = daytona_train_job.render_playbook_markdown(pb, voice_id="founder_x", generation=2)
    for heading in (
        "# Voice Playbook: founder_x",
        "## How to Structure Notes",
        "## Post Anatomy",
        "## Signature Moves & Taboos",
        "## Structural Exemplars",
        "## Recommended draft_in_voice Params",
        "## Custom Rules",
    ):
        assert heading in md, f"Missing markdown section: {heading}"

    # 2. Invalid/garbage LLM output -> deterministic statistical fallback works without error
    pb_fb, used_llm_fb = daytona_train_job.sanitize_distilled_playbook(
        "not valid json at all {{{",
        en_samples,
        voice_id="founder_x",
        voice_desc="Direct founder X posts on ML infra",
        context_type="x_post",
    )
    assert used_llm_fb is False
    assert pb_fb["version"] == "v2"
    assert len(pb_fb["exemplars"]) >= 1
    assert pb_fb["recommended_params"]["return_candidates"] == 2

    # 3. Non-English corpus -> return_candidates MUST default to 4
    fr_samples = [
        {
            "id": f"fr_{i}",
            "words": 35,
            "text": (
                f"Nous avons réduit la latence de nos serveurs GPU de 42% cette semaine avec une nouvelle "
                f"architecture légère et sans aucun compromis sur la qualité rédactionnelle numéro {i}."
            ),
        }
        for i in range(10)
    ]
    pb_fr = daytona_train_job.build_fallback_playbook(
        fr_samples, voice_id="paris_tech", voice_desc="French tech newsletter", context_type="article"
    )
    assert pb_fr["recommended_params"]["return_candidates"] == 4

    # 4. Cross-verify directly against Worker playbook.js (when present in repo)
    js_playbook_rel = None
    for candidate_rel in ("server/src/playbook.js", "prosode-site/src/playbook.js"):
        if (REPO_ROOT / candidate_rel).is_file():
            js_playbook_rel = f"./{candidate_rel}"
            break
    if js_playbook_rel is not None:
        node_script = f"""
    import {{ normalizePlaybook, mergeDistilledPlaybook }} from '{js_playbook_rel}';
    const raw = JSON.parse(process.env.TEST_PLAYBOOK_JSON);
    const md = process.env.TEST_PLAYBOOK_MD;
    const norm = normalizePlaybook(raw, {{ slug: 'founder_x', context_type: 'x_post' }});
    const merged = mergeDistilledPlaybook(
      {{ custom_rules: ['Always keep opening line under 14 words.'], interview_context: {{ audience: 'AI engineers' }} }},
      raw,
      {{ voice: {{ slug: 'founder_x', generation: 2, context_type: 'x_post' }}, distilledMarkdown: md }}
    );
    if (norm.version !== 'v2' || norm.channel !== 'x_post') process.exit(2);
    if (merged.playbook.custom_rules.length !== 1) process.exit(3);
    if (!merged.playbook_markdown.includes('Always keep opening line under 14 words.')) process.exit(4);
    if (merged.playbook.exemplars.length < 1) process.exit(5);
    console.log(JSON.stringify({{ ok: true, channel: merged.playbook.channel, beats: merged.playbook.anatomy.length, rules: merged.playbook.custom_rules.length }}));
    """
        env = dict(os.environ)
        env["TEST_PLAYBOOK_JSON"] = json.dumps(pb)
        env["TEST_PLAYBOOK_MD"] = md
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", node_script],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        js_out = json.loads(proc.stdout.strip())
        assert js_out["ok"] is True
        print(f"  [js-parity] verified against {js_playbook_rel}: {js_out}")
    else:
        print("  [js-parity] skipped (playbook.js not present in this checkout)")


def test_infer_server_routes_v2_identically_to_v3() -> None:
    src = (
        "Moving 8 workloads onto Daytona H200 cut annual spend from $1.4M to $410k in 9 weeks "
        "with 35% lower latency. Details at https://prosode.dev/v2 or ping @ops_lead."
    )
    res_v2 = daytona_infer_server._resolve_prompt_and_mode(
        recipe_version=cleanroom.PROSODE_V2_RECIPE,
        mode="auto",
        source_text=src,
        facts=None,
        prompt=None,
        voice_description="Direct founder voice",
        target_words=None,
        fmt="memo",
        context=None,
    )
    res_v3 = daytona_infer_server._resolve_prompt_and_mode(
        recipe_version=cleanroom.HUMAN_FAITHFUL_V3_RECIPE,
        mode="auto",
        source_text=src,
        facts=None,
        prompt=None,
        voice_description="Direct founder voice",
        target_words=None,
        fmt="memo",
        context=None,
    )
    assert res_v2 == res_v3, "PROSODE_V2_RECIPE must route identically to HUMAN_FAITHFUL_V3_RECIPE"
    assert res_v2[1] == "human_faithful_v3"
    assert "Source draft:" not in res_v2[0]

    # Backwards compatibility: V2 translator still routes cleanly
    res_trans = daytona_infer_server._resolve_prompt_and_mode(
        is_v2_translator=True,
        recipe_version=cleanroom.V2_TRANSLATOR_RECIPE,
        mode="auto",
        source_text=src,
        facts=None,
        prompt=None,
        voice_description="Direct founder voice",
        target_words=None,
        fmt="memo",
        context=None,
    )
    assert res_trans[1] == "translate"
    assert "Source draft:" in res_trans[0]


def test_load_job_reads_interview_context_env() -> None:
    import argparse

    old_val = os.environ.get("PROSODE_INTERVIEW_CONTEXT")
    try:
        os.environ["PROSODE_INTERVIEW_CONTEXT"] = json.dumps({"audience": "CTOs", "tone": "blunt"})
        ns = argparse.Namespace(job_file=None, job_json=None)
        job = daytona_train_job.load_job_from_env_or_args(ns)
        assert job["interview_context"] == {"audience": "CTOs", "tone": "blunt"}
    finally:
        if old_val is None:
            os.environ.pop("PROSODE_INTERVIEW_CONTEXT", None)
        else:
            os.environ["PROSODE_INTERVIEW_CONTEXT"] = old_val


def test_fix2_cjk_script_preservation_guard() -> None:
    ja_src = (
        "- EdgeKV は東京と大阪のリージョンで 12ms 未満のレイテンシを達成した。\n"
        "- 月額料金は 19 ドルから始まり、最大 500 万リクエストまで対応する。"
    )
    en_cand = "EdgeKV achieved under 12ms latency in Tokyo and Osaka regions. Monthly pricing starts at $19 for up to 5 million requests."
    ja_cand = "EdgeKVは東京と大阪のリージョンで12ms未満のレイテンシを達成しました。月額料金は19ドルから始まり、最大500万リクエストまで対応します。"

    # 1. CJK candidate must always beat English translation candidate
    sel = cleanroom.select_best_translation_candidate(
        [en_cand, ja_cand],
        source_text=ja_src,
        strict=True,
    )
    assert sel["text"] == ja_cand, f"Expected Japanese candidate to win, got: {sel['text']}"
    assert "language_mismatch" not in (sel["faithfulness"].get("issues") or [])

    # 2. If only English translation exists, language_mismatch must be flagged and strict_passed MUST be False
    sel_en = cleanroom.select_best_translation_candidate(
        [en_cand],
        source_text=ja_src,
        strict=True,
    )
    assert "language_mismatch" in (sel_en["faithfulness"].get("issues") or [])
    assert "language_mismatch" in (sel_en["guards"].get("violations") or [])
    _, fa_strict, _ = cleanroom.apply_strict_postprocess(
        text=sel_en["text"],
        faithfulness=sel_en["faithfulness"],
        guards=sel_en["guards"],
        source_text=ja_src,
    )
    assert fa_strict["strict_passed"] is False, "strict_passed must be False on language_mismatch"

    # 3. Hallucinated tokens must also force strict_passed=False
    en_src = "- EdgeKV starts at $19/mo for 5 million requests."
    halluc_cand = "EdgeKV starts at $19/mo for 5 million requests and also supports $99 enterprise plans."
    sel_h = cleanroom.select_best_translation_candidate([halluc_cand], source_text=en_src, strict=True)
    _, fa_h, _ = cleanroom.apply_strict_postprocess(
        text=sel_h["text"],
        faithfulness=sel_h["faithfulness"],
        guards=sel_h["guards"],
        source_text=en_src,
    )
    assert fa_h["strict_passed"] is False, "strict_passed must be False when hallucinated_tokens present"

    # 4. Prompt builder appends script reminder for CJK input
    built, _, _, _, _ = daytona_infer_server._resolve_prompt_and_mode(
        recipe_version=cleanroom.PROSODE_V2_RECIPE,
        mode="auto",
        source_text=ja_src,
        facts=None,
        prompt=None,
        voice_description="Direct founder voice",
        target_words=None,
        fmt="x_post",
        context=None,
    )
    assert "(write in the same language as Notes)" in built


def test_fix3_verbatim_source_nli_bypass() -> None:
    src = (
        "- EdgeKV deploys globally across 300+ edge locations with sub-15ms reads.\n"
        "- Pricing starts at $19 per month for up to 5 million requests.\n"
        "- Zero cold starts and automatic failover included."
    )
    assert daytona_infer_server._is_exact_verbatim_source_match(
        "Pricing starts at $19 per month for up to 5 million requests.",
        src,
    ) is True
    assert daytona_infer_server._is_exact_verbatim_source_match(
        "  pricing starts at $19 per month for up to 5 million requests  ",
        src,
    ) is True
    # Safety check: never bypass when source negates the clause
    neg_src = "- Pricing does not start at $19 per month for up to 5 million requests."
    assert daytona_infer_server._is_exact_verbatim_source_match(
        "start at $19 per month for up to 5 million requests.",
        neg_src,
    ) is False


def test_fix4_dropped_bullet_outranks_over_max_chars() -> None:
    src = (
        "- Shipped Prosode V2 in 14 days: hit $1,840 MRR (+38% MoM) with $0 ad spend.\n"
        "- Switched inference to Daytona cold-on-demand L40S GPUs so idle burn stays $0/hr.\n"
        "- Zero wire-news mixing cut training time to 75 seconds on H200.\n"
        "- Full changelog live at https://prosode.dev/changelog"
    )
    # 317 chars (>280 x_post soft cap), 100% faithful across ALL 4 bullets
    complete_317 = (
        "Shipped Prosode V2 in 14 days and hit $1,840 MRR (+38% MoM) on $0 ad spend. "
        "We moved inference to Daytona cold-on-demand L40S GPUs so idle burn stays at $0/hr, "
        "and dropping wire-news mixing cut training to 75 seconds on H200. "
        "Read the full changelog live at https://prosode.dev/changelog"
    )
    # 215 chars (<280), dropped Bullet 0 ($1,840 MRR, +38% MoM, $0 ad spend)
    dropped_215 = (
        "We moved inference to Daytona cold-on-demand L40S GPUs so idle burn stays $0/hr. "
        "Dropping wire-news mixing cut training to 75 seconds on H200. "
        "Full changelog at https://prosode.dev/changelog"
    )
    assert len(complete_317) > 280
    assert len(dropped_215) < 280
    for is_strict in (False, True):
        sel = cleanroom.select_best_translation_candidate(
            [dropped_215, complete_317],
            source_text=src,
            fmt="x_post",
            strict=is_strict,
        )
        assert "$1,840" in sel["text"], f"strict={is_strict}: dropped-bullet candidate beat complete candidate: {sel['text']}"
        assert not (sel["faithfulness"].get("dropped_bullets") or [])


def test_fix5_unconditional_max_words_enforcement() -> None:
    src = (
        "- EdgeKV deploys globally across 300+ edge locations.\n"
        "- Reads stay under 15ms p99 worldwide.\n"
        "- Pricing starts at $19 per month for up to 5 million requests."
    )
    draft_49w = (
        "EdgeKV deploys globally across 300+ edge locations so your application always reads from a nearby node without round-trip delays. "
        "Reads stay under 15ms p99 worldwide even under peak burst traffic across continents. "
        "Pricing starts at $19 per month for up to 5 million requests with simple predictable billing."
    )
    assert cleanroom.effective_word_count(draft_49w) > 45
    fa0 = cleanroom._faithfulness_summary(cleanroom.audit_faithfulness_1to1(src, draft_49w))
    trimmed, fa1, guards1 = cleanroom.enforce_max_words_budget(
        text=draft_49w,
        faithfulness=fa0,
        guards={"violations": ["over_max_words"]},
        source_text=src,
        max_words=45,
    )
    wc = cleanroom.effective_word_count(trimmed)
    assert wc <= 45, f"Expected <= 45 words after enforce_max_words_budget, got {wc}: {trimmed}"
    assert "over_max_words" not in (guards1.get("violations") or [])
    assert guards1.get("max_words_trimmed") is True


def test_fix6_playbook_distiller_polish() -> None:
    # Corpus has NO recurring CTAs, includes 1-sentence question sample + 1 voice_edit with unique quoted phrase
    samples = [
        {"id": f"s_{i}", "words": 28, "text": f"Cold GPU routing cut idle spend by {20 + i}% on build {i}. The architecture keeps memory flat."}
        for i in range(8)
    ]
    samples.append({"id": "s_q", "words": 10, "text": "Have you ever fine-tuned an LLM on your own posts?"})
    samples.append({
        "id": "edt_unique",
        "source": "voice_edit",
        "edit_note": "Keep it blunt.",
        "words": 14,
        "text": 'That "velvet sledgehammer" phrasing fits this single draft much better than corporate fluff.',
    })
    noisy_llm_json = {
        "version": "v2",
        "channel": "x_post",
        "purpose": "Direct technical builder posts.",
        "anatomy": [
            {"beat": "Call to Action", "goal": "Ask readers to subscribe.", "typical_length": "1 line"},
            {"beat": "Metric Hook", "goal": "Open with exact cost delta.", "typical_length": "1 sentence"},
            {"beat": "Takeaway", "goal": "Close with architectural impact.", "typical_length": "1 sentence"},
            {"beat": "Mechanism", "goal": "Explain the routing change.", "typical_length": "1 sentence"},
        ],
        "bullet_prep_rules": [
            "Avoid passive voice.",
            "Lead with the measured percentage before naming the mechanism.",
        ],
        "signature_moves": [
            "Use active voice.",
            'Uses the phrase "velvet sledgehammer" to describe blunt edits.',
            "Opens with concrete percentage deltas.",
        ],
        "taboos": [
            "Avoid passive voice in sentences.",
            "Never use passive voice or vague framing.",
            "Never pad openings with corporate throat-clearing.",
        ],
        "exemplars": [
            {
                "sample_index": 1,
                "label": "Short Question",
                "beat_breakdown": "Metric Hook -> Mechanism -> Call to Action -> Takeaway",
                "excerpt": "Have you ever fine-tuned an LLM on your own posts?",
            }
        ],
        "recommended_params": {"mode": "notes", "format": "x_post", "person": "I", "temperature": 0.84},
    }
    pb, used_llm = daytona_train_job.sanitize_distilled_playbook(
        noisy_llm_json,
        samples,
        voice_id="builder_x",
        context_type="x_post",
    )
    assert used_llm is True
    beat_names = [b["beat"] for b in pb["anatomy"]]
    assert not any("call to action" in b.lower() for b in beat_names), f"Unsupported CTA beat leaked: {beat_names}"
    assert beat_names[0] == "Metric Hook" and beat_names[-1] == "Takeaway", f"Bad narrative order: {beat_names}"
    assert not any("passive voice" in r.lower() for r in pb["bullet_prep_rules"])
    assert not any("passive voice" in t.lower() for t in pb["taboos"])
    assert not any("active voice" in m.lower() for m in pb["signature_moves"])
    assert not any("velvet sledgehammer" in m.lower() for m in pb["signature_moves"]), (
        f"Single voice_edit quote leaked into signature_moves: {pb['signature_moves']}"
    )
    q_ex = next(ex for ex in pb["exemplars"] if "fine-tuned" in ex["excerpt"])
    assert "->" not in q_ex["beat_breakdown"], f"1-sentence question got multi-beat chain: {q_ex['beat_breakdown']}"


def main() -> None:
    tests = [
        test_shuffle_note_bullets_preserves_anchors_and_changes_order,
        test_clean_corpus_preserves_voice_edit_bypass_and_metadata,
        test_adaptive_epoch_step_budget_across_corpus_sizes,
        test_voice_edit_2x_weighting_and_no_4x_double_count,
        test_playbook_sanitizer_real_excerpts_fallback_and_js_parity,
        test_infer_server_routes_v2_identically_to_v3,
        test_load_job_reads_interview_context_env,
        test_fix2_cjk_script_preservation_guard,
        test_fix3_verbatim_source_nli_bypass,
        test_fix4_dropped_bullet_outranks_over_max_chars,
        test_fix5_unconditional_max_words_enforcement,
        test_fix6_playbook_distiller_polish,
    ]
    for fn in tests:
        print(f"RUN {fn.__name__} ...")
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nALL {len(tests)} PROSODE V2 LOCAL ENGINE TESTS PASSED.")


if __name__ == "__main__":
    main()

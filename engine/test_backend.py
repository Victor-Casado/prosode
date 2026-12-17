"""Comprehensive test suite for the Prosode 100% Daytona Cold-GPU Backend (`prosode-gpu/`).

Run with either:
  python prosode-gpu/test_backend.py
  pytest prosode-gpu/test_backend.py -v
"""
from __future__ import annotations

import hashlib
import hmac
import io
import json
import py_compile
import sys
import tarfile
from pathlib import Path
from typing import Any

import pytest

GPU_DIR = Path(__file__).resolve().parent
if str(GPU_DIR) not in sys.path:
    sys.path.insert(0, str(GPU_DIR))

import cleanroom  # noqa: E402
import daytona_infer_server  # noqa: E402
import daytona_train_job  # noqa: E402
try:
    import daytona_train_worker  # noqa: E402
except ImportError:
    daytona_train_worker = None  # type: ignore[assignment]


# ==============================================================================
# 1. SYNTAX & STATIC VERIFICATION (100% DAYTONA, ZERO MODAL)
# ==============================================================================

def test_py_compile_all_backend_files_and_no_modal() -> None:
    py_files = sorted(GPU_DIR.glob("*.py"))
    assert len(py_files) >= 4
    assert not (GPU_DIR / "modal_app.py").exists(), "modal_app.py must be removed (100% Daytona)"
    for path in py_files:
        py_compile.compile(str(path), doraise=True)


# ==============================================================================
# 2. LAW 1: PURE PRE-RLHF BASE MODELS ONLY
# ==============================================================================

def test_pure_base_model_validation() -> None:
    assert cleanroom.validate_pure_base_model("") == "Qwen/Qwen3.5-9B-Base"
    assert cleanroom.validate_pure_base_model("Qwen/Qwen3.5-9B-Base") == "Qwen/Qwen3.5-9B-Base"
    assert cleanroom.validate_pure_base_model("google/gemma-4-E4B") == "google/gemma-4-E4B"

    for forbidden in (
        "google/gemma-4-E4B-it",
        "Qwen/Qwen3.5-9B-Instruct",
        "meta-llama/Llama-3-8B-Chat",
        "org/model-rlhf",
    ):
        with pytest.raises(ValueError, match="pure pre-RLHF"):
            cleanroom.validate_pure_base_model(forbidden)


# ==============================================================================
# 3. ZERO-ORPHAN CLEANROOM PREPROCESSOR
# ==============================================================================

def test_cleanroom_em_dash_and_curly_quote_detox() -> None:
    raw = (
        "Most founders overbuild early \u2014 spending three weeks on Kubernetes \u2014 "
        "before a single paying customer shows up. Our team runs 10\u201320 services on one box -- "
        "and it\u2019s way simpler than \u201centerprise\u201d stacks."
    )
    ok, why, cleaned = cleanroom.clean_sample(raw)
    assert ok, f"Expected clean sample to pass, got {why}"
    assert "\u2014" not in cleaned
    assert "\u2013" not in cleaned
    assert "--" not in cleaned
    assert "\u201c" not in cleaned and "\u201d" not in cleaned
    assert "\u2019" not in cleaned
    assert "10-20" in cleaned
    assert "it's" in cleaned


def test_cleanroom_rejects_orphan_media_and_dangling_colons() -> None:
    orphans = [
        "We rebuilt our checkout flow this week and cut dropoff by 18 percent. Look at this screenshot above for the funnel numbers.",
        "Here is the full database latency breakdown across all four regions in the table below.",
        "Watch this video to see how we deploy a 9B LoRA adapter in under 40 milliseconds.",
        "I benchmarked three cold GPU setups over the weekend and the cold start numbers are wild:",
        "Just published a full teardown of how multi-LoRA batching works on one L40S \U0001f447",
        "Here's the chart comparing cold start times across dedicated H100 boxes over 30 days.",
    ]
    for sample in orphans:
        ok, why, _ = cleanroom.clean_sample(sample)
        assert not ok, f"Orphan sample should be rejected: {sample}"
        assert why in ("dangling_colon",) or why.startswith("orphan_ref:"), f"Unexpected reason: {why}"


def test_cleanroom_rejects_quotes_ai_pastes_and_ctas() -> None:
    ok, why, _ = cleanroom.clean_sample(
        '\u201cThis tool saved our marketing team 14 hours every week and doubled outbound replies.\u201d'
    )
    assert not ok and why == "quote_block"

    ok, why, _ = cleanroom.clean_sample(
        "Prompt: Write a cold email to a SaaS founder about reducing cloud GPU idle burn.\n"
        "ChatGPT: Sure, here is an engaging cold email draft for your outreach campaign."
    )
    assert not ok and why == "ai_paste"

    ok, why, _ = cleanroom.clean_sample(
        "Thanks for reading! Subscribe to my free newsletter and join 25,000 founders getting weekly essays."
    )
    assert not ok and why == "cta_or_boilerplate_only"

    mixed = (
        "Cold start latency only matters when your product has real daily traffic. "
        "In the first two months, paying zero dollars an hour while idle beats renting a dedicated box.\n\n"
        "Thanks for reading! Subscribe to my newsletter for more founder notes."
    )
    ok, why, cleaned = cleanroom.clean_sample(mixed)
    assert ok, f"Expected prose with stripped CTA to pass, got {why}"
    assert "Subscribe" not in cleaned
    assert "Cold start latency" in cleaned


def test_cleanroom_strips_conversational_reply_openers() -> None:
    raw = (
        "Same, we switched from three microservices to a single SQLite monolith last year "
        "and cut our monthly cloud bill from $1,800 down to $65."
    )
    ok, why, cleaned = cleanroom.clean_sample(raw)
    assert ok, f"Expected cleaned reply prose to pass, got {why}"
    assert not cleaned.lower().startswith("same")
    assert cleaned.startswith("We switched from three microservices")

    raw2 = (
        "@founder I agree, shipping a 9B pure base model with zero em-dashes reads far more naturally "
        "than prompting a giant chat model with ten style rules."
    )
    ok2, _, cleaned2 = cleanroom.clean_sample(raw2)
    assert ok2
    assert cleaned2.startswith("Shipping a 9B pure base model")

    ok3, why3, _ = cleanroom.clean_sample("I agree, totally!")
    assert not ok3 and why3 in ("reply_opener", "too_short")


def test_clean_corpus_dedup_and_upsample_rules() -> None:
    good = (
        "Running one cheap server with SQLite handles way more traffic than most founders expect. "
        "Ship fast, verify people actually pay, and optimize your database only when real queries slow down."
    )
    bad = "Check out the screenshot below to see our revenue growth this quarter:"
    report = cleanroom.clean_corpus([good, good, bad])
    assert report["raw_count"] == 3
    assert report["kept_count"] == 1
    assert report["reasons"].get("duplicate") == 1
    assert report["upsample_factor"] == 3
    assert cleanroom.recommended_upsample_factor(199) == 3
    assert cleanroom.recommended_upsample_factor(200) == 2


# ==============================================================================
# 4. PROMPT FORMATTING & 32K CONTEXT BUDGET GUARD
# ==============================================================================

def test_prompt_formatting_and_sparse_notes() -> None:
    raw_notes = "* built 9B voice fine-tuner + LoRA swap < 40ms\n\u2022 costs $0.15 GPU compute \u2014 fast\nplain third point"
    norm = cleanroom.normalize_sparse_notes(raw_notes)
    lines = norm.splitlines()
    assert len(lines) == 3
    assert all(ln.startswith("- ") for ln in lines)
    assert " + " not in norm
    assert "\u2014" not in norm

    prompt = cleanroom.build_prompt(
        facts=raw_notes,
        voice="Direct indie founder voice",
        target_words=110,
        fmt="x_post",
        context="Replying to a question about cold GPU margins.",
    )
    assert "Voice: Direct indie founder voice" in prompt
    assert "Format: x_post (~110 words)" in prompt
    assert "Context:\nReplying to a question about cold GPU margins." in prompt
    assert "Facts:\n- built 9B voice fine-tuner and LoRA swap < 40ms" in prompt
    assert prompt.endswith("\n\nPost:\n")


def test_32k_context_guard() -> None:
    assert cleanroom.MAX_MODEL_LEN == 32768
    normal_prompt = cleanroom.build_prompt(
        facts="- cold Daytona GPUs cost $0/hr idle\n- saves $2,200/mo idle",
        voice="Founder voice",
        target_words=100,
    )
    safe, info = cleanroom.enforce_context_budget(normal_prompt, max_model_len=32768, max_new_tokens=512)
    assert safe == normal_prompt
    assert info["max_model_len"] == 32768
    assert info["context_truncated"] is False

    huge_context = ("background note with realistic prose words " * 26000).strip()
    oversized = cleanroom.build_prompt(
        facts="- keep this exact fact intact 42%",
        voice="Founder voice",
        target_words=100,
        context=huge_context,
    )
    with pytest.raises(ValueError, match="exceeds max_model_len"):
        cleanroom.enforce_context_budget(oversized, max_model_len=32768, max_new_tokens=512, truncate_context=False)

    trimmed, trim_info = cleanroom.enforce_context_budget(
        oversized,
        max_model_len=32768,
        max_new_tokens=512,
        truncate_context=True,
    )
    assert trim_info["context_truncated"] is True
    assert trim_info["prompt_tokens_est"] + 512 <= 32768
    assert "Voice: Founder voice" in trimmed
    assert "- keep this exact fact intact 42%" in trimmed
    assert trimmed.endswith("\n\nPost:\n")


# ==============================================================================
# 5. ZERO-TELL TOKEN BAN & K=2 GUARDED CANDIDATE SELECTION
# ==============================================================================

class _MockTokenizer:
    def __init__(self) -> None:
        self._vocab = {
            "\u2014": 10,
            " \u2014": 11,
            "\u2013": 12,
            "--": 13,
            "\u201c": 14,
            "\u201d": 15,
            "\u0120delve": 16,
            "\u2581tapestry": 17,
            "hello": 18,
            "world": 19,
        }
        self._inv = {v: k for k, v in self._vocab.items()}

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [self._vocab[text]] if text in self._vocab else [18, 19]

    def decode(self, ids: list[int]) -> str:
        return "".join(self._inv.get(i, "") for i in ids)


def test_zero_tell_token_ban_and_no_antipeak_default() -> None:
    tok = _MockTokenizer()
    banned = cleanroom.get_banned_token_ids(tok)
    for expected_id in (10, 11, 12, 13, 14, 15, 16, 17):
        assert expected_id in banned
    assert 18 not in banned and 19 not in banned

    bias = cleanroom.build_vllm_logit_bias(tok, penalty=-100.0)
    assert bias[10] == -100.0
    assert 18 not in bias

    proc = cleanroom.ZeroTellLogitsProcessor(tok)
    assert proc.damp_strength == 0.0  # Law 4: NO AntiPeak!


def test_k2_candidate_selection_guards() -> None:
    facts = (
        "- cold fridge proofing sourdough at 4 degrees Celsius for 16 hours\n"
        "- raises hydration from 65% to 78% for open crumb\n"
        "- bake at 245 degrees Celsius for dark crust"
    )
    bad_cand = (
        "Let's delve into sourdough fermentation \u2014 Anthropic engineers love how it seamlessly elevates bread. "
        "Here is the recipe:"
    )
    good_cand = (
        "Cold proofing sourdough in a 4 degree Celsius fridge for 16 hours slows the yeast while bacteria build flavor. "
        "Pushing water from 65% up to 78% opens the crumb, though the dough feels much stickier on the bench. "
        "Bake hot at 245 degrees Celsius and you get a dark, crisp crust."
    )
    picked = cleanroom.select_best_candidate([bad_cand, good_cand], source_text=facts, facts=facts, target_words=60)
    assert picked["chosen_index"] == 1
    assert picked["passed_all_guards"] is True
    assert picked["text"] == good_cand
    assert picked["guards"]["entity_ok"] is True
    assert picked["guards"]["number_ok"] is True
    assert picked["guards"]["slop_ok"] is True
    assert picked["guards"]["dangling_colon"] is False

    bad_score = picked["all_scores"][0]
    assert bad_score["passed_all"] is False
    assert bad_score["dangling_colon"] is True
    assert any("brand_leak:anthropic" in v for v in bad_score["violations"])
    assert any("em_dash" == v for v in bad_score["violations"])


# ==============================================================================
# 6. DAYTONA TRAIN JOB CONTRACT (WEBHOOKS, PARSING, ENV LOADING)
# ==============================================================================

def test_daytona_train_job_webhooks_and_parsers(monkeypatch: pytest.MonkeyPatch) -> None:
    body = b'{"status":"ready","voice_id":"voc_1","provider":"daytona"}'
    sig = daytona_train_job.sign_webhook_payload(body, "test-secret", "1764880000")
    expected = "sha256=" + hmac.new(b"test-secret", b"1764880000." + body, hashlib.sha256).hexdigest()
    assert sig == expected

    assert len(daytona_train_job.parse_samples_blob(b'["a", "b"]')) == 2
    assert len(daytona_train_job.parse_samples_blob(b'{"samples": [{"text": "hello"}]}')) == 1
    assert len(daytona_train_job.parse_samples_blob(b'{"text": "a"}\n{"text": "b"}\n')) == 2
    assert len(daytona_train_job.parse_samples_blob(b"Para one\n\nPara two")) == 2

    monkeypatch.setenv("PROSODE_JOB_ID", "job_xyz")
    monkeypatch.setenv("PROSODE_VOICE_ID", "voc_123")
    monkeypatch.setenv("PROSODE_SAMPLES_R2_KEY", "samples/u1/voc_123/train.jsonl")
    monkeypatch.setenv("PROSODE_BASE_MODEL", "Qwen/Qwen3.5-9B-Base")
    monkeypatch.setenv("DAYTONA_SANDBOX_ID", "sbx_daytona_001")

    import argparse

    job = daytona_train_job.load_job_from_env_or_args(argparse.Namespace(job_file=None, job_json=None))
    assert job["job_id"] == "job_xyz"
    assert job["voice_id"] == "voc_123"
    assert job["samples_r2_key"] == "samples/u1/voc_123/train.jsonl"
    assert job["base_model"] == "Qwen/Qwen3.5-9B-Base"
    assert job["sandbox_id"] == "sbx_daytona_001"


# ==============================================================================
# 7. DAYTONA INFERENCE SERVER CONTRACT (AUTH, COLD/WARM TOGGLE, 32K, SCHEMA)
# ==============================================================================

def test_daytona_infer_server_warm_toggle_and_adapter_extract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WARM_INFERENCE", raising=False)
    monkeypatch.delenv("DAYTONA_AUTO_STOP_INTERVAL", raising=False)
    assert daytona_infer_server.is_warm_inference() is False
    assert daytona_infer_server.get_auto_stop_interval() == 5

    monkeypatch.setenv("WARM_INFERENCE", "true")
    assert daytona_infer_server.is_warm_inference() is True
    assert daytona_infer_server.get_auto_stop_interval() == 0

    # Verify tar.gz safe extraction helper
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for fname, content in (
            ("adapter_config.json", b'{"r": 16}'),
            ("adapter_model.safetensors", b"fake-weights"),
        ):
            info = tarfile.TarInfo(name=fname)
            info.size = len(content)
            tf.addfile(info, io.BytesIO(content))
    out_dir = tmp_path / "extracted"
    out_dir.mkdir()
    daytona_infer_server._safe_extract_tar(buf.getvalue(), out_dir)
    assert (out_dir / "adapter_config.json").is_file()
    assert (out_dir / "adapter_model.safetensors").is_file()


def test_daytona_infer_server_fastapi_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    try:
        from fastapi.testclient import TestClient
    except ImportError:
        pytest.skip("fastapi/httpx not installed in this venv")

    monkeypatch.setenv("PROSODE_INTERNAL_SECRET", "daytona-internal-secret")
    monkeypatch.setenv("DAYTONA_SANDBOX_ID", "sbx_infer_test_42")
    monkeypatch.setenv("WARM_INFERENCE", "false")

    class _FakeEngine(daytona_infer_server.DaytonaInferenceEngine):
        def __init__(self) -> None:
            super().__init__(base_model="Qwen/Qwen3.5-9B-Base", preferred_backend="vllm")
            self.backend = "vllm"
            self.vllm_engine = object()
            self._startup_ms = 1234.5

        async def infer(self, **kwargs: Any) -> dict[str, Any]:
            return {
                "text": "Cold Daytona GPUs cost zero dollars while idle and wake automatically on the first draft.",
                "usage": {"prompt_tokens": 88, "completion_tokens": 140, "total_tokens": 228},
                "model": self.base_model,
                "voice_id": kwargs["voice_id"],
                "adapter_key": kwargs["adapter_key"],
                "adapter_load_ms": 12.4,
                "sandbox_id": daytona_infer_server.get_sandbox_id(),
                "cold_start": False,
                "backend": "vllm",
                "guards": {
                    "passed_all": True,
                    "entity_ok": True,
                    "topic_ok": True,
                    "number_ok": True,
                    "slop_ok": True,
                    "dangling_colon": False,
                    "orphan_ref": False,
                    "violations": [],
                    "candidates_generated": 2,
                    "chosen_index": 0,
                },
            }

    client = TestClient(daytona_infer_server.create_app(engine=_FakeEngine()))
    auth = {"Authorization": "Bearer daytona-internal-secret"}

    # Auth enforcement (Bearer and X-Prosode-Secret)
    assert client.get("/health").status_code == 401
    assert client.get("/health", headers={"Authorization": "Bearer wrong"}).status_code == 403
    assert client.get("/health", headers={"X-Prosode-Secret": "daytona-internal-secret"}).status_code == 200

    # GET /health
    r_health = client.get("/health", headers=auth)
    assert r_health.status_code == 200
    hdata = r_health.json()
    assert hdata["ok"] is True
    assert hdata["provider"] == "daytona"
    assert hdata["sandbox_id"] == "sbx_infer_test_42"
    assert hdata["warm_inference"] is False
    assert hdata["auto_stop_interval"] == 5
    assert hdata["max_model_len"] == 32768

    # POST /infer verifies exact response schema including sandbox_id
    r_infer = client.post(
        "/infer",
        headers=auth,
        json={
            "voice_id": "voc_founder",
            "adapter_key": "adapters/usr_1/voc_founder/adapter.tar.gz",
            "facts": "- cold Daytona GPUs cost $0/hr idle\n- wake on demand",
            "num_candidates": 2,
        },
    )
    assert r_infer.status_code == 200
    idata = r_infer.json()
    assert isinstance(idata["text"], str) and len(idata["text"]) > 10
    assert set(idata["usage"].keys()) == {"prompt_tokens", "completion_tokens", "total_tokens"}
    assert idata["usage"]["total_tokens"] == idata["usage"]["prompt_tokens"] + idata["usage"]["completion_tokens"]
    assert idata["model"] == "Qwen/Qwen3.5-9B-Base"
    assert idata["sandbox_id"] == "sbx_infer_test_42"
    assert isinstance(idata["adapter_load_ms"], (int, float))

    # POST /infer rejects >32k context
    r_oversize = client.post(
        "/infer",
        headers=auth,
        json={
            "voice_id": "voc_founder",
            "facts": "- short fact",
            "context": "oversized context words " * 30000,
        },
    )
    assert r_oversize.status_code == 400


def test_daytona_worker_command_builder() -> None:
    if daytona_train_worker is None:
        pytest.skip("daytona_train_worker.py is not bundled in standalone engine/")
    cmd = daytona_train_worker.build_daytona_launch_command(
        python_exe="python",
        job_rel_path="prosode-gpu/.daytona_jobs/job_abc.json",
        run_id="prosode-test-abc",
        gpu="H200",
        spot=False,
        ttl=45,
    )
    assert "daytona_run.py" in cmd[1]
    assert "--gpu" in cmd and "H200" in cmd
    assert "--upload" in cmd and "prosode-gpu" in cmd
    assert any("--execute-remote" in part for part in cmd)


def test_prompt_echo_stripping_and_guard_penalty() -> None:
    raw_echo = (
        "Upload 20 to 200 real samples and Prosode builds a private voice model in roughly three minutes.\n\n"
        "Rewrite completely in the target voice with fresh natural sentence structure, preserving every fact, "
        "number, dollar amount, and URL (do not copy source wording, no em-dashes)."
    )
    cleaned = cleanroom.clean_generated_text(raw_echo)
    assert "target voice" not in cleaned.lower()
    assert cleaned.endswith("roughly three minutes.")

    src = "Each additional voice costs $10 flat and finishes in roughly 3 minutes with a 32k context window."
    inline_echo = (
        "Each extra voice is $10 flat and takes roughly 3 minutes across a 32k context window "
        "(no paraphrase flag, in the target voice, no em-dashes)."
    )
    clean_cand = (
        "Every additional voice costs $10 flat, wraps up in roughly 3 minutes, and supports a full 32k context window."
    )
    res = cleanroom.select_best_translation_candidate([inline_echo, clean_cand], source_text=src)
    assert res["chosen_index"] == 1
    assert res["passed_all_guards"] is True
    assert "prompt_echo" in res["all_scores"][0]["violations"]
    assert res["all_scores"][0]["cost"] >= 100.0


def test_dynamic_token_scaling_unsolicited_heading_and_stilted_guard() -> None:
    # 1. Dynamic max_tokens grants safe headroom (>=120) so short UI copy never clips mid-sentence and expands for long essays
    short_cap = cleanroom.compute_translation_max_tokens("Upload 20 to 200 real emails and train a voice in 3 minutes.")
    assert 120 <= short_cap <= 160
    long_src = " ".join(["word"] * 600)
    long_cap = cleanroom.compute_translation_max_tokens(long_src)
    assert long_cap >= 1100

    # 2. Unsolicited leading blog heading stripped when source had no heading
    src_no_head = "Your first custom voice is free with $1 in starter drafting credits. Extra voices cost $10 flat."
    cand_with_head = (
        "Start with a free fine-tune\n\n"
        "Try your first custom voice for free with $1 in starter drafting credits. Extra voices run $10 flat."
    )
    cleaned = cleanroom.clean_generated_text(cand_with_head, source_text=src_no_head)
    assert not cleaned.startswith("Start with a free fine-tune")
    assert cleaned.startswith("Try your first custom voice")

    # Preserves heading if source itself had a leading heading
    src_with_head = "Simple pricing\n\n" + src_no_head
    kept = cleanroom.clean_generated_text(cand_with_head, source_text=src_with_head)
    assert kept.startswith("Start with a free fine-tune")

    # 3. Trailing meta-paren stripper & stilted swap penalty & concise short-UI floor
    meta_raw = "Start with your first voice and $1 in free credits. (no paraphrase flag)"
    assert "(no paraphrase flag)" not in cleanroom.clean_generated_text(meta_raw)

    src_short = "Train your first custom voice free in roughly 3 minutes."
    stilted = "Train your inaugural custom voice free in roughly 3 minutes."
    natural = "Build your first custom voice at no cost in about 3 minutes."
    res = cleanroom.select_best_translation_candidate([stilted, natural], source_text=src_short)
    assert res["chosen_index"] == 1
    assert res["passed_all_guards"] is True
    assert "stilted:inaugural" in res["all_scores"][0]["violations"]


def test_v3_human_faithful_bottleneck_and_logit_zone_ranking() -> None:
    assert cleanroom.TRANSLATOR_RECIPE_VERSION == "prosode_v2_pure_user"
    assert cleanroom.HUMAN_FAITHFUL_V3_RECIPE == "human_faithful_v3"
    ai_draft = (
        "Cloud infrastructure is remarkably convenient early on, yet moving 8 workloads onto 12 owned servers "
        "cut our annual spend from $1.4M to $410k in 9 weeks with 35% lower latency. See https://example.dev/cloud "
        "or ping @ops_lead."
    )
    choppy = cleanroom.strip_prose_to_choppy_notes(ai_draft)
    assert all(ln.startswith("- ") for ln in choppy.splitlines() if ln.strip())
    assert "remarkably" not in choppy.lower()
    for anchor in ("$1.4M", "$410k", "35%", "https://example.dev/cloud", "@ops_lead"):
        assert anchor in choppy

    built, resolved_mode, audit_src, _, _ = daytona_infer_server._resolve_prompt_and_mode(
        recipe_version="human_faithful_v3",
        mode="auto",
        source_text=ai_draft,
        facts=None,
        prompt=None,
        voice_description="Direct founder voice",
        target_words=None,
        fmt="memo",
        context=None,
    )
    assert resolved_mode == "human_faithful_v3"
    assert "Source draft:" not in built  # Zero AI prose in voice model prompt!
    assert built.endswith("\n\nPost:\n")
    assert audit_src == ai_draft

    # Verify joint logit-zone + 100% anchor recall selection prefers real-human FDGPT z over AI z
    c_ai_z = (
        "We shifted 8 workloads onto 12 owned servers, trimming annual costs from $1.4M to $410k over 9 weeks "
        "with 35% faster latency. Full writeup at https://example.dev/cloud or message @ops_lead."
    )
    c_human_z = (
        "Last quarter we moved 8 workloads off rented cloud boxes onto 12 owned servers. Annual spend dropped "
        "from $1.4M to $410k in 9 weeks and latency fell 35%. Details live at https://example.dev/cloud or ask @ops_lead."
    )
    sel = cleanroom.select_best_translation_candidate(
        [c_ai_z, c_human_z],
        source_text=ai_draft,
        logit_scores=[
            {"fast_detectgpt_z": -3.8, "binoculars_ratio": 0.88},
            {"fast_detectgpt_z": -0.5, "binoculars_ratio": 0.99},
        ],
    )
    assert sel["chosen_index"] == 1
    assert sel["faithfulness"]["anchor_recall"] == 1.0
    assert sel["faithfulness"]["zero_hallucination"] is True


def test_in_place_base_curvature_ranking_without_narrow_phrase_bans() -> None:
    # Ensure we do NOT overfit with narrow phrase blacklists
    pat_names = {name for name, _ in cleanroom.STRUCTURAL_PATTERNS}
    assert "cheerleader_bridge" not in pat_names

    src = "Small 4-person engineering teams ship in 3 days instead of 6 weeks because they avoid status meetings."
    c_peaked = (
        "Four-person engineering teams ship in 3 days rather than 6 weeks because they cut status meetings."
    )
    c_human_curve = (
        "When a four-person team skips weekly status meetings, release cycles drop from 6 weeks to 3 days."
    )
    sel = cleanroom.select_best_translation_candidate(
        [c_peaked, c_human_curve],
        source_text=src,
        logit_scores=[
            {"base_z": 4.1, "base_ppl": 6.2},   # robotic base-mode over-peaked
            {"base_z": 0.4, "base_ppl": 17.5},  # natural human curvature + PPL band
        ],
    )
    assert sel["chosen_index"] == 1
    assert sel["all_scores"][0]["cost"] > sel["all_scores"][1]["cost"]

    # Concise human length scaling in v3: never bloat 80-word drafts into 116+ words
    long_draft = " ".join(["engineering"] * 80)
    _, mode, _, _, tw = daytona_infer_server._resolve_prompt_and_mode(
        recipe_version="human_faithful_v3",
        mode="auto",
        source_text=long_draft,
        facts=None,
        prompt=None,
        voice_description="Direct voice",
        target_words=None,
        fmt="essay",
        context=None,
    )
    assert mode == "human_faithful_v3"
    assert 65 <= tw <= 80


def test_innate_structure_inference_and_dynamic_bullets() -> None:
    # 1. Short 6-word tagline should NOT be padded to 30 words
    s_tag = cleanroom.infer_input_structure("Private voice models trained in 3 minutes", requested_format="auto")
    assert s_tag["format"] == "tagline"
    assert s_tag["is_short_copy"] is True
    assert s_tag["target_words"] == 7

    # 2. Email shape auto-detected from greeting/signoff
    s_email = cleanroom.infer_input_structure(
        "Hi Marcus,\n\nWe moved 12 servers off rented cloud instances.\n\nBest,\nJordan",
        requested_format="auto",
    )
    assert s_email["format"] == "email"
    assert s_email["is_short_copy"] is False

    # 3. Explicit format override honored
    s_sub = cleanroom.infer_input_structure(
        "Small LoRAs trained on your own emails keep every fact intact.",
        requested_format="subtitle",
    )
    assert s_sub["format"] == "subtitle"
    assert s_sub["is_short_copy"] is True

    # 4. Dynamic bullet preservation (no hardcoded 8-bullet truncation on 12 explicit bullets)
    twelve = "\n".join(f"- concrete fact item number {i}" for i in range(1, 13))
    stripped = cleanroom.strip_prose_to_choppy_notes(twelve)
    assert "number 12" in stripped
    assert len([ln for ln in stripped.splitlines() if ln.strip().startswith("-")]) >= 12


def test_glossary_and_clipped_ending_guards() -> None:
    prompt = cleanroom.build_prompt(
        facts="- Pangram 4.1 scored the 204-word essay 100% human",
        voice="Clear essay voice",
        target_words=80,
        fmt="essay",
        glossary={"Pangram 4.1": "an AI text detector", "prosode.dev": "voice-model web app"},
    )
    # Glossary uses concise exact-term spelling list ONLY (never dumps prose definitions into base prompt!)
    assert "Keep exact terms: Pangram 4.1, prosode.dev" in prompt
    assert "an AI text detector" not in prompt
    assert "voice-model web app" not in prompt

    # Clipped prose ending gets heavily penalized vs complete sentence
    src = "Pangram 4.1 scored the 204-word essay as 100% human across the full passage."
    clipped = (
        "When I tested my 204-word technical essay on Pangram 4.1 across the entire passage, "
        "the live scan rated it 100% human and confirmed the model stopped copying AI synta"
    )
    complete = (
        "When I tested my 204-word technical essay on Pangram 4.1 across the entire passage, "
        "the live scan rated it 100% human."
    )
    sel = cleanroom.select_best_translation_candidate(
        [clipped, complete],
        source_text=src,
        glossary={"Pangram 4.1": "an AI text detector"},
    )
    assert sel["chosen_index"] == 1
    assert sel["all_scores"][0]["clipped_ending"] is True
    assert sel["all_scores"][1]["clipped_ending"] is False


def test_atomic_replacements_and_span_revise_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    draft = (
        "First paragraph stays completely untouched with pre-RLHF tokens.\n\n"
        "On live data, a 204-word essay called Pangram 4.1 scored 100% human.\n\n"
        "Third paragraph also stays completely untouched at prosode.dev."
    )
    # 1. Pure atomic replacement preserves surrounding paragraphs verbatim
    rep = cleanroom.apply_atomic_replacements(
        draft,
        [{"find": "a 204-word essay called Pangram 4.1", "replace": "a 204-word essay tested on Pangram 4.1"}],
    )
    assert rep["applied_count"] == 1
    assert "tested on Pangram 4.1" in rep["text"]
    assert "First paragraph stays completely untouched" in rep["text"]
    assert "Third paragraph also stays completely untouched" in rep["text"]

    # 2. Target span location by paragraph_index & exact substring
    loc_idx = cleanroom.locate_target_span(draft, paragraph_index=1)
    assert loc_idx is not None
    assert "called Pangram 4.1" in loc_idx["span"]
    assert loc_idx["prefix"].startswith("First paragraph")
    assert loc_idx["suffix"].endswith("prosode.dev.")

    # 3. Direct engine revise() verification (runs even without fastapi installed)
    import asyncio

    class _FakeReviseEngine(daytona_infer_server.DaytonaInferenceEngine):
        @property
        def ready(self) -> bool:
            return True

        async def ensure_loaded(self) -> None:
            return None

        async def _prepare_adapter(self, voice_id, adapter_key, adapter_url):
            return None, 0.0

        async def _run_raw_generation(self, **kwargs):
            return (
                ["On a live Pangram 4.1 scan, the 204-word essay scored 100% human."],
                42,
                18,
                [16.5],
                None,
            )

    eng = _FakeReviseEngine()
    da = asyncio.run(
        eng.revise(
            voice_id="voc_1",
            draft=draft,
            replacements=[{"find": "called Pangram 4.1", "replace": "scanned on Pangram 4.1"}],
        )
    )
    assert da["revise_mode"] == "atomic"
    assert da["usage"]["total_tokens"] == 0
    assert "scanned on Pangram 4.1" in da["text"]

    ds = asyncio.run(
        eng.revise(
            voice_id="voc_1",
            draft=draft,
            paragraph_index=1,
            feedback="Pangram 4.1 is an AI detector, not the essay title.",
            glossary={"Pangram 4.1": "an AI text detector"},
        )
    )
    assert ds["revise_mode"] == "reroll_span"
    assert "On a live Pangram 4.1 scan" in ds["text"]
    assert "First paragraph stays completely untouched" in ds["text"]
    assert "Third paragraph also stays completely untouched" in ds["text"]

    # 4. Optional FastAPI POST /revise endpoint check when fastapi is installed
    try:
        from fastapi.testclient import TestClient
    except ImportError:
        return
    monkeypatch.setenv("PROSODE_INTERNAL_SECRET", "test-secret-revise")
    client = TestClient(daytona_infer_server.create_app(engine=eng))
    headers = {"Authorization": "Bearer test-secret-revise"}
    r_atomic = client.post(
        "/revise",
        headers=headers,
        json={
            "voice_id": "voc_1",
            "draft": draft,
            "replacements": [{"find": "called Pangram 4.1", "replace": "scanned on Pangram 4.1"}],
        },
    )
    assert r_atomic.status_code == 200
    assert r_atomic.json()["revise_mode"] == "atomic"


# ==============================================================================
# 8. WAVE 2 REGRESSION TESTS (BUG-01 THROUGH BUG-08)
# ==============================================================================

def test_bug01_reroll_span_single_para_clipped_and_headroom() -> None:
    import asyncio

    # 1. Clipped ending detection now catches >=10 word spans (~20w s05 regression)
    clipped_20w = (
        "We moved 8 workloads off rented cloud boxes onto 12 owned bare-metal servers "
        "and cut annual spend across two col"
    )
    clean_20w = (
        "We moved 8 workloads off rented cloud boxes onto 12 owned bare-metal servers "
        "and cut annual spend across two colos."
    )
    assert cleanroom.has_clipped_ending(clipped_20w, is_short_copy=False) is True
    assert cleanroom.has_clipped_ending(clean_20w, is_short_copy=False) is False
    # Short copy (titles/taglines) remains exempt
    assert cleanroom.has_clipped_ending("Why Fine-Tuned Base Models Outperform Prompted Chat Systems", is_short_copy=True) is False

    # 2. Single-paragraph penalty (+45) and clipped penalty (+85) select clean single-paragraph span
    src = "Moving 8 workloads onto 12 bare-metal servers cut annual spend from $1.4M to $410k with 35% lower latency."
    multi_para = (
        "Moving 8 workloads onto 12 bare-metal servers cut annual spend from $1.4M to $410k.\n\n"
        "Latency also dropped 35% after we finished the rack migration."
    )
    single_clean = (
        "Moving 8 workloads onto 12 bare-metal servers dropped annual spend from $1.4M to $410k and cut latency by 35%."
    )
    sel = cleanroom.select_best_translation_candidate(
        [clipped_20w, multi_para, single_clean],
        source_text=src,
        single_paragraph=True,
    )
    assert sel["chosen_index"] == 2
    assert "clipped_ending" in sel["all_scores"][0]["violations"]
    assert "multi_paragraph" in sel["all_scores"][1]["violations"]
    assert sel["all_scores"][0]["cost"] >= 85.0
    assert sel["all_scores"][1]["cost"] >= 45.0
    assert "\n\n" not in sel["text"]

    # 3. Engine revise() reroll_span gives generous max_tokens headroom (>=160) & single_paragraph stop
    captured: dict[str, Any] = {}

    class _CaptureReviseEngine(daytona_infer_server.DaytonaInferenceEngine):
        @property
        def ready(self) -> bool:
            return True

        async def ensure_loaded(self) -> None:
            return None

        async def _prepare_adapter(self, voice_id, adapter_key, adapter_url):
            return None, 0.0

        async def _run_raw_generation(self, **kwargs):
            captured.update(kwargs)
            return (
                [
                    "Moving 8 workloads onto 12 bare-metal servers cut annual spend from $1.4M to $410k across two col",
                    "Moving 8 workloads onto 12 bare-metal servers cut annual spend from $1.4M to $410k.\n\nLatency dropped 35%.",
                    "Shifting 8 workloads onto 12 bare-metal servers cut annual spend from $1.4M to $410k and trimmed latency 35%.",
                ],
                64,
                90,
                [15.0, 15.0, 15.0],
                None,
            )

    draft = "Intro paragraph stays verbatim.\n\nOld second paragraph.\n\nClosing paragraph stays verbatim."
    eng = _CaptureReviseEngine()
    res = asyncio.run(
        eng.revise(
            voice_id="voc_1",
            draft=draft,
            paragraph_index=1,
            fix_facts=src,
        )
    )
    assert captured["eff_max_tokens"] >= 160
    assert "\n\n" not in (captured["stop_seqs"] or [])
    assert "\n\n" not in res["revised_span"]
    assert "\n\n" not in res["revised_span"]
    assert len(res["text"].split("\n\n")) == 3
    assert res["revised_span"].endswith(".")


def test_bug02_cleanroom_internal_colon_kept_and_jordan_medium_parity() -> None:
    # Internal lead-in paragraph ending in ':' followed by list/body MUST be kept
    multi_para_essay = (
        "Most production outages come from three quiet assumptions that nobody tests before launch:\n\n"
        "First, teams assume retry queues drain faster than traffic spikes. Second, they assume health checks "
        "catch dead worker threads before users notice."
    )
    ok, why, cleaned = cleanroom.clean_sample(multi_para_essay)
    assert ok, f"Multi-paragraph internal colon should be kept, got {why}"
    assert cleanroom.has_dangling_colon(multi_para_essay) is False
    assert "three quiet assumptions" in cleaned

    # Trailing colon on final non-empty line MUST still be dropped
    trailing = (
        "Most production outages come from three quiet assumptions that nobody tests before launch.\n\n"
        "Here is the exact latency breakdown:"
    )
    ok2, why2, _ = cleanroom.clean_sample(trailing)
    assert not ok2 and why2 == "dangling_colon"
    assert cleanroom.has_dangling_colon(trailing) is True

    # Verify real data/jordan_medium/train_blocks.jsonl keeps >80 samples (matching cleanroom.js ~85-95)
    jm_path = GPU_DIR.parent / "data" / "jordan_medium" / "train_blocks.jsonl"
    if jm_path.is_file():
        rows = [json.loads(ln) for ln in jm_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        report = cleanroom.clean_corpus(rows)
        assert report["kept_count"] >= 80, (
            f"Expected >=80 kept samples on jordan_medium (matching cleanroom.js), got {report['kept_count']} "
            f"(reasons={report['reasons']})"
        )


def test_bug03_slop_stripping_banned_penalty_anticopy_and_dedup_paragraphs() -> None:
    slop_input = (
        "Today we are thrilled to unveil KestrelDB 2.0, a revolutionary, transformative, cutting-edge database "
        "in today's fast-paced digital landscape that empowers teams to streamline operations and elevate performance "
        "without sacrificing latency, cutting P99 from 48ms to 6ms instead of raising venture capital."
    )
    choppy = cleanroom.strip_prose_to_choppy_notes(slop_input)
    choppy_low = choppy.lower()
    for banned in (
        "thrilled to unveil", "revolutionary", "transformative", "cutting-edge",
        "fast-paced digital landscape", "empowers", "streamline", "elevate", "without sacrificing",
    ):
        assert banned not in choppy_low, f"Slop phrase '{banned}' leaked into choppy notes: {choppy}"
    # Concrete anchors AND contrast polarity ('instead of') must survive
    for keep in ("KestrelDB", "2.0", "48ms", "6ms", "instead of"):
        assert keep.lower() in choppy_low, f"Fact '{keep}' lost from choppy notes: {choppy}"

    # Duplicate paragraphs: clean_generated_text deduplicates AND selector applies +100 penalty
    dup_para = (
        "KestrelDB 2.0 cut P99 latency from 48ms down to 6ms on our production write workload.\n\n"
        "KestrelDB 2.0 cut P99 latency from 48ms down to 6ms on our production write workload."
    )
    assert cleanroom.has_duplicate_paragraphs(dup_para) is True
    deduped = cleanroom.clean_generated_text(dup_para)
    assert "\n\n" not in deduped

    # BANNED_LEXICON penalized (+18) even when present in source_text, and high copy_4gram penalized strongly
    slop_copy = (
        "Today we are thrilled to unveil KestrelDB 2.0, a revolutionary database that helps teams streamline "
        "operations without sacrificing latency, cutting P99 from 48ms to 6ms instead of raising venture capital."
    )
    fresh_clean = (
        "We shipped KestrelDB 2.0 and brought P99 latency down from 48ms to 6ms while staying bootstrapped "
        "instead of raising venture capital."
    )
    sel = cleanroom.select_best_translation_candidate(
        [dup_para, slop_copy, fresh_clean],
        source_text=slop_input,
    )
    assert sel["chosen_index"] == 2
    assert "duplicate_paragraph" in sel["all_scores"][0]["violations"]
    assert sel["all_scores"][0]["cost"] >= 100.0
    assert sel["all_scores"][1]["cost"] > sel["all_scores"][2]["cost"] + 30.0
    assert any(v.startswith("slop_word:") for v in sel["all_scores"][1]["violations"])


def test_bug04_short_title_token_cap_and_single_paragraph() -> None:
    import asyncio

    title_input = "Why Fine-Tuned Base Models Outperform Prompted Chat Systems on Voice Fidelity"
    captured: dict[str, Any] = {}

    class _ShortCaptureEngine(daytona_infer_server.DaytonaInferenceEngine):
        @property
        def ready(self) -> bool:
            return True

        async def ensure_loaded(self) -> None:
            return None

        async def _prepare_adapter(self, voice_id, adapter_key, adapter_url):
            return None, 0.0

        async def _run_raw_generation(self, **kwargs):
            captured.update(kwargs)
            return (
                [
                    "In this article, I'll be delving into why fine-tuned base models outperform prompted chat systems.\n\n"
                    "In this article, I'll be delving into why fine-tuned base models outperform prompted chat systems.",
                    "Why Fine-Tuned Base Models Beat Prompted Chat Systems on Voice Fidelity",
                ],
                48,
                32,
                [18.0, 16.0],
                None,
            )

    eng = _ShortCaptureEngine()
    res = asyncio.run(eng.infer(voice_id="voc_1", source_text=title_input, fmt="auto"))
    assert res["inferred_format"] == "title"
    assert captured["eff_max_tokens"] >= 120
    assert "\n\n" in (captured["stop_seqs"] or [])
    assert "\n\n" not in res["text"]
    assert "delving" not in res["text"].lower()
    assert res["text"] == "Why Fine-Tuned Base Models Beat Prompted Chat Systems on Voice Fidelity"


def test_bug05_and_bug08_warming_503_and_long_essay_k_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    # BUG-08: transformers backend caps num_candidates to 4 on long essays (>=140 target words)
    captured: dict[str, Any] = {}

    class _TransformersLongEngine(daytona_infer_server.DaytonaInferenceEngine):
        def __init__(self) -> None:
            super().__init__(base_model="Qwen/Qwen3.5-9B-Base", preferred_backend="transformers")
            self.backend = "transformers"

        async def ensure_loaded(self) -> None:
            return None

        async def _prepare_adapter(self, voice_id, adapter_key, adapter_url):
            return None, 0.0

        async def _run_raw_generation(self, **kwargs):
            captured.update(kwargs)
            return (["A clean long essay draft covering every concrete benchmark point."], 120, 80, None, None)

    long_src = " ".join(["benchmark"] * 170)
    eng_long = _TransformersLongEngine()
    asyncio.run(eng_long.infer(voice_id="voc_1", source_text=long_src, num_candidates=6))
    assert captured["num_candidates"] == 4

    # BUG-05: Unready server immediately returns HTTP 503 warming:true instead of blocking into 524
    try:
        from fastapi.testclient import TestClient
    except ImportError:
        return

    monkeypatch.setenv("PROSODE_INTERNAL_SECRET", "warm-secret")
    triggered = {"count": 0}

    class _UnreadyEngine(daytona_infer_server.DaytonaInferenceEngine):
        def trigger_background_load(self) -> None:
            triggered["count"] += 1

    client = TestClient(daytona_infer_server.create_app(engine=_UnreadyEngine()))
    headers = {"Authorization": "Bearer warm-secret"}

    r_inf = client.post("/infer", headers=headers, json={"voice_id": "v1", "source_text": "Shipped v2 today."})
    assert r_inf.status_code == 503
    assert r_inf.json()["warming"] is True
    assert triggered["count"] == 1

    r_rev_gpu = client.post(
        "/revise",
        headers=headers,
        json={"voice_id": "v1", "draft": "Para one.", "paragraph_index": 0, "feedback": "Tighten it."},
    )
    assert r_rev_gpu.status_code == 503
    assert r_rev_gpu.json()["warming"] is True
    assert triggered["count"] == 2

    # Atomic revise needs 0 GPU weights and succeeds even while warming
    r_rev_atomic = client.post(
        "/revise",
        headers=headers,
        json={"voice_id": "v1", "draft": "Cut latency 38%.", "replacements": [{"find": "38%", "replace": "41%"}]},
    )
    assert r_rev_atomic.status_code == 200
    assert r_rev_atomic.json()["revise_mode"] == "atomic"


def test_bug07_glossary_terms_never_flagged_as_hallucinations() -> None:
    glossary = {
        "KestrelDB": "Rust-based distributed OLTP database with 6ms P99 writes",
        "Zero-downtime": "rolling upgrade without dropping client connections",
    }
    # Short tagline/subtitle where candidate incorporates glossary key & value terms
    src = "Fast distributed OLTP with 6ms P99 writes."
    cand = "KestrelDB is a Rust-based distributed OLTP engine with 6ms P99 writes."
    fa = cleanroom.audit_faithfulness_1to1(src, cand, glossary=glossary)
    assert fa["zero_hallucination"] is True, f"Glossary terms wrongly flagged: {fa['hallucinated_tokens']}"
    assert fa["hallucinated_tokens"] == []
    # Glossary terms NOT used in candidate must NOT become missing_anchors
    assert "Zero-downtime" not in fa["missing_anchors"]

    # Also verify candidate without glossary terms has 100% anchor recall (glossary is optional, not required)
    cand_no_gloss = "Fast distributed OLTP hitting 6ms P99 writes."
    fa2 = cleanroom.audit_faithfulness_1to1(src, cand_no_gloss, glossary=glossary)
    assert fa2["anchor_recall"] == 1.0
    assert fa2["missing_anchors"] == []


def test_nli_semantic_reranker_rejects_inventions_and_polarity_flips() -> None:
    # Case 1: Subtle prose invention ("each billed annually with unlimited seats") passes regex anchor checks
    # but is caught by NLI unsupported_frac + low entailment_mean!
    src_pricing = (
        "Effective January 15, 2027, we are simplifying pricing from 4 tiers to 2 tiers: "
        "Starter at $29/mo and Team at $99/mo."
    )
    bad_invented = (
        "Starting January 15, 2027, our plans move from 4 tiers to 2: "
        "Starter at $29/mo and Team at $99/mo, each billed annually with unlimited seats."
    )
    good_pricing = (
        "Starting January 15, 2027, our plans move from 4 tiers to 2: "
        "Starter at $29/mo and Team at $99/mo."
    )
    picked1 = cleanroom.select_best_translation_candidate(
        [bad_invented, good_pricing],
        source_text=src_pricing,
        nli_scores=[
            {"contradiction_max": 0.001, "entailment_mean": 0.001, "unsupported_frac": 1.0},
            {"contradiction_max": 0.004, "entailment_mean": 0.988, "unsupported_frac": 0.0},
        ],
    )
    assert picked1["chosen_index"] == 1
    assert "billed annually" not in picked1["text"]
    assert picked1["guards"]["nli_entailment"] == pytest.approx(0.988, abs=1e-3)
    assert picked1["guards"]["nli_contradiction"] == pytest.approx(0.004, abs=1e-3)
    assert picked1["all_scores"][0]["cost"] > picked1["all_scores"][1]["cost"] + 30.0

    # Case 2: Polarity flip ("instead of raising venture capital" -> "raising venture capital")
    src_vc = "Ship fast and charge from day one instead of raising venture capital."
    bad_flip = "You should ship fast and charge from day one raising venture capital."
    good_vc = "Ship quickly and charge right away rather than taking venture capital."
    picked2 = cleanroom.select_best_translation_candidate(
        [bad_flip, good_vc],
        source_text=src_vc,
        nli_scores=[
            {"contradiction_max": 0.950, "entailment_mean": 0.020, "unsupported_frac": 1.0},
            {"contradiction_max": 0.001, "entailment_mean": 0.996, "unsupported_frac": 0.0},
        ],
    )
    assert picked2["chosen_index"] == 1
    assert picked2["guards"]["passed_all"] is True
    assert picked2["all_scores"][0]["passed_all"] is False
    assert any(v.startswith("nli_contradiction:") for v in picked2["all_scores"][0]["violations"])
    assert picked2["all_scores"][0]["cost"] > picked2["all_scores"][1]["cost"] + 70.0

    # Case 3: Tautology / semantic distortion caught via contradiction_max + unsupported_frac
    src_chat = "Prompted chat models still sound synthetic because post-training flattens token probabilities."
    bad_taut = "The problem was not that chat models used cliches. The problem was that they did."
    good_chat = "Chat post-training smooths token probabilities so the phrasing still sounds synthetic."
    picked3 = cleanroom.select_best_translation_candidate(
        [bad_taut, good_chat],
        source_text=src_chat,
        nli_scores=[
            {"contradiction_max": 0.952, "entailment_mean": 0.001, "unsupported_frac": 1.0},
            {"contradiction_max": 0.031, "entailment_mean": 0.960, "unsupported_frac": 0.0},
        ],
    )
    assert picked3["chosen_index"] == 1
    assert picked3["guards"]["nli_entailment"] == pytest.approx(0.96, abs=1e-3)
    assert picked3["guards"]["nli_contradiction"] == pytest.approx(0.031, abs=1e-3)


def test_daytona_infer_and_revise_wire_nli_scores_gracefully() -> None:
    import asyncio

    class _NliWiredEngine(daytona_infer_server.DaytonaInferenceEngine):
        def __init__(self) -> None:
            super().__init__(base_model="Qwen/Qwen3.5-9B-Base", preferred_backend="vllm")
            self.backend = "vllm"
            self.nli_calls = 0

        async def ensure_loaded(self) -> None:
            return None

        async def _prepare_adapter(self, voice_id, adapter_key, adapter_url):
            return None, 0.0

        async def _run_raw_generation(self, **kwargs):
            return (
                [
                    "Ship fast and charge from day one raising venture capital.",
                    "Ship quickly and charge right away rather than taking venture capital.",
                ],
                40,
                30,
                [14.2, 15.1],
                None,
            )

        async def _score_candidates_nli(self, *, source_text, candidates, glossary=None):
            self.nli_calls += 1
            return [
                {"contradiction_max": 0.94, "entailment_mean": 0.03, "unsupported_frac": 1.0},
                {"contradiction_max": 0.01, "entailment_mean": 0.98, "unsupported_frac": 0.0},
            ]

    eng = _NliWiredEngine()
    res = asyncio.run(
        eng.infer(
            voice_id="voc_1",
            source_text="Ship fast and charge from day one instead of raising venture capital.",
        )
    )
    assert eng.nli_calls == 1
    assert "rather than taking venture capital" in res["text"]
    assert res["guards"]["nli_entailment"] == pytest.approx(0.98, abs=1e-3)
    assert res["guards"]["nli_contradiction"] == pytest.approx(0.01, abs=1e-3)

    rev = asyncio.run(
        eng.revise(
            voice_id="voc_1",
            draft="Opening paragraph.\n\nOld rough sentence about VC.",
            paragraph_index=1,
            fix_facts="Ship fast and charge from day one instead of raising venture capital.",
        )
    )
    assert eng.nli_calls == 2
    assert rev["revise_mode"] == "reroll_span"
    assert "rather than taking venture capital" in rev["revised_span"]
    assert rev["guards"]["nli_entailment"] == pytest.approx(0.98, abs=1e-3)


# ==============================================================================
# 9. WAVE 3 ADVERSARIAL QA REGRESSION TESTS (ALL P0/P1 ENGINE & CLEANROOM FIXES)
# ==============================================================================

def test_wave3_revise_no_feedback_leak_and_replacement_facts_modes() -> None:
    import asyncio

    # 1. build_revise_span_prompt NEVER echoes raw editing feedback or negative instructions
    prompt, audit_src, span_tw, struct = cleanroom.build_revise_span_prompt(
        original_span="We had ShardLock guarding transitions across workers.",
        voice="Clear essay voice",
        feedback="Remove all mention of ShardLock completely. Make this short, blunt, and direct (2 sentences).",
        replacement_facts="We deleted 4,200 lines of LangChain glue code and wrote a plain state machine backed by VelaDB with 0.4ms checkpoints.",
        prefix="First paragraph about agent frameworks.\n\n",
        glossary={"VelaDB": "our internal database engine for durable agent state"},
    )
    assert "Make this short" not in prompt
    assert "Remove all mention" not in prompt
    assert "ShardLock" not in prompt
    assert "our internal database engine for durable agent state" not in prompt
    assert "Keep exact terms: VelaDB" in prompt
    assert "4,200" in prompt and "VelaDB" in prompt and "0.4ms" in prompt
    assert "ShardLock" in struct["forbidden_terms"]
    assert 18 <= span_tw <= 30

    # 2. Even when ONLY deprecated `feedback` is passed without replacement_facts/fix_facts, NEVER echo feedback!
    prompt_fb_only, _, _, struct_fb = cleanroom.build_revise_span_prompt(
        original_span="We used ShardLock and VelaDB for durable checkpoints.",
        voice="Clear essay voice",
        feedback="Cut ShardLock completely and tighten this to 2 crisp sentences.",
        prefix="Opening paragraph.\n\n",
    )
    assert "tighten this" not in prompt_fb_only.lower()
    assert "cut shardlock" not in prompt_fb_only.lower()
    assert "ShardLock" not in prompt_fb_only
    assert "VelaDB" in prompt_fb_only
    assert "ShardLock" in struct_fb["forbidden_terms"]

    # 3. reroll_full NEVER concatenates feedback into Context: and supports explicit mode='reroll_full'
    captured_prompts: list[str] = []

    class _FullCaptureEngine(daytona_infer_server.DaytonaInferenceEngine):
        @property
        def ready(self) -> bool:
            return True

        async def ensure_loaded(self) -> None:
            return None

        async def _prepare_adapter(self, voice_id, adapter_key, adapter_url):
            return None, 0.0

        async def _run_raw_generation(self, **kwargs):
            captured_prompts.append(kwargs["safe_prompt"])
            return (
                [
                    "We deleted 4,200 lines of LangChain glue code and replaced it with a plain state machine backed by VelaDB using 0.4ms checkpoints."
                ],
                50,
                28,
                [15.0],
                None,
            )

    eng = _FullCaptureEngine()
    res_full = asyncio.run(
        eng.revise(
            voice_id="voc_1",
            draft="Old draft with ShardLock.",
            mode="reroll_full",
            replacement_facts="We deleted 4,200 lines of LangChain glue code and backed our state machine with VelaDB and 0.4ms checkpoints.",
            feedback="Remove all mention of ShardLock completely and make it punchier.",
        )
    )
    assert res_full["revise_mode"] == "reroll_full"
    assert len(captured_prompts) == 1
    assert "Revision feedback to fix" not in captured_prompts[0]
    assert "Remove all mention" not in captured_prompts[0]
    assert "make it punchier" not in captured_prompts[0]


def test_wave3_reroll_span_length_blowup_multipara_and_mid_doc_opener_penalties() -> None:
    facts = "The only real catch is SQLite's single-writer ceiling around 1,200 jobs/sec on our workload."
    # 1. 114-word sermon vs crisp 20-word paragraph
    sermon = (
        "The only real catch is SQLite's single-writer ceiling around 1,200 jobs/sec on our workload. "
        + " ".join(["People often overthink database architecture before they ever reach meaningful scale."] * 9)
    )
    mid_doc_greeting = (
        "Thanks for reaching out! The only real catch is SQLite's single-writer ceiling around 1,200 jobs/sec on our workload."
    )
    multi_para = (
        "The only real catch is SQLite's single-writer ceiling around 1,200 jobs/sec.\n\n"
        "If you have any questions, please let me know in the comments!"
    )
    clean_span = (
        "Our only real tradeoff is SQLite's single-writer ceiling, which tops out near 1,200 jobs/sec on our workload."
    )
    sel = cleanroom.select_best_translation_candidate(
        [sermon, mid_doc_greeting, multi_para, clean_span],
        source_text=facts,
        target_words=18,
        is_span_reroll=True,
        is_mid_document=True,
        single_paragraph=True,
    )
    assert sel["chosen_index"] == 3
    assert "span_length_blowup" in sel["all_scores"][0]["violations"]
    assert sel["all_scores"][0]["cost"] >= 80.0
    assert "mid_doc_opener" in sel["all_scores"][1]["violations"]
    assert sel["all_scores"][1]["cost"] >= 80.0
    assert "multi_paragraph" in sel["all_scores"][2]["violations"]
    assert sel["all_scores"][2]["cost"] >= 60.0

    # 2. If ALL candidates in a mid-doc span have a reflex greeting, post-selection rescue strips it cleanly
    sel_greet = cleanroom.select_best_translation_candidate(
        ["Thanks for reaching out! We're scoping VPC peering for Q2 and can walk through the roadmap on the call."],
        source_text="We're scoping VPC peering for Q2 and can walk through the roadmap on the call.",
        target_words=16,
        is_span_reroll=True,
        is_mid_document=True,
        single_paragraph=True,
    )
    assert not sel_greet["text"].lower().startswith("thanks for reaching out")
    assert "VPC peering" in sel_greet["text"]


def test_wave3_grammar_preserving_slop_cleanup_and_unlock_preserved() -> None:
    # 1. 'biggest unlock' MUST NOT become 'biggest enable' or 'enablement'
    tweet_src = "Hit $8,400 MRR today after 11 months solo. 94 paying teams, zero paid ads. The biggest unlock was deleting our free tier."
    choppy_tweet = cleanroom.strip_prose_to_choppy_notes(tweet_src)
    assert "unlock" in choppy_tweet.lower()
    assert "biggest enable" not in choppy_tweet.lower()

    # 2. Slop torture test leaves valid English — NEVER 'to into', 'lets ... to', or 'it's a shift'
    slop_src = (
        "In today's rapidly evolving digital landscape, we are thrilled to delve into how our game-changing platform "
        "empowers engineering teams to seamlessly leverage 99.95% uptime across 14 global regions with sub-30ms p95 "
        "latency — it's not just faster infrastructure, it's a paradigm shift."
    )
    choppy_slop = cleanroom.strip_prose_to_choppy_notes(slop_src)
    low = choppy_slop.lower()
    assert "to into" not in low
    assert "lets engineering teams to" not in low
    assert "lets engineering teams use" in low or "engineering teams use" in low
    assert "delve" not in low
    assert "thrilled" not in low
    assert "landscape" not in low
    assert "paradigm" not in low
    assert "99.95%" in choppy_slop and "14" in choppy_slop and "30ms" in choppy_slop

    # 3. Punctuation-only decode bad words (NO English words banned mid-decode)
    assert "delve" not in cleanroom.ZERO_TELL_PUNCT_BAD_WORDS
    assert "\u2014" in cleanroom.ZERO_TELL_PUNCT_BAD_WORDS

    # 4. Ranking crushes hype openers, bro-emojis, contributor shoutouts, and broken grammar
    src_launch = "TraceKit v2.5 adds WebAssembly flamegraphs and cuts memory overhead by 38% on 50k-span traces."
    bad_hype = "We're excited to share TraceKit v2.5 with WebAssembly flamegraphs cutting memory overhead 38% on 50k-span traces! 🤯 Thanks to @mikeal for the patch!"
    bad_grammar = "It's with great pleasure to into how TraceKit v2.5 lets engineering teams to get WebAssembly flamegraphs and 38% lower memory on 50k-span traces."
    good_clean = "TraceKit v2.5 ships WebAssembly flamegraphs and cuts memory overhead by 38% on 50k-span traces."
    sel = cleanroom.select_best_translation_candidate(
        [bad_hype, bad_grammar, good_clean],
        source_text=src_launch,
    )
    assert sel["chosen_index"] == 2
    assert "bro_emoji" in sel["all_scores"][0]["violations"]
    assert "contributor_shoutout" in sel["all_scores"][0]["violations"]
    assert "broken_grammar" in sel["all_scores"][1]["violations"]


def test_wave3_short_form_clipping_max_chars_and_auto_retry_batch() -> None:
    import asyncio

    # 1. has_clipped_ending catches short clipped fragments '\n\nI' and 'to write like'
    assert cleanroom.has_clipped_ending(
        "We hit $8,400 MRR today.\n\nThe biggest unlock was deleting our free tier.\n\nI",
        is_short_copy=False,
    ) is True
    assert cleanroom.has_clipped_ending(
        "Prosode trains a private LoRA on your writing in 4 minutes and lets you write like",
        is_short_copy=True,
    ) is True
    assert cleanroom.has_clipped_ending(
        "Prosode trains a private LoRA on your writing in 4 minutes.",
        is_short_copy=True,
    ) is False

    # 2. x_post / max_chars enforces <=280 chars cleanly via ranking + complete-sentence trimming
    tweet_src = "Hit $8,400 MRR after 11 months solo. 97 paying teams, zero paid ads. Biggest unlock: deleting our free tier."
    long_tweet = (
        "Hit $8,400 MRR after 11 months solo with 97 paying teams and zero paid ads. "
        "The biggest unlock was deleting our free tier. "
        "We spent months thinking about pricing tiers and onboarding flows and debating whether free users convert eventually, "
        "and it turns out removing the free plan forced us to focus completely on paying customers."
    )
    assert len(long_tweet) > 280
    sel_trim = cleanroom.select_best_translation_candidate(
        [long_tweet],
        source_text=tweet_src,
        fmt="x_post",
        max_chars=280,
    )
    assert len(sel_trim["text"]) <= 280
    assert "$8,400" in sel_trim["text"] and "97" in sel_trim["text"] and "free tier" in sel_trim["text"]
    assert sel_trim["text"].endswith(".")

    # 3. Automatic 1-batch retry rescues anchor_recall: 0 hallucination ('voiceovers') on 12-word Prosode hook!
    hook_src = "Prosode trains a private LoRA on your writing in 4 minutes."
    calls = {"n": 0, "temps": []}

    class _RetryRescueEngine(daytona_infer_server.DaytonaInferenceEngine):
        def __init__(self) -> None:
            super().__init__(base_model="Qwen/Qwen3.5-9B-Base", preferred_backend="vllm")
            self.backend = "vllm"

        async def ensure_loaded(self) -> None:
            return None

        async def _prepare_adapter(self, voice_id, adapter_key, adapter_url):
            return None, 0.0

        async def _run_raw_generation(self, **kwargs):
            calls["n"] += 1
            calls["temps"].append(kwargs["temperature"])
            if calls["n"] == 1:
                # Batch 1 collapses into audio voiceovers (anchor_recall: 0)
                return (
                    ["It's not easy to generate good voiceovers for your content, especially if you want natural audio."],
                    30,
                    20,
                    [16.0],
                    None,
                )
            # Batch 2 (lower temp retry) nails every anchor!
            return (
                ["Prosode trains a private LoRA on your writing in 4 minutes."],
                35,
                16,
                [15.0],
                None,
            )

    eng = _RetryRescueEngine()
    res = asyncio.run(eng.infer(voice_id="voc_x", source_text=hook_src, fmt="auto"))
    assert calls["n"] == 2
    assert calls["temps"][1] <= 0.55
    assert res["guards"].get("quality_retry_used") is True
    assert res["faithfulness"]["anchor_recall"] == 1.0
    assert "Prosode" in res["text"] and "LoRA" in res["text"] and "4" in res["text"]


def test_wave3_faithfulness_telemetry_fixes() -> None:
    # 1. Singular/plural topic_bleed false positive fixed ('ai agent' vs 'ai agents')
    ok_topic, topic_viols = cleanroom.topic_prior_check(
        "Most AI agent frameworks fail in production because teams hide retry loops.",
        "When working with AI agents, explicit state machines beat hidden abstractions.",
    )
    assert ok_topic is True
    assert topic_viols == []

    # 2. NLI contradiction >= 0.45 MUST set faithfulness.zero_hallucination = False & add 'nli_contradiction' to issues
    src_soc2 = "Our SOC 2 Type II report is ready under NDA."
    flipped_soc2 = "Our SOC 2 Type II report is still being finalized, but it should be available soon under NDA."
    sel_nli = cleanroom.select_best_translation_candidate(
        [flipped_soc2],
        source_text=src_soc2,
        nli_scores=[{"contradiction_max": 0.91, "entailment_mean": 0.04, "unsupported_frac": 1.0}],
    )
    assert sel_nli["faithfulness"]["zero_hallucination"] is False
    assert "nli_contradiction" in sel_nli["faithfulness"]["issues"]

    # 3. Ungrounded @handles (including hyphenated @peter-mattis) & severe length explosion set zero_hallucination = False
    fa_handles = cleanroom.audit_faithfulness_1to1(
        "TraceKit v2.5 fixed the Safari 19 sticky-header bug.",
        "TraceKit v2.5 fixed the Safari 19 sticky-header bug. Thanks to @mikeal and @peter-mattis for the patch!",
    )
    assert fa_handles["zero_hallucination"] is False
    assert "@mikeal" in fa_handles["hallucinated_tokens"]
    assert "@peter-mattis" in fa_handles["hallucinated_tokens"]

    src_35w = " ".join(["TraceKit"] + ["ships fast local tracing for production services"] * 6)
    bloated_100w = src_35w + " " + " ".join(["We also invented a brand new multi-zone architecture."] * 10)
    fa_bloat = cleanroom.audit_faithfulness_1to1(src_35w, bloated_100w)
    assert fa_bloat["len_ratio"] > 1.85
    assert fa_bloat["zero_hallucination"] is False
    assert "length_explosion" in fa_bloat["issues"]

    # 4. Short-form non-numeric anchor extraction catches dropped 'Prosode', 'free tier', 'paid ads'
    fa_drop_hook = cleanroom.audit_faithfulness_1to1(
        "Prosode trains a private LoRA on your writing in 4 minutes.",
        "Audio voiceovers take 4 minutes to render cleanly.",
    )
    assert "Prosode" in fa_drop_hook["missing_anchors"]
    assert "LoRA" in fa_drop_hook["missing_anchors"]
    assert fa_drop_hook["anchor_recall"] < 0.5

    fa_drop_tweet = cleanroom.audit_faithfulness_1to1(
        "Hit $8,400 MRR after 11 months solo. 97 paying teams, zero paid ads. Biggest unlock: deleting our free tier.",
        "We reached $8,400 MRR after 11 months solo on 97 paying teams.",
    )
    assert fa_drop_tweet["anchor_recall"] < 1.0
    assert any("paid ads" in m or "free tier" in m for m in fa_drop_tweet["missing_anchors"])

    # 5. Glossary verbatim definition parroting penalized in candidate ranking
    gloss = {"VelaDB": "our internal database engine for durable agent state"}
    src_vela = "We backed our state machine with VelaDB for crash recovery."
    parroted = "We backed our state machine with our internal database engine for durable agent state (VelaDB) for crash recovery."
    concise = "We backed our state machine with VelaDB for predictable crash recovery."
    sel_gloss = cleanroom.select_best_translation_candidate(
        [parroted, concise],
        source_text=src_vela,
        glossary=gloss,
    )
    assert sel_gloss["chosen_index"] == 1
    assert "glossary_leak" in sel_gloss["all_scores"][0]["violations"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_wave4_signoff_name_swap_time_anchors_and_thanks_for_strip() -> None:
    # 1. Swapping Best,\nJordan -> Best,\n\nKyle must drop anchor_recall and set zero_hallucination=False
    src_email = (
        "Hi Sarah,\n\n"
        "Our SOC 2 Type II report is ready under NDA. Yes to the 30-day pilot at $1,500/mo for 25 seats.\n\n"
        "Best,\nJordan"
    )
    cand_kyle = (
        "Hi Sarah,\n\n"
        "Our SOC 2 Type II report is ready under NDA. Yes to the 30-day pilot at $1,500/mo for 25 seats.\n\n"
        "Best,\n\nKyle"
    )
    fa = cleanroom.audit_faithfulness_1to1(src_email, cand_kyle)
    assert "Jordan" in fa["missing_anchors"]
    assert "Kyle" in fa["hallucinated_tokens"]
    assert fa["zero_hallucination"] is False

    # 2. Clock times + weekdays ('Monday 9am') must be extracted as anchors so short trim never drops them
    src_memo = (
        "Close out your open PRs by Friday afternoon. "
        "We are not unfreezing features until these numbers move, and everyone brings their top onboarding bug to Monday 9am kickoff."
    )
    cand_trunc = "Close out your open PRs by Friday afternoon."
    fa_memo = cleanroom.audit_faithfulness_1to1(src_memo, cand_trunc)
    assert fa_memo["anchor_recall"] < 1.0
    assert any(a.lower() in ("monday", "9am") for a in fa_memo["missing_anchors"])

    # 3. Mid-doc opener must catch & strip 'Thanks for the clarification.'
    sel = cleanroom.select_best_translation_candidate(
        [
            "Thanks for the clarification. We are scoping VPC peering for Q2 and can walk through the roadmap on the call."
        ],
        source_text="We are scoping VPC peering for Q2 and can walk through the roadmap on the call.",
        is_span_reroll=True,
        is_mid_document=True,
    )
    assert not sel["text"].lower().startswith("thanks for")


def test_wave5_polarity_flip_mid_paragraph_clip_and_unsupported_sentences() -> None:
    # 1. Availability polarity flip ('is ready' -> 'almost ready' / 'coming soon' / 'not yet available')
    src = "Our SOC 2 Type II report is ready under NDA. Yes to the 30-day pilot at $1,500/mo."
    cand_flip = "Our SOC 2 Type II report is almost ready, and we can send it under NDA. Yes to the 30-day pilot at $1,500/mo."
    cand_ok = "Our SOC 2 Type II report is ready to share under NDA. Yes to the 30-day pilot at $1,500/mo."
    fa_flip = cleanroom.audit_faithfulness_1to1(src, cand_flip)
    assert "polarity_flip" in fa_flip["issues"]
    assert fa_flip["zero_hallucination"] is False
    sel = cleanroom.select_best_translation_candidate([cand_flip, cand_ok], source_text=src)
    assert sel["chosen_index"] == 1
    assert sel["faithfulness"]["zero_hallucination"] is True

    # 2. Mid-draft clipped body paragraph must be flagged by has_clipped_ending
    mid_clip = "Hi Marcus,\n\nYour first voice is free if you would like\n\nLet me know what you think!"
    assert cleanroom.has_clipped_ending(mid_clip) is True
    clean_email = "Hi Marcus,\n\nYour first voice is free if you would like to try it.\n\nLet me know what you think!"
    assert cleanroom.has_clipped_ending(clean_email) is False

    # 3. NLI unsupported_sentences surfaced into faithfulness as indexed dicts (supports both dict and legacy string inputs)
    sel_unsup = cleanroom.select_best_translation_candidate(
        ["We cut memory by 38%. Scale your application to millions of users with our platform."],
        source_text="We cut memory by 38%.",
        nli_scores=[{
            "contradiction_max": 0.05,
            "entailment_mean": 0.50,
            "unsupported_frac": 0.50,
            "unsupported_sentences": ["Scale your application to millions of users with our platform."],
        }],
    )
    assert "unsupported_claim" in sel_unsup["faithfulness"]["issues"]
    assert sel_unsup["faithfulness"]["unsupported_sentences"] == [
        {"index": 1, "text": "Scale your application to millions of users with our platform."}
    ]

    sel_unsup_dict = cleanroom.select_best_translation_candidate(
        ["We cut memory by 38%. Scale your application to millions of users with our platform."],
        source_text="We cut memory by 38%.",
        nli_scores=[{
            "contradiction_max": 0.05,
            "entailment_mean": 0.50,
            "unsupported_frac": 0.50,
            "unsupported_sentences": [{
                "index": 1,
                "text": "Scale your application to millions of users with our platform.",
                "entailment": 0.09,
                "contradiction": 0.03,
            }],
        }],
    )
    assert sel_unsup_dict["faithfulness"]["unsupported_sentences"] == [{
        "index": 1,
        "text": "Scale your application to millions of users with our platform.",
        "entailment": 0.09,
        "contradiction": 0.03,
    }]


def test_wave6_structural_slop_sentence1_opener_and_training_quarantine() -> None:
    # 1. Cross-sentence binary contrast & Sentence-1 opener guard beats AI-opening candidate in K=6
    src = "Adding more engineers rarely speeds up a roadmap. Small 4-person teams ship faster than 30-person departments."
    cand_ai_s1 = (
        "The first step in speeding up development isn't adding more engineers. It's cutting layers. "
        "A 4-person team ships faster than a 30-person department."
    )
    cand_human_s1 = (
        "Adding more engineers almost never speeds up a roadmap. "
        "A 4-person team ships faster than a 30-person department stuck in weekly meetings."
    )
    assert cleanroom.detect_sentence1_opener_slop(cand_ai_s1)
    assert not cleanroom.detect_sentence1_opener_slop(cand_human_s1)
    sel = cleanroom.select_best_translation_candidate([cand_ai_s1, cand_human_s1], source_text=src)
    assert sel["chosen_index"] == 1

    # 2. Staccato fragment chain & forced triad rhythm caught in editorial_slop_gate
    _, v_stac, _ = cleanroom.editorial_slop_gate(
        "The team can execute. They know how to build. That is your job.", min_words=5
    )
    assert "staccato_chain" in v_stac
    _, v_triad, _ = cleanroom.editorial_slop_gate(
        "The smaller the team, the faster they can move, the more autonomy they have, and the more focused they can be.",
        min_words=5,
    )
    assert "forced_triad_rhythm" in v_triad

    # 3. Training cleanroom quarantines AI-slop, @handle credits, hype openers, listicles, and emoji spam
    ok_gpt, why_gpt, _ = cleanroom.clean_sample(
        "In today's rapidly evolving landscape, it's not just about shipping code. It's about empowering engineering teams "
        "to seamlessly leverage robust infrastructure, underscoring a pivotal moment in software development."
    )
    assert ok_gpt is False and why_gpt == "ai_slop_sample"

    ok_h, why_h, _ = cleanroom.clean_sample(
        "Fixed the Safari 19 sticky header bug in v2.4. Thanks to @mikeal for the patch! Full changelog is live today."
    )
    assert ok_h is False and why_h == "contributor_shoutout"

    ok_hype, why_hype, _ = cleanroom.clean_sample(
        "We're thrilled to announce version 2.4 of TraceKit with WebAssembly flamegraphs and lower memory usage across traces."
    )
    assert ok_hype is False and why_hype == "hype_opener"

    # 4. Real human prose with 'Of course, ...' stays 100% intact
    ok_human, why_human, _ = cleanroom.clean_sample(
        "Of course, keeping a small team focused takes real discipline. When we cut two weekly meetings, release times dropped from 6 weeks to 3 days."
    )
    assert ok_human is True and why_human == "ok"


def test_wave7_long_context_adaptive_k_windowed_nli_and_tapered_tokens() -> None:
    eng_cls = daytona_infer_server.DaytonaInferenceEngine

    # 1. Adaptive K keeps full K=6 on short copy, scales down cleanly on long docs/contexts
    assert eng_cls._adaptive_num_candidates(6, target_words=80, prompt_tokens_est=400, backend="vllm") == 6
    assert eng_cls._adaptive_num_candidates(6, target_words=320, prompt_tokens_est=1200, backend="vllm") == 4
    assert eng_cls._adaptive_num_candidates(6, target_words=650, prompt_tokens_est=2500, backend="vllm") == 3
    assert eng_cls._adaptive_num_candidates(6, target_words=1200, prompt_tokens_est=3000, backend="vllm") == 2
    assert eng_cls._adaptive_num_candidates(6, target_words=150, prompt_tokens_est=9000, backend="vllm") == 2

    # 2. Tapered max_tokens keeps generous 2.4x on short copy, avoids 3,600+ token bloat on 1,200w docs
    short_cap = cleanroom.compute_translation_max_tokens(" ".join(["word"] * 80), target_words=80)
    assert short_cap == int(80 * 2.4 + 24)
    long_cap = cleanroom.compute_translation_max_tokens(" ".join(["word"] * 1200), target_words=1200)
    assert 2000 <= long_cap <= 2250, f"Expected tapered cap ~2170 for 1200w, got {long_cap}"

    # 3. Windowed NLI premise matcher pulls matching trailing section from a 1,500-word document
    filler = " ".join(f"alpha{i}" for i in range(600))
    target_sec = "Section 99: KestrelDB latency dropped to 4.2ms on NVMe RAID with zero packet loss."
    long_premise = f"{filler}\n\n{target_sec}\n\n{filler}"
    win = eng_cls._select_nli_premise_window(long_premise, "KestrelDB achieved 4.2ms latency on NVMe RAID.")
    assert "KestrelDB" in win and "4.2ms" in win
    assert len(win.split()) <= 250

    # 4. Long-doc retry guard ignores minor single-token noise, still retries severe failures
    minor_long = {
        "faithfulness": {"anchor_recall": 0.70, "hallucinated_tokens": ["Inc"], "halluc_urls": [], "halluc_dollars": []},
        "guards": {"nli_contradiction": 0.50, "clipped_ending": False},
    }
    assert eng_cls._needs_quality_retry(minor_long, long_doc=False) is True
    assert eng_cls._needs_quality_retry(minor_long, long_doc=True) is False
    severe_long = {
        "faithfulness": {"anchor_recall": 0.55, "hallucinated_tokens": [], "halluc_urls": []},
        "guards": {"nli_contradiction": 0.10, "clipped_ending": False},
    }
    assert eng_cls._needs_quality_retry(severe_long, long_doc=True) is True

    # 5. vLLM V1 streaming n>1 accumulation preserves early-finishing candidates across chunks
    import asyncio
    from types import SimpleNamespace

    class _FakeVllmEngine:
        async def generate(self, prompt, sp, request_id, lora_request=None):
            # Step 1: candidates 0 and 1 finish early; candidate 2 still generating
            yield SimpleNamespace(
                prompt_token_ids=[1, 2, 3, 4],
                outputs=[
                    SimpleNamespace(index=0, text="Short crisp answer.", token_ids=[1] * 12, cumulative_logprob=-24.0),
                    SimpleNamespace(index=1, text="Another clean answer.", token_ids=[1] * 14, cumulative_logprob=-28.0),
                    SimpleNamespace(index=2, text="Still going", token_ids=[1] * 5, cumulative_logprob=-10.0),
                ],
            )
            # Step 2 (final): vLLM V1 only emits still-active candidate 2
            yield SimpleNamespace(
                prompt_token_ids=[1, 2, 3, 4],
                outputs=[
                    SimpleNamespace(index=2, text="Still going and rambling much longer.", token_ids=[1] * 25, cumulative_logprob=-50.0),
                ],
            )

    eng = eng_cls()
    eng.backend = "vllm"
    eng.vllm_engine = _FakeVllmEngine()
    eng._build_vllm_sampling_params = lambda **kw: SimpleNamespace(**kw)  # type: ignore[method-assign]
    cands, pt, ct, ppls, _ = asyncio.run(
        eng._run_raw_generation(
            safe_prompt="test",
            budget_info={"prompt_tokens_est": 4},
            voice_id="v1",
            adapter_dir=None,
            adapter_key=None,
            adapter_url=None,
            eff_max_tokens=128,
            temperature=0.8,
            min_p=0.05,
            repetition_penalty=1.05,
            num_candidates=3,
            stop_seqs=None,
        )
    )
    assert len(cands) == 3
    assert cands[0] == "Short crisp answer."
    assert cands[1] == "Another clean answer."
    assert cands[2] == "Still going and rambling much longer."
    assert pt == 4 and ct == (12 + 14 + 25)
    assert ppls is not None and len(ppls) == 3


def test_phase1_invented_quotes_and_rate_unit_anchors() -> None:
    # 1. Invented inline quotes (>=3 words) flagged, zero_hallucination=False, +95 penalty, retry triggered
    src = "VelaDB snapshots state every 60 seconds and recovers cleanly after a node crash."
    cand_bad_q = 'VelaDB snapshots state every 60 seconds and recovers cleanly, or as teams say "never lose a single byte again".'
    cand_bad_curly = "VelaDB snapshots state every 60 seconds and recovers cleanly, \u201cbuilt for planet scale reliability\u201d."
    cand_ok_verbatim = 'VelaDB "snapshots state every 60 seconds" and recovers cleanly after a node crash.'
    cand_ok_short_q = 'VelaDB snapshots state every 60 seconds and recovers from a "node crash" cleanly.'

    assert cleanroom.detect_invented_quotes(src, cand_bad_q) == ["never lose a single byte again"]
    assert cleanroom.detect_invented_quotes(src, cand_bad_curly) == ["built for planet scale reliability"]
    assert cleanroom.detect_invented_quotes(src, cand_ok_verbatim) == []
    assert cleanroom.detect_invented_quotes(src, cand_ok_short_q) == []

    # Verbatim quote from glossary is allowed
    assert cleanroom.detect_invented_quotes(
        src,
        'VelaDB runs on "durable state checkpoints" every 60 seconds.',
        glossary={"VelaDB": "durable state checkpoints"},
    ) == []

    fa_q = cleanroom.audit_faithfulness_1to1(src, cand_bad_q)
    assert "invented_quote" in fa_q["issues"]
    assert fa_q["invented_quotes"] == ["never lose a single byte again"]
    assert fa_q["zero_hallucination"] is False

    sel_q = cleanroom.select_best_translation_candidate([cand_bad_q, cand_ok_short_q], source_text=src)
    assert sel_q["chosen_index"] == 1
    assert sel_q["all_scores"][0]["cost"] - sel_q["all_scores"][1]["cost"] >= 90.0
    assert daytona_infer_server.DaytonaInferenceEngine._needs_quality_retry(
        {"faithfulness": fa_q, "guards": {"violations": ["invented_quote"]}},
        long_doc=True,
    ) is True

    # 2. Rate + unit / time-period anchors catch swaps without false positives on normal prose
    src_rate1 = "The public endpoint allows one a minute per token."
    cand_rate1_bad = "Each token gets about one a second on the public API."
    cand_rate1_ok = "Each token gets one a minute on the public API."
    mm1 = cleanroom.detect_rate_unit_mismatch(src_rate1, cand_rate1_bad)
    assert len(mm1) == 1
    assert mm1[0]["source_unit"] == "minute" and mm1[0]["candidate_unit"] == "second"
    assert cleanroom.detect_rate_unit_mismatch(src_rate1, cand_rate1_ok) == []

    src_rate2 = "Telemetry records points per minute across active workers."
    cand_rate2_bad = "Active workers log points per hour into telemetry."
    mm2 = cleanroom.detect_rate_unit_mismatch(src_rate2, cand_rate2_bad)
    assert len(mm2) == 1
    assert mm2[0]["source_unit"] == "minute" and mm2[0]["candidate_unit"] == "hour"

    src_dur = "P99 latency sits at 4.2 ms with a 16 GB heap limit."
    cand_dur_bad = "P99 latency reaches 4.2 seconds under a 16 MB heap cap."
    mm_dur = cleanroom.detect_rate_unit_mismatch(src_dur, cand_dur_bad)
    assert len(mm_dur) == 2
    assert {m["candidate_unit"] for m in mm_dur} == {"second", "mb"}

    # Equivalent conversions & idiomatic prose must NOT false-positive
    assert cleanroom.detect_rate_unit_mismatch(
        "Rate limit is 60 requests per minute with a 60 seconds timeout and $1,500/mo billing.",
        "Rate limit is 1 request per second with a 1 minute timeout and $1,500 per month billing.",
    ) == []
    assert cleanroom.detect_rate_unit_mismatch(
        "Take a second look at the queue before shipping a minute later.",
        "Take a second look at the queue before shipping.",
    ) == []

    fa_rate = cleanroom.audit_faithfulness_1to1(src_rate1, cand_rate1_bad)
    assert "rate_unit_mismatch" in fa_rate["issues"]
    assert len(fa_rate["rate_unit_mismatches"]) == 1
    assert fa_rate["zero_hallucination"] is False
    sel_rate = cleanroom.select_best_translation_candidate([cand_rate1_bad, cand_rate1_ok], source_text=src_rate1)
    assert sel_rate["chosen_index"] == 1
    assert sel_rate["all_scores"][0]["cost"] - sel_rate["all_scores"][1]["cost"] >= 95.0
    assert daytona_infer_server.DaytonaInferenceEngine._needs_quality_retry(
        {"faithfulness": fa_rate, "guards": {"violations": ["rate_unit_mismatch"]}},
        long_doc=True,
    ) is True


def test_phase1_protected_spans_max_words_and_retry_triggers() -> None:
    src = "Send requests to GET /v1/infer and check https://www.prosode.dev/docs for auth headers."
    protected = ["GET /v1/infer", "https://www.prosode.dev/docs"]

    # Case-insensitive fallback works ONLY for URLs without www., never for non-URL protected spans
    cand_url_ok = "Send requests to GET /v1/infer and check HTTPS://prosode.dev/docs for auth headers."
    fa_ok = cleanroom.audit_faithfulness_1to1(src, cand_url_ok, protected_spans=protected)
    assert fa_ok["missing_protected_spans"] == []
    assert "missing_protected_span" not in fa_ok["issues"]

    cand_case_fail = "Send requests to get /v1/infer and check https://prosode.dev/docs for auth headers."
    fa_case = cleanroom.audit_faithfulness_1to1(src, cand_case_fail, protected_spans=protected)
    assert fa_case["missing_protected_spans"] == ["GET /v1/infer"]
    assert "missing_protected_span" in fa_case["issues"]

    sel_prot = cleanroom.select_best_translation_candidate(
        [cand_case_fail, cand_url_ok],
        source_text=src,
        protected_spans=protected,
    )
    assert sel_prot["chosen_index"] == 1
    assert sel_prot["all_scores"][0]["cost"] - sel_prot["all_scores"][1]["cost"] >= 85.0

    # _needs_quality_retry MUST trigger even on long_doc=True for missing_urls, missing_protected_spans,
    # invented_quote, rate_unit_mismatch, length_explosion, over_max_words
    eng_cls = daytona_infer_server.DaytonaInferenceEngine
    for payload in [
        {"faithfulness": {"anchor_recall": 0.95, "missing_urls": ["prosode.dev"]}, "guards": {}},
        {"faithfulness": {"anchor_recall": 0.95, "missing_protected_spans": ["GET /v1/infer"]}, "guards": {}},
        {"faithfulness": {"anchor_recall": 0.95, "issues": ["invented_quote"]}, "guards": {}},
        {"faithfulness": {"anchor_recall": 0.95, "issues": ["rate_unit_mismatch"]}, "guards": {}},
        {"faithfulness": {"anchor_recall": 0.95, "issues": ["length_explosion"]}, "guards": {}},
        {"faithfulness": {"anchor_recall": 0.95, "issues": []}, "guards": {"violations": ["over_max_words"]}},
    ]:
        assert eng_cls._needs_quality_retry(payload, long_doc=True) is True

    # Hard max_words: trims safely to complete sentence preserving anchors & protected_spans
    src_mw = "VelaDB runs GET /v1/infer in 4 ms with zero cold starts."
    cand_trimmable = (
        "VelaDB handles GET /v1/infer in 4 ms with zero cold starts. "
        "This extra rambling sentence pushes the output well past the strict word ceiling for no reason."
    )
    sel_trim = cleanroom.select_best_translation_candidate(
        [cand_trimmable],
        source_text=src_mw,
        max_words=15,
        protected_spans=["GET /v1/infer"],
    )
    assert len(sel_trim["text"].split()) <= 15
    assert "GET /v1/infer" in sel_trim["text"] and "4 ms" in sel_trim["text"]
    assert "over_max_words" not in sel_trim["guards"]["violations"]

    # When a single long sentence cannot be safely trimmed <= max_words, over_max_words stays & triggers retry
    cand_untrimmable = (
        "VelaDB runs GET /v1/infer in 4 ms with zero cold starts across all production clusters "
        "every single day without needing manual intervention."
    )
    sel_over = cleanroom.select_best_translation_candidate(
        [cand_untrimmable],
        source_text=src_mw,
        max_words=12,
        protected_spans=["GET /v1/infer"],
    )
    assert "over_max_words" in sel_over["guards"]["violations"]
    assert eng_cls._needs_quality_retry(sel_over, long_doc=False) is True


def test_phase1_person_and_no_anecdotes_guards() -> None:
    src = "The Type I audit validates US data residency and enforces 60-second token rotation."
    cand_clean = "US data residency gets checked under the Type I audit, with tokens rotating every 60 seconds."
    cand_fp_sing = "I checked the Type I audit myself and my tests verify US data residency with 60-second token rotation."
    cand_fp_plural = "We run the Type I audit to verify US data residency and rotate tokens every 60 seconds in our stack."

    # person="none" penalizes both singular and plural first-person, while NOT false-positiving on "Type I" or "US"
    sel_none = cleanroom.select_best_translation_candidate(
        [cand_fp_sing, cand_fp_plural, cand_clean],
        source_text=src,
        person="none",
    )
    assert sel_none["chosen_index"] == 2
    assert "person_mismatch" in sel_none["all_scores"][0]["violations"]
    assert "person_mismatch" in sel_none["all_scores"][1]["violations"]
    assert "person_mismatch" not in sel_none["all_scores"][2]["violations"]

    # person="we" allows "we"/"our" but penalizes singular "I"/"my"/"myself"
    sel_we = cleanroom.select_best_translation_candidate(
        [cand_fp_sing, cand_fp_plural],
        source_text=src,
        person="we",
    )
    assert sel_we["chosen_index"] == 1
    assert "person_mismatch" in sel_we["all_scores"][0]["violations"]
    assert "person_mismatch" not in sel_we["all_scores"][1]["violations"]

    # no_anecdotes auto-defaults to True for reference/docs formats and triggers retry
    cand_anec = (
        "US data residency gets checked under the Type I audit with 60-second token rotation. "
        "I plugged in my own API key and did some digging before April Fools."
    )
    sel_ref = cleanroom.select_best_translation_candidate(
        [cand_anec, cand_clean],
        source_text=src,
        fmt="reference",
        no_anecdotes=None,
    )
    assert sel_ref["chosen_index"] == 1
    assert "anecdote_violation" in sel_ref["all_scores"][0]["violations"]
    assert daytona_infer_server.DaytonaInferenceEngine._needs_quality_retry(
        {"faithfulness": sel_ref["all_scores"][0]["faithfulness"], "guards": {"violations": ["anecdote_violation"]}},
        long_doc=False,
    ) is True


def test_phase1_nli_k1_24sents_strict_pruning_avoid_candidates_and_warnings(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio
    import contextlib
    import math
    import sys
    from types import ModuleType, SimpleNamespace

    # 1. NLI runs even when K == 1 and scores up to 24 sentences in chunks of 48 returning indexed dicts
    class _FakeTensor:
        def __init__(self, rows: list[list[float]]) -> None:
            self._rows = rows

        def float(self) -> "_FakeTensor":
            return self

        def cpu(self) -> "_FakeTensor":
            return self

        def tolist(self) -> list[list[float]]:
            return self._rows

    fake_torch = ModuleType("torch")
    fake_torch.no_grad = contextlib.nullcontext  # type: ignore[attr-defined]
    fake_nn = ModuleType("torch.nn")
    fake_f = ModuleType("torch.nn.functional")

    def _fake_softmax(t: _FakeTensor, dim: int = -1) -> _FakeTensor:
        out: list[list[float]] = []
        for row in t._rows:
            m = max(row)
            exps = [math.exp(v - m) for v in row]
            s = sum(exps)
            out.append([e / s for e in exps])
        return _FakeTensor(out)

    fake_f.softmax = _fake_softmax  # type: ignore[attr-defined]
    fake_nn.functional = fake_f  # type: ignore[attr-defined]
    fake_torch.nn = fake_nn  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.nn", fake_nn)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", fake_f)

    seen_batches: list[int] = []

    class _FakeNliModel:
        def parameters(self):
            yield SimpleNamespace(device="cpu")

        def __call__(self, **enc):
            seen_batches.append(len(enc["raw_hyps"]))
            logits = []
            for row_txt in enc["raw_hyps"]:
                if "invented filler" in row_txt.lower():
                    logits.append([0.1, -3.0, 2.5])  # (contra, entail, neutral) -> low entailment
                else:
                    logits.append([-2.0, 3.0, -1.0])  # high entailment
            return SimpleNamespace(logits=_FakeTensor(logits))

    class _FakeNliTokenizer:
        def __call__(self, premises, hyps, **kwargs):
            class _Enc(dict):
                def to(self, _dev):
                    return self

            return _Enc(raw_hyps=list(hyps))

    eng_nli = daytona_infer_server.DaytonaInferenceEngine(preferred_backend="vllm")
    eng_nli.nli_model = _FakeNliModel()
    eng_nli.nli_tokenizer = _FakeNliTokenizer()
    eng_nli._nli_label_map = (0, 1, 2)

    sents_20 = [f"Service worker {i} processes queue items deterministically." for i in range(19)]
    sents_20.append("This completely invented filler sentence adds unsupported marketing claims here.")
    single_cand = " ".join(sents_20)
    nli_res = asyncio.run(
        eng_nli._score_candidates_nli(
            source_text="Service workers process queue items deterministically.",
            candidates=[single_cand],
        )
    )
    assert nli_res is not None and len(nli_res) == 1
    assert sum(seen_batches) >= 20  # scored all 20 sentences (not capped at 8!)
    unsup = nli_res[0]["unsupported_sentences"]
    assert len(unsup) == 1
    assert unsup[0]["index"] == 19
    assert "invented filler" in unsup[0]["text"]
    assert unsup[0]["entailment"] < 0.28
    assert "contradiction" in unsup[0]

    # 2. End-to-end infer() with strict=True, max_words, avoid/banned_strings (Law 1: NOT in prompt!),
    #    return_candidates=3, and safe auto-pruning of standalone unsupported sentences
    captured_prompts: list[str] = []

    class _Phase1MockEngine(daytona_infer_server.DaytonaInferenceEngine):
        def __init__(self) -> None:
            super().__init__(base_model="Qwen/Qwen3.5-9B-Base", preferred_backend="vllm")
            self.backend = "vllm"
            self.call_count = 0

        async def ensure_loaded(self) -> None:
            return None

        async def _prepare_adapter(self, voice_id, adapter_key, adapter_url):
            return None, 0.0

        async def _run_raw_generation(self, **kwargs):
            self.call_count += 1
            captured_prompts.append(kwargs["safe_prompt"])
            if self.call_count == 1:
                return (
                    [
                        "Prosode serves GET /v1/infer at 4 ms latency. That game changer works magic for everyone.",
                        "Prosode serves GET /v1/infer at 4 ms latency. This extra invented filler sentence should be pruned cleanly.",
                        "Prosode serves GET /v1/infer at 4 ms latency in production.",
                        "GET /v1/infer runs at 4 ms latency on Prosode.",
                    ],
                    40,
                    50,
                    [16.0, 15.0, 14.0, 13.5],
                    None,
                )
            return (
                [
                    "Prosode serves GET /v1/infer at 4 ms latency. This extra invented filler sentence should be pruned cleanly.",
                    "Prosode runs GET /v1/infer with 4 ms latency across clusters.",
                ],
                40,
                30,
                [15.0, 14.0],
                None,
            )

        async def _score_candidates_nli(self, *, source_text, candidates, glossary=None):
            out = []
            for c in candidates:
                if "invented filler" in c:
                    out.append({
                        "contradiction_max": 0.04,
                        "entailment_mean": 0.55,
                        "unsupported_frac": 0.50,
                        "unsupported_sentences": [{
                            "index": 1,
                            "text": "This extra invented filler sentence should be pruned cleanly.",
                            "entailment": 0.08,
                            "contradiction": 0.04,
                        }],
                    })
                else:
                    out.append({
                        "contradiction_max": 0.02,
                        "entailment_mean": 0.92,
                        "unsupported_frac": 0.0,
                        "unsupported_sentences": [],
                    })
            return out

    eng = _Phase1MockEngine()
    res = asyncio.run(
        eng.infer(
            voice_id="v_phase1",
            source_text="Prosode serves GET /v1/infer at 4 ms latency.",
            protected_spans=["GET /v1/infer"],
            max_words=18,
            avoid=["game changer"],
            banned_strings=["works magic"],
            return_candidates=3,
            strict=True,
        )
    )
    # Law 1: avoid / banned_strings MUST NEVER appear inside the base-model prompt
    assert captured_prompts
    for p in captured_prompts:
        assert "game changer" not in p.lower()
        assert "works magic" not in p.lower()
        assert "(~9 words)" in p or "words)" in p
    assert res["faithfulness"]["strict_passed"] is True
    assert "game changer" not in res["text"].lower()
    assert "candidates" in res and 2 <= len(res["candidates"]) <= 3
    costs = [c["guard_cost"] for c in res["candidates"]]
    assert costs == sorted(costs)
    assert all({"text", "faithfulness", "guard_cost", "violations"} <= set(c.keys()) for c in res["candidates"])

    # 3. Direct strict auto-pruning test: prunes safe standalone sentence, refuses to prune protected span
    pruned_txt, pruned_fa, pruned_guards = cleanroom.apply_strict_postprocess(
        text="Prosode serves GET /v1/infer at 4 ms latency. This extra invented filler sentence should be pruned cleanly.",
        faithfulness={
            "anchor_recall": 1.0,
            "zero_hallucination": True,
            "issues": ["unsupported_claim"],
            "missing_urls": [],
            "missing_protected_spans": [],
            "unsupported_sentences": [{
                "index": 1,
                "text": "This extra invented filler sentence should be pruned cleanly.",
                "entailment": 0.08,
                "contradiction": 0.04,
            }],
        },
        guards={"violations": []},
        source_text="Prosode serves GET /v1/infer at 4 ms latency.",
        protected_spans=["GET /v1/infer"],
    )
    assert pruned_txt == "Prosode serves GET /v1/infer at 4 ms latency."
    assert pruned_guards["strict_pruned_sentences"] == [
        "This extra invented filler sentence should be pruned cleanly."
    ]
    assert pruned_fa["strict_passed"] is True

    # Must refuse to prune when unsupported sentence contains a protected span -> strict_passed=False
    kept_txt, kept_fa, kept_guards = cleanroom.apply_strict_postprocess(
        text="Prosode runs fast. Check GET /v1/infer for extra unsupported details today.",
        faithfulness={
            "anchor_recall": 1.0,
            "zero_hallucination": True,
            "issues": ["unsupported_claim"],
            "missing_urls": [],
            "missing_protected_spans": [],
            "unsupported_sentences": [{
                "index": 1,
                "text": "Check GET /v1/infer for extra unsupported details today.",
                "entailment": 0.08,
                "contradiction": 0.04,
            }],
        },
        guards={"violations": []},
        source_text="Prosode runs fast with GET /v1/infer.",
        protected_spans=["GET /v1/infer"],
    )
    assert "GET /v1/infer" in kept_txt
    assert "strict_pruned_sentences" not in kept_guards
    assert kept_fa["strict_passed"] is False

    # 4. revise() with non-empty feedback emits loud deprecation warning across modes
    warn_expected = (
        "'feedback' is deprecated and ignored by pre-RLHF voice models; "
        "pass positive 'replacement_facts' and/or 'avoid' instead."
    )
    rev_atomic = asyncio.run(
        eng.revise(
            draft="Prosode serves GET /v1/infer at 4 ms.",
            mode="atomic",
            replacements=[{"find": "4 ms", "replace": "3 ms"}],
            feedback="make it punchier",
            strict=True,
            protected_spans=["GET /v1/infer"],
        )
    )
    assert rev_atomic["warnings"] == [warn_expected]
    assert rev_atomic["faithfulness"]["strict_passed"] is True

    rev_full = asyncio.run(
        eng.revise(
            draft="Prosode serves GET /v1/infer at 4 ms latency.",
            source_text="Prosode serves GET /v1/infer at 4 ms latency.",
            mode="reroll_full",
            feedback="please avoid game changer",
            avoid=["game changer"],
            return_candidates=2,
            strict=True,
            protected_spans=["GET /v1/infer"],
        )
    )
    assert rev_full["warnings"] == [warn_expected]
    assert "candidates" in rev_full and len(rev_full["candidates"]) <= 2

    # reroll_span also emits feedback warning, passes avoid/strict/return_candidates, and never leaks avoid into prompt
    rev_span = asyncio.run(
        eng.revise(
            draft="Intro paragraph stays verbatim.\n\nProsode serves GET /v1/infer at 4 ms latency.",
            source_text="Intro paragraph stays verbatim.\n\nProsode serves GET /v1/infer at 4 ms latency.",
            mode="reroll_span",
            paragraph_index=1,
            replacement_facts="Prosode serves GET /v1/infer at 4 ms latency.",
            feedback="cut the fluff",
            avoid=["game changer"],
            return_candidates=2,
            strict=True,
            protected_spans=["GET /v1/infer"],
        )
    )
    assert rev_span["revise_mode"] == "reroll_span"
    assert rev_span["warnings"] == [warn_expected]
    assert rev_span["text"].startswith("Intro paragraph stays verbatim.\n\n")
    assert "candidates" in rev_span and 1 <= len(rev_span["candidates"]) <= 2
    assert rev_span["faithfulness"]["strict_passed"] is True

    # 5. strict=True triggers retry when batch 1 has unsupported_sentences, then auto-prunes if retry still has one
    class _StrictRetryPruneEngine(_Phase1MockEngine):
        async def _run_raw_generation(self, **kwargs):
            self.call_count += 1
            return (
                [
                    "Prosode handles GET /v1/infer in 4 ms flat. This extra invented filler sentence should be pruned cleanly."
                ],
                30,
                25,
                [15.0],
                None,
            )

    eng_strict = _StrictRetryPruneEngine()
    res_strict = asyncio.run(
        eng_strict.infer(
            voice_id="v_strict",
            source_text="Prosode serves GET /v1/infer at 4 ms latency.",
            protected_spans=["GET /v1/infer"],
            num_candidates=1,
            strict=True,
        )
    )
    assert eng_strict.call_count == 2
    assert res_strict["guards"].get("quality_retry_used") is True
    assert res_strict["guards"].get("strict_pruned_sentences") == [
        "This extra invented filler sentence should be pruned cleanly."
    ]
    assert res_strict["text"] == "Prosode handles GET /v1/infer in 4 ms flat."
    assert res_strict["faithfulness"]["strict_passed"] is True

    # 6. FastAPI InferRequest & ReviseRequest accept all new Phase 1 fields cleanly
    ireq = daytona_infer_server.InferRequest(
        source_text="Prosode serves GET /v1/infer at 4 ms latency.",
        protected_spans=["GET /v1/infer"],
        max_words=40,
        person="none",
        no_anecdotes=True,
        strict=True,
        avoid=["game changer"],
        banned_strings=["works magic"],
        return_candidates=3,
    )
    assert ireq.max_words == 40 and ireq.return_candidates == 3 and ireq.strict is True

    rreq = daytona_infer_server.ReviseRequest(
        draft="Prosode serves GET /v1/infer at 4 ms latency.",
        protected_spans=["GET /v1/infer"],
        max_words=40,
        person="we",
        no_anecdotes=True,
        strict=True,
        avoid=["game changer"],
        banned_strings=["works magic"],
        return_candidates=2,
    )
    assert rreq.person == "we" and rreq.return_candidates == 2 and rreq.strict is True


def test_nli_lexical_grounding_prevents_technical_header_false_positive() -> None:
    src = (
        "The GitHub REST API rate limit for unauthenticated requests is 60 requests per hour. "
        "Authenticated requests get 5,000 requests per hour. "
        "Response headers X-RateLimit-Remaining and X-RateLimit-Reset report current quota."
    )
    verbatim_header = "Response headers X-RateLimit-Remaining and X-RateLimit-Reset report your current quota."
    negated_header = "Response headers X-RateLimit-Remaining and X-RateLimit-Reset do not report current quota."
    wrong_num = "Authenticated requests get 50,000 requests per hour."
    invented = "I think it is fine for this sort of back-of-the-envelope calculation."

    assert cleanroom.sentence_lexically_grounded(verbatim_header, src) is True
    assert cleanroom.sentence_lexically_grounded(negated_header, src) is False
    assert cleanroom.sentence_lexically_grounded(wrong_num, src) is False
    assert cleanroom.sentence_lexically_grounded(invented, src) is False

    # Reranker must clear a DeBERTa neutral false positive on verbatim technical headers
    cand = (
        "Unauthenticated GitHub REST API requests are limited to 60 requests per hour, while authenticated requests get 5,000 requests per hour. "
        + verbatim_header
    )
    sel = cleanroom.select_best_translation_candidate(
        [cand],
        source_text=src,
        nli_scores=[{
            "contradiction_max": 0.0139,
            "entailment_mean": 0.45,
            "unsupported_frac": 0.50,
            "unsupported_sentences": [{
                "index": 1,
                "text": verbatim_header,
                "entailment": 0.0003,
                "contradiction": 0.0139,
            }],
        }],
    )
    assert "unsupported_claim" not in sel["faithfulness"]["issues"]
    assert not sel["faithfulness"].get("unsupported_sentences")

    # Still flags genuinely invented claims even with low contradiction
    cand_bad = cand + " " + invented
    sel_bad = cleanroom.select_best_translation_candidate(
        [cand_bad],
        source_text=src,
        target_words=60,
        nli_scores=[{
            "contradiction_max": 0.02,
            "entailment_mean": 0.40,
            "unsupported_frac": 0.33,
            "unsupported_sentences": [{
                "index": 2,
                "text": invented,
                "entailment": 0.01,
                "contradiction": 0.02,
            }],
        }],
    )
    assert "unsupported_claim" in sel_bad["faithfulness"]["issues"]
    assert len(sel_bad["faithfulness"].get("unsupported_sentences") or []) == 1


def test_p0_qa_fixes_abbrev_split_nli_window_protected_trim_and_second_person() -> None:
    # 1. Abbreviation-aware sentence splitter must not split on 'U.S.' or 'e.g.'
    sents = cleanroom.split_sentences(
        "The ACS publishes 1-year and 5-year estimates produced by the U.S. Census Bureau. "
        "It covers small areas, e.g. census tracts and block groups."
    )
    assert len(sents) == 2
    assert "U.S. Census Bureau." in sents[0]
    assert "e.g. census tracts" in sents[1]

    # 2. NLI sentence-level premise windowing activates above 65 words and picks the matching source sentences
    long_acs = "\n".join([
        "The American Community Survey publishes 1-year and 5-year estimates from the U.S. Census Bureau.",
        "ACS 1-year estimates pool 12 months of survey responses for areas with populations of 65,000 or more.",
        "ACS 5-year estimates pool 60 months of survey data down to census tracts and block groups.",
        "Small towns and rural counties rely on 5-year estimates for reliable subgroup comparisons.",
        "Every ACS estimate includes a published margin of error calculated at a 90% confidence level.",
        "Do not compare overlapping 5-year ACS periods as independent statistical observations.",
        "Complete methodology tables and release schedules live at https://www.census.gov/programs-surveys/acs.",
    ])
    win = daytona_infer_server.DaytonaInferenceEngine._select_nli_premise_window(
        long_acs,
        "Every ACS estimate comes with a published margin of error at a 90% confidence level.",
    )
    assert "90% confidence level" in win
    assert len(win.split()) <= 135

    # 3. Paraphrased sentence containing distinctive technical identifiers (X-RateLimit-Remaining) stays lexically grounded
    gh_src = "Response headers X-RateLimit-Remaining and X-RateLimit-Reset report current quota."
    paraphrased_hdr = "Remaining quota is exposed via the X-RateLimit-Remaining and X-RateLimit-Reset response headers."
    assert cleanroom.sentence_lexically_grounded(paraphrased_hdr, gh_src) is True

    # 4. trim_to_complete_sentences must preserve a trailing protected URL within max_words by dropping non-protected middle sentences
    over_long = (
        "The U.S. Census Bureau publishes 1-year and 5-year ACS estimates for areas of 65,000 or more. "
        "This extra descriptive middle sentence adds background commentary about rural planning committees and local surveys. "
        "Every estimate reports a 90% confidence level margin of error. "
        "Full methodology schedules are published at https://www.census.gov/programs-surveys/acs."
    )
    trimmed = cleanroom.trim_to_complete_sentences(
        over_long,
        source_text=over_long,
        max_words=42,
        protected_spans=["65,000", "90%", "https://www.census.gov/programs-surveys/acs"],
        hard_max_words=True,
    )
    assert trimmed is not None
    assert len(trimmed.split()) <= 42
    assert "https://www.census.gov/programs-surveys/acs" in trimmed
    assert "65,000" in trimmed
    assert "90%" in trimmed

    # 5. person='none' penalizes unsolicited second-person 'you'/'your'
    src_neutral = "Response headers X-RateLimit-Remaining and X-RateLimit-Reset report current quota."
    cand_you = "You can check your current quota with the X-RateLimit-Remaining and X-RateLimit-Reset response headers."
    cand_neutral = "The X-RateLimit-Remaining and X-RateLimit-Reset response headers report current quota."
    sel_p = cleanroom.select_best_translation_candidate(
        [cand_you, cand_neutral],
        source_text=src_neutral,
        person="none",
    )
    assert sel_p["chosen_index"] == 1
    assert "person_mismatch" in sel_p["all_scores"][0]["violations"]
    assert "person_mismatch" not in sel_p["all_scores"][1]["violations"]


def test_multilingual_french_fixes_and_trailing_bare_url() -> None:
    import asyncio
    from types import SimpleNamespace

    # 1. Language detection: catches French/Spanish/German/CJK without false-positiving on English (+ loanwords)
    fr_src = (
        "François a un projet ambitieux à Montréal pour aider les équipes françaises "
        "à écrire des articles plus naturels sans perdre leurs données."
    )
    assert cleanroom.is_likely_non_english(fr_src) is True
    assert cleanroom.is_likely_non_english("El equipo de Madrid trabaja con datos reales para clientes.") is True
    assert cleanroom.is_likely_non_english("Das Team in München entwickelt ein neues Modell für Texte.") is True
    assert cleanroom.is_likely_non_english("We met at a café to review the 2026 product roadmap.") is False

    # 2. French 'a un' / 'a une' must NEVER be corrupted to 'an un'; English 'a user' stays 'a user'
    assert "a un projet" in cleanroom._strip_ai_filler_preserving_grammar(fr_src)
    assert "an un" not in cleanroom._strip_ai_filler_preserving_grammar(fr_src)
    assert "a user" in cleanroom._strip_ai_filler_preserving_grammar("We built a user portal with a URL.")
    assert "an infrastructure" in cleanroom._strip_ai_filler_preserving_grammar("We built a infrastructure layer.")

    # 3. Unicode-aware tokenizers keep accented proper nouns & words intact (no false hallucinations or splits)
    fr_cand = (
        "À Montréal, François mène un projet pour permettre aux équipes françaises "
        "d'écrire des articles naturels tout en gardant leurs données intactes."
    )
    fa_fr = cleanroom.audit_faithfulness_1to1(fr_src, fr_cand)
    assert fa_fr["zero_hallucination"] is True, f"Unexpected French hallucination: {fa_fr}"
    assert "Montréal" not in fa_fr["missing_anchors"]
    assert "François" not in fa_fr["missing_anchors"]
    assert cleanroom.non_anchor_4gram_copy_ratio(fr_src, fr_src) == 1.0

    # 4. French 'me' must not trigger English person='none' mismatch
    fr_me_src = "Il me dit que cette méthode fonctionne très bien pour les développeurs."
    fr_me_cand = "Il me confirme que cette méthode fonctionne vraiment bien pour les développeurs."
    sel_fr = cleanroom.select_best_translation_candidate(
        [fr_me_cand],
        source_text=fr_me_src,
        person="none",
    )
    assert "person_mismatch" not in sel_fr["guards"]["violations"]

    # 5. English-only NLI model must cleanly skip scoring on French text when multilingual NLI is disabled
    eng = daytona_infer_server.DaytonaInferenceEngine(preferred_backend="vllm")
    eng.nli_model_id = "cross-encoder/nli-deberta-v3-small"
    eng.multilingual_nli_model_id = ""
    eng.nli_model = SimpleNamespace(parameters=lambda: iter([SimpleNamespace(device="cpu")]))
    eng.nli_tokenizer = object()
    eng._nli_label_map = (0, 1, 2)
    nli_fr = asyncio.run(eng._score_candidates_nli(source_text=fr_src, candidates=[fr_cand]))
    assert nli_fr is None

    # 6. Trailing bare URL is NOT a clipped ending, and over_max_words surfaces in faithfulness.issues
    url_end = "See the following docs for methodology tables and schedules: https://www.census.gov/programs-surveys/acs"
    assert cleanroom.has_clipped_ending(url_end, is_short_copy=False) is False
    _, fa_strict, _ = cleanroom.apply_strict_postprocess(
        text="This sentence has twelve words which definitely exceeds the strict eight word cap.",
        faithfulness={"issues": [], "missing_urls": [], "missing_protected_spans": []},
        guards={"violations": ["over_max_words"]},
        source_text="This sentence exceeds eight words.",
        max_words=8,
    )
    assert fa_strict["strict_passed"] is False
    assert "over_max_words" in fa_strict["issues"]

    # 7. Long voice_description (e.g. 941 chars saved by Worker's 1000-char cap) must pass Pydantic validation on InferRequest & ReviseRequest
    long_desc = (
        'Album and track criticism, third person throughout. Never "I," "me," "my," or "we" outside quoted lyrics. '
        + ("Plain declarative sentences with documented production details only. " * 14)
    )
    assert len(long_desc) > 900
    ireq_long = daytona_infer_server.InferRequest(source_text="Track 1 uses a dry snare.", voice_description=long_desc)
    rreq_long = daytona_infer_server.ReviseRequest(draft="Track 1 uses a dry snare.", voice_description=long_desc)
    assert len(ireq_long.voice_description) == len(long_desc)
    assert len(rreq_long.voice_description) == len(long_desc)


def test_french_literary_selector_v2_and_voice_edit_bypass() -> None:
    # 1. French spelled-out numbers & literary times ('23 heures' -> 'vingt-trois heures' / 'minuit', '12' -> 'midi')
    fr_time_src = "Tu arrives à la gare à 23 heures sous une pluie froide."
    fr_time_cand = "Tu arrives à la gare à vingt-trois heures sous une pluie froide."
    fa_time = cleanroom.audit_faithfulness_1to1(fr_time_src, fr_time_cand)
    assert "23" not in fa_time["missing_anchors"]
    assert cleanroom._anchor_number_in_text("24", "Il rentre chez lui à minuit.") is True
    assert cleanroom._anchor_number_in_text("12", "Ils déjeunent ensemble à midi.") is True
    assert cleanroom._anchor_number_in_text("42", "Il a quarante-deux ans.") is True

    # 2. Per-bullet coverage catches silently dropped lowercase bullet #4 & beats shorter draft even if copy_4gram is 0.27
    fr_4_bullets = "\n".join([
        "- Tu marches lentement dans le couloir sombre de l'immeuble.",
        "- Une ampoule grésille au plafond près de l'escalier.",
        "- Tu sors tes clés de ta poche avec les mains gelées.",
        "- Un chien aboie soudain derrière la porte vitrée du rez-de-chaussée.",
    ])
    cand_dropped_b4 = (
        "Tu avances dans le couloir sombre de l'immeuble où une ampoule grésille près de l'escalier. "
        "Tes mains gelées cherchent les clés dans ta poche."
    )
    cand_keeps_all_4 = (
        "Tu avances à pas lents dans le couloir sombre de l'immeuble où une ampoule grésille près de l'escalier. "
        "Tes mains gelées cherchent les clés au fond de ta poche tandis qu'un chien aboie derrière la porte vitrée du rez-de-chaussée."
    )
    fa_drop = cleanroom.audit_faithfulness_1to1(fr_4_bullets, cand_dropped_b4)
    assert 3 in fa_drop["dropped_bullets"]
    assert "dropped_bullet" in fa_drop["issues"]

    fa_keep = cleanroom.audit_faithfulness_1to1(fr_4_bullets, cand_keeps_all_4)
    assert fa_keep["dropped_bullets"] == []
    assert fa_keep["copy_4gram"] <= 0.36

    sel_fr = cleanroom.select_best_translation_candidate([cand_dropped_b4, cand_keeps_all_4], source_text=fr_4_bullets)
    assert sel_fr["chosen_index"] == 1
    assert "copy_ceiling" not in sel_fr["all_scores"][1]["violations"]

    # 3. French POV flip guard catches tu -> je flips while preserving faithful tu prose
    cand_pov_flip = (
        "Je marche lentement dans le couloir sombre de l'immeuble, sous une ampoule qui grésille. "
        "Je sors mes clés avec les mains gelées et un chien aboie derrière la porte vitrée."
    )
    assert cleanroom.detect_french_pov_flip(fr_4_bullets, cand_pov_flip) == "tu_to_je"
    assert cleanroom.detect_french_pov_flip(fr_4_bullets, cand_keeps_all_4) is None
    sel_pov = cleanroom.select_best_translation_candidate([cand_pov_flip, cand_keeps_all_4], source_text=fr_4_bullets)
    assert sel_pov["chosen_index"] == 1
    assert any(v.startswith("pov_flip:") for v in sel_pov["all_scores"][0]["violations"])

    # 4. French sentence-start stopwords avoid false entities while still catching invented French first names
    fr_invented_name = (
        "Tu marches dans le couloir sombre avec Claire près de l'escalier. "
        "Puis tu sors tes clés quand un chien aboie derrière la porte vitrée."
    )
    fa_name = cleanroom.audit_faithfulness_1to1(fr_4_bullets, fr_invented_name)
    assert "Claire" in fa_name["hallucinated_tokens"]
    assert "Puis" not in fa_name["hallucinated_tokens"]

    # 5. User-approved cloud edits (voice_edit) bypass quote_block AND preserve 2x upsampling copies in clean_corpus
    edit_with_quotes = (
        'The opening track "Cold Concrete" pairs a dry drum machine with a single bass line. '
        'The chorus repeats "No light on the stairs / No keys in the jar" over a low vocal harmony.'
    )
    rep = cleanroom.clean_corpus([
        {"id": "edt_abc_w1", "source": "voice_edit", "text": edit_with_quotes},
        {"id": "edt_abc_w2", "source": "voice_edit", "text": edit_with_quotes},
    ])
    assert rep["kept_count"] == 2
    assert rep["reasons"].get("ok_voice_edit") == 2
    assert rep["reasons"].get("quote_block", 0) == 0


def test_universal_multilingual_de_cjk_es_pt_it_and_guillemets() -> None:
    # 1. German capitalized nouns are NOT falsely flagged as hallucinated or missing proper-noun entities
    de_src = (
        "Der Regen fällt auf die nasse Straße und das alte Haus bleibt dunkel.\n"
        "Du legst die Schlüssel auf den Tisch in der Küche neben das Fenster.\n"
        "Die API antwortet in 14 ms ohne Fehler."
    )
    de_cand_ok = (
        "Auf der nassen Straße fällt der Regen, während das Gebäude im Dunkeln liegt. "
        "Am Abend legst du den Schlüsselbund in der Küche neben dem Fenster ab. "
        "Die API reagiert in 14 ms fehlerfrei."
    )
    assert cleanroom.is_likely_german(de_src) is True
    assert cleanroom.is_likely_non_english(de_src) is True
    fa_de = cleanroom.audit_faithfulness_1to1(de_src, de_cand_ok)
    assert fa_de["hallucinated_tokens"] == [], f"False German noun hallucinations: {fa_de}"
    assert fa_de["missing_anchors"] == [], f"False German missing noun anchors: {fa_de}"
    assert fa_de["dropped_bullets"] == []
    el_ok, el_viols = cleanroom.entity_lock_check(de_src, de_cand_ok)
    assert el_ok is True, f"entity_lock false positive on German nouns: {el_viols}"

    # Still catches invented brands/acronyms/numbers in German!
    de_cand_bad = de_cand_ok + " OpenAI nutzt dafür 99 ms."
    fa_de_bad = cleanroom.audit_faithfulness_1to1(de_src, de_cand_bad)
    assert "brand:openai" in fa_de_bad["hallucinated_tokens"]
    assert "99" in fa_de_bad["hallucinated_tokens"]

    # 2. CJK (Japanese) word-equivalent counts, sentence splitting, clipped ending, dropped bullets, dedup & 4-gram
    ja_bullets = "\n".join([
        "午前7時に東京駅を出発した新幹線は予定通り走っている。",
        "窓の外では強い雨が街灯の下の舗道を濡らしている。",
        "車内販売のコーヒーは350円で温かいまま提供された。",
    ])
    ja_good = (
        "午前7時に東京駅を発った新幹線は定刻どおりに進んでいる。"
        "車窓の外では強い雨が街灯に照らされた舗道を濡らしている。"
        "車内販売の温かいコーヒーは350円だった。"
    )
    ja_dropped_b3 = (
        "午前7時に東京駅を発った新幹線は定刻どおりに進んでいる。"
        "車窓の外では強い雨が街灯に照らされた舗道を濡らしている。"
    )
    assert cleanroom.is_cjk_heavy(ja_good) is True
    assert cleanroom.effective_word_count(ja_good) >= 25
    assert len(cleanroom.split_sentences(ja_good)) == 3
    assert cleanroom.has_clipped_ending(ja_good, is_short_copy=False) is False
    assert cleanroom.has_clipped_ending("窓の外では強い雨が街灯の下の舗道を濡らして、", is_short_copy=False) is True
    assert cleanroom.non_anchor_4gram_copy_ratio(ja_bullets, ja_good) > 0.0
    assert cleanroom.has_duplicate_paragraphs(f"{ja_good}\n\n{ja_good}") is True

    fa_ja_ok = cleanroom.audit_faithfulness_1to1(ja_bullets, ja_good)
    assert fa_ja_ok["dropped_bullets"] == []
    assert fa_ja_ok["anchor_recall"] == 1.0
    fa_ja_drop = cleanroom.audit_faithfulness_1to1(ja_bullets, ja_dropped_b3)
    assert 2 in fa_ja_drop["dropped_bullets"]
    slop_ok, slop_viols, _ = cleanroom.editorial_slop_gate(ja_good, source_text=ja_bullets, min_words=14)
    assert "too_short" not in slop_viols

    # 3. ES / DE / PT / IT / CJK spelled-out numbers
    assert cleanroom._anchor_number_in_text("23", "Llegó a casa a las veintitrés horas.") is True
    assert cleanroom._anchor_number_in_text("23", "Er kam um dreiundzwanzig Uhr an.") is True
    assert cleanroom._anchor_number_in_text("23", "Ele chegou às vinte e três horas.") is True
    assert cleanroom._anchor_number_in_text("23", "Arrivò alle ventitré in punto.") is True
    assert cleanroom._anchor_number_in_text("23", "二十三時に駅に着いた。") is True
    assert cleanroom._anchor_number_in_text("42", "Tiene cuarenta y dos páginas.") is True
    assert cleanroom._anchor_number_in_text("42", "Das Buch hat zweiundvierzig Seiten.") is True
    assert cleanroom._anchor_number_in_text("42", "O livro tem quarenta e dois capítulos.") is True
    assert cleanroom._anchor_number_in_text("42", "Il libro ha quarantadue pagine.") is True

    # 4. European guillemets «...» and Japanese corner brackets 「...」 in detect_invented_quotes
    fr_src_q = "Le maire a annoncé la fermeture du pont demain matin."
    fr_cand_bad_q = "Le maire a déclaré « nous ne rouvrirons jamais ce vieux pont »."
    assert len(cleanroom.detect_invented_quotes(fr_src_q, fr_cand_bad_q)) == 1
    fr_src_q_ok = "Le maire a déclaré « fermeture du pont demain matin »."
    assert cleanroom.detect_invented_quotes(fr_src_q_ok, fr_src_q_ok) == []
    ja_cand_bad_q = "車掌は「次の駅で全員降りてください」と発表した。"
    assert len(cleanroom.detect_invented_quotes(ja_bullets, ja_cand_bad_q)) == 1


def test_anti_verbatim_echo_rephrase_short_and_retry() -> None:
    import daytona_infer_server as dis

    # 1. Short tweet in rephrase mode: fresh rewrite must decisively beat exact verbatim echo
    tweet_src = "Most teams overcomplicate agent evals. Start with 20 real failure cases from prod."
    tweet_echo = tweet_src
    tweet_fresh = "Stop overengineering agent evals. Pull 20 actual prod failures and inspect them first."
    sel = cleanroom.select_best_translation_candidate(
        [tweet_echo, tweet_fresh],
        source_text=tweet_src,
        is_short_copy=True,
    )
    assert sel["chosen_index"] == 1
    assert "verbatim_echo" in sel["all_scores"][0]["violations"]
    assert "verbatim_echo" not in sel["all_scores"][1]["violations"]
    assert sel["all_scores"][0]["passed_all"] is False

    # 2. _needs_quality_retry fires when winning candidate is a verbatim echo
    sel_echo_only = cleanroom.select_best_translation_candidate(
        [tweet_echo],
        source_text=tweet_src,
        is_short_copy=True,
    )
    assert dis.DaytonaInferenceEngine._needs_quality_retry(sel_echo_only, long_doc=False) is True

    # 3. Aggressive choppy note stripping removes English glue words while keeping anchors intact
    prose_22w = (
        "The biggest mistake teams make is that they ship an agent to production before they have "
        "actually graded 20 real failure traces by hand."
    )
    choppy_aggr = cleanroom.strip_prose_to_choppy_notes(prose_22w, aggressive=True)
    assert "20" in choppy_aggr
    assert " the " not in f" {choppy_aggr.lower()} "
    assert " that " not in f" {choppy_aggr.lower()} "
    assert " actually " not in f" {choppy_aggr.lower()} "


def test_adversarial_staging_p0_p1_regressions() -> None:
    # 1. Paired-quote & short-leading-title is_quote_block fix (criticism with song titles + lyrics must PASS!)
    criticism_leading_title = (
        '"Porch Screen" pairs dry close-mic vocal delivery with sparse fingerpicked nylon guitar, '
        'holding off the brushed snare until 2:14. That delayed entry heightens the tension behind '
        '"count the moths until the fuse goes cold / nobody answers when the gravel shifts," '
        'making the domestic stillness feel uneasy rather than soothing.'
    )
    assert cleanroom.is_quote_block(criticism_leading_title) is False
    criticism_mid_title = (
        'On the opening cut "Saltwater Static," the band layers dry drums under a low upright bass '
        'before the chorus lands on "walk the pier before the harbor fog settles in."'
    )
    assert cleanroom.is_quote_block(criticism_mid_title) is False
    real_pull_quote = '"Prosode completely transformed our entire content workflow across every channel and saved us twenty hours a week."'
    assert cleanroom.is_quote_block(real_pull_quote) is True

    # 2. CJK number anchors extract digits adjacent to kanji/units (午前7時, 350円, 3分, 7時12分)
    ja_src = "午前7時に東京駅を出発した新幹線は3分遅れで、車内販売のコーヒーは350円で7時12分に通過した。"
    ja_anc = cleanroom.extract_anchors(ja_src)
    for num in ("7", "3", "350", "12"):
        assert num in ja_anc["numbers"], f"Missing CJK number anchor {num}: {ja_anc}"

    # 3. Guard-cost hierarchy: faithful high-copy draft MUST beat hallucinated low-copy draft
    de_3_bullets = "\n".join([
        "Um 23 Uhr fällt starker Regen auf die nasse Straße vor dem alten Haus.",
        "Du legst die Schlüssel auf den Tisch in der Küche neben das Fenster.",
        "Kurz vor Mitternacht schließt du das Fenster in der Küche und prüfst die API.",
    ])
    de_faithful_high_copy = (
        "Um 23 Uhr fällt starker Regen auf die nasse Straße vor dem alten Haus. "
        "Du legst die Schlüssel auf den Tisch in der Küche neben das Fenster. "
        "Kurz vor Mitternacht schließt du das Fenster in der Küche und prüfst die API."
    )
    de_halluc_dropped_b3 = (
        "Am späten Abend um 23 Uhr war die Straße vor dem Haus leer. "
        "Ich schlich auf Zehenspitzen zum Fenster in der Küche und sah die Schlüssel auf dem Tisch."
    )
    # Also verify bullet-unique coverage catches dropped Bullet #3 even though Fenster/Küche appeared in Bullet #2!
    fa_b3_drop = cleanroom.audit_faithfulness_1to1(de_3_bullets, de_halluc_dropped_b3)
    assert 2 in fa_b3_drop["dropped_bullets"], f"Failed to catch dropped German Bullet #3: {fa_b3_drop}"
    sel_hier = cleanroom.select_best_translation_candidate(
        [de_halluc_dropped_b3, de_faithful_high_copy],
        source_text=de_3_bullets,
        nli_scores=[
            {
                "contradiction_max": 0.01,
                "entailment_mean": 0.69,
                "unsupported_frac": 0.25,
                "unsupported_sentences": [{"index": 1, "text": "Ich schlich auf Zehenspitzen zum Fenster in der Küche und sah die Schlüssel auf dem Tisch."}],
            },
            {"contradiction_max": 0.001, "entailment_mean": 0.99, "unsupported_frac": 0.0, "unsupported_sentences": []},
        ],
    )
    assert sel_hier["chosen_index"] == 1, f"Hallucinated candidate beat faithful candidate! {sel_hier['all_scores']}"

    # 4. Explicit person="none" enforces third person EVEN when source contains "I" / "we", and strict_passed fails
    src_fp = 'In my opinion, I was blown away by "Copper Wire." We rarely hear such razor-sharp basslines.'
    cand_still_fp = 'In my opinion, I was blown away by "Copper Wire." Rarely have I heard such razor-sharp basslines.'
    cand_third_p = '"Copper Wire" pairs razor-sharp basslines with tight percussion.'
    sel_p = cleanroom.select_best_translation_candidate(
        [cand_still_fp, cand_third_p],
        source_text=src_fp,
        person="none",
    )
    assert sel_p["chosen_index"] == 1
    assert "person_mismatch" in sel_p["all_scores"][0]["violations"]
    assert "person_mismatch" not in sel_p["all_scores"][1]["violations"]

    # strict_passed MUST be False when person_mismatch or low_anchor_recall is present
    _, fa_strict_bad, _ = cleanroom.apply_strict_postprocess(
        text=cand_still_fp,
        faithfulness=sel_p["all_scores"][0]["faithfulness"],
        guards={"violations": list(sel_p["all_scores"][0]["violations"])},
        source_text=src_fp,
    )
    assert fa_strict_bad["strict_passed"] is False

    # 5. Unprompted '+' number inflation ('310' -> '310+') is caught as hallucinated number
    fa_plus = cleanroom.audit_faithfulness_1to1(
        "Within 48 hours, 310 external teams ran the benchmark.",
        "Within 48 hours, 310+ external teams ran the benchmark.",
    )
    assert "310+" in fa_plus["hallucinated_tokens"]

    # 6. strip_prose_to_choppy_notes never slices "$10 flat" across two separate bullets
    dense_tweet = (
        "Shipped Gen 3 adapters on https://prosode.dev with @_Jordan_Gibbs_ where extra voices "
        "cost $10 flat and cut AI detector flags by 42% in staging tests."
    )
    notes_dense = cleanroom.strip_prose_to_choppy_notes(dense_tweet)
    assert "$10 flat" in notes_dense, f"Midpoint split broke '$10 flat': {notes_dense}"


def test_retry_tuning_temp_spread_and_person_none_framing() -> None:
    import asyncio
    import re
    from types import SimpleNamespace
    import daytona_infer_server as dis

    # 1. person="none" strips first-person framing outside quotes while preserving quoted lyrics verbatim
    src_fp = (
        'In my opinion, I was blown away by "Copper Wire," where the singer belts '
        '"I keep my eyes on the rail / bend the rail till the sparks hit wet concrete." '
        'We rarely hear such razor-sharp basslines with relentless motorik drums.'
    )
    notes_none = cleanroom.strip_prose_to_choppy_notes(src_fp, person="none")
    assert '"I keep my eyes on the rail / bend the rail till the sparks hit wet concrete."' in notes_none
    unquoted = re.sub(r'"[^"\n]+"', " ", notes_none)
    assert not re.search(r"\b(?:I|my|we)\b", unquoted, re.IGNORECASE), f"1st-person leaked in notes: {notes_none}"
    assert "Copper Wire" in notes_none and "motorik" in notes_none

    # 2. Low-temp return_candidates > 1 skips wasteful verbatim_echo retry when >=2 distinct candidates exist
    sel_multi = {
        "faithfulness": {"anchor_recall": 1.0, "issues": [], "hallucinated_tokens": []},
        "guards": {"violations": ["verbatim_echo"], "clipped_ending": False},
        "all_scores": [{"text": "Version A in French."}, {"text": "Version B in French with different rhythm."}],
    }
    assert dis.DaytonaInferenceEngine._needs_quality_retry(sel_multi, return_candidates=4, temperature=0.40) is False
    assert dis.DaytonaInferenceEngine._needs_quality_retry(sel_multi, return_candidates=1, temperature=0.84) is True

    # 3. vLLM temperature spread launches staggered temperatures [0.40, 0.48, 0.56, 0.64] in parallel
    seen_temps: list[float] = []

    class _FakeSpreadVllm:
        async def generate(self, prompt, sp, request_id, lora_request=None):
            seen_temps.append(float(sp.temperature))
            yield SimpleNamespace(
                prompt_token_ids=[1, 2, 3, 4],
                outputs=[SimpleNamespace(index=0, text=f"Draft at t={sp.temperature}", token_ids=[1] * 8, cumulative_logprob=-16.0)],
            )

    eng = dis.DaytonaInferenceEngine()
    eng.backend = "vllm"
    eng.vllm_engine = _FakeSpreadVllm()
    eng._build_vllm_sampling_params = lambda **kw: SimpleNamespace(**kw)  # type: ignore[method-assign]
    cands, pt, ct, _, _ = asyncio.run(
        eng._run_raw_generation(
            safe_prompt="test prompt",
            budget_info={"prompt_tokens_est": 4},
            voice_id="v1",
            adapter_dir=None,
            adapter_key=None,
            adapter_url=None,
            eff_max_tokens=120,
            temperature=0.40,
            min_p=0.05,
            repetition_penalty=1.05,
            num_candidates=4,
            stop_seqs=None,
            temp_spread=True,
        )
    )
    assert len(cands) == 4
    assert sorted(seen_temps) == [0.4, 0.48, 0.56, 0.64]
    assert pt == 4 and ct == 32




